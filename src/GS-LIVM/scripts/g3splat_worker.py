#!/usr/bin/env python3

import argparse
import os
import signal
import struct
import sys
import time
import traceback
import types
from pathlib import Path


MAGIC = b"G3FFM01\0"
VERSION = 1
MODEL_SIZE = 256
OUTPUT_SH_DEGREE = 3
STOP_REQUESTED = False


def parse_args():
    parser = argparse.ArgumentParser(description="Persistent G3Splat attribute worker")
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--request-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--poll-seconds", type=float, default=0.05)
    parser.add_argument("--exit-when-idle-seconds", type=float, default=0.0)
    parser.add_argument("--amp", action="store_true")
    args, _ = parser.parse_known_args()
    return args


def atomic_write_text(path: Path, text: str):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)


def read_request(path: Path):
    values = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        values[key.strip()] = value.strip()
    required = [
        "version",
        "segment_id",
        "image0",
        "image1",
        "output",
        "fx0",
        "fy0",
        "cx0",
        "cy0",
        "fx1",
        "fy1",
        "cx1",
        "cy1",
    ]
    missing = [key for key in required if key not in values]
    if missing:
        raise ValueError(f"request is missing fields: {missing}")
    if int(values["version"]) != VERSION:
        raise ValueError(f"unsupported request version: {values['version']}")
    return values


class G3SplatWorker:
    def __init__(self, args):
        self.args = args
        self.args.repo = self.args.repo.resolve()
        self.args.checkpoint = self.args.checkpoint.resolve()
        self.args.request_dir.mkdir(parents=True, exist_ok=True)
        if not self.args.repo.is_dir():
            raise FileNotFoundError(f"G3Splat repository not found: {self.args.repo}")
        if not self.args.checkpoint.is_file():
            raise FileNotFoundError(f"G3Splat checkpoint not found: {self.args.checkpoint}")

        sys.path.insert(0, str(self.args.repo))
        os.chdir(self.args.repo)

        # The upstream dataset package eagerly imports its complete evaluation stack.
        # Encoder inference only needs dataset.types, so expose that package path
        # without executing dataset/__init__.py.
        dataset_package = types.ModuleType("src.dataset")
        dataset_package.__path__ = [str(self.args.repo / "src" / "dataset")]
        sys.modules["src.dataset"] = dataset_package

        import numpy as np
        import torch
        from dacite import Config, from_dict
        from hydra import compose, initialize_config_dir
        from hydra.core.global_hydra import GlobalHydra
        from omegaconf import OmegaConf

        from src.model.encoder.encoder_noposplat import (
            EncoderNoPoSplat,
            EncoderNoPoSplatCfg,
        )
        from src.misc.sh_rotation import rotate_sh

        self.np = np
        self.torch = torch
        self.rotate_sh = rotate_sh
        self.device = torch.device(self.args.device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable")

        GlobalHydra.instance().clear()
        config_dir = str(self.args.repo / "config")
        with initialize_config_dir(version_base=None, config_dir=config_dir):
            config = compose(
                config_name="main",
                overrides=[
                    "+experiment=re10k_align_orient",
                    "model.encoder.gaussian_adapter.gaussian_type=3d",
                ],
            )
        encoder_config = from_dict(
            data_class=EncoderNoPoSplatCfg,
            data=OmegaConf.to_container(config.model.encoder, resolve=True),
            # Match G3Splat's load_typed_config behavior. Its experiment YAMLs
            # retain a few legacy encoder keys that are not dataclass fields.
            config=Config(strict=False),
        )
        self.encoder = EncoderNoPoSplat(encoder_config)

        checkpoint = torch.load(self.args.checkpoint, map_location="cpu")
        state_dict = checkpoint.get("state_dict", checkpoint)
        encoder_state = {
            key[8:]: value
            for key, value in state_dict.items()
            if key.startswith("encoder.")
        }
        if not encoder_state:
            raise RuntimeError("checkpoint does not contain encoder.* weights")
        incompatible = self.encoder.load_state_dict(encoder_state, strict=False)
        self.encoder = self.encoder.to(self.device).eval()
        self.data_shim = self.encoder.get_data_shim()
        torch.set_grad_enabled(False)
        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True

        print(
            "[G3SplatWorker] loaded checkpoint "
            f"with {len(incompatible.missing_keys)} missing and "
            f"{len(incompatible.unexpected_keys)} unexpected keys",
            flush=True,
        )

    def load_image(self, path: Path):
        from PIL import Image

        image = Image.open(path).convert("RGB")
        source_width, source_height = image.size
        scale = max(MODEL_SIZE / source_width, MODEL_SIZE / source_height)
        canvas_width = round(source_width * scale)
        canvas_height = round(source_height * scale)
        crop_left = (canvas_width - MODEL_SIZE) // 2
        crop_top = (canvas_height - MODEL_SIZE) // 2
        image = image.resize(
            (canvas_width, canvas_height), Image.Resampling.LANCZOS
        )
        image = image.crop(
            (
                crop_left,
                crop_top,
                crop_left + MODEL_SIZE,
                crop_top + MODEL_SIZE,
            )
        )
        array = self.np.asarray(image, dtype=self.np.float32) / 255.0
        tensor = self.torch.from_numpy(array).permute(2, 0, 1).to(self.device)
        transform = {
            "canvas_width": canvas_width,
            "canvas_height": canvas_height,
            "crop_left": crop_left,
            "crop_top": crop_top,
        }
        return tensor, transform

    def make_batch(self, request):
        torch = self.torch
        loaded_images = [
            self.load_image(Path(request["image0"])),
            self.load_image(Path(request["image1"])),
        ]
        images = torch.stack([loaded[0] for loaded in loaded_images], dim=0).unsqueeze(0)
        transforms = [loaded[1] for loaded in loaded_images]
        if transforms[0] != transforms[1]:
            raise ValueError("G3Splat source views must have matching image dimensions")
        matrices = []
        for view in range(2):
            transform = transforms[view]
            canvas_width = transform["canvas_width"]
            canvas_height = transform["canvas_height"]
            crop_left = transform["crop_left"]
            crop_top = transform["crop_top"]
            matrices.append(
                [
                    [
                        float(request[f"fx{view}"]) * canvas_width / MODEL_SIZE,
                        0.0,
                        (
                            float(request[f"cx{view}"]) * canvas_width
                            - crop_left
                        )
                        / MODEL_SIZE,
                    ],
                    [
                        0.0,
                        float(request[f"fy{view}"]) * canvas_height / MODEL_SIZE,
                        (
                            float(request[f"cy{view}"]) * canvas_height
                            - crop_top
                        )
                        / MODEL_SIZE,
                    ],
                    [0.0, 0.0, 1.0],
                ]
            )
        intrinsics = torch.tensor(matrices, dtype=torch.float32, device=self.device).unsqueeze(0)
        extrinsics = torch.eye(4, dtype=torch.float32, device=self.device)
        extrinsics = extrinsics.view(1, 1, 4, 4).repeat(1, 2, 1, 1)
        near = torch.tensor([[0.1, 0.1]], dtype=torch.float32, device=self.device)
        far = torch.tensor([[100.0, 100.0]], dtype=torch.float32, device=self.device)
        views = {
            "image": images,
            "intrinsics": intrinsics,
            "extrinsics": extrinsics,
            "near": near,
            "far": far,
        }
        batch = self.data_shim({"context": views, "target": dict(views)})
        return batch, transforms[0]

    def infer(self, request):
        torch = self.torch
        batch, transform = self.make_batch(request)
        amp_enabled = self.args.amp and self.device.type == "cuda"
        with torch.inference_mode(), torch.autocast(
            device_type=self.device.type,
            dtype=torch.float16,
            enabled=amp_enabled,
        ):
            gaussians = self.encoder(batch["context"], global_step=0)

        height = MODEL_SIZE
        width = MODEL_SIZE
        view_count = 2
        scales = gaussians.scales[0].reshape(view_count, height, width, 3)
        rotations = gaussians.rotations[0].reshape(view_count, height, width, 4)
        opacities = gaussians.opacities[0].reshape(view_count, height, width, 1)
        harmonics = gaussians.harmonics[0].reshape(
            view_count, height, width, 3, -1
        )
        coefficient_count = (OUTPUT_SH_DEGREE + 1) ** 2
        if harmonics.shape[-1] < coefficient_count:
            raise RuntimeError(
                f"model only returned {harmonics.shape[-1]} SH coefficients"
            )
        canonical_to_world = self.np.eye(3, dtype=self.np.float32)
        for row in range(3):
            for column in range(3):
                key = f"r{row}{column}"
                if key in request:
                    canonical_to_world[row, column] = float(request[key])
        canonical_to_world = torch.tensor(
            canonical_to_world, dtype=torch.float64, device=self.device
        )
        if not torch.isfinite(canonical_to_world).all():
            raise ValueError("request contains a non-finite canonical rotation")
        # RMGS camera extrinsics are calibrated/serialized with finite decimal
        # precision.  Their 3x3 blocks are therefore only approximately SO(3)
        # (HKU reaches |det(R)-1| ~= 1.7e-5), while e3nn's SH rotation requires
        # a proper rotation matrix.  Project to the nearest right-handed SO(3)
        # matrix instead of rejecting otherwise valid FFM requests.
        raw_det = torch.det(canonical_to_world).item()
        u, _, vh = torch.linalg.svd(canonical_to_world)
        canonical_to_world = u @ vh
        if torch.det(canonical_to_world).item() < 0.0:
            u = u.clone()
            u[:, -1] *= -1.0
            canonical_to_world = u @ vh
        if abs(raw_det - 1.0) > 1e-7:
            print(
                f"[G3SplatWorker] projected canonical rotation det {raw_det:.9f} -> "
                f"{torch.det(canonical_to_world).item():.9f}",
                flush=True,
            )
        canonical_to_world = canonical_to_world.to(dtype=torch.float32)
        harmonics = self.rotate_sh(
            harmonics[..., :coefficient_count].float(), canonical_to_world
        )
        sh_rest = harmonics[..., 1:coefficient_count]
        sh_rest = sh_rest.permute(0, 1, 2, 4, 3).reshape(
            view_count, height, width, -1
        )
        cropped_attributes = torch.cat(
            [opacities, scales, rotations, sh_rest], dim=-1
        ).float()
        canvas_width = transform["canvas_width"]
        canvas_height = transform["canvas_height"]
        crop_left = transform["crop_left"]
        crop_top = transform["crop_top"]
        attributes = torch.zeros(
            (
                view_count,
                canvas_height,
                canvas_width,
                cropped_attributes.shape[-1],
            ),
            dtype=cropped_attributes.dtype,
            device=cropped_attributes.device,
        )
        attributes[
            :,
            crop_top : crop_top + MODEL_SIZE,
            crop_left : crop_left + MODEL_SIZE,
        ] = cropped_attributes
        attributes = attributes.cpu().contiguous().numpy()

        output = Path(request["output"])
        output.parent.mkdir(parents=True, exist_ok=True)
        temporary = output.with_suffix(output.suffix + ".tmp")
        with temporary.open("wb") as stream:
            stream.write(
                struct.pack(
                    "<8sIIIII",
                    MAGIC,
                    VERSION,
                    view_count,
                    canvas_width,
                    canvas_height,
                    sh_rest.shape[-1],
                )
            )
            stream.write(attributes.tobytes(order="C"))
        os.replace(temporary, output)

        del batch, gaussians, cropped_attributes, attributes
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        return output

    def run(self):
        ready = self.args.request_dir / "worker.ready"
        atomic_write_text(
            ready,
            f"version={VERSION}\ncheckpoint={self.args.checkpoint}\n"
            f"device={self.device}\namp={int(self.args.amp)}\n",
        )
        print(f"[G3SplatWorker] ready in {self.args.request_dir}", flush=True)
        last_activity = time.monotonic()
        processed_count = 0
        while not STOP_REQUESTED:
            # pathlib.Path.glob() materializes every directory entry before the
            # pattern is filtered.  The cache also contains large attribute
            # files and historical request manifests, so stream scandir and
            # retain only the small pending-request set.
            requests = []
            with os.scandir(self.args.request_dir) as entries:
                for entry in entries:
                    if entry.is_file() and entry.name.startswith("request_") and entry.name.endswith(".txt"):
                        requests.append(self.args.request_dir / entry.name)
            requests.sort()
            if not requests:
                if (
                    self.args.exit_when_idle_seconds > 0.0
                    and time.monotonic() - last_activity >= self.args.exit_when_idle_seconds
                ):
                    print(
                        f"[G3SplatWorker] idle shutdown after {processed_count} requests",
                        flush=True,
                    )
                    break
                time.sleep(self.args.poll_seconds)
                continue
            for request_path in requests:
                if STOP_REQUESTED:
                    break
                try:
                    request = read_request(request_path)
                    started = time.monotonic()
                    output = self.infer(request)
                    # The binary output is atomically committed by infer(); the
                    # request manifest is no longer needed and retaining one
                    # per segment makes long sequences needlessly expensive to
                    # scan on memory-constrained WSL hosts.
                    request_path.unlink()
                    processed_count += 1
                    last_activity = time.monotonic()
                    print(
                        f"[G3SplatWorker] segment {request['segment_id']} -> {output} "
                        f"in {time.monotonic() - started:.3f}s",
                        flush=True,
                    )
                except self.torch.cuda.OutOfMemoryError:
                    if self.device.type == "cuda":
                        self.torch.cuda.empty_cache()
                    print(
                        f"[G3SplatWorker] CUDA OOM while processing {request_path}; "
                        "leaving the request in place for retry",
                        file=sys.stderr,
                        flush=True,
                    )
                    raise
                except Exception:
                    error_text = traceback.format_exc()
                    try:
                        request = read_request(request_path)
                        error_path = Path(request["output"] + ".error")
                    except Exception:
                        error_path = request_path.with_suffix(".error")
                    atomic_write_text(error_path, error_text)
                    failed = request_path.with_suffix(".failed")
                    os.replace(request_path, failed)
                    last_activity = time.monotonic()
                    print(error_text, file=sys.stderr, flush=True)


def request_stop(_signum, _frame):
    global STOP_REQUESTED
    STOP_REQUESTED = True


def main():
    args = parse_args()
    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)
    worker = G3SplatWorker(args)
    worker.run()


if __name__ == "__main__":
    main()

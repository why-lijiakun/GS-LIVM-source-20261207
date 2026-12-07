#!/usr/bin/env python3

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as functional


def numeric_key(path):
    try:
        return (0, int(path.stem))
    except ValueError:
        return (1, path.stem)


def load_rgb(path):
    image = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(image).permute(2, 0, 1).contiguous()


def gaussian_window(window_size, sigma, channels, device):
    coordinates = torch.arange(window_size, dtype=torch.float32, device=device)
    coordinates -= window_size // 2
    kernel_1d = torch.exp(-(coordinates.square()) / (2.0 * sigma * sigma))
    kernel_1d /= kernel_1d.sum()
    kernel_2d = torch.outer(kernel_1d, kernel_1d)
    return kernel_2d.view(1, 1, window_size, window_size).expand(
        channels, 1, window_size, window_size
    )


def batch_psnr(rendered, target):
    channel_mse = (rendered - target).square().flatten(2).mean(dim=2)
    return (-10.0 * torch.log10(channel_mse.clamp_min(1e-12))).mean(dim=1)


def batch_ssim(rendered, target, window):
    channels = rendered.shape[1]
    padding = window.shape[-1] // 2
    options = {"padding": padding, "groups": channels}
    mean_rendered = functional.conv2d(rendered, window, **options)
    mean_target = functional.conv2d(target, window, **options)
    rendered_variance = (
        functional.conv2d(rendered * rendered, window, **options)
        - mean_rendered.square()
    )
    target_variance = (
        functional.conv2d(target * target, window, **options)
        - mean_target.square()
    )
    covariance = (
        functional.conv2d(rendered * target, window, **options)
        - mean_rendered * mean_target
    )
    c1 = 0.01**2
    c2 = 0.03**2
    values = (
        (2.0 * mean_rendered * mean_target + c1) * (2.0 * covariance + c2)
        / (
            (mean_rendered.square() + mean_target.square() + c1)
            * (rendered_variance + target_variance + c2)
        )
    )
    return values.flatten(1).mean(dim=1)


def load_segment_ids(path):
    if path is None or not path.exists():
        return {}
    segment_ids = {}
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            if row.get("frame") == "mean":
                continue
            segment_ids[row["frame"]] = int(row["segment_id"])
    return segment_ids


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate held-out RMGS renders with PSNR, SSIM, and LPIPS"
    )
    parser.add_argument("--render-dir", type=Path, required=True)
    parser.add_argument("--target-dir", type=Path, required=True)
    parser.add_argument("--metrics-csv", type=Path)
    parser.add_argument("--output-prefix", type=Path, required=True)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--lpips-net", choices=("alex", "vgg", "squeeze"), default="alex")
    parser.add_argument("--batch-size", type=int, default=1)
    return parser.parse_args()


def main():
    args = parse_args()
    if args.batch_size < 1:
        raise SystemExit("--batch-size must be positive")

    try:
        import lpips
    except ImportError as error:
        raise SystemExit(
            "LPIPS is not installed; run `python -m pip install lpips` in the evaluation environment"
        ) from error

    rendered_paths = {path.name: path for path in args.render_dir.glob("*.png")}
    target_paths = {path.name: path for path in args.target_dir.glob("*.png")}
    names = sorted(rendered_paths.keys() & target_paths.keys(), key=lambda name: numeric_key(Path(name)))
    if not names:
        raise SystemExit("no matching PNG files were found in the render and target directories")
    missing_rendered = sorted(target_paths.keys() - rendered_paths.keys())
    missing_targets = sorted(rendered_paths.keys() - target_paths.keys())
    if missing_rendered or missing_targets:
        raise SystemExit(
            f"render/target file sets differ: missing renders={len(missing_rendered)}, "
            f"missing targets={len(missing_targets)}"
        )

    device_name = args.device
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    if device_name == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA was requested but is not available")
    device = torch.device(device_name)

    perceptual_metric = lpips.LPIPS(net=args.lpips_net, verbose=False).eval().to(device)
    window = gaussian_window(11, 1.5, 3, device)
    segment_ids = load_segment_ids(args.metrics_csv)
    rows = []

    with torch.inference_mode():
        for offset in range(0, len(names), args.batch_size):
            batch_names = names[offset : offset + args.batch_size]
            rendered = torch.stack([load_rgb(rendered_paths[name]) for name in batch_names]).to(device)
            target = torch.stack([load_rgb(target_paths[name]) for name in batch_names]).to(device)
            if rendered.shape != target.shape:
                raise SystemExit(
                    f"image shape mismatch in batch beginning with {batch_names[0]}: "
                    f"{tuple(rendered.shape)} != {tuple(target.shape)}"
                )
            psnr_values = batch_psnr(rendered, target)
            ssim_values = batch_ssim(rendered, target, window)
            lpips_values = perceptual_metric(rendered * 2.0 - 1.0, target * 2.0 - 1.0).flatten()
            near_white = (rendered >= (250.0 / 255.0)).all(dim=1)
            target_not_white = (target < (245.0 / 255.0)).any(dim=1)
            hole_values = (near_white & target_not_white).float().flatten(1).mean(dim=1)

            for index, name in enumerate(batch_names):
                frame = Path(name).stem
                rows.append(
                    {
                        "frame": frame,
                        "segment_id": segment_ids.get(frame, -1),
                        "psnr": float(psnr_values[index].cpu()),
                        "ssim": float(ssim_values[index].cpu()),
                        "lpips": float(lpips_values[index].cpu()),
                        "white_hole_fraction": float(hole_values[index].cpu()),
                    }
                )

    args.output_prefix.parent.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_prefix.with_suffix(".csv")
    json_path = args.output_prefix.with_suffix(".json")
    with csv_path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    metric_names = ("psnr", "ssim", "lpips", "white_hole_fraction")
    summary = {
        "frames": len(rows),
        "device": device_name,
        "lpips_network": args.lpips_net,
    }
    for metric_name in metric_names:
        values = np.asarray([row[metric_name] for row in rows], dtype=np.float64)
        summary[metric_name] = {
            "mean": float(values.mean()),
            "median": float(np.median(values)),
            "minimum": float(values.min()),
            "maximum": float(values.max()),
        }
    with json_path.open("w") as stream:
        json.dump(summary, stream, indent=2)
        stream.write("\n")

    print(
        f"frames={len(rows)} psnr={summary['psnr']['mean']:.6f} "
        f"ssim={summary['ssim']['mean']:.6f} lpips={summary['lpips']['mean']:.6f}"
    )
    print(f"wrote {csv_path} and {json_path}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3

import argparse
import os
from pathlib import Path

import cv2
import numpy as np


def parse_request(path):
    entries = []
    values = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        entries.append(key)
        values[key] = value
    return entries, values


def atomic_write(path, text):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)


def undistort_image(source, destination, request, view_index, distortion):
    image = cv2.imread(str(source), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"failed to read {source}")
    height, width = image.shape[:2]
    intrinsic = np.array(
        [
            [float(request[f"fx{view_index}"]) * width, 0.0, float(request[f"cx{view_index}"]) * width],
            [0.0, float(request[f"fy{view_index}"]) * height, float(request[f"cy{view_index}"]) * height],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    map_x, map_y = cv2.initUndistortRectifyMap(
        intrinsic,
        distortion,
        None,
        intrinsic,
        (width, height),
        cv2.CV_16SC2,
    )
    undistorted = cv2.remap(image, map_x, map_y, cv2.INTER_LINEAR)
    if not cv2.imwrite(str(destination), undistorted):
        raise ValueError(f"failed to write {destination}")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Rebuild cached G3Splat requests with undistorted loopframe images"
    )
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--distortion",
        type=float,
        nargs=5,
        metavar=("K1", "K2", "P1", "P2", "K3"),
        required=True,
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--limit", type=int, default=0)
    return parser.parse_args()


def main():
    args = parse_args()
    source_dir = args.source_dir.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    distortion = np.asarray(args.distortion, dtype=np.float64)
    request_paths = sorted(source_dir.glob("request_segment_*.processed"))
    if not request_paths:
        raise SystemExit(f"no processed requests found in {source_dir}")
    if args.limit > 0:
        request_paths = request_paths[: args.limit]

    written = 0
    skipped = 0
    for request_path in request_paths:
        keys, values = parse_request(request_path)
        segment_id = int(values["segment_id"])
        output = output_dir / f"segment_{segment_id}.bin"
        request = output_dir / f"request_segment_{segment_id}.txt"
        processed = request.with_suffix(".processed")
        if not args.overwrite and output.exists() and processed.exists():
            skipped += 1
            continue

        for view_index in range(2):
            source_image = Path(values[f"image{view_index}"])
            output_image = output_dir / f"segment_{segment_id}_view{view_index}.png"
            if args.overwrite or not output_image.exists():
                undistort_image(
                    source_image,
                    output_image,
                    values,
                    view_index,
                    distortion,
                )
            values[f"image{view_index}"] = str(output_image)
        values["output"] = str(output)
        request_text = "".join(f"{key}={values[key]}\n" for key in keys)
        atomic_write(request, request_text)
        written += 1

    print(
        f"source_requests={len(request_paths)} written={written} skipped={skipped} "
        f"output_dir={output_dir}"
    )


if __name__ == "__main__":
    main()

#!/usr/bin/env python3

import argparse
import struct
from pathlib import Path

import numpy as np
from PIL import Image


FFM_HEADER = struct.Struct("<8sIIIII")


def quantiles(values):
    values = np.asarray(values)
    if values.size == 0:
        return "empty"
    levels = (0.0, 0.01, 0.1, 0.5, 0.9, 0.99, 1.0)
    result = np.quantile(values, levels)
    return " ".join(
        f"p{int(level * 100):02d}={value:.6g}"
        for level, value in zip(levels, result)
    )


def analyze_ffm(path):
    with path.open("rb") as stream:
        header = stream.read(FFM_HEADER.size)
        if len(header) != FFM_HEADER.size:
            raise ValueError(f"truncated FFM header: {path}")
        magic, version, views, width, height, sh_dimensions = FFM_HEADER.unpack(header)
        stride = 8 + sh_dimensions
        values = np.fromfile(stream, dtype=np.float32)
    expected = views * width * height * stride
    if magic != b"G3FFM01\0" or version != 1 or values.size != expected:
        raise ValueError(
            f"invalid FFM map: magic={magic!r}, version={version}, "
            f"values={values.size}, expected={expected}"
        )
    attributes = values.reshape(views, height, width, stride)
    scales = attributes[..., 1:4]
    rms = np.linalg.norm(scales, axis=-1) / np.sqrt(3.0)
    normalized = scales / np.maximum(rms[..., None], 1e-12)
    axis_ratio = scales.max(axis=-1) / np.maximum(scales.min(axis=-1), 1e-12)
    print(f"FFM {path}: views={views} resolution={width}x{height} sh={sh_dimensions}")
    print(f"  opacity: {quantiles(attributes[..., 0])}")
    print(f"  raw_scale: {quantiles(scales)}")
    print(f"  raw_scale_rms: {quantiles(rms)}")
    print(f"  rms_normalized_axis: {quantiles(normalized)}")
    print(f"  max_min_axis_ratio: {quantiles(axis_ratio)}")


def ffm_segment_sort_key(path):
    try:
        return int(path.stem.split("_")[-1])
    except ValueError:
        return path.stem


def analyze_ffm_directory(path):
    paths = sorted(path.glob("segment_*.bin"), key=ffm_segment_sort_key)
    if not paths:
        raise ValueError(f"no segment_*.bin files in {path}")

    thresholds = np.asarray(
        (0.01, 0.025, 0.05, 0.075, 0.1, 0.125, 0.15, 0.2, 0.25,
         0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9),
        dtype=np.float64,
    )
    histogram_bins = 10000
    histogram = np.zeros(histogram_bins, dtype=np.int64)
    accepted_counts = np.zeros(thresholds.size, dtype=np.int64)
    accepted_at_default_per_map = []
    finite_count = 0
    invalid_count = 0

    for ffm_path in paths:
        with ffm_path.open("rb") as stream:
            header = stream.read(FFM_HEADER.size)
        if len(header) != FFM_HEADER.size:
            raise ValueError(f"truncated FFM header: {ffm_path}")
        magic, version, views, width, height, sh_dimensions = FFM_HEADER.unpack(header)
        stride = 8 + sh_dimensions
        expected = views * width * height * stride
        expected_size = FFM_HEADER.size + expected * np.dtype(np.float32).itemsize
        if (magic != b"G3FFM01\0" or version != 1 or
                ffm_path.stat().st_size != expected_size):
            raise ValueError(
                f"invalid FFM map {ffm_path}: magic={magic!r}, version={version}, "
                f"size={ffm_path.stat().st_size}, expected_size={expected_size}"
            )

        values = np.memmap(
            ffm_path,
            dtype=np.float32,
            mode="r",
            offset=FFM_HEADER.size,
            shape=(expected,),
        )
        opacity = values.reshape(-1, stride)[:, 0]
        valid = opacity[np.isfinite(opacity) & (opacity >= 0.0) & (opacity <= 1.0)]
        finite_count += valid.size
        invalid_count += opacity.size - valid.size
        histogram += np.histogram(
            valid, bins=histogram_bins, range=(0.0, 1.0))[0]
        map_counts = np.count_nonzero(valid[:, None] >= thresholds[None, :], axis=0)
        accepted_counts += map_counts
        accepted_at_default_per_map.append(map_counts[2])
        del opacity, valid, values

    cumulative = np.cumsum(histogram)
    quantile_levels = (0.0, 0.01, 0.1, 0.5, 0.9, 0.99, 1.0)
    quantile_values = []
    for level in quantile_levels:
        rank = min(finite_count - 1, int(level * max(0, finite_count - 1)))
        bin_index = int(np.searchsorted(cumulative, rank + 1))
        quantile_values.append((bin_index + 0.5) / histogram_bins)

    print(
        f"FFM DIRECTORY {path}: maps={len(paths)} valid_records={finite_count} "
        f"invalid_records={invalid_count}"
    )
    print(
        "  opacity: "
        + " ".join(
            f"p{int(level * 100):02d}={value:.6g}"
            for level, value in zip(quantile_levels, quantile_values)
        )
    )
    for threshold, count in zip(thresholds, accepted_counts):
        print(
            f"  opacity>={threshold:.3f}: {count} "
            f"({100.0 * count / finite_count:.3f}%)"
        )
    print(f"  accepted_per_map_at_0.05: {quantiles(accepted_at_default_per_map)}")


def analyze_ply(path):
    type_map = {
        "char": "i1",
        "uchar": "u1",
        "short": "<i2",
        "ushort": "<u2",
        "int": "<i4",
        "uint": "<u4",
        "float": "<f4",
        "double": "<f8",
    }
    with path.open("rb") as stream:
        if stream.readline().strip() != b"ply":
            raise ValueError(f"not a PLY file: {path}")
        if stream.readline().strip() != b"format binary_little_endian 1.0":
            raise ValueError(f"only binary little-endian PLY is supported: {path}")
        vertex_count = None
        properties = []
        in_vertex_element = False
        while True:
            line = stream.readline()
            if not line:
                raise ValueError(f"truncated PLY header: {path}")
            fields = line.decode("ascii").strip().split()
            if not fields or fields[0] == "comment":
                continue
            if fields[0] == "element":
                in_vertex_element = fields[1] == "vertex"
                if in_vertex_element:
                    vertex_count = int(fields[2])
            elif fields[0] == "property" and in_vertex_element:
                if fields[1] == "list" or fields[1] not in type_map:
                    raise ValueError(f"unsupported vertex property: {' '.join(fields)}")
                properties.append((fields[2], type_map[fields[1]]))
            elif fields[0] == "end_header":
                break
        if vertex_count is None or not properties:
            raise ValueError(f"PLY has no vertex element: {path}")
        vertices = np.fromfile(stream, dtype=np.dtype(properties), count=vertex_count)
        if vertices.size != vertex_count:
            raise ValueError(f"truncated PLY vertex data: {path}")
    scales = np.exp(
        np.stack(
            [vertices["scale_0"], vertices["scale_1"], vertices["scale_2"]],
            axis=1,
        )
    )
    opacity = 1.0 / (1.0 + np.exp(-vertices["opacity"]))
    segment_ids = vertices["segment_id"].astype(np.int64)
    unique_segments, counts = np.unique(segment_ids, return_counts=True)
    print(f"PLY {path}: gaussians={len(vertices)} segments={len(unique_segments)}")
    print(f"  scale_axis: {quantiles(scales)}")
    print(f"  scale_max_axis: {quantiles(scales.max(axis=1))}")
    print(f"  opacity: {quantiles(opacity)}")
    print(
        "  segment_counts: "
        + " ".join(f"{segment}:{count}" for segment, count in zip(unique_segments, counts))
    )


def image_metrics(render, target):
    render_float = render.astype(np.float64) / 255.0
    target_float = target.astype(np.float64) / 255.0
    mse = np.mean((render_float - target_float) ** 2)
    psnr = float("inf") if mse == 0.0 else -10.0 * np.log10(mse)
    near_white = np.all(render >= 250, axis=-1)
    target_not_white = np.any(target < 245, axis=-1)
    white_hole_ratio = np.mean(near_white & target_not_white)
    return psnr, white_hole_ratio


def analyze_render_directory(path):
    image_paths = sorted(
        path.glob("*.png"),
        key=lambda item: int(item.stem) if item.stem.isdigit() else item.stem,
    )
    if not image_paths:
        raise ValueError(f"no rendered PNG files in {path}")
    psnr_values = []
    hole_values = []
    per_frame = []
    for image_path in image_paths:
        image = np.asarray(Image.open(image_path).convert("RGB"))
        if image.shape[1] % 2 != 0:
            raise ValueError(f"expected render/target image pair: {image_path}")
        render, target = np.split(image, 2, axis=1)
        psnr, hole_ratio = image_metrics(render, target)
        psnr_values.append(psnr)
        hole_values.append(hole_ratio)
        per_frame.append((image_path.stem, psnr, hole_ratio))
    print(f"RENDERS {path}: frames={len(image_paths)}")
    print(f"  psnr: mean={np.mean(psnr_values):.6g} {quantiles(psnr_values)}")
    print(f"  white_hole_ratio: mean={np.mean(hole_values):.6g} {quantiles(hole_values)}")
    worst = sorted(per_frame, key=lambda item: item[2], reverse=True)[:5]
    print(
        "  largest_holes: "
        + " ".join(
            f"{frame}(psnr={psnr:.3f},holes={holes:.3f})"
            for frame, psnr, holes in worst
        )
    )


def parse_args():
    parser = argparse.ArgumentParser(description="Inspect RMGS intermediate and rendering artifacts")
    parser.add_argument("--ffm", type=Path, help="G3Splat dense attribute .bin")
    parser.add_argument("--ffm-dir", type=Path, help="directory of segment_*.bin FFM maps")
    parser.add_argument("--ply", type=Path, help="saved Gaussian point_cloud.ply")
    parser.add_argument("--renders", type=Path, help="directory of side-by-side rendered PNGs")
    return parser.parse_args()


def main():
    args = parse_args()
    if not any((args.ffm, args.ffm_dir, args.ply, args.renders)):
        raise SystemExit("at least one input argument is required")
    if args.ffm:
        analyze_ffm(args.ffm)
    if args.ffm_dir:
        analyze_ffm_directory(args.ffm_dir)
    if args.ply:
        analyze_ply(args.ply)
    if args.renders:
        analyze_render_directory(args.renders)


if __name__ == "__main__":
    main()

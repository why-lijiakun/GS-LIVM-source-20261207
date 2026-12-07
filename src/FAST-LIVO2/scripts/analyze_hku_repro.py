#!/usr/bin/env python3

import argparse
import json
import math
import re
from pathlib import Path

import numpy as np


def distribution(values):
    values = np.asarray(values, dtype=np.float64)
    if values.size == 0:
        return {"count": 0}
    return {
        "count": int(values.size),
        "mean": float(np.mean(values)),
        "median": float(np.median(values)),
        "p99": float(np.percentile(values, 99)),
        "max": float(np.max(values)),
    }


def trajectory_stats(trajectory):
    poses = np.atleast_2d(np.loadtxt(trajectory, dtype=np.float64))
    if poses.shape[1] != 8:
        raise ValueError(f"Expected TUM trajectory with 8 columns: {trajectory}")

    xyz = poses[:, 1:4]
    quaternion = poses[:, 4:8]
    quaternion /= np.linalg.norm(quaternion, axis=1, keepdims=True)
    translation_steps = np.linalg.norm(np.diff(xyz, axis=0), axis=1)
    quaternion_dots = np.abs(np.sum(quaternion[:-1] * quaternion[1:], axis=1))
    rotation_steps = 2.0 * np.arccos(np.clip(quaternion_dots, 0.0, 1.0))

    return poses, {
        "poses": int(poses.shape[0]),
        "duration_s": float(poses[-1, 0] - poses[0, 0]),
        "xyz_range_m": np.ptp(xyz, axis=0).tolist(),
        "path_length_m": float(np.sum(translation_steps)),
        "translation_step_m": distribution(translation_steps),
        "rotation_step_deg": distribution(np.rad2deg(rotation_steps)),
    }


def regex_distribution(text, pattern, cast=float):
    return distribution([cast(match) for match in re.findall(pattern, text)])


def log_stats(log_path):
    text = Path(log_path).read_text(encoding="utf-8", errors="replace")
    return {
        "lio_residual_m": regex_distribution(
            text, r"average residual:\s*([0-9.eE+-]+)"
        ),
        "vio_retrieved_points": regex_distribution(
            text, r"\[ VIO \] Retrieve (\d+) points", int
        ),
        "vio_appended_points": regex_distribution(
            text, r"\[ VIO \] Append (\d+) new visual map points", int
        ),
        "vio_updated_points": regex_distribution(
            text, r"\[ VIO \] Update (\d+) points", int
        ),
        "visual_sparse_map_size": regex_distribution(
            text, r"Sparse Map Size\s*\|\s*(\d+)", int
        ),
        "nan_mentions": len(re.findall(r"\bnan\b", text, flags=re.IGNORECASE)),
        "clean_rosbag_exit": "process has finished cleanly" in text,
    }


def match_by_timestamp(reference, estimate, max_delta=0.05):
    indices = np.searchsorted(estimate[:, 0], reference[:, 0])
    matches = []
    for ref_index, candidate in enumerate(indices):
        choices = [index for index in (candidate - 1, candidate) if 0 <= index < len(estimate)]
        if not choices:
            continue
        estimate_index = min(
            choices, key=lambda index: abs(estimate[index, 0] - reference[ref_index, 0])
        )
        delta = abs(estimate[estimate_index, 0] - reference[ref_index, 0])
        if delta <= max_delta:
            matches.append((ref_index, estimate_index, delta))
    return matches


def rigid_align(source, target):
    source_center = np.mean(source, axis=0)
    target_center = np.mean(target, axis=0)
    covariance = (source - source_center).T @ (target - target_center)
    u, _, vt = np.linalg.svd(covariance)
    rotation = vt.T @ u.T
    if np.linalg.det(rotation) < 0:
        vt[-1] *= -1
        rotation = vt.T @ u.T
    translation = target_center - rotation @ source_center
    return (rotation @ source.T).T + translation


def compare_trajectories(reference, estimate):
    matches = match_by_timestamp(reference, estimate)
    if len(matches) < 3:
        return {"matched_poses": len(matches)}

    reference_xyz = np.asarray([reference[i, 1:4] for i, _, _ in matches])
    estimate_xyz = np.asarray([estimate[j, 1:4] for _, j, _ in matches])
    timestamp_delta = [delta for _, _, delta in matches]
    raw_error = np.linalg.norm(reference_xyz - estimate_xyz, axis=1)
    aligned_xyz = rigid_align(estimate_xyz, reference_xyz)
    aligned_error = np.linalg.norm(reference_xyz - aligned_xyz, axis=1)
    return {
        "matched_poses": len(matches),
        "timestamp_delta_s": distribution(timestamp_delta),
        "raw_translation_error_m": distribution(raw_error),
        "rigid_aligned_translation_error_m": distribution(aligned_error),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--run",
        action="append",
        nargs=3,
        required=True,
        metavar=("NAME", "TRAJECTORY", "LOG"),
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    report = {"runs": {}, "comparisons": {}}
    trajectories = {}
    for name, trajectory, log_path in args.run:
        poses, stats = trajectory_stats(trajectory)
        trajectories[name] = poses
        report["runs"][name] = {
            "trajectory": stats,
            "log": log_stats(log_path),
        }

    names = list(trajectories)
    for index, reference_name in enumerate(names):
        for estimate_name in names[index + 1 :]:
            key = f"{reference_name}_vs_{estimate_name}"
            report["comparisons"][key] = compare_trajectories(
                trajectories[reference_name], trajectories[estimate_name]
            )

    serialized = json.dumps(report, indent=2, sort_keys=True)
    print(serialized)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(serialized + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

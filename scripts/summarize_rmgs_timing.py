#!/usr/bin/env python3
"""Summarize RMGS timing logs without confusing sensor cadence and runtime."""

from __future__ import annotations

import argparse
import json
import re
from datetime import datetime
from pathlib import Path
from statistics import fmean


ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
TIMING = re.compile(r"--> ([^:]+): ([0-9.eE+-]+) ms")
STAMP = re.compile(r"\[([0-9]+\.[0-9]+)\]")
ITER = re.compile(r"Iter:\s*([0-9]+)")
SEGMENT = re.compile(r"(?:inserted segment|queued segment)\s+([0-9]+)")


def percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, int((len(ordered) * fraction + 0.999999) - 1)))
    return ordered[index]


def read_iso(path: Path) -> datetime | None:
    if not path.exists():
        return None
    return datetime.fromisoformat(path.read_text(encoding="utf-8").strip())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    run_dir = args.run_dir
    sequence = run_dir / "Retail_Street"
    log_path = run_dir / "run_logs" / "timing_smoke.log"
    if not log_path.exists():
        log_path = run_dir / "run_logs" / "rmgs_mapping.log"

    timings: dict[str, list[float]] = {}
    event_stamps: list[float] = []
    iteration_ids: list[int] = []
    segment_ids: list[int] = []
    timing_line_count = 0
    for raw_line in log_path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = ANSI.sub("", raw_line)
        timing = TIMING.search(line)
        if timing:
            timing_line_count += 1
            timings.setdefault(timing.group(1), []).append(float(timing.group(2)))
        stamp = STAMP.search(line)
        if stamp and (ITER.search(line) or SEGMENT.search(line)):
            event_stamps.append(float(stamp.group(1)))
            iteration = ITER.search(line)
            segment = SEGMENT.search(line)
            if iteration:
                iteration_ids.append(int(iteration.group(1)))
            if segment:
                segment_ids.append(int(segment.group(1)))

    log_time = None
    log_time_path = sequence / "log_time.txt"
    if log_time_path.exists():
        lines = log_time_path.read_text(encoding="utf-8", errors="replace").splitlines()
        if lines:
            log_time = float(lines[0])

    start = read_iso(run_dir / "run_metadata" / "start_time.txt")
    end = read_iso(run_dir / "run_metadata" / "end_time.txt")
    output = {
        "log_path": str(log_path),
        "sensor_interval_or_duration_per_camera_ms": None if log_time is None else log_time * 1000.0,
        "sensor_interval_or_duration_per_camera_note": "This is duration / camera_count from common::Timer::DumpIntoFile, not paper RTF.",
        "wrapper_wall_seconds": None if start is None or end is None else (end - start).total_seconds(),
        "wrapper_wall_note": "Includes launch, input replay, post-input optimization, idle shutdown, and export.",
        "timing_line_count": timing_line_count,
        "timing_sum_ms": sum(sum(values) for values in timings.values()),
        "paper_rtf_note": "Paper RTF is total optimization runtime / input sensor stream duration. This report exposes component sums; wrapper wall time is not paper RTF.",
        "timings_ms": {},
        "events": len(event_stamps),
        "iteration_min": min(iteration_ids) if iteration_ids else None,
        "iteration_max": max(iteration_ids) if iteration_ids else None,
        "segment_min": min(segment_ids) if segment_ids else None,
        "segment_max": max(segment_ids) if segment_ids else None,
        "event_timestamp_max_gap_seconds": None,
        "event_timestamp_gaps_over_10_seconds": None,
    }
    for name, values in sorted(timings.items()):
        output["timings_ms"][name] = {
            "count": len(values),
            "mean": fmean(values),
            "p50": percentile(values, 0.50),
            "p95": percentile(values, 0.95),
            "max": max(values),
        }
    if len(event_stamps) > 1:
        gaps = [event_stamps[index] - event_stamps[index - 1] for index in range(1, len(event_stamps))]
        output["event_timestamp_max_gap_seconds"] = max(gaps)
        output["event_timestamp_gaps_over_10_seconds"] = sum(gap > 10.0 for gap in gaps)

    gpu_samples = run_dir / "run_metadata" / "gpu_samples.csv"
    if gpu_samples.exists():
        lines = [line for line in gpu_samples.read_text(encoding="utf-8", errors="replace").splitlines() if line.strip()]
        output["gpu_sample_count"] = max(0, len(lines) - 1 if lines and lines[0].startswith("host_timestamp,") else len(lines))
        output["gpu_samples_path"] = str(gpu_samples)

    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
import argparse
import csv
import math
import re
import shutil
from pathlib import Path

import cv2
import numpy as np


def psnr(image, target):
    a = image.astype(np.float32) / 255.0
    b = target.astype(np.float32) / 255.0
    mse = float(np.mean((a - b) ** 2))
    return 10.0 * math.log10(1.0 / max(mse, 1e-12))


def read_segment(meta_path):
    text = meta_path.read_text()
    match = re.search(r'^segment_id=(\d+)$', text, re.MULTILINE)
    if not match:
        raise RuntimeError(f'missing segment_id in {meta_path}')
    return int(match.group(1))


def bake_policy(source_ply, output_ply, prefix_margin, selected):
    source_ply = Path(source_ply)
    output_ply = Path(output_ply)
    output_ply.parent.mkdir(parents=True, exist_ok=True)
    with source_ply.open('rb') as src:
        header = []
        while True:
            line = src.readline()
            if not line:
                raise RuntimeError(f'PLY header ended unexpectedly: {source_ply}')
            text = line.decode('ascii').rstrip('\n')
            if text == 'end_header':
                break
            if not text.startswith('comment rmgs_selective_prefix_'):
                header.append(text)
        payload_offset = src.tell()
        with output_ply.open('wb') as dst:
            for text in header:
                dst.write((text + '\n').encode('ascii'))
            dst.write(f'comment rmgs_selective_prefix_margin {prefix_margin}\n'.encode('ascii'))
            joined = ','.join(str(x) for x in selected)
            dst.write(f'comment rmgs_selective_prefix_segments {joined}\n'.encode('ascii'))
            dst.write(b'end_header\n')
            src.seek(payload_offset)
            shutil.copyfileobj(src, dst, length=8 * 1024 * 1024)


def main():
    parser = argparse.ArgumentParser(
        description='Build a training-only selective prefix routing policy.')
    parser.add_argument('--full-render-dir', required=True)
    parser.add_argument('--prefix-render-dir', required=True)
    parser.add_argument('--supervision-dir', required=True)
    parser.add_argument('--output-segments', required=True)
    parser.add_argument('--stats-out', required=True)
    parser.add_argument('--prefix-margin', type=int, default=6)
    parser.add_argument('--multi-min-mean-db', type=float, default=0.1)
    parser.add_argument('--multi-min-frame-db', type=float, default=0.0)
    parser.add_argument('--single-min-db', type=float, default=0.5)
    parser.add_argument('--source-ply')
    parser.add_argument('--output-ply')
    args = parser.parse_args()

    if (args.source_ply is None) != (args.output_ply is None):
        parser.error('--source-ply and --output-ply must be supplied together')

    full_dir = Path(args.full_render_dir)
    prefix_dir = Path(args.prefix_render_dir)
    supervision = Path(args.supervision_dir)
    per_segment = {}

    frames = sorted(full_dir.glob('*.png'), key=lambda p: int(p.stem))
    for full_path in frames:
        frame = int(full_path.stem)
        prefix_path = prefix_dir / f'{frame}.png'
        meta_path = supervision / f'{frame}_meta.txt'
        gt_path = supervision / f'{frame}_rgb.png'
        if not (prefix_path.exists() and meta_path.exists() and gt_path.exists()):
            continue
        full = cv2.imread(str(full_path), cv2.IMREAD_COLOR)
        prefix = cv2.imread(str(prefix_path), cv2.IMREAD_COLOR)
        target = cv2.imread(str(gt_path), cv2.IMREAD_COLOR)
        if full is None or prefix is None or target is None:
            continue
        segment = read_segment(meta_path)
        gain = psnr(prefix, target) - psnr(full, target)
        per_segment.setdefault(segment, []).append(gain)

    rows = []
    selected = []
    for segment in sorted(per_segment):
        values = np.asarray(per_segment[segment], dtype=np.float64)
        n = int(values.size)
        mean_gain = float(values.mean())
        min_gain = float(values.min())
        max_gain = float(values.max())
        median_gain = float(np.median(values))
        positive_fraction = float(np.mean(values > 0.0))
        if n >= 2:
            accept = mean_gain > args.multi_min_mean_db and min_gain > args.multi_min_frame_db
        else:
            accept = mean_gain > args.single_min_db
        if accept:
            selected.append(segment)
        rows.append({
            'segment': segment,
            'n': n,
            'mean_gain_db': mean_gain,
            'median_gain_db': median_gain,
            'min_gain_db': min_gain,
            'max_gain_db': max_gain,
            'positive_fraction': positive_fraction,
            'selected': int(accept),
        })

    stats_out = Path(args.stats_out)
    stats_out.parent.mkdir(parents=True, exist_ok=True)
    with stats_out.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    segments_out = Path(args.output_segments)
    segments_out.parent.mkdir(parents=True, exist_ok=True)
    segments_out.write_text(''.join(f'{segment}\n' for segment in selected))

    if args.source_ply:
        bake_policy(args.source_ply, args.output_ply, args.prefix_margin, selected)

    print(f'frames={sum(len(v) for v in per_segment.values())}')
    print(f'segments={len(rows)} selected={len(selected)} prefix_margin={args.prefix_margin}')
    print('selected_segments=' + ','.join(str(x) for x in selected))
    if args.output_ply:
        print(f'policy_ply={args.output_ply}')


if __name__ == '__main__':
    main()

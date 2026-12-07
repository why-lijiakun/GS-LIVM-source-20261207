#!/usr/bin/env python3
"""Create a viewer-friendly RMGS PLY without changing the render/eval map.

The output keeps the same Gaussian schema but can drop nearly invisible splats
and clamp display-only scales / anisotropy.  Never use this cleaned PLY for the
formal rendering metrics; the original point_cloud.ply remains authoritative.
"""
import argparse, math, os, re
import numpy as np


def parse_ply(path):
    header = []
    props = []
    vertex_count = None
    with open(path, 'rb') as f:
        while True:
            line = f.readline()
            if not line:
                raise RuntimeError('unexpected EOF before end_header')
            text = line.decode('ascii').rstrip('\n')
            header.append(text)
            if text.startswith('format ') and text != 'format binary_little_endian 1.0':
                raise RuntimeError('only binary_little_endian PLY is supported')
            if text.startswith('element vertex '):
                vertex_count = int(text.split()[-1])
            if text.startswith('property '):
                tok = text.split()
                if len(tok) != 3 or tok[1] != 'float':
                    raise RuntimeError('RMGS viewer exporter expects scalar float properties')
                props.append(tok[2])
            if text == 'end_header':
                offset = f.tell()
                break
    if vertex_count is None:
        raise RuntimeError('missing vertex element')
    return header, props, vertex_count, offset


def sigmoid(x):
    x = np.clip(x, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-x))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('input')
    ap.add_argument('output')
    ap.add_argument('--min-opacity', type=float, default=0.03,
                    help='drop splats below this sigmoid opacity; default 0.03')
    ap.add_argument('--max-display-scale', type=float, default=0.12,
                    help='clamp each Gaussian axis to this many metres; default 0.12')
    ap.add_argument('--max-display-anisotropy', type=float, default=250.0,
                    help='raise tiny axes so max/min does not exceed this; default 250')
    ap.add_argument('--chunk', type=int, default=100000)
    args = ap.parse_args()

    header, props, n, offset = parse_ply(args.input)
    needed = ['opacity', 'scale_0', 'scale_1', 'scale_2']
    for name in needed:
        if name not in props:
            raise RuntimeError(f'missing property {name}')
    op_i = props.index('opacity')
    scale_i = [props.index('scale_0'), props.index('scale_1'), props.index('scale_2')]
    width = len(props)
    expected = offset + n * width * 4
    actual = os.path.getsize(args.input)
    if actual != expected:
        raise RuntimeError(f'unexpected PLY size: expected {expected}, got {actual}')

    src = np.memmap(args.input, dtype='<f4', mode='r', offset=offset, shape=(n, width))
    keep = np.empty(n, dtype=np.bool_)
    for lo in range(0, n, args.chunk):
        hi = min(n, lo + args.chunk)
        keep[lo:hi] = sigmoid(src[lo:hi, op_i]) >= args.min_opacity
    kept = int(keep.sum())

    out_header = []
    for line in header:
        if line.startswith('element vertex '):
            line = f'element vertex {kept}'
        out_header.append(line)
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, 'wb') as f:
        f.write(('\n'.join(out_header) + '\n').encode('ascii'))
        for lo in range(0, n, args.chunk):
            hi = min(n, lo + args.chunk)
            local = keep[lo:hi]
            if not local.any():
                continue
            rows = np.array(src[lo:hi][local], copy=True)
            logs = rows[:, scale_i]
            scales = np.exp(np.clip(logs, -30.0, 30.0))
            if args.max_display_scale > 0:
                scales = np.minimum(scales, args.max_display_scale)
            if args.max_display_anisotropy > 1:
                mx = scales.max(axis=1, keepdims=True)
                floor = mx / args.max_display_anisotropy
                scales = np.maximum(scales, floor)
            rows[:, scale_i] = np.log(np.maximum(scales, 1e-9))
            f.write(rows.astype('<f4', copy=False).tobytes(order='C'))

    print(f'input_vertices={n}')
    print(f'output_vertices={kept}')
    print(f'removed={n-kept} ({(n-kept)/max(n,1)*100:.3f}%)')
    print(f'output={args.output}')
    print('NOTE: viewer-only PLY; keep the original PLY for formal rendering/evaluation.')


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""Report RMGS Gaussian retention/shape statistics per segment."""
import argparse, os, re
import numpy as np


def header(path):
    names=[]; n=None
    with open(path,'rb') as f:
        while True:
            b=f.readline()
            if not b: raise RuntimeError('bad PLY')
            s=b.decode('ascii').strip()
            if s.startswith('element vertex '): n=int(s.split()[-1])
            elif s.startswith('property float '): names.append(s.split()[-1])
            elif s=='end_header': return names,n,f.tell()


def load(path):
    names,n,off=header(path)
    a=np.memmap(path,dtype='<f4',mode='r',offset=off,shape=(n,len(names)))
    return names,a


def stats(path):
    names,a=load(path)
    idx={x:i for i,x in enumerate(names)}
    seg=np.rint(a[:,idx['segment_id']]).astype(np.int64)
    opl=a[:,idx['opacity']]
    op=1/(1+np.exp(-np.clip(opl,-30,30)))
    logs=a[:,[idx['scale_0'],idx['scale_1'],idx['scale_2']]]
    sc=np.exp(np.clip(logs,-30,30)); mx=sc.max(1); mn=sc.min(1); an=mx/np.maximum(mn,1e-12)
    out={}
    for s in np.unique(seg):
        m=seg==s
        if s<0: continue
        out[int(s)]={
          'n':int(m.sum()), 'opacity_mean':float(op[m].mean()),
          'opacity_lt_005':float((op[m]<.05).mean()),
          'max_scale_p50':float(np.median(mx[m])),
          'max_scale_p95':float(np.quantile(mx[m],.95)),
          'anisotropy_p50':float(np.median(an[m])),
          'anisotropy_p95':float(np.quantile(an[m],.95)),
        }
    return out


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('ply'); ap.add_argument('--reference')
    args=ap.parse_args(); cur=stats(args.ply); ref=stats(args.reference) if args.reference else None
    print('segment,count,retention,opacity_mean,op_lt_005,maxscale_p50,maxscale_p95,aniso_p50,aniso_p95')
    for s in sorted(cur):
        x=cur[s]; ret=''
        if ref and s in ref: ret=f"{x['n']/max(ref[s]['n'],1):.4f}"
        print(f"{s},{x['n']},{ret},{x['opacity_mean']:.5f},{x['opacity_lt_005']:.5f},{x['max_scale_p50']:.6g},{x['max_scale_p95']:.6g},{x['anisotropy_p50']:.6g},{x['anisotropy_p95']:.6g}")

if __name__=='__main__': main()

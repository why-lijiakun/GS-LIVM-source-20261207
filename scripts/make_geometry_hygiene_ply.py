#!/usr/bin/env python3
import argparse, os, numpy as np

def parse(path):
    header=[]; props=[]; n=None
    with open(path,'rb') as f:
        while True:
            b=f.readline()
            if not b: raise RuntimeError('EOF before end_header')
            s=b.decode('ascii').rstrip('\n'); header.append(s)
            if s.startswith('element vertex '): n=int(s.split()[-1])
            elif s.startswith('property float '): props.append(s.split()[-1])
            elif s=='end_header': return header,props,n,f.tell()

def sigmoid(x):
    x=np.clip(x,-30,30); return 1/(1+np.exp(-x))

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('input'); ap.add_argument('output')
    ap.add_argument('--min-opacity',type=float,default=0.0)
    ap.add_argument('--max-scale',type=float,default=0.0,help='clamp every scale axis to this metric size; 0 disables')
    ap.add_argument('--weak-large-opacity',type=float,default=0.0)
    ap.add_argument('--weak-large-scale',type=float,default=0.0)
    ap.add_argument('--chunk',type=int,default=100000)
    args=ap.parse_args()
    header,props,n,off=parse(args.input); w=len(props); ix={k:i for i,k in enumerate(props)}
    need=['opacity','scale_0','scale_1','scale_2']
    for k in need:
        if k not in ix: raise RuntimeError('missing '+k)
    A=np.memmap(args.input,dtype='<f4',mode='r',offset=off,shape=(n,w)); si=[ix['scale_0'],ix['scale_1'],ix['scale_2']]
    keep=np.ones(n,dtype=np.bool_); removed_low=removed_weak=0
    for lo in range(0,n,args.chunk):
        hi=min(n,lo+args.chunk); rows=A[lo:hi]; op=sigmoid(rows[:,ix['opacity']]); scales=np.exp(np.clip(rows[:,si],-30,30)); mx=scales.max(1)
        k=np.ones(hi-lo,dtype=np.bool_)
        if args.min_opacity>0:
            bad=op<args.min_opacity; removed_low += int(bad.sum()); k &= ~bad
        if args.weak_large_opacity>0 and args.weak_large_scale>0:
            bad=(op<args.weak_large_opacity)&(mx>args.weak_large_scale); removed_weak += int((bad & k).sum()); k &= ~bad
        keep[lo:hi]=k
    kept=int(keep.sum()); outhead=[f'element vertex {kept}' if s.startswith('element vertex ') else s for s in header]
    os.makedirs(os.path.dirname(os.path.abspath(args.output)),exist_ok=True)
    with open(args.output,'wb') as f:
        f.write(('\n'.join(outhead)+'\n').encode('ascii'))
        for lo in range(0,n,args.chunk):
            hi=min(n,lo+args.chunk); local=keep[lo:hi]
            if not local.any(): continue
            rows=np.array(A[lo:hi][local],copy=True)
            if args.max_scale>0:
                scales=np.exp(np.clip(rows[:,si],-30,30)); scales=np.minimum(scales,args.max_scale); rows[:,si]=np.log(np.maximum(scales,1e-9))
            f.write(rows.astype('<f4',copy=False).tobytes())
    print('input',n);print('kept',kept);print('removed',n-kept);print('removed_low_candidates',removed_low);print('removed_weak_after_low',removed_weak);print('max_scale',args.max_scale);print('output',args.output)
if __name__=='__main__': main()

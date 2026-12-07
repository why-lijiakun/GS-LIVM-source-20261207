#!/usr/bin/env python3
import argparse, os
import numpy as np

def parse_ply(p):
    header=[];props=[];n=0
    with open(p,'rb') as f:
        while True:
            b=f.readline()
            if not b:raise RuntimeError('EOF')
            s=b.decode('ascii').rstrip('\n');header.append(s)
            if s.startswith('element vertex '):n=int(s.split()[-1])
            elif s.startswith('property float '):props.append(s.split()[-1])
            elif s=='end_header':return header,props,n,f.tell()

def main():
    ap=argparse.ArgumentParser();ap.add_argument('ply');ap.add_argument('evidence');ap.add_argument('output')
    ap.add_argument('--mode',choices=['conservative','strict-union','free-any','moderate'],default='strict-union')
    ap.add_argument('--segments',default='')
    args=ap.parse_args()
    h,props,n,off=parse_ply(args.ply);A=np.memmap(args.ply,dtype='<f4',mode='r',offset=off,shape=(n,len(props)));ix={k:i for i,k in enumerate(props)};seg=np.rint(A[:,ix['segment_id']]).astype(np.int32)
    z=np.load(args.evidence);d=z['surface_dist'];f=z['free_hits'];r=z['free_ratio'];op=z['opacity'];mx=z['max_scale'];an=z['anisotropy']
    if args.mode=='conservative':remove=(f>=2)&(r>=.67)&(d>.12)&(op<.15)
    elif args.mode=='strict-union':remove=(f>=2)&(r>=.67)&(d>.12)&((op<.25)|(mx>.10)|(an>50))
    elif args.mode=='free-any':remove=(f>=2)&(r>=.67)&(d>.12)
    else:remove=((f>=2)&(r>=.5)&(d>.10)&((op<.35)|(mx>.08)|(an>30)))|((op<.02)&(d>.15))
    if args.segments:
        allowed=np.array([int(x) for x in args.segments.split(',') if x.strip()],np.int32);remove &= np.isin(seg,allowed)
    keep=~remove;outn=int(keep.sum());hout=[('element vertex '+str(outn)) if x.startswith('element vertex ') else x for x in h]
    with open(args.output,'wb') as fobj:
        fobj.write(('\n'.join(hout)+'\n').encode('ascii'));chunk=100000
        for lo in range(0,n,chunk):
            hi=min(n,lo+chunk);m=keep[lo:hi]
            if m.any():fobj.write(np.asarray(A[lo:hi][m],dtype='<f4').tobytes())
    print('mode',args.mode,'input',n,'removed',int(remove.sum()),'remaining',outn,'removed_pct',100*float(remove.mean()),'segments_touched',len(np.unique(seg[remove])),'output_MB',os.path.getsize(args.output)/1e6)
    if remove.any():
        vals=[]
        for s in np.unique(seg[remove]):vals.append((int(np.sum(remove&(seg==s))),int(s)))
        print('top_segments',sorted(vals,reverse=True)[:25])
if __name__=='__main__':main()

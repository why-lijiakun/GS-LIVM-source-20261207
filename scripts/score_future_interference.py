#!/usr/bin/env python3
"""Score later-segment Gaussians using TRAINING RGB evidence only.

For a training camera, compare ordinary global rendering with the causal
prefix render (segment <= camera_segment + margin).  Positive per-pixel error
advantage means the causal route is closer to the training RGB and therefore
later Gaussians projected there are evidence of harmful future contamination.
Negative advantage is retained as counter-evidence because later Gaussians can
also be useful.  No held-out/test image or pose is read.
"""
import argparse, os, re, glob
from pathlib import Path
import cv2
import numpy as np


def parse_ply(path):
    props=[]; n=0
    with open(path,'rb') as f:
        while True:
            line=f.readline()
            if not line: raise RuntimeError('EOF before end_header')
            s=line.decode('ascii').strip()
            if s.startswith('element vertex '): n=int(s.split()[-1])
            elif s.startswith('property float '): props.append(s.split()[-1])
            elif s=='end_header': return props,n,f.tell()


def meta(path):
    v={}
    for line in Path(path).read_text().splitlines():
        if '=' in line:
            k,x=line.split('=',1); v[k]=x
    R=np.array([[float(v[f'pose_{r}{c}']) for c in range(3)] for r in range(3)],np.float32)
    t=np.array([float(v[f'pose_{r}3']) for r in range(3)],np.float32)
    return dict(segment=int(v['segment_id']),R=R,t=t,fx=float(v['fx']),fy=float(v['fy']),cx=float(v['cx']),cy=float(v['cy']),W=int(v['width']),H=int(v['height']))


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--ply',required=True)
    ap.add_argument('--supervision-dir',required=True)
    ap.add_argument('--global-render-dir',required=True)
    ap.add_argument('--route-render-dir',required=True)
    ap.add_argument('--output',required=True)
    ap.add_argument('--prefix-margin',type=int,default=6)
    ap.add_argument('--blur-sigma',type=float,default=3.0)
    ap.add_argument('--pixel-epsilon',type=float,default=2e-4,help='ignore tiny MSE advantages')
    ap.add_argument('--chunk',type=int,default=250000)
    args=ap.parse_args()

    props,n,off=parse_ply(args.ply); ix={k:i for i,k in enumerate(props)}
    A=np.memmap(args.ply,dtype='<f4',mode='r',offset=off,shape=(n,len(props)))
    xyz=np.asarray(A[:,[ix['x'],ix['y'],ix['z']]],np.float32)
    seg=np.rint(np.asarray(A[:,ix['segment_id']],np.float32)).astype(np.int32)
    if np.any(seg[1:] < seg[:-1]):
        raise RuntimeError('PLY segment_id is not monotonic; suffix routing assumption invalid')
    alpha=(1/(1+np.exp(-np.clip(np.asarray(A[:,ix['opacity']],np.float32),-30,30)))).astype(np.float32)
    scales=np.exp(np.clip(np.asarray(A[:,[ix['scale_0'],ix['scale_1'],ix['scale_2']]],np.float32),-30,30))
    max_scale=scales.max(1).astype(np.float32)
    del A, scales

    harm=np.zeros(n,np.float32); helpv=np.zeros(n,np.float32)
    evidence=np.zeros(n,np.uint16); harmful_views=np.zeros(n,np.uint16); helpful_views=np.zeros(n,np.uint16)
    processed=[]; global_better_pixels=route_better_pixels=0; total_pixels=0

    render_files=sorted(Path(args.global_render_dir).glob('*.png'), key=lambda p:int(p.stem))
    for ci,gp in enumerate(render_files):
        stem=gp.stem
        rp=Path(args.route_render_dir)/(stem+'.png')
        mp=Path(args.supervision_dir)/(stem+'_meta.txt')
        tp=Path(args.supervision_dir)/(stem+'_rgb.png')
        if not (rp.exists() and mp.exists() and tp.exists()):
            continue
        m=meta(mp)
        g=cv2.imread(str(gp),cv2.IMREAD_COLOR); r=cv2.imread(str(rp),cv2.IMREAD_COLOR); gt=cv2.imread(str(tp),cv2.IMREAD_COLOR)
        if g is None or r is None or gt is None: continue
        gf=g.astype(np.float32)/255.; rf=r.astype(np.float32)/255.; tf=gt.astype(np.float32)/255.
        adv=np.mean((gf-tf)**2-(rf-tf)**2,axis=2)  # >0 route better, <0 global better
        if args.blur_sigma>0: adv=cv2.GaussianBlur(adv,(0,0),args.blur_sigma)
        route_better_pixels += int(np.sum(adv>args.pixel_epsilon)); global_better_pixels += int(np.sum(adv<-args.pixel_epsilon)); total_pixels += adv.size

        first=int(np.searchsorted(seg,m['segment']+args.prefix_margin+1,side='left'))
        if first>=n: continue
        for lo in range(first,n,args.chunk):
            hi=min(n,lo+args.chunk); pts=xyz[lo:hi]
            pc=(pts-m['t'])@m['R']; z=pc[:,2]
            good=z>0.05
            if not np.any(good): continue
            den=np.maximum(z,1e-5); u=m['fx']*pc[:,0]/den+m['cx']; v=m['fy']*pc[:,1]/den+m['cy']
            ui=np.rint(u).astype(np.int32); vi=np.rint(v).astype(np.int32)
            good &= (ui>=0)&(ui<m['W'])&(vi>=0)&(vi<m['H'])
            ids=np.where(good)[0]
            if not len(ids): continue
            vals=adv[vi[ids],ui[ids]]
            # Use projected footprint as a bounded influence prior. Very large splats
            # get more weight but cannot dominate a score by radius alone.
            rpx=3.0*m['fx']*max_scale[lo+ids]/den[ids]
            w=alpha[lo+ids]*np.clip(np.sqrt(np.maximum(rpx,0.25)),0.5,4.0)
            pos=vals>args.pixel_epsilon; neg=vals<-args.pixel_epsilon
            gi=lo+ids
            if np.any(pos):
                pgi=gi[pos]; np.add.at(harm,pgi,vals[pos]*w[pos]); np.add.at(harmful_views,pgi,1)
            if np.any(neg):
                ngi=gi[neg]; np.add.at(helpv,ngi,(-vals[neg])*w[neg]); np.add.at(helpful_views,ngi,1)
            active=pos|neg
            if np.any(active): np.add.at(evidence,gi[active],1)
        processed.append(int(stem))
        if (ci+1)%20==0:
            print(f'camera {ci+1}/{len(render_files)} frame={stem} seg={m["segment"]} suffix={n-first}',flush=True)

    ratio=harm/(harm+helpv+1e-12)
    out=Path(args.output); out.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(out,harm=harm,help=helpv,ratio=ratio,evidence=evidence,harmful_views=harmful_views,helpful_views=helpful_views,segment=seg,processed_frames=np.array(processed,np.int32),source=np.array(['TRAINING_ONLY']))
    active=evidence>0
    print('gaussians',n,'processed_cameras',len(processed),'active',int(active.sum()))
    if active.any():
        print('ratio active q',np.quantile(ratio[active],[0,.1,.25,.5,.75,.9,.95,.99,1]).tolist())
        print('harm active q',np.quantile(harm[active],[0,.5,.9,.95,.99,1]).tolist())
        print('evidence active q',np.quantile(evidence[active],[0,.5,.9,.95,.99,1]).tolist())
    print('pixel fractions route_better/global_better',route_better_pixels/max(total_pixels,1),global_better_pixels/max(total_pixels,1))

if __name__=='__main__': main()

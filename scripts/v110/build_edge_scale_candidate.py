#!/usr/bin/env python3
import argparse, math, re, shutil
from pathlib import Path
import cv2
import numpy as np

def load_ply(path):
    props=[]; n=0
    with open(path,'rb') as f:
        while True:
            line=f.readline().decode('ascii').strip()
            if line.startswith('element vertex '): n=int(line.split()[-1])
            elif line.startswith('property float '): props.append(line.split()[-1])
            elif line=='end_header': off=f.tell(); break
    arr=np.memmap(path,dtype='<f4',mode='r',offset=off,shape=(n,len(props)))
    return props,off,arr

def meta(path):
    d={}
    for line in path.read_text().splitlines():
        if '=' in line:
            k,v=line.split('=',1);d[k]=v
    M=np.eye(4,dtype=np.float64)
    for i in range(4):
        for j in range(4): M[i,j]=float(d[f'pose_{i}{j}'])
    return dict(frame=int(d['frame_index']),seg=int(d['segment_id']),w=int(d['width']),h=int(d['height']),
                fx=float(d['fx']),fy=float(d['fy']),cx=float(d['cx']),cy=float(d['cy']),T=M)

def project(xyz, m):
    R=m['T'][:3,:3]; t=m['T'][:3,3]
    pc=(xyz-t)@R
    z=pc[:,2]
    ok=z>1e-3
    u=m['fx']*pc[:,0]/np.maximum(z,1e-9)+m['cx']
    v=m['fy']*pc[:,1]/np.maximum(z,1e-9)+m['cy']
    ok &= (u>=0)&(v>=0)&(u<m['w'])&(v<m['h'])
    return u,v,z,ok

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--source-ply',required=True);ap.add_argument('--supervision-dir',required=True);ap.add_argument('--output-ply',required=True)
    ap.add_argument('--segment-radius',type=int,default=1);ap.add_argument('--edge-percentile',type=float,default=90.0)
    ap.add_argument('--min-scale',type=float,default=0.05);ap.add_argument('--shrink',type=float,default=0.8)
    ap.add_argument('--depth-rel-tol',type=float,default=0.015);ap.add_argument('--depth-abs-tol',type=float,default=0.05)
    ap.add_argument('--max-frames-per-segment',type=int,default=3);ap.add_argument('--stats-output')
    args=ap.parse_args()
    source=Path(args.source_ply); sup=Path(args.supervision_dir); out=Path(args.output_ply)
    props,off,A=load_ply(source); ix={k:i for i,k in enumerate(props)}
    xyz=np.asarray(A[:,[ix['x'],ix['y'],ix['z']]],dtype=np.float64)
    seg=np.rint(np.asarray(A[:,ix['segment_id']])).astype(np.int32)
    scales=np.exp(np.asarray(A[:,[ix['scale_0'],ix['scale_1'],ix['scale_2']]],dtype=np.float64)); maxscale=scales.max(1)
    seen=np.zeros(len(seg),np.uint16); edge=np.zeros(len(seg),np.uint16); grad_sum=np.zeros(len(seg),np.float32)
    frames=[]
    for p in sup.glob('*_meta.txt'):
        try: frames.append((meta(p),p))
        except Exception: pass
    byseg={}
    for m,p in frames: byseg.setdefault(m['seg'],[]).append((m,p))
    unique=sorted(np.unique(seg).tolist())
    for si,s in enumerate(unique):
        target=np.flatnonzero(seg==s)
        if target.size==0: continue
        cand=[]
        for ds in range(args.segment_radius+1):
            for ss in ([s] if ds==0 else [s-ds,s+ds]):
                cand.extend(byseg.get(ss,[]))
        cand=sorted(cand,key=lambda mp:(abs(mp[0]['seg']-s),mp[0]['frame']))[:args.max_frames_per_segment]
        # local z-buffer uses nearby-segment centers, not heldout data
        local=np.flatnonzero((seg>=s-args.segment_radius)&(seg<=s+args.segment_radius))
        for m,mp in cand:
            imgp=sup/f"{m['frame']}_rgb.png"; img=cv2.imread(str(imgp),cv2.IMREAD_GRAYSCALE)
            if img is None: continue
            g=cv2.magnitude(cv2.Sobel(img.astype(np.float32)/255.,cv2.CV_32F,1,0,ksize=3),cv2.Sobel(img.astype(np.float32)/255.,cv2.CV_32F,0,1,ksize=3))
            thr=float(np.percentile(g,args.edge_percentile))
            ul,vl,zl,okl=project(xyz[local],m); validl=np.flatnonzero(okl)
            zbuf=np.full(m['h']*m['w'],np.inf,np.float32)
            if validl.size:
                pix=(np.floor(vl[validl]).astype(np.int64)*m['w']+np.floor(ul[validl]).astype(np.int64))
                np.minimum.at(zbuf,pix,zl[validl].astype(np.float32))
            u,v,z,ok=project(xyz[target],m); vi=np.flatnonzero(ok)
            if not vi.size: continue
            px=np.floor(u[vi]).astype(np.int64); py=np.floor(v[vi]).astype(np.int64); pix=py*m['w']+px
            front=z[vi] <= zbuf[pix] + np.maximum(args.depth_abs_tol,args.depth_rel_tol*zbuf[pix])
            vi=vi[front]; px=px[front]; py=py[front]
            if not vi.size: continue
            gi=target[vi]; gv=g[py,px]
            seen[gi]+=1; grad_sum[gi]+=gv
            edge[gi]+=(gv>=thr).astype(np.uint16)
        if si%20==0: print(f'segment {s}: target={target.size} cameras={len(cand)}')
    ratio=edge.astype(np.float32)/np.maximum(seen,1)
    # Require edge evidence in >= half of observations, plus a genuinely large splat.
    mask=(seen>0)&(ratio>=0.5)&(maxscale>=args.min_scale)
    print('observed',int((seen>0).sum()),'edge_observed',int((edge>0).sum()),'shrink',int(mask.sum()),'fraction',float(mask.mean()))
    print('candidate scale p50/p90/p99',np.quantile(maxscale[mask],[.5,.9,.99]).tolist() if mask.any() else [])
    raw=bytearray(source.read_bytes())
    B=np.frombuffer(raw,dtype='<f4',offset=off,count=len(seg)*len(props)).reshape(len(seg),len(props))
    delta=math.log(args.shrink)
    for k in ['scale_0','scale_1','scale_2']: B[mask,ix[k]]+=delta
    # Add provenance comments without touching payload layout would require header shift; keep exact header for renderer compatibility.
    out.parent.mkdir(parents=True,exist_ok=True); out.write_bytes(raw)
    if args.stats_output:
        np.savez_compressed(args.stats_output,seen=seen,edge_hits=edge,edge_ratio=ratio,gradient_sum=grad_sum,mask=mask,max_scale=maxscale,segment_id=seg)

if __name__=='__main__': main()

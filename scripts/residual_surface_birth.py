#!/usr/bin/env python3
import argparse, os, re, math
from pathlib import Path
import cv2, numpy as np
C0=0.28209479177387814

def parse_ply(p):
    header=[];props=[];n=0
    with open(p,'rb') as f:
        while True:
            b=f.readline()
            if not b: raise RuntimeError('EOF')
            s=b.decode('ascii').rstrip('\n');header.append(s)
            if s.startswith('element vertex '): n=int(s.split()[-1])
            elif s.startswith('property float '): props.append(s.split()[-1])
            elif s=='end_header': return header,props,n,f.tell()

def load_meta(p):
    d={}
    for line in Path(p).read_text().splitlines():
        if '=' in line:
            k,v=line.split('=',1);d[k]=v
    R=np.array([[float(d[f'pose_{r}{c}']) for c in range(3)] for r in range(3)],np.float32)
    t=np.array([float(d[f'pose_{r}3']) for r in range(3)],np.float32)
    return int(d['frame_index']),int(d['segment_id']),int(d['width']),int(d['height']),float(d['fx']),float(d['fy']),float(d['cx']),float(d['cy']),R,t

def sigmoid(x): return 1/(1+np.exp(-np.clip(x,-30,30)))
def logit(x):
    x=np.clip(x,1e-5,1-1e-5);return np.log(x/(1-x))

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('ply');ap.add_argument('supervision');ap.add_argument('render_dir');ap.add_argument('output')
    ap.add_argument('--segment-radius',type=int,default=2)
    ap.add_argument('--grid',type=int,default=8)
    ap.add_argument('--residual-threshold',type=float,default=0.012)
    ap.add_argument('--max-parent-px',type=float,default=10.0)
    ap.add_argument('--max-shift-m',type=float,default=0.10)
    ap.add_argument('--max-per-camera',type=int,default=700)
    ap.add_argument('--voxel',type=float,default=0.025)
    ap.add_argument('--min-camera-support',type=int,default=2)
    ap.add_argument('--alpha',type=float,default=0.30)
    ap.add_argument('--pixel-scale',type=float,default=1.8)
    args=ap.parse_args()
    header,props,n,off=parse_ply(args.ply);ix={k:i for i,k in enumerate(props)};w=len(props)
    A=np.memmap(args.ply,dtype='<f4',mode='r',offset=off,shape=(n,w))
    xyz=np.asarray(A[:,[ix['x'],ix['y'],ix['z']]],np.float32)
    seg=np.rint(np.asarray(A[:,ix['segment_id']],np.float32)).astype(np.int32)
    # segment IDs are monotonic in RMGS PLY; use searchsorted to limit projection work.
    if np.any(seg[1:]<seg[:-1]): raise RuntimeError('segment_id not monotonic')
    scales=np.exp(np.clip(np.asarray(A[:,[ix['scale_0'],ix['scale_1'],ix['scale_2']]],np.float32),-30,30))
    opacity=sigmoid(np.asarray(A[:,ix['opacity']],np.float32))
    candidates={}; percam=[]
    metas=sorted(Path(args.supervision).glob('*_meta.txt'),key=lambda p:int(p.stem.split('_')[0]))
    for mp in metas:
        fi,s,W,H,fx,fy,cx,cy,R,t=load_meta(mp)
        gt=cv2.imread(str(Path(args.supervision)/f'{fi}_rgb.png'),cv2.IMREAD_COLOR)
        rd=cv2.imread(str(Path(args.render_dir)/f'{fi}.png'),cv2.IMREAD_COLOR)
        if gt is None or rd is None: continue
        gf=gt.astype(np.float32)/255.;rf=rd.astype(np.float32)/255.
        err=np.mean((gf-rf)**2,axis=2);err=cv2.GaussianBlur(err,(0,0),1.2)
        # One maximum per screen block; this is residual-driven densification, not dense image copying.
        samples=[]
        g=args.grid
        for y0 in range(0,H,g):
            for x0 in range(0,W,g):
                block=err[y0:min(H,y0+g),x0:min(W,x0+g)]
                if block.size==0: continue
                q=int(np.argmax(block)); yy=y0+q//block.shape[1];xx=x0+q%block.shape[1]; val=float(err[yy,xx])
                if val>=args.residual_threshold: samples.append((val,xx,yy))
        samples.sort(reverse=True)
        if len(samples)>args.max_per_camera: samples=samples[:args.max_per_camera]
        if not samples: continue
        lo=int(np.searchsorted(seg,s-args.segment_radius,side='left'));hi=int(np.searchsorted(seg,s+args.segment_radius,side='right'))
        ids=np.arange(lo,hi,dtype=np.int64); pts=xyz[lo:hi]
        pc=(pts-t)@R;z=pc[:,2]; good=z>0.05
        den=np.maximum(z,1e-6);u=fx*pc[:,0]/den+cx;v=fy*pc[:,1]/den+cy
        good &= (u>=-args.max_parent_px)&(u<W+args.max_parent_px)&(v>=-args.max_parent_px)&(v<H+args.max_parent_px)&(opacity[lo:hi]>0.03)
        ids=ids[good];u=u[good];v=v[good];z=z[good]
        # 8px screen bins for fast nearest-parent lookup.
        cell=max(4,int(args.max_parent_px)); bins={}
        for j,(uu,vv) in enumerate(zip(u,v)):
            bins.setdefault((int(uu)//cell,int(vv)//cell),[]).append(j)
        kept=0
        for val,xx,yy in samples:
            bx,by=xx//cell,yy//cell; cand=[]
            for dy in (-1,0,1):
                for dx in (-1,0,1): cand.extend(bins.get((bx+dx,by+dy),()))
            if not cand: continue
            ca=np.asarray(cand,dtype=np.int64);d2=(u[ca]-xx)**2+(v[ca]-yy)**2;jj=int(ca[int(np.argmin(d2))]);dist=float(math.sqrt(float(d2.min())))
            if dist>args.max_parent_px: continue
            parent=int(ids[jj]); depth=float(z[jj])
            pc_new=np.array([(xx-cx)/fx*depth,(yy-cy)/fy*depth,depth],np.float32)
            world=pc_new@R.T+t
            if np.linalg.norm(world-xyz[parent])>args.max_shift_m: continue
            key=tuple(np.floor(world/args.voxel+0.5).astype(np.int64).tolist())
            old=candidates.get(key)
            item=(val,fi,s,parent,world,xx,yy,depth,gf[yy,xx,::-1].copy()) # RGB
            if old is None: candidates[key]={'best':item,'cams':{fi}}
            else:
                old['cams'].add(fi)
                if val>old['best'][0]: old['best']=item
            kept+=1
        percam.append((fi,s,len(samples),kept))
        print('frame',fi,'seg',s,'residual_samples',len(samples),'accepted',kept,flush=True)
    accepted=[v for v in candidates.values() if len(v['cams'])>=args.min_camera_support]
    print('candidate_voxels',len(candidates),'accepted_multiview',len(accepted),'min_support',args.min_camera_support)
    if not accepted: raise RuntimeError('no birth candidates')
    rows=[]
    for item in accepted:
        val,fi,s,parent,world,xx,yy,depth,rgb=item['best']; row=np.array(A[parent],dtype=np.float32,copy=True)
        row[[ix['x'],ix['y'],ix['z']]]=world.astype(np.float32)
        # Preserve parent orientation/anisotropy but shrink absolute footprint to ~pixel_scale pixels.
        ps=scales[parent].astype(np.float64); rms=math.sqrt(float(np.mean(ps*ps))); anis=ps/max(rms,1e-9); anis=np.clip(anis,0.35,2.5); anis=anis/math.sqrt(float(np.mean(anis*anis)))
        target=np.clip(args.pixel_scale*depth/fx,0.004,0.035); child=np.clip(target*anis,0.0025,0.05)
        row[[ix['scale_0'],ix['scale_1'],ix['scale_2']]]=np.log(child).astype(np.float32)
        row[ix['opacity']]=np.float32(logit(args.alpha))
        for c in range(3): row[ix[f'f_dc_{c}']]=np.float32((float(rgb[c])-0.5)/C0)
        # A new primitive has no reliable multi-view SH yet; avoid copying parent's view-specific residual.
        for k in range(45): row[ix[f'f_rest_{k}']]=0.0
        row[ix['segment_id']]=float(s)
        rows.append(row)
    rows=np.stack(rows).astype('<f4')
    # Keep segment monotonic: merge old + births ordered by segment_id, stable within each source.
    births_by_seg={}
    for row in rows: births_by_seg.setdefault(int(round(float(row[ix['segment_id']]))),[]).append(row)
    outn=n+len(rows); outhead=[('element vertex '+str(outn)) if x.startswith('element vertex ') else x for x in header]
    with open(args.output,'wb') as f:
        f.write(('\n'.join(outhead)+'\n').encode('ascii'))
        start=0
        unique=np.unique(seg)
        for s in unique:
            end=int(np.searchsorted(seg,s,side='right')); f.write(np.asarray(A[start:end],dtype='<f4').tobytes())
            if int(s) in births_by_seg: f.write(np.asarray(births_by_seg[int(s)],dtype='<f4').tobytes())
            start=end
    print('input',n,'births',len(rows),'output',outn,'file',args.output)
    print('support_q',np.quantile([len(x['cams']) for x in accepted],[0,.5,.9,.99,1]).tolist())
if __name__=='__main__': main()

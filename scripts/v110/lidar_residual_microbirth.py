#!/usr/bin/env python3
import argparse, math, os, re, struct
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
C0=0.28209479177387814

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

def load_meta(p):
    d={}
    for line in Path(p).read_text().splitlines():
        if '=' in line:
            k,v=line.split('=',1);d[k]=v
    R=np.array([[float(d[f'pose_{r}{c}']) for c in range(3)] for r in range(3)],np.float32)
    t=np.array([float(d[f'pose_{r}3']) for r in range(3)],np.float32)
    return int(d['frame_index']),int(d['segment_id']),int(d['width']),int(d['height']),float(d['fx']),float(d['fy']),float(d['cx']),float(d['cy']),R,t

def logit(x):
    x=np.clip(x,1e-5,1-1e-5);return float(np.log(x/(1-x)))

def load_raw_f32(path):
    with open(path,'rb') as f:
        h,w=struct.unpack('<ii',f.read(8))
        return np.frombuffer(f.read(),dtype='<f4').reshape(h,w).copy()

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('ply');ap.add_argument('authority');ap.add_argument('supervision');ap.add_argument('render_dir');ap.add_argument('output')
    ap.add_argument('--min-surface-views',type=int,default=2)
    ap.add_argument('--residual-threshold',type=float,default=.010)
    ap.add_argument('--grid',type=int,default=8)
    ap.add_argument('--surface-pixel-radius',type=float,default=4.)
    ap.add_argument('--max-per-camera',type=int,default=700)
    ap.add_argument('--min-camera-support',type=int,default=2)
    ap.add_argument('--candidate-voxel',type=float,default=.04)
    ap.add_argument('--max-gaussian-distance',type=float,default=.10)
    ap.add_argument('--min-parent-rpx',type=float,default=3.5)
    ap.add_argument('--alpha',type=float,default=.22)
    ap.add_argument('--pixel-scale',type=float,default=1.5)
    ap.add_argument('--thickness-ratio',type=float,default=.28)
    ap.add_argument('--max-color-std',type=float,default=1.0)
    ap.add_argument('--aux-dir',default='')
    ap.add_argument('--require-depth-aligned',action='store_true')
    ap.add_argument('--min-alpha',type=float,default=.80)
    ap.add_argument('--depth-tol-abs',type=float,default=.25)
    ap.add_argument('--depth-tol-rel',type=float,default=.025)
    args=ap.parse_args()
    header,props,n,off=parse_ply(args.ply);ix={k:i for i,k in enumerate(props)};A=np.memmap(args.ply,dtype='<f4',mode='r',offset=off,shape=(n,len(props)))
    gxyz=np.asarray(A[:,[ix['x'],ix['y'],ix['z']]],np.float32);gscale=np.exp(np.clip(np.asarray(A[:,[ix['scale_0'],ix['scale_1'],ix['scale_2']]],np.float32),-30,30));gmax=gscale.max(1);gtree=cKDTree(gxyz)
    z=np.load(args.authority,mmap_mode='r');surf_all=np.asarray(z['surface_xyz'],np.float32);views_all=np.asarray(z['surface_views'],np.int32);valid_surface=views_all>=args.min_surface_views
    surf_idx=np.flatnonzero(valid_surface);surf=surf_all[valid_surface];sviews=views_all[valid_surface];stree=cKDTree(surf)
    observations={};cams=sorted(Path(args.supervision).glob('*_meta.txt'),key=lambda p:int(p.stem.split('_')[0]));print('gaussians',n,'surface',len(surf),'cameras',len(cams),flush=True)
    for ci,mp in enumerate(cams):
        fi,seg,W,H,fx,fy,cx,cy,R,t=load_meta(mp);gt=np.asarray(Image.open(Path(args.supervision)/f'{fi}_rgb.png').convert('RGB'),np.float32)/255.;rd=np.asarray(Image.open(Path(args.render_dir)/f'{fi}.png').convert('RGB'),np.float32)/255.
        err=np.mean((gt-rd)**2,axis=2)
        alpha=None;gdepth=None
        if args.require_depth_aligned:
            if not args.aux_dir:
                raise RuntimeError('--require-depth-aligned needs --aux-dir')
            alpha=load_raw_f32(Path(args.aux_dir)/f'{fi}_alpha.f32')
            depth_acc=load_raw_f32(Path(args.aux_dir)/f'{fi}_depth.f32')
            gdepth=np.divide(depth_acc,np.maximum(alpha,1e-5))
        samples=[];g=args.grid
        for y0 in range(0,H,g):
            for x0 in range(0,W,g):
                b=err[y0:min(H,y0+g),x0:min(W,x0+g)];q=int(np.argmax(b));yy=y0+q//b.shape[1];xx=x0+q%b.shape[1];val=float(err[yy,xx])
                if val>=args.residual_threshold:samples.append((val,xx,yy))
        samples.sort(reverse=True);samples=samples[:args.max_per_camera]
        if not samples:continue
        pc=(surf-t)@R;depth=pc[:,2];ok=depth>.1;den=np.maximum(depth,1e-6);u=fx*pc[:,0]/den+cx;v=fy*pc[:,1]/den+cy;ok&=(u>=0)&(u<W)&(v>=0)&(v<H)
        j=np.flatnonzero(ok);uu=u[j];vv=v[j];dd=depth[j];cell=4;cols=(W+cell-1)//cell;rows=(H+cell-1)//cell;cid=(vv.astype(np.int32)//cell)*cols+(uu.astype(np.int32)//cell);order=np.lexsort((dd,cid));cs=cid[order];first=np.r_[True,cs[1:]!=cs[:-1]];sel=order[first];cell_ids=cid[sel];loc_idx=j[sel];cell_lookup=np.full(rows*cols,-1,np.int32);cell_lookup[cell_ids]=np.arange(len(sel),dtype=np.int32);su=uu[sel];sv=vv[sel];sd=dd[sel]
        rad=int(math.ceil(args.surface_pixel_radius/cell));accepted=0
        for val,xx,yy in samples:
            bx,by=xx//cell,yy//cell;best=None
            for dy in range(-rad,rad+1):
                gy=by+dy
                if gy<0 or gy>=rows:continue
                for dx in range(-rad,rad+1):
                    gx=bx+dx
                    if gx<0 or gx>=cols:continue
                    k=int(cell_lookup[gy*cols+gx])
                    if k<0:continue
                    pd=(float(su[k])-xx)**2+(float(sv[k])-yy)**2
                    if pd>args.surface_pixel_radius**2:continue
                    if best is None or pd<best[0]:best=(pd,k)
            if best is None:continue
            k=best[1];local=int(loc_idx[k]);world=surf[local];depthv=float(sd[k])
            if args.require_depth_aligned:
                av=float(alpha[yy,xx]);gv=float(gdepth[yy,xx]);tol=args.depth_tol_abs+args.depth_tol_rel*depthv
                if av<args.min_alpha or abs(gv-depthv)>tol:
                    continue
            gd,gid=gtree.query(world,k=1);parent_rpx=3.0*fx*float(gmax[gid])/max(depthv,.1)
            if gd<args.max_gaussian_distance and parent_rpx<args.min_parent_rpx:continue
            key=tuple(np.floor(world/args.candidate_voxel+0.5).astype(np.int64).tolist());rgb=gt[yy,xx].copy();item=(val,fi,seg,world.copy(),rgb,depthv,int(local),int(gid),float(gd),float(parent_rpx))
            old=observations.get(key)
            if old is None:observations[key]={'best':item,'cams':{fi},'rgbs':[rgb],'segments':[seg],'surface_local':[local]}
            else:
                old['cams'].add(fi);old['rgbs'].append(rgb);old['segments'].append(seg);old['surface_local'].append(local)
                if val>old['best'][0]:old['best']=item
            accepted+=1
        print('camera',ci+1,'/',len(cams),'frame',fi,'seg',seg,'samples',len(samples),'accepted_obs',accepted,flush=True)
    support_keep=[x for x in observations.values() if len(x['cams'])>=args.min_camera_support]
    keep=[]
    rejected_color=0
    for x in support_keep:
        rgbs=np.stack(x['rgbs'])
        color_std=float(np.mean(np.std(rgbs,axis=0)))
        if color_std<=args.max_color_std:
            keep.append(x)
        else:
            rejected_color+=1
    print('candidate_voxels',len(observations),'support_keep',len(support_keep),'color_keep',len(keep),'rejected_color',rejected_color,flush=True)
    rows=[];normal_fail=0
    for x in keep:
        val,fi,seg,world,rgb,depthv,local,gid,gd,parent_rpx=x['best'];row=np.array(A[gid],dtype=np.float32,copy=True);row[[ix['x'],ix['y'],ix['z']]]=world
        # Local LiDAR PCA: smallest-eigenvector = normal, other two are tangent axes.
        qdist,qidx=stree.query(world,k=min(16,len(surf)))
        neigh=surf[np.atleast_1d(qidx)];center=neigh.mean(0);C=(neigh-center).T@(neigh-center)/max(len(neigh)-1,1);ev,evec=np.linalg.eigh(C);order=np.argsort(ev);normal=evec[:,order[0]];t1=evec[:,order[2]];t2=np.cross(normal,t1);t2=t2/max(np.linalg.norm(t2),1e-8);normal=np.cross(t1,t2);normal=normal/max(np.linalg.norm(normal),1e-8);Rworld=np.stack([t1,t2,normal],axis=1)
        if np.linalg.det(Rworld)<0:Rworld[:,1]*=-1
        try:
            qxyzw=Rotation.from_matrix(Rworld.astype(np.float64)).as_quat();qwxyz=np.array([qxyzw[3],qxyzw[0],qxyzw[1],qxyzw[2]],np.float32);row[[ix['rot_0'],ix['rot_1'],ix['rot_2'],ix['rot_3']]]=qwxyz
        except Exception:normal_fail+=1
        # Screen-footprint anchored tangent scale.  Use best camera focal inferred from parent_rpx relation only through saved depth; HKU fx ~588 after resize.
        target=np.clip(args.pixel_scale*depthv/588.0,.0035,.035);sc=np.array([target,target,max(.0025,target*args.thickness_ratio)],np.float32);row[[ix['scale_0'],ix['scale_1'],ix['scale_2']]]=np.log(sc)
        row[ix['opacity']]=logit(args.alpha);meanrgb=np.mean(np.stack(x['rgbs']),axis=0);row[[ix['f_dc_0'],ix['f_dc_1'],ix['f_dc_2']]]=(meanrgb-.5)/C0
        for k in range(45):row[ix[f'f_rest_{k}']]=0.0
        segs=np.asarray(x['segments'],np.int32);vals,cnt=np.unique(segs,return_counts=True);row[ix['segment_id']]=float(vals[np.argmax(cnt)]);rows.append(row)
    if not rows:raise RuntimeError('no multiview birth candidates')
    births=np.asarray(rows,dtype='<f4');outn=n+len(births);hout=[('element vertex '+str(outn)) if s.startswith('element vertex ') else s for s in header]
    # Keep original order, append births. Segment ordering is not required by renderer; V110 metadata explicitly carries segment_id.
    with open(args.output,'wb') as f:
        f.write(('\n'.join(hout)+'\n').encode('ascii'));chunk=100000
        for lo in range(0,n,chunk):f.write(np.asarray(A[lo:min(n,lo+chunk)],dtype='<f4').tobytes())
        f.write(births.tobytes())
    print('input',n,'births',len(births),'output',outn,'normal_fail',normal_fail,'support_q',np.quantile([len(x['cams']) for x in keep],[0,.5,.9,.99,1]).tolist(),'file_MB',os.path.getsize(args.output)/1e6)
if __name__=='__main__':main()

#!/usr/bin/env python3
import argparse, os, math, time
import numpy as np
from scipy.spatial import cKDTree

def parse_ply(p):
    props=[];n=0
    with open(p,'rb') as f:
        while True:
            s=f.readline().decode('ascii').strip()
            if s.startswith('element vertex '):n=int(s.split()[-1])
            elif s.startswith('property float '):props.append(s.split()[-1])
            elif s=='end_header':return props,n,f.tell()

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('ply');ap.add_argument('authority');ap.add_argument('output')
    ap.add_argument('--origin-k',type=int,default=3)
    ap.add_argument('--angular-threshold-deg',type=float,default=.35)
    ap.add_argument('--free-margin',type=float,default=.20)
    ap.add_argument('--candidate-surface-dist',type=float,default=.10)
    ap.add_argument('--candidate-opacity',type=float,default=.08)
    ap.add_argument('--candidate-scale',type=float,default=.08)
    ap.add_argument('--candidate-anis',type=float,default=30.)
    args=ap.parse_args();t0=time.time()
    props,n,off=parse_ply(args.ply);ix={k:i for i,k in enumerate(props)};A=np.memmap(args.ply,dtype='<f4',mode='r',offset=off,shape=(n,len(props)))
    xyz=np.asarray(A[:,[ix['x'],ix['y'],ix['z']]],np.float32)
    op=1/(1+np.exp(-np.clip(np.asarray(A[:,ix['opacity']],np.float32),-30,30)))
    sc=np.exp(np.clip(np.asarray(A[:,[ix['scale_0'],ix['scale_1'],ix['scale_2']]],np.float32),-30,30));mx=sc.max(1);mn=sc.min(1);anis=mx/np.maximum(mn,1e-9)
    seg=np.rint(np.asarray(A[:,ix['segment_id']],np.float32)).astype(np.int32)
    z=np.load(args.authority,mmap_mode='r');surf=np.asarray(z['surface_xyz'],np.float32);hits=np.asarray(z['surface_hits'],np.int32)
    tree=cKDTree(surf);dist,sidx=tree.query(xyz,k=1,workers=-1);dist=dist.astype(np.float32);nearest_hits=hits[sidx]
    cand=(dist>=args.candidate_surface_dist)|(op<=args.candidate_opacity)|(mx>=args.candidate_scale)|(anis>=args.candidate_anis)
    ids=np.flatnonzero(cand);print('surface cells',len(surf),'gaussians',n,'free-space candidates',len(ids),'surface_dist q',np.quantile(dist,[.5,.75,.9,.95,.99,.999]),flush=True)
    origins=np.asarray(z['ray_origins'],np.float32);rxyz=np.asarray(z['ray_xyz'],np.float32);offsets=np.asarray(z['ray_offsets'],np.int64)
    otree=cKDTree(origins);kk=min(args.origin_k,len(origins));_,near=otree.query(xyz[ids],k=kk,workers=-1)
    if kk==1:near=near[:,None]
    free=np.zeros(n,np.uint16);checks=np.zeros(n,np.uint16);surface_ray=np.zeros(n,np.uint16);best_ang=np.full(n,np.inf,np.float32);best_range_gap=np.full(n,np.nan,np.float32)
    threshold=2*math.sin(math.radians(args.angular_threshold_deg)/2)
    # group candidate-frame pairs by frame for vectorized direction queries
    pairs=[]
    for col in range(kk):
        order=np.argsort(near[:,col]);fids=near[order,col];starts=np.r_[0,np.flatnonzero(fids[1:]!=fids[:-1])+1,len(order)]
        for aa,bb in zip(starts[:-1],starts[1:]):pairs.append((int(fids[aa]),ids[order[aa:bb]]))
    print('frame groups',len(pairs),'angular_threshold_deg',args.angular_threshold_deg,flush=True)
    for gi,(fid,gids) in enumerate(pairs):
        lo=int(offsets[fid]);hi=int(offsets[fid+1]);ep=rxyz[lo:hi]
        if len(ep)<20 or len(gids)==0:continue
        origin=origins[fid];ev=ep-origin;er=np.linalg.norm(ev,axis=1);good=er>.1;ev=ev[good];er=er[good];dirs=ev/er[:,None]
        dt=cKDTree(dirs);gv=xyz[gids]-origin;gr=np.linalg.norm(gv,axis=1);valid=gr>.1;gdir=np.zeros_like(gv);gdir[valid]=gv[valid]/gr[valid,None]
        ad,aj=dt.query(gdir,k=1,workers=-1);seen=valid&(ad<=threshold)
        if np.any(seen):
            sid=gids[seen];rr=er[aj[seen]];gg=gr[seen];gap=rr-gg
            np.add.at(checks,sid,1);np.add.at(free,sid,(gap>args.free_margin).astype(np.uint16));np.add.at(surface_ray,sid,(np.abs(gap)<=args.free_margin).astype(np.uint16))
            best_ang[sid]=np.minimum(best_ang[sid],ad[seen].astype(np.float32));old=best_range_gap[sid];new=gap.astype(np.float32);replace=np.isnan(old)|((np.abs(new)<np.abs(old)));best_range_gap[sid[replace]]=new[replace]
        if gi%100==0:print('group',gi,'/',len(pairs),'elapsed',round(time.time()-t0,1),flush=True)
    ratio=np.divide(free,np.maximum(checks,1),dtype=np.float32)
    strong_surface=(dist<=.08)&(nearest_hits>=2)
    confident_free=(free>=2)&(ratio>=.5)&(dist>.10)
    lowop_unsupported=(op<.05)&(dist>.12)&(~strong_surface)
    large_unsupported=(mx>.10)&(dist>.12)&(~strong_surface)
    print('strong_surface',int(strong_surface.sum()),round(float(strong_surface.mean()*100),3),'%')
    print('ray_checked',int((checks>0).sum()),'confident_free',int(confident_free.sum()))
    print('lowop_unsupported',int(lowop_unsupported.sum()),'large_unsupported',int(large_unsupported.sum()))
    np.savez_compressed(args.output,surface_dist=dist,surface_hits=nearest_hits,free_hits=free,ray_checks=checks,free_ratio=ratio,surface_ray_hits=surface_ray,best_ang=best_ang,best_range_gap=best_range_gap,opacity=op,max_scale=mx,anisotropy=anis,segment=seg,strong_surface=strong_surface,confident_free=confident_free,lowop_unsupported=lowop_unsupported,large_unsupported=large_unsupported)
    print('saved',args.output,'MB',round(os.path.getsize(args.output)/1e6,2),'elapsed',round(time.time()-t0,1))
if __name__=='__main__':main()

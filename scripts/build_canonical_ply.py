#!/usr/bin/env python3
"""Build a single canonical PLY from training-only future-interference scores.

A later Gaussian is attenuated only when (1) route-vs-global training RGB
provides repeated evidence that later content is harmful, and (2) an earlier
geometrically compatible Gaussian exists nearby, i.e. the later primitive is
likely a duplicate/revisit representation of an already-owned surface.
No held-out/test data is consumed.
"""
import argparse, os
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree


def parse_ply(path):
    header=[];props=[];n=0
    with open(path,'rb') as f:
        while True:
            b=f.readline()
            if not b: raise RuntimeError('EOF before end_header')
            s=b.decode('ascii').rstrip('\n');header.append(s)
            if s.startswith('element vertex '): n=int(s.split()[-1])
            elif s.startswith('property float '): props.append(s.split()[-1])
            elif s=='end_header': return header,props,n,f.tell()


def rotation_normals(q,scale):
    q=q.astype(np.float32,copy=True); q/=np.maximum(np.linalg.norm(q,axis=1,keepdims=True),1e-9)
    w,x,y,z=q.T; n=len(q)
    R=np.empty((n,3,3),np.float32)
    R[:,0,0]=1-2*(y*y+z*z);R[:,0,1]=2*(x*y-w*z);R[:,0,2]=2*(x*z+w*y)
    R[:,1,0]=2*(x*y+w*z);R[:,1,1]=1-2*(x*x+z*z);R[:,1,2]=2*(y*z-w*x)
    R[:,2,0]=2*(x*z-w*y);R[:,2,1]=2*(y*z+w*x);R[:,2,2]=1-2*(x*x+y*y)
    ax=np.argmin(scale,axis=1)
    return R[np.arange(n),:,ax]


def logit(p):
    p=np.clip(p,1e-6,1-1e-6); return np.log(p/(1-p)).astype(np.float32)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--ply',required=True); ap.add_argument('--scores',required=True); ap.add_argument('--output',required=True)
    ap.add_argument('--min-ratio',type=float,default=.98); ap.add_argument('--min-harm',type=float,default=.05)
    ap.add_argument('--min-evidence',type=int,default=5); ap.add_argument('--min-harmful-views',type=int,default=5)
    ap.add_argument('--min-segment-gap',type=int,default=7)
    ap.add_argument('--match-radius',type=float,default=.04); ap.add_argument('--normal-dot',type=float,default=.80)
    ap.add_argument('--anisotropy-reliable',type=float,default=1.5); ap.add_argument('--isotropic-radius',type=float,default=.018)
    ap.add_argument('--scale-ratio-max',type=float,default=3.0); ap.add_argument('--attenuation',type=float,default=.10)
    ap.add_argument('--knn',type=int,default=24)
    ap.add_argument('--unmatched-ratio',type=float,default=1.01,help='>1 disables unmatched fallback')
    ap.add_argument('--unmatched-harm',type=float,default=1e9); ap.add_argument('--unmatched-evidence',type=int,default=65535)
    ap.add_argument('--unmatched-attenuation',type=float,default=.5)
    args=ap.parse_args()

    header,props,n,off=parse_ply(args.ply); ix={k:i for i,k in enumerate(props)}
    A=np.memmap(args.ply,dtype='<f4',mode='r',offset=off,shape=(n,len(props)))
    xyz=np.asarray(A[:,[ix['x'],ix['y'],ix['z']]],np.float32)
    seg=np.rint(np.asarray(A[:,ix['segment_id']],np.float32)).astype(np.int32)
    scale=np.exp(np.clip(np.asarray(A[:,[ix['scale_0'],ix['scale_1'],ix['scale_2']]],np.float32),-30,30))
    maxscale=scale.max(1); minscale=scale.min(1); anis=maxscale/np.maximum(minscale,1e-9)
    q=np.asarray(A[:,[ix['rot_0'],ix['rot_1'],ix['rot_2'],ix['rot_3']]],np.float32)
    normal=rotation_normals(q,scale)
    S=np.load(args.scores); ratio=S['ratio']; harm=S['harm']; ev=S['evidence']; hv=S['harmful_views']
    if len(ratio)!=n: raise RuntimeError('score/PLY vertex count mismatch')
    selected=np.where((ratio>=args.min_ratio)&(harm>=args.min_harm)&(ev>=args.min_evidence)&(hv>=args.min_harmful_views))[0]
    print('score_selected',len(selected),flush=True)
    tree=cKDTree(xyz)
    atten=np.ones(n,np.float32); owner=np.full(n,-1,np.int64); match_dist=np.full(n,np.inf,np.float32); match_dot=np.zeros(n,np.float32)
    batch=40000
    matched=0
    for lo in range(0,len(selected),batch):
        ids=selected[lo:lo+batch]
        d,j=tree.query(xyz[ids],k=args.knn,distance_upper_bound=args.match_radius,workers=-1)
        if args.knn==1: d=d[:,None];j=j[:,None]
        for row,gi in enumerate(ids):
            js=j[row]; ds=d[row]; valid=(js<n)&(js!=gi)
            if not np.any(valid): continue
            vv=np.where(valid)[0]; js=js[vv]; ds=ds[vv]
            temporal=seg[js] <= seg[gi]-args.min_segment_gap
            if not np.any(temporal): continue
            js=js[temporal]; ds=ds[temporal]
            dots=np.abs(normal[js]@normal[gi])
            sr=np.maximum(maxscale[js]/max(maxscale[gi],1e-9),maxscale[gi]/np.maximum(maxscale[js],1e-9))
            oriented=(anis[gi]>=args.anisotropy_reliable)&(anis[js]>=args.anisotropy_reliable)&(dots>=args.normal_dot)
            isotropic=((anis[gi]<args.anisotropy_reliable)|(anis[js]<args.anisotropy_reliable))&(ds<=args.isotropic_radius)
            ok=(oriented|isotropic)&(sr<=args.scale_ratio_max)
            if not np.any(ok): continue
            cand=np.where(ok)[0]
            # Prefer normal agreement, then distance; isotropic matches are distance-only.
            cost=ds[cand]/max(args.match_radius,1e-6) + .5*(1-dots[cand])
            kk=cand[np.argmin(cost)]; gj=int(js[kk])
            owner[gi]=gj; match_dist[gi]=ds[kk]; match_dot[gi]=dots[kk]; atten[gi]=args.attenuation; matched+=1
    unmatched=(owner<0)&(ratio>=args.unmatched_ratio)&(harm>=args.unmatched_harm)&(ev>=args.unmatched_evidence)
    atten[unmatched]=np.minimum(atten[unmatched],args.unmatched_attenuation)
    print('matched_attenuated',matched,'unmatched_attenuated',int(unmatched.sum()),'total_changed',int(np.sum(atten<.999)),flush=True)
    if matched:
        mid=np.where(owner>=0)[0]
        print('match_dist_q',np.quantile(match_dist[mid],[0,.1,.5,.9,.99,1]).tolist())
        print('match_dot_q',np.quantile(match_dot[mid],[0,.1,.5,.9,.99,1]).tolist())
        print('segment_gap_q',np.quantile(seg[mid]-seg[owner[mid]],[0,.1,.5,.9,.99,1]).tolist())

    out=Path(args.output); out.parent.mkdir(parents=True,exist_ok=True)
    # Vertex count unchanged; ordinary viewers need no custom metadata/routing.
    with open(out,'wb') as f:
        f.write(('\n'.join(header)+'\n').encode('ascii'))
        chunk=100000
        for lo in range(0,n,chunk):
            hi=min(n,lo+chunk); rows=np.asarray(A[lo:hi],np.float32).copy(); aa=atten[lo:hi]
            changed=aa<.999
            if np.any(changed):
                raw=rows[changed,ix['opacity']].astype(np.float64); alpha=1/(1+np.exp(-np.clip(raw,-30,30))); alpha*=aa[changed]
                rows[changed,ix['opacity']]=logit(alpha)
            f.write(rows.astype('<f4',copy=False).tobytes())
    side=out.with_suffix(out.suffix+'.ownership.npz')
    changed=np.where(atten<.999)[0]
    np.savez_compressed(side,index=changed,attenuation=atten[changed],owner=owner[changed],match_dist=match_dist[changed],match_dot=match_dot[changed],ratio=ratio[changed],harm=harm[changed],evidence=ev[changed],source=np.array(['TRAINING_ONLY']))
    print('wrote',out,'bytes',out.stat().st_size,'sidecar',side,flush=True)

if __name__=='__main__': main()

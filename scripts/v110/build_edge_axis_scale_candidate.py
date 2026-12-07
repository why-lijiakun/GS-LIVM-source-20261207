#!/usr/bin/env python3
import argparse, math
from pathlib import Path
import cv2
import numpy as np

def load_ply(path):
    props=[];n=0
    with open(path,'rb') as f:
        while True:
            line=f.readline().decode('ascii').strip()
            if line.startswith('element vertex '): n=int(line.split()[-1])
            elif line.startswith('property float '): props.append(line.split()[-1])
            elif line=='end_header': off=f.tell(); break
    return props,off,np.memmap(path,dtype='<f4',mode='r',offset=off,shape=(n,len(props)))

def meta(path):
    d={}
    for line in path.read_text().splitlines():
        if '=' in line:
            k,v=line.split('=',1);d[k]=v
    T=np.eye(4)
    for i in range(4):
        for j in range(4):T[i,j]=float(d[f'pose_{i}{j}'])
    return {'frame':int(d['frame_index']),'seg':int(d['segment_id']),'w':int(d['width']),'h':int(d['height']),
            'fx':float(d['fx']),'fy':float(d['fy']),'cx':float(d['cx']),'cy':float(d['cy']),'T':T}

def quat_to_rot(q):
    q=q/np.maximum(np.linalg.norm(q,axis=1,keepdims=True),1e-12)
    w,x,y,z=q.T
    R=np.empty((len(q),3,3),np.float64)
    R[:,0,0]=1-2*(y*y+z*z);R[:,0,1]=2*(x*y-z*w);R[:,0,2]=2*(x*z+y*w)
    R[:,1,0]=2*(x*y+z*w);R[:,1,1]=1-2*(x*x+z*z);R[:,1,2]=2*(y*z-x*w)
    R[:,2,0]=2*(x*z-y*w);R[:,2,1]=2*(y*z+x*w);R[:,2,2]=1-2*(x*x+y*y)
    return R

def project(xyz,m):
    Rc2w=m['T'][:3,:3];t=m['T'][:3,3];pc=(xyz-t)@Rc2w;z=pc[:,2]
    u=m['fx']*pc[:,0]/np.maximum(z,1e-9)+m['cx'];v=m['fy']*pc[:,1]/np.maximum(z,1e-9)+m['cy']
    ok=(z>1e-3)&(u>=0)&(v>=0)&(u<m['w'])&(v<m['h'])
    return pc,u,v,z,ok

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--source-ply',required=True);ap.add_argument('--supervision-dir',required=True);ap.add_argument('--output-ply',required=True);ap.add_argument('--stats-output')
    ap.add_argument('--segment-radius',type=int,default=1);ap.add_argument('--edge-percentile',type=float,default=90.0);ap.add_argument('--min-scale',type=float,default=0.05);ap.add_argument('--shrink',type=float,default=0.8);ap.add_argument('--depth-rel-tol',type=float,default=.015);ap.add_argument('--depth-abs-tol',type=float,default=.05);ap.add_argument('--max-frames-per-segment',type=int,default=3);ap.add_argument('--min-edge-normal-sigma-px',type=float,default=1.0);ap.add_argument('--min-axis-confidence',type=float,default=.55)
    a=ap.parse_args();source=Path(a.source_ply);sup=Path(a.supervision_dir);out=Path(a.output_ply)
    props,off,A=load_ply(source);ix={k:i for i,k in enumerate(props)};N=len(A)
    xyz=np.asarray(A[:,[ix['x'],ix['y'],ix['z']]],np.float64);seg=np.rint(np.asarray(A[:,ix['segment_id']])).astype(np.int32)
    scales=np.exp(np.asarray(A[:,[ix['scale_0'],ix['scale_1'],ix['scale_2']]],np.float64));mx=scales.max(1)
    quat=np.asarray(A[:,[ix['rot_0'],ix['rot_1'],ix['rot_2'],ix['rot_3']]],np.float64)
    seen=np.zeros(N,np.uint16);edge=np.zeros(N,np.uint16);axis_votes=np.zeros((N,3),np.float32);axis_sigma=np.zeros((N,3),np.float32)
    byseg={}
    for p in sup.glob('*_meta.txt'):
        try:m=meta(p);byseg.setdefault(m['seg'],[]).append(m)
        except:pass
    for count,s in enumerate(sorted(np.unique(seg).tolist())):
        target=np.flatnonzero(seg==s);local=np.flatnonzero((seg>=s-a.segment_radius)&(seg<=s+a.segment_radius))
        cams=[]
        for ds in range(a.segment_radius+1):
            for ss in ([s] if ds==0 else [s-ds,s+ds]):cams.extend(byseg.get(ss,[]))
        cams=sorted(cams,key=lambda m:(abs(m['seg']-s),m['frame']))[:a.max_frames_per_segment]
        Rt=quat_to_rot(quat[target])
        for m in cams:
            img=cv2.imread(str(sup/f"{m['frame']}_rgb.png"),cv2.IMREAD_GRAYSCALE)
            if img is None:continue
            f=img.astype(np.float32)/255.;gx=cv2.Sobel(f,cv2.CV_32F,1,0,ksize=3);gy=cv2.Sobel(f,cv2.CV_32F,0,1,ksize=3);gm=cv2.magnitude(gx,gy);thr=float(np.percentile(gm,a.edge_percentile))
            pcl,ul,vl,zl,okl=project(xyz[local],m);vv=np.flatnonzero(okl);zbuf=np.full(m['h']*m['w'],np.inf,np.float32)
            if vv.size:
                pix=np.floor(vl[vv]).astype(np.int64)*m['w']+np.floor(ul[vv]).astype(np.int64);np.minimum.at(zbuf,pix,zl[vv].astype(np.float32))
            pc,u,v,z,ok=project(xyz[target],m);vi=np.flatnonzero(ok)
            if not vi.size:continue
            px=np.floor(u[vi]).astype(np.int64);py=np.floor(v[vi]).astype(np.int64);pix=py*m['w']+px
            front=z[vi]<=zbuf[pix]+np.maximum(a.depth_abs_tol,a.depth_rel_tol*zbuf[pix]);vi=vi[front];px=px[front];py=py[front]
            if not vi.size:continue
            gi=target[vi];seen[gi]+=1;ev=gm[py,px]>=thr;edge[gi]+=ev.astype(np.uint16)
            ei=np.flatnonzero(ev)
            if not ei.size:continue
            sel=vi[ei];gg=gi[ei];gxx=gx[py[ei],px[ei]];gyy=gy[py[ei],px[ei]];norm=np.sqrt(gxx*gxx+gyy*gyy)+1e-8;gn=np.stack([gxx/norm,gyy/norm],1)
            # Scaled local axes in world coordinates, then camera coordinates.
            world_axes=Rt[sel]*scales[target[sel]][:,None,:]  # columns are one-sigma axes
            cam_axes=np.einsum('nij,jk->nik',world_axes,m['T'][:3,:3])
            x=pc[sel,0][:,None];y=pc[sel,1][:,None];zz=pc[sel,2][:,None]
            dx=cam_axes[:,0,:];dy=cam_axes[:,1,:];dz=cam_axes[:,2,:]
            du=m['fx']*(dx*zz-x*dz)/(zz*zz);dv=m['fy']*(dy*zz-y*dz)/(zz*zz)
            normal_extent=np.abs(du*gn[:,0,None]+dv*gn[:,1,None]).astype(np.float32)
            axis_votes[gg]+=normal_extent*(norm[:,None].astype(np.float32));axis_sigma[gg]=np.maximum(axis_sigma[gg],normal_extent)
        if count%20==0:print('segment',s,'target',len(target),'cams',len(cams))
    er=edge.astype(np.float32)/np.maximum(seen,1);winner=np.argmax(axis_votes,axis=1);total=axis_votes.sum(1);conf=np.take_along_axis(axis_votes,winner[:,None],axis=1)[:,0]/np.maximum(total,1e-12);winsigma=np.take_along_axis(axis_sigma,winner[:,None],axis=1)[:,0]
    mask=(seen>0)&(er>=.5)&(mx>=a.min_scale)&(winsigma>=a.min_edge_normal_sigma_px)&(conf>=a.min_axis_confidence)
    print('observed',int((seen>0).sum()),'edge',int((edge>0).sum()),'axis_shrink',int(mask.sum()),'fraction',float(mask.mean()))
    print('winner axes',np.bincount(winner[mask],minlength=3).tolist(),'confidence p50/p90',np.quantile(conf[mask],[.5,.9]).tolist() if mask.any() else [],'sigma p50/p90',np.quantile(winsigma[mask],[.5,.9]).tolist() if mask.any() else [])
    raw=bytearray(source.read_bytes());B=np.frombuffer(raw,dtype='<f4',offset=off,count=N*len(props)).reshape(N,len(props));delta=math.log(a.shrink);ids=np.flatnonzero(mask)
    for axis,k in enumerate(['scale_0','scale_1','scale_2']):
        ii=ids[winner[ids]==axis];B[ii,ix[k]]+=delta
    out.parent.mkdir(parents=True,exist_ok=True);out.write_bytes(raw)
    if a.stats_output:np.savez_compressed(a.stats_output,seen=seen,edge_hits=edge,edge_ratio=er,axis_votes=axis_votes,axis_sigma=axis_sigma,winner=winner,confidence=conf,mask=mask,max_scale=mx,segment_id=seg)
if __name__=='__main__':main()

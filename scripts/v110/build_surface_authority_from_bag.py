#!/usr/bin/env python3
import argparse, math, os, sys, time
from pathlib import Path
import numpy as np
import rosbag

def pc_xyz(msg):
    fields={f.name:f for f in msg.fields}
    for n in ('x','y','z'):
        if n not in fields: raise RuntimeError('missing field '+n)
        if fields[n].datatype != 7: raise RuntimeError('only FLOAT32 xyz supported')
    endian='>' if msg.is_bigendian else '<'
    dt=np.dtype({'names':['x','y','z'], 'formats':[endian+'f4']*3,
                 'offsets':[fields['x'].offset,fields['y'].offset,fields['z'].offset],
                 'itemsize':msg.point_step})
    a=np.frombuffer(msg.data,dtype=dt,count=msg.width*msg.height)
    xyz=np.empty((a.size,3),np.float32);xyz[:,0]=a['x'];xyz[:,1]=a['y'];xyz[:,2]=a['z']
    return xyz

def voxel_reduce(points, voxel):
    if len(points)==0:return points,np.zeros((0,),np.int32)
    keys=np.floor(points/voxel).astype(np.int32)
    order=np.lexsort((keys[:,2],keys[:,1],keys[:,0]));ks=keys[order]
    first=np.r_[True,np.any(ks[1:]!=ks[:-1],axis=1)]
    starts=np.flatnonzero(first);counts=np.diff(np.r_[starts,len(order)]).astype(np.int32)
    sums=np.add.reduceat(points[order].astype(np.float64),starts,axis=0)
    cent=(sums/counts[:,None]).astype(np.float32)
    return cent,counts

def merge_surface(global_points, global_counts, global_views, new_points, new_counts, new_views, voxel):
    if len(new_points)==0:return global_points,global_counts,global_views
    if global_points is None:return new_points,new_counts.astype(np.int64),new_views.astype(np.int32)
    p=np.concatenate([global_points,new_points],axis=0)
    c=np.concatenate([global_counts,new_counts.astype(np.int64)],axis=0)
    vv=np.concatenate([global_views,new_views.astype(np.int32)],axis=0)
    keys=np.floor(p/voxel).astype(np.int32)
    order=np.lexsort((keys[:,2],keys[:,1],keys[:,0]));ks=keys[order]
    first=np.r_[True,np.any(ks[1:]!=ks[:-1],axis=1)];starts=np.flatnonzero(first)
    cs=np.add.reduceat(c[order],starts).astype(np.int64)
    vs=np.add.reduceat(vv[order],starts).astype(np.int32)
    ps=np.add.reduceat((p*c[:,None])[order].astype(np.float64),starts,axis=0)/cs[:,None]
    return ps.astype(np.float32),cs,vs

def stamp_ns(msg):
    s=msg.header.stamp
    return int(s.secs)*1000000000+int(s.nsecs)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('bag');ap.add_argument('output')
    ap.add_argument('--surface-voxel',type=float,default=.08)
    ap.add_argument('--ray-endpoint-voxel',type=float,default=.18)
    ap.add_argument('--max-range',type=float,default=80.)
    ap.add_argument('--min-range',type=float,default=.8)
    ap.add_argument('--merge-every',type=int,default=40)
    args=ap.parse_args()
    out=Path(args.output);out.parent.mkdir(parents=True,exist_ok=True)
    odom={};last_origin=None;surface_batches=[];count_batches=[];view_batches=[];global_p=None;global_c=None;global_v=None
    ray_points=[];ray_origins=[];ray_offsets=[0];ray_stamps=[];cloud_count=0;raw_total=0;surface_total=0;ray_total=0;missing_origin=0
    t0=time.time()
    with rosbag.Bag(args.bag,'r') as bag:
        for topic,msg,_ in bag.read_messages(topics=['/aft_mapped_to_init_vio','/cloud_registered_vio']):
            if topic=='/aft_mapped_to_init_vio':
                k=stamp_ns(msg);o=np.array([msg.pose.pose.position.x,msg.pose.pose.position.y,msg.pose.pose.position.z],np.float32);odom[k]=o;last_origin=o
                if len(odom)>20:
                    for kk in sorted(odom)[:-10]:odom.pop(kk,None)
                continue
            k=stamp_ns(msg);origin=odom.get(k,last_origin)
            if origin is None:missing_origin+=1;continue
            pts=pc_xyz(msg);raw_total+=len(pts)
            finite=np.isfinite(pts).all(axis=1);pts=pts[finite]
            r=np.linalg.norm(pts-origin[None,:],axis=1);pts=pts[(r>=args.min_range)&(r<=args.max_range)]
            surf,sc=voxel_reduce(pts,args.surface_voxel);surface_batches.append(surf);count_batches.append(sc);view_batches.append(np.ones(len(surf),np.int32));surface_total+=len(surf)
            rays,_=voxel_reduce(pts,args.ray_endpoint_voxel);ray_points.append(rays);ray_origins.append(origin.copy());ray_offsets.append(ray_offsets[-1]+len(rays));ray_stamps.append(k);ray_total+=len(rays)
            cloud_count+=1
            if len(surface_batches)>=args.merge_every:
                np_new=np.concatenate(surface_batches,axis=0);nc_new=np.concatenate(count_batches,axis=0)
                nv_new=np.concatenate(view_batches,axis=0);global_p,global_c,global_v=merge_surface(global_p,global_c,global_v,np_new,nc_new,nv_new,args.surface_voxel);surface_batches=[];count_batches=[];view_batches=[]
                print('clouds',cloud_count,'global_surface_cells',len(global_p),'ray_endpoints',ray_total,'elapsed',round(time.time()-t0,1),flush=True)
    if surface_batches:
        global_p,global_c,global_v=merge_surface(global_p,global_c,global_v,np.concatenate(surface_batches,axis=0),np.concatenate(count_batches,axis=0),np.concatenate(view_batches,axis=0),args.surface_voxel)
    rp=np.concatenate(ray_points,axis=0) if ray_points else np.zeros((0,3),np.float32)
    ro=np.stack(ray_origins,axis=0) if ray_origins else np.zeros((0,3),np.float32)
    np.savez_compressed(out,surface_xyz=global_p,surface_hits=global_c.astype(np.int32),surface_views=global_v.astype(np.int32),surface_voxel=np.float32(args.surface_voxel),ray_xyz=rp,ray_origins=ro,ray_offsets=np.asarray(ray_offsets,np.int64),ray_stamps=np.asarray(ray_stamps,np.int64),ray_endpoint_voxel=np.float32(args.ray_endpoint_voxel))
    print('DONE clouds',cloud_count,'raw_points',raw_total,'surface_per_frame',surface_total,'surface_cells',len(global_p),'ray_endpoints',len(rp),'missing_origin',missing_origin,'output_MB',round(os.path.getsize(out)/1e6,2),'elapsed_s',round(time.time()-t0,1))
if __name__=='__main__':main()

#!/usr/bin/env python3
import argparse, csv, math, os, re, struct
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.ndimage import minimum_filter

def load_meta(p):
    d={}
    for line in Path(p).read_text().splitlines():
        if '=' in line:
            k,v=line.split('=',1);d[k]=v
    R=np.array([[float(d[f'pose_{r}{c}']) for c in range(3)] for r in range(3)],np.float32)
    t=np.array([float(d[f'pose_{r}3']) for r in range(3)],np.float32)
    return int(d['frame_index']),int(d['segment_id']),int(d['width']),int(d['height']),float(d['fx']),float(d['fy']),float(d['cx']),float(d['cy']),R,t

def load_raw(path):
    with open(path,'rb') as f:
        h,w=struct.unpack('<ii',f.read(8));return np.frombuffer(f.read(),'<f4').reshape(h,w).copy()

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('authority');ap.add_argument('supervision');ap.add_argument('render_dir');ap.add_argument('aux_dir');ap.add_argument('output_csv')
    ap.add_argument('--min-surface-views',type=int,default=3)
    ap.add_argument('--lidar-fill-radius',type=int,default=2)
    ap.add_argument('--residual-threshold',type=float,default=.010)
    ap.add_argument('--alpha-hole-threshold',type=float,default=.80)
    ap.add_argument('--depth-tol-abs',type=float,default=.25)
    ap.add_argument('--depth-tol-rel',type=float,default=.025)
    ap.add_argument('--mask-output-dir',default='')
    args=ap.parse_args()
    z=np.load(args.authority,mmap_mode='r');surf=np.asarray(z['surface_xyz'],np.float32);views=np.asarray(z['surface_views'],np.int32);surf=surf[views>=args.min_surface_views]
    if args.mask_output_dir: Path(args.mask_output_dir).mkdir(parents=True,exist_ok=True)
    print('stable_surface_points',len(surf),flush=True)
    rows=[];global_counts={'high':0,'lidar':0,'hole':0,'foreground':0,'background':0,'aligned':0,'nol':[0][0]}
    for mp in sorted(Path(args.supervision).glob('*_meta.txt'),key=lambda p:int(p.stem.split('_')[0])):
        fi,seg,W,H,fx,fy,cx,cy,R,t=load_meta(mp);rp=Path(args.render_dir)/f'{fi}.png';gp=Path(args.supervision)/f'{fi}_rgb.png';dp=Path(args.aux_dir)/f'{fi}_depth.f32';apath=Path(args.aux_dir)/f'{fi}_alpha.f32'
        if not (rp.exists() and gp.exists() and dp.exists() and apath.exists()):continue
        render=np.asarray(Image.open(rp).convert('RGB'),np.float32)/255.;gt=np.asarray(Image.open(gp).convert('RGB'),np.float32)/255.;err=np.mean((render-gt)**2,axis=2);alpha=load_raw(apath);D=load_raw(dp);gdepth=np.divide(D,np.maximum(alpha,1e-5))
        pc=(surf-t)@R;zz=pc[:,2];valid=zz>.1;den=np.maximum(zz,1e-6);u=np.rint(fx*pc[:,0]/den+cx).astype(np.int32);v=np.rint(fy*pc[:,1]/den+cy).astype(np.int32);valid&=(u>=0)&(u<W)&(v>=0)&(v<H);u=u[valid];v=v[valid];zz=zz[valid]
        lid=np.full(H*W,np.inf,np.float32);np.minimum.at(lid,v*W+u,zz.astype(np.float32));lid=lid.reshape(H,W)
        if args.lidar_fill_radius>0:lid=minimum_filter(lid,size=2*args.lidar_fill_radius+1,mode='constant',cval=np.inf)
        stable=np.isfinite(lid);high=err>=args.residual_threshold;hl=high&stable;tol=args.depth_tol_abs+args.depth_tol_rel*lid
        hole=hl&(alpha<args.alpha_hole_threshold)
        covered=hl&~hole
        foreground=covered&(gdepth<(lid-tol))
        background=covered&(gdepth>(lid+tol))
        aligned=covered&~foreground&~background
        nol=high&~stable
        counts={k:int(m.sum()) for k,m in [('high',high),('lidar',hl),('hole',hole),('foreground',foreground),('background',background),('aligned',aligned),('nol',nol)]}
        if args.mask_output_dir:
            labels=np.zeros((H,W),np.uint8)
            labels[hole]=1
            labels[foreground]=2
            labels[background]=3
            labels[aligned]=4
            labels[nol]=5
            Image.fromarray(labels,mode='L').save(Path(args.mask_output_dir)/f'{fi}.png')
        mse=float(err.mean());ps=10*math.log10(1/max(mse,1e-12));high_mse=float(err[high].sum()/max(err.sum(),1e-12)) if high.any() else 0
        row=[fi,seg,ps,float(alpha.mean()),int(stable.sum()),counts['high'],counts['lidar'],counts['hole'],counts['foreground'],counts['background'],counts['aligned'],counts['nol'],high_mse]
        rows.append(row)
        for k in global_counts:global_counts[k]+=counts[k]
        print('frame',fi,'seg',seg,'psnr',round(ps,2),'high',counts['high'],'lidar_high',counts['lidar'],'hole',counts['hole'],'fg',counts['foreground'],'bg',counts['background'],'aligned',counts['aligned'],'nol',counts['nol'],flush=True)
    with open(args.output_csv,'w',newline='') as f:
        w=csv.writer(f);w.writerow(['frame','segment','psnr','mean_alpha','stable_lidar_pixels','high_residual','lidar_high','alpha_hole','wrong_foreground','missing_foreground','depth_aligned','no_lidar','high_residual_mse_fraction']);w.writerows(rows)
    print('GLOBAL',global_counts)
    denom=max(global_counts['high'],1);print('fractions_of_high', {k:round(v/denom,4) for k,v in global_counts.items() if k!='high'})
    lden=max(global_counts['lidar'],1);print('fractions_of_lidar_high', {k:round(global_counts[k]/lden,4) for k in ['hole','foreground','background','aligned']})
if __name__=='__main__':main()

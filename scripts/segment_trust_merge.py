#!/usr/bin/env python3
import argparse, glob, math, os, re
from pathlib import Path
import cv2, numpy as np

def parse_ply(p):
    h=[];props=[];n=0
    with open(p,'rb') as f:
        while True:
            b=f.readline()
            if not b: raise RuntimeError('EOF')
            s=b.decode('ascii').rstrip('\n');h.append(s)
            if s.startswith('element vertex '):n=int(s.split()[-1])
            elif s.startswith('property float '):props.append(s.split()[-1])
            elif s=='end_header':return h,props,n,f.tell()

def psnr(im,gt):
    a=im.astype(np.float32)/255.;b=gt.astype(np.float32)/255.;m=float(np.mean((a-b)**2));return 10*math.log10(1/max(m,1e-12))

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--parent-ply',required=True);ap.add_argument('--proposal-ply',required=True);ap.add_argument('--supervision-dir',required=True);ap.add_argument('--parent-render-dir',required=True);ap.add_argument('--proposal-render-dir',required=True);ap.add_argument('--output-ply',required=True);ap.add_argument('--min-delta-db',type=float,default=.005);ap.add_argument('--stats-out',required=True);args=ap.parse_args()
    segvals={}
    for fp in sorted(glob.glob(args.parent_render_dir+'/*.png'),key=lambda p:int(Path(p).stem)):
        fi=int(Path(fp).stem);q=os.path.join(args.proposal_render_dir,f'{fi}.png');mp=os.path.join(args.supervision_dir,f'{fi}_meta.txt');gp=os.path.join(args.supervision_dir,f'{fi}_rgb.png')
        if not (os.path.exists(q) and os.path.exists(mp) and os.path.exists(gp)):continue
        t=Path(mp).read_text();s=int(re.search(r'^segment_id=(\d+)$',t,re.M).group(1));gt=cv2.imread(gp);a=cv2.imread(fp);b=cv2.imread(q)
        if gt is None or a is None or b is None:continue
        segvals.setdefault(s,[]).append((psnr(b,gt)-psnr(a,gt),psnr(a,gt),psnr(b,gt)))
    accepted=[];rejected=[]
    lines=['segment,n,parent_psnr,proposal_psnr,delta,accepted']
    for s in sorted(segvals):
        v=np.array(segvals[s]);d=float(v[:,0].mean());pa=float(v[:,1].mean());pb=float(v[:,2].mean());ok=d>args.min_delta_db
        (accepted if ok else rejected).append(s);lines.append(f'{s},{len(v)},{pa:.8f},{pb:.8f},{d:.8f},{int(ok)}')
    Path(args.stats_out).write_text('\n'.join(lines)+'\n')
    print('accepted',len(accepted),accepted);print('rejected',len(rejected),rejected)
    hp,pp,np_,op=parse_ply(args.parent_ply);hq,pq,nq,oq=parse_ply(args.proposal_ply);assert pp==pq and np_==nq
    A=np.memmap(args.parent_ply,dtype='<f4',mode='r',offset=op,shape=(np_,len(pp)));B=np.memmap(args.proposal_ply,dtype='<f4',mode='r',offset=oq,shape=(nq,len(pq)));ix={k:i for i,k in enumerate(pp)};sa=np.rint(A[:,ix['segment_id']]).astype(np.int32);sb=np.rint(B[:,ix['segment_id']]).astype(np.int32);assert np.array_equal(sa,sb)
    use=np.isin(sa,np.array(accepted,dtype=np.int32));print('proposal_rows',int(use.sum()),'parent_rows',int((~use).sum()))
    os.makedirs(os.path.dirname(os.path.abspath(args.output_ply)),exist_ok=True)
    with open(args.output_ply,'wb') as f:
        f.write(('\n'.join(hp)+'\n').encode('ascii'));chunk=100000
        for lo in range(0,np_,chunk):
            hi=min(np_,lo+chunk);x=np.array(A[lo:hi],copy=True);m=use[lo:hi];x[m]=B[lo:hi][m];f.write(x.astype('<f4',copy=False).tobytes())
    print('output',args.output_ply,os.path.getsize(args.output_ply))
if __name__=='__main__':main()

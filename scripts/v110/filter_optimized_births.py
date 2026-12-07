#!/usr/bin/env python3
import argparse,os,numpy as np

def parse(p):
 h=[];props=[];n=0
 with open(p,'rb') as f:
  while True:
   s=f.readline().decode('ascii').rstrip('\n');h.append(s)
   if s.startswith('element vertex '):n=int(s.split()[-1])
   elif s.startswith('property float '):props.append(s.split()[-1])
   elif s=='end_header':return h,props,n,f.tell()
def main():
 ap=argparse.ArgumentParser();ap.add_argument('parent');ap.add_argument('candidate');ap.add_argument('output');ap.add_argument('--segments',required=True);ap.add_argument('--min-opacity',type=float,default=.05);args=ap.parse_args()
 hp,pp,np_,op=parse(args.parent);hc,pc,nc,oc=parse(args.candidate);assert pp==pc and nc>=np_;P=np.memmap(args.parent,dtype='<f4',mode='r',offset=op,shape=(np_,len(pp)));C=np.memmap(args.candidate,dtype='<f4',mode='r',offset=oc,shape=(nc,len(pc)));ix={k:i for i,k in enumerate(pp)};B=C[np_:];seg=np.rint(B[:,ix['segment_id']]).astype(np.int32);opacity=1/(1+np.exp(-np.clip(B[:,ix['opacity']].astype(np.float64),-30,30)));allowed=np.array([int(x) for x in args.segments.split(',') if x.strip()],np.int32);keep=np.isin(seg,allowed)&(opacity>=args.min_opacity);outn=np_+int(keep.sum());hh=[('element vertex '+str(outn)) if s.startswith('element vertex ') else s for s in hp]
 with open(args.output,'wb') as f:
  f.write(('\n'.join(hh)+'\n').encode('ascii'));chunk=100000
  for lo in range(0,np_,chunk):f.write(np.asarray(P[lo:min(np_,lo+chunk)],dtype='<f4').tobytes())
  f.write(np.asarray(B[keep],dtype='<f4').tobytes())
 print('parent',np_,'birth_total',len(B),'kept',int(keep.sum()),'min_opacity',args.min_opacity,'segments',allowed.tolist(),'output',outn,'MB',os.path.getsize(args.output)/1e6)
if __name__=='__main__':main()

#!/usr/bin/env python3
import argparse, os, re
import numpy as np

def parse(p):
 h=[];props=[];n=0
 with open(p,'rb') as f:
  while True:
   s=f.readline().decode('ascii').rstrip('\n');h.append(s)
   if s.startswith('element vertex '):n=int(s.split()[-1])
   elif s.startswith('property float '):props.append(s.split()[-1])
   elif s=='end_header':return h,props,n,f.tell()
def main():
 ap=argparse.ArgumentParser();ap.add_argument('parent');ap.add_argument('candidate');ap.add_argument('output');ap.add_argument('--segments',required=True);args=ap.parse_args()
 hp,pp,np_,op=parse(args.parent);hc,pc,nc,oc=parse(args.candidate);assert pp==pc and nc>=np_;ix={k:i for i,k in enumerate(pp)};P=np.memmap(args.parent,dtype='<f4',mode='r',offset=op,shape=(np_,len(pp)));C=np.memmap(args.candidate,dtype='<f4',mode='r',offset=oc,shape=(nc,len(pc)));ps=np.rint(P[:,ix['segment_id']]).astype(np.int32);cs=np.rint(C[:,ix['segment_id']]).astype(np.int32);assert np.array_equal(ps,cs[:np_]);allowed=np.array([int(x) for x in args.segments.split(',') if x.strip()],np.int32);mask=np.isin(ps,allowed);birthmask=np.isin(cs[np_:],allowed);outn=np_+int(birthmask.sum());hh=[('element vertex '+str(outn)) if s.startswith('element vertex ') else s for s in hp]
 with open(args.output,'wb') as f:
  f.write(('\n'.join(hh)+'\n').encode('ascii'));chunk=100000
  for lo in range(0,np_,chunk):
   hi=min(np_,lo+chunk);x=np.array(P[lo:hi],copy=True);m=mask[lo:hi];x[m]=C[lo:hi][m];f.write(x.astype('<f4',copy=False).tobytes())
  if birthmask.any():f.write(np.asarray(C[np_:][birthmask],dtype='<f4').tobytes())
 print('segments',allowed.tolist(),'original_updated',int(mask.sum()),'births_kept',int(birthmask.sum()),'output',outn,'MB',os.path.getsize(args.output)/1e6)
if __name__=='__main__':main()

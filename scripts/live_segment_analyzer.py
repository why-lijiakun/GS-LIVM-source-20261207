#!/usr/bin/env python3
import argparse,csv,json,math,os,re,time
from pathlib import Path
ANSI=re.compile(r'\x1b\[[0-9;]*m')
INS=re.compile(r'inserted segment (\d+): (\d+) Gaussians \(model=(\d+), PCA=(\d+), heuristic=(\d+)\)')
ITER=re.compile(r'Iter:\s*(\d+).*?Image Loss:\s*([0-9.]+).*?Splats:\s*(\d+)\s+PSNR:\s*([0-9.]+)\s+SSIM:\s*([0-9.]+)')
REJ=re.compile(r'rejected cached G3Splat attributes for segment (\d+)')
CAP=re.compile(r'capacity-pruned (\d+).*before segment (\d+).*elapsed_ms=(\d+)')

def parse(path):
    segs={}; current=None; rejects=set(); caps={}
    for raw in open(path,errors='ignore'):
        line=ANSI.sub('',raw)
        m=INS.search(line)
        if m:
            current=int(m.group(1)); total,model,pca,heu=map(int,m.groups()[1:])
            segs.setdefault(current,{'samples':[]}).update(total=total,model=model,pca=pca,heuristic=heu)
            continue
        m=ITER.search(line)
        if m and current is not None:
            it,loss,splats,psnr,ssim=m.groups()
            segs.setdefault(current,{'samples':[]})['samples'].append({'iter':int(it),'loss':float(loss),'splats':int(splats),'psnr':float(psnr),'ssim':float(ssim)})
        m=REJ.search(line)
        if m: rejects.add(int(m.group(1)))
        m=CAP.search(line)
        if m: caps[int(m.group(2))]=(int(m.group(1)),int(m.group(3)))
    return segs,rejects,caps

def summary(segs,rejects,caps):
    keys=sorted(segs); rows=[]
    for s in keys:
        d=segs[s]; sm=d.get('samples',[]); n=max(d.get('total',0),1)
        r={'segment':s,'inserted_total':d.get('total',0),'model':d.get('model',0),'pca':d.get('pca',0),'heuristic':d.get('heuristic',0),
           'model_frac':d.get('model',0)/n,'pca_frac':d.get('pca',0)/n,'heuristic_frac':d.get('heuristic',0)/n,
           'iter_samples':len(sm),'ffm_reject':int(s in rejects),'capacity_removed':caps.get(s,(0,0))[0],'capacity_ms':caps.get(s,(0,0))[1]}
        if sm:
            for k in ['psnr','ssim','loss']:
                a=[x[k] for x in sm];r[k+'_first']=a[0];r[k+'_last']=a[-1];r[k+'_mean']=sum(a)/len(a);r[k+'_min']=min(a);r[k+'_max']=max(a)
                aa=sorted(a); r[k+'_median']=(aa[(len(aa)-1)//2]+aa[len(aa)//2])/2
            r['iter_first']=sm[0]['iter'];r['iter_last']=sm[-1]['iter'];r['splats_first']=sm[0]['splats'];r['splats_last']=sm[-1]['splats'];r['splats_delta']=sm[-1]['splats']-sm[0]['splats']
        flags=[]
        if r['ffm_reject']: flags.append('FFM_REJECT')
        if r['heuristic_frac']>=0.50: flags.append('HEURISTIC>=50%')
        if r['inserted_total']>=50000: flags.append('INSERT>=50K')
        if sm and r['psnr_min']<24: flags.append('PSNR_SAMPLE<24')
        if sm and r['psnr_mean']<28: flags.append('PSNR_MEAN<28')
        if r['capacity_removed']>0: flags.append('CAPACITY_PRUNE')
        r['flags']='|'.join(flags)
        rows.append(r)
    return rows

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--log',required=True);ap.add_argument('--reference-log');ap.add_argument('--outdir',required=True);ap.add_argument('--interval',type=float,default=10);ap.add_argument('--follow',action='store_true');args=ap.parse_args()
    out=Path(args.outdir);out.mkdir(parents=True,exist_ok=True)
    while True:
        try:
            segs,rejs,caps=parse(args.log);rows=summary(segs,rejs,caps)
            refs={}
            if args.reference_log and Path(args.reference_log).exists():
                rs,rr,rc=parse(args.reference_log);refs={x['segment']:x for x in summary(rs,rr,rc)}
            for r in rows:
                q=refs.get(r['segment'])
                if q and 'psnr_median' in r and 'psnr_median' in q:
                    r['reference_psnr_median']=q['psnr_median'];r['delta_psnr_median_vs_ref']=r['psnr_median']-q['psnr_median']
                    r['reference_ssim_median']=q['ssim_median'];r['delta_ssim_median_vs_ref']=r['ssim_median']-q['ssim_median']
            if rows:
                fields=[]
                for r in rows:
                    for k in r:
                        if k not in fields:fields.append(k)
                tmp=out/'segment_effects.csv.tmp'
                with open(tmp,'w',newline='') as f:
                    w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
                os.replace(tmp,out/'segment_effects.csv')
                (out/'segment_effects.json').write_text(json.dumps(rows,indent=2))
                last=rows[-1]
                print(time.strftime('%F %T'), 'segment',last['segment'],'samples',last['iter_samples'],'psnr_mean',round(last.get('psnr_mean',float('nan')),3),'psnr_last',round(last.get('psnr_last',float('nan')),3),'flags',last['flags'],flush=True)
        except Exception as e: print('analyzer error',repr(e),flush=True)
        if not args.follow: break
        time.sleep(args.interval)
if __name__=='__main__': main()

#!/usr/bin/env python3
"""Persistent RMGS run supervisor.

This does not modify mapping state. It watches process/PCB/log progress, emits
warnings, captures diagnostics on stalls/fatal errors, and writes an automatic
completion summary against a reference evaluation.
"""
import argparse, json, os, re, subprocess, time
from pathlib import Path

FATAL_RE = re.compile(r'(out of memory|cuda error|segmentation fault|terminate called|std::bad_alloc|killed process|illegal memory access)', re.I)


def read_tail(path, nbytes=512*1024):
    try:
        with open(path,'rb') as f:
            f.seek(0,os.SEEK_END); sz=f.tell(); f.seek(max(0,sz-nbytes)); return f.read().decode(errors='replace')
    except Exception:return ''


def find_pid(match):
    hits=[]
    for ent in os.listdir('/proc'):
        if not ent.isdigit():
            continue
        try:
            raw=Path(f'/proc/{ent}/cmdline').read_bytes()
            argv=[x.decode(errors='replace') for x in raw.split(chr(0).encode()) if x]
            exe=os.path.realpath(f'/proc/{ent}/exe')
        except Exception:
            continue
        if not argv:
            continue
        # Match the target executable itself, never a shell/python command that
        # merely contains the target path in its arguments.
        if argv[0] == match or exe == match or os.path.realpath(argv[0]) == match:
            hits.append(int(ent))
    return max(hits) if hits else None

def progress(log):
    t=read_tail(log)
    out={}
    ms=list(re.finditer(r'Iter:\s*(\d+).*?Splats:\s*(\d+).*?PSNR:\s*([0-9.]+).*?SSIM:\s*([0-9.]+)',t))
    if ms:
        m=ms[-1]; out.update(iter=int(m.group(1)), splats=int(m.group(2)), psnr=float(m.group(3)), ssim=float(m.group(4)))
    ms=list(re.finditer(r'inserted segment (\d+): (\d+) Gaussians',t))
    if ms:
        m=ms[-1]; out.update(segment=int(m.group(1)), segment_inserted=int(m.group(2)))
    ms=list(re.finditer(r'capacity-pruned (\d+).*?before segment (\d+).*?elapsed_ms=(\d+)',t))
    if ms:
        m=ms[-1]; out.update(cap_removed=int(m.group(1)),cap_segment=int(m.group(2)),cap_elapsed_ms=int(m.group(3)))
    fatals=FATAL_RE.findall(t)
    if fatals: out['fatal_tail']=fatals[-1]
    return out


def gpu():
    try:
        s=subprocess.check_output(['nvidia-smi','--query-gpu=memory.used,memory.free,utilization.gpu,temperature.gpu','--format=csv,noheader,nounits'],text=True,stderr=subprocess.DEVNULL,timeout=3).strip().splitlines()[0]
        a=[int(x.strip()) for x in s.split(',')]
        return {'gpu_used_mb':a[0],'gpu_free_mb':a[1],'gpu_util_pct':a[2],'gpu_temp_c':a[3]}
    except:return {}


def diag(pid, log, dest, reason):
    ts=time.strftime('%Y%m%d_%H%M%S')
    p=Path(dest)/f'diagnostic_{ts}_{reason}.txt'
    cmds=[
      ['ps','-p',str(pid),'-o','pid,lstart,etime,stat,pcpu,pmem,rss,vsz,nlwp,wchan:40,cmd'],
      ['ps','-L','-p',str(pid),'-o','tid,stat,pcpu,wchan:45,comm','--sort=-pcpu'],
      ['nvidia-smi']]
    chunks=[f'time={time.strftime("%F %T %z")}\nreason={reason}\npid={pid}\n']
    for c in cmds:
        try: chunks.append('\n$ '+' '.join(c)+'\n'+subprocess.check_output(c,text=True,stderr=subprocess.STDOUT,timeout=8))
        except Exception as e: chunks.append('\n$ '+' '.join(c)+f'\nERROR {e!r}\n')
    chunks.append('\n=== /proc/status ===\n'+(Path(f'/proc/{pid}/status').read_text(errors='replace') if Path(f'/proc/{pid}/status').exists() else 'missing'))
    chunks.append('\n=== log tail ===\n'+read_tail(log,1024*1024))
    p.write_text(''.join(chunks),errors='replace')
    return str(p)


def metric_mean(j,key):
    v=j.get(key)
    return v.get('mean') if isinstance(v,dict) else v


def write_summary(outdir, reference):
    out=Path(outdir); ev=out/'Retail_Street/test_evaluation.json'; target=out/'run_metadata/AUTO_COMPLETION_SUMMARY.txt'
    lines=[f'completed_at={time.strftime("%F %T %z")}']
    if not ev.exists():
        lines.append('evaluation=missing')
        target.write_text('\n'.join(lines)+'\n'); return
    cur=json.loads(ev.read_text())
    ps=metric_mean(cur,'psnr'); ss=metric_mean(cur,'ssim'); lp=metric_mean(cur,'lpips')
    lines += [f'psnr={ps}',f'ssim={ss}',f'lpips={lp}',f'target_28db={"PASS" if ps is not None and ps>=28 else "FAIL"}']
    if reference and Path(reference).exists():
        ref=json.loads(Path(reference).read_text())
        rps=metric_mean(ref,'psnr'); rss=metric_mean(ref,'ssim'); rlp=metric_mean(ref,'lpips')
        lines += [f'reference_psnr={rps}',f'delta_psnr={ps-rps if ps is not None and rps is not None else "NA"}',f'delta_ssim={ss-rss if ss is not None and rss is not None else "NA"}',f'delta_lpips={lp-rlp if lp is not None and rlp is not None else "NA"}']
    target.write_text('\n'.join(map(str,lines))+'\n')


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--match',required=True); ap.add_argument('--log',required=True); ap.add_argument('--outdir',required=True)
    ap.add_argument('--reference-eval',default=''); ap.add_argument('--interval',type=int,default=30); ap.add_argument('--stall-seconds',type=int,default=1200)
    a=ap.parse_args(); meta=Path(a.outdir)/'run_metadata'; meta.mkdir(parents=True,exist_ok=True)
    events=meta/'supervisor_events.jsonl'; last_key=None; last_change=time.time(); last_diag=0; fatal_seen=False
    with events.open('a') as f:f.write(json.dumps({'ts':time.strftime('%FT%T%z'),'event':'supervisor_start'})+'\n')
    while True:
        pid=find_pid(a.match); pr=progress(a.log); g=gpu(); now=time.time()
        key=(pr.get('iter'),pr.get('segment'),pr.get('splats'))
        if key != last_key and any(v is not None for v in key): last_key=key; last_change=now
        evt={'ts':time.strftime('%FT%T%z'),'pid':pid,'progress':pr,'gpu':g,'seconds_without_progress':round(now-last_change,1)}
        with events.open('a') as f:f.write(json.dumps(evt,ensure_ascii=False)+'\n')
        if pr.get('fatal_tail') and not fatal_seen:
            fatal_seen=True
            if pid: diag(pid,a.log,meta,'fatal')
        if pid and now-last_change >= a.stall_seconds and now-last_diag >= a.stall_seconds:
            d=diag(pid,a.log,meta,'stall'); last_diag=now
            with events.open('a') as f:f.write(json.dumps({'ts':time.strftime('%FT%T%z'),'event':'stall_diagnostic','file':d})+'\n')
        # If mapper is gone, allow post-evaluation/export to finish, then summarize.
        if not pid:
            time.sleep(90)
            pid2=find_pid(a.match)
            if not pid2:
                write_summary(a.outdir,a.reference_eval)
                with events.open('a') as f:f.write(json.dumps({'ts':time.strftime('%FT%T%z'),'event':'mapper_gone_summary_written'})+'\n')
                break
        time.sleep(a.interval)

if __name__=='__main__': main()

#!/usr/bin/env python3
"""Monitor an RMGS process through Linux /proc (task_struct/PCB user-space view).

Records process state, CPU time, RSS/VSZ, thread count, context switches,
I/O counters, per-thread wait channels, GPU memory, and RMGS log progress.
The monitor exits after the target process disappears unless --follow-restart is set.
"""
import argparse, csv, json, os, re, subprocess, time
from collections import Counter
from pathlib import Path

CLK_TCK = os.sysconf(os.sysconf_names['SC_CLK_TCK'])
PAGE = os.sysconf('SC_PAGE_SIZE')


def read_text(path):
    try:
        return Path(path).read_text(errors='replace')
    except Exception:
        return ''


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

def kv_status(pid):
    out={}
    for line in read_text(f'/proc/{pid}/status').splitlines():
        if ':' in line:
            k,v=line.split(':',1); out[k]=v.strip()
    return out


def parse_kb(v):
    m=re.match(r'([0-9]+)\s*kB',v or '')
    return int(m.group(1)) if m else 0


def proc_stat(pid):
    s=read_text(f'/proc/{pid}/stat')
    if not s: return {}
    rp=s.rfind(')')
    rest=s[rp+2:].split()
    # fields after comm: field3 is rest[0]
    try:
        return {
            'state':rest[0], 'ppid':int(rest[1]),
            'utime_s':int(rest[11])/CLK_TCK, 'stime_s':int(rest[12])/CLK_TCK,
            'priority':int(rest[15]), 'nice':int(rest[16]), 'threads_stat':int(rest[17]),
            'start_ticks':int(rest[19]), 'vsize_bytes':int(rest[20]),
            'rss_pages':int(rest[21]), 'processor':int(rest[36]) if len(rest)>36 else -1,
        }
    except Exception:
        return {}


def proc_io(pid):
    d={}
    for line in read_text(f'/proc/{pid}/io').splitlines():
        if ':' in line:
            k,v=line.split(':',1)
            try:d[k]=int(v.strip())
            except:pass
    return d


def thread_wchans(pid):
    c=Counter(); states=Counter(); n=0
    task=f'/proc/{pid}/task'
    try:tids=os.listdir(task)
    except:return n,c,states
    for tid in tids:
        if not tid.isdigit():continue
        n+=1
        w=read_text(f'{task}/{tid}/wchan').strip() or '?'; c[w]+=1
        st=kv_status(f'{pid}/task/{tid}') if False else None
        stat=proc_stat_task(pid,tid)
        if stat: states[stat]+=1
    return n,c,states


def proc_stat_task(pid,tid):
    s=read_text(f'/proc/{pid}/task/{tid}/stat')
    if not s:return ''
    rp=s.rfind(')'); rest=s[rp+2:].split()
    return rest[0] if rest else ''


def gpu_mem(pid):
    try:
        out=subprocess.check_output([
            'nvidia-smi','--query-compute-apps=pid,used_memory',
            '--format=csv,noheader,nounits'],stderr=subprocess.DEVNULL,text=True,timeout=2)
        for line in out.splitlines():
            a=[x.strip() for x in line.split(',')]
            if len(a)>=2 and a[0].isdigit() and int(a[0])==pid:
                return int(a[1])
    except Exception:pass
    return 0


def gpu_global():
    try:
        out=subprocess.check_output([
            'nvidia-smi',
            '--query-gpu=memory.used,memory.free,utilization.gpu,temperature.gpu',
            '--format=csv,noheader,nounits'],
            stderr=subprocess.DEVNULL,text=True,timeout=2).strip().splitlines()[0]
        a=[x.strip() for x in out.split(',')]
        return {
            'gpu_used_mb':int(a[0]), 'gpu_free_mb':int(a[1]),
            'gpu_util_pct':int(a[2]), 'gpu_temp_c':int(a[3])
        }
    except Exception:
        return {'gpu_used_mb':0,'gpu_free_mb':0,'gpu_util_pct':0,'gpu_temp_c':0}


def log_progress(path):
    if not path or not os.path.exists(path): return {}
    # Tail only; enough for live state while avoiding rescanning a huge log.
    try:
        with open(path,'rb') as f:
            f.seek(0,os.SEEK_END); size=f.tell(); f.seek(max(0,size-256*1024))
            text=f.read().decode(errors='replace')
    except Exception:return {}
    out={}
    ms=list(re.finditer(r'Iter:\s*(\d+).*?Splats:\s*(\d+).*?PSNR:\s*([0-9.]+).*?SSIM:\s*([0-9.]+)',text))
    if ms:
        m=ms[-1]; out.update(iter=int(m.group(1)),splats=int(m.group(2)),psnr=float(m.group(3)),ssim=float(m.group(4)))
    ms=list(re.finditer(r'inserted segment (\d+): (\d+) Gaussians',text))
    if ms:
        m=ms[-1]; out.update(segment=int(m.group(1)),segment_inserted=int(m.group(2)))
    ms=list(re.finditer(r'capacity-pruned (\d+).*?before segment (\d+).*?elapsed_ms=(\d+)',text))
    if ms:
        m=ms[-1]; out.update(cap_removed=int(m.group(1)),cap_segment=int(m.group(2)),cap_elapsed_ms=int(m.group(3)))
    return out


def snapshot(pid,log):
    st=kv_status(pid); ps=proc_stat(pid); io=proc_io(pid)
    n,wc,states=thread_wchans(pid)
    row={
        'ts':time.strftime('%Y-%m-%dT%H:%M:%S%z'), 'pid':pid,
        'state':ps.get('state',st.get('State','')[:1]), 'ppid':ps.get('ppid',0),
        'cpu_user_s':round(ps.get('utime_s',0),3), 'cpu_sys_s':round(ps.get('stime_s',0),3),
        'cpu_core':ps.get('processor',-1), 'priority':ps.get('priority',0), 'nice':ps.get('nice',0),
        'threads':int(st.get('Threads',n) or n), 'rss_mb':round(parse_kb(st.get('VmRSS'))/1024,1),
        'vms_mb':round(parse_kb(st.get('VmSize'))/1024,1),
        'vol_ctx':int(st.get('voluntary_ctxt_switches','0')), 'invol_ctx':int(st.get('nonvoluntary_ctxt_switches','0')),
        'read_mb':round(io.get('read_bytes',0)/1048576,1), 'write_mb':round(io.get('write_bytes',0)/1048576,1),
        'gpu_mem_mb':gpu_mem(pid),
        'thread_states':dict(states), 'top_wchan':wc.most_common(6),
    }
    row.update(gpu_global())
    row.update(log_progress(log))
    return row


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--pid',type=int)
    ap.add_argument('--match',default='RMGS-SLAM-V87-CAPACITY-BALANCED-LINEAR/devel/lib/gslivm/livo_node')
    ap.add_argument('--log',default='')
    ap.add_argument('--interval',type=float,default=5.0)
    ap.add_argument('--output',default='pcb_monitor.jsonl')
    ap.add_argument('--follow-restart',action='store_true')
    args=ap.parse_args()
    out=Path(args.output); out.parent.mkdir(parents=True,exist_ok=True)
    pid=args.pid
    while True:
        if not pid or not os.path.exists(f'/proc/{pid}'):
            pid=find_pid(args.match)
            if not pid:
                if args.follow_restart:
                    time.sleep(args.interval); continue
                print('target process not found'); break
            print(f'attach pid={pid}')
        try:
            row=snapshot(pid,args.log)
        except Exception as e:
            row={'ts':time.strftime('%Y-%m-%dT%H:%M:%S%z'),'pid':pid,'monitor_error':repr(e)}
        with out.open('a') as f:f.write(json.dumps(row,ensure_ascii=False)+'\n')
        compact={k:row.get(k) for k in ['ts','pid','state','cpu_core','threads','rss_mb','gpu_mem_mb','gpu_used_mb','gpu_free_mb','gpu_util_pct','iter','segment','splats','psnr','cap_segment','cap_elapsed_ms'] if k in row}
        compact['top_wchan']=row.get('top_wchan',[])[:3]
        print(json.dumps(compact,ensure_ascii=False),flush=True)
        time.sleep(args.interval)
        if not os.path.exists(f'/proc/{pid}'):
            if args.follow_restart: pid=None
            else:
                print(f'pid {pid} exited'); break

if __name__=='__main__': main()

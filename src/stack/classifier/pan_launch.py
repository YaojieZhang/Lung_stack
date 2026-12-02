"""Schedule independent task workers on GPUs with utilization below 90 percent."""
import argparse
import fcntl
import os
import subprocess
import sys
import time
from pathlib import Path

from .pan_experiment import BRANCHES, paired_report
from .pan_prepare import CONFIG,TASKS,load
from .pan_registry import read_config,save_json
from .pan_ssl import code_fingerprint

SENSITIVITY = {'pre_tumor':'GSE205335','pre_pbmc':'GSE317309','post_immune_t':'GSE229353'}


def query(kind, fields):
    output = subprocess.check_output(['nvidia-smi',f'--query-{kind}={fields}',
                                      '--format=csv,noheader,nounits'],text=True)
    return [[x.strip() for x in r.split(',')] for r in output.splitlines() if r.strip()]


def eligible_devices():
    allowed = os.environ.get('PAN_GPU_IDS','auto')
    assigned = os.environ.get('CUDA_VISIBLE_DEVICES')
    devices = query('gpu','index,uuid,utilization.gpu')
    def matches(spec,index,uid):
        return spec is None or spec=='auto' or any(v==index or uid.startswith(v) for v in spec.split(',') if v)
    return [(i,uid) for i,uid,util in devices
            if matches(allowed,i,uid) and matches(assigned,i,uid) and
            util.isdigit() and int(util)<90]


def run_queue(jobs, directory, cfg):
    pending=list(jobs)
    active={}
    results={}
    failures={}
    retries={}
    leases=Path(cfg['cache'])/'gpu_locks'
    leases.mkdir(parents=True,exist_ok=True)
    while pending or active:
        for uid,(proc,lease,job,index) in list(active.items()):
            code=proc.poll()
            if code is None:
                continue
            lease.close()
            del active[uid]
            if code:
                log_path = directory/(job_name(job)+'.log')
                with log_path.open('rb') as stream:
                    stream.seek(max(0,log_path.stat().st_size-12000))
                    tail=stream.read().decode(errors='replace').lower()
                if 'cuda out of memory' in tail and retries.get(job,0)<2:
                    retries[job]=retries.get(job,0)+1
                    pending.append(job)
                else:
                    failures[job_name(job)]=dict(code=code,log=str(log_path))
                continue
            results[job]=Path(load(directory/(job_name(job)+'.json'))['output'])
        candidates = eligible_devices() if pending else []
        for index,uid in candidates:
            busy_tasks={entry[2][0] for entry in active.values()}
            job=next((j for j in pending if j[0] not in busy_tasks),None)
            if job is None or uid in active:
                continue
            lease=(leases/(uid+'.lock')).open('a')
            try:
                fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:
                lease.close()
                continue
            if (index,uid) not in eligible_devices():
                lease.close()
                continue
            task,branch,excluded=job
            name=job_name(job)
            command=[sys.executable,'-u','-m','stack.classifier.pan_experiment',task,branch,
                     '--receipt',str(directory/(name+'.json'))]
            for src in excluded:
                command.extend(['--exclude-source',src])
            with (directory/(name+'.log')).open('a') as log:
                proc=subprocess.Popen(command,env=dict(os.environ,CUDA_VISIBLE_DEVICES=uid),
                                      stdout=log,stderr=subprocess.STDOUT,pass_fds=(lease.fileno(),))
            pending.remove(job)
            active[uid]=(proc,lease,job,index)
            print('Started GPU',index, name,'PID',proc.pid,flush=True)
        save_json(directory/'status.json',dict(pending=[job_name(j) for j in pending],
                  running=[dict(gpu=i,pid=p.pid,job=job_name(j)) for p,_,j,i in active.values()],
                  completed=[job_name(j) for j in results],failed=failures,updated=time.time()))
        if active or pending:
            time.sleep(15)
    if failures:
        raise RuntimeError(f"Worker failures recorded in {directory}/status.json: {list(failures)}")
    return results


def job_name(job):
    task,branch,excluded=job
    return '_'.join([task,branch,*excluded])


def report(results,directory):
    for (task,branch,excluded),a in results.items():
        b=results.get((task,'ssl_adapted',excluded))
        if branch=='frozen_base' and b:
            paired_report(a,b,directory/('delta_'+'_'.join([task,*excluded])+'.json'))
    for branch in BRANCHES:
        a=results.get(('post_t',branch,()))
        b=results.get(('post_immune_t',branch,()))
        if a and b:
            paired_report(a,b,directory/('mixed_vs_T_'+branch+'.json'),common_only=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--exclude-source',action='append',default=[])
    args=parser.parse_args()
    tasks=os.environ.get('PAN_TASKS',','.join(TASKS)).split(',')
    branches=os.environ.get('PAN_BRANCHES',','.join(BRANCHES)).split(',')
    if set(tasks)-set(TASKS) or set(branches)-set(BRANCHES) or len(tasks)!=len(set(tasks)) or len(branches)!=len(set(branches)):
        parser.error('Unknown or repeated task/branch')
    exclusions=tuple(sorted(set(args.exclude_source)))
    for t in tasks:
        if set(exclusions)-set(read_config(CONFIG/(t+'.yaml'))['sources']):
            parser.error(f'Exclusions do not apply to {t}')
    cfg=read_config(CONFIG/'pre_tumor.yaml')
    root=Path(cfg['output'])
    stamp=root/'smoke_cuda.json'
    prepared=load(Path(cfg['cache'])/'prepared.json')
    if not stamp.exists() or (load(stamp)['implementation'],load(stamp)['registry'])!=(code_fingerprint(),prepared['registries']):
        raise RuntimeError('Run smoke for the prepared snapshot and current implementation first')
    directory=root/'logs'/f'{time.strftime("%Y%m%d-%H%M%S")}-{os.getpid()}'
    directory.mkdir(parents=True)
    jobs=[(t,b,exclusions) for b in branches for t in tasks]
    print('Queue',directory.resolve(), 'jobs',len(jobs),flush=True)
    result=run_queue(jobs,directory,cfg)
    report(result,directory)
    if not exclusions and set(tasks)==set(TASKS) and set(branches)==set(BRANCHES):
        sens=[(t,b,(src,)) for t,src in SENSITIVITY.items() for b in branches]
        result.update(run_queue(sens,directory,cfg))
        report(result,directory)
    save_json(directory/'completed.json',{job_name(j):str(p) for j,p in result.items()})


if __name__=='__main__':
    main()

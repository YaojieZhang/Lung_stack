"""Run one dated task/branch from an audited snapshot."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from .pan_cache import SetCache, file_hash, lock
from .pan_prepare import CONFIG, TASKS, load, make_folds, preparation_version
from .pan_registry import digest, read_config, registry_version, save_json
from .pan_ssl import adapt, code_fingerprint
from .pan_train import run, score

BRANCHES = ('frozen_base','ssl_adapted')


def artifact_hashes(dest, cfg, folds):
    required = ['run_config.json','ssl_manifest.json','splits.json','oof_predictions.csv',
                'cohort_metrics.json','prior_baseline.json','selection_table.json','final_head.pt',
                'locked.json','final_curve.json','challenges.json']
    if 'GSE185204' in cfg.get('challenges',{}):
        required.append('challenge_region_sensitivity.json')
    for family in folds:
        if family=='final':
            continue
        required.append(f'folds/{family}/encoder.json')
        for head in cfg['heads']:
            for lr in cfg['lrs']:
                stem = f'folds/{family}/{head}_{lr:g}'
                required.extend([stem+'.pt',stem+'_curve.json'])
    if any(not (dest/key).is_file() for key in required):
        return None
    return {key:file_hash(dest/key,cfg['cache']) for key in required}


def train_task(task, branch, excluded, device='cuda'):
    device = torch.device(device)
    if device.type=='cuda' and not torch.cuda.is_available():
        raise RuntimeError('GPU not available in training worker')
    cfg = read_config(CONFIG/(task+'.yaml'))
    root = Path(cfg['cache'])
    with lock(root/'prepare.lock'):
        prepared = load(root/'prepared.json')
        registry = load(root/'registries'/task/'registry.json')
        pool = load(root/'ssl_pool.json')
        scope = load(root/'identity_scope.json')
        if (prepared['implementation']!=preparation_version() or digest(registry)!=prepared['registries'][task] or digest(scope)!=prepared['scope'] or
            digest(pool)!=prepared['pool'] or registry['config_hash']!=digest(cfg) or
            registry['registry_version']!=registry_version()):
            raise ValueError('Stale prepared manifest; run prepare')
        import yaml
        if digest(yaml.safe_load((CONFIG/'source_schema.yaml').read_text()))!=prepared['schema']:
            raise ValueError('Source schema changed; run prepare')
        for name,sha in zip(('workbook','paired_workbook'),prepared['workbooks']):
            if file_hash(cfg[name],root)!=sha:
                raise ValueError(f'Workbook changed: {name}')
        folds = make_folds(cfg,registry['records'],pool,scope,excluded)
        if not excluded and folds!=load(root/'registries'/task/'splits.json'):
            raise ValueError('Fold manifests differ from prepare')
        schema = load(root/'source_schema.json')
        for info in schema.values():
            st = Path(info['path']).stat()
            if (st.st_size,st.st_mtime_ns)!=(info['size'],info['mtime']) or file_hash(info['path'],root)!=info['source_sha256']:
                raise ValueError(f"Source changed: {info['path']}")
    cfg.update(branch=branch,implementation_sha=code_fingerprint())
    initial = file_hash(cfg['checkpoint'],root)
    uid = digest(cfg,prepared,folds,initial,file_hash(cfg['genelist'],root),str(torch.__version__))
    dest = Path(cfg['output'])/task/branch/uid[:20]
    excl_families = {cfg['families'].get(s,s) for s in excluded}
    rows = [r for r in registry['records'] if r['family'] not in excl_families]
    def provider(name):
        checkpoint = cfg['checkpoint']
        if branch=='ssl_adapted':
            records = [pool[i] for i in folds[name]['ssl_indices']]
            if digest(records)!=folds[name]['ssl_manifest_sha']:
                raise ValueError('SSL membership changed')
            checkpoint = str(adapt(cfg,records,device))
        return SetCache(dict(cfg,checkpoint=checkpoint),device)
    with lock(dest/'run.lock'):
        marker = dest/'completed.json'
        previous = load(marker) if marker.is_file() else {}
        if (previous.get('run_id')!=uid or not previous.get('artifacts')
                or artifact_hashes(dest,cfg,folds)!=previous['artifacts']):
            save_json(dest/'run_config.json',dict(config=cfg,run_id=uid,excluded=excluded,
                      registry=prepared['registries'][task],initial_sha256=initial,
                      torch_version=str(torch.__version__),device=str(device)))
            save_json(dest/'ssl_manifest.json',dict(pool_sha=prepared['pool'],folds=folds))
            run(cfg,rows,None,dest,device,cache_for_fold=provider,expected_splits=folds)
            hashes = artifact_hashes(dest,cfg,folds)
            if not hashes:
                raise ValueError('Incomplete output artifacts')
            save_json(marker,dict(task=task,branch=branch,run_id=uid,folds=len(folds)-1,artifacts=hashes))
    print('Completed',dest,flush=True)
    return dest


def read_primary(path):
    with (path/'oof_predictions.csv').open() as stream:
        return {r['patient']:dict(r,y=int(r['y']),p_R=float(r['p_R'])) for r in csv.DictReader(stream)
                if r['head']=='layernorm_linear' and float(r['lr'])==5e-5}


def paired_report(a,b,path,common_only=False):
    x,y = read_primary(a),read_primary(b)
    if not common_only and x.keys()!=y.keys():
        raise ValueError('Different OOF patients')
    common = sorted(x.keys() & y.keys())
    groups = defaultdict(list)
    for key in common:
        l,r = x[key],y[key]
        if (l['family'],l['y'])!=(r['family'],r['y']) or (not common_only and l['eval_plan']!=r['eval_plan']):
            raise ValueError(f'Unpaired OOF inputs: {key}')
        groups[l['family']].append(key)
    rows = []
    for family, ids in sorted(groups.items()):
        left,right = [score([arm[k] for k in ids]) for arm in (x,y)]
        delta = {m:(None if left[m] is None else right[m]-left[m]) for m in ('balanced_accuracy','brier','nll')}
        rows.append(dict(family=family,patients=len(ids),r=left['r'],nr=left['nr'],delta=delta))
    dual = [r['delta']['balanced_accuracy'] for r in rows if r['delta']['balanced_accuracy'] is not None]
    left,right = [score([arm[k] for k in common]) for arm in (x,y)]
    rng = np.random.default_rng(1126)
    bootstrap = np.zeros((2000,3))
    for ids in groups.values():
        truth = np.asarray([x[k]['y'] for k in ids])
        pa,pb = (np.asarray([arm[k]['p_R'] for k in ids]) for arm in (x,y))
        correct = ((pb>.5)==truth).astype(float) - ((pa>.5)==truth).astype(float)
        brier = (pb-truth)**2-(pa-truth)**2
        def nll(p):
            return -np.log(np.clip(np.where(truth,p,1-p),1e-12,1))
        log_loss = nll(pb)-nll(pa)
        classes = np.unique(truth)
        for label in classes:
            members = np.flatnonzero(truth==label)
            draw = rng.choice(members,(len(bootstrap),len(members)),replace=True)
            if len(classes)==2:
                bootstrap[:,0] += correct[draw].mean(1)/(2*len(dual))
            bootstrap[:,1] += brier[draw].sum(1)/len(common)
            bootstrap[:,2] += log_loss[draw].sum(1)/len(common)
    intervals = {name:np.quantile(bootstrap[:,i],[.025,.975]).tolist()
                 for i,name in enumerate(('mean_delta_BA','paired_patient_delta_Brier','paired_patient_delta_NLL'))}
    if not dual:
        intervals['mean_delta_BA'] = None
    save_json(path,dict(left=str(a),right=str(b),patients=len(common),mean_delta_BA=np.mean(dual) if dual else None,
                       paired_patient_delta_Brier=right['brier']-left['brier'],
                       paired_patient_delta_NLL=right['nll']-left['nll'],cohorts=rows,
                       paired_stratified_bootstrap_95=intervals,bootstrap_draws=len(bootstrap)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('task',choices=TASKS)
    parser.add_argument('branch',choices=BRANCHES)
    parser.add_argument('--exclude-source',action='append',default=[])
    parser.add_argument('--receipt',type=Path)
    args = parser.parse_args()
    out = train_task(args.task,args.branch,sorted(set(args.exclude_source)))
    if args.receipt:
        save_json(args.receipt,dict(output=str(out.resolve())))


if __name__=='__main__':
    main()

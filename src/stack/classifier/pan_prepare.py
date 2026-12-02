"""Prepare the dated NSCLC snapshot and audit the unlabeled pool before fitting."""
import csv
import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
import pickle
import re
from collections import Counter, defaultdict
from pathlib import Path

import h5py
import numpy as np
import yaml

from .pan_cache import file_hash, lock
from .pan_expression import InvalidCounts, build_store, gtf_symbols
from .pan_registry import atomic, digest, prepare, read_config, save_json, values, workbook_rows

CONFIG = Path(__file__).resolve().parents[3]/'configs/classifier/pan_ici_20261126'
TASKS = ('pre_tumor','pre_pbmc','post_tumor','post_t','post_immune_t')
def preparation_version():
    files = ('pan_prepare.py','pan_expression.py','pan_registry.py')
    return digest([hashlib.sha256(Path(__file__).with_name(f).read_bytes()).hexdigest() for f in files])



def load(path):
    return json.loads(Path(path).read_text())


def key(r):
    return r['dataset'], str(r['patient_ids']), str(r['sample_ids'])


def snapshot(cfg):
    from openpyxl import load_workbook
    for name, check in [('workbook','workbook_sha256'),('paired_workbook','paired_sha256'),('gtf','gtf_sha256')]:
        if file_hash(cfg[name], cfg['cache']) != cfg[check]:
            raise ValueError(f'Snapshot mismatch: {name}')
    wb = load_workbook(cfg['workbook'], read_only=True, data_only=True)
    paired = load_workbook(cfg['paired_workbook'], read_only=True, data_only=True)
    try:
        main = workbook_rows(wb['sheet1'])
        pairs = workbook_rows(paired['样本判定'])
        patients = workbook_rows(paired['患者明细'])
        paths = {r['dataset']:r['source_h5ad'] for r in workbook_rows(wb['sheet2'])}
        provenance = workbook_rows(paired['数据来源'])
        for r in provenance:
            stat = Path(r['h5ad']).stat()
            if (stat.st_size,stat.st_mtime_ns)!=(int(r['source_size']),int(r['source_mtime_ns'])):
                raise ValueError(f"Workbook/source fingerprint mismatch: {r['dataset']}")
        if paths != {r['dataset']:r['h5ad'] for r in provenance}:
            raise ValueError('Workbook paths disagree')
    finally:
        wb.close()
        paired.close()
    keyed = {key(r):r for r in main}
    if len(keyed)!=len(main) or len(pairs)!=len(main) or {key(r) for r in pairs}!=set(keyed):
        raise ValueError('Workbook specimen keys are not one to one')
    if Counter(k[:2] for k in keyed) != {(r['dataset'],str(r['patient_ids'])):r['sample_count'] for r in patients}:
        raise ValueError('Paired patient membership differs')
    rows = []
    for r in pairs:
        k = key(r)
        if any(r[n]!=keyed[k][n] for n in ('tissue','timepoint','treatment','cell_count')):
            raise ValueError(f'Workbook metadata disagree for {k}')
        # Explicit projection: response, treatment and time are not SSL inputs.
        rows.append(dict(source=k[0], local_patient=k[1], sample=k[2], site=r['tissue'],
                         cells=int(r['cell_count']),candidate=bool(r['lung_tumor'] or r['metastasis'])))
    pool = [r for r in rows if r['candidate']]
    if (len(paths),len(rows),len(patients),len(pool),sum(r['cells'] for r in pool)) != (61,2274,1684,1809,11695320):
        raise ValueError('Unexpected workbook denominator')
    return paths, rows


def check_dedup(paths):
    root = CONFIG.parents[2]/'outputs'
    names = {'HJJ_NSCLC':'In House-NSCLC-136','NG_yyl':'In House-NSCLC-19','GSE207422':'GSE207422'}
    retained = set()
    for name, source in names.items():
        rows = load(root/'deduplication/inhouse_1126'/f'{name}.json')['removed']
        with h5py.File(paths[source]) as f:
            if set(values(f['obs'], 'patient_ids')) & {r['patient'] for r in rows}:
                raise ValueError(f'Deleted patient present in {source}')
            retained.update((source,s) for s in set(values(f['obs'],'sample_ids')))
    pairs = root/'figures/pan_ici_v3_loco_audit_261125/inhouse_metadata/full_specimen_expression_evidence.csv'
    with pairs.open() as stream:
        rows = list(csv.DictReader(stream))
    if len(rows)!=25 or any(sum((r['source_'+s],r['sample_'+s]) in retained for s in 'ab')!=1 for r in rows):
        raise ValueError('Known duplicate pair does not have exactly one retained endpoint')


def save_index(root, ids):
    ids = np.asarray(ids, dtype='<i8')
    checksum = hashlib.sha256(ids.tobytes()).hexdigest()
    path = root/'indices'/(checksum+'.npy')
    if not path.exists():
        atomic(path, lambda f: np.save(f,ids))
    return dict(indices=str(path.resolve()),index_hash=checksum,n=len(ids))


def summarize(rows):
    return dict(sources=len({r['source'] for r in rows}),patients=len({r['patient'] for r in rows}),
                specimens=len(rows), cells=sum(r['n'] for r in rows),
                sites=dict(Counter(r['site'] for r in rows)),
                specimens_by_source=dict(Counter(r['source'] for r in rows)))


def identities(cfg, row):
    src = row['source']
    p = src+'/'+row['local_patient']
    s = src+'/'+row['sample']
    return dict(family=cfg['families'].get(src,src),patient=cfg['patient_crosswalk'].get(p,p),
                specimen=cfg['specimen_crosswalk'].get(s,s))


def prepare_source(cfg, rows, path, schema, supervised, root, target, mapping):
    import pandas as pd
    src = rows[0]['source']
    path = Path(path).resolve()
    stat = path.stat()
    if path.name != schema['filename']:
        raise ValueError(f'Source file changed: {src}')
    info = dict(schema, source=src, path=str(path), size=stat.st_size,mtime=stat.st_mtime_ns,
                source_sha256=file_hash(path,cfg['cache']))
    indices, evidence, excluded = {}, {}, []
    with h5py.File(path) as f:
        obs = f['obs']
        samples = values(obs,'sample_ids')
        patients = values(obs,'patient_ids')
        groups = pd.Series(samples).groupby(samples,sort=False).indices
        human = (values(obs,schema['obs_species'])=='Homo sapiens'
                 if 'obs_species' in schema else np.ones(len(samples),bool))
        gsm_keys = [k for k in obs if k.lower() in {'gsm','gsm_id','source_gsm','geo_accession'}]
        gsm_values = [values(obs,k) for k in gsm_keys]
        selected = np.zeros(len(samples),bool)
        for row in rows:
            sample = row['sample']
            ids = groups.get(sample, [])
            if len(ids)!=row['cells'] or set(patients[ids])!={row['local_patient']}:
                raise ValueError(f'{src}/{sample}: workbook and obs disagree')
            gsms = set(re.findall(r'GSM\d+',sample))
            for arr in gsm_values:
                for value in set(arr[ids]):
                    gsms.update(re.findall(r'GSM\d+',str(value)))
            evidence[sample] = sorted(gsms)
            if not row['candidate'] and sample not in supervised:
                continue
            if schema.get('exclude_ssl') and row['candidate']:
                excluded.append(dict(source=src,sample=sample,reason=schema['exclude_ssl']))
                if sample not in supervised:
                    continue
            ids = ids[human[ids]]
            indices[sample] = ids
            selected[ids] = True
        if not selected.any():
            return info, [], excluded, evidence
        try:
            store, stats = build_store(f,schema,selected,target,mapping,root,info['source_sha256'])
        except InvalidCounts as exc:
            if supervised:
                raise ValueError(f'{src}: supervised counts validation failed: {exc}') from exc
            excluded.extend(dict(source=src,sample=s,reason=str(exc)) for s in indices)
            return info, [], excluded, evidence
    if (path.stat().st_size,path.stat().st_mtime_ns)!=(info['size'],info['mtime']):
        raise ValueError(f'{src} changed during preparation')
    ptr = np.load(Path(store)/'ptr.npy',mmap_mode='r')
    info.update(store=store, **stats)
    records = []
    for row in rows:
        s = row['sample']
        if not row['candidate'] or s not in indices or schema.get('exclude_ssl'):
            continue
        ids = indices[s]
        ids = ids[ptr[ids+1]>ptr[ids]]
        if not len(ids):
            excluded.append(dict(source=src,sample=s,reason='empty human nonzero-count view'))
            continue
        records.append(dict(source=src,sample=s,site=row['site'],**identities(cfg,row),**save_index(root,ids),
                            gsms=evidence[s], path=str(path),store=store,source_sha256=info['source_sha256'],
                            input_cells=row['cells'],filtered_cells=row['cells']-len(ids)))
    return info, records, excluded, evidence


def fold_spec(cfg, registry, pool, scope, heldout=None, excluded=()):
    families = cfg['families']
    excluded_families = {families.get(s,s) for s in excluded}
    blocked_families = {families.get(s,s) for s in cfg['ssl_banned']} | excluded_families
    if heldout:
        blocked_families.add(heldout)
    # A shared identified library/specimen in a second publication links its family
    # to the embargo even if a different patient prefix was assigned there.
    by_alias = defaultdict(set)
    for r in scope:
        for alias in (r['specimen'],*r['gsms']):
            by_alias[alias].add(r['family'])
    links = [families for families in by_alias.values() if len(families)>1]
    while True:
        old = len(blocked_families)
        for family_set in links:
            if blocked_families & family_set:
                blocked_families.update(family_set)
        if len(blocked_families)==old:
            break
    blocked = [r for r in scope if r['family'] in blocked_families]
    uids = {r['patient'] for r in blocked}
    specimens = {r['specimen'] for r in blocked}
    gsms = {g for r in blocked for g in r['gsms']}
    physical = {(r['path'],r['sample']) for r in blocked}
    exclusions = defaultdict(list)
    global_ban = {families.get(s,s) for s in cfg['ssl_banned']}
    ssl = []
    for i,r in enumerate(pool):
        if r['family'] in global_ban:
            reason = 'global_challenge_family'
        elif r['family'] == heldout:
            reason = 'heldout_family'
        elif r['family'] in excluded_families:
            reason = 'explicit_exclusion'
        elif r['family'] in blocked_families:
            reason = 'linked_family'
        elif r['patient'] in uids:
            reason = 'patient_alias'
        elif r['specimen'] in specimens or gsms.intersection(r['gsms']) or (r['path'],r['sample']) in physical:
            reason = 'specimen_alias'
        else:
            ssl.append(i)
            continue
        exclusions[reason].append(i)
    if not ssl:
        raise ValueError('Empty eligible SSL pool')
    # Within a physical H5AD an obs row has exactly one validated specimen ID.
    # Disjoint (resolved path, sample) implies disjoint cell-row ranges/views.
    dev = [r for r in registry if r['role']=='dev' and r['family'] not in excluded_families]
    train = [r for r in dev if r['family']!=heldout]
    test = [r for r in dev if r['family']==heldout]
    challenges = [r for r in registry if r['role']=='challenge']
    for eval_rows in (test,challenges):
        for axis in ('family','patient','specimen'):
            if {r[axis] for r in train} & {r[axis] for r in eval_rows}:
                raise ValueError(f'Supervised leakage on {axis}')
        if ({g for r in train for g in r['gsms']} & {g for r in eval_rows for g in r['gsms']} or
            {(r['path'],r['sample']) for r in train} & {(r['path'],r['sample']) for r in eval_rows}):
            raise ValueError('Supervised overlap by GSM or physical specimen')
    if set(r['y'] for r in train)!={0,1}:
        raise ValueError('Training fold needs both classes')
    return dict(train=sorted({r['patient'] for r in train}),test=sorted({r['patient'] for r in test}),
                challenge=sorted({r['patient'] for r in challenges}),ssl_indices=ssl,
                excluded_pool_indices=dict(exclusions),ssl_manifest_sha=digest([pool[i] for i in ssl]), counts=summarize([pool[i] for i in ssl]),
                forbidden_families=sorted(blocked_families),forbidden_patients=sorted(uids),
                forbidden_specimens=sorted(specimens),forbidden_gsms=sorted(gsms))


def prepare_all():
    cfg = read_config(CONFIG/'pre_tumor.yaml')
    root = Path(cfg['cache'])
    with lock(root/'prepare.lock'):
        version = preparation_version()
        paths, rows = snapshot(cfg)
        check_dedup(paths)
        schema = yaml.safe_load((CONFIG/'source_schema.yaml').read_text())
        if set(schema)!=set(paths):
            raise ValueError('Source schema coverage differs')
        registries = {}
        sup = defaultdict(set)
        for task in TASKS:
            task_cfg = read_config(CONFIG/(task+'.yaml'))
            dest = root/'registries'/task
            prepare(task_cfg,dest)
            reg = load(dest/'registry.json')
            if ({s:x[::-1] for s,x in reg['counts_NR_R'].items()} != task_cfg['expected_R_NR'] or
                sum(r['role']=='dev' for r in reg['records']) != task_cfg['dev_specimens']):
                raise ValueError(f'{task}: supervised snapshot counts differ')
            registries[task] = reg
            for r in reg['records']:
                sup[r['source']].add(r['sample'])
        mapping = gtf_symbols(cfg['gtf'])
        with open(cfg['genelist'],'rb') as stream:
            target = pickle.load(stream)
        by_source = defaultdict(list)
        for r in rows:
            by_source[r['source']].append(r)
        sources, pool, exclusions, scope = {}, [], [], []
        with ThreadPoolExecutor(max_workers=int(os.environ.get('PAN_PREPARE_WORKERS','4'))) as workers:
            jobs = {workers.submit(prepare_source,cfg,group,paths[source],schema[source],
                                       sup[source],root,target,mapping):source for source,group in by_source.items()}
            for job in as_completed(jobs):
                source = jobs[job]
                info, records, dropped, evidence = job.result()
                print('QC complete',source,len(records),len(dropped),flush=True)
                sources[source] = info
                pool.extend(records)
                exclusions.extend(dropped)
                scope.extend(dict(source=source,sample=r['sample'],path=info['path'],
                                  **identities(cfg,r),gsms=evidence[r['sample']]) for r in by_source[source])
        # A shared GSM/canonical specimen across publications needs one representative.
        # With unresolved cross-source identity keep both out of SSL.
        owners = defaultdict(set)
        for r in scope:
            for tag in [r['specimen'], *r['gsms']]:
                owners[tag].add((r['source'],r['sample']))
        ambiguous = {key for keys in owners.values() if len({src for src,_ in keys})>1 for key in keys}
        exclusions.extend(dict(source=r['source'],sample=r['sample'],reason='shared specimen/GSM pending resolution')
                          for r in pool if (r['source'],r['sample']) in ambiguous)
        pool = sorted((r for r in pool if (r['source'],r['sample']) not in ambiguous),
                      key=lambda r:(r['source'],r['sample']))
        scope.sort(key=lambda r:(r['source'],r['sample']))
        exclusions.sort(key=lambda r:(r['source'],r['sample']))
        lookup = {(r['source'],r['sample']):r for r in scope}
        save_json(root/'ssl_candidates.json', [r for r in rows if r['candidate']])
        save_json(root/'ssl_pool.json', pool)
        save_json(root/'exclusions.json', exclusions)
        save_json(root/'identity_scope.json',scope)
        save_json(root/'source_schema.json',sources)
        hjj = sources['In House-NSCLC-136']
        if (hjj['slot'],hjj['gene_key'],hjj['matched'])!=('X','gene_name',14677):
            raise ValueError('HJJ count slot or target gene coverage differs')
        if len(pool)+len(exclusions)!=1809:
            raise ValueError('SSL specimen accounting differs from the candidate denominator')
        for task, reg in registries.items():
            task_cfg = read_config(CONFIG/(task+'.yaml'))
            for r in reg['records']:
                info = sources[r['source']]
                identity = lookup[r['source'],r['sample']]
                if info['slot']!=r['slot'] or info['gene_key']!=r['gene_key']:
                    raise ValueError(f"Supervised expression schema differs: {r['source']}")
                r.update(store=info['store'],source_sha256=info['source_sha256'],
                         specimen=identity['specimen'],gsms=identity['gsms'])
            dest = root/'registries'/task
            save_json(dest/'registry.json',reg)
            folds = make_folds(task_cfg,reg['records'],pool,scope,[])
            save_json(dest/'splits.json',folds)
        save_json(root/'prepared.json',dict(workbooks=[cfg['workbook_sha256'],cfg['paired_sha256']],
                  gtf=cfg['gtf_sha256'],schema=digest(schema),implementation=version, pool=digest(pool),scope=digest(scope),
                  registries={t:digest(r) for t,r in registries.items()}, counts=summarize(pool),
                  excluded=len(exclusions),candidates=1809))
        print('Prepared',summarize(pool),flush=True)


def make_folds(cfg, records, pool, scope, excluded):
    if set(excluded)-set(cfg['sources']):
        raise ValueError('Unknown development source in exclusion list')
    excluded_families = {cfg['families'].get(s,s) for s in excluded}
    families = sorted({r['family'] for r in records if r['role']=='dev'}-excluded_families)
    if len(families)<2:
        raise ValueError('LOCO requires two remaining families')
    return {h or 'final':fold_spec(cfg,records,pool,scope,h,excluded) for h in [*families,None]}


if __name__ == '__main__':
    prepare_all()

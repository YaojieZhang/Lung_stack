"""Reproducible patient-balanced cell sets sampled from validated SSL manifest rows."""
from collections import defaultdict
from functools import lru_cache
import hashlib

import numpy as np
import torch
from torch.utils.data import Dataset

from .pan_expression import ExpressionStore
from .pan_registry import digest


@lru_cache(maxsize=128)
def expression_store(path):
    return ExpressionStore(path)


@lru_cache(maxsize=256)
def verified_rows(path, expected):
    rows = np.load(path,mmap_mode='r')
    if hashlib.sha256(rows.astype('<i8',copy=False).tobytes()).hexdigest()!=expected:
        raise ValueError(f'Cell row checksum mismatch: {path}')
    return rows


class DomainDataset(Dataset):
    def __init__(self, records, cfg):
        self.records = [{key:r[key] for key in ('source','sample','patient','store','indices','index_hash','n')}
                        for r in records]
        self.size = cfg['cells_per_set']
        seed = cfg['ssl']['seed']
        rng = np.random.default_rng(seed)
        patients = defaultdict(list)
        for i,r in enumerate(self.records):
            patients[r['patient']].append(i)
        self.draws = []
        for p in sorted(patients):
            choices = sorted(patients[p],key=lambda i:(self.records[i]['source'],self.records[i]['sample']))
            choices = rng.permutation(choices)
            for j in range(cfg['ssl']['sets_per_patient']):
                i = int(choices[j%len(choices)])
                self.draws.append((i,int(digest(seed,p,self.records[i]['index_hash'],j)[:16],16)))
        rng.shuffle(self.draws)

    def __len__(self):
        return len(self.draws)

    def __getitem__(self, index):
        i,seed = self.draws[index]
        r = self.records[i]
        raw = verified_rows(r['indices'],r['index_hash'])
        if len(raw)!=r['n'] or not len(raw):
            raise ValueError('Invalid SSL specimen row count')
        chosen = np.random.default_rng(seed).choice(raw,self.size,replace=len(raw)<self.size)
        store = expression_store(r['store'])
        counts = torch.from_numpy(store.take(chosen).toarray())
        present = torch.as_tensor(store.present,dtype=torch.long)
        return counts, present, (r['source'],r['patient'],r['sample'])

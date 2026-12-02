"""Bounded-memory raw-count validation and row-major, gene-aligned storage."""
import gzip
import hashlib
import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory

import h5py
import numpy as np
from scipy import sparse

from .pan_cache import lock
from .pan_registry import atomic, digest, save_json, values


class InvalidCounts(ValueError):
    """An expression slot cannot supply integer counts."""


def gtf_symbols(path):
    mapping = {}
    with gzip.open(path, 'rt') as stream:
        for line in stream:
            if line.startswith('#'):
                continue
            fields = line.split('\t', 8)
            if fields[2] != 'gene':
                continue
            ens = re.search(r'gene_id "([^"]+)"', fields[8]).group(1).split('.')[0]
            name = re.search(r'gene_name "([^"]+)"', fields[8]).group(1).upper()
            if mapping.setdefault(ens, name) != name:
                mapping[ens] = ''
    return mapping


def gene_columns(f, schema, target, mapping):
    var = f['raw/var' if schema['slot'] == 'raw/X' else 'var']
    names = values(var, schema['gene_key'])
    human = (values(var, schema['var_species']) == 'Homo sapiens'
             if 'var_species' in schema else np.ones(len(names), bool))
    lookup = {str(g).upper(): i for i, g in enumerate(target)}
    if len(lookup) != len(target):
        raise ValueError('Duplicate target genes')
    columns = np.full(len(names), -1, np.int32)
    ambiguous = 0
    for i in np.flatnonzero(human):
        name = str(names[i]).strip().strip('"').upper()
        if schema.get('ensembl'):
            name = mapping.get(name.split('.')[0])
            ambiguous += int(name == '')
        columns[i] = lookup.get(name, -1)
    present = np.unique(columns[columns >= 0])
    if not len(present):
        raise InvalidCounts('No aligned human genes')
    return columns, dict(matched=len(present), missing=len(target)-len(present),
                         duplicate=int((columns >= 0).sum())-len(present), ambiguous=ambiguous)


def validate_counts(x):
    if not np.isfinite(x).all() or (x < 0).any() or not np.equal(x, np.floor(x)).all():
        raise InvalidCounts('nonfinite, negative or fractional expression')


def csr_blocks(node, selected, cols, width, block_size):
    is_sparse = isinstance(node, h5py.Group)
    if is_sparse:
        ptr = node['indptr'][:].astype(np.int64)
        if (len(ptr)!=len(selected)+1 or ptr[0]!=0 or np.any(np.diff(ptr)<0)
                or ptr[-1]!=len(node['data']) or ptr[-1]!=len(node['indices'])):
            raise InvalidCounts(f'Invalid CSR row pointers in {node.name}')
    for start in range(0,len(selected),block_size):
        end = min(start+block_size,len(selected))
        shape = (end-start,width)
        if not selected[start:end].any():
            yield sparse.csr_matrix(shape,dtype=np.float32)
            continue
        if is_sparse:
            a,b = int(ptr[start]),int(ptr[end])
            rows = np.repeat(np.arange(end-start,dtype=np.int32),np.diff(ptr[start:end+1]))
            raw_cols = node['indices'][a:b]
            data = node['data'][a:b]
        else:
            matrix = node[start:end]
            rows,raw_cols = np.nonzero(matrix)
            data = matrix[rows,raw_cols]
        chosen = selected[start+rows]
        rows,raw_cols,data = rows[chosen],raw_cols[chosen],data[chosen]
        if np.any(raw_cols<0) or np.any(raw_cols>=len(cols)):
            raise InvalidCounts(f'Out-of-range feature index in {node.name} rows {start}:{end}')
        try:
            validate_counts(data)
        except InvalidCounts as exc:
            raise InvalidCounts(f'{node.name} rows {start}:{end}: {exc}') from exc
        mapped = cols[raw_cols]
        keep = mapped>=0
        yield sparse.coo_matrix((data[keep].astype(np.float32),(rows[keep],mapped[keep])),
                                shape=shape).tocsr()


def csc_blocks(node, selected, cols, width, block_size, scratch):
    # Partition a column stream by row ranges; a bucket holds at most block_size rows.
    ptr = node['indptr'][:].astype(np.int64)
    if (len(ptr)!=len(cols)+1 or ptr[0]!=0 or np.any(np.diff(ptr)<0) or
            ptr[-1]!=len(node['data']) or ptr[-1]!=len(node['indices'])):
        raise InvalidCounts('Invalid CSC column pointers')
    dtype = np.dtype([('row','<i4'), ('col','<i4'), ('value','<f4')])
    for start in range(0, int(ptr[-1]), 1_000_000):
        end = min(start+1_000_000, int(ptr[-1]))
        rows = node['indices'][start:end]
        data = node['data'][start:end]
        if (rows<0).any() or (rows>=len(selected)).any():
            raise InvalidCounts('Out-of-range cell index in CSC')
        chosen = selected[rows]
        validate_counts(data[chosen])
        dest = cols[np.searchsorted(ptr, np.arange(start, end), side='right')-1]
        keep = chosen & (dest >= 0)
        entries = np.empty(int(keep.sum()), dtype)
        entries['row'], entries['col'], entries['value'] = rows[keep], dest[keep], data[keep]
        if not len(entries):
            continue
        bucket = entries['row']//block_size
        order = np.argsort(bucket, kind='stable')
        entries, bucket = entries[order], bucket[order]
        for group in np.split(np.arange(len(entries)), np.flatnonzero(np.diff(bucket))+1):
            with (scratch / str(bucket[group[0]])).open('ab') as stream:
                entries[group[0]:group[-1]+1].tofile(stream)
    for start in range(0, len(selected), block_size):
        path = scratch / str(start//block_size)
        shape = (min(block_size, len(selected)-start), width)
        if path.exists():
            entries = np.fromfile(path, dtype)
            yield sparse.coo_matrix((entries['value'], (entries['row']-start, entries['col'])),
                                    shape=shape).tocsr()
        else:
            yield sparse.csr_matrix(shape, dtype=np.float32)


def build_store(f, schema, selected, target, mapping, root, source_hash):
    cols, stats = gene_columns(f, schema, target, mapping)
    node = f[schema['slot']]
    shape = node.shape if isinstance(node, h5py.Dataset) else node.attrs['shape']
    if tuple(shape) != (len(selected), len(cols)):
        raise ValueError(f'{f.filename}: expression axes disagree with obs/var')
    col_hash = hashlib.sha256(cols.astype('<i4').tobytes()).hexdigest()
    row_hash = hashlib.sha256(np.packbits(selected).tobytes()).hexdigest()
    version = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    store = Path(root)/'aligned'/digest(source_hash, schema, col_hash, row_hash, len(target), version)
    with lock(store/'write.lock'):
        if not (store/'complete.json').exists():
            with TemporaryDirectory(dir=store) as tmp:
                staging = Path(tmp)
                block = max(1, min(512, 4_000_000//max(len(cols), len(target))))
                if node.attrs.get('encoding-type') == 'csc_matrix':
                    blocks = csc_blocks(node, selected, cols, len(target), block, staging)
                else:
                    if isinstance(node, h5py.Group) and node.attrs.get('encoding-type') != 'csr_matrix':
                        raise InvalidCounts(f'Unsupported matrix encoding {node.name}')
                    blocks = csr_blocks(node, selected, cols, len(target), block)
                ptr = np.zeros(len(selected)+1, np.int64)
                row = 0
                with (staging/'data.bin').open('wb') as data, (staging/'cols.bin').open('wb') as indices:
                    for mat in blocks:
                        mat.eliminate_zeros()
                        mat.data.astype('<f4', copy=False).tofile(data)
                        mat.indices.astype('<i4', copy=False).tofile(indices)
                        ptr[row+1:row+1+mat.shape[0]] = ptr[row]+mat.indptr[1:].astype(np.int64)
                        row += mat.shape[0]
                for name in ('data.bin','cols.bin'):
                    (staging/name).replace(store/name)
                atomic(store/'ptr.npy', lambda out: np.save(out, ptr))
                atomic(store/'present.npy', lambda out: np.save(out, np.unique(cols[cols>=0])))
                save_json(store/'complete.json', dict(stats, source_sha256=source_hash, width=len(target),
                          projection_sha256=col_hash, rows=row, nnz=int(ptr[-1])))
    return str(store.resolve()), stats


class ExpressionStore:
    def __init__(self, path):
        path = Path(path)
        info = json.loads((path/'complete.json').read_text())
        self.present = np.load(path/'present.npy')
        self.ptr = np.load(path/'ptr.npy', mmap_mode='r')
        self.width = info['width']
        self.data = self.cols = None
        if info['nnz']:
            self.data = np.memmap(path/'data.bin', '<f4', 'r')
            self.cols = np.memmap(path/'cols.bin', '<i4', 'r')
            if len(self.data) != len(self.cols) or len(self.data) != self.ptr[-1]:
                raise ValueError(f'Incomplete counts store: {path}')

    def take(self, rows):
        rows = np.asarray(rows, dtype=np.int64)
        shape = (len(rows), self.width)
        if not len(rows) or self.data is None:
            return sparse.csr_matrix(shape, dtype=np.float32)
        # Gather row spans without converting every column index of a >2^31-NNZ store.
        a, b = self.ptr[rows], self.ptr[rows+1]
        ptr = np.r_[0, np.cumsum(b-a)]
        data = np.empty(ptr[-1], np.float32)
        cols = np.empty(ptr[-1], np.int32)
        for i in range(len(rows)):
            data[ptr[i]:ptr[i+1]] = self.data[a[i]:b[i]]
            cols[ptr[i]:ptr[i+1]] = self.cols[a[i]:b[i]]
        return sparse.csr_matrix((data,cols,ptr), shape=shape)

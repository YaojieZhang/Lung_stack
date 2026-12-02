#!/usr/bin/env python3
"""Restore verified raw.X by barcode, with streaming checks and an original backup.

Default is a read-only preflight. --apply constructs and verifies a separate H5AD
before backing up the original inode and atomically replacing the verified path.
Run with the scanpy environment (h5py, numpy, pandas, scipy).
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import time
from datetime import datetime
from zoneinfo import ZoneInfo

import h5py
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix


def log(message):
    print(f"{datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds')} {message}", flush=True)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def fingerprint(path):
    st = path.stat()
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns


def index(group):
    return pd.Index(group[group.attrs['_index']].asstr()[:])


def preflight(verified, counts):
    vi, ci = index(verified['obs']), index(counts['obs'])
    require(vi.is_unique and ci.is_unique, 'Cell barcodes must be unique in both files')
    mapping = ci.get_indexer(vi)
    require(np.all(mapping >= 0), 'Some verified cells have no source counts')
    require(np.all(np.diff(mapping) > 0), 'This streaming tool requires increasing source row positions')
    vg, cg = index(verified['raw/var']), index(counts['var'])
    require(vg.is_unique and cg.is_unique and vg.equals(cg), 'Gene names/order differ or are duplicated')
    require(np.array_equal(verified['raw/var/gene_id'].asstr()[:], counts['var/gene_id'].asstr()[:]),
            'Gene IDs/order differ')
    require(verified['raw/X'].attrs['encoding-type'] == 'csr_matrix', 'Verified raw.X must be CSR')
    require(counts['X'].attrs['encoding-type'] == 'csr_matrix', 'Source X must be CSR')
    require(tuple(verified['raw/X'].attrs['shape']) == (len(vi), len(vg)), 'Verified raw.X shape differs')
    require(tuple(counts['X'].attrs['shape']) == (len(ci), len(cg)), 'Source X shape differs')
    vp, cp = verified['raw/X/indptr'][:], counts['X/indptr'][:]
    require(np.array_equal(np.diff(vp), cp[mapping + 1] - cp[mapping]),
            'Per-cell stored entry counts differ between verified raw.X and source X')
    report = {
        'verified_cells': len(vi), 'source_cells': len(ci), 'matched_cells': len(mapping),
        'missing_cells': 0, 'unused_source_cells': len(ci) - len(vi),
        'same_row_positions': int(np.count_nonzero(mapping == np.arange(len(mapping)))),
        'genes': len(vg), 'gene_names_and_ids_in_identical_order': True,
        'stored_entries': int(vp[-1]), 'source_dtype': str(counts['X/data'].dtype),
    }
    return mapping, vp, cp, report


def restore(args):
    target, source = args.verified.resolve(), args.counts.resolve()
    require(target != source, 'Source and target must differ')
    initial = {target: fingerprint(target), source: fingerprint(source)}
    stamp = datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y%m%dT%H%M%S')
    staging = target.with_name(target.stem + f'.restoring_counts.{stamp}.h5ad')
    backup = target.with_name(target.stem + f'.before_raw_counts.{stamp}.h5ad')
    require(not staging.exists() and not backup.exists(), 'Staging or backup path exists')
    started = time.monotonic()
    with h5py.File(target, 'r') as verified, h5py.File(source, 'r') as counts:
        mapping, vp, cp, report = preflight(verified, counts)
        log('Preflight passed: ' + json.dumps(report))
        if not args.apply:
            return
        # Conservatively allow an entire replacement file plus 1 GiB headroom.
        fs = os.statvfs(target.parent)
        require(fs.f_bavail * fs.f_frsize > target.stat().st_size + 2**30,
                'Insufficient free space for a separate replacement file')
        log(f'Building {staging}; original remains untouched')
        data_hash, indices_hash = hashlib.sha256(), hashlib.sha256()
        low, high, total, zero_entries = float('inf'), float('-inf'), 0, 0
        with h5py.File(staging, 'x') as output:
            output.attrs.update(dict(verified.attrs))
            for key in verified:
                if key != 'raw':
                    log('Copying original /' + key)
                    verified.copy(key, output, name=key)
            raw = output.create_group('raw')
            raw.attrs.update(dict(verified['raw'].attrs))
            for key in verified['raw']:
                if key != 'X':
                    verified['raw'].copy(key, raw, name=key)
            x = raw.create_group('X')
            x.attrs.update(dict(verified['raw/X'].attrs))
            src = counts['X']
            nnz = int(vp[-1])
            storage = {'chunks': (min(nnz, 1048576),)} if nnz else {}
            data = x.create_dataset('data', shape=(nnz,), dtype=src['data'].dtype, **storage)
            indices = x.create_dataset('indices', shape=(nnz,), dtype=src['indices'].dtype, **storage)
            x.create_dataset('indptr', data=vp, dtype=verified['raw/X/indptr'].dtype)
            rows = len(mapping)
            next_progress = 0
            for start in range(0, rows, args.block_rows):
                stop = min(start + args.block_rows, rows)
                selected = mapping[start:stop]
                first, last = int(selected[0]), int(selected[-1]) + 1
                lo, hi = int(cp[first]), int(cp[last])
                values, cols = src['data'][lo:hi], src['indices'][lo:hi]
                if last - first != stop - start:
                    block = csr_matrix((values, cols, cp[first:last + 1] - lo),
                                       shape=(last - first, report['genes']))[selected - first]
                    values, cols = block.data, block.indices
                dest_lo, dest_hi = int(vp[start]), int(vp[stop])
                require(len(values) == dest_hi - dest_lo, f'Wrong stored length at row {start}')
                require(np.array_equal(cols, verified['raw/X/indices'][dest_lo:dest_hi]),
                        f'Gene positions differ from verified raw.X at row {start}')
                require(np.all(np.isfinite(values)), f'Nonfinite source counts near row {start}')
                require(np.all(values >= 0), f'Negative source counts near row {start}')
                require(np.all(values == np.rint(values)), f'Noninteger source counts near row {start}')
                if values.size:
                    low, high = min(low, float(values.min())), max(high, float(values.max()))
                total += int(values.sum(dtype=np.float64))
                zero_entries += int(np.count_nonzero(values == 0))
                data[dest_lo:dest_hi], indices[dest_lo:dest_hi] = values, cols
                data_hash.update(np.ascontiguousarray(values, dtype=data.dtype).tobytes())
                indices_hash.update(np.ascontiguousarray(cols, dtype=indices.dtype).tobytes())
                if stop / rows >= next_progress or stop == rows:
                    log(f'Counts written and checked: {stop:,}/{rows:,} cells ({stop / rows:.1%})')
                    next_progress += 0.1
            report.update({
                'target': str(target), 'counts_source': str(source), 'backup': str(backup),
                'counts_min_stored': low, 'counts_max_stored': high,
                'total_counts': total, 'explicit_zero_entries': zero_entries,
                'all_selected_counts_finite_nonnegative_integer': True,
                'all_selected_sparse_gene_positions_match_original_raw': True,
                'data_sha256': data_hash.hexdigest(), 'indices_sha256': indices_hash.hexdigest(),
                'restored_at': datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
                'changed_matrix': 'raw/X', 'original_other_objects_copied': True,
            })
            provenance = output['uns'].create_dataset('raw_counts_restoration',
                data=json.dumps(report), dtype=h5py.string_dtype('utf-8'))
            provenance.attrs['encoding-type'] = 'string'
            provenance.attrs['encoding-version'] = '0.2.0'
            output.flush()
        log('Reopening output and verifying complete data and indices checksums')
        with h5py.File(staging, 'r') as output:
            require(set(output.keys()) == set(verified.keys()), 'Root keys changed')
            require(np.array_equal(output['raw/X/indptr'][:], vp), 'Output indptr differs')
            require(index(output['obs']).equals(index(verified['obs'])), 'Output cell names/order differ')
            require(index(output['raw/var']).equals(index(verified['raw/var'])), 'Output genes differ')
            require(output['X'].shape == verified['X'].shape, 'Output X shape differs')
            for name, expected in [('data', data_hash.hexdigest()), ('indices', indices_hash.hexdigest())]:
                checksum = hashlib.sha256()
                dataset = output['raw/X/' + name]
                for pos in range(0, len(dataset), 8 * 1048576):
                    checksum.update(dataset[pos:pos + 8 * 1048576].tobytes())
                require(checksum.hexdigest() == expected, f'Persisted {name} checksum mismatch')
        # Reject concurrent changes before committing the separately built file.
        for path, before in initial.items():
            require(fingerprint(path) == before, f'Source file changed during restoration: {path}')
    with staging.open('rb') as handle:
        os.fsync(handle.fileno())
    os.chmod(staging, target.stat().st_mode & 0o777)
    # A hard link preserves the exact original bytes without an extra 89 GiB copy.
    # The new file has a separate inode; replacing target never edits the backup.
    os.link(target, backup)
    os.replace(staging, target)
    directory_fd = os.open(target.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(directory_fd)
    finally:
        os.close(directory_fd)
    report['elapsed_seconds'] = round(time.monotonic() - started, 2)
    report['status'] = 'complete'
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2) + '\n')
    log('Complete: ' + json.dumps(report))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verified', type=Path, default=Path('/fs/home/zhangyaojie/HJJ_NSCLC/HJJ_NSCLC_verified_1118.h5ad'))
    parser.add_argument('--counts', type=Path, default=Path('/fs/home/zhangyaojie/HJJ_NSCLC/all_raw.h5ad'))
    parser.add_argument('--block-rows', type=int, default=8192)
    parser.add_argument('--apply', action='store_true')
    parser.add_argument('--report', type=Path)
    options = parser.parse_args()
    require(options.block_rows > 0, 'block-rows must be positive')
    restore(options)

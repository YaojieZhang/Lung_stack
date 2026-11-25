"""Persistent sampling-plan utilities for classifier cell sets."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Optional, Sequence

import numpy as np

from ..sample_id_sampling import GroupedSample


MANIFEST_SCHEMA_VERSION = 1


@dataclass
class SamplingManifest:
    """Exact ordered cell indices and metadata for one outer-test fold."""

    metadata: dict[str, object]
    sample_ids: np.ndarray
    cell_set_indices: np.ndarray
    local_cell_indices: np.ndarray
    absolute_obs_indices: np.ndarray
    cell_ids: np.ndarray
    patient_total_cell_counts: np.ndarray

    @property
    def sampling_plan_hash(self) -> str:
        """Return the exact ordered sampling-plan hash."""

        return str(self.metadata["sampling_plan_hash"])


def stable_string_seed(value: str) -> int:
    """Return a process-independent 32-bit seed for a string."""

    digest = hashlib.blake2b(value.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "little") % (2**32 - 1)


def compute_sampling_plan_hash(samples: Iterable[GroupedSample]) -> str:
    """Hash patient IDs and fully expanded local cell indices in order."""

    digest = hashlib.sha256()
    for sample in samples:
        expanded = np.asarray(sample.local_indices_to_load, dtype=np.int64)[
            np.asarray(sample.reindexing_map, dtype=np.int64)
        ]
        encoded_id = sample.group_value.encode("utf-8")
        digest.update(len(encoded_id).to_bytes(4, "little"))
        digest.update(encoded_id)
        digest.update(len(expanded).to_bytes(8, "little"))
        digest.update(expanded.astype("<i8", copy=False).tobytes())
    return digest.hexdigest()


def _update_strings(digest: "hashlib._Hash", values: Sequence[str]) -> None:
    for value in values:
        encoded = str(value).encode("utf-8")
        digest.update(len(encoded).to_bytes(8, "little"))
        digest.update(encoded)


def _hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def compute_dataset_fingerprint(
    *,
    dataset_path: str,
    obs_names: Sequence[str],
    sample_ids: Sequence[str],
    n_obs: int,
    genelist_fingerprint: str,
    groupby_col: str,
) -> str:
    """Hash the dataset identity and ordered patient/cell metadata."""

    if len(obs_names) != n_obs or len(sample_ids) != n_obs:
        raise ValueError(
            f"n_obs={n_obs} does not match obs_names={len(obs_names)} "
            f"and sample_ids={len(sample_ids)}"
        )
    path = Path(dataset_path).expanduser().resolve()
    digest = hashlib.sha256()
    _update_strings(
        digest,
        (str(path), str(n_obs), str(groupby_col), str(genelist_fingerprint)),
    )
    _update_strings(digest, obs_names)
    _update_strings(digest, sample_ids)
    if path.is_file():
        _update_strings(digest, (_hash_file(path),))
    else:
        _update_strings(digest, ("missing-file",))
    return digest.hexdigest()


def save_sampling_manifest(manifest: SamplingManifest, path: Path | str) -> None:
    """Write a compressed schema-v1 manifest without pickle objects."""

    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_path,
        metadata=np.asarray(json.dumps(manifest.metadata, sort_keys=True)),
        sample_ids=manifest.sample_ids,
        cell_set_indices=manifest.cell_set_indices,
        local_cell_indices=manifest.local_cell_indices,
        absolute_obs_indices=manifest.absolute_obs_indices,
        cell_ids=manifest.cell_ids,
        patient_total_cell_counts=manifest.patient_total_cell_counts,
    )


def _load_sampling_manifest_arrays(path: Path | str) -> SamplingManifest:
    """Load an exact outer-test sampling manifest."""

    manifest_path = Path(path)
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Sampling manifest does not exist: {manifest_path}")
    with np.load(manifest_path, allow_pickle=False) as archive:
        required = {
            "metadata",
            "sample_ids",
            "cell_set_indices",
            "local_cell_indices",
            "absolute_obs_indices",
            "cell_ids",
            "patient_total_cell_counts",
        }
        missing = sorted(required - set(archive.files))
        if missing:
            raise ValueError(f"Manifest {manifest_path} is missing arrays: {missing}")
        metadata = json.loads(str(archive["metadata"].item()))
        return SamplingManifest(
            metadata=metadata,
            sample_ids=archive["sample_ids"].copy(),
            cell_set_indices=archive["cell_set_indices"].copy(),
            local_cell_indices=archive["local_cell_indices"].copy(),
            absolute_obs_indices=archive["absolute_obs_indices"].copy(),
            cell_ids=archive["cell_ids"].copy(),
            patient_total_cell_counts=archive["patient_total_cell_counts"].copy(),
        )


def create_sampling_manifest(
    *,
    cell_sets: dict[str, Sequence[np.ndarray]],
    group_values: Sequence[str],
    human_obs_indices: Sequence[int],
    obs_names: Sequence[str],
    repeat: int,
    outer_fold: int,
    sample_size: int,
    sampling_seed: int,
    dataset_path: str,
    dataset_fingerprint: str,
    groupby_col: str,
    git_commit_sha: str,
    sampling_mode: str = "fixed_random",
    sampling_code_version: str = "1",
    created_at: Optional[str] = None,
) -> SamplingManifest:
    """Create a manifest from exact filtered-local cell-set indices."""

    from datetime import datetime, timezone

    groups = np.asarray(group_values).astype(str)
    human_indices = np.asarray(human_obs_indices, dtype=np.int64)
    all_obs_names = np.asarray(obs_names).astype(str)
    if len(groups) != len(human_indices):
        raise ValueError("group_values and human_obs_indices lengths differ")

    row_sample_ids: list[str] = []
    row_set_indices: list[int] = []
    local_rows: list[np.ndarray] = []
    absolute_rows: list[np.ndarray] = []
    cell_id_rows: list[np.ndarray] = []
    total_counts: list[int] = []
    hash_samples: list[GroupedSample] = []
    for sample_id, patient_sets in cell_sets.items():
        patient_id = str(sample_id)
        patient_pool = np.flatnonzero(groups == patient_id)
        patient_pool_set = set(int(value) for value in patient_pool)
        for cell_set_index, indices in enumerate(patient_sets):
            local = np.asarray(indices, dtype=np.int64)
            if local.shape != (sample_size,):
                raise ValueError(
                    f"repeat={repeat} outer_fold={outer_fold} sample_id={patient_id} "
                    f"cell_set_index={cell_set_index} has shape {local.shape}, "
                    f"expected {(sample_size,)}"
                )
            if any(int(value) not in patient_pool_set for value in local):
                raise ValueError(
                    f"repeat={repeat} outer_fold={outer_fold} sample_id={patient_id} "
                    f"cell_set_index={cell_set_index} violates patient ownership"
                )
            absolute = human_indices[local]
            if np.any(absolute < 0) or np.any(absolute >= len(all_obs_names)):
                raise ValueError("absolute obs index is out of bounds")
            row_sample_ids.append(patient_id)
            row_set_indices.append(cell_set_index)
            local_rows.append(local.copy())
            absolute_rows.append(absolute.copy())
            cell_id_rows.append(all_obs_names[absolute].copy())
            total_counts.append(len(patient_pool))
            unique, inverse = np.unique(local, return_inverse=True)
            hash_samples.append(GroupedSample(patient_id, unique, inverse))

    if not local_rows:
        raise ValueError("Cannot create an empty sampling manifest")
    plan_hash = compute_sampling_plan_hash(hash_samples)
    metadata: dict[str, object] = {
        "repeat": int(repeat),
        "outer_fold": int(outer_fold),
        "split": "outer_test",
        "sample_size": int(sample_size),
        "sampling_seed": int(sampling_seed),
        "sampling_mode": str(sampling_mode),
        "dataset_path": str(dataset_path),
        "dataset_fingerprint": str(dataset_fingerprint),
        "groupby_col": str(groupby_col),
        "sampling_plan_hash": plan_hash,
        "manifest_schema_version": MANIFEST_SCHEMA_VERSION,
        "created_at": created_at or datetime.now(timezone.utc).isoformat(),
        "git_commit_sha": str(git_commit_sha),
        "sampling_code_version": str(sampling_code_version),
    }
    return SamplingManifest(
        metadata=metadata,
        sample_ids=np.asarray(row_sample_ids, dtype=str),
        cell_set_indices=np.asarray(row_set_indices, dtype=np.int64),
        local_cell_indices=np.stack(local_rows).astype(np.int64, copy=False),
        absolute_obs_indices=np.stack(absolute_rows).astype(np.int64, copy=False),
        cell_ids=np.stack(cell_id_rows).astype(str, copy=False),
        patient_total_cell_counts=np.asarray(total_counts, dtype=np.int64),
    )


def load_sampling_manifest(
    path: Path | str,
    *,
    expected_dataset_fingerprint: Optional[str] = None,
    expected_sample_ids: Optional[Sequence[str]] = None,
    expected_sample_size: Optional[int] = None,
    expected_repeat: Optional[int] = None,
    expected_outer_fold: Optional[int] = None,
    group_values: Optional[Sequence[str]] = None,
    human_obs_indices: Optional[Sequence[int]] = None,
    obs_names: Optional[Sequence[str]] = None,
) -> SamplingManifest:
    """Load and optionally validate a manifest against the current dataset."""

    manifest = _load_sampling_manifest_arrays(path)
    _validate_manifest_integrity(manifest)
    metadata = manifest.metadata
    if expected_repeat is not None and int(metadata.get("repeat", -1)) != int(
        expected_repeat
    ):
        raise ValueError(
            f"Manifest repeat={metadata.get('repeat')} does not match {expected_repeat}"
        )
    if expected_outer_fold is not None and int(
        metadata.get("outer_fold", -1)
    ) != int(expected_outer_fold):
        raise ValueError(
            f"Manifest outer_fold={metadata.get('outer_fold')} does not match "
            f"{expected_outer_fold}"
        )
    if expected_dataset_fingerprint is not None and str(
        metadata.get("dataset_fingerprint")
    ) != str(expected_dataset_fingerprint):
        raise ValueError("Manifest dataset fingerprint does not match the current dataset")
    if expected_sample_size is not None and int(metadata.get("sample_size", -1)) != int(
        expected_sample_size
    ):
        raise ValueError(
            f"Manifest sample_size={metadata.get('sample_size')} does not match "
            f"{expected_sample_size}"
        )
    if expected_sample_ids is not None:
        observed = tuple(dict.fromkeys(manifest.sample_ids.astype(str).tolist()))
        expected = tuple(str(value) for value in expected_sample_ids)
        if observed != expected:
            raise ValueError(f"Manifest patient IDs {observed} do not match {expected}")
    if group_values is not None or human_obs_indices is not None or obs_names is not None:
        if group_values is None or human_obs_indices is None or obs_names is None:
            raise ValueError(
                "group_values, human_obs_indices, and obs_names must be provided together"
            )
        groups = np.asarray(group_values).astype(str)
        human_indices = np.asarray(human_obs_indices, dtype=np.int64)
        all_obs_names = np.asarray(obs_names).astype(str)
        local = manifest.local_cell_indices
        if np.any(local < 0) or np.any(local >= len(groups)):
            raise ValueError("Manifest local cell index is out of bounds")
        expected_groups = np.repeat(
            manifest.sample_ids.astype(str)[:, None], local.shape[1], axis=1
        )
        if not np.array_equal(groups[local], expected_groups):
            raise ValueError("Manifest patient ownership does not match local indices")
        absolute = human_indices[local]
        if not np.array_equal(absolute, manifest.absolute_obs_indices):
            raise ValueError("Manifest local and absolute indices are inconsistent")
        if np.any(absolute < 0) or np.any(absolute >= len(all_obs_names)):
            raise ValueError("Manifest absolute obs index is out of bounds")
        if not np.array_equal(all_obs_names[absolute], manifest.cell_ids.astype(str)):
            raise ValueError("Manifest cell identity does not match current obs_names")
    return manifest


def _manifest_grouped_samples(manifest: SamplingManifest) -> list[GroupedSample]:
    samples: list[GroupedSample] = []
    for sample_id, expanded in zip(
        manifest.sample_ids.astype(str), manifest.local_cell_indices
    ):
        unique, inverse = np.unique(np.asarray(expanded, dtype=np.int64), return_inverse=True)
        samples.append(GroupedSample(str(sample_id), unique, inverse.astype(np.int64)))
    return samples


def _validate_manifest_integrity(manifest: SamplingManifest) -> None:
    """Verify schema, row structure, set order, and the exact index hash."""

    metadata = manifest.metadata
    if int(metadata.get("manifest_schema_version", -1)) != MANIFEST_SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported manifest schema version {metadata.get('manifest_schema_version')}"
        )
    sample_size = int(metadata.get("sample_size", -1))
    if sample_size < 1:
        raise ValueError(f"Manifest sample_size={sample_size} is invalid")
    n_sets = len(manifest.sample_ids)
    if n_sets < 1:
        raise ValueError("Sampling manifest must contain at least one cell set")
    for name in ("cell_set_indices", "patient_total_cell_counts"):
        array = getattr(manifest, name)
        if array.shape != (n_sets,):
            raise ValueError(f"Manifest {name} must have {n_sets} rows")
        if not np.issubdtype(array.dtype, np.integer):
            raise ValueError(f"Manifest {name} must use an integer dtype")
    for name in ("local_cell_indices", "absolute_obs_indices", "cell_ids"):
        if getattr(manifest, name).shape != (n_sets, sample_size):
            raise ValueError(
                f"Manifest {name} shape {getattr(manifest, name).shape} does not "
                f"match {(n_sets, sample_size)}"
            )
    for name in ("local_cell_indices", "absolute_obs_indices"):
        array = getattr(manifest, name)
        if not np.issubdtype(array.dtype, np.integer):
            raise ValueError(f"Manifest {name} must use an integer dtype")
        if np.any(array < 0):
            raise ValueError(f"Manifest {name} contains a negative index")
    if np.any(manifest.patient_total_cell_counts < 1):
        raise ValueError("Manifest patient_total_cell_counts must be positive")
    expected_index: dict[str, int] = {}
    for row, sample_id in enumerate(manifest.sample_ids.astype(str)):
        expected = expected_index.get(sample_id, 0)
        observed = int(manifest.cell_set_indices[row])
        if observed != expected:
            raise ValueError(
                f"Manifest cell_set_indices for sample_id {sample_id} are not "
                f"ordered from zero: expected {expected}, got {observed}"
            )
        expected_index[sample_id] = expected + 1
    recomputed = compute_sampling_plan_hash(_manifest_grouped_samples(manifest))
    stored = str(metadata.get("sampling_plan_hash", ""))
    if recomputed != stored:
        raise ValueError(
            f"Manifest sampling_plan_hash mismatch: stored {stored}, recomputed {recomputed}"
        )


def validate_sampling_manifest(
    manifest: SamplingManifest,
    *,
    expected_sample_ids: Sequence[str],
    sample_size: int,
    dataset_fingerprint: str,
    obs_names: Optional[Sequence[str]] = None,
    obs_sample_ids: Optional[Sequence[str]] = None,
    expected_repeat: Optional[int] = None,
    expected_outer_fold: Optional[int] = None,
) -> None:
    """Strictly validate a manifest against the current fold and dataset."""

    _validate_manifest_integrity(manifest)
    metadata = manifest.metadata
    if expected_repeat is not None and int(metadata.get("repeat", -1)) != int(
        expected_repeat
    ):
        raise ValueError(
            f"Manifest repeat={metadata.get('repeat')} does not match {expected_repeat}"
        )
    if expected_outer_fold is not None and int(
        metadata.get("outer_fold", -1)
    ) != int(expected_outer_fold):
        raise ValueError(
            f"Manifest outer_fold={metadata.get('outer_fold')} does not match "
            f"{expected_outer_fold}"
        )
    if int(metadata.get("sample_size", -1)) != sample_size:
        raise ValueError(
            f"Manifest sample_size={metadata.get('sample_size')} does not match {sample_size}"
        )
    if str(metadata.get("dataset_fingerprint")) != dataset_fingerprint:
        raise ValueError("Manifest dataset fingerprint does not match the current dataset")
    observed_patient_ids = tuple(dict.fromkeys(manifest.sample_ids.astype(str).tolist()))
    if observed_patient_ids != tuple(str(value) for value in expected_sample_ids):
        raise ValueError(
            f"Manifest patient IDs {observed_patient_ids} do not match "
            f"{tuple(expected_sample_ids)}"
        )

    n_sets = len(manifest.sample_ids)
    expected_matrix_shape = (n_sets, sample_size)
    for name in ("local_cell_indices", "absolute_obs_indices", "cell_ids"):
        array = getattr(manifest, name)
        if array.shape != expected_matrix_shape:
            raise ValueError(
                f"Manifest {name} shape {array.shape} does not match {expected_matrix_shape}"
            )
    for name in ("cell_set_indices", "patient_total_cell_counts"):
        if getattr(manifest, name).shape != (n_sets,):
            raise ValueError(f"Manifest {name} must have {n_sets} rows")
    if np.any(manifest.local_cell_indices < 0):
        raise ValueError("Manifest local cell index is negative")

    if obs_names is None and obs_sample_ids is None:
        return
    if obs_names is None or obs_sample_ids is None:
        raise ValueError("obs_names and obs_sample_ids must be provided together")
    if len(obs_names) != len(obs_sample_ids):
        raise ValueError("obs_names and obs_sample_ids lengths differ")
    absolute = manifest.absolute_obs_indices
    if np.any(absolute < 0) or np.any(absolute >= len(obs_names)):
        raise ValueError("Manifest absolute obs index is out of bounds")
    obs_names_array = np.asarray(obs_names).astype(str)
    obs_sample_array = np.asarray(obs_sample_ids).astype(str)
    if not np.array_equal(obs_names_array[absolute], manifest.cell_ids.astype(str)):
        raise ValueError("Manifest cell ID does not match its absolute obs index")
    expected_groups = np.repeat(manifest.sample_ids.astype(str)[:, None], sample_size, axis=1)
    if not np.array_equal(obs_sample_array[absolute], expected_groups):
        raise ValueError("Manifest absolute index does not belong to its sample_id")


def manifest_cell_sets(manifest: SamplingManifest) -> dict[str, list[np.ndarray]]:
    """Convert ordered manifest rows into dataset precomputed cell sets."""

    result: dict[str, list[np.ndarray]] = {}
    for sample_id, indices in zip(manifest.sample_ids.astype(str), manifest.local_cell_indices):
        result.setdefault(str(sample_id), []).append(np.asarray(indices, dtype=np.int64).copy())
    return result


def manifest_to_cell_sets(manifest: SamplingManifest) -> dict[str, list[np.ndarray]]:
    """Backward-readable name for converting a manifest into dataset inputs."""

    return manifest_cell_sets(manifest)


def resolve_sampling_manifest(
    path: Path | str,
    *,
    policy: str,
    overwrite: bool = False,
    generate: Optional[Callable[[], SamplingManifest]] = None,
    validate: Optional[Callable[[SamplingManifest], None]] = None,
    generator: Optional[Callable[[], SamplingManifest]] = None,
    load_kwargs: Optional[dict[str, object]] = None,
) -> SamplingManifest:
    """Generate or strictly reuse a manifest according to an explicit policy."""

    manifest_path = Path(path)
    if policy not in {"generate", "reuse", "generate_or_reuse"}:
        raise ValueError(f"Unknown outer-test sampling policy {policy!r}")
    if policy == "reuse":
        if not manifest_path.is_file():
            raise FileNotFoundError(
                f"Cannot reuse missing sampling manifest: {manifest_path}"
            )
        manifest = load_sampling_manifest(manifest_path, **(load_kwargs or {}))
        if validate is not None:
            validate(manifest)
        return manifest
    if policy == "generate_or_reuse" and manifest_path.is_file():
        manifest = load_sampling_manifest(manifest_path, **(load_kwargs or {}))
        if validate is not None:
            validate(manifest)
        return manifest
    if policy == "generate" and manifest_path.exists() and not overwrite:
        raise FileExistsError(
            f"Sampling manifest {manifest_path} already exists; pass overwrite explicitly"
        )
    create = generator or generate
    if create is None:
        raise ValueError("Manifest generation requires a generator callback")
    manifest = create()
    if validate is not None:
        validate(manifest)
    save_sampling_manifest(manifest, manifest_path)
    return manifest

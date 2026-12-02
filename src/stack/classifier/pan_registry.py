"""Build patient/sample manifests from the NSCLC workbook and verified H5AD obs."""
import hashlib
import json
import os
import tempfile
from pathlib import Path

import h5py
import numpy as np
import yaml

REGIMENS = {
    "neoadjuvant_ict", "neoadjuvant_iat", "neoadjuvant_icat", "neoadjuvant_icb",
    "ict", "immunotherapy", "ct+icb", "icb+vaccine", "neoadjuvant ict",
    "anti-pd-1_monotherapy", "anti-pd-1_plus_chemotherapy", "neoadjuvant_pd1/pdl1",
}
POST_CHOICES = {
    "GSE179994_P1": {"GSE179994_P1.post.1", "GSE179994_P1.post.2"},
    "GSE179994_P13": {"GSE179994_P13.post.2"},
}
GENES = {"In House-NSCLC-136": "gene_name", "GSE205335": "gene_symbol",
         "zenodo_17342100": "gene_symbol", "GSE306542": "gene_symbol",
         "GSE317309": "gene_symbols", "GSE291670": "gene_symbol"}


def registry_version():
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def read_config(path):
    path = Path(path)
    common = yaml.safe_load(path.with_name("common.yaml").read_text())
    return {**common, **yaml.safe_load(path.read_text())}


def digest(*parts):
    return hashlib.sha256(json.dumps(parts, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def atomic(path, write):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        try:
            write(handle)
            handle.flush()
            os.replace(handle.name, path)
        finally:
            Path(handle.name).unlink(missing_ok=True)


def save_json(path, obj):
    atomic(path, lambda f: f.write(json.dumps(obj, ensure_ascii=False, indent=2,
                                               allow_nan=False).encode()))


def values(group, name):
    node = group[name]
    if isinstance(node, h5py.Dataset):
        return node.asstr()[:].astype(object)
    categories = np.append(node["categories"].asstr()[:], "NA")
    return categories[node["codes"][:]]


def matches_view(obs, source, view):
    if view == "all_cd45":
        return np.isin(values(obs, "sorting"), ["CD45+", "CD45+_digital"])
    if view == "sorted_t":
        return np.isin(values(obs, "sorting"), ["CD3+", "CD3+_digital"])
    if view == "annotated_t":
        if source == "GSE243013":
            import pandas as pd
            return pd.Series(values(obs, "sub_cell_type")).str.startswith(
                ("CD4T_", "CD8T_", "T_gdT_")).to_numpy()
        if source == "GSE207422":
            return values(obs, "all_cluster_annotation") == "T cell"
        return values(obs, "lineage") == "T"
    if view not in ("all", "human_tumor"):
        raise ValueError(f"Unknown source view {view}")
    if view == "human_tumor":
        return values(obs, "species") == "Homo sapiens"
    if source == "GSE317309":
        return (values(obs, "species") == "Homo sapiens") & (values(obs, "sorting") == "PBMC")
    return True


def workbook_rows(ws):
    it = ws.values
    header = next(it)
    return [dict(zip(header, row)) for row in it]


def eligible(row, cfg):
    source, patient, sample = (str(row[k]) for k in ("dataset", "patient_ids", "sample_ids"))
    tissue = str(row["tissue"])
    if (source not in (cfg.get("challenges", {}) | cfg["sources"]) or row["timepoint"] != cfg["timepoint"]
            or str(row["treatment"]).strip().lower() not in REGIMENS):
        return False
    if source == "GSE179994" and patient in POST_CHOICES:
        if sample not in POST_CHOICES[patient] or tissue != "lymphnode_metastasis":
            return False
    return tissue == "blood" if cfg["tissue"] == "blood" else (
        tissue == "lung_tumor" or tissue.endswith("_metastasis"))


def prepare(cfg, destination):
    # openpyxl is only required for preparation, not on the GPU workers.
    from openpyxl import load_workbook
    import pandas as pd
    wb = load_workbook(cfg["workbook"], read_only=True, data_only=True)
    try:
        rows = workbook_rows(wb["sheet1"])
        paths = {r["dataset"]: r["source_h5ad"] for r in workbook_rows(wb["sheet2"])}
    finally:
        wb.close()
    destination = Path(destination)
    records, dropped, patient_labels = [], [], {}
    for source, view in (cfg.get("challenges", {}) | cfg["sources"]).items():
        path = Path(paths[source]).resolve()
        with h5py.File(path, "r") as f:
            obs = f["obs"]
            samples = values(obs, "sample_ids")
            patients = values(obs, "patient_ids")
            columns = [k for k in obs if k.casefold() == "response"]
            if len(columns) != 1:
                raise ValueError(f"{source}: ambiguous or absent response column {columns}")
            labels = values(obs, columns[0])
            mask = np.broadcast_to(matches_view(obs, source, view), samples.shape)
            where = np.flatnonzero(mask)
            groups = pd.Series(samples[where]).groupby(samples[where], sort=False).indices
            all_cells = (pd.Series(samples).groupby(samples, sort=False).indices
                         if cfg.get("version")=="20261126" else None)
            slot = "X"
            if source == "In House-NSCLC-136" and path.name != "HJJ_NSCLC_verified_1126.h5ad":
                slot = "raw/X"
            var = f["raw/var" if slot == "raw/X" else "var"]
            gene_key = GENES.get(source, var.attrs["_index"])
            if gene_key not in var or f[slot].attrs.get("encoding-type") not in ("csr_matrix", "csc_matrix"):
                raise ValueError(f"{source}: unsupported gene field or counts encoding")
            for row in rows:
                if row["dataset"] != source or not eligible(row, cfg):
                    continue
                sample, patient = str(row["sample_ids"]), str(row["patient_ids"])
                ids = where[groups[sample]] if sample in groups else np.empty(0, dtype=int)
                if len(ids) == 0:
                    dropped.append([source, sample, "empty_view"])
                    continue
                label_rows = ids if all_cells is None else all_cells[sample]
                if set(patients[label_rows]) != {patient}:
                    raise ValueError(f"{source}/{sample}: patient mapping mismatch")
                response = {str(v).strip().upper() for v in set(labels[label_rows])}
                if response.isdisjoint({"R", "NR"}):
                    dropped.append([source, sample, "no_response"])
                    continue
                if response not in ({"R"}, {"NR"}):
                    raise ValueError(f"{source}/{sample}: ambiguous label {response}")
                uid = cfg["patient_crosswalk"].get(f"{source}/{patient}", f"{source}/{patient}")
                family = cfg["families"].get(source, source)
                y = int(response == {"R"})
                if patient_labels.setdefault(uid, (family, y)) != (family, y):
                    raise ValueError(f"Unresolved cross-family patient or inconsistent label: {uid}")
                index_hash = hashlib.sha256(ids.astype("<i8").tobytes()).hexdigest()
                index = destination / "indices" / f"{index_hash}.npy"
                if not index.exists():
                    atomic(index, lambda out: np.save(out, ids))
                records.append(dict(source=source, family=family, patient=uid, sample=sample, y=y,
                                    role="dev" if source in cfg["sources"] else "challenge", view=view, path=str(path), slot=slot, gene_key=gene_key,
                                    indices=str(index.resolve()), index_hash=index_hash, n=len(ids),
                                    size=path.stat().st_size, mtime=path.stat().st_mtime_ns))
    if not records or len({(r["source"], r["sample"]) for r in records}) != len(records):
        raise ValueError("Empty or duplicated specimen manifest")
    if "GSE179994" in cfg["sources"] and cfg["timepoint"] == "post":
        for patient, expected in POST_CHOICES.items():
            kept = [r for r in records if r["source"] == "GSE179994" and r["sample"] in expected]
            if {r["sample"] for r in kept} != expected or any(r["y"] != int(patient.endswith("_P1")) for r in kept):
                raise ValueError(f"Selected lymph-node specimen missing or obs label changed for {patient}")
    counts = {}
    for family, y in patient_labels.values():
        counts.setdefault(family, [0, 0])[y] += 1
    missing = set(cfg.get("challenges", {}) | cfg["sources"]) - {r["source"] for r in records}
    if missing:
        raise ValueError(f"Configured cohorts contributed no patients: {missing}")
    save_json(destination / "registry.json", dict(task=cfg["task"], config_hash=digest(cfg), registry_version=registry_version(),
              records=records, counts_NR_R=counts, excluded=dropped))
    print(cfg["task"], "NR/R by family:", counts, flush=True)

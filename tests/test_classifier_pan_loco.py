import csv
import hashlib
import json
import pickle

import h5py
import numpy as np
import pytest
import torch
from scipy import sparse

from stack.classifier.pan_cache import SetCache, aligned_counts, schedules
from stack.classifier.pan_registry import eligible
from stack.classifier.pan_train import run, score
from stack.models.core import StateICLModel


def test_patient_overrides_and_solid_filter():
    cfg = {"sources":{"GSE179994":"sorted_t","GSE205335":"all"}, "timepoint":"post","tissue":"solid"}
    row = dict(dataset="GSE179994", patient_ids="GSE179994_P1", sample_ids="GSE179994_P1.post.3",
               timepoint="post", tissue="lung_tumor", treatment="anti-pd-1_plus_chemotherapy")
    assert not eligible(row, cfg)
    assert eligible(dict(row, sample_ids="GSE179994_P1.post.1", tissue="lymphnode_metastasis"), cfg)
    assert eligible(dict(row, sample_ids="GSE179994_P1.post.2", tissue="lymphnode_metastasis"), cfg)
    assert not eligible(dict(row,patient_ids="GSE179994_P13",sample_ids="GSE179994_P13.post.1"),cfg)
    assert eligible(dict(row,patient_ids="GSE179994_P13",sample_ids="GSE179994_P13.post.2",tissue="lymphnode_metastasis"),cfg)
    assert not eligible(dict(row,tissue="lymphnode_normal"),cfg)
    assert not eligible(dict(row,dataset="In House-SCLC-71"),cfg)


@pytest.mark.parametrize("fmt", ["csr","csc"])
def test_cache_and_loco(tmp_path, fmt):
    torch.set_num_threads(1)
    torch.manual_seed(0)
    mat = np.arange(120).reshape(40,3) % 8
    path = tmp_path / "counts.h5ad"
    with h5py.File(path,"w") as f:
        var = f.create_group("var")
        var.create_dataset("gene", data=[b"B",b"A",b"B"])
        g=f.create_group("X")
        sp = sparse.csr_matrix(mat).asformat(fmt)
        g.attrs.update({"encoding-type":fmt+"_matrix","shape":mat.shape})
        for key in ("data","indices","indptr"):
            g.create_dataset(key,data=getattr(sp,key))
    genes = tmp_path / "genes.pkl"
    genes.write_bytes(pickle.dumps(["A","B","C"]))
    pars = dict(n_genes=3,n_hidden=2,token_dim=4,n_layers=1,n_heads=2,n_cells=4)
    ckpt = tmp_path/"tiny.ckpt"
    torch.save({"hyper_parameters":{"model_config":pars},"state_dict":StateICLModel(**pars).state_dict()},ckpt)
    cfg=dict(task="small",cache=str(tmp_path/"cache"),checkpoint=str(ckpt),genelist=str(genes),
             sampling_seed=123, model_seed=0, epochs=2,sets_per_patient=2,cells_per_set=4,
             encode_batch=1,head_batch=4,dropout=.2,weight_decay=.0001,
             heads=["layernorm_linear","dropout_linear"],lrs=[5e-5,1e-4])
    rows=[]
    for i in range(6):
        family = ["A","A","B","B","C","D"][i]
        ids = np.arange(6*i,6*i+6)
        ix = tmp_path / f"{i}.npy"
        np.save(ix,ids)
        rows.append(dict(source=family, family=family, patient=str(i), sample=str(i), n=len(ids),
                         role="challenge" if family=="D" else "dev", y=i%2,slot="X",gene_key="gene",
                         path=str(path),size=path.stat().st_size,mtime=path.stat().st_mtime_ns,
                         indices=str(ix),index_hash=hashlib.sha256(ids.astype("<i8").tobytes()).hexdigest()))
    cache=SetCache(cfg, torch.device("cpu"))
    vectors, epochs=cache.patient(rows[:1], True)[0]
    plan=schedules(rows[:1],cfg,True)[0][0]
    counts=aligned_counts(rows[0],np.arange(6),["A","B","C"],cfg["cache"],cache.sources[path])
    expected=np.stack((mat[:6,1],mat[:6,0]+mat[:6,2],np.zeros(6)),axis=1)
    np.testing.assert_array_equal(counts.toarray(),expected)
    online=cache.encoder(torch.from_numpy(expected[plan].astype("float32")))["cell_set_embedding"]
    np.testing.assert_allclose(vectors,online.detach().numpy(),atol=1e-5)
    assert sum(epochs==0)==sum(epochs==1)==2
    assert not np.array_equal(plan[epochs==0],plan[epochs==1])
    assert np.array_equal(vectors,cache.patient(rows[:1],True)[0][0])
    output=tmp_path/"out"
    run(cfg, rows, cache, output, torch.device("cpu"))
    preds=list(csv.DictReader((output/"oof_predictions.csv").open()))
    assert len(preds)==5*4 and all(row["family"]!="D" for row in preds)
    assert len(list((output/"folds").glob("*/*.pt")))==12
    assert json.loads((output/"challenges.json").read_text())["D"]["metrics"]["auroc"] is None
    for split in json.loads((output/"splits.json").read_text()).values():
        assert not set(split["train"]) & set(split["test"])
    assert score([{"y":0,"p_R":0.2}])["specificity"]==1

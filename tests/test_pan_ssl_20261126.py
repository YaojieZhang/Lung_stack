import json
import pickle
from pathlib import Path

import h5py
import numpy as np
import pytest
import torch
from scipy import sparse

from stack.classifier.pan_cache import SetCache
from stack.classifier.pan_expression import build_store, ExpressionStore, InvalidCounts
from stack.classifier.pan_prepare import fold_spec, save_index, make_folds
from stack.classifier.pan_registry import digest
from stack.classifier.pan_ssl import adapt, masked_nb, unfreeze
from stack.classifier.pan_ssl_dataset import DomainDataset
from stack.classifier.pan_train import run
from stack.model_loading import load_model_from_checkpoint
from stack.models.core import StateICLModel


def write_expression(path, matrix, fmt):
    with h5py.File(path,'w') as f:
        f.create_group('var').create_dataset('symbol',data=[b'"A"',b'B',b'B',b'C'])
        if fmt=='dense':
            f.create_dataset('X',data=matrix)
        else:
            m=sparse.csr_matrix(matrix).asformat(fmt)
            g=f.create_group('X')
            g.attrs.update({'shape':m.shape,'encoding-type':fmt+'_matrix'})
            for k in ('data','indices','indptr'):
                g.create_dataset(k,data=getattr(m,k))


@pytest.mark.parametrize('fmt',['csr','csc','dense'])
def test_projection_and_noninteger(tmp_path,fmt):
    a=np.arange(80,dtype=np.float32).reshape(20,4)
    selected=np.arange(20)%3!=0
    p=tmp_path/'data.h5ad'
    spec=dict(slot='X',gene_key='symbol')
    write_expression(p,a,fmt)
    with h5py.File(p) as f:
        store,stats=build_store(f,spec,selected,['B','A','missing'],{},tmp_path,'raw')
    result=ExpressionStore(store)
    expected=np.column_stack([a[:,1]+a[:,2],a[:,0],np.zeros(20)])
    expected[~selected]=0
    np.testing.assert_equal(result.take(np.arange(20)[::-1]).toarray(),expected[::-1])
    assert stats['duplicate']==1 and list(result.present)==[0,1]
    a[1,0]=.25
    write_expression(p,a,fmt)
    with h5py.File(p) as f, pytest.raises(InvalidCounts):
        build_store(f,spec,selected,['A'],{},tmp_path,'changed')


def test_both_branches_and_fold_isolation(tmp_path):
    torch.set_num_threads(1)
    torch.manual_seed(3)
    path=tmp_path/'source.h5ad'
    matrix=(np.arange(152).reshape(38,4)%7+1).astype('float32')
    write_expression(path,matrix,'csr')
    genes=['B','A','C','Z']
    gp=tmp_path/'genes.pkl'
    gp.write_bytes(pickle.dumps(genes))
    args=dict(n_genes=4,n_hidden=2,token_dim=4,n_cells=3,n_layers=3,n_heads=2,dropout=0.)
    ckpt=tmp_path/'base.ckpt'
    torch.save(dict(hyper_parameters=dict(model_config=args),state_dict=StateICLModel(**args).state_dict()),ckpt)
    cfg=dict(task='toy',cache=str(tmp_path/'cache'),checkpoint=str(ckpt),genelist=str(gp),families={},
             cells_per_set=3,ssl=dict(seed=3,sets_per_patient=1,train_layers=[1,2],mask_rate=.5,precision='fp32',
             accumulation=2,lr=.001,weight_decay=.0001,clip_norm=1.),ssl_banned=['C'],heads=['layernorm_linear','dropout_linear'],
             lrs=[5e-5,1e-4],epochs=1,sets_per_patient=2,model_seed=0,sampling_seed=123,
             encode_batch=1,head_batch=4,weight_decay=1e-4,dropout=.2,sources={'A':'all','B':'all'})
    from stack.classifier.pan_cache import file_hash
    sha=file_hash(path,tmp_path)
    with h5py.File(path) as f:
        store,_=build_store(f,dict(slot='X',gene_key='symbol'),np.ones(38,bool),genes,{},tmp_path,sha)
    pool=[]
    for i,family in enumerate(['A','A','B','B','C','extra','extra','extra']):
        pool.append(dict(source=family,family=family,patient=f'p{i}',specimen=f's{i}',sample=f's{i}',
                         site='lung_tumor',path=str(path),gsms=[],store=store,source_sha256=sha,
                         **save_index(tmp_path,np.arange(4*i,4*i+4))))
    reg=[dict(r,y=i%2,role='challenge' if i==4 else 'dev',view='all',gene_key='symbol',slot='X',
              size=path.stat().st_size,mtime=path.stat().st_mtime_ns) for i,r in enumerate(pool[:5])]
    folds=make_folds(cfg,reg,pool,pool,[])
    fold=folds['A']
    assert set(fold['test'])=={'p0','p1'} and set(fold['ssl_indices'])=={2,3,5,6,7}
    alias=[dict(pool[5],patient='p0'),dict(pool[6],specimen='s1')]
    guarded=fold_spec(cfg,reg,pool+alias,pool,'A')
    assert not set(guarded['ssl_indices']) & {8,9}
    unlabeled=DomainDataset(pool,cfg)
    altered=DomainDataset([dict(r,response='R' if i%2 else 'NR') for i,r in enumerate(pool)],cfg)
    assert unlabeled.draws==altered.draws
    x,p,_=unlabeled[0]
    base=load_model_from_checkpoint(ckpt,device=torch.device('cpu'))
    unfreeze(base,[1,2])
    loss=masked_nb(base,x,p,.5,torch.Generator().manual_seed(1))
    torch.testing.assert_close(loss,masked_nb(base,altered[0][0],p,.5,torch.Generator().manual_seed(1)))
    assert torch.isfinite(loss)
    before={k:t.clone() for k,t in base.state_dict().items()}
    cfg['branch']='ssl_adapted'
    def provider(name):
        inputs=[pool[i] for i in folds[name]['ssl_indices']]
        checkpoint=adapt(cfg,inputs,'cpu') if cfg['branch']=='ssl_adapted' else ckpt
        return SetCache(dict(cfg,checkpoint=str(checkpoint)),torch.device('cpu'))
    b=provider('A')
    restored=load_model_from_checkpoint(b.cfg['checkpoint'],device=torch.device('cpu'))
    changed=[k for k,v in restored.state_dict().items() if not torch.equal(before[k],v)]
    assert changed and all(k.startswith(('layers.1.','layers.2.')) for k in changed)
    for branch in ('frozen_base','ssl_adapted'):
        cfg['branch']=branch
        out=tmp_path/branch
        run(cfg,reg,None,out,torch.device('cpu'),cache_for_fold=provider,expected_splits=folds)
        assert len(list((out/'folds').glob('*/*.pt')))==8
        assert json.loads((out/'challenges.json').read_text())['C']['metrics']['auroc'] is None
    from stack.classifier.pan_experiment import paired_report
    paired_report(tmp_path/'frozen_base',tmp_path/'ssl_adapted',tmp_path/'paired.json')
    assert json.loads((tmp_path/'paired.json').read_text())['patients']==4


def test_dated_hjj_uses_main_counts(tmp_path,monkeypatch):
    import sys
    from types import SimpleNamespace
    from stack.classifier.pan_registry import prepare
    source='In House-NSCLC-136'
    path=tmp_path/'HJJ_NSCLC_verified_1126.h5ad'
    write_expression(path,np.ones((4,4),np.float32),'csr')
    with h5py.File(path,'a') as f:
        f['var'].move('symbol','gene_name')
        f['var'].attrs['_index']='gene_name'
        raw=f.create_group('raw')
        raw.create_dataset('X',data=-np.ones((4,1)))
        obs=f.create_group('obs')
        for k,v in [('patient_ids',b'p'),('sample_ids',b's'),('response',b'R')]:
            obs.create_dataset(k,data=[v]*4)
    class Workbook(dict):
        def close(self):
            pass
    book=Workbook(sheet1=SimpleNamespace(values=iter([['dataset','sample_ids','patient_ids','tissue','timepoint','treatment'],
                       [source,'s','p','lung_tumor','post','neoadjuvant_ICT']])),
                  sheet2=SimpleNamespace(values=iter([['dataset','source_h5ad'],[source,str(path)]])))
    monkeypatch.setitem(sys.modules,'openpyxl',SimpleNamespace(load_workbook=lambda *a,**kw:book))
    cfg=dict(task='post_tumor',workbook='test',sources={source:'all'},families={},patient_crosswalk={},
             timepoint='post',tissue='solid')
    prepare(cfg,tmp_path/'reg')
    row=json.loads((tmp_path/'reg/registry.json').read_text())['records'][0]
    assert (row['slot'],row['gene_key'],row['n'])==('X','gene_name',4)


def test_absent_gene_outside_nb_target():
    torch.manual_seed(2)
    base=StateICLModel(n_genes=4,n_hidden=2,token_dim=4,n_cells=3,n_layers=3,n_heads=2,dropout=0).eval()
    x=torch.tensor([[2.,1.,3.,0.]]*3)
    p=torch.tensor([0,1,2])
    def loss():
        return masked_nb(base,x,p,.67,torch.Generator().manual_seed(12))
    first=loss().detach()
    with torch.no_grad():
        base.output_mlp[-1].bias[-2:] += 3.
    torch.testing.assert_close(first,loss().detach(),rtol=1e-5,atol=1e-6)


@pytest.mark.parametrize('fmt',['csr','csc'])
def test_corrupt_sparse_index_is_caught_before_native_operations(tmp_path,fmt):
    path=tmp_path/'corrupt.h5ad'
    write_expression(path,np.ones((8,4)),fmt)
    with h5py.File(path,'r+') as f:
        f['X/indices'][4]=1_920_091_452
        with pytest.raises(InvalidCounts,match='Out-of-range'):
            build_store(f,dict(slot='X',gene_key='symbol'),np.ones(8,bool),['A','B'],{},tmp_path,'corrupt')


def test_scheduler_selects_assigned_cards_below_90_percent(monkeypatch):
    from stack.classifier import pan_launch
    def query(kind,fields):
        assert (kind,fields)==('gpu','index,uuid,utilization.gpu')
        return [['0','GPU-a','0'],['1','GPU-b','90'],['2','GPU-c','100'],
                ['3','GPU-d','89'],['4','GPU-e','N/A'],['7','GPU-h','15']]
    monkeypatch.setattr(pan_launch,'query',query)
    monkeypatch.setenv('PAN_GPU_IDS','auto')
    monkeypatch.delenv('CUDA_VISIBLE_DEVICES',raising=False)
    assert pan_launch.eligible_devices()==[('0','GPU-a'),('3','GPU-d'),('7','GPU-h')]
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES','GPU-d,7')
    assert pan_launch.eligible_devices()==[('3','GPU-d'),('7','GPU-h')]
    monkeypatch.setenv('PAN_GPU_IDS','7')
    assert pan_launch.eligible_devices()==[('7','GPU-h')]

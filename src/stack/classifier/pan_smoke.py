"""Exercise a real SSL update, strict reload and the two frozen classification heads."""
import argparse
import hashlib
import os
from pathlib import Path

import torch

from ..model_loading import load_model_from_checkpoint
from .model import StackCellSetClassifier
from .pan_cache import file_hash
from .pan_prepare import CONFIG,load
from .pan_registry import digest,read_config,save_json
from .pan_ssl import adapt,code_fingerprint
from .pan_ssl_dataset import DomainDataset


def fingerprint(model):
    return {n:hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
            for n,t in model.state_dict().items()}


def smoke(device='cuda'):
    device = torch.device(device)
    cfg = read_config(CONFIG/'pre_tumor.yaml')
    root = Path(cfg['cache'])
    prepared = load(root/'prepared.json')
    pool = load(root/'ssl_pool.json')
    fold = load(root/'registries/pre_tumor/splits.json')['In House-NSCLC-136']
    if digest(pool)!=prepared['pool']:
        raise ValueError('SSL pool changed')
    inputs = [pool[i] for i in fold['ssl_indices']]
    if digest(inputs)!=fold['ssl_manifest_sha']:
        raise ValueError('SSL smoke fold changed')
    rows = [next(r for r in inputs if r['source']=='In House-NSCLC-19')]
    checkpoint = adapt(cfg,rows,device,smoke=True)
    baseline = load_model_from_checkpoint(cfg['checkpoint'],device=torch.device('cpu'))
    before = fingerprint(baseline)
    del baseline
    base = load_model_from_checkpoint(checkpoint,device=torch.device('cpu'))
    after = fingerprint(base)
    updated = {n for n in before if before[n]!=after[n]}
    for i in cfg['ssl']['train_layers']:
        if not any(n.startswith(f'layers.{i}.') for n in updated):
            raise ValueError(f'No parameter updated in layer {i}')
    if any(not n.startswith(tuple(f'layers.{i}.' for i in cfg['ssl']['train_layers'])) for n in updated):
        raise ValueError('Parameter outside the allowed layers changed')
    x = DomainDataset(rows,cfg)[0][0].to(device)[None]
    reference = torch.load(checkpoint.with_name('smoke_embedding.pt'),map_location='cpu',weights_only=True)
    logits = {}
    for name in cfg['heads']:
        model = StackCellSetClassifier(base,n_classes=2,head_type=name,dropout=cfg['dropout']).to(device).eval()
        with torch.inference_mode():
            result = model(x)
            torch.testing.assert_close(result['cell_set_embedding'].cpu(),reference,rtol=1e-5,atol=1e-6)
            if not torch.isfinite(result['logits']).all():
                raise ValueError('Nonfinite smoke logits')
            logits[name] = result['logits'].cpu().tolist()
    output = dict(device=str(device),cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),gpu=torch.cuda.get_device_name(device) if device.type=='cuda' else None,
                  implementation=code_fingerprint(),registry=prepared['registries'],
                  checkpoint_sha=file_hash(checkpoint,root),input_shape=list(x.shape),
                  embedding_shape=list(reference.shape),changed_tensors=len(updated),logits=logits)
    save_json(Path(cfg['output'])/('smoke_'+device.type+'.json'),output)
    print('Smoke passed',output,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--device',default='cuda')
    smoke(parser.parse_args().device)

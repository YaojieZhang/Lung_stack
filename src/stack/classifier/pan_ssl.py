"""Fold-local masked NB adaptation of the last two STACK attention blocks."""
from collections import Counter
import hashlib
from pathlib import Path

import torch

from ..model_loading import load_model_from_checkpoint
from .pan_cache import file_hash, lock
from .pan_registry import atomic, digest, save_json
from .pan_ssl_dataset import DomainDataset


def code_fingerprint():
    files = sorted(Path(__file__).parent.glob('pan_*.py'))
    stack = Path(__file__).parents[1]
    files += [stack/'classifier/model.py',stack/'model_loading.py',stack/'models/core/base.py',
              stack/'models/core/losses.py',stack/'modules/attention.py']
    return digest([(p.name,hashlib.sha256(p.read_bytes()).hexdigest()) for p in files])


def unfreeze(base, layer_ids):
    base.eval().requires_grad_(False)
    for layer in layer_ids:
        base.layers[layer].train().requires_grad_(True)
    return [p for p in base.parameters() if p.requires_grad]


def masked_nb(base, counts, present, mask_rate, generator):
    # One specimen per microbatch. The original library size precedes masking.
    if counts.ndim!=2 or present.ndim!=1 or not present.numel():
        raise ValueError('Expected one cell set with measured gene indices')
    count = max(1,int(mask_rate*len(present)))
    hidden = present[torch.randperm(len(present),device=counts.device,generator=generator)[:count]]
    features = torch.log1p(counts).unsqueeze(0)
    features[:,:,hidden] = 0
    tokens = base._reduce_and_tokenize(features)
    embeddings = base._run_attention_layers(tokens).flatten(2)
    library = counts.sum(-1,keepdim=True)[None]
    _,dispersion,scale = base._compute_nb_parameters(embeddings,library)
    scale = scale.float()
    mean = scale[:,:,hidden] / scale[:,:,present].sum(-1,keepdim=True).clamp_min(1e-30) * library
    target = counts[None,:,hidden].float()
    loss,_ = base._compute_reconstruction_loss(mean,dispersion[:,:,hidden].float(),target,
                                               torch.ones_like(target,dtype=torch.bool))
    return loss


def adapt(cfg, records, device, *, smoke=False):
    device = torch.device(device)
    opts = cfg['ssl']
    if opts['precision']!='fp32':
        raise ValueError('This implementation uses the specified FP32 protocol')
    initial = file_hash(cfg['checkpoint'],cfg['cache'])
    input_hash = digest(records)
    version = digest(initial,input_hash,opts,cfg['cells_per_set'],code_fingerprint(),str(torch.__version__),
                     device.type,smoke)
    folder = Path(cfg['cache'])/('smoke_ssl' if smoke else 'adapted')/version
    checkpoint = folder/'encoder.ckpt'
    with lock(folder/'fit.lock'):
        if (folder/'completed.json').exists():
            import json
            complete = json.loads((folder/'completed.json').read_text())
            if file_hash(checkpoint,cfg['cache'])!=complete['encoder_sha256']:
                raise ValueError('Adapted checkpoint checksum differs')
            return checkpoint
        dataset = DomainDataset(records,cfg)
        total = min(1,len(dataset)) if smoke else len(dataset)
        if total==0:
            raise ValueError('Cannot adapt without SSL cell sets')
        torch.manual_seed(opts['seed'])
        base = load_model_from_checkpoint(cfg['checkpoint'],device=torch.device('cpu')).to(device)
        params = unfreeze(base,opts['train_layers'])
        optimizer = torch.optim.AdamW(params,lr=opts['lr'],weight_decay=opts['weight_decay'])
        generator = torch.Generator(device=device).manual_seed(opts['seed'])
        pos,history = 0,[]
        progress = folder/'resume.pt'
        if progress.exists():
            resume = torch.load(progress,map_location='cpu',weights_only=False)
            for name,module in resume['layers'].items():
                base.layers[int(name)].load_state_dict(module,strict=True)
            optimizer.load_state_dict(resume['optimizer'])
            generator.set_state(resume['mask_rng'])
            torch.set_rng_state(resume['cpu_rng'])
            if device.type=='cuda':
                torch.cuda.set_rng_state(resume['cuda_rng'],device)
            pos,history = resume['position'],resume['history']
            del resume
        save_json(folder/'manifest.json',dict(initial_sha256=initial,ssl_manifest_sha=input_hash,options=opts,
                  trainable=[n for n,p in base.named_parameters() if p.requires_grad],
                  sets_by_source=dict(Counter(dataset.records[i]['source'] for i,_ in dataset.draws[:total]))))
        while pos<total:
            group = min(opts['accumulation'],total-pos)
            optimizer.zero_grad(set_to_none=True)
            summed = 0.
            for idx in range(pos,pos+group):
                x,present,_ = dataset[idx]
                loss = masked_nb(base,x.to(device),present.to(device),opts['mask_rate'],generator)
                if not torch.isfinite(loss):
                    raise ValueError(f'Nonfinite masked NB at set {idx}')
                (loss/group).backward()
                summed += loss.detach().item()
            norm = torch.nn.utils.clip_grad_norm_(params,opts['clip_norm'],error_if_nonfinite=True)
            optimizer.step()
            pos += group
            history.append(dict(step=len(history)+1,sets=pos,nll=summed/group,gradient_norm=norm.item()))
            # Durable step-boundary snapshots. Intervening complete steps replay deterministically.
            if len(history)%25==0 or pos==total:
                state = dict(layers={i:base.layers[i].state_dict() for i in opts['train_layers']},
                             optimizer=optimizer.state_dict(),mask_rng=generator.get_state(),
                             cpu_rng=torch.get_rng_state(),position=pos,history=history,
                             cuda_rng=torch.cuda.get_rng_state(device) if device.type=='cuda' else None)
                atomic(progress,lambda f:torch.save(state,f))
                save_json(folder/'training_curve.json',history)
                print('SSL',version[:12],pos,'/',total,flush=True)
        if smoke:
            base.eval()
            with torch.inference_mode():
                x = dataset[0][0].to(device)[None]
                tokens = base._reduce_and_tokenize(torch.log1p(x))
                vector = base._run_attention_layers(tokens).flatten(2).mean(1).cpu()
                atomic(folder/'smoke_embedding.pt', lambda f: torch.save(vector,f))
        model_config = torch.load(cfg['checkpoint'],map_location='meta',weights_only=False)['hyper_parameters']['model_config']
        atomic(checkpoint,lambda f:torch.save(dict(hyper_parameters=dict(model_config=model_config),
                                                   state_dict=base.state_dict()),f))
        save_json(folder/'completed.json',dict(encoder_sha256=file_hash(checkpoint,cfg['cache']),sets=pos,
                                              steps=len(history),ssl_manifest_sha=input_hash))
    return checkpoint

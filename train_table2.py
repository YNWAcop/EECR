import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import time

import numpy as np
import torch

import clean
import frame_advance as advance
import frame_advance_model as architecture
import frame_collision as fusion
import frame_data
import frame_exposure as exposure
import frame_phrase
import frame_protocol as protocol


MODES = ('ordinary', 'top_cr', 'Hard', 'ee_cr')
NEW_SEEDS = (1111, 2222, 3333)
CLEAN = ('top_cr', 'ee_cr')
ORIGINAL = {'Hard':'random'}
MASK_SEED = 1111


def check(ok, reason):
    if not ok:
        raise RuntimeError(reason)


def source_hashes():
    modules = (clean, advance, architecture, fusion, frame_data, exposure, frame_phrase, protocol)
    files = [Path(__file__).resolve()] + [Path(m.__file__).resolve() for m in modules]
    check(len({p.parent for p in files[1:]}) == 1, 'Unexpected mixed training modules')
    return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in files}


def make_model(mode, v, a):
    if mode in CLEAN:
        model = clean.build(mode, v, a)
        model.cut = 1.
        return model
    return fusion.Model(v, a)


def auxiliary(net, tr, ii, rng, rates, frac, layout, mode, diag):
    if mode in CLEAN:
        # The original clean.py also records Jensen and empty-pair diagnostics.
        return clean.auxiliary(net, tr, ii, rng, rates, frac, layout, mode, diag)
    # Original frame_advance consumes the same layout draws even in ordinary.
    x, y = exposure.sample(tr, ii, rng, rates, frac)
    if mode == 'ordinary':
        return None
    check(mode == 'Hard', 'Unknown selector')
    pred, _ = net(fusion.tensors(x))
    target = torch.as_tensor(y, device=pred.device)[:, None]
    error = exposure.errors(pred.reshape(-1,6), target)
    return .5 * advance.dro(error, 0.)[0]


def numpy_state(gen):
    key, values, index, cached, last = gen.get_state()
    return key, values.tolist(), index, cached, last


def restore_numpy(gen, state):
    key, values, index, cached, last = state
    gen.set_state((key,np.asarray(values,dtype=np.uint32),index,cached,last))


def checkpoint(path, obj):
    tmp = path.with_name(path.name+'.part')
    torch.save(obj,tmp)
    exposure.commit_checkpoint(tmp,path)


def load(path, config):
    # No history directories, arbitrary pickle classes or external fallback.
    check(path.is_file() and not path.is_symlink(), f'Missing local checkpoint {path}')
    obj = torch.load(path, map_location='cpu', weights_only=True)
    check(obj['config']==config, f'Checkpoint config mismatch in {path}')
    return obj


def score(y, pred, ds):
    values = protocol.scores(y, pred)
    return values[[0,1,2,3,5,6]] if ds == 'simsv2' else values


def inputs(ds, splits):
    if ds == 'simsv2':
        import frame_advance_sims as cn
        fusion.BERT_PATH = cn.bert
        protocol.KEYS = cn.keys
        return cn.splits(ds, splits)
    return protocol.read_split_dict(ds)


def run(ds,mode,seed,folder):
    check(ds in ('mosi','mosei','simsv2') and mode in MODES and seed in NEW_SEEDS, 'Invalid job')
    check(protocol.SEED==MASK_SEED and clean.scale==1., 'Unexpected protocol seed or scale')
    check(torch.cuda.is_available(), 'CUDA is required')
    folder = Path(folder).resolve()
    folder.mkdir(parents=True,exist_ok=True)
    best, resume = folder/'best.pt', folder/'resume.pt'
    report, arrays = folder/'valid.json', folder/'valid.npz'
    for name in ('best.pt','best.pt.part','resume.pt','resume.pt.part','valid.json',
                 'valid.npz','valid.part.npz','valid.part.json'):
        check(not (folder/name).is_symlink(), f'Refusing symlink {name}')
    tag = f'{ds}_{mode}_{seed}'
    print('START train', tag, time.ctime(), flush=True)
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    raw = inputs(ds, ('train','valid'))
    tr,va = [protocol.Views(raw[k]) for k in ('train','valid')]
    # Keep Views.u unchanged. Only training randomness streams follow seed.
    tr.rng = np.random.RandomState(seed)
    tr.py = random.Random(seed)
    rng = np.random.RandomState(seed)
    layout = np.random.RandomState(seed+1701)
    eligible = np.flatnonzero(tr.d['text_bert'][:,1].sum(1)>=6)
    check(len(eligible)>=4, 'Insufficient eligible training utterances')
    steps = int(np.ceil(tr.n/24))
    config = dict(dataset=ds, mode=mode, seed=seed, eval_mask_seed=MASK_SEED,
        native_mode=ORIGINAL.get(mode,mode), tau='0.0',
        train=tr.signature(), valid=va.signature(), sources=source_hashes(),
        torch=str(torch.__version__), numpy=str(np.__version__), gpu=torch.cuda.get_device_name(),
        lr=[2e-5,4e-4], rank=.08 if mode in CLEAN else 0.,
        aux=0. if mode=='ordinary' else .5, steps=steps, max_epochs=16, patience=4)
    if report.exists():
        old = json.loads(report.read_text())
        check(old['config']==config and best.is_file() and arrays.is_file(),
              'Unexpected or incomplete previous job in output directory')
        with np.load(arrays,allow_pickle=False) as a:
            check(int(a['seed'])==seed and int(a['eval_mask_seed'])==MASK_SEED and
                  str(a['protocol'])==config['valid'] and a['p'].shape==(10,va.n)
                  and np.isfinite(a['p']).all(), 'Invalid validation file')
            for key,x in [('ids',va.ids),('y',va.y),('rates',protocol.RATES)]:
                np.testing.assert_array_equal(a[key],x)
        check(load(best,config)['epoch']==old['epoch'],'Stale best checkpoint')
        print('REUSE train',tag,flush=True)
        return
    check(resume.exists() or not (best.exists() or arrays.exists()),
          'Orphaned files in output directory, refusing to overwrite')
    dims = tr.d['vision'].shape[-1], tr.d['audio'].shape[-1]
    net = make_model(mode,*dims).cuda()
    opt = torch.optim.AdamW([dict(params=net.bert.parameters(),lr=2e-5),
        dict(params=[p for k,p in net.named_parameters() if not k.startswith('bert.')],lr=4e-4)])
    history, chosen, minimum = [], 0, float('inf')
    if resume.exists():
        state = load(resume,config)
        net.load_state_dict(state['net'])
        opt.load_state_dict(state['opt'])
        history,chosen,minimum = state['progress']
        check(1 <= chosen <= len(history) <= 16 and
              history[chosen-1]['mae']==minimum==min(x['mae'] for x in history),
              'Invalid resume progress')
        for gen,key in [(rng,'rng'),(layout,'layout'),(tr.rng,'rates'),(np.random,'global_numpy')]:
            restore_numpy(gen,state[key])
        tr.py.setstate(state['py'])
        random.setstate(state['global_py'])
        torch.set_rng_state(state['cpu'])
        torch.cuda.set_rng_state(state['gpu'])
        del state
        if chosen==len(history):
            # Interrupted between committing the optimizer state and the best weights.
            checkpoint(best,dict(net=net.state_dict(),epoch=chosen,config=config))
        else:
            check(load(best,config)['epoch']==chosen,'Best epoch inconsistent with resume')
        print('RESTORED',tag,len(history),'best',chosen,flush=True)
    for epoch in range(len(history)+1,17):
        if epoch-1-chosen>=4:
            break
        start = time.monotonic()
        net.advance_epoch = epoch
        net.train()
        rates = tr.training_rates()
        stats,diag = [],[]
        for j,ix in enumerate(np.array_split(rng.permutation(tr.n),steps)):
            opt.zero_grad(set_to_none=True)
            _,x,y,_ = tr.batch(ix,rates)
            target = torch.as_tensor(y.ravel(),device='cuda')
            pred,_ = net(fusion.tensors(x))
            loss = fusion.point(pred,target)
            loss.backward()
            ii = rng.choice(eligible,4,replace=False)
            frac = rng.uniform(.1,.9,len(ii))
            net.eval()
            aux = auxiliary(net,tr,ii,rng,rates,frac,layout,mode,diag)
            if aux is not None:
                aux.backward()
            net.train()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            stats.append(float(loss.detach()))
            if j%50==0:
                print(tag,epoch,j,steps,stats[-1],flush=True)
        p = fusion.predict(net,va,.5)
        mae = float(abs(p-va.y).mean())
        check(math.isfinite(mae),'Invalid validation loss')
        if mae<minimum:
            minimum,chosen = mae,epoch
        row = dict(epoch=epoch,mae=mae,seconds=time.monotonic()-start,
                   ordinary=float(np.mean(stats)),updates=epoch*steps)
        if mode in CLEAN:
            row['diagnostics'] = clean.summary(diag)
        history.append(row)
        checkpoint(resume,dict(config=config,net=net.state_dict(),opt=opt.state_dict(),
            progress=(history,chosen,minimum),rng=numpy_state(rng),layout=numpy_state(layout),
            rates=numpy_state(tr.rng),py=tr.py.getstate(),cpu=torch.get_rng_state(),
            gpu=torch.cuda.get_rng_state(),global_numpy=numpy_state(np.random),
            global_py=random.getstate()))
        if chosen==epoch:
            checkpoint(best,dict(net=net.state_dict(),epoch=chosen,config=config))
        print('VALID',tag,row,'best',chosen,flush=True)
    del opt
    saved = load(best,config)
    check(saved['epoch']==chosen,'Invalid best epoch')
    net.load_state_dict(saved['net'])
    del saved
    p = np.stack([fusion.predict(net,va,r) for r in protocol.RATES])
    values = np.stack([score(va.y,row,ds) for row in p])
    check(np.isfinite(values).all() and abs(minimum-values[5,-1])<1e-6,
          'Validation replay mismatch')
    tmp = folder/'valid.part.npz'
    np.savez_compressed(tmp,p=p,y=va.y,ids=va.ids,rates=protocol.RATES,seed=seed,
        eval_mask_seed=MASK_SEED,split='valid',protocol=config['valid'])
    tmp.replace(arrays)
    result = dict(config=config,epoch=chosen,history=history,
                  metrics=dict(zip(protocol.KEYS,values.mean(0).tolist())),by_rate=values.tolist())
    tmp = folder/'valid.part.json'
    tmp.write_text(json.dumps(result,indent=2,allow_nan=False))
    tmp.replace(report)
    resume.unlink(missing_ok=True)
    print('DONE train',tag,chosen,result['metrics'],flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('dataset',choices=('mosi','mosei','simsv2'))
    parser.add_argument('mode',choices=MODES)
    parser.add_argument('seed',type=int,choices=NEW_SEEDS)
    parser.add_argument('out_dir',type=Path)
    args = parser.parse_args()
    run(args.dataset,args.mode,args.seed,args.out_dir)

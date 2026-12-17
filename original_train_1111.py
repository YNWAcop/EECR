"""Independent development runs. The only scoring split here is validation."""
import argparse, hashlib, json, math, os, random, shutil, time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from frame_protocol import Views,read_split_dict,scores,RATES,KEYS,OUT
from frame_collision import Model,tensors,point,predict
from frame_exposure import sample,errors,commit_checkpoint

import clean as ext
ROOT=Path(os.environ.get('CLEAN_ROOT','runs'))
def dro(loss,tau):
    pair=loss.reshape(-1,3,2).mean(-1)
    if tau==0:
        val,idx=pair.max(1)
        w=F.one_hot(idx,3).to(pair)
    elif math.isinf(tau):
        val=pair.mean(1)
        w=torch.full_like(pair,1/3)
    else:
        if tau<0 or not math.isfinite(tau):raise ValueError(tau)
        val=tau*(torch.logsumexp(pair/tau,1)-math.log(3))
        w=(pair.detach()/tau).softmax(1)
    return val.mean(),w.repeat_interleave(2,1)/2

def save(path,data):
    tmp=path.with_suffix('.new')
    torch.save(data,tmp)
    commit_checkpoint(tmp,path)

def run(ds,mode,seed=1111,tau=0):
    assert seed==1111 and mode in ext.MODES
    torch.set_num_threads(2)
    torch.manual_seed(seed);random.seed(seed);np.random.seed(seed)
    tag=ds+'_'+mode
    folder=ROOT/tag
    folder.mkdir(parents=True,exist_ok=True)
    report=folder/'valid.json'

    if shutil.disk_usage(folder).free<3450000000:raise RuntimeError('Need space for atomic optimizer checkpoint')
    print('START',tag,time.ctime(),flush=True)
    ordinary=mode=='ordinary'
    extension=mode not in ('ordinary','random')

    raw=read_split_dict(ds)
    tr,va=[Views(raw[k]) for k in ('train','valid')]
    dims=tr.d['vision'].shape[-1],tr.d['audio'].shape[-1]
    net=ext.build(mode,*dims).cuda()
    net.cut=1/3 if ds=="simsv2" else 1.0
    opt=torch.optim.AdamW([dict(params=net.bert.parameters(),lr=2e-5),
        dict(params=[p for k,p in net.named_parameters() if not k.startswith('bert.')],lr=4e-4)])
    eligible=np.flatnonzero(tr.d['text_bert'][:,1].sum(1)>=6)
    rng=np.random.RandomState(seed)
    layout=np.random.RandomState(seed+1701)
    tr.rng=np.random.RandomState(seed);tr.py=random.Random(seed)
    best=folder/'best.pt';resume=folder/'resume.pt'
    history=[];chosen=0;minimum=float('inf')
    files=[Path(__file__),Path('frame_protocol.py'),Path('frame_collision.py'),Path('frame_exposure.py')]
    files=sorted(Path('.').glob('*.py'))
    config=dict(dataset=ds,mode=mode,seed=seed,tau=str(tau),eval_mask_seed=1111,
                sources={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
    config.update(train=tr.signature(),valid=va.signature(),torch=str(torch.__version__),gpu=torch.cuda.get_device_name(),kappa=ext.scale,lr=[2e-5,4e-4],rank=.08,aux=.5)
    if report.exists():
        assert json.loads(report.read_text())['config']==config and best.exists() and (folder/'valid.npz').exists()
        print('REUSE',tag)
        return
    if resume.exists():
        state=torch.load(resume,map_location='cpu',weights_only=False)
        assert state['config']==config
        net.load_state_dict(state['net']);opt.load_state_dict(state['opt'])
        history,chosen,minimum=state['progress']
        rng.set_state(state['rng']);layout.set_state(state['layout'])
        tr.rng.set_state(state['rates']);tr.py.setstate(state['py'])
        torch.set_rng_state(state['cpu']);torch.cuda.set_rng_state(state['gpu'])
        del state
    elif best.exists():print('Replaying interrupted first epoch from fixed initialization')
    for epoch in range(len(history)+1,17):
        if epoch-1-chosen>=4:break
        start=time.monotonic();net.train();rates=tr.training_rates();stats=[];diag=[]
        for j,ix in enumerate(np.array_split(rng.permutation(tr.n),int(np.ceil(tr.n/24)))):
            opt.zero_grad(set_to_none=True)
            _,x,y,_=tr.batch(ix,rates)
            target=torch.as_tensor(y.ravel(),device='cuda')
            pred,delta=net(tensors(x))
            loss=point(pred,target)

            loss.backward()
            ii=rng.choice(eligible,4,replace=False);frac=rng.uniform(.1,.9,len(ii))
            net.eval()
            aux=ext.auxiliary(net,tr,ii,rng,rates,frac,layout,mode,diag)
            aux.backward()
            net.train()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            stats.append(float(loss.detach()))
            if j%50==0:print(tag,epoch,j,stats[-1],flush=True)
        p=predict(net,va,.5)
        mae=float(abs(p-va.y).mean())
        if not np.isfinite(mae):raise ValueError('Invalid validation loss')
        if mae<minimum:
            minimum=mae;chosen=epoch
            save(best,dict(net=net.state_dict(),epoch=epoch,config=config))
        history.append(dict(epoch=epoch,diagnostics=ext.summary(diag),mae=mae,seconds=time.monotonic()-start,ordinary=float(np.mean(stats))))
        print(tag,history[-1],flush=True)
        save(resume,dict(config=config,net=net.state_dict(),opt=opt.state_dict(),progress=(history,chosen,minimum),
            rng=rng.get_state(),layout=layout.get_state(),rates=tr.rng.get_state(),py=tr.py.getstate(),
            cpu=torch.get_rng_state(),gpu=torch.cuda.get_rng_state()))
    del opt
    state=torch.load(best,map_location='cpu',weights_only=True)
    assert state['epoch']==chosen and state['config']==config
    net.load_state_dict(state['net']);del state
    p=np.stack([predict(net,va,r) for r in RATES])
    values=np.stack([scores(va.y,row) for row in p])
    assert np.isfinite(values).all() and abs(minimum-values[5,-1])<1e-6
    np.savez_compressed(folder/'valid.npz',p=p,y=va.y,ids=va.ids,rates=RATES,seed=seed,protocol=va.signature())
    result=dict(config=config,epoch=chosen,history=history,metrics=dict(zip(KEYS,values.mean(0))),by_rate=values.tolist())
    tmp=folder/'valid.tmp';tmp.write_text(json.dumps(result,indent=2));tmp.replace(report)
    resume.unlink(missing_ok=True)
    print('DONE',tag,result['metrics'],flush=True)

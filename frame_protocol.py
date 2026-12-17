"""Single-seed, within-modality random missingness. Shared by all models."""
import hashlib,random,json
from pathlib import Path
import numpy as np
from sklearn.metrics import f1_score
from frame_data import DATA,read_split_dict

SEED=1111
RATES=np.arange(10)/10
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'frame_main'
OUT.mkdir(exist_ok=True)
KEYS=['Acc2_all','Acc2_nonzero','F1_all','F1_nonzero','Acc7','Corr','MAE']
def scores(y,p):
    y=np.asarray(y,dtype=float).reshape(-1);p=np.asarray(p,dtype=float).reshape(-1)
    assert y.shape==p.shape and np.isfinite(y).all() and np.isfinite(p).all()
    nz=y!=0
    a,b=y>=0,p>=0
    c,d=y[nz]>0,p[nz]>0
    return np.array([100*(a==b).mean(),100*(c==d).mean(),
        100*f1_score(a,b,average='weighted'),100*f1_score(c,d,average='weighted'),
        100*(np.rint(y.clip(-3,3))==np.rint(p.clip(-3,3))).mean(),
        np.corrcoef(y,p)[0,1] if p.std()>0 else np.nan,abs(y-p).mean()])

class Views:
    def __init__(self,d):
        self.d=d
        self.ids=np.array(d['id'],dtype=str).reshape(-1)
        self.y=np.asarray(d['regression_labels'],dtype=np.float32).reshape(-1)
        assert len(set(self.ids))==len(self.y)
        self.n=len(self.y)
        self.u=[np.random.RandomState(SEED).uniform(size=(self.n,k)) for k in
                (d['text_bert'].shape[2],d['audio'].shape[1],d['vision'].shape[1])]
        self.rng=np.random.RandomState(SEED)
        self.py=random.Random(SEED)
    def training_rates(self):
        r=self.rng.uniform(size=(3,self.n))
        for row in r:row[self.py.sample(range(self.n),self.n//2)]=0
        return r
    def batch(self,ix,r):
        ix=np.asarray(ix)
        rates=r[:,ix] if np.ndim(r) else np.full((3,len(ix)),r)
        t=np.array(self.d['text_bert'][ix],np.float32,copy=True)
        tm=t.copy()
        mask=t[:,1].astype(bool)
        drop=(self.u[0][ix]<=rates[0,:,None])&mask
        drop[:,0]=False
        drop[np.arange(len(ix)),mask.sum(1)-1]=False
        tm[:,0][drop]=100
        full=[];part=[]
        for j,key in enumerate(('audio','vision'),1):
            x=np.nan_to_num(np.asarray(self.d[key][ix],np.float32),neginf=0,posinf=0)
            lengths=np.asarray(self.d[key+'_lengths']).reshape(-1)[ix]
            valid=np.arange(x.shape[1])[None,:]<lengths[:,None]
            keep=(self.u[j][ix]>rates[j,:,None])&valid
            full.append(x);part.append(x*keep[:,:,None])
        return (full[1],full[0],t),(part[1],part[0],tm),self.y[ix,None],(1-rates[0,:,None]).astype('f')
    def signature(self):
        h=hashlib.sha256()
        for x in (self.ids,self.y,*self.u):h.update(x.tobytes())
        h.update(Path(__file__).read_bytes())
        return h.hexdigest()

def publish(ds,method,split,data,p,epoch):
    p=np.asarray(p)
    assert p.shape==(len(RATES),data.n) and np.isfinite(p).all()
    path=OUT/f'{ds}_{method}_{split}.npz'
    tmp=path.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,ids=data.ids,y=data.y,p=p,rates=RATES,seed=SEED,protocol=data.signature(),
                        method=method,split=split,ds=ds,epoch=epoch)
    tmp.replace(path)
    print(method,ds,split,dict(zip(KEYS,np.mean([scores(data.y,q) for q in p],0))),flush=True)

"""Matched six-view layout batches for eligible test utterances."""
import hashlib
import numpy as np
from frame_advance_model import partition


def batches(d,ix,r,hashobj):
    # Exactly reproduce the matched branch in the archived mechanism.py.
    rng=np.random.RandomState(1111)
    for start in range(0,len(ix),6):
        ii=ix[start:start+6]
        v,a,_=d.batch(ii,.5)[1]
        raw=np.asarray(d.d['text_bert'][ii],np.float32)
        t=partition(raw,np.full(len(ii),r/100),rng,rng,np.repeat('random',len(ii)),{})
        for x in (ii,t):
            hashobj.update(x.tobytes())
        yield v,a,t


def verify_budget(d,ix,r):
    rng=np.random.RandomState(1111)
    raw=np.array(d.d['text_bert'][ix],np.float32,copy=True)
    n=raw[:,1].sum(1).astype('i')-2
    expected=np.clip(np.rint(n*(r/100)).astype('i'),2,n-2)
    # Sentinel IDs avoid conflating preexisting [UNK] tokens with an intervention.
    raw[:,0]=np.arange(raw.shape[2])[None,:]+500
    t=partition(raw,np.full(len(ix),r/100),rng,rng,np.repeat('random',len(ix)),{})
    mask=(t[:,0]==100).reshape(len(ix),6,-1)
    np.testing.assert_array_equal(mask.sum(-1),np.repeat(expected[:,None],6,axis=1))
    assert (mask[:,0::2].astype(int)+mask[:,1::2]==mask[:,0:1].astype(int)+mask[:,1:2]).all()
    assert np.isin(mask.sum(1),[0,3,6]).all()
    return dict(n=len(ix),min_removed=int(expected.min()),max_removed=int(expected.max()),
                actual_rate_mean=float((expected/n).mean()),mask_sha256=hashlib.sha256(mask.tobytes()).hexdigest())

from collections import Counter
import torch
N='not no never neither nor none cannot nobody nothing nowhere without'.split()
C='don didn doesn can isn wasn weren won wouldn couldn shouldn aren haven hasn hadn needn mustn ain shan mightn'.split()
def cases(d,v):
    out=[];counts=Counter();hist=Counter()
    rng=np.random.RandomState(1111)
    for i,x in enumerate(d.d['text_bert']):
        t=[v[int(z)] for z in x[0,:int(x[1].sum())]]
        assert t[0]=='[CLS]' and t[-1]=='[SEP]'
        spans=[]
        for j,a in enumerate(t[:-1]):
            if a in C and t[j+1] in ["'","’"] and t[j+2]=='t':k=3
            elif a in C and t[j+1]=='##t':k=2
            elif a in N or a in [u+'t' for u in C]:k=1
            else:continue
            if not t[j+k].startswith('##'):spans.append(list(range(j,j+k)))
        if len(spans)!=1:
            counts['multiple' if spans else 'none']+=1;continue
        g=spans[0]
        b=[j for j,a in enumerate(t[:-1]) if j not in g and a.isalpha() and not t[j+1].startswith('##') and t[j+1] not in ["'","’"] and t[j-1] not in ["'","’"]]
        if len(b)<len(g):counts['short']+=1;continue
        z=sorted(rng.choice(b,len(g),False).tolist())
        out.append((i,g,z));hist[' '.join(t[j] for j in g)]+=1
    counts['kept']=len(out)
    assert sum(counts.values())==d.n
    return out,dict(counts=counts,terms=hist,lexicon=N,contractions=C)
@torch.inference_mode()
def collect(net,d,ix,r=None,rows=None):
    rng=np.random.RandomState(1111);h=hashlib.sha256();ps=[]
    for j in range(0,len(ix),6):
        ii=ix[j:j+6];v,a,_=d.batch(ii,.5)[1]
        raw=np.asarray(d.d['text_bert'][ii],np.float32)
        if r:
            n=6
            t=partition(raw,np.full(len(ii),r/100),rng,rng,np.repeat('random',len(ii)),{})
        else:
            n=2;t=raw.repeat(2,0)
            for l,(i,g,z) in enumerate(rows[j:j+6]):
                assert i==ii[l] and len(g)==len(z) and not set(g)&set(z)
                t[l*2,0,z]=100;t[l*2+1,0,g]=100
        h.update(ii.tobytes());h.update(t.tobytes())
        x=tuple(torch.as_tensor(o,device='cuda') for o in (v.repeat(n,0),a.repeat(n,0),t))
        ps.append(net(x)[0].cpu().numpy().reshape(-1,n))
    p=np.vstack(ps)
    assert np.isfinite(p).all()
    return p,h.hexdigest()

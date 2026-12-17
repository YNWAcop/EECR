"""Separate CH-SIMSv2 extension. Official unaligned inputs, native labels, Chinese BERT."""
from pathlib import Path
import os,sys,json,hashlib,math
import numpy as np
from frame_data import MappedPickle,Array
base=Path(os.environ.get('CHSIMS_ROOT','data/chsims'))
source=base/'data/CHSIMSv2_official_unaligned.pkl'
bert=base/'pretrained/bert-base-chinese'
root=Path(__file__).resolve().parent/'frame_main/advance_sims'
keys=('Acc2_all','Acc2_nonzero','F1_all','F1_nonzero','Corr','MAE')
def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for part in iter(lambda:f.read(2**20),b''):h.update(part)
    return h.hexdigest()
def splits(ds,names_split=('train','valid')):
    if ds!='simsv2':raise ValueError(ds)
    with source.open('rb') as f:raw=MappedPickle(f).load()
    names=['id','text_bert','audio','vision','audio_lengths','vision_lengths','regression_labels']
    result={s:{k:raw[s][k].data if isinstance(raw[s][k],Array) else raw[s][k] for k in names} for s in names_split}
    for d in result.values():
        # Append missing SEP in padding so the shared mask never protects a real last word.
        t=d['text_bert']=np.array(d['text_bert'],copy=True)
        n=t[:,1].sum(1).astype(int)
        ix=np.flatnonzero(t[np.arange(len(t)),0,n-1]!=102)
        assert (n[ix]<t.shape[-1]).all() and not (t[ix,0]==102).any()
        assert not t[ix,:,n[ix]].any()
        t[ix,0,n[ix]]=102
        t[ix,1,n[ix]]=1
        d['appended_sep']=ix.tolist()
    return result
def provenance():
    return dict(source=digest(source),bert={k:digest(bert/k) for k in ('config.json','model.safetensors','vocab.txt')})
def metrics(y,p):
    from frame_protocol import scores
    return np.asarray(scores(y,p))[[0,1,2,3,5,6]]

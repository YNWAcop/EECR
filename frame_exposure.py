"""Worst coupling of equal-size text masks with exactly fixed token marginals."""
import sys,time,random
import shutil,os
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from frame_protocol import *
from frame_collision import Model,tensors,point,predict

def commit_checkpoint(tmp,path):
    # A Windows reader can temporarily deny replacement. Keep the complete
    # temporary file on persistent failure and never unlink the old state first.
    for attempt in range(31):
        try:
            tmp.replace(path)
            return
        except PermissionError:
            if attempt==30:raise
            time.sleep(min(.25*2**attempt,3.))

# Adjacent rows are complements. Each block is visible in exactly one row of each pair.
KEEP=np.array([[1,1,0,0],[0,0,1,1],[1,0,1,0],[0,1,0,1],[1,0,0,1],[0,1,1,0]],bool)
def views(t,rng,rates,partition=None):
    result=np.repeat(t[:,None],6,axis=1)
    for i,(x,r) in enumerate(zip(result,rates)):
        n=int(x[0,1].sum())-2
        assert n>=4
        missing=int(np.clip(round(n*r),2,n-2))
        size=min(missing,n-missing)//2
        order=rng.permutation(n)+1
        common=order[4*size:4*size+missing-2*size]
        x[:,0,common]=100
        for k,block in enumerate(order[:4*size].reshape(4,size)):
            x[:,0][np.ix_(~KEEP[:,k],block)]=100
    return result.reshape(-1,3,t.shape[-1])

def errors(p,target):
    return F.smooth_l1_loss(p,target,beta=.5,reduction='none')+.16*F.softplus(-2*target.sign()*p)

def sample(d,ix,rng,rates,frac,bank=None):
    _,(v,a,_),y,_=d.batch(ix,rates)
    assert bank is None
    raw=np.asarray(d.d['text_bert'][ix],dtype=np.float32)
    t=views(raw,rng,frac,None if bank is None else bank.scores(ix,raw))
    return (v.repeat(6,0),a.repeat(6,0),t),y.ravel()

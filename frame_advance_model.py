"""Structured six-view training. Inference uses only observed inputs."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from frame_collision import Model,Stream
from frame_exposure import KEEP,errors
def partition(t,frac,rng,layout,kinds,scores):
    out=np.repeat(t[:,None],6,1)
    for i,(x,r,k) in enumerate(zip(out,frac,kinds)):
        n=int(x[0,1].sum())-2
        if n<4:raise ValueError('short auxiliary sentence')
        m=int(np.clip(round(n*r),2,n-2))
        s=min(m,n-m)//2
        order=rng.permutation(n)+1
        if k=='span':
            start=layout.randint(1,n-4*s+2)
            active=np.arange(start,start+4*s)
            order=np.r_[active,order[~np.isin(order,active)]]
        elif k in ('saliency','shuffle','stride'):
            z=scores[i][1:n+1]
            idx=np.argsort(-(z+layout.normal(0,.15*max(z.std(ddof=1),1e-6),n)))+1
            # Reuse the independent uniform permutation already drawn for every row.
            # Keep the same noisy ranking, common mask and RNG consumption.
            active=(order[np.isin(order,idx[:4*s])] if k=='shuffle' else
                    idx[:4*s].reshape(2,s,2).transpose(0,2,1).flatten())
            if k=='stride':active=idx[:4*s].reshape(s,4).T.flatten()
            order=np.r_[active,layout.permutation(idx[4*s:])]
        elif k!='random':raise ValueError(k)
        x[:,0,order[4*s:4*s+m-2*s]]=100
        for j,b in enumerate(order[:4*s].reshape(4,s)):
            x[:,0][np.ix_(~KEEP[:,j],b)]=100
    return out.reshape(-1,3,t.shape[-1])

def rank_loss(p,y,w):
    pred=(w*p.reshape(len(y),6,-1).mean(-1)).sum(1)
    if (y>0).any() and (y<0).any():
        return F.softplus(pred[y<0][None,:]-pred[y>0][:,None]).mean()
    return p.sum()*0

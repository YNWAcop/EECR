"""Training-only EECR for frame_lnln. Add aux.backward(net, rates) before opt.step().
No extra optimizer step, weight, teacher input, or change to LNLN.predict.
"""
import numpy as np
import torch
from torch.nn import functional as F


# Frozen frame_exposure.KEEP and frame_advance_model.partition (random branch).
KEEP = np.array([[1,1,0,0],[0,0,1,1],[1,0,1,0],[0,1,0,1],[1,0,0,1],[0,1,1,0]],bool)


def views(t, frac, rng):
    out = np.repeat(t[:,None],6,1)
    for x,r in zip(out,frac):
        n = int(x[0,1].sum())-2
        if n<4:
            raise ValueError('short auxiliary sentence')
        m = int(np.clip(round(n*r),2,n-2))
        s = min(m,n-m)//2
        order = rng.permutation(n)+1
        x[:,0,order[4*s:4*s+m-2*s]] = 100
        for j,b in enumerate(order[:4*s].reshape(4,s)):
            x[:,0][np.ix_(~KEEP[:,j],b)] = 100
    return out.reshape(-1,3,t.shape[-1])


def objective(p,y):
    # clean.auxiliary, mode=ee_cr, English scale=1. Both coefficients are absolute.
    target = y[:,None].expand_as(p)
    e = F.smooth_l1_loss(p,target,beta=.5,reduction='none')+.16*F.softplus(-2*target.sign()*p)
    w = F.one_hot(e.reshape(-1,3,2).mean(2).argmax(1),3).to(e).repeat_interleave(2,1)/2
    pos,neg = y>0,y<0
    if pos.any() and neg.any():
        z = p[neg][:,None,:,None]-p[pos][None,:,None,:]
        cr = (F.softplus(z)*w[neg][:,None,:,None]*w[pos][None,:,None,:]).sum((-2,-1)).mean()
    else:
        cr = p.sum()*0
    return .5*(w*e).sum(1).mean()+.08*cr


class EECR:
    def __init__(self,tr,seed):
        self.tr = tr
        self.rng = np.random.RandomState(seed)
        self.eligible = np.flatnonzero(tr.d['text_bert'][:,1].sum(1)>=6)
        if len(self.eligible)<4:
            raise ValueError('need four eligible training utterances')
        self.rates = None

    def backward(self,net,rates):
        if not net.training or not torch.is_grad_enabled():
            raise RuntimeError('EECR is training-only')
        # Match Table II's per-epoch RNG draw without changing LNLN's batch order.
        if rates is not self.rates:
            self.rng.permutation(self.tr.n)
            self.rates = rates
        ii = self.rng.choice(self.eligible,4,replace=False)
        frac = self.rng.uniform(.1,.9,len(ii))
        _,(v,a,_),y,_ = self.tr.batch(ii,rates)
        t = views(np.asarray(self.tr.d['text_bert'][ii],np.float32),frac,self.rng)
        device = next(net.parameters()).device
        v,a,t,y = [torch.as_tensor(q,device=device) for q in (v,a,t,y.ravel())]
        part = (v.repeat_interleave(6,0),a.repeat_interleave(6,0),t)
        flags = [(m,m.training) for m in net.modules()]
        try:
            net.eval()
            p = net((None,)*3,part)['sentiment_preds'].reshape(4,6)
            loss = objective(p,y)
            if not torch.isfinite(loss):
                raise FloatingPointError('invalid LNLN+EECR loss')
            loss.backward()
            return loss.detach()
        finally:
            for m,flag in flags:
                m.training = flag

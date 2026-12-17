import torch,numpy as np
from torch import nn
from torch.nn import functional as F
from frame_collision import Model,tensors
from frame_advance_model import partition,rank_loss
from frame_exposure import errors
MODES=['ee_cr','top_cr']
scale=1.
def build(mode,v,a):
    assert mode in MODES
    return Model(v,a)

def weights(e,m):
    if m.startswith('top'):return torch.zeros_like(e).scatter_(1,e.topk(2,1).indices,.5)
    if m=='mean_rank':return torch.full_like(e,1/6)
    return F.one_hot(e.reshape(-1,3,2).mean(2).argmax(1),3).to(e).repeat_interleave(2,1)/2
def cr(p,y,w):
    pos=y>0;neg=y<0
    if not(pos.any() and neg.any()):return p.sum()*0
    z=p[neg][:,None,:,None]-p[pos][None,:,None,:]
    return (F.softplus(scale*z)*w[neg][:,None,:,None]*w[pos][None,:,None,:]).sum((-2,-1)).mean()
def auxiliary(net,tr,ii,rng,rates,frac,layout,mode,diag):
    _,(v,a,_),y,_=tr.batch(ii,rates)
    raw=np.asarray(tr.d['text_bert'][ii],np.float32)
    t=partition(raw,frac,rng,layout,np.repeat('random',len(ii)),{})
    v,a,t=tensors((v,a,t))
    p=net((v.repeat_interleave(6,0),a.repeat_interleave(6,0),t))[0].reshape(-1,6)
    y=torch.as_tensor(y.ravel(),device=p.device)
    e=errors(p,y[:,None].expand_as(p));w=weights(e,mode)
    r=rank_loss(scale*p,y,w);c=cr(p,y,w)
    loss=.5*(w*e).sum(1).mean()+.08*(c if mode.endswith('_cr') else r)
    with torch.no_grad():
        n=int((y>0).sum()*(y<0).sum())
        spread=(w*(p-(w*p).sum(1,keepdim=True))**2).sum(1)
        diag.append([n,float(c-r),float(spread.mean())])
    return loss
def summary(d):
    n,g,v=np.array(d).T
    return dict(empty_fraction=float((n==0).mean()),pairs=int(n.sum()),jensen_active=float(g.sum()/max(1,(n>0).sum())),weighted_variance=float(v.mean()))
def test():
    torch.manual_seed(1111)
    p=torch.randn(4,6,dtype=torch.float64,requires_grad=True)
    y=torch.tensor([1.,-1.,0.,1.])
    for m in MODES:
        w=weights(p.detach(),m)
        a=cr(p,y,w)
        b=sum(w[1,k]*w[i,l]*F.softplus(p[1,k]-p[i,l]) for i in [0,3] for k in range(6) for l in range(6))/2
        torch.testing.assert_close(a,b)
        torch.testing.assert_close(torch.autograd.grad(a,p)[0],torch.autograd.grad(b,p)[0])
        assert a>=rank_loss(p,y,w)-1e-12
        assert cr(p,y.abs(),w)==0
    print('CR values, gradients, Jensen and empty-pair checks OK')

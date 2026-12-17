"""Ordinal comparisons conditional on identical observed text. Candidate and its ablations only."""
import sys,random,time,os
from frame_protocol import *
import torch
from torch import nn
import torch.nn.functional as F
from transformers import BertModel
from frame_phrase import pack,phrases

BERT_PATH = DATA/'models/bert-base-uncased'

class Stream(nn.Module):
    def __init__(self,k):
        super().__init__()
        self.frame=nn.Sequential(nn.Linear(k,64),nn.LayerNorm(64),nn.GELU(),nn.Linear(64,32))
        self.att=nn.Linear(32,1)
    def forward(self,x):
        keep=x.abs().sum(-1,keepdim=True)>0
        h=self.frame(torch.asinh(x))
        w=self.att(h).masked_fill(~keep,-1e4).softmax(1)*keep
        mu=(w*h).sum(1)
        sd=((w*(h-mu[:,None]).square()).sum(1)+1e-6).sqrt()
        return torch.cat((mu,sd),1)

class Model(nn.Module):
    def __init__(self,v,a):
        super().__init__()
        self.bert=BertModel.from_pretrained(str(BERT_PATH),local_files_only=True)
        self.v=Stream(v);self.a=Stream(a)
        self.text=nn.Sequential(nn.Linear(768,128),nn.LayerNorm(128),nn.GELU())
        self.prior=nn.Linear(128,1)
        self.update=nn.Sequential(nn.Linear(257,128),nn.GELU(),nn.Dropout(.15),nn.Linear(128,1))
    def forward(self,x,shared=False):
        v,a,t=x
        if shared:
            assert torch.equal(t[::2],t[1::2])
            t=t[::2]
        z=self.bert(input_ids=t[:,0].long(),attention_mask=t[:,1].long()).last_hidden_state[:,0]
        h=self.text(z)
        frac=(t[:,0]==100).sum(1,keepdim=True)/t[:,1].sum(1,keepdim=True).clamp_min(1)
        if shared:h=h.repeat_interleave(2,0);frac=frac.repeat_interleave(2,0)
        u=self.update(torch.cat((self.v(v),self.a(a),h,frac),1)).flatten()
        return self.prior(h).flatten()+u,u

def tensors(x):return tuple(torch.as_tensor(a,device='cuda') for a in x)
def point(p,y):
    return F.smooth_l1_loss(p,y,beta=.5)+.16*F.softplus(-2*torch.sign(y)*p).mean()

@torch.no_grad()
def predict(net,d,r,wrong=False,compact=False):
    net.eval();ps=[]
    for ix in np.array_split(np.arange(d.n),int(np.ceil(d.n/48))):
        v,a,t=d.batch(ix,r)[1]
        if compact:t=pack(t)
        if wrong:v=np.roll(v,1,0);a=np.roll(a,1,0)
        ps.extend(net(tensors((v,a,t)))[0].cpu().tolist())
    return np.array(ps)

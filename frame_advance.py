"""Independent development runs. The only scoring split here is validation."""
import argparse, hashlib, json, math, os, random, shutil, time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from frame_protocol import Views,read_split_dict,scores,RATES,KEYS,OUT
from frame_collision import Model,tensors,point,predict
from frame_exposure import sample,errors,commit_checkpoint

ROOT=OUT/'advance'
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

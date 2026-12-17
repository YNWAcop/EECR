"""Matched utterances with identical observable phrases, retaining gap boundaries."""
from collections import Counter,defaultdict
import numpy as np
from frame_protocol import DATA,SEED

def pack(t):
    # Merge adjacent [UNK] tokens. Preserve both boundary markers and visible word order.
    z=np.zeros_like(t)
    for x,y in zip(t,z):
        ids=x[0,:int(x[1].sum())]
        ids=ids[np.r_[True,(ids[1:]!=100)|(ids[:-1]!=100)]]
        y[0,:len(ids)]=ids;y[1,:len(ids)]=1
    return z

def phrases(d,within):
    vocab=(DATA/'models/bert-base-uncased/vocab.txt').read_text(encoding='utf8').splitlines()
    texts=d.d['text_bert']
    video=[s.split('$_$')[0] for s in d.ids]
    df=Counter()
    batches=defaultdict(list)
    for i,x in enumerate(texts):
        df.update(set(map(int,x[0,1:int(x[1].sum())-1])))
        batches[video[i] if within else 'all'].append(i)
    def candidates(indices):
      groups=defaultdict(list)
      for i in indices:
        x=texts[i]
        ids=list(map(int,x[0,1:int(x[1].sum())-1]))
        seen=set()
        for a in range(len(ids)):
            if vocab[ids[a]].startswith('##'):continue
            for b in range(a+1,min(len(ids),a+6)+1):
                if b<len(ids) and vocab[ids[b]].startswith('##'):continue
                if a==0 and b==len(ids):continue
                if not any(vocab[k].isalpha() for k in ids[a:b]):continue
                phrase=tuple(([100] if a else [])+ids[a:b]+([100] if b<len(ids) else []))
                if phrase not in seen:groups[phrase].append(i);seen.add(phrase)
      return groups.items()
    best={};rng=np.random.RandomState(SEED)
    for phrase,items in (item for batch in batches.values() for item in candidates(batch)):
        if len(items)<2:continue
        score=sum(np.log((d.n+1)/(df[k]+1)) for k in phrase if k!=100)
        by=defaultdict(list)
        for i in items:by[video[i]].append(i)
        if not within and len(by)<2:continue
        for i in items:
            if i in best and best[i][0]>=score:continue
            if within:
                pool=by[video[i]]
                if len(pool)<2:continue
                j=i
                while j==i:j=pool[rng.randint(len(pool))]
            else:
                j=i
                while video[j]==video[i]:j=items[rng.randint(len(items))]
            best[i]=(score,j,phrase)
    pairs=[];tokens=[]
    for i,(_,j,phrase) in sorted(best.items()):
        assert i!=j and (video[i]==video[j])==within
        pairs.append((i,j))
        ids=[101,*phrase,102]
        t=np.zeros((3,50),np.float32)
        t[0,:len(ids)]=ids;t[1,:len(ids)]=1
        tokens.append(t)
    return np.array(pairs),np.array(tokens)

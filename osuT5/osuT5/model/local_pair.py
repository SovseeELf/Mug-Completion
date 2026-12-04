"""Decoder-side acoustic / observed-score reference reader for P5."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

RATE=16000


def acoustic(wave,times):
    if len(times)>256:
        return torch.cat([acoustic(wave,times[i:i+256]) for i in range(0,len(times),256)])
    # Same fixed acoustic analysis on both sides. Stem labels never enter the model.
    cuts=np.geomspace(45,7400,25)
    hz=np.fft.rfftfreq(1024,1/RATE)
    starts=np.array(times,dtype=int)*16
    vectors=[]
    for delay in (0,640,1280):
        idx=starts[:,None]+delay+np.arange(640)
        frames=np.where((idx>=0)&(idx<len(wave)),wave[idx.clip(0,len(wave)-1)],0.)
        power=abs(np.fft.rfft(frames*np.hanning(640),1024))**2
        vectors.extend(np.log1p(power[:,(hz>=lo)&(hz<hi)].mean(1)) for lo,hi in zip(cuts,cuts[1:]))
    return torch.from_numpy(np.stack(vectors,axis=1).astype(np.float32))


class Reader(nn.Module):
    def __init__(self,hidden,chart_size=6):
        super().__init__()
        self.key=nn.Linear(72,48)
        self.query=nn.Linear(hidden,48)
        self.value=nn.Sequential(nn.Linear(72+chart_size,64),nn.GELU(),nn.Linear(64,64))
        self.out=nn.Sequential(nn.Linear(72+64,96),nn.GELU(),nn.Linear(96,hidden))
        nn.init.zeros_(self.out[-1].weight);nn.init.zeros_(self.out[-1].bias)

    def forward(self,h,audio,ref,chart):
        k=F.normalize(self.key(ref),dim=-1)
        values=self.value(torch.cat((ref,chart),-1))
        return self.read(h,audio,k,values)

    def read(self,h,audio,k,values):
        q=F.normalize(self.key(audio)+.1*self.query(h),dim=-1)
        weights=(8*q@k.T).softmax(-1)
        return self.out(torch.cat((audio,weights@values),-1))


def observed_features(wave,objects,revision,device):
    """objects contains only retained (start ms, lane, end ms) triplets."""
    notes=sorted(objects)
    if not notes:return None
    previous=[];ends=np.full(4,-1);values=[];times=[]
    from itertools import groupby
    for t,group in groupby(notes,key=lambda n:n[0]):
        row=list(group)
        context=[]
        for i in (1,2):
            mask=previous[-i][1] if len(previous)>=i and t-previous[-i][0]<=500 else [0.]*4
            context.extend(mask)
        context.extend((ends>t).tolist())
        context.extend(min(1.,(t-previous[-i][0])/500) if len(previous)>=i else 1. for i in (1,2))
        lanes=[0.]*4
        for _,lane,end in row:
            base=[float(end>t),(end-t)/500,*[float(lane==j) for j in range(4)]]
            values.append(base+context if revision==2 else base)
            times.append(t);lanes[lane]=1.
        for _,lane,end in row:ends[lane]=end
        previous.append((t,lanes))
    return acoustic(wave,times).to(device),torch.tensor(values,dtype=torch.float32,device=device)



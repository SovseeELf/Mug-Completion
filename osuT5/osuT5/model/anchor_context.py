"""Event-level original audio/chart memory and independent decoder attention."""
from dataclasses import dataclass
import math
import torch
from torch import nn
from torch.nn import functional as F
from ..dataset.anchor_context import unpack_anchor_context


@dataclass(frozen=True)
class AnchorContextConfig:
    dim:int=256
    heads:int=4
    layers:int=2
    max_objects:int=1024
    reader_layers:tuple=(8,9,10,11)

    def validate(self,layer_count):
        if (any(type(v) is not int or v<=0 for v in (self.dim,self.heads,self.layers,self.max_objects))
                or not 0<self.dim<=768 or self.dim%self.heads or not 0<self.layers<=4
                or not 0<self.max_objects<=1024 or not self.reader_layers
                or len(set(self.reader_layers))!=len(self.reader_layers)
                or any(type(i) is not int or not 0<=i<layer_count for i in self.reader_layers)):
            raise ValueError('Invalid anchor context configuration')


class AnchorAudioCollector:
    """Gather only requested event features while the existing style encoder streams units."""
    def __init__(self,packed,frame_step_ms=None):
        self.packed=unpack_anchor_context(packed);self.sums=None;self.counts=None;self.frame_step_ms=frame_step_ms

    def add(self,audio,start,end):
        features=audio[0].detach().float()
        count,hidden=features.shape
        times=self.packed['anchor_times_ms'].to(features.device)
        n=len(times)
        if self.sums is None:
            self.sums=features.new_zeros(n,3,hidden);self.counts=features.new_zeros(n,3)
        if not n:return
        # The frozen Whisper output grid is uniform within this observed unit.
        step=self.frame_step_ms or (end-start)/count
        for k in (0,1):
            valid=(times[:,k]>=start)&(times[:,k]<end)
            indices=((times[:,k]-start)/step).floor().long().clamp(0,count-1)
            self.sums[:,k]+=features[indices]*valid[:,None]
            self.counts[:,k]+=valid
        first=((times[:,0]-start)/step).ceil().long().clamp(0,count)
        last=((times[:,1]-start)/step).ceil().long().clamp(0,count)
        length=(last-first).clamp_min(0)
        integral=torch.cat((features.new_zeros(1,hidden),features.cumsum(0)))
        self.sums[:,2]+=integral[last]-integral[first]
        self.counts[:,2]+=length

    def finish(self,hidden_size,device):
        n=len(self.packed['anchor_times_ms'])
        if self.sums is None:
            return torch.zeros(1,n,3,hidden_size,device=device),torch.zeros(1,n,3,dtype=torch.bool,device=device)
        return (self.sums/self.counts.clamp_min(1)[...,None])[None],(self.counts>0)[None]


class AnchorContextEncoder(nn.Module):
    def __init__(self,hidden_size,config):
        super().__init__();self.config=config
        self.event_projection=nn.Linear(hidden_size,config.dim)
        self.audio_projection=nn.Linear(hidden_size*3,config.dim)
        self.audio_valid_projection=nn.Linear(3,config.dim,bias=False)
        self.time_projection=nn.Linear(8,config.dim)
        self.roles=nn.Embedding(2,config.dim)
        self.encoder=nn.TransformerEncoder(nn.TransformerEncoderLayer(config.dim,config.heads,
            config.dim*4,dropout=0.,activation='gelu',batch_first=True,norm_first=True),
            config.layers,enable_nested_tensor=False)

    def forward(self,event_embeddings,packed,audio_features,audio_valid):
        p=unpack_anchor_context(packed);times=p['anchor_times_ms'].to(event_embeddings.device)
        roles=p['anchor_roles'].to(times.device);mask=p['anchor_object_mask'].to(times.device)[None]
        n=len(times)
        if n>self.config.max_objects:raise ValueError('Anchor memory exceeds capacity')
        if (audio_features.shape[:3]!=(1,n,3) or audio_valid.shape!=(1,n,3)
                or audio_valid.dtype!=torch.bool or not torch.isfinite(audio_features).all()
                or not torch.isfinite(times).all()):raise ValueError('Invalid anchor audio/time tensors')
        if not n:return event_embeddings.new_empty(1,0,self.config.dim),mask
        origin=p['anchor_hole_bounds_ms'][0].to(times.device)
        relative=(times-origin)/1000.;duration=(times[:,1]-times[:,0])/1000.
        logarithmic=relative.sign()*torch.log1p(relative.abs())/math.log(161.)
        clock=torch.stack((logarithmic[:,0],logarithmic[:,1],torch.log1p(duration)/math.log(17.),
            torch.sin(relative[:,0]),torch.cos(relative[:,0]),torch.sin(relative[:,1]),
            torch.cos(relative[:,1]),torch.tanh(duration/4.)),-1)
        dtype=self.event_projection.weight.dtype
        x=self.event_projection(event_embeddings.to(dtype))
        x=x+self.audio_projection(audio_features.masked_fill(~audio_valid[...,None],0).flatten(2).to(dtype))
        x=x+self.audio_valid_projection(audio_valid.to(dtype))+self.roles(roles)[None]
        x=x+self.time_projection(clock.to(dtype))[None]
        return self.encoder(x,src_key_padding_mask=~mask),mask


class AnchorContextCache:
    def __init__(self):self.entries={}


class AnchorContextAttention(nn.Module):
    def __init__(self,hidden_size,config):
        super().__init__();self.config=config
        self.norm=nn.LayerNorm(hidden_size)
        self.query=nn.Linear(hidden_size,config.dim,bias=False)
        self.key=nn.Linear(config.dim,config.dim,bias=False)
        self.value=nn.Linear(config.dim,config.dim,bias=False)
        self.position=nn.Linear(4,config.dim,bias=False)
        self.output=nn.Linear(config.dim,hidden_size,bias=False)
        nn.init.zeros_(self.output.weight)

    def forward(self,hidden,memory,mask,bounds,cache=None):
        if memory is None:raise ValueError('Anchor checkpoint requires explicit reference memory')
        if (memory.ndim!=3 or mask is None or mask.dtype!=torch.bool or mask.shape!=memory.shape[:2]
                or memory.shape[0]!=hidden.shape[0] or memory.shape[-1]!=self.config.dim
                or bounds is None or bounds.shape!=(hidden.shape[0],2)
                or not torch.isfinite(memory).all() or not torch.isfinite(bounds).all()):
            raise ValueError('Invalid decoder anchor memory')
        if not memory.shape[1]:return hidden
        if not mask.any(-1).all():raise ValueError('Nonempty anchor memory cannot be entirely masked')
        q=self.query(self.norm(hidden))
        seconds=bounds.to(q.dtype)/1000.
        clock=torch.cat((seconds.sign()*torch.log1p(seconds.abs())/math.log(161.),torch.sin(seconds/16.)),-1)
        q=q+self.position(clock)[:,None]
        if cache is not None and (not isinstance(cache,AnchorContextCache) or self.training or torch.is_grad_enabled()):
            raise ValueError('Anchor KV cache is only valid for no-grad evaluation')
        # Identity/version checks invalidate a request cache after any mutation.
        key=None
        if cache is not None:
            try:key=(memory.data_ptr(),memory._version,mask.data_ptr(),mask._version,tuple(memory.shape),memory.device,memory.dtype,q.dtype)
            except RuntimeError:pass
        cached=cache.entries.get(id(self)) if key is not None else None
        if cached is not None and cached[0]==key:k,v=cached[1:]
        else:
            states=memory.masked_fill(~mask[...,None],0)
            k,v=self.key(states),self.value(states)
            if key is not None:cache.entries[id(self)]=(key,k.detach(),v.detach())
        b,t,_=q.shape;h=self.config.heads;d=self.config.dim//h
        read=F.scaled_dot_product_attention(q.reshape(b,t,h,d).transpose(1,2),
            k.reshape(b,-1,h,d).transpose(1,2),v.reshape(b,-1,h,d).transpose(1,2),
            attn_mask=mask[:,None,None,:],dropout_p=0.)
        return hidden+self.output(read.transpose(1,2).reshape(b,t,-1)).to(hidden.dtype)

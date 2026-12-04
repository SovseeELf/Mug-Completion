"""Request-owned decoder conditioning; experiment weights live on a separate loaded model."""
from contextlib import contextmanager
from contextvars import ContextVar
import numpy as np
from pydub import AudioSegment
import torch
from torch.nn import functional as F

from ..event import EventType as ET
from ..model.local_pair import Reader,acoustic,observed_features


def read_audio(path,rate,normalize):
    if rate!=16000:raise ValueError('Local pairing requires the P5 16 kHz acoustic clock')
    sound=AudioSegment.from_file(path).set_frame_rate(rate).set_channels(1)
    pcm=np.asarray(sound.get_array_of_samples(),dtype=np.float32)
    if not pcm.size:raise ValueError('音频为空。')
    wave=pcm/(2**(8*sound.sample_width-1))
    peak=float(np.abs(pcm).max())
    return wave,pcm/peak if normalize and peak else pcm


class LocalPairRuntime:
    def __init__(self,model,tok,path,revision,strength=1.):
        state=torch.load(path,weights_only=True,map_location='cpu')
        reader=Reader(model.config.hidden_size,6 if revision==1 else 20)
        reader.load_state_dict(state['reader'])
        layer=model.get_decoder().layers[-1]
        params=dict(layer.named_parameters())
        if set(state['decoder'])!={'cross_attn.Wq.weight','cross_attn.Wq.bias'} or any(
                params[k].shape!=v.shape for k,v in state['decoder'].items()):
            raise ValueError('Local pair decoder is incompatible with this model')
        with torch.no_grad():
            for k,v in state['decoder'].items():
                if strength==1.:params[k].copy_(v)
                else:params[k].lerp_(v.to(params[k]),strength)
        self.reader=reader.to(device=model.device,dtype=model.dtype).eval().requires_grad_(False)
        self.device=model.device;self.revision=revision;self.strength=strength
        self.lo=tok.event_start[ET.TIME_SHIFT];self.hi=tok.event_end[ET.TIME_SHIFT];self.minimum=tok.event_range[ET.TIME_SHIFT].min_value
        self.mid=tok.mid_id;self.request=ContextVar('local_pair_window',default=None)
        model.register_forward_pre_hook(self.clock,with_kwargs=True)
        layer.register_forward_hook(self.read)

    @torch.no_grad()
    def memory(self,wave,known,holes,refinement,amp):
        rows=[(round(o.start),o.column,round(o.end)) for o in known if not any(a<=o.start<b for a,b in holes)
              and (refinement is None or (round(o.start),round(o.end),o.column,o.kind==ET.HOLD_NOTE) in refinement.pattern_original)]
        features=observed_features(wave,rows,self.revision,self.device)
        if features is None:return None
        ref,chart=features
        with torch.autocast(self.device.type,dtype=torch.bfloat16,enabled=amp):
            return F.normalize(self.reader.key(ref),dim=-1),self.reader.value(torch.cat((ref,chart),-1))

    @contextmanager
    def window(self,wave,start,end,memory):
        state=None
        if memory is not None:
            grid=acoustic(wave,np.arange(round(start),round(end)+20,10)).to(self.device)
            state=dict(grid=grid,memory=memory,last=torch.zeros((1,1),device=self.device,dtype=torch.long),
                       active=torch.zeros((1,1),device=self.device,dtype=torch.bool))
        token=self.request.set(state)
        try:yield
        finally:self.request.reset(token)

    def clock(self,module,args,kwargs):
        state=self.request.get()
        if state is None:return
        ids=kwargs['decoder_input_ids'];shift=(ids>=self.lo)&(ids<self.hi);mid=ids==self.mid
        ix=torch.where(shift|mid,torch.arange(1,ids.shape[-1]+1,device=ids.device),0).cummax(-1).values
        ticks=torch.where(shift,ids-self.lo+self.minimum,0)
        state['ticks']=torch.cat((state['last'],ticks),-1).gather(-1,ix).clamp(0,len(state['grid'])-1)
        state['live']=state['active']|mid.int().cumsum(-1).bool()
        state['last']=state['ticks'][:,-1:];state['active']=state['live'][:,-1:]

    def read(self,module,args,outputs):
        state=self.request.get()
        if state is None:return outputs
        h=outputs[0];key,value=state['memory']
        parts=[]
        for i in range(0,h.shape[1],32):
            sl=slice(i,i+32)
            update=self.reader.read(h[:,sl],state['grid'][state['ticks'][:,sl]],key,value)
            parts.append(h[:,sl]+(update*state['live'][:,sl,None]*self.strength).to(h.dtype))
        return (torch.cat(parts,1),*outputs[1:])

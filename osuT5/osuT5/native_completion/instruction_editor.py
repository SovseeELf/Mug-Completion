"""A P6 score editor conditioned directly on the tokens of a free-form sentence."""
import json
import math
import os
from pathlib import Path
from uuid import uuid4

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from conditioning_prep.chord_edit import SourceRows
from conditioning_prep.difficulty_edit import sha
from conditioning_prep.instruction_score import EMPTY, TAP, HEAD, TAIL, GUIDE_SIZE, ScoreView, checked_instruction, render_score
from style_audio import load_style_audio
from text_fusion_runtime import FrozenTextEncoder
from .chord_editor import BASE_SHA, ROOT, check_cancel, read_paired_frames


METHOD = 'instruction'
FORMAT = 'p6_instruction_score_v3'
TEXT_REV = '7999e1d3359715c523056ef9478215996d62a620'
TEXT_PATH = ROOT/'local_models/bge-small-zh-v1.5'/TEXT_REV
WEIGHTS = ROOT/'models/instruction_editor/v1/best.pt'


class TextPositionReader(nn.Module):
    """Learn where an observed score revision changes, continuously across a selection."""
    def __init__(self, points=12):
        super().__init__()
        self.words=nn.Sequential(nn.LayerNorm(512),nn.Linear(512,64))
        self.sequence=nn.GRU(64,48,batch_first=True,bidirectional=True)
        self.attention=nn.Linear(96,4)
        self.curve=nn.Sequential(nn.Linear(384,96),nn.GELU(),nn.Linear(96,points))
        nn.init.zeros_(self.curve[-1].bias)
        nn.init.zeros_(self.curve[-1].weight)

    def forward(self,words,mask):
        lengths=mask.long().sum(-1).cpu()
        packed=nn.utils.rnn.pack_padded_sequence(self.words(words),lengths,batch_first=True,enforce_sorted=False)
        result,_=self.sequence(packed)
        h,_=nn.utils.rnn.pad_packed_sequence(result,batch_first=True,total_length=words.size(1))
        attention=self.attention(h).masked_fill(~mask[...,None],-1e4).softmax(1)
        return self.curve((attention.transpose(1,2)@h).flatten(1))

    @staticmethod
    def at(curve,position):
        indices=position.clamp(0,1)*(curve.size(1)-1)
        left=indices.long()
        fraction=indices-left
        return curve.gather(1,left)*(1-fraction)+curve.gather(1,(left+1).clamp_max(curve.size(1)-1))*fraction


class InstructionScoreHead(nn.Module):
    def __init__(self, width=64):
        super().__init__()
        self.music = nn.Sequential(nn.LayerNorm(192),nn.Linear(192,32))
        self.score = nn.Linear(GUIDE_SIZE+32,width)
        self.local = nn.ModuleList(nn.Conv1d(width,width,3,dilation=d,padding=d) for d in (1,3,9))
        self.norm = nn.ModuleList(nn.LayerNorm(width) for _ in self.local)
        self.text = nn.Sequential(nn.LayerNorm(512),nn.Linear(512,width))
        self.language_read = nn.MultiheadAttention(width,4,batch_first=True)
        self.modulate = nn.Linear(width*2,width*2)
        self.final = nn.Sequential(nn.Linear(width*3,width*2),nn.GELU(),nn.Linear(width*2,25))
        nn.init.zeros_(self.final[-1].bias)

    def source_features(self, guide, paired, valid, text, text_mask):
        x = F.gelu(self.score(torch.cat((guide,self.music(paired)),dim=-1))) * valid[...,None]
        for conv,norm in zip(self.local,self.norm):
            x = (x+F.gelu(norm(conv(x.transpose(1,2)).transpose(1,2))))*valid[...,None]
        # The global score summary includes the complete visible selection even for long edits.
        whole = x.sum(1,keepdim=True)/valid.sum(1,keepdim=True)[:,:,None].clamp_min(1)
        words = self.text(text)
        word_read,_ = self.language_read(x,words,words,key_padding_mask=~text_mask,need_weights=False)
        sentence = torch.cat((word_read,words[:,:1].expand_as(word_read)),-1)
        scale,shift = self.modulate(sentence).chunk(2,-1)
        return torch.cat((x*(1+scale.tanh())+shift,whole.expand_as(x),word_read),-1)

    def symbol_parameters(self, features, guide, old, valid, text, text_mask):
        state = self.final(features)
        scores,offsets,exact,write = state.split((16,4,4,1),-1)
        if hasattr(self,'position_reader'):
            curve=self.position_reader(text,text_mask)
            write=write+self.position_reader.at(curve,guide[:,:,27])[...,None]
        before=F.one_hot(old,4).bool()
        # Express the free-writing distribution relative to this source's symbol
        # frequencies, so a dense LN passage and a sparse rice passage have
        # different reference levels even under the identical instruction.
        selected=(valid & (guide[:,:,28]>0))[...,None,None]
        log_prior=((before & selected).sum((1,2)).to(scores.dtype)+4.).log()[:,None,None,:]
        revised=(scores.reshape(*old.shape,4)+1.5*before+log_prior).log_softmax(-1)
        return revised,offsets.tanh(),exact,write

    @staticmethod
    def with_source_pointer(revised, old, write):
        # A pointer to the original symbol is available at every time and lane.
        # Its weight comes from the sentence and the actual chart at that location.
        before=F.one_hot(old,4).bool()
        return torch.logaddexp(F.logsigmoid(write[...,None])+revised,
                               F.logsigmoid(-write[...,None]).expand_as(revised).masked_fill(~before,-1e4))

    def forward(self, guide, paired, old, valid, text, text_mask):
        features=self.source_features(guide,paired,valid,text,text_mask)
        revised,offsets,exact,write=self.symbol_parameters(features,guide,old,valid,text,text_mask)
        return self.with_source_pointer(revised,old,write),offsets,exact,write.squeeze(-1)


def _lane_suffix(scores,legal,temperature,greedy,copy,original):
    z=np.where(legal,np.asarray(scores,dtype=np.float64)/temperature,-np.inf)
    n=len(z)
    # Empty has different competitors while the finger is up or down.
    # Normalize the same two conditional distributions used for training.
    free_norm=np.logaddexp.reduce(z[:,:,:HEAD+1],axis=-1)
    held_norm=np.logaddexp(z[:,:,EMPTY],z[:,:,TAIL])
    if copy is not None:
        delta=(original==HEAD).astype(int)-(original==TAIL)
        old_active=(delta.cumsum(0)-delta)>0
        z=np.where(copy[...,None] & (np.arange(4)!=original[...,None]),-np.inf,z)
    # Backward partition function for each lane, with an idle terminal state.
    suffix=np.zeros((n+1,4,2),np.float64)
    suffix[n,:,1]=-np.inf
    reduce=np.max if greedy else np.logaddexp.reduce
    for i in range(n-1,-1,-1):
        idle,held=suffix[i+1].T
        suffix[i,:,0]=reduce(np.stack((z[i,:,EMPTY]+idle,z[i,:,TAP]+idle,z[i,:,HEAD]+held)),axis=0)-free_norm[i]
        suffix[i,:,1]=reduce(np.stack((z[i,:,EMPTY]+held,z[i,:,TAIL]+idle)),axis=0)-held_norm[i]
        if copy is not None:
            suffix[i,copy[i]&old_active[i],0]=-np.inf
            suffix[i,copy[i]&~old_active[i],1]=-np.inf
    return z,suffix


def _draw_lane_path(z,suffix,seed,top_p,greedy):
    n=len(z)
    result=np.zeros((n,4),np.int64)
    rng=np.random.default_rng(seed)
    active=np.zeros(4,bool)
    lanes=np.arange(4)
    for i in range(n):
        idle,held=suffix[i+1].T
        options=z[i]+np.stack((np.where(active,held,idle),idle,held,idle),axis=-1)
        options[active,TAP:HEAD+1]=-np.inf
        options[~active,TAIL]=-np.inf
        if not np.isfinite(options.max(-1)).all():
            raise ValueError('No playable path through the predicted copy spans')
        if greedy:
            chosen=options.argmax(-1)
        else:
            mass=np.exp(options-options.max(-1,keepdims=True))
            order=np.argsort(-mass,axis=-1)
            probs=np.take_along_axis(mass,order,axis=-1)
            probs/=probs.sum(-1,keepdims=True)
            probs[np.cumsum(probs,axis=-1)-probs>=top_p]=0
            draws=rng.random(4)*probs.sum(-1)
            rank=(np.cumsum(probs,axis=-1)<=draws[:,None]).sum(-1).clip(0,3)
            chosen=order[lanes,rank]
        active=(active | (chosen==HEAD)) & (chosen!=TAIL)
        result[i]=chosen
    return result


def decode_score(scores, legal, seed, temperature, top_p, *, greedy=False, copy=None, original=None):
    """Sample from a legal four-lane score distribution, including complete holds."""
    if not math.isfinite(temperature) or temperature<=0 or not 0<top_p<=1:
        raise ValueError('选区编辑采样参数无效。')
    z,suffix=_lane_suffix(scores,legal,temperature,greedy,copy,original)
    return _draw_lane_path(z,suffix,seed,top_p,greedy)


def decode_revisions(outputs,original,legal,seeds,temperature=1.,top_p=.95):
    """Identical native trajectories, sharing the suffix across independent draws."""
    if not math.isfinite(temperature) or temperature<=0 or not 0<top_p<=1:
        raise ValueError('选区编辑采样参数无效。')
    scores,offset,exact,write=(v.detach().cpu().numpy() for v in outputs)
    # Decide on a source pointer once per position. Sampling it separately for
    # hundreds of empty cells would turn even a confident copy into spurious notes.
    copy=np.broadcast_to((write<0)[:,None],original.shape).copy()
    for lane in range(4):
        starts=np.flatnonzero(original[:,lane]==HEAD)
        ends=np.flatnonzero(original[:,lane]==TAIL)
        if len(starts)!=len(ends) or (ends<=starts).any():
            raise ValueError('Unpaired hold in the original selection')
        for start,end in zip(starts,ends):
            if copy[start,lane]:
                copy[start:end+1,lane]=True
    z,suffix=_lane_suffix(scores,legal,temperature,False,copy,original)
    offsets=np.where(copy|(exact>=0),0.,offset)
    return [(_draw_lane_path(z,suffix,seed,top_p,False),offsets) for seed in seeds]


def decode_revision(outputs,original,legal,seed,temperature=1.,top_p=.95):
    return decode_revisions(outputs,original,legal,(seed,),temperature,top_p)[0]


def load_editor(path=WEIGHTS):
    path=Path(path)
    meta=json.loads(path.with_name('model.json').read_text(encoding='utf8'))
    if 'weights_file' in meta:
        if meta['weights_file']!='weights-'+meta['weights_sha256']+'.pt' or Path(meta['weights_file']).name!=meta['weights_file']:
            raise ValueError('编辑器权重清单无效。')
        path=path.with_name(meta['weights_file'])
    if (meta['format']!=FORMAT or meta['encoder_sha256']!=BASE_SHA or meta['text_revision']!=TEXT_REV
            or sha(path)!=meta['weights_sha256']):
        raise ValueError('文字编辑权重或对应编码器版本不符。')
    head=InstructionScoreHead()
    if meta.get('position_reader')==1:
        head.position_reader=TextPositionReader()
    head.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
    return head.eval().requires_grad_(False),meta


@torch.no_grad()
def edit_selection(args,model,plan,audio_path,output,*,instruction,seed=42,temperature=1.,top_p=.95,
                   cancel=None,progress=None):
    instruction=checked_instruction(instruction)
    if getattr(model,'p6_adapter_sha256',None)!=BASE_SHA:
        raise ValueError('文字编辑需要配套的 P6 B/18098 音谱编码器。')
    output=Path(output)
    if output.resolve()==Path(plan.source_path).resolve():
        raise ValueError('请将编辑结果保存到新文件。')
    check_cancel(cancel)
    head,meta=load_editor()
    text_encoder=FrozenTextEncoder(TEXT_PATH,max_tokens=512,cache_size=1)
    words,word_mask=text_encoder.encode(instruction,'cpu')
    source=SourceRows.from_osu(plan.source_path)
    wave=load_style_audio(audio_path,args.train.data.sample_rate)
    predicted=[]
    for i,region in enumerate(plan.regions):
        check_cancel(cancel)
        view=ScoreView.build(source,region)
        paired=read_paired_frames(model,args.train.data,source,wave,view.times.tolist(),cancel)
        guide,old=(torch.from_numpy(v)[None] for v in (view.guide,view.source))
        outputs=head(guide,paired[None],old,torch.ones_like(old[:,:,0],dtype=torch.bool),words,word_mask)
        original,_=view.labels(source)
        tags,offsets=decode_revision([v[0] for v in outputs],original,view.legal,int(seed)+i,temperature,top_p)
        predicted.extend(view.objects(tags,offsets))
        if progress:
            progress(dict(phase='generating',completed_chunks=i+1,total_chunks=len(plan.regions)))
    content,report=render_score(plan,predicted)
    report.update(method=METHOD,instruction=instruction,editor_sha256=meta['weights_sha256'],
                  encoder_sha256=BASE_SHA,text_revision=TEXT_REV)
    output.parent.mkdir(parents=True,exist_ok=True)
    tmp=output.with_name(output.name+'.'+uuid4().hex+'.tmp')
    try:
        tmp.write_bytes(content)
        check_cancel(cancel)
        os.replace(tmp,output)
    finally:
        tmp.unlink(missing_ok=True)
    return report

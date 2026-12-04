"""Read the current selection and predict object-level edits without regenerating it."""
from contextlib import nullcontext
import hashlib
import math
import os
from pathlib import Path
from uuid import uuid4

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from conditioning_prep.chord_edit import CONTEXT, GUIDE_DIM, SourceRows, Timing
from conditioning_prep.difficulty_edit import sha
from style_audio import load_style_audio
from ..inference.fim_generate import FIMGenerationCancelled


ROOT = Path(__file__).resolve().parents[3]
EDIT_METHOD = 'lighten_triples'
DEFAULT_HEAD = ROOT / 'models/chord_editor/20261118_v1/best.pt'
DEFAULT_BASE = ROOT / 'logs/difficulty_loss_trial_20261117_151924/checkpoints/checkpoint_18098'
BASE_SHA = 'b083aa8e0997b231d78d897eadafc868e646c9d5c66f2615ebdd09111782980e'
SCHEMA = 'p6_source_chord_edit_v1'


class ChordEditHead(nn.Module):
    """One shared lane reader, conditioned on the old arrangement and its music."""
    def __init__(self):
        super().__init__()
        self.register_buffer('lane_order', torch.tensor([[0,1,3,2],[1,0,2,3],[2,3,1,0],[3,2,0,1]]))
        self.input = nn.Linear(GUIDE_DIM+1, 48)
        self.temporal = nn.ModuleList(nn.Conv1d(48,48,3,padding=d,dilation=d) for d in (1,2,4))
        self.norms = nn.ModuleList(nn.LayerNorm(48) for _ in self.temporal)
        self.music_chart = nn.Sequential(nn.LayerNorm(192), nn.Linear(192,32), nn.GELU())
        self.command = nn.Embedding(2,12)
        self.read = nn.Sequential(nn.Linear(48*2+32+12+4,64), nn.GELU(), nn.Dropout(.1))
        self.drop_lane = nn.Linear(64,1)
        self.keep_row = nn.Linear(64,1)

    def forward(self, guide, paired, legal, command):
        batch, length, _ = guide.shape
        lane_features = guide[:,:,:20].reshape(batch,length,5,4)[:,:,:,self.lane_order]
        lane_features = lane_features.permute(0,3,1,2,4).reshape(batch,4,length,20)
        clock = guide[:,:,20:][:,None].expand(-1,4,-1,-1)
        outer = guide.new_tensor([1,0,0,1]).view(1,4,1,1).expand(batch,-1,length,-1)
        x = self.input(torch.cat((lane_features,clock,outer),-1)).reshape(batch*4,length,48)
        valid = guide[:,:,-1][:,None,:,None].expand(-1,4,-1,-1).reshape(batch*4,length,1)
        x = F.gelu(x) * valid
        for conv, norm in zip(self.temporal,self.norms):
            y = conv(x.transpose(1,2)).transpose(1,2)
            x = (x + F.gelu(norm(y))) * valid
        temporal = torch.cat((x[:,CONTEXT],x.sum(1)/valid.sum(1).clamp_min(1)),dim=-1).reshape(batch,4,-1)
        shared = torch.cat((self.music_chart(paired),self.command(command)),dim=-1)
        lanes = torch.eye(4,device=x.device,dtype=x.dtype)[None].expand(batch,-1,-1)
        states = self.read(torch.cat((temporal,shared[:,None].expand(-1,4,-1),lanes),dim=-1))
        logits = torch.cat((self.keep_row(states.mean(1)),self.drop_lane(states).squeeze(-1)),dim=1)
        return logits.masked_fill(~legal,-torch.inf)


def check_cancel(event):
    if event is not None and event.is_set():
        raise FIMGenerationCancelled('选区编辑已停止。')


@torch.no_grad()
def read_paired_frames(model, data, source, wave, centers, cancel=None):
    """Read the unmasked source score and its music at arbitrary timestamps."""
    if not centers:
        raise ValueError('No source rows requested')
    encoder = model.get_encoder(include_style=False)
    pairing = model.p6_references.encoder
    device = model.device
    hop = data.hop_length
    rate = data.sample_rate
    span = pairing.config.unit_frames * hop
    frame_ms = 1000 * hop / rate
    positions = {}
    for i,t in enumerate(centers):
        positions.setdefault(int(t*rate/1000)//span,[]).append((i,t))
    ordered = [None] * len(centers)
    for unit,rows in positions.items():
        check_cancel(cancel)
        begin = unit*span
        # Real audio extent is respected. Out-of-audio note rows still have a chart
        # clock and receive silence, as they do during audio-window padding.
        samples = np.zeros(span, np.float32)
        excerpt = wave[begin:begin+span]
        samples[:len(excerpt)] = excerpt
        batch = torch.from_numpy(samples).to(device)[None]
        start_ms = 1000*begin/rate
        values = source.chart_frames(start_ms,frame_ms,pairing.config.unit_frames)
        chart = torch.from_numpy(values).to(device)[None]
        autocast = torch.autocast('cuda',dtype=torch.bfloat16) if device.type=='cuda' else nullcontext()
        with autocast:
            audio = encoder(batch,return_dict=True).last_hidden_state[:,:int(np.ceil(pairing.config.unit_frames/2))]
            aligned = pairing.aligned_frames(audio,chart,1000*span/rate)
        ticks = [min(aligned.shape[1]-1,int((t-start_ms)/(2*frame_ms))) for _,t in rows]
        state = aligned[0,ticks].float().cpu()
        for (i,_),row in zip(rows,state):
            ordered[i]=row
    return torch.stack(ordered)


def read_current_rows(model, data, source, wave, centers, cancel=None):
    paired = read_paired_frames(model, data, source, wave, centers, cancel)
    guides = torch.from_numpy(np.stack([source.guide_window(t) for t in centers]))
    legal = torch.tensor([source.legal_actions(t) for t in centers],dtype=torch.bool)
    return guides,paired,legal


def apply_actions(plan, source, actions):
    """Apply only a predicted tap deletion at its exact old time/lane. Preserve raw lines."""
    eligible = {t for run in source.runs(regions=plan.regions) for t in run}
    if set(actions) != eligible:
        raise ValueError('Edit decisions do not cover the selected runs exactly')
    removed = []
    for t, action in sorted(actions.items()):
        if action==0:
            continue
        note = source.heads[t].get(action-1)
        if note is None or note.hold or len(source.heads[t])!=3:
            raise ValueError('Model selected a protected or missing object')
        removed.append(note)
    skip = {n.index for n in removed}
    if len(skip)!=len(removed):
        raise ValueError('Duplicate edit of one source object')
    raw = Path(plan.source_path).read_bytes()
    if hashlib.sha256(raw).hexdigest()!=plan.source_hash:
        raise ValueError('编辑前谱面版本已改变。')
    lines = raw.splitlines(keepends=True)
    if len(lines)!=len(plan.lines):
        raise ValueError('Source byte lines differ from object identities')
    content = b''.join(line for i,line in enumerate(lines) if i not in skip)
    report = dict(method=EDIT_METHOD, regions=[list(r) for r in plan.regions], eligible_rows=len(eligible),
                  kept_triples=len(eligible)-len(removed), removed=len(removed),added=0,
                  retained=len(plan.notes)-len(removed),locked_holds=sum(n.hold for n in plan.notes),
                  removed_objects=[dict(t=n.start,c=n.lane) for n in removed],source_hash=plan.source_hash)
    return content,report


def load_head(path=DEFAULT_HEAD):
    import json
    path = Path(path)
    record = json.loads(path.with_name('model.json').read_text(encoding='utf8'))
    if record['schema']!=SCHEMA or record['sha256']!=sha(path) or record['base_sha256']!=BASE_SHA:
        raise ValueError('选区编辑模型与保存记录不一致。')
    saved = torch.load(path,weights_only=True,map_location='cpu')
    head = ChordEditHead()
    head.load_state_dict(saved)
    return head.eval().requires_grad_(False),record


@torch.no_grad()
def edit_selection(args, model, plan, audio_path, output, *, head_path=DEFAULT_HEAD, seed=42,
                   temperature=1., top_p=.95, cancel=None, progress=None):
    """Production and evaluation share the same before-version and constrained actions."""
    if Path(output).resolve()==Path(plan.source_path).resolve():
        raise ValueError('编辑结果需要保存为新版本。')
    if getattr(model,'p6_adapter_sha256',None)!=BASE_SHA:
        raise ValueError('这个编辑头需要与其配套的 P6 B/18098 编码器。')
    if not math.isfinite(temperature) or temperature<=0 or not 0<top_p<=1:
        raise ValueError('编辑采样参数无效。')
    source = SourceRows(plan.notes,Timing.from_osu(plan.source_path))
    centers = [t for run in source.runs(regions=plan.regions) for t in run]
    head,metadata = load_head(head_path)
    results = {}
    rng = torch.Generator().manual_seed(int(seed))
    if centers:
        check_cancel(cancel)
        wave = load_style_audio(audio_path,args.train.data.sample_rate,normalize=True,cache_write=False)
        guide,paired,legal = read_current_rows(model,args.train.data,source,wave,centers,cancel)
        for offset in range(0,len(centers),128):
            check_cancel(cancel)
            sl = slice(offset,offset+128)
            command = torch.ones(len(centers[sl]),dtype=torch.long)
            probs = (head(guide[sl],paired[sl],legal[sl],command)/temperature).softmax(-1)
            sorted_probs, actions = probs.sort(dim=-1,descending=True)
            sorted_probs.masked_fill_(sorted_probs.cumsum(-1)-sorted_probs>=top_p,0)
            draws = torch.multinomial(sorted_probs,1,generator=rng)
            selected = actions.gather(1,draws).squeeze(1).tolist()
            results.update(zip(centers[sl],selected))
            if progress:
                progress(dict(phase='generating',completed_chunks=offset+len(selected),total_chunks=len(centers)))
    check_cancel(cancel)
    content,report = apply_actions(plan,source,results)
    report.update(editor_sha256=metadata['sha256'],encoder_sha256=metadata['base_sha256'])
    output = Path(output)
    output.parent.mkdir(parents=True,exist_ok=True)
    temporary = output.with_name(output.name+'.'+uuid4().hex+'.tmp')
    try:
        temporary.write_bytes(content)
        check_cancel(cancel)
        os.replace(temporary,output)
    finally:
        temporary.unlink(missing_ok=True)
    return report

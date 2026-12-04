"""Internal hierarchical audio/chart style memory and an independent reader."""
from __future__ import annotations

from dataclasses import dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from ..dataset.style_context import STYLE_FEATURES


@dataclass(frozen=True)
class StyleContextConfig:
    dim: int = 192
    heads: int = 4
    layers: int = 2
    unit_frames: int = 500
    tokens_per_unit: int = 8
    global_tokens: int = 8
    max_units: int = 2048

    def validate(self):
        values = tuple(vars(self).values())
        if (any(not isinstance(v, int) or isinstance(v, bool) or v <= 0 for v in values)
                or self.dim % self.heads or self.dim % 2 or self.dim > 768
                or self.layers > 4 or self.unit_frames > 2000
                or self.tokens_per_unit > 32 or self.global_tokens > 32
                or self.max_units > 2048):
            raise ValueError('Invalid style context dimensions/capacity')


def unpack_style_context(packed):
    result = {}
    for key, ndim in (('style_context_audio', 1), ('style_context_features', 2),
                      ('style_context_sample_offsets', 1), ('style_context_frame_offsets', 1),
                      ('style_context_bounds_ms', 2)):
        value = packed[key]
        if value.ndim == ndim + 1 and value.shape[0] == 1:
            value = value[0]
        if value.ndim != ndim:
            raise ValueError('Style reference packing supports micro batch 1')
        result[key] = value
    return result


class StylePool(nn.Module):
    def __init__(self, dim, heads, tokens):
        super().__init__()
        self.queries = nn.Parameter(torch.randn(tokens, dim) / math.sqrt(dim))
        self.norm = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)

    def forward(self, states):
        queries = self.queries[None].expand(states.shape[0], -1, -1)
        normalized = self.norm(states)
        return queries + self.attn(queries, normalized, normalized, need_weights=False)[0]


class StyleContextEncoder(nn.Module):
    def __init__(self, hidden_size, config: StyleContextConfig):
        super().__init__()
        config.validate()
        self.config = config
        self.audio_projection = nn.Linear(hidden_size, config.dim)
        self.chart_projection = nn.Linear(STYLE_FEATURES, config.dim)
        self.duration_projection = nn.Linear(1, config.dim)
        self.fusion = nn.TransformerEncoder(nn.TransformerEncoderLayer(
            config.dim, config.heads, config.dim * 4, dropout=0., batch_first=True,
            activation='gelu', norm_first=True), config.layers, enable_nested_tensor=False)
        self.local_pool = StylePool(config.dim, config.heads, config.tokens_per_unit)
        self.global_pool = StylePool(config.dim, config.heads, config.global_tokens)
        self.roles = nn.Parameter(torch.randn(2, config.dim) * .02)

    def aligned_frames(self, audio, chart, duration):
        """Paired states on the encoder clock, before compressing a reference unit."""
        chart = F.adaptive_avg_pool1d(chart.transpose(1, 2), audio.shape[1]).transpose(1, 2)
        x = self.audio_projection(audio) + self.chart_projection(chart)
        # Local musical clock only. Absolute song positions cannot be a style shortcut.
        seconds = torch.linspace(0, duration / 1000., x.shape[1], device=x.device)
        frequency = torch.exp(torch.arange(0, self.config.dim, 2, device=x.device)
                              * (-math.log(10000.) / self.config.dim))
        phase = seconds[:, None] * frequency
        position = torch.stack((phase.sin(), phase.cos()), -1).flatten(-2)
        length = x.new_tensor([math.log1p(duration / 1000.)])
        x = x + position.to(x.dtype)[None] + self.duration_projection(length)[None]
        return self.fusion(x)

    def _pair(self, audio, chart, duration):
        return self.local_pool(self.aligned_frames(audio, chart, duration))

    def encode_with_anchor_audio(self,packed,anchor_queries,*,audio_encoder,hop_length,sample_rate,cancellation_event=None):
        from .anchor_context import AnchorAudioCollector
        multiple=isinstance(anchor_queries,(list,tuple))
        clock=2*hop_length*1000./sample_rate
        collectors=[AnchorAudioCollector(p,clock) for p in anchor_queries] if multiple else [AnchorAudioCollector(anchor_queries,clock)]
        def observe(audio,start,end):
            for collector in collectors:collector.add(audio,start,end)
        memory=self.forward(packed,audio_encoder=audio_encoder,hop_length=hop_length,sample_rate=sample_rate,
                            cancellation_event=cancellation_event,audio_observer=observe)
        pairs=[collector.finish(self.audio_projection.in_features,self.audio_projection.weight.device) for collector in collectors]
        return (memory,[p[0] for p in pairs],[p[1] for p in pairs]) if multiple else (memory,*pairs[0])

    def forward(self, packed, *, audio_encoder, hop_length, sample_rate, cancellation_event=None,audio_observer=None,
                audio_batches=None):
        p = unpack_style_context(packed)
        so = p['style_context_sample_offsets'].tolist()
        fo = p['style_context_frame_offsets'].tolist()
        bounds = p['style_context_bounds_ms'].tolist()
        units = len(bounds)
        if (len(so) != units + 1 or len(fo) != units + 1 or so[0] != 0 or fo[0] != 0
                or so[-1] != p['style_context_audio'].numel()
                or fo[-1] != p['style_context_features'].shape[0]
                or p['style_context_features'].shape[1] != STYLE_FEATURES
                or any(b <= a for a, b in zip(so, so[1:]))
                or any(b <= a for a, b in zip(fo, fo[1:]))
                or any(not math.isfinite(a + b) or not 0 <= a < b for a, b in bounds)
                or any(b > c + 1e-6 for (_, b), (c, _) in zip(bounds, bounds[1:]))):
            raise ValueError('Invalid style reference coverage/offsets')
        if units > self.config.max_units:
            raise ValueError(f'Style reference exceeds {self.config.max_units} units; no reference was dropped')
        if (not torch.isfinite(p['style_context_audio']).all()
                or not torch.isfinite(p['style_context_features']).all()):
            raise ValueError('Non-finite style reference')
        device = self.audio_projection.weight.device
        if not units:
            return self.audio_projection.weight.new_empty((1, 0, self.config.dim))
        if audio_encoder.base.training or any(param.requires_grad for param in audio_encoder.parameters()):
            raise ValueError('Style adaptation requires a frozen/eval P5 audio encoder')
        states = []
        index = 0
        while index < units:
            start, end = bounds[index]
            if cancellation_event is not None and cancellation_event.is_set():
                from ..inference.fim_generate import FIMGenerationCancelled
                raise FIMGenerationCancelled('Style reference encoding cancelled')
            count = fo[index + 1] - fo[index]
            samples = so[index + 1] - so[index]
            if (count != math.ceil(samples / hop_length) or count > self.config.unit_frames
                    or abs(end - start - samples * 1000. / sample_rate) > 1e-5):
                raise ValueError('Style reference audio/chart frame alignment differs')
            # Only combine equal-sized full units; a partial boundary unit is
            # never padded to another clip's length or mixed with its audio.
            stop = index+1
            if samples == self.config.unit_frames*hop_length:
                while stop < min(index+getattr(audio_encoder,"unit_batch",1),units):
                    a,b = bounds[stop]
                    if (so[stop+1]-so[stop]!=samples or fo[stop+1]-fo[stop]!=count
                            or abs((b-a)-(end-start))>1e-8):
                        break
                    stop += 1
            audio = None if audio_batches is None else audio_batches.get((index,stop))
            if audio is None:
                wave = p['style_context_audio'][so[index]:so[stop]].reshape(stop-index,samples).to(device=device, dtype=torch.float32)
                minimum = max(hop_length * 4, getattr(audio_encoder.spectrogram, 'n_fft', hop_length * 8))
                wave = F.pad(wave, (0, max(0, minimum - samples)))
                with torch.no_grad():
                    audio = audio_encoder(wave, return_dict=True).last_hidden_state
                    audio = audio[:, :max(1, math.ceil(count / 2))].detach()
                if audio_batches is not None:
                    audio_batches[index,stop] = audio
            if audio_observer is not None:
                for audio_unit,(a,b) in zip(audio.split(1),bounds[index:stop]):
                    audio_observer(audio_unit,a,b)
            chart = p['style_context_features'][fo[index]:fo[stop]].reshape(stop-index,count,-1).to(
                device=device, dtype=self.chart_projection.weight.dtype)
            # Bind duration per call: checkpoint replays after this loop advances.
            def pair(a, c, duration=end - start):
                return self._pair(a, c, duration)
            local = (checkpoint(pair, audio, chart, use_reentrant=False)
                     if self.training and torch.is_grad_enabled() else pair(audio, chart))
            states.append(local.reshape(1,-1,local.shape[-1]))
            index=stop
        local = torch.cat(states, dim=1)
        # Both levels remain available; the summary does not replace local evidence.
        return torch.cat((local + self.roles[0], self.global_pool(local) + self.roles[1]), dim=1)


class StyleContextReader(nn.Module):
    """Queries depend on current audio, never on an unconditional logit offset."""
    def __init__(self, hidden_size, config: StyleContextConfig):
        super().__init__()
        self.config = config
        self.norm = nn.LayerNorm(hidden_size)
        self.memory_norm = nn.LayerNorm(config.dim)
        self.query = nn.Linear(hidden_size, config.dim)
        self.attn = nn.MultiheadAttention(config.dim, config.heads, batch_first=True)
        self.output = nn.Linear(config.dim, hidden_size, bias=False)
        self.gate = nn.Parameter(torch.zeros(()))

    def forward(self, audio_states, memory):
        if isinstance(memory, dict):
            sources = memory.get('style_sources')
            if not isinstance(sources, (list,tuple)) or not 1<=len(sources)<=5:
                raise ValueError('Invalid experimental style sources')
            total = sum(weight for _,weight in sources)
            if not math.isfinite(total) or abs(total-1)>1e-6 or any(not math.isfinite(w) or w<0 for _,w in sources):
                raise ValueError('Style source weights must sum to one')
            delta = torch.zeros_like(audio_states,dtype=torch.float32)
            for states, weight in sources:
                if weight:
                    self._validate(audio_states, states)
                    if states.shape[1]:
                        delta = delta + weight*self._read(audio_states,states).float()
            return audio_states + self.gate.tanh().to(audio_states.dtype)*delta.to(audio_states.dtype)
        self._validate(audio_states,memory)
        if not memory.shape[1]:
            return audio_states + self.gate * 0 if torch.is_grad_enabled() else audio_states
        if not torch.is_grad_enabled() and self.gate.detach().item() == 0:
            return audio_states
        delta = self._read(audio_states,memory)
        return audio_states + self.gate.tanh().to(delta.dtype) * delta

    def _validate(self, audio_states, memory):
        if memory is None:
            raise ValueError('Style checkpoint requires its original-chart reference memory')
        if (memory.ndim != 3 or memory.shape[0] != audio_states.shape[0]
                or memory.shape[-1] != self.config.dim or not torch.isfinite(memory).all()):
            raise ValueError('Invalid style memory')

    def _read(self, audio_states, memory):
        query = self.query(self.norm(audio_states))
        states = self.memory_norm(memory)
        read = self.attn(query, states, states, need_weights=False)[0]
        return self.output(read).to(audio_states.dtype)

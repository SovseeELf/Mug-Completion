"""Paired original audio and chart memory for frozen native v32."""

from dataclasses import dataclass
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F

from ..dataset.style_context import build_style_context
from ..event import EventType
from ..model.style_context import StyleContextConfig, StyleContextEncoder


class PairedReferenceAudio:
    """Ephemeral cache for two adjacent difficulties within one optimizer update."""
    def __init__(self):
        self.inputs = None
        self.signature = None
        self.batches = {}

    def for_inputs(self, packed, encoder, sample_rate, hop_length):
        inputs = tuple(packed[k] for k in ("style_context_audio", "style_context_bounds_ms",
                                            "style_context_sample_offsets", "style_context_frame_offsets"))
        signature = (encoder, sample_rate, hop_length, torch.is_autocast_enabled("cuda"),
                     torch.get_autocast_dtype("cuda"))
        if self.inputs is None:
            self.inputs, self.signature = inputs, signature
        elif signature != self.signature or not all(torch.equal(a,b) for a,b in zip(self.inputs,inputs)):
            return None
        return self.batches


@dataclass(frozen=True)
class ReferenceMemory:
    local: torch.Tensor
    global_states: torch.Tensor
    audio_keys: torch.Tensor
    bounds_ms: torch.Tensor
    chart_keys: torch.Tensor
    ordered_chart: torch.Tensor | None = None

    def for_audio(self, query, *, limit=128):
        if not self.local.shape[0]:
            return self.global_states
        units, slots = self.local.shape[:2]
        if query.ndim != 1 or query.shape[0] != self.audio_keys.shape[1]:
            raise ValueError("P6 target audio and reference key dimensions differ")
        count = min(units, max(1, limit // slots))
        scores = self.audio_keys @ F.normalize(query.float(), dim=0)
        selected = scores.topk(count).indices
        return torch.cat((self.local[selected].flatten(0, 1)[None], self.global_states), dim=1)


class PairedReferences(nn.Module):
    def __init__(self, hidden_size, revision=2):
        super().__init__()
        self.encoder = StyleContextEncoder(hidden_size, StyleContextConfig(global_tokens=32))
        self.alignment = nn.Linear(hidden_size, self.encoder.config.dim, bias=False)
        self.chart_alignment = nn.Linear(16, self.encoder.config.dim, bias=False)
        self.revision = revision
        if revision >= 3:
            dim = self.encoder.config.dim
            self.target_projection = nn.Linear(hidden_size, dim)
            self.target_queries = nn.Parameter(torch.randn(32, dim) / dim**.5)
            self.target_attention = nn.MultiheadAttention(dim, 4, batch_first=True)
            self.target_gate = nn.Parameter(torch.tensor(.01))
            self.sequence_queries = nn.Parameter(torch.randn(128, dim) / dim**.5)
            self.sequence_attention = nn.MultiheadAttention(dim, 4, batch_first=True)
            self.sequence_output = nn.Linear(dim, 16)
            self.alignment.requires_grad_(False)
            self.chart_alignment.requires_grad_(False)

    def condition_for_audio(self, memory, audio_states):
        selected = memory.for_audio(audio_states[0].float().mean(0))
        if self.revision < 3 or not memory.local.numel():
            return selected
        pooled = F.adaptive_avg_pool1d(audio_states.transpose(1, 2), 32).transpose(1, 2)
        queries = self.target_projection(pooled) + self.target_queries[None]
        values = memory.local.flatten(0, 1)[None]
        summary = self.target_attention(queries, values, values, need_weights=False)[0]
        return torch.cat((selected, self.target_gate.tanh() * summary), dim=1)

    def ordered_reference_loss(self, memory):
        if not memory.local.shape[0]:
            return self.sequence_output.weight.sum() * 0
        queries = self.sequence_queries[None].expand(memory.local.shape[0], -1, -1)
        states = self.sequence_attention(queries, memory.local, memory.local, need_weights=False)[0]
        logits = self.sequence_output(states).float()
        target = memory.ordered_chart.float().clamp(0, 1)
        loss = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
        positive = target > 0
        # Normalize positive and background contributions separately for sparse pulses.
        return .5 * ((loss * positive).sum() / positive.sum().clamp_min(1)
                     + (loss * ~positive).sum() / (~positive).sum().clamp_min(1))

    def alignment_loss(self, memory):
        if len(memory.local) < 2:
            return self.alignment.weight.sum() * 0
        audio = F.normalize(self.alignment(memory.audio_keys).float(), dim=-1)
        pairs = F.normalize(self.chart_alignment(memory.chart_keys).float(), dim=-1)
        scores = audio @ pairs.T / .1
        return F.cross_entropy(scores, torch.arange(len(scores), device=scores.device))

    def encode_references(self, request, audio, audio_encoder, *, sample_rate, hop_length,
                          cancellation_event=None, mismatch=False, pair_audio=None):
        originals = tuple(SimpleNamespace(
            start=n.start_ms, end=n.end_ms, column=n.lane,
            kind=EventType.HOLD_NOTE if n.kind == "hold" else EventType.CIRCLE,
        ) for n in request.original)
        packed = build_style_context(audio, originals, request.holes, sample_rate=sample_rate,
                                     hop_length=hop_length, unit_frames=self.encoder.config.unit_frames)
        bounds = packed["style_context_bounds_ms"]
        features = packed["style_context_features"]
        offsets = packed["style_context_frame_offsets"].tolist()
        units = [features[a:b] for a, b in zip(offsets, offsets[1:])]
        if mismatch and len(units) > 1:
            shift = len(units) // 2
            shuffled = units[shift:] + units[:shift]
            units = [F.interpolate(values.T[None], size=len(old), mode="nearest")[0].T
                     for values, old in zip(shuffled, units)]
            packed["style_context_features"] = torch.cat(units)
        keys = []

        def collect(states, _start, _end):
            keys.append(F.normalize(states[0].float().mean(dim=0), dim=0))

        reuse = {} if pair_audio is None else dict(audio_batches=pair_audio.for_inputs(packed,audio_encoder,sample_rate,hop_length))
        states = self.encoder(packed, audio_encoder=audio_encoder, sample_rate=sample_rate,
                              hop_length=hop_length, cancellation_event=cancellation_event,
                              audio_observer=collect, **reuse)
        slots = self.encoder.config.tokens_per_unit
        split = len(bounds) * slots
        local = states[0, :split].reshape(len(bounds), slots, self.encoder.config.dim)
        audio_keys = torch.stack(keys) if keys else states.new_empty((0, self.encoder.audio_projection.in_features))
        chart_keys = torch.stack([unit.mean(0) for unit in units]).to(states.device) if units else states.new_empty((0, 16))
        ordered = None
        if self.revision >= 3:
            ordered = (torch.stack([F.adaptive_max_pool1d(unit.T[None], 128)[0].T for unit in units])
                       .to(states.device) if units else states.new_empty((0, 128, 16)))
        return ReferenceMemory(local, states[:, split:], audio_keys, bounds, chart_keys, ordered)

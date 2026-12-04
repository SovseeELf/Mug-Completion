"""Audio-conditioned fusion of observed chart style and complete text features.

The existing style reader remains the exact no-text baseline. Concept logits
describe concepts mentioned in text, not all patterns present in the chart.
"""
from dataclasses import dataclass
import math

import torch
from torch import nn


@dataclass(frozen=True)
class ConditionFusionConfig:
    text_size: int = 512
    dim: int = 192
    heads: int = 4
    concept_count: int = 29
    max_text_tokens: int = 128

    def validate(self):
        if (any(type(v) is not int or v <= 0 for v in vars(self).values())
                or self.dim % self.heads or self.dim > 768
                or self.max_text_tokens > 512):
            raise ValueError('Invalid condition fusion dimensions')


class ConditionFusion(nn.Module):
    def __init__(self, hidden_size, config: ConditionFusionConfig):
        super().__init__()
        config.validate()
        self.config = config
        self.audio_norm = nn.LayerNorm(hidden_size)
        self.audio_query = nn.Linear(hidden_size, config.dim)
        self.style_projection = nn.Linear(hidden_size, config.dim, bias=False)
        self.text_projection = nn.Linear(config.text_size, config.dim)
        self.text_norm = nn.LayerNorm(config.dim)
        self.scope_position = nn.Linear(2, config.dim, bias=False)
        self.attention = nn.MultiheadAttention(config.dim, config.heads, batch_first=True)
        self.fusion = nn.Sequential(
            nn.Linear(config.dim * 3, config.dim * 2), nn.GELU(),
            nn.Linear(config.dim * 2, hidden_size, bias=False))
        self.concept_head = nn.Linear(config.dim, config.concept_count)
        self.gate = nn.Parameter(torch.zeros(()))

    def text_memory(self, states, mask):
        cfg = self.config
        if (states.ndim != 3 or states.shape[-1] != cfg.text_size
                or not 0 < states.shape[1] <= cfg.max_text_tokens
                or mask is None or mask.dtype != torch.bool
                or mask.shape != states.shape[:2] or mask.device != states.device
                or not mask.any(dim=1).all()
                or not torch.isfinite(states).all()):
            raise ValueError('Invalid text memory, token mask or capacity')
        # Remove padding before projection as well as masking attention/pooling.
        states = states.masked_fill(~mask[..., None], 0)
        return self.text_norm(self.text_projection(states))

    def concept_logits(self, states, mask):
        memory = self.text_memory(states, mask)
        pooled = (memory * mask[..., None]).sum(1) / mask.sum(1, keepdim=True)
        return self.concept_head(pooled)

    def forward(self, audio, styled, text_states=None, text_mask=None,
                scope_position=None, strength=1.):
        if (not isinstance(strength, (int, float)) or isinstance(strength, bool)
                or not math.isfinite(strength) or not 0 <= strength <= 1):
            raise ValueError('Text strength must be finite and in [0, 1]')
        if text_states is None:
            if text_mask is not None or scope_position is not None:
                raise ValueError('Text metadata requires text memory')
            return styled
        if (audio.ndim != 3 or styled.shape != audio.shape or text_states.ndim != 3
                or text_states.shape[0] != audio.shape[0]
                or text_states.device != audio.device
                or not torch.isfinite(audio).all() or not torch.isfinite(styled).all()):
            raise ValueError('Invalid fusion audio/style/text alignment')
        memory = self.text_memory(text_states, text_mask)
        if scope_position is not None and scope_position.shape == (audio.shape[0], 3):
            # Compact [start_fraction, fraction_per_encoder_frame, span_fraction]
            # is expanded at the actual encoder length, never a config estimate.
            clock = torch.arange(audio.shape[1], device=audio.device)
            scope_position = torch.stack((
                scope_position[:, 0, None] + scope_position[:, 1, None]*clock[None],
                scope_position[:, 2, None].expand(-1, audio.shape[1])), dim=-1)
        if scope_position is not None and (
                scope_position.shape != (*audio.shape[:2], 2)
                or scope_position.device != audio.device
                or not torch.isfinite(scope_position).all()):
            raise ValueError('Invalid text scope position')
        if strength == 0 or (not torch.is_grad_enabled() and self.gate.detach().item() == 0):
            return styled
        query = self.audio_query(self.audio_norm(audio))
        if scope_position is not None:
            query = query + self.scope_position(scope_position.to(query.dtype))
        text = self.attention(query, memory, memory,
                              key_padding_mask=~text_mask, need_weights=False)[0]
        style = self.style_projection(styled - audio)
        delta = self.fusion(torch.cat((query, style, text), dim=-1))
        return styled + strength * self.gate.tanh().to(styled.dtype) * delta.to(styled.dtype)

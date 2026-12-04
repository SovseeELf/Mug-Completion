"""Separate readers for chart style and note ownership at a native MAP boundary."""

from dataclasses import dataclass
from math import isfinite

import torch
from torch import nn

from ..model.text_control import TextControlAttention, TextControlCache, TextControlConfig

DIM = 192
LAYERS = (3, 7, 11)


class BoundaryEncoder(nn.Module):
    def __init__(self, revision=1):
        super().__init__()
        self.lane = nn.Embedding(4, DIM)
        self.kind = nn.Embedding(2, DIM)
        self.role = nn.Embedding(4, DIM)
        self.clock = nn.Linear(2, DIM)
        self.output = nn.Sequential(nn.LayerNorm(DIM), nn.Linear(DIM, DIM))
        self.range_encoder = nn.Sequential(nn.Linear(8, DIM), nn.GELU(), nn.Linear(DIM, DIM)) if revision >= 2 else None

    def forward(self, memory, bounds=None):
        sources = (memory.previous_original[-128:], memory.following_original[:128],
                   memory.generated_history[-128:], memory.active_original)
        rows = [(note, role) for role, notes in enumerate(sources) for note in notes]
        device = self.lane.weight.device
        range_tokens = self.lane.weight.new_empty((1, 0, DIM))
        if self.range_encoder is not None:
            if bounds is None or len(bounds) != 4:
                raise ValueError("P6 revision 2 requires explicit hole and responsibility bounds")
            offsets = self.lane.weight.new_tensor(bounds) - memory.origin_ms
            scaled = offsets / 16000.
            features = torch.cat((scaled.tanh(), scaled.sign() * scaled.abs().log1p()))
            range_tokens = self.range_encoder(features)[None, None]
        if not rows:
            return range_tokens
        lanes = torch.tensor([n.lane for n, _ in rows], device=device)
        kinds = torch.tensor([int(n.kind == "hold") for n, _ in rows], device=device)
        roles = torch.tensor([role for _, role in rows], device=device)
        offsets = self.lane.weight.new_tensor(
            [[(n.start_ms - memory.origin_ms) / 16000, (n.end_ms - memory.origin_ms) / 16000]
             for n, _ in rows],
        ).tanh()
        notes = self.output(self.lane(lanes) + self.kind(kinds) + self.role(roles) + self.clock(offsets))[None]
        return torch.cat((range_tokens, notes), dim=1)


@dataclass
class NativeCompletionCondition:
    style: torch.Tensor
    boundary: torch.Tensor
    strength: float = 1.
    cache: tuple[TextControlCache, TextControlCache] | None = None

    def __post_init__(self):
        if not isfinite(self.strength) or not 0 <= self.strength <= 1:
            raise ValueError("P6 condition strength must be between zero and one")
        self.masks = tuple(torch.ones(s.shape[:2], device=s.device, dtype=torch.bool)
                           for s in (self.style, self.boundary))


class CompletionRead(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        settings = TextControlConfig(text_size=DIM, dim=DIM, max_tokens=512)
        self.readers = nn.ModuleList(TextControlAttention(hidden_size, settings) for _ in range(2))
        for reader in self.readers:
            nn.init.zeros_(reader.output.weight)
            nn.init.ones_(reader.gate)

    def forward(self, hidden, condition):
        if condition is None or condition.strength == 0:
            return hidden
        output = hidden
        for i, (reader, states) in enumerate(zip(self.readers, (condition.style, condition.boundary))):
            if states.shape[1]:
                cache = condition.cache[i] if condition.cache is not None else None
                read = reader(hidden, states, condition.masks[i], cache)
                output = output + condition.strength * (read - hidden)
        return output


def enable_completion(model, revision=1, adaptation_config=None):
    from .reference import PairedReferences

    if (model.config.vocab_size != 4097 or model.config.vocab_size_in != 12505
            or getattr(model.config, "text_control_revision", 0)
            or hasattr(model, "p6_references") or len(model.get_decoder().layers) != 12):
        raise ValueError("P6 requires the pinned original mania v32 architecture")
    model.requires_grad_(False).eval()
    if revision not in (1, 2, 3):
        raise ValueError("Unsupported P6 conditioning revision")
    model.p6_references = PairedReferences(model.config.hidden_size, revision).to(model.device, model.dtype)
    model.p6_revision = revision
    model.p6_boundary = BoundaryEncoder(revision).to(model.device, model.dtype)
    for index in LAYERS:
        layer = model.get_decoder().layers[index]
        layer.p6_read = CompletionRead(model.config.hidden_size).to(model.device, model.dtype)
    if adaptation_config:
        if revision < 3:
            raise ValueError("Decoder adaptation requires P6 revision 3")
        from .adaptation import enable_decoder_adaptation
        enable_decoder_adaptation(model, adaptation_config)
    model.p6_adaptation_config = adaptation_config
    return model

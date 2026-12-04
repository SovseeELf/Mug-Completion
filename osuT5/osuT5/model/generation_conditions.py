"""Request-scoped extension point for future text and style memories.

Audio and observed/generated chart roles retain their existing paths. Extra
modalities require a separately trained, zero-gated reader; they must never be
silently concatenated into the existing audio attention normalization.
"""
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class ConditionMemory:
    source: str
    states: torch.Tensor
    attention_mask: torch.Tensor
    scope_ms: tuple[float, float] | None = None
    times_ms: torch.Tensor | None = None
    pair_ids: torch.Tensor | None = None
    source_ids: torch.Tensor | None = None
    counter_states: torch.Tensor | None = None
    pairing_audit: dict | None = None


@dataclass(frozen=True)
class GenerationConditions:
    memories: tuple[ConditionMemory, ...] = ()

    def validate_reader(self, *, paired_enabled=False) -> None:
        if any(m.source not in ('PAIRED_OBSERVED', 'PAIRED_HISTORY') or not paired_enabled
               for m in self.memories):
            raise NotImplementedError(
                'TEXT/REF_STYLE memories require the planned trained condition reader; '
                'the P10 inference pilot only supports the empty conditioning path'
            )

"""Native early fusion: SAME audio encoder, normal decoder cross-attention."""
from dataclasses import dataclass

import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


@dataclass(frozen=True)
class NativeContextConfig:
    unit_frames: int = 500
    tokens_per_unit: int = 16
    max_tokens: int = 8192
    unit_batch_size: int = 4

    def validate(self):
        if (not 1 <= self.unit_frames <= 2000 or not 1 <= self.tokens_per_unit <= 128
                or not self.tokens_per_unit <= self.max_tokens <= 16384
                or not 1 <= self.unit_batch_size <= 8):
            raise ValueError('Invalid native whole-song context capacity')


def encode_native_context(model, packed, config, cancellation_event=None):
    config.validate()
    p = dict(packed)
    for name, ndim in [('native_audio', 1), ('native_frame_features', 2),
                       ('native_sample_offsets', 1), ('native_frame_offsets', 1),
                       ('native_bounds_ms', 2)]:
        value = p[name]
        if value.ndim == ndim+1 and value.shape[0] == 1:
            value = value[0]
        if value.ndim != ndim:
            raise ValueError('Native context supports micro batch1 with explicit packed offsets')
        p[name] = value
    so, fo = p['native_sample_offsets'].tolist(), p['native_frame_offsets'].tolist()
    units = len(so)-1
    if (len(fo) != len(so) or len(p['native_bounds_ms']) != units
            or so[0] != 0 or fo[0] != 0 or so[-1] != p['native_audio'].numel()
            or fo[-1] != p['native_frame_features'].shape[0]
            or p['native_frame_features'].shape[1] != 27
            or any(b <= a for a, b in zip(so, so[1:]))
            or any(b <= a for a, b in zip(fo, fo[1:]))):
        raise ValueError('Invalid native context coverage/offsets')
    if units * config.tokens_per_unit > config.max_tokens:
        raise ValueError(f'Native context exceeds capacity={config.max_tokens}; no unit was dropped')
    if not units:
        return torch.empty((1, 0, model.config.hidden_size), device=model.device)
    encoder = model.get_encoder()
    if not torch.isfinite(p['native_audio']).all() or not torch.isfinite(p['native_frame_features']).all():
        raise ValueError('Non-finite native input')

    def encode(wave, features):
        return encoder(wave, native_frame_features=features,
            return_dict=True).last_hidden_state

    states = []
    i = 0
    while i < units:
        if cancellation_event is not None and cancellation_event.is_set():
            from ..inference.fim_generate import FIMGenerationCancelled
            raise FIMGenerationCancelled('Native song context encoding cancelled')
        stop = i+1
        # Equal-sized units batch independently in the ORIGINAL encoder. No
        # padding or attention between clips is introduced, including the tail.
        while (stop < units and stop-i < config.unit_batch_size
               and so[stop+1]-so[stop] == so[i+1]-so[i]
               and fo[stop+1]-fo[stop] == fo[i+1]-fo[i]):
            stop += 1
        wave = torch.stack([p['native_audio'][so[j]:so[j+1]] for j in range(i,stop)]).to(
            device=model.device, dtype=torch.float32)
        features = torch.stack([p['native_frame_features'][fo[j]:fo[j+1]] for j in range(i,stop)]).to(
            device=model.device, dtype=torch.float32)
        # Non-reentrant checkpointing preserves backbone and input-projection
        # gradients without retaining every unit's encoder activations.
        hidden = (checkpoint(encode, wave, features, use_reentrant=False)
                  if torch.is_grad_enabled() and encoder.base.training else encode(wave, features))
        count = min(config.tokens_per_unit, hidden.shape[1])
        pooled = F.adaptive_avg_pool1d(hidden.transpose(1,2), count).transpose(1,2)
        states.append(pooled.reshape(1,-1,pooled.shape[-1]))
        i = stop
    return torch.cat(states, dim=1)


class NativeRequestContext:
    """Inference cache only; no separately trained encoder or readout model."""
    def __init__(self, model, states, config, coverage, static_features=None):
        self.model, self.states, self.config, self.coverage = model, states, config, coverage
        self.static_features = static_features

    def window_features(self, origin_ms, frames, sample_rate, hop_length):
        from ..dataset.native_context import native_window_features
        if self.static_features is None:
            raise ValueError('Native request is missing its shared absolute frame clock')
        return native_window_features(self.static_features, origin_ms, frames,
            sample_rate=sample_rate, hop_length=hop_length)

    def validate_reader(self):
        if not hasattr(self.model, 'native_chart_input'):
            raise ValueError('Native context requires the native main-model checkpoint')

    def with_history(self, packed, cancellation_event=None):
        if cancellation_event is not None and cancellation_event.is_set():
            from ..inference.fim_generate import FIMGenerationCancelled
            raise FIMGenerationCancelled('Native context history encoding cancelled')
        history = self.model.encode_native_context(packed, cancellation_event)
        if self.states.shape[1] + history.shape[1] > self.config.max_tokens:
            raise ValueError('Native global+history exceeds capacity; no unit was dropped')
        return torch.cat((self.states, history), dim=1)

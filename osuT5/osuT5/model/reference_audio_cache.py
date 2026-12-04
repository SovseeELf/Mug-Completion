"""Bounded inference-only cache of untagged PRE/SUF audio representations."""
from dataclasses import dataclass, field

import numpy as np
import torch


@dataclass
class ReferenceAudioCache:
    # One entry per observed role. A new instance belongs to one hole/model call;
    # HISTORY is deliberately never cached. No cache is part of a checkpoint.
    entries: dict = field(default_factory=dict)
    hits: int = 0
    misses: int = 0

    @staticmethod
    def waveform_keys(audio, lengths, hop_length):
        keys = []
        for slot in range(len(lengths)):
            frames = int(lengths[slot])
            if slot >= 2 or frames <= 0:
                keys.append(None)
                continue
            # Exact float32 contents, not a pointer or a rounded timestamp. This
            # also invalidates a changed excerpt with unchanged length/position.
            wave = np.asarray(audio[slot, :frames * hop_length], dtype=np.float32)
            keys.append((frames, wave.tobytes()))
        return tuple(keys)

    def key(self, encoder, waveform_key, device):
        enabled = torch.is_autocast_enabled(device.type)
        amp_dtype = torch.get_autocast_dtype(device.type) if enabled else None
        return (id(encoder.base), id(encoder.spectrogram), id(encoder.encoder_embedder),
                encoder.input_features, encoder.project_encoder_input,
                str(device), encoder.base.dtype, enabled, amp_dtype, waveform_key)

    def get(self, slot, key):
        entry = self.entries.get(slot)
        if entry is not None and entry[0] == key:
            self.hits += 1
            return entry[1]
        self.misses += 1
        return None

    def put(self, slot, key, states):
        if slot not in (0, 1):
            raise ValueError('Only observed PRE/SUF audio can be cached')
        self.entries[slot] = (key, states.detach())

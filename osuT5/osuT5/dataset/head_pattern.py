"""Visible-chart references for the P5 head-hole pattern reader."""

from collections import defaultdict
import math

import torch

from ..event import EventType as ET


def build_head_pattern_reference(known, holes, *, max_patterns=256):
    """Return aligned group times and tap/LN masks, padded within each phrase."""
    groups = defaultdict(dict)
    for obj in known:
        if obj.column not in range(4) or not math.isfinite(obj.start):
            raise ValueError("Invalid 4K reference object")
        if any(start <= obj.start < end for start, end in holes):
            continue
        island = sum(end <= obj.start for _, end in holes)
        taps, holds = groups[island].get(obj.start, (0, 0))
        bit = 1 << obj.column
        groups[island][obj.start] = (taps, holds | bit) if obj.kind == ET.HOLD_NOTE else (taps | bit, holds)
    phrases = []
    for island in sorted(groups):
        segment = sorted(groups[island].items())
        for start in range(0, len(segment) - 3, 4):
            phrases.append(segment[start:start + 8])
    if len(phrases) > max_patterns:
        indices = torch.linspace(0, len(phrases) - 1, max_patterns).round().long()
        phrases = [phrases[i] for i in indices.tolist()]
    times = torch.full((len(phrases), 8), -1., dtype=torch.float64)
    masks = torch.zeros((len(phrases), 8, 2), dtype=torch.long)
    for i, phrase in enumerate(phrases):
        times[i, :len(phrase)] = torch.tensor([time for time, _ in phrase], dtype=torch.float64)
        masks[i, :len(phrase)] = torch.tensor([mask for _, mask in phrase])
    return dict(head_pattern_times=times, head_pattern_masks=masks)

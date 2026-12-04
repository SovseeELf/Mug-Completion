"""Original-chart/audio pairs; hidden objects never enter the style branch."""
from __future__ import annotations

import math

import numpy as np
import torch

from .fim_utils import normalize_holes
from ..event import EventType as ET

STYLE_FEATURES = 16  # tap, hold head, release, occupancy, each with four columns


def build_style_context(audio, known_objects, holes, *, sample_rate, hop_length,
                        unit_frames=500):
    """Cover every observed interval, including observed rests, exactly once.

    Only original observed objects belong here. Truth/generated hole history
    remains in P5's HISTORY path. Units bound encoding work, not generation.
    """
    wave = np.asarray(audio, dtype=np.float32).reshape(-1)
    if (not len(wave) or not np.isfinite(wave).all() or sample_rate <= 0
            or hop_length <= 0 or not isinstance(unit_frames, int)
            or not 1 <= unit_frames <= 2000):
        raise ValueError('Style context needs finite audio and a valid frame clock')
    duration = len(wave) * 1000. / sample_rate
    masks = normalize_holes(holes, duration)
    # Filter entire objects before rasterization: a hidden release cannot leak.
    visible = [obj for obj in known_objects
               if not any(a < obj.start < b for a, b in masks)]
    for obj in visible:
        if (not 0 <= obj.column < 4 or not math.isfinite(obj.start + obj.end)
                or obj.start < 0 or obj.end < obj.start
                or obj.kind not in (ET.CIRCLE, ET.HOLD_NOTE)):
            raise ValueError('Invalid original object in style reference: '
                             f'start={obj.start}, end={obj.end}, column={obj.column}, kind={obj.kind}')
    # A valid chart can retain notes after the audio ends. Rasterize against
    # the actual audio spans below: later heads/releases have no audio pair,
    # while a hold entering the audio endpoint keeps its real occupancy.
    # Never shift/drop source objects or invent a release at the audio edge.
    spans, cursor = [], 0
    for a, b in masks:
        first = max(cursor, min(len(wave), math.ceil(a * sample_rate / 1000.)))
        if first > cursor:
            spans.append((cursor, first))
        cursor = max(first, min(len(wave), math.ceil(b * sample_rate / 1000.)))
    if cursor < len(wave):
        spans.append((cursor, len(wave)))

    waves, features, bounds = [], [], []
    sample_offsets, frame_offsets = [0], [0]
    frame_ms = hop_length * 1000. / sample_rate
    ordered = sorted(visible, key=lambda obj: obj.start)
    next_object = 0
    active = []
    for first, last in spans:
        for offset in range(first, last, unit_frames * hop_length):
            stop = min(last, offset + unit_frames * hop_length)
            start_ms, end_ms = offset * 1000. / sample_rate, stop * 1000. / sample_rate
            count = math.ceil((stop - offset) / hop_length)
            times = start_ms + np.arange(count) * frame_ms
            values = np.zeros((count, STYLE_FEATURES), dtype=np.float32)

            def pulse(time_ms, channel):
                if start_ms <= time_ms < end_ms:
                    index = min(count - 1, int((time_ms - start_ms) / frame_ms))
                    values[index, channel] += 1
                elif time_ms == end_ms and stop == last:
                    # P5 retains heads exactly on a hole boundary. Keep this
                    # observed endpoint in the final frame, not in the hole.
                    values[-1, channel] += 1

            active = [obj for obj in active if obj.end >= start_ms]
            while next_object < len(ordered) and ordered[next_object].start <= end_ms:
                obj = ordered[next_object]
                if obj.end >= start_ms:
                    active.append(obj)
                next_object += 1
            for obj in active:
                if obj.kind == ET.CIRCLE:
                    pulse(obj.start, obj.column)
                else:
                    pulse(obj.start, 4 + obj.column)
                    pulse(obj.end, 8 + obj.column)
                    values[(times >= obj.start) & (times < obj.end), 12 + obj.column] += 1
            waves.append(wave[offset:stop])
            features.append(values)
            bounds.append((start_ms, end_ms))
            sample_offsets.append(sample_offsets[-1] + stop - offset)
            frame_offsets.append(frame_offsets[-1] + count)
    return dict(
        style_context_audio=torch.from_numpy(np.concatenate(waves) if waves else np.empty(0, np.float32)),
        style_context_features=torch.from_numpy(np.concatenate(features) if features else np.empty((0, STYLE_FEATURES), np.float32)),
        style_context_sample_offsets=torch.tensor(sample_offsets, dtype=torch.long),
        style_context_frame_offsets=torch.tensor(frame_offsets, dtype=torch.long),
        style_context_bounds_ms=torch.tensor(bounds, dtype=torch.float64).reshape(-1, 2),
    )

"""Whole-song audio plus mask-first chart features on the audio frame clock."""
import math

import numpy as np
import torch

from .fim_utils import event_groups, normalize_holes
from ..event import EventType as ET

NATIVE_FEATURES = 27


def native_window_features(static_features, origin_ms, frames, *, sample_rate, hop_length):
    """Align the target window to the same absolute frame clock as references."""
    first = int(origin_ms * sample_rate / (1000. * hop_length))
    result = static_features.new_zeros((frames, NATIVE_FEATURES))
    count = max(0, min(frames, len(static_features) - first))
    if count:
        result[:count] = static_features[first:first+count]
    return result


def build_native_context(audio, known_objects, holes, *, sample_rate, hop_length,
                         unit_frames=500, history_events=(), history_start_ms=None,
                         cursor_ms=None, history_only=False):
    audio = np.asarray(audio, dtype=np.float32).reshape(-1)
    if not len(audio) or not np.isfinite(audio).all() or sample_rate <= 0 or hop_length <= 0:
        raise ValueError('Native context needs finite nonempty audio and a valid frame clock')
    if not isinstance(unit_frames, int) or not 1 <= unit_frames <= 2000:
        raise ValueError('Invalid native context unit frames')
    duration = len(audio) * 1000. / sample_rate
    masks = normalize_holes(holes, duration)
    frame_ms = hop_length * 1000. / sample_rate
    waves, features, bounds = [], [], []
    sample_offsets, frame_offsets = [0], [0]

    def raster(start_ms, end_ms, count, *, generated=False):
        times = start_ms + np.arange(count) * frame_ms
        result = np.zeros((count, NATIVE_FEATURES), dtype=np.float32)
        if generated:
            result[:, 17] = times < end_ms
        else:
            result[:, 16] = 1
            for a, b in masks:
                result[(times > a) & (times < b), 16] = 0
        result[:, 18] = times / duration
        phase = times[:, None] / 1000. * np.asarray([.02, .1, .5, 2.])[None, :]
        result[:, 19:23], result[:, 23:27] = np.sin(phase), np.cos(phase)
        return times, result

    def pulse(result, time_ms, start_ms, channel):
        index = int(round((time_ms - start_ms) / frame_ms))
        if 0 <= index < len(result):
            result[index, channel] += 1

    def append_segment(wave_start, wave_end, frame_features):
        for frame in range(0, len(frame_features), unit_frames):
            count = min(unit_frames, len(frame_features) - frame)
            a = wave_start + frame * hop_length
            b = min(wave_end, a + count * hop_length)
            if b <= a:
                continue
            waves.append(audio[a:b])
            features.append(frame_features[frame:frame+count])
            bounds.append((a * 1000. / sample_rate, b * 1000. / sample_rate))
            sample_offsets.append(sample_offsets[-1] + b - a)
            frame_offsets.append(frame_offsets[-1] + count)

    if not history_only:
        times, full = raster(0., duration, math.ceil(len(audio) / hop_length))
        # Filter whole objects FIRST: even a hidden LN's release must not leak.
        for obj in known_objects:
            if any(a < obj.start < b for a, b in masks):
                continue
            if (not 0 <= obj.column < 4 or not math.isfinite(obj.start + obj.end)
                    or not 0 <= obj.start <= duration or obj.end < obj.start):
                raise ValueError('Native visible note outside audio/column bounds')
            if obj.kind == ET.CIRCLE:
                pulse(full, obj.start, 0., obj.column)
            elif obj.kind == ET.HOLD_NOTE:
                pulse(full, obj.start, 0., 4 + obj.column)
                pulse(full, obj.end, 0., 8 + obj.column)
                full[(times >= obj.start) & (times < obj.end), 12 + obj.column] += 1
        append_segment(0, len(audio), full)

    history = list(event_groups(history_events))
    if history or (history_start_ms is not None and cursor_ms is not None and history_start_ms < cursor_ms):
        if (history_start_ms is None or cursor_ms is None
                or not 0 <= history_start_ms <= cursor_ms <= duration
                or any(not history_start_ms <= g.time < cursor_ms for g in history)):
            raise ValueError('Non-causal native generated history')
        a = int(math.floor(history_start_ms * sample_rate / 1000))
        b = min(len(audio), int(math.floor(cursor_ms * sample_rate / 1000)))
        if b > a:
            start = a * 1000. / sample_rate
            times, recent = raster(start, cursor_ms, math.ceil((b-a)/hop_length), generated=True)
            held = {}
            for group in history:
                c = group.column
                if c is None or not 0 <= c < 4:
                    raise ValueError('Invalid native history column')
                if group.kind == ET.CIRCLE:
                    pulse(recent, group.time, start, c)
                elif group.kind in (ET.HOLD_NOTE, ET.HOLD_NOTE_SUSTAIN):
                    if group.kind == ET.HOLD_NOTE:
                        pulse(recent, group.time, start, 4+c)
                    held[c] = group.time
                elif group.kind == ET.HOLD_NOTE_END:
                    pulse(recent, group.time, start, 8+c)
                    if c in held:
                        recent[(times >= held.pop(c)) & (times < group.time), 12+c] += 1
            for c, began in held.items():
                recent[(times >= began) & (times < cursor_ms), 12+c] += 1
            append_segment(a, b, recent)
    return dict(
        native_audio=torch.from_numpy(np.concatenate(waves) if waves else np.empty(0, np.float32)),
        native_frame_features=torch.from_numpy(np.concatenate(features) if features else np.empty((0, NATIVE_FEATURES), np.float32)),
        native_sample_offsets=torch.tensor(sample_offsets, dtype=torch.long),
        native_frame_offsets=torch.tensor(frame_offsets, dtype=torch.long),
        native_bounds_ms=torch.tensor(bounds, dtype=torch.float64).reshape(-1, 2),
    )

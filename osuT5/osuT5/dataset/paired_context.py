"""Complete, mask-first audio/chart reference coverage for P10 adapters."""

from collections import Counter
from dataclasses import dataclass
import hashlib
import math

import numpy as np
import torch

from ..event import Event, EventType as ET
from .fim_utils import event_groups, normalize_holes

OBSERVED, HISTORY = 0, 1


@dataclass(frozen=True)
class PairedUnit:
    start: float
    end: float
    source: int
    pair_id: int
    groups: tuple
    hold_in: tuple
    hold_out: tuple


@dataclass(frozen=True)
class PairedContextPlan:
    units: tuple[PairedUnit, ...]
    visible_intervals: tuple
    expected_groups: tuple
    song_end_ms: float


def _signature(group):
    return (
        group.time,
        group.column,
        str(group.kind),
        tuple((str(e.type), e.value) for e in group.events),
    )


def _merge(intervals):
    result = []
    for start, end in sorted(intervals):
        if end <= start:
            continue
        if result and start <= result[-1][1]:
            result[-1] = (result[-1][0], max(end, result[-1][1]))
        else:
            result.append((start, end))
    return result


def plan_paired_context(
    *,
    known_objects,
    holes,
    song_end_ms,
    history_events=(),
    history_start_ms=None,
    cursor_ms=None,
    max_unit_ms=4000,
    max_chart_tokens=1024,
):
    if not math.isfinite(song_end_ms) or song_end_ms <= 0:
        raise ValueError("Paired context needs a positive audio duration")
    if not 0 < max_unit_ms <= 16000 or max_chart_tokens < 16:
        raise ValueError("Invalid paired context unit capacity")
    holes = normalize_holes(holes, song_end_ms)
    known = [o for o in known_objects if not any(a < o.start < b for a, b in holes)]
    groups = sorted((g for o in known for g in o.groups), key=lambda g: g.time)
    if any(not 0 <= g.time <= song_end_ms for g in groups):
        raise ValueError("Visible reference event lies outside the audio")
    visible, cursor = [], 0.0
    for start, end in holes:
        visible.append((cursor, start))
        cursor = end
    visible.append((cursor, song_end_ms))
    visible = _merge(visible)
    # A visible LN can release inside a requested gap. Its original release
    # remains visible under whole-object ownership; never drop it or read a
    # hidden target object's release. Add only its known timestamp's audio.
    intervals = list(visible)
    for g in groups:
        if not any(a <= g.time <= b for a, b in intervals):
            intervals.append(
                (
                    max(0.0, min(g.time, song_end_ms - 10.0)),
                    min(song_end_ms, g.time + 10.0),
                )
            )
    intervals = _merge(intervals)
    units = []

    def add_units(bounds, source, source_groups, holds):
        for begin, finish in bounds:
            start = begin
            while start < finish:
                end = min(start + max_unit_ms, finish)
                chosen = [
                    g
                    for g in source_groups
                    if start <= g.time < end or (end == finish and g.time == end)
                ]
                rows = {}
                for g in chosen:
                    rows.setdefault(g.time, []).append(g)
                count = 0
                for timestamp, row in rows.items():
                    size = sum(len(g.events) for g in row)
                    if size > max_chart_tokens:
                        raise ValueError(
                            "A complete reference time row exceeds its token capacity"
                        )
                    if count + size > max_chart_tokens:
                        end = timestamp
                        chosen = [g for g in chosen if g.time < end]
                        break
                    count += size
                if end <= start:
                    raise ValueError("Reference unit cannot progress")
                before = tuple(
                    any(
                        o.column == c
                        and o.start < start <= o.end
                        and o.kind == ET.HOLD_NOTE
                        for o in holds
                    )
                    for c in range(4)
                )
                after = tuple(
                    any(
                        o.column == c
                        and o.start < end
                        and (end < o.end if end == finish else end <= o.end)
                        and o.kind == ET.HOLD_NOTE
                        for o in holds
                    )
                    for c in range(4)
                )
                identity = repr(
                    (source, start, end, [_signature(g) for g in chosen], before, after)
                )
                pid = int.from_bytes(
                    hashlib.sha256(identity.encode()).digest()[:8], "little"
                ) & (2**63 - 1)
                units.append(
                    PairedUnit(start, end, source, pid, tuple(chosen), before, after)
                )
                start = end

    add_units(intervals, OBSERVED, groups, known)
    history = list(event_groups(history_events))
    if history or (
        history_start_ms is not None
        and cursor_ms is not None
        and history_start_ms < cursor_ms
    ):
        if (
            history_start_ms is None
            or cursor_ms is None
            or not 0 <= history_start_ms <= cursor_ms <= song_end_ms
            or any(not history_start_ms <= g.time < cursor_ms for g in history)
        ):
            raise ValueError("Non-causal paired HISTORY")
        from .fim_utils import ChartObject

        held, history_holds = {}, []
        for g in history:
            if g.kind in (ET.HOLD_NOTE, ET.HOLD_NOTE_SUSTAIN):
                held[g.column] = (
                    g.time - 0.001 if g.kind == ET.HOLD_NOTE_SUSTAIN else g.time
                )
            elif g.kind == ET.HOLD_NOTE_END and g.column in held:
                history_holds.append(
                    ChartObject(held.pop(g.column), g.time, g.column, ET.HOLD_NOTE)
                )
        history_holds += [
            ChartObject(t, cursor_ms + 1.0, c, ET.HOLD_NOTE) for c, t in held.items()
        ]
        add_units([(history_start_ms, cursor_ms)], HISTORY, history, history_holds)
    return PairedContextPlan(tuple(units), tuple(visible), tuple(groups), song_end_ms)


def audit_paired_context(plan, known_objects=None, holes=None):
    original = plan.expected_groups
    if known_objects is not None:
        masks = normalize_holes(holes or [], plan.song_end_ms)
        original = [
            g
            for obj in known_objects
            if not any(a < obj.start < b for a, b in masks)
            for g in obj.groups
        ]
    expected = Counter(_signature(g) for g in original)
    supplied = Counter(
        _signature(g) for u in plan.units if u.source == OBSERVED for g in u.groups
    )
    duration = sum(b - a for a, b in plan.visible_intervals)
    covered = sum(
        max(0.0, min(u.end, b) - max(u.start, a))
        for u in plan.units
        if u.source == OBSERVED
        for a, b in plan.visible_intervals
    )
    missing, extra = (
        sum((expected - supplied).values()),
        sum((supplied - expected).values()),
    )
    if missing or extra or abs(covered - duration) > 1e-5:
        raise ValueError(
            f"Incomplete paired coverage: missing={missing}, extra={extra}, time={covered}/{duration}"
        )
    return dict(
        units=len(plan.units),
        visible_ms=duration,
        covered_ms=covered,
        audio_coverage=1.0 if not duration else covered / duration,
        visible_groups=sum(expected.values()),
        missing_groups=missing,
        extra_groups=extra,
        chart_tokens=sum(len(g.events) for u in plan.units for g in u.groups),
        memory_tokens=sum(
            max(1, math.ceil((u.end - u.start) / 32)) for u in plan.units
        ),
    )


def materialize_paired_context(plan, audio, tokenizer, *, sample_rate, hop_length):
    audio = np.asarray(audio, dtype=np.float32).reshape(-1)
    waves, ids, local_times, sample_offsets, token_offsets = [], [], [], [0], [0]
    for unit in plan.units:
        first = int(math.floor(unit.start * sample_rate / 1000))
        last = min(len(audio), int(math.ceil(unit.end * sample_rate / 1000)))
        if last <= first:
            raise ValueError("Paired reference has no valid audio samples")
        waves.append(audio[first:last])
        sample_offsets.append(sample_offsets[-1] + last - first)
        for group in unit.groups:
            for ev in group.events:
                token = (
                    tokenizer.encode(
                        Event(ET.TIME_SHIFT, int(round((ev.value - unit.start) / 10)))
                    )
                    if ev.type == ET.TIME_SHIFT
                    else tokenizer.encode(ev)
                )
                ids.append(token)
                local_times.append(group.time - unit.start)
        token_offsets.append(len(ids))
    n = len(plan.units)
    return dict(
        paired_audio=torch.from_numpy(
            np.concatenate(waves) if waves else np.empty(0, np.float32)
        ),
        paired_sample_offsets=torch.tensor(sample_offsets),
        paired_chart_ids=torch.tensor(ids, dtype=torch.long),
        paired_token_offsets=torch.tensor(token_offsets),
        paired_chart_local_ms=torch.tensor(local_times, dtype=torch.float32),
        paired_bounds_ms=torch.tensor(
            [(u.start, u.end) for u in plan.units], dtype=torch.float64
        ).reshape(n, 2),
        paired_source_ids=torch.tensor(
            [u.source for u in plan.units], dtype=torch.long
        ),
        paired_pair_ids=torch.tensor([u.pair_id for u in plan.units], dtype=torch.long),
        paired_hold_in=torch.tensor(
            [u.hold_in for u in plan.units], dtype=torch.bool
        ).reshape(n, 4),
        paired_hold_out=torch.tensor(
            [u.hold_out for u in plan.units], dtype=torch.bool
        ).reshape(n, 4),
    )

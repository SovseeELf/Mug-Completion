"""Teacher-forced local continuations expressed in the unchanged C3 hole language."""
from __future__ import annotations

import copy
from dataclasses import dataclass
import math
import random

from ..event import Event, EventType as ET
from .fim_stream import (
    build_rolling_history_prefix, build_stream_history_context,
    encode_delta_groups_with_offsets, terminal_ticks,
)
from .fim_stream_grammar import FIMStreamLogitsProcessor
from .fim_stream_state import StreamState


@dataclass(frozen=True)
class LocalTeacherExample:
    decoder_prefix: list[int]
    target_tokens: list[int]
    target_group_starts: list[int]
    history_tokens: list[int]
    history_start_ticks: int
    head_ticks: int
    end_ticks: int
    initial_state: StreamState
    final_span: bool
    extended_empty_span: bool

    @property
    def history_token_count(self):
        return len(self.history_tokens)


@dataclass(frozen=True)
class _SourceGroup:
    start: int
    end: int
    ticks: int
    events: list[Event]


def sample_local_head(hole, *, window_ms=16000., seed=42,
                      start_fraction=.25, end_fraction=.25):
    """Choose musical time using only mask geometry, without consuming training RNG."""
    start, end = map(float, hole)
    if (not math.isfinite(start + end + window_ms + start_fraction + end_fraction)
            or end <= start or window_ms < 10
            or not 0 <= start_fraction <= 1 or not 0 <= end_fraction <= 1
            or start_fraction + end_fraction > 1):
        raise ValueError('Invalid local continuation sampling configuration')
    latest = max(0, terminal_ticks(start, end) - int(round(window_ms / 10)))
    if latest == 0:
        return 0
    # The same masked training item gets the same local head after resume.
    # No target-note timestamp or model output enters this selection.
    rng = random.Random(f'{int(seed)}:{start.hex()}:{end.hex()}:{float(window_ms).hex()}')
    draw = rng.random()
    if draw < start_fraction:
        return 0
    if draw < start_fraction + end_fraction:
        return latest
    return rng.randint(0, latest)


def _source_groups(tokenizer, tokens, hole):
    state = StreamState(tokenizer, *hole, contract_version=3)
    groups, start = [], 0
    for index, token in enumerate(tokens):
        emitted = state.push(token)
        if emitted:
            ticks = int(round((state.cursor_ms - hole[0]) / 10))
            # Preserve the exact fractional hole origin instead of round-tripping
            # through the integer .osu timestamp emitted by the preview parser.
            events = [Event(ET.TIME_SHIFT, state.cursor_ms), *emitted[1:]]
            groups.append(_SourceGroup(start, index + 1, ticks, events))
            start = index + 1
    if not state.ended:
        raise ValueError('Local supervision requires a complete source hole target')
    return groups


def _state_before(tokenizer, tokens, groups, hole, ticks, *, advance=True):
    state = StreamState(tokenizer, *hole, contract_version=3)
    for group in groups:
        if group.ticks >= ticks:
            break
        for token in tokens[group.start:group.end]:
            state.push(token)
    if advance:
        state.advance_to(hole[0] + ticks * 10)
    return state


def _history(tokenizer, tokens, hole, head_ticks, token_budget, time_budget):
    return build_stream_history_context(
        tokenizer, tokens, hole, head_ticks,
        time_budget_ticks=time_budget, token_budget=token_budget,
    )


def build_local_teacher_example(tokenizer, base_prompt, full_target_tokens, hole, *,
                                head_ticks, window_ticks=1600,
                                history_token_budget=384, history_ticks=400,
                                head_clock_before_history=False):
    """Supervise a whole local span, carrying LN state and the original hole clock.

    Prior target tokens are teacher forced into the deployment SELF_HISTORY role;
    observed PRE/SUF islands keep their original roles. A truncated local span
    has no END_HOLE. An interior silent span extends to its next full timepoint
    so it has meaningful clock supervision without inventing a local EOS.
    """
    hole = tuple(map(float, hole))
    if getattr(tokenizer, 'fim_protocol_version', 0) not in (8, 9):
        raise ValueError('Local teacher supervision requires P8 or P9')
    if not base_prompt or int(base_prompt[-1]) != tokenizer.mid_id:
        raise ValueError('Local supervision requires the original MID-ended prompt')
    end_tick = terminal_ticks(*hole)
    if (not isinstance(head_ticks, int) or not 0 <= head_ticks <= end_tick
            or not isinstance(window_ticks, int) or window_ticks < 1
            or not isinstance(history_token_budget, int) or history_token_budget < 16
            or not isinstance(history_ticks, int) or history_ticks < 1
            or not isinstance(head_clock_before_history, bool)):
        raise ValueError('Invalid local span or history budget')
    tokens = [int(token) for token in full_target_tokens]
    if not tokens or tokens[-1] != tokenizer.end_hole_id:
        raise ValueError('Source target must retain its actual END_HOLE')
    groups = _source_groups(tokenizer, tokens, hole)
    end_ticks = min(end_tick, head_ticks + window_ticks)
    final_span = end_ticks == end_tick
    selected = [group for group in groups if group.ticks >= head_ticks
                and (group.ticks < end_ticks or final_span and group.ticks == end_ticks)]
    extended = False
    if not selected and not final_span:
        next_tick = next((group.ticks for group in groups if group.ticks >= end_ticks), None)
        if next_tick is None:
            final_span, end_ticks = True, end_tick
        else:
            selected = [group for group in groups if group.ticks == next_tick]
            end_ticks = min(end_tick, next_tick + 1)
            final_span = next_tick == end_tick
        extended = True

    history, history_start = _history(
        tokenizer, tokens, hole, head_ticks, history_token_budget, history_ticks,
    ) if head_ticks else ([], 0)
    # Continue from the original source stream after the last real group before
    # the sampled head. This keeps any intervening C3 page markers in the labels.
    prior = [group for group in groups if group.ticks < head_ticks]
    target_start = prior[-1].end if prior else 0
    target_end = len(tokens) if final_span else (selected[-1].end if selected else target_start)
    if target_end < target_start:
        raise ValueError('Local continuation target precedes its source history')
    target = tokens[target_start:target_end]
    selected_ticks = {group.ticks for group in selected}
    starts = [group.start - target_start for index, group in enumerate(groups)
              if group.ticks in selected_ticks
              and (index == 0 or groups[index - 1].ticks != group.ticks)]
    # Match inference: the grammar state is the actual stream state. It is not
    # teleported to the sampled head; target labels carry the intervening clock.
    initial_state = _state_before(tokenizer, tokens, groups, hole, head_ticks, advance=False)
    if not target:
        raise ValueError('Local supervision produced no target tokens')

    grammar = FIMStreamLogitsProcessor(tokenizer, hole, 1, contract_version=3)
    grammar.state = copy.deepcopy(initial_state)
    for token in target:
        if token not in grammar._allowed():
            raise ValueError('Local label is incompatible with inherited clock/LN state')
        grammar.state.push(token)
    if not final_span and (grammar.state.phase != 'delta' or grammar.state.has_pending_delta):
        raise ValueError('Local supervision must end at a complete event-group boundary')

    prefix = list(map(int, base_prompt))
    if head_ticks:
        prefix = build_rolling_history_prefix(
            tokenizer, prefix, history, history_start, head_ticks, source='generated',
            head_clock_before_history=head_clock_before_history,
        )
    return LocalTeacherExample(
        decoder_prefix=prefix, target_tokens=target, target_group_starts=starts,
        history_tokens=history, history_start_ticks=history_start,
        head_ticks=head_ticks, end_ticks=end_ticks, initial_state=initial_state,
        final_span=final_span, extended_empty_span=extended,
    )

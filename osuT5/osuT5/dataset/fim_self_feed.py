"""Protocol-7 source-aware history assembly for sampled self-feed heads."""
from dataclasses import dataclass

from ..event import Event, EventType as ET
from .fim_stream import encode_delta_groups_with_offsets, encode_delta_ticks, encode_stream_end, terminal_ticks
from .fim_stream_state import StreamState
from .fim_utils import NOTE_TYPES, event_groups, flatten_groups


@dataclass(frozen=True)
class SelfFeedHeadExample:
    decoder_prefix: list[int]
    target_tokens: list[int]
    target_group_starts: list[int]
    supervised_time_ms: float | None
    tail_ticks: int
    head_ticks: int


def decode_stream_groups_with_offsets(tokenizer, tokens, hole, *, contract_version=1):
    state = StreamState(tokenizer, *hole, contract_version=contract_version)
    groups = []
    group_start = None
    for index, token in enumerate(tokens):
        token = int(token)
        if (group_start is None and state.phase == "delta" and not state.has_pending_delta
                and tokenizer.stream_time_delta_start <= token < tokenizer.end_hole_id):
            group_start = index
        emitted = state.push(token)
        if emitted:
            groups.append((group_start, index + 1, emitted))
            group_start = None
    return groups, state


def build_self_feed_head_example(*, tokenizer, base_prompt, full_target_tokens,
                                 true_history_tokens, true_history_start_ticks,
                                 generated_history_tokens, self_history_start_ticks,
                                 tail_ms, head_ms, hole, contract_version=1,
                                 allow_empty_window=False):
    """Build one fixed-time head target after a genuine generated window.

    The model-generated history must contain only complete event groups before
    ``head_ms``. The supervised target is the next original timepoint group at
    or after the fixed head, or END_HOLE at the real hole end when no such
    group remains.

    With ``allow_empty_window``, a genuinely empty roll-in is represented by
    its tail/head clock fields. No synthetic note or future generated group
    is substituted for that missing history.
    """
    from .fim_stream import build_stream_history_prefix

    if getattr(tokenizer, "fim_protocol_version", 0) != 7:
        raise ValueError("self-feed head construction requires FIM protocol 7")
    hole_start, hole_end = map(float, hole)
    tail_ms, head_ms = float(tail_ms), float(head_ms)
    if not hole_start <= tail_ms <= head_ms <= hole_end:
        raise ValueError("self-feed tail and fixed head must be ordered within the hole")
    tick_ms = 10.0
    for label, time_ms in (("tail", tail_ms), ("head", head_ms)):
        ticks = (time_ms - hole_start) / tick_ms
        if abs(ticks - round(ticks)) > 1e-4:
            raise ValueError(f"self-feed {label} must use the stream 10ms time grid")
    head_ticks = int(round((head_ms - hole_start) / tick_ms))
    tail_ticks = int(round((tail_ms - hole_start) / tick_ms))
    if int(self_history_start_ticks) != tail_ticks:
        raise ValueError("self-history anchor must equal the fixed musical tail")
    if true_history_start_ticks is not None and int(true_history_start_ticks) > tail_ticks:
        raise ValueError("true-history anchor cannot follow the self-feed tail")

    full_target_tokens = [int(token) for token in full_target_tokens]
    if not full_target_tokens or full_target_tokens[-1] != tokenizer.end_hole_id:
        raise ValueError("source target must end at the actual END_HOLE")
    source_spans, source_state = decode_stream_groups_with_offsets(
        tokenizer, full_target_tokens, hole, contract_version=contract_version,
    )
    if not source_state.ended:
        raise ValueError("source target did not close at END_HOLE")
    source_events = [event for _, _, events in source_spans for event in events]

    true_history_tokens = [int(token) for token in true_history_tokens]
    state = StreamState(tokenizer, *hole, contract_version=contract_version)
    if true_history_start_ticks is not None:
        state.advance_to(hole_start + int(true_history_start_ticks) * tick_ms)
    for token in true_history_tokens:
        state.push(token)
    if state.phase != "delta" or state.has_pending_delta or state.ended:
        raise ValueError("true history must end at a complete event-group boundary")
    if state.cursor_ms > tail_ms + 1e-4:
        raise ValueError("true history extends past the fixed self-feed tail")
    state.advance_to(tail_ms)
    if state.active_holds:
        raise ValueError("self-feed tail intersects an active true-history LN")

    generated_history_tokens = [int(token) for token in generated_history_tokens]
    generated_groups = []
    generated_state = state
    for token in generated_history_tokens:
        emitted = generated_state.push(token)
        if emitted:
            group_time = float(emitted[0].value)
            if group_time >= head_ms - 1e-4:
                raise ValueError("generated event crosses fixed head")
            generated_groups.extend(emitted)
    if ((not generated_groups and not allow_empty_window) or generated_state.phase != "delta"
            or generated_state.has_pending_delta or generated_state.ended):
        raise ValueError("self-feed roll-in must end after a nonempty complete event group")

    # Keep source timepoints whole so simultaneous lanes cannot be split.
    source_note_groups = [group for group in event_groups(source_events)
                          if group.kind in NOTE_TYPES and group.column is not None]
    next_time = min((group.time for group in source_note_groups if group.time >= head_ms),
                    default=None)
    if next_time is None:
        delta_ticks = int(round((hole_end - head_ms) / tick_ms))
        if delta_ticks < 0:
            raise ValueError("fixed head exceeds the hole end")
        target = (encode_stream_end(tokenizer, head_ticks, hole_start, hole_end, contract_version=contract_version)
                  if contract_version >= 2 else
                  [*encode_delta_ticks(tokenizer, delta_ticks), tokenizer.end_hole_id])
        group_starts = []
        supervised_time = None
    else:
        selected_groups = [group for group in source_note_groups if group.time == next_time]
        target_events = flatten_groups(selected_groups)
        target, group_starts = encode_delta_groups_with_offsets(
            tokenizer, target_events, head_ms, hole_bounds_ms=hole, contract_version=contract_version,
        )
        group_starts = [
            start for index, (start, group) in enumerate(zip(group_starts, selected_groups))
            if index == 0 or group.time != selected_groups[index - 1].time
        ]
        end_clock = hole_start + terminal_ticks(hole_start, hole_end) * tick_ms if contract_version >= 2 else hole_end
        if next_time >= end_clock - 1e-4:
            target.append(tokenizer.end_hole_id)
        supervised_time = float(next_time)

    # Validate the future label against the actual generated LN state, after
    # advancing only the clock to the sampled head. No source label is shifted.
    generated_state.advance_to(head_ms)
    try:
        if contract_version >= 2:
            from .fim_stream_grammar import FIMStreamLogitsProcessor
            grammar = FIMStreamLogitsProcessor(tokenizer, hole, 1, contract_version=contract_version)
            grammar.state = generated_state
        for token in target:
            if contract_version >= 2 and token not in grammar._allowed():
                raise ValueError("head target is not permitted by the generation grammar")
            generated_state.push(token)
    except ValueError as exc:
        raise ValueError(f"head target incompatible with generated LN state: {exc}") from exc

    prefix = build_stream_history_prefix(
        tokenizer, base_prompt, true_history_tokens, true_history_start_ticks,
        generated_history_tokens, tail_ticks, head_ticks=head_ticks,
    )
    return SelfFeedHeadExample(
        decoder_prefix=prefix,
        target_tokens=target,
        target_group_starts=group_starts,
        supervised_time_ms=supervised_time,
        tail_ticks=tail_ticks,
        head_ticks=head_ticks,
    )

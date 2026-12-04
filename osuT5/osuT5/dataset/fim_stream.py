"""Shared additive clock encoding for prompts and generated note streams."""
import math

STREAM_TIME_DELTA_LEVELS = 1601  # 0..16000ms in 10ms ticks
STREAM_TIME_DELTA_MAX_TICKS = STREAM_TIME_DELTA_LEVELS - 1
STREAM_TIME_TICK_MS = 10


def clock_page_decision_positions(tokenizer, tokens, *, contract_version=1):
    """Find page-control labels before compute segmentation, including silent pages."""
    if contract_version < 3:
        return []
    tokens = [int(token) for token in tokens]
    marker = tokenizer.stream_time_delta_start + STREAM_TIME_DELTA_MAX_TICKS
    positions = set()
    for index, token in enumerate(tokens):
        if token == marker:
            positions.add(index)
            if (index + 1 < len(tokens)
                    and tokenizer.stream_time_delta_start <= tokens[index + 1] < tokenizer.end_hole_id):
                positions.add(index + 1)
    return sorted(positions)


def terminal_ticks(hole_start_ms, hole_end_ms):
    """The final representable clock does not extend beyond the requested hole."""
    return max(0, int(math.floor((float(hole_end_ms) - float(hole_start_ms)) / STREAM_TIME_TICK_MS + 1e-8)))


def encode_stream_end(tokenizer, elapsed_ticks, hole_start_ms, hole_end_ms, *, contract_version=2):
    remaining = terminal_ticks(hole_start_ms, hole_end_ms) - int(elapsed_ticks)
    if remaining < 0:
        raise ValueError("stream clock exceeds its terminal tick")
    return (encode_stream_time(tokenizer, elapsed_ticks + remaining, elapsed_ticks,
                               contract_version=contract_version) if remaining else []) + [tokenizer.end_hole_id]


def encode_stream_time(tokenizer, event_ticks, cursor_ticks, *, contract_version=1):
    """C3 uses absolute positions inside 16s clock pages, preserving P5 time semantics.

    The existing maximum time ID advances one clock page. It is not a note,
    output chunk, or LN boundary. C1/C2 retain their additive delta encoding.
    """
    if event_ticks < cursor_ticks:
        raise ValueError('stream time must be monotonic')
    if contract_version < 3:
        return encode_delta_ticks(tokenizer, event_ticks - cursor_ticks)
    page, offset = divmod(int(event_ticks), STREAM_TIME_DELTA_MAX_TICKS)
    cursor_page = int(cursor_ticks) // STREAM_TIME_DELTA_MAX_TICKS
    return ([tokenizer.stream_time_delta_start + STREAM_TIME_DELTA_MAX_TICKS] * (page - cursor_page)
            + [tokenizer.stream_time_delta_start + offset])


def encode_delta_ticks(tokenizer, ticks: int) -> list[int]:
    if ticks < 0:
        raise ValueError("time deltas cannot be negative")
    result = []
    while ticks > STREAM_TIME_DELTA_MAX_TICKS:
        result.append(tokenizer.stream_time_delta_start + STREAM_TIME_DELTA_MAX_TICKS)
        ticks -= STREAM_TIME_DELTA_MAX_TICKS
    result.append(tokenizer.stream_time_delta_start + ticks)
    return result


def encode_clock_context(tokenizer, absolute_ticks: int) -> list[int]:
    """Encode one explicit P7 absolute clock field in the prompt context."""
    if not isinstance(absolute_ticks, int) or absolute_ticks < 0:
        raise ValueError("absolute clock context must be a nonnegative integer tick")
    return [tokenizer.timing_context_id, *encode_delta_ticks(tokenizer, absolute_ticks),
            tokenizer.timing_context_end_id]


def build_stream_history_prefix(tokenizer, base_prompt, true_history_tokens,
                                true_history_start_ticks, self_history_tokens,
                                self_history_start_ticks, head_ticks=None):
    """Append provenance-tagged history and optional fixed-head clock fields.

    All clock values are elapsed 10ms ticks from the hole start. The stream
    tokens following each anchor remain relative to that anchor.
    """
    if getattr(tokenizer, "fim_protocol_version", 0) < 7:
        raise ValueError("source-aware stream history requires FIM protocol 7")
    base_prompt = [int(token) for token in base_prompt]
    if not base_prompt or base_prompt[-1] != tokenizer.mid_id:
        raise ValueError("base FIM prompt must end with MID")
    true_history_tokens = [int(token) for token in true_history_tokens]
    self_history_tokens = [int(token) for token in self_history_tokens]
    result = list(base_prompt)
    if true_history_start_ticks is not None:
        result.extend((tokenizer.history_id,
                       *encode_clock_context(tokenizer, int(true_history_start_ticks)),
                       *true_history_tokens))
    elif true_history_tokens:
        raise ValueError("true history tokens require an explicit absolute clock anchor")
    result.extend((tokenizer.self_history_id,
                   *encode_clock_context(tokenizer, int(self_history_start_ticks)),
                   *self_history_tokens))
    if head_ticks is not None:
        if int(head_ticks) < int(self_history_start_ticks):
            raise ValueError("fixed head clock cannot precede the self-history start")
        result.extend(encode_clock_context(tokenizer, int(head_ticks)))
    return result


def build_rolling_history_prefix(tokenizer, base_prompt, history_tokens,
                                 history_start_ticks, head_ticks, *, source,
                                 pending_tokens=(), head_clock_before_history=False):
    """Use one clock layout for truth and generated history, without conflating provenance.

    Only complete groups belong to history. A pending group follows the head
    clock so no condition delimiter can interrupt a note's attributes/type.
    """
    base_prompt = [int(token) for token in base_prompt]
    if not base_prompt or base_prompt[-1] != tokenizer.mid_id:
        raise ValueError("base FIM prompt must end with MID")
    if source not in ("truth", "generated"):
        raise ValueError("history source must be truth or generated")
    if not isinstance(head_clock_before_history, bool):
        raise ValueError("head_clock_before_history must be a boolean")
    marker = tokenizer.history_id if source == "truth" else tokenizer.self_history_id
    result = list(base_prompt)
    if head_clock_before_history:
        result.extend(encode_clock_context(tokenizer, int(head_ticks)))
    result.extend((marker, *encode_clock_context(tokenizer, int(history_start_ticks)),
                   *map(int, history_tokens)))
    if not head_clock_before_history:
        result.extend(encode_clock_context(tokenizer, int(head_ticks)))
    result.extend(map(int, pending_tokens))
    return result


def cumulative_delta_ticks(tokenizer, tokens, *, contract_version=1, initial_ticks=0) -> int:
    """Read elapsed stream time, with versioned delta/absolute-page semantics."""
    start, end = tokenizer.stream_time_delta_start, tokenizer.end_hole_id
    if contract_version < 3:
        return int(initial_ticks) + sum(int(token) - start for token in tokens if start <= int(token) < end)
    cursor = int(initial_ticks)
    page = cursor // STREAM_TIME_DELTA_MAX_TICKS
    for token in tokens:
        value = int(token) - start
        if not 0 <= value <= STREAM_TIME_DELTA_MAX_TICKS:
            continue
        if value == STREAM_TIME_DELTA_MAX_TICKS:
            page += 1
            value = 0
        candidate = page * STREAM_TIME_DELTA_MAX_TICKS + value
        if candidate < cursor:
            raise ValueError('absolute page time moved backwards')
        cursor = candidate
    return cursor


def build_stream_history_context(tokenizer, source_tokens, hole, head_ticks, *,
                                 time_budget_ticks, token_budget):
    """Encode the same causal recent history for local training and P8 rolling inference."""
    from ..event import Event, EventType as ET
    from .fim_stream_state import StreamState

    hole = tuple(map(float, hole))
    if (len(hole) != 2 or hole[1] <= hole[0] or head_ticks < 0
            or time_budget_ticks < 1 or token_budget < 1):
        raise ValueError('Invalid stream-history window')
    tokens = [int(token) for token in source_tokens]
    groups, group_start = [], 0
    state = StreamState(tokenizer, *hole, contract_version=3)
    for index, token in enumerate(tokens):
        if token == tokenizer.end_hole_id:
            break
        emitted = state.push(token)
        if emitted:
            ticks = int(round((state.cursor_ms - hole[0]) / STREAM_TIME_TICK_MS))
            events = [Event(ET.TIME_SHIFT, state.cursor_ms), *emitted[1:]]
            groups.append((group_start, index + 1, ticks, events))
            group_start = index + 1

    cutoff = max(0, int(head_ticks) - int(time_budget_ticks))
    while True:
        before = StreamState(tokenizer, *hole, contract_version=3)
        for start, end, ticks, _events in groups:
            if ticks >= cutoff:
                break
            for token in tokens[start:end]:
                before.push(token)
        cutoff_ms = hole[0] + cutoff * STREAM_TIME_TICK_MS
        before.advance_to(cutoff_ms)
        carry = [event for column in sorted(before.active_holds) for event in (
            Event(ET.TIME_SHIFT, cutoff_ms), Event(ET.MANIA_COLUMN, column),
            Event(ET.HOLD_NOTE_SUSTAIN),
        )]
        selected = [group for group in groups if cutoff <= group[2] < head_ticks]
        history_events = carry + [event for group in selected for event in group[3]]
        history, _ = encode_delta_groups_with_offsets(
            tokenizer, history_events, cutoff_ms, hole, contract_version=3,
        )
        if len(history) <= token_budget:
            return history, cutoff
        timepoints = sorted({group[2] for group in selected})
        if not timepoints:
            raise ValueError('Stream history budget cannot represent active LN state')
        cutoff = (timepoints[1] if len(timepoints) > 1
                  else min(int(head_ticks), timepoints[0] + 1))


def encode_delta_groups_with_offsets(tokenizer, events, base_time_ms: float,
                                    hole_bounds_ms: tuple[float, float] | None = None,
                                    *, contract_version=1):
    """Encode complete event groups and return each group's first clock-token index."""
    from .fim_utils import NOTE_TYPES, event_groups, flatten_groups
    from ..event import EventType as ET

    groups = list(event_groups(events))
    if flatten_groups(groups) != list(events):
        raise ValueError("time context must contain complete event groups")
    base_time_ms = float(base_time_ms)
    origin_ms = float(hole_bounds_ms[0]) if contract_version >= 3 and hole_bounds_ms else base_time_ms
    cursor_ticks = int(round((base_time_ms - origin_ms) / STREAM_TIME_TICK_MS))
    tokens, group_starts = [], []
    reserved_hold_times = set()
    if contract_version >= 2 and hole_bounds_ms is not None:
        last_tick = int(math.floor((float(hole_bounds_ms[1]) - origin_ms) / STREAM_TIME_TICK_MS + 1e-8))
        # Cropping can leave a 1ms LN at a randomly chosen fractional boundary.
        # Reserve a positive grid duration and move its simultaneous chord as
        # one timepoint; never supervise a zero-duration hold.
        reserved_hold_times = {group.time for group in groups if group.kind == ET.HOLD_NOTE
                               and round((float(group.time)-origin_ms)/STREAM_TIME_TICK_MS) >= last_tick}
    for group in groups:
        absolute_ticks = int(round((float(group.time) - origin_ms) / STREAM_TIME_TICK_MS))
        adjusted_to_fit_hole = False
        if hole_bounds_ms is not None:
            hole_start, hole_end = map(float, hole_bounds_ms)
            if contract_version >= 2:
                final_tick = int(math.floor((hole_end - origin_ms) / STREAM_TIME_TICK_MS + 1e-8))
                adjusted_to_fit_hole = absolute_ticks > final_tick
                absolute_ticks = min(absolute_ticks, final_tick)
                if group.time in reserved_hold_times:
                    absolute_ticks = min(absolute_ticks, final_tick - 1)
                    adjusted_to_fit_hole = True
            is_boundary_release = group.kind == ET.HOLD_NOTE_END and float(group.time) == hole_end
            note_group = (group.kind in NOTE_TYPES and not is_boundary_release)
            if note_group:
                event_time = int(round(origin_ms + absolute_ticks * STREAM_TIME_TICK_MS))
                while event_time <= hole_start:
                    absolute_ticks += 1
                    adjusted_to_fit_hole = True
                    event_time = int(round(origin_ms + absolute_ticks * STREAM_TIME_TICK_MS))
                while event_time >= hole_end:
                    absolute_ticks -= 1
                    adjusted_to_fit_hole = True
                    event_time = int(round(origin_ms + absolute_ticks * STREAM_TIME_TICK_MS))
                if absolute_ticks < cursor_ticks:
                    raise ValueError("no monotonic 10ms tick fits a note strictly inside the hole")
        if absolute_ticks < cursor_ticks:
            raise ValueError("time context events must be monotonic")
        quantized_ms = origin_ms + absolute_ticks * STREAM_TIME_TICK_MS
        tolerance = STREAM_TIME_TICK_MS * 1.5 if adjusted_to_fit_hole else STREAM_TIME_TICK_MS / 2
        if abs(quantized_ms - float(group.time)) > tolerance:
            raise ValueError("time context is not representable at 10ms resolution")
        group_starts.append(len(tokens))
        tokens.extend(encode_stream_time(tokenizer, absolute_ticks, cursor_ticks,
                                         contract_version=contract_version))
        tokens.extend(tokenizer.encode(event) for event in group.events[1:])
        cursor_ticks = absolute_ticks
    return tokens, group_starts


def encode_delta_groups(tokenizer, events, base_time_ms: float, *, contract_version=1) -> list[int]:
    return encode_delta_groups_with_offsets(tokenizer, events, base_time_ms,
                                            contract_version=contract_version)[0]

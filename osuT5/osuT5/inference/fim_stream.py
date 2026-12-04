"""P6 continuous time-first stream encoding for a complete FIM hole."""
from dataclasses import dataclass

from ..dataset.fim_utils import GROUP_TYPES, event_groups, flatten_groups
from ..dataset.fim_stream_state import StreamState
from ..dataset.fim_stream_grammar import FIMStreamLogitsProcessor
from ..dataset.fim_stream import (
    STREAM_TIME_DELTA_LEVELS, STREAM_TIME_DELTA_MAX_TICKS,
    STREAM_TIME_TICK_MS, encode_delta_groups, encode_delta_groups_with_offsets,
    encode_stream_end, cumulative_delta_ticks,
)
from ..event import Event, EventType as ET


STREAM_EVENT_TYPES = GROUP_TYPES | {ET.MANIA_COLUMN, ET.SNAPPING, ET.HITSOUND, ET.VOLUME}


@dataclass(frozen=True)
class StreamDecodeResult:
    events: list[Event]
    final_time_ms: float
    ended: bool


def _validate_protocol(tokenizer):
    if getattr(tokenizer, "fim_protocol_version", 0) < 6:
        raise ValueError("continuous stream tokens require FIM protocol 6")


def encode_stream_events(tokenizer, events, hole_start_ms: float,
                         hole_end_ms: float | None = None, *, contract_version=1) -> list[int]:
    """Encode ordered absolute-time event groups as cumulative delta tokens."""
    _validate_protocol(tokenizer)
    source_times = [float(event.value) for event in events if event.type == ET.TIME_SHIFT]
    if any(later < earlier for earlier, later in zip(source_times, source_times[1:])):
        raise ValueError("stream event times must be monotonic")
    for event in events:
        if event.type not in (ET.TIME_SHIFT, *STREAM_EVENT_TYPES):
            raise ValueError(f"unsupported P6 target event: {event.type}")
    if events and events[0].type != ET.TIME_SHIFT:
        raise ValueError("stream groups must begin with TIME_SHIFT")
    bounds = None if hole_end_ms is None else (hole_start_ms, hole_end_ms)
    stream, _ = encode_delta_groups_with_offsets(
        tokenizer, events, hole_start_ms, hole_bounds_ms=bounds, contract_version=contract_version,
    )
    if contract_version >= 2:
        if hole_end_ms is None:
            raise ValueError("explicit-end stream encoding requires hole_end_ms")
        return stream + encode_stream_end(
            tokenizer, cumulative_delta_ticks(tokenizer, stream, contract_version=contract_version),
            hole_start_ms, hole_end_ms, contract_version=contract_version)
    return stream + [tokenizer.end_hole_id]


def decode_stream_tokens(tokenizer, tokens, hole_start_ms: float,
                         hole_end_ms: float, *, contract_version=1) -> StreamDecodeResult:
    """Decode one complete P6 stream and enforce its immutable hole bounds."""
    _validate_protocol(tokenizer)
    if hole_end_ms <= hole_start_ms:
        raise ValueError("hole end must be after hole start")

    state = StreamState(tokenizer, hole_start_ms, hole_end_ms, contract_version=contract_version)
    events = []
    for token in tokens:
        events.extend(state.push(int(token)))
        if state.ended:
            break
    if not state.ended:
        raise ValueError("continuous FIM stream is missing END_HOLE")
    if state.active_holds:
        for group in state.close_open_holds():
            events.extend(group)
        state.cursor_ms = float(hole_end_ms)
    return StreamDecodeResult(events, state.cursor_ms, state.ended)

"""P6/P7 event legality shared by training, decoding and previews."""
import math

from ..event import Event, EventType as ET
from .fim_stream import STREAM_TIME_TICK_MS, STREAM_TIME_DELTA_MAX_TICKS, terminal_ticks


class StreamState:
    """Incremental P6 parser used by both grammar constraints and previews."""

    def __init__(self, tokenizer, hole_start_ms: float, hole_end_ms: float, *, contract_version=1):
        if hole_end_ms <= hole_start_ms:
            raise ValueError("hole end must be after hole start")
        self.tokenizer = tokenizer
        self.hole_start_ms = float(hole_start_ms)
        self.hole_end_ms = float(hole_end_ms)
        if contract_version not in (1, 2, 3):
            raise ValueError("unsupported stream contract version")
        self.contract_version = int(contract_version)
        self.terminal_time_ms = self.hole_start_ms + terminal_ticks(hole_start_ms, hole_end_ms) * STREAM_TIME_TICK_MS
        self.cursor_ms = float(hole_start_ms)
        self.clock_page = 0
        self.pending_ticks = 0
        self.has_pending_delta = False
        self.last_delta_ticks = None
        self.phase = "delta"
        self.current_column = None
        self.current_group = []
        self.active_holds = {}
        self.completed_time_ms = None
        self.completed_types = {}
        self.attributes = set()
        self.group_count = 0
        self.ended = False

    def can_end(self):
        clock = self.cursor_ms + self.pending_ticks * STREAM_TIME_TICK_MS
        return self.contract_version == 1 or abs(clock - self.terminal_time_ms) < 1e-4

    def _commit_delta(self):
        self.cursor_ms += self.pending_ticks * STREAM_TIME_TICK_MS
        self.pending_ticks = 0
        self.has_pending_delta = False
        if self.cursor_ms > self.hole_end_ms + STREAM_TIME_TICK_MS / 2:
            raise ValueError("stream time advanced outside the hole")

    def advance_to(self, time_ms: float):
        """Move the context clock to an explicit P7 frontier between groups."""
        time_ms = float(time_ms)
        if (not math.isfinite(time_ms) or self.ended or self.phase != "delta"
                or self.has_pending_delta):
            raise ValueError("clock frontier requires a finite complete-group state")
        ticks = (time_ms - self.hole_start_ms) / STREAM_TIME_TICK_MS
        quantized = self.hole_start_ms + round(ticks) * STREAM_TIME_TICK_MS
        if abs(quantized - time_ms) > 1e-4:
            raise ValueError("clock frontier must use the stream 10ms time grid")
        if quantized < self.cursor_ms or quantized > self.hole_end_ms + STREAM_TIME_TICK_MS / 2:
            raise ValueError("clock frontier is outside the remaining hole")
        if quantized > self.cursor_ms:
            self.cursor_ms = float(quantized)
            self.clock_page = int(round(ticks)) // STREAM_TIME_DELTA_MAX_TICKS
            self.completed_time_ms = None
            self.completed_types.clear()

    def allowed_note_types(self, column, time_ms):
        """Finite events per column/tick, allowing a release followed by a new head."""
        event_time = int(round(time_ms))
        inside = self.hole_start_ms < event_time < self.hole_end_ms
        boundary = not inside and event_time == int(round(self.hole_end_ms)) and event_time <= self.hole_end_ms
        used = self.completed_types.get(column, set()) if event_time == self.completed_time_ms else set()
        if column in self.active_holds:
            if event_time <= int(round(self.active_holds[column])):
                return set()
            kinds = {ET.HOLD_NOTE_END} if inside or boundary else set()
            if inside:
                kinds.add(ET.HOLD_NOTE_SUSTAIN)
            return kinds - used
        if inside and not used.intersection({ET.CIRCLE, ET.HOLD_NOTE}):
            return ({ET.CIRCLE} if self.contract_version >= 2 and time_ms >= self.terminal_time_ms - 1e-4
                    else {ET.CIRCLE, ET.HOLD_NOTE})
        return set()

    def allowed_attributes(self):
        kinds = self.allowed_note_types(self.current_column, self.cursor_ms)
        if not kinds.intersection({ET.CIRCLE, ET.HOLD_NOTE}):
            return set()
        result = {ET.VOLUME} - self.attributes
        if not self.attributes:
            result.add(ET.HITSOUND)
        return result

    def push(self, token_id: int) -> list[Event]:
        """Consume one token and return its complete absolute-time event group."""
        if getattr(self.tokenizer, "fim_protocol_version", 0) < 6:
            raise ValueError("continuous stream tokens require FIM protocol 6")
        if self.ended:
            raise ValueError("token appeared after END_HOLE")
        token_id = int(token_id)
        if self.tokenizer.stream_time_delta_start <= token_id < self.tokenizer.end_hole_id:
            if self.phase not in ("delta", "after_delta"):
                raise ValueError("time delta appeared inside an event group")
            if (self.contract_version >= 3 and self.phase == 'after_delta'
                    and self.last_delta_ticks != STREAM_TIME_DELTA_MAX_TICKS):
                raise ValueError('absolute time must be followed by an event or END_HOLE')
            self.last_delta_ticks = token_id - self.tokenizer.stream_time_delta_start
            if self.contract_version >= 3:
                cursor_ticks = int(round((self.cursor_ms - self.hole_start_ms) / STREAM_TIME_TICK_MS))
                if self.last_delta_ticks == STREAM_TIME_DELTA_MAX_TICKS:
                    self.clock_page += 1
                    target_ticks = self.clock_page * STREAM_TIME_DELTA_MAX_TICKS
                else:
                    target_ticks = self.clock_page * STREAM_TIME_DELTA_MAX_TICKS + self.last_delta_ticks
                if target_ticks < cursor_ticks + self.pending_ticks:
                    raise ValueError('absolute page time moved backwards')
                if target_ticks > terminal_ticks(self.hole_start_ms, self.hole_end_ms):
                    raise ValueError('absolute page time exceeds hole end')
                self.pending_ticks = target_ticks - cursor_ticks
            else:
                self.pending_ticks += self.last_delta_ticks
            self.has_pending_delta = True
            self.phase = "after_delta"
            return []
        if token_id == self.tokenizer.end_hole_id:
            if self.phase in ("after_column", "after_attributes", "after_snapping"):
                raise ValueError("END_HOLE cannot close an incomplete event group")
            if not self.can_end():
                raise ValueError("END_HOLE requires the terminal hole clock")
            if self.has_pending_delta:
                self._commit_delta()
            self.ended = True
            self.last_delta_ticks = None
            return []

        if (self.contract_version >= 3 and self.phase == 'after_delta'
                and self.last_delta_ticks == STREAM_TIME_DELTA_MAX_TICKS):
            raise ValueError('clock page marker requires an absolute offset before an event')
        try:
            event = self.tokenizer.decode(token_id)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"token id {token_id} is not a P6 event") from exc
        self.last_delta_ticks = None

        if event.type == ET.SNAPPING:
            if self.phase != "after_delta":
                raise ValueError("SNAPPING must follow a P6 time delta")
            self._commit_delta()
            event_time = int(round(self.cursor_ms))
            inside = self.hole_start_ms < event_time < self.hole_end_ms
            at_boundary = (not inside and event_time == int(round(self.hole_end_ms))
                           and event_time <= self.hole_end_ms)
            if not inside and not (at_boundary and self.active_holds):
                raise ValueError("SNAPPING is outside the hole")
            self.current_group = [Event(ET.TIME_SHIFT, int(round(self.cursor_ms))), event]
            self.phase = "after_snapping"
            return []

        if event.type == ET.MANIA_COLUMN:
            if self.phase not in ("after_delta", "after_snapping"):
                raise ValueError("MANIA_COLUMN must follow a P6 time delta and optional SNAPPING")
            snapped = self.phase == "after_snapping"
            if not snapped:
                self._commit_delta()
            event_time = int(round(self.cursor_ms))
            inside = self.hole_start_ms < event_time < self.hole_end_ms
            at_boundary = (not inside and event_time == int(round(self.hole_end_ms))
                           and event_time <= self.hole_end_ms)
            if not inside and not (at_boundary and event.value in self.active_holds):
                raise ValueError("stream note is outside the hole")
            if at_boundary and event.value not in self.active_holds:
                raise ValueError("only an active hold may release at the hole boundary")
            if not 0 <= event.value < 4:
                raise ValueError("invalid mania column")
            if not self.allowed_note_types(event.value, self.cursor_ms):
                raise ValueError("duplicate or non-progressing column event at this time")
            self.current_column = event.value
            self.attributes.clear()
            if not snapped:
                self.current_group = [Event(ET.TIME_SHIFT, int(round(self.cursor_ms)))]
            self.current_group.append(event)
            self.phase = "after_column"
            return []

        if self.phase not in ("after_column", "after_attributes"):
            raise ValueError("P6 note event is missing column context")
        if event.type not in (ET.HITSOUND, ET.VOLUME, ET.CIRCLE, ET.HOLD_NOTE,
                              ET.HOLD_NOTE_END, ET.HOLD_NOTE_SUSTAIN):
            raise ValueError(f"unsupported P6 target event: {event.type}")
        if event.type in (ET.HITSOUND, ET.VOLUME):
            if event.type not in self.allowed_attributes():
                raise ValueError("duplicate or out-of-order note attribute")
        elif event.type not in self.allowed_note_types(self.current_column, self.cursor_ms):
            raise ValueError("duplicate or invalid note event at this time")

        self.current_group.append(event)
        if event.type in (ET.HITSOUND, ET.VOLUME):
            self.attributes.add(event.type)
            self.phase = "after_attributes"
            return []
        event_time = int(round(self.cursor_ms))
        if self.completed_time_ms != event_time:
            self.completed_types.clear()
            self.completed_time_ms = event_time
        self.completed_types.setdefault(self.current_column, set()).add(event.type)
        if event.type == ET.HOLD_NOTE:
            self.active_holds[self.current_column] = self.cursor_ms
        elif event.type == ET.HOLD_NOTE_END:
            self.active_holds.pop(self.current_column, None)
        group = self.current_group
        self.current_group = []
        self.current_column = None
        self.phase = "delta"
        self.group_count += 1
        return group

    def close_open_holds(self) -> list[list[Event]]:
        boundary = int(round(self.hole_end_ms))
        groups = [[Event(ET.TIME_SHIFT, boundary), Event(ET.MANIA_COLUMN, column),
                   Event(ET.HOLD_NOTE_END)] for column in sorted(self.active_holds)]
        self.active_holds.clear()
        return groups



"""Shared grammar constraints for P6/P7 stream training and inference."""
import math

import torch
from transformers import LogitsProcessor

from ..event import EventType as ET
from .fim_stream import STREAM_TIME_DELTA_MAX_TICKS, STREAM_TIME_TICK_MS
from .fim_stream_state import StreamState


class FIMStreamLogitsProcessor(LogitsProcessor):
    """Restrict continuous decoding to clock, column and time-first note events."""

    def __init__(self, tokenizer, hole: tuple[float, float], prompt_length: int,
                 initial_history_tokens=(), initial_history_start_ms=None,
                 initial_time_ms=None, contract_version=1):
        self.tokenizer = tokenizer
        self.hole_start_ms, self.hole_end_ms = map(float, hole)
        self.prompt_length = int(prompt_length)
        self.initial_history_tokens = tuple(int(token) for token in initial_history_tokens)
        self.initial_history_start_ms = initial_history_start_ms
        self.initial_time_ms = initial_time_ms
        self.contract_version = int(contract_version)
        self.state = self._restore_state()
        self.seen_length = self.prompt_length

    def _restore_state(self):
        state = StreamState(self.tokenizer, self.hole_start_ms, self.hole_end_ms,
                            contract_version=self.contract_version)
        if self.initial_history_start_ms is not None:
            state.advance_to(float(self.initial_history_start_ms))
        for token in self.initial_history_tokens:
            state.push(token)
        if self.initial_time_ms is not None:
            state.advance_to(float(self.initial_time_ms))
        return state

    def _event_ids(self, event_type):
        start = self.tokenizer.event_start.get(event_type)
        end = self.tokenizer.event_end.get(event_type)
        return range(start, end) if start is not None and end is not None else ()

    def clock_token_bounds(self, columns=None):
        """Shared C3 clock candidates: [low, high) offsets and an optional page ID."""
        tok, state = self.tokenizer, self.state
        if (self.contract_version < 3 or state.phase not in ('delta','after_delta')
                or (state.phase == 'after_delta' and state.last_delta_ticks != STREAM_TIME_DELTA_MAX_TICKS)):
            return None
        candidate = state.cursor_ms + state.pending_ticks * STREAM_TIME_TICK_MS
        if columns is None:
            columns = [column for column in range(4) if state.allowed_note_types(column,candidate)]
        page_ticks = state.clock_page * STREAM_TIME_DELTA_MAX_TICKS
        current = int(round((candidate-state.hole_start_ms)/STREAM_TIME_TICK_MS))
        terminal = int(round((state.terminal_time_ms-state.hole_start_ms)/STREAM_TIME_TICK_MS))
        first = max(0,current-page_ticks)
        if not columns and current < terminal:
            first += 1
        last = min(STREAM_TIME_DELTA_MAX_TICKS-1,terminal-page_ticks)
        marker = (tok.stream_time_delta_start+STREAM_TIME_DELTA_MAX_TICKS
                  if page_ticks+STREAM_TIME_DELTA_MAX_TICKS <= terminal else None)
        return tok.stream_time_delta_start+first,tok.stream_time_delta_start+last+1,marker

    def _allowed(self):
        tok, state = self.tokenizer, self.state
        allowed = {tok.end_hole_id} if state.can_end() else set()
        remaining = max(0, int(math.floor((
            state.hole_end_ms - state.cursor_ms
            - state.pending_ticks * STREAM_TIME_TICK_MS
        ) / STREAM_TIME_TICK_MS)))
        max_delta = min(STREAM_TIME_DELTA_MAX_TICKS, remaining)
        candidate = state.cursor_ms + state.pending_ticks * STREAM_TIME_TICK_MS
        columns = [column for column in range(4)
                   if state.allowed_note_types(column, candidate)]
        if state.phase in ("delta", "after_delta"):
            if self.contract_version >= 3:
                bounds = self.clock_token_bounds(columns)
                if bounds is not None:
                    low,high,marker = bounds
                    allowed.update(range(low,high))
                    if marker is not None:
                        allowed.add(marker)
                # A page marker only changes the time address; the next token
                # must be an absolute offset (or END at the terminal page).
                if state.phase == 'after_delta' and state.last_delta_ticks != STREAM_TIME_DELTA_MAX_TICKS and columns:
                    allowed.update(self._event_ids(ET.SNAPPING))
                    allowed.update(tok.event_start[ET.MANIA_COLUMN] + column for column in columns)
                return allowed
            # A zero-time delta is useful only when a legal event can follow
            # at the current cursor (for example, another column in a chord).
            # At the hole boundary new heads are excluded, so advance first.
            minimum = 0 if columns else 1
            allowed.update(tok.stream_time_delta_start + ticks
                           for ticks in range(minimum, max_delta + 1))
            if state.phase == "after_delta":
                if (state.last_delta_ticks is not None
                        and state.last_delta_ticks < STREAM_TIME_DELTA_MAX_TICKS):
                    allowed.difference_update(range(tok.stream_time_delta_start, tok.end_hole_id))
                if columns:
                    allowed.update(self._event_ids(ET.SNAPPING))
                    allowed.update(tok.event_start[ET.MANIA_COLUMN] + column for column in columns)
        elif state.phase == "after_snapping":
            allowed.update(tok.event_start[ET.MANIA_COLUMN] + column for column in columns)
        elif state.phase in ("after_column", "after_attributes"):
            for kind in (state.allowed_note_types(state.current_column, state.cursor_ms)
                         | state.allowed_attributes()):
                allowed.update(self._event_ids(kind))
        if state.phase in ("after_column", "after_attributes", "after_snapping"):
            allowed.discard(tok.end_hole_id)
        return allowed

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        if input_ids.shape[0] != 1:
            raise ValueError("P6/P7 continuous generation currently requires batch size 1")
        length = input_ids.shape[1]
        if length < self.seen_length:
            self.state = self._restore_state()
            self.seen_length = self.prompt_length
        if length > self.seen_length:
            for token in input_ids[0, self.seen_length:length].tolist():
                self.state.push(token)
            self.seen_length = length

        allowed = self._allowed()
        indices = [token for token in allowed if 0 <= token < scores.shape[-1]]
        if not indices:
            raise ValueError("stream grammar tokens exceed the model output vocabulary")
        mask = torch.ones_like(scores, dtype=torch.bool)
        mask[:, indices] = False
        return scores.masked_fill(mask, -torch.inf)

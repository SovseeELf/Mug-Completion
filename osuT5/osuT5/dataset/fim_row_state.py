"""Shared physical frontier and prefix contract for P10 training/inference."""
from dataclasses import dataclass, field

from .fim_utils import event_groups, flatten_groups
from ..event import Event, EventType as ET


def prefix_events(cursor_ms, confirmed_row, active_before_row):
    carry = [event for column in sorted(active_before_row) for event in (
        Event(ET.TIME_SHIFT, int(round(cursor_ms))), Event(ET.MANIA_COLUMN, column),
        Event(ET.HOLD_NOTE_SUSTAIN),
    )]
    return carry + list(confirmed_row)


def decode_committed_row(tokenizer, tokens, origin_ms):
    events = []
    for token in tokens:
        event = tokenizer.decode(int(token))
        if event.type == ET.TIME_SHIFT:
            event = Event(ET.TIME_SHIFT, int(round(origin_ms + event.value * 10)))
        events.append(event)
    groups = list(event_groups(events))
    if not groups or flatten_groups(groups) != events:
        raise ValueError('P10 cannot commit a partial or empty time row')
    if len({group.time for group in groups}) != 1:
        raise ValueError('P10 may only commit one complete time row per rebase')
    return events, groups[0].time


@dataclass
class RollingRowState:
    cursor_ms: float
    events: list = field(default_factory=list)
    confirmed_row: list = field(default_factory=list)
    active_holds: dict = field(default_factory=dict)
    active_before_row: dict = field(default_factory=dict)
    rows: int = 0
    clock_only: bool = False

    def commit(self, events, row_time):
        if row_time < self.cursor_ms or (row_time == self.cursor_ms and not self.clock_only):
            raise ValueError('P10 row failed to advance the generation frontier')
        groups = list(event_groups(events))
        if not groups or flatten_groups(groups) != list(events) or any(g.time != row_time for g in groups):
            raise ValueError('P10 cannot commit a partial or mixed-time row')
        active = dict(self.active_holds)
        heads = set()
        for group in groups:
            if group.kind == ET.HOLD_NOTE_END:
                if group.column not in active or active[group.column] >= row_time:
                    raise ValueError('P10 released a missing or zero-length hold')
                active.pop(group.column)
            elif group.kind in (ET.CIRCLE, ET.HOLD_NOTE):
                if group.column in active or group.column in heads:
                    raise ValueError('P10 generated a duplicate head or head in an occupied column')
                heads.add(group.column)
                if group.kind == ET.HOLD_NOTE:
                    active[group.column] = row_time
            else:
                raise ValueError('P10 cannot commit a boundary declaration as a musical row')
        self.active_before_row = dict(self.active_holds)
        self.active_holds = active
        self.cursor_ms = row_time
        self.confirmed_row = list(events)
        self.events.extend(events)
        self.rows += 1
        self.clock_only = False

    def advance_empty(self, window_end):
        if window_end <= self.cursor_ms:
            raise ValueError('P10 empty window did not advance')
        self.cursor_ms = window_end
        self.confirmed_row = []
        self.active_before_row = dict(self.active_holds)
        self.clock_only = True

    def finish(self, hole_end):
        for column in sorted(self.active_holds):
            self.events.extend((Event(ET.TIME_SHIFT, int(round(hole_end))),
                                Event(ET.MANIA_COLUMN, column), Event(ET.HOLD_NOTE_END)))
        self.active_holds.clear()

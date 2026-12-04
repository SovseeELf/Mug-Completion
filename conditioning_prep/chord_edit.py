"""Exact old-chart rows, legal deletion slots, and source-aligned guide features."""
from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
import math
import re

import numpy as np

from make_filled_visualizer import parse_timing_points
from webui_refinement import EditNote, _parse


CONTEXT = 8  # event rows on each side, including releases
GUIDE_DIM = 26


@dataclass(frozen=True)
class Timing:
    offsets: tuple
    beats: tuple
    meters: tuple

    def at(self, time):
        index = max(0, bisect_right(self.offsets, time) - 1)
        return self.offsets[index], self.beats[index], self.meters[index]

    @classmethod
    def from_osu(cls, path):
        points = parse_timing_points(Path(path))
        if not points:
            raise ValueError("Missing timing grid")
        return cls(tuple(p['offset_ms'] for p in points), tuple(p['beat_length_ms'] for p in points),
                   tuple(p['meter'] for p in points))


class SourceRows:
    def __init__(self, notes, timing):
        self.timing = timing
        self.notes = tuple(sorted(notes, key=lambda n: (n.start, n.lane)))
        self.heads = {}
        self.holds = [[], [], [], []]
        last_end = [-1] * 4
        for note in self.notes:
            if last_end[note.lane] >= note.start:
                raise ValueError("Source contains overlapping objects in one lane")
            last_end[note.lane] = note.end
            self.heads.setdefault(note.start, {})[note.lane] = note
            if note.hold:
                self.holds[note.lane].append(note)
        self.onsets = sorted(self.heads)
        self.hold_starts = [[n.start for n in group] for group in self.holds]
        self.times = sorted(set(self.heads).union(n.end for n in self.notes if n.hold))
        self.index = {t: i for i, t in enumerate(self.times)}

    @classmethod
    def from_osu(cls, path):
        path = Path(path)
        text = path.read_text(encoding='utf-8-sig')
        if not re.search(r'(?mi)^\s*Mode\s*:\s*3\s*$', text) or not re.search(r'(?mi)^\s*CircleSize\s*:\s*4(?:\.0+)?\s*$', text):
            raise ValueError("This editor requires osu!mania 4K")
        return cls(_parse(text)[-1], Timing.from_osu(path))

    def holding(self, time, lane):
        i = bisect_right(self.hold_starts[lane], time) - 1
        if i >= 0 and self.holds[lane][i].end >= time:
            return self.holds[lane][i]
        return None

    def runs(self, widths=(3,), regions=None):
        """Only successive onset rows within one beat and 500 ms form a run."""
        if regions is None:
            regions = [(0, self.onsets[-1] + 1)] if self.onsets else []
        for start, end in regions:
            run = []
            for t in self.onsets[bisect_left(self.onsets, start):bisect_left(self.onsets, end)]:
                allowed = len(self.heads[t]) in widths
                separated = bool(run) and t - run[-1] > min(500, self.timing.at(t)[1], self.timing.at(run[-1])[1])
                if separated or not allowed:
                    if len(run) >= 2:
                        yield run
                    run = []
                if allowed:
                    run.append(t)
            if len(run) >= 2:
                yield run

    def legal_actions(self, t):
        taps = [lane in self.heads[t] and not self.heads[t][lane].hold for lane in range(4)]
        return [True, *taps]  # KEEP or delete one of the visible tap objects

    def with_added_taps(self, pairs):
        extra = []
        for i, (t, lane) in enumerate(pairs):
            if lane in self.heads.get(t, {}) or self.holding(t, lane):
                raise ValueError("An added training note overlaps a source note")
            extra.append(EditNote(-1-i, lane, t, t, False, ''))
        return SourceRows((*self.notes, *extra), self.timing)

    @cached_property
    def guide(self):
        result = np.zeros((len(self.times), GUIDE_DIM), np.float32)
        for i, t in enumerate(self.times):
            for lane, note in self.heads.get(t, {}).items():
                result[i, (4 if note.hold else 0) + lane] = 1
            for lane in range(4):
                hold = self.holding(t, lane)
                if hold is not None:
                    result[i, 8 + lane] = float(t == hold.end)
                    result[i, 12 + lane] = float(t < hold.end)
                    result[i, 16 + lane] = math.log1p(max(0, hold.end - t) / 100)
            prev = t - self.times[i-1] if i else 0
            after = self.times[i+1] - t if i+1 < len(self.times) else 0
            offset, beat, meter = self.timing.at(t)
            phase = 2 * math.pi * (t - offset) / beat
            result[i, 20:26] = (math.log1p(prev / 50), math.log1p(after / 50),
                               math.sin(phase), math.cos(phase), math.cos(phase / max(1, meter)), 1.0)
        return result

    def guide_window(self, t):
        i = self.index[t]
        left, right = max(0, i-CONTEXT), min(len(self.times), i+CONTEXT+1)
        out = np.zeros((2*CONTEXT+1, GUIDE_DIM), np.float32)
        shift = CONTEXT - (i-left)
        out[shift:shift+right-left] = self.guide[left:right]
        return out

    def chart_frames(self, start_ms, frame_ms, count):
        """Native P6 ordering: taps, hold heads, real releases and occupied lanes."""
        values = np.zeros((count, 16), np.float32)
        end = start_ms + count * frame_ms
        for t in self.onsets[bisect_left(self.onsets, start_ms):bisect_left(self.onsets, end)]:
            index = int((t-start_ms) / frame_ms)
            for lane, note in self.heads[t].items():
                values[index, lane + 4*int(note.hold)] = 1
        for lane, group in enumerate(self.holds):
            first = max(0, bisect_right(self.hold_starts[lane], start_ms)-1)
            for hold in group[first:]:
                if hold.start >= end:
                    break
                if start_ms <= hold.end < end:
                    values[int((hold.end-start_ms)/frame_ms), 8+lane] = 1
                left = max(0, math.ceil((hold.start-start_ms) / frame_ms))
                right = min(count, math.ceil((hold.end-start_ms) / frame_ms))
                if left < right:
                    values[left:right, 12+lane] = 1
        return values

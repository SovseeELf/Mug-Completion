"""Head-to-head spacing at the seam between generated and retained 4K notes."""
from bisect import bisect_left, bisect_right


LOCAL_RADIUS_MS = 15_000
FALLBACK_HEAD_GAP_MS = 20


class BoundaryHeads:
    def __init__(self, heads, regions_by_lane):
        self.lanes = [[] for _ in range(4)]
        for lane, time in heads:
            self.lanes[lane].append(time)
        self.gaps = []
        self.thresholds = {}
        for lane, regions in enumerate(regions_by_lane):
            times = self.lanes[lane] = sorted(set(self.lanes[lane]))
            regions = sorted(regions)
            index = 0
            gaps = []
            for first, second in zip(times, times[1:]):
                while index < len(regions) and regions[index][1] <= first:
                    index += 1
                # Missing heads in an edit region would inflate this interval.
                spans_unknown = index < len(regions) and regions[index][0] < second
                gaps.append(None if spans_unknown else second - first)
            self.gaps.append(gaps)

    def threshold(self, lane, edge):
        key = (lane, edge)
        if key not in self.thresholds:
            times = self.lanes[lane]
            begin = bisect_left(times, edge - LOCAL_RADIUS_MS)
            stop = bisect_right(times, edge + LOCAL_RADIUS_MS)
            gaps = self.gaps[lane][begin:max(begin, stop - 1)]
            shortest = min((gap for gap in gaps if gap is not None), default=None)
            self.thresholds[key] = shortest * 2 / 3 if shortest is not None else FALLBACK_HEAD_GAP_MS
        return self.thresholds[key]

    def too_close(self, lane, time, left, right):
        times = self.lanes[lane]
        left_gap = self.threshold(lane, left)
        if time - left < left_gap:
            i = bisect_right(times, left) - 1
            if i >= 0 and time - times[i] < left_gap:
                return True
        right_gap = self.threshold(lane, right)
        if right - time < right_gap:
            i = bisect_left(times, right)
            if i < len(times) and times[i] - time < right_gap:
                return True
        return False


def detect_regions(notes, timeline_ms, threshold):
    """Empty half-open regions exclude the last occupied millisecond."""
    result = []
    cursor = 0
    for note in sorted(notes, key=lambda n: n.start_ms):
        if note.start_ms - cursor > threshold:
            result.append([cursor, note.start_ms])
        cursor = max(cursor, note.end_ms + 1)
    if timeline_ms - cursor > threshold:
        result.append([cursor, timeline_ms])
    return result

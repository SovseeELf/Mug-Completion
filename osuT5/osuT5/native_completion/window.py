"""Shared native ownership clock, supplied to both supervision and generation."""

def responsibility(clocks, index, hole, lookahead_ms):
    start, end = hole
    origin = int(clocks[index])
    cutoff_ms = int(lookahead_ms / 10) * 10
    left = max(start, origin, int(clocks[index - 1]) + cutoff_ms if index else start)
    right = end if index == len(clocks) - 1 else min(end, origin + cutoff_ms)
    return left, right


def owned_window_indices(clocks, hole, lookahead_ms):
    """Select by the exact quantized ownership used by NativeCompletionExamples.

    Audio overlap alone can admit an empty first/last responsibility interval.
    Preserve original clock indices because responsibility uses the prior clock.
    """
    selected = []
    for index in range(len(clocks)):
        left, right = responsibility(clocks, index, hole, lookahead_ms)
        if left < right:
            selected.append(index)
    return selected

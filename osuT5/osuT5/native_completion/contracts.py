"""P6 request identity and half-open ownership on the native audio clock."""

from dataclasses import dataclass
from math import isfinite

from ..p11.contracts import NoteObject

ARCHITECTURE_ID = "p6_frozen_native_v1"


@dataclass(frozen=True)
class CompletionRequest:
    audio_sha256: str
    chart_sha256: str
    duration_ms: float
    holes: tuple[tuple[int, int], ...]
    original: tuple[NoteObject, ...]
    text: str | None = None

    def __post_init__(self):
        if not isfinite(self.duration_ms) or self.duration_ms <= 0:
            raise ValueError("P6 requires a finite positive audio duration")
        previous_end = 0
        for start, end in self.holes:
            if type(start) is not int or type(end) is not int or not previous_end <= start < end <= self.duration_ms:
                raise ValueError("P6 requires sorted, non-overlapping, in-audio millisecond ranges")
            previous_end = end
        if any(self.owns(note.start_ms) for note in self.original):
            raise ValueError("Target heads must be removed before constructing a P6 request")

    def owns(self, onset_ms):
        return any(start <= onset_ms < end for start, end in self.holes)

    @property
    def reference_key(self):
        return self.audio_sha256, self.chart_sha256, self.holes


@dataclass(frozen=True)
class BoundaryMemory:
    """Only the original chart is trusted for style. History has a separate role."""

    origin_ms: int
    previous_original: tuple[NoteObject, ...]
    following_original: tuple[NoteObject, ...]
    generated_history: tuple[NoteObject, ...]
    active_original: tuple[NoteObject, ...]


def boundary_at(request, origin_ms, history, *, lookback_ms, lookahead_ms):
    if min(lookback_ms, lookahead_ms) < 0 or not 0 <= origin_ms <= request.duration_ms:
        raise ValueError("Invalid P6 boundary window")
    if any(note.start_ms >= origin_ms or not request.owns(note.start_ms) for note in history):
        raise ValueError("Generated history must precede the window and belong to an edit range")
    left = origin_ms - lookback_ms
    right = origin_ms + lookahead_ms
    return BoundaryMemory(
        origin_ms,
        tuple(n for n in request.original if left <= n.start_ms < origin_ms),
        tuple(n for n in request.original if origin_ms <= n.start_ms < right),
        tuple(n for n in history if n.start_ms >= left or n.end_ms >= origin_ms),
        tuple(n for n in request.original if n.kind == "hold" and n.start_ms < origin_ms <= n.end_ms),
    )

"""Find the still-unoccupied, audible tail of a completed edit region."""
import math

import numpy as np


def audible_tail(notes, region, wave, sample_rate, peak, threshold_ms):
    start, end = region
    occupied_end = max((n.end for n in notes if n.start < end and n.end >= start), default=None)
    # Entirely empty regions belong to the explicit extra-fill operation.
    if occupied_end is None or peak <= 0:
        return None
    left = occupied_end + 1
    if end-left <= threshold_ms:
        return None
    first = math.ceil(left*sample_rate/1000)
    clip = wave[first:math.ceil(end*sample_rate/1000)]
    if not len(clip):
        return None
    # Ignore near-silence at the edges. Use 100 ms RMS relative to song peak
    # so the result works with normalized and unnormalized waveforms alike.
    block = max(1,round(sample_rate*.1))
    offsets = np.arange(0,len(clip),block)
    power = np.add.reduceat(np.square(clip,dtype=np.float64),offsets) / np.minimum(block,len(clip)-offsets)
    active = offsets[power > peak**2 * 10**(-55/10)]
    if not len(active):
        return None
    left = max(left,math.ceil((first+int(active[0]))*1000/sample_rate))
    right = min(end,math.ceil((first+int(active[-1])+block)*1000/sample_rate))
    return (left,right) if right-left > threshold_ms else None

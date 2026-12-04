"""Time-budgeted P6 holes around one main visible section and optional smaller islands."""
import math


def _parts(total, count, rng):
    if count == 1:
        return [total]
    # Leave enough space between boundaries for musically useful spans.
    minimum = min(1000, total // (2 * count))
    extra = total - count * minimum
    cuts = sorted([0, extra, *(rng.randint(0, extra) for _ in range(count-1))])
    return [minimum + b-a for a,b in zip(cuts,cuts[1:])]


def time_holes(duration, notes, local_scores, rng, *, revision=1):
    end = int(duration)
    if end < 10000:
        raise ValueError("Time-mask training expects at least ten seconds of audio")
    if revision == 1:
        low, split, high, upper_probability = .60, .90, .975, .8
    elif revision == 2:
        # Lower band mean = .50, upper band mean = .80. Their 1:2 mix averages .70.
        low, split, high, upper_probability = .30, .70, .90, 2/3
    else:
        raise ValueError(f"Unknown time mask revision: {revision}")
    ratio = rng.uniform(split,high) if rng.random()<upper_probability else rng.uniform(low,split)
    hidden = min(math.floor(duration*high),max(math.ceil(duration*low),round(duration*ratio)))
    visible = end-hidden
    onsets = sorted({n.start_ms for n in notes if 0<=n.start_ms<end})
    if not onsets:
        raise ValueError("No in-audio note can anchor the visible chart")
    anchor = rng.choice(onsets)
    if local_scores and rng.random()<.75:
        candidates = [anchor,*rng.choices(onsets,k=7)]
        anchor = max(candidates,key=lambda t:local_scores[min(len(local_scores)-1,t//2048)])
    islands = rng.choices((1,2,3),weights=(6,3,1))[0]
    if islands == 1:
        visible_sizes = [visible]
    else:
        main = round(visible*rng.uniform(.6,.8))
        visible_sizes = [main,*_parts(visible-main,islands-1,rng)]
    hidden_sizes = _parts(hidden,islands,rng)
    # Rotate alternating spans on the song clock; the anchor lies in the main island.
    pos = anchor-rng.randrange(visible_sizes[0])
    holes = []
    for observed,gap in zip(visible_sizes,hidden_sizes):
        pos = (pos+observed)%end
        right = pos+gap
        holes.append((pos,min(right,end)))
        if right>end:
            holes.append((0,right-end))
        pos = right%end
    return tuple(sorted(holes))

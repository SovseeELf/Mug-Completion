"""Head-owned editing of completed charts; immutable incoming holds and versions."""
from bisect import bisect_left
from dataclasses import dataclass
from functools import cached_property
from hashlib import sha256
import math
from pathlib import Path
from osuT5.osuT5.boundary_heads import BoundaryHeads


@dataclass(frozen=True)
class EditNote:
    index: int
    lane: int
    start: int
    end: int
    hold: bool
    raw: str


@dataclass(frozen=True)
class RefinementPlan:
    source_path: str
    source_hash: str
    regions: tuple
    source_text: str
    lines: tuple
    hit_start: int
    hit_end: int
    notes: tuple
    editable: tuple
    retained: tuple
    pattern_original: frozenset = frozenset()

    @cached_property
    def boundary_heads(self):
        return BoundaryHeads(((n.lane, n.start) for n in self.retained), [self.regions] * 4)

    @property
    def protected_holds(self):
        return tuple(n for n in self.retained if n.hold and any(
            n.start < a <= n.end for a, _ in self.regions))


def normalize_regions(regions, duration_ms):
    if not isinstance(regions, (list, tuple)) or not regions:
        raise ValueError('请选择至少一个微调区域。')
    result = []
    for region in regions:
        if not isinstance(region, (list, tuple)) or len(region) != 2:
            raise ValueError('微调区域必须是一对毫秒时间。')
        a, b = region
        if any(isinstance(v, bool) or not isinstance(v, (int, float))
               or not math.isfinite(v) or int(v) != v for v in (a, b)):
            raise ValueError('微调时间必须为有限整数毫秒。')
        a, b = int(a), int(b)
        if not 0 <= a < b <= duration_ms:
            raise ValueError('微调区域必须位于谱面时长内，且终点晚于起点。')
        result.append((a, b))
    merged = []
    for a, b in sorted(result):
        if merged and a <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(b, merged[-1][1]))
        else:
            merged.append((a, b))
    return tuple(merged)


def _parse(text):
    lines = tuple(text.splitlines(keepends=True))
    first = next((i + 1 for i, s in enumerate(lines)
                  if s.strip().lower() == '[hitobjects]'), None)
    if first is None:
        raise ValueError('谱面缺少 HitObjects。')
    last = next((i for i in range(first, len(lines))
                 if lines[i].strip().startswith('[')), len(lines))
    notes = []
    for index in range(first, last):
        raw = lines[index]
        if not raw.strip() or raw.lstrip().startswith('//'):
            continue
        fields = raw.strip().split(',')
        try:
            x, start, flags = int(fields[0]), int(fields[2]), int(fields[3])
            hold = bool(flags & 128)
            if not (hold or flags & 1) or flags & (2 | 8) or (hold and flags & 1) or not 0 <= x <= 512:
                raise ValueError
            end = int(fields[5].split(':')[0]) if hold else start
            if start < 0 or (hold and end <= start):
                raise ValueError
        except (ValueError, IndexError) as exc:
            raise ValueError('谱面含无法微调的音符对象。') from exc
        notes.append(EditNote(index, min(3, x * 4 // 512), start, end, hold, raw))
    return lines, first, last, tuple(notes)


def build_refinement_plan(source_path, regions, duration_ms):
    path = Path(source_path).resolve()
    data = path.read_bytes()
    text = data.decode('utf-8-sig')
    lines, first, last, notes = _parse(text)
    regions = normalize_regions(regions, duration_ms)
    editable = tuple(n for n in notes if any(a <= n.start < b for a, b in regions))
    edited = {n.index for n in editable}
    return RefinementPlan(str(path), sha256(data).hexdigest(), regions, text, lines,
                          first, last, notes, editable,
                          tuple(n for n in notes if n.index not in edited))


def materialize_refinement_input(plan, destination):
    removed = {n.index for n in plan.editable}
    text = ''.join(s for i, s in enumerate(plan.lines) if i not in removed)
    path = Path(destination)
    path.write_bytes(text.encode('utf-8'))
    return path


def original_pattern_keys(source_path, edited_regions):
    """Only retained objects from the initial upload can serve as pattern examples."""
    _, _, _, notes = _parse(Path(source_path).read_text(encoding='utf-8-sig'))
    return frozenset((note.start, note.end, note.lane, note.hold) for note in notes
                     if not any(start <= note.start < end for start, end in edited_regions))


def _collides(note, existing):
    pos = bisect_left([n.start for n in existing], note.start)
    return any(max(note.start, n.start) <= min(note.end, n.end)
               for n in existing[max(0, pos - 1):pos + 1])


def merge_refinement_text(plan, candidate_text):
    """Keep every unselected head verbatim, including full incoming LN tails."""
    _, _, _, candidates = _parse(candidate_text)
    lanes = [sorted((n for n in plan.retained if n.lane == c), key=lambda n: n.start)
             for c in range(4)]
    # Validate the retained baseline too: never hide pre-existing occupancy damage.
    for lane in lanes:
        if any(a.end >= b.start for a, b in zip(lane, lane[1:])):
            raise ValueError('保留区域原本就有同列重叠，请先修正源谱。')
    accepted, rejected = [], {'outside': 0, 'conflict': 0, 'crossing_end': 0}
    for note in sorted(candidates, key=lambda n: (n.start, n.lane)):
        region = next(((a, b) for a, b in plan.regions if a <= note.start < b), None)
        if region is None:
            rejected['outside'] += 1
            continue
        if note.end > region[1]:
            rejected['crossing_end'] += 1
            continue
        lane = lanes[note.lane]
        if _collides(note, lane):
            rejected['conflict'] += 1
            continue
        if plan.boundary_heads.too_close(note.lane, note.start, *region):
            rejected['boundary_head_gap'] = rejected.get('boundary_head_gap', 0) + 1
            continue
        lane.insert(bisect_left([n.start for n in lane], note.start), note)
        accepted.append(note)
    newline = '\r\n' if '\r\n' in plan.source_text else '\n'
    body = sorted(plan.retained + tuple(accepted), key=lambda n: (n.start, n.lane))
    comments = [s for s in plan.lines[plan.hit_start:plan.hit_end]
                if not s.strip() or s.lstrip().startswith('//')]
    text = (''.join(plan.lines[:plan.hit_start])
            + ''.join(n.raw.rstrip('\r\n') + newline for n in body)
            + ''.join(comments) + ''.join(plan.lines[plan.hit_end:]))
    final = _parse(text)[3]
    from collections import Counter
    actual = Counter(n.raw.rstrip('\r\n') for n in final)
    expected = Counter(n.raw.rstrip('\r\n') for n in plan.retained)
    if any(actual[k] < count for k, count in expected.items()):
        raise ValueError('微调结果未能保留原区域音符。')
    report = dict(removed=len(plan.editable), added=len(accepted), retained=len(plan.retained),
                  protected_holds=len(plan.protected_holds), rejected=rejected,
                  regions=[list(r) for r in plan.regions], validated=True)
    return text, report


def merge_refinement_result(plan, candidate_path, destination):
    text, report = merge_refinement_text(plan, Path(candidate_path).read_text(encoding='utf-8-sig'))
    Path(destination).write_bytes(text.encode('utf-8'))
    return report


def filter_refinement_preview(plan, notes):
    """Only provisional editable heads; immutable source objects are added by the worker."""
    result = []
    for note in notes:
        start = int(note['t'])
        region = next(((a, b) for a, b in plan.regions if a <= start < b), None)
        if region is None:
            continue
        end = min(int(note.get('end', start)), region[1])
        lane = int(note['c'])
        if plan.boundary_heads.too_close(lane, start, *region):
            continue
        if any(n.lane == lane and max(start, n.start) <= min(end, n.end)
               for n in plan.retained):
            continue
        result.append(dict(note, end=end) if note.get('type') == 'hold' else dict(note))
    return result

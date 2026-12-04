"""A selection as a score, shared by free-text supervision and inference."""
from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from hashlib import sha256
import math
from pathlib import Path

import numpy as np

# These symbols describe a 4K score. There is no vocabulary of editing intents.
EMPTY, TAP, HEAD, TAIL = range(4)
GUIDE_SIZE = 30


def checked_instruction(value):
    if not isinstance(value, str) or not value.strip() or len(value.strip()) > 2000:
        raise ValueError('请输入本次选区的修改要求，最多 2000 个字符。')
    return value.strip()


def key(note):
    return note.start, note.lane, note.end


def _anchors(chart, a, b):
    left, right = max(0, a-500), b+500
    anchors = {left, right, a, b-1, b}
    anchors.update(chart.times[bisect_left(chart.times,left):bisect_right(chart.times,right)])
    # Use the old score, meter changes and regular coverage even during silence.
    cuts = [left, *(v for v in chart.timing.offsets if left < v < right), right]
    for lo,hi in zip(cuts,cuts[1:]):
        offset,beat,_ = chart.timing.at(lo)
        for division in (6,8):
            hop = max(8., beat/division)
            first = math.ceil((lo-offset)/hop)
            anchors.update(round(offset+i*hop) for i in range(first,math.ceil((hi-offset)/hop)))
    primary = sorted(anchors)
    for x,y in zip(primary,primary[1:]):
        n = math.ceil((y-x)/45)
        anchors.update(round(x+k*(y-x)/n) for k in range(1,n))
    for note in chart.notes:
        if a <= note.start < b and note.end > b:
            anchors.add(note.end)
    return np.array(sorted(anchors),dtype=np.int64)


@dataclass
class ScoreView:
    times: np.ndarray
    source: np.ndarray
    guide: np.ndarray
    legal: np.ndarray
    left: np.ndarray
    right: np.ndarray
    region: tuple

    @classmethod
    def build(cls, chart, region):
        a,b = region
        times = _anchors(chart,a,b)
        n = len(times)
        tags = np.zeros((n,4),np.int64)
        guide = np.zeros((n,GUIDE_SIZE),np.float32)
        legal = np.zeros((n,4,4),bool)
        legal[:,:,EMPTY] = True
        editable = (times>=a) & (times<b)
        legal[editable,:,TAP:TAIL+1] = True
        legal[times==b,:,TAIL] = True
        left = np.concatenate(([times[0]], (times[1:]+times[:-1])//2+1))
        right = np.concatenate(((times[1:]+times[:-1])//2, [times[-1]]))
        # An onset owned by this selection may keep its original outgoing tail.
        for note in chart.notes:
            if a<=note.start<b and note.end>b:
                legal[times==note.end,note.lane,TAIL] = True
            elif note.start<a<=note.end or note.start==b:
                legal[(times>=note.start)&(times<=note.end),note.lane,1:] = False
        last_time = int(times[0])
        for i,time in enumerate(times):
            t = int(time)
            for lane,note in chart.heads.get(t,{}).items():
                tags[i,lane] = HEAD if note.hold else TAP
            for lane in range(4):
                hold = chart.holding(t,lane)
                if hold:
                    if t==hold.end:
                        tags[i,lane]=TAIL
                    guide[i,12+lane] = float(t<hold.end)
                    guide[i,16+lane] = math.log1p((hold.end-t)/100)
                event=tags[i,lane]
                if event:
                    guide[i,4*(event-1)+lane]=1
            offset,beat,meter=chart.timing.at(t)
            phase=2*math.pi*(t-offset)/beat
            guide[i,20:] = (math.sin(phase),math.cos(phase),math.sin(2*phase),math.cos(2*phase),
                             math.cos(phase/max(1,meter)),math.log1p(beat/100),
                             math.log1p((t-last_time)/25),min(1.,max(0.,(t-a)/(b-a))),
                             float(editable[i]),float(t in chart.heads))
            last_time=t
        return cls(times,tags,guide,legal,left,right,(int(a),int(b)))

    def labels(self, chart):
        """Project target events only after the source time axis is fixed."""
        a,b=self.region
        labels=np.zeros_like(self.source)
        offsets=np.zeros(labels.shape,np.float32)
        for note in chart.notes:
            if not a<=note.start<b:
                continue
            events=[(note.start,HEAD),(note.end,TAIL)] if note.hold else [(note.start,TAP)]
            for t,tag in events:
                i=bisect_left(self.right,t)
                if (i>=len(self.times) or not self.left[i]<=t<=self.right[i]
                        or labels[i,note.lane]!=EMPTY or not self.legal[i,note.lane,tag]):
                    raise ValueError('Target events cannot share a lane/time cell or cross a protected boundary')
                center=int(self.times[i])
                span=self.right[i]-center if t>center else center-self.left[i]
                labels[i,note.lane]=tag
                offsets[i,note.lane]=(t-center)/max(1,span)
        return labels,offsets

    def objects(self, tags, offsets):
        a,b=self.region
        points=np.where(offsets>=0, self.times[:,None]+offsets*(self.right-self.times)[:,None],
                        self.times[:,None]+offsets*(self.times-self.left)[:,None])
        points=np.rint(points).astype(np.int64)
        active=[None]*4
        notes=[]
        for i,lane in zip(*np.nonzero(tags)):
            tag=int(tags[i,lane])
            if not self.legal[i,lane,tag]:
                raise ValueError('Predicted event outside selection ownership')
            t=int(points[i,lane])
            if self.times[i]>b:
                t=int(self.times[i])
            else:
                t=min(b if tag==TAIL else b-1,max(a,t))
            if tag in (HEAD,TAP) and active[lane] is None:
                if tag==HEAD:
                    active[lane]=t
                else:
                    notes.append((t,int(lane),t))
            elif tag==TAIL and active[lane] is not None and t>active[lane]:
                notes.append((active[lane],int(lane),t))
                active[lane]=None
            else:
                raise ValueError('Unplayable lane event sequence')
        if any(t is not None for t in active):
            raise ValueError('Unclosed hold in edited score')
        return sorted(notes)


def render_score(plan, predicted):
    """Apply the complete target score of every selection in one transaction."""
    raw=Path(plan.source_path).read_bytes()
    if sha256(raw).hexdigest()!=plan.source_hash:
        raise ValueError('编辑前谱面版本已改变。')
    old={key(n):n for n in plan.editable}
    new=set(predicted)
    if len(new)!=len(predicted) or any(not any(a<=t<b for a,b in plan.regions)
                                       or not 0<=lane<4 or end<t for t,lane,end in new):
        raise ValueError('Duplicate or out-of-selection predicted object')
    final=sorted([*new, *(key(n) for n in plan.retained)])
    last=[-1]*4
    for t,lane,end in final:
        if last[lane]>=t:
            raise ValueError('Edited score collides with another object in the same lane')
        last[lane]=end
    removed,added=sorted(old.keys()-new),sorted(new-old.keys())
    report=dict(regions=[list(r) for r in plan.regions], removed=len(removed),added=len(added),
                retained=len(plan.notes)-len(removed),protected_holds=len(plan.protected_holds),
                source_hash=plan.source_hash,removed_objects=removed,added_objects=added,validated=True)
    if not removed and not added:
        return raw,report
    raw_lines=raw.splitlines(keepends=True)
    removed_set=set(removed)
    surviving={key(n):raw_lines[n.index] for n in plan.notes if key(n) not in removed_set}
    newline=b'\r\n' if b'\r\n' in raw else b'\n'
    def line(obj):
        if obj in surviving:
            return surviving[obj]
        t,c,end=obj
        fields=f'{128*c+64},192,{t},128,0,{end}:0:0:0:0:' if end>t else f'{128*c+64},192,{t},1,0,0:0:0:0:'
        return fields.encode()+newline
    # Keep metadata, comments, hitsounds, and raw payloads of surviving objects.
    indices={n.index for n in plan.notes}
    middle=[raw_lines[i] for i in range(plan.hit_start,plan.hit_end) if i not in indices]
    lines=[*raw_lines[:plan.hit_start], *(line(k) for k in final), *middle, *raw_lines[plan.hit_end:]]
    return b''.join(v if i==len(lines)-1 or v.endswith((b'\r',b'\n')) else v+newline
                    for i,v in enumerate(lines)),report

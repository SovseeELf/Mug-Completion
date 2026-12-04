"""Complete original objects adjacent to one public hole; never generated history."""
import math
import torch
from .fim_utils import normalize_holes
from ..event import Event,EventType as ET

ANCHOR_DIMS={'anchor_event_ids':2,'anchor_times_ms':2,'anchor_roles':1,
             'anchor_object_mask':1,'anchor_hole_bounds_ms':1,'anchor_query_bounds_ms':1}


def unpack_anchor_context(packed):
    result={}
    for key,ndim in ANCHOR_DIMS.items():
        value=packed[key]
        if value.ndim==ndim+1 and value.shape[0]==1:value=value[0]
        if value.ndim!=ndim:raise ValueError('Anchor references support micro batch 1')
        result[key]=value
    return result


def build_anchor_context(known_objects,holes,hole_ms,tokenizer,pre_budget,suf_budget,
                         *,query_bounds_ms=None,max_objects=1024):
    holes=normalize_holes(holes);start,end=map(float,hole_ms)
    if not 0<=start<end:raise ValueError('Invalid anchor hole')
    left=max((b for a,b in holes if b<=start),default=0.)
    right=min((a for a,b in holes if a>=end),default=float('inf'))
    visible=[o for o in known_objects if not any(a<o.start<b for a,b in holes)]
    for o in visible:
        if (o.kind not in (ET.CIRCLE,ET.HOLD_NOTE) or not 0<=o.column<4
                or not math.isfinite(o.start+o.end) or not 0<=o.start<=o.end):
            raise ValueError('Invalid original anchor object')
    span=tokenizer.event_range[ET.TIME_SHIFT].max_value*10
    selected=[]
    for role,budget,objects in ((0,pre_budget,sorted((o for o in visible if left<=o.start<=start),key=lambda o:o.start,reverse=True)),
                                 (1,suf_budget,sorted((o for o in visible if end<=o.start<=right),key=lambda o:o.start))):
        size=0
        nearest=objects[0].start if objects else 0.
        for o in objects:
            cost=sum(len(g.events) for g in o.groups) or (6 if o.kind==ET.HOLD_NOTE else 3)
            if abs(o.start-nearest)>span or size+cost>budget:break
            selected.append((role,o));size+=cost
    selected.sort(key=lambda item:(item[0],item[1].start,item[1].column))
    if len(selected)>max_objects:raise ValueError('Anchor object capacity exceeded; no additional truncation')
    ids=[[tokenizer.encode(Event(o.kind,0)),tokenizer.encode(Event(ET.MANIA_COLUMN,o.column))] for _,o in selected]
    return dict(anchor_event_ids=torch.tensor(ids,dtype=torch.long).reshape(-1,2),
        anchor_times_ms=torch.tensor([[o.start,o.end] for _,o in selected],dtype=torch.float64).reshape(-1,2),
        anchor_roles=torch.tensor([role for role,_ in selected],dtype=torch.long),
        anchor_object_mask=torch.ones(len(selected),dtype=torch.bool),
        anchor_hole_bounds_ms=torch.tensor([start,end],dtype=torch.float64),
        anchor_query_bounds_ms=torch.tensor(query_bounds_ms or [start,min(end,start+16000.)],dtype=torch.float64))

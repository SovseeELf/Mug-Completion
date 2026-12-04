"""Difficulty edit records and shared, source-only conditioning features."""
from collections import Counter
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import subprocess

from webui_refinement import build_refinement_plan

ROOT=Path(__file__).resolve().parents[1]
EPS=.1


@dataclass(frozen=True)
class DifficultyEditSample:
    id: str
    source: str
    target: str
    audio: str
    region: tuple[int,int]
    source_score: float
    target_score: float
    delta: float
    source_features: tuple[float,...]
    kind: str
    song_group_id: str
    split: str


def relative_delta(source,target):
    if not math.isfinite(source+target) or min(source,target)<=0:
        raise ValueError('Difficulty baseline must be finite and nonempty')
    return math.log((target+EPS)/(source+EPS))


class Scorer:
    def __init__(self):
        self.process=subprocess.Popen(['node',str(ROOT/'score_difficulty_edit.mjs')],cwd=ROOT,
            stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=None,text=True,encoding='utf8',
            creationflags=subprocess.CREATE_NO_WINDOW if __import__('os').name=='nt' else 0)
    def score(self,text,region):
        self.process.stdin.write(json.dumps(dict(text=text,region=region))+'\n');self.process.stdin.flush()
        line=self.process.stdout.readline()
        if not line:raise RuntimeError('Difficulty scoring worker exited')
        result=json.loads(line)
        if 'error' in result:raise ValueError(result['error'])
        return result
    def close(self):
        self.process.stdin.close()
        try:self.process.wait(timeout=10)
        except subprocess.TimeoutExpired:self.process.kill();self.process.wait()
    def __enter__(self):return self
    def __exit__(self,*args):self.close()


def score_edit_region(chart,region,retained_boundary=None,scorer=None):
    plan=build_refinement_plan(chart,[region],region[1]+1)
    if not plan.editable:raise ValueError('Cannot adjust an empty selection')
    if scorer is not None:return scorer.score(plan.source_text,region)
    with Scorer() as worker:return worker.score(plan.source_text,region)


def source_features(chart,region,score):
    plan=build_refinement_plan(chart,[region],region[1]+1)
    notes=sorted(plan.editable,key=lambda n:(n.start,n.lane));duration=(region[1]-region[0])/1000
    if not notes or score<=0:raise ValueError('Empty difficulty baseline')
    rows=Counter(n.start for n in notes);last={};rapid=0
    for n in notes:
        rapid+=int(n.lane in last and n.start-last[n.lane]<125);last[n.lane]=n.start
    return (math.log1p(score),math.log1p(len(notes)/duration),math.log1p(len(rows)/duration),
        sum(n.hold for n in notes)/len(notes),sum(v>=2 for v in rows.values())/len(rows),
        sum(v>=3 for v in rows.values())/len(rows),rapid/len(notes),
        sum(n.lane<2 for n in notes)/len(notes),
        sum(n.end-n.start for n in notes)/(duration*4000),math.log1p(duration))


def selected_target_text(target,region):
    plan=build_refinement_plan(target,[region],region[1]+1)
    return ''.join(plan.lines[:plan.hit_start])+''.join(n.raw if n.raw.endswith('\n') else n.raw+'\n' for n in plan.editable)


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()

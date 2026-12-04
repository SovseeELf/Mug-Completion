"""Portable inference-only add-ons for the pinned P5 style model."""
import hashlib
import json
import math
from functools import lru_cache
from pathlib import Path


ROOT=Path(__file__).resolve().parent.parent
BASE=ROOT/'preserved_checkpoints/fim_p5_style_base25050_step3500_20261102'
BASE_SHA='9b912933b4c279ce3cbd0ede9456fc48446ebae32e0e58d4c97f620f7d108304'
MARKER='local_pair_manifest.json'


@lru_cache(maxsize=16)
def _digest(path,size,modified):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def digest(path):
    path=Path(path);st=path.stat()
    return _digest(path,st.st_size,st.st_mtime_ns)


def read_package(folder,verify_base=False):
    folder=Path(folder)
    m=json.loads((folder/MARKER).read_text(encoding='utf8'))
    marker=json.loads((folder/'fim_model.marker').read_text(encoding='utf8'))
    strength=m.get('strength',1.)
    filename=m.get('weights_file','reader.pt')
    expected='reader-'+str(m.get('weights_sha',''))+'.pt'
    if Path(filename).name!=filename or filename not in ('reader.pt',expected):raise ValueError('局部配对权重路径无效。')
    if (m.get('format')!='p5_local_pair_v1' or m.get('base_sha')!=BASE_SHA or m.get('revision') not in (1,2)
            or type(strength) not in (int,float) or not math.isfinite(strength) or not 0<=strength<=1
            or marker.get('protocol_version')!=5 or marker.get('local_pair_revision')!=m.get('revision')
            or not isinstance(m.get('name'),str) or type(m.get('step')) is not int
            or m.get('weights_sha')!=digest(folder/filename) or not (BASE/'pytorch_model.bin').is_file()):
        raise ValueError('局部配对权重或基座信息不符。')
    if verify_base and digest(BASE/'pytorch_model.bin')!=BASE_SHA:raise ValueError('局部配对模型的 P5 基座发生变化。')
    return m


def summary(folder):
    folder=Path(folder);m=read_package(folder)
    return dict(path=str(folder.resolve()),name=m['name'],step=m['step'],modified=folder.stat().st_mtime,
                bytes=(folder/m.get('weights_file','reader.pt')).stat().st_size,source='实验检查点',protocol_version=5,model_version=5,
                style_context_revision=1,style_base_step=25050,generation_mode='saved',history_trained=True,
                local_pair_revision=m['revision'],catalog_visible=m.get('catalog_visible',True),
                warning=m.get('warning','局部音谱配对实验'))

"""Request-local experimental style references; no model loading on import."""
import math
from pathlib import Path


def normalize_style_references(references=None, mix=.5):
    if isinstance(mix, bool) or not isinstance(mix, (int, float)) or not math.isfinite(mix) or not 0 <= mix <= 1:
        raise ValueError('参考混合比例需在0–1之间。')
    if references is None:
        references = []
    if not isinstance(references, list) or len(references)>4:
        raise ValueError('最多选择4张额外参考谱面。')
    normalized, seen = [], set()
    for reference in references:
        if not isinstance(reference, dict) or not isinstance(reference.get('beatmap_path'), str):
            raise ValueError('参考谱面格式无效。')
        source = Path(reference['beatmap_path']).expanduser().resolve()
        if not source.is_file() or source.suffix.lower() != '.osu':
            raise ValueError('参考谱面需为已导入的.osu；压缩包请先上传。')
        audio = reference.get('audio_path')
        if audio is not None and not isinstance(audio,str):
            raise ValueError('参考音频路径无效。')
        if not audio:
            from malody_export import resolve_audio
            audio = resolve_audio(source)
        if not audio or not Path(audio).is_file():
            raise ValueError(f'参考谱面缺少对应音乐：{source.name}。请上传含音频的osz/mcz，或填写本机音频路径。')
        audio = Path(audio).resolve()
        identity = (str(source).casefold(), str(audio).casefold())
        if identity in seen:
            raise ValueError('同一参考谱面不能重复添加。')
        seen.add(identity)
        from slider import Beatmap
        chart = Beatmap.from_path(source)
        if int(chart.mode)!=3 or int(chart.circle_size)!=4:
            raise ValueError('额外风格参考只支持mania 4K。')
        normalized.append(dict(beatmap_path=str(source),audio_path=str(audio),
                               name=str(reference.get('name') or source.name)[:240]))
    return normalized, float(mix)


def compose_style_memory(original, external, mix):
    if not external or mix == 0:
        return original
    if not 0 < mix <= 1:
        raise ValueError('Invalid style mixture')
    sources = [(original, 1.-mix)] if mix<1 else []
    sources.extend((memory,mix/len(external)) for memory in external)
    return {'style_sources': sources}


def encode_external_references(model, tokenizer, train_args, references, original, mix,
                               used_units, cancellation_event=None, progress=None):
    if not references or mix == 0:
        return original, []
    from slider import Beatmap
    from osuT5.osuT5.dataset.data_utils import load_audio_file
    from osuT5.osuT5.dataset.fim_utils import chart_objects
    from osuT5.osuT5.dataset.osu_parser import OsuParser
    from osuT5.osuT5.dataset.style_context import build_style_context
    from osuT5.osuT5.inference.fim_generate import FIMGenerationCancelled
    parser = OsuParser(train_args,tokenizer)
    d, cfg, memories, reports = train_args.data, model.style_context_encoder.config, [], []
    for reference in references:
        if cancellation_event is not None and cancellation_event.is_set():
            raise FIMGenerationCancelled('External style encoding cancelled')
        chart = Beatmap.from_path(reference['beatmap_path'])
        events,_ = parser.parse(chart,1.,None,(False,False))
        audio = load_audio_file(reference['audio_path'],d.sample_rate,normalize=d.normalize_audio,cache_write=False)
        packed = build_style_context(audio,chart_objects(events),[],sample_rate=d.sample_rate,
                                     hop_length=d.hop_length,unit_frames=cfg.unit_frames)
        units = packed['style_context_bounds_ms'].shape[0]
        used_units += units
        if used_units > cfg.max_units:
            raise ValueError(f'原谱与参考谱合计超过{cfg.max_units}个参考单元；未静默丢弃参考。')
        memory = model.encode_style_context(packed,cancellation_event)
        if not memory.shape[1]:
            raise ValueError('参考谱面没有可用的音谱特征。')
        memories.append(memory)
        reports.append(dict(name=reference['name'],units=units,tokens=memory.shape[1],weight=mix/len(references)))
        if progress: progress(reports)
    return compose_style_memory(original,memories,mix), reports

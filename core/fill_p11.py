"""P11 WebUI bridge: full-song inputs, round previews, insertion-only output."""
from pathlib import Path
import json
import math
import re
import zipfile
from osuT5.osuT5.boundary_heads import detect_regions


def validate_checkpoint(path):
    path=Path(path).resolve()
    if not path.is_file() or not re.fullmatch(r'(?:(?:p11|coarse10|whole|continuous)_step_\d{7}|rhythm_head)\.pt',path.name):
        raise ValueError('请选择完整的全曲模型 .pt 检查点文件')
    try:
        with zipfile.ZipFile(path) as archive:
            names=archive.namelist()
            if not any(name.endswith('/data.pkl') for name in names) or not any('/data/' in name for name in names):
                raise ValueError('P11 检查点文件不完整')
    except zipfile.BadZipFile as exc:
        raise ValueError('P11 检查点文件尚未完整保存或已损坏') from exc
    return path


def checkpoint_catalog(root):
    root=Path(root)
    candidates=set((root/'logs').glob('*/checkpoints/p11_step_*.pt'))
    candidates.update((root/'preserved_checkpoints').glob('**/p11_step_*.pt'))
    candidates.update((root/'logs').glob('*/checkpoints/coarse10_step_*.pt'))
    candidates.update((root/'preserved_checkpoints').glob('**/coarse10_step_*.pt'))
    candidates.update((root/'preserved_checkpoints').glob('**/rhythm_head.pt'))
    candidates.update((root/'logs').glob('*/checkpoints/whole_step_*.pt'))
    candidates.update((root/'preserved_checkpoints').glob('**/whole_step_*.pt'))
    candidates.update((root/'logs').glob('*/checkpoints/continuous_step_*.pt'))
    candidates.update((root/'preserved_checkpoints').glob('**/continuous_step_*.pt'))
    result=[]
    for path in candidates:
        try:
            validate_checkpoint(path)
            config_path=path.parent.parent/'config.json'
            config=json.loads(config_path.read_text(encoding='utf-8')) if config_path.is_file() else {}
            is_diagnostic=bool(config.get('train',{}).get('overfit_source') or config.get('trial_only'))
            markers = [path.parent/name for name in ('continuous_model.marker','whole_model.marker','coarse10_model.marker','p11_model.marker','PRESERVED.json')]
            marker_path = next((p for p in markers if p.is_file()), None)
            if marker_path is None:
                continue
            marker = json.loads(marker_path.read_text(encoding='utf-8-sig'))
            is_diagnostic=is_diagnostic or bool(marker.get('trial_only') or marker.get('rejected_trial'))
            rejected=bool(config.get('rejected_trial') or marker.get('rejected_trial'))
            if marker.get('format')=='p5_continuous_reference_v1':
                step=int(path.stem.rsplit('_',1)[1])
                native_trial=int(marker.get('continuous_revision',1))>=3 and config.get('max_updates',0)>0
                is_diagnostic=is_diagnostic or native_trial
                result.append(dict(path=str(path.resolve()),name=path.name,step=step,base_step=15700,
                    adaptation_updates=step,learned_snapping=True,modified=path.stat().st_mtime,bytes=path.stat().st_size,
                    model_version=13,protocol_version=13,generation_mode='p5_continuous',history_trained=True,
                    continuous_revision=int(marker.get('continuous_revision',1)),
                    explicit_rebase=int(marker.get('continuous_revision',1))>=3,
                    decision_mode='native_gate' if int(marker.get('continuous_revision',1))>=3 else 'legacy_tokens',
                    source=path.parent.parent.name,diagnostic=is_diagnostic,
                    warning='已拒绝的修复试验，不用于正式续训。' if rejected else
                    '短适配试验，尚未通过质量验收。' if native_trial else
                    'P5连续生成与配对潜变量适配中，需单独评测质量。'))
                continue
            is_trial=bool(config.get('trial_only') or marker.get('trial_only'))
            is_diagnostic=is_diagnostic or is_trial
            whole = marker.get('format') in ('p5_whole_sequence_v1','p5_whole_sequence_v2','p5_whole_sequence_v3','p5_whole_sequence_v4')
            learned = whole or marker.get('format') == 'p11_coarse10_p5_rhythm_joint_v1' or path.name == 'rhythm_head.pt'
            step = int(marker['step']) if path.name == 'rhythm_head.pt' else int(path.stem.rsplit('_',1)[1])
            result.append(dict(path=str(path.resolve()),name=path.name,step=step,learned_snapping=learned,
                modified=path.stat().st_mtime,bytes=path.stat().st_size,model_version=12 if whole else 11,protocol_version=12 if whole else 11,
                generation_mode='whole_sequence' if whole else 'p11_whole_song',history_trained=False,
                whole_revision=int(marker['format'].rsplit('v',1)[1]) if whole else 1,
                source='保留检查点' if path.is_relative_to(root/'preserved_checkpoints') else path.parent.parent.name,
                diagnostic=is_diagnostic,warning=('适配试验，尚未通过质量验收。' if is_trial else
                    '单图学习诊断，不代表正式训练质量。') if is_diagnostic else None))
        except (OSError,ValueError,KeyError,zipfile.BadZipFile):
            continue
    return result


def load_model(checkpoint,device='cuda'):
    import torch
    from osuT5.osuT5.p11.config import P11Config
    from osuT5.osuT5.p11.model import P11Model
    from osuT5.osuT5.p11.coarse_model import CoarseP11Model
    from osuT5.osuT5.p11.rhythm_model import RhythmCoarseModel, RHYTHM_FORMAT, RHYTHM_JOINT_FORMAT
    saved=torch.load(validate_checkpoint(checkpoint),map_location='cpu',weights_only=False)
    kind = saved.get('format')
    if kind=='p5_continuous_reference_v1':
        from osuT5.osuT5.p5_continuous.model import ContinuousP5
        model=ContinuousP5.from_blueprint(saved['blueprint'])
        model.load_state_dict(saved['model'],strict=True)
        return model.to(device).eval()
    if kind in ('p5_whole_sequence_v1','p5_whole_sequence_v2','p5_whole_sequence_v3','p5_whole_sequence_v4'):
        from osuT5.osuT5.whole_sequence.config import WholeConfig
        from osuT5.osuT5.whole_sequence.model import WholeSequenceModel
        if saved.get('pretrained_weights') is not False:
            raise ValueError('整段模型检查点缺少随机初始化来源标记')
        model=WholeSequenceModel(WholeConfig(**saved['model_config']))
        if model.protocol_format!=kind:raise ValueError('整段模型版本与时间码本不一致')
        model.load_state_dict(saved['model'],strict=True)
        return model.to(device).eval()
    types = {'p11_checkpoint_v1':P11Model,'p11_coarse10_ar_checkpoint_v2':CoarseP11Model,
             RHYTHM_FORMAT:RhythmCoarseModel,RHYTHM_JOINT_FORMAT:RhythmCoarseModel}
    if kind not in types or (kind == 'p11_checkpoint_v1' and saved.get('model_version') != 11):
        raise ValueError('检查点不是 P11 全曲生成模型')
    model=types[kind](P11Config(**saved['model_config']))
    model.load_state_dict(saved['model'],strict=True)
    from osuT5.osuT5.p11.style_conditioning import configure_style
    if kind == 'p11_checkpoint_v1':
        configure_style(model,saved.get('train_config',{}),saved.get('step',0))
    model.draft_protocol=saved.get('draft_protocol',saved.get('train_config',{}).get('draft_protocol','legacy_target_corruption_v1'))
    model=model.to(device).eval()
    return model


def note_preview(note):
    result=dict(t=note.start_ms,c=note.lane,type=note.kind)
    if note.kind=='hold':
        result['end']=note.end_ms
    return result


def source_audio(source):
    section=''
    for line in source.lines:
        line=line.strip().lstrip('\ufeff')
        if line.startswith('[') and line.endswith(']'):
            section=line
        elif section=='[General]' and ':' in line:
            key,value=line.split(':',1)
            if key.strip()=='AudioFilename':
                return Path(source.path).parent/value.strip()
    return None


def _fill_whole_sequence(model,wave,source,request,params,progress,cancel):
    from osuT5.osuT5.whole_sequence.model import generate
    from osuT5.osuT5.p11.rhythm import TimingMap
    from osuT5.osuT5.p11.osu_io import merge_completion
    holes=[[r.start_ms,r.end_ms] for r in request.regions]
    base=dict(generation_mode='whole_sequence',holes=holes,song_end_ms=request.timeline_ms)
    if getattr(model,'protocol_format',None)=='p5_continuous_reference_v1':
        base.update(continuous_revision=model.config.revision,explicit_rebase=model.config.revision>=3)
    progress(dict(base,phase='encoding',percent=0,preview_notes=[]))
    def publish(update):
        notes=[note_preview(n) for n in update['generated']]
        for lane,(start,limit) in update['active_holds'].items():
            notes.append(dict(t=start,c=lane,type='hold',end=max(start+1,min(limit-1,update['time_ms'])),provisional=True))
        progress(dict(base,phase='token',current_time_ms=update['time_ms'],token_count=update['tokens'],
                      generated_note_count=len(notes),percent=min(99,100*update['time_ms']/request.timeline_ms),preview_notes=notes))
    if getattr(model,'protocol_format',None)=='p5_continuous_reference_v1':
        run_generate=model.generate
    else:
        run_generate=lambda audio,request,timing,**kwargs:generate(model,audio,request,timing,**kwargs)
    result=run_generate(wave,request,TimingMap.from_osu_header(source.text),seed=params['seed'],
                    temperature=params.get('temperature') or 1.,top_p=params.get('top_p',.95),
                    precision=params.get('precision','amp'),callback=publish,cancel=cancel)
    if cancel.is_set():raise InterruptedError('Whole-sequence generation cancelled')
    if result['status']!='complete':raise RuntimeError('整段生成尚未完成，未导出不完整结果')
    text=merge_completion(source,result['generated'],request)
    output=Path(params['output_file']);output.write_text(text,encoding='utf-8',newline='')
    return str(output)


def fill_beatmap(model,params,progress,cancel):
    import torch
    from osuT5.osuT5.p11.contracts import CompletionRequest,EditRegion,validate_request
    from osuT5.osuT5.p11.dataset import load_audio
    from osuT5.osuT5.p11.masking import build_constraints
    from osuT5.osuT5.p11.generate import generate_completion
    from osuT5.osuT5.p11.coarse_model import CoarseP11Model
    from osuT5.osuT5.p11.coarse_generate import generate_coarse_completion
    from osuT5.osuT5.p11.rhythm_model import RhythmCoarseModel
    from osuT5.osuT5.p11.rhythm import TimingMap
    from osuT5.osuT5.p11.codec import decode_chart
    from osuT5.osuT5.p11.osu_io import read_osu_chart,merge_completion

    def check_cancel():
        if cancel.is_set():
            raise InterruptedError('P11 generation cancelled')

    check_cancel()
    source=read_osu_chart(params['beatmap_path'])
    audio_path=params.get('audio_path') or source_audio(source)
    if not audio_path or not Path(audio_path).is_file():
        raise ValueError('找不到谱面对应音频，请指定音频路径')
    from osuT5.osuT5.whole_sequence.model import WholeSequenceModel
    whole=isinstance(model,WholeSequenceModel) or getattr(model,'protocol_format',None)=='p5_continuous_reference_v1'
    progress(dict(phase='preparing',generation_mode='whole_sequence' if whole else 'p11_whole_song'))
    wave=load_audio(audio_path)
    duration=wave.shape[-1]/16000*1000
    holes=params.get('holes')
    if holes is None:
        holes=detect_regions(source.notes,math.ceil(duration),params['gap_threshold'])
    request=CompletionRequest(duration,source.notes,tuple(EditRegion(a,b) for a,b in holes))
    validate_request(request).require()
    constraints=build_constraints(request)
    known={(n.lane,n.start_ms,n.end_ms,n.kind) for n in source.notes}
    if not holes or not (constraints.locked<0).any():
        return None,holes,math.ceil(duration),str(audio_path)
    if whole:
        output=_fill_whole_sequence(model,wave,source,request,params,progress,cancel)
        return output,holes,request.timeline_ms,str(audio_path)
    check_cancel()
    device=next(model.parameters()).device
    condition=dict(audio=wave.to(device),timeline_ms=request.timeline_ms,
                   observed_actions=torch.tensor(constraints.locked,device=device),
                   roles=torch.tensor(constraints.roles,device=device))
    rounds=params.get('rounds',8)
    rhythm_diagnostics = {}
    def publish(update):
        generated=[note_preview(n) for n in decode_chart(update['actions'])
                   if (n.lane,n.start_ms,n.end_ms,n.kind) not in known]
        progress(dict(phase='refining',generation_mode='p11_whole_song',
                      round=update['round'],total_rounds=rounds,percent=100*update['round']/rounds,
                      preview_notes=generated,holes=holes,song_end_ms=request.timeline_ms,
                      generated_note_count=len(generated),
                      rhythm={key:value for key,value in rhythm_diagnostics.items() if key != 'raw_notes'}))
        check_cancel()
    progress(dict(phase='encoding',generation_mode='p11_whole_song',round=0,total_rounds=rounds,
                  percent=0,preview_notes=[],holes=holes,song_end_ms=request.timeline_ms))
    generate = generate_coarse_completion if isinstance(model,CoarseP11Model) else generate_completion
    extra = {}
    if isinstance(model,RhythmCoarseModel):
        extra['final_event_hook'] = model.rhythm_hook(request,TimingMap.from_osu_header(source.text),rhythm_diagnostics)
    result=generate(model,request,condition,seed=params['seed'],rounds=rounds,
                               temperature=params.get('temperature') or 1.,callback=publish,cancel=cancel,
                               precision=params.get('precision','amp'),**extra)
    check_cancel()
    output=Path(params['output_file'])
    text=merge_completion(source,result.generated,request)
    check_cancel()
    output.write_text(text,encoding='utf-8',newline='')
    return str(output),holes,request.timeline_ms,str(audio_path)

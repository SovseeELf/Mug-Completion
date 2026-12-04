"""Select explicit saved FIM policies without importing model/CUDA modules."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import yaml


def p6_catalog_summary(path, previous_signature):
    from osuT5.osuT5.native_completion.manifest import read_manifest

    files = ['p6_manifest.json', 'p6_adapter.pt']
    if (path / 'training.pt').is_file():
        files.append('training.pt')
    stats = [(path / name).stat() for name in files]
    signature = [[s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns] for s in stats]
    manifest = read_manifest(path, verify_weights=signature != previous_signature)
    return _p6_summary(path, manifest), signature


def p6_checkpoint_summary(path):
    from osuT5.osuT5.native_completion.manifest import read_manifest

    return _p6_summary(path, read_manifest(path))


def _p6_summary(path, manifest):
    if manifest.get('implementation_validation_only'):
        raise ValueError('Private P6 implementation check')
    ver = str(manifest.get('training_version') or 'P6')
    release = path.parent.name == 'preserved_checkpoints' and not path.name.startswith('checkpoint_')
    return dict(path=str(path.resolve()), name=path.name, step=manifest['step'],
                modified=(path / 'p6_manifest.json').stat().st_mtime,
                architecture_id=manifest['architecture_id'], model_version=6,
                training_version=ver,
                display_name=f'Mug Completion {path.name}' if release else None,
                conditioning_revision=manifest.get('conditioning_revision', 1),
                adaptation_config=manifest.get('adaptation_config'), arm=manifest.get('arm'),
                source=('Mug Completion' if release else
                        f'{ver} r3 · 解码器 LoRA' if manifest.get('adaptation_config') else
                        f'{ver} r3 · 参考适配' if manifest.get('conditioning_revision') == 3 else f'{ver} · 冻结原版 v32'),
                generation_mode='p6_native')


def paired_adapter_summary(path):
    """Lightweight listing/launch metadata; weight hashes are checked on load."""
    path=Path(path).resolve()
    marker=json.loads((path/'fim_model.marker').read_text(encoding='utf-8-sig'))
    manifest=json.loads((path/'base_manifest.json').read_text(encoding='utf-8-sig'))
    base=Path(manifest['base_path'])
    if (marker.get('checkpoint_format')!='p10_paired_adapter_v1' or manifest.get('format')!='p10_paired_adapter_v1'
            or marker.get('paired_context_revision') not in (1,2,3)
            or marker.get('paired_context_revision') != manifest.get('paired_config',{}).get('revision')
            or marker.get('base_step')!=manifest.get('base_step')
            or not base.is_absolute() or base.resolve()==path
            or not all((base/n).is_file() for n in ('pytorch_model.bin','custom_checkpoint_0.pkl','fim_train_config.yaml','fim_model.marker'))
            or not (path/'paired_adapter.bin').is_file() or not (path/'fim_train_config.yaml').is_file()):
        raise ValueError('Invalid/incomplete paired adapter or missing protected base')
    update=int(marker['adapter_update'])
    if update<0: raise ValueError('Negative adapter update')
    return dict(path=str(path),name=path.name,step=int(marker['base_step']),base_step=int(marker['base_step']),
        adapter_update=update,paired_context_revision=marker['paired_context_revision'],model_version=10,protocol_version=5,
        row_training_revision=3,generation_mode='p10_row',stream_contract_version=1,history_trained=True,
        modified=path.stat().st_mtime,bytes=(path/'paired_adapter.bin').stat().st_size,
        source='全谱配对适配包',warning='全谱配对分支尚未训练。' if update==0 else None)


def resolve_resume_warmup(optim: dict) -> dict:
    steps = int(optim.get('resume_warmup_steps', 0))
    origin = int(optim.get('resume_warmup_start_step', 0))
    factor = float(optim.get('resume_warmup_start_factor', .1))
    if (steps < 0 or origin < 0 or not math.isfinite(factor) or not 0 < factor <= 1
            or (steps and optim.get('reset_lr_schedule', False))):
        raise ValueError('Invalid saved resume-warmup configuration')
    return dict(resume_warmup_steps=steps, resume_warmup_start_step=origin,
                resume_warmup_start_factor=factor)


def resolve_training_policy(data: dict) -> dict:
    version = int(data.get('fim_protocol_version', 0))
    if data.get('style_context_revision', 0) and version != 5:
        raise ValueError('Internal style conditioning requires original P5 supervision')
    if version == 5:
        row_mode = bool(data.get('fim_row_training_enabled', False))
        row_revision = int(data.get('fim_row_training_revision', 1))
        if row_mode and (data.get('fim_generation_mode') != 'p10_row'
                         or float(data.get('fim_row_self_feed_probability', 0.0)) != 0.0):
            raise ValueError('P10 row adaptation requires matching deployment and explicit zero self-feed')
        if row_mode:
            contract = (data.get('fim_row_frontier_sampling', 'uniform'),
                        float(data.get('fim_row_continuation_probability', 0.0)),
                        float(data.get('fim_row_supervision_ms', 0.0)),
                        float(data.get('fim_row_cold_start_probability', 0.0)))
            expected = {1: ('uniform', 0.0, 0.0, 0.0), 2: ('distance_stratified', .5, 2000.0, 0.0),
                        3: ('balanced_rows', .5, 2000.0, .25)}
            if row_revision not in expected or contract != expected[row_revision]:
                raise ValueError('Unsupported P10 saved sampling/continuous-supervision contract')
        if (data.get('fim_stream_enabled', False)
                or data.get('fim_local_supervision_enabled', False)
                or float(data.get('fim_self_feed_probability', 0.0)) != 0.0
                or int(data.get('fim_audio_frames', 0)) != 2000
                or int(data.get('fim_history_len', 0)) != 384
                or float(data.get('fim_history_ms', 0.0)) != 4000.0
                or data.get('fim_reference_audio_enabled') is not True
                or int(data.get('fim_reference_audio_frames', 0)) != 500):
            raise ValueError('P5 requires its saved sliced 2000-frame/4s-history/500-frame paired-audio recipe')
        paired_revision=int(data.get('paired_context_revision',0))
        if paired_revision not in (0,1,2,3):
            raise ValueError('Unsupported complete paired context revision')
        native = int(data.get('native_context_revision', 0))
        style = int(data.get('style_context_revision', 0))
        if style:
            if style != 1 or row_mode or native or paired_revision:
                raise ValueError('Internal style conditioning requires original P5 supervision')
            joint = int(data.get('style_joint_decoder_layers', 0))
            if not 0 <= joint <= 12:
                raise ValueError('Invalid P5/style joint decoder count')
            anchor=int(data.get('anchor_context_revision',0))
            if anchor not in (0,1) or (anchor and not joint):raise ValueError('Invalid anchor training policy')
            pattern = int(data.get('head_pattern_revision', 0))
            if pattern not in (0, 1) or (pattern and (joint or anchor)):
                raise ValueError('Invalid head pattern training policy')
            recipe='v32_fim_p5_head_pattern' if pattern else 'v32_fim_p5_anchor_context' if anchor else 'v32_fim_p5_head_sampling_control' if data.get('fim_head_first_probability',0) else 'v32_fim_p5_style_joint' if joint else 'v32_fim_p5_style'
            return dict(protocol_version=5, stream_contract_version=1, history_layout_version=1,
                recipe=recipe, training_entry='osuT5/train.py',
                training_policy='head_pattern_only' if pattern else 'joint_p5_internal_style' if joint else 'frozen_p5_internal_style',
                anchor_context_revision=anchor,
                head_pattern_revision=pattern,
                style_joint_decoder_layers=joint, model_version=5, row_training_revision=0,
                style_context_revision=1, style_context_config=data.get('style_context_config', {}),
                base_step=int(data.get('style_context_base_step', 0)),
                self_feed_probability=0., initialization_mode='checkpoint', pretrained_weights=True)
        if native:
            if native != 1 or not row_mode or row_revision != 3 or paired_revision:
                raise ValueError('Native context requires its explicit original P10 R3 main model')
            return dict(protocol_version=5,stream_contract_version=1,history_layout_version=1,
                recipe='v32_fim_p10_native_context',training_entry='osuT5/train.py',
                training_policy='native_main_model_end_to_end',model_version=10,row_training_revision=3,
                native_context_revision=1,self_feed_probability=0.,initialization_mode='checkpoint',
                pretrained_weights=True)
        if paired_revision:
            if not row_mode or row_revision!=3:
                raise ValueError('Complete paired adapters require the P10 R3 row contract')
            return dict(protocol_version=5,stream_contract_version=1,history_layout_version=1,
                recipe='v32_fim_p10_paired_context_adapter',training_entry='train_paired_context_adapter.py',
                training_policy='frozen_base_paired_adapter',model_version=10,row_training_revision=3,
                paired_context_revision=paired_revision,self_feed_probability=0.,initialization_mode='checkpoint',
                pretrained_weights=True,lr_schedule='independent_adapter_schedule')
        return dict(
            protocol_version=5, stream_contract_version=1, history_layout_version=1,
            recipe=({1:'v32_fim_p10_row',2:'v32_fim_p10_row_repaired',3:'v32_fim_p10_row_balanced'}[row_revision]
                    if row_mode else 'v32_fim_p5_resume'),
            self_feed_probability=0.0,
            training_policy=('row_mixed_teacher_forced' if row_revision >= 2 else 'row_teacher_forced') if row_mode else 'sliced_truth_history',
            model_version=10 if row_mode else 5, initialization_mode='checkpoint',
            pretrained_weights=True, row_training_revision=row_revision if row_mode else 0,
        )
    contract = int(data.get('fim_stream_contract_version', 1))
    history_layout = int(data.get('fim_stream_history_layout_version', 1))
    probability = float(data.get('fim_self_feed_probability', 0.0))
    if not isinstance(data.get('fim_local_supervision_enabled',False),bool):
        raise ValueError('Local-supervision selection must be an explicit boolean')
    if (version not in (7, 8, 9) or contract not in (1, 2, 3)
            or history_layout not in (1, 2) or not math.isfinite(probability)):
        raise ValueError('Unsupported P7/P8/P9 training protocol')
    if version == 7 and history_layout != 1:
        raise ValueError('P7 requires its saved legacy history layout')
    if float(data.get('fim_self_feed_window_seconds', 0.0)) != 4.0:
        raise ValueError('The saved rollout window must remain 4 seconds')
    cap = int(data.get('fim_self_feed_max_tokens', 0))
    if not 1 <= cap <= 1024:
        raise ValueError('Saved rollout cap is incompatible with the 1024-token launcher')
    if version in (8, 9):
        if probability != 0.0 or contract != 3:
            raise ValueError(f'P{version} requires whole-hole C3 teacher forcing and zero rollout probability')
        if (data.get('fim_page_control_loss_mode') != 'offsets_calibrated'
                or float(data.get('fim_page_control_loss_weight', 0.0)) != .25
                or float(data.get('fim_page_entry_loss_weight', 0.0)) != 1.0):
            raise ValueError(f'P{version} launcher requires the explicit calibrated control recipe')
        if data.get('fim_local_supervision_enabled', False):
            if (history_layout != 2
                    or float(data.get('fim_local_supervision_ms', 0)) != 16000.
                    or int(data.get('fim_history_len', 0)) != 384
                    or float(data.get('fim_history_ms', 0)) != 4000.
                    or float(data.get('fim_local_start_fraction', .25)) != .25
                    or float(data.get('fim_local_end_fraction', .25)) != .25):
                raise ValueError(
                    f'P{version} local training requires history layout 2 and the 16s/4s/384-token recipe'
                )
            if version == 9:
                recipe, label = 'v32_fim_p9_local_teacher_forced', 'random_init_local_continuation'
            else:
                recipe, label = 'v32_fim_p8_local_teacher_forced', 'teacher_forced_local_continuation'
        elif version == 9:
            raise ValueError('P9 requires local teacher supervision in the whole-hole stream')
        else:
            recipe, label = 'v32_fim_p8_teacher_forced', 'teacher_forced_truth_history'
    else:
        if probability != .1:
            raise ValueError('P7 launcher requires saved self-feed probability 0.1; use explicit P8 migration for truth-history training')
        recipe = 'v32_fim_self_feed_page_calibrated' if contract == 3 else 'v32_fim_self_feed'
        label = 'sampled_generated_history'
    return dict(protocol_version=version, stream_contract_version=contract, recipe=recipe,
                self_feed_probability=probability, history_layout_version=history_layout,
                training_policy=label,
                initialization_mode='random' if version == 9 else 'checkpoint',
                pretrained_weights=version != 9)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--checkpoint', type=Path)
    source.add_argument('--config-name')
    source.add_argument('--prepared-style', type=Path)
    options = parser.parse_args()
    if options.prepared_style:
        config = yaml.safe_load(options.prepared_style.read_text(encoding='utf-8-sig'))
        result = resolve_training_policy(config['data'])
        original = Path(config['pretrained_path']).resolve()
        marker = json.loads((original / 'fim_model.marker').read_text(encoding='utf-8-sig'))
        if (result.get('style_context_revision') != 1 or config.get('checkpoint_path')
                or marker.get('protocol_version') != 5 or marker.get('model_version', 5) != 5
                or marker.get('style_context_revision') or marker.get('paired_context_revision')
                or marker.get('native_context_revision')
                or int(marker.get('step', 0)) != result['base_step']):
            raise ValueError('Prepared style run must start a new branch on its verified original P5 frontier')
        result['source_checkpoint'] = str(original)
    elif options.checkpoint:
        config = yaml.safe_load((options.checkpoint / 'fim_train_config.yaml').read_text(encoding='utf-8-sig'))
        marker = json.loads((options.checkpoint / 'fim_model.marker').read_text(encoding='utf-8-sig'))
        result = resolve_training_policy(config['data'])
        if int(marker.get('style_context_revision', 0)) != result.get('style_context_revision', 0):
            raise ValueError('Saved style marker and training policy disagree')
        if result.get('style_context_revision'):
            result['style_optim'] = {key: config['optim'][key] for key in (
                'name', 'base_lr', 'weight_decay', 'total_steps', 'warmup_steps', 'sustain_steps')}
        if result['protocol_version'] != int(marker['protocol_version']):
            raise ValueError('Saved marker and training policy disagree')
        if int(marker.get('model_version', result['protocol_version'])) != result.get('model_version', result['protocol_version']):
            raise ValueError('Saved model version and training policy disagree')
        if result.get('model_version') == 10 and int(marker.get('row_training_revision', 1)) != result['row_training_revision']:
            raise ValueError('Saved P10 training revisions disagree')
        if result['protocol_version'] == 9 and (
                marker.get('initialization_mode') != 'random'
                or marker.get('pretrained_weights') is not False
                or config.get('initialization_mode') != 'random'):
            raise ValueError('P9 checkpoint is not a verified random initialization')
    else:
        if not options.config_name or any(char not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for char in options.config_name):
            raise ValueError('Invalid fresh-start config name')
        config_path = Path(__file__).resolve().parent.parent / 'configs' / 'train' / f'{options.config_name}.yaml'
        config = yaml.safe_load(config_path.read_text(encoding='utf-8-sig'))
        result = resolve_training_policy(config['data'])
        if result['protocol_version'] != 9:
            raise ValueError('--config-name fresh initialization is only permitted for P9')
        if config.get('initialization_mode') != 'random':
            raise ValueError('P9 fresh initialization requires initialization_mode=random')
        if config.get('pretrained_path') or config.get('checkpoint_path'):
            raise ValueError('P9 fresh initialization must not load pretrained or checkpoint weights')
    if result.get('paired_context_revision'):
        info=paired_adapter_summary(options.checkpoint)
        result.update(base_step=info['base_step'],adapter_update=info['adapter_update'])
    else:
        result.update(resolve_resume_warmup(config.get('optim', {})))
    if result.get('style_context_revision'):
        result['style_optim'] = {key: config['optim'][key] for key in (
            'name', 'base_lr', 'weight_decay', 'total_steps', 'warmup_steps', 'sustain_steps')}
    print(json.dumps(result))


if __name__ == '__main__':
    main()

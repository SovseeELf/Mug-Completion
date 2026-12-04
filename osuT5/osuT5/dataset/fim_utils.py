"""FIM protocols: fixed chunks, observed anchors and whole-note masks.

The stage-1 flag changes sampling only. Training and inference share prompts.
EOS completes one time chunk, including an empty chunk, never the whole song.
"""
from dataclasses import dataclass, field
import math
import random
import json
from pathlib import Path

import numpy as np
import torch

from ..event import ContextType, Event, EventType as ET

PROTOCOL_VERSION = 2
SUPPORTED_PROTOCOLS = (2, 3, 4, 5, 6, 7, 8, 9)
MILISECONDS_PER_SECOND = 1000
NOTE_TYPES = {ET.CIRCLE, ET.HOLD_NOTE, ET.HOLD_NOTE_END, ET.HOLD_NOTE_SUSTAIN}
GROUP_TYPES = NOTE_TYPES | {ET.BEAT, ET.MEASURE, ET.TIMING_POINT}


def validate_page_repair_config(data):
    history_layout = int(getattr(data, 'fim_stream_history_layout_version', 1))
    protocol = int(getattr(data, 'fim_protocol_version', 2))
    if history_layout not in (1, 2) or (protocol == 7 and history_layout != 1):
        raise ValueError('Unsupported continuous-stream history layout')
    local = getattr(data, 'fim_local_supervision_enabled', False)
    if not isinstance(local, bool):
        raise ValueError('fim_local_supervision_enabled must be a boolean')
    if local:
        window = float(getattr(data, 'fim_local_supervision_ms', 16000.))
        first = float(getattr(data, 'fim_local_start_fraction', .25))
        last = float(getattr(data, 'fim_local_end_fraction', .25))
        history_len = getattr(data, 'fim_history_len', 384)
        history_ms = float(getattr(data, 'fim_history_ms', 4000.))
        if (int(getattr(data, 'fim_protocol_version', 2)) not in (8, 9)
                or int(getattr(data, 'fim_stream_contract_version', 1)) != 3
                or float(getattr(data, 'fim_self_feed_probability', 0.0)) != 0
                or float(getattr(data, 'self_feed_prob', 0.0)) != 0
                or not math.isfinite(window + first + last + history_ms)
                or not isinstance(history_len, int) or history_len < 16
                or not 0 < history_ms <= 16000
                or not 10 <= window <= 16000 or abs(window / 10 - round(window / 10)) > 1e-6
                or not 0 <= first <= 1 or not 0 <= last <= 1 or first + last > 1):
            raise ValueError('Invalid P8/P9 local-supervision policy or time window')
    if int(getattr(data, 'fim_protocol_version', 2)) in (8, 9):
        protocol = int(getattr(data, 'fim_protocol_version', 2))
        if (int(getattr(data, 'fim_stream_contract_version', 1)) != 3
                or float(getattr(data, 'fim_self_feed_probability', 0.0)) != 0.0):
            raise ValueError(f'P{protocol} requires C3 full teacher forcing and zero self-feed probability')
    weight = float(getattr(data, 'fim_page_control_loss_weight', 0.0))
    entry_weight = float(getattr(data, 'fim_page_entry_loss_weight', 0.0))
    mode = getattr(data, 'fim_page_control_loss_mode', 'markers_and_offsets')
    fraction = float(getattr(data, 'fim_self_feed_page_boundary_fraction', 0.0))
    allow_empty = getattr(data, 'fim_self_feed_allow_empty_window', False)
    if not math.isfinite(weight) or weight < 0:
        raise ValueError('fim_page_control_loss_weight must be finite and nonnegative')
    if not math.isfinite(entry_weight) or entry_weight < 0:
        raise ValueError('fim_page_entry_loss_weight must be finite and nonnegative')
    if mode not in ('markers_and_offsets','offsets_calibrated'):
        raise ValueError('Unsupported fim_page_control_loss_mode')
    if entry_weight and mode != 'offsets_calibrated':
        raise ValueError('fim_page_entry_loss_weight requires offsets_calibrated mode')
    if not math.isfinite(fraction) or not 0 <= fraction <= 1:
        raise ValueError('fim_self_feed_page_boundary_fraction must be between 0 and 1')
    if not isinstance(allow_empty, bool):
        raise ValueError('fim_self_feed_allow_empty_window must be a boolean')
    if (weight or entry_weight or mode != 'markers_and_offsets' or fraction or allow_empty) and (
            int(getattr(data, 'fim_protocol_version', 2)) not in (7, 8, 9)
            or int(getattr(data, 'fim_stream_contract_version', 1)) != 3):
        raise ValueError('Page-repair training requires P7/P8/P9 stream contract 3')


def validate_fim_initialization(args):
    """Fail closed on incompatible training entries and random-start states."""
    validate_style_context_config(args.data)
    if getattr(args.data, 'style_context_revision', 0):
        if not args.pretrained_path:
            raise ValueError('Style adaptation must explicitly inherit a verified original P5 checkpoint')
        source = Path(args.pretrained_path).resolve()
        saved = read_fim_metadata(source)
        if args.checkpoint_path:
            if (Path(args.checkpoint_path).resolve() != source
                    or int(getattr(saved.data, 'style_context_revision', 0)) != 1):
                raise ValueError('Style resume must restore weights and branch optimizer from the same style checkpoint')
        elif getattr(args.data, 'head_pattern_revision', 0):
            if (int(getattr(saved.data, 'style_context_revision', 0)) != 1
                    or int(getattr(saved.data, 'style_joint_decoder_layers', 0))
                    or int(getattr(saved.data, 'head_pattern_revision', 0))
                    or int(getattr(saved.data, 'anchor_context_revision', 0))):
                raise ValueError('Head pattern training requires the original frozen-base style checkpoint')
        elif int(getattr(args.data, 'style_joint_decoder_layers', 0)):
            if (int(getattr(saved.data, 'style_context_revision', 0)) != 1
                    or int(getattr(saved.data, 'style_joint_decoder_layers', 0)) != 0):
                raise ValueError('New joint optimizer must inherit a complete frozen-base style checkpoint')
        elif (saved.data.fim_protocol_version != 5
                or getattr(saved.data, 'style_context_revision', 0)
                or getattr(saved.data, 'fim_row_training_enabled', False)
                or getattr(saved.data, 'native_context_revision', 0)
                or getattr(saved.data, 'paired_context_revision', 0)):
            raise ValueError('Fresh style adaptation requires original P5 weights and a new branch optimizer')
    if getattr(args.data,'paired_context_revision',0):
        raise ValueError('Complete paired adapters use train_paired_context_adapter.py, not the original FIM trainer')
    data = args.data
    if int(getattr(data, 'fim_protocol_version', 0)) != 9:
        return
    if getattr(args, 'initialization_mode', '') != 'random':
        raise ValueError('P9 requires initialization_mode=random')

    pretrained_path = str(getattr(args, 'pretrained_path', '') or '').strip()
    checkpoint_path = str(getattr(args, 'checkpoint_path', '') or '').strip()
    if not checkpoint_path:
        if pretrained_path:
            raise ValueError('P9 fresh start must not load pretrained weights')
        return
    if not pretrained_path or Path(pretrained_path).resolve() != Path(checkpoint_path).resolve():
        raise ValueError('P9 resume must load model weights and training state from the same checkpoint')
    try:
        metadata = json.loads((Path(checkpoint_path) / 'fim_model.marker').read_text(encoding='utf-8-sig'))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError('P9 resume checkpoint has no readable random-init marker') from exc
    if (int(metadata.get('protocol_version', 0)) != 9
            or metadata.get('initialization_mode') != 'random'
            or metadata.get('pretrained_weights') is not False):
        raise ValueError('P9 resume requires a random-init P9 checkpoint')


def validate_style_context_config(data):
    revision = int(getattr(data, 'style_context_revision', 0))
    joint = int(getattr(data, 'style_joint_decoder_layers', 0))
    pattern = int(getattr(data, 'head_pattern_revision', 0))
    if pattern not in (0, 1) or (pattern and (revision != 1 or joint or getattr(data, 'anchor_context_revision', 0))):
        raise ValueError('Head pattern requires a frozen original P5 style checkpoint')
    if joint < 0 or joint > 12 or (joint and revision != 1):
        raise ValueError('Invalid joint P5/style training configuration')
    if revision == 0:
        return
    from ..model.style_context import StyleContextConfig
    if (revision != 1 or int(data.fim_protocol_version) != 5
            or getattr(data, 'fim_stream_enabled', False)
            or getattr(data, 'fim_row_training_enabled', False)
            or getattr(data, 'native_context_revision', 0)
            or getattr(data, 'paired_context_revision', 0)):
        raise ValueError('Style context revision 1 requires original sliced P5 supervision')
    StyleContextConfig(**dict(getattr(data, 'style_context_config', {}) or {})).validate()
    anchor=int(getattr(data,'anchor_context_revision',0))
    if anchor not in (0,1):raise ValueError('Unsupported anchor context revision')
    if anchor:
        from ..model.anchor_context import AnchorContextConfig
        AnchorContextConfig(**dict(data.anchor_context_config)).validate(12)
    probability=float(getattr(data,'fim_head_first_probability',0.))
    if not 0<=probability<=1:raise ValueError('Invalid dedicated head-first probability')


def write_fim_metadata(directory, args):
    from omegaconf import OmegaConf
    directory = Path(directory)
    validate_page_repair_config(args.data)
    validate_style_context_config(args.data)
    from .fim_row_training import validate_row_training
    validate_row_training(args.data)
    version = args.data.fim_protocol_version
    if version not in SUPPORTED_PROTOCOLS:
        raise ValueError(f'Unsupported FIM protocol: {version}')
    if version == 9 and getattr(args, 'initialization_mode', '') != 'random':
        raise ValueError('P9 random initialization requires initialization_mode=random')
    paired_audio = getattr(args.data, 'fim_reference_audio_enabled', False)
    if (version >= 5) != paired_audio:
        raise ValueError('Paired reference audio is required for FIM protocol 5 and later')
    stream_enabled = getattr(args.data, 'fim_stream_enabled', False)
    if (version >= 6) != stream_enabled:
        raise ValueError('Continuous FIM stream mode and protocols 6+ must be enabled together')
    contract = int(getattr(args.data, 'fim_stream_contract_version', 1))
    if contract not in (1, 2, 3) or (contract >= 2 and version not in (7, 8, 9)):
        raise ValueError('Stream contract 2/3 requires FIM protocol 7, 8 or 9')
    if version >= 7:
        probability = getattr(args.data, 'fim_self_feed_probability', 0.0)
        window = getattr(args.data, 'fim_self_feed_window_seconds', 0.0)
        max_tokens = getattr(args.data, 'fim_self_feed_max_tokens', 0)
        if not math.isfinite(probability) or not 0 <= probability <= 1:
            raise ValueError('fim_self_feed_probability must be between 0 and 1')
        if not math.isfinite(window) or window <= 0 or max_tokens <= 0:
            raise ValueError('P7 self-feed window and token guard must be positive')
    config = OmegaConf.structured(args)
    (directory / 'fim_train_config.yaml').write_text(OmegaConf.to_yaml(config, resolve=True), encoding='utf-8')
    marker = {'protocol_version': version}
    if getattr(args.data, 'style_context_revision', 0):
        marker['style_context_revision'] = int(args.data.style_context_revision)
        marker['style_base_step'] = int(getattr(args.data, 'style_context_base_step', 0))
        joint = int(getattr(args.data, 'style_joint_decoder_layers', 0))
        marker['style_context_training'] = 'joint_p5_internal_pairing' if joint else 'frozen_p5_internal_pairing'
        marker['style_joint_decoder_layers'] = joint
        marker['style_joint_source_style_step'] = int(getattr(args.data, 'style_joint_source_style_step', 0))
        marker['anchor_context_revision']=int(getattr(args.data,'anchor_context_revision',0))
        if getattr(args.data, 'head_pattern_revision', 0):
            marker['head_pattern_revision'] = int(args.data.head_pattern_revision)
    if getattr(args.data, 'fim_row_training_enabled', False):
        marker.update(model_version=10, generation_mode='p10_row',
                      row_training_revision=int(getattr(args.data, 'fim_row_training_revision', 1)))
    if getattr(args.data, 'native_context_revision', 0):
        marker['native_context_revision'] = int(args.data.native_context_revision)
    if version == 9:
        marker['initialization_mode'] = 'random'
        marker['pretrained_weights'] = False
    if version >= 6:
        marker['stream_contract_version'] = contract
    if version >= 7:
        marker['stream_history_layout_version'] = int(
            getattr(args.data, 'fim_stream_history_layout_version', 1),
        )
    scheduler_path = directory / 'scheduler.bin'
    if scheduler_path.is_file():
        marker['step'] = int(torch.load(scheduler_path, map_location='cpu', weights_only=False)['last_epoch'])
    (directory / 'fim_model.marker').write_text(json.dumps(marker), encoding='utf-8')


def read_fim_metadata(directory):
    from omegaconf import OmegaConf
    directory = Path(directory)
    try:
        metadata = json.loads((directory / 'fim_model.marker').read_text(encoding='utf-8'))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError('Missing or legacy FIM protocol: use weights-only warm start, not resume/inference') from exc
    if metadata.get('protocol_version') not in SUPPORTED_PROTOCOLS:
        raise ValueError('Unsupported legacy FIM protocol; retraining with the shared protocol is required')
    config = OmegaConf.load(directory / 'fim_train_config.yaml')
    validate_style_context_config(config.data)
    if int(metadata.get('head_pattern_revision', 0)) != int(getattr(config.data, 'head_pattern_revision', 0)):
        raise ValueError('Head pattern checkpoint marker/config disagree')
    if int(metadata.get('anchor_context_revision',0))!=int(getattr(config.data,'anchor_context_revision',0)):
        raise ValueError('Anchor checkpoint marker/config disagree')
    if int(metadata.get('style_context_revision', 0)) != int(getattr(config.data, 'style_context_revision', 0)):
        raise ValueError('Style checkpoint marker/config disagree')
    if int(metadata.get('style_base_step', 0)) != int(getattr(config.data, 'style_context_base_step', 0)):
        raise ValueError('Style checkpoint base frontier/config disagree')
    if int(metadata.get('style_joint_decoder_layers', 0)) != int(getattr(config.data, 'style_joint_decoder_layers', 0)):
        raise ValueError('Style joint training marker/config disagree')
    from .fim_row_training import validate_row_training
    validate_row_training(config.data)
    if int(metadata.get('native_context_revision', 0)) != int(getattr(config.data, 'native_context_revision', 0)):
        raise ValueError('Native main-model marker/config disagree')
    row_training = bool(getattr(config.data, 'fim_row_training_enabled', False))
    if row_training != (metadata.get('model_version') == 10):
        raise ValueError('P10 behavior marker and training configuration disagree')
    if row_training and metadata.get('generation_mode') != 'p10_row':
        raise ValueError('P10 checkpoint must select row-rolling deployment')
    if row_training and int(metadata.get('row_training_revision', 1)) != int(getattr(config.data, 'fim_row_training_revision', 1)):
        raise ValueError('P10 marker and training revision disagree')
    validate_page_repair_config(config.data)
    if metadata['protocol_version'] == 9:
        if (metadata.get('initialization_mode') != 'random'
                or metadata.get('pretrained_weights') is not False
                or getattr(config, 'initialization_mode', '') != 'random'):
            raise ValueError('P9 checkpoint is not a verified random initialization')
    if config.data.fim_protocol_version != metadata['protocol_version']:
        raise ValueError('FIM marker and saved training configuration disagree')
    history_layout = int(getattr(config.data, 'fim_stream_history_layout_version', 1))
    if int(metadata.get('stream_history_layout_version', 1)) != history_layout:
        raise ValueError('FIM marker and saved history layout disagree')
    contract = int(getattr(config.data, 'fim_stream_contract_version', 1))
    if contract not in (1, 2, 3) or int(metadata.get('stream_contract_version', 1)) != contract:
        raise ValueError('FIM marker and stream contract configuration disagree')
    if contract >= 2 and metadata['protocol_version'] not in (7, 8, 9):
        raise ValueError('Stream contract 2/3 requires FIM protocol 7, 8 or 9')
    paired_audio = getattr(config.data, 'fim_reference_audio_enabled', False)
    if (metadata['protocol_version'] >= 5) != paired_audio:
        raise ValueError('FIM checkpoint protocol and paired-audio configuration disagree')
    stream_enabled = getattr(config.data, 'fim_stream_enabled', False)
    if (metadata['protocol_version'] >= 6) != stream_enabled:
        raise ValueError('FIM checkpoint protocol and continuous-stream configuration disagree')
    if metadata['protocol_version'] >= 7:
        probability = getattr(config.data, 'fim_self_feed_probability', 0.0)
        window = getattr(config.data, 'fim_self_feed_window_seconds', 0.0)
        max_tokens = getattr(config.data, 'fim_self_feed_max_tokens', 0)
        if (not math.isfinite(probability) or not 0 <= probability <= 1
                or not math.isfinite(window) or window <= 0 or max_tokens <= 0):
            raise ValueError('P7 checkpoint has invalid self-feed configuration')
    # YAML stores enum names. OmegaConf does not coerce enums nested inside
    # list[dict[str, list[ContextType]]] when merging into the inference schema.
    for context in config.data.context_types:
        for direction, values in context.items():
            context[direction] = [ContextType[value] if isinstance(value, str) else value
                                  for value in values]
    return config


@dataclass
class EventGroup:
    time: float
    kind: ET
    column: int | None
    events: list[Event]


@dataclass
class ChartObject:
    start: float
    end: float
    column: int
    kind: ET
    groups: list[EventGroup] = field(default_factory=list)


def event_groups(events):
    """Read complete time-first groups; ignore malformed/incomplete tails."""
    pending = []
    for ev in events:
        if ev.type == ET.TIME_SHIFT:
            pending = [ev]
        elif pending:
            pending.append(ev)
            if ev.type in GROUP_TYPES:
                column = next((e.value for e in pending if e.type == ET.MANIA_COLUMN), None)
                yield EventGroup(pending[0].value, ev.type, column, pending)
                pending = []


def chart_objects(events):
    """Keep each hold head, sustain and release under the same mask."""
    objects, active = [], {}
    for group in event_groups(events):
        if group.column is None or not 0 <= group.column < 4:
            continue
        if group.kind in (ET.CIRCLE, ET.HOLD_NOTE):
            obj = ChartObject(group.time, group.time, group.column, group.kind, [group])
            objects.append(obj)
            if group.kind == ET.HOLD_NOTE:
                active[group.column] = obj
        elif group.column in active:
            obj = active[group.column]
            obj.groups.append(group)
            obj.end = group.time
            if group.kind == ET.HOLD_NOTE_END:
                del active[group.column]
    return objects


def canonicalize_zero_duration_holds(objects):
    """Turn explicitly zero-length source LNs into taps for stream training.

    Such objects have a HOLD_NOTE and HOLD_NOTE_END at the same timestamp.
    The continuous-stream state machine correctly rejects a release at the
    hold's own start. A zero-length LN carries no sustain, so retaining its
    head as a circle preserves the playable instant without a contradictory
    zero-duration label. Unclosed holds are not changed.
    """
    normalized = 0
    for obj in objects:
        if (obj.kind != ET.HOLD_NOTE or obj.end > obj.start or len(obj.groups) < 2
                or obj.groups[-1].kind != ET.HOLD_NOTE_END
                or obj.groups[-1].time != obj.start):
            continue
        head = obj.groups[0]
        events = [Event(event.type, event.value) for event in head.events]
        note_event = next((i for i, event in enumerate(events) if event.type == ET.HOLD_NOTE), None)
        if note_event is None:
            continue
        events[note_event] = Event(ET.CIRCLE, events[note_event].value)
        obj.kind = ET.CIRCLE
        obj.end = obj.start
        obj.groups = [EventGroup(head.time, ET.CIRCLE, obj.column, events)]
        normalized += 1
    return normalized


def normalize_holes(holes, song_end=None):
    """Strict-interior note ownership; touching holes retain their boundary."""
    result = []
    for start, end in sorted((float(s), float(e)) for s, e in holes):
        if not math.isfinite(start) or not math.isfinite(end) or start < 0 or end <= start:
            raise ValueError(f'Invalid FIM hole: {(start, end)}')
        if song_end is not None:
            end = min(end, song_end)
            if start >= end:
                continue
        if result and start < result[-1][1]:
            result[-1] = (result[-1][0], max(end, result[-1][1]))
        else:
            result.append((start, end))
    return result


def partition_objects(objects, holes):
    known, unknown = [], []
    for obj in objects:
        target = unknown if any(s < obj.start < e for s, e in holes) else known
        target.append(obj)
    return known, unknown


def iter_chunks(hole, duration_ms):
    if duration_ms <= 0:
        raise ValueError('FIM chunk duration must be positive')
    start, end = hole
    while start < end:
        stop = min(start + duration_ms, end)
        yield start, stop
        start = stop


def chunk_duration(args):
    return min(args.fim_audio_frames, args.src_seq_len - 1) * args.hop_length * 1000 / args.sample_rate


def audio_window(audio, time_ms, sample_rate, hop_length, num_frames):
    frame = int(time_ms * sample_rate / (1000 * hop_length))
    offset, length = frame * hop_length, num_frames * hop_length
    segment = np.asarray(audio[offset:offset + length], dtype=np.float32)
    return np.pad(segment, (0, max(0, length - len(segment))))


def _context_island_bounds(sample, kind):
    hole_start, hole_end = sample['hole_ms']
    holes = normalize_holes(sample.get('other_holes_ms', []))
    if kind == 'pre':
        lower = max((end for _, end in holes if end <= hole_start), default=sample.get('song_start_ms', 0.))
        return lower, hole_start
    upper = min((start for start, _ in holes if start >= hole_end), default=sample.get('song_end_ms', float('inf')))
    return hole_end, upper


def build_reference_audio_inputs(audio, sample, args, tokenizer):
    """Build up to three short audio excerpts aligned with FIM context roles.

    PRE/SUF references stay inside their observed islands. HISTORY audio covers
    only the strict past interval represented by history_events. The fixed slot
    order is PRE, SUF, HISTORY, matching the existing prompt provenance markers.
    """
    frame_budget = getattr(args, 'fim_reference_audio_frames', 500)
    if not isinstance(frame_budget, int) or frame_budget < 63:
        raise ValueError('fim_reference_audio_frames must cover at least 0.5 seconds')
    sample_rate, hop_length = args.sample_rate, args.hop_length
    frame_ms = hop_length * 1000 / sample_rate
    max_ms = frame_budget * frame_ms
    slot_samples = frame_budget * hop_length
    reference_audio = np.zeros((3, slot_samples), dtype=np.float32)
    reference_lengths = np.zeros(3, dtype=np.int64)
    reference_type_ids = np.asarray([tokenizer.pre_id, tokenizer.suf_id,
                                     tokenizer.history_id], dtype=np.int64)
    reference_time_ids = np.zeros(3, dtype=np.int64)
    audio = np.asarray(audio, dtype=np.float32).reshape(-1)

    def closest_note_time(events, *, last):
        groups = [group for group in event_groups(events) if group.kind in NOTE_TYPES
                  and group.column is not None and 0 <= group.column < 4]
        if not groups:
            return None
        return (groups[-1] if last else groups[0]).time

    pre_time = closest_note_time(sample.get('pre_events', []), last=True)
    suf_time = closest_note_time(sample.get('suf_events', []), last=False)
    history = sample.get('history_events', [])
    history_time = closest_note_time(history, last=True)
    windows = [None, None, None]

    if pre_time is not None:
        island_start, island_end = _context_island_bounds(sample, 'pre')
        end = min(island_end, pre_time + 1000.)
        start = max(island_start, end - max_ms)
        if end - start >= 500.:
            windows[0] = (start, end)

    if suf_time is not None:
        island_start, island_end = _context_island_bounds(sample, 'suf')
        start = max(island_start, suf_time - 1000.)
        end = min(island_end, start + max_ms)
        if end - start >= 500.:
            windows[1] = (start, end)

    if history_time is not None:
        chunk_start = sample['window_t0_ms']
        start = max(sample['history_start_ms'], chunk_start - max_ms)
        end = chunk_start
        if end - start >= 500. and all(start <= group.time < end
                                        for group in event_groups(history)
                                        if group.kind in NOTE_TYPES):
            windows[2] = (start, end)

    for index, bounds in enumerate(windows):
        if bounds is None:
            continue
        start, end = bounds
        frames = min(frame_budget, max(1, int(math.ceil((end - start) / frame_ms))))
        wave = audio_window(audio, start, sample_rate, hop_length, frames)
        reference_audio[index, :len(wave)] = wave
        reference_lengths[index] = frames
        reference_time_ids[index] = encode_range_token(
            tokenizer, start - sample['window_t0_ms'])

    return dict(reference_audio=reference_audio,
                reference_lengths=reference_lengths,
                reference_type_ids=reference_type_ids,
                reference_time_ids=reference_time_ids)


def validate_fim_resume_compatibility(current, saved):
    """Validate FIM resume geometry and supported protocol-compatible changes."""
    validate_style_context_config(current)
    validate_style_context_config(saved)
    for key, default in [('style_context_revision', 0), ('style_context_config', {}), ('style_context_base_step', 0),
                         ('style_joint_decoder_layers', 0), ('style_joint_source_style_step', 0),
                         ('anchor_context_revision',0),('anchor_context_config',{}),('fim_head_first_probability',0.),
                         ('fim_stateful_sampling',False), ('head_pattern_revision',0)]:
        if getattr(current, key, default) != getattr(saved, key, default):
            raise ValueError('Style context differs; start a fresh adaptation optimizer explicitly')
    from .fim_row_training import validate_row_training
    if getattr(current,'paired_context_revision',0) != getattr(saved,'paired_context_revision',0):
        raise ValueError('Complete paired context requires its explicit adapter training entry and checkpoint')
    for key, default in [('native_context_revision', 0), ('native_context_unit_frames', 500),
                         ('native_context_tokens_per_unit', 16), ('native_context_max_tokens', 8192),
                         ('native_context_unit_batch_size',4)]:
        if getattr(current, key, default) != getattr(saved, key, default):
            raise ValueError(f'Native main-model context differs: {key}; prepare an explicit initialization seed')
    validate_row_training(current)
    validate_row_training(saved)
    if bool(getattr(current, 'fim_row_training_enabled', False)) != bool(getattr(saved, 'fim_row_training_enabled', False)):
        raise ValueError('P10 row training behavior differs; use an explicitly prepared adaptation seed')
    if getattr(current, 'fim_row_training_enabled', False):
        for field, default in (
                ('fim_row_training_revision', 1), ('fim_row_frontier_sampling', 'uniform'),
                ('fim_row_continuation_probability', 0.0), ('fim_row_supervision_ms', 0.0),
                ('fim_row_cold_start_probability', 0.0)):
            if getattr(current, field, default) != getattr(saved, field, default):
                raise ValueError(f'P10 row training contract differs: {field}; prepare an explicit adaptation seed')
    validate_page_repair_config(current)
    validate_page_repair_config(saved)
    for field, default in (
            ('fim_local_supervision_enabled', False), ('fim_local_supervision_ms', 16000.),
            ('fim_local_start_fraction', .25), ('fim_local_end_fraction', .25),
            ('fim_stream_history_layout_version', 1)):
        if getattr(current, field, default) != getattr(saved, field, default):
            raise ValueError(f'FIM resume local-supervision geometry differs: {field}; migrate explicitly')
    current_version = getattr(current, 'fim_protocol_version', 2)
    saved_version = getattr(saved, 'fim_protocol_version', 2)
    compatible_upgrade = (saved_version == 4 and current_version == 5
                          and getattr(current, 'fim_reference_audio_enabled', False))
    if current_version < 5 and getattr(current, 'fim_reference_audio_enabled', False):
        raise ValueError('Paired reference audio requires FIM protocol 5')
    if current_version != saved_version and not compatible_upgrade:
        raise ValueError('FIM resume protocol differs; use the saved run config')
    if int(getattr(current, 'fim_stream_contract_version', 1)) != int(getattr(saved, 'fim_stream_contract_version', 1)):
        raise ValueError('FIM resume stream contract differs; migrate explicitly before training')
    for field in ('src_seq_len', 'fim_audio_frames', 'fim_pre_len', 'fim_suf_len'):
        if getattr(current, field) != getattr(saved, field):
            raise ValueError(f'FIM resume geometry differs: {field}; use the saved run config')
    current_cap = getattr(current, 'fim_stream_max_tokens', None)
    saved_cap = getattr(saved, 'fim_stream_max_tokens', None)
    capacity_fields = ('tgt_seq_len', 'fim_mid_len')
    capacity_changed = (
        getattr(current, 'tgt_seq_len') != getattr(saved, 'tgt_seq_len')
        or getattr(current, 'fim_mid_len') != getattr(saved, 'fim_mid_len')
        or (current_version >= 6 and current_cap is not None and current_cap != saved_cap)
    )
    if capacity_changed:
        if (current_version != saved_version or current_version < 6
                or getattr(current, 'fim_stream_enabled', False) is not True
                or current_cap is None or saved_cap is None
                or current_cap < saved_cap
                or getattr(current, 'tgt_seq_len') < getattr(saved, 'tgt_seq_len')
                or getattr(current, 'fim_mid_len') < getattr(saved, 'fim_mid_len')):
            raise ValueError('FIM resume capacity may only grow explicitly for protocol-6 streams')
    if current_version >= 4:
        for field in ('fim_history_len', 'fim_history_ms'):
            if getattr(current, field) != getattr(saved, field):
                raise ValueError(f'FIM resume history geometry differs: {field}')
    if current_version >= 7:
        if (getattr(saved,'fim_page_control_loss_mode','markers_and_offsets')=='offsets_calibrated'
                and getattr(current,'fim_page_control_loss_mode','markers_and_offsets')!='offsets_calibrated'):
            raise ValueError('FIM resume would disable calibrated page-entry mode')
        for field, default in (
                ('fim_page_control_loss_weight', 0.0),
                ('fim_page_entry_loss_weight', 0.0),
                ('fim_self_feed_page_boundary_fraction', 0.0),
                ('fim_self_feed_allow_empty_window', False)):
            if getattr(saved, field, default) and not getattr(current, field, default):
                raise ValueError(f'FIM resume would disable page repair: {field}; use the saved repair recipe')
        for field in ('fim_self_feed_probability', 'fim_self_feed_window_seconds'):
            if getattr(current, field, None) != getattr(saved, field, None):
                raise ValueError(f'FIM resume self-feed configuration differs: {field}')
        current_rollin_cap = getattr(current, 'fim_self_feed_max_tokens', None)
        saved_rollin_cap = getattr(saved, 'fim_self_feed_max_tokens', None)
        if (current_rollin_cap is None or saved_rollin_cap is None
                or current_rollin_cap < saved_rollin_cap):
            raise ValueError(
                'FIM resume self-feed configuration may only increase '
                'fim_self_feed_max_tokens'
            )
    if getattr(current, 'fim_history_dropout', 0.) != getattr(saved, 'fim_history_dropout', 0.):
        raise ValueError('FIM resume history dropout differs')
    if compatible_upgrade and getattr(saved, 'fim_reference_audio_enabled', False):
        raise ValueError('Protocol-4 source checkpoint unexpectedly enables paired audio')


def restore_fim_tokenizer_protocol(tokenizer, current, saved):
    """Restore the active FIM protocol after loading an older tokenizer state.

    Protocol 5 adds paired audio inputs without changing any token ids or
    vocabulary-sized model tensors. Accelerator restores the saved protocol-4
    tokenizer object with the optimizer state, so the compatible protocol
    version must be reinstated before the resumed dataloader builds prompts.
    """
    validate_fim_resume_compatibility(current, saved)
    current_version = getattr(current, 'fim_protocol_version', 2)
    saved_version = getattr(saved, 'fim_protocol_version', 2)
    tokenizer_version = getattr(tokenizer, 'fim_protocol_version', 2)
    if tokenizer_version == current_version:
        return
    if not (saved_version == 4 and current_version == 5
            and getattr(current, 'fim_reference_audio_enabled', False)
            and tokenizer_version == 4):
        raise ValueError(
            f'Cannot restore FIM tokenizer protocol {tokenizer_version} as {current_version}'
        )

    token_layout = ('vocab_size_in', 'vocab_size_fim', 'pre_id', 'suf_id',
                    'mid_id', 'obs_id', 'gap_id', 'history_id')
    before = tuple(getattr(tokenizer, field) for field in token_layout)
    tokenizer.fim_protocol_version = current_version
    after = tuple(getattr(tokenizer, field) for field in token_layout)
    if after != before:
        tokenizer.fim_protocol_version = tokenizer_version
        raise ValueError('Protocol-4 to protocol-5 tokenizer upgrade changed token layout')


def carve_holes(n_events, rng):
    """Legacy visualization API; production masks use time, never event indices."""
    return [(int(s), int(e)) for s, e in carve_time_holes(n_events, rng)]


def carve_time_holes(song_end, rng, stage1=False, duration_ms=16000):
    if song_end <= 0:
        return []
    if stage1:
        length = rng.uniform(min(1000, song_end), min(duration_ms, song_end))
        start = rng.uniform(0, max(0, song_end - length))
        return [(start, start + length)]
    count = rng.choices(range(1, 10), weights=[1/k for k in range(1, 10)])[0]
    mass = song_end * rng.uniform(.06, .7)
    edges = sorted([0., song_end] + [rng.uniform(0, song_end) for _ in range(count - 1)])
    holes = []
    for i, (left, right) in enumerate(zip(edges, edges[1:])):
        length = min(mass / count, (right - left) * .9)
        if length < 10:
            continue
        start = rng.uniform(left, right - length)
        if i == 0 and rng.random() < .5:
            start = 0.
        if i == count - 1 and rng.random() < .5:
            start = song_end - length
        holes.append((start, start + length))
    return normalize_holes(holes)


def flatten_groups(groups):
    return [ev for group in sorted(groups, key=lambda g: g.time) for ev in group.events]


def carve_boundary_holes(song_end, rng, duration_ms=16000):
    """Boundary curriculum; geometry depends on audio duration, never targets.

    50% original short controls, 25% short edges, 20% long edges, 5% multi.
    Keep natural empty targets: an edge marker is not a command to emit notes.
    """
    if song_end <= 0:
        return []
    choice = rng.random()
    if choice < .5:
        return carve_time_holes(song_end, rng, True, duration_ms)
    if choice >= .95:
        return carve_time_holes(song_end, rng)
    # Leave at least 30% of the song available as a genuine density anchor.
    maximum = min(song_end * .7, duration_ms if choice < .75 else 64000.)
    minimum = min(1000. if choice < .75 else duration_ms, maximum)
    length = rng.uniform(minimum, maximum)
    return [(0., length)] if rng.random() < .5 else [(song_end-length, song_end)]


def carve_one_sided_holes(song_end, rng, duration_ms=16000):
    """Audio-time geometry only; preserve genuine empty targets and real islands.

    30% short controls, 10% short tails, 15% medium tails, 25% long
    tails, 15% heads, 5% multi-hole. Tail gaps always reach audio end,
    so future ground-truth notes cannot survive as a right anchor.
    """
    if song_end <= 0:
        return []
    choice = rng.random()
    if choice < .30:
        return carve_time_holes(song_end, rng, True, duration_ms)
    if choice >= .95:
        return carve_time_holes(song_end, rng)
    available = song_end * .8
    if choice < .40:
        minimum, maximum = 1000., min(duration_ms, available)
    elif choice < .55:
        minimum, maximum = duration_ms, min(64000., available)
    elif choice < .80:
        minimum, maximum = 64000., min(160000., available)
    else:
        minimum, maximum = 1000., min(160000., available)
    length = rng.uniform(min(minimum, maximum), maximum)
    return [(song_end - length, song_end)] if choice < .80 else [(0., length)]


def choose_distance_stratified_chunk(candidates, rng, duration_ms=16000):
    """Balance first, nearby and distant blocks without inspecting target notes."""
    buckets = {}
    for hole, chunk in candidates:
        distance = chunk[0] - hole[0]
        bucket = 0 if distance == 0 else 1 if distance <= 2 * duration_ms else 2
        buckets.setdefault(bucket, []).append((hole, chunk))
    return rng.choice(rng.choice(list(buckets.values())))


def trim_groups(events, budget, tail=False, max_span=None):
    groups = list(event_groups(events))
    if not groups:
        return []
    reference = groups[-1].time if tail else groups[0].time
    if max_span is not None:
        groups = [g for g in groups if abs(g.time - reference) <= max_span]
    selected, size = [], 0
    for group in reversed(groups) if tail else groups:
        if size + len(group.events) > budget:
            break
        selected.append(group)
        size += len(group.events)
    return flatten_groups(selected)


def anchor_events(known, hole, holes, pre_len, suf_len, max_span):
    start, end = hole
    left = max((e for s, e in holes if e <= start), default=0.)
    right = min((s for s, e in holes if s >= end), default=float('inf'))
    pre = flatten_groups(g for o in known if left <= o.start <= start
                         for g in o.groups if left <= g.time <= start)
    suf = flatten_groups(g for o in known if end <= o.start <= right
                         for g in o.groups if end <= g.time <= right)
    return (trim_groups(pre, pre_len, tail=True, max_span=max_span),
            trim_groups(suf, suf_len, max_span=max_span))


def validate_history_config(args, tokenizer):
    budget = getattr(args, 'fim_history_len', 384)
    lookback = getattr(args, 'fim_history_ms', 4000.)
    dropout = getattr(args, 'fim_history_dropout', .1)
    max_time = tokenizer.event_range[ET.TIME_SHIFT].max_value * 10
    if (not isinstance(budget, int) or budget < 16 or not math.isfinite(lookback)
            or not 0 < lookback <= max_time or not 0 <= dropout <= 1):
        raise ValueError('Invalid FIM history budget, duration or dropout')
    return budget, lookback


def make_history_context(events, chunk_start, hole_start, args, tokenizer):
    """Encode a strict past prefix in a fixed lookback window.

    Training supplies past truth; inference supplies stitched generated events.
    Neither future releases nor current-chunk notes may affect the result.
    The right edge is always the chunk boundary. Token trimming may advance the
    left edge using past events only; discarded content is never called silence.
    Up to four sustain groups preserve holds crossing the crop.
    """
    budget, lookback = validate_history_config(args, tokenizer)
    if not math.isfinite(chunk_start) or not 0 <= hole_start <= chunk_start:
        raise ValueError('Invalid FIM history time bounds')
    lower = max(hole_start, chunk_start - lookback)
    groups = [g for g in event_groups(events)
              if hole_start < g.time < chunk_start and g.kind in NOTE_TYPES
              and g.column is not None and 0 <= g.column < 4]
    groups.sort(key=lambda g: g.time)  # stable: retain release/head order
    first = next((i for i, g in enumerate(groups) if g.time >= lower), len(groups))
    size = sum(len(g.events) for g in groups[first:])
    cutoff = lower
    while size + 12 > budget and first < len(groups):
        # Keep simultaneous groups together, including release/head ordering.
        dropped_time = groups[first].time
        while first < len(groups) and groups[first].time == dropped_time:
            size -= len(groups[first].events)
            first += 1
        cutoff = groups[first].time if first < len(groups) else dropped_time
    active = set()
    for group in groups[:first]:
        if group.kind in (ET.HOLD_NOTE, ET.HOLD_NOTE_SUSTAIN):
            active.add(group.column)
        elif group.kind in (ET.HOLD_NOTE_END, ET.CIRCLE):
            active.discard(group.column)
    carry = [ev for column in sorted(active) for ev in (
        Event(ET.TIME_SHIFT, cutoff), Event(ET.MANIA_COLUMN, column), Event(ET.HOLD_NOTE_SUSTAIN))]
    if first == len(groups) and cutoff > lower and not carry:
        # No representable retained events: use only the known trailing silence,
        # excluding the timestamp whose whole group was dropped.
        cutoff = min(chunk_start, cutoff + 10)
    return dict(history_start_ms=cutoff, history_events=carry + flatten_groups(groups[first:]))


def target_events(objects, chunk, hole):
    """Include generated ties for crossing holds. New holds end at gap end.

    Observed holds are excluded and preserved verbatim when writing back.
    """
    start, end = chunk
    groups = []
    for obj in objects:
        if not hole[0] < obj.start < hole[1]:
            continue
        finish = min(obj.end, hole[1])
        if obj.kind == ET.HOLD_NOTE and obj.start < start <= finish:
            events = [Event(ET.TIME_SHIFT, int(start)), Event(ET.MANIA_COLUMN, obj.column),
                      Event(ET.HOLD_NOTE_SUSTAIN)]
            groups.append(EventGroup(start, ET.HOLD_NOTE_SUSTAIN, obj.column, events))
        for group in obj.groups:
            if group.kind == ET.HOLD_NOTE_END and group.time > hole[1]:
                continue
            if start <= group.time < end or (group.time == end == hole[1] and group.kind == ET.HOLD_NOTE_END):
                groups.append(group)
        if obj.kind == ET.HOLD_NOTE and obj.end > hole[1] and end == hole[1]:
            events = [Event(ET.TIME_SHIFT, int(end)), Event(ET.MANIA_COLUMN, obj.column), Event(ET.HOLD_NOTE_END)]
            groups.append(EventGroup(end, ET.HOLD_NOTE_END, obj.column, events))
    return flatten_groups(groups)


def encode_range_token(tokenizer, rel_ms, lo_bound=None, hi_bound=None):
    level = math.floor((rel_ms + tokenizer.RANGE_TIME_OFFSET_MS) / tokenizer.RANGE_TIME_STEP_MS)
    return tokenizer.range_time_start + max(0, min(tokenizer.RANGE_TIME_LEVELS - 1, level))


def anchor_range_tokens(tokenizer, start_ms, end_ms, *, tail=False, mode='legacy'):
    """Encode observed extent without changing its notes or inventing a distance.

    Bounded mode omits wholly out-of-range extents, retaining the PRE/SUF
    contents. A PRE upper endpoint on a bin edge belongs to the preceding
    interval, consistent with the continuous boundaries sampled in training.
    """
    if mode not in ('legacy', 'bounded'):
        raise ValueError(f'Unsupported FIM anchor range mode: {mode}')
    start = encode_range_token(tokenizer, start_ms)
    end = encode_range_token(tokenizer, end_ms)
    if mode == 'bounded':
        lower = -tokenizer.RANGE_TIME_OFFSET_MS
        upper = lower + tokenizer.RANGE_TIME_LEVELS * tokenizer.RANGE_TIME_STEP_MS
        if end_ms <= lower or start_ms >= upper:
            return []
        if tail:
            level = math.ceil((end_ms - lower) / tokenizer.RANGE_TIME_STEP_MS) - 1
            end = tokenizer.range_time_start + max(0, min(tokenizer.RANGE_TIME_LEVELS - 1, level))
            start = min(start, end)  # A point anchor must not become an inverted interval.
    return [tokenizer.obs_id, start, end]


def build_range_descriptors(tokenizer, window_t0_ms, hole_ms, other_holes_ms, song_start_ms, song_end_ms):
    holes = normalize_holes([hole_ms] + list(other_holes_ms))
    bounds = sorted(set([song_start_ms, song_end_ms] + [b for h in holes for b in h]))
    tokens = []
    for start, end in zip(bounds, bounds[1:]):
        cs, ce = max(start, window_t0_ms - 60000), min(end, window_t0_ms + 76000)
        if cs >= ce:
            continue
        marker = tokenizer.gap_id if any(s <= (cs + ce) / 2 < e for s, e in holes) else tokenizer.obs_id
        tokens.extend([marker, encode_range_token(tokenizer, cs - window_t0_ms),
                       encode_range_token(tokenizer, ce - window_t0_ms)])
    return tokens


def tokens_segment_relative(tokenizer, events, base_ms=None):
    if not events:
        return torch.empty(0, dtype=torch.long)
    base = next((e.value for e in events if e.type == ET.TIME_SHIFT), 0) if base_ms is None else base_ms
    return torch.tensor([tokenizer.encode(Event(ET.TIME_SHIFT, int(round((ev.value - base) / 10))))
                         if ev.type == ET.TIME_SHIFT else tokenizer.encode(ev) for ev in events], dtype=torch.long)


def build_fim_prompt(tokenizer, args, sample):
    if args.types_first:
        raise ValueError('FIM protocol 2 requires types_first=false')
    special, ids = sample['special'], []
    range_mode = getattr(args, 'fim_anchor_range_mode', 'legacy')
    if range_mode not in ('legacy', 'bounded'):
        raise ValueError(f'Unsupported FIM anchor range mode: {range_mode}')
    version = getattr(args, 'fim_protocol_version', 2)
    if version not in SUPPORTED_PROTOCOLS or version != getattr(tokenizer, 'fim_protocol_version', 2):
        raise ValueError('FIM prompt/tokenizer protocol mismatch')
    paired_audio = getattr(args, 'fim_reference_audio_enabled', False)
    if (version >= 5) != paired_audio:
        raise ValueError('Paired reference audio and FIM protocol 5 must be enabled together')
    stream_enabled = getattr(args, 'fim_stream_enabled', None)
    if stream_enabled is not None and (version >= 6) != stream_enabled:
        raise ValueError('Continuous FIM stream mode and protocols 6+ must be enabled together')
    encoders = [('add_gamemode_token', 'gamemode', getattr(tokenizer, 'encode_gamemode', None)),
                ('add_hitsounded_token', 'hitsounded', lambda v: tokenizer.encode(Event(ET.HITSOUNDED, int(v)))),
                ('add_song_length_token', 'song_length', getattr(tokenizer, 'encode_song_length', None)),
                ('add_keycount_token', 'keycount', lambda v: tokenizer.encode(Event(ET.MANIA_KEYCOUNT, int(v)))),
                ('add_hold_note_ratio_token', 'hold_note_ratio', getattr(tokenizer, 'encode_hold_note_ratio', None)),
                ('add_scroll_speed_ratio_token', 'scroll_speed_ratio', getattr(tokenizer, 'encode_scroll_speed_ratio', None))]
    for enabled, key, encode in encoders:
        if getattr(args, enabled, False) and key in special:
            ids.append(encode(special[key]))
    t0 = sample['window_t0_ms']
    if args.add_song_position_token:
        ids.append(tokenizer.encode_song_position(t0, special['song_length']))
    history_budget = validate_history_config(args, tokenizer)[0] + 2 if version >= 4 else 0
    timing_budget = min(512, max(0, args.tgt_seq_len - args.fim_mid_len - args.fim_pre_len - args.fim_suf_len - 128 - history_budget))
    if version >= 6:
        from .fim_stream import encode_delta_groups
        timing_groups = [group for group in event_groups(sample['timing_events'])
                         if t0 <= group.time < sample['chunk_end_ms']]
        stride = 1
        while timing_groups:
            selected = timing_groups[::stride]
            if selected and selected[-1] != timing_groups[-1]:
                selected.append(timing_groups[-1])
            timing = flatten_groups(selected)
            timing_tokens = encode_delta_groups(tokenizer, timing, t0,
                contract_version=int(getattr(args, 'fim_stream_contract_version', 1)))
            if len(timing_tokens) <= timing_budget:
                break
            stride *= 2
        else:
            timing_tokens = []
        if len(timing_tokens) > timing_budget:
            raise ValueError('P6 timing context cannot fit the prompt budget')
        ids.extend([tokenizer.timing_context_id, *timing_tokens,
                    tokenizer.timing_context_end_id])
    else:
        timing = trim_groups(sample['timing_events'], timing_budget)
        ids.extend(tokens_segment_relative(tokenizer, timing, t0).tolist())
    ids.extend(build_range_descriptors(tokenizer, t0, sample['hole_ms'], sample['other_holes_ms'],
                                       sample['song_start_ms'], sample['song_end_ms']))
    if version >= 6:
        from .fim_stream import encode_delta_ticks
        ids.append(tokenizer.gap_id)
        ids.extend(encode_delta_ticks(
            tokenizer, int(round((sample['chunk_end_ms'] - t0) / 10)),
        ))
        ids.append(tokenizer.end_hole_id)
    else:
        ids.extend([tokenizer.gap_id, tokenizer.encode(Event(ET.TIME_SHIFT, 0)),
                    tokenizer.encode(Event(ET.TIME_SHIFT, int(round((sample['chunk_end_ms'] - t0) / 10))))])
    if version >= 3:
        if sample['hole_ms'][0] <= sample['song_start_ms']:
            ids.append(tokenizer.head_gap_id)
        if sample['hole_ms'][1] >= sample['song_end_ms']:
            ids.append(tokenizer.tail_gap_id)
    for marker, key, budget, tail in [(tokenizer.pre_id, 'pre_events', args.fim_pre_len, True),
                                      (tokenizer.suf_id, 'suf_events', args.fim_suf_len, False)]:
        anchor = trim_groups(sample[key], budget, tail=tail,
                             max_span=tokenizer.event_range[ET.TIME_SHIFT].max_value * 10)
        if anchor:
            last = list(event_groups(anchor))[-1].time
            ids.extend(anchor_range_tokens(tokenizer, anchor[0].value - t0, last - t0,
                                           tail=tail, mode=range_mode))
        ids.append(marker)
        if version >= 3 and not anchor:
            ids.append(tokenizer.no_left_anchor_id if key == 'pre_events' else tokenizer.no_right_anchor_id)
        ids.extend(tokens_segment_relative(tokenizer, anchor).tolist())
    if version >= 4:
        if 'history_start_ms' not in sample or 'history_events' not in sample:
            raise ValueError('Protocol 4 requires explicit history, including empty history')
        lower, history = sample['history_start_ms'], sample['history_events']
        budget, lookback = validate_history_config(args, tokenizer)
        groups = list(event_groups(history))
        if (not math.isfinite(lower) or not max(sample['hole_ms'][0], t0-lookback) <= lower <= t0
                or len(history) > budget or flatten_groups(groups) != history
                or any(not lower <= g.time < t0 for g in groups)):
            raise ValueError('Invalid or non-causal FIM history')
        ids.extend([tokenizer.history_id, tokenizer.encode(Event(ET.TIME_SHIFT, int(round((t0-lower)/10))))])
        ids.extend(tokens_segment_relative(tokenizer, history, lower).tolist())
    ids.append(tokenizer.mid_id)
    minimum_target = 1 if version >= 6 else args.fim_mid_len + 1
    if len(ids) + minimum_target > args.tgt_seq_len:
        raise ValueError('FIM prompt leaves no room for its target stream; reduce anchor budgets')
    return ids


def create_fim_samples(mixin, frames, frame_times, out_context, in_context, extra_data):
    args = mixin.args
    stream_enabled = getattr(args, 'fim_stream_enabled', False)
    if args.types_first:
        raise ValueError('FIM requires time-first event groups')
    def context_type(ctx):
        return ctx.get('context_type') or ctx.get('extra', {}).get('context_type')
    map_ctx = next((c for c in out_context if context_type(c) == ContextType.MAP), None)
    if map_ctx is None:
        return None
    timing = next((c['events'] for c in list(in_context) + list(out_context)
                   if context_type(c) == ContextType.TIMING), [])
    objects = chart_objects(map_ctx['events'])
    if not objects:
        return None
    if (getattr(args, 'fim_stream_enabled', False)
            and int(getattr(args, 'fim_stream_contract_version', 1)) >= 3):
        canonicalize_zero_duration_holds(objects)
    song_end = len(frames) * args.hop_length * 1000 / args.sample_rate
    duration = chunk_duration(args)
    rng = random.Random(0) if mixin.test else random
    record=getattr(args,'fim_sampling_manifest','');replay=getattr(args,'fim_sampling_replay','')
    if not mixin.test and (record or replay):
        from fim_sampling_manifest import sample_seed
        seed=sample_seed(extra_data['fim_source_path'],len(frames),random.getrandbits(64),record,replay)
        rng=random.Random(seed)
    draws = args.fim_samples_per_map
    short_mix = getattr(args, 'fim_stage1_mix', 0.)
    if not 0 <= short_mix <= 1:
        raise ValueError('fim_stage1_mix must be between 0 and 1')
    boundary = getattr(args, 'fim_boundary_curriculum', False)
    one_sided = getattr(args, 'fim_one_sided_curriculum', False)
    if one_sided:
        masks = [carve_one_sided_holes(song_end, rng, duration) for _ in range(draws)]
    elif boundary:
        masks = [carve_boundary_holes(song_end, rng, duration) for _ in range(draws)]
    else:
        masks = [carve_time_holes(song_end, rng, True, duration) for _ in range(draws)] if args.fim_stage1 else [carve_time_holes(song_end, rng)]
    samples = []
    if getattr(args, 'fim_row_training_enabled', False):
        from .fim_row_training import create_row_training_samples
        return create_row_training_samples(mixin, frames, objects, timing, masks, extra_data, rng)
    for holes in masks:
        if stream_enabled:
            # One training item is one complete masked hole. The audio side is
            # encoded independently over the whole hole by the stream trainer.
            candidates = [(hole, hole) for hole in holes]
            if candidates:
                candidates = [rng.choice(candidates)]
        else:
            candidates = [(hole, chunk) for hole in holes for chunk in iter_chunks(hole, duration)]
        dedicated_head=False
        head_probability=float(getattr(args,'fim_head_first_probability',0.))
        if getattr(args, 'head_pattern_revision', 0) or (head_probability and not mixin.test and rng.random()<head_probability):
            length=rng.uniform(min(1000.,song_end*.8),min(160000.,song_end*.8))
            holes=[(0.,length)];candidates=[(holes[0],(0.,min(length,duration)))];dedicated_head=True
        elif one_sided:
            candidates = [choose_distance_stratified_chunk(candidates, rng, duration)] if candidates else []
        elif boundary:
            # One uniformly chosen chunk per independent mask, including later
            # long-gap chunks; do not overweight long masks by their chunk count.
            candidates = [rng.choice(candidates)] if candidates else []
        elif not args.fim_stage1 and len(candidates) > draws:
            candidates = rng.sample(candidates, draws)
        for hole, (start, end) in candidates:
            sample_holes = holes
            if not boundary and not one_sided and not args.fim_stage1 and short_mix > 0 and rng.random() < short_mix:
                # Replace the whole sample, including its mask and true islands.
                sample_holes = carve_time_holes(song_end, rng, True, duration)
                hole = sample_holes[0]
                start, end = hole
            known, unknown = partition_objects(objects, sample_holes)
            pre, suf = anchor_events(known, hole, sample_holes, args.fim_pre_len, args.fim_suf_len,
                                     mixin.tokenizer.event_range[ET.TIME_SHIFT].max_value * 10)
            special = dict(extra_data.get('special', {}))
            special['hold_note_ratio'] = sum(o.kind == ET.HOLD_NOTE for o in known) / max(len(known), 1)
            f0 = int(start * args.sample_rate / (1000 * args.hop_length))
            f1 = min(f0 + args.src_seq_len - 1, len(frames))
            samples.append(dict(mid_events=target_events(unknown, (start, end), hole),
                                pre_events=pre, suf_events=suf,
                                timing_events=flatten_groups(g for g in event_groups(timing) if start <= g.time < end),
                                hole_ms=hole, hole_start_ms=start, chunk_end_ms=end,
                                other_holes_ms=[h for h in sample_holes if h != hole],
                                song_start_ms=0., song_end_ms=song_end,
                                window_t0_ms=start, audio_f0=f0, audio_f1=f1,
                                song_position=torch.tensor([start/song_end,
                                                            (end if stream_enabled else min(start + (args.src_seq_len-1)*args.hop_length*1000/args.sample_rate, song_end))/song_end]),
                                special=special, frames_full=frames))
            if getattr(args, 'style_context_revision', 0):
                samples[-1]['style_known_objects'] = tuple(known)
            if getattr(args,'fim_head_first_probability',0.) or getattr(args,'anchor_context_revision',0):
                samples[-1]['sampling_category']=0 if hole[0]==0 and start==0 else 1 if hole[0]==0 else 2
            if getattr(args, 'fim_protocol_version', 2) >= 4:
                # Only past content from this hole; other holes and anchors are
                # never relabelled as generated history. No argmax pseudo-rollout.
                past = flatten_groups(g for o in unknown if hole[0] < o.start < hole[1]
                                      for g in o.groups if g.time < start)
                history = make_history_context(past, start, hole[0], args, mixin.tokenizer)
                if not mixin.test and rng.random() < getattr(args, 'fim_history_dropout', .1):
                    history = dict(history_start_ms=start, history_events=[])
                samples[-1].update(history)
    return samples or None


def assemble_fim_stream_sample(mixin, sample):
    """Assemble one variable-length, whole-hole P6 teacher-forcing sample."""
    from .fim_stream import encode_delta_groups_with_offsets, encode_stream_end, cumulative_delta_ticks

    args, tokenizer = mixin.args, mixin.tokenizer
    contract = int(getattr(args, 'fim_stream_contract_version', 1))
    target, group_starts = encode_delta_groups_with_offsets(
        tokenizer, sample['mid_events'], sample['window_t0_ms'],
        hole_bounds_ms=sample['hole_ms'],
        contract_version=contract,
    )
    if contract >= 2:
        target.extend(encode_stream_end(
            tokenizer, cumulative_delta_ticks(tokenizer, target, contract_version=contract),
            *sample['hole_ms'], contract_version=contract))
    else:
        target.append(tokenizer.end_hole_id)
    token_cap = int(getattr(args, 'fim_stream_max_tokens', 8192))
    if len(target) > token_cap:
        raise ValueError(f'P6 target stream has {len(target)} tokens; cap is {token_cap}')
    # Reject impossible labels (including quantization collisions) before they
    # reach teacher forcing. Reuse the deployed state machine, not another grammar.
    from .fim_stream_state import StreamState
    target_state = StreamState(tokenizer, *sample['hole_ms'], contract_version=contract)
    if contract >= 2:
        from .fim_stream_grammar import FIMStreamLogitsProcessor
        grammar = FIMStreamLogitsProcessor(tokenizer, sample['hole_ms'], 1, contract_version=contract)
        grammar.state = target_state
    try:
        for token in target:
            if contract >= 2 and token not in grammar._allowed():
                raise ValueError('target token is forbidden by the deployed generation grammar')
            target_state.push(token)
    except ValueError as exc:
        raise ValueError(f'P6 target violates stream contract: {exc}') from exc
    rolling_reserve = 64 if len(target) > int(getattr(args, 'fim_stream_memory_tokens', 4096)) else 0

    prompt_sample = dict(sample)
    prompt = build_fim_prompt(tokenizer, args, prompt_sample)
    pre, suf = list(sample['pre_events']), list(sample['suf_events'])
    for _ in range(256):
        if len(prompt) + len(target) + rolling_reserve <= args.tgt_seq_len:
            break
        overflow = len(prompt) + len(target) + rolling_reserve - args.tgt_seq_len
        pre_size = len(tokens_segment_relative(tokenizer, pre))
        suf_size = len(tokens_segment_relative(tokenizer, suf))
        if pre_size == 0 and suf_size == 0:
            raise ValueError('P6 prompt plus complete target stream exceeds tgt_seq_len')
        if pre_size >= suf_size and pre_size:
            pre = trim_groups(pre, max(0, pre_size - overflow), tail=True)
            prompt_sample['pre_events'] = pre
        elif suf_size:
            suf = trim_groups(suf, max(0, suf_size - overflow), tail=False)
            prompt_sample['suf_events'] = suf
        prompt = build_fim_prompt(tokenizer, args, prompt_sample)
    else:
        raise ValueError('P6 context trimming did not fit prompt and complete target')

    ids = prompt + target
    first_pos = len(prompt) - 1
    labels = torch.full((len(ids),), -100, dtype=torch.long)
    labels[first_pos:first_pos + len(target)] = torch.tensor(target, dtype=torch.long)
    result = dict(
        decoder_input_ids=torch.tensor(ids, dtype=torch.long),
        decoder_attention_mask=torch.ones(len(ids), dtype=torch.bool),
        labels=labels,
        fim_first_pos=torch.tensor(first_pos, dtype=torch.long),
        # Replaying targets must use the exact bounds used by their encoder.
        # Float32 rounding can change note legality or the terminal 10ms tick.
        fim_hole_ms=torch.tensor(sample['hole_ms'], dtype=torch.float64),
        fim_song_end_ms=torch.tensor(float(sample['song_end_ms']), dtype=torch.float32),
        fim_stream_group_starts=torch.tensor(group_starts, dtype=torch.long),
        audio_waveform=torch.from_numpy(np.asarray(sample['frames_full'], dtype=np.float32).reshape(-1).copy()),
    )
    if getattr(args, 'fim_reference_audio_enabled', False):
        refs = build_reference_audio_inputs(
            sample['frames_full'].reshape(-1), prompt_sample, args, tokenizer,
        )
        result.update({key: torch.from_numpy(value) for key, value in refs.items()})
    return result


def assemble_fim_sample(mixin, sample):
    if getattr(mixin.args, 'fim_row_training_enabled', False):
        from .fim_row_training import assemble_row_training_sample
        return assemble_row_training_sample(mixin, sample)
    args, tokenizer = mixin.args, mixin.tokenizer
    prompt = build_fim_prompt(tokenizer, args, sample)
    mid_events = trim_groups(sample['mid_events'], args.fim_mid_len)
    truncated = len(mid_events) < len(sample['mid_events'])
    if truncated and not mid_events:
        raise ValueError('fim_mid_len cannot fit one complete event group')
    target = tokens_segment_relative(tokenizer, mid_events, sample['window_t0_ms']).tolist()
    if not truncated:
        target.append(tokenizer.eos_id)
    ids = prompt + target
    labels = [-100] * args.tgt_seq_len
    pos = len(prompt) - 1
    labels[pos:pos + len(target)] = target
    ids.extend([tokenizer.pad_id] * (args.tgt_seq_len - len(ids)))
    audio = sample['frames_full'].reshape(-1)
    frames = audio_window(audio, sample['window_t0_ms'], args.sample_rate, args.hop_length, args.src_seq_len - 1)
    out_ids = torch.tensor(ids, dtype=torch.long)
    result = dict(decoder_input_ids=out_ids, decoder_attention_mask=out_ids != tokenizer.pad_id,
                  labels=torch.tensor(labels), frames=torch.from_numpy(frames),
                  song_position=sample['song_position'].float(), fim_first_pos=pos,
                  window_start_time=sample['window_t0_ms'], pre_token_span=(-1, -1))
    if getattr(args, 'fim_reference_audio_enabled', False):
        refs = build_reference_audio_inputs(sample['frames_full'].reshape(-1), sample, args, tokenizer)
        result.update({key: torch.from_numpy(value) for key, value in refs.items()})
    if getattr(args, 'style_context_revision', 0):
        from .style_context import build_style_context
        from ..model.style_context import StyleContextConfig
        cfg = StyleContextConfig(**dict(getattr(args, 'style_context_config', {}) or {}))
        result.update(build_style_context(audio, sample['style_known_objects'],
            [sample['hole_ms'], *sample['other_holes_ms']], sample_rate=args.sample_rate,
            hop_length=args.hop_length, unit_frames=cfg.unit_frames))
    if getattr(args,'anchor_context_revision',0):
        from .anchor_context import build_anchor_context
        result.update(build_anchor_context(sample['style_known_objects'],[sample['hole_ms'],*sample['other_holes_ms']],
            sample['hole_ms'],tokenizer,args.fim_pre_len,args.fim_suf_len,
            query_bounds_ms=[sample['window_t0_ms'],sample['chunk_end_ms']],
            max_objects=args.anchor_context_config.get('max_objects',1024)))
    if getattr(args, 'head_pattern_revision', 0):
        from .head_pattern import build_head_pattern_reference
        result.update(build_head_pattern_reference(
            sample['style_known_objects'], [sample['hole_ms'], *sample['other_holes_ms']],
        ))
        result['head_pattern_prompt_end'] = torch.tensor(pos)
        result['head_pattern_target_len'] = torch.tensor(len(target))
    if 'sampling_category' in sample:result['sampling_category']=torch.tensor(sample['sampling_category'])
    return result

"""Explicit append-only FIM migrations; never mutate the source checkpoint."""
from pathlib import Path
import json
import shutil
import hashlib

import torch

VOCAB_WEIGHTS = {'decoder_embedder.weight', 'transformer.model.decoder.embed_tokens.weight',
                 'transformer.proj_out.weight'}


def migrate_local_teacher_checkpoint(source, destination):
    """Copy a P8 state unchanged and explicitly opt its saved policy into local training."""
    from omegaconf import open_dict
    from ..dataset.fim_utils import read_fim_metadata, write_fim_metadata

    source, destination = Path(source).resolve(), Path(destination).resolve()
    if destination.exists():
        raise FileExistsError(f'Refusing to overwrite local-teacher destination: {destination}')
    cfg = read_fim_metadata(source)
    if (int(cfg.data.fim_protocol_version) != 8
            or int(cfg.data.fim_stream_contract_version) != 3
            or getattr(cfg.data, 'fim_local_supervision_enabled', False)):
        raise ValueError('Local teacher migration requires the full-target P8/C3 control checkpoint')
    required = ('pytorch_model.bin', 'optimizer.bin', 'scheduler.bin',
                'random_states_0.pkl', 'custom_checkpoint_0.pkl')
    def fingerprint():
        values = {}
        for name in (*required, 'fim_train_config.yaml', 'fim_model.marker'):
            path = source / name
            if not path.is_file() or path.stat().st_size == 0:
                raise ValueError(f'Incomplete P8 source: {name}')
            digest = hashlib.sha256()
            with path.open('rb') as handle:
                for block in iter(lambda: handle.read(8 * 1024 * 1024), b''):
                    digest.update(block)
            values[name] = digest.hexdigest()
        return values
    before = fingerprint()
    step = int(torch.load(source / 'scheduler.bin', map_location='cpu', weights_only=False)['last_epoch'])
    shutil.copytree(source, destination)
    with open_dict(cfg.data):
        cfg.data.fim_stream_history_layout_version = 2
        cfg.data.fim_local_supervision_enabled = True
        cfg.data.fim_local_supervision_ms = 16000.
        cfg.data.fim_local_start_fraction = .25
        cfg.data.fim_local_end_fraction = .25
        cfg.data.fim_history_len = 384
        cfg.data.fim_history_ms = 4000.
    cfg.pretrained_path = cfg.checkpoint_path = str(destination)
    cfg.optim.batch_size = cfg.optim.micro_batch_size = 1
    cfg.optim.grad_acc = 32
    cfg.optim.reset_lr_schedule = False
    cfg.train_forever, cfg.stop_at_step = False, 0
    cfg.checkpoint.every_steps = 25
    write_fim_metadata(destination, cfg)
    copied = {}
    for name in required:
        digest = hashlib.sha256()
        with (destination / name).open('rb') as handle:
            for block in iter(lambda: handle.read(8 * 1024 * 1024), b''):
                digest.update(block)
        copied[name] = digest.hexdigest()
        if copied[name] != before[name]:
            raise RuntimeError(f'Local migration changed a learning-state file: {name}')
    if fingerprint() != before:
        raise RuntimeError('Local migration modified its original checkpoint')
    report = dict(source=str(source), destination=str(destination), step=step,
                  optimizer_updates=0, training_policy='teacher_forced_local_continuation',
                  history_layout_version=2,
                  source_sha256=before, copied_learning_state_sha256=copied)
    (destination / 'local_teacher_migration.json').write_text(
        json.dumps(report, indent=2), encoding='utf-8',
    )
    return report


def migrate_teacher_forced_checkpoint(source, destination):
    """P8 policy migration from a verified untrained P5-derived C3 seed.

    Model, optimizer (including Muon), scheduler and RNG files are copied
    byte-for-byte. P7/P8 share all IDs: only the tokenizer version/config change.
    Refuse learned experimental branches even if they have the same dimensions.
    """
    from omegaconf import open_dict
    from ..dataset.fim_utils import read_fim_metadata, write_fim_metadata
    from ..tokenizer import Tokenizer

    source, destination = Path(source).resolve(), Path(destination).resolve()
    if destination.exists():
        raise FileExistsError(f'Refusing to overwrite P8 destination: {destination}')
    proof_path = source / 'clock_migration.json'
    if not proof_path.is_file():
        raise ValueError('P8 initialization requires a verified untrained P5-derived C3 seed')
    proof = json.loads(proof_path.read_text(encoding='utf-8'))
    if proof.get('optimizer_updates') != 0:
        raise ValueError('P8 initialization cannot use a learned P7 experimental branch')

    def fingerprint(folder):
        hashes = {}
        for path in sorted(folder.iterdir()):
            if not path.is_file():
                continue
            digest = hashlib.sha256()
            with path.open('rb') as handle:
                for block in iter(lambda: handle.read(8 * 1024 * 1024), b''):
                    digest.update(block)
            hashes[path.name] = digest.hexdigest()
        return hashes

    before = fingerprint(source)
    for name, expected in proof.get('copied_file_sha256', {}).items():
        if before.get(name) != expected:
            raise ValueError(f'The migration seed has changed since its untrained snapshot: {name}')
    required = {'pytorch_model.bin', 'optimizer.bin', 'scheduler.bin', 'random_states_0.pkl', 'custom_checkpoint_0.pkl'}
    if not required.issubset(proof.get('copied_file_sha256', {})):
        raise ValueError('Untrained migration proof lacks required model/optimizer/RNG hashes')
    original = Path(proof['source']).resolve()
    original_before = fingerprint(original)
    original_cfg = read_fim_metadata(original)
    cfg = read_fim_metadata(source)
    scheduler = torch.load(source / 'scheduler.bin', map_location='cpu', weights_only=False)
    original_scheduler = torch.load(original / 'scheduler.bin', map_location='cpu', weights_only=False)
    step = int(scheduler['last_epoch'])
    if (original_cfg.data.fim_protocol_version != 5 or cfg.data.fim_protocol_version != 7
            or int(cfg.data.fim_stream_contract_version) != 3
            or step != int(proof['step']) or step != int(original_scheduler['last_epoch'])):
        raise ValueError('Original P5 and untrained C3 seed provenance or step disagree')
    for name in ('scheduler.bin', 'random_states_0.pkl'):
        if before[name] != original_before[name]:
            raise ValueError(f'The seed no longer carries the original P5 state: {name}')
    tokenizer_state = torch.load(source / 'custom_checkpoint_0.pkl', map_location='cpu', weights_only=False)
    if tokenizer_state.get('fim_protocol_version') != 7:
        raise ValueError('Source tokenizer is not the untrained P7 state')
    next_tokenizer_state = dict(tokenizer_state, fim_protocol_version=8)
    old_tokenizer, new_tokenizer = Tokenizer(), Tokenizer()
    old_tokenizer.load_state_dict(tokenizer_state)
    new_tokenizer.load_state_dict(next_tokenizer_state)
    layout = ('vocab_size_in', 'vocab_size_fim', 'pre_id', 'suf_id', 'mid_id', 'obs_id', 'gap_id',
              'history_id', 'self_history_id', 'stream_time_delta_start', 'end_hole_id',
              'timing_context_id', 'timing_context_end_id')
    if any(getattr(old_tokenizer, name) != getattr(new_tokenizer, name) for name in layout):
        raise ValueError('P8 policy migration must not change vocabulary IDs or size')
    shutil.copytree(source, destination)
    torch.save(next_tokenizer_state, destination / 'custom_checkpoint_0.pkl')
    with open_dict(cfg.data):
        cfg.data.fim_protocol_version = 8
        cfg.data.fim_self_feed_probability = 0.0
        cfg.data.self_feed_prob = 0.0
        cfg.data.fim_page_control_loss_mode = 'offsets_calibrated'
        cfg.data.fim_page_control_loss_weight = .25
        cfg.data.fim_page_entry_loss_weight = 1.0
        cfg.data.fim_self_feed_page_boundary_fraction = .5  # Inactive without rollout.
        cfg.data.fim_self_feed_allow_empty_window = True  # Inactive without rollout.
    cfg.pretrained_path = cfg.checkpoint_path = str(destination)
    cfg.optim.batch_size = cfg.optim.micro_batch_size = 1
    cfg.optim.grad_acc = 32
    cfg.optim.reset_lr_schedule = False
    cfg.train_forever, cfg.stop_at_step = False, 0
    cfg.checkpoint.every_steps = 25
    write_fim_metadata(destination, cfg)
    after = fingerprint(destination)
    copied_exact = {name: before[name] for name in required - {'custom_checkpoint_0.pkl'}}
    if any(after[name] != expected for name, expected in copied_exact.items()):
        raise RuntimeError('P8 migration changed learned weights, optimizer, scheduler or RNG')
    if before != fingerprint(source) or original_before != fingerprint(original):
        raise RuntimeError('P8 migration changed a protected source checkpoint')
    report = dict(protocol_version=8, stream_contract_version=3, step=step, optimizer_updates=0,
        original_p5_checkpoint=str(original), untrained_c3_seed=str(source), destination=str(destination),
        source_seed_sha256=before, original_p5_sha256=original_before,
        model_optimizer_scheduler_rng_byte_identical=copied_exact, tokenizer_layout_unchanged=True,
        tokenizer_version_changed_from=7, tokenizer_version_changed_to=8,
        training_policy='full_teacher_forcing_with_truth_history', self_feed_probability=0.0,
        reset_lr_schedule=False, sources_unchanged=True)
    (destination / 'p8_teacher_forcing_migration.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    return report


def append_boundary_rows(state, optimizer, old_size, new_size):
    if new_size != old_size + 4:
        raise ValueError('Boundary migration must append exactly four vocabulary rows')
    return _append_vocab_rows(state, optimizer, old_size, new_size)


def append_history_rows(state, optimizer, old_size, new_size):
    if new_size != old_size + 1:
        raise ValueError('History migration must append exactly one vocabulary row')
    return _append_vocab_rows(state, optimizer, old_size, new_size)


def _append_vocab_rows(state, optimizer, old_size, new_size):
    count = new_size - old_size
    output = dict(state)
    shapes = set()
    generator = torch.Generator().manual_seed(42)
    for key in VOCAB_WEIGHTS & state.keys():
        value = state[key]
        if value.ndim != 2 or value.shape[0] != old_size:
            raise ValueError(f'Unexpected source vocabulary shape: {key} {value.shape}')
        shapes.add(tuple(value.shape))
        mean = value.float().mean(dim=0, keepdim=True)
        extra = mean + .01 * torch.randn(count, value.shape[1], generator=generator)
        output[key] = torch.cat((value, extra.to(value)), dim=0)
    if not shapes:
        raise ValueError('Checkpoint has no recognized vocabulary weights')
    if 'loss_fn.weight' in state:
        value = state['loss_fn.weight']
        if value.shape != (old_size,):
            raise ValueError('Unexpected loss weight shape')
        output['loss_fn.weight'] = torch.cat((value, value.new_ones(count)))
    # Match complete embedding shapes, not a historical hard-coded vocabulary
    # length. Covers Muon's momentum_buffer and Adam's exp_avg/exp_avg_sq.
    migrated = dict(optimizer)
    migrated['state'] = {}
    for pid, buffers in optimizer['state'].items():
        migrated['state'][pid] = dict(buffers)
        for name, value in buffers.items():
            if isinstance(value, torch.Tensor) and tuple(value.shape) in shapes:
                migrated['state'][pid][name] = torch.cat((value, value.new_zeros((count, *value.shape[1:]))))
    return output, migrated


def migrate_boundary_checkpoint(source, destination):
    from ..dataset.fim_utils import read_fim_metadata, write_fim_metadata
    source, destination = Path(source).resolve(), Path(destination).resolve()
    cfg = read_fim_metadata(source)
    if cfg.data.fim_protocol_version != 2:
        raise ValueError('Expected a protocol-2 source checkpoint')
    if destination.exists():
        raise FileExistsError(f'Refusing to overwrite migration destination: {destination}')
    required = ('pytorch_model.bin', 'optimizer.bin', 'scheduler.bin', 'custom_checkpoint_0.pkl')
    for name in required:
        if not (source/name).is_file():
            raise ValueError(f'Incomplete checkpoint: {name}')
    tok = torch.load(source/'custom_checkpoint_0.pkl', weights_only=False, map_location='cpu')
    if tok.get('fim_protocol_version', 2) != 2:
        raise ValueError('Source tokenizer protocol disagrees with metadata')
    old_size = tok['vocab_size_in'] + 133
    state = torch.load(source/'pytorch_model.bin', weights_only=True, map_location='cpu')
    opt = torch.load(source/'optimizer.bin', weights_only=False, map_location='cpu')
    output, migrated = append_boundary_rows(state, opt, old_size, old_size+4)
    changed = []
    for key,value in state.items():
        actual = output[key]
        assert torch.equal(actual[:old_size] if actual.shape != value.shape else actual, value), key
        if actual.shape != value.shape:
            changed.append(key)
    moments = []
    for pid,buffers in opt['state'].items():
        for name,value in buffers.items():
            actual = migrated['state'][pid][name]
            if isinstance(value,torch.Tensor):
                assert torch.equal(actual[:old_size] if actual.shape != value.shape else actual,value), (pid,name)
                if actual.shape != value.shape:
                    assert actual[old_size:].count_nonzero() == 0
                    moments.append([pid,name])
    destination.mkdir(parents=True)
    rewritten = {'pytorch_model.bin','optimizer.bin','custom_checkpoint_0.pkl','fim_model.marker','fim_train_config.yaml'}
    for path in source.iterdir():
        if path.is_file() and path.name not in rewritten:
            shutil.copy2(path,destination/path.name)
    torch.save(output,destination/'pytorch_model.bin')
    torch.save(migrated,destination/'optimizer.bin')
    tok['fim_protocol_version'] = 3
    torch.save(tok,destination/'custom_checkpoint_0.pkl')
    cfg.data.fim_protocol_version = 3
    # The saved OmegaConf from protocol 2 predates this field.
    from omegaconf import open_dict
    with open_dict(cfg.data):
        cfg.data.fim_boundary_curriculum = True
    write_fim_metadata(destination,cfg)
    assert (source/'scheduler.bin').read_bytes() == (destination/'scheduler.bin').read_bytes()
    report = dict(source=str(source),destination=str(destination),old_vocab=old_size,new_vocab=old_size+4,
                  changed_weights=changed,expanded_moments=moments,old_weights_and_moments_exact=True,
                  new_moments_zero=True,scheduler_byte_identical=True)
    (destination/'boundary_migration.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    return report


def migrate_history_checkpoint(source, destination):
    """Copy protocol 3 to a protocol-4 bootstrap; retain training progress."""
    from omegaconf import open_dict
    from ..dataset.fim_utils import read_fim_metadata, write_fim_metadata
    from ..tokenizer import Tokenizer

    source, destination = Path(source).resolve(), Path(destination).resolve()
    if destination.exists():
        raise FileExistsError(f'Refusing to overwrite migration destination: {destination}')
    if source in destination.parents:
        raise ValueError('Migration destination must be outside the source checkpoint')
    required = ('pytorch_model.bin', 'optimizer.bin', 'scheduler.bin', 'custom_checkpoint_0.pkl',
                'fim_train_config.yaml', 'fim_model.marker', 'random_states_0.pkl')
    for name in required:
        if not (source/name).is_file() or not (source/name).stat().st_size:
            raise ValueError(f'Incomplete checkpoint: {name}')
    cfg = read_fim_metadata(source)
    tok_state = torch.load(source/'custom_checkpoint_0.pkl', weights_only=False, map_location='cpu')
    if cfg.data.fim_protocol_version != 3 or tok_state.get('fim_protocol_version') != 3:
        raise ValueError('History migration requires matching protocol-3 metadata and tokenizer')
    tok = Tokenizer()
    tok.load_state_dict(tok_state)
    old_size = tok.vocab_size_fim
    state = torch.load(source/'pytorch_model.bin', weights_only=True, map_location='cpu')
    opt = torch.load(source/'optimizer.bin', weights_only=False, map_location='cpu')
    output, migrated = append_history_rows(state, opt, old_size, old_size+1)
    changed, moments = [], []
    for key, value in state.items():
        actual = output[key]
        if not torch.equal(actual[:old_size] if actual.shape != value.shape else actual, value):
            raise RuntimeError(f'Original weights changed during migration: {key}')
        if actual.shape != value.shape:
            changed.append(key)
    for pid, buffers in opt['state'].items():
        for name, value in buffers.items():
            actual = migrated['state'][pid][name]
            if isinstance(value, torch.Tensor):
                if not torch.equal(actual[:old_size] if actual.shape != value.shape else actual, value):
                    raise RuntimeError(f'Original optimizer state changed: {pid}/{name}')
                if actual.shape != value.shape:
                    if actual[old_size:].count_nonzero():
                        raise RuntimeError(f'Nonzero new optimizer rows: {pid}/{name}')
                    moments.append([pid, name])
    cfg.data.fim_protocol_version = 4
    with open_dict(cfg.data):
        cfg.data.fim_history_len = 384
        cfg.data.fim_history_ms = 4000.0
        cfg.data.fim_history_dropout = .1
        cfg.data.tgt_seq_len += 384
    cfg.optim.reset_lr_schedule = False
    tok_state['fim_protocol_version'] = 4
    destination.mkdir(parents=True)
    rewritten = {'pytorch_model.bin', 'optimizer.bin', 'custom_checkpoint_0.pkl',
                 'fim_model.marker', 'fim_train_config.yaml'}
    for path in source.iterdir():
        if path.is_file() and path.name not in rewritten:
            shutil.copy2(path, destination/path.name)
    torch.save(output, destination/'pytorch_model.bin')
    torch.save(migrated, destination/'optimizer.bin')
    torch.save(tok_state, destination/'custom_checkpoint_0.pkl')
    for name in ('scheduler.bin', 'random_states_0.pkl'):
        if (source/name).read_bytes() != (destination/name).read_bytes():
            raise RuntimeError(f'Resume state copy differs: {name}')
    scheduler = torch.load(source/'scheduler.bin', weights_only=False, map_location='cpu')
    report = dict(source=str(source), destination=str(destination), step=int(scheduler['last_epoch']),
                  old_vocab=old_size, new_vocab=old_size+1, changed_weights=changed,
                  expanded_moments=moments, old_weights_and_moments_exact=True,
                  new_moments_zero=True, scheduler_byte_identical=True, rng_byte_identical=True,
                  history_training='past_ground_truth_bootstrap', trained_with_history=False)
    (destination/'history_migration.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    # Publish valid metadata last, after every resume component has been saved.
    write_fim_metadata(destination, cfg)
    return report


def migrate_stream_checkpoint(source, destination):
    """Create an isolated protocol-6 warm start from a paired-audio P5 checkpoint."""
    from omegaconf import open_dict

    from ..dataset.fim_utils import read_fim_metadata, write_fim_metadata
    from ..event import Event, EventType
    from ..tokenizer import Tokenizer
    from .model_utils import token_row_mapping

    source, destination = Path(source).resolve(), Path(destination).resolve()
    if destination.exists():
        raise FileExistsError(f'Refusing to overwrite migration destination: {destination}')
    if source in destination.parents:
        raise ValueError('Migration destination must be outside the source checkpoint')
    required = (
        'pytorch_model.bin', 'optimizer.bin', 'scheduler.bin', 'custom_checkpoint_0.pkl',
        'fim_train_config.yaml', 'fim_model.marker', 'random_states_0.pkl',
    )
    for name in required:
        if not (source / name).is_file() or not (source / name).stat().st_size:
            raise ValueError(f'Incomplete source checkpoint: {name}')

    cfg = read_fim_metadata(source)
    if cfg.data.fim_protocol_version != 5 or not cfg.data.fim_reference_audio_enabled:
        raise ValueError('Continuous stream migration requires a paired-audio protocol-5 checkpoint')
    tokenizer_state = torch.load(source / 'custom_checkpoint_0.pkl', weights_only=False, map_location='cpu')
    if tokenizer_state.get('fim_protocol_version') != 5:
        raise ValueError('Source tokenizer protocol disagrees with protocol-5 metadata')

    source_tokenizer = Tokenizer()
    source_tokenizer.load_state_dict(tokenizer_state)
    target_state = dict(tokenizer_state)
    target_state['fim_protocol_version'] = 6
    target_tokenizer = Tokenizer()
    target_tokenizer.load_state_dict(target_state)
    old_size, new_size = source_tokenizer.vocab_size_fim, target_tokenizer.vocab_size_fim
    if new_size - old_size != target_tokenizer.STREAM_TIME_DELTA_LEVELS + 3:
        raise ValueError('Protocol-6 stream vocabulary layout is not append-only')

    model_state = torch.load(source / 'pytorch_model.bin', weights_only=True, map_location='cpu')
    optimizer_state = torch.load(source / 'optimizer.bin', weights_only=False, map_location='cpu')
    expanded_model, expanded_optimizer = _append_vocab_rows(
        model_state, optimizer_state, old_size, new_size,
    )
    mapping = token_row_mapping(source_tokenizer, target_tokenizer)
    stream_ids = list(range(target_tokenizer.stream_time_delta_start, target_tokenizer.end_hole_id + 1))
    stream_ids.extend((target_tokenizer.timing_context_id, target_tokenizer.timing_context_end_id))
    if not all(token_id in mapping for token_id in stream_ids):
        raise ValueError('Source TIME_SHIFT vocabulary cannot initialize all P6 stream rows')
    for name in VOCAB_WEIGHTS & model_state.keys():
        for target_id in stream_ids:
            source_id = mapping[target_id]
            expanded_model[name][target_id] = model_state[name][source_id]

    cfg.data.fim_protocol_version = 6
    with open_dict(cfg.data):
        cfg.data.fim_stream_enabled = True
        cfg.data.fim_stream_time_delta_max_ms = 16000
        cfg.data.fim_stream_max_tokens = 8192
        cfg.data.fim_stream_train_segment_tokens = 1024
        cfg.data.fim_stream_memory_tokens = 4096
        cfg.data.fim_stream_audio_overlap_frames = 128
        cfg.data.fim_mid_len = 8192
        cfg.data.tgt_seq_len = 12288
    cfg.optim.reset_lr_schedule = False

    destination.mkdir(parents=True)
    rewritten = {
        'pytorch_model.bin', 'optimizer.bin', 'custom_checkpoint_0.pkl',
        'fim_model.marker', 'fim_train_config.yaml',
    }
    for path in source.iterdir():
        if path.is_file() and path.name not in rewritten:
            shutil.copy2(path, destination / path.name)
    torch.save(expanded_model, destination / 'pytorch_model.bin')
    torch.save(expanded_optimizer, destination / 'optimizer.bin')
    torch.save(target_state, destination / 'custom_checkpoint_0.pkl')
    for name in ('scheduler.bin', 'random_states_0.pkl'):
        if (source / name).read_bytes() != (destination / name).read_bytes():
            raise RuntimeError(f'Resume state copy differs: {name}')

    old_rows_exact = all(torch.equal(expanded_model[name][:old_size], model_state[name])
                         for name in VOCAB_WEIGHTS & model_state.keys())
    zero_moments = True
    expanded_moments = []
    for pid, buffers in optimizer_state.get('state', {}).items():
        for name, value in buffers.items():
            moved = expanded_optimizer['state'][pid][name]
            if isinstance(value, torch.Tensor) and moved.shape != value.shape:
                zero_moments &= moved[old_size:].count_nonzero().item() == 0
                expanded_moments.append([pid, name])
    if not old_rows_exact or not zero_moments:
        raise RuntimeError('P5 weights or optimizer rows changed during P6 migration')

    scheduler = torch.load(source / 'scheduler.bin', weights_only=False, map_location='cpu')
    report = {
        'source': str(source), 'destination': str(destination),
        'step': int(scheduler['last_epoch']), 'old_vocab': old_size, 'new_vocab': new_size,
        'stream_rows_initialized_from_time_shift': target_tokenizer.STREAM_TIME_DELTA_LEVELS,
        'end_hole_initialized_from_eos': True,
        'timing_context_markers_initialized_from_observed_anchor_markers': True,
        'expanded_moments': expanded_moments,
        'old_weights_and_moments_exact': old_rows_exact,
        'new_moments_zero': zero_moments,
        'scheduler_byte_identical': True, 'rng_byte_identical': True,
        'optimizer_updates': 0,
    }
    (destination / 'stream_migration.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    write_fim_metadata(destination, cfg)
    return report


def migrate_self_feed_checkpoint(source, destination):
    """Create an isolated protocol-7 warm start from a P6 stream checkpoint."""
    from omegaconf import open_dict

    from ..dataset.fim_utils import read_fim_metadata, write_fim_metadata
    from ..tokenizer import Tokenizer
    from .model_utils import token_row_mapping

    source, destination = Path(source).resolve(), Path(destination).resolve()
    if destination.exists():
        raise FileExistsError(f'Refusing to overwrite migration destination: {destination}')
    if source in destination.parents:
        raise ValueError('Migration destination must be outside the source checkpoint')
    required = (
        'pytorch_model.bin', 'optimizer.bin', 'scheduler.bin', 'custom_checkpoint_0.pkl',
        'fim_train_config.yaml', 'fim_model.marker', 'random_states_0.pkl',
    )
    for name in required:
        if not (source / name).is_file() or not (source / name).stat().st_size:
            raise ValueError(f'Incomplete source checkpoint: {name}')

    cfg = read_fim_metadata(source)
    if (cfg.data.fim_protocol_version != 6
            or not cfg.data.fim_reference_audio_enabled
            or not cfg.data.fim_stream_enabled):
        raise ValueError('Self-feed migration requires a paired-audio protocol-6 stream checkpoint')
    tokenizer_state = torch.load(
        source / 'custom_checkpoint_0.pkl', weights_only=False, map_location='cpu',
    )
    if tokenizer_state.get('fim_protocol_version') != 6:
        raise ValueError('Source tokenizer protocol disagrees with protocol-6 metadata')

    source_tokenizer = Tokenizer()
    source_tokenizer.load_state_dict(tokenizer_state)
    target_tokenizer_state = dict(tokenizer_state)
    target_tokenizer_state['fim_protocol_version'] = 7
    target_tokenizer = Tokenizer()
    target_tokenizer.load_state_dict(target_tokenizer_state)
    old_size, new_size = source_tokenizer.vocab_size_fim, target_tokenizer.vocab_size_fim
    if new_size != old_size + 1 or target_tokenizer.self_history_id != old_size:
        raise ValueError('Protocol-7 self-history token must append exactly one vocabulary row')

    model_state = torch.load(source / 'pytorch_model.bin', weights_only=True, map_location='cpu')
    optimizer_state = torch.load(source / 'optimizer.bin', weights_only=False, map_location='cpu')
    expanded_model, expanded_optimizer = _append_vocab_rows(
        model_state, optimizer_state, old_size, new_size,
    )
    for name in VOCAB_WEIGHTS & model_state.keys():
        expanded_model[name][target_tokenizer.self_history_id] = model_state[name][
            source_tokenizer.history_id
        ]

    with open_dict(cfg.data):
        cfg.data.fim_protocol_version = 7
        cfg.data.fim_stream_enabled = True
        cfg.data.fim_self_feed_probability = 0.1
        cfg.data.fim_self_feed_window_seconds = 4.0
        cfg.data.fim_self_feed_max_tokens = 1024
    cfg.optim.reset_lr_schedule = False

    destination.mkdir(parents=True)
    rewritten = {
        'pytorch_model.bin', 'optimizer.bin', 'custom_checkpoint_0.pkl',
        'fim_model.marker', 'fim_train_config.yaml',
    }
    for path in source.iterdir():
        if path.is_file() and path.name not in rewritten:
            shutil.copy2(path, destination / path.name)
    torch.save(expanded_model, destination / 'pytorch_model.bin')
    torch.save(expanded_optimizer, destination / 'optimizer.bin')
    torch.save(target_tokenizer_state, destination / 'custom_checkpoint_0.pkl')
    for name in ('scheduler.bin', 'random_states_0.pkl'):
        if (source / name).read_bytes() != (destination / name).read_bytes():
            raise RuntimeError(f'Resume state copy differs: {name}')

    old_rows_exact = all(
        torch.equal(expanded_model[name][:old_size], model_state[name])
        for name in VOCAB_WEIGHTS & model_state.keys()
    )
    history_row_exact = all(
        torch.equal(expanded_model[name][target_tokenizer.self_history_id],
                    model_state[name][source_tokenizer.history_id])
        for name in VOCAB_WEIGHTS & model_state.keys()
    )
    zero_moments = True
    expanded_moments = []
    for pid, buffers in optimizer_state.get('state', {}).items():
        for name, value in buffers.items():
            moved = expanded_optimizer['state'][pid][name]
            if isinstance(value, torch.Tensor) and moved.shape != value.shape:
                zero_moments &= moved[old_size:].count_nonzero().item() == 0
                expanded_moments.append([pid, name])
    if not old_rows_exact or not history_row_exact or not zero_moments:
        raise RuntimeError('P6 rows or P7 self-history migration invariants failed')

    scheduler = torch.load(source / 'scheduler.bin', weights_only=False, map_location='cpu')
    report = {
        'source': str(source), 'destination': str(destination),
        'step': int(scheduler['last_epoch']), 'old_vocab': old_size, 'new_vocab': new_size,
        'self_history_row_initialized_from_history': history_row_exact,
        'old_weights_and_moments_exact': old_rows_exact,
        'new_moments_zero': zero_moments,
        'expanded_moments': expanded_moments,
        'scheduler_byte_identical': True, 'rng_byte_identical': True,
        'optimizer_updates': 0, 'lr_schedule_reset': False,
    }
    (destination / 'self_feed_migration.json').write_text(
        json.dumps(report, indent=2), encoding='utf-8',
    )
    write_fim_metadata(destination, cfg)
    return report

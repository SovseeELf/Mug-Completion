import multiprocessing
import time
from multiprocessing.managers import Namespace
from pathlib import Path

import torch
import numpy as np
from torch.optim import Optimizer
from torch.utils.data import DataLoader, IterableDataset, default_collate
from torch.optim.lr_scheduler import (
    LRScheduler,
    SequentialLR,
    LinearLR,
    CosineAnnealingLR, ConstantLR,
)
from transformers.utils import cached_file

from ..dataset.osu_parser import OsuParser
from ..event import Event, EventType
from ..model.configuration_mapperatorinator import MapperatorinatorConfig
from ..model.modeling_mapperatorinator import Mapperatorinator
from ..tokenizer import Tokenizer
from ..config import TrainConfig


def get_shared_training_state() -> Namespace:
    mgr = multiprocessing.Manager()
    shared = mgr.Namespace()
    shared.current_train_step = 1
    shared.current_epoch = 1
    shared.last_log = time.time()
    shared.current_loss = np.inf
    shared.best_loss = np.inf
    return shared


def _get_model_config(
        args: TrainConfig,
        tokenizer: Tokenizer,
        dtype: torch.dtype,
        attn_implementation: str,
    ) -> MapperatorinatorConfig:
    if getattr(args.data, "fim_stream_enabled", False):
        rhythm_token_start = tokenizer.stream_time_delta_start
        rhythm_token_end = tokenizer.end_hole_id
    else:
        rhythm_token_start = tokenizer.event_start[EventType.TIME_SHIFT]
        rhythm_token_end = tokenizer.event_end[EventType.TIME_SHIFT]
    return MapperatorinatorConfig(
        backbone_model_name=args.model.name,
        backbone_overwrite=args.model.overwrite,
        backbone_add_config=args.model.add_config,
        # FIM mode: the output head / decoder embedding must also cover the
        # 3 FIM delimiters (<PRE>/<SUF>/<MID>) that live above vocab_size_in.
        # In non-FIM mode vocab_size_fim == vocab_size_in (no change) — wait,
        # non-FIM vocab_size_fim is still +3; only widen when fim_mode is on.
        vocab_size_in=(tokenizer.vocab_size_fim if getattr(args.data, "fim_mode", False)
                       else tokenizer.vocab_size_in),
        vocab_size_out=(tokenizer.vocab_size_fim if getattr(args.data, "fim_mode", False)
                        else tokenizer.vocab_size_out),
        num_classes=tokenizer.num_classes,
        num_mappers=tokenizer.num_mapper_classes,
        input_features=args.model.input_features,
        input_raw_wave=args.model.input_raw_wave,
        project_encoder_input=args.model.project_encoder_input,
        embed_decoder_input=args.model.embed_decoder_input,
        do_style_embed=args.model.do_style_embed,
        do_difficulty_embed=args.model.do_difficulty_embed,
        do_mapper_embed=args.model.do_mapper_embed,
        do_song_position_embed=args.model.do_song_position_embed,
        cond_dim=args.model.cond_dim,
        cond_size=args.model.cond_size,
        suffix_cond_dim=args.model.suffix_cond_dim,
        spectrogram_implementation=args.model.spectrogram.implementation,
        spectrogram_log_scale=args.model.spectrogram.log_scale,
        sample_rate=args.model.spectrogram.sample_rate,
        n_fft=args.model.spectrogram.n_fft,
        n_mels=args.model.spectrogram.n_mels,
        hop_length=args.model.spectrogram.hop_length,
        f_min=args.model.spectrogram.f_min,
        f_max=args.model.spectrogram.f_max,
        pad_mode=args.model.spectrogram.pad_mode,
        rhythm_weight=args.data.rhythm_weight,
        rhythm_token_start=rhythm_token_start,
        rhythm_token_end=rhythm_token_end,
        label_smoothing=args.data.label_smoothing,
        native_context_revision=getattr(args.data, 'native_context_revision', 0),
        style_context_revision=getattr(args.data, 'style_context_revision', 0),
        style_context_config=dict(getattr(args.data, 'style_context_config', {}) or {}),
        anchor_context_revision=getattr(args.data,'anchor_context_revision',0),
        anchor_context_config=dict(getattr(args.data,'anchor_context_config',{}) or {}),
        native_context_config=dict(
            unit_frames=getattr(args.data, 'native_context_unit_frames', 500),
            tokens_per_unit=getattr(args.data, 'native_context_tokens_per_unit', 16),
            max_tokens=getattr(args.data, 'native_context_max_tokens', 8192),
            unit_batch_size=getattr(args.data, 'native_context_unit_batch_size', 4)),
        src_seq_len=args.data.src_seq_len,
        tgt_seq_len=args.data.tgt_seq_len,
        rope_type=args.model.rope_type,
        rope_encoder_scaling_factor=args.model.rope_encoder_scaling_factor,
        rope_decoder_scaling_factor=args.model.rope_decoder_scaling_factor,
        rope_scaling=args.model.rope_scaling,
        deterministic_flash_attn=args.model.deterministic_flash_attn,
        attention_bias=args.model.attention_bias,
        global_attn_every_n_layers=args.model.global_attn_every_n_layers,
        local_attention=args.model.local_attention,
        local_rope_theta=args.model.local_rope_theta,
        global_rope_theta=args.model.global_rope_theta,
        pad_token_id=tokenizer.pad_id,
        bos_token_id=tokenizer.sos_id,
        eos_token_id=tokenizer.eos_id,
        decoder_start_token_id=tokenizer.sos_id,
        max_length=args.data.tgt_seq_len,
        dtype=dtype,
        attn_implementation=attn_implementation,
    )


def _get_model(
        args: TrainConfig,
        tokenizer: Tokenizer,
        dtype: torch.dtype,
        attn_implementation: str,
) -> Mapperatorinator:
    model = Mapperatorinator(_get_model_config(
        args,
        tokenizer,
        dtype,
        attn_implementation,
    ))
    revision = getattr(args.data, 'head_pattern_revision', 0)
    if revision:
        if (revision != 1 or args.data.fim_protocol_version != 5 or args.data.types_first
                or not hasattr(model, 'style_context_encoder') or hasattr(model, 'anchor_context_encoder')
                or args.data.style_joint_decoder_layers):
            raise ValueError('Head pattern revision 1 requires frozen-style sliced P5')
        from ..model.head_pattern import HeadPatternReader
        model.head_pattern = HeadPatternReader(
            model.config.hidden_size, tokenizer,
            2000 * model.config.hop_length / model.config.sample_rate,
        )
        model.requires_grad_(False)
        model.head_pattern.requires_grad_(True)
        model.train(model.training)
    return model


def _precision_to_dtype(precision: str) -> torch.dtype:
    if precision == "fp32":
        return torch.float32
    elif precision == "fp16":
        return torch.float16
    elif precision == "bf16":
        return torch.bfloat16
    elif precision == "amp":
        return torch.float32  # Handled separately with autocast
    else:
        raise ValueError(f"Unsupported precision: {precision}")


def _normalize_ckpt_path(ckpt_path: str | Path | None) -> str | Path | None:
    if not ckpt_path:
        return None

    path = Path(ckpt_path)
    return path if path.exists() else str(ckpt_path)


def _is_local_custom_checkpoint(ckpt_path: str | Path | None) -> bool:
    return isinstance(ckpt_path, Path) and (ckpt_path / "pytorch_model.bin").exists() and (ckpt_path / "custom_checkpoint_0.pkl").exists()


def _format_model_source(ckpt_path: str | Path | None, subfolder: str | None = None) -> str:
    if not ckpt_path:
        return ""

    source = ckpt_path.as_posix() if isinstance(ckpt_path, Path) else str(ckpt_path)
    return f"{source}/{subfolder}" if subfolder else source


def resolve_model_checkpoint_path(
        ckpt_path: str | Path | None,
        gamemode: int | None = None,
        auto_select_gamemode_model: bool = True,
) -> tuple[str | Path | None, str | None]:
    ckpt_path = _normalize_ckpt_path(ckpt_path)
    if not ckpt_path or gamemode is None or not auto_select_gamemode_model:
        return ckpt_path, ""

    subfolder = f"gamemode={gamemode}"

    if isinstance(ckpt_path, Path):
        gamemode_path = ckpt_path / subfolder
        if gamemode_path.is_dir():
            return gamemode_path, None
        return ckpt_path, ""

    try:
        subdir_tokenizer = cached_file(
            ckpt_path,
            "tokenizer.json",
            subfolder=subfolder,
            _raise_exceptions_for_gated_repo=False,
            _raise_exceptions_for_missing_entries=False,
            _raise_exceptions_for_connection_errors=False,
        )
    except Exception:
        subdir_tokenizer = None

    if subdir_tokenizer is not None:
        return ckpt_path, subfolder

    return ckpt_path, ""


def load_model(ckpt_path: str | Path | None, t5_args: TrainConfig, device, precision: str = "fp32", attn_implementation: str = "sdpa",
               eval_mode: bool = True, pickle_module=None, gamemode: int | None = None,
               auto_select_gamemode_model: bool = True):
    model_loader, tokenizer_loader = load_model_loaders(
        ckpt_path,
        t5_args,
        device,
        precision,
        attn_implementation,
        eval_mode,
        pickle_module,
        gamemode=gamemode,
        auto_select_gamemode_model=auto_select_gamemode_model,
    )
    return model_loader(), tokenizer_loader()


def migrate_checkpoint_vocab(ckpt_path: Path, target_state_dict) -> Path:
    """Ensure a local checkpoint's vocab-sized tensors match the target model.

    Accelerate's load_state cannot ignore size mismatches, so when the FIM
    vocabulary grew (new markers / RANGE_TIME block), we expand the saved
    tensors in a MIGRATED COPY of the checkpoint and return its path.
    Returns the original path when nothing needs changing."""
    import torch as _torch
    state = _torch.load(ckpt_path / "pytorch_model.bin", weights_only=True, map_location="cpu")
    changed = False
    # old-first-dim -> new-first-dim map (for optimizer buffer migration)
    target_state_dict_shapes = {}
    for key, value in list(state.items()):
        if key not in target_state_dict:
            continue
        old_shape = tuple(value.shape)
        new_shape = tuple(target_state_dict[key].shape)
        if old_shape == new_shape or len(old_shape) < 1 or old_shape[0] >= new_shape[0]:
            continue
        if new_shape[1:] != old_shape[1:]:
            continue  # only first-dim growth (vocab) is migratable
        target_state_dict_shapes[old_shape[0]] = new_shape[0]
        old = value.float().cpu()
        mean = old.mean(dim=0, keepdim=True)
        std = old.std(dim=0, keepdim=True).clamp(min=1e-4) if old.ndim > 1 else None
        if std is not None:
            extra = mean + std * _torch.randn(*[new_shape[0] - old_shape[0]] + list(old_shape[1:])) * 0.1
        else:
            # 1-D (e.g. loss_fn.weight): fill with the mean value
            extra = mean.expand(new_shape[0] - old_shape[0]).clone()
        state[key] = _torch.cat([old, extra], dim=0).to(value.dtype)
        print(f"[vocab-migrate] {key}: {old_shape} -> {new_shape}", flush=True)
        changed = True
    if not changed:
        return ckpt_path
    # write a migrated copy next to the original
    new_dir = ckpt_path.parent / (ckpt_path.name + "_vocab4784")
    new_dir.mkdir(exist_ok=True)
    import shutil
    for f in ckpt_path.iterdir():
        if f.name == "pytorch_model.bin":
            continue
        if f.name == "optimizer.bin":
            # expand vocab-sized momentum buffers to match (mean-fill);
            # momentum for the new rows starts at the mean — re-accumulates
            # within a few steps.
            opt_state = _torch.load(f, weights_only=False, map_location="cpu")
            for pid, s in opt_state.get("state", {}).items():
                for bk, bv in list(s.items()):
                    if hasattr(bv, "shape") and len(bv.shape) >= 1 and bv.shape[0] in (4654,):
                        new0 = target_state_dict_shapes.get(bv.shape[0])
                        if new0:
                            if len(bv.shape) == 1:
                                s[bk] = bv.new_zeros(new0)
                                s[bk][:bv.shape[0]] = bv
                            else:
                                ext = bv.mean(dim=0, keepdim=True).expand(new0 - bv.shape[0], *bv.shape[1:]).clone()
                                s[bk] = _torch.cat([bv, ext], dim=0)
            _torch.save(opt_state, new_dir / "optimizer.bin")
            continue
        shutil.copy2(f, new_dir / f.name)
    _torch.save(state, new_dir / "pytorch_model.bin")
    print(f"[vocab-migrate] migrated checkpoint written to {new_dir}")
    return new_dir


def load_model_loaders(
        ckpt_path: str | Path | None,
        t5_args: TrainConfig,
        device,
        precision: str = "fp32",
        attn_implementation: str = "sdpa",
        eval_mode: bool = True,
        pickle_module=None,
        lora_path=None,
        gamemode: int | None = None,
        auto_select_gamemode_model: bool = True,
):
    if not ckpt_path:
        if eval_mode:
            raise ValueError("Model path is empty.")
        else:
            print("No pretrained model path provided, training from scratch.")

    requested_ckpt_path = _normalize_ckpt_path(ckpt_path)
    ckpt_path, ckpt_subfolder = resolve_model_checkpoint_path(
        ckpt_path,
        gamemode=gamemode,
        auto_select_gamemode_model=auto_select_gamemode_model,
    )

    requested_source = _format_model_source(requested_ckpt_path)
    resolved_source = _format_model_source(ckpt_path, ckpt_subfolder)
    if requested_source and requested_source != resolved_source:
        print(f"Using gamemode-specific model checkpoint: {resolved_source}")

    def tokenizer_loader():
        if not ckpt_path:
            tokenizer = get_tokenizer(t5_args)
        elif getattr(t5_args.data, "fim_mode", False):
            # FIM mode: the decoder stream uses a LOCAL vocabulary layout
            # (built from this run's config, incl. the 3 FIM delimiters).
            # A pretrained tokenizer (e.g. the HF base) has a different vocab
            # layout; using it would desync model head vs. dataloader tokens.
            # Rebuild locally so training data and model share one tokenizer.
            tokenizer = get_tokenizer(t5_args)
        elif not _is_local_custom_checkpoint(ckpt_path):
            tokenizer = Tokenizer.from_pretrained(
                ckpt_path.as_posix() if isinstance(ckpt_path, Path) else ckpt_path,
                subfolder=ckpt_subfolder,
            )
        else:
            tokenizer_state = torch.load(ckpt_path / "custom_checkpoint_0.pkl", pickle_module=pickle_module, weights_only=False)
            tokenizer = Tokenizer()
            tokenizer.load_state_dict(tokenizer_state)
        return tokenizer

    tokenizer = tokenizer_loader()

    def model_loader():
        dtype = _precision_to_dtype(precision)
        if not ckpt_path:
            model = _get_model(t5_args, tokenizer, dtype=dtype, attn_implementation=attn_implementation)
            model.to(device=device, dtype=dtype)
        elif getattr(t5_args.data, "fim_mode", False):
            # Keep pretrained event semantics even when the local vocabulary
            # changes size/order. The added FIM rows alone start untrained.
            if _is_local_custom_checkpoint(ckpt_path):
                source_state = torch.load(ckpt_path / "pytorch_model.bin", weights_only=True, map_location="cpu")
                source_tokenizer = Tokenizer()
                source_tokenizer.load_state_dict(torch.load(ckpt_path / "custom_checkpoint_0.pkl",
                                                            weights_only=False, map_location="cpu", pickle_module=pickle_module))
            else:
                source_tokenizer = Tokenizer.from_pretrained(str(ckpt_path), subfolder=ckpt_subfolder)
                source_model = Mapperatorinator.from_pretrained(str(ckpt_path), dtype=dtype,
                                                                attn_implementation=attn_implementation,
                                                                subfolder=ckpt_subfolder)
                source_state = source_model.state_dict()
            model = _get_model(t5_args, tokenizer, dtype=dtype, attn_implementation=attn_implementation)
            source_style = any(key.startswith('style_context_encoder.') for key in source_state)
            target_style = hasattr(model, 'style_context_encoder')
            source_anchor=any(key.startswith('anchor_context_encoder.') for key in source_state)
            target_anchor=hasattr(model,'anchor_context_encoder')
            source_pattern = {key for key in source_state if key.startswith('head_pattern.')}
            target_pattern = {key for key in model.state_dict() if key.startswith('head_pattern.')}
            if source_pattern != target_pattern and (eval_mode or source_pattern or t5_args.checkpoint_path):
                raise ValueError('Head pattern checkpoint is incomplete or conflicts with its recipe')
            if source_anchor!=target_anchor and (eval_mode or source_anchor or t5_args.checkpoint_path):
                raise ValueError('Anchor checkpoint/config disagree; explicit weights-only migration is required')
            if source_anchor and any(('anchor_context_encoder.' in key or '.anchor_context.' in key) and key not in source_state for key in model.state_dict()):
                raise ValueError('Incomplete anchor checkpoint')
            if source_style != target_style and (eval_mode or source_style or t5_args.checkpoint_path):
                raise ValueError('Style checkpoint/config disagree; use a fresh explicit style-adaptation run')
            if source_style and any(key.startswith('style_context_') and key not in source_state
                                    for key in model.state_dict()):
                raise ValueError('Incomplete style checkpoint; refusing random replacement weights')
            if target_style and any(key not in source_state and not key.startswith(('style_context_','anchor_context_encoder.','head_pattern.')) and '.anchor_context.' not in key
                                    for key in model.state_dict()):
                raise ValueError('Style initialization has incomplete P5 backbone weights')
            mapped = remap_vocab_state(source_state, model.state_dict(), token_row_mapping(source_tokenizer, tokenizer))
            model.load_state_dict(mapped, strict=True)
            del mapped, source_state
            if not _is_local_custom_checkpoint(ckpt_path):
                del source_model
            model.to(device=device, dtype=dtype)
            model.generation_config.disable_compile = True
        elif not _is_local_custom_checkpoint(ckpt_path):
            # When suffix conditioning is enabled the encoder input grows by
            # suffix_cond_dim mel channels, so the backbone conv1 shape differs from
            # the checkpoint. FIM uses semantic mapping in the branch above.
            enable_suffix = t5_args.model.suffix_cond_dim > 0
            model = Mapperatorinator.from_pretrained(
                ckpt_path.as_posix() if isinstance(ckpt_path, Path) else ckpt_path,
                config=_get_model_config(t5_args, tokenizer, dtype, attn_implementation) if enable_suffix else None,
                dtype=dtype,
                attn_implementation=attn_implementation,
                subfolder=ckpt_subfolder,
                ignore_mismatched_sizes=enable_suffix,
            )
            model.to(device=device, dtype=dtype)
            model.generation_config.disable_compile = True
        else:
            model_state = torch.load(ckpt_path / "pytorch_model.bin", weights_only=True)
            model = _get_model(t5_args, tokenizer, dtype=dtype, attn_implementation=attn_implementation)
            if t5_args.pretrained_t5_compat:
                del model_state["shared.weight"]
                del model_state["encoder.embed_tokens.weight"]
                del model_state["decoder.embed_tokens.weight"]
                del model_state["lm_head.weight"]
                model.transformer.load_state_dict(model_state, strict=False)
            else:
                # strict=False: the checkpoint may contain lazily-built MelSpectrogram
                # transform buffers (spectrogram.transform.*) that are rebuilt on first
                # forward and are not present in a freshly-instantiated model.
                model.load_state_dict(model_state, strict=False)
            model.to(device=device, dtype=dtype)

        if lora_path is not None:
            try:
                from peft import PeftModel
            except ImportError:
                raise ImportError("Please install the 'peft' library to use LoRA fine-tuning.")
            model = PeftModel.from_pretrained(model, lora_path)
            model = model.merge_and_unload()
            print(f"Loaded LoRA weights from {lora_path}")

        if eval_mode:
            model.eval()

        print(f"Model loaded: {resolved_source} on device {device}")
        return model

    return model_loader, tokenizer_loader


def get_tokenizer(args: TrainConfig) -> Tokenizer:
    return Tokenizer(args)


VOCAB_TENSORS = {'decoder_embedder.weight', 'transformer.model.decoder.embed_tokens.weight',
                 'transformer.proj_out.weight'}


def token_row_mapping(source, target):
    """Map by (event type, value), never by coincident numeric token ids."""
    mapping = {target.pad_id: source.pad_id, target.sos_id: source.sos_id, target.eos_id: source.eos_id}
    for kind, target_range in target.event_range.items():
        source_range = source.event_range.get(kind)
        if source_range is None:
            continue
        for value in range(max(target_range.min_value, source_range.min_value),
                           min(target_range.max_value, source_range.max_value) + 1):
            mapping[target.event_start[kind] + value - target_range.min_value] = (
                source.event_start[kind] + value - source_range.min_value)
    for attr in ('context_sos', 'context_eos'):
        old, new = getattr(source, attr, {}), getattr(target, attr, {})
        mapping.update({new[k]: old[k] for k in new.keys() & old.keys()})
    # These ids are outside ordinary pretrained tensor sizes and are copied
    # only when the source actually contains FIM rows.
    for attr in ('pre_id', 'suf_id', 'mid_id', 'obs_id', 'gap_id'):
        if hasattr(source, attr) and hasattr(target, attr):
            mapping[getattr(target, attr)] = getattr(source, attr)
    if min(getattr(source, 'fim_protocol_version', 2), getattr(target, 'fim_protocol_version', 2)) >= 3:
        for attr in ('head_gap_id', 'tail_gap_id', 'no_left_anchor_id', 'no_right_anchor_id'):
            mapping[getattr(target, attr)] = getattr(source, attr)
    if min(getattr(source, 'fim_protocol_version', 2), getattr(target, 'fim_protocol_version', 2)) >= 4:
        mapping[target.history_id] = source.history_id
    if hasattr(source, 'range_time_start') and hasattr(target, 'range_time_start'):
        for i in range(min(source.RANGE_TIME_LEVELS, target.RANGE_TIME_LEVELS)):
            mapping[target.range_time_start+i] = source.range_time_start+i
    source_protocol = getattr(source, 'fim_protocol_version', 0)
    target_protocol = getattr(target, 'fim_protocol_version', 0)
    if target_protocol >= 6 and source_protocol >= 6:
        if source.STREAM_TIME_DELTA_LEVELS != target.STREAM_TIME_DELTA_LEVELS:
            raise ValueError('P6 checkpoint and tokenizer stream vocabularies differ')
        p6_to_p7 = source_protocol == 6 and target_protocol == 7
        if p6_to_p7:
            if target.vocab_size_fim != source.vocab_size_fim + 1:
                raise ValueError('P6 to P7 must append exactly one self-history row')
            for token_id in range(target.stream_time_delta_start, source.vocab_size_fim):
                mapping[token_id] = token_id
            mapping[target.self_history_id] = source.history_id
        elif source_protocol == target_protocol or (source_protocol == 7 and target_protocol == 8):
            if source.vocab_size_fim != target.vocab_size_fim:
                raise ValueError('Layout-compatible checkpoint and tokenizer vocabularies differ')
            for token_id in range(target.stream_time_delta_start, target.vocab_size_fim):
                mapping[token_id] = token_id
        elif target_protocol == 7 and source_protocol < 6:
            # A legacy warm start gets the new context marker from HISTORY.
            mapping[target.self_history_id] = source.history_id
        else:
            raise ValueError('Unsupported continuous-stream protocol mapping')
    elif target_protocol >= 6 and source_protocol < 6:
        # Only a pre-P6 source uses legacy rows for an initial warm start.
        for ticks in range(target.STREAM_TIME_DELTA_LEVELS):
            try:
                source_id = source.encode(Event(EventType.TIME_SHIFT, ticks))
            except ValueError:
                continue
            mapping[target.stream_time_delta_start + ticks] = source_id
        mapping[target.end_hole_id] = source.eos_id
        mapping[target.timing_context_id] = source.obs_id
        mapping[target.timing_context_end_id] = source.suf_id
        if target_protocol >= 7:
            mapping[target.self_history_id] = source.history_id
    return mapping


def remap_vocab_state(source, target, mapping):
    result = dict(target)
    for key, value in source.items():
        if key not in target or key == 'loss_fn.weight':
            continue
        if key in VOCAB_TENSORS:
            if value.shape[1:] != target[key].shape[1:]:
                raise ValueError(f'Incompatible embedding dimensions: {key}')
            pairs = [(new, old) for new, old in mapping.items()
                     if new < target[key].shape[0] and old < value.shape[0]]
            output = target[key].clone()
            if pairs:
                new, old = zip(*pairs)
                output[list(new)] = value[list(old)].to(output)
            result[key] = output
        elif value.shape == target[key].shape:
            result[key] = value
        else:
            raise ValueError(f'Non-vocabulary checkpoint shape mismatch: {key}')
    return result


def get_micro_batch_size(args):
    micro = getattr(args.optim, 'micro_batch_size', 0)
    if micro > 0:
        return micro
    if args.optim.batch_size == 1:
        return 1  # legacy single-micro-batch configuration
    if args.optim.grad_acc < 1 or args.optim.batch_size % args.optim.grad_acc:
        raise ValueError('batch_size must be divisible by grad_acc; use micro_batch_size explicitly')
    size = args.optim.batch_size // args.optim.grad_acc
    if size < 1:
        raise ValueError('micro batch size must be positive')
    return size


def get_optimizer(model: Mapperatorinator, args: TrainConfig) -> Optimizer:
    if int(getattr(args.data, 'style_joint_decoder_layers', 0)):
        if args.optim.name != 'adamw':
            raise ValueError('P5/style joint training requires AdamW')
        from .style_joint import joint_parameter_groups
        return torch.optim.AdamW(joint_parameter_groups(model, args), lr=args.optim.base_lr)
    named_parameters = list(model.named_parameters())
    if hasattr(model, 'style_context_encoder'):
        named_parameters = [(name, param) for name, param in named_parameters if param.requires_grad]
        allowed = ('head_pattern.',) if hasattr(model, 'head_pattern') else ('style_context_encoder.', 'style_context_reader.')
        if any(not name.startswith(allowed)
               for name, _ in named_parameters):
            raise ValueError('Style adaptation must keep all P5 backbone parameters frozen')
    no_decay = ["bias", "LayerNorm", "layernorm", "layer_norm", "ln"]

    optimizer_grouped_parameters = [
        {
            "params": [
                p
                for n, p in named_parameters
                if not any(nd in n for nd in no_decay)
            ],
            "weight_decay": args.optim.weight_decay,
        },
        {
            "params": [
                p
                for n, p in named_parameters
                if any(nd in n for nd in no_decay)
            ],
            "weight_decay": 0.0,
        },
    ]

    if args.optim.name == 'adamw':
        from torch.optim import AdamW
        optimizer = AdamW(
            optimizer_grouped_parameters,
            lr=args.optim.base_lr,
        )
    elif args.optim.name == 'adamwscale':
        from .copied_utils import AdamWScale
        optimizer = AdamWScale(
            optimizer_grouped_parameters,
            lr=args.optim.base_lr,
        )
    elif args.optim.name == 'adafactor':
        from torch.optim import Adafactor
        optimizer = Adafactor(
            optimizer_grouped_parameters,
            lr=args.optim.base_lr,
        )
    elif args.optim.name == 'muon':
        from .muon_utils import Muon
        """
        Muon is intended to optimize only the internal ≥2D parameters of a network. 
        Embeddings, classifier heads, and scalar or vector parameters should be optimized using AdamW.
        """
        adamw_params = [
            param for name, param in named_parameters
            if (any(kw in name.lower() for kw in {'embed', 'proj_out'}) or param.ndim <= 1)
        ]
        
        adamw_param_set = set(adamw_params)
        muon_params = [
            param for _, param in named_parameters
            if param not in adamw_param_set
        ]
        print(f"Number of parameters for Muon: {len(muon_params)}")
        print(f"Number of parameters for AdamW: {len(adamw_params)}")

        optimizer = Muon(
            muon_params=muon_params,
            lr=args.optim.base_lr,
            adamw_lr=args.optim.base_lr_2,
            adamw_params=adamw_params,
            adamw_betas=(0.90, 0.95),
            adamw_wd=args.optim.weight_decay,
        )
    else:
        raise NotImplementedError

    return optimizer


def get_scheduler(optimizer: Optimizer, args: TrainConfig, accelerator) -> LRScheduler:
    resume_steps = int(getattr(args.optim, 'resume_warmup_steps', 0))
    if resume_steps < 0 or (resume_steps and getattr(args.optim, 'reset_lr_schedule', False)):
        raise ValueError('Resume warmup cannot be negative or combined with a full LR schedule reset')
    step = 0
    schedulers = []
    milestones = []

    if args.optim.warmup_steps > 0:
        schedulers.append(LinearLR(
            optimizer,
            start_factor=0.5,
            end_factor=1,
            total_iters=args.optim.warmup_steps * accelerator.num_processes,
        ))
        step += args.optim.warmup_steps * accelerator.num_processes
        milestones.append(step)

    if args.optim.sustain_steps > 0:
        schedulers.append(ConstantLR(
            optimizer,
            factor=1.0,
            total_iters=args.optim.sustain_steps * accelerator.num_processes,
        ))
        step += args.optim.sustain_steps * accelerator.num_processes
        milestones.append(step)

    if args.optim.lr_scheduler == "constant":
        schedulers.append(ConstantLR(optimizer, factor=1.0, total_iters=1))
    elif args.optim.lr_scheduler == "cosine":
        schedulers.append(CosineAnnealingLR(
            optimizer,
            T_max=args.optim.total_steps * accelerator.num_processes - step,
            eta_min=args.optim.final_cosine,
        ))
    elif args.optim.lr_scheduler == "linear":
        schedulers.append(LinearLR(
            optimizer,
            start_factor=1.0,
            end_factor=args.optim.final_cosine / args.optim.base_lr,
            total_iters=args.optim.total_steps * accelerator.num_processes - step,
        ))

    scheduler = SequentialLR(
        optimizer,
        schedulers=schedulers,
        milestones=milestones,
    )

    if resume_steps:
        from .resume_warmup import ResumeWarmupLR
        scheduler = ResumeWarmupLR(scheduler,
            int(args.optim.resume_warmup_start_step) * accelerator.num_processes,
            resume_steps * accelerator.num_processes,
            float(args.optim.resume_warmup_start_factor))
    return scheduler


def get_dataset(args: TrainConfig, **kwargs) -> IterableDataset:
    if args.data.dataset_type == "ors":
        from ..dataset.ors_dataset import OrsDataset
        return OrsDataset(args=args.data, **kwargs)
    elif args.data.dataset_type == "mmrs":
        from ..dataset.mmrs_dataset import MmrsDataset
        return MmrsDataset(args=args.data, **kwargs)
    elif args.data.dataset_type == "web":
        from ..dataset.web_dataset import WebDataset
        return WebDataset(args=args.data, **kwargs)
    else:
        raise NotImplementedError


def fim_chain_collate(batch):
    """Collate for FIM chain training (batch=1): chain samples pass through
    untouched; anything else falls back to default_collate."""
    if len(batch) == 1 and isinstance(batch[0], dict) and "fim_chain" in batch[0]:
        return batch[0]
    return default_collate(batch)


def get_dataloaders(tokenizer: Tokenizer, args: TrainConfig, shared: Namespace) -> tuple[DataLoader, DataLoader]:
    parser = OsuParser(args, tokenizer)
    datasets = {
        "train": get_dataset(
            args=args,
            test=False,
            parser=parser,
            tokenizer=tokenizer,
            shared=shared,
        ),
        "test": get_dataset(
            args=args,
            test=True,
            parser=parser,
            tokenizer=tokenizer,
            shared=shared,
        ),
    }

    dataloaders = {}
    for split in ["train", "test"]:
        dataset = datasets[split]
        if split=='train' and getattr(args.data,'fim_stateful_sampling',False):
            if args.data.dataset_type!='mmrs' or args.dataloader.num_workers:
                raise ValueError('Committed FIM cursor requires MMRS and num_workers=0')
            from fim_data_cursor import StatefulFIMDataset
            dataset=StatefulFIMDataset(dataset,args.seed)
        # per-micro-step batch; batch=1 (FIM chain mode) stays 1
        batch_size = get_micro_batch_size(args)
        num_indices = args.data.train_dataset_end - args.data.train_dataset_start if split == "train" else args.data.test_dataset_end - args.data.test_dataset_start
        if num_indices < args.dataloader.num_workers:
            print(f"Warning: Number of {split} samples ({num_indices}) is less than the number of dataloader workers ({args.dataloader.num_workers}). Reducing num_workers to {num_indices}.")
            num_workers = num_indices
        else:
            num_workers = args.dataloader.num_workers

        dataloader_kwargs = dict(
            batch_size=batch_size,
            num_workers=num_workers,
            collate_fn=default_collate,
            pin_memory=args.dataloader.pin_memory,
            drop_last=args.dataloader.drop_last,
            persistent_workers=num_workers > 0,
            worker_init_fn=worker_init_fn if args.data.dataset_type in ["ors", "mmrs"] else None,
        )
        if getattr(args.data,'fim_stateful_sampling',False):
            # Iterator construction must not consume the model/dropout RNG.
            dataloader_kwargs['generator']=torch.Generator().manual_seed(int(args.seed or 0))

        if args.dataloader.balancer_buffer_size > 0:
            # Empty the whole balancer buffer into the prefetch buffer, so it starts filling the balancer buffer immediately while training
            dataloader_kwargs["prefetch_factor"] = int(args.dataloader.balancer_buffer_size / batch_size * args.dataloader.balancer_prefetch_factor)
            dataloader_kwargs["batch_size"] = None
            dataloader_kwargs["drop_last"] = None
            dataset = TokenBalancedBatcher(
                dataset,
                batch_size=batch_size,
                buffer_size=args.dataloader.balancer_buffer_size,
            )

        dataloaders[split] = DataLoader(dataset, **dataloader_kwargs)

    return dataloaders["train"], dataloaders["test"]


def worker_init_fn(worker_id: int) -> None:
    """
    Give each dataloader a unique slice of the full dataset.
    """
    worker_info = torch.utils.data.get_worker_info()
    dataset = worker_info.dataset  # the dataset copy in this worker process
    overall_start = dataset.start
    overall_end = dataset.end
    # configure the dataset to only process the split workload
    per_worker = int(
        np.ceil((overall_end - overall_start) / float(worker_info.num_workers)),
    )
    dataset.start = overall_start + worker_id * per_worker
    dataset.end = min(dataset.start + per_worker, overall_end)


class TokenBalancedBatcher(torch.utils.data.IterableDataset):
    def __init__(self, source_dataset, batch_size=16, buffer_size=2048):
        assert buffer_size % batch_size == 0, "Buffer size must be an integer multiple of batch_size."
        self.source_dataset = source_dataset
        self.batch_size = batch_size
        self.buffer_size = buffer_size

    def __iter__(self):
        buffer = []

        for sample in self.source_dataset:
            length = sample["decoder_attention_mask"].sum()
            buffer.append((length, sample))

            if len(buffer) == self.buffer_size:
                yield from self._emit_batches(buffer)
                buffer = []

        if buffer:
            yield from self._emit_batches(buffer)

    def _emit_batches(self, buffer):
        import heapq

        batch_size = self.batch_size
        num_batches = len(buffer) // batch_size
        usable = num_batches * batch_size

        buffer = sorted(buffer[:usable], key=lambda x: x[0], reverse=True)

        batches = [[] for _ in range(num_batches)]
        totals = [0 for _ in range(num_batches)]

        heap = [(0, i) for i in range(num_batches)]
        heapq.heapify(heap)

        for length, sample in buffer:
            total, batch_idx = heapq.heappop(heap)

            batches[batch_idx].append(sample)
            totals[batch_idx] += length

            if len(batches[batch_idx]) < batch_size:
                heapq.heappush(heap, (totals[batch_idx], batch_idx))

        for batch in batches:
            if len(batch) == batch_size:
                yield batch

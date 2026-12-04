import gc
import glob
import os.path
import shutil
import subprocess
import time
from multiprocessing.managers import Namespace
from pathlib import Path

import datasets
import numpy as np
import torch
import wandb
from accelerate import Accelerator
from accelerate.logging import get_logger
from torch import nn
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler
from torch.utils.data import DataLoader

from ..dataset.ors_dataset import LABEL_IGNORE_ID
from ..tokenizer import Tokenizer, EventType, ContextType
from ..model import Mapperatorinator
from .log_utils import Averager
from ..config import TrainConfig

logger = get_logger(__name__)


def maybe_cleanup_wandb_cache(args: TrainConfig):
    if not args.checkpoint.cleanup_wandb_cache_before_save:
        return

    if args.logging.log_with != "wandb":
        return

    wandb_executable = shutil.which("wandb")
    if wandb_executable is None:
        logger.warning("Skipping W&B cache cleanup because the wandb CLI is not available.")
        return

    result = subprocess.run(
        [
            wandb_executable,
            "artifact",
            "cache",
            "cleanup",
            "--remove-temp",
            args.checkpoint.wandb_cache_cleanup_size,
        ],
        check=False,
        capture_output=True,
        text=True,
    )

    if result.returncode != 0:
        logger.warning(
            "W&B cache cleanup failed with exit code %s: %s",
            result.returncode,
            result.stderr.strip() or result.stdout.strip(),
        )
        return

    cleanup_output = result.stdout.strip()
    if cleanup_output:
        logger.info("W&B cache cleanup: %s", cleanup_output)


# Lazily-initialized differentiable MSD proxy (loaded once per process).
# A dict is used so torch.compile / accelerate wrapping never sees it as a
# module attribute that needs pickling.
_MSD_PROXY = {"model": None, "vocab": None}


def _get_msd_proxy(args: TrainConfig, device):
    if _MSD_PROXY["model"] is None:
        import sys
        from pathlib import Path as _P
        sys.path.insert(0, str(_P(__file__).resolve().parents[3]))
        from msd_proxy import MSDProxy

        state = torch.load(args.msd_proxy_path, map_location="cpu", weights_only=True)
        vocab = state["embed.weight"].shape[0]
        d_model = state["embed.weight"].shape[1]
        n_layers = len({k.split(".")[2] for k in state if k.startswith("encoder.layers.")})
        n_heads = state["encoder.layers.0.self_attn.in_proj_weight"].shape[0] // d_model
        proxy = MSDProxy(vocab_size=vocab, d_model=d_model, n_layers=n_layers, n_heads=n_heads)
        proxy.load_state_dict(state)
        proxy = proxy.to(device).eval()
        for p in proxy.parameters():
            p.requires_grad_(False)
        _MSD_PROXY["model"] = proxy
        _MSD_PROXY["vocab"] = vocab
        print(f"Loaded MSD proxy from {args.msd_proxy_path} "
              f"(vocab={vocab}, d={d_model}, L={n_layers}, h={n_heads}, frozen)", flush=True)
    return _MSD_PROXY["model"]


def _msd_auxiliary_loss(outputs, decoder_input_ids, decoder_attention_mask, msd, args: TrainConfig, step: int, device):
    """Differentiable-MSD auxiliary loss (v2: EOS-blocked + per-note).

    v1 failed for three structural reasons, all fixed here:
    1. Density dominated the 8 MSD dims -> gradients took the global density
       shortcut instead of shaping patterns. Fix: per-note normalization —
       target and prediction are both divided by sqrt(note count), so the
       density DOF cancels and only pattern shape remains.
    2. Early-EOS collapse: the loss implicitly rewarded ending early (a
       shorter window trivially lowers the predicted MSD). Fix: the ST
       gradient is zeroed on every EOS/PAD position so the MSD loss can
       never push the model toward termination.
    3. Weight too large: lambda=0.5 was ~1/3 of the total gradient and
       distorted the CE distribution. Now a regularizer-scale 0.05 with a
       longer warmup (config defaults).

    Returns (loss_value, stats_dict).
    """
    if msd is None or args.msd_loss_weight <= 0 or not getattr(args, "msd_proxy_path", ""):
        return None, {}

    proxy = _get_msd_proxy(args, device)

    # Teacher-forcing next-token view: logits[:, :-1] predict input_ids[:, 1:].
    logits = outputs.logits[:, :-1, :]  # (B, T-1, V)
    targets = decoder_input_ids[:, 1:]  # (B, T-1)
    targets_pad = (~decoder_attention_mask[:, 1:]) if decoder_attention_mask is not None else None

    probs = torch.softmax(logits.float(), dim=-1)
    hard = torch.argmax(logits, dim=-1)  # (B, T-1) forward pass tokens
    # Straight-through: hard forward, soft backward.
    one_hot = torch.nn.functional.one_hot(hard, num_classes=probs.shape[-1]).to(probs.dtype)
    st_tokens = one_hot + probs - probs.detach()

    if getattr(args, "msd_block_eos", True):
        # Zero the straight-through gradient on positions whose SAMPLED token
        # is EOS/PAD, and on positions past the true sequence end. This makes
        # the MSD loss blind to termination decisions: it can neither reward
        # nor punish ending early. The forward value is unchanged (hard
        # tokens stay); only d(st)/d(probs) is cut at those positions.
        block = torch.zeros_like(hard, dtype=torch.bool)
        eos_id = _MSD_PROXY.get("eos_id")
        pad_id = _MSD_PROXY.get("pad_id")
        if eos_id is not None:
            block |= (hard == eos_id)
        if pad_id is not None:
            block |= (hard == pad_id)
        if targets_pad is not None:
            block |= targets_pad
        if block.any():
            # detach the ST trick at blocked positions: forward keeps hard
            # tokens, backward gets zero gradient there.
            st_tokens = torch.where(
                block.unsqueeze(-1),
                one_hot,                      # constant in probs -> no grad
                st_tokens,
            )

    # Embed through the (frozen) proxy's embedding table. The main model's
    # logits only cover its own vocab (V_main); the proxy was trained on the
    # full decoder token space (V_proxy >= V_main, ids share a common prefix
    # ordering). Zero-pad the logit space up to the proxy's vocab before the
    # embedding matmul so sampled tokens outside V_main contribute nothing.
    v_main = st_tokens.shape[-1]
    v_proxy = proxy.embed.weight.shape[0]
    if v_main < v_proxy:
        pad = st_tokens.new_zeros(*st_tokens.shape[:-1], v_proxy - v_main)
        st_tokens = torch.cat([st_tokens, pad], dim=-1)
    st_embeds = st_tokens @ proxy.embed.weight.to(st_tokens.dtype)  # (B, T-1, d)

    # Run the proxy's transformer over the embedded sequence.
    B, T, D = st_embeds.shape
    positions = torch.arange(T, device=st_embeds.device).clamp(max=proxy.max_len - 1)
    x = st_embeds + proxy.pos_embed(positions).unsqueeze(0)
    pad_mask = targets_pad if targets_pad is not None else torch.zeros(B, T, dtype=torch.bool, device=x.device)
    x = proxy.encoder(x, src_key_padding_mask=pad_mask)
    x = proxy.norm(x)
    keep = (~pad_mask).unsqueeze(-1).to(x.dtype)
    pooled = (x * keep).sum(dim=1) / keep.sum(dim=1).clamp(min=1.0)
    pred_z = proxy.head(pooled)  # (B, 8) standardized
    pred_msd = pred_z * proxy.msd_std + proxy.msd_mean  # raw units

    true_msd = msd.to(pred_msd.dtype)

    if getattr(args, "msd_per_note", True):
        # Per-note normalization: divide BOTH sides by sqrt(note count).
        # Note count of the true window (from the label tokens): count
        # MANIA_COLUMN tokens among the (non-padded) targets. The
        # prediction's note count is implicitly inside pred_msd; dividing
        # both by the TRUE count makes the target a fixed constant per
        # window, and the gradient can no longer reduce the loss by simply
        # shifting global density.
        note_ids = _MSD_PROXY.get("column_range")
        if note_ids is None:
            per_note = torch.ones_like(true_msd[:, :1])
        else:
            lo, hi = note_ids
            in_range = (targets >= lo) & (targets < hi)
            if targets_pad is not None:
                in_range &= ~targets_pad
            n_notes = in_range.sum(dim=1).clamp(min=1.0).to(pred_msd.dtype)  # (B,)
            per_note = n_notes.unsqueeze(-1).sqrt()
        true_t = true_msd / per_note
        pred_t = pred_msd / per_note
    else:
        true_t = true_msd
        pred_t = pred_msd

    # Standardize the comparison with the proxy's stats (frozen buffers).
    pred_zn = (pred_t - proxy.msd_mean) / proxy.msd_std
    true_zn = (true_t - proxy.msd_mean) / proxy.msd_std

    # Ignore windows whose MSD is all-zero (too short for MinaCalc).
    valid = (msd.abs().sum(dim=1) != 0).to(pred_z.dtype)
    if valid.sum() < 1:
        return None, {}
    per_window = ((pred_zn - true_zn) ** 2).mean(dim=1)  # (B,)
    msd_loss = (per_window * valid).sum() / valid.sum()

    # Linear warmup of the auxiliary weight.
    w = args.msd_loss_weight
    if args.msd_warmup_steps > 0 and step is not None:
        w = w * min(1.0, max(0.0, step / args.msd_warmup_steps))

    return w * msd_loss, {"msd_loss": msd_loss.detach()}


def prepare_row_batch(batch):
    row = batch.pop('fim_row_sample', None)
    tokens = batch.pop('fim_row_target_tokens', None)
    continuation = batch.pop('fim_row_continuation', None)
    cold = batch.pop('fim_row_cold_start', None)
    if row is None:
        return {}
    if not bool(torch.as_tensor(row).all()):
        raise ValueError('A P10 row batch must not mix incompatible sample contracts')
    mask = batch['decoder_attention_mask']
    positions = torch.arange(mask.shape[1], device=mask.device).expand_as(mask)
    length = int(positions.masked_fill(~mask.bool(), 0).max()) + 1
    for key in ('decoder_input_ids', 'decoder_attention_mask', 'labels'):
        batch[key] = batch[key][:, :length]
    result = dict(fim_row_supervision=torch.as_tensor(row).float().mean(),
                fim_row_target_tokens=torch.as_tensor(tokens).float().mean(),
                fim_row_self_feed_used=0.0)
    if continuation is not None:
        result['fim_row_continuation_fraction'] = torch.as_tensor(continuation).float().mean()
    if cold is not None:
        result['fim_row_cold_start_fraction'] = torch.as_tensor(cold).float().mean()
    return result


def forward(model: Mapperatorinator, batch, args: TrainConfig = None, step: int = None):
    cursor=batch.pop('fim_data_cursor',None)
    if cursor is not None:
        from fim_data_cursor import commit_cursor
        commit_cursor(int(cursor.reshape(-1)[0]))
    row_stats = prepare_row_batch(batch)
    # LEAKAGE GUARD: loss-only labels and pipeline metadata must never reach
    # the model (its forward passes **kwargs straight into the transformer).
    # The main model has to reconstruct the chart without ever seeing the
    # MSD target; window metadata is for self-feeding bookkeeping only.
    msd = batch.pop("msd", None)
    batch.pop("window_start_time", None)
    batch.pop("pre_token_span", None)
    batch.pop("special", None)  # metadata dict for special-token build; never a model input

    # FIM cold-start weighting: upweight the first supervised position of
    # each sample (the token the model must emit right after <MID> with no
    # preceding generated content — exactly the inference condition).
    fim_first = batch.pop("fim_first_pos", None)
    fim_loss_mode = getattr(args.data, "fim_loss_mode", "legacy") if args is not None else "legacy"
    balanced_fim = (
        fim_first is not None
        and getattr(args.data, "fim_mode", False)
        and fim_loss_mode == "balanced_start"
    )
    labels = None
    if 'head_pattern_times' in batch:
        batch.pop("labels")
    elif balanced_fim:
        if float(getattr(args.data, "fim_first_token_weight", 1.0)) != 1.0:
            raise ValueError("balanced_start cannot be combined with fim_first_token_weight != 1")
        if "sample_weights" in batch:
            raise ValueError("balanced_start does not support sample_weights")
        labels = batch.pop("labels")
    elif fim_first is not None and getattr(args.data, "fim_mode", False):
        w = float(getattr(args.data, "fim_first_token_weight", 20.0))
        lw = torch.ones_like(batch["labels"], dtype=torch.float32)
        for b in range(lw.shape[0]):
            pos = int(fim_first[b])
            if 0 <= pos < lw.shape[1]:
                lw[b, pos] = w
        batch["loss_weights"] = lw

    category=batch.pop('sampling_category',None)
    outputs = model(**batch)
    if 'head_pattern_times' in batch:
        loss = outputs.loss
        stats = {'loss': loss.detach(), 'head_pattern_loss': loss.detach()}
    elif balanced_fim:
        from .fim_loss import compute_balanced_fim_loss
        base_model = model
        seen = set()
        while not hasattr(base_model, "config"):
            if id(base_model) in seen:
                raise ValueError("cannot locate model config for balanced FIM loss")
            seen.add(id(base_model))
            if hasattr(base_model, "module"):
                base_model = base_model.module
            elif hasattr(base_model, "_orig_mod"):
                base_model = base_model._orig_mod
            else:
                raise ValueError("cannot locate model config for balanced FIM loss")
        config = base_model.config
        # Use the effective legacy criterion, not the requested YAML values:
        # MapperatorinatorConfig currently overrides label_smoothing to 0.0.
        criterion = base_model.loss_fn
        loss, fim_stats = compute_balanced_fim_loss(
            outputs.logits,
            labels,
            fim_first,
            rhythm_token_start=config.rhythm_token_start,
            rhythm_token_end=config.rhythm_token_end,
            rhythm_weight=args.data.rhythm_weight,
            label_smoothing=criterion.label_smoothing,
            class_weights=(criterion.weight if criterion.weight is not None
                           else outputs.logits.new_ones(outputs.logits.shape[-1])),
            start_weight=args.data.fim_start_loss_weight,
            eos_token_id=config.eos_token_id,
        )
        stats = {"loss": loss.detach(), **fim_stats}
        if hasattr(base_model, 'style_context_reader'):
            stats['style_gate'] = base_model.style_context_reader.gate.detach().tanh()
    else:
        loss = outputs.loss
        stats = {"loss": loss.detach()}
    if category is not None:
        names=('head_first','head_later','middle_or_tail')
        key=names[int(category.reshape(-1)[0])]
        stats[key+'_loss']=loss.detach()
        for i,name in enumerate(names):stats['sample_'+name]=(category==i).float().mean()

    # Differentiable-MSD auxiliary loss (only when a proxy is configured).
    if msd is not None and args is not None and getattr(args, "msd_proxy_path", ""):
        aux, aux_stats = _msd_auxiliary_loss(
            outputs,
            batch["decoder_input_ids"],
            batch.get("decoder_attention_mask"),
            msd,
            args,
            step,
            outputs.logits.device,
        )
        if aux is not None:
            loss = loss + aux
            stats.update(aux_stats)
            stats["loss"] = loss.detach()

    stats.update(row_stats)
    return loss, stats


def training_end_step(args: TrainConfig) -> int | float:
    total_steps = int(args.optim.total_steps)
    stop_at_step = int(getattr(args, "stop_at_step", 0) or 0)
    if stop_at_step < 0:
        raise ValueError("stop_at_step cannot be negative")
    if getattr(args, "train_forever", False):
        if stop_at_step:
            raise ValueError("train_forever cannot be combined with stop_at_step")
        return float("inf")
    if stop_at_step > total_steps:
        raise ValueError("stop_at_step cannot exceed optim.total_steps")
    return stop_at_step or total_steps


def forward_eval(model: Mapperatorinator, batch, args: TrainConfig = None):
    prepare_row_batch(batch)
    msd = batch.pop("msd", None)  # loss-only label; never an input
    batch.pop("window_start_time", None)
    batch.pop("pre_token_span", None)
    batch.pop("special", None)
    batch.pop("fim_first_pos", None)
    batch.pop('sampling_category',None)
    batch.pop('fim_data_cursor',None)
    outputs = model(**batch)
    return outputs


def add_prefix(prefix: str, stats: dict[str, float]):
    if prefix == "":
        return stats
    return {f"{prefix}/{k}": v for k, v in stats.items()}


def maybe_save_checkpoint(model, accelerator: Accelerator, args: TrainConfig, shared: Namespace):
    end_step = training_end_step(args)
    completed_step = min(shared.current_train_step, end_step)
    if getattr(shared, "last_checkpoint_step", None) == completed_step:
        return
    if (
            shared.current_train_step >= end_step
            or shared.current_train_step % args.checkpoint.every_steps == 0
            or ((getattr(args.data, 'style_joint_decoder_layers', 0) or getattr(args.data, 'head_pattern_revision', 0))
                and shared.current_train_step == 1)
            or getattr(shared, 'cooperative_stop_requested', False)
    ):
        accelerator.wait_for_everyone()

        if not accelerator.is_main_process:
            return

        if shared.current_loss < shared.best_loss:
            shared.best_loss = shared.current_loss
            is_best = True
        else:
            is_best = False

        maybe_cleanup_wandb_cache(args)

        # Saving T5 has an issue that safe serialization removes shared tensors and then the model can't be loaded.
        output_dir = Path(accelerator.save_state(output_dir=None, safe_serialization=False))
        shared.last_checkpoint_step = completed_step
        shared.last_checkpoint_path = str(output_dir.resolve())

        # FIM marker: lets fill_holes.py auto-select the v32_fim inference
        # config (vocab/geometry) when loading this checkpoint.
        if getattr(args.data, "fim_mode", False):
            from ..dataset.fim_utils import write_fim_metadata
            write_fim_metadata(output_dir, args)

        if args.enable_lora:
            unwrapped_model = accelerator.unwrap_model(model)
            unwrapped_model.save_pretrained(output_dir / "lora")

        wandb_tracker = None
        try:
            wandb_tracker = accelerator.get_tracker("wandb")
        except ValueError:
            pass
        if wandb_tracker is not None:
            art = wandb.Artifact(
                f"osuT5-{wandb.run.id}",
                type="model",
                metadata={
                    "format": "accelerate",
                    "src_seq_len": args.data.src_seq_len,
                    "tgt_seq_len": args.data.tgt_seq_len,
                    "num_classes": args.data.num_classes,
                    "num_diff_classes": args.data.num_diff_classes,
                    "max_difficulty": args.data.max_diff,
                    "class_dropout_prob": args.data.class_dropout_prob,
                    "diff_dropout_prob": args.data.diff_dropout_prob,
                    "spectrogram": args.model.spectrogram,
                    "current_train_step": shared.current_train_step,
                    "current_epoch": shared.current_epoch,
                    "current_loss": shared.current_loss if np.isfinite(shared.current_loss) else None,
                },
            )

            # Iterate over all files in the output_dir and subfolders and add them to the artifact
            for root, _, files in os.walk(output_dir):
                for file in files:
                    file_path = os.path.join(root, file)
                    artifact_path = os.path.relpath(file_path, str(output_dir))
                    art.add_file(file_path, artifact_path)

            wandb.log_artifact(art, aliases=["best"] if is_best else None)
            logger.info(f"Logged checkpoint to wandb: {art.name}")


def maybe_eval(
        model: Mapperatorinator,
        accelerator: Accelerator,
        dataloader: DataLoader,
        tokenizer: Tokenizer,
        args: TrainConfig,
        shared: Namespace,
):
    end_step = training_end_step(args)
    completed_step = min(shared.current_train_step, end_step)
    if getattr(shared, "last_eval_step", None) == completed_step:
        return
    if (
            (shared.current_train_step >= end_step
             or shared.current_train_step % args.eval.every_steps == 0)
            and args.data.test_dataset_end > args.data.test_dataset_start
    ):
        model.eval()

        with torch.no_grad():
            eval_model(model, accelerator, dataloader, tokenizer, args, shared)
        shared.last_eval_step = completed_step

        shared.last_log = time.time()
        model.train()


def maybe_logging(
        model: Mapperatorinator,
        accelerator: Accelerator,
        optimizer: Optimizer,
        averager: Averager,
        args: TrainConfig,
        shared: Namespace,
):
    def extra_stats(args, shared, model, optimizer):
        stats = {}

        if args.logging.weights_l2:
            weights_l2 = (
                    sum(p.detach().norm(2).item() ** 2 for p in model.parameters() if p.requires_grad) ** 0.5
            )
            stats["weights_l2"] = weights_l2

        stats["lr"] = optimizer.param_groups[0]["lr"]
        if (getattr(args.data, 'anchor_context_revision', 0) or getattr(args.data, 'head_pattern_revision', 0)) and torch.cuda.is_available():
            stats['cuda_peak_allocated_mib']=torch.cuda.max_memory_allocated()/2**20
            stats['cuda_peak_reserved_mib']=torch.cuda.max_memory_reserved()/2**20
        if getattr(args.data, 'style_joint_decoder_layers', 0):
            for group in optimizer.param_groups:
                if group.get('group_name') == 'decoder_decay':
                    stats['backbone_lr'] = group['lr']
                elif group.get('group_name') == 'style_decay':stats['style_lr']=group['lr']
                elif group.get('group_name') == 'anchor_decay':stats['anchor_lr']=group['lr']
        stats["seconds_per_step"] = (
                                            time.time() - shared.last_log
                                    ) / args.logging.every_steps

        return stats

    if shared.current_train_step % args.logging.every_steps == 0:
        stats = extra_stats(args, shared, model, optimizer)

        averager.update(stats)
        averaged_stats = averager.average()
        averaged_stats["epoch"] = shared.current_epoch
        averaged_stats = add_prefix("train", averaged_stats)
        accelerator.log(averaged_stats, step=shared.current_train_step)
        averaged_stats["step"] = shared.current_train_step
        logger.info(averaged_stats)

        shared.last_log = time.time()


def maybe_grad_clip_and_grad_calc(
        model: Mapperatorinator,
        accelerator: Accelerator,
        args: TrainConfig,
):
    if args.optim.grad_clip > 0:
        grad_l2 = accelerator.clip_grad_norm_(
            parameters=model.parameters(),
            max_norm=args.optim.grad_clip,
            norm_type=2,
        ).item()
    else:
        grad_l2 = None

    if args.logging.grad_l2:
        if grad_l2 is None:
            grad_l2 = (
                    sum(
                        p.grad.detach().data.norm(2).item() ** 2 for p in model.parameters()
                    )
                    ** 0.5
            )

        return {"grad_l2": grad_l2}
    else:
        return {}


# noinspection PyUnresolvedReferences,PyTypeChecker
def eval_model(
        model: Mapperatorinator,
        accelerator: Accelerator,
        dataloader: DataLoader,
        tokenizer: Tokenizer,
        args: TrainConfig,
        shared: Namespace,
):
    shared.last_log = time.time()
    averager = Averager()

    time_range = range(tokenizer.event_start[EventType.TIME_SHIFT], tokenizer.event_end[EventType.TIME_SHIFT])
    # FIM mode: the model head covers vocab_size_fim (event vocab + 3 FIM
    # delimiters), so the class-weight vector must match that size.
    if getattr(args.data, "fim_mode", False):
        class_weights = torch.ones(tokenizer.vocab_size_fim)
    else:
        class_weights = torch.ones(tokenizer.vocab_size_out)
    class_weights[time_range] = args.data.rhythm_weight
    loss_fn = nn.CrossEntropyLoss(weight=class_weights, reduction="none", ignore_index=LABEL_IGNORE_ID)
    loss_fn = loss_fn.to(accelerator.device)

    all_in_contexts = set()
    for cts in args.data.context_types:
        if isinstance(cts, str):
            all_in_contexts.add(cts)
        else:
            all_in_contexts.update(cts["in"])

    for batch_id, batch in enumerate(dataloader, start=1):
        if batch_id == args.eval.steps * args.optim.grad_acc:
            break

        if isinstance(batch, dict) and "fim_chain" in batch:
            # FIM chain batch (raw dict, batch=1): teacher-forcing eval per
            # hole using the same assembly as training (no self-feed needed
            # for loss — PRE = real islands only keeps it deterministic).
            from .fim_train import eval_fim_chain
            stats = eval_fim_chain(model, batch, tokenizer, args)
            for k, v in stats.items():
                averager.update({k: v.detach() if torch.is_tensor(v) else v})
            continue

        # We can't use the beatmap idx of the test set because these are not known by the model
        batch.pop("beatmap_idx", None)

        outputs = forward_eval(model, batch)

        # Reduce loss over all processes
        loss = outputs.loss
        loss = accelerator.reduce(loss, reduction="mean")

        # Gether labels and predictions over all processes and drop duplicates
        logits = outputs.logits
        preds = torch.argmax(logits, dim=-1)
        labels = batch["labels"]
        accelerator.gather_for_metrics((logits, preds, labels))

        # Calculate accuracy metrics
        if len(args.data.context_types) > 0:
            for cts in args.data.context_types:
                if isinstance(cts, str):
                    cts = {"out": [ContextType.MAP], "in": [cts]}

                ct_index = torch.ones_like(batch['decoder_input_ids'][:, 0], dtype=torch.bool)
                for c in cts["in"]:
                    ct_index &= torch.max(batch['decoder_input_ids'] ==
                                          tokenizer.context_sos[c], dim=1).values
                for c in all_in_contexts - set(cts["in"]):
                    ct_index &= ~torch.max(batch['decoder_input_ids'] ==
                                           tokenizer.context_sos[c], dim=1).values

                if not ct_index.any():
                    continue

                ct_logits = outputs.logits[ct_index]
                ct_preds = preds[ct_index]
                ct_labels = labels[ct_index]
                ct_weights = batch["sample_weights"][ct_index] if "sample_weights" in batch else None
                ct_loss = calc_loss(loss_fn, ct_logits, ct_labels, ct_weights)
                stats = get_stats(ct_loss, ct_preds, ct_labels, tokenizer, args)

                stats = add_prefix(f"{'+'.join(c.value for c in cts['in'])}", stats)

                averager.update(stats)
        else:
            stats = get_stats(loss, preds, labels, tokenizer, args)
            averager.update(stats)

    averager.update({"time": time.time() - shared.last_log})
    averaged_stats = averager.average()
    averaged_stats = add_prefix("test", averaged_stats)
    accelerator.log(averaged_stats, step=shared.current_train_step)
    logger.info(averaged_stats)

    if "test/loss" in averaged_stats:
        shared.current_loss = averaged_stats["test/loss"]


def calc_loss(loss_fn, logits, labels, sample_weights):
    unreduced_loss = loss_fn(torch.swapaxes(logits, 1, -1), labels)
    if sample_weights is not None:
        unreduced_loss *= sample_weights.unsqueeze(1)
    return unreduced_loss.sum() / (labels != LABEL_IGNORE_ID).sum()


def get_stats(loss, preds, labels, tokenizer, args: TrainConfig):
    stats = {"loss": loss.detach(),
             "timing_acc": acc_range(preds, labels, tokenizer.event_start[EventType.TIME_SHIFT],
                                     tokenizer.event_end[EventType.TIME_SHIFT]),
             "fuzzy_timing_acc": fuzzy_acc_range(preds, labels, tokenizer.event_start[EventType.TIME_SHIFT],
                                                 tokenizer.event_end[EventType.TIME_SHIFT], 2),
             "hitsound_acc": acc_range(preds, labels, tokenizer.event_start[EventType.HITSOUND],
                                       tokenizer.event_end[EventType.HITSOUND]),
             "volume_acc": acc_range(preds, labels, tokenizer.event_start[EventType.VOLUME],
                                     tokenizer.event_end[EventType.VOLUME]),
             "other_acc": acc_range(preds, labels, tokenizer.event_end[EventType.VOLUME],
                                    tokenizer.event_end[EventType.VOLUME] + tokenizer.vocab_size_out)}
    if args.data.add_positions:
        if args.data.position_split_axes:
            stats["position_acc"] = acc_range(preds, labels, tokenizer.event_start[EventType.POS_X],
                                              tokenizer.event_end[EventType.POS_Y])
        else:
            stats["position_acc"] = acc_range(preds, labels, tokenizer.event_start[EventType.POS],
                                              tokenizer.event_end[EventType.POS])
    if args.data.add_distances:
        stats["spacing_acc"] = acc_range(preds, labels, tokenizer.event_start[EventType.DISTANCE],
                                         tokenizer.event_end[EventType.DISTANCE])
    if 3 in args.data.gamemodes:
        stats["column_acc"] = acc_range(preds, labels, tokenizer.event_start[EventType.MANIA_COLUMN],
                                        tokenizer.event_end[EventType.MANIA_COLUMN])
    if 1 in args.data.gamemodes or 3 in args.data.gamemodes:
        stats["scroll_speed_acc"] = acc_range(preds, labels, tokenizer.event_start[EventType.SCROLL_SPEED],
                                              tokenizer.event_end[EventType.SCROLL_SPEED])

    return stats


def acc_range(preds, labels, start_index, end_index):
    index = (start_index <= labels) & (labels < end_index)
    range_labels = labels[index]
    range_preds = preds[index]
    accs = range_preds == range_labels
    if isinstance(accs, torch.Tensor):
        accs = accs.detach().float().cpu().numpy()
    return accs


def fuzzy_acc_range(preds, labels, start_index, end_index, fuzzyness=0):
    index = (start_index <= labels) & (labels < end_index)
    range_labels = labels[index]
    range_preds = preds[index]
    accs = (range_preds - fuzzyness <= range_labels) & (range_labels <= range_preds + fuzzyness)
    if isinstance(accs, torch.Tensor):
        accs = accs.detach().float().cpu().numpy()
    return accs


def train(
        model: Mapperatorinator,
        train_dataloader: DataLoader,
        test_dataloader: DataLoader,
        accelerator: Accelerator,
        lr_scheduler: LRScheduler,
        optimizer: Optimizer,
        tokenizer: Tokenizer,
        args: TrainConfig,
        shared: Namespace,
        profiler=None,
):
    model.train()
    train_averager = Averager()
    joint_training = bool(getattr(args.data, 'style_joint_decoder_layers', 0))
    if joint_training:
        import signal
        shared.joint_stop_requested = False
        def stop_joint_training(signum, frame):
            if shared.joint_stop_requested:
                raise KeyboardInterrupt
            shared.joint_stop_requested = True
            accelerator.print('Stop requested: finishing this optimizer update, then saving the complete state.')
        signal.signal(signal.SIGINT, stop_joint_training)

    # Register tokenizer ids needed by the MSD auxiliary loss (EOS/PAD ids for
    # gradient blocking, MANIA_COLUMN range for per-note normalization).
    if getattr(args, "msd_proxy_path", ""):
        from ..event import EventType as _ET
        _MSD_PROXY["eos_id"] = tokenizer.eos_id
        _MSD_PROXY["pad_id"] = tokenizer.pad_id
        _MSD_PROXY["column_range"] = (
            tokenizer.event_start[_ET.MANIA_COLUMN],
            tokenizer.event_end[_ET.MANIA_COLUMN],
        )

    end_step = training_end_step(args)
    if end_step < shared.current_train_step:
        raise ValueError(
            f"training end step {end_step} is behind resume step {shared.current_train_step}"
        )

    while shared.current_train_step <= end_step:
        # In case there is a remainder from previous epoch, we need to reset the optimizer
        optimizer.zero_grad(set_to_none=True)

        accelerator.print(f"Epoch {shared.current_epoch}")

        for batch_id, batch in enumerate(train_dataloader, start=1):
            with accelerator.accumulate(model):
                if shared.current_train_step > end_step:
                    break

                if getattr(args.data, "fim_stream_enabled", False) and "audio_waveform" in batch:
                    from .fim_stream_train import forward_fim_stream
                    loss, stats = forward_fim_stream(
                        model, batch, tokenizer, args, accelerator=accelerator,
                    )
                    # The stream trainer backpropagates bounded decoder segments.
                elif getattr(args.data, "fim_mode", False) and "fim_chain" in batch:
                    from .fim_train import forward_fim_chain
                    loss, stats = forward_fim_chain(model, batch, tokenizer, args)
                    if not stats.get("already_backwarded", False):
                        accelerator.backward(loss)
                    # else: chain losses were backwarded per hole inside
                    # forward_fim_chain (keeps VRAM constant); skip here.
                else:
                    loss, stats = forward(model, batch, args=args, step=shared.current_train_step)

                    accelerator.backward(loss)
                train_averager.update(stats)

                if accelerator.sync_gradients:
                    stats = maybe_grad_clip_and_grad_calc(model, accelerator, args)
                    train_averager.update(stats)

                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad(set_to_none=True)

                if profiler is not None:
                    profiler.step()

                if accelerator.sync_gradients:
                    maybe_logging(model, accelerator, optimizer, train_averager, args, shared)
                    from training_stop import stop_requested, acknowledge
                    shared.cooperative_stop_requested = stop_requested(Path.cwd())
                    if shared.cooperative_stop_requested or (joint_training and shared.joint_stop_requested):
                        shared.cooperative_stop_requested = True
                        maybe_save_checkpoint(model, accelerator, args, shared)
                        acknowledge(Path.cwd(),shared.current_train_step,shared.last_checkpoint_path)
                        accelerator.end_training()
                        return
                    maybe_save_checkpoint(model, accelerator, args, shared)
                    maybe_eval(model, accelerator, test_dataloader, tokenizer, args, shared)

                    shared.current_train_step += 1
                    # Force GC to bound CPU RAM growth (Beatmap/event objects from
                    # the iterable dataset are not freed promptly otherwise).
                    gc.collect()

        shared.current_epoch += 1

    if not (args.profile.do_profile and args.profile.early_stop):
        maybe_eval(model, accelerator, test_dataloader, tokenizer, args, shared)
        maybe_save_checkpoint(model, accelerator, args, shared)

    accelerator.end_training()


def train_profiling(
        model: Mapperatorinator,
        train_dataloader: DataLoader,
        test_dataloader: DataLoader,
        accelerator: Accelerator,
        lr_scheduler: LRScheduler,
        optimizer: Optimizer,
        tokenizer: Tokenizer,
        args: TrainConfig,
        shared: Namespace,
):
    tensorboard_trace_handler = torch.profiler.tensorboard_trace_handler(
        "./profiler_logs", worker_name=f"worker_{accelerator.process_index}")

    if args.profile.early_stop:
        stop_step = int(np.ceil((args.profile.wait + args.profile.warmup + args.profile.active)
                     * args.profile.repeat / args.optim.grad_acc))
        args.optim.total_steps = shared.current_train_step + stop_step

    def on_trace_ready(trace):
        tensorboard_trace_handler(trace)
        wandb_tracker = None
        try:
            wandb_tracker = accelerator.get_tracker("wandb")
        except ValueError:
            pass
        if wandb_tracker is not None:
            wandb.save(glob.glob(f"./profiler_logs/*.pt.trace.json")[0], base_path="profiler_logs")

    with torch.profiler.profile(
            activities=[
                torch.profiler.ProfilerActivity.CPU,
                torch.profiler.ProfilerActivity.CUDA,
            ],
            schedule=torch.profiler.schedule(
                wait=args.profile.wait,
                warmup=args.profile.warmup,
                active=args.profile.active,
                repeat=args.profile.repeat,
            ),
            on_trace_ready=on_trace_ready,
            record_shapes=True,
            profile_memory=True,
            with_stack=True,
    ) as p:
        train(
            model,
            train_dataloader,
            test_dataloader,
            accelerator,
            lr_scheduler,
            optimizer,
            tokenizer,
            args,
            shared,
            p
        )

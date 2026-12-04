"""Continuous autoregressive generation for one complete FIM hole."""
from dataclasses import dataclass

import torch

from .fim_stream import StreamState, decode_stream_tokens
from ..dataset.fim_stream import (
    build_rolling_history_prefix, build_stream_history_context,
    cumulative_delta_ticks, encode_delta_ticks, encode_stream_end, terminal_ticks,
)
from ..event import EventType as ET


@dataclass(frozen=True)
class StreamGenerationResult:
    events: list
    token_count: int
    token_cap: bool
    ended: bool
    final_time_ms: float
    discarded_partial_group: bool = False


def _rolling_prefix(prompt, generated, group_starts, tokenizer, memory_tokens, max_positions,
                    hole_start_ms=0.0, hole_end_ms=None, completed_length=None,
                    contract_version=1, history_layout_version=1,
                    history_token_budget=384, history_time_budget_ticks=400):
    if hole_end_ms is None:
        hole_end_ms = hole_start_ms
    max_anchor_tokens = max(1, int((hole_end_ms - hole_start_ms + 15999) // 16000))
    if completed_length is None:
        closing_ids = {tokenizer.event_start[kind] for kind in
                       (ET.CIRCLE, ET.HOLD_NOTE, ET.HOLD_NOTE_END, ET.HOLD_NOTE_SUSTAIN)
                       if kind in tokenizer.event_start}
        completed_length = max((i + 1 for i, token in enumerate(generated) if token in closing_ids), default=0)
    complete = int(completed_length)
    pending = generated[complete:]
    history_cap = max(0, min(memory_tokens,
                             max_positions - prompt.numel() - 66 - max_anchor_tokens - len(pending)))
    cutoff = max(0, complete - history_cap)
    eligible = [start for start in group_starts if cutoff <= start < complete]
    if eligible:
        start = eligible[0]
    else:
        earlier = [value for value in group_starts if value < cutoff]
        start = earlier[-1] if earlier else complete
        if prompt.numel() + 1 + len(generated) - start + 64 >= max_positions:
            start = complete
    anchor = encode_delta_ticks(tokenizer, cumulative_delta_ticks(tokenizer, generated[:start], contract_version=contract_version))
    head_ticks = cumulative_delta_ticks(
        tokenizer, generated[:complete], contract_version=contract_version,
    )
    if history_layout_version >= 2:
        terminal = terminal_ticks(hole_start_ms, hole_end_ms)
        if complete:
            head_ticks = min(terminal, head_ticks + 1)
        history_list, history_start_ticks = build_stream_history_context(
            tokenizer, generated[:complete], (hole_start_ms, hole_end_ms), head_ticks,
            time_budget_ticks=history_time_budget_ticks,
            token_budget=history_token_budget,
        )
        history = torch.tensor(history_list, dtype=torch.long, device=prompt.device)
    else:
        history_start_ticks = cumulative_delta_ticks(
            tokenizer, generated[:start], contract_version=contract_version,
        )
        history = torch.tensor(generated[start:complete], dtype=torch.long, device=prompt.device)
    if getattr(tokenizer, "fim_protocol_version", 0) >= 7:
        return torch.tensor(
            build_rolling_history_prefix(
                tokenizer, prompt.tolist(), history.tolist(),
                history_start_ticks, head_ticks,
                source='generated', pending_tokens=pending,
                head_clock_before_history=history_layout_version >= 2,
            ),
            dtype=torch.long, device=prompt.device,
        )
    marker = torch.tensor([tokenizer.history_id], dtype=torch.long, device=prompt.device)
    anchor = torch.tensor(anchor, dtype=torch.long, device=prompt.device)
    return torch.cat((prompt, marker, anchor, history, prompt.new_tensor(pending)))


def generate_hole_stream(model, tokenizer, encoder_outputs, prompt, hole, *,
                         precision="fp32", temperature=1.0, top_p=0.95,
                         max_new_tokens=8192, memory_tokens=4096,
                         token_callback=None, cancellation_event=None, contract_version=1,
                         history_layout_version=1, history_token_budget=384,
                         history_time_budget_ms=4000.):
    """Generate a complete hole, rolling decoder context without restarting time."""
    from .server import model_generate

    if getattr(tokenizer, "fim_protocol_version", 0) < 6:
        raise ValueError("continuous hole generation requires FIM protocol 6 or later")
    if prompt.ndim != 1 or prompt.numel() == 0 or int(prompt[-1]) != tokenizer.mid_id:
        raise ValueError("initial continuous-stream prompt must be one-dimensional and end with MID")
    if max_new_tokens <= 0 or memory_tokens <= 0:
        raise ValueError("stream output and rolling-memory limits must be positive")
    history_layout_version = int(history_layout_version)
    if history_layout_version not in (1, 2):
        raise ValueError("unsupported continuous-stream history layout")
    if history_token_budget < 1 or history_time_budget_ms <= 0:
        raise ValueError("rolling-history geometry must be positive")

    prompt = prompt.to(dtype=torch.long)
    model_config = getattr(model, "config", None)
    max_positions = int(getattr(model_config, "max_target_positions",
                                prompt.numel() + max_new_tokens))
    if prompt.numel() >= max_positions:
        raise ValueError("stream prompt leaves no decoder position for a generated token")
    generated_tokens, group_starts = [], []
    preview_state = StreamState(tokenizer, float(hole[0]), float(hole[1]), contract_version=contract_version)
    last_complete_length = 0
    current_prefix = prompt
    raw_token_count = 0
    ended = False

    def observe_token(token_id):
        nonlocal last_complete_length
        token_id = int(token_id)
        if (tokenizer.stream_time_delta_start <= token_id < tokenizer.end_hole_id
                and preview_state.phase == "delta" and not preview_state.has_pending_delta):
            group_starts.append(len(generated_tokens))
        generated_tokens.append(token_id)
        complete_group = preview_state.push(token_id)
        if complete_group or preview_state.ended:
            last_complete_length = len(generated_tokens)
        if token_callback is not None:
            token_callback(token_id, complete_group, preview_state)

    while raw_token_count < max_new_tokens:
        if cancellation_event is not None and cancellation_event.is_set():
            break
        available_positions = max_positions - current_prefix.numel()
        round_limit = min(memory_tokens, max_new_tokens - raw_token_count, available_positions)
        if round_limit <= 0:
            raise ValueError("rolling stream prefix leaves no decoder capacity")

        states = encoder_outputs.last_hidden_state
        source_stub = torch.zeros((1, 1), dtype=torch.float32, device=states.device)
        model_kwargs = {
            "inputs": source_stub,
            "encoder_outputs": encoder_outputs,
            "decoder_input_ids": current_prefix.unsqueeze(0),
            "decoder_attention_mask": torch.ones_like(current_prefix.unsqueeze(0), dtype=torch.bool),
        }
        output = model_generate(
            model,
            tokenizer,
            model_kwargs,
            {
                "max_new_tokens": int(round_limit),
                "do_sample": True,
                "temperature": float(temperature),
                "top_p": float(top_p),
                "precision": precision,
                "types_first": False,
                "fim_stream_hole": tuple(hole),
                "fim_stream_history_tokens": tuple(generated_tokens),
                "fim_stream_contract_version": int(contract_version),
            },
            token_callback=observe_token,
            cancellation_event=cancellation_event,
        )
        new_tokens = output[0, current_prefix.numel():].detach().cpu().tolist()
        raw_token_count += len(new_tokens)
        if not new_tokens:
            break
        if new_tokens[-1] == tokenizer.end_hole_id:
            ended = True
            break
        if raw_token_count >= max_new_tokens:
            break
        current_prefix = _rolling_prefix(
            prompt, generated_tokens, group_starts, tokenizer, memory_tokens, max_positions,
            hole_start_ms=hole[0], hole_end_ms=hole[1],
            completed_length=last_complete_length, contract_version=contract_version,
            history_layout_version=history_layout_version,
            history_token_budget=history_token_budget,
            history_time_budget_ticks=int(round(history_time_budget_ms / 10)),
        )

    token_cap = not ended and raw_token_count >= max_new_tokens
    discarded_partial = False
    parse_tokens = generated_tokens
    if not ended and (preview_state.phase != "delta" or preview_state.has_pending_delta):
        parse_tokens = generated_tokens[:last_complete_length]
        discarded_partial = len(parse_tokens) != len(generated_tokens)
    if not ended:
        parse_tokens = parse_tokens + (encode_stream_end(
            tokenizer, cumulative_delta_ticks(tokenizer, parse_tokens, contract_version=contract_version), *hole,
            contract_version=contract_version,
        ) if contract_version >= 2 else [tokenizer.end_hole_id])
    decoded = decode_stream_tokens(tokenizer, parse_tokens, float(hole[0]), float(hole[1]),
                                   contract_version=contract_version)
    return StreamGenerationResult(
        events=decoded.events,
        token_count=raw_token_count,
        token_cap=token_cap,
        ended=ended,
        final_time_ms=decoded.final_time_ms,
        discarded_partial_group=discarded_partial,
    )

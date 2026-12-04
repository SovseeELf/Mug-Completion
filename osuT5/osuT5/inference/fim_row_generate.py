"""P10 pilot: retain P5 event tokens and roll the audio window one time row.

Only complete same-time rows are committed. Each rebase rebuilds encoder and
decoder context, including the last confirmed row after MID. Physical holds
survive rebases independently of the old fixed-chunk stitcher's tie handling.
"""
from dataclasses import dataclass, field
import math
import time

import torch
from transformers import LogitsProcessor, StoppingCriteria, StoppingCriteriaList

from ..dataset.fim_utils import (
    audio_window, build_fim_prompt, build_reference_audio_inputs, chunk_duration,
    event_groups, flatten_groups, make_history_context, tokens_segment_relative,
    trim_groups,
)
from ..event import Event, EventType as ET
from ..dataset.fim_row_state import RollingRowState, prefix_events, decode_committed_row
from ..model.generation_conditions import GenerationConditions
from ..model.reference_audio_cache import ReferenceAudioCache
from ..model.paired_context import PairedRequestContext
from ..model.native_context import NativeRequestContext

NOTE_KINDS = {ET.CIRCLE, ET.HOLD_NOTE, ET.HOLD_NOTE_END}


@dataclass
class RowScan:
    tick: int | None = None
    column: int | None = None
    active: dict[int, float] = field(default_factory=dict)
    heads: set[int] = field(default_factory=set)
    releases: set[int] = field(default_factory=set)


def scan_generated(tokenizer, tokens, active_holds, origin_ms) -> RowScan:
    state = RowScan(active=dict(active_holds))
    for token in tokens:
        if int(token) == tokenizer.eos_id:
            break
        event = tokenizer.decode(int(token))
        if event.type == ET.TIME_SHIFT:
            if event.value != state.tick:
                state.heads.clear()
                state.releases.clear()
            state.tick, state.column = event.value, None
        elif event.type == ET.MANIA_COLUMN:
            state.column = event.value
        elif event.type in NOTE_KINDS:
            if state.tick is None or state.column is None:
                raise ValueError('Incomplete P10 note group')
            column = state.column
            if event.type == ET.HOLD_NOTE_END:
                state.active.pop(column, None)
                state.releases.add(column)
            else:
                state.heads.add(column)
                if event.type == ET.HOLD_NOTE:
                    state.active[column] = origin_ms + state.tick * 10
    return state


def first_row_tokens(tokenizer, tokens):
    """Return a whole first row, dropping only the next-row time lookahead."""
    first_tick = None
    for index, token in enumerate(tokens):
        if int(token) == tokenizer.eos_id:
            return list(tokens[:index]), True
        event = tokenizer.decode(int(token))
        if event.type == ET.TIME_SHIFT:
            if first_tick is None:
                first_tick = event.value
            elif event.value > first_tick:
                return list(tokens[:index]), False
            elif event.value < first_tick:
                raise ValueError('P10 generation moved backward in time')
    raise ValueError('P10 row hit its token limit before a complete stop/lookahead')


class CompleteRowStoppingCriteria(StoppingCriteria):
    def __init__(self, tokenizer, prompt_length):
        self.tokenizer, self.prompt_length = tokenizer, prompt_length

    def __call__(self, input_ids, scores, **kwargs):
        first = None
        stopped = False
        for token in input_ids[0, self.prompt_length:].tolist():
            if token == self.tokenizer.eos_id:
                stopped = True
                break
            event = self.tokenizer.decode(token)
            if event.type == ET.TIME_SHIFT:
                if first is None:
                    first = event.value
                elif event.value > first:
                    stopped = True
                    break
        return torch.tensor([stopped], device=input_ids.device)


class RowValidityProcessor(LogitsProcessor):
    """Refine P5 grammar with progress, unique row actions and physical LN state."""
    def __init__(self, tokenizer, prompt_length, origin_ms, end_ms, active_holds,
                 observed_holds=(), allow_origin_row=False):
        self.tokenizer = tokenizer
        self.prompt_length = prompt_length
        self.origin_ms, self.end_ms = float(origin_ms), float(end_ms)
        self.active_holds = dict(active_holds)
        self.observed_holds = tuple(observed_holds)
        self.allow_origin_row = allow_origin_row

    def allowed_kinds(self, state, column):
        timestamp = self.origin_ms + (state.tick or 0) * 10
        blocked = any(start <= timestamp <= end and lane == column
                      for start, end, lane in self.observed_holds)
        allowed = set()
        if (not blocked and column not in state.active and column not in state.heads
                and column not in state.releases
                and timestamp < self.end_ms):
            allowed.update((ET.CIRCLE, ET.HOLD_NOTE))
        if (column in state.active and state.active[column] < timestamp
                and column not in state.releases):
            allowed.add(ET.HOLD_NOTE_END)
        return allowed

    def __call__(self, input_ids, scores):
        tok = self.tokenizer
        generated = input_ids[0, self.prompt_length:].tolist()
        state = scan_generated(tok, generated, self.active_holds, self.origin_ms)
        last = tok.decode(generated[-1]) if generated and generated[-1] != tok.eos_id else None
        time_start, time_end = tok.event_start[ET.TIME_SHIFT], tok.event_end[ET.TIME_SHIFT]
        # At rebase, the complete origin row is already in the decoder prefix.
        # Only a strictly later row can be emitted; all within-row repeats stay legal.
        if not self.allow_origin_row:
            scores[0, time_start] = -torch.inf
        maximum = max(0, math.ceil((self.end_ms - self.origin_ms) / 10) - 1)
        scores[0, min(time_end, time_start + maximum + 1):time_end] = -torch.inf
        if self.observed_holds and not state.active:
            count = min(maximum + 1, time_end - time_start)
            times = self.origin_ms + torch.arange(count, device=scores.device) * 10
            occupied = torch.zeros((4, count), dtype=torch.bool, device=scores.device)
            for begin, finish, lane in self.observed_holds:
                occupied[lane] |= (times >= begin) & (times <= finish)
            scores[0, time_start:time_start+count].masked_fill_(occupied.all(dim=0), -torch.inf)
        if state.tick is not None:
            can_repeat = any(self.allowed_kinds(state, column) for column in range(4))
            if not can_repeat:
                scores[0, time_start + state.tick] = -torch.inf
        if last is not None and last.type in (ET.TIME_SHIFT, ET.SNAPPING):
            for column in range(4):
                if not self.allowed_kinds(state, column):
                    scores[0, tok.event_start[ET.MANIA_COLUMN] + column] = -torch.inf
        if last is not None and last.type in (ET.MANIA_COLUMN, ET.HITSOUND, ET.VOLUME):
            allowed = self.allowed_kinds(state, state.column)
            for kind in (ET.CIRCLE, ET.HOLD_NOTE, ET.HOLD_NOTE_END, ET.HOLD_NOTE_SUSTAIN):
                if kind not in allowed and kind in tok.event_start:
                    scores[0, tok.event_start[kind]:tok.event_end[kind]] = -torch.inf
        if not torch.isfinite(scores[0]).any():
            raise ValueError('P10 row has no legal continuation; refusing a forced note/time jump')
        return scores


def promote_generated_context(sample, generated_events, data, tokenizer):
    """Experimental deployment condition: committed output becomes observed PRE.

    Only the model's own committed prefix is promoted. Original chart ownership,
    output masks and physical hold state remain outside this conditioning view.
    """
    origin = sample['window_t0_ms']
    generated = list(event_groups(generated_events))
    if any(group.time > origin for group in generated):
        raise ValueError('Cannot promote a future generated event into original context')
    groups = list(event_groups(sample['pre_events'])) + generated
    groups.sort(key=lambda group: (group.time, 0 if group.kind == ET.HOLD_NOTE_END else 1))
    result = dict(sample)
    result.update(
        pre_events=trim_groups(flatten_groups(groups), data.fim_pre_len, tail=True,
            max_span=tokenizer.event_range[ET.TIME_SHIFT].max_value * 10),
        hole_ms=(origin, sample['hole_ms'][1]),
        other_holes_ms=[h for h in sample['other_holes_ms'] if h[1] > origin],
        history_events=[], history_start_ms=origin,
    )
    return result


def generate_hole_rows(model, tokenizer, args, audio, timing, hole, other_holes,
                       special, pre, suf, *, observed_holds=(), conditions=None,
                       progress_callback=None, cancellation_event=None, logger=None,
                       generated_before=()):
    from .server import model_generate
    from .fim_generate import FIMGenerationCancelled

    conditions = conditions or GenerationConditions()
    conditions.validate_reader()
    d = args.train.data
    if int(d.fim_protocol_version) != 5:
        raise ValueError('P10 row pilot requires the original P5 event protocol/checkpoint')
    state = RollingRowState(float(hole[0]))
    steps, token_count, empty_windows, window_log = 0, 0, 0, []
    started = time.perf_counter()
    reference_cache = ReferenceAudioCache() if getattr(args, 'fim_reference_cache', True) else None
    prepare_seconds, generate_seconds = 0.0, 0.0
    max_row_tokens = 128
    last_eos = False
    generated_as_original = getattr(args, 'fim_generated_as_original', False)

    def cancelled():
        if cancellation_event is not None and cancellation_event.is_set():
            raise FIMGenerationCancelled('P10 row generation was stopped by the user')

    while state.cursor_ms < hole[1]:
        row_started = time.perf_counter()
        cancelled()
        if steps >= 100000:
            raise ValueError('P10 exceeded its row safety budget; no partial success is returned')
        steps += 1
        origin = state.cursor_ms
        end = min(origin + chunk_duration(d), hole[1])
        if end - origin < 10:
            state.advance_empty(end)
            break
        sample = dict(special=special, window_t0_ms=origin, chunk_end_ms=end,
                      hole_ms=hole, other_holes_ms=other_holes,
                      song_start_ms=0., song_end_ms=special['song_length'],
                      pre_events=pre, suf_events=suf,
                      timing_events=flatten_groups(group for group in event_groups(timing)
                                                   if origin <= group.time < end))
        sample.update(make_history_context(state.events, origin, hole[0], d, tokenizer))
        if generated_as_original:
            sample = promote_generated_context(sample,
                list(generated_before) + state.events, d, tokenizer)
        prompt_ids = build_fim_prompt(tokenizer, d, sample)
        base_prompt_length = len(prompt_ids)
        prefix = (prefix_events(origin, [], state.active_holds) if generated_as_original
                  else prefix_events(origin, state.confirmed_row, state.active_before_row))
        prompt_ids += tokens_segment_relative(tokenizer, prefix, origin).tolist()
        prompt = torch.tensor([prompt_ids], dtype=torch.long)
        if prompt.shape[1] + max_row_tokens > d.tgt_seq_len:
            raise ValueError('P10 row prefix exceeds the saved P5 decoder capacity')
        inputs = dict(
            inputs=torch.from_numpy(audio_window(audio, origin, d.sample_rate, d.hop_length,
                                                  d.src_seq_len - 1)).unsqueeze(0),
            decoder_input_ids=prompt, decoder_attention_mask=torch.ones_like(prompt, dtype=torch.bool),
        )
        references = build_reference_audio_inputs(audio, sample, d, tokenizer)
        if reference_cache is not None:
            inputs['reference_audio_cache'] = reference_cache
            inputs['reference_audio_cache_keys'] = reference_cache.waveform_keys(
                references['reference_audio'], references['reference_lengths'], d.hop_length)
        inputs.update({key: torch.from_numpy(value).unsqueeze(0) for key, value in references.items()})
        if isinstance(conditions, NativeRequestContext):
            from ..dataset.native_context import build_native_context
            history = build_native_context(audio, [], [(0.,special['song_length'])],
                sample_rate=d.sample_rate, hop_length=d.hop_length,
                unit_frames=conditions.config.unit_frames, history_only=True,
                history_events=sample['history_events'], history_start_ms=sample['history_start_ms'], cursor_ms=origin)
            inputs['native_window_features'] = conditions.window_features(origin, d.src_seq_len-1,
                d.sample_rate, d.hop_length).unsqueeze(0).to(model.device)
            with torch.no_grad(), torch.autocast(model.device.type, dtype=torch.bfloat16, enabled=args.precision == 'amp'):
                inputs['native_context_states'] = conditions.with_history(history, cancellation_event)
        if isinstance(conditions,PairedRequestContext):
            from ..dataset.paired_context import plan_paired_context, materialize_paired_context
            history_plan = plan_paired_context(known_objects=[],holes=[(0.,special['song_length'])],
                song_end_ms=special['song_length'],history_events=sample['history_events'],
                history_start_ms=sample['history_start_ms'],cursor_ms=origin,
                max_unit_ms=conditions.config.max_unit_ms,max_chart_tokens=conditions.config.max_chart_tokens)
            with torch.no_grad(), torch.autocast(model.device.type,dtype=torch.bfloat16,enabled=args.precision == 'amp'):
                history_memory = model.encode_paired_context(materialize_paired_context(history_plan,audio,tokenizer,
                    sample_rate=d.sample_rate,hop_length=d.hop_length),cancellation_event)
                inputs.update(conditions.kwargs(history_memory,origin))
        if getattr(args.train.model, 'do_song_position_embed', False):
            inputs['song_position'] = torch.tensor([[origin / special['song_length'],
                min(origin + (d.src_seq_len-1)*d.hop_length*1000/d.sample_rate,
                    special['song_length']) / special['song_length']]])
        token_index = 0

        def on_token(token):
            nonlocal token_index
            token_index += 1
            if progress_callback is not None:
                progress_callback(dict(phase='token', chunk_start_ms=origin, chunk_end_ms=end,
                    active_chunk=[origin, end], current_time_ms=state.cursor_ms,
                    chunk_token_index=token_index, chunk_token_limit=max_row_tokens,
                    row_index=state.rows + 1))

        generate_started = time.perf_counter()
        prepare_seconds += generate_started - row_started
        output = model_generate(
            model, tokenizer, inputs,
            dict(max_new_tokens=max_row_tokens, do_sample=True,
                 temperature=args.temperature or 1., top_p=args.top_p or .95,
                 precision=args.precision, types_first=False, fim_chunk_duration_ms=end-origin,
                 stopping_criteria=StoppingCriteriaList([CompleteRowStoppingCriteria(tokenizer, len(prompt_ids))])),
            token_callback=on_token if progress_callback is not None else None,
            cancellation_event=cancellation_event,
            extra_logits_processors=[RowValidityProcessor(tokenizer, len(prompt_ids), origin, end,
                state.active_holds, observed_holds, allow_origin_row=state.clock_only)],
        )
        generate_seconds += time.perf_counter() - generate_started
        cancelled()
        raw_tokens = output[0, len(prompt_ids):].tolist()
        token_count += len(raw_tokens)
        row_tokens, ended = first_row_tokens(tokenizer, raw_tokens)
        last_eos = ended
        if row_tokens:
            events, row_time = decode_committed_row(tokenizer, row_tokens, origin)
            state.commit(events, row_time)
        else:
            if not ended:
                raise ValueError('P10 returned an empty row without EOS')
            empty_windows += 1
            state.advance_empty(end)
        window_log.append(dict(start_ms=origin, end_ms=end, committed_until_ms=state.cursor_ms,
                               tokens=len(raw_tokens), empty=not bool(row_tokens),
                               row_eos=ended,
                               prefix_tokens=len(prompt_ids)-base_prompt_length,
                               history_tokens=len(sample['history_events']),
                               pre_tokens=len(sample['pre_events'])))
        if logger and (steps % 25 == 0 or state.cursor_ms >= hole[1]):
            logger.info('P10 rows=%s frontier=%.0fms empty_windows=%s',
                        state.rows, state.cursor_ms, empty_windows)
        if progress_callback is not None:
            progress_callback(dict(phase='row_complete', current_time_ms=state.cursor_ms,
                chunk_start_ms=origin, chunk_end_ms=end, active_chunk=[origin, end],
                row_index=state.rows, committed_events=tuple(state.events),
                active_holds=dict(state.active_holds)))
    state.finish(hole[1])
    diagnostic = dict(hole=list(hole), start_ms=hole[0], end_ms=hole[1],
        n_tokens=token_count, eos=last_eos, finished=True, token_cap=False, out_of_range_groups=0,
        row_rolling=True, continuous_stream=False, row_count=state.rows,
        rebase_count=steps, empty_windows=empty_windows, windows=window_log,
        seconds=time.perf_counter()-started, conditioning_sources=[],
        generated_as_original=generated_as_original)
    diagnostic['reference_cache'] = dict(enabled=reference_cache is not None,
        hits=reference_cache.hits if reference_cache is not None else 0,
        misses=reference_cache.misses if reference_cache is not None else 0)
    diagnostic['timings'] = dict(prepare_seconds=prepare_seconds, generate_seconds=generate_seconds)
    if isinstance(conditions,PairedRequestContext):
        diagnostic['paired_context'] = conditions.coverage
    if isinstance(conditions, NativeRequestContext):
        diagnostic['native_context'] = conditions.coverage
    return state.events, diagnostic

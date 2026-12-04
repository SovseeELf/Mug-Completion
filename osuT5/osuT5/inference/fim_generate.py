"""FIM inference with fixed time chunks and immutable observed anchors."""
from __future__ import annotations

import json
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
from slider import Beatmap

from ..dataset.data_utils import load_audio_file, get_scroll_speed_ratio
from ..dataset.osu_parser import OsuParser
from ..dataset.fim_utils import (
    GROUP_TYPES, anchor_events, audio_window, build_fim_prompt, build_reference_audio_inputs,
    chart_objects, chunk_duration,
    event_groups, flatten_groups, iter_chunks, normalize_holes, partition_objects,
    make_history_context,
)
from ..event import Event, EventType as ET


class FIMGenerationCancelled(Exception):
    """Cooperative cancellation requested by the inference UI."""


def _check_cancellation(cancellation_event):
    if cancellation_event is not None and cancellation_event.is_set():
        raise FIMGenerationCancelled("FIM generation was stopped by the user")


def _decode_tokens(tokenizer, tokens, base_time_ms):
    events, times = [], []
    current = base_time_ms
    allowed = {ET.TIME_SHIFT, ET.SNAPPING, ET.MANIA_COLUMN, ET.HITSOUND, ET.VOLUME,
               ET.CIRCLE, ET.HOLD_NOTE, ET.HOLD_NOTE_END, ET.HOLD_NOTE_SUSTAIN}
    for token in tokens.tolist():
        try:
            ev = tokenizer.decode(token)
        except ValueError:
            continue
        if ev.type not in allowed:
            continue
        if ev.type == ET.TIME_SHIFT:
            current = base_time_ms + ev.value * 10
            ev = Event(ET.TIME_SHIFT, int(round(current)))
        events.append(ev)
        times.append(current)
    return events, times


class IncrementalFIMPreview:
    """Decode one generated token at a time into complete note previews."""

    def __init__(self, tokenizer, chunk_range, hole_range, active_holds):
        self.tokenizer = tokenizer
        self.chunk_start, self.chunk_end = map(int, chunk_range)
        self.hole_start, self.hole_end = map(int, hole_range)
        self.current_time = self.chunk_start
        self.pending = []
        self.active_holds = dict(active_holds)
        self.initial_holds = dict(active_holds)
        self.boundary_ties = set()
        self.boundary_resolved = False
        self.finished = False

    def _hold_update(self, column, end_ms):
        start_ms = self.active_holds.get(column)
        if start_ms is None:
            return None
        return {
            "t": int(start_ms), "c": int(column), "type": "hold",
            "end": int(max(start_ms, min(end_ms, self.chunk_end))),
        }

    def _resolve_chunk_boundary(self):
        if self.boundary_resolved:
            return []
        updates = []
        for column, start_ms in self.initial_holds.items():
            if column in self.active_holds and column not in self.boundary_ties:
                updates.append({
                    "t": int(start_ms), "c": int(column), "type": "hold",
                    "end": int(max(start_ms, self.chunk_start)),
                })
                del self.active_holds[column]
        self.boundary_resolved = True
        return updates

    def _apply_group(self, events):
        if not events:
            return []
        time_ms = int(events[0].value)
        kind = events[-1].type
        column = next((event.value for event in events if event.type == ET.MANIA_COLUMN), None)
        if column is None or not 0 <= column < 4:
            return []
        if not (self.chunk_start <= time_ms < self.chunk_end
                or kind == ET.HOLD_NOTE_END and time_ms == self.chunk_end):
            return []

        updates = []
        if kind == ET.HOLD_NOTE_SUSTAIN:
            if column in self.active_holds:
                if abs(time_ms - self.chunk_start) <= 10:
                    self.boundary_ties.add(column)
                note = self._hold_update(column, time_ms)
                if note is not None:
                    updates.append(note)
            return updates

        if kind in (ET.CIRCLE, ET.HOLD_NOTE):
            if not self.hole_start < time_ms < self.hole_end:
                return []
            if column in self.active_holds:
                note = self._hold_update(column, time_ms)
                if note is not None:
                    updates.append(note)
                del self.active_holds[column]
            if kind == ET.CIRCLE:
                updates.append({"t": time_ms, "c": int(column), "type": "tap"})
            else:
                self.active_holds[column] = time_ms
                updates.append({
                    "t": time_ms, "c": int(column), "type": "hold", "end": time_ms,
                })
            return updates

        if kind == ET.HOLD_NOTE_END and column in self.active_holds:
            note = self._hold_update(column, time_ms)
            if note is not None:
                updates.append(note)
            del self.active_holds[column]
        return updates

    def push(self, token_id):
        """Consume one generated token and return note upserts, if any."""
        if self.finished:
            return []
        try:
            event = self.tokenizer.decode(int(token_id))
        except (ValueError, TypeError):
            return []

        allowed = {
            ET.TIME_SHIFT, ET.SNAPPING, ET.MANIA_COLUMN, ET.HITSOUND, ET.VOLUME,
            ET.CIRCLE, ET.HOLD_NOTE, ET.HOLD_NOTE_END, ET.HOLD_NOTE_SUSTAIN,
        }
        if event.type not in allowed:
            return []
        if event.type == ET.TIME_SHIFT:
            self.current_time = self.chunk_start + event.value * 10
            updates = []
            if self.current_time > self.chunk_start + 10:
                updates.extend(self._resolve_chunk_boundary())
            for column in self.active_holds:
                note = self._hold_update(column, self.current_time)
                if note is not None:
                    updates.append(note)
            self.pending = [Event(ET.TIME_SHIFT, self.current_time)]
            return updates

        if not self.pending:
            return []
        self.pending.append(event)
        if event.type not in GROUP_TYPES:
            return []
        group = self.pending
        self.pending = []
        return self._apply_group(group)

    def finish(self):
        """Finalize provisional boundary holds after the chunk's EOS or cap."""
        if self.finished:
            return []
        self.finished = True
        updates = self._resolve_chunk_boundary()
        for column in self.active_holds:
            note = self._hold_update(column, self.chunk_end)
            if note is not None:
                updates.append(note)
        return updates


def _convert_column_to_position(events, times, key_count=4):
    output, output_times = [], []
    for ev, time in zip(events, times):
        if ev.type == ET.MANIA_COLUMN:
            output.extend([Event(ET.POS_X, int((ev.value + .5)*512/key_count)), Event(ET.POS_Y, 192)])
            output_times.extend([time, time])
        else:
            output.append(ev)
            output_times.append(time)
    return output, output_times


def _release(column, time):
    return [Event(ET.TIME_SHIFT, int(round(time))), Event(ET.MANIA_COLUMN, column), Event(ET.HOLD_NOTE_END)]


def stitch_chunk(events, active, chunk, hole, *, include_start=False):
    """Tie declarations carry physical hold state, never density context."""
    start, end = chunk
    groups = list(event_groups(events))
    ties = {g.column for g in groups if g.kind == ET.HOLD_NOTE_SUSTAIN and abs(g.time-start) <= 10}
    result = []
    for column in list(active):
        if column not in ties:
            result.extend(_release(column, start))
            del active[column]
    for group in groups:
        if group.column is None or not 0 <= group.column < 4:
            continue
        # Rounding to 10ms can put releases exactly at the right boundary.
        if not start <= group.time < end and not (group.kind == ET.HOLD_NOTE_END and group.time == end):
            continue
        if group.kind == ET.HOLD_NOTE_SUSTAIN:
            continue
        if group.kind in (ET.CIRCLE, ET.HOLD_NOTE):
            if not ((hole[0] <= group.time < hole[1]) if include_start
                    else (hole[0] < group.time < hole[1])):
                continue
            if group.column in active:
                result.extend(_release(group.column, group.time))
                del active[group.column]
            if group.kind == ET.HOLD_NOTE:
                active[group.column] = group.time
            result.extend(group.events)
        elif group.kind == ET.HOLD_NOTE_END and group.column in active:
            result.extend(group.events)
            del active[group.column]
    return result


def _preview_note_objects(events, active, preview_end_ms):
    """Convert stitched FIM events to the WebUI's compact note schema."""
    notes = []
    for obj in chart_objects(events):
        if obj.kind == ET.CIRCLE:
            notes.append({"t": int(obj.start), "c": int(obj.column), "type": "tap"})
        elif obj.kind == ET.HOLD_NOTE:
            end = obj.end
            if end <= obj.start and active.get(obj.column) == obj.start:
                end = max(obj.start, preview_end_ms)
            note = {"t": int(obj.start), "c": int(obj.column), "type": "hold", "end": int(end)}
            notes.append(note)
    return sorted(notes, key=lambda note: (note["t"], note["c"]))


def _notify_progress(callback, update, logger=None):
    if callback is None:
        return
    try:
        callback(update)
    except Exception as exc:
        if logger:
            logger.warning("FIM progress callback failed; continuing inference: %s", exc)


def fim_fill(args, beatmap_path, model, tokenizer, logger=None, postprocessor=None,
             progress_callback=None, cancellation_event=None, refinement_context=None,
             text_condition=None):
    _check_cancellation(cancellation_event)
    d = args.train.data
    if d.types_first:
        raise ValueError('FIM protocol 2 requires types_first=false')
    beatmap = Beatmap.from_path(beatmap_path)
    if int(beatmap.mode) != 3 or int(beatmap.circle_size) != 4:
        raise ValueError('FIM supports osu!mania 4K only')
    parser = OsuParser(args.train, tokenizer)
    map_events, _ = parser.parse(beatmap, 1., None, (False, False))
    pairing=getattr(model,'local_pair_runtime',None)
    if pairing is None:
        audio = load_audio_file(args.audio_path, d.sample_rate, normalize=d.normalize_audio, cache_write=False)
    else:
        from .local_pair_runtime import read_audio
        wave_for_pair,audio=read_audio(args.audio_path,d.sample_rate,d.normalize_audio)
    song_end = len(audio) * 1000 / d.sample_rate
    if args.holes is None:
        from inference import detect_holes
        holes = detect_holes(beatmap_path, args.hole_gap_threshold, song_end)
    else:
        holes = args.holes
    holes = normalize_holes(holes, song_end)
    args.holes = [list(h) for h in holes]
    args.fim_diagnostics = []
    if not holes:
        _notify_progress(progress_callback, {
            "phase": "complete", "holes": [], "song_end_ms": int(round(song_end)),
            "total_holes": 0, "current_hole": 0, "total_chunks": 0,
            "completed_chunks": 0, "generated_note_count": 0,
            "active_chunk": None, "preview_notes": [],
        }, logger)
        return [], []
    # Pass timing points directly: beatmap-based parsing stops at the last
    # observed note, which is wrong for a tail hole.
    timing_source = getattr(beatmap, 'timing_points', beatmap)
    timing, _ = parser.parse_timing(timing_source, 1., song_length=song_end)
    known, _ = partition_objects(chart_objects(map_events), holes)
    special = dict(gamemode=3, keycount=4, song_length=song_end,
                   hold_note_ratio=sum(o.kind == ET.HOLD_NOTE for o in known)/max(len(known), 1))
    if d.add_scroll_speed_ratio_token:
        special['scroll_speed_ratio'] = get_scroll_speed_ratio(beatmap, d.mania_bpm_normalized_scroll_speed)
    if d.add_hitsounded_token:
        from ..dataset.data_utils import get_hitsounded_status
        special['hitsounded'] = get_hitsounded_status(beatmap)
    stream_mode = getattr(d, 'fim_protocol_version', 2) >= 6
    generation_mode = getattr(args, 'fim_generation_mode', 'saved')
    if generation_mode == 'saved':
        generation_mode = getattr(d, 'fim_generation_mode', 'saved')
    if generation_mode not in ('saved', 'p5_sliced', 'p10_row'):
        raise ValueError(f'Unsupported FIM generation mode: {generation_mode}')
    if generation_mode != 'saved' and int(d.fim_protocol_version) != 5:
        raise ValueError('Explicit P5/P10 row modes require a P5 checkpoint')
    row_mode = generation_mode == 'p10_row'
    if pairing is not None:
        if stream_mode or row_mode:raise ValueError('局部配对检查点使用 P5 分块生成。')
        pair_memory=pairing.memory(wave_for_pair,known,holes,refinement_context,args.precision=='amp')
    if text_condition is not None and (
            stream_mode or row_mode or not hasattr(model, 'condition_fusion')):
        raise ValueError('Text fusion requires the original sliced P5 fusion model')
    if getattr(args, 'fim_generated_as_original', False) and (
            not row_mode or hasattr(model, 'paired_context_encoder') or hasattr(model, 'native_chart_input')):
        raise ValueError('Generated-as-original requires an original P10 row model without the full-reference adapter')
    chunks_by_hole = ([[hole] for hole in holes] if stream_mode or row_mode else
                      [list(iter_chunks(hole, chunk_duration(d))) for hole in holes])
    total_chunks = sum(len(chunks) for chunks in chunks_by_hole)
    completed_chunks = 0
    _notify_progress(progress_callback, {
        "phase": "generating", "holes": [list(hole) for hole in holes],
        "song_end_ms": int(round(song_end)), "total_holes": len(holes),
        "current_hole": 0, "current_chunk": 0, "chunks_in_hole": 0,
        "total_chunks": total_chunks, "completed_chunks": 0,
        "generated_note_count": 0, "active_chunk": None, "preview_notes": [],
    }, logger)
    complete_context = None
    style_memory = None
    anchor_memories=None
    pattern_memory = None
    pattern_mode = getattr(args, 'fim_head_pattern_mode', 'correct')
    if pattern_mode not in ('off', 'correct', 'mismatch'):
        raise ValueError('Invalid head pattern reference mode')
    if hasattr(model, 'style_context_encoder'):
        if stream_mode or row_mode:
            raise ValueError('Style context revision 1 uses the original sliced P5 deployment')
        from ..dataset.style_context import build_style_context
        cfg = model.style_context_encoder.config
        packed = build_style_context(audio, known, holes, sample_rate=d.sample_rate,
            hop_length=d.hop_length, unit_frames=cfg.unit_frames)
        coverage = dict(style_context=True, units=packed['style_context_bounds_ms'].shape[0],
            observed_audio_ms=packed['style_context_audio'].numel() * 1000. / d.sample_rate,
            observed_heads_after_audio=sum(obj.start > song_end for obj in known),
            original_only=True)
        _notify_progress(progress_callback, dict(phase='preparing_references', reference_coverage=coverage), logger)
        with torch.no_grad(), torch.autocast(model.device.type, dtype=torch.bfloat16, enabled=args.precision == 'amp'):
            if hasattr(model,'anchor_context_encoder'):
                from ..dataset.anchor_context import build_anchor_context
                anchor_packs=[build_anchor_context(known,holes,hole,tokenizer,d.fim_pre_len,d.fim_suf_len,
                    max_objects=model.anchor_context_encoder.config.max_objects) for hole in holes]
                style_memory,anchor_states,anchor_masks=model.encode_observed_context(packed,anchor_packs,cancellation_event)
                anchor_memories=list(zip(anchor_states,anchor_masks))
                coverage['anchor_objects']=[int(mask.sum()) for mask in anchor_masks]
            elif hasattr(model, 'head_pattern') and pattern_mode != 'off' and any(hole[0] == 0 for hole in holes):
                from ..dataset.head_pattern import build_head_pattern_reference
                originals = known
                if refinement_context is not None:
                    origin = getattr(refinement_context, 'pattern_original', ())
                    originals = [obj for obj in known if (obj.start, obj.end, obj.column, obj.kind == ET.HOLD_NOTE) in origin]
                patterns = build_head_pattern_reference(originals, holes)
                style_memory, pattern_memory = model.head_pattern.collect(
                    model, packed, patterns['head_pattern_times'], patterns['head_pattern_masks'],
                    cancellation_event, mismatch=pattern_mode == 'mismatch',
                )
                coverage['head_pattern_references'] = 0 if pattern_memory is None else len(pattern_memory[0])
            else:style_memory = model.encode_style_context(packed, cancellation_event)
        coverage['memory_tokens'] = style_memory.shape[1]
        references = getattr(args,'fim_style_references',[])
        if references and getattr(args,'fim_style_reference_mix',.5)>0:
            from style_references import encode_external_references
            with torch.no_grad(), torch.autocast(model.device.type,dtype=torch.bfloat16,enabled=args.precision=='amp'):
                style_memory, reports = encode_external_references(model,tokenizer,args.train,references,
                    style_memory,args.fim_style_reference_mix,coverage['units'],cancellation_event)
            coverage.update(original_only=False, external_references=reports,
                            external_mix=args.fim_style_reference_mix)
        _notify_progress(progress_callback, dict(phase='references_ready', reference_coverage=coverage), logger)
        # Request-local only: changing the chart/mask always rebuilds this memory.
        del packed
    if hasattr(model, 'native_chart_input'):
        from ..dataset.native_context import build_native_context
        from ..model.native_context import NativeRequestContext
        cfg = model.native_context_config
        packed = build_native_context(audio, known, holes, sample_rate=d.sample_rate,
            hop_length=d.hop_length, unit_frames=cfg.unit_frames)
        coverage = dict(native=True, full_audio_ms=song_end, audio_coverage=1.,
            units=packed['native_bounds_ms'].shape[0])
        _notify_progress(progress_callback, dict(phase='preparing_references', reference_coverage=coverage), logger)
        with torch.no_grad(), torch.autocast(model.device.type, dtype=torch.bfloat16, enabled=args.precision == 'amp'):
            memory = model.encode_native_context(packed, cancellation_event)
        coverage['memory_tokens'] = memory.shape[1]
        complete_context = NativeRequestContext(model, memory, cfg, coverage, packed['native_frame_features'])
        _notify_progress(progress_callback, dict(phase='references_ready', reference_coverage=coverage), logger)
    elif hasattr(model,'paired_context_encoder') and getattr(args,'paired_context_mode','enabled') != 'off':
        from ..dataset.paired_context import plan_paired_context, materialize_paired_context, audit_paired_context
        from ..model.paired_context import PairedRequestContext
        cfg = model.paired_context_encoder.config
        plan = plan_paired_context(known_objects=known,holes=holes,song_end_ms=song_end,
            max_unit_ms=cfg.max_unit_ms,max_chart_tokens=cfg.max_chart_tokens)
        coverage = audit_paired_context(plan)
        _notify_progress(progress_callback,dict(phase='preparing_references',reference_coverage=coverage),logger)
        packed = materialize_paired_context(plan,audio,tokenizer,sample_rate=d.sample_rate,hop_length=d.hop_length)
        with torch.no_grad(), torch.autocast(model.device.type,dtype=torch.bfloat16,enabled=args.precision == 'amp'):
            memory = model.encode_paired_context(packed,cancellation_event)
        complete_context = PairedRequestContext(model,memory,coverage,cfg)
        _notify_progress(progress_callback,dict(phase='references_ready',reference_coverage=coverage),logger)
    all_events = []
    from .server import model_generate
    for hole_index, hole in enumerate(holes):
        _check_cancellation(cancellation_event)
        anchor_cache=None
        if anchor_memories is not None:
            from ..model.anchor_context import AnchorContextCache
            anchor_cache=AnchorContextCache()
        pre, suf = anchor_events(known, hole, holes, d.fim_pre_len, d.fim_suf_len,
                                 tokenizer.event_range[ET.TIME_SHIFT].max_value*10)
        if row_mode:
            from .fim_row_generate import generate_hole_rows

            def on_row_progress(update):
                update = dict(update)
                committed = update.pop('committed_events', None)
                holds = update.pop('active_holds', {})
                if committed is not None:
                    preview = _preview_note_objects(
                        all_events + list(committed), holds, update['current_time_ms'],
                    )
                    update.update(preview_notes=preview, generated_note_count=len(preview))
                update.update(
                    holes=[list(item) for item in holes], song_end_ms=int(round(song_end)),
                    total_holes=len(holes), current_hole=hole_index + 1,
                    current_chunk=1, chunks_in_hole=1, total_chunks=total_chunks,
                    completed_chunks=completed_chunks,
                )
                _notify_progress(progress_callback, update, logger)

            hole_events, diagnostic = generate_hole_rows(
                model, tokenizer, args, audio, timing, hole,
                [h for h in holes if h != hole], special, pre, suf,
                observed_holds=[(obj.start, obj.end, obj.column) for obj in known
                                if obj.kind == ET.HOLD_NOTE],
                conditions=complete_context or getattr(args, 'fim_conditions', None),
                progress_callback=on_row_progress if progress_callback is not None else None,
                cancellation_event=cancellation_event, logger=logger,
                generated_before=tuple(all_events),
            )
            all_events.extend(hole_events)
            args.fim_diagnostics.append(diagnostic)
            if logger:
                logger.info('FIM_ROW_HOLE ' + json.dumps(diagnostic))
            completed_chunks += 1
            preview = _preview_note_objects(all_events, {}, hole[1])
            _notify_progress(progress_callback, dict(
                phase='hole_complete', holes=[list(item) for item in holes],
                song_end_ms=int(round(song_end)), total_holes=len(holes),
                current_hole=hole_index + 1, current_chunk=1, chunks_in_hole=1,
                total_chunks=total_chunks, completed_chunks=completed_chunks,
                active_chunk=None, generated_note_count=len(preview), preview_notes=preview,
            ), logger)
            continue
        if stream_mode:
            from ..model.audio_memory import build_hole_audio_memory
            from .fim_stream_generate import generate_hole_stream

            start, end = hole
            sample = dict(
                special=special, window_t0_ms=start, chunk_end_ms=end,
                hole_ms=hole, other_holes_ms=[h for h in holes if h != hole],
                song_start_ms=0., song_end_ms=song_end,
                pre_events=pre, suf_events=suf,
                timing_events=flatten_groups(
                    group for group in event_groups(timing) if start <= group.time < end
                ),
                history_start_ms=start, history_events=[],
            )
            reference_inputs = {}
            if getattr(d, 'fim_reference_audio_enabled', False):
                reference_inputs = build_reference_audio_inputs(audio, sample, d, tokenizer)
            memory = build_hole_audio_memory(
                model.get_encoder(), audio,
                hole_ms=hole, song_end_ms=song_end,
                sample_rate=d.sample_rate, hop_length=d.hop_length,
                window_frames=d.src_seq_len - 1,
                overlap_frames=d.fim_stream_audio_overlap_frames,
                reference_inputs=reference_inputs,
                position_scale=float(getattr(d, 'fim_stream_audio_position_scale', 1.0)),
            )
            prompt = torch.tensor(build_fim_prompt(tokenizer, d, sample), dtype=torch.long)
            token_index = 0
            preview_holds = {}

            def on_stream_token(token_id, group, state):
                nonlocal token_index
                token_index += 1
                update = {
                    "phase": "token", "holes": [list(item) for item in holes],
                    "song_end_ms": int(round(song_end)), "total_holes": len(holes),
                    "current_hole": hole_index + 1, "current_chunk": 1,
                    "chunks_in_hole": 1, "total_chunks": total_chunks,
                    "completed_chunks": completed_chunks,
                    "chunk_start_ms": int(start), "chunk_end_ms": int(end),
                    "active_chunk": [int(start), int(end)],
                    "chunk_token_index": token_index,
                    "chunk_token_limit": int(d.fim_stream_max_tokens),
                    "current_time_ms": int(round(state.cursor_ms + state.pending_ticks * 10)),
                }
                if group:
                    kind = group[-1].type
                    column = next((event.value for event in group
                                   if event.type == ET.MANIA_COLUMN), None)
                    event_time = int(group[0].value)
                    if kind == ET.CIRCLE and column is not None:
                        update["preview_delta"] = [{"t": event_time, "c": column, "type": "tap"}]
                    elif kind == ET.HOLD_NOTE and column is not None:
                        preview_holds[column] = event_time
                        update["preview_delta"] = [{"t": event_time, "c": column,
                                                    "type": "hold", "end": event_time}]
                    elif kind == ET.HOLD_NOTE_END and column in preview_holds:
                        hold_start = preview_holds.pop(column)
                        update["preview_delta"] = [{"t": hold_start, "c": column,
                                                    "type": "hold", "end": event_time}]
                _notify_progress(progress_callback, update, logger)

            result = generate_hole_stream(
                model, tokenizer, memory.encoder_outputs, prompt, hole,
                precision=args.precision,
                temperature=args.temperature or 1., top_p=args.top_p or .95,
                max_new_tokens=d.fim_stream_max_tokens,
                memory_tokens=d.fim_stream_memory_tokens,
                contract_version=int(getattr(d, 'fim_stream_contract_version', 1)),
                history_layout_version=int(getattr(d, 'fim_stream_history_layout_version', 1)),
                history_token_budget=int(getattr(d, 'fim_history_len', 384)),
                history_time_budget_ms=float(getattr(d, 'fim_history_ms', 4000.)),
                token_callback=on_stream_token if progress_callback is not None else None,
                cancellation_event=cancellation_event,
            )
            _check_cancellation(cancellation_event)
            hole_events = result.events
            all_events.extend(hole_events)
            groups = list(event_groups(hole_events))
            outside = sum(not hole[0] <= group.time <= hole[1] for group in groups)
            row = dict(
                hole=list(hole), start_ms=hole[0], end_ms=hole[1],
                n_tokens=result.token_count, eos=result.ended,
                token_cap=result.token_cap, out_of_range_groups=outside,
                continuous_stream=True, audio_memory_states=memory.main_state_count,
                paired_reference_states=memory.reference_state_count,
                stream_contract_version=int(getattr(d, 'fim_stream_contract_version', 1)),
            )
            args.fim_diagnostics.append(row)
            if logger:
                logger.info('FIM_STREAM_HOLE ' + json.dumps(row))
            completed_chunks += 1
            preview_notes = _preview_note_objects(all_events, {}, end)
            _notify_progress(progress_callback, {
                "phase": "hole_complete", "holes": [list(item) for item in holes],
                "song_end_ms": int(round(song_end)), "total_holes": len(holes),
                "current_hole": hole_index + 1, "current_chunk": 1,
                "chunks_in_hole": 1, "total_chunks": total_chunks,
                "completed_chunks": completed_chunks, "active_chunk": None,
                "generated_note_count": len(preview_notes),
                "preview_notes": preview_notes,
            }, logger)
            continue
        active = {}
        hole_events = []
        chunks = chunks_by_hole[hole_index]
        for chunk_index, (start, end) in enumerate(chunks, start=1):
            _check_cancellation(cancellation_event)
            sample = dict(special=special, window_t0_ms=start, chunk_end_ms=end,
                          hole_ms=hole, other_holes_ms=[h for h in holes if h != hole],
                          song_start_ms=0., song_end_ms=song_end,
                          pre_events=pre, suf_events=suf,
                          timing_events=flatten_groups(g for g in event_groups(timing) if start <= g.time < end))
            if getattr(d, 'fim_protocol_version', 2) >= 4:
                sample.update(make_history_context(hole_events, start, hole[0], d, tokenizer))
            reference_inputs = {}
            if getattr(d, 'fim_reference_audio_enabled', False):
                reference_inputs = build_reference_audio_inputs(audio, sample, d, tokenizer)
            chunk_start_preview = _preview_note_objects(all_events, active, start)
            _notify_progress(progress_callback, {
                "phase": "chunk_running", "holes": [list(item) for item in holes],
                "song_end_ms": int(round(song_end)), "total_holes": len(holes),
                "current_hole": hole_index + 1, "current_chunk": chunk_index,
                "chunks_in_hole": len(chunks), "total_chunks": total_chunks,
                "completed_chunks": completed_chunks, "chunk_start_ms": int(start),
                "chunk_end_ms": int(end), "active_chunk": [int(start), int(end)],
                "generated_note_count": len(chunk_start_preview),
                "preview_notes": chunk_start_preview,
            }, logger)
            prompt = torch.tensor([build_fim_prompt(tokenizer, d, sample)], dtype=torch.long)
            wave = audio_window(audio, start, d.sample_rate, d.hop_length, d.src_seq_len-1)
            kwargs = dict(inputs=torch.from_numpy(wave).unsqueeze(0), decoder_input_ids=prompt,
                          decoder_attention_mask=torch.ones_like(prompt, dtype=torch.bool))
            if style_memory is not None:
                kwargs['style_memory_states'] = style_memory
            if anchor_memories is not None:
                states,mask=anchor_memories[hole_index]
                kwargs.update(decoder_anchor_states=states,decoder_anchor_mask=mask,decoder_anchor_cache=anchor_cache,
                    decoder_anchor_bounds=torch.tensor([[start-hole[0],end-hole[0]]],device=model.device))
            if text_condition is not None:
                kwargs.update(text_condition.for_chunk(start, end, hole, model))
            for key, value in reference_inputs.items():
                kwargs[key] = torch.from_numpy(value).unsqueeze(0)
            if getattr(args.train.model, 'do_song_position_embed', False):
                kwargs['song_position'] = torch.tensor([[start/song_end, min(start+(d.src_seq_len-1)*d.hop_length*1000/d.sample_rate, song_end)/song_end]])
            max_chunk_tokens = d.fim_mid_len + 1
            token_index = 0
            stream_preview = None
            token_callback = None
            if progress_callback is not None:
                stream_preview = IncrementalFIMPreview(tokenizer, (start, end), hole, active)

                def token_callback(token_id):
                    nonlocal token_index
                    token_index += 1
                    update = {
                        "phase": "token", "holes": [list(item) for item in holes],
                        "song_end_ms": int(round(song_end)), "total_holes": len(holes),
                        "current_hole": hole_index + 1, "current_chunk": chunk_index,
                        "chunks_in_hole": len(chunks), "total_chunks": total_chunks,
                        "completed_chunks": completed_chunks,
                        "chunk_start_ms": int(start), "chunk_end_ms": int(end),
                        "active_chunk": [int(start), int(end)],
                        "chunk_token_index": token_index,
                        "chunk_token_limit": max_chunk_tokens,
                        "current_time_ms": int(stream_preview.current_time),
                    }
                    preview_delta = stream_preview.push(token_id)
                    if preview_delta:
                        update["preview_delta"] = preview_delta
                    _notify_progress(progress_callback, update, logger)

            generate_kwargs = dict(
                max_new_tokens=d.fim_mid_len+1, do_sample=True,
                temperature=args.temperature or 1., top_p=args.top_p or .95,
                precision=args.precision, types_first=False,
                fim_chunk_duration_ms=end-start)
            generation_observers = {}
            if token_callback is not None:
                generation_observers["token_callback"] = token_callback
            if cancellation_event is not None:
                generation_observers["cancellation_event"] = cancellation_event
            if pattern_memory is not None and hole[0] == 0 and chunk_index == 1:
                from ..model.head_pattern import HeadPatternProcessor
                with torch.no_grad(), torch.autocast(model.device.type, dtype=torch.bfloat16, enabled=args.precision == 'amp'):
                    current = model.get_encoder(include_style=False)(
                        kwargs['inputs'].to(model.device), return_dict=True,
                    ).last_hidden_state
                    grid = model.head_pattern.audio_grid(current)
                generation_observers['head_pattern_processor'] = HeadPatternProcessor(
                    model.head_pattern, grid, pattern_memory, prompt.shape[1],
                )
            with (pairing.window(wave_for_pair,start,end,pair_memory) if pairing is not None else nullcontext()):
                output = model_generate(
                    model, tokenizer, kwargs, generate_kwargs, **generation_observers,
                )
            _check_cancellation(cancellation_event)
            if stream_preview is not None:
                final_delta = stream_preview.finish()
                if final_delta:
                    _notify_progress(progress_callback, {
                        "phase": "token", "current_hole": hole_index + 1,
                        "current_chunk": chunk_index, "chunks_in_hole": len(chunks),
                        "total_chunks": total_chunks, "completed_chunks": completed_chunks,
                        "chunk_start_ms": int(start), "chunk_end_ms": int(end),
                        "active_chunk": [int(start), int(end)],
                        "chunk_token_index": token_index,
                        "chunk_token_limit": max_chunk_tokens,
                        "preview_delta": final_delta,
                    }, logger)
            generated = output[0, prompt.shape[1]:].cpu()
            eos = (generated == tokenizer.eos_id).nonzero(as_tuple=True)[0]
            has_eos = bool(len(eos))
            capped = not has_eos and len(generated) >= d.fim_mid_len+1
            if has_eos:
                generated = generated[:eos[0]]
            events, _ = _decode_tokens(tokenizer, generated, start)
            groups = list(event_groups(events))
            outside = sum(not start <= g.time <= end for g in groups)
            stitched = stitch_chunk(events, active, (start, end), hole,
                                    include_start=refinement_context is not None)
            all_events.extend(stitched)
            hole_events.extend(stitched)
            row = dict(hole=list(hole), start_ms=start, end_ms=end,
                       n_tokens=len(generated), eos=has_eos, token_cap=capped,
                       out_of_range_groups=outside)
            if getattr(d, 'fim_protocol_version', 2) >= 4:
                row.update(history_tokens=len(sample['history_events']),
                           history_duration_ms=start-sample['history_start_ms'])
            args.fim_diagnostics.append(row)
            if logger:
                logger.info('FIM_CHUNK ' + json.dumps(row))
            completed_chunks += 1
            preview_notes = _preview_note_objects(all_events, active, end)
            _notify_progress(progress_callback, {
                "phase": "chunk_complete", "holes": [list(item) for item in holes],
                "song_end_ms": int(round(song_end)), "total_holes": len(holes),
                "current_hole": hole_index + 1, "current_chunk": chunk_index,
                "chunks_in_hole": len(chunks), "total_chunks": total_chunks,
                "completed_chunks": completed_chunks, "chunk_start_ms": int(start),
                "chunk_end_ms": int(end), "active_chunk": [int(start), int(end)],
                "generated_note_count": len(preview_notes), "preview_notes": preview_notes,
            }, logger)
        for column in list(active):
            all_events.extend(_release(column, hole[1]))
            del active[column]
        hole_preview = _preview_note_objects(all_events, active, hole[1])
        _notify_progress(progress_callback, {
            "phase": "hole_complete", "holes": [list(item) for item in holes],
            "song_end_ms": int(round(song_end)), "total_holes": len(holes),
            "current_hole": hole_index + 1, "current_chunk": len(chunks),
            "chunks_in_hole": len(chunks), "total_chunks": total_chunks,
            "completed_chunks": completed_chunks, "active_chunk": None,
            "generated_note_count": len(hole_preview),
            "preview_notes": hole_preview,
        }, logger)
    _check_cancellation(cancellation_event)
    # Retain event-group ordering (including same-time releases before heads).
    all_events = flatten_groups(event_groups(all_events))
    times, current = [], 0
    for ev in all_events:
        if ev.type == ET.TIME_SHIFT:
            current = ev.value
        times.append(current)
    final_preview = _preview_note_objects(all_events, {}, song_end)
    _notify_progress(progress_callback, {
        "phase": "finalizing", "holes": [list(hole) for hole in holes],
        "song_end_ms": int(round(song_end)), "total_holes": len(holes),
        "current_hole": len(holes), "total_chunks": total_chunks,
        "completed_chunks": completed_chunks, "active_chunk": None,
        "generated_note_count": len(final_preview),
        "preview_notes": final_preview,
    }, logger)
    return _convert_column_to_position(all_events, times)


def _hit_section(text):
    lines = text.splitlines(keepends=True)
    start = next((i+1 for i, line in enumerate(lines) if line.strip().lower() == '[hitobjects]'), None)
    if start is None:
        raise ValueError('Missing [HitObjects] section')
    end = next((i for i in range(start, len(lines)) if lines[i].strip().startswith('[')), len(lines))
    rows = [line.rstrip('\r\n') for line in lines[start:end] if line.strip() and not line.lstrip().startswith('//')]
    return ''.join(lines[:start]), rows, ''.join(lines[end:])


def _note_info(line):
    parts = line.split(',')
    time = int(parts[2])
    finish = int(parts[5].split(':')[0]) if int(parts[3]) & 128 else time
    return parts, time, finish, int(parts[0])*4//512


def output_note_diagnostics(text, hole):
    """Count exported heads and temporal damage before the merge can hide it."""
    _, rows, _ = _hit_section(text)
    notes = [_note_info(row) for row in rows if hole[0] < _note_info(row)[1] < hole[1]]
    seen, occupied = set(), {}
    invalid, duplicates, overlaps = 0, 0, 0
    for parts, start, end, column in sorted(notes, key=lambda note: note[1]):
        invalid += bool(int(parts[3]) & 128) and end <= start
        duplicates += (column, start) in seen
        overlaps += column in occupied and occupied[column] >= start
        seen.add((column, start))
        occupied[column] = max(end, occupied.get(column, end))
    return dict(heads=len(notes), nonpositive_holds=invalid,
                duplicate_heads=duplicates, same_column_overlaps=overlaps)


def select_safe_resnap_result(raw_text, snapped_text, holes, diagnostics):
    """Keep a whole hole's valid raw timing if snapping removes or collides notes."""
    header, raw_rows, footer = _hit_section(raw_text)
    _, snapped_rows, _ = _hit_section(snapped_text)
    selected = []
    for hole in holes:
        raw = output_note_diagnostics(raw_text, hole)
        snapped = output_note_diagnostics(snapped_text, hole)
        fallback = (raw['heads'] != snapped['heads'] or snapped['nonpositive_holds']
                    or snapped['duplicate_heads'] or snapped['same_column_overlaps'])
        source = raw_rows if fallback else snapped_rows
        selected.extend(row for row in source if hole[0] < _note_info(row)[1] < hole[1])
        item = next((d for d in diagnostics if list(d['hole']) == list(hole)), None)
        if item is not None:
            item.update(raw_generated_notes=raw['heads'], resnapped_notes=snapped['heads'],
                        resnap_nonpositive_holds=snapped['nonpositive_holds'],
                        resnap_duplicate_heads=snapped['duplicate_heads'],
                        resnap_same_column_overlaps=snapped['same_column_overlaps'],
                        resnap_fallback=bool(fallback), selected_notes=raw['heads'] if fallback else snapped['heads'])
    selected.sort(key=lambda row: _note_info(row)[1])
    return header + '\n'.join(selected) + '\n' + footer


def merge_fim_result(original, generated, holes):
    """Replace only masked note heads; preserve metadata and observed lines.

    Reject duplicate/overlapping new notes, including coincident tails/heads.
    An observed hold crossing a gap
    remains untouched. New holds are clipped at the gap's right boundary.
    """
    holes = normalize_holes(holes)
    header, original_rows, footer = _hit_section(original)
    _, new_rows, _ = _hit_section(generated)
    kept = [line for line in original_rows if not any(s < _note_info(line)[1] < e for s, e in holes)]
    occupied = [_note_info(line)[1:] for line in kept]
    from ..boundary_heads import BoundaryHeads
    boundary = BoundaryHeads(((min(3, max(0, c)), s) for s, _, c in occupied), [holes] * 4)
    for line in sorted(new_rows, key=lambda row: _note_info(row)[1]):
        parts, time, finish, column = _note_info(line)
        hole = next((h for h in holes if h[0] < time < h[1]), None)
        if hole is None or not 0 <= column < 4:
            continue
        if boundary.too_close(column, time, *hole):
            continue
        finish = min(finish, int(hole[1]))
        if int(parts[3]) & 128:
            if finish <= time:
                continue
            parts[5] = str(finish) + ':' + parts[5].split(':', 1)[1]
        if any(column == c and max(time, s) <= min(finish, e)
               for s, e, c in occupied):
            continue
        kept.append(','.join(parts))
        occupied.append((time, finish, column))
    kept.sort(key=lambda row: _note_info(row)[1])
    return header + '\n'.join(kept) + '\n' + footer



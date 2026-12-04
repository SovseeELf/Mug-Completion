"""Native MAP completion context for a single original-v32 generation request."""

from dataclasses import dataclass, field, replace
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from ..dataset.fim_utils import chart_objects
from ..event import ContextType, EventType
from ..inference.fim_generate import FIMGenerationCancelled
from ..model.text_control import TextControlCache
from ..p11.contracts import NoteObject, P11Error
from .conditioning import NativeCompletionCondition
from .contracts import boundary_at


class InvalidNativeOutput(ValueError):
    """A decoded object cannot be merged as a playable note."""


def _native_candidate_lines(notes, start, end):
    lines = []
    repairs = dict(zero_holds_as_taps=0, reversed_holds_as_taps=0)
    for note in notes:
        if not start <= note.start_ms < end:
            continue
        line = note.raw_line.rstrip("\r\n")
        if note.kind == "hold" and note.end_ms <= note.start_ms:
            fields = line.split(",", 5)
            fields[3] = str((int(fields[3]) & ~128) | 1)
            fields[5] = fields[5].partition(":")[2] or "0:0:0:0:"
            line = ",".join(fields)
            repair = "zero_holds_as_taps" if note.end_ms == note.start_ms else "reversed_holds_as_taps"
            repairs[repair] += 1
        # A generated file's last object may lack a line terminator.
        lines.append(line + "\n")
    return lines, repairs


def native_notes(events, *, origin=None, owns=lambda _: True):
    notes = []
    for index, obj in enumerate(chart_objects(events)):
        if not owns(obj.start) or (origin is not None and obj.start >= origin):
            continue
        hold = obj.kind == EventType.HOLD_NOTE
        start, end = int(round(obj.start)), int(round(obj.end))
        if hold and (not obj.groups or obj.groups[-1].kind != EventType.HOLD_NOTE_END):
            if origin is None:
                continue
            end = origin
        if hold and end <= start:
            continue
        notes.append(NoteObject(f"native:{index}", obj.column, start, end, "hold" if hold else "tap"))
    return tuple(notes)


@dataclass
class WindowConditioner:
    request: object
    model: object
    references: object
    seed_events: list
    seed_times: list
    progress: object = None
    cancel: object = None
    strength: float = 1.
    use_cache: bool = True
    preview_hole: tuple[int, int] | None = None
    tokenizer: object = None
    hold_repairs: dict = field(default_factory=lambda: dict(restored_hold_timings=0))
    map_only: bool = True
    difficulty_controls: object = None
    independent_start: bool = False
    policy_recorder: object = None
    first_onset: object = None
    keep_following_context: bool = False

    def seed_context(self, contexts):
        for context in contexts:
            if context["context_type"] == ContextType.MAP and not context["finished"]:
                context["events"] = list(self.seed_events)
                context["event_times"] = list(self.seed_times)

    def for_window(self, frames, frame_time, context, responsibility_bounds=None, *, encoded_audio=None):
        if self.first_onset is not None:
            self.onset_window = self.first_onset.window(int(frame_time), responsibility_bounds)
        if self.cancel is not None and self.cancel.is_set():
            raise FIMGenerationCancelled("P6 generation cancelled")
        if self.references is None and not hasattr(self.model,"p6_references"):
            return None  # Official backbone under the identical infilling harness.
        device = self.model.device
        if self.policy_recorder is not None:
            self.policy_recorder.window(self.request, int(frame_time), tuple(context["events"]), responsibility_bounds)
        if encoded_audio is None:
            with torch.no_grad():
                encoded_audio = self.model.get_encoder(include_style=False)(frames.to(device), return_dict=True)
        audio = encoded_audio.last_hidden_state
        history = native_notes(context["events"], origin=int(frame_time), owns=self.request.owns)
        if self.progress:
            self.preview_holds = {
                obj.column: int(obj.start) for obj in chart_objects(context["events"])
                if self.request.owns(obj.start) and obj.kind == EventType.HOLD_NOTE
                and obj.groups[-1].kind != EventType.HOLD_NOTE_END
            }
        bound = boundary_at(self.request, int(frame_time), history, lookback_ms=16384, lookahead_ms=16384)
        if self.independent_start:
            start, end = self.preview_hole
            if responsibility_bounds[0] != start or history:
                raise ValueError("Independent boundary masking is only valid at generation start")
            occupied = tuple(replace(n, start_ms=start) for n in self.request.original
                             if n.kind == "hold" and n.start_ms < start <= n.end_ms)
            # The native frame can begin before the hole. Some "following" notes
            # relative to that frame are still left context relative to the hole.
            following = tuple(n for n in bound.following_original if n.start_ms >= end) if self.keep_following_context else ()
            bound = replace(bound, previous_original=(), following_original=following, active_original=occupied)
        style = self.model.p6_references.condition_for_audio(self.references, audio).to(device=device, dtype=self.model.dtype)
        ranges = None
        if getattr(self.model, 'p6_revision', 1) >= 2:
            if self.preview_hole is None or responsibility_bounds is None:
                raise ValueError("P6 requires shared hole and responsibility coordinates")
            ranges = (*self.preview_hole, *responsibility_bounds)
        boundary = self.model.p6_boundary(bound, ranges).to(dtype=self.model.dtype)
        scores = dual_scores = None
        if hasattr(self.model, "p6_local_difficulty"):
            local_tokens, scores, dual_scores = self.model.p6_local_difficulty(audio, style, separate_scores=True)
            style = torch.cat((style, local_tokens.to(style.dtype)), dim=1)
        caches = (TextControlCache(), TextControlCache()) if self.use_cache else None
        condition = NativeCompletionCondition(style, boundary, self.strength, caches)
        condition.local_scores = scores
        condition.fixed_density_scores = dual_scores
        if self.difficulty_controls:
            from .difficulty import condition_region
            condition = condition_region(self.model, condition, self.difficulty_controls, self.preview_hole)
        return condition

    def observers(self, frame_time):
        counter = 0
        time_ms, column = int(frame_time), None

        def on_token(token):
            nonlocal counter, time_ms, column
            counter += 1
            delta = []
            try:
                event = self.tokenizer.decode(int(token))
            except (ValueError, TypeError):
                event = None
            if event is not None and event.type == EventType.TIME_SHIFT:
                time_ms, column = int(frame_time + event.value * 10), None
            elif event is not None and event.type == EventType.MANIA_COLUMN and 0 <= event.value < 4:
                column = event.value
            elif event is not None and column is not None and self.preview_hole:
                start, end = self.preview_hole
                if start <= time_ms < end and event.type in (EventType.CIRCLE, EventType.HOLD_NOTE):
                    if event.type == EventType.CIRCLE:
                        delta.append(dict(t=time_ms, c=column, type="tap"))
                    else:
                        self.preview_holds[column] = time_ms
                        delta.append(dict(t=time_ms, c=column, type="hold", end=time_ms))
                if time_ms <= end and event.type == EventType.HOLD_NOTE_END and column in self.preview_holds:
                    head = self.preview_holds.pop(column)
                    if time_ms > head:
                        delta.append(dict(t=head, c=column, type="hold", end=time_ms))
            self.progress(dict(phase="token", frame_start_ms=int(frame_time), current_time_ms=time_ms,
                               chunk_token_index=counter, preview_delta=delta))

        options = dict(token_callback=on_token if self.progress else None, cancellation_event=self.cancel)
        if self.first_onset is not None and self.onset_window is not None:
            options["first_onset"] = self.onset_window
        if self.policy_recorder is not None:
            options["policy_trace"] = self.policy_recorder.capture
        return options


def fill_native_holes(args, model, tokenizer, source, audio_path, output, holes, *, seed=42,
                      temperature=1., top_p=.95, gap_threshold=1500, progress=None,
                      cancel=None, strength=1., refinement_context=None, mismatch=False, difficulty_controls=None,
                      policy_recorder=None, repair_tail=False, bare_v32=False, first_onset=None):
    import copy
    from slider import Beatmap
    from transformers import set_seed
    from inference import compile_args, generate, get_config
    from ..boundary_heads import detect_regions
    from text_fusion_runtime import sha256
    from webui_refinement import build_refinement_plan, merge_refinement_text
    from ..dataset.data_utils import load_audio_file
    from ..dataset.osu_parser import OsuParser
    from ..p11.osu_io import read_osu_chart
    from .contracts import CompletionRequest

    source, audio_path, output = (Path(p).resolve() for p in (source, audio_path, output))
    args = copy.deepcopy(args)
    data = args.train.data
    audio = load_audio_file(audio_path, data.sample_rate, normalize=data.normalize_audio, cache_write=False)
    duration = len(audio) * 1000. / data.sample_rate
    chart = read_osu_chart(source)
    if holes is None:
        holes = detect_regions(chart.notes, int(duration), gap_threshold)
    if not holes:
        return None, []
    plan = build_refinement_plan(source, holes, int(duration))
    if difficulty_controls:
        if not hasattr(model,'p6_difficulty'):raise ValueError('Checkpoint has no difficulty edit module')
        if sorted(tuple(c['region']) for c in difficulty_controls)!=sorted(plan.regions):
            raise ValueError('Difficulty controls differ from edit regions')
    originals = tuple(note for note in chart.notes
                      if all(not start <= note.start_ms < end for start, end in plan.regions))
    if refinement_context is not None:
        allowed = refinement_context.pattern_original
        originals = tuple(n for n in originals if (n.start_ms, n.end_ms, n.lane, n.kind == "hold") in allowed)
    request = CompletionRequest(sha256(audio_path), sha256(source), duration, plan.regions, originals)
    beatmap = Beatmap.from_path(source)
    timing = [tp for tp in beatmap.timing_points if tp.parent is None]
    if not timing:
        raise ValueError("P6 completion requires the source timing grid")
    head = None
    if first_onset is not None and plan.regions[0][0] == 0:
        head = first_onset.bind(audio, data.sample_rate, originals, source, plan.regions[0][1])
    parser = OsuParser(args.train, tokenizer)
    events, _ = parser.parse(beatmap, 1., duration, (False, False))
    original_groups = [g for obj in chart_objects(events) if not request.owns(obj.start) for g in obj.groups]
    if progress:
        progress(dict(phase="preparing_references", holes=[list(h) for h in plan.regions]))
    args.audio_path = str(audio_path)
    args.beatmap_path = None
    args.parallel = args.add_to_beatmap = args.fill_to_beatmap = False
    args.temperature, args.top_p, args.seed = temperature, top_p, seed
    args.timing_temperature = args.mania_column_temperature = temperature
    args.difficulty = None
    args.hold_note_ratio = (sum(n.kind == "hold" for n in originals) / len(originals)) if originals else None
    candidates = []
    diagnostics = []
    device = model.device.type
    with torch.no_grad(), torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda" and args.precision == "amp"):
        encoder = model.get_encoder(include_style=False)
        if getattr(model,"inference_compute_precision",None) == "fp4_graph":
            from .reference_compute import FrozenReferenceReplay
            encoder = FrozenReferenceReplay(encoder,model.p6_references.encoder.config.unit_frames*data.hop_length)
        if bare_v32 and hasattr(model,"p6_references"):
            raise ValueError("Bare-v32 evaluation requires the original backbone")
        references = None if bare_v32 else model.p6_references.encode_references(
            request, audio, encoder, sample_rate=data.sample_rate,
            hop_length=data.hop_length, cancellation_event=cancel, mismatch=mismatch,
        )
        del encoder
        set_seed(seed)
        with TemporaryDirectory(prefix="p6_native_", dir=output.parent) as scratch:
            def decode(index, start, end, past, boundary_plan, repairing=False):
                if cancel is not None and cancel.is_set():
                    raise FIMGenerationCancelled("P6 generation cancelled")
                args.start_time, args.end_time, args.output_path = start, end, scratch
                compile_args(args, verbose=False)
                config, settings = get_config(args)

                def update(event):
                    if event.get("preview_delta"):
                        event = dict(event, preview_delta=[
                            n for n in event["preview_delta"]
                            if not boundary_plan.boundary_heads.too_close(n["c"], n["t"], start, end)
                        ])
                    progress(dict(event, current_hole=index, total_holes=len(plan.regions), tail_repair=repairing,
                                  chunk_start_ms=start, chunk_end_ms=end))

                conditioned = WindowConditioner(
                    request, model, references, [e for g in past for e in g.events],
                    [g.time for g in past for _ in g.events], update if progress else None,
                    cancel, strength, preview_hole=(start, end), tokenizer=tokenizer,
                    difficulty_controls=difficulty_controls, policy_recorder=policy_recorder,
                    first_onset=head if start == 0 and not repairing else None,
                )
                if progress and index == 1 and not repairing:
                    progress(dict(phase="generating", holes=[list(h) for h in plan.regions],
                                  song_end_ms=int(duration), preview_notes=[]))
                _, path, _ = generate(args, generation_config=config, beatmap_config=settings,
                                      model=model, tokenizer=tokenizer, timing_override=timing,
                                      completion=conditioned, verbose=False)
                try:
                    generated = read_osu_chart(path)
                except P11Error as exc:
                    raise InvalidNativeOutput(f"Invalid native MAP objects: {exc}") from exc
                lines, repairs = _native_candidate_lines(generated.notes, start, end)
                return lines, repairs, conditioned.hold_repairs

            for index, (start, end) in enumerate(plan.regions, 1):
                past = sorted((g for g in original_groups if g.time < start), key=lambda g: g.time)
                lines, repairs, holds = decode(index,start,end,past,plan)
                candidates.extend(lines)
                diagnostics.append(dict(hole=[start, end], decoded_objects=len(lines),
                                        **holds, **repairs))
            header = "".join(chart.lines[:chart.hit_start])
            text, report = merge_refinement_text(plan, header + "".join(candidates))
            if repair_tail and not difficulty_controls and policy_recorder is None:
                from .tail_repair import audible_tail
                first_pass = Path(scratch)/"first_pass.osu"
                first_pass.write_text(text,encoding="utf8",newline="")
                first_plan = build_refinement_plan(first_pass,plan.regions,int(duration))
                peak = float(max(abs(audio.min()),abs(audio.max()))) if len(audio) else 0.
                tails = [(i,r,tail) for i,r in enumerate(plan.regions,1)
                         if (tail := audible_tail(first_plan.notes,r,audio,data.sample_rate,peak,gap_threshold))]
                if tails:
                    insert = build_refinement_plan(first_pass,[tail for _,_,tail in tails],int(duration))
                    if insert.editable:
                        raise RuntimeError("Tail repair would replace existing note heads")
                    completed = Beatmap.from_path(first_pass)
                    written_events,_ = parser.parse(completed,1.,duration,(False,False))
                    written = chart_objects(written_events)
                    extra = []
                    for i,(start,_),(left,right) in tails:
                        # The request and encoded references stay tied to the user's original.
                        # Supply accepted notes from this hole as continuation history only.
                        past = [g for g in original_groups if g.time < left]
                        past.extend(g for obj in written if start <= obj.start < left
                                    for g in obj.groups if g.time < left)
                        set_seed((seed+i)%2_000_000_000)
                        info = diagnostics[i-1]
                        info["tail_retry_region"] = [left,right]
                        try:
                            rows,_,_ = decode(i,left,right,sorted(past,key=lambda g:g.time),insert,True)
                        except InvalidNativeOutput as exc:
                            info["tail_retry_error"] = str(exc)
                            continue
                        extra.extend(rows)
                        info["tail_retry_candidates"] = len(rows)
                    if extra:
                        text, additional = merge_refinement_text(insert,header+"".join(extra))
                        report["added"] += additional["added"]
                        report["tail_repair"] = additional
            if head is not None:
                verified = Path(scratch) / "first_onset_check.osu"
                verified.write_text(text, encoding="utf8", newline="")
                diagnostics[0]["first_onset"] = head.verify(read_osu_chart(verified).notes)
    if cancel is not None and cancel.is_set():
        raise FIMGenerationCancelled("P6 generation cancelled")
    if progress:
        progress(dict(phase="finalizing", current_hole=len(plan.regions), total_holes=len(plan.regions)))
    output.write_text(text, encoding="utf8", newline="")
    if progress:
        progress(dict(phase="complete", holes=[list(h) for h in plan.regions],
                      generated_note_count=report["added"], diagnostics=diagnostics,
                      merge_report=report))
    return str(output), [list(h) for h in plan.regions]

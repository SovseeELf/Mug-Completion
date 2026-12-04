"""Build teacher-forced MAP examples on the same native windows as generation."""

from dataclasses import dataclass
from copy import copy

import torch

from ..dataset.fim_utils import chart_objects
from ..event import ContextType, EventType
from .runtime import native_notes
from .window import responsibility


def grouped_events(events, owns):
    return groups_from_objects(chart_objects(events), owns)


def groups_from_objects(objects, owns):
    groups = [group for obj in objects if owns(obj.start) for group in obj.groups]
    groups.sort(key=lambda g: g.time)
    return groups


def flatten(groups):
    return [event for group in groups for event in group.events]


@dataclass(frozen=True)
class NativeExample:
    frames: torch.Tensor
    input_ids: torch.Tensor
    labels: torch.Tensor
    origin_ms: int
    prefix_events: tuple
    nonempty: bool
    bounds: tuple = ()
    history_mode: str = "truth"


class NativeCompletionExamples:
    def __init__(self, args, model, tokenizer):
        from ..inference import Preprocessor, Processor

        self.args = args
        self.tokenizer = tokenizer
        self.processor = Processor(args, model, tokenizer)
        self.preprocessor = Preprocessor(args, parallel=False)

    def windows(self, audio, hole):
        preprocessor = copy(self.preprocessor)
        preprocessor.start_time, preprocessor.end_time = hole
        return preprocessor.segment(audio)

    def build(self, audio, events, timing, config, request, hole, window_index, *, history_mode="truth",
              history_events=None, independent_start=False, windows=None, objects=None):
        from ..inference.server import get_eos_token_id

        prep, processor = self.preprocessor, self.processor
        frames, clocks, duration = self.windows(audio, hole) if windows is None else windows
        if not 0 <= window_index < len(clocks):
            raise ValueError("P6 sample window is outside the native audio clock")
        origin = int(clocks[window_index])
        start, end = hole
        previous, right = responsibility(clocks, window_index, hole, prep.lookahead_max_time)
        if previous >= right:
            raise ValueError("P6 sample window does not own time in this hole")
        if independent_start and previous != start:
            raise ValueError("Independent start requires the first owned window")
        if objects is None:
            objects = chart_objects(events)
        observed = [] if independent_start else groups_from_objects(objects, lambda ms: not request.owns(ms))
        target = groups_from_objects(objects, lambda ms: start <= ms < end)
        if history_mode not in ("truth", "missing", "generated"):
            raise ValueError("Invalid P6 history condition")
        past = [g for g in target if g.time < previous]
        if history_mode == "generated":
            if history_events is None:
                raise ValueError("Generated history must include its actual event sequence")
            past = grouped_events(history_events, lambda ms: start <= ms < end)
            if any(g.time >= previous for g in past):
                raise ValueError("Generated history crosses its supervision boundary")
        if history_mode == "missing":
            active = [obj for obj in objects if start <= obj.start < previous
                      and obj.kind == EventType.HOLD_NOTE and obj.end >= previous]
            past = [g for obj in active for g in obj.groups if g.time < previous]
        prefix = sorted(
            [g for g in observed if g.time < start] + past,
            key=lambda group: group.time,
        )
        shared = {ContextType.TIMING: timing}
        ins, outs, special = processor._get_viable_template(
            in_context=[], out_context=[ContextType.MAP, ContextType.SV],
            extra_in_context=shared, gamemode=3,
        )
        in_context = processor.get_in_context(in_context=ins, extra_in_context=shared,
                                              beatmap_path=None, song_length=duration)
        out_context = processor.get_out_context(out_context=outs, generation_config=config,
                                                given_context=[], beatmap_path=None,
                                                extra_in_context=shared, song_length=duration, verbose=False)
        index = next(i for i, ctx in enumerate(out_context) if ctx["context_type"] == ContextType.MAP)
        out_context[index].update(events=flatten(prefix),
                                  event_times=[g.time for g in prefix for _ in g.events])
        prompt, _ = processor.get_prompts(
            processor.prepare_context_sequences(in_context, origin, False, special),
            processor.prepare_context_sequences(out_context[:index + 1], origin, True, special),
        )
        write = [g for g in target if previous <= g.time < right]
        suffix = processor._encode(flatten(write), origin)[0]
        stop = self.tokenizer.context_eos[ContextType.MAP]
        if right < end:
            later = next((g for g in target if right <= g.time < origin + prep.miliseconds_per_sequence), None)
            if later is not None:
                candidate = int(processor._encode(later.events[:1], origin)[0, 0])
                cutoff = processor.lookahead_time_range.start if getattr(self.args, "p6_revision", 1) >= 2 else None
                if candidate in get_eos_token_id(self.tokenizer, lookahead_time=processor.lookahead_time,
                                                  context_type=ContextType.MAP, time_stop_start=cutoff):
                    stop = candidate
        ids = torch.cat((prompt[0], suffix, torch.tensor([stop])))
        if ids.numel() > processor.tgt_seq_len:
            raise ValueError("P6 sample exceeds the native decoder budget")
        labels = ids[1:].clone()
        labels[:prompt.shape[1] - 1] = -100
        return NativeExample(frames[window_index:window_index + 1], ids[:-1][None], labels[None],
                             origin, tuple(flatten(prefix)),
                             any(g.kind in (EventType.CIRCLE, EventType.HOLD_NOTE) for g in write),
                             (start, end, previous, right), history_mode)

    def rollout_prefix(self, audio, events, timing, config, request, hole, sample, model, references, seconds, objects=None):
        from ..event import Event, EventType
        from .runtime import WindowConditioner
        from .runtime import native_notes
        from ..inference import Processor
        start, end = hole
        join = sample.bounds[2]
        left = max(start, join - int(seconds * 1000))
        if join - left < 2000:
            raise ValueError("Insufficient past for a free rollout")
        args = copy(self.args)
        args.start_time, args.end_time = left, join
        args.parallel = False
        processor = Processor(args, model, self.tokenizer)
        if objects is None:
            objects = chart_objects(events)
        seed = [g for g in groups_from_objects(objects, lambda ms: ms < left and
                                               (not request.owns(ms) or start <= ms < end)) if g.time < left]
        condition = WindowConditioner(request, model, references, flatten(seed),
                                      [g.time for g in seed for _ in g.events], use_cache=True,
                                      preview_hole=(left, join), tokenizer=self.tokenizer)
        with torch.no_grad():
            generated = processor.generate(sequences=self.windows(audio, (left, join)),
                generation_config=config, in_context=[], out_context=[ContextType.MAP],
                extra_in_context={ContextType.TIMING: timing}, completion=condition, verbose=False)[0][0]
        # Processor's public result uses osu positions; training prefixes use native columns.
        native = []
        for event in generated:
            if event.type == EventType.POS_X:
                native.append(Event(EventType.MANIA_COLUMN, min(3, max(0, int(event.value * 4 // 512)))))
            elif event.type != EventType.POS_Y:
                native.append(event)
        past = flatten([g for g in groups_from_objects(objects, lambda ms: start <= ms < left)
                        if g.time < left])
        prefix = past + flatten([g for g in grouped_events(native, lambda ms: start <= ms < end) if g.time < join])
        expected = {n.lane for n in native_notes(flatten(groups_from_objects(objects, lambda ms: start <= ms < end)), origin=join)
                    if n.kind == "hold" and n.end_ms >= join}
        actual = {n.lane for n in native_notes(prefix, origin=join) if n.kind == "hold" and n.end_ms >= join}
        if actual != expected:
            raise ValueError("Rollout hold occupancy differs at supervision join")
        return prefix

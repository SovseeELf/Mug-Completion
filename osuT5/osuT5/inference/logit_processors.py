import torch
import torch.nn.functional as F
from transformers import LogitsProcessor

from osuT5.osuT5.dataset.data_utils import TIMED_EVENTS
from osuT5.osuT5.event import EventType, Event
from osuT5.osuT5.tokenizer import Tokenizer

MILISECONDS_PER_SECOND = 1000
MILISECONDS_PER_STEP = 10


def get_beat_type_tokens(tokenizer: Tokenizer) -> tuple[int, ...]:
    beat_range = [
        tokenizer.event_start[EventType.BEAT],
        tokenizer.event_start[EventType.MEASURE],
    ]
    if EventType.TIMING_POINT in tokenizer.event_start:
        beat_range.append(tokenizer.event_start[EventType.TIMING_POINT])
    return tuple(beat_range)


def get_mania_type_tokens(tokenizer: Tokenizer) -> tuple[int, ...]:
    return tuple([
        tokenizer.event_start[EventType.CIRCLE],
        tokenizer.event_start[EventType.HOLD_NOTE],
        tokenizer.event_start[EventType.HOLD_NOTE_END],
    ] if EventType.HOLD_NOTE_END in tokenizer.event_start else [])


def get_scroll_speed_tokens(tokenizer: Tokenizer) -> tuple[int, ...]:
    return tuple(range(tokenizer.event_start[EventType.SCROLL_SPEED], tokenizer.event_end[EventType.SCROLL_SPEED])
                 if EventType.SCROLL_SPEED in tokenizer.event_start else [])


class TimeshiftBias(LogitsProcessor):
    def __init__(self, timeshift_bias: float, time_start: int, time_end: int):
        self.timeshift_bias = timeshift_bias
        self.time_range = slice(time_start, time_end)

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.Tensor:
        scores_processed = scores.clone()
        scores_processed[:, self.time_range] += self.timeshift_bias
        return scores_processed


class ConditionalTemperatureLogitsWarper(LogitsProcessor):
    def __init__(
            self,
            temperature: float,
            timing_temperature: float,
            mania_column_temperature: float,
            taiko_hit_temperature: float,
            types_first: bool,
            beat_type_tokens: tuple[int, ...],
            mania_type_tokens: tuple[int, ...],
            scroll_speed_tokens: tuple[int, ...],
    ):
        self.temperature = temperature
        self.conditionals = []

        if timing_temperature != temperature and len(beat_type_tokens) > 0:
            self.conditionals.append((timing_temperature, beat_type_tokens, 1))
        if mania_column_temperature != temperature and len(mania_type_tokens) > 0:
            self.conditionals.append((mania_column_temperature, mania_type_tokens, 3))
        if taiko_hit_temperature != temperature and len(scroll_speed_tokens) > 0:
            self.conditionals.append((taiko_hit_temperature, scroll_speed_tokens, 1))

        if not types_first:
            print("WARNING: Conditional temperature is not supported for types_first=False. Ignoring.")
            self.conditionals = []

        self.max_offset = max([offset for _, _, offset in self.conditionals], default=0)

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.Tensor:
        if len(self.conditionals) > 0:
            lookback = input_ids[0, -self.max_offset:].cpu()
            for temperature, tokens, offset in self.conditionals:
                if len(lookback) >= offset and lookback[-offset] in tokens:
                    return scores / temperature

        return scores / self.temperature


class LookbackBiasLogitsWarper(LogitsProcessor):
    """This logit processor adjusts for bias in the frequency of generated events in case there is a lookback window,
    and it is not full of generated tokens. In this case, the lookback window will be considered multiple times for
    generating the next token, so we nill the scores of the lookback tokens and increase the chance of eos.
    """
    def __init__(self, lookback_max_time: float, tokenizer: Tokenizer, types_first: bool, device):
        self.types_first = types_first  # Lookback bias is only supported for types_first=True
        self.lookback_start = tokenizer.event_start[EventType.TIME_SHIFT]
        self.lookback_end = tokenizer.encode(Event(EventType.TIME_SHIFT, int(lookback_max_time / MILISECONDS_PER_STEP)))
        self.lookback_range = torch.full((tokenizer.vocab_size_out,), False, dtype=torch.bool, device=device)
        self.lookback_range[self.lookback_start:self.lookback_end] = True
        self.other_range = ~self.lookback_range
        self.eos_ids = torch.tensor([tokenizer.eos_id] + [tokenizer.context_eos[context] for context in tokenizer.context_eos], dtype=torch.long, device=device)

        self.last_scores = None
        self.timed_tokens = []
        for event_type in TIMED_EVENTS:
            if event_type in tokenizer.event_start:
                self.timed_tokens.extend(list(range(tokenizer.event_start[event_type], tokenizer.event_end[event_type])))
        self.timed_tokens = torch.tensor(self.timed_tokens, dtype=torch.long, device=device)

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.Tensor:
        if not self.types_first:
            scores_processed = scores.clone()
            scores_processed[:, self.lookback_range] = -torch.inf
            return scores_processed

        scores_processed = scores

        if input_ids.shape[1] != 0 and self.last_scores is not None:
            last_token = input_ids[:, -1]
            last_timed = torch.isin(last_token, self.timed_tokens)
            if last_timed.any():
                # The scores are for a timeshift event
                last_probs = F.softmax(self.last_scores, dim=-1)
                probs = F.softmax(scores, dim=-1)
                prob_eos = last_probs[:, self.eos_ids].sum(dim=-1)
                prob_event = 1 - prob_eos
                s = 1 / (probs[:, self.other_range].sum(dim=-1) * prob_event + prob_eos)
                probs[:, self.lookback_range] = 0
                probs[:, self.other_range] *= s.unsqueeze(1)
                # Probability of eos now which should have been at the previous token
                prob_eos_extra = torch.clip((s - 1) * prob_eos / prob_event, 0, 1)  # Clip to avoid numerical instability
                probs[:, self.lookback_start] = prob_eos_extra  # This will be treated as eos if trim lookback is true

                scores_processed = torch.where(last_timed.unsqueeze(1), torch.log(probs), scores)

        self.last_scores = scores
        return scores_processed


class FIMChunkLogitsProcessor(LogitsProcessor):
    """Time-first 4K grammar, restricted to the requested chunk interval."""

    def __init__(self, tokenizer, duration_ms):
        self.tokenizer = tokenizer
        self.max_time = int(round(duration_ms / 10))

    def __call__(self, input_ids, scores):
        tok = self.tokenizer
        kinds = {EventType.CIRCLE, EventType.HOLD_NOTE, EventType.HOLD_NOTE_END,
                 EventType.HOLD_NOTE_SUSTAIN}
        for row in range(len(input_ids)):
            last = int(input_ids[row, -1])
            ev = None
            if last != tok.mid_id:
                try:
                    ev = tok.decode(last)
                except ValueError:
                    pass
            if ev is None or ev.type in kinds:
                allowed = {EventType.TIME_SHIFT}
                eos = True
            elif ev.type == EventType.TIME_SHIFT:
                allowed, eos = {EventType.SNAPPING, EventType.MANIA_COLUMN}, False
            elif ev.type == EventType.SNAPPING:
                allowed, eos = {EventType.MANIA_COLUMN}, False
            elif ev.type == EventType.MANIA_COLUMN:
                allowed, eos = kinds | {EventType.HITSOUND, EventType.VOLUME}, False
            elif ev.type == EventType.HITSOUND:
                allowed, eos = kinds | {EventType.VOLUME}, False
            else:
                allowed, eos = kinds, False
            mask = torch.ones_like(scores[row], dtype=torch.bool)
            for kind in allowed:
                if kind not in tok.event_start:
                    continue
                start, end = tok.event_start[kind], tok.event_end[kind]
                if kind == EventType.TIME_SHIFT:
                    end = min(end, start + self.max_time + 1)
                elif kind == EventType.MANIA_COLUMN:
                    end = min(end, start + 4)
                mask[start:end] = False
            if eos:
                mask[tok.eos_id] = False
            scores[row].masked_fill_(mask, -torch.inf)
        return scores


class MonotonicTimeShiftLogitsProcessor(LogitsProcessor):
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.time_shift_start = tokenizer.event_start[EventType.TIME_SHIFT]
        self.time_shift_end = tokenizer.event_end[EventType.TIME_SHIFT]
        reset_ids = [tokenizer.sos_id] + list(getattr(tokenizer, "context_sos", {}).values())
        if hasattr(tokenizer, "mid_id"):
            reset_ids.append(tokenizer.mid_id)
        self.sos_ids = torch.tensor(reset_ids)

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        device = input_ids.device
        batch_size, seq_len = input_ids.shape
        self.sos_ids = self.sos_ids.to(device)

        # Create masks for time_shift and sos tokens
        is_time_shift = (input_ids >= self.time_shift_start) & (input_ids < self.time_shift_end)
        is_sos = torch.isin(input_ids, self.sos_ids)

        # Only the most recent time or reset token matters. Fixed-shape
        # gather/masked_fill avoid synchronizing CUDA for boolean row indexing.
        positions = torch.arange(seq_len, device=device)
        latest = torch.where(is_time_shift | is_sos, positions, 0).amax(dim=1, keepdim=True)
        last_token = input_ids.gather(1, latest)
        active = (is_time_shift & ~is_sos).gather(1, latest)
        time_ids = torch.arange(self.time_shift_start, self.time_shift_end, device=device)
        scores[:, self.time_shift_start:self.time_shift_end].masked_fill_(active & (time_ids < last_token), -torch.inf)

        return scores

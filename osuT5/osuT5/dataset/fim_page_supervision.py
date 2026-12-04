"""Training labels for C3 offsets and naturally calibrated page entry."""
import copy
from .fim_stream import STREAM_TIME_DELTA_MAX_TICKS
from .fim_stream_grammar import FIMStreamLogitsProcessor


def page_offset_positions(tokenizer,tokens):
    tokens=[int(token) for token in tokens]
    marker=tokenizer.stream_time_delta_start+STREAM_TIME_DELTA_MAX_TICKS
    return [index for index,token in enumerate(tokens)
            if index>0 and tokens[index-1]==marker
            and tokenizer.stream_time_delta_start <= token < marker]


def page_entry_decisions(tokenizer,tokens,hole,*,initial_state=None):
    """Collect enter AND continue labels at natural frequency; forced entries need no loss.

    Replay the full teacher-forced stream with the deployed state machine.
    No independent grammar, truth-dependent frontier or per-positive reweighting.
    """
    grammar=FIMStreamLogitsProcessor(tokenizer,hole,1,contract_version=3)
    if initial_state is not None:
        if (initial_state.contract_version != 3
                or (initial_state.hole_start_ms,initial_state.hole_end_ms) != tuple(map(float,hole))
                or initial_state.ended or initial_state.phase != 'delta'
                or initial_state.has_pending_delta):
            raise ValueError('Local page supervision requires a compatible complete-group state')
        grammar.state=copy.deepcopy(initial_state)
    decisions=[]
    start=tokenizer.stream_time_delta_start
    for index,token in enumerate(tokens):
        token=int(token)
        if start <= token < tokenizer.end_hole_id:
            bounds=grammar.clock_token_bounds()
            if bounds is not None:
                low,high,marker=bounds
                if marker is not None and low < high:
                    if token != marker and not low <= token < high:
                        raise ValueError('Page-entry label is outside the deployed clock candidates')
                    decisions.append((index,low-start,high-start,token==marker))
        grammar.state.push(token)
    return decisions

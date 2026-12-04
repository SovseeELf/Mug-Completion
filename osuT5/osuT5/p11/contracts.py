"""Explicit time, ownership and diagnostic contracts for P11."""
from dataclasses import dataclass
import math
from numbers import Integral


@dataclass(frozen=True)
class NoteObject:
    id: str
    lane: int
    start_ms: int
    end_ms: int
    kind: str
    raw_line: str = ''


@dataclass(frozen=True)
class EditRegion:
    start_ms: int
    end_ms: int
    lane_mask: tuple[bool, ...] = (True, True, True, True)


@dataclass(frozen=True)
class CompletionRequest:
    audio_duration_ms: float
    observed: tuple[NoteObject, ...]
    regions: tuple[EditRegion, ...]

    @property
    def timeline_ms(self):
        # All event cells are in [0, audio duration); no synthetic tail cell.
        return math.ceil(self.audio_duration_ms)


@dataclass(frozen=True)
class ContractIssue:
    reason: str
    message: str
    source: str = ''
    object_id: str = ''
    lane: int | None = None
    time_ms: int | None = None


@dataclass
class ValidationReport:
    issues: list[ContractIssue]

    @property
    def ok(self):
        return not self.issues

    def require(self):
        if self.issues:
            raise P11Error(self.issues)
        return self


class P11Error(ValueError):
    def __init__(self, issues, message=''):
        if isinstance(issues, str):
            issues = [ContractIssue(issues, message)]
        self.issues = list(issues)
        super().__init__('; '.join(f'{i.reason}: {i.message} '
                                  f'[object={i.object_id}, lane={i.lane}, time={i.time_ms}]'
                                  for i in self.issues[:12]))


def is_integer(value):
    return isinstance(value, Integral) and not isinstance(value, bool)


def validate_notes(notes, timeline_ms):
    issues, valid = [], []
    if not is_integer(timeline_ms) or timeline_ms <= 0:
        return ValidationReport([ContractIssue('OUT_OF_AUDIO_RANGE', 'Invalid timeline length')])
    for note in notes:
        def issue(reason, message):
            issues.append(ContractIssue(reason, message, object_id=note.id,
                                        lane=note.lane, time_ms=note.start_ms))
        if not is_integer(note.lane) or not 0 <= note.lane < 4:
            issue('UNSUPPORTED_MODE', 'A note must belong to lane 0..3')
        elif not is_integer(note.start_ms) or not is_integer(note.end_ms):
            issue('NON_INTEGER_TIME', 'P11 does not round input event times')
        elif not 0 <= note.start_ms <= note.end_ms < timeline_ms:
            issue('OUT_OF_AUDIO_RANGE', 'Object outside audio or reversed duration')
        elif note.kind not in ('tap', 'hold'):
            issue('UNSUPPORTED_OBJECT', 'Only taps and holds are supported')
        elif note.kind == 'hold' and note.end_ms == note.start_ms:
            issue('ZERO_LENGTH_HOLD', 'A hold must have positive duration')
        elif note.kind == 'tap' and note.end_ms != note.start_ms:
            issue('UNSUPPORTED_OBJECT', 'Tap end must equal its start')
        else:
            valid.append(note)
    previous = {}
    for note in sorted(valid, key=lambda n: (n.start_ms, n.lane, n.end_ms)):
        old = previous.get(note.lane)
        if old is not None and note.start_ms <= old.end_ms:
            reason = ('DUPLICATE_HEAD' if note.start_ms == old.start_ms else
                      'HEAD_AT_RELEASE' if note.start_ms == old.end_ms else 'HEAD_WHILE_HELD')
            issues.append(ContractIssue(reason, f'Conflicts with {old.id}', object_id=note.id,
                                        lane=note.lane, time_ms=note.start_ms))
        if old is None or note.end_ms >= old.end_ms:
            previous[note.lane] = note
    return ValidationReport(issues)


def validate_request(request):
    if (isinstance(request.audio_duration_ms, bool)
            or not isinstance(request.audio_duration_ms, (int, float))
            or not math.isfinite(request.audio_duration_ms) or request.audio_duration_ms <= 0):
        return ValidationReport([ContractIssue('OUT_OF_AUDIO_RANGE', 'Audio duration must be finite and positive')])
    report = validate_notes(request.observed, request.timeline_ms)
    for region in request.regions:
        if (not is_integer(region.start_ms) or not is_integer(region.end_ms)):
            report.issues.append(ContractIssue('NON_INTEGER_TIME', 'Edit endpoints must be integers'))
        elif not 0 <= region.start_ms < region.end_ms <= request.timeline_ms:
            report.issues.append(ContractIssue('EDIT_OWNERSHIP_CONFLICT', 'Invalid edit interval'))
        if len(region.lane_mask) != 4 or any(type(v) is not bool for v in region.lane_mask):
            report.issues.append(ContractIssue('UNSUPPORTED_MODE', 'Expected four boolean lane flags'))
    return report

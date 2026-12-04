"""An output-side pattern reader for the first P5 head-hole chunk."""

from bisect import bisect_right

import torch
from torch import nn
from torch.nn import functional as F

from ..event import EventType as ET


class PatternTokens:
    def __init__(self, tokenizer):
        self.column = tokenizer.event_start[ET.MANIA_COLUMN]
        self.tap = tokenizer.event_start[ET.CIRCLE]
        self.hold = tokenizer.event_start[ET.HOLD_NOTE]
        self.time = tokenizer.event_start[ET.TIME_SHIFT]
        self.time_end = tokenizer.event_end[ET.TIME_SHIFT]
        self.snap = range(tokenizer.event_start[ET.SNAPPING], tokenizer.event_end[ET.SNAPPING])
        self.kind_after = set(range(self.column, self.column + 4))
        for kind in (ET.HITSOUND, ET.VOLUME):
            if kind in tokenizer.event_start:
                self.kind_after.update(range(tokenizer.event_start[kind], tokenizer.event_end[kind]))
        self.columns = tuple(range(self.column, self.column + 4))
        self.onsets = (self.tap, self.hold)

    def action(self, last):
        if self.time <= last < self.time_end or last in self.snap:
            return self.columns
        if last in self.kind_after:
            return self.onsets
        return ()


class PatternPrefix:
    """Same incremental causal state for teacher forcing and sampled tokens."""

    def __init__(self, tokens):
        self.tokens = tokens
        self.time = -1
        self.column = -1
        self.groups = []
        self.current = [0, 0]

    def push(self, token):
        t = self.tokens
        if t.time <= token < t.time_end:
            time = (token - t.time) * 10
            if time != self.time:
                if any(self.current):
                    self.groups = (self.groups + [(self.time, *self.current)])[-8:]
                self.time = time
                self.current = [0, 0]
            self.column = -1
        elif token in t.columns:
            self.column = token - t.column
        elif token in t.onsets and self.column >= 0:
            self.current[token == t.hold] |= 1 << self.column

    def features(self):
        groups = [(0, 0, 0)] * (8 - len(self.groups))
        groups += [(max(0, self.time - time), tap, hold) for time, tap, hold in self.groups]
        return groups + [(0, *self.current)]


def pattern_features(times, masks):
    bits = torch.arange(4, device=masks.device)
    lanes = ((masks[..., None] >> bits) & 1).flatten(-2).float()
    clocks = times.float().clamp(0, 4000).div(4000).unsqueeze(-1)
    return torch.cat((lanes, clocks), dim=-1)


class HeadPatternReader(nn.Module):
    def __init__(self, hidden_size, tokenizer, frame_ms):
        super().__init__()
        self.tokens = PatternTokens(tokenizer)
        self.frame_ms = frame_ms
        self.pattern = nn.Sequential(nn.Linear(8 * 9, 128), nn.GELU(), nn.Linear(128, 128))
        self.history = nn.Sequential(nn.Linear(9 * 9 + 4, 128), nn.GELU(), nn.Linear(128, 128))
        self.audio = nn.Linear(hidden_size, 128)
        self.fuse = nn.Sequential(nn.Linear(384, 128), nn.GELU(), nn.Linear(128, 128))
        self.residual = nn.Linear(128, 6)
        self.future = nn.Linear(128, 32)
        self.empty_score = nn.Parameter(torch.zeros(()))
        nn.init.zeros_(self.residual.weight)
        nn.init.zeros_(self.residual.bias)

    def audio_grid(self, states):
        return F.avg_pool1d(states[0].float().T[None], 25, stride=1, padding=12,
                            count_include_pad=False)[0].T

    def collect(self, model, style, times, masks, cancellation_event=None, *, mismatch=False):
        times, masks = times.reshape(-1, 8), masks.reshape(-1, 8, 2)
        device = model.device
        clocks = times.reshape(-1)
        features = self.audio.weight.new_zeros((clocks.numel(), self.audio.in_features))
        seen = torch.zeros(clocks.numel(), dtype=torch.bool, device=device)

        def observe(states, start, end):
            selected = ((clocks >= start) & (clocks < end)).nonzero().flatten()
            if selected.numel():
                index = ((clocks[selected] - start) / self.frame_ms).round().long()
                grid = self.audio_grid(states)
                features[selected.to(device)] = grid[index.to(device).clamp(max=len(grid) - 1)].to(features.dtype)
                seen[selected.to(device)] = True

        with torch.no_grad():
            style_memory = model.style_context_encoder(
                style, audio_encoder=model.get_encoder(include_style=False),
                hop_length=model.config.hop_length, sample_rate=model.config.sample_rate,
                cancellation_event=cancellation_event, audio_observer=observe,
            )
        valid_groups = times.to(device) >= 0
        valid = (seen.view(-1, 8) | ~valid_groups).all(1) & (valid_groups.sum(1) >= 4)
        if not valid.any():
            return style_memory, None
        audio = features.reshape(-1, 8, self.audio.in_features).sum(1)[valid]
        audio = audio / valid_groups.sum(1)[valid, None]
        times, masks = times.to(device)[valid], masks.to(device)[valid]
        relative = torch.where(times >= 0, times - times[:, :1], 0)
        charts = pattern_features(relative, masks).flatten(1)
        if mismatch:
            charts = charts.roll(max(1, len(charts) // 2), dims=0)
        return style_memory, (audio, charts)

    def project_memory(self, memory):
        audio, charts = memory
        return F.normalize(self.audio(audio).float(), dim=-1), self.pattern(charts)

    def forward(self, grid, memory, times, histories, columns, *, projected=False):
        index = (times / self.frame_ms).round().long().clamp(0, len(grid) - 1)
        current_audio = grid[index]
        query = self.audio(current_audio)
        history = pattern_features(histories[..., 0], histories[..., 1:]).flatten(1)
        column = F.one_hot(columns.clamp_min(0), 4) * (columns[:, None] >= 0)
        context = self.history(torch.cat((history, column.float()), dim=-1))
        keys, patterns = memory if projected else self.project_memory(memory)
        # The match score reads audio only. Pattern order stays in the values.
        scores = 8 * (F.normalize(query.float(), dim=-1) @ keys.T)
        scores, selected = scores.topk(min(8, keys.shape[0]), dim=-1)
        weight = torch.cat((scores, self.empty_score.expand(len(scores), 1)), dim=1).softmax(1)
        values = patterns[selected]
        reference = (weight[:, :-1, None].to(values.dtype) * values).sum(1)
        hidden = self.fuse(torch.cat((query, context, reference), dim=-1))
        residual = self.residual(hidden) * (1 - weight[:, -1, None]).to(hidden.dtype)
        return residual.float().tanh() * 2, self.future(hidden)

    def supervised_loss(self, logits, suffix, prompt_end, grid, memory):
        """Suffix supplies causal prefixes and separate supervision, never reference inputs."""
        state = PatternPrefix(self.tokens)
        positions, times, histories, columns, actions, answers = [], [], [], [], [], []
        for i, (last, label) in enumerate(zip(suffix, suffix[1:])):
            state.push(last)
            action = self.tokens.action(last)
            if label in action:
                positions.append(prompt_end + i)
                times.append(state.time)
                histories.append(state.features())
                columns.append(state.column)
                actions.append(action)
                answers.append(action.index(label))
        if not positions:
            return None
        # Build future labels separately from the full suffix.
        full = PatternPrefix(self.tokens)
        finished = []
        for token in suffix:
            if self.tokens.time <= token < self.tokens.time_end:
                next_time = (token - self.tokens.time) * 10
                if next_time != full.time and any(full.current):
                    finished.append((full.time, *full.current))
            full.push(token)
        if any(full.current):
            finished.append((full.time, *full.current))
        group_times = [group[0] for group in finished]
        future = [finished[j:j + 4] for j in (bisect_right(group_times, t) for t in times)]
        future_masks = [[list(group[1:]) for group in groups] + [[0, 0]] * (4 - len(groups))
                        for groups in future]
        device = logits.device
        tensor = lambda values: torch.tensor(values, device=device, dtype=torch.long)
        residual, predicted = self(grid, memory, tensor(times), tensor(histories), tensor(columns))
        losses = []
        for action, offset in ((self.tokens.columns, 0), (self.tokens.onsets, 4)):
            indices = [i for i, group in enumerate(actions) if group == action]
            if indices:
                candidates = tensor(action)
                base = logits[tensor([positions[i] for i in indices])[:, None], candidates].float()
                scores = base + residual[tensor(indices), offset:offset + len(action)]
                losses.append(F.cross_entropy(scores, tensor([answers[i] for i in indices]), reduction="sum"))
        mask = tensor([[i < len(groups) for i in range(4)] for groups in future]).bool()
        targets = pattern_features(tensor(future_masks)[..., 0] * 0, tensor(future_masks))[..., :8]
        auxiliary = F.binary_cross_entropy_with_logits(predicted.float().reshape(-1, 4, 8), targets, reduction="none")
        return sum(losses) / len(positions) + .25 * (auxiliary * mask[..., None]).sum() / (8 * mask.sum()).clamp_min(1)


def apply_head_pattern_distribution(base_scores, residual, candidate_ids):
    """Shift logits within the surviving candidate group while preserving its mass."""
    group = base_scores[..., candidate_ids].float()
    active = torch.isfinite(group).sum(-1, keepdim=True) >= 2
    safe = torch.where(active, group, 0.)
    changed = safe + residual
    changed = changed + safe.logsumexp(-1, keepdim=True) - changed.logsumexp(-1, keepdim=True)
    result = base_scores.clone()
    changed = torch.where(active & (residual != 0).any(-1, keepdim=True), changed, group)
    result[..., candidate_ids] = changed.to(result.dtype)
    return result


class HeadPatternProcessor:
    def __init__(self, reader, grid, memory, prompt_length):
        self.reader, self.grid, self.memory = reader, grid, memory
        self.state = PatternPrefix(reader.tokens)
        self.consumed = prompt_length
        self.projected = None

    def __call__(self, input_ids, scores):
        if input_ids.shape[0] != 1:
            raise ValueError("P5 head pattern generation requires one sampled sequence")
        suffix = input_ids[0, self.consumed:].tolist()
        self.consumed += len(suffix)
        for token in suffix:
            self.state.push(token)
        action = self.reader.tokens.action(suffix[-1]) if suffix else ()
        if not action or self.state.time < 0:
            return scores
        if self.projected is None:
            self.projected = self.reader.project_memory(self.memory)
        tensor = lambda values: torch.tensor(values, device=scores.device, dtype=torch.long)
        residual, _ = self.reader(
            self.grid, self.projected, tensor([self.state.time]),
            tensor([self.state.features()]), tensor([self.state.column]), projected=True,
        )
        offset = 0 if action == self.reader.tokens.columns else 4
        return apply_head_pattern_distribution(scores, residual[:, offset:offset + len(action)], list(action))

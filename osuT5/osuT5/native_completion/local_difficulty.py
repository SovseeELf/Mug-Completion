"""Predict eight time-ordered log Interlude scores from inference-visible inputs."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from .conditioning import DIM


class LocalDifficulty(nn.Module):
    slots = 8

    def __init__(self, hidden):
        super().__init__()
        self.audio = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, DIM))
        self.reference = nn.MultiheadAttention(DIM, 4, batch_first=True)
        self.predict = nn.Sequential(nn.LayerNorm(DIM), nn.Linear(DIM, 1), nn.Softplus())
        self.position = nn.Embedding(self.slots, DIM)
        self.encode_score = nn.Linear(1, DIM)

    def forward(self, audio, style, *, separate_scores=False):
        pooled = F.adaptive_avg_pool1d(audio.transpose(1, 2), self.slots).transpose(1, 2)
        query = self.audio(pooled)
        if style.shape[1]:
            query = query + self.reference(query, style, style, need_weights=False)[0]
        score = self.predict(query).squeeze(-1)
        tokens = self.position.weight[None] + self.encode_score(score.unsqueeze(-1))
        dual = self.rc_ln(query) if hasattr(self,"rc_ln") else None
        if dual is not None:
            tokens = tokens + self.encode_rc_ln(dual)
        if separate_scores:
            return tokens, score, dual
        return tokens, score if dual is None else dual


def enable_local_difficulty(model):
    model.p6_local_difficulty = LocalDifficulty(model.config.hidden_size).to(model.device, model.dtype)


def enable_dual_difficulty(model):
    head=model.p6_local_difficulty
    head.rc_ln=nn.Sequential(nn.LayerNorm(DIM),nn.Linear(DIM,2)).to(model.device,model.dtype)
    head.encode_rc_ln=nn.Linear(2,DIM,bias=False).to(model.device,model.dtype)
    nn.init.zeros_(head.encode_rc_ln.weight)


def local_loss(prediction, curve, origin, duration, bounds):
    # Bin labels are on the full song clock. Ignore padding and out-of-hole labels.
    loss = prediction.sum() * 0
    total = 0.
    start, end = bounds
    for i, predicted in enumerate(prediction[0]):
        left = max(start, origin + duration * i / prediction.shape[1])
        right = min(end, origin + duration * (i + 1) / prediction.shape[1])
        for b in range(max(0, math.floor(left / 2048)), min(len(curve), math.ceil(right / 2048))):
            if b * 2048 < start or (b + 1) * 2048 > end:
                continue
            weight = min(right, (b+1)*2048) - max(left, b*2048)
            if weight > 0:
                target = predicted.new_tensor(math.log1p(curve[b]), dtype=torch.float32)
                loss = loss + weight * F.smooth_l1_loss(predicted.float(), target)
                total += weight
    return loss / max(1., total)

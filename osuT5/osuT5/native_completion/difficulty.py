"""Relative edit control: source-only statistics and a log difficulty ratio."""
import math
import torch
from torch import nn

FEATURES=10


class DifficultyEditControl(nn.Module):
    def __init__(self,dim=192):
        super().__init__()
        self.input=nn.Linear(FEATURES+1,dim)
        self.output=nn.Linear(dim,dim)
        nn.init.zeros_(self.output.weight);nn.init.zeros_(self.output.bias)
    def forward(self,features,delta):
        if len(features)!=FEATURES or not all(math.isfinite(float(x)) for x in (*features,delta)):
            raise ValueError('Invalid difficulty edit condition')
        if abs(delta)>1:raise ValueError('Relative log difficulty change outside trained interface')
        x=self.input.weight.new_tensor([*features,delta])
        return self.output(torch.nn.functional.gelu(self.input(x)))[None,None]


def enable_difficulty_control(model):
    if getattr(model,'p6_revision',0)!=3 or hasattr(model,'p6_difficulty'):
        raise ValueError('Difficulty control requires a plain r3 component')
    model.p6_difficulty=DifficultyEditControl().to(model.device,model.dtype)
    model.p6_difficulty_revision=1


def condition_region(model,condition,controls,hole):
    if not controls:return condition
    if not hasattr(model,'p6_difficulty'):raise ValueError('Checkpoint has no difficulty edit module')
    matching=[c for c in controls if tuple(c['region'])==tuple(hole)]
    if len(matching)!=1:raise ValueError('Difficulty control must match exact edit region')
    c=matching[0]
    # Apply to the existing range token: zero initialization changes neither length nor attention normalization.
    bias=model.p6_difficulty(c['source_features'],c['delta'])
    condition.boundary=torch.cat((condition.boundary[:,:1]+bias,condition.boundary[:,1:]),dim=1)
    return condition

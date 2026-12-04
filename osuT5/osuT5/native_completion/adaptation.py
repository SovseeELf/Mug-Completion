"""Small decoder LoRA with original base parameter names and explicit merging."""
import torch
from torch import nn
from torch.nn import functional as F


class CompletionLoRALinear(nn.Linear):
    def __init__(self, source, rank=8, alpha=16):
        super().__init__(source.in_features, source.out_features, bias=source.bias is not None,
                         device="meta", dtype=source.weight.dtype)
        self.weight, self.bias = source.weight, source.bias
        self.scale = alpha / rank
        self.p6_lora_down = nn.Parameter(source.weight.new_empty(rank, source.in_features))
        self.p6_lora_up = nn.Parameter(source.weight.new_zeros(source.out_features, rank))
        nn.init.kaiming_uniform_(self.p6_lora_down, a=5**.5)

    def forward(self, inputs):
        return F.linear(inputs, self.weight, self.bias) + self.scale * F.linear(
            F.linear(inputs, self.p6_lora_down), self.p6_lora_up)


def enable_decoder_adaptation(model, config):
    if not config:
        return
    if config != dict(rank=8, alpha=16, layers=4):
        raise ValueError("Unsupported P6 decoder adaptation configuration")
    for block in model.get_decoder().layers[-4:]:
        for parent in (block, block.self_attn, block.cross_attn):
            for name, layer in list(parent.named_children()):
                if type(layer) is nn.Linear:
                    setattr(parent, name, CompletionLoRALinear(layer))


@torch.no_grad()
def merge_decoder_adaptation(model, multiplier=1.0):
    for parent in list(model.modules()):
        for name, layer in list(parent.named_children()):
            if isinstance(layer, CompletionLoRALinear):
                merged = nn.Linear(layer.in_features, layer.out_features, layer.bias is not None,
                                   device=layer.weight.device, dtype=layer.weight.dtype)
                merged.weight.copy_(layer.weight + (multiplier * layer.scale) * layer.p6_lora_up @ layer.p6_lora_down)
                if layer.bias is not None:
                    merged.bias.copy_(layer.bias)
                setattr(parent, name, merged.requires_grad_(False).eval())

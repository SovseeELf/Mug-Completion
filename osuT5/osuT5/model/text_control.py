"""Independent decoder text attention for the original-v32 experiment."""
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class TextControlConfig:
    text_size: int = 512
    dim: int = 192
    heads: int = 4
    layers: tuple = (3, 7, 11)
    max_tokens: int = 128

    def validate(self, layer_count):
        if (any(type(v) is not int or v <= 0 for v in (self.text_size,self.dim,self.heads,self.max_tokens))
                or self.dim % self.heads or self.dim > 768 or self.max_tokens > 512
                or not self.layers or len(set(self.layers)) != len(self.layers)
                or any(type(i) is not int or not 0 <= i < layer_count for i in self.layers)):
            raise ValueError('Invalid decoder text-control dimensions/layers')


class TextControlCache:
    """One generation request only; entirely separate from the audio KV cache."""
    def __init__(self):
        self.entries = {}
        self.validated = {}

    def clear(self):
        self.entries.clear()
        self.validated.clear()


class TextControlAttention(nn.Module):
    def __init__(self, hidden_size, config):
        super().__init__()
        self.config = config
        self.norm = nn.LayerNorm(hidden_size)
        self.query = nn.Linear(hidden_size,config.dim,bias=False)
        self.key = nn.Linear(config.text_size,config.dim,bias=False)
        self.value = nn.Linear(config.text_size,config.dim,bias=False)
        self.output = nn.Linear(config.dim,hidden_size,bias=False)
        self.gate = nn.Parameter(torch.zeros(()))

    def forward(self, hidden_states, text_states=None, text_mask=None, text_kv=None):
        if text_states is None:
            if text_mask is not None or text_kv is not None:
                raise ValueError('Text mask/cache requires text states')
            return hidden_states
        if (hidden_states.ndim != 3 or text_states.ndim != 3
                or text_states.shape[0] != hidden_states.shape[0]
                or text_states.shape[-1] != self.config.text_size
                or not 0 < text_states.shape[1] <= self.config.max_tokens
                or text_mask is None or text_mask.dtype != torch.bool
                or text_mask.shape != text_states.shape[:2]
                or text_mask.device != text_states.device or text_states.device != hidden_states.device):
            raise ValueError('Invalid decoder text memory/mask')
        if text_kv is not None and (not isinstance(text_kv,TextControlCache)
                                    or self.training or torch.is_grad_enabled()):
            raise ValueError('Text KV cache is only valid for no-grad evaluation')
        # During autoregressive decoding the same immutable memory is read at
        # every token. Scalar CUDA checks synchronize the host, so repeat them
        # only if a tensor (or this reader's gate) actually changed.
        versions = None
        if text_kv is not None:
            try:
                versions = (text_states._version, text_mask._version, self.gate._version)
            except RuntimeError:
                pass  # Inference tensors have no mutation counter.
        previous = text_kv.validated.get(id(self)) if versions is not None else None
        if (previous is not None and previous[0] is text_states and previous[1] is text_mask
                and previous[2] == versions):
            gate_off = previous[3]
        else:
            if not text_mask.any(dim=1).all() or not torch.isfinite(text_states).all():
                raise ValueError('Invalid decoder text memory/mask')
            gate_off = not torch.is_grad_enabled() and self.gate.detach().item() == 0
            if versions is not None:
                text_kv.validated[id(self)] = (text_states, text_mask, versions, gate_off)
        if gate_off:
            return hidden_states
        query = self.query(self.norm(hidden_states))
        identity = None
        if text_kv is not None:
            try:
                identity = (id(self),text_states.data_ptr(),text_states._version,
                            tuple(text_states.shape),tuple(text_states.stride()),text_states.dtype,
                            text_states.device,text_mask.data_ptr(),text_mask._version,query.dtype)
            except RuntimeError:
                # Inference tensors lack version counters. Recompute rather
                # than reuse K/V without detecting an in-place text mutation.
                identity = None
        cached = text_kv.entries.get(id(self)) if identity is not None else None
        if cached is not None and cached[0] == identity:
            key,value = cached[1:]
        else:
            memory = text_states.masked_fill(~text_mask[...,None],0)
            key,value = self.key(memory),self.value(memory)
            if identity is not None:
                text_kv.entries[id(self)] = (identity,key.detach(),value.detach())
        batch, length, _ = query.shape
        heads,width = self.config.heads,self.config.dim//self.config.heads
        q = query.view(batch,length,heads,width).transpose(1,2)
        k = key.view(batch,-1,heads,width).transpose(1,2)
        v = value.view(batch,-1,heads,width).transpose(1,2)
        read = F.scaled_dot_product_attention(q,k,v,attn_mask=text_mask[:,None,None,:],dropout_p=0.)
        read = read.transpose(1,2).reshape(batch,length,self.config.dim)
        return hidden_states+self.gate.tanh().to(hidden_states.dtype)*self.output(read).to(hidden_states.dtype)

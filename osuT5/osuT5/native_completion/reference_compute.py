"""Optional fixed-shape replay for P6's frozen audio encoder."""
from types import SimpleNamespace

import torch
from torch import nn

from ..inference.low_precision import LowPrecisionLinear
from ..inference.native_fp4 import kernel


class FrozenReferenceReplay(nn.Module):
    def __init__(self, encoder, samples):
        super().__init__()
        self.encoder = encoder
        self.samples = samples
        self.unit_batch = 4
        self.graph = None

    @property
    def base(self):
        return self.encoder.base

    @property
    def spectrogram(self):
        return self.encoder.spectrogram

    def forward(self, frames, *, return_dict):
        if (not return_dict or frames.shape != (self.unit_batch,self.samples) or
                not torch.is_autocast_enabled("cuda") or torch.get_autocast_dtype("cuda") != torch.bfloat16):
            return self.encoder(frames, return_dict=return_dict)
        if torch.is_grad_enabled() or self.base.training or frames.requires_grad:
            raise RuntimeError("Reference replay requires frozen no-grad evaluation")
        if self.graph is None:
            self.frames = frames.clone()
            stream = torch.cuda.Stream(device=frames.device)
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(2):
                    self.encoder(self.frames, return_dict=True)
            torch.cuda.current_stream().wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                self.states = self.encoder(self.frames, return_dict=True).last_hidden_state
            self.graph = graph
        self.frames.copy_(frames)
        self.graph.replay()
        # Style supervision retains earlier units for backward.
        return SimpleNamespace(last_hidden_state=self.states.clone())


def pack_fp4_encoder(model, encoder):
    if any(p.requires_grad for p in encoder.parameters()) or encoder.base.training:
        raise ValueError("Cannot pack a trainable audio encoder")
    if model.device.type != "cuda" or torch.cuda.get_device_capability(model.device) != (12,0) or kernel() is None:
        raise RuntimeError("P6 混合 FP4 需要 SM120 GPU 和已编译的 nvfp4/build.cmd 算子")
    for block in encoder.base.layers:
        for parent in (block,block.self_attn):
            for name,layer in list(parent.named_children()):
                if type(layer) is nn.Linear:
                    setattr(parent,name,LowPrecisionLinear(layer,"fp4").eval())


def enable_rollout_rotary_reuse(model):
    """Group identical fixed RoPE frequencies after loading the frozen native model."""
    decoder = model.get_decoder()
    decoder._p6_shared_rotary = False
    groups = []
    for layer in decoder.layers:
        attention = layer.self_attn
        rope = attention.rotary_emb
        if getattr(rope, "rope_type", None) != "default" or attention.config._attn_implementation != "sdpa":
            return False
        for i, other in enumerate(groups):
            if rope.attention_scaling == other.attention_scaling and torch.equal(rope.inv_freq, other.inv_freq):
                break
        else:
            i = len(groups)
            groups.append(rope)
        attention._p6_rotary_group = i
    decoder._p6_shared_rotary = len(groups) < len(decoder.layers)
    return decoder._p6_shared_rotary


def reference_encoder(model, data, mode):
    encoder = model.get_encoder(include_style=False)
    if not mode:
        return encoder
    if mode == "fp4_graph":
        pack_fp4_encoder(model,encoder)
    elif mode != "bf16_graph":
        raise ValueError(f"Unknown reference compute mode {mode}")
    return FrozenReferenceReplay(encoder,model.p6_references.encoder.config.unit_frames*data.hop_length)

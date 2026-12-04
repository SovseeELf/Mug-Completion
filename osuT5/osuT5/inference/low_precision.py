"""Native FP8 and FP4 GEMMs for Mapperatorinator's main linear layers."""

import torch
from torch import nn
from torch.nn import functional as F


def _align(size, multiple):
    return (size + multiple - 1) // multiple * multiple


def _fp8(matrix):
    scale = (matrix.float().abs().amax() / 448.).clamp_min(1e-12)
    return (matrix.float() / scale).clamp(-448., 448.).to(torch.float8_e4m3fn), scale, None


def _fp4(matrix, thresholds):
    rows, width = matrix.shape
    blocks = matrix.float().reshape(rows, width // 16, 16)
    scales = blocks.abs().amax(dim=-1) / 6.
    global_scale = (scales.amax() / 448.).clamp_min(1e-12)
    scales = (scales / global_scale).clamp(2.**-9, 448.).to(torch.float8_e4m3fn)
    magnitudes = blocks.abs() / (scales.float() * global_scale).unsqueeze(-1)
    codes = torch.bucketize(magnitudes, thresholds).to(torch.uint8)
    codes = (codes | ((blocks < 0).to(torch.uint8) << 3)).reshape(rows, width)
    packed = (codes[:, ::2] | (codes[:, 1::2] << 4)).view(torch.float4_e2m1fn_x2)
    # cuBLAS 1x16 scale tiles interleave four groups of 32 rows.
    scales = F.pad(scales.view(torch.uint8), (0, 0, 0, _align(rows, 128) - rows))
    scales = scales.reshape(-1, 4, 32, width // 64, 4).permute(0, 3, 2, 1, 4)
    return packed, scales.contiguous().view(torch.float8_e4m3fn).flatten(), global_scale


class LowPrecisionLinear(nn.Module):
    def __init__(self, source, precision):
        super().__init__()
        self.precision = precision
        self.in_features, self.out_features = source.in_features, source.out_features
        self.input_width = _align(self.in_features, 64 if precision == "fp4" else 16)
        self.output_width = _align(self.out_features, 32 if precision == "fp4" else 16)
        self.register_buffer("thresholds", torch.tensor(
            [.25, .75, 1.25, 1.75, 2.5, 3.5, 5.], device=source.weight.device,
        ) if precision == "fp4" else None)
        weight = F.pad(source.weight.detach(), (0, self.input_width - self.in_features,
                                                0, self.output_width - self.out_features))
        data, scale, global_scale = self.pack(weight)
        self.register_buffer("packed_weight", data.t())
        self.register_buffer("weight_scale", scale)
        self.register_buffer("weight_global_scale", global_scale)
        self.register_buffer("bias", source.bias.detach() if source.bias is not None else None)
        self.native_fp4 = False
        if precision == "fp4" and source.weight.is_cuda and self.input_width == self.in_features:
            from .native_fp4 import kernel
            self.native_fp4 = torch.cuda.get_device_capability(source.weight.device) == (12,0) and kernel() is not None
        if self.native_fp4:
            self.fp4_alpha = float(global_scale)
            self.register_buffer("bf16_bias", self.bias.bfloat16() if self.bias is not None else None, persistent=False)

    def pack(self, matrix):
        return _fp4(matrix, self.thresholds) if self.precision == "fp4" else _fp8(matrix)

    def forward(self, inputs):
        if self.precision == "fp4" and torch.is_grad_enabled() and inputs.requires_grad:
            raise RuntimeError("FP4 forward is for a frozen encoder or inference; input gradients require a backward kernel")
        matrix = inputs.reshape(-1, self.in_features)
        if not matrix.shape[0]:
            return inputs.new_empty((*inputs.shape[:-1], self.out_features))
        if self.native_fp4 and matrix.dtype in (torch.float32,torch.bfloat16) and self.output_width == self.out_features:
            from .native_fp4 import matmul
            y = matmul(matrix,self.packed_weight,self.weight_scale,self.bf16_bias,self.fp4_alpha,self.out_features)
            if y is not None:
                dtype = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled("cuda") else inputs.dtype
                return y.to(dtype).reshape(*inputs.shape[:-1], self.out_features)
        data, scale, global_scale = self.pack(F.pad(matrix, (0, self.input_width - self.in_features)))
        result = torch._scaled_mm(data, self.packed_weight, scale, self.weight_scale, out_dtype=torch.bfloat16)
        result = result[:, :self.out_features]
        if global_scale is not None:
            result = result.float() * (global_scale * self.weight_global_scale)
        dtype = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled("cuda") else inputs.dtype
        result = result.to(dtype)
        if self.bias is not None:
            result = result + self.bias.to(dtype)
        return result.reshape(*inputs.shape[:-1], self.out_features)


@torch.no_grad()
def enable_low_precision(model, precision):
    if model.device.type != "cuda":
        raise ValueError(f"{precision.upper()} 计算需要 NVIDIA CUDA。")
    capability = torch.cuda.get_device_capability(model.device)
    if capability < ((10, 0) if precision == "fp4" else (8, 9)):
        raise ValueError(f"当前 GPU 不支持 {precision.upper()} 矩阵乘法。")
    try:
        probe = LowPrecisionLinear(nn.Linear(64, 32, device=model.device), precision)
        probe(torch.ones(1, 64, device=model.device))
    except (AttributeError, RuntimeError) as exc:
        raise RuntimeError(f"当前 PyTorch/CUDA 无法运行原生 {precision.upper()} 矩阵乘法：{exc}") from exc
    count = 0
    for stack in (model.transformer.get_encoder(), model.transformer.get_decoder()):
        for block in stack.layers:
            # Keep the output head, embeddings, and conditioning adapters in their loaded dtype.
            for parent in (block, block.self_attn, getattr(block, "cross_attn", None),
                           getattr(block, "encoder_attn", None)):
                if parent is None:
                    continue
                for name, linear in list(parent.named_children()):
                    if type(linear) is nn.Linear:
                        setattr(parent, name, LowPrecisionLinear(linear, precision).eval())
                        count += 1
    if not count:
        raise ValueError("此检查点没有可切换精度的 Mapperatorinator 线性层。")
    model.inference_compute_precision = precision
    print(f"[inference] {precision.upper()} native matmul: {count} linear layers", flush=True)

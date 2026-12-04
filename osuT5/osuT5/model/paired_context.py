"""Trainable, independently gated paired-reference channel; frozen P10 trunk."""

from collections import OrderedDict
from dataclasses import dataclass
import hashlib
import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .generation_conditions import ConditionMemory


@dataclass(frozen=True)
class PairedContextConfig:
    revision: int = 1
    dim: int = 256
    heads: int = 4
    layers: int = 2
    stride_ms: float = 32.0
    max_memory_tokens: int = 65536
    max_unit_ms: float = 4000.0
    max_chart_tokens: int = 1024
    cpu_cache_bytes: int = 512 * 2**20
    reader_max_relative_update: float = 0.01

    def validate(self):
        if (
            self.revision not in (1, 2, 3)
            or min(self.dim, self.heads, self.layers) <= 0
            or self.dim % self.heads
            or (self.revision >= 2 and self.dim % 2)
            or not 0 < self.stride_ms <= 125
            or self.max_memory_tokens <= 0
            or not 0 < self.max_unit_ms <= 16000
            or self.max_chart_tokens < 16
            or self.cpu_cache_bytes < 0
            or not math.isfinite(self.reader_max_relative_update)
            or not 0 < self.reader_max_relative_update <= 0.05
        ):
            raise ValueError("Unsupported paired reference architecture/capacity")


def time_features(times_ms, dim, *, dtype=torch.float32):
    positions = times_ms.float() / 1000.0
    frequencies = torch.exp(
        torch.arange(0, dim, 2, device=times_ms.device, dtype=torch.float32)
        * (-math.log(10000.0) / dim)
    )
    phase = positions.unsqueeze(-1) * frequencies
    return (
        torch.stack((phase.sin(), phase.cos()), dim=-1).flatten(-2)[..., :dim].to(dtype)
    )


class FrozenAudioLRU:
    def __init__(self, limit):
        self.limit, self.size, self.entries = limit, 0, OrderedDict()
        self.hits = self.misses = 0

    def get(self, key):
        if key not in self.entries:
            self.misses += 1
            return None
        self.hits += 1
        self.entries.move_to_end(key)
        return self.entries[key]

    def put(self, key, value):
        value = value.detach().cpu().contiguous()
        size = value.numel() * value.element_size()
        if size > self.limit:
            return
        if key in self.entries:
            old = self.entries.pop(key)
            self.size -= old.numel() * old.element_size()
        while self.entries and self.size + size > self.limit:
            _, old = self.entries.popitem(last=False)
            self.size -= old.numel() * old.element_size()
        self.entries[key], self.size = value, self.size + size


def unpack_paired(packed):
    dimensions = {"paired_bounds_ms": 2, "paired_hold_in": 2, "paired_hold_out": 2}
    result = {}
    for k, v in packed.items():
        expected = dimensions.get(k, 1)
        if v.ndim == expected + 1 and v.shape[0] == 1:
            v = v[0]
        if v.ndim != expected:
            raise ValueError(f"Paired input {k} has invalid batch/shape")
        result[k] = v
    return result


def counterfactual_paired_audio(packed):
    """Derange full equal-length clips within each source; preserve all metadata.

    Unique-length units remain unchanged. In particular a single HISTORY unit
    cannot silently borrow an OBSERVED clip, change duration, or drop coverage.
    This deterministic rule is shared by training and deployment.
    """
    p = unpack_paired(packed)
    offsets = p["paired_sample_offsets"].cpu().tolist()
    sources = p["paired_source_ids"].cpu().tolist()
    if (
        len(offsets) != len(sources) + 1
        or offsets[0] != 0
        or offsets[-1] != p["paired_audio"].numel()
    ):
        raise ValueError("Invalid counterfactual audio offsets")
    groups = {}
    for i, source in enumerate(sources):
        length = offsets[i + 1] - offsets[i]
        if length <= 0 or source not in (0, 1):
            raise ValueError("Invalid counterfactual audio source/length")
        groups.setdefault((source, length), []).append(i)
    audio = p["paired_audio"].clone()
    swapped = 0
    swapped_samples = 0
    for (_, length), indices in groups.items():
        if len(indices) < 2:
            continue
        shift = max(1, len(indices) // 2)
        for j, destination in enumerate(indices):
            source = indices[(j + shift) % len(indices)]
            audio[offsets[destination] : offsets[destination + 1]] = p["paired_audio"][
                offsets[source] : offsets[source + 1]
            ]
            swapped += 1
            swapped_samples += length
    return dict(p, paired_audio=audio), dict(
        total_units=len(sources),
        swapped_units=swapped,
        swapped_audio_fraction=swapped_samples / max(1, audio.numel()),
        role_preserving=True,
    )


class ContentFusionLayer(nn.Module):
    """PreNorm with bounded, centered updates: no growing shared residual."""

    def __init__(self, dim, heads):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, dropout=0.0, batch_first=True)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 4), nn.GELU(), nn.Linear(dim * 4, dim)
        )

    @staticmethod
    def update(x):
        x = x - x.mean(dim=1, keepdim=True)
        return 0.1 * x.tanh()

    def forward(self, x):
        normed = self.norm1(x)
        x = x + self.update(self.attn(normed, normed, normed, need_weights=False)[0])
        return x + self.update(self.ffn(self.norm2(x)))


class PairedContextEncoder(nn.Module):
    def __init__(self, hidden_size, config=PairedContextConfig(), hop_length=128):
        super().__init__()
        config.validate()
        self.config, self.hop_length = config, hop_length
        d = config.dim
        self.audio_proj, self.chart_proj = (
            nn.Linear(hidden_size, d),
            nn.Linear(hidden_size, d),
        )
        self.modality = nn.Embedding(3, d)
        self.source = nn.Embedding(2, d)
        self.holds = nn.Linear(8, d)
        self.fusion = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d, config.heads, d * 4, dropout=0.0, batch_first=True, activation="gelu"
            ),
            config.layers,
            enable_nested_tensor=False,
        )
        if config.revision >= 2:
            if d % 2:
                raise ValueError("Content-preserving references require an even dim")
            self.fusion = nn.Sequential(
                *(ContentFusionLayer(d, config.heads) for _ in range(config.layers))
            )
            generator = torch.Generator().manual_seed(20261017)
            for name in ("fixed_audio", "fixed_chart"):
                self.register_buffer(
                    name,
                    torch.randn(hidden_size, d // 2, generator=generator)
                    / math.sqrt(hidden_size),
                )
            self.reconstruct = nn.Linear(d, d, bias=False)
            nn.init.normal_(self.modality.weight, std=0.02)
            nn.init.normal_(self.source.weight, std=0.02)
        self.auxiliary = None
        self.audio_cache = FrozenAudioLRU(config.cpu_cache_bytes)

    def _audio(self, wave, encoder):
        if encoder.base.training or any(
            p.requires_grad for p in encoder.base.parameters()
        ):
            raise ValueError("Paired reference audio encoder must be frozen/eval")
        device = next(encoder.base.parameters()).device
        enabled = torch.is_autocast_enabled(device.type)
        precision = torch.get_autocast_dtype(device.type) if enabled else None
        key = (
            id(encoder.base),
            id(encoder.spectrogram),
            str(device),
            str(encoder.base.dtype),
            str(precision),
            self.hop_length,
            hashlib.sha256(wave.detach().float().cpu().numpy().tobytes()).digest(),
        )
        value = self.audio_cache.get(key)
        if value is None:
            with torch.no_grad():
                valid_frames = max(1, math.ceil(len(wave) / (2 * self.hop_length)))
                padded = F.pad(wave.to(device), (0, max(0, 1024 - len(wave))))
                value = encoder(padded[None], return_dict=True).last_hidden_state[
                    0, :valid_frames
                ]
            self.audio_cache.put(key, value)
        return value.to(device)

    def forward(
        self, packed_inputs, *, audio_encoder, chart_embedder, cancellation_event=None
    ):
        p = unpack_paired(packed_inputs)
        device = self.audio_proj.weight.device
        bounds = p["paired_bounds_ms"].cpu().tolist()
        sample_offsets, token_offsets = (
            p["paired_sample_offsets"].cpu().tolist(),
            p["paired_token_offsets"].cpu().tolist(),
        )
        n = len(bounds)
        if len(sample_offsets) != n + 1 or len(token_offsets) != n + 1:
            raise ValueError("Paired offsets do not match reference units")
        if (
            sample_offsets[0] != 0
            or token_offsets[0] != 0
            or sample_offsets[-1] != p["paired_audio"].numel()
            or token_offsets[-1] != p["paired_chart_ids"].numel()
            or p["paired_chart_local_ms"].numel() != p["paired_chart_ids"].numel()
            or p["paired_source_ids"].numel() != n
            or p["paired_pair_ids"].numel() != n
            or p["paired_hold_in"].shape != (n, 4)
            or p["paired_hold_out"].shape != (n, 4)
        ):
            raise ValueError(
                "Paired metadata does not cover its packed audio/chart tensors"
            )
        counts = [max(1, math.ceil((b - a) / self.config.stride_ms)) for a, b in bounds]
        if sum(counts) > self.config.max_memory_tokens:
            raise ValueError(
                f"Complete reference requires {sum(counts)} states, capacity={self.config.max_memory_tokens}; no references were dropped"
            )
        states, times, pairs, sources = [], [], [], []
        self.auxiliary = None
        auxiliary_predictions, auxiliary_targets = [], []
        selected_units = set(
            torch.linspace(0, max(n - 1, 0), min(n, 8)).long().tolist()
        )
        for i, ((start, end), count) in enumerate(zip(bounds, counts)):
            if cancellation_event is not None and cancellation_event.is_set():
                from ..inference.fim_generate import FIMGenerationCancelled

                raise FIMGenerationCancelled("Reference preparation cancelled")
            if not math.isfinite(start + end) or not 0 <= start < end:
                raise ValueError("Invalid paired audio bounds")
            a, b = sample_offsets[i : i + 2]
            c, e = token_offsets[i : i + 2]
            if (
                not 0 <= a < b <= p["paired_audio"].numel()
                or not 0 <= c <= e <= p["paired_chart_ids"].numel()
            ):
                raise ValueError("Invalid paired reference offsets")
            audio = self._audio(p["paired_audio"][a:b], audio_encoder)
            duration = end - start
            audio_times = (
                torch.arange(len(audio), device=device) * duration / max(len(audio), 1)
            )
            source = self.source(p["paired_source_ids"][i].to(device))
            absolute = time_features(
                torch.tensor(start, device=device), self.config.dim
            )
            with torch.no_grad():
                chart = chart_embedder(p["paired_chart_ids"][c:e].to(device))
            chart_times = p["paired_chart_local_ms"][c:e].to(device)
            hold = torch.cat((p["paired_hold_in"][i], p["paired_hold_out"][i])).to(
                device=device, dtype=self.holds.weight.dtype
            )
            if self.config.revision >= 2:
                # Fixed content anchors cannot be erased by training the new fusion.
                audio_raw = F.layer_norm(audio.float(), (audio.shape[-1],))
                chart_raw = F.layer_norm(chart.float(), (chart.shape[-1],))
                audio_states = F.layer_norm(
                    self.audio_proj(audio.to(self.audio_proj.weight.dtype)),
                    (self.config.dim,),
                )
                chart_states = F.layer_norm(
                    self.chart_proj(chart.to(self.chart_proj.weight.dtype)),
                    (self.config.dim,),
                )
                audio_states = (
                    audio_states
                    + self.modality.weight[0]
                    + source
                    + 0.05 * absolute
                    + 0.05 * time_features(audio_times, self.config.dim)
                )
                chart_states = (
                    chart_states
                    + self.modality.weight[1]
                    + source
                    + 0.05 * absolute
                    + 0.05 * time_features(chart_times, self.config.dim)
                )
                marker = (
                    0.05 * self.holds(hold)
                    + self.modality.weight[2]
                    + source
                    + 0.05 * absolute
                )
            else:
                audio_states = (
                    self.audio_proj(audio.to(self.audio_proj.weight.dtype))
                    + self.modality.weight[0]
                )
                audio_states = (
                    audio_states
                    + time_features(audio_times, self.config.dim)
                    + source
                    + absolute
                )
                chart_states = (
                    self.chart_proj(chart.to(self.chart_proj.weight.dtype))
                    + self.modality.weight[1]
                )
                chart_states = (
                    chart_states
                    + time_features(chart_times, self.config.dim)
                    + source
                    + absolute
                )
                marker = self.holds(hold) + self.modality.weight[2] + source + absolute
            x = torch.cat((marker[None], audio_states, chart_states))[None]
            if self.training and torch.is_grad_enabled():
                fused = checkpoint(self.fusion, x, use_reentrant=False)[0]
            else:
                fused = self.fusion(x)[0]
            # Pool the jointly encoded audio+chart features by musical time.
            local = torch.cat((torch.zeros(1, device=device), audio_times, chart_times))
            bins = (local / duration * count).long().clamp(0, count - 1)
            pooled = fused.new_zeros((count, self.config.dim)).index_add(0, bins, fused)
            weights = (
                torch.bincount(bins, minlength=count).clamp_min(1).to(pooled.dtype)
            )
            pooled = pooled / weights[:, None]
            grid = (torch.arange(count, device=device) + 0.5) * duration / count + start
            if self.config.revision >= 2:
                anchor_parts = []
                for raw, projection, local_times in (
                    (audio_raw, self.fixed_audio, audio_times),
                    (chart_raw, self.fixed_chart, chart_times),
                ):
                    positions = (
                        (local_times / duration * count).long().clamp(0, count - 1)
                    )
                    features = raw.to(projection.dtype) @ projection
                    part = features.new_zeros((count, self.config.dim // 2)).index_add(
                        0, positions, features
                    )
                    part = (
                        part
                        / torch.bincount(positions, minlength=count)
                        .clamp_min(1)
                        .to(part.dtype)[:, None]
                    )
                    anchor_parts.append(part)
                anchor = torch.cat(anchor_parts, dim=-1).detach()
                if self.training and i in selected_units:
                    selected = torch.linspace(
                        0, count - 1, min(count, 16), device=device
                    ).long()
                    auxiliary_predictions.append(
                        self.reconstruct(pooled[selected]).float()
                    )
                    auxiliary_targets.append(anchor[selected].float())
                # Time is metadata; it must not become a learned constant value shortcut.
                pooled = anchor + 0.1 * pooled.tanh() + 0.02 * source
            else:
                pooled = pooled + time_features(
                    grid, self.config.dim, dtype=pooled.dtype
                )
            states.append(pooled)
            times.append(grid)
            pairs.append(p["paired_pair_ids"][i].to(device).expand(count))
            sources.append(p["paired_source_ids"][i].to(device).expand(count))
        if auxiliary_predictions:
            pred, target = (
                torch.cat(auxiliary_predictions),
                torch.cat(auxiliary_targets),
            )
            centered_error = (
                ((pred - pred.mean(0)) - (target - target.mean(0))).square().mean()
            )
            target_variance = (target - target.mean(0)).square().mean().clamp_min(0.01)
            self.auxiliary = (
                (pred - target).square().mean() + centered_error / target_variance,
                dict(
                    content_reconstruction_mse=(pred - target).square().mean().detach(),
                    content_variation_explained=(
                        1 - centered_error / target_variance
                    ).detach(),
                ),
            )
        all_states = (
            torch.cat(states)
            if states
            else self.audio_proj.weight.new_empty((0, self.config.dim))
        )
        return ConditionMemory(
            "PAIRED_HISTORY"
            if n and bool((p["paired_source_ids"] == 1).all())
            else "PAIRED_OBSERVED",
            all_states[None],
            torch.ones((1, len(all_states)), dtype=torch.bool, device=device),
            times_ms=torch.cat(times) if times else torch.empty(0, device=device),
            pair_ids=torch.cat(pairs)
            if pairs
            else torch.empty(0, dtype=torch.long, device=device),
            source_ids=torch.cat(sources)
            if sources
            else torch.empty(0, dtype=torch.long, device=device),
        )


class GatedConditionReader(nn.Module):
    def __init__(self, hidden_size, config=PairedContextConfig()):
        super().__init__()
        self.config = config
        self.norm = nn.LayerNorm(hidden_size)
        self.q = nn.Linear(hidden_size, config.dim)
        self.k, self.v = (
            nn.Linear(config.dim, config.dim),
            nn.Linear(config.dim, config.dim),
        )
        self.out = nn.Linear(config.dim, hidden_size)
        if config.revision >= 2:
            self.k = nn.Linear(config.dim, config.dim, bias=False)
            self.v = nn.Linear(config.dim, config.dim, bias=False)
            self.out = nn.Linear(config.dim, hidden_size, bias=False)
        self.gate = nn.Parameter(torch.zeros(()))
        self.training_context = None

    def project_memory(self, states):
        b, n, _ = states.shape
        h, d = self.config.heads, self.config.dim // self.config.heads
        if self.config.revision >= 2:
            states = F.layer_norm(states, (self.config.dim,))
        return tuple(
            layer(states).view(b, n, h, d).transpose(1, 2) for layer in (self.k, self.v)
        )

    def forward(
        self, hidden_states, memory, *, origin_ms, memory_kv=None, counter_kv=None
    ):
        self.training_context = None
        if memory is None or memory.states.shape[1] == 0:
            return hidden_states
        mask = memory.attention_mask
        if mask.shape != memory.states.shape[:2] or not mask.any(dim=-1).all():
            raise ValueError("Invalid paired condition attention mask")
        b, t, _ = hidden_states.shape
        h, d = self.config.heads, self.config.dim // self.config.heads
        query = self.q(self.norm(hidden_states))
        origin = torch.as_tensor(origin_ms, device=query.device).reshape(b, 1)
        query = query + time_features(origin, self.config.dim, dtype=query.dtype)
        query = query.view(b, t, h, d).transpose(1, 2)
        key, value = (
            memory_kv if memory_kv is not None else self.project_memory(memory.states)
        )
        read = self._read(query, key, value, mask)
        if self.config.revision == 3:
            if (
                memory.counter_states is None
                or memory.counter_states.shape != memory.states.shape
            ):
                raise ValueError(
                    "Revision 3 requires an equal-shaped counterfactual reference bank"
                )
            counter_key, counter_value = (
                counter_kv
                if counter_kv is not None
                else self.project_memory(memory.counter_states)
            )
            read = read - self._read(query, counter_key, counter_value, mask)
        delta = self.out(read.transpose(1, 2).reshape(b, t, self.config.dim))
        delta = torch.tanh(self.gate) * delta.to(hidden_states.dtype)
        if self.config.revision == 3:
            # Smooth RMS bound, with finite zero-gate gradients in FP32/AMP.
            budget = (
                self.config.reader_max_relative_update
                * hidden_states.detach()
                .float()
                .square()
                .mean(-1, keepdim=True)
                .sqrt()
                .clamp_min(1e-6)
            )
            magnitude = (delta.float().square().mean(-1, keepdim=True) + 1e-12).sqrt()
            delta = (delta.float() * budget / (budget + magnitude)).to(
                hidden_states.dtype
            )
        output = (
            hidden_states.float() + delta.float()
            if self.config.revision == 3
            else hidden_states + delta
        )
        if self.config.revision == 3 and self.training and torch.is_grad_enabled():
            self.training_context = (hidden_states.detach(), output)
        return output

    def _read(self, query, key, value, mask):
        if self.config.revision >= 2:
            # An identical bank / uniform average cannot act as a global logit bias.
            # Accumulate the true count in FP32, then center BEFORE attention:
            # BF16 sum/count or subtracting rounded reads leaves a false bias.
            valid = mask[:, None, :, None].float()
            mean = (value.float() * valid).sum(-2, keepdim=True) / valid.sum(
                -2, keepdim=True
            )
            value = value - mean.to(value.dtype)
        return F.scaled_dot_product_attention(
            query, key, value, attn_mask=mask[:, None, None, :], dropout_p=0.0
        )


class PairedRequestContext:
    """Immutable original references plus changing, separately sourced HISTORY."""

    def __init__(self, model, observed, coverage, config):
        self.model, self.observed, self.coverage, self.config = (
            model,
            observed,
            coverage,
            config,
        )
        self.observed_kv = None
        self.observed_counter_kv = None
        self.kv_key = None

    def validate_reader(self):
        if not hasattr(self.model, "paired_context_encoder"):
            raise ValueError("Paired request has no supported reader")

    def kwargs(self, history, origin_ms):
        reader = self.model.transformer.paired_context_reader
        memories = [
            m for m in (self.observed, history) if m is not None and m.states.shape[1]
        ]
        if not memories:
            return {}
        if sum(m.states.shape[1] for m in memories) > self.config.max_memory_tokens:
            raise ValueError(
                "Complete OBSERVED + HISTORY memory exceeds capacity; no reference may be dropped"
            )
        enabled = torch.is_autocast_enabled(self.observed.states.device.type)
        key = (
            tuple(p._version for p in reader.parameters()),
            enabled,
            torch.get_autocast_dtype(self.observed.states.device.type)
            if enabled
            else None,
        )
        if key != self.kv_key:
            self.observed_kv = (
                reader.project_memory(self.observed.states)
                if self.observed.states.shape[1]
                else None
            )
            if self.config.revision == 3:
                if self.observed.counter_states is None:
                    raise ValueError(
                        "Revision 3 request requires counterfactual observed states"
                    )
                self.observed_counter_kv = (
                    reader.project_memory(self.observed.counter_states)
                    if self.observed.states.shape[1]
                    else None
                )
            self.kv_key = key
        kv = []
        for memory in memories:
            kv.append(
                self.observed_kv
                if memory is self.observed
                else reader.project_memory(memory.states)
            )
        result = dict(
            decoder_condition_states=torch.cat([m.states for m in memories], dim=1),
            decoder_condition_mask=torch.cat(
                [m.attention_mask for m in memories], dim=1
            ),
            decoder_condition_origin=torch.tensor(
                [origin_ms], device=memories[0].states.device
            ),
            decoder_condition_key=torch.cat([x[0] for x in kv], dim=2),
            decoder_condition_value=torch.cat([x[1] for x in kv], dim=2),
        )
        if self.config.revision == 3:
            if any(
                m.counter_states is None or m.counter_states.shape != m.states.shape
                for m in memories
            ):
                raise ValueError(
                    "Revision 3 request requires matching counterfactual memory"
                )
            counter = [
                self.observed_counter_kv
                if m is self.observed
                else reader.project_memory(m.counter_states)
                for m in memories
            ]
            result.update(
                decoder_condition_counter_states=torch.cat(
                    [m.counter_states for m in memories], dim=1
                ),
                decoder_condition_counter_key=torch.cat([x[0] for x in counter], dim=2),
                decoder_condition_counter_value=torch.cat(
                    [x[1] for x in counter], dim=2
                ),
            )
        return result

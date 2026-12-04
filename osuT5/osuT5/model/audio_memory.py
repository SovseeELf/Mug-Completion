"""Build a fixed, time-addressable encoder bank for one complete FIM hole."""
from dataclasses import dataclass
from contextlib import nullcontext
import math

import numpy as np
import torch
from transformers.modeling_outputs import BaseModelOutput

from ..model.modeling_mapperatorinator import FIM_REFERENCE_AUDIO_TOKENS


@dataclass(frozen=True)
class AudioSegment:
    start_frame: int
    valid_frames: int
    valid_output_frames: int
    keep_start: int
    keep_end: int


@dataclass(frozen=True)
class AudioMemory:
    encoder_outputs: BaseModelOutput
    times_ms: torch.Tensor
    main_state_count: int
    reference_state_count: int


def plan_audio_segments(start_frame: int, end_frame: int, *, window_frames: int,
                        overlap_frames: int) -> list[AudioSegment]:
    """Return overlapping encoder windows with nonoverlapping retained centers."""
    if start_frame < 0 or end_frame <= start_frame:
        raise ValueError("audio memory frame bounds must be positive and ordered")
    if window_frames <= 0 or window_frames % 2:
        raise ValueError("audio encoder window must be positive and even")
    if (overlap_frames < 0 or overlap_frames % 2
            or overlap_frames * 2 >= window_frames):
        raise ValueError("audio segment overlap must be even and less than half the window")

    stride = window_frames - 2 * overlap_frames
    trim_states = overlap_frames // 2
    segments = []
    current = start_frame
    while current < end_frame:
        valid_frames = min(window_frames, end_frame - current)
        valid_output_frames = (valid_frames + 1) // 2
        first = current == start_frame
        last = current + valid_frames >= end_frame
        keep_start = 0 if first else trim_states
        keep_end = valid_output_frames if last else valid_output_frames - trim_states
        if keep_end <= keep_start:
            raise ValueError("audio overlap removed an entire segment center")
        segments.append(AudioSegment(current, valid_frames, valid_output_frames,
                                     keep_start, keep_end))
        if last:
            break
        current += stride
    return segments


def sinusoidal_time_embedding(times_ms: torch.Tensor, hidden_size: int,
                              *, dtype: torch.dtype) -> torch.Tensor:
    """Encode absolute song time without resetting at an encoder-window edge."""
    if times_ms.ndim != 1 or hidden_size < 2:
        raise ValueError("times_ms must be one-dimensional and hidden_size at least 2")
    half = (hidden_size + 1) // 2
    scale = torch.arange(half, device=times_ms.device, dtype=torch.float32) / max(half - 1, 1)
    frequencies = torch.exp(-math.log(10000.0) * scale)
    phase = (times_ms.float() / 1000.0).unsqueeze(1) * frequencies.unsqueeze(0)
    result = torch.empty((len(times_ms), hidden_size), device=times_ms.device, dtype=torch.float32)
    result[:, 0::2] = torch.sin(phase[:, :result[:, 0::2].shape[1]])
    result[:, 1::2] = torch.cos(phase[:, :result[:, 1::2].shape[1]])
    return result.to(dtype=dtype)


def _wave_window(audio: np.ndarray, start_frame: int, window_frames: int,
                 hop_length: int) -> np.ndarray:
    start = start_frame * hop_length
    length = window_frames * hop_length
    wave = np.asarray(audio[start:start + length], dtype=np.float32)
    if len(wave) < length:
        wave = np.pad(wave, (0, length - len(wave)))
    return wave


def _encode_window(encoder, frames, kwargs, checkpoint_encoder):
    if (checkpoint_encoder and torch.is_grad_enabled()
            and any(parameter.requires_grad for parameter in encoder.parameters())):
        from torch.utils.checkpoint import checkpoint

        def encode(inputs):
            return encoder(inputs, **kwargs).last_hidden_state

        return checkpoint(encode, frames, use_reentrant=False)
    return encoder(frames, **kwargs).last_hidden_state


def build_hole_audio_memory(encoder, audio, *, hole_ms, song_end_ms: float,
                            sample_rate: int, hop_length: int, window_frames: int,
                            overlap_frames: int, reference_inputs: dict | None = None,
                            checkpoint_encoder: bool = False,
                            encoder_autocast_dtype: torch.dtype | None = None,
                            memory_dtype: torch.dtype | None = None,
                            position_scale: float = 1.0) -> AudioMemory:
    """Encode the full target-hole audio once; decoder chunking cannot change it.

    PRE/SUF reference states, when supplied, are encoded with the first target
    window and moved to the end of the fixed bank. Main audio states receive
    absolute song-time features, including when their encoder windows overlap.
    """
    if getattr(encoder, "input_raw_wave", False):
        raise ValueError("continuous audio memory currently requires spectrogram inputs")
    if any(getattr(encoder, field, False) for field in
           ("do_style_embed", "do_difficulty_embed", "do_mapper_embed")):
        raise ValueError("continuous FIM audio memory requires the FIM 4K embedding configuration")
    if not math.isfinite(float(position_scale)) or position_scale < 0:
        raise ValueError("audio position scale must be a finite non-negative value")
    audio = np.asarray(audio, dtype=np.float32).reshape(-1)
    frame_ms = hop_length * 1000.0 / sample_rate
    start_frame = int(math.floor(float(hole_ms[0]) / frame_ms))
    end_frame = min(int(math.ceil(float(hole_ms[1]) / frame_ms)),
                    int(math.ceil(len(audio) / hop_length)))
    if end_frame <= start_frame:
        raise ValueError("target hole has no audio frames")
    segments = plan_audio_segments(start_frame, end_frame,
                                   window_frames=window_frames,
                                   overlap_frames=overlap_frames)
    device = next(encoder.parameters()).device
    output_dtype = memory_dtype or encoder.base.dtype
    main_states, main_times, reference_states = [], [], []

    for index, segment in enumerate(segments):
        wave = _wave_window(audio, segment.start_frame, window_frames, hop_length)
        frames = torch.from_numpy(wave).unsqueeze(0).to(device=device)
        segment_start_ms = segment.start_frame * frame_ms
        segment_end_ms = (segment.start_frame + segment.valid_frames) * frame_ms
        kwargs = {"return_dict": True}
        if getattr(encoder, "do_song_position_embed", False):
            denom = max(float(song_end_ms), 1.0)
            kwargs["song_position"] = torch.tensor(
                [[segment_start_ms / denom, segment_end_ms / denom]],
                dtype=torch.float32, device=device,
            )
        valid_references = 0
        if index == 0 and reference_inputs:
            ref_audio = reference_inputs["reference_audio"]
            ref_lengths = reference_inputs["reference_lengths"]
            kwargs.update(
                reference_audio=torch.from_numpy(ref_audio).unsqueeze(0).to(device=device),
                reference_lengths=torch.from_numpy(ref_lengths).unsqueeze(0).to(device=device),
                reference_type_ids=torch.from_numpy(reference_inputs["reference_type_ids"]).unsqueeze(0).to(device=device),
                reference_time_ids=torch.from_numpy(reference_inputs["reference_time_ids"]).unsqueeze(0).to(device=device),
            )
            valid_references = int(np.count_nonzero(ref_lengths))

        amp_context = (torch.autocast(device_type=device.type, dtype=encoder_autocast_dtype)
                       if encoder_autocast_dtype is not None else nullcontext())
        with amp_context:
            encoded = _encode_window(encoder, frames, kwargs, checkpoint_encoder)
        expected_main = segment.valid_output_frames
        encoder_main_length = (window_frames + 1) // 2
        ref_count = valid_references * FIM_REFERENCE_AUDIO_TOKENS
        if encoded.shape[1] < encoder_main_length + ref_count:
            raise ValueError("encoder output is shorter than its planned audio/reference states")
        main = encoded[:, :encoder_main_length][:, :expected_main]
        if index == 0 and ref_count:
            reference_states.append(
                encoded[:, encoder_main_length:encoder_main_length + ref_count].to(dtype=output_dtype)
            )
        main = main[:, segment.keep_start:segment.keep_end]
        kept_positions = torch.arange(segment.keep_start, segment.keep_end,
                                      device=device, dtype=torch.float32)
        times = (segment.start_frame + 2.0 * kept_positions) * frame_ms
        main = main.to(dtype=output_dtype)
        main = main + float(position_scale) * sinusoidal_time_embedding(
            times, main.shape[-1], dtype=output_dtype,
        ).unsqueeze(0)
        main_states.append(main)
        main_times.append(times)

    all_states = torch.cat(main_states + reference_states, dim=1).to(dtype=output_dtype)
    times_ms = torch.cat(main_times)
    return AudioMemory(
        encoder_outputs=BaseModelOutput(last_hidden_state=all_states),
        times_ms=times_ms,
        main_state_count=len(times_ms),
        reference_state_count=sum(states.shape[1] for states in reference_states),
    )

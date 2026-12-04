from dataclasses import dataclass, field
from typing import Any, Optional

from hydra.core.config_store import ConfigStore
from omegaconf import OmegaConf, MISSING

from .event import ContextType


# Default config here based on V28

@dataclass
class SpectrogramConfig:
    implementation: str = "nnAudio"  # Spectrogram implementation (nnAudio/torchaudio)
    log_scale: bool = False
    sample_rate: int = 16000
    hop_length: int = 128
    n_fft: int = 1024
    n_mels: int = 388
    f_min: int = 0
    f_max: int = 8000
    pad_mode: str = "constant"


@dataclass
class ModelConfig:
    name: str = "openai/whisper-base"  # Model name
    config_base: str = ""  # Model base for config lookup
    input_features: bool = True
    input_raw_wave: bool = False
    project_encoder_input: bool = True
    embed_decoder_input: bool = True
    manual_norm_weights: bool = False
    do_style_embed: bool = False
    do_difficulty_embed: bool = False
    do_mapper_embed: bool = False
    do_song_position_embed: bool = False
    cond_dim: int = 128
    cond_size: int = 0
    suffix_cond_dim: int = 0  # Extra encoder channels for right-island (suffix) conditioning. 0 = disabled.
    rope_type: str = "dynamic"  # RoPE type (dynamic/static)
    rope_encoder_scaling_factor: float = 1.0
    rope_decoder_scaling_factor: float = 1.0
    rope_scaling: dict = field(default_factory=lambda: { "factor": 1.0, "rope_type": "default" })
    deterministic_flash_attn: bool = False
    attention_bias: bool = False
    global_attn_every_n_layers: int = 1
    local_attention: int = 128
    local_rope_theta: int = 10000
    global_rope_theta: int = 10000
    spectrogram: SpectrogramConfig = field(default_factory=SpectrogramConfig)
    overwrite: dict = field(default_factory=lambda: {})  # Overwrite model config
    add_config: dict = field(default_factory=lambda: {})  # Add to model config


@dataclass
class DataConfig:
    dataset_type: str = "mmrs"   # Dataset type (ors/mmrs)
    train_dataset_path: str = "/workspace/datasets/MMRS39389"  # Training dataset directory
    train_dataset_start: int = 0  # Training dataset start index
    train_dataset_end: int = 38689  # Training dataset end index
    test_dataset_path: str = "/workspace/datasets/MMRS39389"  # Testing/validation dataset directory
    test_dataset_start: int = 38689  # Testing/validation dataset start index
    test_dataset_end: int = 39389  # Testing/validation dataset end index
    src_seq_len: int = 1024
    tgt_seq_len: int = 2048
    sample_rate: int = 16000
    hop_length: int = 128
    cycle_length: int = 16
    per_track: bool = True  # Loads all beatmaps in a track sequentially which optimizes audio data loading
    only_last_beatmap: bool = False  # Only use the last beatmap in the mapset
    center_pad_decoder: bool = False  # Center pad decoder input
    num_classes: int = 152680
    num_diff_classes: int = 24  # Number of difficulty classes
    max_diff: int = 12  # Maximum difficulty of difficulty classes
    num_cs_classes: int = 21  # Number of circle size classes
    class_dropout_prob: float = 0.2
    diff_dropout_prob: float = 0.2
    mapper_dropout_prob: float = 0.2
    cs_dropout_prob: float = 0.2
    year_dropout_prob: float = 0.2
    hold_note_ratio_dropout_prob: float = 0.2
    scroll_speed_ratio_dropout_prob: float = 0.2
    descriptor_dropout_prob: float = 0.2
    # All Special Prefix Tokens
    add_out_context_types: bool = True  # Add tokens indicating types of the out context
    add_gamemode_token: bool = True
    add_style_token: bool = False
    add_diff_token: bool = True
    add_mapper_token: bool = True
    add_year_token: bool = True
    add_hitsounded_token: bool = True  # Add token for whether the map has hitsounds
    add_song_length_token: bool = True  # Add token for the length of the song
    add_global_sv_token: bool = True  # Add token for the global slider velocity in std and ctb
    add_cs_token: bool = True
    add_keycount_token: bool = True  # Add token for the number of keys in mania
    add_hold_note_ratio_token: bool = True  # Add token for the ratio of hold notes in mania
    add_scroll_speed_ratio_token: bool = True  # Add token for the scroll speed ratio in mania
    add_descriptors: bool = True  # Add beatmap descriptor tokens
    add_sv_special_token: bool = True  # Add token for last SV value
    add_kiai_special_token: bool = True  # Add token for last kiai state
    add_song_position_token: bool = True  # Add token for the position of the song in the mapset
    # ---
    add_empty_sequences: bool = True
    add_empty_sequences_at_step: int = -1
    add_pre_tokens: bool = False
    add_pre_tokens_at_step: int = -1
    max_pre_token_len: int = -1
    timing_random_offset: int = 2
    timing_random_offset_2: int = 0
    timing_random_offset_prob: float = 1.0  # Probability of using random timing offset
    add_gd_context: bool = False  # Prefix the decoder with tokens of another beatmap in the mapset
    add_suffix_context: bool = False  # Encode right-island hit objects into the encoder (bidirectional infilling)
    suffix_prob: float = 0.5  # Probability of providing suffix conditioning during training (else all-zero)
    suffix_keycount: int = 4  # Number of suffix columns (mania keycount)
    add_msd_label: bool = False  # Compute per-window MinaCalc MSD (8 skillsets) as a label for the differentiable MSD proxy
    # Progressive hole-fraction curriculum for suffix conditioning. Each training
    # window samples gap ~ U(min, max) as the fraction of the generation region
    # left uncovered by the suffix (hole size). The range linearly interpolates
    # from suffix_gap_start to suffix_gap_end over suffix_gap_schedule_steps.
    # Disabled when suffix_gap_end is empty (legacy: suffix starts at gen_end).
    suffix_gap_start: list = field(default_factory=lambda: [0.1, 0.5])  # easy stage: holes 10%-50%
    suffix_gap_end: list = field(default_factory=lambda: [])  # e.g. [0.1, 0.9] -> holes 10%-90%; [] disables
    suffix_gap_schedule_steps: int = 0  # steps over which to interpolate start->end (0 disables)
    min_difficulty: float = 0  # Minimum difficulty to consider including in the dataset
    max_difficulty: float = 100  # Maximum difficulty to consider including in the dataset
    sample_weights_path: str = ''  # Path to sample weights
    rhythm_weight: float = 3.0  # Weight of rhythm tokens in the loss calculation
    label_smoothing: float = 0.0  # Label smoothing for the loss calculation
    lookback: float = 0  # Fraction of audio sequence to fill with tokens from previous inference window
    lookahead: float = 0  # Fraction of audio sequence to skip at the end of the audio window
    lookback_prob: float = 0.0  # Probability of using the lookback augmentation for a beatmap in the dataset
    overlap_window_prob: float = 0.0  # Probability of a song using inference-aligned overlapping windows (train/inference alignment)
    overlap_keep_prob: float = 1.0  # Fraction of overlapping window SEGMENTS kept per song in aligned mode
    self_feed_segment_len: int = 1  # Windows per segment in aligned mode (consecutive windows for window-level self-feeding; 1 = legacy per-window sampling)
    self_feed_prob: float = 0.0  # Probability of a training batch using window-level self-feeding (feed model output of window i as prefix of window i+1)
    # FIM (fill-in-the-middle) mode: whole-chart samples with PRE/SUF anchors.
    fim_mode: bool = False  # Build FIM samples instead of sliding audio windows
    fim_pre_len: int = 3072  # Max PRE (left anchor) tokens before the hole
    fim_suf_len: int = 3072  # Max SUF (right anchor) tokens after the hole
    fim_mid_len: int = 6144  # Max MID (hole chunk) tokens per sample
    fim_samples_per_map: int = 3  # FIM samples drawn per beatmap per epoch pass
    fim_audio_frames: int = 4000  # Max audio frames for the MID chunk (~32s)
    fim_first_token_weight: float = 20.0  # CE weight for the first supervised MID token (cold-start supervision)
    fim_loss_mode: str = "legacy"  # legacy or balanced_start
    fim_start_loss_weight: float = 1.0  # Equal-per-sample first-token CE coefficient
    fim_stage1: bool = False  # Single short holes; identical deployed protocol in both stages
    fim_stage1_mix: float = 0.25  # Stage-2 probability of a complete short-hole sample
    fim_protocol_version: int = 2
    fim_anchor_range_mode: str = 'legacy'  # Opt-in bounded ranges; saved with FIM checkpoints
    fim_boundary_curriculum: bool = False  # Mix short controls with explicit head/tail holes
    fim_one_sided_curriculum: bool = False  # Prefix-only tails, with stratified chunk distances
    fim_history_len: int = 384  # Protocol 4: separate recent-history token budget
    fim_history_ms: float = 4000.0  # Fixed lookback, never anchored on a target note
    fim_history_dropout: float = 0.1  # Training-only history omission; anchors stay intact
    fim_reference_audio_enabled: bool = False  # Protocol 5: paired audio for PRE/SUF/HISTORY context
    fim_reference_audio_frames: int = 500  # 4s per reference at 16kHz / 128-sample hop
    paired_context_revision: int = 0  # 1: original adapter, 2: content-preserving adapter; event vocabulary remains P5
    paired_context_max_unit_ms: float = 4000.
    paired_context_max_chart_tokens: int = 1024
    native_context_revision: int = 0
    native_context_unit_frames: int = 500
    native_context_tokens_per_unit: int = 16
    native_context_max_tokens: int = 8192
    native_context_unit_batch_size: int = 4
    style_context_revision: int = 0  # Internal P5 audio/chart style branch, separate from legacy ID embedding
    style_context_base_step: int = 0  # Original frozen P5 frontier, distinct from branch update count
    style_context_config: dict = field(default_factory=dict)
    style_joint_decoder_layers: int = 0  # Opt-in final decoder layers; 0 preserves frozen-base adaptation
    style_joint_source_style_step: int = 0  # Source style frontier, separate from joint optimizer updates
    anchor_context_revision: int = 0
    head_pattern_revision: int = 0
    anchor_context_config: dict = field(default_factory=dict)
    fim_head_first_probability: float = 0.0
    fim_sampling_manifest: str = ''
    fim_sampling_replay: str = ''
    fim_stateful_sampling: bool = False
    fim_stream_enabled: bool = False  # Protocol 6: one continuous autoregressive stream per hole
    fim_generation_mode: str = 'saved'  # P10 behavior can retain P5 event serialization
    fim_row_training_enabled: bool = False
    fim_row_self_feed_probability: float = 0.0  # First P10 adaptation is a truth-history control
    fim_row_training_revision: int = 1
    fim_row_frontier_sampling: str = 'uniform'
    fim_row_continuation_probability: float = 0.0
    fim_row_supervision_ms: float = 0.0
    fim_row_cold_start_probability: float = 0.0
    fim_stream_contract_version: int = 1  # 2: explicit terminal; 3: P5-compatible paged absolute event time
    fim_stream_history_layout_version: int = 1  # 2: place head clock before source-tagged history
    fim_stream_prompt_checkpointing: bool = True  # Recompute supervised context while keeping its input gradients
    fim_stream_time_delta_max_ms: int = 16000  # Largest additive clock token; may be repeated
    fim_stream_max_tokens: int = 8192  # Initial per-hole generation guard
    fim_stream_train_segment_tokens: int = 1024  # BPTT compute segment, not a stream reset
    fim_stream_memory_tokens: int = 4096  # Initial rolling decoder history budget
    fim_stream_audio_overlap_frames: int = 128  # Context retained around audio encoder segments
    fim_stream_audio_checkpointing: bool = True  # Recompute encoder windows in backward to bound peak VRAM
    fim_stream_audio_position_scale: float = 1.0  # Scale absolute-time residuals added to full-hole audio states
    fim_self_feed_probability: float = 0.0  # Protocol 7: probability of a sampled sliding-window self-feed point
    fim_self_feed_window_seconds: float = 4.0  # Protocol 7: musical-time length of the generated history window
    fim_self_feed_max_tokens: int = 1024  # Protocol 7: roll-in compute guard; never changes the time frontier
    fim_page_control_loss_weight: float = 0.0  # C3: independent per-sample CE for page markers/first offsets
    fim_page_control_loss_mode: str = 'markers_and_offsets'  # Legacy repair or offsets_calibrated
    fim_page_entry_loss_weight: float = 0.0  # C3: enter/continue CE over legal clock choices at natural frequency
    fim_self_feed_page_boundary_fraction: float = 0.0  # C3: fraction of sampled heads at elapsed 16s pages
    fim_self_feed_allow_empty_window: bool = False  # Train on genuinely empty roll-ins instead of falling back
    fim_local_supervision_enabled: bool = False  # P8: teacher-force one local span inside a whole-hole source
    fim_local_supervision_ms: float = 16000.0  # Local target window; only the real hole tail emits END_HOLE
    fim_local_start_fraction: float = 0.25  # Musical-time sampler mixture, independent of target event positions
    fim_local_end_fraction: float = 0.25  # Include the actual tail in the local target mixture
    fim_zero_shared_memory: bool = False  # Fail closed on P7 training-process shared GPU usage
    fim_cuda_memory_fraction: float = 0.7  # PyTorch allocator ceiling used with zero-shared-memory mode
    context_types: list[dict[str, list[ContextType]]] = field(default_factory=lambda: [
        {"in": [ContextType.NONE], "out": [ContextType.TIMING, ContextType.KIAI, ContextType.MAP, ContextType.SV]},
        {"in": [ContextType.NO_HS], "out": [ContextType.TIMING, ContextType.KIAI, ContextType.MAP, ContextType.SV]},
        {"in": [ContextType.GD], "out": [ContextType.TIMING, ContextType.KIAI, ContextType.MAP, ContextType.SV]}
    ])  # List of context types to include in the dataset
    context_weights: list[float] = field(default_factory=lambda: [4, 1, 1])  # List of weights for each context type. Determines how often each context type is sampled
    descriptors_path: str = ''  # Path to file with all beatmap descriptors
    mappers_path: str = ''  # Path to file with all beatmap mappers
    add_timing: bool = False  # Add beatmap timing to map context
    add_snapping: bool = True  # Model hit object snapping
    add_timing_points: bool = True  # Model beatmap timing with timing points
    add_hitsounds: bool = True  # Model beatmap hitsounds
    add_distances: bool = True  # Model hit object distances
    add_positions: bool = True  # Model hit object coordinates
    position_precision: int = 32  # Precision of hit object coordinates
    position_split_axes: bool = False  # Split hit object X and Y coordinates into separate tokens
    position_range: list[int] = field(default_factory=lambda: [-256, 768, -256, 640])  # Range of hit object coordinates
    dt_augment_prob: float = 0.5  # Probability of augmenting the dataset with DT
    dt_augment_range: list[float] = field(default_factory=lambda: [1.25, 1.5])  # Range of DT augmentation
    dt_augment_sqrt: bool = False  # Sample DT augmentation from a square root distribution
    flip_horizontal_prob: float = 0.0  # Probability of horizontally flipping beatmap positions during training
    flip_vertical_prob: float = 0.0  # Probability of vertically flipping beatmap positions during training
    types_first: bool = True  # Put the type token at the start of the group before the timeshift token
    add_kiai: bool = True  # Add kiai times to map context
    gamemodes: list[int] = field(default_factory=lambda: [0, 1, 2, 3])  # List of gamemodes to include in the dataset
    mania_bpm_normalized_scroll_speed: bool = True  # Normalize mania scroll speed by BPM
    add_sv: bool = True  # Model slider velocity in std and ctb
    add_mania_sv: bool = False  # Add mania scroll velocity in map context
    min_year: Optional[int] = None  # Minimum year of the beatmap to include in the dataset
    max_year: Optional[int] = None  # Maximum year of the beatmap to include in the dataset
    max_audio_file_size_mb: int = 30  # Skip beatmapsets with audio files larger than this (marathon maps)
    max_osu_file_size_kb: int = 1024  # Skip beatmaps with .osu files larger than this (spam maps with huge note counts)
    frame_offset_augment_prob: float = 1.0  # Probability of augmenting beatmap sequences with frame offset
    normalize_audio: bool = True  # Normalize audio data
    slider_version: int = 1  # Slider version to use (1 or 2)
    snapping_random_prob: float = 0.0  # Probability of randomizing hit object snapping in the dataset
    sustain_interval: Optional[int] = None
    position_refinement: Optional[int] = None
    descriptor_source: str = 'omdb'
    min_top_tag_count: int = 2
    tags_metadata_path: str = ''
    ranked_statuses: list[int] = field(default_factory=lambda: [1, 2])
    dataset_subset: Optional[str] = None
    train_dataset_streaming: bool = True  # Use streaming mode for training dataset
    test_dataset_streaming: bool = False  # Use streaming mode for testing/validation dataset


@dataclass
class DataloaderConfig:
    num_workers: int = 8
    pin_memory: bool = True
    drop_last: bool = False
    balancer_buffer_size: int = 0
    balancer_prefetch_factor: float = 0.5


@dataclass
class OptimizerConfig:  # Optimizer settings
    micro_batch_size: int = 0  # Explicit per-forward batch; 0 uses legacy effective batch / grad_acc
    name: str = "adamwscale"  # Optimizer
    base_lr: float = 1e-2
    base_lr_2: float = 3e-4        # Secondary learning rate for the internal optimizer
    style_joint_backbone_lr: float = 1e-6
    anchor_context_lr: float = 1e-4
    batch_size: int = 128  # Batch size per GPU
    total_steps: int = 65536
    warmup_steps: int = 10000
    sustain_steps: int = 0  # Steps to sustain the learning rate after warmup
    lr_scheduler: str = "cosine"
    reset_lr_schedule: bool = False  # Resume checkpoint weights but restart the LR schedule from step 0 (new training phase)
    resume_warmup_steps: int = 0  # Optional multiplier over the saved global LR curve; 0 keeps ordinary resume
    resume_warmup_start_step: int = 0  # Persist the original warmup frontier across later resumes
    resume_warmup_start_factor: float = 0.1
    weight_decay: float = 0.0
    grad_clip: float = 1.0
    grad_acc: int = 8
    final_cosine: float = 1e-5


@dataclass
class EvalConfig:
    every_steps: int = 1000
    steps: int = 500


@dataclass
class CheckpointConfig:
    every_steps: int = 5000
    local_total_limit: int = 2
    cleanup_wandb_cache_before_save: bool = True
    wandb_cache_cleanup_size: str = "1GB"


@dataclass
class LoggingConfig:
    log_with: str = 'wandb'     # Logging service (wandb/tensorboard)
    every_steps: int = 10
    grad_l2: bool = True
    weights_l2: bool = True
    mode: str = 'online'
    run_name: Optional[str] = None  # Custom run name for the wandb tracker


@dataclass
class ProfileConfig:
    do_profile: bool = False
    early_stop: bool = False
    wait: int = 8
    warmup: int = 8
    active: int = 8
    repeat: int = 1


@dataclass
class TrainConfig:
    compile: bool = True
    activation_checkpointing: bool = False  # Runtime recomputation; no model/target changes.
    device: str = "gpu"
    mixed_precision: Optional[str] = "bf16"
    precision: Optional[str] = None
    attn_implementation: str = "sdpa"
    seed: int = 42
    checkpoint_path: str = ""
    pretrained_path: str = ""
    initialization_mode: str = "pretrained"
    stop_at_step: int = 0  # Bounded run stop; 0 uses optim.total_steps without changing its LR schedule
    train_forever: bool = False  # No step limit; keep the existing LR schedule
    pretrained_t5_compat: bool = False
    enable_lora: bool = False
    msd_proxy_path: str = ""  # Path to a pretrained MSD proxy checkpoint (enables the differentiable-MSD auxiliary loss)
    msd_loss_weight: float = 0.05  # Weight of the differentiable-MSD auxiliary loss (0 disables it). Keep small (regularizer scale) — large values distort the CE distribution.
    msd_warmup_steps: int = 2000  # Steps over which the MSD loss weight ramps linearly from 0 to full
    msd_per_note: bool = True  # Normalize the MSD target by note count (removes the density degree of freedom so gradients shape patterns, not density)
    msd_block_eos: bool = True  # Zero the ST gradient on EOS/PAD positions so the MSD loss can never encourage early termination
    lora: dict = field(default_factory=lambda: {})
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    dataloader: DataloaderConfig = field(default_factory=DataloaderConfig)
    optim: OptimizerConfig = field(default_factory=OptimizerConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)
    checkpoint: CheckpointConfig = field(default_factory=CheckpointConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    profile: ProfileConfig = field(default_factory=ProfileConfig)
    hydra: Any = MISSING
    mode: str = "train"


OmegaConf.register_new_resolver("context_type", lambda x: ContextType(x.lower()))
cs = ConfigStore.instance()
cs.store(group="train", name="base", node=TrainConfig)

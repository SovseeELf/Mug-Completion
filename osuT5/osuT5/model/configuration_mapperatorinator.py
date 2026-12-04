from inspect import Parameter, signature

from transformers import PretrainedConfig, T5Config, WhisperConfig, MoonshineConfig

from .custom_transformers import NWhisperConfig, RoPEWhisperConfig
from .custom_transformers.configuration_varwhisper import VarWhisperConfig


class MapperatorinatorConfig(PretrainedConfig):
    model_type = "mapperatorinator"
    keys_to_ignore_at_inference = ["past_key_values"]
    # A default constructor resolves an external backbone. Transformers must not
    # instantiate it merely to print/serialize an already complete local config.
    has_no_defaults_at_init = True

    def _get_non_default_generation_parameters(self):
        # Transformers' legacy generation check constructs self.__class__()
        # for every generate() call. Our constructor loads a backbone config
        # from the Hub, so that default comparison must not instantiate it.
        # Use the same declared defaults, preserving legacy config overrides.
        parameters = signature(type(self).__init__).parameters
        non_default = {}
        for name, global_default in self._get_global_generation_defaults().items():
            parameter = parameters.get(name)
            default = (parameter.default if parameter is not None
                       and parameter.default is not Parameter.empty else global_default)
            value = getattr(self, name, None)
            if value is not None and value != default:
                non_default[name] = value
        return non_default

    def __init__(
        self,
        backbone_model_name: str = "openai/whisper-base",
        backbone_overwrite: dict = None,
        backbone_add_config: dict = None,
        vocab_size_in=9920,
        vocab_size_out=3988,
        num_classes: int = 0,
        num_mappers: int = 3731,
        input_features: bool = True,
        input_raw_wave: bool = False,
        project_encoder_input: bool = True,
        embed_decoder_input: bool = True,
        do_style_embed: bool = False,
        do_difficulty_embed: bool = False,
        do_mapper_embed: bool = False,
        do_song_position_embed: bool = False,
        cond_dim=128,
        cond_size=0,
        suffix_cond_dim=0,
        spectrogram_implementation: str = "nnAudio",
        spectrogram_log_scale: bool = False,
        sample_rate: int = 16000,
        n_fft: int = 1024,
        n_mels: int = 388,
        hop_length: int = 128,
        f_min: int = 0,
        f_max: int = 8000,
        pad_mode: str = "constant",
        rhythm_weight: float = 3.0,
        rhythm_token_start: int = 17,
        rhythm_token_end: int = 836,
        label_smoothing: float = 0.0,
        init_std=0.02,
        src_seq_len=1024,
        tgt_seq_len=2048,
        rope_type="dynamic",
        rope_encoder_scaling_factor=1.0,
        rope_decoder_scaling_factor=1.0,
        rope_scaling=None,
        deterministic_flash_attn=False,
        attention_bias=True,
        global_attn_every_n_layers=1,
        local_attention=128,
        local_rope_theta=10000,
        global_rope_theta=10000,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
        is_encoder_decoder=True,
        decoder_start_token_id=1,
        do_sample=True,
        top_k=0,
        max_length=2048,
        paired_context_revision=0,
        native_context_revision=0,
        native_context_config=None,
        style_context_revision=0,
        style_context_config=None,
        anchor_context_revision=0,
        anchor_context_config=None,
        condition_fusion_revision=0,
        condition_fusion_config=None,
        text_control_revision=0,
        text_control_config=None,
        **kwargs,
    ):
        if condition_fusion_revision not in (0, 1):
            raise ValueError('Unsupported condition fusion revision')
        self.condition_fusion_revision = condition_fusion_revision
        self.condition_fusion_config = condition_fusion_config or {}
        if type(text_control_revision) is not int or text_control_revision not in (0,1):
            raise ValueError('Unsupported decoder text-control revision')
        self.text_control_revision = text_control_revision
        self.text_control_config = text_control_config or {}
        # Get backbone model config
        if backbone_model_name.startswith("google/t5"):
            config = T5Config.from_pretrained(backbone_model_name)
        elif backbone_model_name.startswith("openai/whisper"):
            config = WhisperConfig.from_pretrained(backbone_model_name)
        elif backbone_model_name.startswith("UsefulSensors/moonshine"):
            config = MoonshineConfig.from_pretrained(backbone_model_name)
        elif backbone_model_name.startswith("OliBomby/nwhisper"):
            config = NWhisperConfig.from_pretrained("openai/whisper" + backbone_model_name[17:])
        elif backbone_model_name.startswith("Tiger14n/ropewhisper"):
            config = RoPEWhisperConfig.from_pretrained("openai/whisper" + backbone_model_name[20:])
        elif backbone_model_name.startswith("OliBomby/varwhisper"):
            # Serialized Mapper checkpoints already contain this configuration.
            # Requiring a second Hub cache prevents otherwise local models loading offline.
            embedded = kwargs.get("backbone_config")
            config = (VarWhisperConfig.from_dict(embedded) if isinstance(embedded, dict)
                      else VarWhisperConfig.from_pretrained("openai/whisper" + backbone_model_name[19:]))
        else:
            raise NotImplementedError

        config.vocab_size = vocab_size_out
        config.use_cache = False

        if backbone_overwrite is not None:
            for k, v in backbone_overwrite.items():
                assert hasattr(config, k), f"config does not have attribute {k}"
                setattr(config, k, v)

        if backbone_add_config is not None:
            for k, v in backbone_add_config.items():
                assert not hasattr(config, k), f"config already has attribute {k}"
                setattr(config, k, v)

        if isinstance(config, WhisperConfig):
            # Includes NWhisperConfig and RoPEWhisperConfig
            config.num_mel_bins = config.d_model if project_encoder_input else n_mels + cond_size + suffix_cond_dim
            config.pad_token_id = pad_token_id
            config.bos_token_id = bos_token_id
            config.eos_token_id = eos_token_id
            config.max_source_positions = src_seq_len // 2
            config.max_target_positions = tgt_seq_len
            config.begin_suppress_tokens = None
            config.decoder_start_token_id = bos_token_id
            config.forced_decoder_ids = None
            config.suppress_tokens = None
        if isinstance(config, NWhisperConfig):
            config.input_vocab_size = vocab_size_in
        if isinstance(config, RoPEWhisperConfig):
            config.rope_type = rope_type
            config.rope_encoder_scaling_factor = rope_encoder_scaling_factor
            config.rope_decoder_scaling_factor = rope_decoder_scaling_factor
        if isinstance(config, VarWhisperConfig):
            config.rope_scaling = rope_scaling or { "factor": 1.0, "rope_type": "default" }
            config.deterministic_flash_attn = deterministic_flash_attn
            config.attention_bias = attention_bias
            config.global_attn_every_n_layers = global_attn_every_n_layers
            config.local_attention = local_attention
            config.local_rope_theta = local_rope_theta
            config.global_rope_theta = global_rope_theta
        if isinstance(config, MoonshineConfig):
            config.pad_token_id = pad_token_id
            config.bos_token_id = bos_token_id
            config.eos_token_id = eos_token_id
            config.max_position_embeddings  = tgt_seq_len
            setattr(config, "max_source_positions", src_seq_len // 3 - 1)
            setattr(config, "max_target_positions", tgt_seq_len)
            config.decoder_start_token_id = bos_token_id

        self.backbone_model_name = backbone_model_name
        self.paired_context_revision = paired_context_revision
        if style_context_revision not in (0, 1):
            raise ValueError('Unsupported internal style context revision')
        self.native_context_revision = native_context_revision
        self.native_context_config = native_context_config or {}
        self.style_context_revision = style_context_revision
        self.style_context_config = style_context_config or {}
        if anchor_context_revision not in (0,1):raise ValueError('Unsupported anchor context revision')
        self.anchor_context_revision=anchor_context_revision
        self.anchor_context_config=anchor_context_config or {}
        self.backbone_config = config
        self.hidden_size = config.hidden_size
        self.num_attention_heads = config.num_attention_heads
        self.num_hidden_layers = config.num_hidden_layers
        self.max_source_positions = config.max_source_positions if hasattr(config, 'max_source_positions') else src_seq_len
        self.max_target_positions = config.max_target_positions if hasattr(config, 'max_target_positions') else tgt_seq_len
        self.vocab_size_in = vocab_size_in
        self.vocab_size = vocab_size_out
        self.num_classes = num_classes
        self.num_mappers = num_mappers
        self.input_features = input_features
        self.input_raw_wave = input_raw_wave
        self.project_encoder_input = project_encoder_input
        self.embed_decoder_input = embed_decoder_input
        self.do_style_embed = do_style_embed
        self.do_difficulty_embed = do_difficulty_embed
        self.do_mapper_embed = do_mapper_embed
        self.do_song_position_embed = do_song_position_embed
        self.cond_dim = cond_dim
        self.cond_size = cond_size
        self.suffix_cond_dim = suffix_cond_dim
        self.spectrogram_implementation = spectrogram_implementation
        self.spectrogram_log_scale = spectrogram_log_scale
        self.sample_rate = sample_rate
        self.n_fft = n_fft
        self.n_mels = n_mels
        self.hop_length = hop_length
        self.f_min = f_min
        self.f_max = f_max
        self.pad_mode = pad_mode
        self.rhythm_weight = rhythm_weight
        self.rhythm_token_start = rhythm_token_start
        self.rhythm_token_end = rhythm_token_end
        self.label_smoothing = 0.0
        self.init_std = init_std
        self.disable_compile = True

        super().__init__(
            pad_token_id=pad_token_id,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            is_encoder_decoder=is_encoder_decoder,
            decoder_start_token_id=decoder_start_token_id,
            do_sample=do_sample,
            top_k=top_k,
            max_length=max_length,
            **kwargs,
        )

from __future__ import annotations

from typing import Optional, Dict

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import PreTrainedModel, GenerationMixin, WhisperForConditionalGeneration
from transformers.modeling_outputs import Seq2SeqLMOutput, BaseModelOutput

from .configuration_mapperatorinator import MapperatorinatorConfig
from .spectrogram import MelSpectrogram

LABEL_IGNORE_ID = -100
FIM_REFERENCE_AUDIO_TOKENS = 32


def get_backbone_model(config: MapperatorinatorConfig):
    name = config.backbone_model_name
    b_config = config.backbone_config

    if name.startswith("google/t5"):
        from transformers import T5Config, T5ForConditionalGeneration
        if isinstance(b_config, dict):
            b_config = T5Config(**b_config)
        model_cls = T5ForConditionalGeneration
    elif name.startswith("OliBomby/nwhisper"):
        from .custom_transformers import NWhisperConfig, NWhisperForConditionalGeneration
        if isinstance(b_config, dict):
            b_config = NWhisperConfig(**b_config)
        model_cls = NWhisperForConditionalGeneration
    elif name.startswith("Tiger14n/ropewhisper"):
        from .custom_transformers import RoPEWhisperConfig, RoPEWhisperForConditionalGeneration
        if isinstance(b_config, dict):
            b_config = RoPEWhisperConfig(**b_config)
        model_cls = RoPEWhisperForConditionalGeneration
    elif name.startswith("openai/whisper"):
        from transformers import WhisperConfig, WhisperForConditionalGeneration
        if isinstance(b_config, dict):
            b_config = WhisperConfig(**b_config)
        model_cls = WhisperForConditionalGeneration
    elif name.startswith("UsefulSensors/moonshine-tiny"):
        from .custom_transformers import MoonshineConfig, MoonshineForConditionalGeneration
        if isinstance(b_config, dict):
            b_config = MoonshineConfig(**b_config)
        model_cls = MoonshineForConditionalGeneration
    elif name.startswith("OliBomby/varwhisper"):
        from .custom_transformers import VarWhisperConfig, VarWhisperForConditionalGeneration
        if isinstance(b_config, dict):
            b_config = VarWhisperConfig(**b_config)
        model_cls = VarWhisperForConditionalGeneration
    else:
        raise NotImplementedError

    b_config._attn_implementation = config._attn_implementation
    b_config.dtype = config.dtype
    model = model_cls(b_config)

    return model


class Mapperatorinator(PreTrainedModel, GenerationMixin):
    __slots__ = ["spectrogram", "decoder_embedder", "encoder_embedder", "transformer", "style_embedder", "num_classes"]
    config_class = MapperatorinatorConfig
    base_model_prefix = "model"
    main_input_name = "frames"
    supports_gradient_checkpointing = True
    _supports_flash_attn_2 = True
    _supports_sdpa = True
    _supports_cache_class = True
    _supports_static_cache = True

    def __init__(self, config: MapperatorinatorConfig):
        super().__init__(config)

        if not config.input_raw_wave:
            self.spectrogram = MelSpectrogram(
                config.spectrogram_implementation,
                config.spectrogram_log_scale,
                config.sample_rate,
                config.n_fft,
                config.n_mels,
                config.hop_length,
                config.f_min,
                config.f_max,
                config.pad_mode,
            )

        self.transformer: WhisperForConditionalGeneration = get_backbone_model(config)

        self.num_classes = config.num_classes
        self.input_features = config.input_features
        self.input_raw_wave = config.input_raw_wave
        self.project_encoder_input = config.project_encoder_input
        self.embed_decoder_input = config.embed_decoder_input

        self.do_style_embed = config.do_style_embed
        self.do_difficulty_embed = config.do_difficulty_embed
        self.do_mapper_embed = config.do_mapper_embed
        self.do_song_position_embed = config.do_song_position_embed
        self.add_suffix_context = config.suffix_cond_dim > 0
        d_model = config.hidden_size

        if self.do_style_embed:
            self.style_embedder = LabelEmbedder(self.num_classes, d_model)
            nn.init.normal_(self.style_embedder.embedding_table.weight, std=config.init_std)

        if self.do_difficulty_embed:
            self.difficulty_embedder = DifficultyEmbedder(
                hidden_size=config.cond_dim,
                max_difficulty=10,
            )

        if self.do_mapper_embed:
            self.mapper_embedder = MapperStyleEmbedder(
                embedding_dim=config.cond_dim,
                num_mappers=config.num_mappers,
            )

        if self.do_song_position_embed:
            self.song_pos_embedder = SongPositionEmbedder(
                hidden_size=config.cond_dim,
                num_basis=10,
            )

        if self.project_encoder_input:
            self.encoder_embedder = nn.Linear(config.n_mels + config.cond_size, d_model)

        if self.embed_decoder_input:
            self.decoder_embedder = nn.Embedding(config.vocab_size_in, d_model)
            self.decoder_embedder.weight.data.normal_(mean=0.0, std=config.init_std)

        if getattr(config, 'native_context_revision', 0):
            self.enable_native_context(config.native_context_config)
        if getattr(config, 'style_context_revision', 0):
            self.enable_style_context(config.style_context_config)
        if getattr(config,'anchor_context_revision',0):
            self.enable_anchor_context(config.anchor_context_config)
        if getattr(config, 'condition_fusion_revision', 0):
            self.enable_condition_fusion(config.condition_fusion_config)
        if getattr(config, 'text_control_revision', 0):
            self.enable_text_control(config.text_control_config)

        class_weights = torch.ones(config.vocab_size)
        class_weights[config.rhythm_token_start:config.rhythm_token_end] = config.rhythm_weight
        self.loss_fn = nn.CrossEntropyLoss(
            weight=class_weights,
            reduction="none",
            ignore_index=LABEL_IGNORE_ID,
            label_smoothing=config.label_smoothing
        )

    def enable_style_context(self, settings=None):
        from dataclasses import asdict
        from .style_context import StyleContextConfig, StyleContextEncoder, StyleContextReader
        if (self.input_raw_wave or hasattr(self, 'native_chart_input')
                or hasattr(self, 'paired_context_encoder') or hasattr(self, 'style_context_encoder')
                or getattr(self.config, 'paired_context_revision', 0)):
            raise ValueError('Style context requires an original mel-input P5 main model')
        cfg = StyleContextConfig(**dict(settings or {}))
        cfg.validate()
        self.style_context_encoder = StyleContextEncoder(self.config.hidden_size, cfg).to(device=self.device, dtype=self.dtype)
        self.style_context_reader = StyleContextReader(self.config.hidden_size, cfg).to(device=self.device, dtype=self.dtype)
        self.config.style_context_revision = 1
        self.config.style_context_config = asdict(cfg)
        for name, param in self.named_parameters():
            param.requires_grad_(name.startswith(('style_context_encoder.', 'style_context_reader.')))
        self.train(self.training)

    def enable_anchor_context(self,settings=None):
        from dataclasses import asdict
        from .anchor_context import AnchorContextConfig,AnchorContextEncoder,AnchorContextAttention
        if not hasattr(self,'style_context_encoder') or hasattr(self,'anchor_context_encoder'):
            raise ValueError('Anchor context requires one original P5/style branch')
        cfg=AnchorContextConfig(**dict(settings or {}));cfg.validate(len(self.get_decoder().layers))
        self.anchor_context_encoder=AnchorContextEncoder(self.config.hidden_size,cfg).to(device=self.device,dtype=self.dtype)
        for index in cfg.reader_layers:
            self.get_decoder().layers[index].anchor_context=AnchorContextAttention(self.config.hidden_size,cfg).to(device=self.device,dtype=self.dtype)
        self.config.anchor_context_revision=1;self.config.anchor_context_config=asdict(cfg)
        self.train(self.training)

    def encode_observed_context(self,style_packed,anchor_packed,cancellation_event=None):
        from ..dataset.anchor_context import unpack_anchor_context
        if not hasattr(self,'anchor_context_encoder'):raise ValueError('Model has no anchor context branch')
        multiple=isinstance(anchor_packed,(list,tuple))
        packs=[unpack_anchor_context(p) for p in anchor_packed] if multiple else [unpack_anchor_context(anchor_packed)]
        style,audio,valid=self.style_context_encoder.encode_with_anchor_audio(style_packed,packs,
            audio_encoder=self.get_encoder(include_style=False),hop_length=self.config.hop_length,
            sample_rate=self.config.sample_rate,cancellation_event=cancellation_event)
        embedder=self.decoder_embedder if self.embed_decoder_input else self.transformer.get_input_embeddings()
        memories=[]
        for p,a,v in zip(packs,audio,valid):
            events=embedder(p['anchor_event_ids'].to(self.device)).sum(1)[None].detach()
            memories.append(self.anchor_context_encoder(events,p,a,v))
        return (style,[m[0] for m in memories],[m[1] for m in memories]) if multiple else (style,*memories[0])

    def enable_text_control(self, settings=None):
        from dataclasses import asdict
        from .text_control import TextControlAttention, TextControlConfig
        if (self.input_raw_wave or self.add_suffix_context
                or any(hasattr(self,name) for name in ('style_context_encoder','paired_context_encoder','native_chart_input'))
                or any(hasattr(layer,'text_control') for layer in self.get_decoder().layers)):
            raise ValueError('Decoder text control requires an original mel-input v32 model')
        cfg = TextControlConfig(**dict(settings or {}))
        cfg.validate(len(self.get_decoder().layers))
        for index in cfg.layers:
            self.get_decoder().layers[index].text_control = TextControlAttention(
                self.config.hidden_size,cfg).to(device=self.device,dtype=self.dtype)
        self.config.text_control_revision = 1
        self.config.text_control_config = asdict(cfg)
        for name,param in self.named_parameters():
            param.requires_grad_('.text_control.' in name)
        self.train(self.training)

    def enable_condition_fusion(self, settings=None):
        """Migrate a style checkpoint without changing its existing tensors."""
        from dataclasses import asdict
        from .condition_fusion import ConditionFusion, ConditionFusionConfig
        if (not hasattr(self, 'style_context_reader') or hasattr(self, 'condition_fusion')
                or hasattr(self, 'text_pilot_reader')):
            raise ValueError('Fusion requires one original P5 style branch, without a text pilot')
        cfg = ConditionFusionConfig(**dict(settings or {}))
        self.condition_fusion = ConditionFusion(self.config.hidden_size, cfg).to(
            device=self.device, dtype=self.dtype)
        self.config.condition_fusion_revision = 1
        self.config.condition_fusion_config = asdict(cfg)
        for name, param in self.named_parameters():
            param.requires_grad_(name.startswith('condition_fusion.'))
        self.train(self.training)

    def encode_style_context(self, packed, cancellation_event=None):
        if not hasattr(self, 'style_context_encoder'):
            raise ValueError('Style references require a style checkpoint')
        return self.style_context_encoder(packed, audio_encoder=self.get_encoder(include_style=False),
            hop_length=self.config.hop_length, sample_rate=self.config.sample_rate,
            cancellation_event=cancellation_event)

    def enable_native_context(self, settings=None):
        from dataclasses import asdict
        from .native_context import NativeContextConfig
        if (hasattr(self, 'style_context_encoder') or hasattr(self, 'paired_context_encoder')
                or getattr(self.config, 'paired_context_revision', 0)):
            raise ValueError('Native context cannot be mixed with the rejected paired adapter')
        if hasattr(self, 'native_chart_input') or self.input_raw_wave:
            raise ValueError('Native context requires one mel-input main model')
        settings = settings or {}
        cfg = settings if isinstance(settings, NativeContextConfig) else NativeContextConfig(**settings)
        cfg.validate()
        self.native_context_config = cfg
        self.config.native_context_revision = 1
        self.config.native_context_config = asdict(cfg)
        self.native_chart_input = nn.Linear(27, self.config.n_mels, bias=False).to(device=self.device, dtype=self.dtype)
        nn.init.zeros_(self.native_chart_input.weight)

    def encode_native_context(self, packed, cancellation_event=None):
        from .native_context import encode_native_context
        if not hasattr(self, 'native_chart_input'):
            raise ValueError('Native full-song input requires its main-model checkpoint')
        return encode_native_context(self, packed, self.native_context_config, cancellation_event)

    def enable_paired_context(self, paired_config=None):
        from .paired_context import PairedContextConfig, PairedContextEncoder, GatedConditionReader
        if hasattr(self, 'native_chart_input') or hasattr(self, 'style_context_encoder'):
            raise ValueError('Native main model does not use a paired adapter')
        if self.transformer.__class__.__name__ != 'VarWhisperForConditionalGeneration':
            raise ValueError('Complete paired context currently requires VarWhisper')
        if hasattr(self, 'paired_context_encoder'):
            raise ValueError('Paired adapter is already initialized')
        cfg = paired_config or PairedContextConfig()
        cfg.validate()
        self.paired_context_encoder = PairedContextEncoder(self.config.hidden_size,cfg,self.config.hop_length).to(self.device)
        self.transformer.paired_context_reader = GatedConditionReader(self.config.hidden_size,cfg).to(self.device)
        self.config.paired_context_revision = cfg.revision
        self.transformer.config.paired_context_revision = cfg.revision
        self._paired_base_frozen = True
        for name,p in self.named_parameters():
            p.requires_grad_(name.startswith('paired_context_encoder.') or name.startswith('transformer.paired_context_reader.'))
        self.train(self.training)

    def train(self, mode=True):
        super().train(mode)
        if hasattr(self, 'head_pattern'):
            for name, child in self.named_children():
                child.train(mode and name == 'head_pattern')
        elif hasattr(self, 'style_context_encoder'):
            for name, child in self.named_children():
                child.train(mode if name.startswith(('style_context_','anchor_context_encoder')) else False)
            # Frozen weights still propagate gradients from the style memory.
            # Decoder train mode enables non-reentrant activation recomputation;
            # the reference audio encoder stays frozen/eval and deterministic.
            self.get_decoder().train(mode)
        if hasattr(self, 'condition_fusion'):
            self.style_context_encoder.eval()
            self.style_context_reader.eval()
            self.condition_fusion.train(mode)
        if getattr(self,'_paired_base_frozen',False):
            for name,child in self.named_children():
                if name != 'paired_context_encoder':
                    child.eval()
            self.paired_context_encoder.train(mode)
            self.transformer.paired_context_reader.train(mode)
        if getattr(self.config,'text_control_revision',0):
            self.transformer.eval()
            self.get_decoder().train(mode)
            if hasattr(self,'spectrogram'):
                self.spectrogram.eval()
        return self

    def encode_paired_context(self, packed, cancellation_event=None):
        if not hasattr(self,'paired_context_encoder'):
            raise ValueError('This checkpoint has no trained complete-paired-context branch')
        encoder = self.paired_context_encoder
        memory = encoder(packed,audio_encoder=self.get_encoder(),
            chart_embedder=self.decoder_embedder,cancellation_event=cancellation_event)
        if encoder.config.revision == 3:
            from dataclasses import replace
            from .paired_context import counterfactual_paired_audio
            counter, audit = counterfactual_paired_audio(packed)
            auxiliary = encoder.auxiliary
            if audit['swapped_units']:
                negative = encoder(counter,audio_encoder=self.get_encoder(),
                    chart_embedder=self.decoder_embedder,cancellation_event=cancellation_event)
                if auxiliary is not None and encoder.auxiliary is not None:
                    auxiliary = ((auxiliary[0] + encoder.auxiliary[0]) / 2,
                        {key:(value + encoder.auxiliary[1][key]) / 2 for key,value in auxiliary[1].items()})
            else:
                negative = memory
            encoder.auxiliary = auxiliary
            memory = replace(memory,counter_states=negative.states,pairing_audit=audit)
            self._paired_pairing_audit = audit
        return memory

    def forward(
            self,
            frames: Optional[torch.FloatTensor] = None,
            decoder_input_ids: Optional[torch.Tensor] = None,
            decoder_attention_mask: Optional[torch.Tensor] = None,
            beatmap_idx: Optional[torch.Tensor] = None,
            difficulty: Optional[torch.Tensor] = None,
            mapper_idx: Optional[torch.Tensor] = None,
            song_position: Optional[torch.Tensor] = None,
            suffix_frames: Optional[torch.FloatTensor] = None,
            encoder_outputs: Optional[torch.FloatTensor] = None,
            reference_audio: Optional[torch.FloatTensor] = None,
            reference_lengths: Optional[torch.LongTensor] = None,
            reference_type_ids: Optional[torch.LongTensor] = None,
            reference_time_ids: Optional[torch.LongTensor] = None,
            reference_audio_cache=None,
            reference_audio_cache_keys=None,
            decoder_condition_states=None,
            decoder_condition_mask=None,
            decoder_condition_origin=None,
            decoder_condition_key=None,
            decoder_condition_value=None,
            decoder_condition_counter_states=None,
            decoder_condition_counter_key=None,
            decoder_condition_counter_value=None,
            paired_origin_ms=None,
            native_context_states=None,
            native_window_features=None,
            style_memory_states=None,
            decoder_anchor_states=None,
            decoder_anchor_mask=None,
            decoder_anchor_bounds=None,
            decoder_anchor_cache=None,
            text_memory_states=None,
            text_attention_mask=None,
            text_scope_position=None,
            text_strength=1.,
            control_text_states=None,
            control_text_mask=None,
            control_text_cache=None,
            completion_context=None,
            labels: Optional[torch.LongTensor] = None,
            sample_weights: Optional[torch.FloatTensor] = None,
            loss_weights: Optional[torch.FloatTensor] = None,
            **kwargs
    ) -> Seq2SeqLMOutput:
        """
        frames: B x L_encoder x mel_bins, float32
        decoder_input_ids: B x L_decoder, int64
        beatmap_idx: B, int64
        beatmap_id: B, int64
        encoder_outputs: B x L_encoder x D, float32
        """
        if beatmap_idx is None and self.do_style_embed:
            batch_size = frames.shape[0] if frames is not None else decoder_input_ids.shape[0]
            device = frames.device if frames is not None else decoder_input_ids.device
            beatmap_idx = torch.full([batch_size], self.num_classes, dtype=torch.long, device=device)

        inputs = dict(
            decoder_input_ids=decoder_input_ids,
            decoder_attention_mask=decoder_attention_mask,
            encoder_outputs=encoder_outputs, **kwargs
        )
        if control_text_states is not None or control_text_mask is not None or control_text_cache is not None:
            if not getattr(self.config,'text_control_revision',0):
                raise ValueError('Decoder text conditions require a v32 text-control checkpoint')
            inputs.update(control_text_states=control_text_states,control_text_mask=control_text_mask,
                          control_text_cache=control_text_cache)
        if completion_context is not None:
            if not hasattr(self, 'p6_references'):
                raise ValueError('Native completion conditions require a P6 model')
            inputs['completion_context'] = completion_context
        if encoder_outputs is not None and (text_memory_states is not None
                or text_attention_mask is not None or text_scope_position is not None):
            raise ValueError('Text must be consumed by the encoder, not applied to cached encoder outputs')
        if (text_memory_states is not None or text_attention_mask is not None
                or text_scope_position is not None) and not hasattr(self, 'condition_fusion'):
            raise ValueError('Text conditions require a fusion checkpoint')
        pattern = {key: kwargs.pop(key) for key in list(kwargs) if key.startswith('head_pattern_')}
        for key in pattern:
            inputs.pop(key, None)
        pattern_memory = None
        anchors={key:kwargs.pop(key) for key in list(kwargs) if key.startswith('anchor_')}
        for key in anchors:inputs.pop(key,None)
        style = {key: kwargs.pop(key) for key in list(kwargs) if key.startswith('style_context_')}
        for key in style:
            inputs.pop(key, None)
        if style:
            if style_memory_states is not None:
                raise ValueError('Provide raw style references or cached memory, not both')
            if pattern:
                if not hasattr(self, 'head_pattern') or decoder_input_ids.shape[0] != 1:
                    raise ValueError('Head pattern training requires one P5 chart per microbatch')
                style_memory_states, pattern_memory = self.head_pattern.collect(
                    self, style, pattern['head_pattern_times'], pattern['head_pattern_masks'],
                )
            elif anchors:
                if decoder_anchor_states is not None:raise ValueError('Raw and cached anchor references cannot be mixed')
                style_memory_states,decoder_anchor_states,decoder_anchor_mask=self.encode_observed_context(style,anchors)
                from ..dataset.anchor_context import unpack_anchor_context
                p=unpack_anchor_context(anchors)
                decoder_anchor_bounds=(p['anchor_query_bounds_ms']-p['anchor_hole_bounds_ms'][0])[None].to(self.device)
            else:style_memory_states = self.encode_style_context(style)
        elif anchors or pattern:raise ValueError('Raw observed objects require paired style audio inputs')
        if hasattr(self,'anchor_context_encoder'):
            if decoder_anchor_states is None:raise ValueError('Anchor checkpoint requires explicit observed memory')
            inputs.update(decoder_anchor_states=decoder_anchor_states,decoder_anchor_mask=decoder_anchor_mask,
                          decoder_anchor_bounds=decoder_anchor_bounds,decoder_anchor_cache=decoder_anchor_cache)
        elif decoder_anchor_states is not None:raise ValueError('Original checkpoint cannot consume anchor memory')
        if style_memory_states is not None and not hasattr(self, 'style_context_encoder'):
            raise ValueError('Style memory cannot be used by an original P5 checkpoint')
        if (hasattr(self, 'style_context_encoder') and encoder_outputs is None
                and style_memory_states is None):
            raise ValueError('Style checkpoint requires full observed references; refusing local-only fallback')
        paired = {key:kwargs.pop(key) for key in list(kwargs) if key.startswith('paired_')}
        for key in paired:
            inputs.pop(key,None)
        native = {key:kwargs.pop(key) for key in list(kwargs) if key.startswith('native_')}
        for key in native:
            inputs.pop(key, None)
        if native:
            if native_context_states is not None:
                raise ValueError('Provide raw native context or cached states, not both')
            native_context_states = self.encode_native_context(native)
        if native_context_states is not None and not hasattr(self, 'native_chart_input'):
            raise ValueError('Native states require the native main-model checkpoint')
        if hasattr(self, 'native_chart_input') and encoder_outputs is None and native_context_states is None:
            raise ValueError('Native checkpoint requires full-song context; refusing a silent local-only fallback')
        if paired:
            memory = self.encode_paired_context(paired)
            decoder_condition_states, decoder_condition_mask = memory.states,memory.attention_mask
            decoder_condition_origin = paired_origin_ms
            decoder_condition_counter_states = memory.counter_states
        if decoder_condition_states is not None:
            if not hasattr(self,'paired_context_encoder'):
                raise ValueError('Complete paired conditions require an adapter checkpoint')
            if decoder_condition_origin is None:
                raise ValueError('Paired reader requires the deployed window origin')
            inputs.update(decoder_condition_states=decoder_condition_states,decoder_condition_mask=decoder_condition_mask,
                decoder_condition_origin=decoder_condition_origin,decoder_condition_key=decoder_condition_key,
                decoder_condition_value=decoder_condition_value,
                decoder_condition_counter_states=decoder_condition_counter_states,
                decoder_condition_counter_key=decoder_condition_counter_key,
                decoder_condition_counter_value=decoder_condition_counter_value)

        inputs_embeds = None
        if encoder_outputs is None and frames is not None:
            if reference_audio is not None or native_context_states is not None or style_memory_states is not None:
                encoder_outputs = self.get_encoder()(
                    frames,
                    beatmap_idx=beatmap_idx,
                    difficulty=difficulty,
                    mapper_idx=mapper_idx,
                    song_position=song_position,
                    suffix_frames=suffix_frames,
                    reference_audio=reference_audio,
                    reference_lengths=reference_lengths,
                    reference_type_ids=reference_type_ids,
                    reference_time_ids=reference_time_ids,
                    reference_audio_cache=reference_audio_cache,
                    reference_audio_cache_keys=reference_audio_cache_keys,
                    native_context_states=native_context_states,
                    native_window_features=native_window_features,
                    style_memory_states=style_memory_states,
                    text_memory_states=text_memory_states,
                    text_attention_mask=text_attention_mask,
                    text_scope_position=text_scope_position,
                    text_strength=text_strength,
                )
                inputs['encoder_outputs'] = encoder_outputs
            else:
                if not self.input_raw_wave:
                    frames = self.spectrogram(frames)  # (N, L, M)
                    frames = frames.to(dtype=self.transformer.dtype)  # Ensure correct dtype for the model

                    # Right-island (suffix) conditioning: concatenate the per-frame
                    # hit-object columns directly to the mel channels. The encoder is
                    # bidirectional, so it can attend to future map structure.
                    if self.add_suffix_context and suffix_frames is not None:
                        suffix_frames = suffix_frames.to(dtype=frames.dtype)
                        frames = torch.concatenate([frames, suffix_frames], dim=-1)  # (N, L, M + suffix_cond_dim)

                    conds = []

                    if self.do_style_embed:
                        style_embedding = self.style_embedder(beatmap_idx)  # (N, D)
                        style_embedding = style_embedding.unsqueeze(1).repeat((1, frames.shape[1], 1))
                        conds.append(style_embedding)
                    if self.do_difficulty_embed:
                        difficulty_embedding = self.difficulty_embedder(difficulty)
                        conds.append(difficulty_embedding)
                    if self.do_mapper_embed:
                        mapper_embedding = self.mapper_embedder(mapper_idx)
                        conds.append(mapper_embedding)
                    if self.do_song_position_embed:
                        song_position_embedding = self.song_pos_embedder(song_position)
                        conds.append(song_position_embedding)

                    conds_expanded = [c.unsqueeze(1).expand((-1, frames.shape[1], -1)) for c in conds]
                    inputs_embeds = torch.concatenate([frames] + conds_expanded, dim=-1)

                if self.project_encoder_input:
                    inputs_embeds = self.encoder_embedder(inputs_embeds) if inputs_embeds is not None else None

                if self.input_raw_wave:
                    inputs["input_values"] = frames.reshape(frames.shape[0], -1)
                elif self.input_features:
                    inputs["input_features"] = torch.swapaxes(inputs_embeds, 1, 2) if inputs_embeds is not None else None
                else:
                    inputs["inputs_embeds"] = inputs_embeds
        elif reference_audio is not None and encoder_outputs is None:
            raise ValueError('Paired FIM audio requires current audio frames')

        if self.embed_decoder_input:
            inputs["decoder_inputs_embeds"] = self.decoder_embedder(decoder_input_ids)
            del inputs["decoder_input_ids"]

        output = self.transformer.forward(**inputs)

        loss = None
        if pattern:
            if pattern_memory is not None:
                pos = int(pattern['head_pattern_prompt_end'].item())
                count = int(pattern['head_pattern_target_len'].item())
                with torch.no_grad():
                    current = self.get_encoder(include_style=False)(frames, return_dict=True).last_hidden_state
                    grid = self.head_pattern.audio_grid(current)
                loss = self.head_pattern.supervised_loss(
                    output.logits[0], decoder_input_ids[0, pos:pos + count + 1].tolist(), pos, grid, pattern_memory,
                )
            if loss is None:
                loss = self.head_pattern.residual.weight.sum() * 0.
        elif labels is not None:
            unreduced_loss = self.loss_fn(torch.swapaxes(output.logits, 1, -1), labels)
            if sample_weights is not None:
                unreduced_loss *= sample_weights.unsqueeze(1)
            if loss_weights is not None:
                # per-position weights (B x T): e.g. upweight the first
                # supervised position of each FIM MID segment (cold-start
                # supervision for the first generated token).
                unreduced_loss = unreduced_loss * loss_weights
            loss = unreduced_loss.sum() / (labels != LABEL_IGNORE_ID).float().sum().clamp(min=1.0)

        return Seq2SeqLMOutput(
            loss=loss,
            logits=output.logits,
            past_key_values=output.past_key_values,
            decoder_hidden_states=output.decoder_hidden_states,
            decoder_attentions=output.decoder_attentions,
            cross_attentions=output.cross_attentions,
            encoder_last_hidden_state=output.encoder_last_hidden_state,
            encoder_hidden_states=output.encoder_hidden_states,
            encoder_attentions=output.encoder_attentions,
        )

    def prepare_inputs_for_generation(
        self,
        decoder_input_ids,
        past_key_values=None,
        use_cache=None,
        encoder_outputs=None,
        decoder_attention_mask=None,
        cache_position=None,
        negative_prompt=None,
        negative_prompt_attention_mask=None,
        **kwargs,
    ):
        # The audio references were consumed once by the wrapped encoder.
        # Keeping these large tensors in every autoregressive decoder call wastes
        # memory and some backbones reject unknown generation kwargs.
        for key in ('reference_audio', 'reference_lengths', 'reference_type_ids', 'reference_time_ids',
                    'reference_audio_cache', 'reference_audio_cache_keys', 'native_context_states', 'native_window_features',
                    'style_memory_states', 'text_memory_states', 'text_attention_mask',
                    'text_scope_position', 'text_strength'):
            kwargs.pop(key, None)
        # Add negative prompt to the input for classifier free guidance
        if negative_prompt is not None:
            decoder_input_ids = decoder_input_ids.repeat((2, 1))
            decoder_input_ids[:decoder_input_ids.shape[0] // 2, :negative_prompt.shape[1]] = negative_prompt

            if decoder_attention_mask is not None:
                decoder_attention_mask = decoder_attention_mask.repeat((2, 1))
                if negative_prompt_attention_mask is not None:
                    decoder_attention_mask[:decoder_attention_mask.shape[0] // 2, :negative_prompt_attention_mask.shape[1]] = negative_prompt_attention_mask

            if encoder_outputs is not None:
                encoder_outputs = BaseModelOutput(last_hidden_state=encoder_outputs.last_hidden_state.repeat((2, 1, 1)))

        model_inputs = self.transformer.prepare_inputs_for_generation(
            input_ids=decoder_input_ids,
            decoder_input_ids=decoder_input_ids,
            past_key_values=past_key_values,
            use_cache=use_cache,
            encoder_outputs=encoder_outputs,
            decoder_attention_mask=decoder_attention_mask,
            cache_position=cache_position,
            **kwargs,
        )

        # 7. Forward ALL kwargs that are uninitialized (e.g. `beatmap_idx`).
        for key, value in kwargs.items():
            if key not in model_inputs:
                model_inputs[key] = value

        return model_inputs

    def _prepare_decoder_input_ids_for_generation(
        self,
        batch_size: int,
        model_input_name: str,
        model_kwargs: Dict[str, torch.Tensor],
        decoder_start_token_id: torch.Tensor,
        device: torch.device = None,
    ):
        """Prepares `decoder_input_ids` for generation with encoder-decoder models"""
        # 1. Check whether the user has defined `decoder_input_ids` manually. To facilitate in terms of input naming,
        # we also allow the user to pass it under `input_ids`, if the encoder does not use it as the main input.
        if model_kwargs is not None and "decoder_input_ids" in model_kwargs:
            decoder_input_ids = model_kwargs.pop("decoder_input_ids")
        elif "input_ids" in model_kwargs and model_input_name != "input_ids":
            decoder_input_ids = model_kwargs.pop("input_ids")
        else:
            decoder_input_ids = None

        if device is None:
            device = self.device
        if decoder_start_token_id.ndim == 1:
            if decoder_start_token_id.shape[0] != batch_size:
                raise ValueError(
                    f"`decoder_start_token_id` expected to have length {batch_size} but got {decoder_start_token_id.shape[0]}"
                )
            decoder_start_token_id = decoder_start_token_id.view(-1, 1)
        else:
            decoder_start_token_id = (
                torch.ones((batch_size, 1), dtype=torch.long, device=device) * decoder_start_token_id
            )

        # Mapperatorinator handles the task-specific decoder input externally
        if decoder_input_ids is None:
            decoder_input_ids = decoder_start_token_id

        return decoder_input_ids, model_kwargs

    def can_generate(self) -> bool:
        return True

    def get_encoder(self, include_style=True):
        return OsuTEncoder(
            self.transformer.get_encoder(),
            self.spectrogram if not self.input_raw_wave else None,
            self.style_embedder if self.do_style_embed else None,
            self.difficulty_embedder if self.do_difficulty_embed else None,
            self.mapper_embedder if self.do_mapper_embed else None,
            self.song_pos_embedder if self.do_song_position_embed else None,
            self.encoder_embedder if self.project_encoder_input else None,
            self.num_classes,
            self.input_features,
            self.input_raw_wave,
            self.project_encoder_input,
            self.do_style_embed,
            self.do_difficulty_embed,
            self.do_mapper_embed,
            self.do_song_position_embed,
            self.add_suffix_context,
            self.decoder_embedder if self.embed_decoder_input else None,
            self.config.hop_length,
            native_chart_input=getattr(self, 'native_chart_input', None),
            style_context_reader=getattr(self, 'style_context_reader', None) if include_style else None,
            condition_fusion=getattr(self, 'condition_fusion', None) if include_style else None,
        )

    def get_decoder(self):
        return self.transformer.get_decoder()


class OsuTEncoder(nn.Module):
    def __init__(
            self,
            base_encoder: nn.Module,
            spectrogram: MelSpectrogram,
            style_embedder: LabelEmbedder,
            difficulty_embedder: DifficultyEmbedder,
            mapper_embedder: MapperStyleEmbedder,
            song_pos_embedder: SongPositionEmbedder,
            encoder_embedder: nn.Linear,
            num_classes: int,
            input_features: bool,
            input_raw_wave: bool,
            project_encoder_input: bool,
            do_style_embed: bool,
            do_difficulty_embed: bool,
            do_mapper_embed: bool,
            do_song_position_embed: bool,
            add_suffix_context: bool,
            reference_embedder: Optional[nn.Embedding],
            hop_length: int,
            native_chart_input=None,
            style_context_reader=None,
            condition_fusion=None,
    ):
        super().__init__()
        self.base = base_encoder
        self.spectrogram = spectrogram
        self.style_embedder = style_embedder
        self.difficulty_embedder = difficulty_embedder
        self.mapper_embedder = mapper_embedder
        self.song_pos_embedder = song_pos_embedder
        self.encoder_embedder = encoder_embedder
        self.num_classes = num_classes
        self.input_features = input_features
        self.input_raw_wave = input_raw_wave
        self.project_encoder_input = project_encoder_input
        self.do_style_embed = do_style_embed
        self.do_difficulty_embed = do_difficulty_embed
        self.do_mapper_embed = do_mapper_embed
        self.do_song_position_embed = do_song_position_embed
        self.add_suffix_context = add_suffix_context
        self.reference_embedder = reference_embedder
        self.hop_length = hop_length
        self.native_chart_input = native_chart_input
        self.style_context_reader = style_context_reader
        self.condition_fusion = condition_fusion

    def forward(
            self,
            frames: torch.FloatTensor,
            beatmap_idx: Optional[torch.Tensor] = None,
            difficulty: Optional[torch.Tensor] = None,
            mapper_idx: Optional[torch.Tensor] = None,
            song_position: Optional[torch.Tensor] = None,
            suffix_frames: Optional[torch.FloatTensor] = None,
            reference_audio: Optional[torch.FloatTensor] = None,
            reference_lengths: Optional[torch.LongTensor] = None,
            reference_type_ids: Optional[torch.LongTensor] = None,
            reference_time_ids: Optional[torch.LongTensor] = None,
            reference_audio_cache=None,
            reference_audio_cache_keys=None,
            native_frame_features=None,
            native_context_states=None,
            native_window_features=None,
            style_memory_states=None,
            text_memory_states=None,
            text_attention_mask=None,
            text_scope_position=None,
            text_strength=1.,
            output_attentions: bool = False,
            output_hidden_states: bool = False,
            return_dict: bool = False
    ):
        if (text_memory_states is not None or text_attention_mask is not None
                or text_scope_position is not None) and self.condition_fusion is None:
            raise ValueError('Text conditions require a fusion checkpoint')
        if native_window_features is not None:
            if native_context_states is None or native_context_states.shape[1] == 0:
                raise ValueError('Native target window requires full-song memory')
            if native_frame_features is not None:
                raise ValueError('Specify joint-unit features or target-window features, not both')
            native_frame_features = native_window_features
        if (self.native_chart_input is not None and native_frame_features is None
                and native_context_states is None):
            raise ValueError('Native encoder requires full-song context or joint unit features')
        if reference_audio_cache is not None and (torch.is_grad_enabled() or self.base.training):
            raise ValueError('Reference audio caching is only valid for no-grad evaluation')
        if beatmap_idx is None and self.do_style_embed:
            batch_size = frames.shape[0]
            device = frames.device
            beatmap_idx = torch.full([batch_size], self.num_classes, dtype=torch.long, device=device)

        if self.input_raw_wave:
            inputs_embeds = frames.reshape(frames.shape[0], -1)
        else:
            frames = self.spectrogram(frames)  # (N, L, M)
            frames = frames.to(dtype=self.base.dtype)  # Ensure correct dtype for the model
            if native_frame_features is not None:
                if self.native_chart_input is None or native_frame_features.shape[0] != frames.shape[0]:
                    raise ValueError('Native chart features require the shared encoder input projection')
                features = F.interpolate(native_frame_features.transpose(1,2).float(),
                    size=frames.shape[1], mode='nearest').transpose(1,2)
                frames = frames + self.native_chart_input(features.to(self.native_chart_input.weight.dtype)).to(frames.dtype)

            # Right-island (suffix) conditioning: concatenate the per-frame
            # hit-object columns directly to the mel channels.
            if self.add_suffix_context and suffix_frames is not None:
                suffix_frames = suffix_frames.to(dtype=frames.dtype)
                frames = torch.concatenate([frames, suffix_frames], dim=-1)  # (N, L, M + suffix_cond_dim)

            conds = []

            if self.do_style_embed:
                style_embedding = self.style_embedder(beatmap_idx)  # (N, D)
                style_embedding = style_embedding.unsqueeze(1).repeat((1, frames.shape[1], 1))
                conds.append(style_embedding)
            if self.do_difficulty_embed:
                difficulty_embedding = self.difficulty_embedder(difficulty)
                conds.append(difficulty_embedding)
            if self.do_mapper_embed:
                mapper_embedding = self.mapper_embedder(mapper_idx)
                conds.append(mapper_embedding)
            if self.do_song_position_embed:
                song_position_embedding = self.song_pos_embedder(song_position)
                conds.append(song_position_embedding)

            conds_expanded = [c.unsqueeze(1).expand((-1, frames.shape[1], -1)) for c in conds]
            inputs_embeds = torch.concatenate([frames] + conds_expanded, dim=-1)

            if self.project_encoder_input:
                inputs_embeds = self.encoder_embedder(inputs_embeds) if inputs_embeds is not None else None

            if self.input_features:
                inputs_embeds = torch.swapaxes(inputs_embeds, 1, 2) if inputs_embeds is not None else None

        use_references = reference_audio is not None
        main_output = self.base.forward(
            inputs_embeds,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=True if use_references or native_context_states is not None or self.style_context_reader is not None else return_dict,
        )
        if self.style_context_reader is not None:
            # Update the current audio only. Legacy PRE/SUF/HISTORY audio states
            # retain their original representation and attention budget.
            hidden = self.style_context_reader(main_output.last_hidden_state, style_memory_states)
            if self.condition_fusion is not None:
                hidden = self.condition_fusion(
                    main_output.last_hidden_state, hidden, text_memory_states,
                    text_attention_mask, text_scope_position, text_strength)
            main_output = BaseModelOutput(last_hidden_state=hidden,
                hidden_states=main_output.hidden_states, attentions=main_output.attentions)
        if not use_references:
            if native_context_states is not None:
                if (native_context_states.ndim != 3 or native_context_states.shape[0] != frames.shape[0]
                        or native_context_states.shape[2] != main_output.last_hidden_state.shape[2]):
                    raise ValueError('Invalid native encoder memory shape')
                return BaseModelOutput(last_hidden_state=torch.cat(
                    (main_output.last_hidden_state, native_context_states.to(main_output.last_hidden_state.dtype)), dim=1))
            return main_output
        if (self.input_raw_wave or self.spectrogram is None or self.reference_embedder is None
                or reference_lengths is None or reference_type_ids is None or reference_time_ids is None):
            raise ValueError('Paired FIM audio requires spectrograms, decoder embeddings and reference metadata')
        if frames.shape[0] != 1:
            raise ValueError('Paired FIM audio currently requires batch size 1')
        if reference_audio.ndim != 3 or reference_audio.shape[0] != 1:
            raise ValueError('reference_audio must have shape (1, references, samples)')
        expected_shape = reference_audio.shape[:2]
        if (reference_lengths.shape != expected_shape or reference_type_ids.shape != expected_shape
                or reference_time_ids.shape != expected_shape):
            raise ValueError('Paired FIM audio lengths and markers must match its reference slots')
        if reference_audio_cache is not None and (
                reference_audio_cache_keys is None
                or len(reference_audio_cache_keys) != reference_audio.shape[1]):
            raise ValueError('Reference audio cache requires one waveform key per slot')

        reference_states = []
        for index in range(reference_audio.shape[1]):
            frame_count = int(reference_lengths[0, index].item())
            if frame_count <= 0:
                continue
            if frame_count * self.hop_length > reference_audio.shape[-1]:
                raise ValueError('Paired FIM audio length exceeds its waveform slot')
            cache_key, pooled = None, None
            if reference_audio_cache is not None and index < 2:
                waveform_key = reference_audio_cache_keys[index]
                if waveform_key is not None:
                    cache_key = reference_audio_cache.key(self, waveform_key, reference_audio.device)
                    pooled = reference_audio_cache.get(index, cache_key)
            if pooled is None:
                waveform = reference_audio[0, index, :frame_count * self.hop_length].to(
                    dtype=torch.float32).unsqueeze(0)
                ref_mels = self.spectrogram(waveform).to(dtype=self.base.dtype)
                ref_features = torch.swapaxes(ref_mels, 1, 2) if self.input_features else ref_mels
                if self.project_encoder_input:
                    ref_features = self.encoder_embedder(ref_mels)
                    if self.input_features:
                        ref_features = torch.swapaxes(ref_features, 1, 2)
                ref_output = self.base.forward(
                    ref_features,
                    output_attentions=False,
                    output_hidden_states=False,
                    return_dict=True,
                )
                pooled = F.adaptive_avg_pool1d(
                    ref_output.last_hidden_state.transpose(1, 2), FIM_REFERENCE_AUDIO_TOKENS
                ).transpose(1, 2)
                if cache_key is not None:
                    reference_audio_cache.put(index, cache_key, pooled)
            marker = self.reference_embedder(reference_type_ids[0, index]).to(dtype=pooled.dtype)
            offset = self.reference_embedder(reference_time_ids[0, index]).to(dtype=pooled.dtype)
            reference_states.append(pooled + marker.view(1, 1, -1) + offset.view(1, 1, -1))

        if native_context_states is not None:
            reference_states.append(native_context_states.to(main_output.last_hidden_state.dtype))
        if not reference_states:
            return main_output
        return BaseModelOutput(last_hidden_state=torch.cat(
            [main_output.last_hidden_state] + reference_states, dim=1))


class LabelEmbedder(nn.Module):
    """
    Embeds class labels into vector representations.
    """

    def __init__(self, num_classes, hidden_size):
        super().__init__()
        self.embedding_table = nn.Embedding(
            num_classes + 1,
            hidden_size,
        )

    def forward(self, labels):
        embeddings = self.embedding_table(labels)
        return embeddings


class DifficultyEmbedder(nn.Module):
    def __init__(self, hidden_size=64, max_difficulty=10.0, num_basis=8):
        super().__init__()
        self.hidden_size = hidden_size
        self.max_difficulty = max_difficulty
        self.num_basis = num_basis

        # Learnable basis centers
        self.register_parameter(
            'basis_centers',
            nn.Parameter(torch.linspace(0, 1, num_basis))
        )

        # Learnable basis widths
        self.register_parameter(
            'basis_widths',
            nn.Parameter(torch.ones(num_basis) * 0.1)
        )

        self.difficulty_proj = nn.Sequential(
            nn.Linear(num_basis, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_size, hidden_size),
            nn.LayerNorm(hidden_size),
        )

        # Initialize with smaller weights
        for m in self.difficulty_proj.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight, gain=0.1)  # Reduce gain
                nn.init.zeros_(m.bias)

    def compute_basis_functions(self, diff_normalized):
        # Compute RBF basis functions
        diff_expanded = diff_normalized.unsqueeze(-1)  # [B, 1]
        centers = self.basis_centers.view(1, -1)       # [1, N]
        widths = self.basis_widths.view(1, -1)        # [1, N]

        # Gaussian RBF
        basis = torch.exp(
            -(diff_expanded - centers).pow(2) / (2 * widths.pow(2))
        )
        return basis

    def forward(self, difficulty):
        # Normalize difficulty
        diff_normalized = difficulty / self.max_difficulty

        # Compute basis functions
        basis = self.compute_basis_functions(diff_normalized)

        # Project to embedding space
        return self.difficulty_proj(basis)


class MapperStyleEmbedder(nn.Module):
    """
    Embedding layer for mapper styles
    """
    def __init__(self, num_mappers: int, embedding_dim: int = 64, dropout_prob: float = 0.1):
        """
        Args:
            num_mappers: Total number of unique mappers.
            embedding_dim: Size of the embedding vector.
            dropout_prob: Dropout probability for regularization.
        """
        super().__init__()
        self.embedding_dim = embedding_dim
        self.num_mappers = num_mappers

        # Embedding table: num_mappers rows for actual mappers + 1 row for default style (-1)
        self.embedding = nn.Embedding(num_embeddings=num_mappers + 1, embedding_dim=embedding_dim)

        # Initialize embeddings with small random values
        nn.init.normal_(self.embedding.weight, mean=0.0, std=0.02)

        # Dropout for regularization to help small mappers generalize
        self.dropout = nn.Dropout(p=dropout_prob)

        # Layer normalization to stabilize embeddings (especially for mappers with few maps)
        self.layer_norm = nn.LayerNorm(embedding_dim)

    def forward(self, mapper_ids: torch.Tensor = None) -> torch.Tensor:
        """
        Args:
            mapper_ids: Tensor of shape [B] with mapper IDs (long/int), where:
                - IDs >= 0 correspond to specific mappers (0 to num_mappers-1).
                - ID = -1 triggers the default style.

        Returns:
            Embedding tensor of shape [B, embedding_dim] if mapper_ids is provided,
        """
        if mapper_ids is None:
            return None  # No conditioning applied

        # Map -1 to the last index (default style) and ensure IDs are valid
        mapper_ids = torch.where(
            mapper_ids == -1,
            torch.tensor(self.num_mappers, device=mapper_ids.device),
            mapper_ids
        )

        # Ensure mapper_ids are within bounds (0 to num_mappers)
        mapper_ids = torch.clamp(mapper_ids, min=0, max=self.num_mappers)

        # Retrieve embeddings: [B] -> [B, embedding_dim]
        embeddings = self.embedding(mapper_ids)

        # Apply dropout and normalization
        embeddings = self.dropout(embeddings)
        embeddings = self.layer_norm(embeddings)

        return embeddings


class SongPositionEmbedder(nn.Module):
    """
    Generates an embedding vector representing the global position and duration
    context of an audio chunk within a larger song.

    It takes a normalized start and end position of an audio chunk
    (e.g., [0.25, 0.30] meaning the chunk covers 25% to 30% of the total song)

    This allows the model to be aware of:
    - Where the current audio chunk begins within the song.
    - Where the current audio chunk ends within the song.
    - Implicitly, the duration or extent of the chunk relative to the song.
    This information can help the model make decisions appropriate for different
    song sections (e.g., intro, verse, chorus, outro) and varying chunk lengths.
    """
    def __init__(self, hidden_size=64, num_basis=10):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_basis = num_basis

        # Learnable basis centers from 0 to 1
        self.register_parameter(
            'basis_centers',
            nn.Parameter(torch.linspace(0, 1, num_basis))
        )

        # Learnable basis widths
        self.register_parameter(
            'basis_widths',
            nn.Parameter(torch.ones(num_basis) * 0.1)
        )

        self.position_proj = nn.Sequential(
            nn.Linear(num_basis * 2, hidden_size * 2),  # start and end positions
            nn.LayerNorm(hidden_size * 2),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_size * 2, hidden_size),  # Reduce back to original hidden size
            nn.LayerNorm(hidden_size),
        )


        # Initialize weights
        for m in self.position_proj.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight, gain=0.1)
                nn.init.zeros_(m.bias)

    def compute_basis_functions(self, position):
        # Compute RBF basis functions
        position_expanded = position.unsqueeze(-1)  # [B, 1]
        centers = self.basis_centers.view(1, -1)    # [1, N]
        widths = self.basis_widths.view(1, -1)      # [1, N]

        # Gaussian RBF
        basis = torch.exp(
            -(position_expanded - centers).pow(2) / (2 * widths.pow(2))
        )
        return basis

    def forward(self, position_range):
        """
        Args:
            position_range: Tensor of shape [B, 2] containing normalized start and end positions
                            position_range[:, 0] is the start position (0 to 1)
                            position_range[:, 1] is the end position (0 to 1)
        """
        # Split start and end positions
        start_pos = position_range[:, 0]
        end_pos = position_range[:, 1]

        # Compute basis functions for both positions
        start_basis = self.compute_basis_functions(start_pos)  # [B, num_basis]
        end_basis = self.compute_basis_functions(end_pos)     # [B, num_basis]

        # Concatenate bases
        combined_basis = torch.cat([start_basis, end_basis], dim=1)  # [B, num_basis*2]

        # Project to embedding space
        return self.position_proj(combined_basis)

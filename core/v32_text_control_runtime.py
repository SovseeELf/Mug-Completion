"""Pinned original-v32 runtime for the separate text-control experiment."""
import os
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

ROOT = Path(__file__).resolve().parent.parent
PINNED_REVISION = '74f22583400d259bf424819e11027c17933efe54'
SOURCE = ROOT / 'models' / 'mapperatorinator-v32' / PINNED_REVISION / 'gamemode=3'
LEGACY_SOURCE = Path.home() / '.cache/huggingface/hub/models--OliBomby--Mapperatorinator-v32/snapshots' / PINNED_REVISION / 'gamemode=3'
SOURCE_FILES = ('config.json', 'model.safetensors', 'tokenizer.json', 'generation_config.json')
EXPECTED_MODEL_SHA256 = '3d5d1c2a01ad462bcc99bafaaf44174bc47be099724574b17cd68016be5a863f'


def resolve_original_v32_source():
    for path in (SOURCE, LEGACY_SOURCE):
        if all((path/name).is_file() for name in SOURCE_FILES):
            return path
    raise FileNotFoundError(
        f'冻结 Mapper v32 基模缺失。P6 检查点仍依赖该基模。请运行 restore_p6_base.py 恢复固定版本到 {SOURCE}。')


def generate_audio_timing(args,model,tokenizer,generation):
    """Generate rhythm from audio once, without an LN-ratio requirement."""
    from dataclasses import replace
    from osuT5.osuT5.inference import Preprocessor,Processor,Postprocessor
    from osuT5.osuT5.tokenizer import ContextType
    pre=Preprocessor(args,parallel=False)
    sequences=pre.segment(pre.load(args.audio_path))
    events,times=Processor(args,model,tokenizer).generate(sequences=sequences,
        generation_config=replace(generation,hold_note_ratio=None),
        in_context=[ContextType.NONE],out_context=[ContextType.TIMING],verbose=False)[0]
    return Postprocessor(args).generate_timing(events)


@dataclass(frozen=True)
class DecoderTextCondition:
    states: object
    mask: object

    def model_kwargs(self, model):
        from osuT5.osuT5.model.text_control import TextControlCache
        if not getattr(model.config,'text_control_revision',0):
            raise ValueError('Text requires an original-v32 text-control component')
        return dict(control_text_states=self.states.to(device=model.device,dtype=model.dtype),
                    control_text_mask=self.mask.to(device=model.device),control_text_cache=TextControlCache())


def component_state(model):
    return {name:value for name,value in model.state_dict().items() if '.text_control.' in name}


def load_text_control(checkpoint):
    import json
    import torch
    from text_fusion_runtime import FrozenTextEncoder,sha256,directory_identity
    checkpoint=Path(checkpoint)
    meta=json.loads((checkpoint/'text_control.json').read_text(encoding='utf-8'))
    if meta.get('kind')!='original_v32_decoder_text_v1':
        raise ValueError('Not an original-v32 decoder text checkpoint')
    args,model,tok,identity=load_original_v32()
    if identity!=meta['source_identity']:
        raise ValueError('Frozen original-v32 source differs')
    if directory_identity(meta['encoder'])!=meta['encoder_identity']:
        raise ValueError('Language encoder differs')
    if sha256(checkpoint/'text_control.pt')!=meta['component_sha256']:
        raise ValueError('Text-control component checksum differs')
    model.enable_text_control(meta['config'])
    state=torch.load(checkpoint/'text_control.pt',weights_only=True,map_location='cpu')
    expected=component_state(model)
    if set(state)!=set(expected) or any(state[k].shape!=expected[k].shape for k in state):
        raise ValueError('Incomplete text-control component')
    model.load_state_dict(state,strict=False)
    model.requires_grad_(False).eval()
    encoder=FrozenTextEncoder(meta['encoder'],meta['config']['max_tokens'])
    if encoder.model.config.hidden_size!=meta['config']['text_size']:
        raise ValueError('Text encoder dimension differs')
    return args,model,tok,encoder,meta


def load_original_v32(device='cuda', seed=42):
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf
    from inference import setup_inference_environment, load_model_with_server
    from text_fusion_runtime import sha256
    import json
    source = resolve_original_v32_source()
    saved = json.loads((source/'config.json').read_text(encoding='utf-8'))
    identity = {name:sha256(source/name) for name in SOURCE_FILES}
    if identity['model.safetensors'] != EXPECTED_MODEL_SHA256:
        raise ValueError('Mania model does not match the official pinned LFS hash')
    if saved['backbone_model_name'] != 'OliBomby/varwhisper-small' or saved['vocab_size'] != 4097:
        raise ValueError('Pinned original v32 configuration differs')
    with initialize_config_dir(config_dir=str(ROOT/'configs/inference'), version_base='1.1'):
        args = OmegaConf.to_object(compose(config_name='v32'))
    args.model_path = str(source)
    args.device, args.precision, args.attn_implementation = device, 'amp', 'sdpa'
    args.use_server = False
    args.auto_select_gamemode_model = False
    args.gamemode, args.keycount = 3, 4
    args.generate_positions, args.export_osz, args.super_timing = False, False, False
    args.beatmap_path = None
    args.temperature, args.top_p, args.cfg_scale = 1., .95, 1.
    args.timing_temperature, args.mania_column_temperature = 1., 1.
    args.max_batch_size = 1
    setup_inference_environment(seed)
    model, tokenizer = load_model_with_server(source, args.train, device,
        precision='fp32', attn_implementation='sdpa', use_server=False,
        gamemode=3, auto_select_gamemode_model=False)
    if tokenizer.vocab_size_in != saved['vocab_size_in'] or tokenizer.vocab_size_out != saved['vocab_size']:
        raise ValueError('Original v32 tokenizer does not match its model')
    return args, model.eval().requires_grad_(False), tokenizer, identity

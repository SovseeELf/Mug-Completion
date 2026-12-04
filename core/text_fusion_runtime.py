"""Explicit request-local text and hash-pinned lightweight fusion checkpoints."""
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import uuid

os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')

import torch
from transformers import AutoModel, AutoTokenizer

FORMAT = 'p5_style_text_fusion_v1'


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def directory_identity(path, *, source=False):
    root = Path(path).resolve()
    paths = ([root/name for name in ('pytorch_model.bin', 'model.safetensors', 'config.json',
                                     'tokenizer.pkl', 'custom_checkpoint_0.pkl', 'fim_train_config.yaml',
                                     'metadata.json', 'fim_model.marker')
              if (root/name).is_file()] if source else sorted(p for p in root.rglob('*') if p.is_file()))
    if not paths or (source and not any(p.name in ('pytorch_model.bin', 'model.safetensors') for p in paths)):
        raise ValueError(f'Missing required model assets: {root}')
    return {p.relative_to(root).as_posix(): sha256(p) for p in paths}


def save_component_checkpoint(destination, module, metadata, training_state=None):
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError(f'Checkpoint already exists: {destination}')
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name('.'+destination.name+'.'+uuid.uuid4().hex+'.pending')
    temporary.mkdir()
    torch.save(module.state_dict(), temporary/'fusion.pt')
    meta = dict(metadata, kind=FORMAT, fusion_sha256=sha256(temporary/'fusion.pt'))
    if training_state is not None:
        torch.save(training_state, temporary/'training.pt')
        meta['training_sha256'] = sha256(temporary/'training.pt')
    (temporary/'fusion.json').write_text(json.dumps(meta, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    temporary.rename(destination)
    return destination


class FrozenTextEncoder:
    def __init__(self, path, max_tokens=128, cache_size=128):
        self.path, self.max_tokens, self.cache_size = Path(path).resolve(), max_tokens, cache_size
        self.tokenizer = AutoTokenizer.from_pretrained(self.path, local_files_only=True)
        self.model = AutoModel.from_pretrained(self.path, local_files_only=True).cpu().eval().requires_grad_(False)
        self.cache = {}

    def encode(self, text, device, dtype=torch.float32):
        if not isinstance(text, str):
            raise ValueError('Text must be a string')
        if not text.strip():
            return None, None
        if text not in self.cache:
            inputs = self.tokenizer(text, return_tensors='pt', truncation=False)
            if inputs['input_ids'].shape[1] > self.max_tokens:
                raise ValueError(f'Text exceeds {self.max_tokens} tokens; no truncation')
            with torch.no_grad():
                states = self.model(**inputs).last_hidden_state.detach()
            if len(self.cache) >= self.cache_size:
                self.cache.pop(next(iter(self.cache)))
            self.cache[text] = states, inputs['attention_mask'].bool()
        states, mask = self.cache[text]
        return states.to(device=device, dtype=dtype), mask.to(device=device)


@dataclass(frozen=True)
class TextCondition:
    states: torch.Tensor
    mask: torch.Tensor
    strength: float = 1.

    def for_chunk(self, start, end, hole, model):
        if not hole[0] <= start < end <= hole[1]:
            raise ValueError('Text scope does not contain the target chunk')
        position = scope_position(start, end, hole, model, self.states.device)
        return dict(text_memory_states=self.states, text_attention_mask=self.mask,
                    text_scope_position=position, text_strength=self.strength)


def scope_position(start, end, hole, model, device):
    """Compact clock; the encoder expands it using its actual current length."""
    duration = hole[1]-hole[0]
    if not hole[0] <= start < end <= hole[1]:
        raise ValueError('Invalid text scope')
    return torch.tensor([[(start-hole[0])/duration,
        model.config.hop_length*2000/model.config.sample_rate/duration,
        (end-start)/duration]], device=device, dtype=torch.float32)


def load_fusion_checkpoint(checkpoint, *, device='cuda', precision='fp32', seed=42):
    """Load only this explicit component format; reject stale/mismatched assets."""
    from fill_holes import load_fill_model
    checkpoint = Path(checkpoint).resolve()
    meta = json.loads((checkpoint/'fusion.json').read_text(encoding='utf-8'))
    if meta.get('kind') != FORMAT:
        raise ValueError('Not a P5 style/text fusion checkpoint')
    source, encoder = Path(meta['source']), Path(meta['encoder'])
    if directory_identity(source, source=True) != meta['source_identity']:
        raise ValueError('Frozen P5/style source changed')
    if directory_identity(encoder) != meta['encoder_identity']:
        raise ValueError('Frozen text encoder changed')
    if sha256(checkpoint/'fusion.pt') != meta['fusion_sha256']:
        raise ValueError('Fusion component checksum differs')
    args, model, tokenizer = load_fill_model(str(source), device=device, precision=precision,
        attn_implementation='sdpa', seed=seed)
    model.enable_condition_fusion(meta['fusion_config'])
    model.condition_fusion.load_state_dict(torch.load(checkpoint/'fusion.pt', map_location='cpu', weights_only=True), strict=True)
    model.requires_grad_(False).eval()
    text = FrozenTextEncoder(encoder, meta['fusion_config']['max_text_tokens'])
    if text.model.config.hidden_size != meta['fusion_config']['text_size']:
        raise ValueError('Text encoder hidden size differs')
    return args, model, tokenizer, text, meta

"""P6 checkpoints contain the new modules and a pinned frozen source identity."""

import json
from pathlib import Path
from uuid import uuid4

import torch

from text_fusion_runtime import sha256
from v32_text_control_runtime import load_original_v32
from .conditioning import enable_completion
from .contracts import ARCHITECTURE_ID
from .manifest import read_manifest


def is_component(name):
    return name.startswith(("p6_references.", "p6_boundary.", "p6_difficulty.", "p6_local_difficulty.", "p6_audio_onset.")) or ".p6_read." in name or ".p6_lora_" in name


def save_component(path, model, metadata, training):
    path = Path(path)
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.pending")
    temporary.mkdir(parents=True)
    torch.save({name: value.detach().cpu() for name, value in model.state_dict().items()
                if is_component(name)}, temporary / "p6_adapter.pt")
    torch.save(training, temporary / "training.pt")
    manifest = dict(metadata, adaptation_config=getattr(model, "p6_adaptation_config", None),
                    difficulty_control_revision=getattr(model, "p6_difficulty_revision", 0),
                    local_difficulty_revision=(2 if hasattr(getattr(model,"p6_local_difficulty",None),"rc_ln")
                                               else int(hasattr(model,"p6_local_difficulty"))),
                    architecture_id=ARCHITECTURE_ID,
                    adapter_sha256=sha256(temporary / "p6_adapter.pt"),
                    training_sha256=sha256(temporary / "training.pt"))
    (temporary / "p6_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf8")
    temporary.rename(path)
    return path


def load_component(path, *, device="cuda", seed=42, training=False, decoder_lora_scale=1.0):
    meta = read_manifest(path)
    if not 0 <= decoder_lora_scale <= 4 or (decoder_lora_scale != 1 and (training or not meta.get("adaptation_config"))):
        raise ValueError("Unsupported decoder LoRA scale")
    args, model, tokenizer, identity = load_original_v32(device=device, seed=seed)
    if meta["source_identity"] != identity:
        raise ValueError("P6 checkpoint refers to another frozen base")
    enable_completion(model, meta.get("conditioning_revision", 1), meta.get("adaptation_config"))
    if meta.get("local_difficulty_revision"):
        if meta["local_difficulty_revision"] not in (1,2):
            raise ValueError("Unsupported local difficulty revision")
        from .local_difficulty import enable_local_difficulty
        enable_local_difficulty(model)
        if meta["local_difficulty_revision"] == 2:
            from .local_difficulty import enable_dual_difficulty
            enable_dual_difficulty(model)
    if meta.get('difficulty_control_revision'):
        if meta['difficulty_control_revision'] != 1:raise ValueError('Unsupported difficulty control revision')
        from .difficulty import enable_difficulty_control
        enable_difficulty_control(model)
    if meta.get('audio_onset'):
        from audio_first_onset import AudioFirstOnset
        if meta['audio_onset']['revision'] != 1:
            raise ValueError("Unsupported P6 audio first-onset revision")
        model.p6_audio_onset = AudioFirstOnset().to(device)
    state = torch.load(Path(path) / "p6_adapter.pt", weights_only=True, map_location="cpu")
    expected = {name: tensor for name, tensor in model.state_dict().items() if is_component(name)}
    if set(state) != set(expected) or any(state[k].shape != expected[k].shape for k in state):
        raise ValueError("Incomplete P6 adapter state")
    model.load_state_dict(state, strict=False)
    model.p6_adapter_sha256 = meta["adapter_sha256"]
    if not training:
        model.requires_grad_(False).eval()
        if meta.get("adaptation_config"):
            from .adaptation import merge_decoder_adaptation
            merge_decoder_adaptation(model, decoder_lora_scale)
    return args, model, tokenizer, meta


def migrate_component(path, *, device="cuda", seed=42, adaptation_config=None):
    """Create a new r3 phase while retaining the selected r2 conditioned model."""
    args, model, tokenizer, meta = load_component(path, device=device, seed=seed, training=True)
    if meta.get("conditioning_revision") != 2:
        raise ValueError("P6 r3 migration requires an explicit revision 2 source")
    from .reference import PairedReferences
    from .adaptation import enable_decoder_adaptation
    previous = model.p6_references.state_dict()
    reference = PairedReferences(model.config.hidden_size, 3).to(model.device, model.dtype)
    expected_legacy = {key: value for key, value in reference.state_dict().items() if key in previous}
    if set(expected_legacy) != set(previous):
        raise ValueError("P6 reference migration changed legacy parameter names")
    reference.load_state_dict(previous, strict=False)
    model.p6_references = reference
    model.p6_revision = args.p6_revision = 3
    model.p6_adaptation_config = adaptation_config
    enable_decoder_adaptation(model, adaptation_config)
    return args, model, tokenizer, meta

"""Standalone adapters referencing a verified, immutable P10 base checkpoint."""

from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import shutil

import torch
import yaml

from ..model.paired_context import PairedContextConfig

PREFIXES = ("paired_context_encoder.", "transformer.paired_context_reader.")
BASE_FILES = (
    "pytorch_model.bin",
    "custom_checkpoint_0.pkl",
    "fim_train_config.yaml",
    "fim_model.marker",
)


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def adapter_state(model):
    return {
        k: v.detach().cpu().clone()
        for k, v in model.state_dict().items()
        if k.startswith(PREFIXES)
    }


def validate_adapter(path, *, verify_hashes=True):
    path = Path(path).resolve()
    manifest = json.loads((path / "base_manifest.json").read_text(encoding="utf-8"))
    if manifest.get("format") != "p10_paired_adapter_v1":
        raise ValueError("Unsupported paired adapter format")
    base = Path(manifest["base_path"])
    if (
        not base.is_absolute()
        or base.resolve() == path
        or (base / "base_manifest.json").exists()
    ):
        raise ValueError("Adapter requires an independent, absolute base checkpoint")
    for name in BASE_FILES:
        if not (base / name).is_file():
            raise ValueError(f"Paired adapter base is unavailable: {base / name}")
        if verify_hashes and digest(base / name) != manifest["base_sha256"][name]:
            raise ValueError(f"Paired adapter base hash mismatch: {name}")
    config = PairedContextConfig(**manifest["paired_config"])
    config.validate()
    marker = json.loads((path / "fim_model.marker").read_text(encoding="utf-8"))
    if (
        marker.get("checkpoint_format") != "p10_paired_adapter_v1"
        or marker.get("paired_context_revision") != config.revision
        or marker.get("base_step") != manifest["base_step"]
        or marker.get("adapter_sha256") != digest(path / "paired_adapter.bin")
    ):
        raise ValueError("Paired adapter metadata/content mismatch")
    return manifest, config


def save_paired_adapter_checkpoint(
    path,
    model,
    manifest,
    *,
    adapter_update=0,
    training_state=None,
    training_metadata=None,
):
    path = Path(path).resolve()
    allowed_metadata = {
        "audio_catalog.json",
        "frozen_audio_sha256.json",
        "capacity_excluded_sources.json",
        "reader_migration.json",
    }
    if training_metadata and (
        set(training_metadata) - allowed_metadata
        or any(not isinstance(v, bytes) for v in training_metadata.values())
    ):
        raise ValueError("Invalid paired checkpoint training metadata")
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite adapter checkpoint: {path}")
    path.mkdir(parents=True)
    torch.save(adapter_state(model), path / "paired_adapter.bin")
    if training_state is not None:
        torch.save(training_state, path / "training_state.pt")
    (path / "base_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    config = yaml.safe_load(
        (Path(manifest["base_path"]) / "fim_train_config.yaml").read_text(
            encoding="utf-8-sig"
        )
    )
    revision = int(manifest["paired_config"]["revision"])
    config["data"]["paired_context_revision"] = revision
    (path / "fim_train_config.yaml").write_text(
        yaml.safe_dump(config, allow_unicode=True), encoding="utf-8"
    )
    for name, content in (training_metadata or {}).items():
        (path / name).write_bytes(content)
    marker = dict(
        protocol_version=5,
        model_version=10,
        row_training_revision=3,
        paired_context_revision=revision,
        checkpoint_format="p10_paired_adapter_v1",
        base_step=manifest["base_step"],
        adapter_update=adapter_update,
        adapter_sha256=digest(path / "paired_adapter.bin"),
        trained_with_complete_references=adapter_update > 0,
    )
    # Marker is written last: interrupted writes are never a complete checkpoint.
    (path / "fim_model.marker").write_text(
        json.dumps(marker, indent=2), encoding="utf-8"
    )
    return path


def expand_paired_adapter_capacity(source, destination, *, max_memory_tokens):
    """Copy an adapter with a larger reference limit and unchanged learning state."""
    source, destination = Path(source).resolve(), Path(destination).resolve()
    if destination.exists() or destination.is_relative_to(source):
        raise FileExistsError(
            f"Refusing to modify source/existing checkpoint: {destination}"
        )
    manifest, config = validate_adapter(source)
    if (
        type(max_memory_tokens) is not int
        or max_memory_tokens <= config.max_memory_tokens
    ):
        raise ValueError(
            "Reference capacity migration must strictly increase the limit"
        )
    marker = json.loads((source / "fim_model.marker").read_text(encoding="utf-8"))
    saved = source / "training_state.pt"
    training_state = None
    if saved.exists():
        training_state = torch.load(saved, map_location="cpu", weights_only=False)
        settings = training_state.get("settings")
        if (
            not isinstance(settings, dict)
            or PairedContextConfig(**settings.get("adapter", {})) != config
        ):
            raise ValueError("Saved training settings do not match the source adapter")
        training_state["settings"]["adapter"]["max_memory_tokens"] = max_memory_tokens
    elif marker["adapter_update"] > 0:
        raise ValueError("Trained adapter requires its complete training state")
    old_capacity = config.max_memory_tokens
    manifest["paired_config"]["max_memory_tokens"] = max_memory_tokens
    PairedContextConfig(**manifest["paired_config"]).validate()
    provenance = dict(
        source_checkpoint=str(source),
        source_adapter_sha256=digest(source / "paired_adapter.bin"),
        source_training_state_sha256=digest(saved) if saved.exists() else None,
        old_capacity=old_capacity,
        new_capacity=max_memory_tokens,
        adapter_update=marker["adapter_update"],
        changed_fields=["paired_config.max_memory_tokens"]
        + (
            ["training_state.settings.adapter.max_memory_tokens"]
            if saved.exists()
            else []
        ),
    )
    destination.mkdir(parents=True)
    for name in ("paired_adapter.bin", "fim_train_config.yaml"):
        shutil.copyfile(source / name, destination / name)
    if training_state is not None:
        torch.save(training_state, destination / "training_state.pt")
    for name, value in (
        ("base_manifest.json", manifest),
        ("capacity_migration.json", provenance),
    ):
        (destination / name).write_text(json.dumps(value, indent=2), encoding="utf-8")
    # Same weights/update number; publish the completion marker only after all files.
    (destination / "fim_model.marker").write_text(
        json.dumps(marker, indent=2), encoding="utf-8"
    )
    validate_adapter(destination)
    return destination


def prepare_paired_adapter_checkpoint(source, destination, config=None):
    from fill_holes import load_fill_model

    source = Path(source).resolve()
    cfg = config or PairedContextConfig()
    cfg.validate()
    data = yaml.safe_load(
        (source / "fim_train_config.yaml").read_text(encoding="utf-8-sig")
    )["data"]
    if (
        data.get("fim_generation_mode") != "p10_row"
        or data.get("fim_row_training_revision") != 3
        or data.get("paired_context_revision", 0) != 0
    ):
        raise ValueError("Paired adaptation requires an unchanged P10 R3 base")
    hashes = {name: digest(source / name) for name in BASE_FILES}
    scheduler = torch.load(
        source / "scheduler.bin", map_location="cpu", weights_only=False
    )
    manifest = dict(
        format="p10_paired_adapter_v1",
        base_path=str(source),
        base_sha256=hashes,
        base_step=int(scheduler["last_epoch"]),
        paired_config=asdict(cfg),
    )
    _, model, _ = load_fill_model(str(source), device="cpu", precision="fp32", seed=42)
    model.enable_paired_context(cfg)
    result = save_paired_adapter_checkpoint(destination, model, manifest)
    if any(digest(source / name) != value for name, value in hashes.items()):
        raise RuntimeError("Protected base changed during adapter creation")
    return result


def load_paired_adapter_checkpoint(path, **load_options):
    if load_options.get("precision", "fp32") not in ("fp32", "amp"):
        raise ValueError(
            "Paired adapters support fp32 or amp; use amp for BF16 mixed precision"
        )
    from fill_holes import load_fill_model

    path = Path(path).resolve()
    manifest, config = validate_adapter(path)
    args, model, tokenizer = load_fill_model(manifest["base_path"], **load_options)
    model.enable_paired_context(config)
    state = torch.load(
        path / "paired_adapter.bin", map_location="cpu", weights_only=True
    )
    expected = {k for k in model.state_dict() if k.startswith(PREFIXES)}
    if set(state) != expected:
        raise ValueError("Paired adapter parameter keys do not match its architecture")
    model.load_state_dict(state, strict=False)
    model.eval()
    args.train.data.paired_context_revision = config.revision
    args.train.data.paired_context_max_unit_ms = config.max_unit_ms
    args.train.data.paired_context_max_chart_tokens = config.max_chart_tokens
    args.model_path = str(path)
    args.paired_adapter_manifest = manifest
    args.paired_adapter_update = json.loads((path / "fim_model.marker").read_text())[
        "adapter_update"
    ]
    return args, model, tokenizer


def prepare_paired_reader_revision3(source, destination, settings):
    """New training phase; inherit one whole R2 branch and its sampler/RNG.

    The new comparison reader starts at the exact frozen base (zero output). Its
    optimizer/schedule are new, while ordinary R3 resumes retain both as usual.
    """
    import copy
    from dataclasses import replace
    from fill_holes import load_fill_model

    source, destination = Path(source).resolve(), Path(destination).resolve()
    if destination.exists() or destination.is_relative_to(source):
        raise FileExistsError(f"Refusing to overwrite paired checkpoint: {destination}")
    manifest, old_config = validate_adapter(source)
    if old_config.revision != 2:
        raise ValueError("Reader revision 3 migration requires a complete R2 source")
    config = replace(old_config, revision=3, reader_max_relative_update=0.01)
    if PairedContextConfig(**settings["adapter"]) != config:
        raise ValueError("Reader migration settings do not match its architecture")
    config.validate()
    saved = source / "training_state.pt"
    previous = torch.load(saved, map_location="cpu", weights_only=False)
    if previous["accumulation"] != settings["training"]["accumulation"]:
        raise ValueError("Reader migration must preserve source accumulation")
    before = {
        "paired_adapter.bin": digest(source / "paired_adapter.bin"),
        "training_state.pt": digest(saved),
    }
    _, model, _ = load_fill_model(str(source), device="cpu", precision="fp32", seed=42)
    model.paired_context_encoder.config = config
    reader = model.transformer.paired_context_reader
    reader.config = config
    with torch.no_grad():
        reader.gate.fill_(0.1)
        reader.out.weight.zero_()
    model.config.paired_context_revision = 3
    model.transformer.config.paired_context_revision = 3
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=float(settings["training"]["lr"]),
        weight_decay=0.01,
    )
    warmup = int(settings["training"]["warmup_updates"])
    if warmup < 1:
        raise ValueError("New reader phase requires explicit initial warmup")
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda i: 0.1 + 0.9 * min(i / warmup, 1.0)
    )
    state = copy.deepcopy(previous)
    state.update(
        optimizer=optimizer.state_dict(),
        scheduler=scheduler.state_dict(),
        settings=copy.deepcopy(settings),
    )
    manifest = copy.deepcopy(manifest)
    manifest["paired_config"] = asdict(config)
    # Initial standalone seeds also carry the metadata needed for portable resume.
    metadata = {}
    for name in (
        "audio_catalog.json",
        "frozen_audio_sha256.json",
        "capacity_excluded_sources.json",
    ):
        path = (
            source / name if (source / name).exists() else source.parent.parent / name
        )
        if not path.is_file():
            raise ValueError(f"Source lacks required training audit: {path}")
        metadata[name] = path.read_bytes()
    provenance = dict(
        source_checkpoint=str(source),
        source_adapter_update=json.loads((source / "fim_model.marker").read_text())[
            "adapter_update"
        ],
        source_hashes=before,
        new_revision=3,
        initial_gate=0.1,
        output_projection_reset_to_zero=True,
        new_optimizer_and_schedule=True,
        inherited_sampler_cursor=state["sampler_cursor"],
        inherited_catalog_size=len(state["catalog"]),
        training_config=settings,
    )
    metadata["reader_migration.json"] = json.dumps(provenance, indent=2).encode("utf-8")
    save_paired_adapter_checkpoint(
        destination,
        model,
        manifest,
        adapter_update=0,
        training_state=state,
        training_metadata=metadata,
    )
    if any(digest(source / name) != expected for name, expected in before.items()):
        raise RuntimeError("Protected R2 source changed during reader migration")
    validate_adapter(destination)
    return destination

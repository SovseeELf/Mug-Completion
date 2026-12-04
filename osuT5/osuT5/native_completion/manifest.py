"""P6 checkpoint verification usable without loading the model runtime."""
import hashlib
import json
from pathlib import Path

from .contracts import ARCHITECTURE_ID


def read_manifest(path, *, verify_weights=True, require_training=False):
    path = Path(path)
    value = json.loads((path / "p6_manifest.json").read_text(encoding="utf8"))
    if value.get("architecture_id") != ARCHITECTURE_ID or type(value.get("step")) is not int:
        raise ValueError("Invalid P6 checkpoint identity")
    if verify_weights:
        checks = [("p6_adapter.pt", "adapter_sha256")]
        if require_training or (path / "training.pt").is_file():
            checks.append(("training.pt", "training_sha256"))
        for name, field in checks:
            with (path / name).open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != value[field]:
                    raise ValueError(f"P6 checkpoint checksum differs: {name}")
    return value

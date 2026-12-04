#!/usr/bin/env python
"""Unified beatmap input handling: .osu / .osz / .mcz / .zip.

The fill pipeline operates on osu!mania .osu files, so archives are unpacked to
a temp dir and (for .mcz) the Malody chart is converted to .osu on the fly.
The audio file is located from inside the archive (or next to a bare .osu).
"""
from __future__ import annotations

import tempfile
import zipfile
from pathlib import Path

from slider import Beatmap

from malody_export import resolve_audio, mc_to_osu_file

OSU_EXTS = {".osu", ".osz"}
MCZ_EXTS = {".mcz", ".zip"}
AUDIO_EXTS = {".mp3", ".ogg", ".wav", ".m4a", ".flac", ".aac"}


def _find_files(root: Path, exts: set[str]) -> list[Path]:
    return sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in exts)


def _pick_mania4k_osu(paths: list[Path]) -> Path | None:
    """Prefer a mania 4K .osu; fall back to any mania; then the first .osu."""
    mania4k, mania, first = None, None, None
    for p in paths:
        if first is None:
            first = p
        try:
            bm = Beatmap.from_path(str(p))
        except Exception:
            continue
        if int(bm.mode) == 3:
            if mania is None:
                mania = p
            if int(bm.circle_size) == 4:
                mania4k = p
                break
    return mania4k or mania or first


def zip_utf8_alias(name: str) -> str:
    """UTF-8 stored without ZIP's UTF-8 flag is decoded as CP437 by zipfile."""
    try:
        return name.encode("cp437").decode("utf-8")
    except UnicodeError:
        return name


def _pick_audio(root: Path, audio_name: str | None) -> Path | None:
    """Locate the audio file, preferring the declared name, then any audio file."""
    if audio_name:
        direct = root / audio_name
        if direct.resolve().is_relative_to(root.resolve()) and direct.is_file():
            return direct
        files = _find_files(root, AUDIO_EXTS)
        for p in files:
            if p.name == Path(audio_name).name:
                return p
        aliases=[p for p in files if zip_utf8_alias(p.name).casefold()==Path(audio_name).name.casefold()]
        if len(aliases)==1:
            return aliases[0]
    files = _find_files(root, AUDIO_EXTS)
    return files[0] if files else None


def extract_beatmap(path: str | Path, audio_override: str | Path | None = None) -> dict:
    """Normalize any beatmap input into an (osu_path, audio_path) pair.

    Returns a dict with keys:
        osu_path  : absolute path to a .osu file (may be unpacked/converted)
        audio_path: absolute path to the audio, or None if not found
        work_dir  : temp dir holding extracted files, or None for a bare .osu
    """
    path = Path(path).resolve()

    if path.suffix.lower() == ".osu":
        return {
            "osu_path": str(path),
            "audio_path": str(audio_override) if audio_override else (str(resolve_audio(path)) if resolve_audio(path) else None),
            "work_dir": None,
        }

    if path.suffix.lower() not in OSU_EXTS | MCZ_EXTS:
        raise ValueError(f"Unsupported beatmap file type: {path.suffix} (expected .osu/.osz/.mcz/.zip)")

    work_dir = Path(tempfile.mkdtemp(prefix="beatmap_io_"))
    with zipfile.ZipFile(path) as zf:
        zf.extractall(work_dir)

    audio_path = None
    if path.suffix.lower() in MCZ_EXTS:
        # Malody package: convert the first .mc to .osu, audio from the sound cue.
        mc_files = _find_files(work_dir, {".mc"})
        if not mc_files:
            raise ValueError(f"No .mc chart found inside {path.name}")
        osu_path, audio_name = mc_to_osu_file(mc_files[0], work_dir / (mc_files[0].stem + ".osu"))
        audio_path = _pick_audio(work_dir, audio_name)
    else:
        # osu package: find a mania 4K .osu, audio from AudioFilename.
        osu_files = _find_files(work_dir, {".osu"})
        if not osu_files:
            raise ValueError(f"No .osu file found inside {path.name}")
        osu_path = _pick_mania4k_osu(osu_files)
        bm = Beatmap.from_path(str(osu_path))
        audio_path = _pick_audio(work_dir, bm.audio_filename)

    if audio_override:
        audio_path = Path(audio_override).resolve()

    return {
        "osu_path": str(osu_path),
        "audio_path": str(audio_path) if audio_path else None,
        "work_dir": str(work_dir),
    }

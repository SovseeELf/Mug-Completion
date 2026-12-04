#!/usr/bin/env python
"""osu!mania -> Malody (.mc/.mcz) conversion, plus .osz packaging.

Malody chart format reference (see research notes in training_record.md):
  * .mc is JSON; .mcz is a zip containing the .mc + audio (+ optional bg).
  * `beat = [whole_beats, numerator, denominator]`; the actual beat value is
    `whole_beats + numerator/denominator`, in quarter-note beats.
  * time(ms) = beat_value * (60000 / bpm) + offset.  bpm is quarter-note BPM,
    i.e. identical to an osu! uninherited (red-line) timing point.
  * `note` array's LAST element is the song/audio declaration
    (`type: 1`, `sound` = audio filename), not a playable note.
  * holds carry an `endbeat`; taps do not. `column` is 0-based.
  * `meta.song.offset` (audio offset) == -first_red_line_offset (ms), so that
    Malody beat 0 lines up with the osu! red line.
"""
from __future__ import annotations

import json
import math
import os
import zipfile
from pathlib import Path

from slider import Beatmap, Circle, HoldNote

KEYCOUNT = 4
BEAT_DENOMINATOR = 192  # snap resolution used when encoding beat positions


# --- osu! parsing -----------------------------------------------------------
def parse_osu(osu_path: str | Path) -> dict:
    """Extract the fields needed for a Malody conversion from an osu! mania map."""
    bm = Beatmap.from_path(str(osu_path))

    redlines = []  # (offset_ms, ms_per_beat, meter), uninherited only, sorted
    for tp in bm.timing_points:
        if tp.parent is None:
            offset_ms = round(tp.offset.total_seconds() * 1000)
            redlines.append((offset_ms, float(tp.ms_per_beat), int(getattr(tp, "meter", 4) or 4)))
    redlines.sort(key=lambda r: r[0])

    notes = []
    for ho in bm.hit_objects(stacking=False):
        t = round(ho.time.total_seconds() * 1000)
        x = ho.position[0]
        column = max(0, min(KEYCOUNT - 1, int(x / 512 * KEYCOUNT)))
        if isinstance(ho, HoldNote):
            end = round(ho.end_time.total_seconds() * 1000)
            notes.append({"t": t, "end": end, "col": column, "hold": True})
        elif isinstance(ho, Circle):
            notes.append({"t": t, "col": column, "hold": False})
        # ignore spinners/other types (none present in mania)
    notes.sort(key=lambda n: n["t"])

    return {
        "audio": bm.audio_filename,
        "title": bm.title or "",
        "artist": bm.artist or "",
        "creator": bm.creator or "Mapperatorinator",
        "version": getattr(bm, "version", None) or f"{KEYCOUNT}K",
        "redlines": redlines,
        "notes": notes,
    }


def resolve_audio(osu_path: str | Path) -> Path | None:
    """Resolve the audio file referenced by the .osu (same dir as the .osu)."""
    info = parse_osu(osu_path)
    name = (info["audio"] or "").strip()
    if not name:
        return None
    p = Path(osu_path).parent / name
    return p if p.is_file() else None


# --- beat helpers -----------------------------------------------------------
def _redline_beat_positions(redlines: list) -> list:
    """Attach a running beat position to each red line (in quarter-note beats)."""
    out = []
    beat = 0.0
    for i, (offset, msb, meter) in enumerate(redlines):
        if i > 0:
            prev_offset, prev_msb, _ = redlines[i - 1]
            beat += (offset - prev_offset) / prev_msb
        out.append((offset, msb, beat))
    return out


def _ms_to_beat(ms: float, positions: list) -> float:
    """Convert an absolute audio ms timestamp to a quarter-note beat value."""
    if not positions:
        return 0.0
    for offset, msb, beat_pos in reversed(positions):
        if ms >= offset:
            return beat_pos + (ms - offset) / msb
    # Before the first red line: extrapolate backwards using the first red line.
    offset, msb, beat_pos = positions[0]
    return beat_pos + (ms - offset) / msb


def _encode_beat(beat_val: float, den: int = BEAT_DENOMINATOR) -> list[int]:
    """Encode a float beat value as Malody's [whole, numerator, denominator]."""
    whole = math.floor(beat_val)
    frac = beat_val - whole
    num = int(round(frac * den))
    if num >= den:
        whole += 1
        num = 0
    if num == 0:
        return [whole, 0, 1]
    g = math.gcd(num, den)
    return [whole, num // g, den // g]


# --- conversion -------------------------------------------------------------
def build_chart(info: dict, keycount: int = KEYCOUNT) -> dict:
    """Build a Malody .mc JSON object from a parsed osu! mania map."""
    positions = _redline_beat_positions(info["redlines"])

    time_arr = []
    for offset, msb, beat_pos in positions:
        bpm = 60000.0 / msb if msb > 0 else 120.0
        time_arr.append({"bpm": round(bpm, 6), "beat": _encode_beat(beat_pos)})

    note_arr = []
    for n in info["notes"]:
        entry = {
            "beat": _encode_beat(_ms_to_beat(n["t"], positions)),
            "column": n["col"],
        }
        if n["hold"]:
            entry["endbeat"] = _encode_beat(_ms_to_beat(n["end"], positions))
        note_arr.append(entry)

    # Song/audio declaration (must be the LAST element of `note`).
    first_offset = info["redlines"][0][0] if info["redlines"] else 0
    audio_name = (info["audio"] or "audio.mp3").strip() or "audio.mp3"
    note_arr.append({
        "beat": [0, 0, 1],
        "type": 1,
        "sound": audio_name,
        "vol": 100,
        "offset": -first_offset,
    })

    meta = {
        "mode": 0,
        "song": {
            "title": info["title"],
            "artist": info["artist"],
            "titleorg": info["title"],
            "artistorg": info["artist"],
            "id": 0,
        },
        "mode_ext": {"column": keycount, "bar_begin": 0, "speed": 0},
        "creator": info["creator"],
        "background": "",
        "version": info["version"],
        "preview": -1,
        "id": 0,
        "time": 0,
    }

    return {
        "version": 1,
        "meta": meta,
        "time": time_arr,
        "note": note_arr,
        "effect": [],
    }


def osu_to_mc(osu_path: str | Path, keycount: int = KEYCOUNT) -> dict:
    """Convert an osu! mania .osu file to a Malody .mc chart (JSON object)."""
    return build_chart(parse_osu(osu_path), keycount=keycount)


# --- reverse conversion: Malody .mc -> osu!mania .osu ----------------------
def _beat_value(beat: list[int]) -> float:
    return beat[0] + beat[1] / beat[2] if beat[2] else float(beat[0])


def _mc_time_entries(time_arr: list) -> list:
    """Return [(beat_value, ms_offset, bpm), ...] for each Malody time entry.

    ms_offset is the cumulative milliseconds from beat 0 to this entry, walking
    through each BPM segment.
    """
    entries = []
    ms = 0.0
    prev_beat = 0.0
    prev_bpm = None
    for t in time_arr:
        bv = _beat_value(t.get("beat", [0, 0, 1]))
        bpm = float(t.get("bpm", 120.0))
        if prev_bpm is not None:
            ms += (bv - prev_beat) * (60000.0 / prev_bpm)
        entries.append((bv, ms, bpm))
        prev_beat = bv
        prev_bpm = bpm
    return entries


def _mc_beat_to_ms(beat_val: float, entries: list) -> float:
    """Convert an absolute beat value to cumulative ms (from beat 0)."""
    if not entries:
        return 0.0
    for bv, ms, bpm in reversed(entries):
        if beat_val >= bv:
            return ms + (beat_val - bv) * (60000.0 / bpm)
    return 0.0


def mc_to_osu(chart: dict) -> tuple[str, str]:
    """Convert a Malody .mc chart object to osu!mania .osu text.

    Returns:
        (osu_text, audio_filename)
    """
    meta = chart.get("meta", {})
    keycount = int(meta.get("mode_ext", {}).get("column", KEYCOUNT) or KEYCOUNT)
    song = meta.get("song", {})
    title = song.get("title", "") or ""
    artist = song.get("artist", "") or ""
    creator = meta.get("creator", "") or "Mapperatorinator"
    version = meta.get("version", "") or f"{keycount}K"

    time_arr = [t for t in chart.get("time", []) or [] if float(t.get("bpm", 0) or 0) > 0]
    if not time_arr:
        # No usable BPM info: synthesize a default red line so the .osu is still valid.
        time_arr = [{"bpm": 120.0, "beat": [0, 0, 1]}]
    entries = _mc_time_entries(time_arr)

    # Song/audio declaration: a `note` entry with type != 0 and a `sound` field.
    audio_decl = None
    for n in chart.get("note", []):
        if n.get("type", 0) != 0 and "sound" in n:
            audio_decl = n
            break
    if audio_decl is None:
        audio_decl = chart.get("note", [])[-1] if chart.get("note") else {}
    song_offset = float(audio_decl.get("offset", 0.0) or 0.0)
    audio_filename = (audio_decl.get("sound", "") or "audio.mp3").strip() or "audio.mp3"

    # Timing points (uninherited): Malody beat 0 lines up with osu offset -song_offset.
    timing_lines = []
    for bv, ms, bpm in entries:
        offset_ms = int(round(-song_offset + ms))
        ms_per_beat = 60000.0 / bpm if bpm > 0 else 500.0
        timing_lines.append(f"{offset_ms},{ms_per_beat:.6f},4,2,0,100,1,0")

    # Hit objects.
    hit_lines = []
    for n in chart.get("note", []):
        if n.get("type", 0) != 0 and "sound" in n:
            continue  # audio declaration, not a note
        col = int(n.get("column", 0))
        x = int(512 * (2 * col + 1) / (2 * keycount))
        t = int(round(-song_offset + _mc_beat_to_ms(_beat_value(n["beat"]), entries)))
        if "endbeat" in n:
            end = int(round(-song_offset + _mc_beat_to_ms(_beat_value(n["endbeat"]), entries)))
            if t < 0 < end:
                t = 0  # A hold already pressed at audio start retains its real release.
            hit_lines.append(f"{x},192,{t},128,0,{end}:0:0:0:0:")
        else:
            hit_lines.append(f"{x},192,{t},1,0,0:0:0:0:")

    osu_text = (
        "osu file format v14\n\n"
        "[General]\n"
        f"AudioFilename: {audio_filename}\n"
        "AudioLeadIn: 0\n"
        "PreviewTime: -1\n"
        "Countdown: 0\n"
        "SampleSet: Soft\n"
        "StackLeniency: 0.7\n"
        "Mode: 3\n"
        "LetterboxInBreaks: 0\n"
        "WidescreenStoryboard: 0\n\n"
        "[Editor]\n"
        "DistanceSpacing: 1.0\n"
        "BeatDivisor: 4\n"
        "GridSize: 8\n"
        "TimelineZoom: 2.0\n\n"
        "[Metadata]\n"
        f"Title:{title}\n"
        f"TitleUnicode:{title}\n"
        f"Artist:{artist}\n"
        f"ArtistUnicode:{artist}\n"
        f"Creator:{creator}\n"
        f"Version:{version}\n"
        "Source:\n"
        "Tags:\n"
        "BeatmapID:0\n"
        "BeatmapSetID:-1\n\n"
        "[Difficulty]\n"
        "HPDrainRate:8\n"
        f"CircleSize:{keycount}\n"
        "OverallDifficulty:8\n"
        "ApproachRate:5\n"
        "SliderMultiplier:1.4\n"
        "SliderTickRate:1\n\n"
        "[Events]\n"
        "//Background and Video events\n\n"
        "[TimingPoints]\n"
        + "\n".join(timing_lines) +
        "\n\n[HitObjects]\n"
        + "\n".join(dict.fromkeys(hit_lines)) +
        "\n"
    )
    return osu_text, audio_filename


def mc_to_osu_file(mc_path: str | Path, output_path: str | Path) -> tuple[Path, str]:
    """Read a .mc file and write the equivalent .osu. Returns (osu_path, audio_filename)."""
    with open(mc_path, encoding="utf-8") as f:
        chart = json.load(f)
    osu_text, audio_filename = mc_to_osu(chart)
    output_path = Path(output_path)
    output_path.write_text(osu_text, encoding="utf-8")
    return output_path, audio_filename


def write_mc(chart: dict, output_path: str | Path) -> Path:
    output_path = Path(output_path)
    if output_path.suffix.lower() != ".mc":
        output_path = output_path.with_suffix(".mc")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(chart, ensure_ascii=False, indent=2), encoding="utf-8")
    return output_path


# --- packaging --------------------------------------------------------------
def package_mcz(osu_path: str | Path, audio_path: str | Path, output_path: str | Path) -> Path:
    """Package a .mc + audio into a .mcz (zip). Returns the .mcz path."""
    info = parse_osu(osu_path)
    chart = build_chart(info)
    audio_name = (info["audio"] or Path(audio_path).name).strip() or Path(audio_path).name
    mc_name = Path(osu_path).stem + ".mc"

    output_path = Path(output_path)
    if output_path.suffix.lower() != ".mcz":
        output_path = output_path.with_suffix(".mcz")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(output_path, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(mc_name, json.dumps(chart, ensure_ascii=False, indent=2))
        zf.write(str(audio_path), audio_name)
    return output_path


def package_osz(osu_path: str | Path, audio_path: str | Path, output_path: str | Path,
                background_path: str | Path | None = None) -> Path:
    """Package a .osu + audio (+ optional bg) into a .osz (zip). Returns the path."""
    output_path = Path(output_path)
    if output_path.suffix.lower() != ".osz":
        output_path = output_path.with_suffix(".osz")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(output_path, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.write(str(osu_path), Path(osu_path).name)
        zf.write(str(audio_path), Path(audio_path).name)
        if background_path and os.path.exists(background_path):
            zf.write(str(background_path), Path(background_path).name)
    return output_path

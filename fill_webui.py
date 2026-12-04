#!/usr/bin/env python
"""Browser WebUI for mania 4K hole-filling.

Flask app for filling mania 4K gaps with a focused lane-by-time review. The
model is loaded lazily and inference runs serially in a background thread;
stdout/stderr are captured per job for progress display.

Run:
    python fill_webui.py --port 5001
Then open http://127.0.0.1:5001/ in a browser.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from collections import deque
import gc
import io
import json
import math
import re
import secrets
import tempfile
import threading
import time
import traceback
import uuid
from pathlib import Path
from urllib.parse import urlsplit

import psutil

from flask import (Flask, Response, request, jsonify, send_file, send_from_directory, render_template,
                   stream_with_context)

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent / "core"))

import excepthook  # noqa: F401
from fill_holes import LOW_COMPUTE_PRECISIONS
from make_filled_visualizer import parse_timing_points
from training_control import TrainingControlError, TrainingController

REPO_ROOT = Path(__file__).resolve().parent

app = Flask(__name__)


@app.context_processor
def _asset_versions():
    def version(filename):
        try:
            return str((Path(app.static_folder) / filename).stat().st_mtime_ns)
        except OSError:
            return '0'
    try:
        styles = (Path(app.static_folder) / 'fill_webui.css').read_text(encoding='utf-8')
        styles = re.sub(r'^@charset[^;]*;', '', styles, count=1)
    except OSError:
        styles = ''
    return {'asset_version': version, 'workspace_styles': styles}

# --- shared state -----------------------------------------------------------
_model_lock = threading.Lock()
_model_state = {"loaded": False, "args": None, "model": None, "tokenizer": None, "checkpoint": None}

_inference_lock = threading.Lock()  # serialize inference jobs
_jobs: dict[str, dict] = {}
_jobs_lock = threading.Lock()
_jobs_changed = threading.Condition(_jobs_lock)
_JOB_EVENT_BUFFER_SIZE = 512
_workspace = None
_refinement_submission_lock = threading.Lock()
_service_instance_id = uuid.uuid4().hex
_service_restart_pending = threading.Event()
_service_runtime = None
_training_controller = TrainingController(REPO_ROOT)
_QUALITY_EVALUATION_GUARD = REPO_ROOT / '.tasks' / 'p7_quality_evaluation.json'


def _workspace_store():
    global _workspace
    from webui_workspace import WorkspaceStore
    if _workspace is None or _workspace.root != REPO_ROOT.resolve():
        _workspace = WorkspaceStore(REPO_ROOT)
    return _workspace


def _job_record(job):
    keys = ('status', 'params', 'progress', 'progress_version', 'preview_version',
            'preview', 'viz', 'viz_error', 'error', 'started', 'finished', 'log',
            'filled_path', 'mcz_path', 'osz_path', 'holes', 'duration', 'refinement_report')
    record = {key: deepcopy(job[key]) for key in keys if key in job}
    record['log'] = record.get('log', [])[-200:]
    return record


def _persist_job(job_id, force=False):
    with _jobs_lock:
        job = _jobs.get(job_id)
        if not job or not job.get('workspace_managed'):
            return
        now = time.monotonic()
        if (not force and job.get('_persist_status') == job.get('status')
                and now - job.get('_persist_at', 0) < 1):
            return
        job.update(_persist_status=job.get('status'), _persist_at=now)
        record = _job_record(job)
    try:
        _workspace_store().save_job(job_id, record, force=force)
    except OSError:
        app.logger.exception('Could not persist WebUI job %s', job_id)


def _restore_workspace_jobs():
    records = _workspace_store().load_jobs()
    records = dict(sorted(records.items(), key=lambda pair: pair[1].get('finished')
                          or pair[1].get('started') or 0))
    with _jobs_lock:
        for job_id, record in records.items():
            _jobs[job_id] = dict(record, workspace_managed=True, event_seq=0,
                                event_buffer=deque(maxlen=_JOB_EVENT_BUFFER_SIZE),
                                cancel_event=threading.Event())
    for job_id in records:
        _persist_job(job_id, force=True)
    return len(records)


def _refinement_history_locked(job_id):
    """Read the complete version tree from persisted jobs with the job lock held."""
    root = job_id
    ancestors = {root}
    while parent := _jobs[root].get('params', {}).get('parent_job_id'):
        if parent not in _jobs or parent in ancestors:
            break
        root = parent
        ancestors.add(root)

    children = {}
    for key, job in _jobs.items():
        parent = job.get('params', {}).get('parent_job_id')
        if parent:
            children.setdefault(parent, []).append(key)
    descendants = {root}
    pending = [root]
    while pending:
        for child in children.get(pending.pop(), ()):
            if child not in descendants:
                descendants.add(child)
                pending.append(child)

    def start_key(key):
        job = _jobs[key]
        return job.get('started') or job.get('finished') or float('inf'), key

    history = []
    for key in [root, *sorted(descendants - {root}, key=start_key)]:
        job = _jobs[key]
        params = job.get('params', {})
        path = job.get('filled_path')
        history.append(dict(job_id=key, parent_job_id=params.get('parent_job_id') if key != root else None,
                            status=job['status'], seed=params.get('seed'), regions=params.get('holes') or [],
                            edit_method=params.get('edit_method','regenerate'),
                            instruction=params.get('edit_instruction'),
                            available=bool(job['status'] in ('done', 'cancelled') and job.get('viz') and path and Path(path).is_file())))
    return history


def _result_payload(job_id, job):
    if not job.get('viz'):
        return None
    result = deepcopy(job['viz'])
    result.update(status='ok', job_id=job_id, filled_path=job.get('filled_path'),
                  seed=job.get('params', {}).get('seed'), audio_url=f'/api/audio/{job_id}',
                  parent_job_id=job.get('params', {}).get('parent_job_id'),
                  refinement_history=_refinement_history_locked(job_id),
                  refinement_report=job.get('refinement_report'),
                  download_url=f'/api/download/{job_id}')
    for kind in ('mcz', 'osz'):
        if job.get(f'{kind}_path'):
            result[f'{kind}_url'] = f'/api/download/{job_id}?kind={kind}'
    if job.get('filled_path') and Path(job['filled_path']).is_file():
        import hashlib
        result['source_sha256'] = hashlib.sha256(Path(job['filled_path']).read_bytes()).hexdigest()
    return result


def _same_origin_json():
    if not request.is_json:
        return False
    origin = request.headers.get('Origin')
    if not origin:
        return True
    try:
        parsed = urlsplit(origin)
    except ValueError:
        return False
    return parsed.scheme in ('http', 'https') and parsed.netloc.lower() == request.host.lower()


def _resolved_audio(params):
    audio = params.get('resolved_audio_path') or params.get('audio_path')
    source = Path(params['beatmap_path'])
    if not audio and source.is_file():
        match = re.search(r'(?mi)^\s*AudioFilename\s*:\s*(.*?)\s*$',
                          source.read_text(encoding='utf-8-sig'))
        if match:
            audio = source.parent / match[1].strip().strip('"')
    if audio and Path(audio).is_file():
        return str(Path(audio).resolve())
    return None


def _submit_fill_job(job_id, params, refinement_plan=None):
    audio = _resolved_audio(params)
    if audio:
        params['resolved_audio_path'] = audio
    initial_preview = None
    try:
        source = Path(params['beatmap_path'])
        notes = parse_hit_objects(source)
        holes = params.get('holes') or []
        duration = max([1000] + [int(n.get('end', n['t'])) for n in notes]
                       + [int(b) for _, b in holes])
        initial_preview = dict(orig_notes=notes, filled_notes=notes, holes=holes,
                               timing_points=parse_timing_points(source), duration=duration,
                               active_chunk=None, provisional=True)
    except (OSError, ValueError, IndexError):
        # The worker reports malformed input as a job error; queue state still restores.
        pass
    with _jobs_lock:
        if _service_restart_pending.is_set():
            raise TrainingControlError('服务正在重启，请重连后再生成。', 409)
        if any(j.get('status') in ('queued', 'running', 'cancelling', 'finalizing') for j in _jobs.values()):
            raise TrainingControlError('已有推理任务，请等待完成或停止当前任务。', 409)
        _jobs[job_id] = dict(status='queued', log=[], params=params,
            progress=dict(phase='queued', completed_chunks=0, total_chunks=None, percent=None),
            progress_version=0, preview_version=1 if initial_preview else 0,
            preview=initial_preview, event_seq=0,
            event_buffer=deque(maxlen=_JOB_EVENT_BUFFER_SIZE), cancel_event=threading.Event(),
            workspace_managed=True, refinement_plan=refinement_plan)
    _persist_job(job_id, force=True)
    thread = threading.Thread(target=_run_fill, args=(job_id, params), daemon=True)
    with _jobs_lock:
        _jobs[job_id]['thread'] = thread
    thread.start()
    return dict(status='success', job_id=job_id, seed=params['seed'],
                parent_job_id=params.get('parent_job_id'), regions=params.get('holes'))


def _quality_evaluation_guard() -> dict | None:
    """Protect the GPU while a frozen CLI evaluation owns it."""
    try:
        guard = json.loads(_QUALITY_EVALUATION_GUARD.read_text(encoding='utf-8-sig'))
        process = psutil.Process(int(guard['pid']))
        if abs(process.create_time() - float(guard['process_created_at'])) > 1:
            return None
        if process.is_running() and process.status() != psutil.STATUS_ZOMBIE:
            return guard
    except (OSError, ValueError, KeyError, TypeError, psutil.Error, json.JSONDecodeError):
        return None
    return None


def _training_status() -> dict:
    """Report training activity separately from an exclusive evaluation."""
    quality_evaluation = _quality_evaluation_guard()
    if quality_evaluation:
        return {
            "active": True,
            "message": (quality_evaluation.get('message') or
                        (f"P7/contract {quality_evaluation.get('stream_contract_version')} · "
                         f"step {quality_evaluation.get('checkpoint_step')} 质量评测进行中。")),
            "run_directory": quality_evaluation.get('output_directory'),
            "step": quality_evaluation.get('checkpoint_step'),
            "evaluation": quality_evaluation.get('experiment') != 'p11_training',
        }
    state_path = REPO_ROOT / ".tasks" / "active_training.json"
    try:
        # Windows PowerShell's UTF-8 Set-Content may include a BOM.
        state = json.loads(state_path.read_text(encoding="utf-8-sig"))
    except FileNotFoundError:
        return {"active": False, "message": "训练状态不可用"}
    except (OSError, json.JSONDecodeError):
        return {"active": True, "message": "训练状态暂不可读。"}

    if state.get("status") not in {"running", "starting", "pausing"}:
        return {"active": False, "message": "训练未运行"}

    run_dir = state.get("run_directory")
    run_name = Path(run_dir).name if run_dir else "当前训练任务"
    step = state.get("latest_verified_checkpoint_step")
    suffix = f" · 最近检查点 {step} step" if step is not None else ""
    return {
        "active": True,
        "message": f"训练进行中：{run_name}{suffix}。",
        "run_directory": run_dir,
        "step": step,
    }


def _checkpoint_catalog() -> list[dict]:
    """Find complete local FIM checkpoints without importing/loading torch."""
    candidates: set[Path] = set()
    preserved = REPO_ROOT / "preserved_checkpoints"
    if preserved.is_dir():
        candidates.update(p for p in preserved.iterdir() if p.is_dir())

    experimental = REPO_ROOT / "experimental_checkpoints"
    if experimental.is_dir():
        candidates.update(p for p in experimental.iterdir() if p.is_dir())

    logs = REPO_ROOT / "logs"
    if logs.is_dir():
        for marker in logs.glob("*/checkpoints/checkpoint_*/fim_model.marker"):
            candidates.add(marker.parent)
        candidates.update(p.parent for p in logs.glob("*/checkpoints/checkpoint_*/p6_manifest.json"))

    required = (
        "pytorch_model.bin", "optimizer.bin", "scheduler.bin",
        "custom_checkpoint_0.pkl", "fim_model.marker", "fim_train_config.yaml",
        "random_states_0.pkl",
    )
    result = []
    cache_path = REPO_ROOT / '.tasks' / 'p6_catalog_signatures_v1.json'
    try:
        cached = json.loads(cache_path.read_bytes())
    except (OSError, ValueError):
        cached = {}
    if not isinstance(cached, dict):
        cached = {}
    verified = {}
    for path in candidates:
        if (path/'local_pair_manifest.json').is_file():
            from local_pair_checkpoint import summary
            try:
                entry=summary(path)
                if entry['catalog_visible']:result.append(entry)
            except (OSError,ValueError,KeyError,TypeError):pass
            continue
        if (path / 'p6_manifest.json').is_file():
            try:
                from training_policy import p6_catalog_summary
                entry, signature = p6_catalog_summary(path, cached.get(str(path)))
                verified[str(path)] = signature
                result.append(entry)
            except (OSError, ValueError, KeyError, TypeError):
                pass
            continue
        if (path/'base_manifest.json').is_file():
            try:
                from training_policy import paired_adapter_summary
                result.append(paired_adapter_summary(path))
            except (OSError,ValueError,KeyError,TypeError):
                pass
            continue
        if not all((path / name).is_file() and (path / name).stat().st_size for name in required):
            continue
        try:
            marker = json.loads((path / "fim_model.marker").read_text(encoding="utf-8"))
            protocol_version = int(marker.get("protocol_version", 0))
            if protocol_version not in (3, 4, 5, 6, 7, 8, 9):
                continue
            if (protocol_version == 9
                    and (marker.get('initialization_mode') != 'random'
                         or marker.get('pretrained_weights') is not False)):
                continue
        except (OSError, ValueError, json.JSONDecodeError):
            continue
        migration_path = path / "history_migration.json"
        migration = {}
        if migration_path.is_file():
            try:
                migration = json.loads(migration_path.read_text(encoding="utf-8-sig"))
            except (OSError, json.JSONDecodeError):
                migration = {}
        history_trained = migration.get("trained_with_history")
        model_version = int(marker.get('model_version', protocol_version))
        if model_version == 10:
            import yaml
            try:
                saved_row = yaml.safe_load((path / 'fim_train_config.yaml').read_text(encoding='utf-8-sig'))['data']
                if (protocol_version != 5 or saved_row.get('fim_row_training_enabled') is not True
                        or saved_row.get('fim_generation_mode') != 'p10_row'
                        or int(marker.get('row_training_revision', 1)) != int(saved_row.get('fim_row_training_revision', 1))):
                    continue
            except (OSError, KeyError, TypeError, ValueError, yaml.YAMLError):
                continue
        if history_trained is None and protocol_version in (4, 5, 6, 7, 8, 9):
            # Protocol-4/5 checkpoints saved by training have learned HISTORY;
            # the one-time migration is the explicit untrained exception.
            history_trained = True
        is_experimental = path.parent == experimental
        stream_contract = int(marker.get('stream_contract_version', 1))
        if stream_contract not in (1, 2, 3):
            continue
        warning = None
        if history_trained is False:
            warning = "跨块 HISTORY 标记尚未训练；仅用于验证推理流程，不能评估补全质量。"
        elif is_experimental and (protocol_version >= 6 or model_version == 10):
            warning = "训练适配起点，尚未经此方案训练。"
        # Show the actual checkpoint step when its directory is named *_stepNNN;
        # otherwise retain the checkpoint label instead of guessing a step.
        match = re.search(r"step(\d+)$", path.name)
        step = marker.get('step', int(match.group(1)) if match else migration.get("step"))
        if protocol_version == 9 and (step is None or int(step) < 16000):
            warning = "P9 为随机初始化训练；尚未到首个 16000 步质量检查点。"
        result.append({
            "path": str(path.resolve()),
            "name": path.name,
            "step": step,
            "modified": path.stat().st_mtime,
            "bytes": (path / "pytorch_model.bin").stat().st_size,
            "source": (
                "实验检查点" if is_experimental else
                "保留检查点" if path.parent.name == "preserved_checkpoints" else
                path.parent.parent.name
            ),
            "protocol_version": protocol_version,
            "model_version": model_version,
            "row_training_revision": int(marker.get('row_training_revision', 1)),
            "native_context_revision": int(marker.get('native_context_revision', 0)),
            "style_context_revision": int(marker.get('style_context_revision', 0)),
            "anchor_context_revision": int(marker.get('anchor_context_revision',0)),
            "head_pattern_revision": int(marker.get('head_pattern_revision', 0)),
            "style_base_step": int(marker.get('style_base_step', 0)),
            "generation_mode": "p10_row" if model_version == 10 else "saved",
            "initialization_mode": marker.get('initialization_mode'),
            "stream_contract_version": stream_contract,
            "history_trained": history_trained,
            "warning": warning,
        })
    if verified != cached:
        from conditioning_prep.atomic_files import atomic_json
        try:
            atomic_json(cache_path, verified, timeout=.2)
        except OSError:
            pass  # Listing also works in a read-only workspace.
    from fill_p11 import checkpoint_catalog
    result.extend(checkpoint_catalog(REPO_ROOT))
    result.sort(key=lambda item: item["modified"], reverse=True)
    return result


def _validate_fim_checkpoint(checkpoint: str) -> tuple[Path | None, str | None]:
    path = Path(checkpoint).expanduser()
    if not path.is_absolute():
        path = (REPO_ROOT / path).resolve()
    if path.suffix.lower()=='.pt':
        try:
            from fill_p11 import validate_checkpoint
            return validate_checkpoint(path),None
        except (OSError,ValueError) as exc:
            return None,f'P11 检查点无效：{exc}'
    if not path.is_dir():
        return None, f"找不到检查点目录：{path}"
    if (path/'local_pair_manifest.json').is_file():
        from local_pair_checkpoint import read_package
        try:read_package(path)
        except (OSError,ValueError,KeyError,TypeError) as exc:return None,f'局部配对包无效：{exc}'
        return path,None
    if (path / 'p6_manifest.json').is_file():
        try:
            from osuT5.osuT5.native_completion.checkpoint import read_manifest
            read_manifest(path)
            return path, None
        except (OSError, ValueError, KeyError, TypeError) as exc:
            return None, f'P6 检查点无效：{exc}'
    if (path/'base_manifest.json').is_file():
        try:
            from training_policy import paired_adapter_summary
            paired_adapter_summary(path)
            return path,None
        except (OSError,ValueError,KeyError,TypeError) as exc:
            return None,f'全谱配对适配包无效：{exc}'
    required = (
        "pytorch_model.bin", "optimizer.bin", "scheduler.bin",
        "custom_checkpoint_0.pkl", "fim_model.marker", "fim_train_config.yaml",
        "random_states_0.pkl",
    )
    if not all((path / name).is_file() and (path / name).stat().st_size for name in required):
        return None, "所选目录不是完整的 FIM 检查点（训练状态文件不完整）"
    try:
        marker = json.loads((path / "fim_model.marker").read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError):
        return None, "无法读取检查点的 FIM 协议标记"
    if int(marker.get("protocol_version", 0)) not in (3, 4, 5, 6, 7, 8, 9):
        return None, "不支持此 FIM 检查点版本"
    if marker.get('style_context_revision'):
        import yaml
        try:
            from training_policy import resolve_training_policy
            style_data = yaml.safe_load((path / 'fim_train_config.yaml').read_text(encoding='utf-8-sig'))['data']
            policy = resolve_training_policy(style_data)
            if int(marker['style_context_revision']) != policy.get('style_context_revision', 0):
                raise ValueError('Style marker/config mismatch')
            if int(marker.get('anchor_context_revision',0))!=policy.get('anchor_context_revision',0):
                raise ValueError('Anchor marker/config mismatch')
            if int(marker.get('head_pattern_revision', 0)) != policy.get('head_pattern_revision', 0):
                raise ValueError('Head pattern marker/config mismatch')
        except (OSError, KeyError, ValueError, TypeError, yaml.YAMLError):
            return None, "风格分支检查点与配置不一致"
    if marker.get('model_version') == 10:
        import yaml
        try:
            row_data = yaml.safe_load((path / 'fim_train_config.yaml').read_text(encoding='utf-8-sig'))['data']
            if (int(marker['protocol_version']) != 5 or row_data.get('fim_row_training_enabled') is not True
                    or row_data.get('fim_generation_mode') != 'p10_row'
                    or int(marker.get('row_training_revision', 1)) != int(row_data.get('fim_row_training_revision', 1))):
                raise ValueError('P10 marker/config mismatch')
        except (OSError, KeyError, ValueError, TypeError, yaml.YAMLError):
            return None, "P10 检查点与逐行生成配置不一致"
    if (int(marker.get("protocol_version", 0)) == 9
            and (marker.get("initialization_mode") != "random"
                 or marker.get("pretrained_weights") is not False)):
        return None, "P9 检查点没有随机初始化来源标记"
    contract = int(marker.get('stream_contract_version', 1))
    if contract not in (1, 2, 3) or (contract >= 2 and int(marker['protocol_version']) not in (7, 8, 9)):
        return None, "检查点的生成规则版本无效"
    if contract >= 2:
        import yaml
        try:
            saved = yaml.safe_load((path / 'fim_train_config.yaml').read_text(encoding='utf-8-sig'))
            if int(saved['data'].get('fim_stream_contract_version', 1)) != contract:
                raise ValueError('marker/config mismatch')
            if int(marker['protocol_version']) == 9 and saved.get('initialization_mode') != 'random':
                raise ValueError('P9 initialization marker/config mismatch')
        except (OSError, ValueError, TypeError, KeyError, yaml.YAMLError):
            return None, "检查点标记与生成规则配置不一致"
    return path, None


# --- note parsing (same as make_filled_visualizer.py) ----------------------
def parse_hit_objects(path: Path, keycount: int = 4) -> list[dict]:
    notes = []
    in_hit = False
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.rstrip("\n").rstrip("\r")
            if line.startswith("[") and line.endswith("]"):
                in_hit = line[1:-1].lower() == "hitobjects"
                continue
            if not in_hit or not line.strip():
                continue
            p = line.split(",")
            if len(p) < 4:
                continue
            x = int(p[0]); t = int(p[2]); typ = int(p[3])
            c = max(0, min(keycount - 1, int(x / 512 * keycount)))
            if typ & 128:
                end = int(p[5].split(":")[0]) if len(p) >= 6 and ":" in p[5] else t
                notes.append({"t": t, "c": c, "end": end, "type": "hold"})
            else:
                notes.append({"t": t, "c": c, "type": "tap"})
    return sorted(notes, key=lambda n: n["t"])


class _LogWriter(io.TextIOBase):
    """Thread-safe stdout/stderr capture into a list of lines."""

    def __init__(self, sink: list[str], lock: threading.Lock):
        super().__init__()
        self._sink = sink
        self._lock = lock
        self._buf = ""

    def write(self, s):
        if not s:
            return 0
        self._buf += s
        while "\n" in self._buf:
            line, self._buf = self._buf.split("\n", 1)
            with self._lock:
                self._sink.append(line)
        return len(s)

    def flush(self):
        if self._buf:
            with self._lock:
                self._sink.append(self._buf)
            self._buf = ""


# --- model loading ----------------------------------------------------------
def _decoder_scale(value, checkpoint):
    try:
        scale = float(value)
    except (TypeError, ValueError, OverflowError):
        raise ValueError("解码器 LoRA 倍率需在 0 到 4 之间")
    if isinstance(value,bool) or not 0 <= scale <= 4:
        raise ValueError("解码器 LoRA 倍率需在 0 到 4 之间")
    if scale != 1:
        manifest = Path(checkpoint) / "p6_manifest.json"
        if not manifest.is_file() or not json.loads(manifest.read_text(encoding="utf8")).get("adaptation_config"):
            raise ValueError("此检查点没有解码器 LoRA")
    return scale


def _ensure_model(checkpoint: str, precision: str = "fp32", decoder_lora_scale=1.):
    with _model_lock:
        st = _model_state
        compute_mode = precision if precision in LOW_COMPUTE_PRECISIONS else None
        if (st["loaded"] and st["checkpoint"] == checkpoint
                and st.get("decoder_lora_scale", 1.) == decoder_lora_scale
                and getattr(st["model"], "inference_compute_precision", None) == compute_mode):
            return st["args"], st["model"], st["tokenizer"]
        print(f"[webui] loading model from {checkpoint}", flush=True)
        # Drop the previous architecture before allocating the new network.
        st.update(loaded=False,args=None,model=None,tokenizer=None,checkpoint=None)
        gc.collect()
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if Path(checkpoint).suffix.lower()=='.pt':
            from fill_p11 import load_model
            args,model,tokenizer=None,load_model(checkpoint),None
        else:
            from fill_holes import load_fill_model
            options = {"precision": precision} if compute_mode else {}
            if decoder_lora_scale != 1:
                options["decoder_lora_scale"] = decoder_lora_scale
            args, model, tokenizer = load_fill_model(checkpoint, **options)
        st.update(loaded=True, args=args, model=model, tokenizer=tokenizer, checkpoint=checkpoint,
                  decoder_lora_scale=decoder_lora_scale)
        print("[webui] model loaded", flush=True)
        return args, model, tokenizer


def _note_identity(note: dict) -> tuple[int, int]:
    return int(note["t"]), int(note["c"])


def _upsert_preview_notes(notes: list[dict], updates: list[dict]) -> list[dict]:
    by_identity = {_note_identity(note): note for note in notes}
    for note in updates:
        by_identity[_note_identity(note)] = dict(note)
    return sorted(by_identity.values(), key=lambda note: (note["t"], note["c"]))


def _append_job_event_locked(job: dict, kind: str, data: dict) -> None:
    job["event_seq"] = int(job.get("event_seq", 0)) + 1
    events = job.setdefault(
        "event_buffer", deque(maxlen=_JOB_EVENT_BUFFER_SIZE),
    )
    events.append({"id": job["event_seq"], "kind": kind, "data": data})
    _jobs_changed.notify_all()


def _store_job_progress(
        job_id: str,
        progress: dict,
        preview: dict | None = None,
        preview_delta: list[dict] | None = None,
) -> None:
    """Publish token progress and optional full or incremental preview atomically."""
    with _jobs_changed:
        job = _jobs.get(job_id)
        if job is None:
            return
        job["progress"] = {**job.get("progress", {}), **progress}
        if job.get("status") == "cancelling" and job["progress"].get("phase") not in {
            "cancelled", "error", "complete", "finalizing",
        }:
            job["progress"]["phase"] = "cancelling"
        job["progress_version"] = int(job.get("progress_version", 0)) + 1
        if preview is not None:
            job["preview"] = preview
            job["preview_version"] = int(job.get("preview_version", 0)) + 1
        elif preview_delta:
            current_preview = job.get("preview")
            if current_preview is not None:
                current_preview = dict(current_preview)
                current_preview["filled_notes"] = _upsert_preview_notes(
                    current_preview.get("filled_notes", []), preview_delta,
                )
                job["preview"] = current_preview
                job["preview_version"] = int(job.get("preview_version", 0)) + 1
        if job.get("preview") is not None and "active_chunk" in progress:
            job["preview"] = {
                **job["preview"], "active_chunk": progress["active_chunk"],
            }

        event_data = {
            "status": job.get("status"),
            "progress": dict(job["progress"]),
            "progress_version": job["progress_version"],
            "preview_version": int(job.get("preview_version", 0)),
        }
        if preview is not None:
            event_data["preview_reset"] = True
        if preview_delta:
            event_data["preview_delta"] = preview_delta
        if preview is not None and progress.get('generation_mode') in ('p11_whole_song','whole_sequence'):
            event_data['preview']=preview
        _append_job_event_locked(job, "update", event_data)
    _persist_job(job_id)


# --- inference worker -------------------------------------------------------
def _run_p11_fill(job_id: str, params: dict):
    from webui_repeat_fill import run_passes
    from fill_p11 import fill_beatmap
    mode='whole_sequence' if params.get('model_version') in (12,13) else 'p11_whole_song'
    job=_jobs[job_id]
    cancel=job['cancel_event']
    started=time.time()
    job.update(started=started)
    def progress(update):
        update=dict(update)
        notes=update.pop('preview_notes',None)
        holes=update.pop('holes',job.get('holes',[]))
        duration=update.pop('song_end_ms',job.get('duration',0))
        snapshot=None
        if notes is not None:
            job.update(holes=holes,duration=duration)
            snapshot=dict(orig_notes=original_notes,filled_notes=sorted(original_notes+notes,key=lambda n:(n['t'],n['c'])),
                          timing_points=timing,holes=holes,duration=duration,provisional=True,
                          generation_mode=mode,active_chunk=None)
        _store_job_progress(job_id,update,snapshot)
        if update.get('phase')=='refining':
            job['log'].append(f"P11 全曲生成 {update['round']}/{update['total_rounds']} · {update['generated_note_count']} notes")
    try:
        original_notes=parse_hit_objects(Path(params['beatmap_path']))
        timing=parse_timing_points(Path(params['beatmap_path']))
        with _inference_lock:
            if cancel.is_set():
                raise InterruptedError('P11 generation cancelled')
            training=_training_status()
            if training.get('evaluation'):
                raise RuntimeError(training['message'])
            with _jobs_lock:
                job['status']='running'
            progress(dict(phase='loading_model',generation_mode=mode,percent=None))
            _,model,_=_ensure_model(params['checkpoint'])
            training=_training_status()
            if training.get('evaluation'):
                raise RuntimeError(training['message'])
            filled,holes,duration,audio=run_passes(params,lambda p,cb:fill_beatmap(model,p,cb,cancel),
                progress,cancel,InterruptedError,original_notes)
            with _jobs_lock:
                if cancel.is_set():
                    raise InterruptedError('P11 generation cancelled')
                job['status']='finalizing'
            progress(dict(phase='finalizing',generation_mode=mode,percent=100))
            job.update(filled_path=filled,holes=holes,duration=duration)
            if filled and (params.get('export_mcz') or params.get('export_osz')):
                import malody_export
                if params.get('export_mcz'):
                    job['mcz_path']=str(malody_export.package_mcz(filled,audio,Path(filled).with_suffix('.mcz')))
                if params.get('export_osz'):
                    job['osz_path']=str(malody_export.package_osz(filled,audio,Path(filled).with_suffix('.osz')))
            job['viz']=dict(orig_notes=original_notes,filled_notes=parse_hit_objects(Path(filled)) if filled else original_notes,
                            timing_points=timing,holes=holes,duration=duration,title=Path(params['beatmap_path']).name,
                            generation_mode=mode)
            with _jobs_lock:
                job['status']='done' if filled else 'done_empty'
            progress(dict(phase='complete',generation_mode=mode,percent=100))
    except InterruptedError:
        with _jobs_lock:
            job['status']='cancelled'
        progress(dict(phase='cancelled',generation_mode=mode))
    except Exception as exc:
        with _jobs_lock:
            job.update(status='error',error=f'{exc}\n{traceback.format_exc()}')
        progress(dict(phase='error',generation_mode=mode))
    finally:
        with _jobs_lock:
            job['finished']=time.time()


def _materialize_cancelled_chart(params: dict, generated_notes: list[dict], holes: list | None) -> str | None:
    """Persist partial generated notes into a valid .osu so stopped jobs can be refined or continued."""
    source = Path(params["beatmap_path"])
    out_raw = params.get("output_file")
    if not source.is_file() or not out_raw:
        return None
    out = Path(out_raw)
    out.parent.mkdir(parents=True, exist_ok=True)
    candidate_lines = []
    for note in sorted(generated_notes, key=lambda n: (int(n["t"]), int(n["c"]))):
        c = int(note["c"])
        t = int(note["t"])
        if not (0 <= c <= 3) or t < 0:
            continue
        x = int(c * 512 / 4 + 64)
        if note.get("type") == "hold":
            end = int(note.get("end", t))
            if end <= t:
                continue
            candidate_lines.append(f"{x},192,{t},128,0,{end}:0:0:0:")
        else:
            candidate_lines.append(f"{x},192,{t},1,0,0:0:0:0:")
    use_holes = holes or params.get("holes") or []
    if candidate_lines and use_holes:
        from webui_refinement import build_refinement_plan, merge_refinement_text
        orig_notes = parse_hit_objects(source)
        duration = max(
            [1000]
            + [int(b) for _, b in use_holes]
            + [int(n.get("end", n["t"])) for n in orig_notes]
            + [int(n.get("end", n["t"])) for n in generated_notes],
        )
        plan = build_refinement_plan(source, use_holes, duration)
        header = "".join(plan.lines[:plan.hit_start])
        text, _ = merge_refinement_text(plan, header + "\n".join(candidate_lines) + "\n")
        out.write_bytes(text.encode("utf-8"))
        return str(out)
    out.write_bytes(source.read_bytes())
    return str(out)


def _run_fill(job_id: str, params: dict):
    from webui_repeat_fill import run_passes
    if params.get('model_version') in (11,12,13):
        return _run_p11_fill(job_id,params)
    from fill_holes import fill_beatmap_holes
    from osuT5.osuT5.inference.fim_generate import FIMGenerationCancelled

    job = _jobs[job_id]
    with _jobs_lock:
        cancellation_event = job.setdefault("cancel_event", threading.Event())
    log = []
    log_lock = threading.Lock()
    writer = _LogWriter(log, log_lock)

    # Publish the live log list onto the job so /api/status can stream progress.
    job["log"] = log
    with _jobs_lock:
        if not cancellation_event.is_set():
            job["status"] = "running"
        job["started"] = time.time()
    _store_job_progress(job_id, {
        "phase": "loading_model", "completed_chunks": 0,
        "total_chunks": None, "percent": None,
    })

    # Redirect Python-level stdout/stderr into the job log.
    import contextlib
    preview_snapshot = None
    known_holes = None
    generated_preview_by_key = {}

    try:
        if cancellation_event.is_set():
            raise FIMGenerationCancelled("FIM generation was stopped by the user")
        training = _training_status()
        if training.get("evaluation"):
            raise RuntimeError(training["message"])
        original_notes = parse_hit_objects(Path(params["beatmap_path"]))
        original_timing_points = parse_timing_points(Path(params["beatmap_path"]))
        original_duration = max(
            (note.get("end", note["t"]) for note in original_notes), default=0,
        )
        if cancellation_event.is_set():
            raise FIMGenerationCancelled("FIM generation was stopped by the user")
        precision = params.get("precision", "fp32")
        options = {"precision": precision} if precision in LOW_COMPUTE_PRECISIONS else {}
        if params.get("decoder_lora_scale", 1.) != 1:
            options["decoder_lora_scale"] = params["decoder_lora_scale"]
        args, model, tokenizer = _ensure_model(params["checkpoint"], **options)
        args = deepcopy(args)
        refinement_plan = job.get('refinement_plan')
        resolved_audio = _resolved_audio(params)
        if resolved_audio:
            params['resolved_audio_path'] = resolved_audio
        is_p6 = hasattr(model, 'p6_references')
        generation_mode = 'p6_native' if is_p6 else getattr(args.train.data, 'fim_generation_mode', 'saved')
        if params.get('edit_method') in ('lighten_triples','instruction'):
            generation_mode=params['edit_method']
        if cancellation_event.is_set():
            raise FIMGenerationCancelled("FIM generation was stopped by the user")
        _store_job_progress(job_id, {
            "phase": "preparing", "completed_chunks": 0,
            "total_chunks": None, "percent": None, "generation_mode": generation_mode,
            "precision": params.get('precision', 'fp32'),
            "generated_as_original": params.get('generated_as_original', False),
        })
        with _inference_lock:
            # Recheck after loading in case an exclusive evaluation began meanwhile.
            training = _training_status()
            if training.get("evaluation"):
                raise RuntimeError(training["message"])
            if cancellation_event.is_set():
                raise FIMGenerationCancelled("FIM generation was stopped by the user")
            if not is_p6 and not getattr(args.train.data, "fim_mode", False):
                raise RuntimeError("所选模型不是 FIM 补洞模型")
            args.train.data.fim_anchor_range_mode = params["anchor_range_mode"]

            def publish_progress(update):
                nonlocal preview_snapshot, known_holes, generated_preview_by_key
                update = dict(update)
                generated_notes = update.pop("preview_notes", None)
                preview_delta = update.pop("preview_delta", None)
                if refinement_plan is not None:
                    from webui_refinement import filter_refinement_preview
                    if generated_notes is not None:
                        generated_notes = filter_refinement_preview(refinement_plan, generated_notes)
                    if preview_delta:
                        preview_delta = filter_refinement_preview(refinement_plan, preview_delta)
                holes = update.pop("holes", None)
                if holes:
                    known_holes = holes
                song_end_ms = update.pop("song_end_ms", None)
                update['generation_mode'] = generation_mode
                progress_holes = holes or (preview_snapshot or {}).get('holes') or known_holes
                update['percent'] = _fill_progress_percent(update, progress_holes, generation_mode)

                if generated_notes is not None:
                    generated_preview_by_key = {
                        _note_identity(note): dict(note) for note in generated_notes
                    }
                if preview_delta:
                    for note in preview_delta:
                        generated_preview_by_key[_note_identity(note)] = dict(note)
                snapshot_update = None
                if generated_notes is not None or preview_delta:
                    preview_holes = holes
                    if preview_holes is None and preview_snapshot:
                        preview_holes = preview_snapshot["holes"]
                    preview_holes = preview_holes or []
                    duration = max(
                        original_duration,
                        int(round(song_end_ms or (preview_snapshot or {}).get("duration", 0))),
                    )
                    preview_snapshot = {
                        "orig_notes": original_notes,
                        "filled_notes": sorted(
                            original_notes + list(generated_preview_by_key.values()),
                            key=lambda note: (note["t"], note["c"]),
                        ),
                        "timing_points": original_timing_points,
                        "holes": preview_holes,
                        "duration": duration,
                        "active_chunk": update.get("active_chunk"),
                        "provisional": True,
                    }
                    if generated_notes is not None:
                        snapshot_update = preview_snapshot
                if update.get("phase") == "finalizing":
                    with _jobs_lock:
                        if job.get("status") in ("queued", "running"):
                            job["status"] = "finalizing"
                _store_job_progress(job_id, update, snapshot_update, preview_delta)

            def run_once(pass_params, callback):
                return fill_beatmap_holes(
                    args, model, tokenizer,
                    beatmap_path=pass_params["beatmap_path"],
                    audio_path=pass_params.get("resolved_audio_path") or pass_params.get("audio_path"),
                    output_file=pass_params.get("output_file"),
                    holes=pass_params.get("holes"),
                    gap_threshold=params.get("gap_threshold", 1500),
                    seed=pass_params.get("seed"),
                    temperature=params.get("temperature"),
                    top_p=params.get("top_p"),
                    progress_callback=callback,
                    cancellation_event=cancellation_event,
                    generation_mode="saved",
                    reference_cache=params.get('reference_cache', True),
                    precision=params.get('precision', 'fp32'),
                    generated_as_original=params.get('generated_as_original', False),
                    **({'style_references':params['style_references'],
                        'style_reference_mix':params.get('style_reference_mix',.5)} if params.get('style_references') else {}),
                    **({'refinement_context': refinement_plan} if refinement_plan is not None else {}),
                    **({'edit_method': params['edit_method']} if params.get('edit_method') in ('lighten_triples','instruction') else {}),
                    **({'edit_instruction': params['edit_instruction']} if params.get('edit_method')=='instruction' else {}),
                )
            with contextlib.redirect_stdout(writer), contextlib.redirect_stderr(writer):
                filled_path, holes_list = run_passes(params,run_once,publish_progress,cancellation_event,
                                                     FIMGenerationCancelled,original_notes)
        if cancellation_event.is_set():
            raise FIMGenerationCancelled("FIM generation was stopped before finalization")
        with _jobs_lock:
            if cancellation_event.is_set():
                raise FIMGenerationCancelled("FIM generation was stopped before finalization")
            job["status"] = "finalizing"
        _store_job_progress(job_id, {"phase": "finalizing", "active_chunk": None})
        job["filled_path"] = filled_path
        job["holes"] = holes_list
        if refinement_plan is not None:
            job['refinement_report'] = getattr(args, 'fim_refinement_report', None)
            if params.get('edit_method')=='instruction':
                # A generated replacement can happen to reproduce a key from the initial upload.
                excluded={tuple(k) for k in params.get('pattern_excluded_keys',())}
                for t,c,end in job['refinement_report']['added_objects']:
                    excluded.add((t,end,c,end>t))
                job['params']['pattern_excluded_keys']=sorted(excluded)

        # Optional packaging (mcz / osz).
        if filled_path and (params.get("export_mcz") or params.get("export_osz")):
            import malody_export

            audio = params.get("resolved_audio_path") or params.get("audio_path") or malody_export.resolve_audio(filled_path)
            if not audio:
                print("[webui] WARNING: audio not found; skipping packaging.", flush=True)
            else:
                base = Path(filled_path).with_suffix("")
                if params.get("export_mcz"):
                    job["mcz_path"] = str(malody_export.package_mcz(filled_path, audio, base.with_suffix(".mcz")))
                if params.get("export_osz"):
                    job["osz_path"] = str(malody_export.package_osz(filled_path, audio, base.with_suffix(".osz")))
    except FIMGenerationCancelled:
        partial_holes = known_holes or (preview_snapshot or {}).get("holes") or params.get("holes") or []
        try:
            partial_path = _materialize_cancelled_chart(
                params, list(generated_preview_by_key.values()), partial_holes,
            )
        except Exception as exc:
            partial_path = None
            app.logger.warning("Could not materialize partial chart on cancel for %s: %s", job_id, exc)
        if partial_path:
            job["filled_path"] = partial_path
            job["holes"] = partial_holes
            if params.get("export_mcz") or params.get("export_osz"):
                try:
                    import malody_export
                    audio = params.get("resolved_audio_path") or params.get("audio_path") or malody_export.resolve_audio(partial_path)
                    if audio:
                        base = Path(partial_path).with_suffix("")
                        if params.get("export_mcz"):
                            job["mcz_path"] = str(malody_export.package_mcz(partial_path, audio, base.with_suffix(".mcz")))
                        if params.get("export_osz"):
                            job["osz_path"] = str(malody_export.package_osz(partial_path, audio, base.with_suffix(".osz")))
                except Exception:
                    app.logger.exception("Partial export failed for cancelled job %s", job_id)
        with _jobs_lock:
            job["status"] = "cancelled"
    except Exception as e:
        with _jobs_lock:
            job["status"] = "error"
            job["error"] = f"{e}\n{traceback.format_exc()}"
        _store_job_progress(job_id, {"phase": "error", "active_chunk": None})

    # Finish parsing the preview before advertising the job as complete or cancelled.
    if job.get("filled_path") and job.get("status") in ("finalizing", "cancelled"):
        try:
            filled_path = Path(job["filled_path"])
            orig_path = Path(params["beatmap_path"])
            filled_notes = parse_hit_objects(filled_path)
            orig_notes = parse_hit_objects(orig_path)
            holes = job["holes"] or []
            duration = max(
                [n.get("end", n["t"]) for n in filled_notes] + [n.get("end", n["t"]) for n in orig_notes],
                default=0,
            )
            job["viz"] = {
                "orig_notes": orig_notes,
                "filled_notes": filled_notes,
                "timing_points": parse_timing_points(orig_path),
                "holes": holes,
                "duration": duration,
                "title": orig_path.name,
            }
        except Exception as e:
            job["viz_error"] = str(e)

    with _jobs_lock:
        if job.get("status") == "finalizing":
            job["status"] = "done" if job.get("filled_path") else "done_empty"
        job["finished"] = time.time()
        terminal_status = job.get("status")
    if terminal_status in ("done", "done_empty"):
        _store_job_progress(job_id, {"phase": "complete", "percent": 100.0})
    elif terminal_status == "cancelled":
        _store_job_progress(job_id, {"phase": "cancelled", "active_chunk": None})

    # Trim log in-place to bound memory (keeps live-reference identity).
    if len(log) > 2000:
        del log[:-2000]
    job["log"] = log
    _persist_job(job_id, force=True)


def _fill_progress_percent(update: dict, holes: list | None, generation_mode: str) -> float | None:
    """Measure P10 / P6 progress by confirmed music time, independently of token counts."""
    phase = update.get('phase')
    if phase == 'complete':
        return 100.0
    if generation_mode in ('p10_row', 'p6_native') and holes:
        if phase in ('loading_model', 'preparing', 'preparing_references', 'references_ready', 'generating'):
            return None
        durations = [max(0, end-start) for start, end in holes]
        duration = sum(durations)
        if duration <= 0:
            return None
        if update.get('tail_repair'):
            return 99.0
        completed = int(update.get('completed_chunks', 0))
        if phase == 'hole_complete':
            completed = max(completed, int(update.get('current_hole', 0)))
            elapsed = sum(durations[:completed])
        elif phase == 'finalizing' or completed >= len(holes):
            elapsed = duration
        else:
            index = max(0, min(len(holes)-1, int(update.get('current_hole') or 1)-1))
            start, end = holes[index]
            cursors = [float(v) for v in (update.get('current_time_ms'), update.get('frame_start_ms'))
                       if v is not None]
            cursor = max(cursors) if cursors else float(start)
            elapsed = sum(durations[:index]) + max(0.0, min(float(end - start), cursor - start))
        return round(100 * max(0.0, min(float(duration), elapsed)) / duration, 1)
    total = update.get('total_chunks')
    if total:
        fraction = 0.0
        if phase == 'token':
            fraction = min(1.0, int(update.get('chunk_token_index', 0)) /
                           max(1, int(update.get('chunk_token_limit', 1))))
        return round(100 * (update.get('completed_chunks', 0) + fraction) / total, 1)
    return None


# --- routes -----------------------------------------------------------------
@app.route("/")
@app.route("/studio")
def studio_page():
    """Single-page studio UI (default entry)."""
    return send_from_directory(Path(app.static_folder) / "studio", "index.html", max_age=0)


# Audio of inspected (not yet submitted) sources, addressed by an opaque token so
# the LAN-facing service never serves arbitrary client-supplied paths.
_inspected_audio: dict[str, str] = {}
_inspected_audio_lock = threading.Lock()
_AUDIO_SUFFIXES = {".mp3", ".ogg", ".wav", ".flac", ".m4a", ".opus", ".aac"}


def _osu_metadata(path: Path) -> dict:
    wanted = {"general": {"AudioFilename", "PreviewTime"},
              "metadata": {"Title", "TitleUnicode", "Artist", "ArtistUnicode", "Creator", "Version", "Source"},
              "difficulty": {"CircleSize", "OverallDifficulty", "HPDrainRate"}}
    meta, section = {}, None
    with open(path, encoding="utf-8-sig", errors="replace") as source:
        for line in source:
            raw = line.strip()
            if raw.startswith("[") and raw.endswith("]"):
                section = raw[1:-1].lower()
                if section == "hitobjects":
                    break
                continue
            if section in wanted and ":" in raw:
                key, value = raw.split(":", 1)
                if key.strip() in wanted[section]:
                    meta[key.strip()] = value.strip()
    return meta


@app.route("/api/inspect", methods=["POST"])
def api_inspect():
    """Parse a local source chart for preview without starting inference."""
    if not _same_origin_json():
        return jsonify(message="仅允许同源 JSON 请求。"), 403
    body = request.get_json(silent=True) or {}
    beatmap_path = (body.get("beatmap_path") or "").strip().strip('"')
    audio_override = (body.get("audio_path") or "").strip().strip('"') or None
    if not beatmap_path or not Path(beatmap_path).is_file():
        return jsonify(message=f"找不到谱面文件：{beatmap_path or '（空）'}"), 400
    source = Path(beatmap_path)
    try:
        if source.suffix.lower() in {".osz", ".mcz", ".zip"}:
            import beatmap_io
            extracted = beatmap_io.extract_beatmap(source, audio_override=audio_override)
            source = Path(extracted["osu_path"])
            audio_override = audio_override or extracted.get("audio_path")
        notes = parse_hit_objects(source)
        timing = parse_timing_points(source)
        meta = _osu_metadata(source)
        audio = _resolved_audio({"beatmap_path": str(source), "audio_path": audio_override})
    except Exception as exc:  # malformed archives/charts are reported to the page
        return jsonify(message=f"谱面解析失败：{exc}"), 400
    audio_url = None
    if audio and Path(audio).suffix.lower() in _AUDIO_SUFFIXES:
        token = secrets.token_urlsafe(18)
        with _inspected_audio_lock:
            if len(_inspected_audio) >= 64:
                _inspected_audio.pop(next(iter(_inspected_audio)))
            _inspected_audio[token] = audio
        audio_url = f"/api/source-audio/{token}"
    return jsonify(status="success", osu_path=str(source.resolve()), audio_path=audio, audio_url=audio_url,
                   notes=notes, timing_points=timing, metadata=meta, note_count=len(notes),
                   duration=max((n.get("end", n["t"]) for n in notes), default=0))


@app.route("/api/source-audio/<token>")
def api_source_audio(token):
    with _inspected_audio_lock:
        path = _inspected_audio.get(token)
    if not path or not Path(path).is_file():
        return jsonify(message="音频已失效，请重新载入谱面。"), 404
    return send_file(path, conditional=True)


def _prepare_model_for_training() -> None:
    """Release idle inference weights before launching the GPU trainer."""
    _unload_idle_model()


def _unload_idle_model() -> bool:
    """Drop cached weights while excluding job submission and inference."""
    with _jobs_lock:
        busy = [job for job in _jobs.values()
                if job.get("status") in ("queued", "running", "cancelling", "finalizing")]
        if busy:
            raise TrainingControlError("推理任务仍在运行，请先等待或停止推理。")
        if not _inference_lock.acquire(blocking=False):
            raise TrainingControlError("推理仍在使用模型，请稍后重试。")
        try:
            with _model_lock:
                loaded = bool(_model_state.get("loaded"))
                _model_state.update(
                    loaded=False, args=None, model=None, tokenizer=None, checkpoint=None,
                )
                if loaded:
                    gc.collect()
                    import torch
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                return loaded
        finally:
            _inference_lock.release()


@app.route("/api/model/unload", methods=["POST"])
def api_model_unload():
    if not _same_origin_json():
        return jsonify({"status": "error", "message": "仅允许同源 JSON 请求"}), 403
    try:
        unloaded = _unload_idle_model()
    except TrainingControlError as exc:
        return jsonify({"status": "error", "message": str(exc)}), exc.status_code
    except Exception:
        app.logger.exception("Failed to release inference CUDA cache")
        return jsonify({"status": "error", "message": "模型缓存释放失败，请检查服务日志"}), 500
    return jsonify({"status": "success", "model_loaded": False, "unloaded": unloaded,
                    "message": "模型已卸载，下次推理时自动加载。" if unloaded else "当前没有已加载的模型。"})


def _local_control_request() -> bool:
    if request.remote_addr not in {"127.0.0.1", "::1", "::ffff:127.0.0.1"}:
        return False
    if not request.is_json:
        return False
    origin = request.headers.get("Origin")
    if not origin:
        return True
    try:
        parsed = urlsplit(origin)
    except ValueError:
        return False
    return parsed.scheme in {"http", "https"} and parsed.netloc.lower() == request.host.lower()


@app.route("/api/training/status")
def api_training_status():
    try:
        status = _training_controller.status()
    except TrainingControlError as exc:
        return jsonify({"state": "error", "message": str(exc)}), exc.status_code
    with _jobs_lock:
        inference_busy = any(
            job.get("status") in ("queued", "running", "cancelling", "finalizing")
            for job in _jobs.values()
        )
    status["inference_busy"] = inference_busy
    status["model_loaded"] = bool(_model_state.get("loaded"))
    quality_evaluation = _quality_evaluation_guard()
    if quality_evaluation:
        status.update(
            state="paused", message=_training_status()['message'],
            can_pause=False, can_resume=False, evaluation_active=True,
            evaluation_checkpoint_step=quality_evaluation.get('checkpoint_step'),
        )
    if inference_busy:
        status["can_resume"] = False
        status["resume_blocked_reason"] = "推理任务仍在运行"
    return jsonify(status)


@app.route("/api/training/logs")
def api_training_logs():
    raw_cursor = request.args.get("cursor")
    try:
        cursor = None if raw_cursor in (None, "") else int(raw_cursor)
    except (TypeError, ValueError):
        return jsonify({"status": "error", "message": "日志游标格式无效"}), 400
    try:
        return jsonify(_training_controller.tail_logs(cursor=cursor))
    except TrainingControlError as exc:
        return jsonify({"status": "error", "message": str(exc)}), exc.status_code


@app.route("/api/training/pause", methods=["POST"])
def api_training_pause():
    if not _local_control_request():
        return jsonify({"status": "error", "message": "仅允许本机同源控制请求"}), 403
    try:
        return jsonify(_training_controller.pause())
    except TrainingControlError as exc:
        return jsonify({"status": "error", "message": str(exc)}), exc.status_code


@app.route("/api/training/resume", methods=["POST"])
def api_training_resume():
    if not _local_control_request():
        return jsonify({"status": "error", "message": "仅允许本机同源控制请求"}), 403
    if _quality_evaluation_guard():
        return jsonify({"status": "error", "message": "P7 质量评测正在使用 GPU，请在评测完成后续训。"}), 409
    try:
        result = _training_controller.resume(prepare_for_training=_prepare_model_for_training)
        return jsonify(result), 202
    except TrainingControlError as exc:
        return jsonify({"status": "error", "message": str(exc)}), exc.status_code


@app.route("/api/health")
def api_health():
    training = _training_status()
    with _jobs_lock:
        running = sum(
            job.get("status") in ("queued", "running", "cancelling", "finalizing")
            for job in _jobs.values()
        )
    return jsonify({
        "training": training,
        "inference_busy": running > 0,
        "queued_or_running": running,
        "model_loaded": _model_state["loaded"],
        "instance_id": _service_instance_id,
        "restarting": _service_restart_pending.is_set(),
    })


@app.route("/api/service/restart", methods=["POST"])
def api_service_restart():
    if not _same_origin_json():
        return jsonify(message="仅允许同源 JSON 请求"), 403
    if not _service_runtime:
        return jsonify(message="此启动方式不支持重启，请使用独立 WebUI 服务"), 409
    with _jobs_lock:
        if _service_restart_pending.is_set():
            return jsonify(restarting=True, instance_id=_service_instance_id), 202
        if any(job.get("status") in ("queued", "running", "cancelling", "finalizing") for job in _jobs.values()):
            return jsonify(message="推理仍在运行，请先停止或等待完成。"), 409
        if not _inference_lock.acquire(blocking=False):
            return jsonify(message="推理仍在使用模型，请稍后重试。"), 409
        try:
            _service_restart_pending.set()
            from webui_service_control import launch_restart
            launch_restart(_service_runtime["host"], _service_runtime["port"], _service_instance_id)
        except Exception:
            _service_restart_pending.clear()
            app.logger.exception("Could not launch WebUI restart helper")
            return jsonify(message="无法启动重启进程，请查看服务日志。"), 500
        finally:
            _inference_lock.release()
    return jsonify(restarting=True, instance_id=_service_instance_id), 202


@app.route("/api/checkpoints")
def api_checkpoints():
    catalog = _checkpoint_catalog()
    checkpoints = [item for item in catalog if not item.get('local_pair_revision')]
    # A fresh 15700 branch must take precedence over older 16500 experiments.
    recommended = None
    try:
        active = json.loads((REPO_ROOT / '.tasks/active_training.json').read_text(encoding='utf-8-sig'))
        if active.get('architecture_id') == 'p6_frozen_native_v1' and active.get('run_directory'):
            current_run = Path(active['run_directory']).resolve()
            recommended = next((c for c in checkpoints if c.get('architecture_id') == 'p6_frozen_native_v1'
                                and Path(c['path']).parent.parent == current_run), None)
        elif active.get('training_recipe') in ('v32_fim_p5_resume', 'v32_fim_p5_style'):
            selected = active.get('latest_verified_checkpoint') or active.get('resume_checkpoint')
            recommended = next((c for c in checkpoints if c['path'] == selected), None)
    except (OSError, ValueError, KeyError):
        pass
    p11=[item for item in checkpoints if item.get('model_version') in (11,12,13) and not item.get('diagnostic')]
    if p11 and recommended is None:
        for status_file in ('p5_continuous_training.json','whole_sequence_training.json','p11_coarse10_training.json','p11_training.json'):
            try:
                state=json.loads((REPO_ROOT/'.tasks'/status_file).read_text(encoding='utf-8-sig'))
                active_run=Path(state['run_directory']).resolve()
                recommended=next((item for item in p11 if Path(item['path']).parent.parent==active_run),None)
            except (OSError,ValueError,KeyError,TypeError):
                pass
            if recommended is not None:
                break
        recommended=recommended or p11[0]
    try:
        state = json.loads((REPO_ROOT / '.tasks/active_training.json').read_text(encoding='utf-8-sig'))
        active_run = Path(state['run_directory']).resolve()
        recorded = Path(state.get('latest_verified_checkpoint') or state['resume_checkpoint']).resolve()
        recommended = recommended or next((item for item in checkpoints if Path(item['path']).parent.parent == active_run), None)
        if recommended is None:
            recommended = next((item for item in checkpoints if Path(item['path']) == recorded), None)
    except (OSError, ValueError, KeyError, TypeError):
        pass
    if (recommended is not None and recommended.get('protocol_version') == 9
            and (recommended.get('step') is None or int(recommended['step']) < 16000)):
        recommended = None
    if recommended is None:
        recommended = next((item for item in checkpoints
                            if item.get('architecture_id') == 'p6_frozen_native_v1'
                            and item.get('name') == 'v1'), None)
    if recommended is None:
        recommended = next((item for item in checkpoints
                            if item.get('architecture_id') == 'p6_frozen_native_v1'), None)
    if recommended is None:
        recommended = next((item for item in checkpoints
                            if item.get('protocol_version') == 9
                            and item.get('stream_contract_version', 1) >= 2
                            and item.get('step') is not None and int(item['step']) >= 16000), None)
    if recommended is None:
        recommended = next((item for protocol in (8, 7) for item in checkpoints
                            if item.get('protocol_version') == protocol
                            and item.get('stream_contract_version', 1) >= 2), None)
    if recommended is None:
        recommended = next((item for protocol in (9, 8, 7, 6, 5) for item in checkpoints
                            if item.get('protocol_version') == protocol and item.get('history_trained')), None)
    if recommended is None:
        recommended = next(
            (item for item in checkpoints if item.get("protocol_version") == 4 and item.get("history_trained")),
            None,
        )
    if recommended is None:
        recommended = next((item for item in checkpoints if item.get("history_trained") is False), None)
    if recommended is None and checkpoints:
        recommended = checkpoints[0]
    return jsonify({
        "checkpoints": catalog,
        "recommended": recommended["path"] if recommended else None,
        "training": _training_status(),
    })


@app.route('/api/workspace')
def api_workspace():
    try:
        state = _workspace_store().snapshot(request.args.get('client_id', 'default'))
    except ValueError as exc:
        return jsonify(message=str(exc)), 400
    job_id = request.args.get('job_id') or state.get('active_job_id') or state.get('last_completed_job_id')
    if not job_id and state['recent_job_summaries']:
        job_id = state['recent_job_summaries'][0]['job_id']
    with _jobs_lock:
        job = _jobs.get(job_id)
        state['job'] = dict(job_id=job_id, **_job_record(job)) if job else None
        if job:
            state['job']['result'] = _result_payload(job_id, job)
            state['job']['audio_url'] = f'/api/audio/{job_id}'
            if not state['job']['result'] and job.get('params', {}).get('parent_job_id'):
                state['job']['refinement_history'] = _refinement_history_locked(job_id)
    addresses = []
    import socket
    for entries in psutil.net_if_addrs().values():
        for entry in entries:
            if entry.family == socket.AF_INET and not entry.address.startswith(('127.', '169.254.')):
                addresses.append(f'http://{entry.address}:5001/')
    preferred = []
    try:
        service = json.loads((REPO_ROOT / '.tasks/webui_service.json').read_text(encoding='utf-8-sig'))
        preferred = [url for url in service.get('lan_urls', []) if url in addresses
                     and re.match(r'^http://(?:10\.|192\.168\.|172\.(?:1[6-9]|2\d|3[01])\.)', url)]
    except (OSError, ValueError):
        pass
    state['lan_urls'] = list(dict.fromkeys(preferred + sorted(set(addresses))))
    return jsonify(state)


@app.route('/api/workspace/events')
def api_workspace_events():
    store = _workspace_store()
    def events():
        revision = -1
        while True:
            with store.changed:
                if store.data['revision'] == revision:
                    store.changed.wait(timeout=15)
                current = store.data['revision']
            if current == revision:
                yield ': keepalive\n\n'
            else:
                revision = current
                yield _sse_frame('workspace', revision, dict(revision=revision))
    return Response(stream_with_context(events()), mimetype='text/event-stream',
                    headers={'Cache-Control': 'no-cache', 'X-Accel-Buffering': 'no'})


@app.route('/api/workspace/view', methods=['POST'])
def api_workspace_view():
    if not _same_origin_json():
        return jsonify(message='仅允许同源 JSON 请求。'), 403
    body = request.get_json(silent=True) or {}
    try:
        _workspace_store().save_view(body.get('client_id'), body.get('view', {}))
        if 'draft_form' in body:
            _workspace_store().save_draft(body['draft_form'])
    except (ValueError, TypeError) as exc:
        return jsonify(message=str(exc)), 400
    return jsonify(status='ok')


@app.route('/api/workspace/editor', methods=['PATCH'])
def api_workspace_editor():
    if not _same_origin_json():
        return jsonify(message='仅允许同源 JSON 请求。'), 403
    from webui_refinement import normalize_regions
    from webui_workspace import WorkspaceConflict
    body = request.get_json(silent=True) or {}
    with _jobs_lock:
        job = _jobs.get(body.get('job_id'))
        if not job or job.get('status') not in ('done', 'done_empty', 'cancelled'):
            return jsonify(message='只能选择已完成结果的微调区域。'), 409
        duration = (job.get('viz') or {}).get('duration', 0)
    try:
        raw = body.get('regions', [])
        if not isinstance(raw, list) or len(raw) > 128:
            raise ValueError('最多选择128个微调区域。')
        regions = [list(r) for r in normalize_regions(raw, duration)] if raw else []
        pending = body.get('pendingStart')
        if pending is not None and (isinstance(pending, bool) or not isinstance(pending, (int, float))
                                    or not math.isfinite(pending) or not 0 <= pending <= duration):
            raise ValueError('选区起点无效。')
        result = _workspace_store().save_editor(body['job_id'], regions, pending, body.get('revision'))
    except WorkspaceConflict as exc:
        return jsonify(message=str(exc)), 409
    except (ValueError, TypeError) as exc:
        return jsonify(message=str(exc)), 400
    return jsonify(result)


@app.route('/api/audio/<job_id>')
def api_audio(job_id):
    with _jobs_lock:
        job = _jobs.get(job_id)
        params = dict(job.get('params', {})) if job else None
    if params is None:
        return jsonify(message='找不到此任务。'), 404
    try:
        path = _resolved_audio(params)
    except (OSError, ValueError):
        path = None
    if not path:
        return jsonify(message='此任务没有可播放的音频。'), 404
    return send_file(path, conditional=True)


@app.route('/api/refine', methods=['POST'])
def api_refine():
    if not _same_origin_json():
        return jsonify(message='仅允许同源 JSON 请求。'), 403
    with _refinement_submission_lock:
        return _start_refinement(request.get_json(silent=True) or {})


def _style_reference_options(body, checkpoint, fallback=None):
    from style_references import normalize_style_references
    fallback = fallback or {}
    references, mix = normalize_style_references(body.get('style_references',fallback.get('style_references',[])),
        body.get('style_reference_mix',fallback.get('style_reference_mix',.5)))
    if references:
        marker_path = Path(checkpoint) / 'fim_model.marker'
        marker = json.loads(marker_path.read_text(encoding='utf-8-sig')) if marker_path.is_file() else {}
        if marker.get('style_context_revision') != 1:
            raise ValueError('额外参考需要选择P5 + 风格头 r1检查点。')
    return dict(style_references=references,style_reference_mix=mix)


def _start_refinement(body):
    import hashlib
    from dataclasses import replace
    from webui_refinement import build_refinement_plan, materialize_refinement_input, original_pattern_keys
    training = _training_status()
    if training.get('evaluation'):
        return jsonify(message=training['message']), 409
    request_id = body.get('request_id')
    if not isinstance(request_id, str) or not re.fullmatch(r'[A-Za-z0-9_-]{1,80}', request_id):
        return jsonify(message='微调请求标识无效。'), 400
    with _jobs_lock:
        duplicate = next(((key, j) for key, j in _jobs.items()
                          if j.get('params', {}).get('request_id') == request_id), None)
        if duplicate:
            key, existing = duplicate
            return jsonify(status='success', job_id=key, seed=existing['params']['seed'],
                           parent_job_id=existing['params'].get('parent_job_id')), 202
        parent = _jobs.get(body.get('parent_job_id'))
        if not parent:
            return jsonify(message='找不到原结果，请重新载入。'), 404
        if parent.get('status') not in ('done', 'cancelled') or not parent.get('filled_path'):
            return jsonify(message='请先等待谱面生成完成或停止后再微调。'), 409
        if any(j.get('status') in ('queued', 'running', 'cancelling', 'finalizing') for j in _jobs.values()):
            return jsonify(message='推理仍在运行，请等待或停止当前任务。'), 409
        parent = _job_record(parent)
    source = Path(parent['filled_path'])
    if not source.is_file():
        return jsonify(message='原结果文件已不存在。'), 404
    actual_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    if body.get('base_source_hash') != actual_hash:
        return jsonify(message='结果版本已改变，请重新载入后选择。'), 409
    params = dict(parent['params'])
    params.pop("extra_fill_passes",None)
    instruction = body.get('instruction')
    edit_method = body.get('edit_method','instruction' if instruction is not None else 'regenerate')
    if edit_method not in ('regenerate','lighten_triples','instruction'):
        return jsonify(message='未知的选区编辑方式。'), 400
    if edit_method=='instruction':
        from conditioning_prep.instruction_score import checked_instruction
        try:
            instruction=checked_instruction(instruction)
        except ValueError as exc:
            return jsonify(message=str(exc)), 400
    elif instruction is not None:
        return jsonify(message='本次编辑要求需要使用文字编辑模式。'), 400
    checkpoint_name = body.get('checkpoint') or params['checkpoint']
    if edit_method!='regenerate':
        from osuT5.osuT5.native_completion.chord_editor import DEFAULT_BASE, DEFAULT_HEAD
        weights=DEFAULT_HEAD
        if edit_method=='instruction':
            from osuT5.osuT5.native_completion.instruction_editor import WEIGHTS
            weights=WEIGHTS
        if not weights.is_file() or (edit_method=='instruction' and not weights.with_name('model.json').is_file()):
            return jsonify(message='选区编辑模型尚未就绪。'), 409
        checkpoint_name = DEFAULT_BASE
    checkpoint, error = _validate_fim_checkpoint(str(checkpoint_name))
    if error or checkpoint.suffix == '.pt':
        return jsonify(message=error or '此实验模型尚不支持区域微调。'), 400
    is_p6 = (checkpoint / 'p6_manifest.json').is_file()
    marker = {} if is_p6 else json.loads((checkpoint / 'fim_model.marker').read_text(encoding='utf-8-sig'))
    if not is_p6 and (marker.get('protocol_version') != 5 or marker.get('model_version', 5) != 5):
        return jsonify(message='区域微调支持原 P5 与冻结原版 P6。'), 400
    try:
        duration = max((parent.get('viz') or {}).get('duration', 0),
                       max((n.get('end', n['t']) for n in (parent.get('viz') or {}).get('filled_notes', [])), default=0))
        plan = build_refinement_plan(source, body.get('regions'), duration)
        origin = params.get('pattern_origin')
        edited = list(params.get('pattern_edited_regions') or ())
        if not params.get('parent_job_id'):
            origin = params.get('beatmap_path')
            edited = list((parent.get('viz') or {}).get('holes') or params.get('holes') or ())
        if (is_p6 or marker.get('head_pattern_revision') or marker.get('local_pair_revision')) and origin and Path(origin).is_file():
            excluded=frozenset(tuple(k) for k in params.get('pattern_excluded_keys',()))
            plan = replace(plan, pattern_original=original_pattern_keys(origin, edited)-excluded)
        params.update(pattern_origin=origin, pattern_edited_regions=edited if edit_method!='regenerate' else edited + list(plan.regions))
        for key, default in (('temperature', 1.), ('top_p', .95)):
            value = float(body.get(key, params.get(key) or default))
            if not math.isfinite(value) or value <= 0 or (key == 'top_p' and value > 1):
                raise ValueError('采样参数无效。')
            params[key] = value
        threshold = body.get("gap_threshold",params.get("gap_threshold",1500))
        if type(threshold) is not int or threshold <= 0:
            raise ValueError("空白检测阈值须为正整数毫秒")
        params["gap_threshold"] = threshold
        precision = body.get('precision', params.get('precision', 'amp'))
        scale = body.get("decoder_lora_scale", params.get("decoder_lora_scale", 1.) if
                         edit_method=="regenerate" and str(checkpoint)==params.get("checkpoint") else 1.)
        params["decoder_lora_scale"] = _decoder_scale(scale,checkpoint)
        if edit_method != "regenerate" and params["decoder_lora_scale"] != 1:
            raise ValueError("文字编辑使用独立编辑头，不支持解码器 LoRA 倍率")
        if precision not in ('fp32', 'amp', *LOW_COMPUTE_PRECISIONS):
            raise ValueError('推理精度无效。')
        if precision == 'fp4_graph' and not is_p6:
            raise ValueError('混合 FP4 仅适用于 P6')
        if (checkpoint/'local_pair_manifest.json').is_file() and precision in LOW_COMPUTE_PRECISIONS:
            raise ValueError('局部配对检查点支持 FP32 或 AMP。')
        if edit_method!='regenerate':
            precision = 'amp'
            params.update(model_version=6,style_references=[],style_reference_mix=.5)
        else:
            params.update(_style_reference_options(body,checkpoint,params))
    except (ValueError, TypeError, OSError) as exc:
        return jsonify(message=str(exc)), 400
    job_id = uuid.uuid4().hex
    output = REPO_ROOT / 'outputs/fills' / job_id
    output.mkdir(parents=True, exist_ok=True)
    audio = _resolved_audio(params)
    input_path = source if edit_method!='regenerate' else materialize_refinement_input(plan, output / 'input.osu')
    seed = secrets.randbelow(2_000_000_000)
    if seed == params.get('seed'):
        seed = (seed + 1) % 2_000_000_000
    params.update(beatmap_path=str(input_path), audio_path=audio, resolved_audio_path=audio,
                  output_file=str(output / 'filled.osu'), checkpoint=str(checkpoint), precision=precision,
                  seed=seed, auto_random_seed=True, parent_job_id=body['parent_job_id'],
                  ui_schema_version=2, edit_method=edit_method, edit_instruction=instruction,
                  source_hash=actual_hash, request_id=request_id, holes=[list(r) for r in plan.regions],
                  generated_as_original=False, export_osz=bool(body.get('export_osz', True)),
                  export_mcz=bool(body.get('export_mcz', True)))
    try:
        return jsonify(_submit_fill_job(job_id, params, plan)), 202
    except TrainingControlError as exc:
        return jsonify(message=str(exc)), exc.status_code


@app.route("/api/upload", methods=["POST"])
def api_upload():
    """Receive a beatmap file (.osu/.osz/.mcz/.zip), unpack it, return paths."""
    if "file" not in request.files:
        return jsonify({"status": "error", "message": "no file uploaded"}), 400

    f = request.files["file"]
    if not f or not f.filename:
        return jsonify({"status": "error", "message": "empty upload"}), 400

    ext = Path(f.filename).suffix.lower()
    if ext not in {".osu", ".osz", ".mcz", ".zip"}:
        return jsonify({"status": "error", "message": f"unsupported file type: {ext}"}), 400

    # Save the upload, then normalize via beatmap_io.
    save_dir = Path(tempfile.mkdtemp(prefix="upload_"))
    save_path = save_dir / Path(f.filename).name
    f.save(str(save_path))

    try:
        import beatmap_io

        extracted = beatmap_io.extract_beatmap(save_path)
    except Exception as e:
        return jsonify({"status": "error", "message": f"unpack failed: {e}"}), 400

    uploaded_notes = parse_hit_objects(Path(extracted["osu_path"]))
    return jsonify({
        "status": "success",
        "osu_path": extracted["osu_path"],
        "audio_path": extracted["audio_path"],
        "filename": Path(f.filename).name,
        "note_count": len(uploaded_notes),
        "duration": max((note.get("end", note["t"]) for note in uploaded_notes), default=0),
    })


@app.route("/api/fill", methods=["POST"])
def api_fill():
    training = _training_status()
    if training.get("evaluation"):
        return jsonify({"status": "error", "message": training["message"], "training": training}), 409

    body = request.get_json(silent=True) or {}
    beatmap_path = (body.get("beatmap_path") or "").strip()
    if not beatmap_path:
        return jsonify({"status": "error", "message": "beatmap_path is required"}), 400
    if not Path(beatmap_path).is_file():
        return jsonify({"status": "error", "message": f"beatmap not found: {beatmap_path}"}), 400
    holes_source = body.get("holes_source_path")
    if body.get("holes") is not None and holes_source is not None:
        if not isinstance(holes_source, str) or Path(holes_source).resolve() != Path(beatmap_path).resolve():
            return jsonify(message="手动待写区间属于另一张谱面，请清空或重新指定。"), 409

    # Normalize archive inputs (.osz/.mcz/.zip) to an osu + audio pair.
    audio_override = (body.get("audio_path") or "").strip() or None
    if Path(beatmap_path).suffix.lower() in {".osz", ".mcz", ".zip"}:
        try:
            import beatmap_io

            extracted = beatmap_io.extract_beatmap(beatmap_path, audio_override=audio_override)
            beatmap_path = extracted["osu_path"]
            audio_override = audio_override or extracted["audio_path"]
        except Exception as e:
            return jsonify({"status": "error", "message": f"unpack failed: {e}"}), 400

    checkpoint = (body.get("checkpoint") or "").strip()
    if not checkpoint:
        return jsonify({"status": "error", "message": "请选择模型检查点"}), 400
    checkpoint_path, checkpoint_error = _validate_fim_checkpoint(checkpoint)
    if checkpoint_error:
        return jsonify({"status": "error", "message": checkpoint_error}), 400
    extra_fill_passes = body.get("extra_fill_passes", 1)
    if type(extra_fill_passes) is not int or not 0 <= extra_fill_passes <= 2**53-1:
        return jsonify(message="追加补全次数须为非负整数"),400
    is_p11=checkpoint_path.suffix.lower()=='.pt'
    try:
        decoder_scale = _decoder_scale(body.get("decoder_lora_scale",1.), checkpoint_path)
        style_options = _style_reference_options(body,checkpoint_path)
    except (ValueError,TypeError,OSError) as exc:
        return jsonify(message=str(exc)),400
    is_continuous=is_p11 and checkpoint_path.name.startswith('continuous_step_')
    is_whole=is_continuous or (is_p11 and checkpoint_path.name.startswith('whole_step_'))
    if is_p11 and not is_whole and body.get('top_p') not in (None,''):
        return jsonify({'status':'error','message':'P11 使用整条合法路径采样，不支持 Top-p；请留空'}),400
    try:
        rounds=int(body.get('rounds',8))
        if not 1<=rounds<=32:
            raise ValueError
    except (ValueError,TypeError):
        return jsonify({'status':'error','message':'生成轮数需为1–32的整数'}),400

    generated_as_original = body.get('generated_as_original', False)
    if not isinstance(generated_as_original, bool):
        return jsonify({"status": "error", "message": "实验开关必须为布尔值"}), 400
    if generated_as_original:
        if (checkpoint_path / 'p6_manifest.json').is_file():
            return jsonify({'status':'error','message':'P6 分开使用原谱参考与生成历史。'}),400
        if is_p11:
            return jsonify({'status':'error','message':'P11 原谱与生成草稿保持独立，不支持此旧模型实验'}),400
        marker = json.loads((checkpoint_path / 'fim_model.marker').read_text(encoding='utf-8-sig'))
        if (marker.get('model_version') != 10 or marker.get('generation_mode') != 'p10_row'
                or marker.get('paired_context_revision') or marker.get('native_context_revision')
                or marker.get('style_context_revision')):
            return jsonify({"status": "error", "message": "此实验仅支持原P10逐行模型，例如18675；不支持全谱配对适配包"}), 400

    anchor_range_mode = (body.get("anchor_range_mode") or "bounded").strip().lower()
    if anchor_range_mode not in {"bounded", "legacy"}:
        return jsonify({"status": "error", "message": "anchor_range_mode 只能是 bounded 或 legacy"}), 400
    precision = str(body.get('precision') or 'fp32').strip().lower()
    reference_cache = body.get('reference_cache', True)
    if precision == 'fp4_graph' and not (checkpoint_path/'p6_manifest.json').is_file():
        return jsonify(message='混合 FP4 仅适用于 P6'),400
    if precision not in ('fp32', 'amp', *LOW_COMPUTE_PRECISIONS) or not isinstance(reference_cache, bool):
        return jsonify({"status": "error", "message": "请选择支持的计算精度，参考缓存需为布尔值。"}), 400
    if (checkpoint_path/'local_pair_manifest.json').is_file() and precision in LOW_COMPUTE_PRECISIONS:
        return jsonify(message='局部配对检查点支持 FP32 或 AMP。'), 400
    if is_p11 and precision in LOW_COMPUTE_PRECISIONS:
        return jsonify(message="此检查点支持 FP32 和 BF16。"), 400

    try:
        gap_threshold = int(body.get("gap_threshold", 1500))
        if gap_threshold <= 0:
            raise ValueError
        seed = body.get("seed")
        seed = int(seed) if seed not in (None, "") else None
        if body.get('auto_random_seed') is True:
            previous = seed
            seed = secrets.randbelow(2_000_000_000)
            if seed == previous:
                seed = (seed + 1) % 2_000_000_000
        if seed is None:
            seed = secrets.randbelow(2_000_000_000)
        temperature = body.get("temperature", 1.0)
        temperature = float(temperature) if temperature not in (None, "") else None
        top_p = body.get("top_p", 0.95)
        top_p = float(top_p) if top_p not in (None, "") else None
        if is_p11 and not is_whole:
            top_p=None
        if temperature is not None and (not math.isfinite(temperature) or temperature <= 0):
            raise ValueError
        if top_p is not None and (not math.isfinite(top_p) or not 0 < top_p <= 1):
            raise ValueError
    except (TypeError, ValueError):
        return jsonify({"status": "error", "message": "参数无效：间隔阈值需为正整数，温度需大于 0，top-p 需在 (0, 1] 内"}), 400

    holes = body.get("holes")
    if holes is not None:
        try:
            if not isinstance(holes, list) or not holes:
                raise ValueError
            normalized_holes = []
            for hole in holes:
                if not isinstance(hole, (list, tuple)) or len(hole) != 2:
                    raise ValueError
                start, end = (int(v) for v in hole)
                if start < 0 or end <= start:
                    raise ValueError
                normalized_holes.append([start, end])
            holes = normalized_holes
        except (TypeError, ValueError):
            return jsonify({"status": "error", "message": "手动挖洞格式无效，请填写毫秒区间，例如 [[60000,120000]]"}), 400

    # audio_override already includes archive extraction resolution.
    if audio_override and not Path(audio_override).is_file():
        return jsonify({"status": "error", "message": f"找不到音频文件：{audio_override}"}), 400

    job_id = uuid.uuid4().hex
    output_dir = REPO_ROOT / "outputs" / "fills" / job_id
    output_dir.mkdir(parents=True, exist_ok=True)
    params = {
        "beatmap_path": str(Path(beatmap_path).resolve()),
        "audio_path": audio_override,
        "model_version":13 if is_continuous else 12 if is_whole else 11 if is_p11 else None,
        "rounds":rounds,
        "checkpoint": str(checkpoint_path),
        "anchor_range_mode": anchor_range_mode,
        "precision": precision,
        "reference_cache": reference_cache,
        "generated_as_original": generated_as_original,
        **style_options,
        "holes": holes,
        "gap_threshold": gap_threshold,
        "seed": seed,
        "auto_random_seed": bool(body.get("auto_random_seed", False)),
        "ui_schema_version": 2,
        "temperature": temperature,
        "decoder_lora_scale": decoder_scale,
        "extra_fill_passes": extra_fill_passes,
        "top_p": top_p,
        "export_mcz": bool(body.get("export_mcz", True)),
        "export_osz": bool(body.get("export_osz", True)),
        "output_file": str(output_dir / "filled.osu"),
    }

    try:
        return jsonify(_submit_fill_job(job_id, params)), 202
    except TrainingControlError as exc:
        return jsonify(message=str(exc)), exc.status_code


@app.route("/api/cancel/<job_id>", methods=["POST"])
def api_cancel(job_id):
    with _jobs_lock:
        job = _jobs.get(job_id)
        if job is None:
            return jsonify({"status": "error", "message": "unknown job"}), 404
        status = job.get("status")
        if status == "cancelling":
            return jsonify({"status": "cancelling", "job_id": job_id}), 202
        if status not in ("queued", "running"):
            return jsonify({"status": status, "message": "任务已进入最终整理，无法停止"}), 409
        if job.get("progress", {}).get("phase") in ("finalizing", "complete"):
            return jsonify({"status": "finalizing", "message": "任务已进入最终整理，无法停止"}), 409
        cancellation_event = job.get("cancel_event")
        if cancellation_event is None:
            return jsonify({"status": "error", "message": "任务不支持停止"}), 409
        cancellation_event.set()
        job["status"] = "cancelling"

    _store_job_progress(job_id, {"phase": "cancelling"})
    return jsonify({"status": "cancelling", "job_id": job_id}), 202


@app.route("/api/status/<job_id>")
def api_status(job_id):
    try:
        client_preview_version = int(request.args.get("preview_version", "-1"))
    except (TypeError, ValueError):
        client_preview_version = -1
    try:
        since_seq = int(request.args.get("since_seq", "-1"))
    except (TypeError, ValueError):
        since_seq = -1
    compact = request.args.get("compact") == "1"
    with _jobs_lock:
        job = _jobs.get(job_id)
        if not job:
            return jsonify({"status": "error", "message": "unknown job"}), 404
        version = int(job.get("preview_version", 0))
        event_seq = int(job.get("event_seq", 0))
        payload = {
            "status": job.get("status"),
            "holes": job.get("holes"),
            "filled_path": job.get("filled_path"),
            "checkpoint": job.get("params", {}).get("checkpoint"),
            "anchor_range_mode": job.get("params", {}).get("anchor_range_mode"),
            "precision": job.get('params', {}).get('precision', 'fp32'),
            "generated_as_original": job.get('params', {}).get('generated_as_original', False),
            "seed": job.get('params', {}).get('seed'),
            "params": job.get('params', {}),
            "audio_url": f'/api/audio/{job_id}',
            "started": job.get("started"),
            "finished": job.get("finished"),
            "error": job.get("error"),
            "progress": dict(job.get("progress", {})),
            "progress_version": int(job.get("progress_version", 0)),
            "preview_version": version,
            "event_seq": event_seq,
        }
        if not compact:
            payload["log"] = job.get("log", [])[-200:]
        if job.get("preview") is not None and client_preview_version != version:
            sent_delta = False
            if since_seq >= 0 and client_preview_version > 0:
                events = list(job.get("event_buffer") or ())
                if events and events[0]["id"] <= since_seq + 1:
                    newer = [ev for ev in events if ev["id"] > since_seq]
                    if not any(ev["data"].get("preview_reset") for ev in newer):
                        deltas = []
                        for ev in newer:
                            d = ev["data"].get("preview_delta")
                            if d:
                                deltas.extend(d)
                        payload["preview_delta"] = deltas
                        sent_delta = True
            if not sent_delta:
                payload["preview"] = job["preview"]
        if job.get("status") in ("error", "cancelled") and payload["params"].get("parent_job_id"):
            payload["refinement_history"] = _refinement_history_locked(job_id)
    return jsonify(payload)


def _sse_frame(kind: str, event_id: int, data: dict) -> str:
    body = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    return f"id: {event_id}\nevent: {kind}\ndata: {body}\n\n"


def _job_stream_snapshot(job: dict) -> dict:
    return {
        "status": job.get("status"),
        "progress": dict(job.get("progress", {})),
        "progress_version": int(job.get("progress_version", 0)),
        "preview_version": int(job.get("preview_version", 0)),
        "preview": job.get("preview"),
        "log": job.get("log", [])[-200:],
        "error": job.get("error"),
        "started": job.get("started"),
    }


@app.route("/api/stream/<job_id>")
def api_stream(job_id):
    with _jobs_lock:
        if job_id not in _jobs:
            return jsonify({"status": "error", "message": "unknown job"}), 404

    last_event_header = request.headers.get("Last-Event-ID")
    initial_connection = last_event_header is None
    raw_cursor = last_event_header if last_event_header is not None else request.args.get("last_event_id", "0")
    try:
        cursor = max(0, int(raw_cursor))
    except (TypeError, ValueError):
        cursor = 0

    @stream_with_context
    def event_stream():
        nonlocal cursor
        if initial_connection:
            with _jobs_lock:
                job = _jobs.get(job_id)
                if job is None:
                    return
                cursor = int(job.get("event_seq", 0))
                snapshot_frame = _sse_frame(
                    "snapshot", cursor, _job_stream_snapshot(job),
                )
            yield snapshot_frame

        terminal_statuses = {"done", "done_empty", "cancelled", "error"}
        while True:
            pending = []
            snapshot_frame = None
            heartbeat = False
            finished = False
            with _jobs_changed:
                job = _jobs.get(job_id)
                if job is None:
                    finished = True
                else:
                    events = job.get("event_buffer", ())
                    event_seq = int(job.get("event_seq", 0))
                    if events and cursor < int(events[0]["id"]) - 1:
                        cursor = event_seq
                        snapshot_frame = _sse_frame(
                            "snapshot", cursor, _job_stream_snapshot(job),
                        )
                    else:
                        pending = [event for event in events if int(event["id"]) > cursor]
                    is_terminal = job.get("status") in terminal_statuses
                    if not pending and snapshot_frame is None and is_terminal:
                        finished = True
                    elif not pending and snapshot_frame is None:
                        _jobs_changed.wait(timeout=4)
                        job = _jobs.get(job_id)
                        if job is None:
                            finished = True
                        else:
                            events = job.get("event_buffer", ())
                            event_seq = int(job.get("event_seq", 0))
                            if events and cursor < int(events[0]["id"]) - 1:
                                cursor = event_seq
                                snapshot_frame = _sse_frame(
                                    "snapshot", cursor, _job_stream_snapshot(job),
                                )
                            else:
                                pending = [event for event in events if int(event["id"]) > cursor]
                            if not pending and snapshot_frame is None:
                                finished = job.get("status") in terminal_statuses
                                heartbeat = job.get("status") if not finished else False

            if finished:
                return
            if heartbeat:
                yield _sse_frame("heartbeat", cursor, {"status": heartbeat})
                continue
            if snapshot_frame is not None:
                yield snapshot_frame
                continue
            for event in pending:
                event_id = int(event["id"])
                yield _sse_frame(event["kind"], event_id, event["data"])
                cursor = event_id

    return Response(
        event_stream(),
        mimetype="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.route("/api/result/<job_id>")
def api_result(job_id):
    with _jobs_lock:
        job = _jobs.get(job_id)
        if not job:
            return jsonify({"status": "error", "message": "unknown job"}), 404
        if job.get("status") not in ("done", "done_empty", "cancelled"):
            return jsonify({"status": "error", "message": "job not finished"}), 409
        if not job.get("viz"):
            return jsonify({"status": "empty", "holes": job.get("holes", []), "viz_error": job.get("viz_error")})
        return jsonify(_result_payload(job_id, job))


@app.route("/api/download/<job_id>")
def api_download(job_id):
    kind = request.args.get("kind", "osu")
    with _jobs_lock:
        job = _jobs.get(job_id)
    if not job:
        return jsonify({"status": "error", "message": "no result to download"}), 404
    if job.get('status') not in ('done', 'done_empty', 'cancelled'):
        return jsonify(status='error', message='结果尚未完成，请等待当前版本生成结束。'), 409

    if kind == "mcz":
        path = Path(job["mcz_path"]) if job.get("mcz_path") else None
    elif kind == "osz":
        path = Path(job["osz_path"]) if job.get("osz_path") else None
    else:
        path = Path(job["filled_path"]) if job.get("filled_path") else None

    if not path or not path.is_file():
        return jsonify({"status": "error", "message": "result file missing"}), 404
    revision = 'refined' if job.get('params', {}).get('parent_job_id') else 'filled'
    name = f'{path.stem}_{revision}_{job_id[:12]}{path.suffix}'
    response = send_file(str(path), as_attachment=True, download_name=name,
                         conditional=False, max_age=0)
    response.headers['Cache-Control'] = 'no-store, max-age=0'
    return response


# --- frontend ---------------------------------------------------------------

def _restore_finished_jobs(snapshot_path: Path) -> int:
    """Restore result views during a local upgrade; never restart any work."""
    records = json.loads(snapshot_path.read_text(encoding='utf-8'))['jobs']
    restored = {}
    for job_id, record in records.items():
        if not re.fullmatch(r'[0-9a-f]{32}', job_id) or record.get('status') not in {
                'done', 'done_empty', 'cancelled', 'error'}:
            raise ValueError('Only finished WebUI jobs can be restored')
        for field in ('filled_path', 'mcz_path', 'osz_path'):
            if record.get(field) and not Path(record[field]).resolve().is_relative_to(REPO_ROOT / 'outputs/fills'):
                raise ValueError('Restored output paths must stay inside outputs/fills')
        restored[job_id] = dict(record, workspace_managed=True, event_seq=0,
            event_buffer=deque(maxlen=_JOB_EVENT_BUFFER_SIZE), cancel_event=threading.Event())
    with _jobs_lock:
        _jobs.update(restored)
    for job_id in restored:
        _persist_job(job_id, force=True)
    return len(restored)


def _port_is_free(host: str, port: int) -> bool:
    import socket
    probe_host = "127.0.0.1" if host in ("0.0.0.0", "", "::") else host
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.settimeout(0.2)
        if probe.connect_ex((probe_host, port)) == 0:
            return False
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        try:
            sock.bind((host, port))
            return True
        except OSError:
            return False


def _find_available_port(host: str, start_port: int, max_tries: int = 100) -> int:
    for offset in range(max_tries):
        candidate = start_port + offset
        if candidate > 65535:
            break
        if _port_is_free(host, candidate):
            return candidate
    raise OSError(f"No available port found starting at {start_port}")


def main() -> None:
    global _service_runtime
    ap = argparse.ArgumentParser(description="mania 4K hole-filling WebUI")
    ap.add_argument("--port", type=int, default=5001)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--find-port", action="store_true", help="Print the first available port starting from --port and exit")
    ap.add_argument("--open-browser", action="store_true", help="Open the Studio URL in the default browser once ready")
    ap.add_argument('--restore-jobs', type=Path, help='Restore completed result views after a local server upgrade')
    args = ap.parse_args()
    port = _find_available_port(args.host, args.port)
    if args.find_port:
        print(port)
        return
    if port != args.port:
        print(f"Port {args.port} is already in use; switched to port {port}.")
    _service_runtime = {"host": args.host, "port": port}
    print(f'Restored {_restore_workspace_jobs()} persisted jobs')
    if args.restore_jobs:
        print(f'Restored {_restore_finished_jobs(args.restore_jobs)} completed result views')

    print(f"Studio WebUI running at http://{args.host}:{port}/")
    import os
    from werkzeug.serving import ThreadedWSGIServer

    class _StudioWSGIServer(ThreadedWSGIServer):
        request_queue_size = 128
        daemon_threads = True
        allow_reuse_address = os.name != "nt"

    server = _StudioWSGIServer(args.host, port, app)
    if args.open_browser:
        import webbrowser
        open_host = "127.0.0.1" if args.host in ("0.0.0.0", "", "::") else args.host
        threading.Timer(0.15, webbrowser.open, args=(f"http://{open_host}:{port}/",)).start()
    server.serve_forever()


if __name__ == "__main__":
    main()

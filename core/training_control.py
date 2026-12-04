"""Safe pause/resume controls and read-only logs for the local FIM WebUI."""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import threading
import time
from typing import Callable

import psutil
import yaml
from training_policy import resolve_training_policy


REPO_ROOT = Path(__file__).resolve().parent.parent
ACTIVE_TRAINING_PATH = REPO_ROOT / ".tasks" / "active_training.json"
INTERRUPT_HELPER_PATH = REPO_ROOT / ".tasks" / "interrupt_specific_training.py"
RESUME_LAUNCHER_PATH = REPO_ROOT / ".tasks" / "Start-FIM-SelfFeed-Pilot.ps1"
REQUIRED_CHECKPOINT_FILES = (
    "pytorch_model.bin",
    "optimizer.bin",
    "scheduler.bin",
    "custom_checkpoint_0.pkl",
    "fim_model.marker",
    "fim_train_config.yaml",
    "random_states_0.pkl",
)
TRAIN_STEP_RE = re.compile(r"['\"]step['\"]\s*:\s*(\d+)")
MAX_LOG_BYTES = 64 * 1024


class TrainingControlError(RuntimeError):
    """A safe, user-facing failure from a training-control action."""

    def __init__(self, message: str, status_code: int = 409):
        super().__init__(message)
        self.status_code = status_code


class TrainingController:
    """Manage the selected FIM foreground training run."""

    def __init__(self, repo_root: Path | str = REPO_ROOT,
                 python_executable: str | None = None):
        self.repo_root = Path(repo_root).resolve()
        self.active_training_path = self.repo_root / ".tasks" / "active_training.json"
        self.interrupt_helper_path = self.repo_root / ".tasks" / "interrupt_specific_training.py"
        self.resume_launcher_path = self.repo_root / ".tasks" / "Start-FIM-SelfFeed-Pilot.ps1"
        self.python_executable = python_executable or sys.executable
        self._action_lock = threading.Lock()
        self._checkpoint_step_cache: dict[str, tuple[int, int]] = {}

    def _read_state(self) -> dict | None:
        try:
            value = json.loads(self.active_training_path.read_text(encoding="utf-8-sig"))
        except FileNotFoundError:
            return None
        except (OSError, json.JSONDecodeError) as exc:
            raise TrainingControlError(f"训练状态文件无法读取：{exc}", 503) from exc
        if not isinstance(value, dict):
            raise TrainingControlError("训练状态文件格式无效。", 503)
        return value

    def _write_state(self, state: dict) -> None:
        self.active_training_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.active_training_path.with_name(
            f"{self.active_training_path.name}.{os.getpid()}.tmp",
        )
        temporary.write_text(
            json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8",
        )
        os.replace(temporary, self.active_training_path)

    def _run_directory(self, state: dict) -> Path:
        value = state.get("run_directory")
        if not value:
            raise TrainingControlError("活动训练记录没有运行目录。", 409)
        path = Path(value).resolve()
        logs_root = (self.repo_root / "logs").resolve()
        if not path.is_relative_to(logs_root):
            raise TrainingControlError("训练运行目录不在项目 logs 目录内。", 403)
        return path

    def _allowed_checkpoint_path(self, value: str | Path) -> Path | None:
        path = Path(value).resolve()
        roots = (
            (self.repo_root / "logs").resolve(),
            (self.repo_root / "preserved_checkpoints").resolve(),
            (self.repo_root / "experimental_checkpoints").resolve(),
        )
        return path if any(path.is_relative_to(root) for root in roots) else None

    def _find_training_process(self, state: dict):
        run_directory = self._run_directory(state)
        run_name = run_directory.name
        for process in psutil.process_iter(["pid", "name", "cmdline"]):
            try:
                info = process.info
                name = str(info.get("name") or "").lower()
                command = " ".join(info.get("cmdline") or []).replace("\\", "/")
                if (name == "python.exe" and any(entry in command for entry in
                        ("osuT5/train.py", "train_paired_context_adapter.py", "train_p6_completion.py"))
                        and run_name in command):
                    return process
            except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
                continue
        return None

    def _current_step(self, run_directory: Path, state: dict) -> int:
        log_path = run_directory / ("training_console.log" if state.get("architecture_id") == "p6_frozen_native_v1" else "train.log")
        try:
            with log_path.open("rb") as stream:
                stream.seek(max(0, log_path.stat().st_size - 512 * 1024))
                tail = stream.read().decode("utf-8", errors="replace")
        except OSError:
            return int(state.get("current_step") or state.get("resume_step") or 0)
        steps = [int(match.group(1)) for match in TRAIN_STEP_RE.finditer(tail)]
        return steps[-1] if steps else int(state.get("current_step") or state.get("resume_step") or 0)

    def _checkpoint_step(self, checkpoint: Path) -> int:
        if (checkpoint/'base_manifest.json').is_file():
            from training_policy import paired_adapter_summary
            return paired_adapter_summary(checkpoint)['adapter_update']
        scheduler_path = checkpoint / "scheduler.bin"
        modified_ns = scheduler_path.stat().st_mtime_ns
        cache_key = str(checkpoint)
        cached = self._checkpoint_step_cache.get(cache_key)
        if cached and cached[0] == modified_ns:
            return cached[1]
        import torch

        scheduler = torch.load(scheduler_path, map_location="cpu", weights_only=False)
        step = int(scheduler["last_epoch"])
        self._checkpoint_step_cache[cache_key] = (modified_ns, step)
        return step

    def _checkpoint_config(self, checkpoint: Path) -> dict:
        try:
            config = yaml.safe_load(
                (checkpoint / "fim_train_config.yaml").read_text(encoding="utf-8-sig"),
            )
        except (OSError, yaml.YAMLError) as exc:
            raise TrainingControlError(f"检查点训练配置无法读取：{exc}") from exc
        if not isinstance(config, dict) or not isinstance(config.get("data"), dict):
            raise TrainingControlError("检查点训练配置缺少 data 部分。")
        return config["data"]

    def _complete_checkpoint(self, value: str | Path) -> tuple[Path, int] | None:
        safe_path = self._allowed_checkpoint_path(value)
        if safe_path is None or not safe_path.is_dir():
            return None
        if (safe_path / 'p6_manifest.json').is_file():
            try:
                from training_policy import p6_checkpoint_summary
                return safe_path, p6_checkpoint_summary(safe_path)['step']
            except (OSError, ValueError, KeyError, TypeError):
                return None
        if (safe_path/'base_manifest.json').is_file():
            try:
                from training_policy import paired_adapter_summary
                info=paired_adapter_summary(safe_path)
                if info['adapter_update'] and not (safe_path/'training_state.pt').is_file(): return None
                return safe_path,info['adapter_update']
            except (OSError,ValueError,KeyError,TypeError): return None
        for filename in REQUIRED_CHECKPOINT_FILES:
            file_path = safe_path / filename
            try:
                if not file_path.is_file() or file_path.stat().st_size <= 0:
                    return None
            except OSError:
                return None
        try:
            marker = json.loads((safe_path / "fim_model.marker").read_text(encoding="utf-8-sig"))
            if int(marker.get("protocol_version", 0)) not in (5, 7, 8, 9):
                return None
            if (int(marker.get("protocol_version", 0)) == 9
                    and (marker.get("initialization_mode") != "random"
                         or marker.get("pretrained_weights") is not False)):
                return None
            if int(marker.get("protocol_version", 0)) == 9:
                config = yaml.safe_load(
                    (safe_path / "fim_train_config.yaml").read_text(encoding="utf-8-sig"),
                )
                if config.get("initialization_mode") != "random":
                    return None
            step = self._checkpoint_step(safe_path)
        except Exception:
            return None
        return safe_path, step

    def _latest_complete_checkpoint(self, state: dict) -> tuple[Path, int] | None:
        candidates: set[Path] = set()
        recorded = state.get("latest_verified_checkpoint")
        if recorded:
            safe = self._allowed_checkpoint_path(recorded)
            if safe is not None:
                candidates.add(safe)
        try:
            checkpoint_root = self._run_directory(state) / "checkpoints"
            if checkpoint_root.is_dir():
                candidates.update(path for path in checkpoint_root.glob("checkpoint_*") if path.is_dir())
        except TrainingControlError:
            pass

        complete = []
        for candidate in candidates:
            result = self._complete_checkpoint(candidate)
            if result is not None:
                complete.append(result)
        return max(complete, key=lambda item: item[1]) if complete else None

    def _send_interrupt(self, process, run_name: str) -> None:
        run=self.repo_root/'logs'/run_name
        if (run/'training_process.json').exists():
            from training_stop import request_stop
            request_stop(run,process.pid)
            return
        if os.name != "nt":
            raise TrainingControlError("暂停控制只支持 Windows 前台训练进程。", 501)
        result = subprocess.run(
            [self.python_executable, str(self.interrupt_helper_path), str(process.pid), run_name],
            cwd=self.repo_root,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=20,
            check=False,
        )
        if result.returncode != 0:
            detail = (result.stderr or result.stdout or "中断助手退出失败").strip()
            raise TrainingControlError(detail)

    def _wait_for_launcher_finalizer(self, timeout: float = 15.0) -> dict | None:
        deadline = time.monotonic() + timeout
        state = self._read_state()
        while state and time.monotonic() < deadline:
            if state.get("finished_at") or state.get("status") not in {
                    "running", "pausing", "starting"}:
                return state
            time.sleep(0.2)
            state = self._read_state()
        return state

    def status(self) -> dict:
        state = self._read_state()
        if state is None:
            return {
                "state": "not_running", "message": "没有活动训练记录。",
                "current_step": None, "checkpoint_step": None,
                "can_pause": False, "can_resume": False,
            }
        if state.get("architecture_id") != "p6_frozen_native_v1" and int(state.get("protocol_version", 0) or 0) not in (5, 7, 8, 9):
            return {
                "state": "unsupported", "message": "当前训练不是受支持的 P5/P7/P8/P9 配方。",
                "current_step": None, "checkpoint_step": None,
                "can_pause": False, "can_resume": False,
            }

        run_directory = self._run_directory(state)
        process = self._find_training_process(state)
        current_step = self._current_step(run_directory, state)
        checkpoint = self._latest_complete_checkpoint(state)
        checkpoint_path, checkpoint_step = checkpoint if checkpoint else (None, None)
        stored_status = str(state.get("status", "unknown"))
        if process is not None:
            ui_state = stored_status if stored_status in {"starting", "pausing"} else "running"
        elif stored_status in {"starting", "pausing"}:
            ui_state = stored_status
        elif stored_status == "running":
            ui_state = "interrupted"
        elif stored_status in {"paused", "stopped_for_quality_evaluation"}:
            ui_state = "paused"
        elif stored_status == 'completed' and state.get('paired_context_revision'):
            ui_state = 'paused'
        elif stored_status in {"failed", "completed", "interrupted"}:
            ui_state = "interrupted"
        else:
            ui_state = "not_running"

        unsaved = max(0, current_step - checkpoint_step) if checkpoint_step is not None else None
        resume_problem = None
        if checkpoint_path is not None and ui_state in {"paused", "interrupted"}:
            try:
                self._validate_resume_config(checkpoint_path)
            except TrainingControlError as exc:
                resume_problem = str(exc)
        if (state.get('paired_context_revision') and not state.get('train_forever')
                and checkpoint_step is not None and checkpoint_step >= int(state.get('target_step') or 200)):
            resume_problem = '适配试训已达到目标；继续前需明确新的适配更新目标。'
        paired_message = None
        if state.get('paired_context_revision'):
            label={'running':'训练中','paused':'已暂停','starting':'准备续训','pausing':'正在暂停'}.get(ui_state,'未运行')
            paired_message=f"全谱配对分支{label} · 适配更新 {current_step} · 基座 {state.get('base_step')}"
        return {
            "state": ui_state,
            "message": resume_problem or paired_message or self._status_message(
                ui_state, current_step, checkpoint_step, int(state.get('model_version', state['protocol_version'])),
            ),
            "run_name": run_directory.name,
            "current_step": current_step,
            "checkpoint": str(checkpoint_path) if checkpoint_path else None,
            "checkpoint_name": checkpoint_path.name if checkpoint_path else None,
            "checkpoint_step": checkpoint_step,
            "unsaved_steps": unsaved,
            "max_tokens": int(state.get("fim_self_feed_max_tokens") or 0),
            "can_pause": ui_state == "running" and process is not None,
            "can_resume": ui_state in {"paused", "interrupted"} and checkpoint is not None and resume_problem is None,
            "resume_block_reason": resume_problem,
            "protocol_version": int(state['protocol_version']),
            "model_version": int(state.get('model_version', state['protocol_version'])),
            "row_training_revision": int(state.get('fim_row_training_revision', 1)),
            "paired_context_revision": int(state.get('paired_context_revision',0)),
            "base_step": state.get('base_step'),
            "self_feed_probability": float(state.get('fim_self_feed_probability', .1)),
            "training_policy": state.get('training_policy', 'sampled_generated_history'),
            "initialization_mode": state.get('initialization_mode', 'checkpoint'),
            "pretrained_weights": state.get('pretrained_weights'),
            "local_supervision": bool(state.get('fim_local_supervision_enabled', False)),
            "local_window_ms": state.get('fim_local_supervision_ms'),
            "stream_contract_version": int(state.get('stream_contract_version', 1)),
            "stream_history_layout_version": int(state.get('fim_stream_history_layout_version', 1)),
            "training_recipe": state.get('training_recipe'),
            "page_control_loss_weight": float(state.get('fim_page_control_loss_weight', 0.0)),
            "page_control_loss_mode": state.get('fim_page_control_loss_mode','markers_and_offsets'),
            "page_entry_loss_weight": float(state.get('fim_page_entry_loss_weight',0.0)),
            "self_feed_page_boundary_fraction": float(state.get('fim_self_feed_page_boundary_fraction', 0.0)),
            "self_feed_allow_empty_window": bool(state.get('fim_self_feed_allow_empty_window', False)),
        }

    @staticmethod
    def _status_message(state: str, current_step: int, checkpoint_step: int | None, protocol: int = 7) -> str:
        if state == "running":
            return f"P{protocol} 训练中 · step {current_step}"
        if state == "pausing":
            return "正在等待训练进程安全退出并核验检查点。"
        if state == "starting":
            return "正在打开训练窗口并恢复检查点。"
        if state == "paused":
            return f"训练已暂停 · 可从 step {checkpoint_step} 继续。"
        if state == "interrupted":
            suffix = f"可从 step {checkpoint_step} 恢复。" if checkpoint_step is not None else "没有完整检查点可恢复。"
            return f"训练进程已退出。{suffix}"
        return "没有可管理的训练。"

    def tail_logs(self, cursor: int | None = None, max_bytes: int = MAX_LOG_BYTES) -> dict:
        state = self._read_state()
        if state is None:
            return {"text": "", "cursor": 0, "truncated": False, "available": False}
        run_directory = self._run_directory(state)
        log_path = run_directory / "python_console.log"
        if not log_path.is_file():
            log_path = run_directory / "train.log"
        if not log_path.is_file():
            return {"text": "", "cursor": 0, "truncated": False, "available": False}

        size = log_path.stat().st_size
        limit = max(256, min(int(max_bytes), MAX_LOG_BYTES))
        with log_path.open("rb") as stream:
            prefix = stream.read(3)
        if prefix.startswith(b"\xff\xfe"):
            encoding = "utf-16-le"
            newline = b"\n\x00"
            code_unit_size = 2
        elif prefix.startswith(b"\xfe\xff"):
            encoding = "utf-16-be"
            newline = b"\x00\n"
            code_unit_size = 2
        elif prefix.startswith(b"\xef\xbb\xbf"):
            encoding = "utf-8-sig"
            newline = b"\n"
            code_unit_size = 1
        else:
            encoding = "utf-8"
            newline = b"\n"
            code_unit_size = 1

        truncated = False
        if cursor is None or cursor < 0 or cursor > size:
            start = max(0, size - limit)
            if code_unit_size == 2:
                start -= start % code_unit_size
            truncated = start > 0
            if start > 0:
                with log_path.open("rb") as stream:
                    stream.seek(start)
                    if code_unit_size == 2:
                        while stream.tell() + code_unit_size <= size:
                            line_ending = stream.read(code_unit_size)
                            if line_ending == newline:
                                break
                        start = stream.tell()
                    else:
                        stream.readline()
                        start = stream.tell()
        else:
            start = cursor
            if code_unit_size == 2:
                start -= start % code_unit_size
        with log_path.open("rb") as stream:
            stream.seek(start)
            read_size = min(limit, max(0, size - start))
            if code_unit_size == 2:
                read_size -= read_size % code_unit_size
            content = stream.read(read_size)
            if code_unit_size == 2 and len(content) % code_unit_size:
                content = content[:-1]
            next_cursor = start + len(content)
        if code_unit_size == 2 and start == 0 and content.startswith((b"\xff\xfe", b"\xfe\xff")):
            decoded = content.decode("utf-16", errors="replace")
        else:
            decoded = content.decode(encoding, errors="replace")
        return {
            "text": decoded,
            "cursor": next_cursor,
            "truncated": truncated,
            "available": True,
        }

    def pause(self, wait_timeout: float = 90.0) -> dict:
        if not self._action_lock.acquire(blocking=False):
            raise TrainingControlError("另一个训练控制操作正在进行。")
        try:
            state = self._read_state()
            if not state or (state.get("architecture_id") != "p6_frozen_native_v1" and int(state.get("protocol_version", 0) or 0) not in (5, 7, 8, 9)):
                raise TrainingControlError("没有可暂停的 P5/P7/P8/P9 训练。")
            process = self._find_training_process(state)
            if process is None:
                raise TrainingControlError(f"没有找到与活动 P{state['protocol_version']} 记录匹配的训练进程。")
            run_directory = self._run_directory(state)
            run_name = run_directory.name
            current_step = self._current_step(run_directory, state)
            state.update(status="pausing", current_step=current_step,
                         pause_requested_at=time.strftime("%Y-%m-%dT%H:%M:%S%z"))
            self._write_state(state)
            try:
                self._send_interrupt(process, run_name)
            except Exception:
                try:
                    process_alive = process.is_running()
                except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
                    process_alive = False
                if process_alive:
                    state["status"] = "running"
                    self._write_state(state)
                raise

            deadline = time.monotonic() + max(0.1, float(wait_timeout))
            while time.monotonic() < deadline:
                try:
                    if not process.is_running():
                        break
                except (psutil.NoSuchProcess, psutil.ZombieProcess):
                    break
                time.sleep(0.25)
            else:
                state["status"] = "pausing" if (run_directory/'training_process.json').exists() else "running"
                self._write_state(state)
                raise TrainingControlError("训练进程尚未退出；页面保留运行状态。", 504)

            final_state = self._wait_for_launcher_finalizer()
            if final_state:
                state.update(final_state)
            latest = self._latest_complete_checkpoint(state)
            if latest is None:
                state.update(status="interrupted", pid=None, current_step=current_step)
                self._write_state(state)
                raise TrainingControlError("训练已停止，但没有找到完整检查点，不能恢复。", 409)
            checkpoint_path, checkpoint_step = latest
            if (run_directory/'training_process.json').exists():
                ack_path=run_directory/'stop_ack.json'
                if not ack_path.exists():
                    raise TrainingControlError('训练已退出但缺少完整保存回执；不能报告为保存成功。',409)
                ack=json.loads(ack_path.read_text(encoding='utf-8'))
                expected=json.loads((run_directory/'training_process.json').read_text(encoding='utf-8'))
                if any(ack.get(k)!=expected.get(k) for k in ('pid','created','run')) or ack.get('pid')!=process.pid or ack.get('step')!=checkpoint_step:
                    raise TrainingControlError('保存回执身份或检查点步数不匹配。',409)
            current_step = max(current_step, self._current_step(run_directory, state))
            state.update(
                status="paused",
                pid=None,
                current_step=current_step,
                latest_verified_checkpoint=str(checkpoint_path),
                latest_verified_checkpoint_step=checkpoint_step,
                pause_reason="Paused from the local training WebUI.",
                pause_finished_at=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            )
            self._write_state(state)
            return {
                "state": "paused",
                "checkpoint": str(checkpoint_path),
                "checkpoint_step": checkpoint_step,
                "current_step": current_step,
                "unsaved_steps": max(0, current_step - checkpoint_step),
            }
        finally:
            self._action_lock.release()

    def _validate_resume_config(self, checkpoint: Path) -> dict:
        if (checkpoint/'base_manifest.json').is_file():
            from training_policy import paired_adapter_summary
            try:
                info=paired_adapter_summary(checkpoint)
                return dict(protocol_version=5,model_version=10,recipe='v32_fim_p10_paired_context_adapter',
                    paired_context_revision=info['paired_context_revision'],row_training_revision=3,training_policy='frozen_base_paired_adapter')
            except (OSError,ValueError,KeyError,TypeError) as exc:
                raise TrainingControlError(f'配对适配包无法恢复：{exc}') from exc
        data = self._checkpoint_config(checkpoint)
        try:
            marker_identity=json.loads((checkpoint/'fim_model.marker').read_text())
            if marker_identity.get('implementation_validation_only'):
                raise ValueError('实现验证检查点不能用于正式续训')
            if marker_identity.get('native_initialization_only'):
                raise ValueError('原生上下文起点只有模型权重，请用新训练配方初始化，不能当作完整训练恢复点')
            policy = resolve_training_policy(data)
            if data.get('fim_stateful_sampling') and not (checkpoint/'custom_checkpoint_1.pkl').is_file():
                raise ValueError('Missing committed FIM sampling cursor')
            marker = json.loads((checkpoint / 'fim_model.marker').read_text(encoding='utf-8-sig'))
            if int(marker.get('style_context_revision', 0)) != policy.get('style_context_revision', 0):
                raise ValueError('Style checkpoint marker/config disagree')
            if policy['protocol_version'] == 9:
                saved = yaml.safe_load(
                    (checkpoint / 'fim_train_config.yaml').read_text(encoding='utf-8-sig'),
                )
                if saved.get('initialization_mode') != 'random':
                    raise ValueError('P9 checkpoint is not marked as a random initialization')
            return policy
        except (TypeError, ValueError) as exc:
            raise TrainingControlError(str(exc)) from exc

    def resume(self, prepare_for_training: Callable[[], None] | None = None) -> dict:
        if os.name != "nt":
            raise TrainingControlError("训练续训窗口仅支持 Windows。", 501)
        if not self._action_lock.acquire(blocking=False):
            raise TrainingControlError("另一个训练控制操作正在进行。")
        try:
            state = self._read_state()
            if not state or (state.get("architecture_id") != "p6_frozen_native_v1" and int(state.get("protocol_version", 0) or 0) not in (5, 7, 8, 9)):
                raise TrainingControlError("没有可恢复的 P5/P7/P8/P9 训练记录。")
            if self._find_training_process(state) is not None:
                raise TrainingControlError("训练仍在运行，不能重复续训。")
            latest = self._latest_complete_checkpoint(state)
            if latest is None:
                raise TrainingControlError("没有可恢复的完整 P5/P7/P8/P9 检查点。")
            checkpoint, step = latest
            if state.get('architecture_id') == 'p6_frozen_native_v1':
                continuous = bool(state.get('train_forever'))
                if not (checkpoint / 'p6_manifest.json').is_file() or (not continuous and step >= 500):
                    raise TrainingControlError('P6 试训已达到目标或检查点无效。')
                if prepare_for_training is not None:
                    prepare_for_training()
                host_pid = self._launch_monitored_resume(checkpoint, {}, step)
                return dict(state='starting', host_pid=host_pid, checkpoint=str(checkpoint),
                            checkpoint_step=step, train_forever=continuous)
            policy = self._validate_resume_config(checkpoint)
            if policy.get('paired_context_revision'):
                if not state.get('train_forever') and step >= int(state.get('target_step') or 200):
                    raise TrainingControlError('适配试训已达到目标，需要新的更新目标。')
                previous=dict(state)
                state.update(status='starting',pid=None,resume_checkpoint=str(checkpoint),resume_step=step)
                self._write_state(state)
                try:
                    if prepare_for_training is not None: prepare_for_training()
                    host_pid=self._launch_paired_resume(checkpoint,state)
                except Exception as exc:
                    previous.update(status='paused',pid=None,resume_error=str(exc)); self._write_state(previous)
                    raise TrainingControlError(f'无法启动配对分支续训：{exc}') from exc
                return dict(state='starting',host_pid=host_pid,checkpoint=str(checkpoint),checkpoint_step=step,
                    train_forever=bool(state.get('train_forever')),base_step=state.get('base_step'))
            previous = dict(state)
            state.update(
                status="starting",
                pid=None,
                latest_verified_checkpoint=str(checkpoint),
                latest_verified_checkpoint_step=step,
                resume_checkpoint=str(checkpoint),
                resume_step=step,
                target_step=None,
                stop_at_step=0,
                train_forever=True,
                reset_lr_schedule=False,
                fim_self_feed_max_tokens=0 if policy['protocol_version'] == 5 else 1024,
                protocol_version=policy['protocol_version'],
                model_version=policy.get('model_version', policy['protocol_version']),
                fim_row_training_revision=policy.get('row_training_revision', 0),
                fim_generation_mode='p10_row' if policy.get('model_version') == 10 else 'saved',
                fim_row_training_enabled=policy.get('model_version') == 10,
                fim_row_self_feed_probability=0.0,
                training_recipe=policy['recipe'],
                style_context_revision=policy.get('style_context_revision', 0),
                training_policy=policy['training_policy'],
                fim_self_feed_probability=policy['self_feed_probability'],
                initialization_mode=policy['initialization_mode'],
                pretrained_weights=policy['pretrained_weights'],
                restart_from_scratch=policy['protocol_version'] == 9,
                fim_local_supervision_enabled=policy['training_policy'] in (
                    'teacher_forced_local_continuation', 'random_init_local_continuation',
                ),
                fim_local_supervision_ms=16000. if policy['training_policy'] in (
                    'teacher_forced_local_continuation', 'random_init_local_continuation',
                ) else None,
                fim_stream_history_layout_version=policy['history_layout_version'],
            )
            self._write_state(state)
            try:
                if prepare_for_training is not None:
                    prepare_for_training()
                host_pid = self._launch_resume(checkpoint, step)
            except Exception as exc:
                previous.update(status="paused", pid=None, resume_error=str(exc))
                self._write_state(previous)
                if isinstance(exc, TrainingControlError):
                    raise
                raise TrainingControlError(f"无法启动续训：{exc}", 500) from exc
            return {
                "state": "starting",
                "host_pid": host_pid,
                "checkpoint": str(checkpoint),
                "checkpoint_step": step,
                "max_tokens": 0 if policy['protocol_version'] == 5 else 1024,
                "train_forever": not bool(policy.get('head_pattern_revision')) or step >= 500,
            }
        finally:
            self._action_lock.release()

    def _launch_resume(self, checkpoint: Path, step: int) -> int:
        config_path=checkpoint/'fim_train_config.yaml'
        data=yaml.safe_load(config_path.read_text(encoding='utf-8-sig')).get('data',{}) if config_path.is_file() else {}
        if data.get('style_joint_decoder_layers',0) or data.get('head_pattern_revision', 0):
            return self._launch_monitored_resume(checkpoint,data,step)
        system_root = Path(os.environ.get("SystemRoot", r"C:\Windows"))
        powershell = system_root / "System32" / "WindowsPowerShell" / "v1.0" / "powershell.exe"
        if not powershell.is_file() or not self.resume_launcher_path.is_file():
            raise TrainingControlError("找不到 Windows PowerShell 或 FIM 启动器。", 500)
        arguments = [
            str(powershell), "-NoExit", "-ExecutionPolicy", "Bypass", "-File",
            str(self.resume_launcher_path), "-SourceCheckpoint", str(checkpoint),
            "-ResumeStep", str(step), "-Continuous",
        ]
        creation_flags = getattr(subprocess, "CREATE_NEW_CONSOLE", 0)
        process = subprocess.Popen(
            arguments, cwd=self.repo_root, close_fds=True, creationflags=creation_flags,
        )
        return int(process.pid)

    def _launch_monitored_resume(self,checkpoint,data,step):
        p6 = (checkpoint / 'p6_manifest.json').is_file()
        pattern = data.get('head_pattern_revision', 0)
        script=self.repo_root/('Start-P6.ps1' if p6 else 'Start-HeadPattern.ps1' if pattern else 'Start-StyleJoint.ps1')
        if not script.is_file():raise TrainingControlError('缺少可保存停止的训练启动器。',500)
        recipe='anchor' if data.get('anchor_context_revision',0) else 'control' if data.get('fim_head_first_probability',0) else 'joint'
        state = self._read_state() or {}
        previous = state.get('run_directory')
        powershell=Path(os.environ.get('SystemRoot',r'C:\Windows'))/'System32/WindowsPowerShell/v1.0/powershell.exe'
        arguments = [str(powershell),'-NoProfile','-ExecutionPolicy','Bypass','-File',str(script),
                     '-ResumeCheckpoint',str(checkpoint)]
        if p6:
            if state.get('train_forever'):
                arguments.append('-Continuous')
        elif not pattern:
            arguments.extend(('-Recipe', recipe))
        elif step >= 500:
            arguments.append('-Continuous')
        process=subprocess.Popen(arguments,cwd=self.repo_root,
            stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,
            creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        deadline=time.monotonic()+30
        while time.monotonic()<deadline:
            state=self._read_state() or {}
            if state.get('run_directory')!=previous and state.get('host_pid'):
                return int(state['host_pid'])
            if process.poll() not in (None,0):raise TrainingControlError('联合训练启动器失败，请检查配置。',500)
            time.sleep(.2)
        raise TrainingControlError('训练监控窗口尚未完成启动，请检查活动运行记录。',504)

    def _launch_paired_resume(self, checkpoint, state):
        powershell=Path(os.environ.get('SystemRoot',r'C:\Windows'))/'System32/WindowsPowerShell/v1.0/powershell.exe'
        launcher=self.repo_root/'.tasks/Start-P10-PairedContext.ps1'
        if not powershell.is_file() or not launcher.is_file():
            raise TrainingControlError('找不到配对分支的外部监控启动器。')
        arguments=[str(powershell),'-NoExit','-ExecutionPolicy','Bypass','-File',str(launcher),
            '-SourceCheckpoint',str(checkpoint),'-RunDirectory',str(self._run_directory(state)),
            '-TargetUpdates',str(int(state.get('target_step') or 200))]
        if state.get('train_forever'): arguments.append('-Continuous')
        process=subprocess.Popen(arguments,cwd=self.repo_root,close_fds=True,
            creationflags=getattr(subprocess,'CREATE_NEW_CONSOLE',0))
        return int(process.pid)

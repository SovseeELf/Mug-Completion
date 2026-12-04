"""Restart only the requesting WebUI process, preserving its bind address."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
from urllib.request import urlopen

import psutil

ROOT = Path(__file__).resolve().parent.parent


def hidden_process_flags() -> int:
    return subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0


def launch_restart(host: str, port: int, instance_id: str) -> None:
    """Dispatch a helper which outlives this server; never accept client commands."""
    process = psutil.Process()
    log_path = ROOT / ".tasks" / "webui_restart.log"
    with log_path.open("ab") as log:
        subprocess.Popen([
            sys.executable, "-X", "utf8", "-u", str(Path(__file__).resolve()),
            "--pid", str(process.pid), "--created", str(process.create_time()),
            "--host", host, "--port", str(port), "--instance", instance_id,
        ], cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log, stderr=log,
            creationflags=hidden_process_flags(), close_fds=True)


def verify_parent(pid: int, created: float):
    process = psutil.Process(pid)
    if abs(process.create_time() - created) > .01:
        raise RuntimeError("WebUI process identity changed; no process was stopped")
    command = process.cmdline()
    if not any(arg.replace("\\", "/").lower() == "fill_webui.py"
               or Path(arg).resolve() == ROOT / "fill_webui.py" for arg in command[1:]):
        raise RuntimeError("Target is not this WebUI; no process was stopped")
    if Path(process.cwd()).resolve() != ROOT:
        raise RuntimeError("Target workspace does not match; no process was stopped")
    return process


def restart(pid: int, created: float, host: str, port: int, instance: str) -> None:
    time.sleep(1)  # Give the requesting HTTP response time to reach the browser.
    process = verify_parent(pid, created)
    state_path = ROOT / ".tasks" / "webui_service.json"
    state = json.loads(state_path.read_text(encoding="utf-8-sig")) if state_path.exists() else {}
    if state and int(state.get("pid", -1)) != pid:
        raise RuntimeError("Service owner changed; no process was stopped")
    print(f"Restarting WebUI PID {pid} on {host}:{port}", flush=True)
    process.terminate()
    try:
        process.wait(timeout=10)
    except psutil.TimeoutExpired:
        verify_parent(pid, created).kill()
        process.wait(timeout=10)
    deadline = time.monotonic() + 20
    address = "127.0.0.1" if host == "0.0.0.0" else "::1" if host == "::" else host
    while True:
        try:
            with socket.create_connection((address, port), timeout=.25):
                pass
        except OSError:
            break
        if time.monotonic() >= deadline:
            raise RuntimeError("Port remains occupied; no other process was stopped")
        time.sleep(.2)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    with (ROOT / ".tasks" / f"webui_restart_{stamp}.out.log").open("ab") as output, \
            (ROOT / ".tasks" / f"webui_restart_{stamp}.err.log").open("ab") as error:
        child = subprocess.Popen([
            sys.executable, "-X", "utf8", "-u", str(ROOT / "fill_webui.py"),
            "--host", host, "--port", str(port),
        ], cwd=ROOT, stdin=subprocess.DEVNULL, stdout=output, stderr=error,
            creationflags=hidden_process_flags(), close_fds=True)
    state.update(pid=child.pid, host=host, port=port, started=datetime.now(timezone.utc).isoformat())
    temporary = state_path.with_suffix(".restart.tmp")
    temporary.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(state_path)
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        if child.poll() is not None:
            raise RuntimeError(f"Restarted WebUI exited with {child.returncode}")
        try:
            with urlopen(f"http://{('['+address+']') if ':' in address else address}:{port}/api/health", timeout=2) as response:
                health = json.load(response)
            if health.get("instance_id") and health["instance_id"] != instance:
                print(f"WebUI ready, PID {child.pid}", flush=True)
                return
        except (OSError, ValueError):
            pass
        time.sleep(.5)
    raise RuntimeError("WebUI did not become healthy; inspect restart logs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pid", type=int, required=True)
    parser.add_argument("--created", type=float, required=True)
    parser.add_argument("--host", required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--instance", required=True)
    arguments = parser.parse_args()
    restart(arguments.pid, arguments.created, arguments.host, arguments.port, arguments.instance)

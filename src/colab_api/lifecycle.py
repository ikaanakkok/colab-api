"""Race-condition-free lifecycle management: OS flock, state.json, port checks, process-group cleanup."""

from __future__ import annotations

import fcntl
import json
import os
import signal
import socket
import time
from dataclasses import asdict, dataclass
from typing import TextIO

from colab_api.config import lock_file_path, state_file_path


@dataclass
class RuntimeState:
    start_pid: int | None = None
    proxy_pid: int | None = None
    tunnel_pid: int | None = None
    session: str = "model-api"
    model_name: str = ""
    served_alias: str = ""
    category: str = "llm"
    model_type: str = ""
    backend: str = ""
    gpu: str = "L4"
    ctx_size: int = 65536
    api_schema: str = "openai-chat"
    local_port: int = 8000
    tunnel_port: int = 18000
    started_at: float = 0.0


class LifecycleLock:
    """OS-level advisory lock backed by fcntl.flock (auto-released by kernel on crash)."""

    def __init__(self, blocking: bool = False, timeout: float = 10.0):
        self.blocking = blocking
        self.timeout = timeout
        self._fh: TextIO | None = None

    def __enter__(self) -> LifecycleLock:
        path = lock_file_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = path.open("a+", encoding="utf-8")
        deadline = time.monotonic() + self.timeout
        while True:
            try:
                fcntl.flock(self._fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                self._fh.seek(0)
                self._fh.truncate()
                self._fh.write(f"{os.getpid()}\n")
                self._fh.flush()
                return self
            except BlockingIOError:
                if not self.blocking or time.monotonic() >= deadline:
                    self._fh.close()
                    self._fh = None
                    raise TimeoutError("Another colab-api start/stop operation is already in progress.")
                time.sleep(0.1)

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        if self._fh is not None:
            try:
                fcntl.flock(self._fh.fileno(), fcntl.LOCK_UN)
            except Exception:
                pass
            try:
                self._fh.close()
            except Exception:
                pass
            self._fh = None


def read_state() -> RuntimeState | None:
    path = state_file_path()
    if not path.exists():
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return RuntimeState(**{k: v for k, v in raw.items() if hasattr(RuntimeState, k)})
    except Exception:
        return None


def write_state(state: RuntimeState) -> None:
    path = state_file_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(asdict(state), indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def clear_state() -> None:
    path = state_file_path()
    if path.exists():
        try:
            path.unlink()
        except OSError:
            pass


def is_pid_alive(pid: int | None) -> bool:
    if not pid or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def check_port_free(port: int, host: str = "127.0.0.1") -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind((host, port))
            return True
        except OSError:
            return False


def kill_process_group(pid: int | None, wait_seconds: float = 3.0) -> None:
    """Terminate a detached child process and its entire process group safely."""
    if not pid or pid <= 0 or pid == os.getpid():
        return
    try:
        pgid = os.getpgid(pid)
    except ProcessLookupError:
        return
    except Exception:
        pgid = None

    my_pgid = os.getpgrp()
    try:
        if pgid and pgid != my_pgid:
            os.killpg(pgid, signal.SIGTERM)
        else:
            os.kill(pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    except Exception:
        pass

    deadline = time.monotonic() + wait_seconds
    while time.monotonic() < deadline:
        if not is_pid_alive(pid):
            return
        time.sleep(0.1)

    try:
        if pgid and pgid != my_pgid:
            os.killpg(pgid, signal.SIGKILL)
        else:
            os.kill(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    except Exception:
        pass


def stop_active_startup(wait_seconds: float = 5.0) -> None:
    """If an in-progress `start` process exists, ask it to abort cleanly before locking."""
    state = read_state()
    if not state or not state.start_pid:
        return
    spid = state.start_pid
    if spid == os.getpid() or not is_pid_alive(spid):
        return
    try:
        os.kill(spid, signal.SIGTERM)
    except ProcessLookupError:
        return
    deadline = time.monotonic() + wait_seconds
    while time.monotonic() < deadline:
        if not is_pid_alive(spid):
            return
        time.sleep(0.1)
    try:
        os.kill(spid, signal.SIGKILL)
    except ProcessLookupError:
        pass

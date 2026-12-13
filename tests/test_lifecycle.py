"""Tests for race-condition-free lifecycle lock, process group cleanup, and start/stop coordination."""

from __future__ import annotations

import os
import subprocess
import sys
import time

import pytest

from colab_api.lifecycle import (
    LifecycleLock,
    RuntimeState,
    check_port_free,
    is_pid_alive,
    kill_process_group,
    read_state,
    stop_active_startup,
    write_state,
)


def test_lifecycle_lock_rejects_concurrent_start(tmp_path, monkeypatch):
    monkeypatch.setenv("COLAB_API_HOME", str(tmp_path))
    with LifecycleLock(blocking=False):
        # A second process trying non-blocking lock must fail immediately
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                "from colab_api.lifecycle import LifecycleLock\n"
                "with LifecycleLock(blocking=False): pass",
            ],
            env={**os.environ, "COLAB_API_HOME": str(tmp_path)},
            capture_output=True,
            text=True,
        )
        assert proc.returncode != 0
        assert "already in progress" in proc.stderr


def test_stop_active_startup_and_process_group_cleanup(tmp_path, monkeypatch):
    monkeypatch.setenv("COLAB_API_HOME", str(tmp_path))

    # Spawn a detached parent that spawns a child sleep (simulating tunnel + ssh)
    parent = subprocess.Popen(
        [sys.executable, "-c", "import subprocess, sys, time; subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)']); time.sleep(60)"],
        start_new_session=True,
    )
    time.sleep(0.2)
    assert is_pid_alive(parent.pid)

    write_state(RuntimeState(start_pid=parent.pid, tunnel_pid=parent.pid, session="test-s"))
    assert read_state() is not None

    stop_active_startup(wait_seconds=2.0)
    kill_process_group(parent.pid, wait_seconds=2.0)
    parent.wait(timeout=3.0)
    assert not is_pid_alive(parent.pid)


def test_check_port_free():
    import socket

    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    assert check_port_free(port) is False
    s.close()
    assert check_port_free(port) is True

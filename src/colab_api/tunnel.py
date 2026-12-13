"""Auto-reconnecting SSH tunnel supervisor isolated in its own process group."""

from __future__ import annotations

import argparse
import os
import signal
import subprocess
import sys
import time

from colab_api.config import logs_dir


def run_tunnel_supervisor(session: str, tunnel_port: int, colab_bin: str) -> int:
    log_path = logs_dir() / "tunnel.log"
    ssh_log_path = logs_dir() / "tunnel.ssh.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)

    stopping = False
    child: subprocess.Popen | None = None

    def _handle_sig(_signum, _frame):
        nonlocal stopping
        stopping = True
        if child is not None and child.poll() is None:
            try:
                child.terminate()
            except Exception:
                pass

    signal.signal(signal.SIGTERM, _handle_sig)
    signal.signal(signal.SIGINT, _handle_sig)

    while not stopping:
        t0 = time.monotonic()
        cmd = [
            "ssh",
            "-o",
            f"ProxyCommand={colab_bin} ssh --proxy-mode --force -s {session}",
            "-o",
            "ServerAliveInterval=30",
            "-o",
            "ServerAliveCountMax=3",
            "-o",
            "ExitOnForwardFailure=yes",
            "-o",
            "StrictHostKeyChecking=no",
            "-o",
            "UserKnownHostsFile=/dev/null",
            "-o",
            "LogLevel=ERROR",
            "-E",
            str(ssh_log_path),
            "-l",
            "root",
            "-N",
            "-L",
            f"127.0.0.1:{tunnel_port}:127.0.0.1:{tunnel_port}",
            "colab",
        ]
        child = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        rc = child.wait()
        elapsed = time.monotonic() - t0
        if stopping:
            break
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} tunnel ssh exited rc={rc} after {elapsed:.1f}s\n")
        time.sleep(2.0)

    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--session", required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--colab-bin", default="colab")
    args = parser.parse_args()
    return run_tunnel_supervisor(args.session, args.port, args.colab_bin)


if __name__ == "__main__":
    sys.exit(main())

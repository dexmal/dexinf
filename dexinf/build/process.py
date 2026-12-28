"""Run a build in an owned process group and forward cancellation."""

from __future__ import annotations

import os
import signal
import subprocess


def run_build(command: list[str], *, env: dict[str, str]) -> subprocess.CompletedProcess:
    child = None
    previous = signal.getsignal(signal.SIGTERM)

    def terminate(_signum, _frame):
        raise KeyboardInterrupt("Build terminated")

    signal.signal(signal.SIGTERM, terminate)
    try:
        child = subprocess.Popen(
            command,
            env=env,
            cwd="/",
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            start_new_session=True,
        )
        stdout, stderr = child.communicate()
        return subprocess.CompletedProcess(command, child.returncode, stdout, stderr)
    except BaseException:
        if child is not None:
            try:
                os.killpg(child.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                child.communicate(timeout=60)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(child.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                child.communicate(timeout=30)
        raise
    finally:
        signal.signal(signal.SIGTERM, previous)

"""Cancellation must reach an owned build tree, including compiler children."""

import os
from pathlib import Path
import subprocess
import sys
import time


def test_termination_cleans_builder_and_descendants(tmp_path):
    builder = tmp_path / "builder.py"
    builder.write_text("""
import pathlib, signal, subprocess, sys, tempfile, time
def terminate(*_):
    raise KeyboardInterrupt()
signal.signal(signal.SIGTERM, terminate)
with tempfile.TemporaryDirectory(dir=sys.argv[1]) as work:
    child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(300)'])
    pathlib.Path(sys.argv[1], 'ready').write_text(str(child.pid) + '\\n' + work)
    try:
        child.wait()
    finally:
        child.wait(timeout=5)
""")
    env = os.environ.copy()
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1])
    wrapper = subprocess.Popen(
        [
            sys.executable,
            "-c",
            "import os,sys; from dexinf.build.process import run_build; "
            "run_build([sys.executable,sys.argv[1],sys.argv[2]],env=dict(os.environ))",
            str(builder),
            str(tmp_path),
        ],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        deadline = time.monotonic() + 10
        while not (tmp_path / "ready").exists():
            assert wrapper.poll() is None
            assert time.monotonic() < deadline
            time.sleep(0.05)
        pid, work = (tmp_path / "ready").read_text().splitlines()
        wrapper.terminate()
        wrapper.communicate(timeout=10)
        assert wrapper.returncode != 0
        assert not Path(work).exists()
        assert not Path(f"/proc/{pid}").exists()
    finally:
        if wrapper.poll() is None:
            wrapper.kill()
            wrapper.communicate(timeout=10)

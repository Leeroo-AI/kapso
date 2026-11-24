"""Evaluator deadlines end workers even when the launcher exits first."""

import errno
import os
import signal
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest

from kapso.core import processes
from kapso.core.processes import process_start, signal_process_group
from kapso.execution.search_strategies.generic.registered_evaluation import (
    run_frame_subprocess,
)

WORKER = """
import os
import signal
import sys
import time
from pathlib import Path

signal.signal(signal.SIGTERM, signal.SIG_IGN)
Path(sys.argv[1]).write_text(f"{os.getpid()} {os.getpgrp()}")
print("worker ready", flush=True)
time.sleep(60)
"""

LAUNCHER = """
import signal
import subprocess
import sys

if sys.argv[3] == "ignore":
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
worker = subprocess.Popen([sys.executable, "-c", sys.argv[1], sys.argv[2]])
worker.wait()
"""


@pytest.mark.parametrize("launcher_sigterm", ["exit", "ignore"])
def test_deadline_stops_the_worker_regardless_of_launcher_exit(
    tmp_path, launcher_sigterm
):
    ready = tmp_path / "worker.txt"
    try:
        run = run_frame_subprocess(
            [
                sys.executable,
                "-c",
                LAUNCHER,
                WORKER,
                str(ready),
                launcher_sigterm,
            ],
            cwd=str(tmp_path),
            deadline_seconds=2,
        )

        worker_pid, group = map(int, ready.read_text().split())
        assert group != os.getpgrp()
        assert "worker ready" in run.stdout
        assert run.overran and not run.completed
        assert run.returncode == (
            -signal.SIGTERM if launcher_sigterm == "exit" else -signal.SIGKILL
        )
        # The kernel can briefly still report a SIGKILLed worker as running.
        deadline = time.monotonic() + 2
        while process_start(worker_pid) and time.monotonic() < deadline:
            time.sleep(0.01)
        assert process_start(worker_pid) == "", "worker survived the deadline"
    finally:
        # Also clean up on the unfixed runner, so a failed regression test
        # never leaves the worker it is meant to catch running on CI.
        if ready.is_file():
            worker_pid = int(ready.read_text().split()[0])
            subprocess.run(
                ["kill", "-KILL", str(worker_pid)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            )


def test_deadline_with_no_workers_stays_an_operational_failure(tmp_path):
    run = run_frame_subprocess(
        [sys.executable, "-c", "import time; time.sleep(60)"],
        cwd=str(tmp_path),
        deadline_seconds=0.5,
    )

    assert run.overran and not run.completed
    assert run.returncode == -signal.SIGTERM


@pytest.mark.parametrize("error", [errno.ESRCH, errno.EPERM])
def test_group_exit_and_permission_errors(monkeypatch, error):
    kernel = SimpleNamespace(kill=lambda group, sig: -1)
    monkeypatch.setattr(processes.ctypes, "CDLL", lambda *args, **kw: kernel)
    monkeypatch.setattr(processes.ctypes, "get_errno", lambda: error)

    if error == errno.ESRCH:
        signal_process_group(123, signal.SIGKILL)
    else:
        with pytest.raises(PermissionError):
            signal_process_group(123, signal.SIGKILL)

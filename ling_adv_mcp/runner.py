"""Detached job runner: python -m ling_adv_mcp.runner <job_dir>

Runs the job's commands in order (output appended to log.txt), and is the
only writer of job.json while the job is active. On SIGTERM (cancel) it stops
the current command and marks the job cancelled.
"""
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from ling_adv_mcp.jobs import write_json


def main():
    d = Path(sys.argv[1])
    job = json.loads((d / "job.json").read_text())
    job.update(status="running", pid=os.getpid(), started=time.time())
    write_json(d / "job.json", job)
    state = {"child": None, "cancelled": False}

    def on_term(signum, frame):
        state["cancelled"] = True
        child = state["child"]
        if child and child.poll() is None:
            child.terminate()

    signal.signal(signal.SIGTERM, on_term)
    if hasattr(signal, "SIGBREAK"):  # Windows console break
        signal.signal(signal.SIGBREAK, on_term)

    exit_code, error = 0, None
    env = dict(os.environ, PYTHONUNBUFFERED="1")
    for i, argv in enumerate(job["commands"], 1):
        print(f"[runner] ({i}/{len(job['commands'])}) {' '.join(map(str, argv))}", flush=True)
        state["child"] = subprocess.Popen(argv, cwd=os.getcwd(), env=env, stdin=subprocess.DEVNULL)
        exit_code = state["child"].wait()
        if state["cancelled"]:
            break
        if exit_code != 0:
            error = f"command {i} exited with code {exit_code}"
            break

    job = json.loads((d / "job.json").read_text())
    status = "cancelled" if state["cancelled"] else "finished" if exit_code == 0 else "failed"
    job.update(status=status, exit_code=exit_code, ended=time.time())
    if error:
        job["error"] = error
    write_json(d / "job.json", job)
    print(f"[runner] {status}", flush=True)


if __name__ == "__main__":
    main()

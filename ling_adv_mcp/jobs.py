"""Background jobs on disk.

Each job is a folder <jobs_dir>/<id>/ with job.json (spec, commands, status),
log.txt and outputs. A detached runner process (ling_adv_mcp.runner) executes
the job's commands, so jobs keep running if the MCP server restarts or the
client disconnects, and job state survives too.
"""
import json
import os
import re
import secrets
import signal
import subprocess
import sys
import time
from pathlib import Path

HEAVY_KINDS = {"attack", "grid", "evaluate", "analysis"}
TERMINAL = {"finished", "failed", "cancelled"}
_JOB_ID = re.compile(r"^[A-Za-z0-9_-]{6,64}$")


def write_json(path, data):
    """Atomic JSON write (readers never see a half-written file)."""
    path = Path(path)
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, indent=2, default=str))
    os.replace(tmp, path)


def pid_alive(pid):
    if not pid:
        return False
    if sys.platform == "win32":
        out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True, text=True).stdout
        return str(pid) in out
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    # A zombie (finished but not reaped by its parent) counts as gone.
    try:
        st = subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True).stdout.strip()
        return not st.startswith("Z")
    except OSError:
        return True


def kill_tree(pid):
    if sys.platform == "win32":
        subprocess.call(["taskkill", "/T", "/F", "/PID", str(pid)],
                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    else:
        try:
            os.killpg(os.getpgid(pid), signal.SIGTERM)
        except OSError:
            pass


def spawn_detached(argv, cwd, log_path):
    kwargs = {"creationflags": subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP} \
        if sys.platform == "win32" else {"start_new_session": True}
    with open(log_path, "a") as log:
        p = subprocess.Popen(argv, cwd=cwd, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, **kwargs)
    if sys.platform == "darwin":  # no idle sleep while the job runs
        try:
            subprocess.Popen(["caffeinate", "-i", "-s", "-w", str(p.pid)], stdin=subprocess.DEVNULL,
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
        except OSError:
            pass
    return p.pid


class JobError(ValueError):
    pass


class JobManager:
    def __init__(self, jobs_dir, python_exe=None, cwd=None, max_jobs=3, max_heavy_jobs=1):
        self.root = Path(jobs_dir)
        self.root.mkdir(parents=True, exist_ok=True)
        self.python = python_exe or sys.executable
        self.cwd = str(cwd or Path(__file__).resolve().parent.parent)
        self.max_jobs = max_jobs
        self.max_heavy_jobs = max_heavy_jobs

    # ------------------------------------------------------------------ state
    def job_dir(self, job_id):
        if not _JOB_ID.match(job_id or ""):
            raise JobError(f"invalid job id {job_id!r}")
        d = self.root / job_id
        if not (d / "job.json").exists():
            raise JobError(f"unknown job {job_id!r}")
        return d

    def load(self, job_id):
        d = self.job_dir(job_id)
        job = json.loads((d / "job.json").read_text())
        if not job.get("pid") and (d / "runner.pid").exists():
            job["pid"] = int((d / "runner.pid").read_text().strip() or 0)
        if job["status"] in ("running", "starting") and not pid_alive(job.get("pid")):
            # The runner always records how it ended; if it didn't, it died.
            time.sleep(0.2)
            job = json.loads((d / "job.json").read_text())
            if job["status"] in ("running", "starting"):
                job.update(status="failed", error="runner process exited unexpectedly", ended=time.time())
                write_json(d / "job.json", job)
        return job

    def list(self):
        jobs = []
        for d in sorted(self.root.iterdir(), reverse=True):
            if (d / "job.json").exists():
                try:
                    jobs.append(self.load(d.name))
                except (JobError, ValueError, OSError):
                    continue
        return jobs

    def running(self):
        return [j for j in self.list() if j["status"] not in TERMINAL]

    # ---------------------------------------------------------------- actions
    def create(self, kind, spec, commands, expected_outputs=None, files=None):
        """commands: list of argv lists run in order; "{job_dir}" in an argument
        is replaced by the job folder. files: {name: text} written into the job
        folder before anything starts. Returns the job dict."""
        active = self.running()
        if len(active) >= self.max_jobs:
            raise JobError(f"{len(active)} jobs already running (limit {self.max_jobs}); "
                           "wait for one to finish or cancel it")
        if kind in HEAVY_KINDS and sum(j["kind"] in HEAVY_KINDS for j in active) >= self.max_heavy_jobs:
            busy = [j["id"] for j in active if j["kind"] in HEAVY_KINDS]
            raise JobError(f"a heavy job is already running ({', '.join(busy)}); limit {self.max_heavy_jobs}")
        job_id = time.strftime("%Y%m%d-%H%M%S-") + secrets.token_hex(3)
        d = self.root / job_id
        (d / "results").mkdir(parents=True)
        for name, text in (files or {}).items():
            (d / name).write_text(text)
        commands = [[a.replace("{job_dir}", str(d)) if isinstance(a, str) else a for a in argv] for argv in commands]
        job = {"id": job_id, "kind": kind, "spec": spec, "commands": commands,
               "expected_outputs": expected_outputs, "status": "starting",
               "created": time.time(), "dir": str(d)}
        write_json(d / "job.json", job)
        pid = spawn_detached([self.python, "-m", "ling_adv_mcp.runner", str(d)], self.cwd, d / "log.txt")
        # Only the runner edits job.json once started; the server just records the pid.
        (d / "runner.pid").write_text(str(pid))
        return self.load(job_id)

    def cancel(self, job_id):
        job = self.load(job_id)
        if job["status"] in TERMINAL:
            return job
        kill_tree(job["pid"])
        for _ in range(50):
            if not pid_alive(job["pid"]):
                break
            time.sleep(0.1)
        job = json.loads((self.job_dir(job_id) / "job.json").read_text())
        if job["status"] not in TERMINAL:
            job.update(status="cancelled", ended=time.time())
            write_json(self.job_dir(job_id) / "job.json", job)
        return job

    def wait(self, job_id, timeout):
        end = time.time() + max(0.0, timeout)
        while True:
            job = self.load(job_id)
            if job["status"] in TERMINAL or time.time() >= end:
                return job
            time.sleep(0.5)

    def log_tail(self, job_id, lines=20):
        p = self.job_dir(job_id) / "log.txt"
        if not p.exists():
            return []
        with open(p, "rb") as f:
            f.seek(0, 2)
            f.seek(max(0, f.tell() - 64_000))
            text = f.read().decode(errors="replace").replace("\r", "\n")
        keep = [l for l in text.splitlines() if l.strip() and "Warning" not in l and "warn(" not in l]
        return keep[-lines:]

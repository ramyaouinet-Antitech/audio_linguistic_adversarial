"""Background job manager: lifecycle, limits, cancellation, crash detection."""
import json
import sys
import time

import pytest

from ling_adv_mcp.jobs import JobError, JobManager

PY = sys.executable


@pytest.fixture
def jm(tmp_path):
    return JobManager(tmp_path / "jobs", max_jobs=2, max_heavy_jobs=1)


def test_finished_job_and_placeholders(jm):
    job = jm.create("score", {"x": 1}, [[PY, "-c", "import sys; open(sys.argv[1] + '/out.txt', 'w').write('hi')",
                                         "{job_dir}"]], files={"input.txt": "data"})
    job = jm.wait(job["id"], 30)
    assert job["status"] == "finished" and job["exit_code"] == 0
    d = jm.job_dir(job["id"])
    assert (d / "out.txt").read_text() == "hi" and (d / "input.txt").read_text() == "data"


def test_failed_job(jm):
    job = jm.wait(jm.create("score", {}, [[PY, "-c", "import sys; print('boom'); sys.exit(3)"]])["id"], 30)
    assert job["status"] == "failed" and job["exit_code"] == 3 and "code 3" in job["error"]
    assert any("boom" in line for line in jm.log_tail(job["id"]))


def test_commands_run_in_order_and_stop_on_failure(jm, tmp_path):
    marker = tmp_path / "second_ran"
    job = jm.create("score", {}, [[PY, "-c", "raise SystemExit(1)"], [PY, "-c", f"open({str(marker)!r}, 'w')"]])
    assert jm.wait(job["id"], 30)["status"] == "failed"
    assert not marker.exists()


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX signal semantics")
def test_cancel(jm):
    job = jm.create("attack", {}, [[PY, "-c", "import time; time.sleep(60)"]])
    for _ in range(50):
        if jm.load(job["id"])["status"] == "running":
            break
        time.sleep(0.1)
    job = jm.cancel(job["id"])
    assert job["status"] == "cancelled"


def test_limits(jm):
    a = jm.create("attack", {}, [[PY, "-c", "import time; time.sleep(30)"]])
    with pytest.raises(JobError, match="heavy job"):
        jm.create("attack", {}, [[PY, "-c", "pass"]])
    b = jm.create("score", {}, [[PY, "-c", "import time; time.sleep(30)"]])
    with pytest.raises(JobError, match="jobs already running"):
        jm.create("score", {}, [[PY, "-c", "pass"]])
    for j in (a, b):
        jm.cancel(j["id"])


def test_dead_runner_detected(jm):
    job = jm.wait(jm.create("score", {}, [[PY, "-c", "pass"]])["id"], 30)
    d = jm.job_dir(job["id"])
    data = json.loads((d / "job.json").read_text())
    data.update(status="running", pid=999999)  # pretend the runner vanished mid-job
    (d / "job.json").write_text(json.dumps(data))
    job = jm.load(job["id"])
    assert job["status"] == "failed" and "unexpectedly" in job["error"]


def test_persistence_and_bad_ids(jm, tmp_path):
    job = jm.wait(jm.create("score", {"k": "v"}, [[PY, "-c", "pass"]])["id"], 30)
    again = JobManager(tmp_path / "jobs")
    assert again.load(job["id"])["spec"] == {"k": "v"}
    assert [j["id"] for j in again.list()] == [job["id"]]
    for bad in ("../etc", "", "x"):
        with pytest.raises(JobError):
            again.load(bad)

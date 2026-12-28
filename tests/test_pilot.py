"""Offline tests for the actual Guard project and its recovery CLI."""

import hashlib
import json
import shutil
import subprocess
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from threading import Thread
from types import SimpleNamespace
from uuid import UUID, uuid4

import pytest
from dorbit import Client

import pilot


@pytest.fixture(autouse=True)
def local(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("DORBIT_API_KEY", raising=False)


def outputs(rate=0.0003, iterations=30, task=0, setup=None):
    policy = b"synthetic policy"
    metrics = {
        "sha256": pilot.EXPECTED,
        "task": task,
        "gpu": "NVIDIA GeForce RTX 5090",
        "backend": "cuda:0",
        "learning_rate": rate,
        "iterations": iterations,
        "steps": iterations * 32768,
        "updates": iterations * 64,
        "arm_contacts": 2,
        "policy_sha256": hashlib.sha256(policy).hexdigest(),
    }
    return {
        "results/setup-id.txt": str(setup or uuid4()).encode(),
        f"results/metrics-{task}.json": json.dumps(metrics).encode(),
        f"results/policy-{task}.f32": policy,
    }


class Run:
    def __init__(self, files, name="guard-shared-30", state="settling", reused=False):
        self.id = uuid4()
        self.files = files
        self.calls = []
        self.receipt = {
            "name": name,
            "state": state,
            "items": [
                {
                    "outputs": bool(f),
                    "state": "completed" if f else "failed",
                    "shared_setup_reused": bool(i and reused),
                }
                for i, f in enumerate(files)
            ],
        }

    def status(self):
        return self.receipt

    def outputs(self, index):
        self.calls.append(index)
        if isinstance(self.files[index], Exception):
            raise self.files[index]
        return self.files[index]

    def folder(self, i):
        return Path("results", str(self.id), str(i))


def test_real_project_and_setup_proof(tmp_path):
    job = pilot.workload("shared", 30)
    assert job["name"] == "guard-shared-30"
    assert job["max_parallel"] == 1
    assert job["outputs"] == ["results/"]
    assert [cmd[cmd.index("--learning-rate") + 1] for cmd in job["commands"]] == list(
        pilot.RATES
    )
    assert all(cmd[-2:] == ["--output", "results"] for cmd in job["commands"])
    runs = Client("http://127.0.0.1", "offline").runs
    included = runs.preview_files(job["project"], inputs=job["inputs"])["included"]
    files = {
        name: job["inputs"][name] if name in job["inputs"] else (job["project"] / name).read_bytes()
        for name in included
    }
    assert set(files) == {*pilot.EXPECTED, "manifest.json", "setup_guard.py"}
    project = tmp_path / "staged"
    project.mkdir()
    for name, data in files.items():
        (project / name).write_bytes(data)
    setup = [sys.executable, *job["setup"][1:]]
    subprocess.run(setup, cwd=project, check=True)
    marker = Path("results/setup-id.txt")
    ids = []
    for i in range(2):
        target = tmp_path / f"command-{i}"
        shutil.copytree(project, target)
        ids.append(UUID((target / marker).read_text().strip()))
    assert ids[0] == ids[1]
    subprocess.run(setup, cwd=project, check=True)
    assert UUID((project / marker).read_text().strip()) != ids[0]


def test_init_and_submission_are_repeatable_without_authorizing_new_uuid(
    capsys, monkeypatch
):
    args = ["--case", "shared", "--iterations", "2"]

    def init(*extra):
        assert pilot.main(["init", *args, *extra]) == 0
        return UUID(capsys.readouterr().out.strip())

    uid = init()
    assert init() == uid and init("--trial", "2") != uid
    sent = []

    def submit(**spec):
        sent.append(spec)
        return SimpleNamespace(id=spec["run_id"])

    monkeypatch.setenv("DORBIT_API_KEY", "test-only")
    monkeypatch.setattr(
        pilot,
        "Client",
        lambda *a, **k: SimpleNamespace(runs=SimpleNamespace(submit=submit)),
    )
    for _ in range(2):
        assert pilot.main(["submit", str(uid), *args]) == 0
    assert [s["run_id"] for s in sent] == [uid, uid]
    assert all(s["name"] == "guard-shared-2" for s in sent)
    assert "test-only" not in Path("results", str(uid), "condition.txt").read_text()
    with pytest.raises(ValueError, match="Conflicting"):
        pilot.main(["submit", str(uid), "--case", "parallel"])
    with pytest.raises(SystemExit):
        pilot.main(["submit"])
    assert len(sent) == 2


@pytest.mark.parametrize("state", ["settling", "failed", "cancelled", "running"])
def test_fetch_recovers_individual_siblings(state):
    run = Run([{}, outputs(0.00015)], state=state)
    assert pilot.fetch(run) == 1
    assert run.calls == [1]
    assert (run.folder(1) / "policy-0.f32").read_bytes() == b"synthetic policy"
    assert pilot.fetch(run, 1) == 0
    assert run.calls == [1, 1]


def test_partial_download_or_metrics_failure_leaves_other_jobs_recoverable(capsys):
    run = Run([ValueError("bad checksum"), outputs(0.00015)])
    assert pilot.fetch(run) == 1
    assert run.calls == [0, 1]
    assert "Verified job 1" in capsys.readouterr().out
    run.files[0] = {"results/metrics-0.json": b"bad"}
    assert pilot.fetch(run) == 1
    assert (run.folder(0) / "metrics-0.json").read_bytes() == b"bad"


@pytest.mark.parametrize("case", ["shared", "parallel"])
def test_wrong_index_or_iteration_rejected(case, capsys):
    run = Run([outputs(0.00015), outputs(0.0003)], name=f"guard-{case}-30")
    assert pilot.fetch(run) == 1
    assert capsys.readouterr().out.count("Unverified job") == 2
    run = Run([outputs(iterations=29)], name="guard-smoke-30")
    assert pilot.fetch(run) == 1


def test_setup_reuse_and_dual_task_identity(capsys):
    token = uuid4()
    run = Run([outputs(setup=token), outputs(0.00015, setup=token)], reused=True)
    assert pilot.fetch(run) == 0
    assert "Shared setup ID verified" in capsys.readouterr().out
    run = Run([outputs(), outputs(0.00015)], reused=True)
    assert pilot.fetch(run) == 1
    run = Run([outputs() | outputs(0.00015, task=1)], name="guard-dual-30")
    assert pilot.fetch(run) == 0
    assert (run.folder(0) / "policy-1.f32").exists()


def test_dual_missing_sibling_and_untrusted_filename(capsys):
    run = Run([outputs() | {"results/../../escape": b"bad"}], name="guard-dual-30")
    assert pilot.fetch(run) == 1
    assert not list(Path().rglob("escape"))
    report = capsys.readouterr().out
    assert "Verified job 0, task 0" in report
    assert "Unverified job 0, task 1" in report


def test_missing_or_conflicting_name_is_saved_without_claiming_verification():
    run = Run([outputs()], name=None)
    assert pilot.fetch(run) == 1
    assert (run.folder(0) / "metrics-0.json").exists()
    pilot.remember(run.id, "guard-smoke-30")
    assert pilot.fetch(run) == 0
    run.receipt["name"] = "guard-stable-30"
    assert pilot.fetch(run) == 1


def test_linked_result_directory_never_followed(tmp_path):
    destination = tmp_path / "other"
    destination.mkdir()
    Path("results").symlink_to(destination)
    with pytest.raises(ValueError, match="linked"):
        pilot.fetch(Run([outputs()]))
    assert not list(destination.iterdir())


def test_local_conflict_does_not_block_other_indices():
    run = Run([outputs(), outputs(0.00015)])
    first = run.folder(0)
    first.mkdir(parents=True)
    (first / "policy-0.f32").write_bytes(b"previous")
    assert pilot.fetch(run) == 1
    assert (first / "policy-0.f32").read_bytes() == b"previous"
    assert (run.folder(1) / "policy-0.f32").is_file()


def test_dev_preview_uses_project_and_omits_generated_contents(monkeypatch):
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    requests = []

    class Preview(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append((self.path, body))
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"lease_ttl_seconds":1800}')

    with HTTPServer(("127.0.0.1", 0), Preview) as server:
        thread = Thread(target=server.serve_forever, args=(0.05,), daemon=True)
        thread.start()
        try:
            client = Client(f"http://127.0.0.1:{server.server_port}", "test-key", timeout=5)
            quote = client.runs.preview(**pilot.workload("shared", 30))
        finally:
            server.shutdown()
            thread.join(timeout=5)

    assert quote["lease_ttl_seconds"] == 1800
    (path, body), = requests
    assert path == "/compute/v1/runs/preview"
    assert body["project"] is True and body["name"] == "guard-shared-30"
    assert body["outputs"] == ["results/"]
    assert len(body["commands"]) == 2
    assert body["setup_command"][-1] == "setup_guard.py"
    assert len(body["inputs"]) == 6
    assert all(set(row) == {"path", "size", "sha256"} for row in body["inputs"])


def test_price_capped_startup_race():
    fast = pilot.workload("budget", 30)
    strict = pilot.workload("economy", 30)
    assert fast.pop("startup_premium_pct") == "fastest"
    assert strict.pop("startup_premium_pct") == 0
    assert fast["max_hourly_usd"] == "0.85"
    assert fast["expected_seconds"] == 10800
    for case in (fast, strict):
        case.pop("name")
    assert fast == strict


def test_custom_image_is_bound_to_preview_and_saved_id(capsys, monkeypatch):
    first = "ghcr.io/example/guard@sha256:" + "a" * 64
    second = "ghcr.io/example/guard@sha256:" + "b" * 64

    def init(*args):
        assert pilot.main(["init", *args]) == 0
        return UUID(capsys.readouterr().out.strip())

    uid = init("--image", first)
    assert init("--image", first) == uid
    assert init() != uid and init("--image", second) != uid
    seen = []

    def preview(**spec):
        seen.append(spec)
        return {}

    def submit(run_id, **spec):
        seen.append(spec)
        return SimpleNamespace(id=run_id)

    monkeypatch.setenv("DORBIT_API_KEY", "test-only")
    monkeypatch.setattr(
        pilot,
        "Client",
        lambda *a, **k: SimpleNamespace(
            runs=SimpleNamespace(preview=preview, submit=submit)
        ),
    )
    assert pilot.main(["preview", "--image", first]) == 0
    assert pilot.main(["submit", str(uid), "--image", first]) == 0
    for opts in ([], ["--image", second]):
        with pytest.raises(ValueError, match="Conflicting"):
            pilot.main(["submit", str(uid), *opts])
    assert len(seen) == 2 and seen[0] == seen[1]
    assert seen[0]["runtime_image"] == first
    assert first not in seen[0]["name"]
    run = Run([outputs()], name=seen[0]["name"])
    run.receipt["resolved_image"] = first
    assert pilot.fetch(run) == 0
    run.receipt["resolved_image"] = second
    assert pilot.fetch(run) == 1


@pytest.mark.parametrize("ref", ["org/training:latest", "org/training@sha256:bad", ""])
def test_require_full_custom_image_digest(ref):
    with pytest.raises(SystemExit):
        pilot.main(["init", "--image", ref])


def test_only_explicit_private_submission_prompts_for_pull_token(monkeypatch, capsys):
    image = "docker.io/example/private@sha256:" + "e" * 64
    flag = ["--pull-user", "builder"]
    monkeypatch.setenv("DORBIT_API_KEY", "test-only")
    calls = []
    logins = []

    def submit(**spec):
        logins.append(spec.get("registry_auth"))
        return SimpleNamespace(id=spec["run_id"])

    monkeypatch.setattr(
        pilot.getpass, "getpass", lambda prompt: calls.append(prompt) or "pull-only"
    )
    monkeypatch.setattr(
        pilot,
        "Client",
        lambda *a, **kw: SimpleNamespace(runs=SimpleNamespace(submit=submit)),
    )
    for command in (["submit", str(uuid4())], ["preview", "--image", image]):
        with pytest.raises(SystemExit):
            pilot.main([*command, *flag])
    assert pilot.main(["submit", str(uuid4()), "--image", image]) == 0
    assert not calls and logins == [None]
    assert pilot.main(["submit", str(uuid4()), "--image", image, *flag]) == 0
    assert len(calls) == 1 and logins[1] == {
        "username": "builder",
        "password": "pull-only",
    }
    shown = capsys.readouterr()
    assert "pull-only" not in shown.out + shown.err
    assert all("pull-only" not in f.read_text() for f in Path("results").rglob("*.txt"))


def test_no_echo_fallback_for_private_login(monkeypatch):
    def fallback(prompt):
        raise pilot.getpass.GetPassWarning("No terminal")

    monkeypatch.setattr(pilot.getpass, "getpass", fallback)
    with pytest.raises(SystemExit, match="interactive terminal"):
        pilot.pull_login("builder")


def test_local_submit_timeline_survives_replay(monkeypatch):
    uid = uuid4()
    receipt = dict(
        state="completed",
        submitted_at=102,
        started_at=104,
        billing="settled",
        charged_usd="0.02",
        items=[
            dict(
                launch_width=3,
                ready_seconds=18,
                first_step_upper_seconds=24,
                first_step_done_upper_seconds=26,
            )
        ],
    )
    assert pilot.timings(uid, receipt)["submit_to_ready_s"] is None
    times = iter([100, 103, 162])
    monkeypatch.setattr(pilot, "time", SimpleNamespace(time=lambda: next(times)))
    for event in ("submit", "accept", "submit", "accept", "fetch", "fetch"):
        pilot.stamp(uid, event)
    assert pilot.timings(uid, receipt) == dict(
        state="completed",
        first_job_launch_width=3,
        submit_to_accept_s=3,
        submit_to_worker_s=4,
        server_queue_s=2,
        submit_to_ready_s=22,
        submit_to_training_upper_s=28,
        submit_to_first_update_upper_s=30,
        submit_to_verified_fetch_s=62,
        billing="settled",
        charged_usd="0.02",
    )
    assert (
        pilot.timings(uid, {"state": "queued", "items": []})["submit_to_ready_s"]
        is None
    )


def test_read_only_timing_cli(monkeypatch, capsys):
    uid = uuid4()
    monkeypatch.setenv("DORBIT_API_KEY", "placeholder")
    run = SimpleNamespace(status=lambda: {"state": "queued", "items": []})
    monkeypatch.setattr(
        pilot,
        "Client",
        lambda *a, **k: SimpleNamespace(runs=SimpleNamespace(get=lambda _id: run)),
    )
    assert pilot.main(["timings", str(uid)]) == 0
    assert json.loads(capsys.readouterr().out)["state"] == "queued"


def test_timed_guard_checks_an_actual_five_minute_training_loop():
    spec = pilot.workload("timed", 30)
    command = spec["commands"][0]
    assert (
        command[command.index("--seconds") + 1] == "300"
        and "--iterations" not in command
    )
    assert spec["expected_seconds"] == 300 and spec["name"] == "guard-timed-300"
    with pytest.raises(ValueError):
        pilot.workload("timed", 100)
    files = {k.removeprefix("results/"): v for k, v in outputs(iterations=560).items()}
    data = json.loads(files["metrics-0.json"])
    data["train_s"] = 299.9
    files["metrics-0.json"] = json.dumps(data).encode()
    with pytest.raises(ValueError):
        pilot.verify_timed(files, 0, "0.0003")
    data["train_s"] = 300.05
    files["metrics-0.json"] = json.dumps(data).encode()
    assert pilot.verify_timed(files, 0, "0.0003") == 560


@pytest.mark.parametrize("data", [b"[]", b"null", b'{"train_s": "300", "iterations": 5}'])
def test_invalid_timed_metrics_are_unverified(data):
    with pytest.raises(ValueError, match="five-minute"):
        pilot.verify_timed({"metrics-0.json": data}, 0, "0.0003")


def test_five_rates_on_two_gpus_verify_by_task_index():
    job = pilot.workload("pool", 30)
    assert job["gpu_count"] == 2 and len(job["commands"]) == 5
    token = uuid4()
    files = {}
    for task in (2, 0, 3, 4, 1):
        cmd = job["commands"][task]
        rate = cmd[cmd.index("--learning-rate") + 1]
        assert rate == pilot.POOL_RATES[task]
        files.update(outputs(float(rate), task=task, setup=token))
    run = Run([files], name="guard-pool-30")
    assert pilot.fetch(run) == 0
    assert (run.folder(0) / "policy-4.f32").is_file()
    del files["results/metrics-3.json"]
    assert pilot.fetch(Run([files], name="guard-pool-30")) == 1


def test_five_rates_on_single_gpu_leases_use_the_same_work():
    split = pilot.workload("split", 30)
    pool = pilot.workload("pool", 30)
    for field in ("commands", "inputs", "runtime_image", "setup", "max_total_usd",
                  "expected_seconds", "max_launch_width", "models"):
        assert split[field] == pool[field]
    assert split["gpu_count"] == 1 and split["max_parallel"] == 2
    assert split["max_hourly_usd"] == "1.40"
    ids = [uuid4(), uuid4()]
    files = [outputs(float(rate), setup=ids[i % 2]) for i, rate in enumerate(pilot.POOL_RATES)]
    assert pilot.fetch(Run(files, name="guard-split-30")) == 0
    incomplete = [files[0], {}, {}, files[3], {}]
    assert pilot.fetch(Run(incomplete, name="guard-split-30")) == 1
    assert pilot.fetch(Run(files[::-1], name="guard-split-30")) == 1


def test_cli_fetch_fifth_split_job(monkeypatch):
    run = Run([outputs(float(rate)) for rate in pilot.POOL_RATES], name="guard-split-30")
    monkeypatch.setenv("DORBIT_API_KEY", "placeholder")
    monkeypatch.setattr(
        pilot, "Client",
        lambda *a, **k: SimpleNamespace(runs=SimpleNamespace(get=lambda _id: run)),
    )
    assert pilot.main(["fetch", str(run.id), "--index", "4"]) == 0
    assert run.calls == [4]
    with pytest.raises(SystemExit):
        pilot.main(["fetch", str(run.id), "--index", "5"])


def test_unknown_run_keeps_recognized_files_without_claiming_verification():
    run = Run([outputs(task=4) | {"results/../escape": b"bad"}], name=None)
    assert pilot.fetch(run) == 1
    assert (run.folder(0) / "policy-4.f32").exists()
    assert not list(Path().rglob("escape"))


def test_two_distinct_device_observations_required_for_comparison(capsys):
    files = [outputs(float(rate)) for rate in pilot.POOL_RATES]
    for i, group in enumerate(files):
        key = "results/metrics-0.json"
        group[key] = json.dumps(dict(json.loads(group[key]), device=str(i % 2))).encode()
    run = Run(files, name="guard-split-30", state="completed")
    run.receipt["lease_charges"] = [{}, {}]
    assert pilot.fetch(run) == 0
    assert "Distinct GPU IDs observed: 2" in capsys.readouterr().out
    run.receipt["lease_charges"] = [{}]
    assert pilot.fetch(run) == 0
    assert "comparison unconfirmed" in capsys.readouterr().out

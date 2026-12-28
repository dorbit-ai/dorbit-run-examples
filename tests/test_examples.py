"""Unpaid paths, clean error messages and retries using saved Run IDs."""

import hashlib
import json
from types import SimpleNamespace
from uuid import UUID, uuid4

import httpx
import pytest

import compare
import debug
import pilot
import quickstart


@pytest.fixture(autouse=True)
def local(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("DORBIT_API_KEY", raising=False)


@pytest.mark.parametrize("module", [quickstart, debug, pilot])
def test_init_without_auth_and_repeat(module, capsys):
    module.main(["init"])
    first = UUID(capsys.readouterr().out.strip())
    module.main(["init"])
    assert UUID(capsys.readouterr().out.strip()) == first
    module.main(["init", "--trial", "2"])
    assert UUID(capsys.readouterr().out.strip()) != first


@pytest.mark.parametrize("module", [quickstart, debug, pilot])
def test_missing_key_without_network(module, monkeypatch, capsys):
    monkeypatch.setattr(module, "Client", lambda *a, **kw: pytest.fail("unexpected request"))
    with pytest.raises(SystemExit):
        module.main(["preview"])
    assert "DORBIT_API_KEY" in capsys.readouterr().err


@pytest.mark.parametrize("module", [quickstart, debug])
def test_only_explicit_submit_and_reuse_id_on_lost_response(module, monkeypatch, capsys):
    attempts = []
    previews = []

    def submit(*, run_id, **job):
        attempts.append((run_id, job))
        if len(attempts) == 1:
            raise httpx.ReadTimeout("test transport error")
        return SimpleNamespace(id=run_id)

    def client(url, key, **kwargs):
        assert url == "https://dev.dorbit.ai/api/compute/v1"
        assert key == "test-key"
        return SimpleNamespace(runs=SimpleNamespace(
            preview=lambda **job: previews.append(job) or {"dry_run": True},
            submit=submit,
        ))

    monkeypatch.setenv("DORBIT_API_KEY", "test-key")
    monkeypatch.setattr(module, "Client", client)
    module.main(["preview"])
    assert not attempts
    assert len(previews) == 1
    assert json.loads(capsys.readouterr().out)["dry_run"]
    uid = uuid4()
    with pytest.raises(SystemExit, match=f"status {uid}"):
        module.main(["submit", str(uid)])
    notice = capsys.readouterr().out
    assert "USD 0.80" in notice and str(uid) in notice
    assert "test-key" not in notice
    module.main(["submit", str(uid)])
    assert attempts == [(uid, previews[0]), (uid, previews[0])]


def test_single_file_and_result(monkeypatch, capsys):
    assert list(quickstart.job()["inputs"]) == ["train.py"]
    uid = uuid4()
    run = SimpleNamespace(
        status=lambda: {"state": "completed"},
        outputs=lambda: {"result.json": b'{"final_loss":0.003}'},
    )
    runs = SimpleNamespace(get={uid: run}.__getitem__)
    monkeypatch.setattr(quickstart, "Client", lambda *a: SimpleNamespace(runs=runs))
    monkeypatch.setenv("DORBIT_API_KEY", "test-key")
    quickstart.main(["result", str(uid)])
    assert json.loads(capsys.readouterr().out)["final_loss"] == 0.003


def test_shared_debug_separates_ids_and_task_logs(monkeypatch, capsys):
    debug.main(["init"])
    first = UUID(capsys.readouterr().out.strip())
    debug.main(["init", "--shared"])
    second = UUID(capsys.readouterr().out.strip())
    assert first != second
    spec = debug.example(shared=True)
    assert spec["gpu_count"] == 2 and len(spec["commands"]) == 2
    assert "command" not in spec and spec["debug_seconds"] == 120
    run = SimpleNamespace(follow_logs=lambda **kw: [f'{kw["stream"]} task {kw["task"]}'])
    monkeypatch.setenv("DORBIT_API_KEY", "test-key")
    monkeypatch.setattr(debug, "Client", lambda *a, **kw: SimpleNamespace(
        runs=SimpleNamespace(get={second: run}.__getitem__)))
    debug.main(["logs", str(second), "--task", "1"])
    assert capsys.readouterr().out == "stderr task 1"


@pytest.mark.parametrize("provider", ["salad", "hyperstack"])
@pytest.mark.parametrize("action", ["init", "preview", "submit"])
def test_compare_rejects_unsupported_clouds_before_work(action, provider, monkeypatch):
    monkeypatch.setattr(compare, "Client", lambda *a, **k: pytest.fail("created a client"))
    monkeypatch.setattr(compare, "ticket", lambda *a, **k: pytest.fail("reserved a trial ID"))
    args = [action, provider] + ([str(uuid4())] if action == "submit" else [])
    with pytest.raises(SystemExit) as error:
        compare.main(args)
    assert error.value.code == 2


def test_compare_tracks_ids_by_provider_and_trial(capsys):
    def allocated(provider, trial=1):
        compare.main(["init", provider, "--trial", str(trial)])
        return UUID(capsys.readouterr().out.strip())

    first = allocated("runpod")
    assert first == allocated("runpod")
    assert len({first, allocated("vast"), allocated("runpod", 2)}) == 3


@pytest.fixture
def market(monkeypatch):
    monkeypatch.setenv("DORBIT_API_KEY", "test-key")
    quotes, submissions = [], []

    def preview(**spec):
        quotes.append(spec)
        return {
            "compatible": True,
            "resolved_image": spec["runtime_image"],
            "choices": [{"provider": spec["clouds"][0], "model": (spec["models"] or [None])[0]}],
        }

    def submit(*, run_id, **spec):
        submissions.append((run_id, spec))
        return SimpleNamespace(id=run_id)

    runs = SimpleNamespace(preview=preview, submit=submit)
    monkeypatch.setattr(compare, "Client", lambda *a, **kw: SimpleNamespace(runs=runs))
    return runs, quotes, submissions


def test_compare_identical_smoke_commands_and_one_explicit_submit(market):
    _, quotes, submissions = market
    for provider in compare.PROVIDERS:
        assert compare.main(["preview", provider]) == 0
    assert not submissions
    assert [q["clouds"] for q in quotes] == [[p] for p in compare.PROVIDERS]
    for q in quotes:
        assert q | {"clouds": []} == quotes[0] | {"clouds": []}
        assert q["runtime_image"] == compare.IMAGE and q["max_launch_width"] == 1
        assert "secrets" not in q and "registry_auth" not in q
    compile(quotes[0]["command"][2], "<gpu-check>", "exec")
    uid = uuid4()
    options = ["--model", "RTX5090_PCIE_32GB", "--max-total-usd", "1.20"]
    assert compare.main(["submit", "vast", str(uid), *options]) == 0
    assert quotes[-1]["models"] == ["RTX5090_PCIE_32GB"]
    assert quotes[-1]["max_total_usd"] == "1.20"
    assert submissions == [(uid, quotes[-1])]


@pytest.mark.parametrize("change", [
    {"compatible": False},
    {"admission_blocker": "credit"},
    {"choices": []},
    {"choices": [{"provider": "runpod"}, {"provider": "vast"}]},
    {"resolved_image": "a different image"},
])
def test_compare_requires_matching_quote_before_spending(market, change):
    runs, _, submissions = market
    original = runs.preview
    runs.preview = lambda **spec: original(**spec) | change
    with pytest.raises(SystemExit, match="No matching preview"):
        compare.main(["submit", "runpod", str(uuid4())])
    assert not submissions


def test_compare_keeps_failures_and_distinguishes_settled_charge(market, capsys):
    def run(receipt):
        return SimpleNamespace(
            id=uuid4(), wait=lambda *, timeout: receipt,
            outputs=lambda: {"check.json": b'{"count":1,"gpu":"GPU"}'},
        )

    success = run({
        "items": [{"choice": {"provider": "runpod", "model": "TEST"},
                   "ready_seconds": 28, "command_seconds": 30}],
        "submitted_at": 50, "finished_at": 88, "state": "completed",
        "cleanup": "confirmed", "billing": "settled", "charged_usd": "0.01",
    })
    failure = run({"state": "failed", "reason": "not_dispatched", "billing": "settled",
                   "charged_usd": "0.00", "cleanup": "confirmed"})
    incomplete = run({"state": "failed", "charged_usd": "0.00"})
    runs, quotes, submissions = market
    runs.get = {r.id: r for r in [success, failure, incomplete]}.__getitem__
    assert compare.main(["report", str(success.id)]) == 0
    row = json.loads(capsys.readouterr().out)
    assert row["dev_charged_usd"] == "0.01" and row["verified"]
    assert row["submitted_to_settled_seconds"] == 38
    assert row["ready_seconds"] == 28 and row["command_seconds"] == 30
    assert compare.main(["report", str(failure.id), str(incomplete.id)]) == 1
    failed, pending = map(json.loads, capsys.readouterr().out.splitlines())
    assert failed["reason"] == "not_dispatched" and failed["dev_charged_usd"] == "0.00"
    assert pending["dev_charged_usd"] is None
    assert not quotes and not submissions


def test_compare_reports_timeout_and_output_failure_without_new_runs(market, capsys):
    def timeout(*, timeout):
        assert timeout == 2000
        raise TimeoutError("unavailable")

    unavailable = SimpleNamespace(id=uuid4(), wait=timeout)
    expired = SimpleNamespace(
        id=uuid4(), wait=lambda **k: {
            "state": "completed", "billing": "settled", "cleanup": "confirmed",
            "charged_usd": "0.02",
        },
        outputs=lambda: {},
    )
    runs, quotes, submissions = market
    runs.get = {r.id: r for r in (unavailable, expired)}.__getitem__
    assert compare.main(["report", str(unavailable.id), str(expired.id)]) == 1
    first, second = map(json.loads, capsys.readouterr().out.splitlines())
    assert first["error"] == "TimeoutError"
    assert second["dev_charged_usd"] == "0.02" and not second["verified"]
    assert not quotes and not submissions


def test_training_provider_trial_preserves_smoke_ids(market, capsys):
    _, quotes, submissions = market
    compare.main(["init", "runpod"])
    smoke = UUID(capsys.readouterr().out.strip())
    compare.main(["init", "runpod", "--train"])
    uid = UUID(capsys.readouterr().out.strip())
    assert smoke != uid
    compare.main(["init", "runpod", "--train"])
    assert str(uid) == capsys.readouterr().out.strip()
    compare.main(["preview", "runpod", "--train"])
    assert not submissions
    spec = quotes[0]
    assert spec["runtime_image"] == compare.IMAGE
    assert spec["command"] == ["/opt/conda/bin/python3", "train.py"]
    assert spec["outputs"] == ["check.json"]
    assert list(spec["inputs"]) == ["train.py"]
    source = spec["inputs"]["train.py"]
    compile(source, "train.py", "exec")
    # Keep the measured workload byte-for-byte reproducible.
    assert hashlib.sha256(source).hexdigest() == (
        "49e78b5078b3d7451e6bac9ae2568559e570b1a2c2c51af02db4e2fd29a27e3b"
    )
    assert spec["min_disk_gib"] == 24 and spec["max_launch_width"] == 1
    assert spec["expected_seconds"] == 75 and spec["timeout_seconds"] == 135
    compare.main(["submit", "runpod", str(uid), "--train"])
    assert submissions == [(uid, spec)]
    assert quotes[-1] == spec


def test_compare_training_requires_pinned_image_and_smoke_remains_default(market):
    _, quotes, submissions = market
    with pytest.raises(SystemExit):
        compare.main(["submit", "vast", str(uuid4()), "--train", "--image", compare.IMAGE])
    assert not submissions and not quotes
    smoke = compare.job(SimpleNamespace(
        provider="vast", image=compare.IMAGE, model=None, max_hourly_usd="1.50", max_total_usd="1.00"
    ))
    assert "inputs" not in smoke and smoke["command"] == ["python3", "-c", compare.CHECK]


def test_training_report_covers_queue_and_all_charges_on_failure(market, capsys):
    runs, _, submissions = market
    charges = [
        {"charged_usd": "0.01", "billed_seconds": 60, "hourly_usd": "0.60"},
        {"charged_usd": "0.04", "billed_seconds": 120, "hourly_usd": "1.20"},
    ]
    summary = {"count": 1, "gpu": "test GPU", "loss": 0.124, "updates": 2000, "duration": 65.2}
    item = {
        "queue_wait_seconds": 2, "ready_seconds": 11, "command_seconds": 14,
        "command_duration_seconds": 69, "retries": 1,
    }
    receipt = {
        "state": "completed", "items": [item], "lease_charges": charges,
        "submitted_at": 10, "started_at": 13, "finished_at": 100,
        "charged_usd": "0.05", "cleanup": "confirmed", "billing": "settled",
    }
    run = SimpleNamespace(
        id=uuid4(), wait=lambda **kw: receipt,
        outputs=lambda: {"check.json": json.dumps(summary).encode()},
    )
    runs.get = {run.id: run}.__getitem__
    assert compare.main(["report", str(run.id), "--train"]) == 0
    row = json.loads(capsys.readouterr().out)
    for key in ("gpu", "loss", "updates", "duration"):
        assert row[key] == summary[key]
    assert row["verified"] and row["command_duration_seconds"] == 69
    item.update(failure_stage="output_collection", failure_reason="upload_failed")
    receipt.update(state="failed", reason="partial_result")
    assert compare.main(["report", str(run.id)]) == 1
    row = json.loads(capsys.readouterr().out)
    assert row["reason"] == "partial_result"
    assert row["failure_stage"] == "output_collection" and row["failure_reason"] == "upload_failed"
    assert row["submission_queue_seconds"] == 3 and row["queue_wait_seconds"] == 2
    assert row["retries"] == 1 and row["lease_charges"] == charges
    assert row["dev_charged_usd"] == "0.05" and not row["verified"]
    assert not submissions


@pytest.mark.parametrize("bad", [{"duration": 1}, {"loss": float("nan")}, {"updates": 101}, {}])
def test_incomplete_or_invalid_training_metrics_cannot_verify(bad):
    check = {"count": 1, "gpu": "test GPU"}
    if bad:
        check.update({"duration": 65, "updates": 200, "loss": 1} | bad)
    run = SimpleNamespace(
        id=uuid4(), wait=lambda **kw: {"state": "completed"},
        outputs=lambda: {"check.json": json.dumps(check).encode()},
    )
    assert not compare.measure(run, train=True)["verified"]


def test_compare_reports_api_code_without_remote_message(market, capsys):
    runs, quotes, submissions = market

    def missing(uid):
        raise compare.DorbitError(404, "run_not_found", "private remote text")

    runs.get = missing
    assert compare.main(["report", str(uuid4())]) == 1
    output = capsys.readouterr().out
    assert "private remote text" not in output
    assert json.loads(output)["code"] == "run_not_found"
    assert json.loads(output)["status"] == 404
    assert not quotes and not submissions


def test_compare_declines_mismatched_gpu(market):
    runs, _, submissions = market
    preview = runs.preview
    runs.preview = lambda **s: preview(**s) | {"choices": [{"provider": "vast", "model": "other"}]}
    with pytest.raises(SystemExit, match="No matching preview"):
        compare.main(["submit", "vast", str(uuid4()), "--model", "RTX5090_PCIE_32GB"])
    assert not submissions

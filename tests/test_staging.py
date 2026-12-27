"""The staging example uses local synthetic inputs, with no live account."""

import hashlib
from types import SimpleNamespace
from uuid import UUID, uuid4

import pytest

import staging


def test_control_and_staged_inputs_are_identical():
    control = staging.workload(staging=False)
    job = staging.workload(retention=7200)
    assert control["inputs"] == job["inputs"]
    assert control["setup"] == job["setup"]
    assert control["commands"] == job["commands"]
    dataset = job["inputs"]["dataset.bin"]
    assert len(dataset) == 64 << 20
    assert hashlib.sha256(dataset).hexdigest() in job["setup"][-1]
    assert "staging_retention_seconds" not in control
    assert not control["staging"] and job["staging"]
    assert job["staging_retention_seconds"] == 7200
    assert job["runtime_image"] == staging.IMAGE
    assert staging.workload(provider="runpod")["clouds"] == ["runpod"]


def test_init_does_not_submit_or_require_credentials(monkeypatch, tmp_path, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("DORBIT_API_KEY", raising=False)

    def init(n):
        assert staging.main(["init", str(n)]) == 0
        return UUID(capsys.readouterr().out.strip())

    assert init(1) == init(1) != init(2)


def test_delete_requires_explicit_dataset_uuid(monkeypatch):
    calls = []
    uid = uuid4()
    monkeypatch.setenv("DORBIT_API_KEY", "fixture")
    client = SimpleNamespace(runs=SimpleNamespace(delete_staging=calls.append))
    monkeypatch.setattr(staging, "Client", lambda *a, **kw: client)
    for args in (["delete"], ["delete", "invalid"], ["preview", "--retention", "1"]):
        with pytest.raises(SystemExit):
            staging.main(args)
    assert not calls
    assert staging.main(["delete", str(uid)]) == 0
    assert calls == [uid]

def test_wait_retries_locally_and_records_verified_fetch(monkeypatch, tmp_path, capsys):
    import json
    from time import time

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DORBIT_API_KEY", "fixture")
    uid = uuid4()
    attempts = []

    def wait(timeout):
        attempts.append(timeout)
        if len(attempts) < 2:
            raise TimeoutError
        return {"state": "completed", "items": [{"cache_outcome": "hit"}]}

    run = SimpleNamespace(id=uid, wait=wait, outputs=lambda: {"results/a": b"x"})
    client = SimpleNamespace(runs=SimpleNamespace(get=lambda i: run))
    monkeypatch.setattr(staging, "Client", lambda *a, **kw: client)
    def verify(data, *a):
        assert data == {"a": b"x"}

    monkeypatch.setattr(staging.pilot, "verify", verify)
    staging.pilot.clock_path(uid, "submit").write_text(str(time() - 2))
    with pytest.raises(SystemExit, match=f"Resume with python staging.py wait {uid}"):
        staging.main(["wait", str(uid), "--timeout", "300"])
    assert not staging.pilot.clock_path(uid, "fetch").exists()
    assert staging.main(["wait", str(uid)]) == 0
    assert attempts == [300, 3600]
    result = json.loads(capsys.readouterr().out)
    assert result["submit_to_verified_fetch_s"] >= 2
    assert result["verified"] and result["cache_outcome"] == "hit"


def test_interrupted_save_never_publishes_partial_result(monkeypatch, tmp_path):
    import common

    dest = tmp_path / "file"
    with monkeypatch.context() as m:
        def interrupted(*args):
            raise OSError("disk full")

        m.setattr(common.os, "fsync", interrupted)
        with pytest.raises(OSError):
            staging.pilot.save(dest, b"new data")
    assert not dest.exists()
    staging.pilot.save(dest, b"new data")
    staging.pilot.save(dest, b"new data")
    with pytest.raises(ValueError, match="Conflicting"):
        staging.pilot.save(dest, b"other data")
    assert dest.read_bytes() == b"new data"


def test_concurrent_init_returns_one_complete_uuid(monkeypatch, tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    monkeypatch.chdir(tmp_path)
    with ThreadPoolExecutor(max_workers=6) as pool:
        ids = list(pool.map(lambda n: staging.ticket("staging", 16), range(20)))
    assert len(set(ids)) == 1


def test_preview_explains_hourly_cap_without_resubmitting(monkeypatch, capsys):
    import json

    monkeypatch.setenv("DORBIT_API_KEY", "fixture")
    requests = []

    def preview(**job):
        requests.append((job["max_hourly_usd"], job["max_total_usd"]))
        if len(requests) == 1:
            return dict(wait_reason="hourly_cap", lowest_observed_hourly_usd="1.534348")
        return dict(wait_reason=None, compatible=1)

    client = SimpleNamespace(runs=SimpleNamespace(preview=preview))
    monkeypatch.setattr(staging, "Client", lambda *a, **kw: client)
    args = ["preview", "--provider", "runpod"]
    assert staging.main(args) == 0
    report = json.loads(capsys.readouterr().out)
    assert "--max-hourly-usd 1.54" in report["hint"]
    assert requests == [("1.50", "0.80")]
    assert staging.main([*args, "--max-hourly-usd", "1.54"]) == 0
    assert "hint" not in json.loads(capsys.readouterr().out)
    assert requests == [("1.50", "0.80"), ("1.54", "0.80")]


@pytest.mark.parametrize("amount", ["0", "0.00", "-1", "1.534348", "1e1", "NaN"])
def test_invalid_hourly_limit_is_rejected_locally(amount):
    with pytest.raises(SystemExit) as exc:
        staging.main(["preview", "--max-hourly-usd", amount])
    assert exc.value.code == 2


def test_expensive_preview_explains_total_limit(monkeypatch):
    monkeypatch.setenv("DORBIT_API_KEY", "fixture")

    def preview(**job):
        raise staging.DorbitError(
            400, "no_affordable_plan",
            "At least USD 1.15 is required for one lease at these limits", "max_total_usd",
        )

    client = SimpleNamespace(runs=SimpleNamespace(preview=preview))
    monkeypatch.setattr(staging, "Client", lambda *a, **kw: client)
    with pytest.raises(SystemExit, match=r"USD 0.80 total cap.*USD 1.15.*lower hourly cap"):
        staging.main(["preview", "--max-hourly-usd", "5.00"])

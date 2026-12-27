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

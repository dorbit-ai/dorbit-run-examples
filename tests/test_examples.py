"""Unpaid paths, clean error messages and retries using saved Run IDs."""

import json
from types import SimpleNamespace
from uuid import UUID, uuid4

import httpx
import pytest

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

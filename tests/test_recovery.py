import json
import os
import subprocess
import sys
from types import SimpleNamespace
from uuid import UUID, uuid4

import pytest
import recovery


@pytest.fixture(autouse=True)
def local(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("DORBIT_API_KEY", raising=False)
    monkeypatch.setattr(recovery, "Client", lambda *args: pytest.fail("Unexpected network call"))


def test_init_reuses_saved_id_offline_and_rejects_combined_actions(capsys):
    recovery.main(["--init"])
    uid = UUID(capsys.readouterr().out.strip())
    recovery.main(["--init"])
    assert UUID(capsys.readouterr().out.strip()) == uid
    for args in (
        ["--init", "--submit", str(uid)],
        ["--submit", "invalid"],
        ["--follow", str(uid), "--submit", str(uid)],
    ):
        with pytest.raises(SystemExit) as exc:
            recovery.main(args)
        assert exc.value.code == 2


def test_default_preview_and_submit_warns_before_charging(monkeypatch, capsys):
    uid = uuid4()
    submitted = []
    previews = []

    def submit(*, run_id, **spec):
        notice = capsys.readouterr().out
        assert str(uid) in notice and "USD 1.00 total cap" in notice
        assert "restart" in notice and "dummy" not in notice
        submitted.append((run_id, spec))
        return SimpleNamespace(id=uid, wait=lambda: {"state": "completed"})

    runs = SimpleNamespace(submit=submit, preview=lambda **spec: previews.append(spec) or {})
    monkeypatch.setenv("DORBIT_API_KEY", "dummy")
    monkeypatch.setattr(recovery, "Client", lambda *args: SimpleNamespace(runs=runs))
    recovery.main([])
    assert not submitted
    assert previews == [recovery.job()]
    assert previews[0]["max_total_usd"] == "1.00" and previews[0]["max_restarts"] == 1
    assert previews[0]["timeout_seconds"] == 600
    assert json.loads(capsys.readouterr().out) == {}
    recovery.main(["--submit", str(uid)])
    assert submitted == [(uid, previews[0])]
    assert '"state": "completed"' in capsys.readouterr().out


@pytest.mark.parametrize("action,state", [("--submit", "failed"), ("--follow", "cancelled")])
def test_unsuccessful_run_prints_receipt_and_exits_nonzero(monkeypatch, capsys, action, state):
    uid = uuid4()
    run = SimpleNamespace(id=uid, wait=lambda: {"state": state, "charged_usd": "0.12"})

    def get(run_id):
        assert run_id == uid
        return run

    if action == "--submit":
        runs = SimpleNamespace(submit=lambda **spec: run)
    else:
        runs = SimpleNamespace(get=get)
    monkeypatch.setenv("DORBIT_API_KEY", "dummy")
    monkeypatch.setattr(recovery, "Client", lambda *args: SimpleNamespace(runs=runs))
    with pytest.raises(SystemExit, match=f"{uid} {state}"):
        recovery.main([action, str(uid)])
    assert '"charged_usd": "0.12"' in capsys.readouterr().out


@pytest.mark.parametrize("resume", [False, True])
def test_counter_loads_and_advances_checkpoint(tmp_path, resume):
    job = recovery.job()
    if resume:
        (tmp_path / job["checkpoint"]).write_text('{"step": 8}')
    program = job["command"][-1].replace("time.sleep(1)", "pass")
    result = subprocess.run(
        [sys.executable, "-c", program],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        env=dict(os.environ, DORBIT_RESTART_COUNT=str(int(resume))),
        check=True,
    )
    assert f"starting at step {8 if resume else 0}" in result.stdout
    assert json.loads((tmp_path / "result.json").read_text()) == {
        "attempt": int(resume),
        "step": 20,
    }
    assert json.loads((tmp_path / "progress.json").read_text()) == {"step": 20}

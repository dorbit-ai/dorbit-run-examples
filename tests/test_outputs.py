"""Offline checks for the GPU pool example and early downloads."""

import json
import sys
from itertools import count
from types import SimpleNamespace
from uuid import UUID, uuid4

import numpy as np
import pytest

import outputs
import pilot


@pytest.fixture(autouse=True)
def local(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("DORBIT_API_KEY", raising=False)
    monkeypatch.setattr(outputs, "Client", lambda *args: pytest.fail("Unexpected network call"))


def test_preview_is_default_and_id_creation_is_offline(capsys, monkeypatch):
    outputs.main(["--init"])
    uid = UUID(capsys.readouterr().out.strip())
    outputs.main(["--init"])
    assert UUID(capsys.readouterr().out.strip()) == uid
    with pytest.raises(SystemExit):
        outputs.main([])
    seen = []
    runs = SimpleNamespace(preview=lambda **job: seen.append(job) or {"output_backend": "s3"})
    monkeypatch.setenv("DORBIT_API_KEY", "dummy")
    monkeypatch.setattr(outputs, "Client", lambda *args: SimpleNamespace(runs=runs))
    outputs.main([])
    assert seen == [outputs.job()]
    assert json.loads(capsys.readouterr().out) == {"output_backend": "s3"}
    spec = seen[0]
    assert spec["runtime_image"] == pilot.IMAGE
    assert len(spec["commands"]) == 5 and all(c[0] == pilot.PYTHON for c in spec["commands"])
    assert (spec["gpu_count"], spec["gpus_per_command"]) == (2, 1)
    assert spec["outputs"] == ["tasks/{task}/", "models/"]
    assert spec["max_total_usd"] == "1.50"
    assert spec["output_retention_seconds"] == 86400


def test_workload_produces_separate_scores_and_models_offline(monkeypatch, tmp_path):
    # Run the embedded program over tiny local arrays without installing PyTorch.
    rng = np.random.default_rng(42)

    def random_tensor(*shape, device):
        assert device == "cuda"
        return rng.standard_normal(shape).astype(np.float16)

    substitute = SimpleNamespace(
        manual_seed=lambda seed: None,
        randn=random_tensor,
        zeros_like=np.zeros_like,
        cuda=SimpleNamespace(synchronize=lambda: None),
    )
    monkeypatch.setitem(sys.modules, "torch", substitute)
    spec = outputs.job()
    for task, command in enumerate(spec["commands"]):
        folder = tmp_path / "tasks" / str(task)
        folder.mkdir(parents=True)
        monkeypatch.setenv("DORBIT_OUTPUT_DIR", str(folder))
        monkeypatch.setenv("DORBIT_TASK_INDEX", str(task))
        monkeypatch.setattr(sys, "argv", command[2:])
        with monkeypatch.context() as context:
            context.setattr(outputs.time, "monotonic", count(step=3).__next__)
            exec(spec["inputs"]["fit.py"], {})
        score = json.loads((folder / "score.json").read_text())
        assert score["task"] == task and score["rate"] == outputs.RATES[task]
        assert score["steps"] > 0 and np.isfinite(score["mse"])
        weights = json.loads((tmp_path / "models" / f"weights-{task}.json").read_text())
        assert np.asarray(weights).shape == (64, 1)


class Run:
    def __init__(self, final="completed"):
        self.id = uuid4()
        self.events = []
        self.state = None
        self.poll = iter([("queued", []), ("running", [1]), ("running", [1, 0]),
                          (final, list(range(5)) if final == "completed" else [1, 0])])

    def status(self):
        self.state, indices = next(self.poll)
        files = {f"tasks/{i}/score.json": {} for i in indices}
        if self.state == "completed":
            files.update({f"models/weights-{i}.json": {} for i in indices})
        return {"state": self.state, "items": [{"outputs": files}] if files else [], "charged_usd": "0.12"}

    def download(self, name, target):
        task = int(name.split("/")[1])
        assert target.parent.name == f"task-{task}"
        target.write_text(json.dumps({"task": task, "rate": outputs.RATES[task], "mse": 0.2}))
        self.events.append((self.state, task))
        return target

    def download_outputs(self, target):
        target.mkdir()
        self.events.append((self.state, target.name))
        return target


def test_early_scores_and_final_outputs_survive_reconnect(monkeypatch, tmp_path):
    run = Run()
    submitted = []
    calls = []

    def submit(*, run_id, **job):
        submitted.append((run_id, job))
        return run

    def get(uid):
        assert uid == run.id
        return run

    monkeypatch.setenv("DORBIT_API_KEY", "dummy")
    monkeypatch.setattr(outputs.time, "sleep", calls.append)
    monkeypatch.setattr(outputs, "Client", lambda *args: SimpleNamespace(
        runs=SimpleNamespace(get=get, submit=submit)))
    outputs.main(["--submit", str(run.id)])
    assert run.events == [
        ("running", 1), ("running", 0), ("completed", 2), ("completed", 3),
        ("completed", 4), ("completed", "final"),
    ]
    assert calls == [3, 3, 3]
    run.poll = iter([("completed", list(range(5)))])
    outputs.main(["--follow", str(run.id)])
    assert submitted == [(run.id, outputs.job())]
    folders = list((tmp_path / "results" / str(run.id)).glob("sweep-*"))
    assert len(folders) == 2
    for folder in folders:
        assert (folder / "final").is_dir()
        assert len(list(folder.glob("task-*/score.json"))) == 5


def test_partial_run_keeps_saved_scores_and_reports_failure(monkeypatch, tmp_path):
    run = Run("failed")
    monkeypatch.setattr(outputs.time, "sleep", lambda _: None)
    with pytest.raises(SystemExit, match="incomplete"):
        outputs.collect(run)
    assert run.events == [("running", 1), ("running", 0), ("failed", "final")]
    assert len(list(tmp_path.rglob("score.json"))) == 2

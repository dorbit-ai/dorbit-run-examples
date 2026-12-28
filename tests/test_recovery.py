import json
import os
import subprocess
import sys

import pytest
import recovery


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

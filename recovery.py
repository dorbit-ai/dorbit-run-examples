"""Preview a replay-safe job or submit explicitly with a stable Run ID."""

import argparse
import json
from uuid import UUID

from common import DEV, dev_key

from dorbit import Client

PROGRAM = """
import json, os, time
from pathlib import Path

checkpoint = Path("progress.json")
attempt = int(os.environ.get("DORBIT_RESTART_COUNT", 0))
step = json.loads(checkpoint.read_text())["step"] if attempt else 0
if type(step) is not int or not 0 <= step <= 20:
    raise ValueError("Invalid saved step")
print(f"attempt {attempt} starting at step {step}", flush=True)
for i in range(step + 1, 21):
    time.sleep(1)
    temp = Path("progress.tmp")
    temp.write_text(json.dumps({"step": i}))
    os.replace(temp, checkpoint)
Path("result.json").write_text(json.dumps({"attempt": attempt, "step": 20}))
"""


def job():
    return {
        "name": "resumable-counter",
        "command": ["python", "-u", "-c", PROGRAM],
        "checkpoint": "progress.json",
        "outputs": ["result.json"],
        "image": "dorbitai/run-base:pytorch-2.8.0-cu128-r2",
        "clouds": ["vast"],
        "max_restarts": 1,
        "expected_seconds": 20,
        "timeout_seconds": 600,
        "max_hourly_usd": "1.50",
        "max_total_usd": "1.00",
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--submit",
        type=UUID,
        metavar="RUN_ID",
        help="Authorize a paid Run with this UUID",
    )
    args = parser.parse_args(argv)
    runs = Client(DEV, dev_key(parser)).runs
    if args.submit:
        run = runs.submit(run_id=args.submit, **job())
        print(f"Accepted {run.id}", flush=True)
        print(json.dumps(run.wait(), indent=2))
    else:
        print(json.dumps(runs.preview(**job()), indent=2))


if __name__ == "__main__":
    main()

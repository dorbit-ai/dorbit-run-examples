"""Preview a replay-safe job or submit explicitly with a stable Run ID."""

import argparse
import json
from uuid import UUID

import httpx

from common import DEV, dev_key, ticket
from dorbit import Client, DorbitError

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
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--init", action="store_true", help="Save or recover a local UUID offline")
    action.add_argument(
        "--submit",
        type=UUID,
        metavar="RUN_ID",
        help="Authorize up to USD 1.00 total including any restart",
    )
    action.add_argument("--follow", type=UUID, metavar="RUN_ID", help="Reconnect without submitting")
    args = parser.parse_args(argv)
    spec = job()
    if args.init:
        print(ticket(spec["name"], 1))
        return

    runs = Client(DEV, dev_key(parser)).runs
    if args.submit:
        print(
            f"Submitting {args.submit} with a USD {spec['max_total_usd']} total cap "
            "including any restart",
            flush=True,
        )
        run = runs.submit(run_id=args.submit, **spec)
        print(f"Accepted {run.id}", flush=True)
    elif args.follow:
        run = runs.get(args.follow)
    else:
        print(json.dumps(runs.preview(**spec), indent=2))
        return

    receipt = run.wait()
    print(json.dumps(receipt, indent=2))
    if receipt["state"] != "completed":
        raise SystemExit(f"Run {run.id} {receipt['state']}. Check the receipt before retrying.")


if __name__ == "__main__":
    try:
        main()
    except DorbitError as exc:
        raise SystemExit(f"Dorbit {exc.status} {exc.code}. Check any saved ID before retrying.") from None
    except (httpx.HTTPError, OSError, ValueError) as exc:
        raise SystemExit(
            f"{type(exc).__name__}. Check settings and use --follow with the original Run ID."
        ) from None

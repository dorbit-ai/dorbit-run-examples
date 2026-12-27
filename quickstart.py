"""Preview a small GPU training job, submit explicitly and recover by ID."""

import argparse
import json
from pathlib import Path
from uuid import UUID

import httpx
from dorbit import Client, DorbitError

from common import DEV, dev_key, ticket


def job():
    return dict(
        name="linear-regression",
        command=["python", "-u", "train.py"],
        inputs={"train.py": Path(__file__).with_name("train.py").read_bytes()},
        outputs=["result.json"],
        image="dorbitai/run-base:pytorch-2.8.0-cu128-r2",
        expected_seconds=300,
        min_disk_gib=32,
        max_hourly_usd="1.50",
        max_total_usd="0.80",
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(required=True, dest="action")
    actions.add_parser("preview", help="Request a free estimate")
    actions.add_parser("init", help="Save a local UUID").add_argument(
        "--trial", type=int, default=1
    )
    for action in ("submit", "status", "result", "cancel"):
        actions.add_parser(action).add_argument("id", type=UUID)
    args = parser.parse_args(argv)
    if args.action == "init":
        if args.trial < 1:
            parser.error("Use a positive trial number")
        print(ticket("linear-regression", args.trial))
        return

    runs = Client(DEV, dev_key(parser)).runs
    if args.action == "preview":
        print(json.dumps(runs.preview(**job()), indent=2))
        return
    if args.action == "submit":
        spec = job()
        print(f"Submitting {args.id} (USD {spec['max_total_usd']} cap)", flush=True)
        try:
            run = runs.submit(run_id=args.id, **spec)
        except httpx.HTTPError:
            raise SystemExit(
                f"Submission status unknown. Check python quickstart.py status {args.id} "
                "before retrying with the same ID and unchanged files."
            ) from None
        print(f"Accepted {run.id}")
        return

    run = runs.get(args.id)
    receipt = run.cancel() if args.action == "cancel" else run.status()
    if args.action != "result":
        print(json.dumps(receipt, indent=2))
        return
    if receipt["state"] != "completed":
        raise SystemExit(f"State {receipt['state']}. Inspect python quickstart.py status {args.id}")
    print(json.dumps(json.loads(run.outputs()["result.json"]), indent=2))


if __name__ == "__main__":
    try:
        main()
    except DorbitError as exc:
        raise SystemExit(f"Dorbit {exc.status} {exc.code}. Check the original ID before retrying.") from None
    except (httpx.HTTPError, OSError, ValueError) as exc:
        raise SystemExit(f"{type(exc).__name__}. Check settings and any saved ID before retrying.") from None

"""Run Guard with a fixed input, inspect verified reuse, and revoke a dataset."""

import argparse
import hashlib
import json
from uuid import UUID

from dorbit import Client

import pilot
from common import DEV, dev_key, ticket

# Use the storage-aware release while keeping the original benchmark reproducible.
IMAGE = "docker.io/dorbitai/run-base@sha256:0c3aaa177da059a1cf3370f9cdb79b4fae9c5a1d71b1c3be3a95fb755339c8fd"


def workload(*, provider="vast", retention=3600, staging=True):
    job = pilot.workload("smoke", 30, IMAGE)
    data = hashlib.shake_256(b"staging-guard-workload").digest(64 << 20)
    job["inputs"]["dataset.bin"] = data
    job["setup"] = [
        "sh",
        "-ec",
        f"echo '{hashlib.sha256(data).hexdigest()}  dataset.bin' | sha256sum -c - && "
        f"exec {pilot.PYTHON} -B setup_guard.py",
    ]
    job.update(
        name="guard-storage" if staging else "guard-control",
        clouds=[provider],
        require_full_probe=provider == "vast",
        staging=staging,
    )
    if staging:
        job["staging_retention_seconds"] = retention
    return job


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("init").add_argument("trial", type=int)
    for name in ("preview", "submit"):
        p = commands.add_parser(name)
        if name == "submit":
            p.add_argument("run_id", type=UUID)
        p.add_argument("--provider", choices=("vast", "runpod"), default="vast")
        group = p.add_mutually_exclusive_group()
        group.add_argument("--no-staging", action="store_true")
        group.add_argument("--retention", type=int, help="Seconds after verified use")
    commands.add_parser("wait").add_argument("run_id", type=UUID)
    commands.add_parser("list")
    commands.add_parser("delete").add_argument("staging_id", type=UUID)
    args = parser.parse_args(argv)
    if args.action == "init":
        if args.trial < 1:
            parser.error("Use a positive trial number")
        print(ticket("staging", args.trial))
        return 0
    runs = Client(DEV, dev_key(parser), timeout=120).runs
    if args.action in ("submit", "preview"):
        if args.retention is not None and not 60 <= args.retention <= 604800:
            parser.error("Retention must be 60 to 604800 seconds")
        job = workload(
            provider=args.provider,
            retention=args.retention or 3600,
            staging=not args.no_staging,
        )
        if args.action == "preview":
            data = runs.preview(**job)
        else:
            print(
                f"Submitting {args.run_id} with a USD {job['max_total_usd']} limit",
                flush=True,
            )
            pilot.stamp(args.run_id, "submit")
            run = runs.submit(run_id=args.run_id, **job)
            pilot.stamp(run.id, "accept")
            data = {"run_id": str(run.id)}
    elif args.action == "list":
        data = runs.list_staging()
    elif args.action == "delete":
        data = runs.delete_staging(args.staging_id)
    else:
        run = runs.get(args.run_id)
        status = run.wait()
        item = (status.get("items") or [{}])[0]
        data = pilot.timings(run.id, status)
        for key in (
            "cache_outcome",
            "verified_cache_bytes",
            "transferred_bytes",
            "stage_seconds",
            "staging",
            "failure_reason",
        ):
            if key in item:
                data[key] = item[key]
        if status["state"] != "completed":
            print(json.dumps(data, indent=2))
            return 1
        files = {k.removeprefix("results/"): v for k, v in run.outputs().items()}
        pilot.verify(files, 0, pilot.RATES[0], 30)
        data["verified"] = True
    print(json.dumps(data, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

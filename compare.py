"""Compare single-GPU startups on dev. Only submit can spend credits."""

import argparse
import json
import re
from uuid import UUID

import httpx
from dorbit import Client, DorbitError

from common import DEV, dev_key, ticket

PROVIDERS = ("vast", "runpod", "lambda", "hyperstack", "salad")
# Public PyTorch 2.8.0, CUDA 12.8, r2. The smoke check also runs on smaller images.
IMAGE = "docker.io/dorbitai/run-base@sha256:29227597c7c906ef3d3feca2c3e0c46d9bed7e649c584674f2e89427bf5809b0"
CHECK = """import ctypes, json, pathlib, subprocess
cuda = ctypes.CDLL("libcuda.so.1")
count = ctypes.c_int()
if cuda.cuInit(0) or cuda.cuDeviceGetCount(ctypes.byref(count)) or count.value != 1:
    raise SystemExit("Expected one visible CUDA device")
gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True)
pathlib.Path("check.json").write_text(json.dumps({"count": count.value, "gpu": gpu.strip()}))
"""


def job(args):
    return dict(
        clouds=[args.provider],
        runtime_image=args.image,
        models=[args.model] if args.model else [],
        command=["python3", "-c", CHECK],
        outputs=["check.json"],
        expected_seconds=30,
        timeout_seconds=60,
        max_launch_width=1,
        max_hourly_usd=args.max_hourly_usd,
        max_total_usd=args.max_total_usd,
    )


def measure(run):
    receipt = run.wait(timeout=2000)
    item = next(iter(receipt.get("items", [])), {})
    choice = item.get("choice") or {}
    start, end = receipt.get("submitted_at"), receipt.get("finished_at")
    row = {
        "id": str(run.id),
        "provider": choice.get("provider"),
        "model": choice.get("model"),
        "hourly_usd": choice.get("hourly_usd"),
        "image": receipt.get("resolved_image"),
        "state": receipt["state"],
        "reason": receipt.get("reason") or item.get("failure_reason"),
        "ready_seconds": item.get("ready_seconds"),
        "command_seconds": item.get("command_seconds"),
        "submitted_to_settled_seconds": end - start if None not in (start, end) else None,
        "cleanup": receipt.get("cleanup"),
        "billing": receipt.get("billing"),
        "dev_charged_usd": receipt.get("charged_usd") if receipt.get("billing") == "settled" else None,
        "verified": False,
    }
    if receipt["state"] == "completed":
        try:
            check = json.loads(run.outputs()["check.json"])
            row["verified"] = (
                isinstance(check, dict) and check.get("count") == 1
                and isinstance(check.get("gpu"), str) and bool(check["gpu"].strip())
            )
        except (DorbitError, httpx.HTTPError, KeyError, ValueError) as exc:
            row["output_error"] = type(exc).__name__
    return row


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    init = actions.add_parser("init", help="Reserve a local ID for one trial")
    init.add_argument("provider", choices=PROVIDERS)
    init.add_argument("--trial", type=int, default=1)
    for name in ("preview", "submit"):
        p = actions.add_parser(name)
        p.add_argument("provider", choices=PROVIDERS)
        if name == "submit":
            p.add_argument("id", type=UUID)
        p.add_argument("--image", default=IMAGE, help="Public Dorbit-compatible image pinned by digest")
        p.add_argument("--model", help="Optional canonical GPU identifier")
        p.add_argument("--max-hourly-usd", default="1.50")
        p.add_argument("--max-total-usd", default="1.00")
    report = actions.add_parser("report", help="Wait for each saved ID and compare final receipts")
    report.add_argument("ids", type=UUID, nargs="+")
    args = parser.parse_args(argv)
    if args.action == "init":
        if args.trial < 1:
            parser.error("Use a positive trial number")
        print(ticket(f"compare-{args.provider}", args.trial))
        return 0

    runs = Client(DEV, dev_key(parser), timeout=90).runs
    if args.action == "report":
        failed = False
        for uid in args.ids:
            try:
                row = measure(runs.get(uid))
            except (TimeoutError, DorbitError, httpx.HTTPError, ValueError) as exc:
                row = {"id": str(uid), "error": type(exc).__name__,
                       "hint": "Check status. Waiting never cancels a Run."}
            print(json.dumps(row), flush=True)
            failed |= not (row.get("verified") and row.get("cleanup") == "confirmed"
                           and row.get("dev_charged_usd") is not None)
        return int(failed)

    if not re.fullmatch(r"[a-zA-Z0-9._/:-]+@sha256:[0-9a-f]{64}", args.image):
        parser.error("Pass a public image pinned by SHA-256 digest")
    spec = job(args)
    quote = runs.preview(**spec)
    if args.action == "preview":
        print(json.dumps(quote, indent=2))
        return 0
    if (not quote.get("compatible") or quote.get("admission_blocker")
            or quote.get("resolved_image") != args.image or not quote.get("choices")
            or any(c.get("provider") != args.provider for c in quote["choices"])):
        raise SystemExit("No matching preview. Review the provider, budget and account access.")
    print(f"Submitting {args.id} on {args.provider} (USD {args.max_total_usd} cap)", flush=True)
    run = runs.submit(run_id=args.id, **spec)
    print(f"Accepted {run.id}. Run python compare.py report {run.id}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (DorbitError, httpx.HTTPError, ValueError, OSError) as exc:
        label = f"Dorbit {exc.status} {exc.code}" if isinstance(exc, DorbitError) else type(exc).__name__
        raise SystemExit(f"{label}. Check any submitted ID before retrying with identical settings.") from None

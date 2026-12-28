"""Compare single-GPU startups on dev. Only submit can spend credits."""

import argparse
import json
import math
import re
from pathlib import Path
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


class LocalSetupError(ValueError):
    """A fixed message that does not contain remote data or credentials."""


def job(args):
    spec = dict(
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
    if getattr(args, "train", False):
        script = Path(__file__).with_name("compare_train.py")
        if script.is_symlink() or not script.is_file():
            raise LocalSetupError("Restore compare_train.py before running the training comparison")
        spec.update(
            runtime_image=IMAGE,
            command=["/opt/conda/bin/python3", "train.py"],
            inputs={"train.py": script.read_bytes()},
            expected_seconds=75,
            timeout_seconds=135,
            min_disk_gib=24,
        )
    return spec


def verified_result(check, train):
    if not isinstance(check, dict) or type(check.get("count")) is not int or check["count"] != 1:
        raise ValueError("Expected one CUDA device")
    gpu = check.get("gpu")
    if not isinstance(gpu, str) or not gpu.strip():
        raise ValueError("Missing GPU name")
    if not train and check.keys().isdisjoint({"updates", "loss", "duration"}):
        return {"gpu": gpu}
    updates, loss, duration = check["updates"], check["loss"], check["duration"]
    if (type(updates) is not int or updates < 100 or updates % 100
            or type(loss) not in (int, float) or not math.isfinite(loss) or loss < 0
            or type(duration) not in (int, float) or not math.isfinite(duration) or duration < 65):
        raise ValueError("Invalid training result")
    return {"gpu": gpu, "updates": updates, "loss": loss, "duration": duration}


def measure(run, *, train=False):
    receipt = run.wait(timeout=2000)
    item = next(iter(receipt.get("items", [])), {})
    choice = item.get("choice") or {}
    start, end = receipt.get("submitted_at"), receipt.get("finished_at")
    started = receipt.get("started_at")
    row = {
        "id": str(run.id),
        "provider": choice.get("provider"),
        "model": choice.get("model"),
        "hourly_usd": choice.get("hourly_usd"),
        "image": receipt.get("resolved_image"),
        "state": receipt["state"],
        "reason": receipt.get("reason") or item.get("failure_reason"),
        "failure_stage": item.get("failure_stage"),
        "failure_reason": item.get("failure_reason"),
        "retries": item.get("retries"),
        "restart_count": receipt.get("restart_count"),
        "submission_queue_seconds": started - start if None not in (start, started) else None,
        "queue_wait_seconds": item.get("queue_wait_seconds"),
        "ready_seconds": item.get("ready_seconds"),
        "command_seconds": item.get("command_seconds"),
        "command_duration_seconds": item.get("command_duration_seconds"),
        "submitted_to_settled_seconds": end - start if None not in (start, end) else None,
        "cleanup": receipt.get("cleanup"),
        "billing": receipt.get("billing"),
        "lease_charges": receipt.get("lease_charges"),
        "dev_charged_usd": receipt.get("charged_usd") if receipt.get("billing") == "settled" else None,
        "verified": False,
    }
    if receipt["state"] == "completed":
        try:
            check = json.loads(run.outputs()["check.json"])
            row.update(verified_result(check, train))
            row["verified"] = True
        except (DorbitError, httpx.HTTPError, KeyError, OverflowError, ValueError) as exc:
            row["output_error"] = type(exc).__name__
    return row


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    init = actions.add_parser("init", help="Reserve a local ID for one trial")
    init.add_argument("provider", choices=PROVIDERS)
    init.add_argument("--trial", type=int, default=1)
    init.add_argument("--train", action="store_true", help="Use a separate ID for training")
    for name in ("preview", "submit"):
        p = actions.add_parser(name)
        p.add_argument("provider", choices=PROVIDERS)
        if name == "submit":
            p.add_argument("id", type=UUID)
        workload = p.add_mutually_exclusive_group()
        workload.add_argument("--train", action="store_true", help="Train for 65 seconds on the pinned image")
        workload.add_argument("--image", help="Fully qualified public image with a SHA-256 digest for the CUDA check")
        p.add_argument("--model", help="Optional canonical GPU identifier")
        p.add_argument("--max-hourly-usd", default="1.50")
        p.add_argument("--max-total-usd", default="1.00")
    report = actions.add_parser("report", help="Wait for each saved ID and compare final receipts")
    report.add_argument("ids", type=UUID, nargs="+")
    report.add_argument("--train", action="store_true", help="Require training metrics for every Run")
    args = parser.parse_args(argv)
    if args.action == "init":
        if args.trial < 1:
            parser.error("Use a positive trial number")
        prefix = "compare-train" if args.train else "compare"
        try:
            print(ticket(f"{prefix}-{args.provider}", args.trial))
        except (OSError, ValueError):
            parser.error("Check that results/ids is writable and contains valid IDs without symbolic links")
        return 0

    runs = Client(DEV, dev_key(parser), timeout=90).runs
    if args.action == "report":
        failed = False
        for uid in args.ids:
            try:
                row = measure(runs.get(uid), train=args.train)
            except (TimeoutError, DorbitError, httpx.HTTPError, ValueError) as exc:
                row = {"id": str(uid), "error": type(exc).__name__,
                       "hint": "Check status. Waiting never cancels a Run."}
                if isinstance(exc, DorbitError):
                    row["status"] = exc.status
                    if re.fullmatch(r"[a-zA-Z0-9_]{1,64}", str(exc.code)):
                        row["code"] = exc.code
            print(json.dumps(row), flush=True)
            failed |= not (row.get("verified") and row.get("cleanup") == "confirmed"
                           and row.get("dev_charged_usd") is not None)
        return int(failed)

    if args.image is None:
        args.image = IMAGE
    if not re.fullmatch(r"[a-zA-Z0-9._/:-]+@sha256:[0-9a-f]{64}", args.image):
        parser.error("Pass a public image pinned by SHA-256 digest")
    spec = job(args)
    quote = runs.preview(**spec)
    if args.action == "preview":
        print(json.dumps(quote, indent=2))
        return 0
    if (not quote.get("compatible") or quote.get("admission_blocker")
            or quote.get("resolved_image") != args.image or not quote.get("choices")
            or any(c.get("provider") != args.provider or (args.model and c.get("model") != args.model)
                   for c in quote["choices"])):
        raise SystemExit("No matching preview. Review the provider, budget and account access.")
    workload = "training" if args.train else "CUDA check"
    print(f"Submitting {args.id} on {args.provider} ({workload}, {args.model or 'any eligible GPU'}, "
          f"USD {args.max_hourly_usd}/hour, USD {args.max_total_usd} total cap)", flush=True)
    run = runs.submit(run_id=args.id, **spec)
    flag = " --train" if args.train else ""
    print(f"Accepted {run.id}. Run python compare.py report {run.id}{flag}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except LocalSetupError as exc:
        raise SystemExit(str(exc)) from None
    except (DorbitError, httpx.HTTPError, ValueError, OSError) as exc:
        label = f"Dorbit {exc.status} {exc.code}" if isinstance(exc, DorbitError) else type(exc).__name__
        raise SystemExit(f"{label}. Check any submitted ID before retrying with identical settings.") from None

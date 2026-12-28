"""Preview five learning rates or run them on two GPUs and collect each score."""

import argparse
import json
import math
import time
from pathlib import Path
from tempfile import mkdtemp
from uuid import UUID

import httpx
from dorbit import Client, DorbitError

import pilot
from common import DEV, dev_key, directory, ticket

RATES = (0.005, 0.01, 0.025, 0.05, 0.1)

# Dorbit runs this small program inside the GPU image. Every command has its own
# score directory. All commands share models/, so the filenames include the index.
PROGRAM = """
import json, os, sys, time
from pathlib import Path

import torch

task = int(os.environ["DORBIT_TASK_INDEX"])
out = Path(os.environ["DORBIT_OUTPUT_DIR"])
rate = float(sys.argv[1])
torch.manual_seed(42)
truth = torch.randn(64, 1, device="cuda")
weights = torch.zeros_like(truth)
test = torch.randn(1024, 64, device="cuda")
deadline = time.monotonic() + 8
steps = 0
while time.monotonic() < deadline:
    for _ in range(16):
        x = torch.randn(512, 64, device="cuda")
        y = x @ truth + 0.2 * torch.randn(512, 1, device="cuda")
        weights -= rate * (x.T @ (x @ weights - y)) / len(x)
        steps += 1
    torch.cuda.synchronize()

mse = ((test @ (weights - truth)) ** 2).mean().item()
score = dict(task=task, rate=rate, steps=steps, mse=mse)
(out / "score.json").write_text(json.dumps(score, allow_nan=False))
models = Path("models")
models.mkdir(exist_ok=True)
(models / f"weights-{task}.json").write_text(json.dumps(weights.tolist()))
print(score, flush=True)
"""


def job():
    return dict(
        name="learning-rate-sweep",
        runtime_image=pilot.IMAGE,
        inputs={"fit.py": PROGRAM.encode()},
        commands=[[pilot.PYTHON, "-u", "fit.py", str(rate)] for rate in RATES],
        clouds=["vast"],
        models=["RTX5090_PCIE_32GB"],
        gpu_count=2,
        gpus_per_command=1,
        outputs=["tasks/{task}/", "models/"],
        output_retention_seconds=86400,
        expected_seconds=30,
        min_disk_gib=32,
        max_hourly_usd="2.80",
        max_total_usd="1.50",
    )


def collect(run):
    """Fetch each published score once, then download the full available set."""
    folder = Path(mkdtemp(prefix="sweep-", dir=directory(str(UUID(str(run.id))))))
    print(f"Saving results under {folder}", flush=True)
    saved = set()
    while True:
        receipt = run.status()
        state = receipt["state"]
        items = receipt.get("items") or []
        files = items[0].get("outputs", {}) if items else {}
        for task, rate in enumerate(RATES):
            name = f"tasks/{task}/score.json"
            if task in saved or name not in files:
                continue
            target = folder / f"task-{task}"
            target.mkdir(mode=0o700)
            path = run.download(name, target / "score.json")
            score = json.loads(path.read_text())
            if (score["task"] != task or score["rate"] != rate
                    or not math.isfinite(score["mse"]) or score["mse"] < 0):
                raise ValueError("Unexpected score")
            saved.add(task)
            print(f"{state}  task {task}  rate {rate}  MSE {score['mse']:.6g}", flush=True)
        if state in ("completed", "failed", "cancelled"):
            break
        time.sleep(3)

    print(f"Run {run.id} {state}, charged USD {receipt.get('charged_usd')}")
    if files:
        final = run.download_outputs(folder / "final")
        print(f"Saved available outputs to {final}")
    if state != "completed" or len(saved) != len(RATES) or any(
        f"models/weights-{i}.json" not in files for i in range(len(RATES))
    ):
        raise SystemExit("Results are incomplete. Check this Run ID before starting more work.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--init", action="store_true", help="Save or recover a local UUID offline")
    action.add_argument("--submit", type=UUID, metavar="RUN_ID", help="Authorize paid work up to USD 1.50")
    action.add_argument("--follow", type=UUID, metavar="RUN_ID", help="Reconnect without submitting work")
    args = parser.parse_args(argv)
    if args.init:
        print(ticket("learning-rate-sweep", 1))
        return

    runs = Client(DEV, dev_key(parser)).runs
    if args.submit:
        spec = job()
        print(f"Submitting {args.submit} with a USD {spec['max_total_usd']} cap", flush=True)
        run = runs.submit(run_id=args.submit, **spec)
    elif args.follow:
        run = runs.get(args.follow)
    else:
        print(json.dumps(runs.preview(**job()), indent=2))
        return
    collect(run)


if __name__ == "__main__":
    try:
        main()
    except (DorbitError, httpx.HTTPError, OSError, ValueError) as exc:
        raise SystemExit(
            f"{type(exc).__name__}. Check settings and use --follow with the original Run ID."
        ) from None

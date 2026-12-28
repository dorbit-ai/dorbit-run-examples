"""Preview or submit Guard on Dorbit dev and recover each available result."""

import argparse
import getpass
import hashlib
import json
import re
import sys
import time
import warnings
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import UUID

import httpx
from dorbit import Client, DorbitError

from common import DEV, dev_key, directory, publish_once, ticket
from sample import guard

ROOT = Path(__file__).resolve().parent
EXPECTED = json.loads((ROOT / "inputs.json").read_text())
CASES = ("timed", "smoke", "stable", "economy", "budget", "shared", "parallel", "dual", "pool", "split")
RATES = ("0.0003", "0.00015")
POOL_RATES = (*RATES, "0.0002", "0.00025", "0.0001")
PYTHON = "/opt/conda/bin/python3"
IMAGE = "docker.io/dorbitai/run-base@sha256:acad64e2a6829612b85bdf66b9d8bd0aabfee5bfbcf09a4d00f39f254766fbc9"


def pull_login(username):
    with warnings.catch_warnings():
        warnings.simplefilter("error", getpass.GetPassWarning)
        try:
            token = getpass.getpass("Private image read-only pull token: ")
        except (getpass.GetPassWarning, EOFError):
            raise SystemExit(
                "Use an interactive terminal for the pull token."
            ) from None
    if not token.strip():
        raise SystemExit("A read-only registry token is required.")
    return {"username": username, "password": token}


def pinned_image(value):
    if not re.fullmatch(r"[a-z0-9][a-z0-9./_-]*@sha256:[0-9a-f]{64}", value):
        raise argparse.ArgumentTypeError(
            "Use a repository@sha256:<64 lowercase hex digits> without a tag"
        )
    return value


def condition(case, iterations, image=IMAGE):
    name = f"guard-{case}-{300 if case == 'timed' else iterations}"
    if image != IMAGE:
        name += "-" + hashlib.sha256(image.encode()).hexdigest()
    return name


def workload(case, iterations, image=IMAGE):
    if case not in CASES or not 1 <= iterations <= 500:
        raise ValueError("Unknown condition or iteration count")
    if case == "timed" and iterations != 30:
        raise ValueError("The five-minute case uses a timer. Omit --iterations.")
    mask = ROOT / "sample" / ".dorbitignore"
    if not mask.is_file() or mask.is_symlink():
        raise ValueError(
            "Missing sample/.dorbitignore. Restore the complete example before sending files."
        )
    with TemporaryDirectory() as scratch:
        folder = Path(scratch)
        if guard.prepare(folder) != EXPECTED:
            raise ValueError("Synthetic input files changed")
        generated = {
            name: (folder / name).read_bytes()
            for name in ("initial.f32", "manifest.json")
        }

    def command(rate):
        return [
            "env",
            "PYTHONPATH=/opt/guard",
            PYTHON,
            "-u",
            "guard.py",
            "--learning-rate",
            rate,
            "--warp-seed",
            "cubin",
            "--seconds" if case == "timed" else "--iterations",
            "300" if case == "timed" else str(iterations),
            "--output",
            "results",
        ]

    dual = case in ("dual", "pool")
    comparison = case in ("pool", "split")
    if comparison:
        rates = POOL_RATES
    elif case in ("shared", "parallel", "dual"):
        rates = RATES
    else:
        rates = RATES[:1]
    return {
        "name": condition(case, iterations, image),
        "project": ROOT / "sample",
        "runtime_image": image,
        "inputs": generated,
        "setup": [PYTHON, "-B", "setup_guard.py"],
        "commands": [command(rate) for rate in rates],
        "outputs": ["results/"],
        "expected_seconds": 10800 if case in ("economy", "budget") else 300,
        "models": ["RTX5090_PCIE_32GB"],
        "clouds": ["vast"],
        "gpu_count": 2 if dual else 1,
        "max_parallel": 1 if case == "shared" else 2 if case == "parallel" or comparison else 3,
        **({"max_launch_width": 3} if comparison else {}),
        "min_disk_gib": 32,
        "startup_premium_pct": 0 if case == "economy" else "fastest",
        "require_full_probe": "consecutive" if case == "stable" else True,
        "max_hourly_usd": "0.85"
        if case in ("economy", "budget")
        else "2.80"
        if dual
        else "1.40" if case == "split" else "1.50",
        "max_total_usd": {
            "economy": "2.80",
            "budget": "2.80",
            "parallel": "1.50",
            "dual": "1.00",
            "pool": "1.50",
            "split": "1.50",
        }.get(case, "0.80"),
    }


def save(path, data):
    """A repeat fetch can reuse identical bytes, never overwrite another file."""
    if not publish_once(path, data):
        if path.is_symlink():
            raise ValueError("Refusing a linked result file")
        if not path.is_file() or path.read_bytes() != data:
            raise ValueError(f"Conflicting local file at {path}")


def remember(uid, name):
    save(directory(str(uid)) / "condition.txt", (name + "\n").encode())


def verify_timed(files, task, rate):
    row = json.loads(files[f"metrics-{task}.json"])
    if not (
        isinstance(row, dict)
        and type(row.get("train_s")) in (float, int)
        and 300 <= row["train_s"] < 900
        and type(row.get("iterations")) is int
        and row["iterations"] > 0
    ):
        raise ValueError("Missing five-minute training interval")
    verify(files, task, rate, row["iterations"])
    return row["iterations"]


def verify(files, task, rate, iterations):
    row = json.loads(files[f"metrics-{task}.json"])
    policy = files[f"policy-{task}.f32"]
    if not (
        type(row["iterations"]) is int
        and row["sha256"] == EXPECTED
        and row["task"] == task
        and "5090" in row["gpu"]
        and row["backend"] == "cuda:0"
        and row["learning_rate"] == float(rate)
        and row["iterations"] == iterations
        and row["steps"] == iterations * 32768
        and row["updates"] == iterations * 64
        and row["arm_contacts"] > 0
        and row["policy_sha256"] == hashlib.sha256(policy).hexdigest()
    ):
        raise ValueError("Unexpected training metrics or policy")


def clock_path(uid, event):
    return directory(str(UUID(str(uid)))) / f"clock-{event}.txt"


def stamp(uid, event):
    """Keep the first local observation even if submission or fetching is retried."""
    try:
        path = clock_path(uid, event)
        if not path.exists():
            publish_once(path, f"{time.time()}\n".encode())
    except OSError:
        print("Local timing unavailable. Keep your original ID.", file=sys.stderr)


def timings(uid, status):
    def read(event):
        path = clock_path(uid, event)
        if not path.is_file() or path.is_symlink():
            return None
        try:
            return float(path.read_text().strip())
        except (OSError, ValueError):
            return None

    start = read("submit")

    def delta(later, earlier):
        if later is not None and earlier is not None and 0 <= later - earlier < 1e7:
            return round(later - earlier, 3)
        return None

    offset = delta(status.get("started_at"), start)
    first = (status.get("items") or [{}])[0]

    def marker(key):
        seconds = first.get(key)
        if offset is None or seconds is None or seconds < 0:
            return None
        return round(offset + seconds, 3)

    return {
        "state": status["state"],
        "first_job_launch_width": first.get("launch_width"),
        "submit_to_accept_s": delta(read("accept"), start),
        "submit_to_worker_s": offset,
        "server_queue_s": delta(status.get("started_at"), status.get("submitted_at")),
        "submit_to_ready_s": marker("ready_seconds"),
        "submit_to_training_upper_s": marker("first_step_upper_seconds"),
        "submit_to_first_update_upper_s": marker("first_step_done_upper_seconds"),
        "submit_to_verified_fetch_s": delta(read("fetch"), start),
        "billing": status.get("billing"),
        "charged_usd": status.get("charged_usd"),
    }


def fetch(run, index=None):
    status = run.status()
    root = directory(str(UUID(str(run.id))))
    local = root / "condition.txt"
    recorded = (
        local.read_text().strip()
        if local.is_file() and not local.is_symlink()
        else None
    )
    name = status.get("name") or recorded
    match = re.fullmatch(
        r"guard-([a-z]+)-([1-9][0-9]{0,2})(?:-([0-9a-f]{64}))?", name or ""
    )
    known = bool(
        match
        and match[1] in CASES
        and int(match[2]) <= 500
        and (not recorded or name == recorded)
        and (
            not match[3]
            or (
                status.get("resolved_image")
                and condition(match[1], int(match[2]), status["resolved_image"]) == name
            )
        )
    )
    case, count = (match[1], int(match[2])) if known else (None, None)
    print(
        f"Run {run.id} {status['state']} ({name if known else 'unknown or conflicting condition'})"
    )
    items = status.get("items", [])
    rates = POOL_RATES if case in ("pool", "split") else RATES
    expected = len(rates) if case in ("shared", "parallel", "split") else 1
    task_count = len(rates) if case in ("pool", "dual") else 1
    recognized = task_count if known else len(POOL_RATES)
    allowed = {"setup-id.txt"} | {
        filename for task in range(recognized)
        for filename in (f"metrics-{task}.json", f"policy-{task}.f32")
    }
    indices = [index] if index is not None else range(max(len(items), expected))
    good = True
    proofs = {}
    devices = set()
    for i in indices:
        if not 0 <= i < len(items) or not items[i].get("outputs"):
            print(f"Job {i} has no saved outputs yet.")
            good = False
            continue
        try:
            dest = directory(str(run.id), str(i))
            data = run.outputs(i)
            files = {}
            for path, content in data.items():
                key = path.removeprefix("results/")
                if (
                    key not in allowed or key in files
                ):
                    print(f"Skipped unexpected file for job {i}.")
                    good = False
                    continue
                save(dest / key, content)
                files[key] = content
        except (
            OSError,
            DorbitError,
            httpx.HTTPError,
            ValueError,
            KeyError,
            TypeError,
            IndexError,
        ) as error:
            print(
                f"Job {i} download failed ({type(error).__name__}). Retry fetch with the same ID."
            )
            good = False
            continue
        print(f"Saved job {i} ({items[i].get('state', 'unknown')}) to {dest}")
        if not known or i >= expected:
            print(f"Unverified job {i}. Check the run name and local condition.")
            good = False
            continue
        try:
            proofs[i] = UUID(files["setup-id.txt"].decode("ascii").strip())
            print(f"Job {i} setup ID {proofs[i]}")
        except (ValueError, KeyError):
            print(f"Missing or invalid setup ID for job {i}.")
            good = False
        for task in range(task_count):
            rate = rates[task if task_count > 1 else i]
            try:
                if case == "timed":
                    count = verify_timed(files, task, rate)
                else:
                    verify(files, task, rate, count)
                    if case in ("pool", "split"):
                        device = json.loads(files[f"metrics-{task}.json"]).get("device")
                        if isinstance(device, str) and device:
                            devices.add(device)
            except (KeyError, TypeError, ValueError, RecursionError):
                print(
                    f"Unverified job {i}, task {task}. Expected learning_rate={rate}, iterations={count}."
                )
                good = False
            else:
                print(
                    f"Verified job {i}, task {task} learning_rate={rate}, iterations={count}."
                )
    if case == "split" and proofs:
        print(f"Distinct setup IDs observed: {len(set(proofs.values()))}.")
    elif set(proofs) == {0, 1}:
        reused = proofs[0] == proofs[1]
        print("Shared setup ID verified." if reused else "Distinct setup IDs observed.")
        if items[1].get("shared_setup_reused") and not reused:
            print("Setup IDs disagree with reported reuse.")
            good = False
    if index is None and good and case in ("pool", "split"):
        leases = len(status.get("lease_charges") or [])
        print(f"Distinct GPU IDs observed: {len(devices)}. Lease charges: {leases}.")
        if len(devices) != 2 or (leases and leases != (1 if case == "pool" else 2)):
            print("Warning: two-GPU comparison unconfirmed. Check devices and lease charges.")
    if good and index is None and status["state"] == "completed":
        stamp(run.id, "fetch")
    return 0 if good else 1


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "action",
        choices=(
            "init",
            "preview",
            "submit",
            "list",
            "status",
            "timings",
            "fetch",
            "cancel",
        ),
    )
    p.add_argument("run_id", type=UUID, nargs="?")
    p.add_argument("--case", choices=CASES, default="smoke")
    p.add_argument("--iterations", type=int, default=30)
    p.add_argument("--trial", type=int)
    p.add_argument("--index", type=int)
    p.add_argument(
        "--image", type=pinned_image, help="Custom Guard image pinned by digest"
    )
    p.add_argument(
        "--pull-user",
        help="Prompt for a read-only registry token on private submission",
    )
    args = p.parse_args(argv)
    if args.pull_user is not None and (
        args.action != "submit" or not args.image or not args.pull_user.strip()
    ):
        p.error("Use --pull-user only with submit and an explicit --image")
    if args.image is not None and args.action not in ("init", "submit", "preview"):
        p.error("Use --image only with init, preview or submit")
    image = args.image or IMAGE
    if args.case == "timed" and args.iterations != 30:
        p.error("The five-minute case uses a timer. Omit --iterations.")
    if not 1 <= args.iterations <= 500:
        p.error("Use 1 to 500 iterations")
    if args.index is not None and (args.action != "fetch" or args.index not in range(len(POOL_RATES))):
        p.error("Use --index 0 through 4 only with fetch")
    if args.trial is not None and (args.action != "init" or args.trial < 1):
        p.error("Use a positive --trial only with init")
    if (args.action in ("submit", "fetch", "status", "timings", "cancel")) != (
        args.run_id is not None
    ):
        p.error(
            "Supply an existing UUID for submit, fetch, status, timings or cancel only"
        )
    if args.action == "init":
        name = condition(args.case, args.iterations, image)
        uid = ticket(name, args.trial or 1)
        remember(uid, name)
        print(uid)
        return 0
    key = dev_key(p)
    runs = Client(DEV, key, timeout=60).runs
    if args.action == "list":
        result = runs.list()
    elif args.action == "submit":
        spec = workload(args.case, args.iterations, image)
        remember(args.run_id, spec["name"])
        print(
            f"Submitting {args.run_id} {spec['name']} (USD {spec['max_total_usd']} cap)",
            flush=True,
        )
        if args.pull_user:
            spec["registry_auth"] = pull_login(args.pull_user)
        stamp(args.run_id, "submit")
        run = runs.submit(run_id=args.run_id, **spec)
        stamp(args.run_id, "accept")
        print(f"Accepted {run.id}. You can disconnect now.")
        return 0
    elif args.action == "preview":
        result = runs.preview(**workload(args.case, args.iterations, image))
    else:
        run = runs.get(args.run_id)
        if args.action == "fetch":
            return fetch(run, args.index)
        result = run.cancel() if args.action == "cancel" else run.status()
        if args.action == "timings":
            result = timings(args.run_id, result)
    print(json.dumps(result, indent=2))
    if isinstance(result, dict) and result.get("action") == "retry_new_id":
        print(
            "No job was dispatched. Review the cause before using init --trial N for another attempt."
        )
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except DorbitError as error:
        if error.code == "run_expired":
            sys.exit(
                "The saved ID expired. Verify the previous attempt, then use init --trial N with an unused trial number."
            )
        sys.exit(
            f"Dorbit error {error.status} ({error.code}). Check status with the original ID before resubmitting."
        )
    except httpx.HTTPError:
        sys.exit(
            "Connection failed. The run may still be active. Check status with the original ID."
        )
    except (OSError, ValueError) as error:
        sys.exit(f"{error}. Check the saved ID before resubmitting.")

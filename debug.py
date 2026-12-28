"""A deliberate configuration error for learning to inspect one GPU or a shared two-GPU host."""

import argparse
import json
from uuid import UUID

import httpx
from dorbit import Client, DorbitError

from common import DEV, dev_key, ticket
from pilot import PYTHON, workload


def example(shared=False):
    spec = workload("dual" if shared else "smoke", 1)
    spec.pop("commands")
    spec.update(
        name="debug-missing-config",
        debug_seconds=120,
        env={"TRAIN_CONFIG": "configs/missing.json"},
        command=[
            PYTHON,
            "-u",
            "-c",
            (
                "import os, pathlib\n"
                "print('Reading training configuration')\n"
                "pathlib.Path(os.environ['TRAIN_CONFIG']).read_text()"
            ),
        ],
    )
    if shared:
        spec["name"] += "-shared"
        spec["commands"] = [
            [PYTHON, "-u", "-c",
             "import os; print(os.environ['DORBIT_TASK_INDEX'], os.environ['CUDA_VISIBLE_DEVICES'])"],
            spec.pop("command"),
        ]
    return spec


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action",
        choices=(
            "init",
            "preview",
            "submit",
            "status",
            "logs",
            "inspect",
            "ssh",
            "cancel",
        ),
    )
    parser.add_argument("id", type=UUID, nargs="?")
    parser.add_argument("--trial", type=int)
    parser.add_argument("--shared", action="store_true", help="Use two tasks on one two-GPU host")
    parser.add_argument("--task", type=int, default=0, help="Read setup (-1) or a task's stderr (0, 1)")
    args = parser.parse_args(argv)
    if args.shared and args.action not in ("init", "preview", "submit"):
        parser.error("Use --shared with init, preview or submit")
    if args.task not in (-1, 0, 1) or (args.task and args.action != "logs"):
        parser.error("Use --task -1, 0 or 1 with logs")
    if args.trial is not None and (args.trial < 1 or args.action != "init"):
        parser.error("Use a positive --trial with init")
    if (args.id is None) != (args.action in ("preview", "init")):
        parser.error("Only init and preview omit the saved run ID")
    if args.action == "init":
        print(ticket("debug-missing-config-shared" if args.shared else "debug-missing-config", args.trial or 1))
        return
    runs = Client(DEV, dev_key(parser), timeout=30).runs
    if args.action == "preview":
        print(json.dumps(runs.preview(**example(args.shared)), indent=2))
        return
    if args.action == "submit":
        spec = example(args.shared)
        print(f"Submitting {args.id} (USD {spec['max_total_usd']} cap)", flush=True)
        try:
            run = runs.submit(run_id=args.id, **spec)
        except httpx.HTTPError:
            raise SystemExit(
                f"Submission status unknown. Run python debug.py status {args.id} "
                "before retrying with the same ID and unchanged files."
            ) from None
        print(f"Accepted {run.id}")
        return
    run = runs.get(args.id)
    if args.action == "logs":
        for text in run.follow_logs(stream="stderr", task=args.task, timeout=600):
            print(text, end="", flush=True)
        return
    if args.action == "cancel":
        print(run.cancel()["state"])
        return
    status = run.status()
    if args.action == "status":
        print(json.dumps(status, indent=2))
        return
    if not status.get("workdir"):
        raise SystemExit("SSH requires an active debug run. Check status and logs.")
    with run.connect() as node:
        if args.action == "ssh":
            print("Type cd", status["workdir"], "to inspect this project.", flush=True)
            node.shell()
        else:
            print(node.run(["ls", "-la", "--", status["workdir"]], timeout=10).stdout)
            print(node.run(["nvidia-smi", "-L"], timeout=10).stdout)


if __name__ == "__main__":
    try:
        main()
    except TimeoutError:
        raise SystemExit("Stopped waiting. Check status with the saved ID.") from None
    except httpx.HTTPError:
        raise SystemExit("Connection failed. Check the saved ID before retrying.") from None
    except (OSError, ValueError) as exc:
        raise SystemExit(f"{exc}. Check the saved ID before resubmitting.") from None
    except DorbitError as exc:
        if exc.code == "run_expired":
            raise SystemExit(
                "ID expired. Check the previous attempt, then use init --trial N for a new ID."
            ) from None
        raise SystemExit(
            f"{exc.status} {exc.code}. Check status with the saved ID."
        ) from None

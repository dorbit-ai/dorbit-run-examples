"""Shared dev endpoint, local Run IDs and API key validation."""

import os
import re
from pathlib import Path
from uuid import UUID, uuid4

DEV = "https://dev.dorbit.ai/api/compute/v1"


def dev_key(p):
    key = os.environ.get("DORBIT_API_KEY", "").strip()
    if not re.fullmatch(r"[!-~]+", key):
        p.error("Set DORBIT_API_KEY using the hidden prompt in README.md")
    return key


def directory(*parts):
    path = Path("results")
    for part in ("", *parts):
        path /= part
        if path.is_symlink():
            raise ValueError("Refusing a linked results directory")
        path.mkdir(mode=0o700, exist_ok=True)
    return path


def ticket(name, trial):
    path = directory("ids") / f"{name}-{trial}.id"
    if path.is_symlink():
        raise ValueError("Refusing a linked ID file")
    try:
        with path.open("x") as stream:
            stream.write(str(uuid4()) + "\n")
    except FileExistsError:
        pass
    return UUID(path.read_text().strip())

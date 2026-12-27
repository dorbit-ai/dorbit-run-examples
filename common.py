"""Shared dev endpoint, local Run IDs and API key validation."""

import os
import re
from pathlib import Path
from tempfile import NamedTemporaryFile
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


def publish_once(path, data):
    """Make the complete file visible atomically, preserving an existing file."""
    with NamedTemporaryFile(dir=path.parent) as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
        try:
            os.link(stream.name, path)
        except FileExistsError:
            return False
    return True


def ticket(name, trial):
    path = directory("ids") / f"{name}-{trial}.id"
    if not path.exists():
        publish_once(path, f"{uuid4()}\n".encode())
    if path.is_symlink() or not path.is_file():
        raise ValueError("Refusing a linked or invalid ID file")
    return UUID(path.read_text().strip())

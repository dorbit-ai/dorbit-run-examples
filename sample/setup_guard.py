"""Verify the staged files and leave a fresh identifier on each setup invocation."""

from pathlib import Path
from uuid import uuid4

import guard


def main():
    guard.verify(Path("."))
    results = Path("results")
    results.mkdir(exist_ok=True)
    (results / "setup-id.txt").write_text(str(uuid4()) + "\n")


if __name__ == "__main__":
    main()

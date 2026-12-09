"""Command-line entry point for a native EM2D JSON survey."""

import argparse
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from .api import BACKENDS
from .survey import solve


def main():
    parser = argparse.ArgumentParser(
        description="Solve a CSEM, TEM, or GPR survey in a 2-D VTI model and save the fields to NPZ."
    )
    parser.add_argument(
        "request", type=Path, help="UTF-8 JSON with survey.type set to csem, tem, or gpr"
    )
    parser.add_argument("output", type=Path, help="Output NPZ")
    parser.add_argument(
        "--backend",
        metavar="{" + ",".join(BACKENDS) + "}",
        help="Override the backend named in the JSON request",
    )
    args = parser.parse_args()
    if args.request.resolve() == args.output.resolve():
        parser.error("Choose a different path for the output")
    try:
        request = json.loads(args.request.read_text(encoding="utf-8-sig"))
        result = solve(request, backend=args.backend)
    except (OSError, ValueError, KeyError, TypeError, ModuleNotFoundError, RuntimeError) as exc:
        parser.error(str(exc))
    temporary = None
    try:
        with NamedTemporaryFile(dir=args.output.parent, delete=False) as stream:
            temporary = Path(stream.name)
            np.savez_compressed(stream, **result)
        temporary.replace(args.output)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


if __name__ == "__main__":
    main()

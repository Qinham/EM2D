import argparse
from pathlib import Path

import numpy as np

from ..model import FIELD_NAMES
from . import Model, frequency_fields


def main():
    parser = argparse.ArgumentParser(
        description="Compute six Cartesian fields from a MATLAB layer model."
    )
    parser.add_argument("pars", type=Path)
    parser.add_argument("output", type=Path, help="Output NPZ")
    parser.add_argument(
        "--x", type=float, nargs="+", required=True, help="Global receiver coordinates in metres"
    )
    parser.add_argument("--z", type=float, nargs="+", help="Override receiver depth(s) in metres")
    parser.add_argument(
        "--frequency", type=float, nargs="+", help="Override positive frequencies in Hz"
    )
    parser.add_argument(
        "--strength", type=float, help="Override AmpSour (unit strength when omitted by prepare.m)"
    )
    parser.add_argument(
        "--filter", type=Path, help="Three-column sine/cosine DLF file, default Key 601"
    )
    args = parser.parse_args()
    model, f, z = Model.from_matlab(args.pars, strength=args.strength)
    f = f if args.frequency is None else np.asarray(args.frequency)
    z = np.broadcast_to(z if args.z is None else args.z, (len(args.x),))
    weights = None if args.filter is None else np.loadtxt(args.filter)
    fields = frequency_fields(
        model, f, args.x, z, weights, near_rule="adaptive", source_plane="below"
    )
    with args.output.open("wb") as stream:
        np.savez_compressed(
            stream,
            frequencies_hz=f,
            x_m=args.x,
            z_m=z,
            fields=fields,
            components=FIELD_NAMES,
        )


if __name__ == "__main__":
    main()

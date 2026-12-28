"""Verify the three original inference artifacts without loading the model."""

import argparse
from pathlib import Path

from .utils import file_sha256

PRIMARY = {
    "verifier.pt": "64957a7c80284aa50d7cc67a55ca1a1265a62c3be58e82dd4adf9a5d5b2c67fa",
    "baseline_utility.json": "1af3d7f077df3c750ec7236daab20466ed2824066049dd8420c6e501b4e0abac",
    "activation_bank.json": "e575ca598fda09895a635bff22bb959269a8ebb14ec86c239ec44d16d0315f2d",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    args = parser.parse_args()
    failed = False
    for name, expected in PRIMARY.items():
        path = args.weights / name
        actual = file_sha256(path) if path.is_file() else None
        status = "OK" if actual == expected else ("missing" if actual is None else "mismatch")
        print(f"{name}: {status}")
        failed |= actual != expected
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

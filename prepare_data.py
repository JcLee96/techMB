#!/usr/bin/env python
"""Datasets: verify TechMB, build the MechVQA training split, cache images.

    python prepare_data.py                     # verify the benchmark
    python prepare_data.py --split A1          # MechVQA train/val split
    python prepare_data.py --split A2          # MechVQA-TB train/val split
    python prepare_data.py --cache-images 8    # pre-resize to 8 MP (Qwen), 4 for Gemma
"""
import argparse
import pathlib
import runpy
import sys

REPO = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO))

from techmb import config, data                                  # noqa: E402

SPLIT_SCRIPT = {"A1": "rl/mechvqa.py", "A2": "rl/mechvqa_tb.py"}


def _run(script: str, argv: list) -> None:
    sys.argv = [str(REPO / script), *argv]
    runpy.run_path(str(REPO / script), run_name="__main__")


def check() -> int:
    """Is the cache on a path that survives a pod restart, and does the dataset
    still match the paper's Table 2?"""
    loc = data.cache_location()
    print("cache")
    for k, v in loc.items():
        print(f"  {k:12s} {v}")
    if not loc["persists"]:
        # A warning, not an error: on RunPod $HOME is wiped, but everywhere else
        # this is a normal cache location.
        print(f"\n!! HF_HOME is under $HOME, which RunPod wipes on restart.\n"
              f"   On RunPod:  export HF_HOME={config.workspace_root()}/.hf",
              file=sys.stderr)

    rows = data.load_techmb()          # raises if counts differ from Table 2
    print("\n" + data.describe(rows))
    img = rows[0].image()
    print(f"\nimage decode ok: {img.size} {img.mode}\ndata OK")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--split", choices=sorted(SPLIT_SCRIPT),
                    help="build the training split for this arm")
    ap.add_argument("--cache-images", type=float, metavar="MP",
                    help="pre-resize MechVQA drawings to this megapixel cap")
    ap.add_argument("--cache-dir", default=None)
    args = ap.parse_args()

    print("=== TechMB benchmark ===")
    rc = check()
    if rc != 0:
        return rc

    if args.split:
        print(f"\n=== {args.split} train/val split ===")
        _run(SPLIT_SCRIPT[args.split], ["--verify", "--split"])

    if args.cache_images:
        mp = args.cache_images
        out = args.cache_dir or f"{config.workspace_root()}/mechvqa-cache/{mp:g}mp"
        print(f"\n=== image cache: {mp:g} MP -> {out} ===")
        _run("rl/cache_images.py", ["--max-mp", str(mp), "--out", out])

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

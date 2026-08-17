#!/usr/bin/env python
"""Download the pinned model weights into weights/.

    python download_weights.py --only Qwen3.5-4B     # ~8.8G
    python download_weights.py --only Gemma-4-E2B    # ~9.6G
    python download_weights.py --verify              # check what is on disk

Versions are pinned in models.lock.yaml. Models load from weights/ rather than a
hub id, which keeps that pin and any modeling code beside them editable.
"""
import argparse
import pathlib
import sys

REPO = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(REPO / "src"))

from techmb.models import MODELS                                 # noqa: E402


def verify(name: str, hf_id: str, local: pathlib.Path) -> bool:
    # Compare by size, not file count -- an interrupted download leaves a short
    # file behind and the count still matches.
    from huggingface_hub import HfApi
    info = HfApi().model_info(hf_id, files_metadata=True)
    missing = [f.rfilename for f in info.siblings if not (local / f.rfilename).exists()]
    short = [f.rfilename for f in info.siblings
             if (local / f.rfilename).exists() and f.size
             and (local / f.rfilename).stat().st_size != f.size]
    total = sum(f.size or 0 for f in info.siblings)
    ok = not missing and not short
    print(f"{'OK ' if ok else 'BAD'} {name:16s} {total / 1e9:6.1f} GB  "
          f"files {len(info.siblings):3d}  missing {len(missing)}  short {len(short)}")
    return ok


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--only", action="append", default=None, choices=sorted(MODELS))
    ap.add_argument("--verify", action="store_true", help="check, do not download")
    args = ap.parse_args()

    todo = {n: s for n, s in MODELS.items()
            if not args.only or n in set(args.only)}
    if not todo:
        print("nothing selected")
        return 1

    all_ok = True
    for name, (hf_id, local, _kind, _arm) in todo.items():
        dest = REPO / "weights" / local
        if not args.verify:
            from huggingface_hub import snapshot_download
            print(f"--- {name} <- {hf_id}")
            snapshot_download(hf_id, local_dir=str(dest))
        all_ok &= verify(name, hf_id, dest)
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

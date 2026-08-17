#!/usr/bin/env python
"""Pre-resize the MechVQA images once so training stops paying for it every step.

    python rl/cache_images.py --max-mp 2   --out <workspace>/mechvqa-cache/2mp   # Gemma
    python rl/cache_images.py --max-mp 8   --out <workspace>/mechvqa-cache/8mp   # Qwen

WHY.  Measured on the live Gemma run, a step costs 14.6 s against a theoretical
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
_WS = Path(os.environ.get("TECHMB_WORKSPACE", REPO.parent))
sys.path.insert(0, str(REPO))

DEFAULT_ROOT = Path(os.environ.get(
    "MECHVQA_ROOT", str(_WS / "MechVQA" / "benchmark_data")))


def _one(args) -> tuple:
    """Resize a single image.  Module-level so it pickles for the process pool."""
    src, dst, max_px = args
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None

    dst = Path(dst)
    if dst.exists():
        return ("skip", 0, 0)
    dst.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(src) as im:
        im = im.convert("RGB")
        before = im.width * im.height
        if before > max_px:
            scale = (max_px / before) ** 0.5
            im = im.resize((max(1, int(im.width * scale)),
                            max(1, int(im.height * scale))), Image.LANCZOS)
        after = im.width * im.height
        # PNG for lossless re-encode would be large and slow to decode; JPEG at
        # 95 is visually lossless for line art at this scale and decodes fast,
        # which is the entire point of the cache.
        tmp = dst.with_suffix(dst.suffix + ".tmp")
        im.save(tmp, "JPEG", quality=95, optimize=False)
        os.replace(tmp, dst)
    return ("done", before, after)


def build(root: Path, out: Path, max_mp: float, workers: int) -> dict:
    max_px = int(max_mp * 1_000_000)
    rows = [json.loads(l) for l in
            (root / "vqa_benchmark" / "mechvqa_benchmark.jsonl")
            .read_text(encoding="utf-8").splitlines() if l.strip()]
    rel = sorted({r["images"][0] for r in rows})
    # Cached files keep the SOURCE-RELATIVE path with a .jpg suffix, so the
    # lookup in build_dataset is a pure path substitution with no index to keep
    # in sync.
    jobs = [(str(root / p), str((out / p).with_suffix(".jpg")), max_px) for p in rel]

    print(f"  source  {root}")
    print(f"  cache   {out}   (max {max_mp} MP)")
    print(f"  images  {len(jobs)}   workers {workers}")
    t0 = time.time()
    done = skipped = 0
    px_before = px_after = 0
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_one, j) for j in jobs]
        for i, f in enumerate(as_completed(futs), 1):
            try:
                status, b, a = f.result()
            except Exception as exc:                    # noqa: BLE001
                print(f"    FAILED: {type(exc).__name__}: {exc}")
                continue
            if status == "skip":
                skipped += 1
            else:
                done += 1
                px_before += b
                px_after += a
            if i % 100 == 0 or i == len(jobs):
                print(f"    {i}/{len(jobs)}  ({time.time() - t0:.0f}s)")

    def du(p):
        return sum(f.stat().st_size for f in Path(p).rglob("*") if f.is_file())

    meta = {
        "source": str(root), "cache": str(out), "max_mp": max_mp,
        "n_images": len(jobs), "written": done, "already_present": skipped,
        "megapixels_before": round(px_before / 1e6, 1),
        "megapixels_after": round(px_after / 1e6, 1),
        "bytes_source": du(root / "images"),
        "bytes_cache": du(out),
        "elapsed_s": round(time.time() - t0, 1),
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "cache_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"\n  wrote {done}, skipped {skipped}")
    if done:
        print(f"  pixels {meta['megapixels_before']:.0f} MP -> "
              f"{meta['megapixels_after']:.0f} MP  "
              f"({100 * px_after / max(1, px_before):.0f}%)")
    print(f"  bytes  {meta['bytes_source'] / 1e6:.0f} MB -> "
          f"{meta['bytes_cache'] / 1e6:.0f} MB")
    print(f"  {meta['elapsed_s']:.0f}s")
    return meta


def main() -> int:
    ap = argparse.ArgumentParser(description="Pre-resize MechVQA images")
    ap.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max-mp", type=float, required=True)
    ap.add_argument("--workers", type=int, default=max(2, (os.cpu_count() or 8) // 2),
                    help="half the cores by default: the GPU run needs the rest "
                         "for its own dataloader, and this is meant to run "
                         "BESIDE a training job without slowing it down")
    args = ap.parse_args()
    build(args.root, args.out, args.max_mp, args.workers)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

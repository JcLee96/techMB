"""MechVQA -- the RL training set.  Load, verify, split, convert.

    python rl/mechvqa.py --verify           # integrity check against RELEASE_CHECK.md
    python rl/mechvqa.py --split            # write train/val split to $RL_RUNS/data

Source: https://github.com/xiaofengShi/MechVQA (arXiv:2605.30794, ICML 2026),
"""
import argparse
import hashlib
import json
import os
import random
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

_WS = Path(os.environ.get("TECHMB_WORKSPACE",
                          Path(__file__).resolve().parents[2]))
DEFAULT_ROOT = Path(os.environ.get(
    "MECHVQA_ROOT", str(_WS / "MechVQA" / "benchmark_data")))
JSONL = "vqa_benchmark/mechvqa_benchmark.jsonl"

# From benchmark_data/RELEASE_CHECK.md.  Kept here so a silently different
# download shows up as a mismatch instead of quietly shifting the training set.
EXPECTED = {
    "n_records": 1185,
    "n_images": 562,
    "language": {"中文": 850, "英文": 335},
    "difficulty": {"Easy": 580, "Medium": 419, "Hard": 186},
    "capability": {"Recognition": 642, "Reasoning": 289, "Judging": 254},
    "subcategory": {
        "Dimension & Annotation": 445, "Geometric Calculation": 207,
        "Anomaly Detection": 192, "Item Localization": 113,
        "Consistency Judgment": 60, "Text & Table": 43,
        "Identification & Counting": 41, "Projection & Multi-view": 33,
        "Structure Understanding": 29, "Assembly Relationship": 22,
    },
}

# rl-experiment.md section 3.5 / Kong et al. [30] Fig 8: Reasoning and Judging
# records are multi-step *compositional traces*; Recognition records are atomic.
# The compositional half is the part that must never be dropped, so the label is
# attached at load time and carried through the split.
COMPOSITIONAL = {"Reasoning", "Judging"}


@dataclass
class Record:
    idx: int
    question: str
    answer: str
    image: str                      # path relative to benchmark_data/
    difficulty: str
    capability: str
    subcategory: str
    language: str
    explanation: str
    qualityscore: float
    image_px: Optional[int] = None  # filled by --measure

    @property
    def compositional(self) -> bool:
        return self.capability in COMPOSITIONAL

    @property
    def stratum(self) -> str:
        return f"{self.difficulty}/{self.capability}"


def load(root: Path = DEFAULT_ROOT) -> List[Record]:
    path = root / JSONL
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found.\n"
            f"  git clone --depth 1 https://github.com/xiaofengShi/MechVQA.git "
            f"{_WS}/MechVQA\n"
            f"  or set MECHVQA_ROOT to the benchmark_data directory.")
    out = []
    for i, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
        if not line.strip():
            continue
        r = json.loads(line)
        msgs = {m["role"]: m["content"] for m in r["messages"]}
        m = r["metadata"]
        out.append(Record(
            idx=i, question=msgs["user"], answer=msgs["assistant"],
            image=r["images"][0], difficulty=m["difficulty"],
            capability=m["capability"], subcategory=m["subcategory"],
            language=m["language"], explanation=m.get("explanation", ""),
            qualityscore=float(r.get("qualityscore", 1.0))))
    return out


def dataset_sha(root: Path = DEFAULT_ROOT) -> str:
    """SHA-256 of the JSONL.  Goes into every result file (serving doc section 9)."""
    return hashlib.sha256((root / JSONL).read_bytes()).hexdigest()


# ------------------------------------------------------------------ verify

def verify(root: Path = DEFAULT_ROOT, check_images: bool = True) -> bool:
    recs = load(root)
    ok = True

    def check(label, got, want):
        nonlocal ok
        good = got == want
        ok &= good
        print(f"  [{'ok ' if good else 'BAD'}] {label}: {got}" +
              ("" if good else f"   expected {want}"))

    print(f"MechVQA at {root}")
    print(f"  sha256(jsonl) = {dataset_sha(root)}")
    print(f"  bytes         = {(root / JSONL).stat().st_size}")
    check("records", len(recs), EXPECTED["n_records"])
    check("unique images", len({r.image for r in recs}), EXPECTED["n_images"])
    for field_name in ("language", "difficulty", "capability", "subcategory"):
        got = dict(Counter(getattr(r, field_name) for r in recs))
        check(field_name, {k: got.get(k, 0) for k in EXPECTED[field_name]},
              EXPECTED[field_name])

    if check_images:
        missing = [r.image for r in recs if not (root / r.image).exists()]
        check("missing image files", len(missing), 0)
        if missing:
            for m in missing[:5]:
                print(f"        {m}")

    comp = sum(r.compositional for r in recs)
    print(f"  compositional (Reasoning+Judging) : {comp}   "
          f"atomic (Recognition): {len(recs) - comp}")
    print(f"  qualityscore < 0.5                : "
          f"{sum(r.qualityscore < 0.5 for r in recs)}")
    print("\nVERIFIED" if ok else "\nMISMATCH -- do not train on this copy")
    return ok


# ------------------------------------------------------------------- split

def stratified_split(recs: List[Record], n_val: int = 100, seed: int = 42):
    """Deterministic difficulty x capability stratified split."""
    buckets: Dict[str, List[Record]] = defaultdict(list)
    for r in recs:
        buckets[r.stratum].append(r)

    total = len(recs)
    exact = {k: len(v) * n_val / total for k, v in buckets.items()}
    take = {k: int(v) for k, v in exact.items()}
    # Largest remainder: hand out the leftover slots to the strata that lost the
    # most to flooring, so the val set totals exactly n_val.
    leftover = n_val - sum(take.values())
    for k in sorted(exact, key=lambda k: (-(exact[k] - take[k]), k))[:leftover]:
        take[k] += 1

    rng = random.Random(seed)
    val, train = [], []
    for k in sorted(buckets):
        pool = sorted(buckets[k], key=lambda r: r.idx)
        rng.shuffle(pool)
        val.extend(pool[:take[k]])
        train.extend(pool[take[k]:])
    val.sort(key=lambda r: r.idx)
    train.sort(key=lambda r: r.idx)
    return train, val


def _as_dict(r: Record, root: Path) -> dict:
    return {
        "idx": r.idx, "question": r.question, "answer": r.answer,
        "image": r.image, "image_abs": str(root / r.image),
        "difficulty": r.difficulty, "capability": r.capability,
        "subcategory": r.subcategory, "language": r.language,
        "qualityscore": r.qualityscore, "compositional": r.compositional,
    }


def write_split(root: Path, out_dir: Path, n_val: int = 100, seed: int = 42,
                min_quality: float = 0.0) -> dict:
    recs = load(root)
    dropped = 0
    if min_quality > 0:
        before = len(recs)
        recs = [r for r in recs if r.qualityscore >= min_quality]
        dropped = before - len(recs)

    train, val = stratified_split(recs, n_val=n_val, seed=seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in (("train", train), ("val", val)):
        p = out_dir / f"{name}.jsonl"
        with p.open("w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(_as_dict(r, root), ensure_ascii=False) + "\n")
        print(f"  wrote {p}  ({len(rows)} rows)")

    meta = {
        "source": str(root), "dataset_sha256": dataset_sha(root),
        "n_total": len(recs), "n_train": len(train), "n_val": len(val),
        "seed": seed, "n_val_requested": n_val,
        "min_quality": min_quality, "dropped_low_quality": dropped,
        "train_compositional": sum(r.compositional for r in train),
        "val_compositional": sum(r.compositional for r in val),
        "val_strata": dict(Counter(r.stratum for r in val)),
        "train_strata": dict(Counter(r.stratum for r in train)),
    }
    (out_dir / "split_meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"  wrote {out_dir / 'split_meta.json'}")
    print(f"  train compositional {meta['train_compositional']}/{len(train)}   "
          f"val compositional {meta['val_compositional']}/{len(val)}")
    return meta


# ----------------------------------------------------------------- measure

def measure_images(root: Path = DEFAULT_ROOT, out: Optional[Path] = None) -> dict:
    """Pixel counts per record. Feeds the max_pixels decision (section 3.5/5.3)."""
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None       # these are legitimately huge

    recs = load(root)
    sizes: Dict[str, int] = {}
    for r in recs:
        if r.image not in sizes:
            with Image.open(root / r.image) as im:
                sizes[r.image] = im.width * im.height
        r.image_px = sizes[r.image]

    px = sorted(r.image_px for r in recs)
    def pct(p):
        return px[min(len(px) - 1, int(p * len(px)))]

    buckets = Counter()
    for r in recs:
        mp = r.image_px / 1e6
        buckets["<1MP" if mp < 1 else "1-4MP" if mp < 4
                else "4-10MP" if mp < 10 else ">10MP"] += 1

    report = {
        "n_records": len(recs), "n_images": len(sizes),
        "record_px": {"p10": pct(0.10), "median": pct(0.50), "p90": pct(0.90),
                      "max": px[-1], "min": px[0]},
        "record_mp": {k: round(v / 1e6, 2) for k, v in
                      {"p10": pct(0.10), "median": pct(0.50), "p90": pct(0.90),
                       "max": px[-1], "min": px[0]}.items()},
        "buckets_by_record": dict(buckets),
    }
    print(json.dumps(report, indent=2))
    if out:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"wrote {out}")
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description="MechVQA loading / verification / split")
    ap.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--split", action="store_true")
    ap.add_argument("--measure", action="store_true")
    ap.add_argument("--n-val", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--min-quality", type=float, default=0.0,
                    help="drop records below this qualityscore (ablation; "
                         "17 records are <0.5). Default 0 = keep everything.")
    ap.add_argument("--out-dir", type=Path,
                    default=Path(os.environ.get("RL_RUNS", str(_WS / "rl-runs"))) / "data")
    args = ap.parse_args()

    if not (args.verify or args.split or args.measure):
        ap.error("pick at least one of --verify / --split / --measure")
    rc = 0
    if args.verify:
        rc |= 0 if verify(args.root) else 1
    if args.measure:
        measure_images(args.root, args.out_dir / "image_sizes.json")
    if args.split:
        write_split(args.root, args.out_dir, n_val=args.n_val, seed=args.seed,
                    min_quality=args.min_quality)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())

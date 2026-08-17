"""MechVQA-TB -- the MechVQA drawings relabelled in TechMB format.

    python rl/mechvqa_tb.py --verify           # integrity check
    python rl/mechvqa_tb.py --split            # write train/val to $RL_RUNS/data-tb
    python rl/mechvqa_tb.py --split --save-hf  # + datasets.save_to_disk

Source: a JSONL of 562 relabelled drawings. That file is NOT released -- pass
`--src` to point at your own conversion. EXPECTED below records the shape ours
had, so a differently-sized set fails `--verify` instead of quietly training on
something else.
"""
import argparse
import hashlib
import json
import os
import random
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

REPO = Path(__file__).resolve().parents[1]
_WS = Path(os.environ.get("TECHMB_WORKSPACE", REPO.parent))
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO))

DEFAULT_SRC = REPO / "rl" / "convert" / "dataset" / "mechvqa_tb.jsonl"
DEFAULT_IMAGE_ROOT = Path(os.environ.get(
    "MECHVQA_ROOT", str(_WS / "MechVQA" / "benchmark_data")))

# From rl/convert/dataset/README.md, which merge.py wrote.  Kept here for the
# same reason mechvqa.py keeps EXPECTED: a silently regenerated conversion shows
# up as a mismatch instead of quietly shifting the training set.
EXPECTED = {
    "n_rows": 1827,
    "n_drawings": 558,
    "task_id": {"t900": 369, "t901": 369, "t033": 207, "t112": 204,
                "t311": 175, "t323": 172, "t215": 171, "t214": 86, "t031": 74},
    "eval_type": {"choice": 1177, "matching": 650},
    "label_confidence": {"high": 1294, "medium": 481, "low": 52},
    "arm": {1: 1049, 2: 778},
}

# Ordered worst-to-best so `--min-confidence` is a threshold rather than a set.
CONFIDENCE_ORDER = ["low", "medium", "high"]


@dataclass
class Record:
    index: int                      # position in the JSONL == the CSV's index
    drw_id: str
    task_id: str
    task_type: str                  # OCR | VU | VR
    eval_type: str                  # choice | matching
    question: str
    answer: str
    label_confidence: str           # high | medium | low
    image: str                      # path relative to benchmark_data/
    drawing_type: str
    arm: int                        # 1 = full 7-task pass, 2 = t900/t901 only
    nominal_mm: Optional[float]
    image_index: Optional[int]

    @property
    def stratum(self) -> str:
        """Per-DRAWING label, not per-row -- both fields are constant within a
        drawing (checked in verify), which is what lets the grouped split
        stratify on it without picking a representative row."""
        return f"arm{self.arm}/{self.drawing_type}"


def load(src: Path = DEFAULT_SRC,
         min_confidence: str = "low", unescape: bool = True) -> List[Record]:
    r"""Load the conversion. `min_confidence` drops rows below the threshold."""
    from techmb.data import unescape_question
    if not src.exists():
        raise FileNotFoundError(
            f"{src} not found.\n"
            f"  the relabelled set is not released -- pass --src to point at\n"
            f"  your own conversion, or use --arm A1 (MechVQA as released).")
    if min_confidence not in CONFIDENCE_ORDER:
        raise ValueError(f"min_confidence must be one of {CONFIDENCE_ORDER}")
    floor = CONFIDENCE_ORDER.index(min_confidence)

    out = []
    for i, line in enumerate(src.read_text(encoding="utf-8").splitlines()):
        if not line.strip():
            continue
        r = json.loads(line)
        if CONFIDENCE_ORDER.index(r["label_confidence"]) < floor:
            continue
        out.append(Record(
            index=i, drw_id=r["drw_id"], task_id=r["task_id"],
            task_type=r["task_type"], eval_type=r["eval_type"],
            question=(unescape_question(r["question"]) if unescape
                      else r["question"]),
            answer=(unescape_question(r["answer"]).strip() if unescape
                    else r["answer"]),
            label_confidence=r["label_confidence"], image=r["src_image"],
            drawing_type=r["drawing_type"], arm=int(r["arm"]),
            nominal_mm=r["nominal_mm"], image_index=r["image_index"]))
    return out


def dataset_sha(src: Path = DEFAULT_SRC) -> str:
    """SHA-256 of the JSONL.  Goes into split_meta.json the way mechvqa.py's
    does, so a result file can be traced back to the exact conversion."""
    return hashlib.sha256(src.read_bytes()).hexdigest()


# ------------------------------------------------------------------ verify

def verify(src: Path = DEFAULT_SRC, image_root: Path = DEFAULT_IMAGE_ROOT,
           check_images: bool = True, cache_dir: Optional[Path] = None) -> bool:
    recs = load(src)
    ok = True

    def check(label, got, want):
        nonlocal ok
        good = got == want
        ok &= good
        print(f"  [{'ok ' if good else 'BAD'}] {label}: {got}" +
              ("" if good else f"   expected {want}"))

    print(f"MechVQA-TB at {src}")
    print(f"  sha256(jsonl) = {dataset_sha(src)}")
    print(f"  bytes         = {src.stat().st_size}")
    check("rows", len(recs), EXPECTED["n_rows"])
    check("unique drawings", len({r.drw_id for r in recs}),
          EXPECTED["n_drawings"])
    for field_name in ("task_id", "eval_type", "label_confidence", "arm"):
        got = dict(Counter(getattr(r, field_name) for r in recs))
        check(field_name, {k: got.get(k, 0) for k in EXPECTED[field_name]},
              EXPECTED[field_name])

    # The grouped split stratifies on a per-drawing label. If arm or
    # drawing_type ever varied within a drawing that label would be ambiguous
    # and the split would silently pick whichever row it saw first.
    for field_name in ("arm", "drawing_type", "image"):
        by_drw = defaultdict(set)
        for r in recs:
            by_drw[r.drw_id].add(getattr(r, field_name))
        check(f"drawings with a single {field_name}",
              sum(len(v) == 1 for v in by_drw.values()), len(by_drw))

    # Answer letters must be inside the option list, or scoring.py grades a
    # rollout against a letter the question never offered.
    from techmb import data as techmb_data
    bad_letter = []
    for r in recs:
        n = techmb_data.NUM_CHOICES.get(r.task_id)
        if r.eval_type != "choice" or not n:
            continue
        limit = chr(ord("A") + n - 1)
        if any(not ("A" <= c <= limit) for c in r.answer.split(",")):
            bad_letter.append((r.index, r.task_id, r.answer))
    check("answers outside the option range", len(bad_letter), 0)
    for i, t, a in bad_letter[:5]:
        print(f"        row {i} {t}: {a!r}")

    # The prompt shape the policy will actually be trained on. Counted rather
    # than trusted: this is the field that silently differs from what the
    # evaluation shows the model (see load()'s docstring).
    check("rows still carrying a literal backslash-n after unescaping",
          sum("\\n" in r.question or "\\n" in r.answer for r in recs), 0)
    check("choice rows whose options are real newlines",
          sum("\n" in r.question for r in recs if r.eval_type == "choice"),
          sum(1 for r in recs if r.eval_type == "choice"))

    # Every task_id must be registered, or Row.task_type raises KeyError the
    # first time a result file is written rather than here.
    unregistered = sorted({r.task_id for r in recs}
                          - set(techmb_data.TASK_TYPE))
    check("task ids missing from techmb.data.TASK_TYPE", unregistered, [])

    if check_images:
        images = sorted({r.image for r in recs})
        missing = [p for p in images if not (image_root / p).exists()]
        check(f"missing source images under {image_root}", len(missing), 0)
        for m in missing[:5]:
            print(f"        {m}")
        if cache_dir:
            absent = [p for p in images
                      if not (cache_dir / p).with_suffix(".jpg").exists()]
            check(f"images absent from cache {cache_dir}", len(absent), 0)
            for m in absent[:5]:
                print(f"        {m}")

    low = sum(r.label_confidence == "low" for r in recs)
    print(f"  low-confidence rows (dropped by --min-confidence medium): {low}")
    print("\nVERIFIED" if ok else "\nMISMATCH -- do not train on this copy")
    return ok


# ------------------------------------------------------------------- split

def grouped_split(recs: List[Record], n_val: int = 100, seed: int = 42):
    """Drawing-grouped, stratum-proportional split. Deterministic."""
    by_drw: Dict[str, List[Record]] = defaultdict(list)
    for r in recs:
        by_drw[r.drw_id].append(r)
    strata: Dict[str, List[str]] = defaultdict(list)
    for drw, rows in by_drw.items():
        strata[rows[0].stratum].append(drw)

    # Rows -> drawings, on the mean, then distribute those drawings across
    # strata in proportion to how many drawings each stratum holds.
    n_val_drw = min(len(by_drw),
                    max(1, round(len(by_drw) * n_val / max(1, len(recs)))))
    exact = {k: len(v) * n_val_drw / len(by_drw) for k, v in strata.items()}
    take = {k: int(v) for k, v in exact.items()}
    leftover = n_val_drw - sum(take.values())
    for k in sorted(exact, key=lambda k: (-(exact[k] - take[k]), k))[:leftover]:
        take[k] += 1

    rng = random.Random(seed)
    val_drw: List[str] = []
    for k in sorted(strata):
        pool = sorted(strata[k])
        rng.shuffle(pool)
        val_drw.extend(pool[:take[k]])
    val_set = set(val_drw)

    val = sorted((r for r in recs if r.drw_id in val_set), key=lambda r: r.index)
    train = sorted((r for r in recs if r.drw_id not in val_set),
                   key=lambda r: r.index)
    return train, val


def _as_dict(r: Record, image_root: Path) -> dict:
    """One JSONL row. `question`/`answer`/`image_abs` are what
    train_grpo.build_dataset reads; the rest rides along for the reward and for"""
    return {
        "index": r.index, "drw_id": r.drw_id, "task_id": r.task_id,
        "task_type": r.task_type, "eval_type": r.eval_type,
        "question": r.question, "answer": r.answer,
        "label_confidence": r.label_confidence,
        "image": r.image, "image_abs": str(image_root / r.image),
        "drawing_type": r.drawing_type, "arm": r.arm,
        "nominal_mm": r.nominal_mm, "image_index": r.image_index,
    }


def write_split(src: Path, image_root: Path, out_dir: Path, n_val: int = 100,
                seed: int = 42, min_confidence: str = "medium",
                save_hf: bool = False, unescape: bool = True) -> dict:
    all_recs = load(src, min_confidence="low", unescape=unescape)
    recs = load(src, min_confidence=min_confidence, unescape=unescape)
    dropped = len(all_recs) - len(recs)

    # THE TRAIN/EVAL PROMPT SHAPE, ASSERTED RATHER THAN ASSUMED. Under
    # unescape=True not one row may still carry a literal backslash-n: if any
    # did, the policy would train on a prompt shape the evaluation never
    # produces, and nothing downstream would notice (see load()'s docstring).
    if unescape:
        bad = [r.index for r in recs if "\\n" in r.question or "\\n" in r.answer]
        if bad:
            raise RuntimeError(
                f"{len(bad)} rows still carry a literal backslash-n after "
                f"unescaping (first: {bad[:5]}). techmb.data.unescape_question "
                f"did not cover this conversion's escaping -- do not train on "
                f"this split.")

    train, val = grouped_split(recs, n_val=n_val, seed=seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in (("train", train), ("val", val)):
        p = out_dir / f"{name}.jsonl"
        with p.open("w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(_as_dict(r, image_root),
                                    ensure_ascii=False) + "\n")
        print(f"  wrote {p}  ({len(rows)} rows, "
              f"{len({x.drw_id for x in rows})} drawings)")

    overlap = {r.drw_id for r in train} & {r.drw_id for r in val}
    if overlap:                     # the invariant the whole split exists for
        raise RuntimeError(f"drawing leaked across the split: {sorted(overlap)[:5]}")

    meta = {
        "source": str(src), "dataset_sha256": dataset_sha(src),
        "image_root": str(image_root),
        "n_total": len(recs), "n_train": len(train), "n_val": len(val),
        "n_train_drawings": len({r.drw_id for r in train}),
        "n_val_drawings": len({r.drw_id for r in val}),
        "seed": seed, "n_val_requested": n_val,
        "min_confidence": min_confidence, "dropped_low_confidence": dropped,
        "grouped_by": "drw_id",
        # Recorded because it decides what the model is shown. train_grpo.py
        # copies split_meta.json into run_config.json, so this ends up inside
        # train_config_hash -- an escaped and an unescaped run can never be
        # mistaken for the same experiment.
        "unescape": unescape,
        "val_strata": dict(Counter(r.stratum for r in val)),
        "train_strata": dict(Counter(r.stratum for r in train)),
        "val_tasks": dict(Counter(r.task_id for r in val)),
        "train_tasks": dict(Counter(r.task_id for r in train)),
    }
    (out_dir / "split_meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"  wrote {out_dir / 'split_meta.json'}")
    print(f"  train {len(train)} rows / {meta['n_train_drawings']} drawings   "
          f"val {len(val)} rows / {meta['n_val_drawings']} drawings")

    if save_hf:
        save_to_disk(train, val, image_root, out_dir / "hf")
    return meta


def save_to_disk(train: List[Record], val: List[Record], image_root: Path,
                 out: Path) -> None:
    """A `datasets` DatasetDict beside the JSONL, holding the SAME rows."""
    from datasets import Dataset, DatasetDict

    dd = DatasetDict({
        "train": Dataset.from_list([_as_dict(r, image_root) for r in train]),
        "val": Dataset.from_list([_as_dict(r, image_root) for r in val]),
    })
    out.parent.mkdir(parents=True, exist_ok=True)
    dd.save_to_disk(str(out))
    print(f"  wrote {out}  (load_from_disk; images are paths, not bytes)")


def main() -> int:
    ap = argparse.ArgumentParser(
        description="MechVQA-TB loading / verification / split")
    ap.add_argument("--src", type=Path, default=DEFAULT_SRC)
    ap.add_argument("--image-root", type=Path, default=DEFAULT_IMAGE_ROOT)
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--split", action="store_true")
    ap.add_argument("--save-hf", action="store_true",
                    help="also datasets.save_to_disk into <out-dir>/hf")
    ap.add_argument("--cache-dir", type=Path,
                    help="check the pre-resized image cache too, e.g. "
                         "/root/local/mechvqa-cache/8mp (--verify only)")
    ap.add_argument("--n-val", type=int, default=100,
                    help="TARGET val rows; drawings are indivisible so the "
                         "actual count is close, not equal (see split_meta)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--min-confidence", choices=CONFIDENCE_ORDER,
                    default="medium",
                    help="drop rows below this label_confidence. Default "
                         "medium drops the 52 low rows (convert README s5.4); "
                         "pass low to keep everything.")
    ap.add_argument("--escaped", action="store_true",
                    help="keep the released escape sequences instead of "
                         "turning them into real newlines. The DEFAULT is to "
                         "unescape, because techmb.data.load_techmb does and "
                         "the evaluation must see the same prompt shape as "
                         "training -- see load()'s docstring. Use this only to "
                         "reproduce an escaped-condition run on purpose.")
    ap.add_argument("--out-dir", type=Path,
                    default=Path(os.environ.get("RL_RUNS", str(_WS / "rl-runs")))
                    / "data-tb")
    args = ap.parse_args()

    if not (args.verify or args.split):
        ap.error("pick at least one of --verify / --split")
    rc = 0
    if args.verify:
        rc |= 0 if verify(args.src, args.image_root,
                          cache_dir=args.cache_dir) else 1
    if args.split:
        write_split(args.src, args.image_root, args.out_dir, n_val=args.n_val,
                    seed=args.seed, min_confidence=args.min_confidence,
                    save_hf=args.save_hf, unescape=not args.escaped)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())

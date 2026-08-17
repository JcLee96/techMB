"""Batched greedy TechMB evaluation -- the fast HF path.

Same result schema as evaluate.py, so report.py reads it unchanged. No resume
here: this module never loads a checkpoint, so there is none to match wrongly.
Driven by evaluate.py at the repo root (`--backend batched`).
"""
import argparse
import time
from pathlib import Path
from typing import List, Optional

from . import data, prompts, scoring
from .evaluate import _atomic_write, _payload
from .models import MODELS, GenConfig, build_model


def run(model_name: str, batch_size: int = 16, no_think: bool = False,
        device: str = "cuda", match_mode: str = "paper",
        output_dir: Path = Path("results"), max_new_tokens: int = 128,
        limit: Optional[int] = None, task_ids: Optional[List[str]] = None,
        seed: int = 42, unescape: bool = True,
        max_tiles: Optional[int] = None) -> dict:
    from transformers import set_seed
    set_seed(seed)

    rows = data.load_techmb(unescape=unescape)
    if task_ids:
        rows = [r for r in rows if r.task_id in set(task_ids)]
    if limit and limit < len(rows):
        stride = max(len(rows) // limit, 1)
        rows = rows[::stride][:limit]

    # InternVL only; an InternVL run at the default must record 12, not null.
    _, _, kind, _ = MODELS[model_name]
    effective_max_tiles = (max_tiles if max_tiles is not None
                           else (12 if kind == "internvl" else None))

    enable_thinking = False if no_think else None
    print(f"=== {model_name} | {len(rows)} rows | batch={batch_size} | "
          f"{'no-think' if no_think else 'default-think'} ===")
    vlm = build_model(model_name, device=device,
                      gen=GenConfig(max_new_tokens=max_new_tokens),
                      enable_thinking=enable_thinking, max_tiles=effective_max_tiles)
    print(f"loaded {vlm}")

    digest = data.prompt_digest(rows, unescape=unescape)

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    slug = model_name.replace("/", "-").replace(".", "_")
    if limit:
        # docs/code-notes.md#eval-limit-filename
        slug += f"-limit{limit}"
    path = out_dir / f"{slug}.json"

    records, started = [], time.time()
    for start in range(0, len(rows), batch_size):
        batch = rows[start:start + batch_size]
        images = [r.image() for r in batch]
        qs = [prompts.build_prompt(r.question, r.eval_type) for r in batch]
        try:
            responses = vlm.generate_batch(images, qs)
        except Exception as exc:                       # noqa: BLE001
            # A whole batch failing must not lose the run; score them wrong.
            responses = [f"<ERROR: {type(exc).__name__}: {exc}>"] * len(batch)

        for r, resp in zip(batch, responses):
            verdict = scoring.score_row(resp, r.eval_type, r.answer,
                                        match_mode=match_mode)
            records.append({
                "index": r.index, "task_id": r.task_id,
                "task_type": r.task_type, "eval_type": r.eval_type,
                "drw_id": r.drw_id, "drw_complexity": r.drw_complexity,
                "label_confidence": r.label_confidence,
                "gold": r.answer, "response": resp,
                "parsed": verdict.parsed, "correct": verdict.correct,
                "unsure": verdict.unsure,
            })

        done = len(records)
        acc = 100.0 * sum(x["correct"] for x in records) / done
        rate = done / (time.time() - started)
        print(f"  {done}/{len(rows)}  acc {acc:5.2f}%  {rate:.2f} rows/s")
        _atomic_write(path, _payload(model_name, seed, match_mode,
                                     max_new_tokens, len(rows),
                                     time.time() - started, records,
                                     complete=False, limit=limit, unescape=unescape,
                                     max_tiles=effective_max_tiles))

    payload = _payload(model_name, seed, match_mode, max_new_tokens, len(rows),
                       time.time() - started, records, complete=True, limit=limit,
                       dataset_digest=digest, unescape=unescape,
                       max_tiles=effective_max_tiles)
    payload["engine"] = "hf-batched"
    payload["batch_size"] = batch_size
    payload["think"] = not no_think
    _atomic_write(path, payload)

    s = payload["summary"]
    print(f"\noverall {s['overall']['acc']:.2f}%  "
          f"({done / (time.time() - started):.2f} rows/s, "
          f"{time.time() - started:.0f}s total)")
    for task, blk in s["by_task"].items():
        base = data.random_baseline(task)
        tail = f"  random {base:.1f}%" if base else ""
        print(f"  {task} [{data.TASK_TYPE[task]}] {blk['acc']:6.2f}%  "
              f"n={blk['n']:3d}{tail}")
    print(f"wrote {path}")
    return payload


def main() -> int:
    ap = argparse.ArgumentParser(description="Batched TechMB evaluation (fast)")
    ap.add_argument("--model", required=True, choices=sorted(MODELS))
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--no-think", action="store_true",
                    help="force reasoning models to answer directly (fast)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--match-mode", default="paper",
                    choices=["lenient", "strict", "paper"])
    ap.add_argument("--max-new-tokens", type=int, default=128)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--task-id", dest="task_ids", action="append", default=None)
    ap.add_argument("--output-dir", type=Path, default=Path("results"))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--escaped", action="store_true",
                    help="load question/answer as released, escape sequences "
                         "left in -- default un-escapes both (see evaluate.py)")
    ap.add_argument("--max-tiles", type=int, default=None,
                    help="InternVL dynamic-tiling cap; only valid for "
                         "internvl models (see evaluate.py)")
    args = ap.parse_args()

    run(args.model, batch_size=args.batch_size, no_think=args.no_think,
        device=args.device, match_mode=args.match_mode,
        output_dir=args.output_dir, max_new_tokens=args.max_new_tokens,
        limit=args.limit, task_ids=args.task_ids, seed=args.seed,
        unescape=not args.escaped, max_tiles=args.max_tiles)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

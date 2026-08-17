"""Run one VLM over TechMB, zero-shot, and write per-row results.

Every raw response is stored, not just the score -- that is what makes it
possible to see WHY a row was wrong and to re-score without re-running.
"""
import argparse
import json
import os
import re
import time
from pathlib import Path
from typing import Dict, List, Optional

from . import data, prompts, scoring
from .models import ARM, MAX_NEW_TOKENS, MODELS, GenConfig, build_model


def _payload(model_name, seed, match_mode, max_new_tokens, n_rows,
             elapsed, records, complete, dataset_digest=None,
             unescape=True, max_tiles=None, model_dir=None,
             enable_thinking=None, limit=None):
    """Assemble the run record. hf_id comes from MODELS, not the loaded model,
    so a fully-resumed run finalises without loading weights."""
    return {
        "model": model_name, "hf_id": MODELS[model_name][0],
        "arm": ARM[model_name], "setting": "zero-shot", "seed": seed,
        "match_mode": match_mode, "max_new_tokens": max_new_tokens,
        # Identifies the exact prompts these responses answer.
        "dataset_digest": dataset_digest,
        # Conditions absorbed into the digest, kept human-readable.
        "unescape": unescape, "max_tiles": max_tiles,
        "model_dir": str(model_dir) if model_dir else None,
        "enable_thinking": enable_thinking,
        # None for a full run; distinguishes a calibration partial by contents.
        "limit": limit,
        "answer_format": dict(prompts.ANSWER_FORMAT),
        "complete": complete, "n_done": len(records), "n_rows": n_rows,
        "elapsed_s": round(elapsed, 1),
        "summary": scoring.aggregate(records), "records": records,
    }


def _atomic_write(path: Path, payload: dict) -> None:
    """Temp + rename, so a crash mid-write cannot corrupt the checkpoint."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False),
                   encoding="utf-8")
    os.replace(tmp, path)


def _load_checkpoint(path: Path, model_name, seed, match_mode,
                     max_new_tokens, n_rows, dataset_digest,
                     max_tiles=None, model_dir=None,
                     enable_thinking=None) -> Dict[int, dict]:
    """Reusable per-row records from a prior run at IDENTICAL settings.
    docs/code-notes.md#eval-resume"""
    if not path.exists():
        return {}
    try:
        prev = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}
    same = (prev.get("model") == model_name and prev.get("seed") == seed
            and prev.get("match_mode") == match_mode
            and prev.get("max_new_tokens") == max_new_tokens
            and prev.get("n_rows") == n_rows
            and prev.get("dataset_digest") == dataset_digest
            and prev.get("max_tiles") == max_tiles
            and prev.get("model_dir") == (str(model_dir) if model_dir else None)
            and prev.get("enable_thinking") == enable_thinking)
    if not same:
        if prev.get("dataset_digest") not in (None, dataset_digest):
            print(f"  checkpoint ignored: it was produced from different "
                  f"prompts (dataset_digest {prev['dataset_digest'][:12]} != "
                  f"{dataset_digest[:12]})")
        elif prev.get("dataset_digest") is None and prev.get("records"):
            print("  checkpoint ignored: written before prompts were digested, "
                  "so it cannot be shown to match the current dataset")
        else:
            print("  checkpoint ignored: settings differ "
                  "(max_tiles/model_dir/enable_thinking/seed/match_mode/n_rows)")
        return {}
    return {r["index"]: r for r in prev.get("records", [])
            if not str(r.get("response", "")).startswith("<ERROR")}


def run(model_name: str, device: str = "cuda", limit: Optional[int] = None,
        match_mode: str = "paper", output_dir: Path = Path("results"),
        max_new_tokens: int = MAX_NEW_TOKENS,
        task_ids: Optional[List[str]] = None, seed: int = 42,
        resume: bool = True, unescape: bool = True,
        max_tiles: Optional[int] = None,
        enable_thinking: Optional[bool] = None,
        model_dir: Optional[Path] = None) -> dict:
    # Decoding is greedy; seeding pins the remaining kernel-level tie-breaks.
    from transformers import set_seed
    set_seed(seed)

    rows = data.load_techmb(unescape=unescape)
    if task_ids:
        rows = [r for r in rows if r.task_id in set(task_ids)]
    if limit and limit < len(rows):
        # Strided, not the first N: rows are grouped by task_id.
        stride = max(len(rows) // limit, 1)
        rows = rows[::stride][:limit]

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    slug = model_name.replace("/", "-").replace(".", "_")
    if model_dir is not None:
        # Carry a "-mst<N>" variant suffix so it cannot overwrite the default.
        m = re.search(r"-mst(\d+)$", Path(model_dir).name)
        if m:
            slug += f"-mst{m.group(1)}"
    if limit:
        # docs/code-notes.md#eval-limit-filename
        slug += f"-limit{limit}"
    path = out_dir / f"{slug}.json"

    # After subsetting: a subset is a different question set.
    digest = data.prompt_digest(rows, unescape=unescape)

    _, _, kind, _ = MODELS[model_name]
    effective_max_tiles = (max_tiles if max_tiles is not None
                           else (12 if kind == "internvl" else None))

    done = _load_checkpoint(path, model_name, seed, match_mode,
                            max_new_tokens, len(rows), digest,
                            max_tiles=effective_max_tiles, model_dir=model_dir,
                            enable_thinking=enable_thinking) if resume else {}
    pending = sum(1 for r in rows if r.index not in done)
    print(f"=== {model_name} | {len(rows)} rows | zero-shot ===")
    if done:
        print(f"resuming: {len(done)} rows from checkpoint, {pending} to run")

    # Load weights only if there is something left to generate.
    vlm = None
    if pending:
        vlm = build_model(model_name, device=device,
                          gen=GenConfig(max_new_tokens=max_new_tokens),
                          max_tiles=effective_max_tiles,
                          enable_thinking=enable_thinking, model_dir=model_dir)
        print(f"loaded {vlm}")

    records, started, n_new = [], time.time(), 0
    for i, row in enumerate(rows, 1):
        if row.index in done:
            records.append(done[row.index])
        else:
            prompt = prompts.build_prompt(row.question, row.eval_type)
            try:
                response = vlm.generate(row.image(), prompt)
            except Exception as exc:                   # noqa: BLE001
                # One bad row must not lose the others; retried on resume.
                response = f"<ERROR: {type(exc).__name__}: {exc}>"
            verdict = scoring.score_row(response, row.eval_type, row.answer,
                                        match_mode=match_mode)
            records.append({
                "index": row.index, "task_id": row.task_id,
                "task_type": row.task_type, "eval_type": row.eval_type,
                "drw_id": row.drw_id, "drw_complexity": row.drw_complexity,
                "label_confidence": row.label_confidence,
                "gold": row.answer, "response": response,
                "parsed": verdict.parsed, "correct": verdict.correct,
                "unsure": verdict.unsure,
            })
            n_new += 1
            # Bounds loss on a crash to <25 rows.
            if n_new % 25 == 0:
                _atomic_write(path, _payload(
                    model_name, seed, match_mode, max_new_tokens, len(rows),
                    time.time() - started, records, complete=False,
                    dataset_digest=digest, unescape=unescape,
                    max_tiles=effective_max_tiles, model_dir=model_dir,
                    enable_thinking=enable_thinking, limit=limit))

        if i % 25 == 0 or i == len(rows):
            acc = 100.0 * sum(r["correct"] for r in records) / len(records)
            rate = n_new / (time.time() - started) if n_new else 0.0
            print(f"  {i}/{len(rows)}  acc {acc:5.2f}%  {rate:.2f} rows/s")

    payload = _payload(model_name, seed, match_mode, max_new_tokens,
                       len(rows), time.time() - started, records,
                       complete=True, dataset_digest=digest,
                       unescape=unescape, max_tiles=effective_max_tiles,
                       model_dir=model_dir, enable_thinking=enable_thinking,
                       limit=limit)
    _atomic_write(path, payload)

    summary = payload["summary"]
    print(f"\noverall {summary['overall']['acc']:.2f}%  "
          f"(unsure {summary['overall']['unsure']:.1f}%, "
          f"unparsed {summary['overall']['unparsed']:.1f}%)")
    for task, blk in summary["by_task"].items():
        base = data.random_baseline(task)
        tail = f"  random {base:.1f}%" if base else ""
        print(f"  {task} [{data.TASK_TYPE[task]}] {blk['acc']:6.2f}%  "
              f"n={blk['n']:3d}{tail}")
    print(f"wrote {path}")
    return payload


def main() -> int:
    """Kept for `python -m techmb.evaluate`; evaluate.py at the repo root is the
    documented entry point and drives all three backends."""
    ap = argparse.ArgumentParser(description="Evaluate a VLM on TechMB")
    ap.add_argument("--model", required=True, choices=sorted(MODELS))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=None,
                    help="strided subset, for a pipeline check")
    ap.add_argument("--task-id", dest="task_ids", action="append", default=None)
    ap.add_argument("--match-mode", default="paper",
                    choices=["lenient", "strict", "paper"],
                    help="how 'matching' answers are compared (protocol gap 3)")
    ap.add_argument("--max-new-tokens", type=int, default=MAX_NEW_TOKENS,
                    help="safety stop bound, not a decoding parameter")
    ap.add_argument("--output-dir", type=Path, default=Path("results"))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-resume", action="store_true",
                    help="ignore any checkpoint and re-run every row")
    ap.add_argument("--escaped", action="store_true",
                    help="load question/answer as released, escapes left in")
    ap.add_argument("--max-tiles", type=int, default=None,
                    help="InternVL dynamic-tiling cap; internvl models only")
    ap.add_argument("--no-think", action="store_true",
                    help="force thinking off (Qwen3.5/3.6 chat template)")
    ap.add_argument("--model-dir", type=Path, default=None,
                    help="weights directory to load instead of the default")
    args = ap.parse_args()

    run(args.model, device=args.device, limit=args.limit,
        match_mode=args.match_mode, output_dir=args.output_dir,
        max_new_tokens=args.max_new_tokens, task_ids=args.task_ids,
        seed=args.seed, resume=not args.no_resume,
        unescape=not args.escaped, max_tiles=args.max_tiles,
        enable_thinking=(False if args.no_think else None),
        model_dir=args.model_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

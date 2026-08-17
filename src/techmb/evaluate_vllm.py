"""vLLM-backed TechMB evaluation -- the fast engine.

MUST run under the RL venv (torch 2.11), never the eval venv. Same weights as
the HF path; vLLM adds continuous batching and paged attention. Same result
schema, with `engine` recorded as "vllm".

Needs a CUDA >= 13.0 driver (or a cu128-built vLLM) and volume headroom --
docs/code-notes.md#vllm-environment for why it did not run on the original pod.
"""
import argparse
import os
import time
from pathlib import Path
from typing import List, Optional

# vLLM's EngineCore spawns a worker; if CUDA is already initialised in the parent
# a fork fails with "Cannot re-initialize CUDA in forked subprocess". Force spawn
# before vLLM is imported anywhere.
os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")

from . import data, prompts, scoring
from .evaluate import _atomic_write, _payload
from .models import MODELS, weights_path


def run(model_name: str, no_think: bool = False, chunk: int = 128,
        match_mode: str = "paper", output_dir: Path = Path("results"),
        max_new_tokens: int = 128, max_model_len: int = 16384,
        gpu_mem: float = 0.90, limit: Optional[int] = None,
        task_ids: Optional[List[str]] = None, seed: int = 42) -> dict:
    from vllm import LLM, SamplingParams

    rows = data.load_techmb()
    if task_ids:
        rows = [r for r in rows if r.task_id in set(task_ids)]
    if limit and limit < len(rows):
        stride = max(len(rows) // limit, 1)
        rows = rows[::stride][:limit]

    src = str(weights_path(model_name))
    print(f"=== {model_name} | {len(rows)} rows | vLLM | chunk={chunk} | "
          f"{'no-think' if no_think else 'default-think'} ===")
    llm = LLM(model=src, trust_remote_code=True, dtype="bfloat16",
              max_model_len=max_model_len, gpu_memory_utilization=gpu_mem,
              limit_mm_per_prompt={"image": 1}, seed=seed)
    # temperature=0 -> greedy, matching the HF path.
    sampling = SamplingParams(temperature=0.0, max_tokens=max_new_tokens, seed=seed)
    tmpl_kwargs = {"enable_thinking": False} if no_think else {}

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    slug = model_name.replace("/", "-").replace(".", "_")
    if limit:
        # See evaluate.py's run(): without this a --limit calibration run
        # overwrites the full run's result file, under a name that still reads
        # as the complete 947-row run.
        slug += f"-limit{limit}"
    path = out_dir / f"{slug}.json"

    records, started = [], time.time()
    for start in range(0, len(rows), chunk):
        block = rows[start:start + chunk]
        convs = [[{"role": "user", "content": [
            {"type": "image_pil", "image_pil": r.image()},
            {"type": "text", "text": prompts.build_prompt(r.question, r.eval_type)},
        ]}] for r in block]
        outs = llm.chat(convs, sampling, chat_template_kwargs=tmpl_kwargs,
                        use_tqdm=False)
        for r, o in zip(block, outs):
            resp = o.outputs[0].text.strip()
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
                                     complete=False, limit=limit))

    payload = _payload(model_name, seed, match_mode, max_new_tokens, len(rows),
                       time.time() - started, records, complete=True, limit=limit)
    payload["engine"] = "vllm"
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
    ap = argparse.ArgumentParser(description="vLLM TechMB evaluation (fast)")
    ap.add_argument("--model", required=True, choices=sorted(MODELS))
    ap.add_argument("--no-think", action="store_true")
    ap.add_argument("--chunk", type=int, default=128,
                    help="rows handed to vLLM per llm.chat call (memory vs batching)")
    ap.add_argument("--match-mode", default="paper",
                    choices=["lenient", "strict"])
    ap.add_argument("--max-new-tokens", type=int, default=128)
    ap.add_argument("--max-model-len", type=int, default=16384)
    ap.add_argument("--gpu-mem", type=float, default=0.90)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--task-id", dest="task_ids", action="append", default=None)
    ap.add_argument("--output-dir", type=Path, default=Path("results"))
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    run(args.model, no_think=args.no_think, chunk=args.chunk,
        match_mode=args.match_mode, output_dir=args.output_dir,
        max_new_tokens=args.max_new_tokens, max_model_len=args.max_model_len,
        gpu_mem=args.gpu_mem, limit=args.limit, task_ids=args.task_ids,
        seed=args.seed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

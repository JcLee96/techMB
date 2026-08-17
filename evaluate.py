#!/usr/bin/env python
"""Zero-shot evaluation of one VLM on TechMB. Table 1.

    python evaluate.py --model Qwen3.5-4B
    python evaluate.py --model Gemma-4-E2B --limit 20
    python evaluate.py --model Qwen3.5-4B --backend vllm

Backends write the same result schema, so report.py reads any of them:
perrow (batch=1, resumable), batched (fast HF), vllm (fastest, RL venv only).
"""
import argparse
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent / "src"))

from techmb import config                                        # noqa: E402
from techmb.models import MAX_NEW_TOKENS, MODELS                  # noqa: E402

BACKENDS = ("perrow", "batched", "vllm")

# Flags only one backend can act on. Silently ignoring one would file a run as
# an arm it never was.
BACKEND_ONLY = {
    "batch_size": ("batched",),
    "chunk": ("vllm",),
    "max_model_len": ("vllm",),
    "gpu_mem": ("vllm",),
    "model_dir": ("perrow",),
    "no_resume": ("perrow",),
    "escaped": ("perrow", "batched"),
    "max_tiles": ("perrow", "batched"),
}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="config/evaluate.yaml")
    ap.add_argument("--model", choices=sorted(MODELS))
    ap.add_argument("--backend", choices=BACKENDS)
    ap.add_argument("--device")
    ap.add_argument("--match-mode", choices=["paper", "lenient", "strict"])
    ap.add_argument("--max-new-tokens", type=int)
    ap.add_argument("--limit", type=int, help="strided subset, for a pipeline check")
    ap.add_argument("--task-id", dest="task_ids", action="append", default=None)
    ap.add_argument("--output-dir")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--batch-size", type=int)
    ap.add_argument("--chunk", type=int)
    ap.add_argument("--max-model-len", type=int)
    ap.add_argument("--gpu-mem", type=float)
    ap.add_argument("--max-tiles", type=int, help="InternVL dynamic-tiling cap")
    ap.add_argument("--model-dir", help="weights directory to load instead of the default")
    # Tri-state: store_true would default to False and overwrite the YAML.
    ap.add_argument("--no-think", action="store_const", const=True)
    ap.add_argument("--think", dest="no_think", action="store_const", const=False)
    ap.add_argument("--escaped", action="store_const", const=True)
    ap.add_argument("--no-resume", action="store_const", const=True)
    args = ap.parse_args()

    cfg = config.apply_overrides(config.load(args.config), args, [
        "model", "backend", "device", "match_mode", "max_new_tokens", "limit",
        "output_dir", "seed", "batch_size", "chunk", "max_model_len", "gpu_mem",
        "max_tiles", "model_dir", "no_think", "escaped", "no_resume",
    ])

    model = config.require(cfg, "model", "evaluate.py")
    backend = cfg.get("backend", "batched")
    if backend not in BACKENDS:
        raise SystemExit(f"--backend must be one of {', '.join(BACKENDS)}, got '{backend}'")

    # Only flags given on the command line: the shipped configs carry every
    # backend's keys so one file can drive all three.
    for key, allowed in BACKEND_ONLY.items():
        if getattr(args, key, None) is not None and backend not in allowed:
            raise SystemExit(f"--{key.replace('_', '-')} has no effect with "
                             f"--backend {backend} (only: {', '.join(allowed)})")

    out_dir = pathlib.Path(cfg.get("output_dir", "results"))
    common = dict(match_mode=cfg.get("match_mode", "paper"), output_dir=out_dir,
                  limit=cfg.get("limit"), task_ids=args.task_ids,
                  seed=cfg.get("seed", 42))
    no_think = bool(cfg.get("no_think", False))

    if backend == "perrow":
        from techmb import evaluate as backend_mod
        backend_mod.run(
            model, device=cfg.get("device", "cuda"),
            max_new_tokens=cfg.get("max_new_tokens", MAX_NEW_TOKENS),
            resume=not cfg.get("no_resume", False),
            unescape=not cfg.get("escaped", False),
            max_tiles=cfg.get("max_tiles"),
            enable_thinking=(False if no_think else None),
            model_dir=pathlib.Path(cfg["model_dir"]) if cfg.get("model_dir") else None,
            **common)
    elif backend == "batched":
        from techmb import evaluate_batched as backend_mod
        backend_mod.run(
            model, batch_size=cfg.get("batch_size", 16), no_think=no_think,
            device=cfg.get("device", "cuda"),
            max_new_tokens=cfg.get("max_new_tokens", 128),
            unescape=not cfg.get("escaped", False),
            max_tiles=cfg.get("max_tiles"), **common)
    else:
        from techmb import evaluate_vllm as backend_mod
        backend_mod.run(
            model, no_think=no_think, chunk=cfg.get("chunk", 128),
            max_new_tokens=cfg.get("max_new_tokens", 128),
            max_model_len=cfg.get("max_model_len", 16384),
            gpu_mem=cfg.get("gpu_mem", 0.90), **common)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

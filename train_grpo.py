#!/usr/bin/env python
"""GRPO + LoRA on MechVQA, then evaluate the adapter on TechMB. Table 3.

    python train_grpo.py --arm A2 --model Qwen3.5-4B --smoke   # 100 steps
    python train_grpo.py --arm A2 --model Qwen3.5-4B           # full run
    python train_grpo.py --eval-only --adapter <path>

RUN THIS IN THE RL ENVIRONMENT (torch 2.11), never the evaluation one. vLLM pins
"""
import argparse
import os
import pathlib
import runpy
import sys

REPO = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO))

from techmb import config                                        # noqa: E402

# rl/env.sh exports RL_RUNS; honour it rather than hard-coding the pod's path,
# so a clone on another machine puts its runs where that machine wants them.
RL_RUNS = config.rl_runs()

# arm -> (reward function, training split directory, run-name suffix)
ARMS = {
    "A1": ("mechvqa", RL_RUNS / "data", "v2"),
    "A2": ("tb", RL_RUNS / "data-tb", "tb"),
}


def _run(script: str, argv: list) -> int:
    sys.argv = [str(REPO / script), *argv]
    try:
        runpy.run_path(str(REPO / script), run_name="__main__")
    except SystemExit as exc:
        return exc.code or 0
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="config/train.yaml")
    ap.add_argument("--arm", choices=sorted(ARMS))
    ap.add_argument("--model")
    ap.add_argument("--lora-r", type=int)
    ap.add_argument("--lora-alpha", type=int)
    ap.add_argument("--lr", type=float)
    ap.add_argument("--epochs", type=float)
    ap.add_argument("--image-cache")
    ap.add_argument("--run-name")
    ap.add_argument("--smoke", action="store_const", const=True,
                    help="100 steps on a tiny split -- proves the loop runs, measures nothing")
    ap.add_argument("--resume", action="store_const", const=True)
    ap.add_argument("--eval-only", action="store_true",
                    help="skip training and evaluate --adapter on TechMB")
    ap.add_argument("--adapter", help="adapter to evaluate (default: this run's own)")
    args = ap.parse_args()

    cfg = config.apply_overrides(config.load(args.config), args, [
        "arm", "model", "lora_r", "lora_alpha", "lr", "epochs", "image_cache",
        "run_name", "smoke", "resume",
    ])
    arm = cfg.get("arm", "A2")
    if arm not in ARMS:
        raise SystemExit(f"--arm must be one of {', '.join(sorted(ARMS))}, got '{arm}'")
    reward, data_dir, tag = ARMS[arm]
    model = config.require(cfg, "model", "train_grpo.py")

    slug = model.replace(".", "_")
    run_name = cfg.get("run_name") or f"{slug}-{tag}-grpo-r{cfg.get('lora_r', 64)}"
    adapter = args.adapter or str(RL_RUNS / "train" / run_name / "adapter")

    if not args.eval_only:
        argv = [
            "--model", model, "--run-name", run_name,
            "--data-dir", str(data_dir), "--reward", reward,
            "--lora-r", str(cfg.get("lora_r", 64)),
            "--lora-alpha", str(cfg.get("lora_alpha", 256)),
            "--lora-dropout", str(cfg.get("lora_dropout", 0.05)),
            "--lr", str(cfg.get("lr", 1e-5)),
            "--beta", str(cfg.get("beta", 0.02)),
            "--epochs", str(cfg.get("epochs", 0.6)),
            "--warmup-steps", str(cfg.get("warmup_steps", 10)),
            "--num-generations", str(cfg.get("num_generations", 8)),
            "--batch-size", str(cfg.get("batch_size", 2)),
            "--grad-accum", str(cfg.get("grad_accum", 4)),
            "--max-completion-length", str(cfg.get("max_completion_length", 768)),
            "--temperature", str(cfg.get("temperature", 1.0)),
            "--top-p", str(cfg.get("top_p", 1.0)),
            "--eval-steps", str(cfg.get("eval_steps", 104)),
            "--save-steps", str(cfg.get("save_steps", 104)),
            "--seed", str(cfg.get("seed", 42)),
        ]
        # --freeze-vision is the default in rl/train_grpo.py; --train-vision is
        # the ablation the A1-v2 and A2 runs both used.
        argv.append("--train-vision" if cfg.get("train_vision", True) else "--freeze-vision")
        if cfg.get("image_cache"):
            argv += ["--image-cache", str(cfg["image_cache"])]
        if cfg.get("smoke"):
            argv.append("--smoke")
        if cfg.get("resume"):
            argv.append("--resume")

        print(f"=== train {arm} | {model} | reward={reward} | {run_name} ===")
        rc = _run("rl/train_grpo.py", argv)
        if rc != 0:
            return rc
        if cfg.get("smoke"):
            print("\nsmoke run only -- skipping evaluation")
            return 0

    print(f"\n=== evaluate adapter on TechMB | {adapter} ===")
    return _run("rl/eval_adapter.py", [
        "--model", model, "--adapter", adapter, "--arm", arm,
        "--match-mode", str(cfg.get("eval_match_mode", "paper")),
        "--max-new-tokens", str(cfg.get("eval_max_new_tokens", 2048)),
        "--batch-size", str(cfg.get("eval_batch_size", 16)),
        "--no-think", "--seed", str(cfg.get("seed", 42)),
    ])


if __name__ == "__main__":
    raise SystemExit(main())

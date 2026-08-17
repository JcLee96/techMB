#!/usr/bin/env python
"""Arm A1 -- evaluate the RL-trained adapter on TechMB, under A0's exact conditions.

    python rl/eval_adapter.py --model Gemma-4-E2B         --adapter $RL_RUNS/train/<run>/adapter

THE ONE RULE THIS FILE EXISTS TO ENFORCE
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO))

import torch  # noqa: E402
from PIL import Image  # noqa: E402

from techmb import data, prompts, scoring  # noqa: E402
from techmb.evaluate import _atomic_write  # noqa: E402
from techmb.models import MODELS, weights_path  # noqa: E402

Image.MAX_IMAGE_PIXELS = None


class AdapterVLM:
    """Base weights + a PEFT LoRA adapter, generating exactly as A0 did."""

    def __init__(self, model_name: str, adapter: Path = None,
                 device: str = "cuda", max_new_tokens: int = 128,
                 enable_thinking=None, merge: bool = False,
                 weights_dir: Path = None):
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.name = model_name
        self.hf_id = MODELS[model_name][0]
        self.max_new_tokens = max_new_tokens
        self.enable_thinking = enable_thinking
        self._device = device

        src = str(weights_dir) if weights_dir else str(weights_path(model_name))
        self._processor = AutoProcessor.from_pretrained(src)
        if getattr(self._processor, "tokenizer", None) is not None:
            self._processor.tokenizer.padding_side = "left"
        model = AutoModelForImageTextToText.from_pretrained(
            src, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True)

        self.adapter_path = str(adapter) if adapter else None
        if adapter:
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, str(adapter),
                                              torch_dtype=torch.bfloat16)
            if merge:
                # Merging folds the adapter into the base weights: marginally
                # faster, but it destroys the ability to swap adapters, which
                # the serving design depends on (serving doc section 7).  Off by
                # default; the speed difference is ~1.6% of the GEMM cost.
                model = model.merge_and_unload()
            print(f"[adapter] {adapter}  merged={merge}")
        self._model = model.to(device).eval()

    @torch.no_grad()
    def generate_batch(self, images, texts):
        conversations = [[{"role": "user", "content": [
            {"type": "image", "image": im},
            {"type": "text", "text": t},
        ]}] for im, t in zip(images, texts)]
        kw = {} if self.enable_thinking is None else {
            "enable_thinking": self.enable_thinking}
        inputs = self._processor.apply_chat_template(
            conversations, add_generation_prompt=True, tokenize=True,
            return_dict=True, return_tensors="pt", padding=True,
            **kw).to(self._device)
        out = self._model.generate(**inputs, max_new_tokens=self.max_new_tokens,
                                   do_sample=False)
        new = out[:, inputs["input_ids"].shape[1]:]
        return [self._processor.decode(r, skip_special_tokens=True).strip()
                for r in new]


def _provenance(adapter: Path) -> dict:
    """Everything needed to tie this evaluation back to the run that trained it."""
    prov = {"adapter_path": str(adapter) if adapter else None}
    if not adapter:
        return prov
    adapter = Path(adapter)
    safet = adapter / "adapter_model.safetensors"
    if safet.exists():
        prov["adapter_sha256"] = hashlib.sha256(safet.read_bytes()).hexdigest()
        prov["adapter_bytes"] = safet.stat().st_size
    cfg = adapter / "adapter_config.json"
    if cfg.exists():
        c = json.loads(cfg.read_text())
        prov["lora"] = {k: c.get(k) for k in
                        ("r", "lora_alpha", "lora_dropout", "target_modules",
                         "exclude_modules", "task_type")}
    run_cfg = adapter.parent / "run_config.json"
    if run_cfg.exists():
        rc = json.loads(run_cfg.read_text())
        prov["train_config_hash"] = rc.get("train_config_hash")
        prov["max_pixels_train"] = rc.get("max_pixels_train")
        prov["reward"] = rc.get("reward")
        prov["reward_weights"] = rc.get("reward_weights")
        prov["train_versions"] = rc.get("versions")
        prov["grpo"] = rc.get("grpo")
        ds = rc.get("dataset") or {}
        prov["dataset_sha"] = ds.get("dataset_sha256")
        prov["n_train"] = ds.get("n_train")
    # No judge in this experiment -- recorded explicitly rather than omitted, so
    # the field's absence is a statement rather than an oversight.
    prov["judge_model"] = None
    prov["judge_version"] = None
    return prov


def run(model_name: str, adapter: Path = None, batch_size: int = 16,
        no_think: bool = False, match_mode: str = "paper",
        max_new_tokens: int = 128, seed: int = 42, limit: int = None,
        merge: bool = False, arm: str = "A1", model_dir: Path = None,
        out_dir: Path = REPO / "results" / "arms",
        unescape: bool = True) -> dict:
    from transformers import set_seed
    set_seed(seed)

    rows = data.load_techmb(unescape=unescape)
    if limit and limit < len(rows):
        stride = max(len(rows) // limit, 1)
        rows = rows[::stride][:limit]

    print(f"=== {arm} | {model_name} | {len(rows)} rows | batch={batch_size} | "
          f"{'no-think' if no_think else 'default-think'} ===")
    vlm = AdapterVLM(model_name, adapter=adapter, max_new_tokens=max_new_tokens,
                     enable_thinking=False if no_think else None, merge=merge,
                     weights_dir=model_dir)
    max_soft_tokens = getattr(vlm._processor.image_processor,
                              "max_soft_tokens", None)

    out_dir.mkdir(parents=True, exist_ok=True)
    slug = model_name.replace("/", "-").replace(".", "_")
    path = out_dir / f"{arm}_{slug}.json"

    records, started = [], time.time()
    for start in range(0, len(rows), batch_size):
        batch = rows[start:start + batch_size]
        images = [r.image() for r in batch]
        texts = [prompts.build_prompt(r.question, r.eval_type) for r in batch]
        try:
            responses = vlm.generate_batch(images, texts)
        except Exception as exc:                        # noqa: BLE001
            responses = [f"<ERROR: {type(exc).__name__}: {exc}>"] * len(batch)
        for r, resp in zip(batch, responses):
            v = scoring.score_row(resp, r.eval_type, r.answer, match_mode=match_mode)
            records.append({
                "index": r.index, "task_id": r.task_id, "task_type": r.task_type,
                "eval_type": r.eval_type, "drw_id": r.drw_id,
                "drw_complexity": r.drw_complexity,
                "label_confidence": r.label_confidence,
                "gold": r.answer, "response": resp, "parsed": v.parsed,
                "correct": v.correct, "unsure": v.unsure,
            })
        done = len(records)
        acc = 100.0 * sum(x["correct"] for x in records) / done
        el = time.time() - started
        print(f"  {done}/{len(rows)}  acc {acc:5.2f}%  {done/el:.2f} rows/s")
        _atomic_write(path, _payload(model_name, arm, adapter, seed, match_mode,
                                     max_new_tokens, len(rows), el, records,
                                     batch_size, no_think, merge, complete=False,
                                     model_dir=model_dir, max_soft_tokens=max_soft_tokens,
                                     unescape=unescape))

    payload = _payload(model_name, arm, adapter, seed, match_mode, max_new_tokens,
                       len(rows), time.time() - started, records, batch_size,
                       no_think, merge, complete=True,
                       model_dir=model_dir, max_soft_tokens=max_soft_tokens,
                       unescape=unescape)
    _atomic_write(path, payload)

    s = payload["summary"]
    print(f"\noverall {s['overall']['acc']:.2f}%   unsure {s['overall']['unsure']:.1f}%  "
          f"unparsed {s['overall']['unparsed']:.1f}%")
    for task, blk in s["by_task"].items():
        print(f"  {task} {blk['acc']:6.2f}%  n={blk['n']:3d}")
    print(f"wrote {path}")
    return payload


def _payload(model_name, arm, adapter, seed, match_mode, max_new_tokens, n_rows,
             elapsed, records, batch_size, no_think, merge, complete,
             model_dir=None, max_soft_tokens=None, unescape=None):
    import transformers
    payload = {
        "model": model_name, "hf_id": MODELS[model_name][0],
        "arm": arm, "setting": "rl-adapter" if adapter else "zero-shot",
        "seed": seed, "match_mode": match_mode,
        # Which benchmark definition produced these numbers. A result file that
        # cannot answer that cannot be compared to another one.
        "unescape": unescape,
        "max_new_tokens": max_new_tokens, "engine": "hf-batched",
        "batch_size": batch_size, "think": not no_think, "merged": merge,
        "complete": complete, "n_done": len(records), "n_rows": n_rows,
        "elapsed_s": round(elapsed, 1),
        # Byte-identical to A0 without --model-dir, so a diff against A0's result
        # files shows nothing here.
        "max_pixels_eval": ("processor default (unchanged from A0)"
                            if model_dir is None
                            else f"max_soft_tokens={max_soft_tokens} via {model_dir}"),
        "model_dir": str(model_dir) if model_dir else None,
        "eval_versions": {"torch": torch.__version__,
                          "transformers": transformers.__version__},
        "summary": scoring.aggregate(records), "records": records,
    }
    payload.update(_provenance(adapter) if adapter else {})
    return payload


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Arm A1: TechMB evaluation with an RL LoRA adapter")
    ap.add_argument("--model", required=True, choices=["Gemma-4-E2B", "Qwen3.5-4B"])
    ap.add_argument("--model-dir", type=Path, default=None,
                    help="override MODEL_PATHS[model] with an explicit "
                         "directory. vLLM colocate reads its own multimodal "
                         "config from whatever directory this process loads "
                         "the model/processor from, so this value must be "
                         "the same directory the rollout engine sees -- it "
                         "is used for BOTH the processor load and "
                         "GRPOTrainer(model=...).")
    ap.add_argument("--adapter", type=Path, default=None,
                    help="omit to re-run the base model through this harness "
                         "(a control that should reproduce A0)")
    ap.add_argument("--arm", default="A1")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--no-think", action="store_true")
    # `paper` is the mode docs/protocol.md §6 fixed as the reproduction
    # baseline (literal ==). Without it here, a post-training evaluation is
    # scored on a different benchmark definition than the zero-shot number it
    # is being compared against, and the delta means nothing.
    ap.add_argument("--match-mode", default="paper",
                    choices=["lenient", "strict", "paper"])
    # Same reason. protocol.md §6 runs TechMB with the released question
    # strings; --escaped selects that, and it also governs the 30 t033 gold
    # rows that carry a literal newline (data.load_techmb).
    ap.add_argument("--escaped", action="store_true",
                    help="load question/answer as released (protocol.md §6). "
                         "Must match the zero-shot run being compared to.")
    ap.add_argument("--max-new-tokens", type=int, default=128)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--merge", action="store_true",
                    help="merge the adapter into the base weights (loses hot-swap)")
    ap.add_argument("--out-dir", type=Path, default=REPO / "results" / "arms")
    args = ap.parse_args()

    run(args.model, adapter=args.adapter, batch_size=args.batch_size,
        no_think=args.no_think, match_mode=args.match_mode,
        max_new_tokens=args.max_new_tokens, seed=args.seed, limit=args.limit,
        merge=args.merge, arm=args.arm, model_dir=args.model_dir,
        out_dir=args.out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

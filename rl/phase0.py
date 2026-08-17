#!/usr/bin/env python
"""Phase 0: measure what each processor actually does with a drawing.

    python rl/phase0.py --model Qwen3.5-4B

Everything downstream -- image cache resolution, pixel caps, the serving budget
-- is derived from these counts rather than guessed.
docs/code-notes.md#phase0
"""
import argparse
import collections
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
_WS = Path(os.environ.get("TECHMB_WORKSPACE", REPO.parent))
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO))

OUT_DIR = Path(os.environ.get("RL_RUNS", str(_WS / "rl-runs"))) / "phase0"

MODEL_PATHS = {
    "Gemma-4-E2B": REPO / "weights" / "gemma-4-E2B-it",
    "Qwen3.5-4B": REPO / "weights" / "Qwen3.5-4B",
}

# Sizes that matter, in (width, height).  The TechMB entry is the actual
# evaluation drawing size; the MechVQA entries are its p10 / median / p90 /max.
PROBE_SIZES = {
    "techmb_4678x3308_15.5MP": (4678, 3308),
    "mechvqa_p10_780x630_0.5MP": (780, 630),
    "mechvqa_median_2882x2032_5.9MP": (2882, 2032),
    "mechvqa_p90_3854x5875_22.6MP": (3854, 5875),
    "mechvqa_max_6623x4678_31.0MP": (6623, 4678),
}


# ------------------------------------------------------------------ stack

def probe_stack() -> dict:
    """Does this venv actually support VLM + PEFT LoRA + vLLM colocate in TRL?"""
    import inspect
    report = {}

    def ver(mod):
        try:
            m = __import__(mod)
            return getattr(m, "__version__", "?")
        except Exception as exc:                        # noqa: BLE001
            return f"MISSING ({type(exc).__name__})"

    report["versions"] = {m: ver(m) for m in
                          ("torch", "transformers", "trl", "peft", "vllm",
                           "accelerate", "datasets")}

    try:
        from trl import GRPOConfig, GRPOTrainer
        sig = inspect.signature(GRPOConfig.__init__)
        params = set(sig.parameters)
        src = inspect.getsource(GRPOTrainer)

        report["trl"] = {
            # PEFT: GRPOTrainer takes a peft_config and wraps the model itself.
            "peft_config_arg": "peft_config" in inspect.signature(
                GRPOTrainer.__init__).parameters,
            # vLLM rollouts, and specifically the colocate mode that shares one
            # GPU with the trainer rather than requiring a second server.
            "use_vllm": "use_vllm" in params,
            "vllm_mode": "vllm_mode" in params,
            "vllm_gpu_memory_utilization": "vllm_gpu_memory_utilization" in params,
            # VLM support: the trainer has to feed images through the processor.
            "handles_images": any(k in src for k in
                                  ("image_column", '"images"', "'images'",
                                   "image_grid_thw", "pixel_values")),
            "max_completion_length": "max_completion_length" in params,
            "num_generations": "num_generations" in params,
            "beta_kl": "beta" in params,
        }
        report["trl"]["grpo_config_params"] = sorted(params)
    except Exception as exc:                            # noqa: BLE001
        report["trl"] = {"IMPORT FAILED": f"{type(exc).__name__}: {exc}"}

    tr = report.get("trl", {})
    blockers = [k for k in ("peft_config_arg", "handles_images") if not tr.get(k)]
    report["verdict"] = (
        "OK" if not blockers else
        f"BLOCKED on {blockers} -- section 3.3 fallback: upstream verl, or a "
        f"minimal GRPO loop")
    # vLLM is a speed decision, not a correctness one: HF generation works, it
    # is just slower, so its absence downgrades rather than blocks.
    if not tr.get("vllm_mode"):
        report["verdict"] += " | no vllm colocate -> rollouts via HF generate (slower)"
    return report


# ----------------------------------------------------------------- config

def probe_config(model: str) -> dict:
    """Architecture numbers.  Section 3.2's LoRA size and the serving doc's KV
    cache arithmetic are both written against ASSUMED values (hidden 2560,
    L=36, KV heads 8, d_head 128); this replaces them with measured ones."""
    from transformers import AutoConfig
    src = str(MODEL_PATHS[model])
    cfg = AutoConfig.from_pretrained(src, trust_remote_code=True)
    text = getattr(cfg, "text_config", cfg)
    vision = getattr(cfg, "vision_config", None)

    def g(obj, *names):
        for n in names:
            if getattr(obj, n, None) is not None:
                return getattr(obj, n)
        return None

    hidden = g(text, "hidden_size")
    n_heads = g(text, "num_attention_heads")
    kv_heads = g(text, "num_key_value_heads") or n_heads
    layers = g(text, "num_hidden_layers")
    head_dim = g(text, "head_dim") or (hidden // n_heads if hidden and n_heads else None)
    inter = g(text, "intermediate_size")

    out = {
        "model": model, "model_type": getattr(cfg, "model_type", None),
        "hidden_size": hidden, "intermediate_size": inter,
        "num_hidden_layers": layers, "num_attention_heads": n_heads,
        "num_key_value_heads": kv_heads, "head_dim": head_dim,
        "vocab_size": g(text, "vocab_size"),
    }
    if vision is not None:
        out["vision"] = {
            "model_type": getattr(vision, "model_type", None),
            "image_size": g(vision, "image_size"),
            "patch_size": g(vision, "patch_size"),
            "hidden_size": g(vision, "hidden_size"),
            "num_hidden_layers": g(vision, "num_hidden_layers"),
        }

    # LoRA parameter count for r=32 on q,k,v,o,gate,up,down (section 3.2).
    if all(v for v in (hidden, inter, layers, kv_heads, head_dim, n_heads)):
        r = 32
        q_out, kv_out = n_heads * head_dim, kv_heads * head_dim
        per_layer = (r * (hidden + q_out)          # q
                     + r * (hidden + kv_out) * 2   # k, v
                     + r * (q_out + hidden)        # o
                     + r * (hidden + inter) * 2    # gate, up
                     + r * (inter + hidden))       # down
        out["lora_r32"] = {
            "params_per_layer": per_layer,
            "params_total": per_layer * layers,
            "bf16_mb": round(per_layer * layers * 2 / 1e6, 1),
        }

    # KV bytes per token. Not every block caches -- counting all of them
    # overstates Qwen by 4x. docs/code-notes.md#kv-cache-arithmetic
    types = list(g(text, "layer_types") or [])
    if not types and layers:
        types = ["full_attention"] * layers
    counts = collections.Counter(types)
    global_hd = g(text, "global_head_dim") or head_dim

    if kv_heads and head_dim and counts:
        # 2 = K and V.  One byte per element here; bf16 doubles it below.
        b = sum(2 * kv_heads * (global_hd if t == "full_attention" else head_dim) * n
                for t, n in counts.items() if t != "linear_attention")
        out["kv_bytes_per_token"] = {"bf16": b * 2, "fp8": b}
        out["kv_layer_types"] = dict(counts)
        out["kv_sliding_window"] = g(text, "sliding_window")

    # Constant per-SEQUENCE state for linear-attention blocks.  Independent of
    # sequence length, so a serving budget adds it once per concurrent request
    # rather than per token.  The depthwise conv state (kernel 4) is second
    # order (~3 MB total here) and is not counted.
    n_linear = counts.get("linear_attention", 0)
    v_heads = g(text, "linear_num_value_heads")
    k_dim = g(text, "linear_key_head_dim")
    v_dim = g(text, "linear_value_head_dim")
    if n_linear and all(v for v in (v_heads, k_dim, v_dim)):
        el = 4 if "32" in str(g(text, "mamba_ssm_dtype") or "float32") else 2
        out["recurrent_state_bytes_per_seq"] = v_heads * k_dim * v_dim * el * n_linear
        out["recurrent_layers"] = n_linear
    return out


# ----------------------------------------------------------------- tokens

def probe_tokens(model: str) -> dict:
    """Feed synthetic images of each probe size through the REAL processor and
    count the image tokens it produces."""
    import torch
    from PIL import Image
    from transformers import AutoProcessor

    src = str(MODEL_PATHS[model])
    proc = AutoProcessor.from_pretrained(src)
    tok = getattr(proc, "tokenizer", None)

    # The image placeholder id.  Different families spell it differently, so
    # probe rather than hardcode: an empty prompt with one image, then count
    # whichever id dominates the sequence.
    results = {"model": model, "processor": type(proc).__name__, "sizes": {}}

    # What the processor's own defaults are -- this is the number training must
    # match, because a train/eval preprocessing mismatch makes the delta
    # meaningless (section 3.5).
    ip = getattr(proc, "image_processor", None)
    if ip is not None:
        # transformers wraps some of these in SizeDict / BaseImageProcessor
        # types that json cannot encode; coerce to plain values.
        def plain(v):
            if isinstance(v, dict) or hasattr(v, "items"):
                return {k: plain(x) for k, x in dict(v).items()}
            return v if isinstance(v, (int, float, str, bool, type(None))) else str(v)

        results["image_processor"] = {
            k: plain(getattr(ip, k)) for k in
            ("size", "max_pixels", "min_pixels", "do_resize", "do_pan_and_scan",
             "pan_and_scan_max_num_crops", "pan_and_scan_min_crop_size",
             "image_seq_length", "max_soft_tokens", "pooling_kernel_size",
             "patch_size", "merge_size", "do_image_splitting")
            if getattr(ip, k, None) is not None
        }

    for label, (w, h) in PROBE_SIZES.items():
        img = Image.new("RGB", (w, h), color=(255, 255, 255))
        conv = [[{"role": "user", "content": [
            {"type": "image", "image": img},
            {"type": "text", "text": "x"},
        ]}]]
        try:
            enc = proc.apply_chat_template(
                conv, add_generation_prompt=True, tokenize=True,
                return_dict=True, return_tensors="pt")
        except Exception as exc:                        # noqa: BLE001
            results["sizes"][label] = {"ERROR": f"{type(exc).__name__}: {exc}"}
            continue

        ids = enc["input_ids"][0]
        total = int(ids.numel())
        # The image tokens are whichever id repeats en masse; a text prompt of
        # "x" contributes a handful of tokens at most.
        vals, counts = torch.unique(ids, return_counts=True)
        top_i = int(torch.argmax(counts))
        image_tokens = int(counts[top_i])
        image_token_id = int(vals[top_i])

        entry = {
            "px": w * h, "megapixels": round(w * h / 1e6, 2),
            "total_prompt_tokens": total,
            "image_tokens": image_tokens,
            "image_token_id": image_token_id,
            "image_token_str": tok.decode([image_token_id]) if tok else None,
            "px_per_token": round(w * h / max(1, image_tokens), 1),
        }
        if "pixel_values" in enc:
            entry["pixel_values_shape"] = list(enc["pixel_values"].shape)
        for k in ("image_grid_thw", "num_crops", "spatial_shapes"):
            if k in enc:
                entry[k] = enc[k].tolist()
        results["sizes"][label] = entry
        print(f"  {model:14s} {label:32s} {image_tokens:>7d} img tok "
              f"({entry['px_per_token']:>9.1f} px/tok)")

    # Fixed vs dynamic is not 'are the counts identical' -- a fixed encoder still
    # varies a few tokens with aspect ratio. Compare dynamic range against pixels.
    entries = [v for v in results["sizes"].values()
               if isinstance(v, dict) and "image_tokens" in v]
    if entries:
        tok = [e["image_tokens"] for e in entries]
        px = [e["px"] for e in entries]
        tok_range = max(tok) / max(1, min(tok))
        px_range = max(px) / max(1, min(px))
        # Elasticity: how much of the pixel variation reaches the token count.
        elasticity = tok_range / px_range
        results["token_dynamic_range"] = round(tok_range, 2)
        results["pixel_dynamic_range"] = round(px_range, 2)
        results["elasticity"] = round(elasticity, 4)
        results["fixed_resolution"] = elasticity < 0.1
        results["px_per_token_at_techmb"] = next(
            (e["px_per_token"] for k, e in results["sizes"].items()
             if k.startswith("techmb") and isinstance(e, dict)), None)
        results["verdict"] = (
            f"FIXED image budget -- tokens vary only {tok_range:.2f}x while "
            f"pixels vary {px_range:.1f}x. A 15.5 MP drawing is squeezed into "
            f"the same budget as a 0.5 MP one, so one visual token covers "
            f"{results['px_per_token_at_techmb']:,.0f} px of the original. "
            f"Section 2.5 CONFIRMED: the title-block text is destroyed before "
            f"the language model sees it. That is a preprocessing problem "
            f"(Arm C2) and RL cannot repair it (Kong et al. [30] Table 2)."
            if results["fixed_resolution"] else
            f"DYNAMIC image budget -- tokens vary {tok_range:.1f}x against "
            f"{px_range:.1f}x in pixels (elasticity {elasticity:.2f}), so the "
            f"encoder does preserve resolution. Section 2.5's hypothesis does "
            f"NOT explain this model's OCR failures.")
    return results


def main() -> int:
    ap = argparse.ArgumentParser(description="Phase 0 gates")
    ap.add_argument("--stack", action="store_true")
    ap.add_argument("--config", action="store_true")
    ap.add_argument("--tokens", action="store_true")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--model", default="both",
                    choices=["both", *MODEL_PATHS])
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = ap.parse_args()

    if args.all:
        args.stack = args.config = args.tokens = True
    if not (args.stack or args.config or args.tokens):
        ap.error("pick --stack / --config / --tokens / --all")

    models = list(MODEL_PATHS) if args.model == "both" else [args.model]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    report = {}

    if args.stack:
        print("=== stack probe ===")
        report["stack"] = probe_stack()
        print(json.dumps(report["stack"], indent=2)[:4000])

    if args.config:
        print("\n=== model configs ===")
        report["config"] = {}
        for m in models:
            try:
                report["config"][m] = probe_config(m)
                print(json.dumps(report["config"][m], indent=2))
            except Exception as exc:                    # noqa: BLE001
                report["config"][m] = {"ERROR": f"{type(exc).__name__}: {exc}"}
                print(f"  {m}: {report['config'][m]['ERROR']}")

    if args.tokens:
        print("\n=== image tokens ===")
        report["tokens"] = {}
        for m in models:
            try:
                report["tokens"][m] = probe_tokens(m)
                print(f"  -> {report['tokens'][m].get('verdict', '')}\n")
            except Exception as exc:                    # noqa: BLE001
                report["tokens"][m] = {"ERROR": f"{type(exc).__name__}: {exc}"}
                print(f"  {m}: {report['tokens'][m]['ERROR']}")

    out = args.out_dir / "phase0.json"
    prev = json.loads(out.read_text()) if out.exists() else {}
    prev.update(report)
    out.write_text(json.dumps(prev, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

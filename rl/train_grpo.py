#!/usr/bin/env python
"""GRPO + LoRA on MechVQA.  One A100 80GB.  No SFT stage.

    python rl/train_grpo.py --model Gemma-4-E2B --smoke      # Phase 2
    python rl/train_grpo.py --model Gemma-4-E2B              # Phase 3
    python rl/train_grpo.py --model Qwen3.5-4B  --resume     # Phase 5

Design decisions and where they come from (rl-experiment.md):
"""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
_WS = Path(os.environ.get("TECHMB_WORKSPACE", REPO.parent))
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "src"))

from rl.reward import RewardConfig, make_trl_reward_func  # noqa: E402

RUNS = Path(os.environ.get("RL_RUNS", str(_WS / "rl-runs")))

# /workspace is a FUSE mount that stalls; weights and per-step image reads
# move to local NVMe. Checkpoints still write to /workspace, the only mount
# RunPod persists. docs/code-notes.md#training-local-disk
LOCAL_ROOT = Path("/root/local")

def _prefer_local(name: str, fallback: Path) -> Path:
    cand = LOCAL_ROOT / name
    return cand if (cand / "config.json").exists() else fallback


MODEL_PATHS = {
    "Gemma-4-E2B": _prefer_local("gemma-4-E2B-it", REPO / "weights" / "gemma-4-E2B-it"),
    "Qwen3.5-4B": _prefer_local("Qwen3.5-4B", REPO / "weights" / "Qwen3.5-4B"),
}

# Pre-resized image cache per model (rl/cache_images.py). Resolutions come
# from Phase 0 measurements. docs/code-notes.md#training-local-disk
def _cache(kind: str) -> str:
    local = LOCAL_ROOT / "mechvqa-cache" / kind
    return str(local if (local / "cache_meta.json").exists()
               else _WS / "mechvqa-cache" / kind)


# Gemma gets 4 MP, not 2: max_soft_tokens goes up to 1120 = 2.58 MP.
DEFAULT_IMAGE_CACHE = {
    "Gemma-4-E2B": _cache("4mp"),
    "Qwen3.5-4B": _cache("8mp"),
}

# The MechVQA authors' R1 prompt (prompts/mech_r1.jinja), reproduced.  Using
# theirs rather than inventing one keeps the reward's format term meaningful --
# `format_reward` checks for exactly the structure this asks for.
R1_SUFFIX = (
    "\n\nA conversation between User and Assistant. The user asks a question, "
    "and the Assistant solves it. The assistant first thinks about the "
    "reasoning process in the mind and then provides the user with the answer. "
    "The reasoning process and answer are enclosed within <think> </think> and "
    "<answer> </answer> tags, respectively, i.e., <think> reasoning process "
    "here </think><answer> answer here </answer>.\n\nNow let's solve the "
    "question step by step.\n"
)


def build_dataset(split_path: Path, max_pixels: int, limit: int = None,
                  cache_dir: str = None, max_pixels_explicit: bool = False):
    """MechVQA JSONL -> a TRL conversational dataset with one image per row."""
    from datasets import Dataset
    from PIL import Image

    Image.MAX_IMAGE_PIXELS = None

    rows = [json.loads(l) for l in
            split_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    if limit:
        rows = rows[:limit]

    ds = Dataset.from_list(rows)

    # Cache lookup is a pure path substitution -- no index to keep in sync, and
    # a missing entry silently falls back to the original file.
    source_root = Path(os.environ.get(
        "MECHVQA_ROOT", str(_WS / "MechVQA" / "benchmark_data")))
    cache_root = None
    if cache_dir:
        cache_root = Path(cache_dir)
        meta = cache_root / "cache_meta.json"
        if meta.exists():
            mp = json.loads(meta.read_text()).get("max_mp", 0) * 1_000_000
            # Only trust a cache at least as detailed as this run needs.
            # Explicit --max-pixels 0 (unlimited) rejects every finite cache;
            # a DERIVED 0 is 'no opinion'. docs/code-notes.md#training-image-cache-guard
            if (max_pixels_explicit and max_pixels == 0) or (max_pixels and mp < max_pixels):
                why = ("this run asked for unlimited pixels"
                       if max_pixels == 0 else
                       f"below this run's {max_pixels/1e6:.0f} MP budget")
                print(f"[cfg] ignoring cache {cache_root} -- {mp/1e6:.0f} MP, {why}")
                cache_root = None
            else:
                print(f"[cfg] image cache: {cache_root} ({mp/1e6:.0f} MP)")
        else:
            print(f"[cfg] image cache {cache_root} has no cache_meta.json -- ignoring")
            cache_root = None

    def _load(batch):
        images = []
        for path in batch["image_abs"]:
            # Decoding eight 9.3 MP images off the volume cost 2.9 s of a 14.6 s step.
            # The cache pays it once. docs/code-notes.md#training-local-disk
            if cache_root is not None:
                cached = cache_root / Path(path).relative_to(source_root).with_suffix(".jpg")
                if cached.exists():
                    path = str(cached)
            im = Image.open(path).convert("RGB")
            px = im.width * im.height
            if max_pixels and px > max_pixels:
                # Area-preserving downscale.  LANCZOS rather than the default:
                # the content is thin dimension lines and 2 mm digits, and a
                # box filter erases exactly those.
                scale = (max_pixels / px) ** 0.5
                im = im.resize((max(1, int(im.width * scale)),
                                max(1, int(im.height * scale))),
                               Image.LANCZOS)
            images.append(im)
        out = {
            # TRL 1.9 fills {"type": "image"} placeholders itself, so the
            # prompt content stays a plain string.
            # docs/code-notes.md#training-dataset-columns
            "image": images,
            "prompt": [[{"role": "user", "content": q + R1_SUFFIX}]
                       for q in batch["question"]],
            # Carried through to the reward function. GRPOConfig defaults
            # `remove_unused_columns=False` precisely so extra reward inputs
            # survive; train_grpo sets it explicitly anyway.
            "answer": batch["answer"],
            "question": batch["question"],
        }

        # Only when present: the MechVQA-TB split carries these and reward_tb
        # needs eval_type; the original MechVQA split has neither.
        for col in ("eval_type", "task_id"):
            if col in batch:
                out[col] = batch[col]
        return out

    ds.set_transform(_load)
    return ds, (str(cache_root) if cache_root is not None else None)


# Never adapted: Gemma-4-E2B's audio tower shares q_proj/k_proj/v_proj names,
# and mtp is Qwen's multi-token-prediction head.
# docs/code-notes.md#lora-frozen-modules
FROZEN_ALWAYS = r"audio_tower|\bmtp\b"
FROZEN_VISION = r"vision_tower|vision_model|visual"


def frozen_towers_pattern(freeze_vision: bool) -> str:
    """The single source of truth for both discover_lora_targets' filter and
    LoraConfig's exclude_modules -- one function, so the two can never drift"""
    parts = FROZEN_VISION + "|" + FROZEN_ALWAYS if freeze_vision else FROZEN_ALWAYS
    return r".*(" + parts + r").*"


def discover_lora_targets(model, freeze_vision: bool = True) -> tuple:
    """Find the Linear modules to adapt BY INSPECTING THE MODEL, and report
    per-layer coverage."""
    import re as _re
    import torch.nn as nn

    frozen = _re.compile(frozen_towers_pattern(freeze_vision))
    # Keeps vision modules out of the per-layer coverage count -- they can reuse
    # the backbone's layer numbering and would merge two indices into one bucket.
    vision_name = _re.compile(FROZEN_VISION)
    targets, per_layer = set(), {}
    for name, module in model.named_modules():
        if not isinstance(module, nn.Linear):
            continue
        if frozen.match(name):
            continue
        leaf = name.rsplit(".", 1)[-1]
        # Skip the LM head and embedding projections: adapting the output
        # softmax is a different intervention from adapting the policy, and it
        # would multiply the adapter size by the vocabulary.
        if leaf in {"lm_head", "embed_tokens"}:
            continue
        targets.add(leaf)
        if vision_name.search(name):
            continue
        m = _re.search(r"layers\.(\d+)\.", name)
        if m:
            per_layer.setdefault(int(m.group(1)), set()).add(leaf)
    return sorted(targets), per_layer


def adapted_modality_modules(model, target_modules, freeze_vision: bool) -> dict:
    """Which vision/audio modules PEFT will ACTUALLY adapt, by simulating its match
    rule instead of asserting one."""
    import re as _re
    import torch.nn as nn

    excl = _re.compile(frozen_towers_pattern(freeze_vision))
    tset = set(target_modules)
    out = {"audio_adapted_modules": [], "vision_adapted_modules": []}
    for name, module in model.named_modules():
        if not isinstance(module, nn.Linear) or excl.fullmatch(name):
            continue
        if not any(name == t or name.endswith("." + t) for t in tset):
            continue
        if _re.search(r"audio|\bmtp\b", name):
            out["audio_adapted_modules"].append(name)
        elif _re.search(FROZEN_VISION + r"|embed_vision", name):
            out["vision_adapted_modules"].append(name)
    for k in out:
        out[k] = sorted(out[k])
    return out


# Recorded, not hashed: they are functions of settings already in the hash and
# would break provenance comparison. docs/code-notes.md#train-config-hash
_PROVENANCE_ONLY_LORA_KEYS = ("exclude_pattern", "audio_adapted_modules",
                              "vision_adapted_modules")


def config_hash(cfg: dict) -> str:
    """Hash of the training configuration -> `train_config_hash` in results."""
    cfg = dict(cfg)
    if isinstance(cfg.get("lora"), dict):
        cfg["lora"] = {k: v for k, v in cfg["lora"].items()
                       if k not in _PROVENANCE_ONLY_LORA_KEYS}
    return hashlib.sha256(
        json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()[:16]


def main() -> int:
    ap = argparse.ArgumentParser(description="GRPO + LoRA on MechVQA")
    ap.add_argument("--model", required=True, choices=sorted(MODEL_PATHS))
    ap.add_argument("--model-dir", type=Path, default=None,
                    help="override MODEL_PATHS[model] with an explicit "
                         "directory. vLLM colocate reads its own multimodal "
                         "config from whatever directory this process loads "
                         "the model/processor from, so this value must be "
                         "the same directory the rollout engine sees -- it "
                         "is used for BOTH the processor load and "
                         "GRPOTrainer(model=...).")
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--smoke", action="store_true",
                    help="Phase 2: 100 rows, a few steps -- checks the reward "
                         "moves and nothing NaNs, and measures throughput")
    ap.add_argument("--resume", action="store_true",
                    help="continue from the newest checkpoint in the run dir")

    # --- section 3.5 hyperparameters -----------------------------------
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--lora-alpha", type=int, default=64)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--warmup-steps", type=int, default=10)
    ap.add_argument("--num-generations", type=int, default=8)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--max-completion-length", type=int, default=768,
                    help="768, not the 512 in the table: section 3.5 notes "
                         "Structure Understanding references reach p90 1,425 "
                         "characters, and truncating a compositional trace is "
                         "itself a way of removing atomic modules (Kong et al. "
                         "[30] Table 2)")
    ap.add_argument("--max-prompt-length", type=int, default=None)
    ap.add_argument("--beta", type=float, default=0.02, help="KL coefficient")
    ap.add_argument("--epochs", type=float, default=1.0,
                    help="ONE epoch (1,085 groups). Section 3.5 asked for TWO "
                         "and the reason is real: Chu et al. [29] section 5.3 "
                         "-- the paper the RL-only design rests on -- reports "
                         "that SCALING UP RL COMPUTE improves visual "
                         "recognition accuracy as a byproduct of "
                         "generalisation, and section 5.5 shows OOD gain "
                         "rising with verification steps (+0.48%% at 1, "
                         "+5.99%% at 10). Halving RL compute weakens exactly "
                         "the mechanism being tested, and the write-up has to "
                         "say so.\n"
                         "WHY IT IS 1 ANYWAY: a hard 19.3 h wall clock "
                         "(deadline 2026-07-31 03:00 UTC) against a Qwen step "
                         "that costs ~5x Gemma's. Two epochs for both models "
                         "is ~35 h. The alternatives were worse, not cheaper: "
                         "Gemma at two epochs leaves Qwen 0.55 of an epoch -- "
                         "an incomplete pass over the prompt set, with the two "
                         "models then differing in steps as well as in scale. "
                         "One epoch each is the only allocation inside the "
                         "budget where both models make a full and EQUAL pass. "
                         "The Gemma evidence for the trade: its held-out "
                         "reward sat at 0.352 -> 0.361 across epoch 0.51-0.92 "
                         "(19 cycles, 0.35-0.38 noise band), i.e. flat where "
                         "the second epoch would have had to pay off.")
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=2,
                    help="prompts per device step; x num_generations rollouts")
    ap.add_argument("--max-pixels", type=int, default=None,
                    help="cap on image pixels. MUST match evaluation "
                         "preprocessing (section 3.5). Default: read from the "
                         "Phase 0 measurement.")
    ap.add_argument("--image-cache", default=None,
                    help="directory of pre-resized images (rl/cache_images.py). "
                         "Used only if its recorded max_mp is at least this "
                         "run's pixel budget, so it can never silently lower "
                         "the training resolution.")
    ap.add_argument("--freeze-vision", action="store_true", default=True)
    ap.add_argument("--train-vision", dest="freeze_vision", action="store_false",
                    help="ablation: let LoRA touch the vision tower too. "
                         "audio_tower/mtp are still excluded regardless")
    ap.add_argument("--seed", type=int, default=42)

    # --- best-checkpoint selection --------------------------------------
    ap.add_argument("--best-checkpoint", action="store_true",
                    help="evaluate on the held-out split every --eval-steps and "
                         "restore the highest eval_reward weights at the end.\n"
                         "WHY: the Qwen3.5-4B run trained 385 steps past its "
                         "reward plateau and the final adapter was not its best "
                         "one -- TechMB t323 had collapsed to a single letter for "
                         "all 15 rows by then. rl/collapse_guard.py can WARN about "
                         "that (it fires at the equivalent of step 632) but "
                         "stopping at the right moment is a guess; keeping the "
                         "best checkpoint is not.\n"
                         "COST: one eval cycle per --eval-steps. Use --n-val to "
                         "shrink the cycle -- the val set is for surveillance, not "
                         "for a reported score (section 3.5), so a 32-prompt "
                         "subset is enough to rank checkpoints.\n"
                         "transformers requires save_steps to be a round multiple "
                         "of eval_steps here, so --save-steps is forced to match; "
                         "a pod restart then loses up to --eval-steps of work "
                         "instead of 25.")
    ap.add_argument("--n-val", type=int, default=None,
                    help="cap the held-out split (default: all 100 rows, or 16 "
                         "under --smoke)")
    ap.add_argument("--early-stopping-patience", type=int, default=2,
                    help="stop training after this many consecutive "
                         "--eval-steps cycles with no improvement in "
                         "eval_reward. Only active with --best-checkpoint "
                         "(EarlyStoppingCallback needs load_best_model_at_end "
                         "and metric_for_best_model, which that flag sets).\n"
                         "DEFAULT 2, from the Qwen3.5-4B run: reward peaked at "
                         "step 617 (rolling50=0.605) and training continued to "
                         "step 1085 -- 468 steps with no improvement. At "
                         "--eval-steps 217 (0.2 epoch) that is 468/217 ~= 2.16 "
                         "cycles, so patience=2 stops close to where that run "
                         "should have. patience=3 would have let it run a "
                         "further 217 steps (651/1085 ~= 60%% of the run) "
                         "before stopping.")

    # --- collapse guard (rl/collapse_guard.py) --------------------------
    ap.add_argument("--no-collapse-guard", action="store_true",
                    help="turn the answer-distribution collapse guard off")
    ap.add_argument("--collapse-warn-only", action="store_true",
                    help="log the breach but do not stop training")
    ap.add_argument("--collapse-zero-std", type=float, default=0.40,
                    help="stop when frac_reward_zero_std reaches this. 0.40 is "
                         "rl/reward.py's own action threshold: above it the "
                         "effective prompt set is ~0.6x its nominal size")
    ap.add_argument("--collapse-std-ratio", type=float, default=0.60,
                    help="stop when reward_std falls to this fraction of its "
                         "post-warmup baseline. DEFAULT RAISED 0.50 -> 0.60 "
                         "(2026-08-06): replaying this guard's own logic over "
                         "the Qwen run's full train_curve, the rolling ratio "
                         "is 0.93x at its turn (step 632, WARNS but does not "
                         "stop -- by design) and 0.53x at step 900 (past the "
                         "collapse this guard exists to catch); at patience=50 "
                         "neither 0.50 nor 0.55 ever sustains a stop, while "
                         "0.60 does, first at step 898 (cutting the last 187 "
                         "of 1085 steps). See rl/collapse_guard.py for the "
                         "same rationale on the class default this CLI value "
                         "overrides.")
    ap.add_argument("--collapse-patience", type=int, default=50,
                    help="logged steps a breach must persist before stopping")

    # --- infrastructure -------------------------------------------------
    ap.add_argument("--use-vllm", action="store_true", default=None,
                    help="vLLM colocate rollouts (default: on if importable)")
    ap.add_argument("--no-vllm", dest="use_vllm", action="store_false")
    ap.add_argument("--vllm-gpu-util", type=float, default=0.35)
    ap.add_argument("--vllm-model-impl", default=None,
                    choices=["vllm", "transformers"],
                    help="'transformers' runs the model through vLLM's "
                         "scheduler and paged KV but with the transformers "
                         "implementation -- the fallback when vLLM's registry "
                         "does not yet know Gemma-4 or Qwen3.5")
    ap.add_argument("--save-steps", type=int, default=25,
                    help="pod restarts are the reason this is small")
    ap.add_argument("--no-eval", action="store_true",
                    help="turn the held-out cycle off entirely. The ONLY "
                         "lever that works on a resumed run, because "
                         "--eval-steps is overridden by the checkpoint's "
                         "trainer_state (see the eval_strategy line below). "
                         "Used for the tail of the Gemma run: 19 cycles were "
                         "already recorded over epoch 0.51-0.92, and three "
                         "more at 12.8 min each would have cost 39 min of an "
                         "85-step finish. Surveillance is unaffected -- "
                         "reward_components.jsonl logs every training "
                         "rollout.")
    ap.add_argument("--eval-steps", type=int, default=1000,
                    help="MEASURED COST: one eval cycle generates "
                         "n_val x num_generations rollouts (100 x 8 = "
                         "800) and takes 12.8 min. Over a 2,170-step run "
                         "that is 1.7 h at eval_steps=250 and 0.4 h at "
                         "1000. At the original 25 it was 68%% of wall "
                         "clock.\n"
                         "WHY SO FEW CYCLES IS ENOUGH: section 3.4 wants "
                         "the val set for reward-hacking surveillance, "
                         "not for a score, and all three of its channels "
                         "-- response length, the numeric-vs-token F1 "
                         "gap, and n-gram repetition -- are already "
                         "logged on EVERY training rollout in "
                         "reward_components.jsonl (21,168 records on the "
                         "Gemma run). The held-out cycles add a check "
                         "against overfitting the surveillance itself, "
                         "which two passes cover.")
    ap.add_argument("--reward", choices=("mechvqa", "tb"), default="mechvqa",
                    help="which reward grades a rollout. DEFAULT mechvqa = "
                         "rl/reward.py, the graded F1 the A1 arm trained "
                         "under -- correct for the authors' free-form "
                         "answers, where a binary reward returns 0.0 for all "
                         "8 rollouts and the advantage vanishes. tb = "
                         "rl/reward_tb.py, which calls techmb.scoring."
                         "score_row, the SAME function rl/eval_adapter.py "
                         "reports with. Only usable on a MechVQA-TB split "
                         "(--data-dir with an eval_type column); it raises "
                         "rather than guessing if that column is absent. "
                         "This flag changes train_config_hash, which is "
                         "intended -- two rewards are two experiments.")
    ap.add_argument("--data-dir", type=Path, default=RUNS / "data")
    ap.add_argument("--out-dir", type=Path, default=None,
                    help="default: /root/local/rl-train when that exists, else "
                         "$RL_RUNS/train. CHECKPOINTS ARE READ ON EVERY RESUME "
                         "and written every save_steps, and on this pod both "
                         "went over a FUSE mount that repeatedly stalled -- a "
                         "638 MB resume read left the trainer asleep in "
                         "`request_wait_answer` with the GPU at 0%% for 18 "
                         "minutes. They are mirrored back to /workspace by "
                         "a pod restart still resumes.")
    args = ap.parse_args()

    import torch
    from datasets import disable_caching
    from peft import LoraConfig
    from transformers import AutoProcessor
    from trl import GRPOConfig, GRPOTrainer

    disable_caching()   # the image transform is lazy; a disk cache would defeat it

    if args.out_dir is None:
        local = Path("/root/local/rl-train")
        args.out_dir = local if local.is_dir() else RUNS / "train"

    run_name = args.run_name or (
        f"{args.model.replace('.', '_')}"
        + (f"-{Path(args.model_dir).name}" if args.model_dir else "")
        + f"{'-smoke' if args.smoke else ''}-grpo-r{args.lora_r}")
    out_dir = args.out_dir / run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---- max_pixels from Phase 0 ----------------------------------------
    # max_pixels_explicit records WHY it is 0: asked for, or derived from a gap.
    max_pixels_explicit = args.max_pixels is not None
    max_pixels = args.max_pixels
    if max_pixels is None:
        p0 = RUNS / "phase0" / "phase0.json"
        if p0.exists():
            blob = json.loads(p0.read_text())
            tk = blob.get("tokens", {}).get(args.model, {})
            if tk.get("fixed_resolution"):
                # A fixed-budget encoder resizes internally no matter what we
                # pass, so capping pixels here only throws away detail before
                # the processor sees it, for no memory saving.
                max_pixels = 0
                print("[cfg] fixed-resolution encoder -> no max_pixels cap "
                      "(the processor resizes internally regardless)")
            else:
                ip = tk.get("image_processor", {})
                max_pixels = int(ip.get("max_pixels") or 0)
                print(f"[cfg] max_pixels from processor default: {max_pixels}")
        else:
            max_pixels = 0
            print("[cfg] no Phase 0 report; no max_pixels cap. Run "
                  "`python rl/phase0.py --tokens` first for a principled value.")

    model_path = str(args.model_dir) if args.model_dir else str(MODEL_PATHS[args.model])
    # Fall back to the per-model default, and only if that directory actually
    # exists -- an absent cache must degrade to reading the originals, never
    # abort a run.
    image_cache = args.image_cache
    if image_cache is None:
        cand = DEFAULT_IMAGE_CACHE.get(args.model)
        if cand and (Path(cand) / "cache_meta.json").exists():
            image_cache = cand

    train_ds, image_cache_used_train = build_dataset(
        args.data_dir / "train.jsonl", max_pixels,
        limit=100 if args.smoke else None,
        cache_dir=image_cache, max_pixels_explicit=max_pixels_explicit)
    eval_ds, image_cache_used_val = build_dataset(
        args.data_dir / "val.jsonl", max_pixels,
        limit=args.n_val or (16 if args.smoke else None),
        cache_dir=image_cache, max_pixels_explicit=max_pixels_explicit)

    # Fail here, not six minutes in: --reward tb needs eval_type, and the reward
    # is not called until after the weights load. Checked on both splits.
    if args.reward == "tb":
        for _split, _ds in (("train", train_ds), ("val", eval_ds)):
            _cols = set(_ds[0:1].keys())
            if "eval_type" not in _cols:
                print(f"[cfg] --reward tb needs an eval_type column and "
                      f"{args.data_dir / (_split + '.jsonl')} has none "
                      f"(got {sorted(_cols)}).\n"
                      f"      Build a MechVQA-TB split first:\n"
                      f"        python rl/mechvqa_tb.py --split "
                      f"--out-dir {args.data_dir}\n"
                      f"      or train the free-form set with --reward mechvqa.")
                return 2

    processor = AutoProcessor.from_pretrained(model_path)
    if getattr(processor, "tokenizer", None) is not None:
        processor.tokenizer.padding_side = "left"

    # Point eos at the terminator the model actually emits.
    # docs/code-notes.md#turn-terminator
    declared_eos, chosen_eos = [], None
    tok = getattr(processor, "tokenizer", None)
    gen_cfg_path = Path(model_path) / "generation_config.json"
    if tok is not None and gen_cfg_path.exists():
        raw = json.loads(gen_cfg_path.read_text()).get("eos_token_id")
        declared_eos = raw if isinstance(raw, list) else ([raw] if raw else [])
        # Prefer a declared terminator whose token string closes a chat turn.
        # Fail safe: if none matches, keep what the tokenizer already has rather
        # than guessing -- a wrong stop token is worse than the default.
        for tid in declared_eos:
            name = tok.convert_ids_to_tokens(tid) or ""
            if any(k in name.lower() for k in ("turn", "im_end", "end_of_turn")):
                chosen_eos = tid
                break
        if chosen_eos is not None and tok.eos_token_id != chosen_eos:
            was = (tok.eos_token_id, tok.convert_ids_to_tokens(tok.eos_token_id))
            tok.eos_token = tok.convert_ids_to_tokens(chosen_eos)
            print(f"[eos] terminator {was} -> "
                  f"({tok.eos_token_id}, {tok.eos_token!r}); "
                  f"model declares {declared_eos}")
        else:
            print(f"[eos] terminator unchanged: "
                  f"({tok.eos_token_id}, {tok.eos_token!r}); "
                  f"model declares {declared_eos or 'nothing'}")

    # ---- LoRA targets, discovered from the checkpoint -------------------
    # Built on the meta device: this materialises the module TREE without
    # reading a single weight, so enumerating names costs milliseconds instead
    # of a 10 GB load.
    from accelerate import init_empty_weights
    from transformers import AutoConfig, AutoModelForImageTextToText

    with init_empty_weights():
        skeleton = AutoModelForImageTextToText.from_config(
            AutoConfig.from_pretrained(model_path))
    target_modules, per_layer = discover_lora_targets(skeleton, args.freeze_vision)
    n_layers = len(per_layer)
    # Measured on the same skeleton, before it goes away: what PEFT will really
    # adapt in the vision/audio paths. run_config records this instead of the
    # old hardcoded "audio_mtp_frozen": True, which was false on Gemma-4-E2B.
    modality_adapted = adapted_modality_modules(
        skeleton, target_modules, args.freeze_vision)
    del skeleton

    # --train-vision is a hard requirement here, not a toggle. Count only
    # modules matching FROZEN_VISION -- vision_adapted_modules also lists
    # embed_vision, which PEFT adapts even when the tower is frozen, so the
    # guard could never fire. docs/code-notes.md#lora-frozen-modules
    import re as _re
    vision_tower_adapted = [n for n in modality_adapted["vision_adapted_modules"]
                            if _re.search(FROZEN_VISION, n)]
    if not args.freeze_vision and not vision_tower_adapted:
        raise SystemExit(
            "--train-vision was requested (freeze_vision=False) but "
            "adapted_modality_modules() measured 0 vision TOWER modules "
            f"matching FROZEN_VISION ({FROZEN_VISION!r}) that PEFT will "
            "actually adapt, out of "
            f"{len(modality_adapted['vision_adapted_modules'])} total "
            "vision-ish adapted modules (which may include "
            "embed_vision.embedding_projection -- that one is adapted "
            "regardless of --train-vision and does not count), using "
            f"exclude pattern {frozen_towers_pattern(args.freeze_vision)!r} "
            f"against {len(target_modules)} discovered target module names. "
            "This would silently train with the vision tower frozen anyway "
            "-- refusing to start.")

    print(f"[lora] discovered {len(target_modules)} target module names across "
          f"{n_layers} layers:")
    print(f"       {target_modules}")
    # Layer coverage: how many layers get at least one ATTENTION-side adapter.
    # MLP projections are named consistently across both families, so a low
    # number here means an attention variant was missed -- exactly the Qwen
    # linear_attention case.
    mlp = {"gate_proj", "up_proj", "down_proj", "linear_fc1", "linear_fc2"}
    attn_covered = sum(1 for mods in per_layer.values() if mods - mlp)
    coverage = attn_covered / max(1, n_layers)
    print(f"[lora] attention-side coverage: {attn_covered}/{n_layers} layers "
          f"({100 * coverage:.0f}%)")
    if coverage < 0.9:
        shapes = {}
        for layer, mods in sorted(per_layer.items()):
            shapes.setdefault(frozenset(mods), []).append(layer)
        for mods, layers in shapes.items():
            print(f"       {len(layers):3d} layers: {sorted(mods)}")
        raise SystemExit(
            f"LoRA would adapt attention in only {100 * coverage:.0f}% of "
            f"layers. Discovery found module names the exclusion filter or the "
            f"MLP set does not account for -- fix that before training, "
            f"because this fails silently rather than crashing.")

    peft_config = LoraConfig(
        r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout,
        target_modules=target_modules, task_type="CAUSAL_LM", bias="none",
        # A regex is more reliable than a name list: both families reuse the
        # same projection names inside their vision (and, for Gemma-4, audio)
        # towers, so name-based targeting alone cannot separate them.
        exclude_modules=frozen_towers_pattern(args.freeze_vision),
    )

    use_vllm = args.use_vllm
    if use_vllm is None:
        try:
            import vllm  # noqa: F401
            use_vllm = True
        except ImportError:
            use_vllm = False
    print(f"[cfg] vLLM colocate rollouts: {use_vllm}")

    reward_log = out_dir / "reward_components.jsonl"
    # Enables degenerate-group accounting: a group whose rollouts all score the
    # same costs a full generation pass and contributes zero gradient.
    if args.reward == "tb":
        from rl.reward_tb import TBRewardConfig
        from rl.reward_tb import make_trl_reward_func as make_tb_reward_func
        tb_cfg = TBRewardConfig()
        reward_func = make_tb_reward_func(
            config=tb_cfg, log_path=reward_log,
            num_generations=args.num_generations)
        # These two strings land in run_config and therefore in
        # train_config_hash. Under the default they keep their exact previous
        # values, so every A1 adapter's hash still compares equal.
        reward_desc = (f"rl.reward_tb.TBReward (techmb.scoring.score_row, "
                       f"match_mode={tb_cfg.match_mode}, v{tb_cfg.version})")
        reward_weights = {"accuracy": tb_cfg.accuracy_weight,
                          "format": tb_cfg.format_weight}
    else:
        reward_func = make_trl_reward_func(
            config=RewardConfig(), log_path=reward_log,
            num_generations=args.num_generations)
        reward_desc = "rl.reward.MechVQAReward (deterministic, no judge)"
        reward_weights = {"accuracy": 0.95, "format": 0.05}

    grpo_kwargs = dict(
        output_dir=str(out_dir),
        run_name=run_name,
        seed=args.seed,
        learning_rate=args.lr,
        lr_scheduler_type="constant_with_warmup",
        warmup_steps=args.warmup_steps,
        num_train_epochs=args.epochs if not args.smoke else 1.0,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        gradient_checkpointing=True,
        bf16=True,
        num_generations=args.num_generations,
        temperature=args.temperature,
        top_p=args.top_p,
        max_completion_length=args.max_completion_length,
        # Thinking off, because evaluation has it off: A0 and every C arm were
        # produced with think=False. docs/code-notes.md#thinking-off
        chat_template_kwargs={"enable_thinking": False},
        beta=args.beta,
        logging_steps=1,
        save_steps=args.save_steps,
        save_total_limit=3,
        # A resumed checkpoint's eval_steps wins over the flag, which is why
        # --no-eval exists. docs/code-notes.md#resume-overrides-eval-steps
        eval_strategy="no" if args.no_eval else "steps",
        eval_steps=args.eval_steps,
        # Must be a multiple of num_generations on both sides -- GRPO
        # normalises the advantage within a group.
        per_device_eval_batch_size=args.num_generations,
        report_to=["wandb"] if os.environ.get("WANDB_MODE") else [],
        # A 20-hour run with a detached tmux session should not die because a
        # dataloader worker forked badly on a 31 MP image.
        dataloader_num_workers=2,
        remove_unused_columns=False,
    )
    # Replaces a guess about when to stop with a held-out measurement.
    # save_steps is forced to eval_steps (transformers requires it).
    # docs/code-notes.md#best-checkpoint
    if args.best_checkpoint:
        if args.no_eval:
            raise SystemExit("--best-checkpoint needs the held-out cycle; drop --no-eval")
        grpo_kwargs.update(
            eval_strategy="steps",
            save_strategy="steps",
            eval_steps=args.eval_steps,
            save_steps=args.eval_steps,
            metric_for_best_model="eval_reward",
            greater_is_better=True,
            load_best_model_at_end=True,
        )
        print(f"[best] held-out selection on: eval every {args.eval_steps} steps "
              f"on {len(eval_ds)} prompts, restoring the highest eval_reward "
              f"weights at the end")

    if args.max_prompt_length:
        grpo_kwargs["max_prompt_length"] = args.max_prompt_length
    if use_vllm:
        grpo_kwargs.update(
            use_vllm=True,
            vllm_mode="colocate",
            vllm_gpu_memory_utilization=args.vllm_gpu_util,
            # Token-level: TRL's sequence_mask default compounds per-token
            # gaps over a completion and scaled one run's gradient by ~1/500,
            # leaving only beta*KL. docs/code-notes.md#importance-sampling-mode
            vllm_importance_sampling_mode="token_truncate",
        )
        if args.vllm_model_impl:
            grpo_kwargs["vllm_model_impl"] = args.vllm_model_impl

    # TRL's GRPOConfig gains and renames fields between releases; passing an
    # unknown one is a TypeError several minutes into weight loading.  Filter
    # against the actual signature and say what was dropped.
    import inspect
    allowed = set(inspect.signature(GRPOConfig.__init__).parameters)
    dropped = {k: v for k, v in grpo_kwargs.items() if k not in allowed}
    if dropped:
        print(f"[cfg] GRPOConfig does not accept {sorted(dropped)} in this TRL "
              f"version -- dropped")
        grpo_kwargs = {k: v for k, v in grpo_kwargs.items() if k in allowed}

    cfg = GRPOConfig(**grpo_kwargs)

    # Resolved, not just what was passed: clip_min/clip_max never appear in
    # grpo_kwargs and are exactly what made the collapsed run one-sided.
    run_config = {
        "model": args.model, "model_path": model_path,
        "model_dir_override": str(args.model_dir) if args.model_dir else None,
        "run_name": run_name, "smoke": args.smoke,
        "lora": {"r": args.lora_r, "alpha": args.lora_alpha,
                 "dropout": args.lora_dropout, "targets": target_modules,
                 "vision_frozen": args.freeze_vision,
                 "exclude_pattern": frozen_towers_pattern(args.freeze_vision),
                 **modality_adapted},
        "grpo": {k: v for k, v in grpo_kwargs.items()},
        "importance_sampling": {
            "correction": cfg.vllm_importance_sampling_correction,
            "mode": cfg.vllm_importance_sampling_mode,
            "clip_min": cfg.vllm_importance_sampling_clip_min,
            "clip_max": cfg.vllm_importance_sampling_clip_max,
            "beta": cfg.beta,
        } if use_vllm else None,
        # Which token actually stops a rollout, and what the model declared.
        # The first Gemma run had no record of this and it cost 41,656 truncated
        # rollouts; `terminator_used` is the one TRL enforces.
        "termination": {
            "declared_eos_ids": declared_eos,
            "terminator_used": (getattr(processor, "tokenizer", None)
                                and processor.tokenizer.eos_token_id),
            "terminator_token": (getattr(processor, "tokenizer", None)
                                 and processor.tokenizer.eos_token),
            "max_completion_length": args.max_completion_length,
        },
        "max_pixels_train": max_pixels,
        "max_pixels_explicit": max_pixels_explicit,
        # _used_ is what build_dataset actually applied, which is the true
        # provenance. docs/code-notes.md#train-config-hash
        "image_cache": image_cache,
        "image_cache_used_train": image_cache_used_train,
        "image_cache_used_val": image_cache_used_val,
        "reward": reward_desc,
        "reward_weights": reward_weights,
        "n_train": len(train_ds), "n_val": len(eval_ds),
        "use_vllm": use_vllm,
        "versions": {},
    }
    for mod in ("torch", "transformers", "trl", "peft", "vllm"):
        try:
            run_config["versions"][mod] = __import__(mod).__version__
        except Exception:                               # noqa: BLE001
            run_config["versions"][mod] = None
    split_meta = args.data_dir / "split_meta.json"
    if split_meta.exists():
        run_config["dataset"] = json.loads(split_meta.read_text())
    run_config["train_config_hash"] = config_hash(run_config)
    (out_dir / "run_config.json").write_text(
        json.dumps(run_config, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[cfg] train_config_hash = {run_config['train_config_hash']}")
    print(f"[cfg] run dir = {out_dir}")

    trainer = GRPOTrainer(
        model=model_path,
        reward_funcs=[reward_func],
        args=cfg,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        processing_class=processor,
        peft_config=peft_config,
    )

    # Only meaningful under --best-checkpoint -- without 'restore the best' an
    # early stop could land on a temporarily-dipped step.
    if args.best_checkpoint:
        from transformers import EarlyStoppingCallback
        trainer.add_callback(EarlyStoppingCallback(
            early_stopping_patience=args.early_stopping_patience))
        print(f"[early-stop] on: stop after "
              f"{args.early_stopping_patience} eval cycles "
              f"({args.early_stopping_patience * args.eval_steps} steps) "
              f"with no eval_reward improvement")

    # Reads metrics the trainer already logs. docs/code-notes.md#collapse-guard
    if not args.no_collapse_guard:
        from rl.collapse_guard import CollapseGuard
        trainer.add_callback(CollapseGuard(
            zero_std_stop=args.collapse_zero_std,
            std_ratio_stop=args.collapse_std_ratio,
            patience=args.collapse_patience,
            warn_only=args.collapse_warn_only,
            log_path=str(out_dir / "collapse_guard.log")))
        print(f"[guard] collapse guard on: stop at zero_std>="
              f"{args.collapse_zero_std} or reward_std<="
              f"{args.collapse_std_ratio}x baseline, sustained "
              f"{args.collapse_patience} steps"
              + ("  (warn only)" if args.collapse_warn_only else ""))

    n_trainable = sum(p.numel() for p in trainer.model.parameters() if p.requires_grad)
    n_total = sum(p.numel() for p in trainer.model.parameters())
    print(f"[model] trainable {n_trainable:,} / {n_total:,} "
          f"({100 * n_trainable / n_total:.3f}%)  "
          f"= {n_trainable * 2 / 1e6:.0f} MB bf16 adapter")

    started = time.time()
    ckpts = sorted(out_dir.glob("checkpoint-*"),
                   key=lambda p: int(p.name.split("-")[1]))
    resume = str(ckpts[-1]) if (args.resume and ckpts) else None
    if resume:
        print(f"[resume] {resume}")
    trainer.train(resume_from_checkpoint=resume)

    adapter_dir = out_dir / "adapter"
    trainer.save_model(str(adapter_dir))
    processor.save_pretrained(str(adapter_dir))

    run_config["elapsed_s"] = round(time.time() - started, 1)
    run_config["adapter_path"] = str(adapter_dir)
    safet = adapter_dir / "adapter_model.safetensors"
    if safet.exists():
        run_config["adapter_sha256"] = hashlib.sha256(safet.read_bytes()).hexdigest()
    (out_dir / "run_config.json").write_text(
        json.dumps(run_config, indent=2, ensure_ascii=False), encoding="utf-8")

    # Mirror the adapter to /workspace inline: it is written in the last
    # seconds of the run, after which a pod restart would lose it, and the
    # 5-minute sync loop is too late. docs/code-notes.md#adapter-mirror
    if not str(out_dir).startswith(str(RUNS)):
        import shutil
        mirror = RUNS / "train" / run_name
        try:
            mirror.mkdir(parents=True, exist_ok=True)
            shutil.copytree(adapter_dir, mirror / "adapter", dirs_exist_ok=True)
            shutil.copy2(out_dir / "run_config.json", mirror / "run_config.json")
            print(f"[mirror] adapter -> {mirror / 'adapter'}")
        except Exception as exc:                        # noqa: BLE001
            # A failed mirror must not lose the run that just succeeded: the
            # local copy is still there and the path is in run_config.json.
            print(f"[mirror] FAILED ({type(exc).__name__}: {exc}) -- "
                  f"adapter is only at {adapter_dir}; copy it by hand before "
                  f"the pod restarts")

    print(f"\n=== done in {run_config['elapsed_s'] / 3600:.2f} h ===")
    print(f"adapter  {adapter_dir}")
    print(f"sha256   {run_config.get('adapter_sha256', 'n/a')}")
    print(f"rewards  {reward_log}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

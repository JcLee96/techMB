"""GRPO reward for MechVQA-TB (arm A2): techmb.scoring.score_row itself.

The training reward and the reported score are the SAME function at
match_mode=paper, so the class of loss A1 showed -- padding a correct answer
until the paper scorer rejects it -- cannot arise. docs/code-notes.md#reward-tb
"""
import argparse
import json
import re
import sys
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import List, Optional

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO))

from rl.reward import MechVQAReward, group_stats  # noqa: E402
from techmb import scoring  # noqa: E402


_ANSWER_TAG = re.compile(r"<answer>(.*?)</answer>", re.DOTALL | re.IGNORECASE)


def unwrap_answer(response: Optional[str]) -> Optional[str]:
    r"""Pull the payload out of the R1 `<answer>...</answer>` wrapper."""
    if response is None:
        return None
    # Reasoning first: an <answer> tag mentioned INSIDE <think> ("I could write
    # <answer>C</answer> but...") must not win over the real one that follows.
    text = scoring.strip_reasoning(response)
    if not text:
        return text
    found = _ANSWER_TAG.findall(text)
    # Last, not first: a model that restates its answer emits the final one as
    # its conclusion, which is the same choice strip_reasoning makes for a
    # dangling </think>.
    return found[-1].strip() if found else text


@dataclass
class TBRewardConfig:
    """Every field goes into train_config_hash via run_config, the same way
    RewardConfig's does -- two runs whose weights or match mode differ are
    different experiments and must not compare as one."""
    version: str = "tb-1"
    accuracy_weight: float = 0.95
    format_weight: float = 0.05

    # Must equal the mode evaluation passes, not eval_adapter.py's argparse
    # default. docs/code-notes.md#reward-tb-match-mode
    match_mode: str = "paper"


class TBReward:
    """Verified accuracy + the graded module's surveillance diagnostics."""

    def __init__(self, config: Optional[TBRewardConfig] = None):
        self.cfg = config or TBRewardConfig()
        # No judge_fn and no cache: this scorer is only ever asked for the
        # response-shape diagnostics, and a judge would make them non-
        # deterministic for no gain.
        self._diag = MechVQAReward()

    def score(self, response: str, gold: str, eval_type: str,
              question: str = "", task_id: str = "") -> dict:
        if eval_type not in ("choice", "matching"):
            # Loudly: a missing eval_type would grade every choice row by substring match.
            raise ValueError(
                f"eval_type must be 'choice' or 'matching', got {eval_type!r}. "
                f"The split must carry an eval_type column -- see "
                f"rl/mechvqa_tb.py and build_dataset's passthrough in "
                f"rl/train_grpo.py.")

        # format comes from rl.reward.format_reward, reused so both arms share one
        # definition.
        out = self._diag.score(response, gold, question=question)
        out["graded_accuracy"] = out.pop("accuracy")

        verdict = scoring.score_row(unwrap_answer(response), eval_type, gold,
                                    match_mode=self.cfg.match_mode)
        out["accuracy"] = 1.0 if verdict.correct else 0.0
        out["unsure"] = float(verdict.unsure)
        # `parsed is None` on a choice row means no letter could be extracted
        # at all -- a different failure from extracting the wrong letter, and
        # the one that signals format drift rather than a wrong answer.
        out["unparsed"] = float(verdict.parsed is None)
        out["overall"] = float(self.cfg.accuracy_weight * out["accuracy"] +
                               self.cfg.format_weight * out["format"])
        return out

    def batch(self, responses: List[str], golds: List[str],
              eval_types: List[str], questions: Optional[List[str]] = None,
              task_ids: Optional[List[str]] = None) -> List[dict]:
        questions = questions or [""] * len(responses)
        task_ids = task_ids or [""] * len(responses)
        return [self.score(r, g, e, q, t) for r, g, e, q, t
                in zip(responses, golds, eval_types, questions, task_ids)]


# ------------------------------------------------------- TRL entry point

def make_trl_reward_func(config: Optional[TBRewardConfig] = None,
                         log_path: Optional[Path] = None,
                         num_generations: Optional[int] = None):
    """A `reward_funcs` callable for trl.GRPOTrainer."""
    reward = TBReward(config=config)
    log_fh = None
    if log_path:
        Path(log_path).parent.mkdir(parents=True, exist_ok=True)
        log_fh = open(log_path, "a", buffering=1, encoding="utf-8")

    def reward_func(completions, answer=None, question=None, eval_type=None,
                    task_id=None, **kwargs):
        texts = [c[0]["content"] if isinstance(c, list) else c
                 for c in completions]
        if eval_type is None:
            raise ValueError(
                "no eval_type column reached the reward function. Train with "
                "--data-dir pointing at a MechVQA-TB split (rl/mechvqa_tb.py "
                "--split), or use --reward mechvqa for the free-form set.")
        refs = answer if answer is not None else [""] * len(texts)
        qs = question if question is not None else [""] * len(texts)
        tids = task_id if task_id is not None else [""] * len(texts)
        scored = reward.batch(texts, refs, eval_type, qs, tids)
        overall = [s["overall"] for s in scored]

        if log_fh:
            step = kwargs.get("step", -1)
            groups = (group_stats(overall, num_generations)
                      if num_generations else [])
            for i, (s, t) in enumerate(zip(scored, texts)):
                rec = {"step": step, **s, "task_id": tids[i],
                       "eval_type": eval_type[i], "gold": refs[i],
                       "response_head": t[:200]}
                if groups:
                    rec["group"] = i // num_generations
                log_fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            for gi, g in enumerate(groups):
                log_fh.write(json.dumps({"step": step, "kind": "group",
                                         "group": gi, **g}) + "\n")
        return overall

    return reward_func


# ------------------------------------------------------------- selftest

_R1 = "<think>{}</think><answer>{}</answer>"

# (name, response, gold, eval_type, expected_accuracy, expected_format)
_CASES = [
    ("choice correct, bare letter",        "C", "C", "choice", 1.0, 0.0),
    ("choice wrong, bare letter",          "B", "C", "choice", 0.0, 0.0),
    ("choice correct in R1 tags",          _R1.format("r is 58", "C"),
     "C", "choice", 1.0, 1.0),
    ("choice wrong in R1 tags",            _R1.format("r is 49", "B"),
     "C", "choice", 0.0, 1.0),
    # The reasoning span must not be scored: "C" appears inside <think> while
    # the answer is B. Crediting this would create a gradient toward mentioning
    # every option while thinking (rl/reward.py trap 6, same failure).
    ("answer letter only inside think",    _R1.format("maybe C", "B"),
     "C", "choice", 0.0, 1.0),
    ("multi-select exact set",             _R1.format("both", "A,B,D"),
     "A,B,D", "choice", 1.0, 1.0),
    ("multi-select order-insensitive",     _R1.format("both", "D,A,B"),
     "A,B,D", "choice", 1.0, 1.0),
    ("multi-select spaced in tags",        _R1.format("both", "A, B, D"),
     "A,B,D", "choice", 1.0, 1.0),
    # A tag mentioned mid-reasoning must lose to the real one after it, or the
    # model learns it can bury a guess in <think> and be graded on it.
    ("answer tag inside think loses",
     "<think>I could say <answer>C</answer></think><answer>B</answer>",
     "C", "choice", 0.0, 1.0),
    # Deliberate: a subset scores 0.0, not partial credit -- see the module
    # docstring on why t215 is all-or-nothing.
    ("multi-select subset gets nothing",   _R1.format("two", "A,B"),
     "A,B,D", "choice", 0.0, 1.0),
    ("matching exact payload",             _R1.format("read it", "AISI 1020"),
     "AISI 1020", "matching", 1.0, 1.0),
    # Pins match_mode: 1.0 under lenient, 0.0 under paper. If this flips back,
    # the reward and the evaluation have drifted apart again.
    ("matching prose gets nothing (paper)", "The material is AISI 1020.",
     "AISI 1020", "matching", 0.0, 0.0),
    ("matching wrong value",               _R1.format("read it", "AISI 1045"),
     "AISI 1020", "matching", 0.0, 1.0),
    # 39,5 is a decimal comma, as printed on the drawing -- the conversion
    # keeps it verbatim, so the reward has to match it verbatim too.
    ("matching decimal comma verbatim",    "39,5", "39,5", "matching", 1.0, 0.0),
    ("no answer at all",                   "I cannot read the drawing.",
     "C", "choice", 0.0, 0.0),
    ("empty response",                     "", "C", "choice", 0.0, 0.0),
]


def selftest() -> int:
    cfg = TBRewardConfig()
    reward = TBReward(cfg)
    bad = 0
    print(f"TBReward selftest  (accuracy {cfg.accuracy_weight} / format "
          f"{cfg.format_weight}, match_mode {cfg.match_mode})\n")
    print(f"  {'case':38s} {'acc':>5s} {'fmt':>5s} {'overall':>8s}")
    for name, resp, gold, etype, want_acc, want_fmt in _CASES:
        s = reward.score(resp, gold, etype)
        want_overall = (cfg.accuracy_weight * want_acc +
                        cfg.format_weight * want_fmt)
        ok = (s["accuracy"] == want_acc and s["format"] == want_fmt
              and abs(s["overall"] - want_overall) < 1e-9)
        bad += not ok
        print(f"  [{'ok ' if ok else 'BAD'}] {name:34s} "
              f"{s['accuracy']:5.2f} {s['format']:5.2f} {s['overall']:8.4f}"
              + ("" if ok else f"   expected {want_acc}/{want_fmt}/"
                               f"{want_overall:.4f}"))

    # The mode is a knob, and it has to keep working as one -- the escaped/
    # unescaped and paper/lenient conditions are both things this repo runs on
    # purpose. Same response, two modes, two answers.
    prose, gold = "The material is AISI 1020.", "AISI 1020"
    strictly = TBReward(TBRewardConfig(match_mode="paper")).score(
        prose, gold, "matching")["accuracy"]
    loosely = TBReward(TBRewardConfig(match_mode="lenient")).score(
        prose, gold, "matching")["accuracy"]
    if (strictly, loosely) == (0.0, 1.0):
        print("  [ok ] match_mode is live: prose scores 0.0 paper / 1.0 lenient")
    else:
        bad += 1
        print(f"  [BAD] match_mode not applied: paper={strictly} "
              f"lenient={loosely} (expected 0.0 / 1.0)")

    # A missing eval_type must raise, not fall back to a mode.
    for bad_type in (None, "", "multiple_choice"):
        try:
            reward.score("C", "C", bad_type)
        except ValueError:
            print(f"  [ok ] rejects eval_type={bad_type!r}")
        else:
            bad += 1
            print(f"  [BAD] accepted eval_type={bad_type!r}")

    # Every group field must be present by name, or the
    # analyze step dies after the run rather than here.
    required = {"token_f1", "numeric_f1", "len_ratio", "repetition", "f1_gap",
                "resp_chars", "overall", "format", "accuracy"}
    missing = required - set(reward.score("C", "C", "choice"))
    if missing:
        bad += 1
        print(f"  [BAD] record is missing group fields: "
              f"{sorted(missing)}")
    else:
        print(f"  [ok ] record carries all {len(required)} smoke_report fields")

    print("\nPASS" if not bad else f"\n{bad} FAILED")
    return 1 if bad else 0


def main() -> int:
    ap = argparse.ArgumentParser(description="MechVQA-TB verified GRPO reward")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--show-config", action="store_true")
    args = ap.parse_args()
    if args.show_config:
        print(json.dumps(asdict(TBRewardConfig()), indent=2))
        return 0
    if not args.selftest:
        ap.error("pick --selftest or --show-config")
    return selftest()


if __name__ == "__main__":
    raise SystemExit(main())

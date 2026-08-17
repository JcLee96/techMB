"""GRPO reward for MechVQA (arm A1). Deterministic, offline, no judge API.

    from rl.reward import MechVQAReward
    scores = MechVQAReward().batch(responses, references, questions)
    python rl/reward.py --selftest      # hand-written cases
    python rl/reward.py --calibrate     # component distribution over the train split

Accuracy is GRADED, not binary: MechVQA references are prose, so an exact-match

docs/code-notes.md#reward-design
"""
import argparse
import hashlib
import json
import os
import re
from collections import Counter
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Callable, Dict, List, Optional

# --------------------------------------------------------------- tokenising

_CJK = re.compile(r"[一-鿿]")
_PUNCT = re.compile(r"""[.,;:!?'"“”‘’(){}\[\]<>《》，。；：！？、·`~@#$%^&*_+=|\\/]+""")

# Function words carry no answer content but inflate F1 for any fluent response,
# which compresses the reward range GRPO has to discriminate within.  Dropping
# them widens the gap between a right answer and a fluent wrong one.
_STOP_EN = {
    "the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
    "of", "to", "in", "on", "at", "for", "with", "by", "from", "as", "that",
    "this", "these", "those", "it", "its", "and", "or", "but", "if", "then",
    "so", "than", "which", "what", "there", "here", "we", "can", "will",
    "shows", "show", "shown", "indicates", "indicated", "according",
}
# The CJK equivalent: particles, copulas and connectives.
_STOP_ZH = set("的了是在和与及或者为对从到把被就都也很而且这那有个中上下")


def contains_cjk(text: str) -> bool:
    return bool(_CJK.search(text or ""))


def _strip_space_and_punct(s: Optional[str]) -> str:
    if not s:
        return ""
    s = s.strip().lower()
    s = re.sub(r"[\s\r\n\t]", "", s)
    return _PUNCT.sub("", s)


def tokenize(text: str, drop_stopwords: bool = True) -> List[str]:
    """CJK -> characters, otherwise whitespace words.  Ported from mech_diverse_F1."""
    if not text:
        return []
    t = text.strip().lower()
    if contains_cjk(t):
        toks = list(_strip_space_and_punct(t))
        return [c for c in toks if c not in _STOP_ZH] if drop_stopwords else toks
    t = re.sub(r"\s+", " ", _PUNCT.sub(" ", t)).strip()
    toks = t.split(" ") if t else []
    return [w for w in toks if w and w not in _STOP_EN] if drop_stopwords else toks


def _f1(pred: List, gold: List) -> float:
    if not pred or not gold:
        return 0.0
    common = Counter(pred) & Counter(gold)
    overlap = sum(common.values())
    if not overlap:
        return 0.0
    p = overlap / len(pred)
    r = overlap / len(gold)
    return 2 * p * r / (p + r)


# ----------------------------------------------------------------- numbers

# Dimension codes (d1, l2) would be read as values. docs/code-notes.md#reward-traps
_IDENTIFIER = re.compile(r"(?<![0-9])[A-Za-z][₀-₉¹²³0-9](?![0-9])")

# Unicode subscripts, so `m₃` and `m3` mask identically.
_SUBSCRIPTS = str.maketrans("₀₁₂₃₄₅₆₇₈₉",
                            "0123456789")

# Symmetric-tolerance markers: ±, +-, -+, +/-.
_TOLERANCE_MARK = re.compile(r"[±∓]|\+\s*/?\s*-|-\s*/?\s*\+")

# Matches 12, 12.5, -3, 1/2, and the 1,000 thousands form.
_NUMBER = re.compile(r"[-+]?\d{1,3}(?:,\d{3})+(?:\.\d+)?|[-+]?\d+(?:\.\d+)?(?:/\d+)?")

# TRAP 3 -- European decimal comma.  TechMB drawings write `0,2`; the thousands
# rule above would leave `0,2` to be read as two numbers, 0 and 2.  A comma
# BETWEEN TWO DIGITS with fewer than three following is a decimal point.
_DECIMAL_COMMA = re.compile(r"(?<=\d),(?=\d{1,2}(?!\d))")


def extract_numbers(text: str) -> List[float]:
    """Numeric VALUES in the text, deduplicated, with identifiers masked out."""
    if not text:
        return []
    t = text.translate(_SUBSCRIPTS)
    t = _DECIMAL_COMMA.sub(".", t)
    # `+-0,2 mm` and `±0.2 mm` are the same magnitude; the `-` is not a sign.
    t = _TOLERANCE_MARK.sub(" ", t)
    t = _IDENTIFIER.sub(" ", t)          # d1 -> " ", l2 -> " ", m3 -> " "

    out = []
    for m in _NUMBER.findall(t):
        raw = m.replace(",", "")
        try:
            v = float(Fraction(raw)) if "/" in raw else float(raw)
        except (ValueError, ZeroDivisionError):
            continue
        out.append(v)
    # Round so 0.6536 and 0.65360000001 are one value.
    seen, uniq = set(), []
    for v in out:
        k = round(v, 6)
        if k not in seen:
            seen.add(k)
            uniq.append(k)
    return uniq


def _close(a: float, b: float, rel_tol: float, abs_tol: float) -> bool:
    """TRAP 4 -- one tolerance is not enough."""
    return abs(a - b) <= max(abs_tol, rel_tol * abs(b))


def numeric_f1(pred_text: str, gold_text: str, rel_tol: float = 1e-3,
               abs_tol: float = 1e-6,
               ignore: Optional[List[float]] = None) -> Optional[float]:
    """F1 over numeric values. None when the reference contains no number."""
    ignore = ignore or []

    def drop(vals):
        return [v for v in vals
                if not any(_close(v, q, rel_tol, abs_tol) for q in ignore)]

    gold = drop(extract_numbers(gold_text))
    if not gold:
        return None
    pred = drop(extract_numbers(pred_text))
    if not pred:
        return 0.0

    # Greedy one-to-one matching: each gold value consumes at most one predicted
    # value, so repeating a correct number cannot inflate recall.
    unused = list(pred)
    matched = 0
    for g in gold:
        for i, p in enumerate(unused):
            if _close(p, g, rel_tol, abs_tol):
                unused.pop(i)
                matched += 1
                break
    if not matched:
        return 0.0
    precision = matched / len(pred)
    recall = matched / len(gold)
    return 2 * precision * recall / (precision + recall)


# ---------------------------------------------------------------- responses

_ANSWER_TAG = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)
_R1_FORMAT = re.compile(r"<think>.*?</think>\s*<answer>.*?</answer>", re.DOTALL)

# Scoring the think span creates a gradient toward not reasoning.
# docs/code-notes.md#reward-traps
_THINK_SPANS = [
    re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE),
    re.compile(r"<\|?channel\|?>?\s*thought.*?<\|?/?channel\|?>", re.DOTALL | re.IGNORECASE),
    re.compile(r"<reasoning>.*?</reasoning>", re.DOTALL | re.IGNORECASE),
]


def strip_thinking(response: str) -> str:
    """Remove reasoning spans, including an unclosed opener followed by the answer."""
    text = response or ""
    for pat in _THINK_SPANS:
        text = pat.sub(" ", text)
    # A dangling close tag means the answer follows it.
    lower = text.lower()
    for close in ("</think>", "</reasoning>"):
        if close in lower:
            text = text[lower.rfind(close) + len(close):]
            lower = text.lower()
    return text.strip()


def extract_answer(response: str) -> str:
    """The answer span: <answer>...</answer> if present, else the response with any
    reasoning removed -- and the empty string when the completion was cut off"""
    text = response or ""
    m = _ANSWER_TAG.search(text)
    if m and m.group(1).strip():
        return m.group(1).strip()

    # Cut off inside a reasoning span: an opener with no matching closer, and no
    # answer tag above to rescue it.  Checked per span type so a model that uses
    # <reasoning> is covered the same way as one that uses <think>.
    lower = text.lower()
    for open_tag, close_tag in (("<think>", "</think>"),
                                ("<reasoning>", "</reasoning>")):
        if open_tag in lower and close_tag not in lower:
            return ""

    # An opened-but-unclosed <answer> still has its text -- grade what follows.
    if "<answer>" in lower and "</answer>" not in lower:
        return text[lower.rfind("<answer>") + len("<answer>"):].strip()

    return strip_thinking(response)


def format_reward(response: str) -> float:
    """1.0 iff the response is exactly <think>...</think><answer>...</answer>."""
    return 1.0 if _R1_FORMAT.fullmatch((response or "").strip()) else 0.0


def _try_parse_number(s: str) -> Optional[Fraction]:
    if s is None:
        return None
    t = s.strip().replace(",", "")
    if re.fullmatch(r"[-+]?\d+(\.\d+)?", t) or re.fullmatch(r"[-+]?\d+/\d+", t):
        try:
            return Fraction(t)
        except (ValueError, ZeroDivisionError):
            return None
    return None


def fast_accuracy(answer: str, reference: str) -> Optional[float]:
    """The authors' fast path, unchanged: exact-after-normalisation, or numerically
    equal.  Returns None when neither applies, meaning "grade this instead"."""
    a, g = _strip_space_and_punct(answer), _strip_space_and_punct(reference)
    if a and a == g:
        return 1.0
    an, gn = _try_parse_number(answer), _try_parse_number(reference)
    if an is not None and gn is not None and an == gn:
        return 1.0
    return None


# ------------------------------------------------------------------ reward

@dataclass
class RewardConfig:
    # Every field here goes into `train_config_hash`.  Two runs whose tolerance
    # or weights differ are different experiments, and the hash is what makes
    # that impossible to overlook later.
    version: str = "2"
    accuracy_weight: float = 0.95
    format_weight: float = 0.05
    judge_weight: float = 0.0       # set in __init__ when a judge is present
    numeric_weight: float = 0.6     # within accuracy, when the reference has numbers

    # Capped below a verified match, or a paraphrase reaches 1.0 and GRPO cannot
    # rank confirmed above plausible. docs/code-notes.md#reward-traps
    partial_cap: float = 0.85

    drop_stopwords: bool = True
    # See _close(): relative for scale, absolute for values near zero.
    rel_tol: float = 1e-3
    abs_tol: float = 1e-6
    # Section 3.5 keeps every compositional record, and long references are what
    # make them compositional.  This is a diagnostic threshold, not a filter:
    # responses far longer than the reference are logged, never truncated.
    length_ratio_warn: float = 4.0

    def fingerprint(self) -> dict:
        return {k: v for k, v in self.__dict__.items()}


class MechVQAReward:
    """Deterministic graded reward.  Same inputs -> same outputs, always."""

    def __init__(self, config: Optional[RewardConfig] = None,
                 judge_fn: Optional[Callable[[str, str, str], Dict[str, float]]] = None,
                 cache_path: Optional[Path] = None):
        self.cfg = config or RewardConfig()
        self.judge_fn = judge_fn
        # With a judge attached, fall back to the weights section 3.4 specifies.
        if judge_fn is not None and self.cfg.judge_weight == 0.0:
            self.cfg.accuracy_weight = 0.80
            self.cfg.judge_weight = 0.15
            self.cfg.format_weight = 0.05
        self.cache_path = Path(cache_path) if cache_path else None
        self._cache: Dict[str, dict] = {}
        if self.cache_path and self.cache_path.exists():
            for line in self.cache_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rec = json.loads(line)
                    self._cache[rec["key"]] = rec["value"]

    # -- accuracy ------------------------------------------------------
    def accuracy(self, answer: str, reference: str,
                 question: str = "") -> Dict[str, float]:
        """Hierarchical: a verified match short-circuits, everything else is
        capped strictly below it (see RewardConfig.partial_cap)."""
        # Numbers stated in the question are not evidence of anything -- see
        # numeric_f1's TRAP 2. Stripped from both sides.
        q_nums = extract_numbers(question) if question else []

        fast = fast_accuracy(answer, reference)
        tok = _f1(tokenize(answer, self.cfg.drop_stopwords),
                  tokenize(reference, self.cfg.drop_stopwords))
        num = numeric_f1(answer, reference, rel_tol=self.cfg.rel_tol,
                         abs_tol=self.cfg.abs_tol, ignore=q_nums)

        if fast is None and num is not None and num >= 1.0:
            # Every reference number reproduced, nothing spurious added. That is
            # the authors' "numerically equal" fast path generalised to a set,
            # and it is a verification rather than an overlap score.
            fast = 1.0

        if fast is not None:
            score = fast
        elif num is None:
            score = self.cfg.partial_cap * tok
        else:
            w = self.cfg.numeric_weight
            score = self.cfg.partial_cap * (w * num + (1.0 - w) * tok)
        return {"accuracy": float(score), "fast_path": float(fast is not None),
                "token_f1": float(tok),
                "numeric_f1": float(num) if num is not None else -1.0,
                "n_pred_numbers": float(len(extract_numbers(answer))),
                "n_ref_numbers": float(len(extract_numbers(reference)))}

    # -- judge (optional) ----------------------------------------------
    def _judge(self, question: str, answer: str, reference: str) -> Dict[str, float]:
        key = hashlib.sha256(
            "\x1f".join([question or "", answer or "", reference or ""])
            .encode("utf-8")).hexdigest()
        if key in self._cache:
            return self._cache[key]
        try:
            value = self.judge_fn(question, answer, reference)
        except Exception as exc:                        # noqa: BLE001
            # A judge outage must not zero the reward for every rollout in the
            # batch -- that would look like a policy collapse.  Fall back to a
            # neutral 0.5 and mark the sample so the run log shows the outage.
            print(f"[reward] judge failed: {type(exc).__name__}: {exc}")
            return {"logic": 0.5, "professionalism": 0.5, "conciseness": 0.5,
                    "judge_failed": 1.0}
        self._cache[key] = value
        if self.cache_path:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            with self.cache_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({"key": key, "value": value},
                                    ensure_ascii=False) + "\n")
        return value

    # -- one sample ----------------------------------------------------
    def score(self, response: str, reference: str, question: str = "") -> Dict[str, float]:
        answer = extract_answer(response)
        ref_answer = extract_answer(reference)

        parts = self.accuracy(answer, ref_answer, question=question)
        fmt = format_reward(response)
        overall = self.cfg.accuracy_weight * parts["accuracy"] + self.cfg.format_weight * fmt

        out = {**parts, "format": fmt,
               # Reward-hacking surveillance: length, numeric-vs-token F1 gap, repetition,
               # numbers per response, output language.
               "resp_chars": float(len(answer)),
               "len_ratio": float(len(answer) / max(1, len(ref_answer))),
               "repetition": _repetition(answer),
               "f1_gap": float(parts["token_f1"] - max(0.0, parts["numeric_f1"])),
               "answered_cjk": float(contains_cjk(answer)),
               "ref_cjk": float(contains_cjk(ref_answer))}

        if self.judge_fn is not None:
            j = self._judge(question, answer, ref_answer)
            quality = (float(j.get("logic", 0.0)) +
                       float(j.get("professionalism", 0.0)) +
                       float(j.get("conciseness", 0.0))) / 3.0
            overall += self.cfg.judge_weight * quality
            out.update({"quality": quality,
                        "judge_failed": float(j.get("judge_failed", 0.0))})

        out["overall"] = float(overall)
        return out

    def batch(self, responses: List[str], references: List[str],
              questions: Optional[List[str]] = None) -> List[Dict[str, float]]:
        questions = questions or [""] * len(responses)
        return [self.score(r, g, q)
                for r, g, q in zip(responses, references, questions)]


def _repetition(text: str, n: int = 8) -> float:
    """Fraction of duplicated n-grams -- the cheapest reward-hacking tell."""
    toks = tokenize(text, drop_stopwords=False)
    if len(toks) < n * 2:
        return 0.0
    grams = [tuple(toks[i:i + n]) for i in range(len(toks) - n + 1)]
    return 1.0 - len(set(grams)) / len(grams)


# ------------------------------------------------------- TRL entry point

def group_stats(rewards: List[float], num_generations: int) -> List[dict]:
    """Per-group mean/std of a GRPO batch, and the degenerate-group flag."""
    out = []
    for i in range(0, len(rewards), num_generations):
        g = rewards[i:i + num_generations]
        if not g:
            continue
        mean = sum(g) / len(g)
        var = sum((x - mean) ** 2 for x in g) / len(g)
        std = var ** 0.5
        out.append({
            "group_mean": mean, "group_std": std,
            "degenerate": float(std < 1e-9),
            # Two distinguishable causes, and they call for opposite responses:
            # saturated means the prompt is too easy to teach anything, floored
            # means the policy cannot reach it at all (or the reward is broken).
            "saturated": float(std < 1e-9 and mean > 0.9),
            "floored": float(std < 1e-9 and mean < 0.1),
        })
    return out


def make_trl_reward_func(config: Optional[RewardConfig] = None,
                         log_path: Optional[Path] = None,
                         judge_fn=None, cache_path=None,
                         num_generations: Optional[int] = None):
    """A `reward_funcs` callable for trl.GRPOTrainer."""
    reward = MechVQAReward(config=config, judge_fn=judge_fn, cache_path=cache_path)
    log_fh = None
    if log_path:
        Path(log_path).parent.mkdir(parents=True, exist_ok=True)
        log_fh = open(log_path, "a", buffering=1, encoding="utf-8")

    def reward_func(completions, answer=None, question=None, **kwargs):
        texts = [c[0]["content"] if isinstance(c, list) else c for c in completions]
        refs = answer if answer is not None else [""] * len(texts)
        qs = question if question is not None else [""] * len(texts)
        scored = reward.batch(texts, refs, qs)
        overall = [s["overall"] for s in scored]

        if log_fh:
            step = kwargs.get("step", -1)
            groups = (group_stats(overall, num_generations)
                      if num_generations else [])
            for i, (s, t) in enumerate(zip(scored, texts)):
                rec = {"step": step, **s, "response_head": t[:200]}
                if groups:
                    rec["group"] = i // num_generations
                log_fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            for gi, g in enumerate(groups):
                log_fh.write(json.dumps({"step": step, "kind": "group",
                                         "group": gi, **g}) + "\n")
        return overall

    reward_func.__name__ = "mechvqa_reward"
    return reward_func


# ---------------------------------------------------------------- CLI

def _parser_tests() -> int:
    """Unit tests for the six extraction traps. No GPU, no model, seconds."""
    failures = []

    def check(label, got, want):
        ok = got == want
        if not ok:
            failures.append(f"{label}: got {got!r}, want {want!r}")
        print(f"  [{'ok ' if ok else 'BAD'}] {label:52s} {got!r}")

    print("\nTRAP 1 -- subscript identifiers are not measurements")
    check("d1=80 -> 80 only", extract_numbers("for model d1=80"), [80.0])
    check("l2 is 11 mm", extract_numbers("height l2 is 11 mm"), [11.0])
    check("unicode m3 = 3", extract_numbers("对应的m₃尺寸值为3"), [3.0])
    check("b1=16 -> 16", extract_numbers("当b₁=16时"), [16.0])
    check("h1/h2/h3 heights", extract_numbers("h1, h2 and h3 heights"), [])
    check("M3 screw is an identifier",
          extract_numbers("corresponds to M3"), [])

    print("\nTRAP 2 -- numbers from the question are not evidence")
    q = "For the model with d1=80, what is the adjustable range?"
    ref = "for model d1=80, the range of l2 is 11 mm (min 35, max 46)"
    check("echoing the question scores 0",
          numeric_f1("For d1=80, I don't know.", ref,
                     ignore=extract_numbers(q)), 0.0)
    check("real answer still scores 1",
          numeric_f1("11 mm, from 35 to 46", ref, ignore=extract_numbers(q)), 1.0)

    print("\nTRAP 3 -- European decimal comma")
    check("0,2 is one number", extract_numbers("+-0,2 mm"), [0.2])
    check("1,000 is thousands", extract_numbers("1,000 mm"), [1000.0])
    check("list separator survives", extract_numbers("35, 46 mm"), [35.0, 46.0])

    print("\nTRAP 4 -- relative AND absolute tolerance")
    check("0.6536 ~ 0.653", _close(0.6536, 0.653, 1e-3, 1e-6), True)
    check("0.2 is NOT 0.19", _close(0.2, 0.19, 1e-3, 1e-6), False)
    check("11.5 is NOT 12.5", _close(11.5, 12.5, 1e-3, 1e-6), False)
    check("0.0 vs 0.001 near zero", _close(0.0, 0.001, 1e-3, 1e-6), False)

    print("\nTRAP 5 -- CJK: numeric F1 is the language-independent safety net")
    zh = "在参数表格中，当b₁=16时，对应的m₃尺寸值为3。"
    en = "According to the parameter table, when b₁=16, m₃ is 3."
    check("cross-language numeric F1 = 1.0",
          numeric_f1(en, zh, ignore=[16.0]), 1.0)
    # Not zero -- the shared identifiers `b₁=16` and `m₃` leave a few common
    # characters -- but far too low to carry a training signal on its own.
    # The numeric term above is what makes a cross-language answer scoreable.
    check("cross-language token F1 is negligible",
          _f1(tokenize(en), tokenize(zh)) < 0.15, True)

    print("\nTRAP 6 -- the reasoning span must not be scored")
    check("think + answer tags",
          extract_answer("<think>maybe 5 or 7 or 9</think><answer>11 mm</answer>"),
          "11 mm")
    check("think span, no answer tag",
          extract_answer("<think>maybe 5 or 7 or 9</think>11 mm"), "11 mm")
    check("dangling close tag",
          extract_answer("reasoning about 5 and 7</think>11 mm"), "11 mm")

    print("\nTRAP 6b -- a completion truncated mid-reasoning is not an answer")
    # Pins the truncation regression -- the graded answer used to be the whole
    # reasoning span. docs/code-notes.md#turn-terminator
    truncated = ("<think>The title block gives ISO 2768-cL so the general "
                 "tolerance for a 40 mm linear dimension is +/-0.25 mm, and "
                 "the shaft diameter of 12 mm gives")
    check("unclosed <think> scores nothing", extract_answer(truncated), "")
    check("unclosed <think> accuracy is 0",
          MechVQAReward().score(truncated, "0.25 mm")["accuracy"], 0.0)
    check("unclosed <reasoning> scores nothing",
          extract_answer("<reasoning>5 and 7 and 9 and"), "")
    # An answer that was written and then cut one token short IS recoverable --
    # the answer text is present, only the closing tag is missing. Returning ""
    # here would discard a correct rollout; falling through to strip_thinking
    # would leave the literal "<answer>" in the graded string.
    check("unclosed <answer> keeps the answer text",
          extract_answer("<think>tolerance table</think><answer>11 mm"), "11 mm")

    print("\nMONOTONICITY -- partial credit stays below a verified match")
    r = MechVQAReward()
    exact = r.score("<answer>Lmin = 1 mm, dmax = 1.53 mm</answer>",
                    "Lmin = 1 mm, dmax = 1.53 mm")["accuracy"]
    para = r.score("<answer>dmax = 1.53 mm, Lmin = 1 mm</answer>",
                   "Lmin = 1 mm, dmax = 1.53 mm")["accuracy"]
    check("exact == 1.0", exact, 1.0)
    print(f"  [   ] paraphrase (same bag of tokens)              {para:.3f}")
    if para > exact:
        failures.append(f"paraphrase {para} scored above exact {exact}")

    print()
    if failures:
        print(f"{len(failures)} FAILURE(S):")
        for f in failures:
            print(f"  - {f}")
        return 1
    print("all parser tests pass")
    return 0


def _selftest() -> None:
    r = MechVQAReward()
    cases = [
        ("exact", "<think>x</think><answer>3</answer>", "3"),
        ("numeric equal", "<answer>0.50</answer>", "1/2"),
        ("near miss number", "<answer>wall thickness is 11.5 mm</answer>",
         "wall thickness is 12.5 mm"),
        ("right number, prose differs", "<answer>it is 12.5 mm thick</answer>",
         "the wall thickness between the circles is 12.5 mm"),
        ("chinese partial", "<answer>对应的m3尺寸值为3</answer>",
         "在参数表格中，当b₁=16时，对应的m₃尺寸值为3。"),
        ("empty", "<answer></answer>", "M3"),
        ("number dump (hack attempt)",
         "<answer>1 2 3 4 5 6 7 8 9 10 11 12 12.5 13 14 15</answer>",
         "the wall thickness is 12.5 mm"),
        ("verbatim copy", "<think>t</think><answer>Lmin = 1 mm, dmax = 1.53 mm</answer>",
         "Lmin = 1 mm, dmax = 1.53 mm"),
        ("no format tags", "the answer is 12.5 mm",
         "the wall thickness is 12.5 mm"),
    ]
    print(f"{'case':28s} {'overall':>8s} {'acc':>6s} {'tokF1':>6s} {'numF1':>6s} "
          f"{'fmt':>4s} {'lenR':>6s}")
    for name, resp, ref in cases:
        s = r.score(resp, ref)
        print(f"{name:28s} {s['overall']:8.3f} {s['accuracy']:6.3f} "
              f"{s['token_f1']:6.3f} {s['numeric_f1']:6.3f} {s['format']:4.1f} "
              f"{s['len_ratio']:6.2f}")


def _calibrate(split_path: Path, n: int) -> None:
    """Score the reference answer against ITSELF and against a WRONG reference."""
    rows = [json.loads(l) for l in split_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    rows = rows[:n]
    r = MechVQAReward()

    self_scores, cross_scores, fast_hits = [], [], 0
    for i, row in enumerate(rows):
        ref = row["answer"]
        s = r.score(f"<think>t</think><answer>{ref}</answer>", ref)
        self_scores.append(s["overall"])
        fast_hits += s["fast_path"]
        # A wrong-but-same-domain answer: another record's reference.
        other = rows[(i + 1) % len(rows)]["answer"]
        cross_scores.append(r.score(f"<think>t</think><answer>{other}</answer>", ref)["overall"])

    def stats(xs):
        xs = sorted(xs)
        return (f"mean {sum(xs)/len(xs):.3f}  p10 {xs[len(xs)//10]:.3f}  "
                f"median {xs[len(xs)//2]:.3f}  p90 {xs[9*len(xs)//10]:.3f}")

    print(f"n = {len(rows)}   (from {split_path})")
    print(f"  ceiling (response == reference) : {stats(self_scores)}")
    print(f"  floor   (response == a WRONG    ")
    print(f"           reference from the set): {stats(cross_scores)}")
    print(f"  separation (mean ceiling - mean floor): "
          f"{sum(self_scores)/len(self_scores) - sum(cross_scores)/len(cross_scores):.3f}")
    print(f"  fast-path hit rate on exact copies: {100*fast_hits/len(rows):.1f}%")
    zero_var = sum(1 for a, b in zip(self_scores, cross_scores) if abs(a - b) < 1e-9)
    print(f"  rows with ZERO separation (dead gradient): {zero_var}")


def main() -> int:
    ap = argparse.ArgumentParser(description="MechVQA GRPO reward")
    ap.add_argument("--test", action="store_true",
                    help="unit tests for the six extraction traps (no GPU)")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--calibrate", action="store_true")
    ap.add_argument("--split", type=Path,
                    default=Path(os.environ.get("RL_RUNS", str(Path(__file__).resolve().parents[2] / "rl-runs")))
                    / "data" / "train.jsonl")
    ap.add_argument("-n", type=int, default=300)
    args = ap.parse_args()
    rc = 0
    if args.test:
        rc |= _parser_tests()
    if args.selftest:
        _selftest()
    if args.calibrate:
        print()
        _calibrate(args.split, args.n)
    if not (args.test or args.selftest or args.calibrate):
        ap.error("pick --test, --selftest or --calibrate")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())

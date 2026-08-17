"""Binary scoring, per the paper: correct or incorrect, no partial credit.

The paper verified its automatic scores "through manual review", which is
unreproducible by definition. `strict` and `lenient` bracket the range a human
reviewer would land inside; the gap between them is the size of that judgement
call. `paper` is the literal rule that reproduces the paper's own t031/t033
counts -- docs/code-notes.md#match-modes.
"""
import re
import unicodedata
from dataclasses import dataclass
from typing import Dict, List, Optional

# The paper's prompt tells the model to emit this when unsure.
UNSURE = "???"

# Reasoning models put the answer AFTER </think>; the opening tag comes from the
# chat template and is already sliced off. A no-op for non-reasoning models.
_THINK_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


def strip_reasoning(response: Optional[str]) -> Optional[str]:
    """Drop any <think> span, so a letter mentioned mid-reasoning ("probably B,
    but...") is not scored as the answer."""
    if response is None:
        return None
    text = _THINK_BLOCK.sub("", response)
    lower = text.lower()
    if "</think>" in lower:                      # dangling close: answer follows
        text = text[lower.rfind("</think>") + len("</think>"):]
    return text.strip()


def _norm(text: str) -> str:
    """Case, whitespace and unicode punctuation folding. Used by both modes."""
    text = unicodedata.normalize("NFKC", text).strip().lower()
    text = text.replace("–", "-").replace("—", "-").replace("−", "-")
    return re.sub(r"\s+", " ", text)


def _alnum(text: str) -> str:
    """Drop everything that is not a letter or digit -- collapses "AISI 1020",
    "AISI-1020" and "aisi1020", which the paper never disambiguates."""
    return re.sub(r"[^a-z0-9]", "", _norm(text))


def extract_choices(response: str) -> Optional[str]:
    """Pull the option letter(s) out of a free-form response.
    docs/code-notes.md#prompt-multi-answer"""
    if response is None:
        return None
    text = response.strip()
    if not text or UNSURE in text:
        return None

    # Explicit multi-answer: "A,C" / "A, C" / "A and C" / "A;C"
    m = re.fullmatch(r"[^A-Za-z]*([A-Ja-j](?:\s*[,;/&]\s*|\s+and\s+)[A-Ja-j]"
                     r"(?:(?:\s*[,;/&]\s*|\s+and\s+)[A-Ja-j])*)[^A-Za-z]*",
                     text, re.I)
    if m:
        # Split on separators -- regexing letters out of the span would yield
        # the 'd' of "and".
        parts = re.split(r"\s*[,;/&]\s*|\s+and\s+", m.group(1), flags=re.I)
        letters = sorted({p.strip().upper() for p in parts if p.strip()})
        return ",".join(letters)

    single = _extract_single(text)
    return single


def _extract_single(text: str) -> Optional[str]:
    """One option letter out of a free-form response ("B", "**B**", "Answer: B",
    "B: Turning."). Unresolvable counts as wrong."""
    # A bare letter, optionally wrapped in punctuation or markdown emphasis.
    m = re.fullmatch(r"[^A-Za-z]*([A-Ja-j])[^A-Za-z]*", text)
    if m:
        return m.group(1).upper()

    # "Answer: B", "The answer is B", "Option B"
    m = re.search(r"\b(?:answer|option|choice)\b\W{0,4}([A-Ja-j])\b", text, re.I)
    if m:
        return m.group(1).upper()

    # Leading "B:" or "B." or "B)" -- the model echoing the option it picked.
    m = re.match(r"\W{0,4}([A-Ja-j])\s*[:.)\]]", text)
    if m:
        return m.group(1).upper()

    return None


@dataclass
class Verdict:
    correct: bool
    parsed: Optional[str]
    unsure: bool


def _canonical_gold(gold: str) -> str:
    """Golds are stored as "A", "A,C", "A,D,E" -- canonicalise for comparison."""
    return ",".join(sorted({c.upper() for c in re.findall(r"[A-Ja-j]", gold or "")}))


def score_choice(response: str, gold: str) -> Verdict:
    unsure = response is not None and UNSURE in response
    parsed = extract_choices(response)
    return Verdict(parsed is not None and parsed == _canonical_gold(gold),
                   parsed, unsure)


def score_matching(response: str, gold: str, mode: str = "lenient") -> Verdict:
    """Free-string answers (t031 material, t033 tolerance schema).
    docs/code-notes.md#match-modes"""
    if response is None:
        return Verdict(False, None, False)
    unsure = UNSURE in response
    if unsure:
        return Verdict(False, None, True)

    if mode == "strict":
        ok = _norm(response) == _norm(gold)
    elif mode == "lenient":
        r, g = _alnum(response), _alnum(gold)
        ok = bool(g) and (r == g or g in r)
    elif mode == "paper":
        ok = response.strip() == gold.strip()
    else:
        raise ValueError(f"unknown match mode {mode!r}")
    return Verdict(ok, response.strip(), unsure)


def score_row(response: str, eval_type: str, gold: str,
              match_mode: str = "paper") -> Verdict:
    answer = strip_reasoning(response)
    if eval_type == "choice":
        # match_mode is a knob on score_matching only, so a "paper" run only
        # changes t031/t033.
        return score_choice(answer, gold)
    if eval_type == "matching":
        return score_matching(answer, gold, mode=match_mode)
    raise ValueError(f"unknown eval_type {eval_type!r}")


def aggregate(records: List[Dict]) -> Dict[str, Dict]:
    """Per-task, per-type and overall accuracy from the stored records."""
    from collections import defaultdict

    def block(rows):
        n = len(rows)
        if not n:
            return {}
        return {
            "n": n,
            "acc": 100.0 * sum(r["correct"] for r in rows) / n,
            "unsure": 100.0 * sum(r["unsure"] for r in rows) / n,
            "unparsed": 100.0 * sum(
                r.get("parsed") is None and not r["unsure"] for r in rows) / n,
        }

    by_task, by_type = defaultdict(list), defaultdict(list)
    for r in records:
        by_task[r["task_id"]].append(r)
        by_type[r["task_type"]].append(r)

    return {
        "overall": block(records),
        "by_task": {k: block(v) for k, v in sorted(by_task.items())},
        "by_type": {k: block(v) for k, v in sorted(by_type.items())},
    }

"""Arm C1 -- extended answer normalisation, applied at SCORING time only.

    from rl.norm import score_row_c1

rl-experiment.md section 2.4: a large share of Gemma's t033 misses are a
"""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from techmb import scoring  # noqa: E402

# ---------------------------------------------------------------- LaTeX

# Order matters: \text{...} and \frac{...}{...} must be unwrapped BEFORE the
# generic "drop any \command" rule, or their braces survive without the command
# and turn "mm" into "{ mm}".
_LATEX_SUBS = [
    # \text{ mm} / \mathrm{mm} / \mbox{mm}  ->  the content
    (re.compile(r"\\(?:text|mathrm|textrm|mbox|mathit|textit|bf|mathbf)\s*\{([^{}]*)\}"), r"\1"),
    # \frac{1}{2} -> 1/2.  Ratios are a real answer form in MechVQA's geometric
    # questions, so this must survive rather than be deleted.
    (re.compile(r"\\d?frac\s*\{([^{}]*)\}\s*\{([^{}]*)\}"), r"\1/\2"),
    (re.compile(r"\\pm\b"), "+-"),
    (re.compile(r"\\mp\b"), "-+"),
    (re.compile(r"\\times\b"), "x"),
    (re.compile(r"\\cdot\b"), "."),
    (re.compile(r"\\div\b"), "/"),
    (re.compile(r"\\approx\b"), "="),
    (re.compile(r"\^?\\circ\b"), "deg"),
    (re.compile(r"\\(?:le|leq)\b"), "<="),
    (re.compile(r"\\(?:ge|geq)\b"), ">="),
    (re.compile(r"\\(?:phi|varphi|Phi)\b"), "phi"),
    (re.compile(r"\\(?:mu)\b"), "u"),
    # Any command we did not name: drop the command, keep whatever followed.
    (re.compile(r"\\[a-zA-Z]+\s*"), ""),
    # Math mode delimiters and leftover grouping braces.
    (re.compile(r"\$+"), ""),
    (re.compile(r"[{}]"), ""),
    (re.compile(r"\\[\[\]()]"), ""),
]

# Unicode forms models emit instead of the LaTeX command.
_UNICODE_SUBS = [
    ("\u00b1", "+-"),   # ±
    ("\u2213", "-+"),   # ∓
    ("\u00d7", "x"),    # ×
    ("\u00b0", "deg"),  # °
    ("\u2205", "phi"),  # ∅  (drawings use it for diameter)
    ("\u2300", "phi"),  # ⌀
    ("\u2264", "<="),
    ("\u2265", ">="),
]

# A comma BETWEEN TWO DIGITS is a decimal separator (`0,2`).  A comma with a
# space after it is a list separator ("A, C") and must be left alone -- folding
# that one would corrupt the multi-answer choice golds that scoring.py parses.
_DECIMAL_COMMA = re.compile(r"(?<=\d),(?=\d)")


def normalize_latex(text: str) -> str:
    """Fold LaTeX markup, unicode operators and European decimals to plain ASCII."""
    if not text:
        return text
    for needle, repl in _UNICODE_SUBS:
        text = text.replace(needle, repl)
    for pattern, repl in _LATEX_SUBS:
        text = pattern.sub(repl, text)
    text = _DECIMAL_COMMA.sub(".", text)
    return re.sub(r"\s+", " ", text).strip()


# ---------------------------------------------------------------- scoring

def score_matching_c1(response: str, gold: str, mode: str = "lenient"):
    """techmb.scoring.score_matching with both sides LaTeX-normalised first."""
    if response is None:
        return scoring.Verdict(False, None, False)
    if scoring.UNSURE in response:
        return scoring.Verdict(False, None, True)
    return scoring.score_matching(normalize_latex(response),
                                  normalize_latex(gold), mode=mode)


def score_row_c1(response: str, eval_type: str, gold: str,
                 match_mode: str = "paper"):
    """Drop-in replacement for techmb.scoring.score_row for Arm C1."""
    if eval_type == "choice":
        return scoring.score_row(response, eval_type, gold, match_mode=match_mode)
    answer = scoring.strip_reasoning(response)
    return score_matching_c1(answer, gold, mode=match_mode)

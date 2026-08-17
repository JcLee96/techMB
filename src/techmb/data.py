"""TechMB benchmark data.

    from techmb.data import load_techmb
    rows = load_techmb()          # 947 rows, images decoded to PIL on demand

Two things about the released format: `image` is a base64 string (a 4678x3308
RGB JPEG), and `answer` means a letter for `choice` rows but the literal drawing
string for `matching` rows.
"""
import base64
import io
import pathlib
import re
from dataclasses import dataclass
from functools import lru_cache
from typing import Dict, List, Optional

from PIL import Image

DATASET_ID = "WSKL/techmb"
SPLIT = "test"

def cache_location() -> dict:
    """Where the dataset is cached, and whether that path survives a restart.

    RunPod wipes $HOME, so a cache under it re-downloads on every pod start.
    Anywhere else counts as persistent -- assuming /workspace here would fail
    the first command of a clone on any other machine.
    """
    import os
    from huggingface_hub.constants import HF_HOME

    home = pathlib.Path(os.path.expanduser("~")).resolve()
    try:
        under_home = pathlib.Path(HF_HOME).resolve().is_relative_to(home)
    except (OSError, ValueError):
        under_home = False
    hub = pathlib.Path(HF_HOME) / "hub" / f"datasets--{DATASET_ID.replace('/', '--')}"
    return {
        "HF_HOME": str(HF_HOME),
        "persists": not under_home,
        "downloaded": hub.is_dir(),
        "path": str(hub),
    }

# Paper Table 2. A silent change in the released dataset shows up as a mismatch
# instead of quietly shifting every reported number.
EXPECTED_COUNTS = {
    "t031": 180, "t033": 180, "t112": 178,
    "t214": 155, "t215": 105, "t311": 134, "t323": 15,
}

# Paper section 3.3. t900/t901 are the MechVQA-TB conversion's own ids and live
# here because this dict is the shared vocabulary. docs/code-notes.md#task-ids
TASK_TYPE = {
    "t031": "OCR", "t033": "OCR",
    "t112": "VU", "t214": "VU", "t215": "VU",
    "t311": "VR", "t323": "VR",
    "t900": "OCR", "t901": "VU",
}

# Options per multiple-choice task, read off the question text (the paper draws
# the random-guesser line but never prints the values).
NUM_CHOICES = {"t112": 8, "t214": 4, "t215": 5, "t311": 5, "t323": 10,
               "t901": 4}


def random_baseline(task_id: str) -> Optional[float]:
    n = NUM_CHOICES.get(task_id)
    return 100.0 / n if n else None


@dataclass
class Row:
    index: int
    task_id: str
    eval_type: str          # "choice" | "matching"
    drw_id: str
    drw_complexity: float
    question: str
    answer: str
    label_confidence: str   # "high" | "medium" | "low"
    _image_b64: str

    @property
    def task_type(self) -> str:
        return TASK_TYPE[self.task_id]

    def image(self) -> Image.Image:
        """Decode on demand -- 947 x 4678x3308 RGB does not fit in memory."""
        return Image.open(io.BytesIO(base64.b64decode(self._image_b64))).convert("RGB")


@lru_cache(maxsize=1)
def _raw():
    from datasets import load_dataset
    return load_dataset(DATASET_ID, split=SPLIT)


# The lone backslash before the FIRST option, e.g. "...drawing? \A: 0.01 mm."
_LONE_SEP = re.compile(r"\\(?=[A-Z]:\s)")


def unescape_question(q: str) -> str:
    r"""Turn the released TSV's escaped newlines back into real ones.
    docs/code-notes.md#dataset-escapes"""
    return _LONE_SEP.sub("\n", q.replace("\\n", "\n"))


def load_techmb(verify: bool = True, unescape: bool = True) -> List[Row]:
    """Load the benchmark, optionally checking it against the paper's Table 2.
    docs/code-notes.md#dataset-escapes"""
    ds = _raw()
    rows = [
        Row(index=r["index"], task_id=r["task_id"], eval_type=r["eval_type"],
            drw_id=r["drw_id"], drw_complexity=float(r["drw_complexity"]),
            question=unescape_question(r["question"]) if unescape else r["question"],
            answer=(unescape_question(r["answer"]).strip() if unescape
                    else r["answer"]),
            label_confidence=r["label_confidence"], _image_b64=r["image"])
        for r in ds
    ]

    if verify:
        from collections import Counter
        got = Counter(r.task_id for r in rows)
        if dict(got) != EXPECTED_COUNTS:
            raise RuntimeError(
                f"dataset does not match the paper's Table 2.\n"
                f"  expected {EXPECTED_COUNTS}\n  got      {dict(got)}")
    return rows


def prompt_digest(rows: List[Row], unescape: bool) -> str:
    """SHA-256 over what decides the question and its scoring: the template, the
    answer-format strings, and per row index/task_id/eval_type/question/answer."""
    import hashlib

    from . import prompts   # local: prompts imports nothing from data

    h = hashlib.sha256()
    h.update(prompts.SYSTEM_PROMPT.encode())
    h.update(f"unescape={unescape}".encode())
    for k in sorted(prompts.ANSWER_FORMAT):
        h.update(f"{k}={prompts.ANSWER_FORMAT[k]}".encode())
    for r in sorted(rows, key=lambda x: x.index):
        for f in (r.index, r.task_id, r.eval_type, r.question, r.answer):
            h.update(repr(f).encode())
    return h.hexdigest()


def describe(rows: List[Row]) -> str:
    from collections import Counter
    by_type = Counter(r.task_type for r in rows)
    by_eval = Counter(r.eval_type for r in rows)
    total = len(rows)
    parts = [f"{total} rows, {len({r.drw_id for r in rows})} drawings"]
    parts.append("  " + "  ".join(
        f"{k} {v} ({100*v/total:.0f}%)" for k, v in sorted(by_type.items())))
    parts.append("  " + "  ".join(f"{k} {v}" for k, v in sorted(by_eval.items())))
    return "\n".join(parts)

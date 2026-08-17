"""Turn results/*.json into a comparison table.

    python -m techmb.report
    python -m techmb.report --markdown > RESULTS.md

The paper publishes no numeric results table -- per-model accuracy appears only
"""
import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Dict, List

from . import data
from .models import ARM

TASK_ORDER = ["t031", "t033", "t112", "t214", "t215", "t311", "t323"]
ARM_ORDER = ["reproduction", "scale"]

# The six tasks Figure 3 actually plots -- no t215 subplot exists (see
# paper_fig3 below and docs/protocol.md H-1).
FIG3_TASKS = ["t031", "t033", "t112", "t214", "t311", "t323"]


def _load(results_dir: Path) -> Dict[str, dict]:
    out = {}
    for path in sorted(results_dir.glob("*.json")):
        blob = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(blob, dict) and "model" in blob and "summary" in blob:
            out[blob["model"]] = blob
    return out


def _cell(value, width=6, suffix="") -> str:
    return f"{value:{width}.1f}{suffix}" if isinstance(value, (int, float)) else "   -- "


def per_task(res: Dict[str, dict], markdown: bool) -> List[str]:
    lines = ["## Accuracy per question", ""]
    head = ["model", "arm"] + [f"{t}<br>{data.TASK_TYPE[t]}" for t in TASK_ORDER] + ["all"]
    if markdown:
        lines += ["| " + " | ".join(head) + " |",
                  "|" + "---|" * len(head)]
    else:
        lines.append(f"{'model':16s} {'arm':12s} " +
                     " ".join(f"{t:>7s}" for t in TASK_ORDER) + f" {'all':>7s}")

    for arm in ARM_ORDER:
        for name, blob in res.items():
            if ARM.get(name) != arm:
                continue
            by_task = blob["summary"]["by_task"]
            cells = [_cell(by_task.get(t, {}).get("acc")) for t in TASK_ORDER]
            overall = _cell(blob["summary"]["overall"]["acc"])
            if markdown:
                lines.append("| " + " | ".join(
                    [name, arm] + [c.strip() for c in cells] + [f"**{overall.strip()}**"]) + " |")
            else:
                lines.append(f"{name:16s} {arm:12s} " + " ".join(cells) + f" {overall}")

    # Random baseline is the row the paper's Figure 3 draws as a dashed line.
    base = [data.random_baseline(t) for t in TASK_ORDER]
    cells = [_cell(b) if b else "   -- " for b in base]
    if markdown:
        lines.append("| *random* | | " + " | ".join(c.strip() for c in cells) + " | |")
    else:
        lines.append(f"{'random':16s} {'':12s} " + " ".join(cells))
    return lines + [""]


def per_type(res: Dict[str, dict], markdown: bool) -> List[str]:
    """OCR / VU / VR. This is what the paper's conclusions are stated over."""
    lines = ["## Accuracy per task type", "",
             "The paper's claim: models \"show potential for text extraction and",
             "interpretation of domain-specific terminology\" (OCR) but \"struggle with",
             "the reasoning about the manufacturing of the depicted parts\" (VR).",
             "That predicts OCR > VR.", ""]
    types = ["OCR", "VU", "VR"]
    if markdown:
        lines += ["| model | arm | " + " | ".join(types) + " | OCR-VR |",
                  "|" + "---|" * (len(types) + 3)]
    else:
        lines.append(f"{'model':16s} {'arm':12s} " +
                     " ".join(f"{t:>7s}" for t in types) + f" {'OCR-VR':>8s}")

    for arm in ARM_ORDER:
        for name, blob in res.items():
            if ARM.get(name) != arm:
                continue
            bt = blob["summary"]["by_type"]
            vals = [bt.get(t, {}).get("acc") for t in types]
            gap = (vals[0] - vals[2]) if all(isinstance(v, float) for v in (vals[0], vals[2])) else None
            cells = [_cell(v) for v in vals]
            gap_s = f"{gap:+7.1f}" if gap is not None else "     -- "
            if markdown:
                lines.append("| " + " | ".join(
                    [name, arm] + [c.strip() for c in cells] + [gap_s.strip()]) + " |")
            else:
                lines.append(f"{name:16s} {arm:12s} " + " ".join(cells) + f" {gap_s}")
    return lines + [""]


def _vu_fig3(by_task: Dict[str, dict]):
    """VU restricted to t112+t214 -- the two VU tasks Figure 3 actually plots.
    by_type["VU"] would pull t215 in too, which changes both the numerator and"""
    t112, t214 = by_task.get("t112"), by_task.get("t214")
    if not t112 or not t214:
        return None
    n = t112["n"] + t214["n"]
    return (t112["acc"] * t112["n"] + t214["acc"] * t214["n"]) / n if n else None


def paper_fig3(res: Dict[str, dict], markdown: bool) -> List[str]:
    """The subset of results comparable to the paper's Figure 3: only the six tasks
    it plots (t031/t033/t112/t214/t311/t323 -- t215 has no subplot), with VU"""
    lines = ["## Paper Figure 3 comparison (t215 excluded -- docs/protocol.md H-1)", ""]
    head = ["model", "arm"] + FIG3_TASKS + ["OCR", "VU(fig3)", "VR"]
    if markdown:
        lines += ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    else:
        lines.append(f"{'model':16s} {'arm':12s} " +
                     " ".join(f"{t:>7s}" for t in FIG3_TASKS) +
                     f" {'OCR':>7s} {'VU(fig3)':>9s} {'VR':>7s}")

    for arm in ARM_ORDER:
        for name, blob in res.items():
            if ARM.get(name) != arm:
                continue
            by_task = blob["summary"]["by_task"]
            by_type = blob["summary"]["by_type"]
            cells = [_cell(by_task.get(t, {}).get("acc")) for t in FIG3_TASKS]
            ocr = _cell(by_type.get("OCR", {}).get("acc"))
            vu = _cell(_vu_fig3(by_task))
            vr = _cell(by_type.get("VR", {}).get("acc"))
            if markdown:
                lines.append("| " + " | ".join(
                    [name, arm] + [c.strip() for c in cells] +
                    [ocr.strip(), vu.strip(), vr.strip()]) + " |")
            else:
                lines.append(f"{name:16s} {arm:12s} " + " ".join(cells) +
                             f" {ocr} {vu:>9s} {vr}")
    return lines + [""]


def _category(r: dict) -> str:
    """Which bucket a row falls in, from its stored per-row verdict."""
    if r["correct"]:
        return "correct"
    if r.get("unsure"):
        return "???"
    if r.get("parsed") is None:
        return "unparsed"
    return "wrong"


def type_breakdown(res: Dict[str, dict], markdown: bool) -> List[str]:
    """Per model, split each OCR/VU/VR type into correct vs the three ways of
    being wrong. This answers 'which of OCR/VU/VR got it wrong, and why' -- the
    per-type companion to the overall failure-modes table below."""
    lines = ["## Errors by task type (OCR / VU / VR)", "",
             "For each type: how many rows were correct, and of the wrong ones how",
             "many were `???` (opted out), `unparsed` (no answer recoverable), or",
             "`wrong` (an answer was parsed but disagrees with the gold).", ""]
    types = ["OCR", "VU", "VR"]
    cols = ["model", "type", "n", "correct", "wrong", "???", "unparsed", "wrong-ans"]
    if markdown:
        lines += ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    else:
        lines.append(f"{'model':16s} {'type':4s} {'n':>4s} {'corr':>5s} "
                     f"{'wrong':>5s} {'???':>4s} {'unpar':>5s} {'wrongA':>7s}")

    for arm in ARM_ORDER:
        for name, blob in res.items():
            if ARM.get(name) != arm:
                continue
            recs = blob.get("records", [])
            for t in types:
                rows = [r for r in recs if r["task_type"] == t]
                if not rows:
                    continue
                c = Counter(_category(r) for r in rows)
                n = len(rows)
                corr = c["correct"]
                wrong = n - corr
                if markdown:
                    lines.append(f"| {name} | {t} | {n} | {corr} | {wrong} | "
                                 f"{c['???']} | {c['unparsed']} | {c['wrong']} |")
                else:
                    lines.append(f"{name:16s} {t:4s} {n:4d} {corr:5d} {wrong:5d} "
                                 f"{c['???']:4d} {c['unparsed']:5d} {c['wrong']:7d}")
    return lines + [""]


def failure_modes(res: Dict[str, dict], markdown: bool) -> List[str]:
    """Why a model was wrong, not just that it was."""
    lines = ["## Failure modes", "",
             "`???` is the paper's own opt-out token: the prompt tells the model to",
             "return it when unsure. `unparsed` means no option letter could be",
             "recovered at all -- the paper's explanation for sub-random scores.", ""]
    if markdown:
        lines += ["| model | correct | ??? | unparsed |", "|---|---|---|---|"]
    else:
        lines.append(f"{'model':16s} {'correct':>8s} {'???':>8s} {'unparsed':>9s}")
    for arm in ARM_ORDER:
        for name, blob in res.items():
            if ARM.get(name) != arm:
                continue
            o = blob["summary"]["overall"]
            if markdown:
                lines.append(f"| {name} | {o['acc']:.1f}% | {o['unsure']:.1f}% | "
                             f"{o['unparsed']:.1f}% |")
            else:
                lines.append(f"{name:16s} {o['acc']:7.1f}% {o['unsure']:7.1f}% "
                             f"{o['unparsed']:8.1f}%")
    return lines + [""]


HEADER = """# TechMB reproduction results

Zero-shot evaluation on [WSKL/techmb](https://huggingface.co/datasets/WSKL/techmb)
(947 QA pairs, 180 technical drawings), following *TechMB: Exploring the
Potential of Vision Language Models for Interpreting Technical Drawings*
(Kunz et al., DFX2025, DOI 10.35199/dfx2025.19).

Generated by `python -m techmb.report`; every number is read from
`results/*.json`.

**There is no published numeric table to diff against.** The paper reports
per-model accuracy only in Figure 3, a bar chart whose legend the text does not
transcribe. The comparisons below are therefore against the paper's stated
findings and against the random baseline, not against published cells. See
[docs/protocol.md](docs/protocol.md) section 3 for the nine places the paper
leaves unspecified.
"""


def main() -> int:
    ap = argparse.ArgumentParser(description="Render the TechMB comparison")
    ap.add_argument("--results-dir", type=Path, default=Path("results"))
    ap.add_argument("--markdown", action="store_true")
    args = ap.parse_args()

    res = _load(args.results_dir)
    if not res:
        print(f"no results in {args.results_dir}. Run techmb.evaluate first.")
        return 1

    parts = []
    if args.markdown:
        parts.append(HEADER)
    parts.append(f"{len(res)} model(s): {', '.join(sorted(res))}\n")
    parts += ["\n".join(per_task(res, args.markdown)),
              "\n".join(per_type(res, args.markdown)),
              "\n".join(paper_fig3(res, args.markdown)),
              "\n".join(type_breakdown(res, args.markdown)),
              "\n".join(failure_modes(res, args.markdown))]
    print("\n".join(parts))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

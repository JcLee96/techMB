"""The paper's system prompt, plus the answer-format string it never printed."""
from typing import Dict

# Verbatim from the paper, section 4. Do not reflow -- the headings and blank
# lines are part of what the models were shown.
SYSTEM_PROMPT = """# **Context:**
You are an expert in analyzing technical drawings and manufacturing processes. Your task is to analyse technical drawings of components and answer different questions regarding the content and the validity of the depicted component.
# **Task**
Analyse the technical drawing provided and answer the following question for the drawing and the depicted part:
{question}
# **Response Format**
{answer_format}
If you are not absolutely certain about the correct answer, return instead ???.
Limit your answer strictly to the given format and do not give any additional explanations."""

# Ours, not the paper's (protocol gap 1). No letter exemplar: naming one biases
# the answers onto it -- measured, docs/code-notes.md#prompt-answer-format.
ANSWER_FORMAT: Dict[str, str] = {
    "choice": "Answer with a single capital letter of the correct option.",
    "matching": "Answer with the exact string as it appears in the drawing, nothing else.",
    "choice_multi": "Answer with the capital letter of the correct option. "
                    "If more than one option is correct, give all of their "
                    "letters separated by commas.",
}

# Only the tasks whose golds actually name several options; elsewhere the
# instruction invites hedging. docs/code-notes.md#prompt-multi-answer
MULTI_ANSWER_TASKS = frozenset({"t215", "t323"})


def build_prompt(question: str, eval_type: str,
                 answer_format: Dict[str, str] = None,
                 task_id: str = None) -> str:
    """Fill the paper's template for one row.

    `task_id` is optional: without it, choice rows keep the single-answer format.
    """
    key = eval_type
    if eval_type == "choice" and task_id in MULTI_ANSWER_TASKS:
        key = "choice_multi"
    fmt = (answer_format or ANSWER_FORMAT)[key]
    return SYSTEM_PROMPT.format(question=question, answer_format=fmt)

"""Stop a GRPO run when the answer distribution collapses, not at a fixed step.

    trainer.add_callback(CollapseGuard(warn_only=False))

Watches the SPREAD, not the mean: the advantage is (r - mean)/std, so std -> 0

docs/code-notes.md#collapse-guard
"""
from collections import deque
from typing import Optional

try:                                            # transformers is a heavy import
    from transformers import TrainerCallback    # and this module is also
except Exception:                               # imported by tests/tools
    TrainerCallback = object                    # noqa: N816


class CollapseGuard(TrainerCallback):
    """Halt training when the reward spread collapses."""

    def __init__(self,
                 baseline_from: int = 50,
                 baseline_to: int = 150,
                 window: int = 100,
                 patience: int = 50,
                 zero_std_stop: float = 0.40,
                 # 0.60, not 0.50: replayed over the Qwen3.5-4B curve, 0.50/0.55 never sustain
                 # a stop; 0.60 first stops at step 898. docs/code-notes.md#collapse-guard
                 std_ratio_stop: float = 0.60,
                 min_step: int = 200,
                 warn_only: bool = False,
                 log_path: Optional[str] = None):
        self.baseline_from = baseline_from
        self.baseline_to = baseline_to
        self.window = window
        self.patience = patience
        self.zero_std_stop = zero_std_stop
        self.std_ratio_stop = std_ratio_stop
        self.min_step = min_step
        self.warn_only = warn_only
        self.log_path = log_path

        self._base_std: list = []
        self._base_zero: list = []
        self._std = deque(maxlen=window)
        self._zero = deque(maxlen=window)
        self._breach = 0
        self._warned = False
        self.triggered_at: Optional[int] = None
        self.reason: Optional[str] = None

    # -- helpers -------------------------------------------------------
    @staticmethod
    def _mean(xs):
        xs = [x for x in xs if x is not None]
        return sum(xs) / len(xs) if xs else None

    def _emit(self, msg: str) -> None:
        print(msg, flush=True)
        if self.log_path:
            try:
                with open(self.log_path, "a", encoding="utf-8") as fh:
                    fh.write(msg + "\n")
            except OSError:
                pass

    # -- callback ------------------------------------------------------
    def on_log(self, args, state, control, logs=None, **kwargs):   # noqa: D102
        if not logs or self.triggered_at is not None:
            return control
        std = logs.get("reward_std")
        zero = logs.get("frac_reward_zero_std")
        if std is None and zero is None:
            return control                      # not a GRPO training log line

        step = int(getattr(state, "global_step", 0) or 0)

        # Baseline: what this run's healthy spread looks like. Taken after
        # warmup so the LR ramp is not in it, and never re-estimated -- a
        # baseline that drifts with the policy cannot detect the policy drifting.
        if self.baseline_from <= step <= self.baseline_to:
            if std is not None:
                self._base_std.append(float(std))
            if zero is not None:
                self._base_zero.append(float(zero))

        if std is not None:
            self._std.append(float(std))
        if zero is not None:
            self._zero.append(float(zero))

        if step < self.min_step or len(self._std) < self.window:
            return control
        base_std = self._mean(self._base_std)
        if not base_std:
            return control

        cur_std = self._mean(self._std)
        cur_zero = self._mean(self._zero) or 0.0
        std_ratio = cur_std / base_std if cur_std is not None else 1.0

        hit = []
        if cur_zero >= self.zero_std_stop:
            hit.append(f"frac_reward_zero_std {cur_zero:.3f} >= {self.zero_std_stop}")
        if std_ratio <= self.std_ratio_stop:
            hit.append(f"reward_std {cur_std:.4f} = {std_ratio:.2f}x baseline "
                       f"{base_std:.4f} <= {self.std_ratio_stop}")

        if hit:
            self._breach += 1
        else:
            self._breach = 0
            # Halfway to either threshold: say so once, so a run that is
            # drifting is visible in the log before it is stopped.
            halfway = (cur_zero >= self.zero_std_stop / 2
                       or std_ratio <= (1 + self.std_ratio_stop) / 2)
            if halfway and not self._warned:
                self._warned = True
                self._emit(
                    f"[collapse-guard] step {step}: spread is narrowing -- "
                    f"reward_std {cur_std:.4f} ({std_ratio:.2f}x baseline), "
                    f"frac_reward_zero_std {cur_zero:.3f}. Watching; will stop at "
                    f"{self.std_ratio_stop:.2f}x or {self.zero_std_stop:.2f}.")
            return control

        if self._breach < self.patience:
            return control

        self.triggered_at = step
        self.reason = "; ".join(hit)
        verb = "WOULD STOP (warn_only)" if self.warn_only else "STOPPING"
        self._emit(
            f"\n[collapse-guard] {verb} at step {step}\n"
            f"  {self.reason}\n"
            f"  sustained for {self.patience} logged steps over a {self.window}-step window.\n"
            f"  The advantage GRPO normalises within each group is "
            f"(r_i - mean)/(std + eps), so a collapsing spread is a vanishing\n"
            f"  gradient -- and the Qwen3.5-4B run showed the cost lands on answer\n"
            f"  DIVERSITY at evaluation time (TechMB t323 went to one letter for\n"
            f"  all 15 rows) rather than on the training reward, which stayed flat.\n")
        if not self.warn_only:
            control.should_training_stop = True
        return control

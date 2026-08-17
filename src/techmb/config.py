"""YAML config + CLI override, shared by the entry points at the repo root.

    cfg = load("config/evaluate.yaml")
    cfg = apply_overrides(cfg, args, ["model", "backend", "limit"])

Precedence is: CLI flag > YAML file > the entry point's own default. A flag left
"""
import pathlib
from typing import Any, Dict, Iterable, Optional

import yaml

REPO = pathlib.Path(__file__).resolve().parents[2]


def workspace_root() -> pathlib.Path:
    """Where the sibling data directories live. Derived from the repo location so
    a clone anywhere works; TECHMB_WORKSPACE overrides."""
    import os
    return pathlib.Path(os.environ.get("TECHMB_WORKSPACE", REPO.parent))


def rl_runs() -> pathlib.Path:
    import os
    return pathlib.Path(os.environ.get("RL_RUNS", workspace_root() / "rl-runs"))


def load(path: Optional[str]) -> Dict[str, Any]:
    """Read a YAML config. A missing --config is not an error: the entry points
    all carry the same defaults, so running without a config still works."""
    if not path:
        return {}
    p = pathlib.Path(path)
    if not p.is_absolute():
        p = REPO / p
    if not p.exists():
        raise SystemExit(f"config not found: {p}")
    loaded = yaml.safe_load(p.read_text(encoding="utf-8"))
    if loaded is None:            # an empty file is an empty config, not None
        return {}
    if not isinstance(loaded, dict):
        raise SystemExit(f"config must be a mapping, got {type(loaded).__name__}: {p}")
    return loaded


def apply_overrides(cfg: Dict[str, Any], args, keys: Iterable[str]) -> Dict[str, Any]:
    """Overlay the argparse namespace onto the config, skipping unset flags."""
    out = dict(cfg)
    for key in keys:
        value = getattr(args, key, None)
        if value is not None:
            out[key] = value
    return out


def require(cfg: Dict[str, Any], key: str, entry: str) -> Any:
    """Fetch a key that the run cannot proceed without, and say where to set it."""
    if cfg.get(key) is None:
        raise SystemExit(
            f"'{key}' is not set. Pass --{key.replace('_', '-')} or set it in the "
            f"config for {entry}.")
    return cfg[key]

#!/usr/bin/env bash
# RL experiment environment. SOURCE this, do not execute it:
#
#     source rl/env.sh          # evaluation venv (torch 2.8, frozen)
#     source rl/env.sh rl       # training venv   (torch 2.11, vLLM)
#
# Two venvs on purpose, and venv location is a performance decision on this
# network volume: docs/code-notes.md#two-venvs

# Accept only the two literal selectors: a SOURCED script sees the CALLER'S
# positional parameters, so `$1` may be some unrelated flag.
_pick_venv() {   # $1 = suffix ("" for eval, "-rl" for training)
  local s="$1" c
  for c in "/opt/venv${s}" "/root/local/venv${s}" "/workspace/venv${s}"; do
    [ -x "$c/bin/python" ] && { echo "$c"; return; }
  done
  echo "/workspace/venv${s}"
}

case "${1:-}" in
  rl)   _venv="${RL_VENV:-$(_pick_venv -rl)}"; _is_rl=1 ;;
  *)    _venv="${RL_VENV_EVAL:-$(_pick_venv '')}"; _is_rl=0 ;;
esac
export PATH="$_venv/bin:$PATH"
export VIRTUAL_ENV="$_venv"
[ -n "${RL_ENV_QUIET:-}" ] || echo "[env] venv: $_venv"
unset _venv

# CUDA forward compatibility, TRAINING VENV ONLY. venv-rl's torch is cu130 and
# needs an R580 driver; cuda-compat-13-0 supplies an R580 userspace libcuda over
# an older kernel module (NVIDIA's supported path on datacenter GPUs).
#
# The eval selector actively REMOVES it. The chain scripts source this file
# several times in one shell, and LD_LIBRARY_PATH is exported -- without the
# strip, evaluation would run against a driver library the baselines never saw.
_compat=/usr/local/cuda-13.0/compat
if [ "$_is_rl" = 1 ] && [ -e "$_compat/libcuda.so.1" ]; then
  _drv=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null \
         | head -1 | cut -d. -f1)
  # Skip on a driver that is already new enough -- compat libs must never be
  # older than the kernel module they sit on.
  if [ -n "$_drv" ] && [ "$_drv" -lt 580 ] 2>/dev/null; then
    case ":${LD_LIBRARY_PATH:-}:" in
      *":$_compat:"*) : ;;
      *) export LD_LIBRARY_PATH="$_compat${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" ;;
    esac
    [ -n "${RL_ENV_QUIET:-}" ] || \
      echo "[env] CUDA forward-compat: R580 libcuda over host driver $_drv"
  fi
  unset _drv
elif [ "$_is_rl" = 0 ] && [ -n "${LD_LIBRARY_PATH:-}" ]; then
  _stripped=$(printf '%s' ":$LD_LIBRARY_PATH:" \
              | sed "s|:$_compat:|:|g; s|^:||; s|:$||")
  if [ "$_stripped" != "$LD_LIBRARY_PATH" ]; then
    [ -n "${RL_ENV_QUIET:-}" ] || \
      echo "[env] CUDA forward-compat removed -- eval uses the host driver"
  fi
  if [ -n "$_stripped" ]; then export LD_LIBRARY_PATH="$_stripped"
  else unset LD_LIBRARY_PATH; fi
  unset _stripped
fi
unset _compat _is_rl

# An unset HF_HOME does not fail loudly -- it re-downloads ~180GB into a
# directory RunPod wipes on restart.
_ws="${TECHMB_WORKSPACE:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
export HF_HOME="${HF_HOME:-$_ws/.hf}"
export HF_HUB_ENABLE_HF_TRANSFER=1

# Offline: a pod with no wandb credentials must not block a 20-hour run.
export WANDB_MODE=offline
export WANDB_DIR="${WANDB_DIR:-$_ws/rl-runs/wandb}"

export TOKENIZERS_PARALLELISM=false

# The hot-path directories live under /root, which the pod deletes on every
# start. The code that consumes them falls back to /workspace rather than
# failing, which silently puts training back on FUSE -- an 18-minute stall with
# the GPU at 0%. `|| true`: off RunPod /root may not be writable, and this file
# is sourced, so a bare failure would abort the caller's shell under set -e.
mkdir -p /root/local/rl-train 2>/dev/null || true
if [ "${1:-}" = "rl" ] && [ ! -d /root/local/mechvqa-cache ]; then
  echo "[env] WARNING: /root/local/mechvqa-cache missing -- per-step image reads"
  echo "[env]          will go over FUSE. restore it before training"
fi

# Derived from this file's own location, so a clone anywhere works. Any of
# these already set in the environment wins.
export TECHMB_REPO="${TECHMB_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
export TECHMB_WORKSPACE="${TECHMB_WORKSPACE:-$(dirname "$TECHMB_REPO")}"
export RL_RUNS="${RL_RUNS:-$TECHMB_WORKSPACE/rl-runs}"
export MECHVQA_ROOT="${MECHVQA_ROOT:-$TECHMB_WORKSPACE/MechVQA/benchmark_data}"
# `${PYTHONPATH:+:...}`: callers run under `set -u` and PYTHONPATH is normally
# unset, so the naive form aborts them.
export PYTHONPATH="$TECHMB_REPO/src:$TECHMB_REPO${PYTHONPATH:+:$PYTHONPATH}"

unset _ws
mkdir -p "$RL_RUNS" "$WANDB_DIR"

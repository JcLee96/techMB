# TechMB reproduction environment.
#
# This image pins the SOFTWARE environment only: the OS libraries, Python 3.12,
# and the exact requirements.txt stack. It deliberately contains NOTHING else --
# not the repo source, the weights (~154G), the dataset, third_party/, or the HF
# cache. All of those live on the volume you mount at /workspace at run time
# (README section 8), which is why even the source is not COPYed in. The image
# fixes the code you run against; it cannot fix the GPU you run it on, so numbers
# can still differ from machine to machine. That difference is hardware, not setup.
#
# A -runtime CUDA base is enough: torch's own wheels bundle the CUDA libraries
# they need.
#
# CUDA 12.8 to match torch's +cu128 wheels (requirements.txt). The base only
# needs to be recent enough for the NVIDIA driver on the host; torch brings its
# own CUDA libraries, so this version is about consistency, not a hard link.
#
# The base is a build ARG so you can pick Ubuntu 24.04 or 22.04 without touching
# anything else (see README section 8):
#   docker build -t techmb .                                        # 24.04
#   docker build -t techmb:22.04 \
#       --build-arg CUDA_BASE=nvidia/cuda:12.8.1-cudnn-runtime-ubuntu22.04 .
# Python 3.12 comes from deadsnakes below, NOT from the base's default apt, so
# the interpreter version is identical on both -- 24.04 ships 3.12 and 22.04
# ships 3.10, and we want neither of those defaults to leak into the result.
ARG CUDA_BASE=nvidia/cuda:12.8.1-cudnn-runtime-ubuntu24.04
FROM ${CUDA_BASE}

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    VIRTUAL_ENV=/opt/venv \
    PATH=/opt/venv/bin:$PATH \
    # HF cache MUST point at the mounted /workspace, not $HOME -- otherwise every
    # container re-downloads the dataset (and any hub pulls). Same reason as env.sh.
    HF_HOME=/workspace/.hf \
    # src layout, no setup.py: the package is imported off PYTHONPATH, exactly as
    # scripts/run_scale.sh does. This makes `python -m techmb.evaluate` work.
    PYTHONPATH=/workspace/techMB-repo/src

# Python 3.12 + git (datasets and fetch_weights.py pull from the hub). deadsnakes
# provides 3.12 on both 22.04 (jammy) and 24.04 (noble), so the same Dockerfile
# yields the same interpreter on either base. A venv keeps pip off the system
# interpreter (PEP 668) without --break-system-packages.
RUN apt-get update && apt-get install -y --no-install-recommends \
        software-properties-common gnupg ca-certificates git \
    && add-apt-repository -y ppa:deadsnakes/ppa \
    && apt-get update && apt-get install -y --no-install-recommends \
        python3.12 python3.12-venv \
    && rm -rf /var/lib/apt/lists/* \
    && python3.12 -m venv /opt/venv \
    && pip install --upgrade pip

WORKDIR /workspace/techMB-repo

# Install the pinned dependencies as their own cached layer. ONLY requirements.txt
# is copied in -- the repo source is NOT baked into the image. The source, the
# weights (weights/ lives inside the repo) and the HF cache (/workspace/.hf, a
# sibling of the repo) all arrive on the volume you mount at /workspace at run
# time. That keeps the image a pure environment and reproduces the RunPod layout
# exactly: /workspace persists and everything lives under it. See README section 8.
COPY requirements.txt /tmp/requirements.txt
RUN pip install -r /tmp/requirements.txt

# ---------------------------------------------------------------- training venv
#
# THE SECOND VENV IS THE WHOLE POINT OF THIS LAYER, AND IT IS A PERFORMANCE FIX,
# not just packaging. Measured on RunPod 2026-07-30 with venv-rl living on the
# MooseFS-mounted /workspace:
#
#   stat() on one file                12.00 ms
#   stat() on a MISSING file          17.16 ms   <- what import does most
#   `import torch,trl,peft,vllm`      ~20 MINUTES, per process
#
# The mount runs with mfsentrycacheto=0 and mfsnegentrycacheto=0, so every path
# lookup is a round trip to the metadata server and NOTHING is cached between
# processes. Python's import machinery probes several non-existent paths per
# module (`foo.cpython-312-*.so`, `foo.abi3.so`, `foo.so`, `foo.py`,
# `foo/__init__.py`), so the cost scales with FILE COUNT, not bytes -- sequential
# reads on the same mount still hit 529 MB/s. A Gemma chain run pays this ~8
# times: about 2.5 hours of wall clock in which the GPU sits at 0%.
#
# Baking the venv into an image layer moves it onto the node's local overlay
# filesystem, where the same import takes seconds. Nothing else about the mount
# has to change -- and it cannot, since the container has no CAP_SYS_ADMIN and
# therefore cannot remount /workspace with saner cache timeouts.
#
# Kept as its own venv rather than merged into /opt/venv: vllm pins
# torch==2.11.0 and the evaluation stack must stay at 2.8.0 (requirements-rl.txt).
# rl/env.sh picks whichever of these exists, so an image built without this layer
# still works off the volume copy.
COPY requirements-rl.txt /tmp/requirements-rl.txt
RUN python3.12 -m venv /opt/venv-rl \
    && /opt/venv-rl/bin/pip install --upgrade pip wheel \
    && /opt/venv-rl/bin/pip install -r /tmp/requirements-rl.txt \
    && /opt/venv-rl/bin/pip list 2>/dev/null \
       | grep -iE "^(torch|transformers|trl|peft|vllm) "

CMD ["/bin/bash"]

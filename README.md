# techMB-repo

<div align="center">

# TechMB: Vision Language Models for Interpreting Technical Drawings

<a href="https://pytorch.org/get-started/locally/"><img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-ee4c2c?logo=pytorch&logoColor=white"></a>
<a href="https://huggingface.co/docs/transformers"><img alt="Transformers" src="https://img.shields.io/badge/%F0%9F%A4%97-Transformers-yellow"></a>
<a href="https://huggingface.co/datasets/WSKL/techmb"><img alt="Dataset" src="https://img.shields.io/badge/%F0%9F%A4%97-WSKL%2Ftechmb-blue"></a><br>
[![Paper](https://img.shields.io/badge/Paper-DFX2025-B31B1B.svg)](https://doi.org/10.35199/dfx2025.19)

</div>

## Description

Reproduction of **TechMB** (Kunz et al., DFX2025) — can a small open-weight VLM read a technical drawing and judge whether the part can be made? Zero-shot evaluation, GRPO fine-tuning, and vLLM inference optimisation.

This branch carries the **training and evaluation code only**. Run outputs are not committed: `results/` and `rl-runs/` are git-ignored, because what they contain depends on the GPU and the weights you ran them against. The one run this repo did is quoted in [Results](#results) at the end.

## Datasets

| Dataset | Size | Used for |
|---|---|---|
| [WSKL/techmb](https://huggingface.co/datasets/WSKL/techmb) | 947 QA / 180 drawings | evaluation |
| [MechVQA](https://github.com/xiaofengShi/MechVQA) | 1,185 QA / 562 drawings | GRPO training, arm A1 |
| MechVQA-TB | 1,827 QA / 558 drawings | GRPO training, arm A2 — **not released** |

MechVQA-TB is MechVQA relabelled into TechMB's answer format, so the training reward can be the evaluation's own scorer. **The relabelled file is not published.** The code that reads it ships here — `rl/mechvqa_tb.py` takes `--src`, so arm A2 runs against your own conversion; `--verify` checks a conversion against the row and label-confidence counts ours had. Arm A1 needs no conversion and runs as-is.

## Models

| Model | Params |
|---|---|
| Qwen3.5-4B | 4B |
| Gemma-4-E2B | ~2B effective |

## Repository

```
prepare_data.py       datasets: verify, split, image cache
download_weights.py   model weights
evaluate.py           zero-shot evaluation
train_grpo.py         GRPO training + adapter evaluation
report.py             results/*.json -> tables
config/               one YAML per entry point
src/techmb/           dataset, prompts, model wrappers, scoring
rl/                   GRPO, reward functions
```

## Installation

Two environments, always. vLLM pins its own torch, and installing it beside the evaluation stack moves every number below.

| | torch | used by |
|---|---|---|
| evaluation | 2.8 | `evaluate.py`, `report.py` |
| training | 2.11 | `train_grpo.py` |

```bash
git clone https://github.com/JcLee96/techMB-repo.git
cd techMB-repo
```

**conda**

```bash
conda env create -f environment.yml && conda activate techmb
conda create -n techmb-rl python=3.12 -y && conda activate techmb-rl && pip install -r requirements-rl.txt
```

**pip**

```bash
python3.12 -m venv venv    && venv/bin/pip    install -r requirements.txt
python3.12 -m venv venv-rl && venv-rl/bin/pip install -r requirements-rl.txt
```

**docker** — both environments baked in at `/opt/venv` and `/opt/venv-rl`.

```bash
docker build -t techmb .
docker run --gpus all -it -v $PWD:/workspace/techMB-repo techmb
```

On RunPod, `source rl/env.sh` selects the evaluation venv and `source rl/env.sh rl` the training one.

Datasets, runs and caches live *next to* the repo, derived from where you cloned it —
`../MechVQA`, `../rl-runs`, `../mechvqa-cache`, `../.hf`. Set `TECHMB_WORKSPACE` to put them elsewhere.

## Data and weights

```bash
python prepare_data.py                          # verify the benchmark
python download_weights.py --only Qwen3.5-4B    # ~8.8G
python download_weights.py --only Gemma-4-E2B   # ~9.6G
```

## Evaluation

```bash
python evaluate.py --model Qwen3.5-4B
python evaluate.py --model Gemma-4-E2B
python report.py
```

Settings live in [config/evaluate.yaml](config/evaluate.yaml); any flag overrides the file.

```bash
python evaluate.py --model Qwen3.5-4B --limit 20            # smoke test
python evaluate.py --model Qwen3.5-4B --match-mode lenient
python evaluate.py --model Qwen3.5-4B --backend perrow      # resumable, batch=1
```

`--match-mode` is a real fork in the results, not a formatting flag: `paper` is the regime every number in [Results](#results) was generated under, and a different mode is a different generation pass, not a rescore.

## Training

Needs the training environment. For scale: on one A100 80GB, arm A2's 249 steps took 8.45 h.

Both arms train on MechVQA's drawings, so clone it next to this repo first —
A2 needs its own labels but still reads those images:

```bash
git clone --depth 1 https://github.com/xiaofengShi/MechVQA.git ../MechVQA
```

```bash
python prepare_data.py --split A1 --cache-images 8          # split + image cache
python train_grpo.py --arm A1 --model Qwen3.5-4B --smoke    # 100 steps
python train_grpo.py --arm A1 --model Qwen3.5-4B            # full run
```

Two arms. Everything else is held equal, so the arm *is* the experiment.

| Arm | Training set | Reward |
|---|---|---|
| A1 | MechVQA as released | graded token/number F1 (`rl/reward.py`) |
| A2 | MechVQA-TB (not released — pass `--src`) | `techmb.scoring.score_row` (`rl/reward_tb.py`) — the evaluation's own scorer |

Settings live in [config/train.yaml](config/train.yaml). The adapter is evaluated on TechMB when training finishes; `--eval-only --adapter <path>` runs just that half.

`rl/collapse_guard.py` watches `frac_reward_zero_std` and stops the run when a sustained majority of rollout groups score identically — a binary reward gives such groups zero advantage, so the update carries no signal. It fired on arm A2; see the note under the table.

## Results

### Qwen3.5-4B 실험 결과

**GRPO-V2 가 세 계층 모두에서 GRPO 를 넘고, 전체 67.10 으로 zero-shot 대비
+6.38%p 다.**

- **Zero-shot** — 베이스 가중치, 어댑터 없음.
- **GRPO** (A1) — MechVQA 를 released 그대로. 보상은 산문 레퍼런스에 대한
  토큰/숫자 F1 (`rl/reward.py`)
- **GRPO-V2** (A2) — MechVQA 를 TechMB 답안 형식으로 재라벨한 셋. 보상은
  `techmb.scoring.score_row` 를 `match_mode=paper` 로 호출 (`rl/reward_tb.py`)

| 계층 | n | Zero-shot | GRPO | GRPO-V2 | Δ (V2 vs Zero) | Δ (V2 vs GRPO) |
|---|---:|---:|---:|---:|---:|---:|
| **판독 (OCR)** | 360 | 71.39 | 76.11 | **79.16** | +7.77%p | +3.05%p |
| **해석 (VU)** | 438 | 53.42 | 62.33 | **63.63** | +10.21%p | +1.30%p |
| **공학 판단 (VR)** | 149 | 56.38 | 55.03 | **60.40** | +4.02%p | +5.37%p |
| **전체** | 947 | 60.72 | 64.49 | **67.10** | +6.38%p | +2.61%p |

각 task 별 비교 분석:

| 계층 | 태스크 | n | Zero-shot (A0) | GRPO (A1) | GRPO-V2 (A2) | Δ (V2 vs A0) | Δ (V2 vs GRPO) |
|---|---|---:|---:|---:|---:|---:|---:|
| 판독 (OCR) | `t031` 재질 | 180 | 96.11 | 95.00 | 95.56 | -0.55 | +0.56 |
| 판독 (OCR) | `t033` 공차지시 | 180 | 46.67 | 38.33 | 43.89 | -2.78 | +5.56 |
| 해석 (VU) | `t215` 피처 | 105 | 41.90 | 60.00 | 61.90 | +20.00 | +1.90 |
| 해석 (VU) | `t214` 외형복원 | 155 | 81.29 | 85.16 | 88.39 | +7.10 | +3.23 |
| 해석 (VU) | `t112` 허용편차 | 178 | 35.96 | 43.82 | 43.09 | +7.13 | -0.73 |
| 공학판단 (VR) | `t311` 공정 | 134 | 58.96 | 58.21 | 65.67 | +6.71 | +7.46 |
| 공학판단 (VR) | `t323` 제조성 | 15 | 33.33 | 26.67 | 13.33 | -20.00 | -13.34 |

재현:

```bash
python evaluate.py --model Qwen3.5-4B                    # Zero-shot
python train_grpo.py --arm A1 --model Qwen3.5-4B         # GRPO, 끝나면 어댑터 평가
python report.py
```

### vLLM 적용 결과 — 947 문항 전수 소요 시간

도면 처리량 (장/s) = 1초 안에 처리할 수 있는 도면 수:

| 구성 | 도면 처리량 (장/s) | 도면 1장당 | 180장 전수 |
|---|---:|---:|---:|
| baseline | 0.0210 | **47.6 s** | 2시간 23분 |
| sdpa | 0.0210 | **47.5 s** | 2시간 23분 |
| **vllm** | **0.2036** | **4.91 s** | **14분 44초** |

전체 도면 180장 / 947 문항 최종 속도:

| 구성 | 소요 시간 |
|---|---:|
| Qwen3.5-4B (baseline) | 2,438.3 s |
| **Qwen3.5-4B (vllm)** | **1,161.1 s** |


## Citation

```bibtex
@inproceedings{kunz2025techmb,
  title     = {TechMB: Exploring the Potential of Vision Language Models for Interpreting Technical Drawings},
  author    = {Kunz, Jan and Klostermeier, Simon and Thanabalan, Nirosh and Legler, Tobias and Ruskowski, Martin},
  booktitle = {DS 140: Proceedings of the 36th Symposium Design for X (DFX2025)},
  year      = {2025},
  doi       = {10.35199/dfx2025.19}
}
```

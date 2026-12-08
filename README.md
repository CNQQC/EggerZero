<div align="center">

# 🥚 EggerZero

**First-Principles Superhuman Guandan (掼蛋) AI — 2v2 Dominance & Zero-Shot Human Ad-Hoc Cooperation**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](https://www.python.org/)
[![PyTorch 2.4+](https://img.shields.io/badge/PyTorch-2.4%2B-EE4C2C.svg)](https://pytorch.org/)
[![C++17](https://img.shields.io/badge/C%2B%2B-17%20Native-00599C.svg)](egger/native_fast.cpp)
[![Release v0.3.0](https://img.shields.io/badge/Release-v0.3.0-success.svg)](https://github.com/CNQQC/EggerZero/releases/tag/v0.3.0)

**English** | [简体中文](README_zh.md)

</div>

---

**EggerZero (v3)** is a ground-up **PyTorch + C++17 + Partner-Adaptive Imperfect-Information Search** Guandan AI built to excel in both **2v2 competitive matches** and **strictly blind 1+1 ad-hoc teaming with unseen human partners**. Trained and evaluated on unmodified Guandan rules from [`third_party/rlcard-guandan`](third_party/rlcard-guandan) on a single consumer workstation (**NVIDIA RTX 5080 16 GB + AMD Ryzen 7 7800X3D**), EggerZero v3 surpasses `DanKS V3Pro`, `DanKS V3`, `DanZero`, `NJUPT`, competition rule bots, and strong human behavioral-cloning policies while delivering **sub-millisecond System-1 inference** and **exact C++17 endgame search**.

---

## Highlights

- **100% 2v2 Whole-Game Sweep Against Classic & SOTA Baselines**:
  - **System-2 Search (`egger_search`)**: **12/12 (100.0%)** whole-game / **68.3%** single-deal win rate vs `DanKS_V3Pro`; **12/12 (100.0%)** whole-game / **84.6%** single-deal win rate vs `DanZero`.
  - **System-1 (`egger`, BF16 CUDA Graphs)**: **13/16 (81.2%)** vs `DanKS_V3Pro`, **14/16 (87.5%)** vs `DanKS_V3`, **20/20 (100.0%)** vs `DanZero` (`89.4%` single-deal), `NJUPT` (`86.8%` single-deal), and `base5` (`92.2%` single-deal) at **`0.45–3.67 ms/decision`**.
- **Strictly Blind Zero-Shot 1+1 Ad-Hoc Teammate Generalization**:
  - When paired with **never-before-seen human models and shifted personas** (`Heldout50 Human` trained on 50 disjoint matches, `Aggressive`, `Conservative`, `Casual T=0.8`, `Unseen v2 Human`), System-2 achieves **100.0% (12/12)** whole-game lift with `Heldout50 Human` and **91.7%** with `Aggressive Human`.
  - In **1+1 Head-to-Head vs `DanKS_V3Pro`** sharing the *exact same* unseen human teammate, EggerZero v3 wins **75.0%–91.7%** of whole games.
- **Zero-Cheating & Exact C++17 Acceleration**:
  - Strict private return-tribute masking (`back`), Sinkhorn/IPF world sampling with hard tribute pinning, C++17 residual hand-structure analyzer (~70 µs per 120 actions), and a 4-player double-dummy Alpha-Beta endgame solver with a 262k-entry Zobrist transposition table (~5 ms/state).

---

## System Architecture

```mermaid
flowchart LR
    subgraph Env["Unmodified Guandan Rules (rlcard-guandan)"]
        S["Public State + Private Hand + Tribute Mask"]
    end

    subgraph Enc["Observation & C++17 Feature Pipeline"]
        CP["14x54 Canonical Suit x Rank Planes"]
        GF["96-dim Global + Seat Pass Context"]
        HT["1-Ply Causal History (L<=128, 7 disc + 19 cont)"]
        CPP["C++17 _native_fast: 180-dim Action & Residual Structure"]
    end

    subgraph Net["EggerZeroNet v3 (10,444,915 Params)"]
        CE["2D ConvResNet (1x5 + 4x1)"]
        TR["6-Layer RoPE + QK-Norm + SwiGLU Transformer"]
        ST["State Fusion (384-dim)"]
        PQ["Dual Policy Logits + Conservative Q"]
        OR["Detached Oracle Critic (Training & Leaf Eval)"]
        AUX["3-Seat Belief + Threat + Next-Ply NTP Heads"]
    end

    subgraph Deploy["Inference & Search"]
        S1["System-1: BF16 CUDA-Graph Policy + q_blend"]
        S2["System-2: NTP Partner-Adaptive Belief IS-Search + C++17 Alpha-Beta Endgame"]
    end

    S --> CP & GF & HT & CPP
    CP --> CE --> ST
    HT --> TR --> ST
    TR --> AUX
    GF --> ST
    ST --> PQ
    CPP --> PQ
    ST -. "detach()" .-> OR
    PQ --> S1
    PQ & AUX & OR --> S2
```

### Key Architectural Pillars (`v3`)

1. **Zero-Rule-Leakage Encoding + C++17 Residual Analyzer ([`egger/encoding.py`](egger/encoding.py), [`egger/native_fast.cpp`](egger/native_fast.cpp))**:
   - Canonical 54-card Suit×Rank representation (`14 × 54` card planes including exact public and private known tribute-card planes) + `96`-dim global context (level/match state, hand structure, and seat pass streaks).
   - 1-ply-per-token causal history (`MAX_HIST_LEN = 128`, `hist_disc [L, 7]`, `hist_cont [L, 19]`) with private return-tribute (`back`) masking and exact public resist/tribute inference so training and real deployment match 100%.
   - Lossless `180`-dim legal-action encoder (`ACT_DIM = 180`) powered by `_native_fast.analyze_residual_batch`, computing exact post-play `min_steps`, StraightFlush preservation/break flags, low singletons, unpaired trips, straight count, bomb power, 2-step out-reachability, partner-feed, and opponent-danger signals (with automatic pure-Python fallback if uncompiled).
2. **`EggerZeroNet v3` (`10,444,915` Parameters, [`egger/model.py`](egger/model.py))**:
   - **2D Suit×Rank `CardPlaneEncoder`**: `1×5` rank convolutions + `4×1` suit pooling over `[4, 13]` + joker MLP.
   - **Causal History Transformer**: 6-layer Llama-style RoPE + QK-Norm + SwiGLU + Flash SDPA (`d_model=256`, `n_heads=8`, `d_ff=688`) with bucketed BF16 CUDA-Graph inference caching (`_CudaGraphInferenceCache`).
   - **Factored Dual Policy + Q Head (`score_actions`)**: Zero-gather `torch.bmm` card pooling + SwiGLU residual action block producing both policy `logits` and conservative `q_vals`.
   - **Strictly Detached On-Policy Oracle Critic (`evaluate_oracle`)** + **54-Card 3-Seat Belief (`predict_belief`)**, **Threat (`threat_head`)**, and **Next-Ply World Model (`predict_ntp`)** supporting online partner divergence scoring (`compute_partner_ntp_nll`).
   - **Zero-Init Compatibility Loader (`expand_state_dict_compat`)**: Seamlessly upgrades `v1`/`v2` checkpoints into `v3` architecture with `< 1e-5` max output discrepancy.
3. **Human-Compatible Foundation → FCP + Live SOTA League RL ([`scripts/train_human_bc.py`](scripts/train_human_bc.py), [`egger/actor_worker.py`](egger/actor_worker.py), [`egger/trainer.py`](egger/trainer.py))**:
   - **Stage 1 (Human-BC Foundation)**: Trained on 849 KSCB real human promotion matches (`444,973` decisions with `100.00%` exact replay fidelity), reaching **`73.53%` validation Top-1 / `93.35%` validation Top-3** on 50 held-out matches.
   - **Stage 2 (Per-Seat FCP + SOTA League RL)**: 5 fast CPU actor workers (`280` concurrent games mixing 2v2 self-play, PFSP league seeded with `egger_v2` & `human_bc_v3`, 1+1 randomized-temperature Human-BC co-play, 1+1 FCP snapshot co-play, and `NJUPT`/`base5`) paired with 2 dedicated asynchronous external-SOTA sparring workers (`12` concurrent tables playing live 2v2 and 1+1 against `DanKS_V3Pro` and `DanZero`), feeding a dual-CUDA-stream BF16 learner with R-NaD EMA magnetic anchoring (`ref_ema_decay=0.992`).
4. **Partner-Adaptive System-2 IS-Search + Exact C++17 Endgame Solver ([`egger/search_core.py`](egger/search_core.py), [`egger/search.py`](egger/search.py), [`egger/native_fast.cpp`](egger/native_fast.cpp))**:
   - Hard known-tribute card pinning inside Sinkhorn/IPF consistent hidden-world sampling (`sample_consistent_worlds`).
   - Pareto Asset Safe Mask & suit-equivalent strategic candidate deduplication at the root.
   - **Zero-Shot Online Partner Adaptation**: Evaluates `compute_partner_ntp_nll` on the partner's observed plays at the search root, smoothly adapting rollout partner temperature (`0.20 → 1.15`) and risk-averse aggregation (`q_mean - risk_coef * q_std`) when paired with unfamiliar human or external partners.
   - **Exact C++17 Double-Dummy Endgame Solver**: 4-player Alpha-Beta solver with a 262k-entry world-shared Zobrist TT and exact wind-follow (接风) & Level-A gate payoffs (solves 4-player `<=16`-card endgames in ~5 ms/state).

---

## Verified Held-Out Benchmarks (Strictly Unseen Seeds)

Flagship weights: `checkpoints/egger_v3_sota/egger_v3_flagship_fp32.pt` (exported from `egger_v3_sota` update `320`, `17.15M` decisions / `221.5k` deals, `q_blend=0.3`).  
Reference yardsticks: `DanLM V1` reports `65.1%` single-deal / `97.5%` whole-game vs `DanZero` and `81.9%` single-deal / `100.0%` whole-game vs `NJUPT`; `DanKS V3Pro` uses its official pretrained `top10_selector_v3_online.pt` checkpoint with compiled C++17 native beam search.

### 1. 2v2 Competitive Matchups (`base_seed=50000`, Duplicate Seat-Swap)

| EggerZero v3 Mode | Opponent | Games (Deals) | Whole-Game WR | Single-Deal WR | Avg Rank | Latency |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **System-2 Search (`egger_search`)** | `DanKS_V3Pro` | 12 (123) | **12/12 (100.0%)** | **84/123 (68.3%)** | **14.92 vs 6.33** | `147.2 ms/dec` |
| **System-2 Search (`egger_search`)** | `DanZero` | 12 (78) | **12/12 (100.0%)** | **66/78 (84.6%)** | **14.92 vs 1.75** | `125.2 ms/dec` |
| **System-2 Search (`egger_search`)** | `Human-BC (73.5% Top-1)` | 12 (121) | **8/12 (66.7%)** | **65/121 (53.7%)** | **12.25 vs 8.92** | `145.5 ms/dec` |
| **System-1 (`egger`, `q_blend=0.3`)** | `DanKS_V3Pro` | 16 (165) | **13/16 (81.2%)** | **106/165 (64.2%)** | **14.06 vs 7.94** | `3.62 ms/dec` |
| **System-1 (`egger`, `q_blend=0.3`)** | `DanKS_V3` | 16 (148) | **14/16 (87.5%)** | **101/148 (68.2%)** | **13.94 vs 6.12** | `3.67 ms/dec` |
| **System-1 (`egger`, `q_blend=0.3`)** | `DanZero` | 20 (132) | **20/20 (100.0%)** | **118/132 (89.4%)** | **14.85 vs 1.15** | `2.12 ms/dec` |
| **System-1 (`egger`, `q_blend=0.3`)** | `NJUPT` | 20 (136) | **20/20 (100.0%)** | **118/136 (86.8%)** | **14.85 vs 1.75** | `0.45 ms/dec` |
| **System-1 (`egger`, `q_blend=0.3`)** | `base5` | 20 (116) | **20/20 (100.0%)** | **107/116 (92.2%)** | **14.95 vs 0.65** | `0.47 ms/dec` |
| **System-1 (`egger`, `q_blend=0.3`)** | `Human-BC (73.5% Top-1)` | 20 (209) | **15/20 (75.0%)** | **132/209 (63.2%)** | **13.30 vs 8.05** | `0.55 ms/dec` |
| **System-1 (`egger`, `q_blend=0.3`)** | `Human-BC (T=0.8)` | 20 (194) | **18/20 (90.0%)** | **115/194 (59.3%)** | **13.80 vs 6.85** | `0.49 ms/dec` |
| **System-1 (`egger`, `q_blend=0.3`)** | `EggerZero v2` | 20 (190) | **19/20 (95.0%)** | **138/190 (72.6%)** | **14.75 vs 5.35** | `0.51 ms/dec` |

### 2. Strictly Blind Zero-Shot 1+1 Ad-Hoc Teammate Benchmarks (`base_seed=60000`)

All partners in this suite were **100% unseen during EggerZero v3 training**: `Heldout50 Human` is a smaller-architecture human model trained solely on 50 disjoint KSCB matches; Aggressive/Conservative/Casual personas perturb human play styles; `Unseen v2 Human` (`71.8%` Top-1), `DanKS_V3`, and `PerfectDan` never co-played with EggerZero v3 during RL.

| 1+1 Blind Matchup (Baseline = 50% Lift) | Egger v3 Sys-2 (`~49–72 ms`) | Egger v3 Sys-1 (`~0.5–3.8 ms`) | Egger v2 | `DanKS_V3Pro` |
| --- | --- | --- | --- | --- |
| **Blind Lift: Heldout50 Human** | **100.0% G / 64.3% D** (12g) | **75.0% G / 62.1% D** (20g) | 55.0% G / 49.3% D | 41.7% G / 46.2% D |
| **Blind Lift: Aggressive Human** | **91.7% G / 68.1% D** (12g) | **80.0% G / 61.0% D** (20g) | 65.0% G / 52.3% D | — |
| **Blind Lift: Conservative Human** | — | **100.0% G / 81.7% D** (20g) | 85.0% G / 65.5% D | — |
| **Blind Lift: Heldout50 Casual (`T=0.8`)** | — | **95.0% G / 69.5% D** (20g) | — | — |
| **Blind Lift: Unseen v2 Human (`71.8%`)** | **83.3% G / 60.8% D** (12g) | **90.0% G / 65.3% D** (20g) | 60.0% G / 53.1% D | 66.7% G / 51.6% D |
| **Blind Lift: Unseen v2 Casual (`T=0.8`)** | — | **95.0% G / 75.8% D** (20g) | — | — |
| **Blind Lift: Unseen `DanKS_V3` / `PerfectDan`** | — | **66.7% / 100.0% G** (12g) | — | — |
| **1+1 Lift w/ `DanKS_V3Pro` / `DanZero` / `NJUPT`** | — | **68.8% / 95.0% / 100.0% G** | 62.5% / 62.5% / 93.8% | — |
| **Blind 1+1 H2H vs `DanKS_V3Pro` (Heldout50)** | **75.0% G / 64.9% D** (12g) | **75.0% G / 60.0% D** (12g) | — | — |
| **Blind 1+1 H2H vs `DanKS_V3Pro` (Unseen v2)** | — | **91.7% G / 65.3% D** (12g) | — | — |
| **Blind 1+1 H2H vs `DanKS_V3Pro` (Aggressive)** | — | **83.3% G / 63.6% D** (12g) | — | — |
| **Blind 1+1 H2H vs `DanKS_V3Pro` (Conserv.)** | — | **83.3% G / 62.3% D** (12g) | — | — |

---

## Repository Structure

```text
EggerZero/
├── egger/
│   ├── encoding.py          # 14x54 planes, 96-dim global context, 180-dim actions, tribute masking
│   ├── model.py             # EggerZeroNet v3, CUDA-Graph BF16 cache, v1/v2->v3 compat loader
│   ├── search_core.py       # Zero-torch Sinkhorn world sampler, NTP-adaptive rollout & endgame dispatch
│   ├── search.py            # System-2 search entry points and inference backends
│   ├── agent.py             # Deployable EggerZeroAgent (System-1 & System-2)
│   ├── actor_worker.py      # Pure-CPU/NumPy multi-game FCP & SOTA sparring ring workers
│   ├── trainer.py           # Async dual-CUDA-stream BF16 RL + R-NaD EMA + PFSP league trainer
│   ├── eval_runner.py       # Centralized GPU mega-batch + multi-worker tournament engine
│   ├── eval_worker.py       # Zero-torch parallel evaluation worker
│   ├── opponents.py         # External baseline adapters (DanKS, PerfectDan, NJUPT, RLCard)
│   └── native_fast.cpp      # C++17 residual hand analyzer & exact Alpha-Beta endgame solver
├── scripts/
│   ├── play_with_egger.py   # Interactive terminal 1+1 match with EggerZero as your teammate
│   ├── eval_egger.py        # Flexible 2v2 / 1+1 duplicate-seed evaluator
│   ├── eval_sota_suite.py   # Full 2v2 + 1+1 SOTA benchmark suite
│   ├── eval_blind_adhoc.py  # Strictly blind zero-shot unseen-human 1+1 suite
│   ├── train_human_bc.py    # Stage-1 KSCB human match behavioral-cloning trainer
│   ├── train_egger.py       # Stage-2 FCP + SOTA League RL CLI trainer
│   └── benchmark_env_and_sota.py
├── tests/
│   └── test_egger.py        # 10 unit, invariant, CUDA-Graph, C++17, and end-to-end game tests
├── third_party/
│   └── rlcard-guandan/      # Unmodified Guandan environment submodule (MIT)
├── setup.py                 # Optional pybind11 C++17 extension build script
├── pyproject.toml           # Package metadata & dependencies
└── LICENSE                  # MIT License
```

---

## Installation & Quick Start

### 1. Clone & Install

```bash
git clone --recurse-submodules https://github.com/CNQQC/EggerZero.git
cd EggerZero

# Install PyTorch (CUDA 12+ recommended: https://pytorch.org/get-started/locally/)
# Install the unmodified Guandan environment submodule and EggerZero (+ C++17 extension)
pip install -e third_party/rlcard-guandan
pip install -e ".[dev]" --no-build-isolation
```

> **Note on C++17 Extension (`_native_fast`)**: If a C++17 compiler (MSVC on Windows, GCC/Clang on Linux) and `pybind11` are available, `pip install -e ".[dev]" --no-build-isolation` (or `python setup.py build_ext --inplace`) compiles [`egger/native_fast.cpp`](egger/native_fast.cpp) into `egger._native_fast`. Without a compiler, EggerZero installs cleanly and falls back automatically to pure Python.

### 2. Download Pretrained Flagship Weights

Download the latest flagship checkpoint from **[Release `v0.3.0`](https://github.com/CNQQC/EggerZero/releases/tag/v0.3.0)** (previous `v2` weights are available in [`v0.1.0`](https://github.com/CNQQC/EggerZero/releases/tag/v0.1.0)):

| Release | Asset | Size | Description |
| --- | --- | ---: | --- |
| `v0.3.0` | `egger_v3_flagship_fp32.pt` | ~40 MB | **Recommended EggerZero v3 Flagship** (FP32 weights, update 320, ready for System-1 / System-2 / `play_with_egger.py`) |
| `v0.1.0` | `egger_v2_p2_ema_fp32.pt` | ~42 MB | EggerZero v2 compact FP32 EMA weights |
| `v0.1.0` | `egger_v2_p2_best.pt` | ~160 MB | EggerZero v2 full training checkpoint (with optimizer state for `--resume`) |

Place `egger_v3_flagship_fp32.pt` at `checkpoints/egger_v3_sota/egger_v3_flagship_fp32.pt`.

### 3. Run Unit & Rules Engine Tests

```bash
python -m pytest tests/test_egger.py -v
python -m pytest third_party/rlcard-guandan/tests --ignore=third_party/rlcard-guandan/tests/test_gui_server.py
```

### 4. Play Live 1 AI + 1 Human Match in Your Terminal

```bash
# Seat 0 = You, Seat 2 = EggerZero v3 (Partner-Adaptive Search), Seats 1 & 3 = DanZero (or danks_v3pro / njupt)
python scripts/play_with_egger.py --ckpt checkpoints/egger_v3_sota/egger_v3_flagship_fp32.pt --opp danzero --search
```

### 5. Evaluate (2v2 & Blind 1+1 Ad-Hoc)

```bash
# Single 2v2 matchup (System-2 Search vs DanZero)
python scripts/eval_egger.py --a egger_search:checkpoints/egger_v3_sota/egger_v3_flagship_fp32.pt --b danzero --seeds 6 --seed 50000 --q-blend 0.3

# Single 1+1 Ad-Hoc matchup (EggerZero + DanZero vs DanZero + DanZero)
python scripts/eval_egger.py --a egger:checkpoints/egger_v3_sota/egger_v3_flagship_fp32.pt --a2 danzero --b danzero --b2 danzero --seeds 10 --seed 50000 --q-blend 0.3

# Full 2v2 + 1+1 SOTA suite
python scripts/eval_sota_suite.py --agent egger:checkpoints/egger_v3_sota/egger_v3_flagship_fp32.pt --q-blend 0.3 --base-seed 50000

# Strictly blind zero-shot 1+1 unseen-human benchmark
python scripts/eval_blind_adhoc.py --agent egger_search:checkpoints/egger_v3_sota/egger_v3_flagship_fp32.pt --q-blend 0.3 --base-seed 60000
```

### 6. Train EggerZero v3 from Scratch

```bash
# Stage 1: Train v3 Human-BC foundation on KSCB human matches (requires data/kscb/guandan_matches.jsonl.gz)
python scripts/train_human_bc.py --max-matches 849 --val-matches 50 --keep-prob 0.72 --epochs 5 --out weights/human_bc_v3

# Stage 2: Multi-Population FCP + Direct SOTA League RL
python scripts/train_egger.py --run-name egger_v3_sota --init-from-ema weights/human_bc_v3/best.pt --human-bc weights/human_bc_v3/best.pt --seed-opp checkpoints/egger_v2_p2/best.pt --actors 7 --ring 56 --sota-workers 2 --sota-ring 6 --eval-danks --max-updates 320
```

*(Pure RL self-play without human data also works out of the box via `python scripts/train_egger.py --run-name egger_scratch --max-minutes 180`.)*

---

## License & Acknowledgements

- Released under the [MIT License](LICENSE).
- Unmodified Guandan rules engine and built-in baseline agents are provided via [`Choysang/rlcard-guandan`](https://github.com/Choysang/rlcard-guandan) (MIT License).
- Optional external benchmark baselines (`DanKS`, `DanLM`/`NJUPT`, `PerfectDan`) are adapted via [`egger/opponents.py`](egger/opponents.py) when placed locally under `third_party/` and `weights/`.

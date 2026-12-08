# EggerZero — First-Principles Superhuman Guandan (掼蛋) AI

EggerZero is a ground-up PyTorch + Belief-Guided Imperfect-Information Search Guandan AI designed to surpass existing Guandan SOTA baselines (`DanZero`, `DanLM V1`, and competition rule bots) on consumer desktop hardware (**NVIDIA RTX 5080 16 GB + AMD Ryzen 7 7800X3D**), running unmodified game rules from [`third_party/rlcard-guandan`](third_party/rlcard-guandan).

---

## Architecture & First-Principles Design

1. **Zero-Rule-Leakage Canonical Observation & Action Encoding ([`egger/encoding.py`](egger/encoding.py))**:
   - Canonical 54-card Suit×Rank representation (`11 × 54` card planes + `88`-dim match/A-round/trick/tribute global context).
   - 1-ply-per-token causal play history (`MAX_HIST_LEN = 128`, `hist_disc [L, 7]`, `hist_cont [L, 19]`) with private return-tribute card masking (`back`) so training and deployment match 100%.
   - Lossless `164`-dim legal-action encoder (`ACT_DIM = 164`) combining action card counts, exact post-play remaining hand, combo/level/wildcard/bomb-break indicators, public card-counting unbeatable control flags, and endgame danger signals.
2. **EggerZeroNet (`10,435,955` params, [`egger/model.py`](egger/model.py))**:
   - **2D Suit×Rank ConvResNet (`CardPlaneEncoder`)**: `1×5` rank convolutions + `4×1` suit pooling over `[4, 13]` + joker MLP.
   - **Causal History Transformer**: 6-layer Llama-style RoPE + QK-Norm + SwiGLU + Flash SDPA (`d_model=256, n_heads=8`).
   - **Dual Policy + Q Action Scoring Head (`score_actions`)**: Zero-gather `torch.bmm` card pooling + SwiGLU residual action block outputting both policy `logits` and conservative `q_vals`.
   - **Strictly Detached Rao-Blackwellized On-Policy Oracle Critic (`evaluate_oracle`)**: Sees `[card_planes, oracle_cards]` during training and System-2 leaf evaluation, with `state_ctx.detach()` strictly blocking any oracle gradient leakage into policy/backbone/Q heads.
   - **Auxiliary World Models**: Distributional 6-class local value (`v_local`), exact 54-card 3-seat belief prediction (`predict_belief`) with finished-seat masking, hidden threat prediction (`bomb/joker/wildcard`), and next-ply history prediction (`predict_ntp`).
3. **Anti-Memorization Async Dual-Stream RL + R-NaD EMA ([`egger/trainer.py`](egger/trainer.py), [`egger/actor_worker.py`](egger/actor_worker.py))**:
   - Pure-Python/NumPy Windows `spawn`-safe ring actors (`7 × 56 = 392` concurrent games) decoupled from a dual-CUDA-stream BF16 learner (`>3,000 dec/s`, ~`4.6 GB` peak VRAM).
   - `rollout_size=32768`, `grad_accum=8` (`B_eff=2048`), oracle LR scaling (`0.35×`), oracle weight decay (`3e-3`), value subsampling (`0.25`) + label smoothing (`0.08`), conservative Q regularization, true per-rollout R-NaD EMA magnetic anchoring (`ref_ema_decay`), and PFSP win-rate-prioritized historical opponent pool.
4. **System-2 Hybrid-Leaf Belief-Guided IS-Search ([`egger/search.py`](egger/search.py), [`egger/agent.py`](egger/agent.py))**:
   - Sinkhorn/IPF + descending-power consistent hidden-world sampler (`sample_consistent_worlds`, 100% multiset and seat-count exact).
   - Batched zero-cheating local-policy rollouts (`depth=4`, `endgame_depth=24` for `<=36` unseen cards, `opp_temp=1.0`, `q_blend=0.5`, `prior_weight=0.12`) with in-distribution active-seat **Hybrid-Leaf (`0.5 * v_oracle + 0.5 * v_local`)** evaluation.

---

## Held-Out SOTA Benchmark Results (Strictly Unseen Evaluation Seeds)

Flagship checkpoint: `checkpoints/egger_v2_p2/best.pt` (downloadable from [GitHub Releases `v0.1.0`](https://github.com/CNQQC/EggerZero/releases/tag/v0.1.0); EMA weights, `egger_ema` / `egger_search_ema`).  
Reference yardstick: bundled [`DanZero`](third_party/rlcard-guandan/guandan_rlcard/baselines/danzero/danzero_agent.py) (`10/10` = `100%` whole-game / `77.3%` single-deal vs `base5`); published `DanLM V1` achieves `65.1%` single-deal / `97.5%` whole-game vs `DanZero`.

| EggerZero Mode | Opponent | Seeds (Duplicate Swap) | Whole-Game WR | Single-Deal WR | Avg Rank | Latency |
| --- | --- | --- | --- | --- | --- | --- |
| **System-2 Search (`egger_search_ema`)** | `danzero` | `seed 15000` (`30` games / `269` deals) | **30/30 (100.0%)** | **185/269 (68.8%)** | **14.77 vs 4.83** | `187.93 ms/dec` |
| **System-2 Search (`egger_search_ema`)** | `danzero` | `seed 25000` (`30` games / `256` deals) | **26/30 (86.7%)** | **171/256 (66.8%)** | **13.70 vs 5.73** | `181.71 ms/dec` |
| **System-2 Search (60-Game Combined)** | `danzero` | `15000 + 25000` (`60` games / `525` deals) | **56/60 (93.3%)** | **356/525 (67.8%)** | **14.23 vs 5.28** | `~185 ms/dec` |
| **System-2 Search (`egger_search_ema`)** | `System-1 EMA` | `seed 15000` (`10` games / `117` deals) | **7/10 (70.0%)** | **65/117 (55.6%)** | **14.10 vs 9.90** | `184.0 vs 6.54 ms` |
| **System-1 EMA (`q_blend=0.5`)** | `danzero` | `seed 15000` (`40` games / `357` deals) | **38/40 (95.0%)** | **240/357 (67.2%)** | **14.25 vs 5.22** | `6.74 ms/dec` |
| **System-1 EMA (`q_blend=0.5`)** | `danzero` | `seed 25000` (`40` games / `376` deals) | **36/40 (90.0%)** | **233/376 (62.0%)** | **14.12 vs 7.12** | `6.66 ms/dec` |
| **System-1 EMA (80-Game Combined)** | `danzero` | `15000 + 25000` (`80` games / `733` deals) | **74/80 (92.5%)** | **473/733 (64.5%)** | **14.19 vs 6.17** | `~6.7 ms/dec` |
| **System-1 EMA (`q_blend=0.5`)** | `base5` | `seed 15000` (`20` games / `133` deals) | **20/20 (100.0%)** | **112/133 (84.2%)** | **14.95 vs 1.45** | `6.85 ms/dec` |
| **System-1 EMA (`q_blend=0.5`)** | `base1` | `seed 15000` (`10` games / `70` deals) | **10/10 (100.0%)** | **58/70 (82.9%)** | **14.90 vs 1.90** | `7.05 ms/dec` |
| **System-1 EMA (`q_blend=0.5`)** | `base8` | `seed 15000` (`10` games / `50` deals) | **10/10 (100.0%)** | **50/50 (100.0%)** | **15.00 vs 0.00** | `7.81 ms/dec` |

---

## Installation & Quick Start

### 1. Clone & Install Dependencies
```bash
git clone --recurse-submodules https://github.com/CNQQC/EggerZero.git
cd EggerZero

# Install PyTorch (CUDA recommended, see https://pytorch.org/get-started/locally/)
# Install the unmodified Guandan environment submodule and EggerZero
pip install -e third_party/rlcard-guandan
pip install -e ".[dev]"
```

### 2. Download Flagship Weights
Download pretrained weights from [Release `v0.1.0`](https://github.com/CNQQC/EggerZero/releases/tag/v0.1.0):
- **`egger_v2_p2_ema_fp32.pt` (~42 MB)**: Compact FP32 EMA weights for evaluation (`egger_ema` / `egger_search_ema`) and `--init-from-ema` warm-start training.
- **`egger_v2_p2_best.pt` (~160 MB)**: Full training checkpoint (`model_state_dict`, `ref_state_dict`, and `optimizer_state_dict`) for exact `--resume`.

Place the downloaded file at `checkpoints/egger_v2_p2/best.pt` (or pass its path directly to the CLI below).

### 3. Run Unit & Rules Engine Tests
```bash
python -m pytest tests/test_egger.py -v
python -m pytest third_party/rlcard-guandan/tests --ignore=third_party/rlcard-guandan/tests/test_gui_server.py
```

### 4. Evaluate Flagship Model
```bash
# Fast System-1 EMA (~6.7 ms/dec) vs DanZero (10 duplicate seeds = 20 whole games)
python scripts/eval_egger.py --a egger_ema:checkpoints/egger_v2_p2/best.pt --b danzero --seeds 10 --seed 15000 --q-blend 0.5

# System-2 Hybrid-Leaf Search (~185 ms/dec) vs DanZero (10 duplicate seeds = 20 whole games)
python scripts/eval_egger.py --a egger_search_ema:checkpoints/egger_v2_p2/best.pt --b danzero --seeds 10 --seed 15000

# System-1 EMA vs competition rule bots
python scripts/eval_egger.py --a egger_ema:checkpoints/egger_v2_p2/best.pt --b base5 --seeds 10 --seed 15000 --q-blend 0.5
```

### 5. Train / Resume Self-Play
```bash
# Train from scratch
python scripts/train_egger.py --run-name egger_scratch --max-minutes 180

# Warm-start from flagship EMA weights
python scripts/train_egger.py --run-name egger_v2_p3 --init-from-ema checkpoints/egger_v2_p2/best.pt --max-minutes 180
```

---

## License & Acknowledgements

- Released under the [MIT License](LICENSE).
- Game rules engine and baseline agents are provided via [`Choysang/rlcard-guandan`](https://github.com/Choysang/rlcard-guandan) (MIT License).


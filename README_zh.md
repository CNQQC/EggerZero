<div align="center">

# 🥚 EggerZero

**第一性原理超人类掼蛋 AI — 2v2 强对抗与零样本人类随机组队（1+1 Ad-Hoc）全能引擎**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](https://www.python.org/)
[![PyTorch 2.4+](https://img.shields.io/badge/PyTorch-2.4%2B-EE4C2C.svg)](https://pytorch.org/)
[![C++17](https://img.shields.io/badge/C%2B%2B-17%20Native-00599C.svg)](egger/native_fast.cpp)
[![Release v0.3.0](https://img.shields.io/badge/Release-v0.3.0-success.svg)](https://github.com/CNQQC/EggerZero/releases/tag/v0.3.0)

[English](README.md) | **简体中文**

</div>

---

**EggerZero（v3）** 是一个从零构建的 **PyTorch + C++17 + 队友自适应不完全信息搜索** 掼蛋（Guandan）AI，旨在同时统治 **2v2 竞技对抗** 与 **1+1 盲测随机组队（与从未见过的陌生人类/外部 AI 搭档）**。整个系统在单台消费级桌面硬件（**NVIDIA RTX 5080 16 GB + AMD Ryzen 7 7800X3D**）上基于未修改的 [`third_party/rlcard-guandan`](third_party/rlcard-guandan) 官方规则引擎训练与评测，全面超越 `DanKS V3Pro`、`DanKS V3`、`DanZero`、`NJUPT`、竞赛规则引擎以及高水平人类行为克隆策略，同时具备 **亚毫秒级 System-1 CUDA-Graph 推理** 与 **C++17 精确双明牌残局求解** 能力。

---

## 核心亮点

- **2v2 对局全面横扫主流 SOTA 与竞赛基线**：
  - **System-2 深度搜索（`egger_search`）**：对阵 `DanKS_V3Pro` 取得 **12/12（100.0%）整场胜率 / 68.3% 单局胜率**；对阵 `DanZero` 取得 **12/12（100.0%）整场胜率 / 84.6% 单局胜率**。
  - **System-1 直觉策略（`egger`，BF16 CUDA Graphs）**：对阵 `DanKS_V3Pro` **13/16（81.2%）**、对阵 `DanKS_V3` **14/16（87.5%）**、对阵 `DanZero`（`89.4%` 单局）、`NJUPT`（`86.8%` 单局）与 `base5`（`92.2%` 单局）全部取得 **20/20（100.0%）** 整场胜率，单步决策延迟仅 **`0.45–3.67 ms`**。
- **严格盲测的零样本 1+1 人类队友泛化能力（Ad-Hoc Teamwork）**：
  - 与**训练期 100% 未见过的人类模型及人格变体**（仅用 50 局独立对局训练的 `Heldout50 Human`、激进型 `Aggressive`、保守型 `Conservative`、休闲型 `Casual T=0.8`、`Unseen v2 Human`）随机组队时，System-2 取得 **`100.0%`（12/12）**（`Heldout50 Human`）与 **`91.7%`**（`Aggressive Human`）的整场 Lift 胜率。
  - 在与 `DanKS_V3Pro` 分别搭档**完全相同的未见人类队友**进行 1+1 同台镜像对抗时，EggerZero v3 取得 **75.0%–91.7%** 的整场压制胜率。
- **零作弊信息隔离与 C++17 原生加速**：
  - 严格的私有还贡（`back`）牌面掩码与公共抗贡/进贡推理；带硬进贡牌锁定的 Sinkhorn/IPF 一致性世界采样；C++17 残局手牌结构分析器（120 个合法动作约 `70 µs`）；配备 26.2 万槽位 Zobrist 置换表的 4 人双明牌 Alpha-Beta 残局精确求解器（约 `5 ms/局面`）。

---

## 系统架构

```mermaid
flowchart LR
    subgraph Env["未修改的掼蛋规则引擎 (rlcard-guandan)"]
        S["公共局面 + 私有手牌 + 进还贡隐私掩码"]
    end

    subgraph Enc["状态编码与 C++17 残牌特征管线"]
        CP["14x54 规范花色x点数平面"]
        GF["96 维全局与各座连续过牌状态"]
        HT["1-Ply 因果历史序列 (L<=128, 7 离散 + 19 连续)"]
        CPP["C++17 _native_fast: 180 维动作与残牌最小步数/同花顺结构"]
    end

    subgraph Net["EggerZeroNet v3 (10,444,915 参数)"]
        CE["2D ConvResNet (1x5 顺子卷积 + 4x1 同花池化)"]
        TR["6 层 RoPE + QK-Norm + SwiGLU 因果 Transformer"]
        ST["状态融合主干 (384 维)"]
        PQ["双路 Policy Logits + 保守 Q 值头"]
        OR["梯度严格隔离的 Oracle 评价器 (训练与叶节点评估)"]
        AUX["3 座 54 牌信念头 + 暗手威胁头 + 下一步历史预测 (NTP)"]
    end

    subgraph Deploy["推理与搜索部署"]
        S1["System-1: BF16 CUDA-Graph 策略 + q_blend"]
        S2["System-2: 基于 NTP 散度的队友自适应 IS 搜索 + C++17 残局精确求解"]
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

### 四大核心设计（`v3`）

1. **零规则泄漏编码与 C++17 残牌结构分析器（[`egger/encoding.py`](egger/encoding.py)、[`egger/native_fast.cpp`](egger/native_fast.cpp)）**：
   - 采用规范 `14 × 54` 花色×点数二维平面（含精确的公共/私有已知进还贡牌平面）+ `96` 维全局特征（级牌/对局状态、手牌结构统计及四家连续过牌计数）。
   - 1-ply-per-token 因果历史编码（`MAX_HIST_LEN = 128`，`hist_disc [L, 7]`，`hist_cont [L, 19]`），在观测层面严格屏蔽队友/对手私有还贡牌（`back`）并做精确公开信息推导，确保训练与真实对局 100% 同分布。
   - 无损 `180` 维动作编码（`ACT_DIM = 180`）底层调用 `_native_fast.analyze_residual_batch`，实时计算出牌后的精确 `min_steps`、同花顺保留/拆散标志、小单张数、未配对三张、顺子数、炸弹威力、两步走完可达性、喂牌与对手危险度信号（无编译器时自动回退纯 Python 实现）。
2. **`EggerZeroNet v3` 主干网络（`10,444,915` 参数，[`egger/model.py`](egger/model.py)）**：
   - **2D 花色×点数 `CardPlaneEncoder`**：`1×5` 顺子核与 `4×1` 同花池化协同提取 `[4, 13]` 牌型拓扑，外加大小王 MLP。
   - **因果历史 Transformer**：6 层 Llama 风格 RoPE + QK-Norm + SwiGLU + Flash SDPA（`d_model=256`, `n_heads=8`, `d_ff=688`），支持分桶 BF16 CUDA-Graph 推理缓存（`_CudaGraphInferenceCache`）。
   - **双路 Policy + Q 动作打分头（`score_actions`）**：零拷贝 `torch.bmm` 牌面聚合 + SwiGLU 残差动作块，同步输出策略 `logits` 与保守 `q_vals`。
   - **严格梯度隔离的 Oracle 评价器（`evaluate_oracle`）** 与 **54 牌三家信念头（`predict_belief`）**、**威胁头（`threat_head`）**、**下一步世界模型（`predict_ntp`）**，支持在线计算队友行为散度（`compute_partner_ntp_nll`）。
   - **零初始化兼容升级加载器（`expand_state_dict_compat`）**：可将 `v1`/`v2` 权重无损迁移至 `v3` 网络（最大输出误差 `< 1e-5`）。
3. **人类兼容基座 → FCP 多群落 + SOTA 联赛强化学习（[`scripts/train_human_bc.py`](scripts/train_human_bc.py)、[`egger/actor_worker.py`](egger/actor_worker.py)、[`egger/trainer.py`](egger/trainer.py)）**：
   - **Stage 1（Human-BC 基座）**：基于 849 局真实人类升级赛对局（`444,973` 条决策，`100.00%` 精确复盘对齐）监督预训练，在 50 局留出测试集上达到 **`73.53%` Top-1 / `93.35%` Top-3** 人类动作预测准确率。
   - **Stage 2（分座 FCP + SOTA 直连联赛 RL）**：5 个高速 CPU Worker（`280` 路并发对局，混合 2v2 自博弈、含 `egger_v2` 与 `human_bc_v3` 的 PFSP 历史池、1+1 随机温度 Human-BC 协同对局、1+1 FCP 快照协同对局以及 `NJUPT`/`base5`）+ 2 个独立异步外部 SOTA 陪练 Worker（`12` 桌实时与 `DanKS_V3Pro`、`DanZero` 进行 2v2 与 1+1 对战），配合双 CUDA 流 BF16 训练器与 R-NaD EMA 磁力锚定（`ref_ema_decay=0.992`）。
4. **队友自适应 System-2 搜索 + C++17 精确残局求解（[`egger/search_core.py`](egger/search_core.py)、[`egger/search.py`](egger/search.py)、[`egger/native_fast.cpp`](egger/native_fast.cpp)）**：
   - Sinkhorn/IPF 隐含手牌世界采样（`sample_consistent_worlds`）内置已知进贡牌硬约束锁定。
   - 根节点应用帕累托资产安全掩码（Pareto Asset Safe Mask）与同花色策略等价去重。
   - **零样本在线队友自适应**：在搜索根节点利用 `compute_partner_ntp_nll` 评估队友既往出牌的策略散度，动态调节推演中队友采样温度（`0.20 → 1.15`）并启用均值-标准差风险厌恶聚合（`q_mean - risk_coef * q_std`）。
   - **C++17 精确双明牌残局求解器**：4 人 Alpha-Beta 极小极大搜索，共享 26.2 万槽位 Zobrist 置换表，精确建模接风规则与过 A 门槛收益（16 张以下残局平均耗时约 `5 ms/局面`）。

---

## 严格留出基准评测结果（Unseen Seeds）

旗舰模型：`checkpoints/egger_v3_sota/egger_v3_flagship_fp32.pt`（导出自 `egger_v3_sota` update `320`，累计训练 `17.15M` 决策 / `221.5k` 小局，`q_blend=0.3`）。  
外部参考基准：公开文献 `DanLM V1` 对 `DanZero` 为 `65.1%` 单局 / `97.5%` 整场，对 `NJUPT` 为 `81.9%` 单局 / `100.0%` 整场；`DanKS V3Pro` 使用官方预训练 `top10_selector_v3_online.pt` 权重及编译版 C++17 原生束搜索。

### 1. 2v2 竞技对抗评测（`base_seed=50000`，复式换位）

| EggerZero v3 模式 | 对手 | 整场局数（小局数） | 整场胜率 | 单局胜率 | 平均级数 | 单步延迟 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **System-2 搜索 (`egger_search`)** | `DanKS_V3Pro` | 12 (123) | **12/12 (100.0%)** | **84/123 (68.3%)** | **14.92 vs 6.33** | `147.2 ms/dec` |
| **System-2 搜索 (`egger_search`)** | `DanZero` | 12 (78) | **12/12 (100.0%)** | **66/78 (84.6%)** | **14.92 vs 1.75** | `125.2 ms/dec` |
| **System-2 搜索 (`egger_search`)** | `Human-BC (73.5% Top-1)` | 12 (121) | **8/12 (66.7%)** | **65/121 (53.7%)** | **12.25 vs 8.92** | `145.5 ms/dec` |
| **System-1 (`egger`, `q_blend=0.3`)** | `DanKS_V3Pro` | 16 (165) | **13/16 (81.2%)** | **106/165 (64.2%)** | **14.06 vs 7.94** | `3.62 ms/dec` |
| **System-1 (`egger`, `q_blend=0.3`)** | `DanKS_V3` | 16 (148) | **14/16 (87.5%)** | **101/148 (68.2%)** | **13.94 vs 6.12** | `3.67 ms/dec` |
| **System-1 (`egger`, `q_blend=0.3`)** | `DanZero` | 20 (132) | **20/20 (100.0%)** | **118/132 (89.4%)** | **14.85 vs 1.15** | `2.12 ms/dec` |
| **System-1 (`egger`, `q_blend=0.3`)** | `NJUPT` | 20 (136) | **20/20 (100.0%)** | **118/136 (86.8%)** | **14.85 vs 1.75** | `0.45 ms/dec` |
| **System-1 (`egger`, `q_blend=0.3`)** | `base5` | 20 (116) | **20/20 (100.0%)** | **107/116 (92.2%)** | **14.95 vs 0.65** | `0.47 ms/dec` |
| **System-1 (`egger`, `q_blend=0.3`)** | `Human-BC (73.5% Top-1)` | 20 (209) | **15/20 (75.0%)** | **132/209 (63.2%)** | **13.30 vs 8.05** | `0.55 ms/dec` |
| **System-1 (`egger`, `q_blend=0.3`)** | `Human-BC (T=0.8)` | 20 (194) | **18/20 (90.0%)** | **115/194 (59.3%)** | **13.80 vs 6.85** | `0.49 ms/dec` |
| **System-1 (`egger`, `q_blend=0.3`)** | `EggerZero v2` | 20 (190) | **19/20 (95.0%)** | **138/190 (72.6%)** | **14.75 vs 5.35** | `0.51 ms/dec` |

### 2. 严格盲测零样本 1+1 随机组队评测（`base_seed=60000`）

下表中的所有搭档在 EggerZero v3 训练期均 **100% 从未出现**：`Heldout50 Human` 为独立切分的 50 局人类对局训练的异构小模型；`Aggressive` / `Conservative` / `Casual` 模拟不同性格人类牌手风格；`Unseen v2 Human`（`71.8%` Top-1）、`DanKS_V3` 与 `PerfectDan` 均从未在 RL 阶段与 v3 同队或对抗。

| 1+1 盲测对局（镜像基线 = 50% Lift） | Egger v3 Sys-2 (`~49–72 ms`) | Egger v3 Sys-1 (`~0.5–3.8 ms`) | Egger v2 | `DanKS_V3Pro` |
| --- | --- | --- | --- | --- |
| **盲测 Lift：Heldout50 人类模型** | **100.0% 整场 / 64.3% 单局** (12g) | **75.0% 整场 / 62.1% 单局** (20g) | 55.0% / 49.3% | 41.7% / 46.2% |
| **盲测 Lift：激进型人类（Aggressive）** | **91.7% 整场 / 68.1% 单局** (12g) | **80.0% 整场 / 61.0% 单局** (20g) | 65.0% / 52.3% | — |
| **盲测 Lift：保守型人类（Conservative）** | — | **100.0% 整场 / 81.7% 单局** (20g) | 85.0% / 65.5% | — |
| **盲测 Lift：休闲型人类（Heldout50, `T=0.8`）** | — | **95.0% 整场 / 69.5% 单局** (20g) | — | — |
| **盲测 Lift：未见 v2 人类模型（`71.8%`）** | **83.3% 整场 / 60.8% 单局** (12g) | **90.0% 整场 / 65.3% 单局** (20g) | 60.0% / 53.1% | 66.7% / 51.6% |
| **盲测 Lift：未见 v2 休闲型（`T=0.8`）** | — | **95.0% 整场 / 75.8% 单局** (20g) | — | — |
| **盲测 Lift：未见 `DanKS_V3` / `PerfectDan`** | — | **66.7% / 100.0% 整场** (12g) | — | — |
| **1+1 Lift 搭档 `DanKS_V3Pro` / `DanZero` / `NJUPT`** | — | **68.8% / 95.0% / 100.0% 整场** | 62.5% / 62.5% / 93.8% | — |
| **1+1 盲测正面对决 `DanKS_V3Pro`（搭档 Heldout50）** | **75.0% 整场 / 64.9% 单局** (12g) | **75.0% 整场 / 60.0% 单局** (12g) | — | — |
| **1+1 盲测正面对决 `DanKS_V3Pro`（搭档 Unseen v2）** | — | **91.7% 整场 / 65.3% 单局** (12g) | — | — |
| **1+1 盲测正面对决 `DanKS_V3Pro`（搭档 Aggressive）** | — | **83.3% 整场 / 63.6% 单局** (12g) | — | — |
| **1+1 盲测正面对决 `DanKS_V3Pro`（搭档 Conserv.）** | — | **83.3% 整场 / 62.3% 单局** (12g) | — | — |

---

## 目录结构

```text
EggerZero/
├── egger/
│   ├── encoding.py          # 14x54 牌面平面、96 维全局状态、180 维动作编码与进还贡隐私掩码
│   ├── model.py             # EggerZeroNet v3、BF16 CUDA-Graph 缓存与 v1/v2->v3 兼容加载器
│   ├── search_core.py       # 零 Torch 依赖的 Sinkhorn 世界采样、NTP 自适应搜索与残局调度
│   ├── search.py            # System-2 搜索入口与批处理推理后端
│   ├── agent.py             # 可直接部署的 EggerZeroAgent（支持 System-1 与 System-2）
│   ├── actor_worker.py      # 纯 CPU/NumPy 并发采样 Worker（FCP 混战与外部 SOTA 陪练）
│   ├── trainer.py           # 异步双 CUDA 流 BF16 训练器（R-NaD EMA + PFSP 联赛）
│   ├── eval_runner.py       # 中心化 GPU Mega-Batch + 多进程并行评测引擎
│   ├── eval_worker.py       # 零 Torch 依赖的并行评测 Worker
│   ├── opponents.py         # 外部基线适配器（DanKS、PerfectDan、NJUPT、RLCard 基线）
│   └── native_fast.cpp      # C++17 残局牌型结构分析器与精确 Alpha-Beta 残局求解器
├── scripts/
│   ├── play_with_egger.py   # 终端交互式 1+1 真人联机：与 EggerZero v3 同队配合打牌
│   ├── eval_egger.py        # 支持 2v2 与 1+1 的复式换位评测脚本
│   ├── eval_sota_suite.py   # 全套 2v2 + 1+1 SOTA 竞技评测套件
│   ├── eval_blind_adhoc.py  # 严格盲测零样本 1+1 未见人类队友评测套件
│   ├── train_human_bc.py    # Stage-1 人类对局行为克隆（Human-BC）训练脚本
│   ├── train_egger.py       # Stage-2 FCP + SOTA 联赛强化学习训练脚本
│   └── benchmark_env_and_sota.py
├── tests/
│   └── test_egger.py        # 10 项核心不变量、CUDA-Graph、C++17 及端到端整局测试
├── third_party/
│   └── rlcard-guandan/      # 未修改的掼蛋规则环境子模块（MIT 协议）
├── setup.py                 # 可选 pybind11 C++17 原生扩展编译脚本
├── pyproject.toml           # 项目元信息与依赖配置
└── LICENSE                  # MIT 开源协议
```

---

## 安装与快速开始

### 1. 克隆仓库并安装依赖

```bash
git clone --recurse-submodules https://github.com/CNQQC/EggerZero.git
cd EggerZero

# 安装 PyTorch（推荐 CUDA 12+：https://pytorch.org/get-started/locally/）
# 安装未修改的掼蛋规则环境子模块与 EggerZero（自动尝试编译 C++17 加速模块）
pip install -e third_party/rlcard-guandan
pip install -e ".[dev]" --no-build-isolation
```

> **关于 C++17 原生扩展（`_native_fast`）**：若本机已安装 C++17 编译器（Windows MSVC / Linux GCC 或 Clang）与 `pybind11`，上述命令（或 `python setup.py build_ext --inplace`）会自动编译 [`egger/native_fast.cpp`](egger/native_fast.cpp) 为 `egger._native_fast`；若无编译环境，安装仍会正常完成并自动使用纯 Python 等价回退路径。

### 2. 下载旗舰预训练权重

前往 **[Release `v0.3.0`](https://github.com/CNQQC/EggerZero/releases/tag/v0.3.0)** 下载最新旗舰模型（历史 `v2` 版本权重位于 [`v0.1.0`](https://github.com/CNQQC/EggerZero/releases/tag/v0.1.0)）：

| Release | 文件名 | 大小 | 说明 |
| --- | --- | ---: | --- |
| `v0.3.0` | `egger_v3_flagship_fp32.pt` | ~40 MB | **推荐 EggerZero v3 旗舰权重**（FP32，update 320，开箱即用于 System-1 / System-2 / 人机联机） |
| `v0.1.0` | `egger_v2_p2_ema_fp32.pt` | ~42 MB | EggerZero v2 精简 FP32 EMA 推理权重 |
| `v0.1.0` | `egger_v2_p2_best.pt` | ~160 MB | EggerZero v2 完整训练断点（含优化器状态，支持 `--resume` 续训） |

将下载后的 `egger_v3_flagship_fp32.pt` 放置于 `checkpoints/egger_v3_sota/egger_v3_flagship_fp32.pt`。

### 3. 运行单元测试与规则引擎验证

```bash
python -m pytest tests/test_egger.py -v
python -m pytest third_party/rlcard-guandan/tests --ignore=third_party/rlcard-guandan/tests/test_gui_server.py
```

### 4. 在终端中与 EggerZero v3 组队打牌（1+1 真人联机）

```bash
# 0 号位 = 你，2 号位 = EggerZero v3（队友自适应搜索），1/3 号位 = DanZero（或 danks_v3pro / njupt）
python scripts/play_with_egger.py --ckpt checkpoints/egger_v3_sota/egger_v3_flagship_fp32.pt --opp danzero --search
```

### 5. 运行评测（2v2 与 1+1 盲测）

```bash
# 单项 2v2 对抗（System-2 搜索 vs DanZero）
python scripts/eval_egger.py --a egger_search:checkpoints/egger_v3_sota/egger_v3_flagship_fp32.pt --b danzero --seeds 6 --seed 50000 --q-blend 0.3

# 单项 1+1 随机组队（EggerZero + DanZero vs DanZero + DanZero）
python scripts/eval_egger.py --a egger:checkpoints/egger_v3_sota/egger_v3_flagship_fp32.pt --a2 danzero --b danzero --b2 danzero --seeds 10 --seed 50000 --q-blend 0.3

# 全套 2v2 + 1+1 SOTA 竞技评测
python scripts/eval_sota_suite.py --agent egger:checkpoints/egger_v3_sota/egger_v3_flagship_fp32.pt --q-blend 0.3 --base-seed 50000

# 严格盲测零样本 1+1 未见人类队友基准测试
python scripts/eval_blind_adhoc.py --agent egger_search:checkpoints/egger_v3_sota/egger_v3_flagship_fp32.pt --q-blend 0.3 --base-seed 60000
```

### 6. 从零复现训练（Human-BC → FCP + SOTA 联赛 RL）

```bash
# Stage 1：基于 KSCB 人类对局训练 Human-BC 基座（需本地准备 data/kscb/guandan_matches.jsonl.gz）
python scripts/train_human_bc.py --max-matches 849 --val-matches 50 --keep-prob 0.72 --epochs 5 --out weights/human_bc_v3

# Stage 2：多群落 FCP + 直连外部 SOTA 联赛强化学习
python scripts/train_egger.py --run-name egger_v3_sota --init-from-ema weights/human_bc_v3/best.pt --human-bc weights/human_bc_v3/best.pt --seed-opp checkpoints/egger_v2_p2/best.pt --actors 7 --ring 56 --sota-workers 2 --sota-ring 6 --eval-danks --max-updates 320
```

*（如无人类数据集，也可直接运行 `python scripts/train_egger.py --run-name egger_scratch --max-minutes 180` 进行纯自博弈冷启动训练。）*

---

## 开源协议与致谢

- 本项目基于 [MIT License](LICENSE) 开源。
- 掼蛋底层规则引擎与内置基线来自 [`Choysang/rlcard-guandan`](https://github.com/Choysang/rlcard-guandan)（MIT License）。
- 可选外部评测基线（`DanKS`、`DanLM`/`NJUPT`、`PerfectDan`）在本地配置对应仓库与权重后，通过 [`egger/opponents.py`](egger/opponents.py) 接入评估。

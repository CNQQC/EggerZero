"""Comprehensive SOTA Evaluation Suite for EggerZero: 2v2 + 1+1 Ad-Hoc Random Matchmaking.

Benchmarks an EggerZero candidate against:
  - 2v2: DanKS V3Pro, DanKS V3, DanZero, Human-BC (KSCB), NJUPT (#1 rule bot), base5
  - 1+1 Ad-Hoc Lift: (Egger + Partner) vs (Partner + Partner) for Partner in
        {Human-BC, Human-BC-temp0.8, DanKS V3Pro, DanZero, NJUPT, base5}
  - 1+1 Head-to-Head Mirror: (Egger + Human-BC) vs (DanKS V3Pro + Human-BC)
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

_ROOT = str(Path(__file__).resolve().parent.parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from egger.eval_runner import evaluate_matchup_fast
from egger.search_core import SearchConfig


def main() -> None:
    p = argparse.ArgumentParser(description="Run full 2v2 + 1+1 Ad-Hoc SOTA benchmark suite")
    p.add_argument("--agent", required=True, help="Primary EggerZero spec (e.g. egger_ema:checkpoints/egger_v2_p2/best.pt)")
    p.add_argument("--human-bc", type=str, default="weights/human_bc_v3/best.pt", help="Path to KSCB Human-BC checkpoint")
    p.add_argument("--prev-egger", type=str, default="", help="Optional previous EggerZero checkpoint to benchmark against")
    p.add_argument("--seeds", type=int, default=10, help="Duplicate seeds per matchup (x2 games)")
    p.add_argument("--danks-seeds", type=int, default=5, help="Duplicate seeds for DanKS matchups (x2 games)")
    p.add_argument("--base-seed", type=int, default=30000, help="Strictly held-out base seed")
    p.add_argument("--q-blend", type=float, default=0.5)
    p.add_argument("--worlds", type=int, default=20)
    p.add_argument("--endgame-worlds", type=int, default=32)
    p.add_argument("--top-m", type=int, default=8)
    p.add_argument("--depth", type=int, default=4)
    p.add_argument("--skip-prob", type=float, default=0.88)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--suite", type=str, default="all", choices=("all", "quick", "2v2", "adhoc"))
    p.add_argument("--out-json", type=str, default="")
    args = p.parse_args()

    scfg = SearchConfig(
        num_worlds=args.worlds,
        endgame_worlds=args.endgame_worlds,
        top_m=args.top_m,
        depth=args.depth,
        skip_prob_thresh=args.skip_prob,
    )
    human_spec = f"human_bc:{args.human_bc}"
    human_stoch = f"human_bc_temp:0.8:{args.human_bc}"
    has_human = Path(args.human_bc).is_file()

    matchups: list[tuple[str, str, str | None, str, str | None, int]] = []
    if args.suite in ("all", "2v2", "quick"):
        matchups.extend([
            ("2v2 vs DanKS_V3Pro", args.agent, None, "danks_v3pro", None, args.danks_seeds),
            ("2v2 vs DanZero", args.agent, None, "danzero", None, args.seeds),
            ("2v2 vs NJUPT", args.agent, None, "njupt", None, args.seeds),
            ("2v2 vs base5", args.agent, None, "base5", None, args.seeds),
        ])
        if has_human:
            matchups.append(("2v2 vs Human-BC", args.agent, None, human_spec, None, args.seeds))
            if args.suite != "quick":
                matchups.append(("2v2 vs Human-BC(T=0.8)", args.agent, None, human_stoch, None, args.seeds))
        if args.suite == "all":
            matchups.append(("2v2 vs DanKS_V3", args.agent, None, "danks_v3", None, args.danks_seeds))
        if args.prev_egger and Path(args.prev_egger).is_file():
            matchups.append(("2v2 vs Egger_v2", args.agent, None, f"egger_ema:{args.prev_egger}", None, args.seeds))

    if args.suite in ("all", "adhoc", "quick"):
        if has_human:
            matchups.append(("1+1 Lift w/ Human-BC", args.agent, human_spec, human_spec, human_spec, args.seeds))
            matchups.append(("1+1 Lift w/ Human-BC(T=0.8)", args.agent, human_stoch, human_stoch, human_stoch, args.seeds))
            matchups.append(("1+1 H2H vs DanKS_V3Pro (w/ Human-BC)", args.agent, human_spec, "danks_v3pro", human_spec, args.danks_seeds))
        matchups.extend([
            ("1+1 Lift w/ DanKS_V3Pro", args.agent, "danks_v3pro", "danks_v3pro", "danks_v3pro", args.danks_seeds),
            ("1+1 Lift w/ DanZero", args.agent, "danzero", "danzero", "danzero", args.seeds),
            ("1+1 Lift w/ NJUPT", args.agent, "njupt", "njupt", "njupt", args.seeds),
            ("1+1 Lift w/ base5", args.agent, "base5", "base5", "base5", args.seeds),
        ])

    summary: list[dict[str, Any]] = []
    t_all = time.perf_counter()
    print("=" * 92, flush=True)
    print(f"EggerZero SOTA Arena | agent={args.agent} | q_blend={args.q_blend} | base_seed={args.base_seed}", flush=True)
    print("=" * 92, flush=True)

    for idx, (title, a1, a2, b1, b2, n_seeds) in enumerate(matchups):
        print(f"\n>>> [{idx+1}/{len(matchups)}] {title}", flush=True)
        res = evaluate_matchup_fast(
            spec_a=a1,
            spec_b=b1,
            spec_a2=a2,
            spec_b2=b2,
            num_seeds=n_seeds,
            base_seed=args.base_seed + idx * 1000,
            device=args.device,
            search_cfg=scfg,
            q_blend=args.q_blend,
            workers=args.workers,
            verbose=True,
        )
        res["title"] = title
        summary.append(res)

    print("\n" + "=" * 92)
    print(f"SUMMARY TABLE (total wall={time.perf_counter()-t_all:.1f}s)")
    print(f"{'Matchup':38s} | {'Games':5s} | {'Game WR':8s} | {'Deal WR':8s} | {'Avg Rank':11s} | {'ms/dec':8s}")
    print("-" * 92)
    for r in summary:
        print(
            f"{r['title']:38s} | {r['games']:5d} | {r['a_game_wr']:7.1%}  | {r['a_deal_wr']:7.1%}  | "
            f"{r['a_avg_rank']:4.2f} v {r['b_avg_rank']:4.2f} | {r['a_ms']:7.2f}"
        )
    print("=" * 92, flush=True)

    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

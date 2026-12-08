"""Strictly Blind Zero-Shot 1 AI + 1 Unseen Human / External Teammate Benchmark.

Tests whether EggerZero v3 genuinely cooperates with teammates it has NEVER seen
during training (disjoint KSCB human matches, different architectures, shifted human
personas: aggressive/conservative/casual, and unseen cross-paradigm AIs).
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
    p = argparse.ArgumentParser(description="Blind Zero-Shot 1 AI + 1 Unseen Human Teammate Benchmark")
    p.add_argument("--agent", required=True, help="Agent spec to evaluate")
    p.add_argument("--blind-heldout", type=str, default="weights/human_blind_heldout50/best.pt")
    p.add_argument("--blind-v2", type=str, default="weights/human_bc/best.pt")
    p.add_argument("--seeds", type=int, default=10, help="Duplicate seeds (x2 games) for GPU human teammates")
    p.add_argument("--slow-seeds", type=int, default=6, help="Duplicate seeds (x2 games) for CPU/search matchups")
    p.add_argument("--base-seed", type=int, default=60000, help="Strictly held-out base seed")
    p.add_argument("--q-blend", type=float, default=0.3)
    p.add_argument("--worlds", type=int, default=20)
    p.add_argument("--endgame-worlds", type=int, default=32)
    p.add_argument("--top-m", type=int, default=8)
    p.add_argument("--depth", type=int, default=4)
    p.add_argument("--skip-prob", type=float, default=0.88)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--mode", type=str, default="full", choices=("full", "fast"))
    p.add_argument("--out-json", type=str, default="")
    args = p.parse_args()

    scfg = SearchConfig(
        num_worlds=args.worlds,
        endgame_worlds=args.endgame_worlds,
        top_m=args.top_m,
        depth=args.depth,
        skip_prob_thresh=args.skip_prob,
    )

    h50 = f"human_bc:{args.blind_heldout}"
    h50_casual = f"human_bc_temp:0.8:{args.blind_heldout}"
    h50_agg = f"human_persona:-0.8:0.8:0.6:{args.blind_heldout}"
    h50_cons = f"human_persona:0.9:-0.6:0.6:{args.blind_heldout}"
    hv2 = f"human_bc:{args.blind_v2}"
    hv2_casual = f"human_bc_temp:0.8:{args.blind_v2}"

    is_search = "search" in args.agent
    n_gpu = args.slow_seeds if is_search else args.seeds
    n_slow = args.slow_seeds

    matchups: list[tuple[str, str, str, str, str, int]] = [
        # 1+1 Zero-Shot Lift: (Agent + UnseenPartner) vs (UnseenPartner + UnseenPartner)
        ("1+1 Blind Lift: Heldout50 Human", args.agent, h50, h50, h50, n_gpu),
        ("1+1 Blind Lift: Heldout50 Casual(T=0.8)", args.agent, h50_casual, h50_casual, h50_casual, n_gpu),
        ("1+1 Blind Lift: Aggressive Human", args.agent, h50_agg, h50_agg, h50_agg, n_gpu),
        ("1+1 Blind Lift: Conservative Human", args.agent, h50_cons, h50_cons, h50_cons, n_gpu),
        ("1+1 Blind Lift: Unseen v2 Human(71.8%)", args.agent, hv2, hv2, hv2, n_gpu),
        ("1+1 Blind Lift: Unseen v2 Casual(T=0.8)", args.agent, hv2_casual, hv2_casual, hv2_casual, n_gpu),
    ]
    if args.mode == "full":
        matchups.extend([
            ("1+1 Blind Lift: Unseen DanKS_V3", args.agent, "danks_v3", "danks_v3", "danks_v3", n_slow),
            ("1+1 Blind Lift: Unseen PerfectDan", args.agent, "perfectdan", "perfectdan", "perfectdan", n_slow),
            # 1+1 Blind Head-to-Head vs DanKS_V3Pro with the EXACT SAME unseen human teammate!
            ("1+1 Blind H2H vs DanKSPro (Heldout50)", args.agent, h50, "danks_v3pro", h50, n_slow),
            ("1+1 Blind H2H vs DanKSPro (Unseen v2)", args.agent, hv2, "danks_v3pro", hv2, n_slow),
            ("1+1 Blind H2H vs DanKSPro (Aggressive)", args.agent, h50_agg, "danks_v3pro", h50_agg, n_slow),
            ("1+1 Blind H2H vs DanKSPro (Conserv.)", args.agent, h50_cons, "danks_v3pro", h50_cons, n_slow),
        ])
    else:
        matchups.extend([
            ("1+1 Blind H2H vs DanKSPro (Heldout50)", args.agent, h50, "danks_v3pro", h50, n_slow),
            ("1+1 Blind H2H vs DanKSPro (Unseen v2)", args.agent, hv2, "danks_v3pro", hv2, n_slow),
        ])

    summary: list[dict[str, Any]] = []
    t_all = time.perf_counter()
    print("=" * 96, flush=True)
    print(f"EggerZero BLIND 1+1 Ad-Hoc Benchmark | agent={args.agent} | q_blend={args.q_blend} | seed={args.base_seed}", flush=True)
    print("=" * 96, flush=True)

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

    print("\n" + "=" * 96)
    print(f"BLIND 1+1 SUMMARY TABLE (total wall={time.perf_counter()-t_all:.1f}s)")
    print(f"{'Blind Matchup (100% Unseen Teammate)':42s} | {'Games':5s} | {'Game WR':8s} | {'Deal WR':8s} | {'Avg Rank':11s} | {'ms/dec':7s}")
    print("-" * 96)
    for r in summary:
        print(
            f"{r['title']:42s} | {r['games']:5d} | {r['a_game_wr']:7.1%}  | {r['a_deal_wr']:7.1%}  | "
            f"{r['a_avg_rank']:4.2f} v {r['b_avg_rank']:4.2f} | {r['a_ms']:7.2f}"
        )
    print("=" * 96, flush=True)

    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

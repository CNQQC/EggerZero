"""Duplicate-seed, seat-swapped tournament evaluator for EggerZero vs SOTA baselines.

Uses pure-CPU worker processes + a centralized RTX BF16 GPU mega-batch server
(or an in-process batched ring for `--workers 1` System-1) to saturate both
multi-core CPUs and GPU tensor cores.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import sys
from pathlib import Path
from typing import Any

_ROOT = str(Path(__file__).resolve().parent.parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from egger.eval_runner import evaluate_matchup_fast
from egger.search import SearchConfig


def evaluate_matchup(
    spec_a: str,
    spec_b: str,
    num_seeds: int,
    base_seed: int,
    device: str,
    search_cfg: SearchConfig,
    q_blend: float = 0.0,
    use_q_only: bool = False,
    workers: int = 0,
    show_progress: bool = False,
    spec_a2: str | None = None,
    spec_b2: str | None = None,
) -> dict[str, Any]:
    return evaluate_matchup_fast(
        spec_a=spec_a,
        spec_b=spec_b,
        num_seeds=num_seeds,
        base_seed=base_seed,
        device=device,
        search_cfg=search_cfg,
        q_blend=q_blend,
        use_q_only=use_q_only,
        workers=workers,
        show_progress=show_progress,
        verbose=True,
        spec_a2=spec_a2,
        spec_b2=spec_b2,
    )


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate EggerZero against baselines (2v2 and 1+1 ad-hoc)")
    p.add_argument(
        "--a",
        required=True,
        help="Team A seat-1 spec: egger:<path>, egger_ema:<path>, egger_search_ema:<path>, human_bc:<path>, danks_v3, danks_v3pro, danzero, perfectdan, base5, random",
    )
    p.add_argument("--a2", type=str, default=None, help="Optional Team A partner spec (default: same as --a)")
    p.add_argument("--b", required=True, help="Team B seat-1 spec")
    p.add_argument("--b2", type=str, default=None, help="Optional Team B partner spec (default: same as --b)")
    p.add_argument("--seeds", type=int, default=5, help="Number of duplicate seeds (x2 for seat swap)")
    p.add_argument("--seed", type=int, default=7000)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument(
        "--workers",
        type=int,
        default=0,
        help="Parallel CPU eval workers (0=auto: cpu_count-1, 1=single-process)",
    )
    p.add_argument("--progress", action="store_true", help="Print per-game completion progress")
    p.add_argument("--worlds", type=int, default=20)
    p.add_argument("--endgame-worlds", type=int, default=32)
    p.add_argument("--top-m", type=int, default=6)
    p.add_argument("--depth", type=int, default=4)
    p.add_argument("--endgame-depth", type=int, default=24)
    p.add_argument("--skip-thresh", type=float, default=0.88)
    p.add_argument("--opp-temp", type=float, default=1.0)
    p.add_argument("--prior-weight", type=float, default=0.12)
    p.add_argument("--search-q-blend", type=float, default=0.5)
    p.add_argument("--q-blend", type=float, default=0.0)
    p.add_argument("--use-q-only", action="store_true")
    args = p.parse_args()

    scfg = SearchConfig(
        num_worlds=args.worlds,
        endgame_worlds=args.endgame_worlds,
        top_m=args.top_m,
        depth=args.depth,
        endgame_depth=args.endgame_depth,
        skip_prob_thresh=args.skip_thresh,
        opp_temp=args.opp_temp,
        prior_weight=args.prior_weight,
        q_blend=args.search_q_blend,
    )
    evaluate_matchup(
        args.a,
        args.b,
        args.seeds,
        args.seed,
        args.device,
        scfg,
        q_blend=args.q_blend,
        use_q_only=args.use_q_only,
        workers=args.workers,
        show_progress=args.progress,
        spec_a2=args.a2,
        spec_b2=args.b2,
    )


if __name__ == "__main__":
    main()

"""CLI entry point for training EggerZero on RTX 5080."""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import sys
from pathlib import Path

_ROOT = str(Path(__file__).resolve().parent.parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from egger.model import ModelConfig
from egger.trainer import EggerTrainer, TrainConfig


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train EggerZero self-play RL model")
    p.add_argument("--run-name", type=str, default="egger_v2_p2")
    p.add_argument("--actors", type=int, default=7)
    p.add_argument("--ring", type=int, default=56)
    p.add_argument("--rollout-size", type=int, default=32768)
    p.add_argument("--minibatch-size", type=int, default=256)
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--ppo-epochs", type=int, default=1)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--min-lr", type=float, default=3e-5)
    p.add_argument("--warmup-updates", type=int, default=15)
    p.add_argument("--cosine-updates", type=int, default=700)
    p.add_argument("--oracle-lr-scale", type=float, default=0.35)
    p.add_argument("--value-subsample", type=float, default=0.25)
    p.add_argument("--value-label-smoothing", type=float, default=0.08)
    p.add_argument("--kl-coef", type=float, default=0.015)
    p.add_argument("--ent-start", type=float, default=0.025)
    p.add_argument("--ent-end", type=float, default=0.004)
    p.add_argument("--eval-q-blend", type=float, default=0.5)
    p.add_argument("--q-loss-weight", type=float, default=1.0)
    p.add_argument("--ref-ema-decay", type=float, default=0.992)
    p.add_argument("--league-prob", type=float, default=0.16)
    p.add_argument("--adhoc-human-prob", type=float, default=0.24)
    p.add_argument("--adhoc-fcp-prob", type=float, default=0.14)
    p.add_argument("--fast-ext-prob", type=float, default=0.08)
    p.add_argument("--sota-workers", type=int, default=0)
    p.add_argument("--sota-ring", type=int, default=8)
    p.add_argument("--eval-danks", action="store_true")
    p.add_argument("--max-updates", type=int, default=100000)
    p.add_argument("--max-minutes", type=float, default=0.0)
    p.add_argument("--eval-interval", type=int, default=50)
    p.add_argument("--save-interval", type=int, default=50)
    p.add_argument("--snapshot-interval", type=int, default=50)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--small", action="store_true")
    p.add_argument("--no-bf16", action="store_true")
    p.add_argument("--resume", type=str, default=None)
    p.add_argument("--init-from-ema", type=str, default=None)
    p.add_argument("--human-bc", type=str, default=None, help="Frozen Human-BC checkpoint for 1+1 co-play")
    p.add_argument("--seed-opp", type=str, action="append", default=None, help="Pinned seed league opponent ckpt(s)")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    tcfg = TrainConfig(
        run_name=args.run_name,
        actors=args.actors,
        ring_size=args.ring,
        rollout_size=args.rollout_size,
        minibatch_size=args.minibatch_size,
        grad_accum=args.grad_accum,
        ppo_epochs=args.ppo_epochs,
        lr=args.lr,
        min_lr=args.min_lr,
        warmup_updates=args.warmup_updates,
        cosine_updates=args.cosine_updates,
        oracle_lr_scale=args.oracle_lr_scale,
        value_subsample=args.value_subsample,
        value_label_smoothing=args.value_label_smoothing,
        kl_coef=args.kl_coef,
        ent_start=args.ent_start,
        ent_end=args.ent_end,
        eval_q_blend=args.eval_q_blend,
        q_loss_weight=args.q_loss_weight,
        ref_ema_decay=args.ref_ema_decay,
        league_prob=args.league_prob,
        adhoc_human_prob=args.adhoc_human_prob,
        adhoc_fcp_prob=args.adhoc_fcp_prob,
        fast_ext_prob=args.fast_ext_prob,
        sota_workers=args.sota_workers,
        sota_ring_size=args.sota_ring,
        eval_danks=args.eval_danks,
        max_updates=args.max_updates,
        max_minutes=args.max_minutes,
        eval_interval=args.eval_interval,
        save_interval=args.save_interval,
        snapshot_interval=args.snapshot_interval,
        seed=args.seed,
        use_bf16=not args.no_bf16,
    )
    mcfg = ModelConfig.small() if args.small else ModelConfig()
    trainer = EggerTrainer(
        tcfg,
        mcfg=mcfg,
        resume_path=args.resume,
        init_from_ema=args.init_from_ema,
        human_bc_path=args.human_bc,
        seed_opp_paths=args.seed_opp,
    )
    trainer.train()


if __name__ == "__main__":
    main()

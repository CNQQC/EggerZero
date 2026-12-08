"""RTX 5080 BF16 batched self-play inference server and PPO/R-NaD learner for EggerZero."""

from __future__ import annotations

import copy
import math
import multiprocessing as mp
import queue
import random
import threading
import time
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from multiprocessing.connection import Connection, wait
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter

from egger.actor_worker import actor_worker_loop
from egger.encoding import HIST_CONT_DIM, HIST_DISC_DIM
from egger.model import (
    EggerZeroNet,
    ModelConfig,
    expand_state_dict_compat,
    segmented_entropy_and_kl,
    segmented_log_softmax,
    segmented_sample,
)


@dataclass
class TrainConfig:
    run_name: str = "egger_v2_p2"
    actors: int = 7
    ring_size: int = 56
    rollout_size: int = 32768
    minibatch_size: int = 256
    grad_accum: int = 8
    ppo_epochs: int = 1
    lr: float = 2e-4
    min_lr: float = 3e-5
    warmup_updates: int = 15
    cosine_updates: int = 700
    weight_decay: float = 3e-4
    oracle_lr_scale: float = 0.35
    oracle_weight_decay: float = 3e-3
    value_label_smoothing: float = 0.08
    value_subsample: float = 0.25
    q_l2_weight: float = 0.01
    q_consist_weight: float = 0.05
    eval_q_blend: float = 0.5
    clip_eps: float = 0.2
    kl_coef: float = 0.015
    ent_start: float = 0.025
    ent_end: float = 0.004
    q_loss_weight: float = 1.0
    belief_weight: float = 0.35
    threat_weight: float = 0.08
    ntp_weight: float = 0.10
    gamma: float = 1.0
    gae_lambda: float = 0.92
    ref_ema_decay: float = 0.992
    mixed_level_prob: float = 0.5
    league_prob: float = 0.16
    adhoc_human_prob: float = 0.24
    adhoc_fcp_prob: float = 0.14
    fast_ext_prob: float = 0.08
    sota_workers: int = 0
    sota_ring_size: int = 8
    eval_danks: bool = False
    opp_switch_interval: int = 10
    snapshot_interval: int = 50
    eval_interval: int = 50
    save_interval: int = 50
    max_updates: int = 100000
    max_minutes: float = 0.0
    seed: int = 42
    device: str = "cuda"
    use_bf16: bool = True
    ckpt_dir: str = "checkpoints"
    log_dir: str = "runs"


def _collate_batch(
    items: list[dict[str, Any]],
    device: torch.device,
    include_targets: bool = False,
) -> dict[str, torch.Tensor]:
    B = len(items)
    card_planes = torch.from_numpy(np.stack([x["card_planes"] for x in items])).to(
        device=device, dtype=torch.float32, non_blocking=True
    )
    global_feat = torch.from_numpy(np.stack([x["global_feat"] for x in items])).to(
        device=device, dtype=torch.float32, non_blocking=True
    )
    oracle_cards = torch.from_numpy(np.stack([x["oracle_cards"] for x in items])).to(
        device=device, dtype=torch.float32, non_blocking=True
    )

    hist_lens = [int(x["hist_disc"].shape[0]) for x in items]
    max_l = max(hist_lens) if hist_lens else 0
    hist_disc_np = np.zeros((B, max_l, HIST_DISC_DIM), dtype=np.int16)
    hist_cont_np = np.zeros((B, max_l, HIST_CONT_DIM), dtype=np.float16)
    for i, x in enumerate(items):
        l_i = hist_lens[i]
        if l_i > 0:
            hist_disc_np[i, :l_i] = x["hist_disc"]
            hist_cont_np[i, :l_i] = x["hist_cont"]

    hist_disc = torch.from_numpy(hist_disc_np).to(device=device, non_blocking=True)
    hist_cont = torch.from_numpy(hist_cont_np).to(
        device=device, dtype=torch.float32, non_blocking=True
    )
    hist_len = torch.tensor(hist_lens, dtype=torch.long, device=device)

    act_list = [x["action_feats"] for x in items]
    act_lens = [int(a.shape[0]) for a in act_list]
    max_actions = max(act_lens) if act_lens else 1
    action_feats = torch.from_numpy(np.concatenate(act_list, axis=0)).to(
        device=device, dtype=torch.float32, non_blocking=True
    )
    offsets_np = np.zeros(B + 1, dtype=np.int64)
    np.cumsum(act_lens, out=offsets_np[1:])
    offsets = torch.from_numpy(offsets_np).to(device=device, non_blocking=True)
    batch_idx = torch.repeat_interleave(
        torch.arange(B, device=device, dtype=torch.long),
        torch.tensor(act_lens, device=device, dtype=torch.long),
    )

    out: dict[str, Any] = {
        "card_planes": card_planes,
        "global_feat": global_feat,
        "oracle_cards": oracle_cards,
        "hist_disc": hist_disc,
        "hist_cont": hist_cont,
        "hist_len": hist_len,
        "action_feats": action_feats,
        "batch_idx": batch_idx,
        "offsets": offsets,
        "max_actions": max_actions,
    }
    if include_targets:
        out["action_idx"] = torch.tensor([x["action_idx"] for x in items], dtype=torch.long, device=device)
        out["old_lp"] = torch.tensor([x["log_prob"] for x in items], dtype=torch.float32, device=device)
        out["adv"] = torch.tensor([x["adv"] for x in items], dtype=torch.float32, device=device)
        out["v_target"] = torch.tensor([x["v_target"] for x in items], dtype=torch.float32, device=device)
        out["act_counts"] = torch.tensor(act_lens, dtype=torch.float32, device=device)
        out["y_deal"] = torch.tensor([x["y_deal"] for x in items], dtype=torch.long, device=device)
        out["match_target"] = torch.tensor(
            [x["match_target"] for x in items], dtype=torch.float32, device=device
        )
        out["has_choice"] = torch.tensor(
            [1.0 if x["has_choice"] else 0.0 for x in items], dtype=torch.float32, device=device
        )
        if "ref_lp" in items[0]:
            out["ref_lp"] = torch.from_numpy(
                np.concatenate([x["ref_lp"] for x in items], axis=0)
            ).to(device=device, dtype=torch.float32, non_blocking=True)
    return out


def _compute_threat_targets(oracle_cards: torch.Tensor, card_planes: torch.Tensor) -> torch.Tensor:
    """Derive [B, 3, 3] threat labels (has_bomb, has_joker, has_wildcard) from oracle_cards."""
    B = oracle_cards.size(0)
    cnt = oracle_cards.float().permute(0, 2, 1) * 2.0  # [B, 54, 3]
    # Natural 4+ card bomb in any rank (0..12) or 4-joker bomb
    rank_sums = cnt[:, :52, :].view(B, 4, 13, 3).sum(dim=1)  # [B, 13, 3]
    joker_sum = cnt[:, 52:54, :].sum(dim=1)  # [B, 3]
    has_bomb = ((rank_sums.amax(dim=1) >= 4.0) | (joker_sum >= 4.0)).float()
    has_joker = (joker_sum >= 1.0).float()
    wc_mask = card_planes[:, 10, :].float().unsqueeze(-1)  # [B, 54, 1]
    has_wc = ((cnt * wc_mask).sum(dim=1) >= 1.0).float()
    return torch.stack([has_bomb, has_joker, has_wc], dim=-1)  # [B, 3, 3]


def _sample_with_temps(
    logits: torch.Tensor,
    batch_idx: torch.Tensor,
    offsets: torch.Tensor,
    temps: list[float],
) -> torch.Tensor:
    """Vectorized per-item temperature sampling (exact greedy when temp <= 0.0)."""
    B = len(temps)
    t_arr = torch.tensor(temps, dtype=torch.float32, device=logits.device)
    is_greedy = t_arr <= 0.0
    eff_t = torch.where(is_greedy, torch.ones_like(t_arr), t_arr)
    scaled = logits.float() / eff_t[batch_idx]
    lp, _ = segmented_log_softmax(scaled, batch_idx, B)
    N = lp.numel()
    u = torch.rand(N, device=lp.device, dtype=torch.float32).clamp_(1e-6, 1.0 - 1e-6)
    gumbel = -torch.log(-torch.log(u))
    scores = torch.where(is_greedy[batch_idx], lp, lp + gumbel)
    max_s = torch.full((B,), -1e9, device=lp.device, dtype=torch.float32)
    max_s.scatter_reduce_(0, batch_idx, scores, reduce="amax", include_self=True)
    is_max = scores >= max_s[batch_idx]
    pos = torch.arange(N, device=lp.device, dtype=torch.long)
    cand = torch.where(is_max, pos, torch.full_like(pos, N))
    chosen_global = torch.full((B,), N, device=lp.device, dtype=torch.long)
    chosen_global.scatter_reduce_(0, batch_idx, cand, reduce="amin", include_self=True)
    chosen_global = torch.minimum(chosen_global, offsets[1:] - 1)
    return chosen_global - offsets[:-1]


class EggerTrainer:
    def __init__(
        self,
        tcfg: TrainConfig,
        mcfg: Optional[ModelConfig] = None,
        resume_path: Optional[str] = None,
        init_from_ema: Optional[str] = None,
        human_bc_path: Optional[str] = None,
        seed_opp_paths: Optional[list[str]] = None,
    ) -> None:
        self.tcfg = tcfg
        self.mcfg = mcfg or ModelConfig()
        self.device = torch.device(tcfg.device if torch.cuda.is_available() else "cpu")
        self.amp_enabled = tcfg.use_bf16 and self.device.type == "cuda"

        if self.device.type == "cuda":
            torch.set_float32_matmul_precision("high")

        torch.manual_seed(tcfg.seed)
        np.random.seed(tcfg.seed)
        random.seed(tcfg.seed)

        self.model = EggerZeroNet(self.mcfg).to(self.device)
        self.infer_model = copy.deepcopy(self.model).to(self.device).eval()
        self.ref_model = copy.deepcopy(self.model).to(self.device).eval()
        self.opp_model = copy.deepcopy(self.model).to(self.device).eval()
        for p in self.infer_model.parameters():
            p.requires_grad_(False)
        for p in self.ref_model.parameters():
            p.requires_grad_(False)
        for p in self.opp_model.parameters():
            p.requires_grad_(False)

        self.human_model: Optional[EggerZeroNet] = None
        self.eval_human_model: Optional[EggerZeroNet] = None
        if human_bc_path:
            h_ckpt = torch.load(human_bc_path, map_location=self.device, weights_only=False)
            h_raw = h_ckpt.get("ref_state_dict", h_ckpt["model_state_dict"])
            self.human_model = EggerZeroNet(self.mcfg).to(self.device).eval()
            self.human_model.load_state_dict(expand_state_dict_compat(self.human_model, h_raw))
            for p in self.human_model.parameters():
                p.requires_grad_(False)
            self.eval_human_model = copy.deepcopy(self.human_model).to(self.device).eval()
            print(f"[EggerTrainer] Loaded frozen Human-BC co-play model from {human_bc_path}", flush=True)

        oracle_prefixes = (
            "oracle_card_encoder.",
            "v_oracle_trunk.",
            "v_oracle_dist.",
            "v_oracle_match.",
        )
        oracle_params = [
            p for n, p in self.model.named_parameters() if n.startswith(oracle_prefixes)
        ]
        main_params = [
            p for n, p in self.model.named_parameters() if not n.startswith(oracle_prefixes)
        ]
        self.optimizer = torch.optim.AdamW(
            [
                {
                    "params": main_params,
                    "lr": tcfg.lr,
                    "weight_decay": tcfg.weight_decay,
                    "lr_scale": 1.0,
                },
                {
                    "params": oracle_params,
                    "lr": tcfg.lr * tcfg.oracle_lr_scale,
                    "weight_decay": tcfg.oracle_weight_decay,
                    "lr_scale": tcfg.oracle_lr_scale,
                },
            ]
        )
        self.update_step = 0
        self.total_decisions = 0
        self.total_deals = 0
        self.total_games = 0
        self.best_eval_wr = -1.0
        self.league_pool: list[dict[str, Any]] = []
        self.active_opp_idx = 0
        self._league_lock = threading.Lock()

        self.ckpt_root = Path(tcfg.ckpt_dir) / tcfg.run_name
        self.ckpt_root.mkdir(parents=True, exist_ok=True)
        self.log_root = Path(tcfg.log_dir) / tcfg.run_name
        self.writer = SummaryWriter(log_dir=str(self.log_root))

        if resume_path:
            self.load_checkpoint(resume_path)
        elif init_from_ema:
            self.init_from_ema_checkpoint(init_from_ema)
        else:
            self.league_pool.append(
                {
                    "sd": {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()},
                    "step": 0,
                    "wr": 0.5,
                    "deals": 0,
                    "pinned": False,
                }
            )

        # Pin Human-BC and any extra seed opponents (e.g. egger_v2_p2) permanently into PFSP pool
        if self.human_model is not None:
            self.league_pool.append(
                {
                    "sd": {k: v.detach().cpu().clone() for k, v in self.human_model.state_dict().items()},
                    "step": -1,
                    "wr": 0.5,
                    "deals": 0,
                    "pinned": True,
                }
            )
        if seed_opp_paths:
            for spath in seed_opp_paths:
                s_ckpt = torch.load(spath, map_location="cpu", weights_only=False)
                s_raw = s_ckpt.get("ref_state_dict", s_ckpt["model_state_dict"])
                s_exp = expand_state_dict_compat(self.model, s_raw)
                self.league_pool.append(
                    {
                        "sd": {k: v.detach().cpu().clone() for k, v in s_exp.items()},
                        "step": -2,
                        "wr": 0.4,  # prioritize strong seed opponent in PFSP!
                        "deals": 0,
                        "pinned": True,
                    }
                )
                print(f"[EggerTrainer] Pinned seed league opponent from {spath}", flush=True)
            # Start active opp_model on the strongest pinned seed opponent
            self.active_opp_idx = len(self.league_pool) - 1
            self.opp_model.load_state_dict(
                {k: v.to(self.device) for k, v in self.league_pool[self.active_opp_idx]["sd"].items()}
            )

    def save_checkpoint(self, filename: str) -> Path:
        path = self.ckpt_root / filename
        torch.save(
            {
                "model_state_dict": self.model.state_dict(),
                "ref_state_dict": self.ref_model.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "model_config": asdict(self.mcfg),
                "train_config": asdict(self.tcfg),
                "update_step": self.update_step,
                "total_decisions": self.total_decisions,
                "total_deals": self.total_deals,
                "total_games": self.total_games,
                "best_eval_wr": self.best_eval_wr,
            },
            path,
        )
        return path

    def init_from_ema_checkpoint(self, path: str) -> None:
        """Warm-start weights from a checkpoint's EMA ref_state_dict with fresh schedule & optimizer."""
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        raw_sd = ckpt.get("ref_state_dict", ckpt["model_state_dict"])
        ema_sd = expand_state_dict_compat(self.model, raw_sd)
        self.model.load_state_dict(ema_sd)
        self.ref_model.load_state_dict(ema_sd)
        self.infer_model.load_state_dict(ema_sd)
        self.opp_model.load_state_dict(ema_sd)
        self.update_step = 0
        self.league_pool.append(
            {
                "sd": {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()},
                "step": 0,
                "wr": 0.5,
                "deals": 0,
            }
        )
        self.active_opp_idx = len(self.league_pool) - 1

    def load_checkpoint(self, path: str) -> None:
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        sd = expand_state_dict_compat(self.model, ckpt["model_state_dict"])
        self.model.load_state_dict(sd)
        if "ref_state_dict" in ckpt:
            self.ref_model.load_state_dict(expand_state_dict_compat(self.ref_model, ckpt["ref_state_dict"]))
        else:
            self.ref_model.load_state_dict(sd)
        shapes_match = all(
            k in ckpt["model_state_dict"] and ckpt["model_state_dict"][k].shape == v.shape
            for k, v in self.model.state_dict().items()
        )
        if shapes_match and "optimizer_state_dict" in ckpt:
            opt_sd = ckpt["optimizer_state_dict"]
            if len(opt_sd.get("param_groups", [])) == len(self.optimizer.param_groups):
                self.optimizer.load_state_dict(opt_sd)
        self.update_step = int(ckpt.get("update_step", 0))
        self.total_decisions = int(ckpt.get("total_decisions", 0))
        self.total_deals = int(ckpt.get("total_deals", 0))
        self.total_games = int(ckpt.get("total_games", 0))
        self.best_eval_wr = float(ckpt.get("best_eval_wr", -1.0))
        self.infer_model.load_state_dict(self.model.state_dict())
        self.opp_model.load_state_dict(self.model.state_dict())
        self.league_pool.append(
            {
                "sd": {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()},
                "step": self.update_step,
                "wr": 0.5,
                "deals": 0,
            }
        )
        self.active_opp_idx = len(self.league_pool) - 1

    @torch.no_grad()
    def _infer_requests(
        self, reqs: list[dict[str, Any]]
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        B = len(reqs)
        act_idx_out = np.zeros(B, dtype=np.int64)
        lp_out = np.zeros(B, dtype=np.float32)
        vora_out = np.zeros(B, dtype=np.float32)
        vloc_out = np.zeros(B, dtype=np.float32)

        learner_pos = [i for i, r in enumerate(reqs) if r["policy_slot"] == 0]
        opp_pos = [i for i, r in enumerate(reqs) if r["policy_slot"] == 1]
        human_pos = [i for i, r in enumerate(reqs) if r["policy_slot"] == 2]

        self.infer_model.eval()
        if learner_pos:
            sub = [reqs[i] for i in learner_pos]
            batch = _collate_batch(sub, self.device, include_targets=False)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self.amp_enabled):
                out = self.infer_model.forward_act(
                    batch["card_planes"],
                    batch["global_feat"],
                    batch["hist_disc"],
                    batch["hist_cont"],
                    batch["hist_len"],
                    batch["action_feats"],
                    batch["batch_idx"],
                    oracle_cards=batch["oracle_cards"],
                    compute_belief=False,
                    offsets=batch["offsets"],
                    max_actions=batch["max_actions"],
                )
            log_probs, _ = segmented_log_softmax(out["logits"], batch["batch_idx"], len(sub))
            chosen, chosen_lp = segmented_sample(
                log_probs, batch["batch_idx"], batch["offsets"], greedy=False
            )
            idx_arr = np.asarray(learner_pos, dtype=np.int64)
            act_idx_out[idx_arr] = chosen.cpu().numpy()
            lp_out[idx_arr] = chosen_lp.cpu().numpy()
            vora_out[idx_arr] = out["v_oracle"].cpu().numpy()
            vloc_out[idx_arr] = out["v_local"].cpu().numpy()

        if opp_pos:
            sub = [reqs[i] for i in opp_pos]
            batch = _collate_batch(sub, self.device, include_targets=False)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self.amp_enabled):
                out = self.opp_model.forward_act(
                    batch["card_planes"],
                    batch["global_feat"],
                    batch["hist_disc"],
                    batch["hist_cont"],
                    batch["hist_len"],
                    batch["action_feats"],
                    batch["batch_idx"],
                    oracle_cards=None,
                    compute_belief=False,
                    offsets=batch["offsets"],
                    max_actions=batch["max_actions"],
                )
            temps = [float(r.get("temp", 1.0)) for r in sub]
            chosen = _sample_with_temps(out["logits"], batch["batch_idx"], batch["offsets"], temps)
            act_idx_out[np.asarray(opp_pos, dtype=np.int64)] = chosen.cpu().numpy()

        if human_pos:
            h_mod = self.human_model if self.human_model is not None else self.opp_model
            sub = [reqs[i] for i in human_pos]
            batch = _collate_batch(sub, self.device, include_targets=False)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self.amp_enabled):
                out = h_mod.forward_act(
                    batch["card_planes"],
                    batch["global_feat"],
                    batch["hist_disc"],
                    batch["hist_cont"],
                    batch["hist_len"],
                    batch["action_feats"],
                    batch["batch_idx"],
                    oracle_cards=None,
                    compute_belief=False,
                    offsets=batch["offsets"],
                    max_actions=batch["max_actions"],
                )
            temps = [float(r.get("temp", 0.5)) for r in sub]
            chosen = _sample_with_temps(out["logits"], batch["batch_idx"], batch["offsets"], temps)
            act_idx_out[np.asarray(human_pos, dtype=np.int64)] = chosen.cpu().numpy()

        return act_idx_out, lp_out, vora_out, vloc_out

    def _scheduled_lr(self) -> float:
        step = self.update_step
        if step < self.tcfg.warmup_updates:
            return self.tcfg.lr * float(step + 1) / float(max(1, self.tcfg.warmup_updates))
        total = max(self.tcfg.warmup_updates + 1, self.tcfg.cosine_updates)
        progress = min(1.0, float(step - self.tcfg.warmup_updates) / float(total - self.tcfg.warmup_updates))
        return self.tcfg.min_lr + 0.5 * (self.tcfg.lr - self.tcfg.min_lr) * (1.0 + math.cos(math.pi * progress))

    @torch.no_grad()
    def _precompute_ref_log_probs(self, rollout: list[dict[str, Any]]) -> None:
        """Compute ref_model segmented log_probs once per rollout before PPO epochs."""
        chunk = self.tcfg.minibatch_size
        order = np.argsort([x["hist_disc"].shape[0] for x in rollout], kind="mergesort")
        for start in range(0, len(order), chunk):
            idxs = order[start : start + chunk]
            sub = [rollout[int(idx)] for idx in idxs]
            batch = _collate_batch(sub, self.device, include_targets=False)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self.amp_enabled):
                ref_enc = self.ref_model.encode_local_state(
                    batch["card_planes"],
                    batch["global_feat"],
                    batch["hist_disc"],
                    batch["hist_cont"],
                    batch["hist_len"],
                )
                ref_logits, _ = self.ref_model.score_actions(
                    ref_enc["state_ctx"],
                    ref_enc["per_card_ctx"],
                    batch["action_feats"],
                    batch["batch_idx"],
                    offsets=batch["offsets"],
                    max_actions=batch["max_actions"],
                )
            ref_lp, _ = segmented_log_softmax(ref_logits, batch["batch_idx"], len(sub))
            ref_lp_np = ref_lp.cpu().numpy()
            offs = batch["offsets"].cpu().numpy()
            for i, idx in enumerate(idxs):
                rollout[int(idx)]["ref_lp"] = ref_lp_np[offs[i] : offs[i + 1]]

    def _update_from_rollout(
        self, rollout: list[dict[str, Any]]
    ) -> tuple[dict[str, float], Optional[dict[str, torch.Tensor]]]:
        self.model.train()
        cur_lr = self._scheduled_lr()
        for pg in self.optimizer.param_groups:
            pg["lr"] = cur_lr * pg.get("lr_scale", 1.0)

        # Normalize Rao-Blackwellized advantages over choice steps
        choice_advs = np.array([x["adv"] for x in rollout if x["has_choice"]], dtype=np.float32)
        if choice_advs.size > 1:
            adv_mean = float(choice_advs.mean())
            adv_std = float(choice_advs.std()) + 1e-6
            for x in rollout:
                x["adv"] = (x["adv"] - adv_mean) / adv_std

        if self.tcfg.ppo_epochs > 1:
            self._precompute_ref_log_probs(rollout)

        progress = min(1.0, self.update_step / max(1, self.tcfg.cosine_updates))
        ent_coef = self.tcfg.ent_start + (self.tcfg.ent_end - self.tcfg.ent_start) * progress

        indices = np.arange(len(rollout))
        metrics = {
            "loss": 0.0,
            "policy_loss": 0.0,
            "q_loss": 0.0,
            "kl_loss": 0.0,
            "approx_kl": 0.0,
            "clip_frac": 0.0,
            "entropy": 0.0,
            "ent_norm": 0.0,
            "v_oracle_loss": 0.0,
            "v_local_loss": 0.0,
            "belief_loss": 0.0,
            "threat_loss": 0.0,
            "ntp_loss": 0.0,
            "lr": cur_lr,
        }
        steps_count = 0

        for _ in range(self.tcfg.ppo_epochs):
            # Bucket by hist_len with random jitter to minimize Transformer padding while keeping stochasticity
            keys = np.array(
                [x["hist_disc"].shape[0] + np.random.randint(0, 16) for x in rollout],
                dtype=np.int32,
            )
            sorted_idx = np.argsort(keys, kind="mergesort")
            mbs = [
                sorted_idx[s : s + self.tcfg.minibatch_size]
                for s in range(0, len(sorted_idx), self.tcfg.minibatch_size)
                if len(sorted_idx) - s >= 8
            ]
            np.random.shuffle(mbs)
            self.optimizer.zero_grad(set_to_none=True)
            accum = max(1, int(self.tcfg.grad_accum))

            for mb_step, mb_idx in enumerate(mbs):
                sub = [rollout[int(i)] for i in mb_idx]
                batch = _collate_batch(sub, self.device, include_targets=True)
                B = len(sub)
                if "ref_lp" in batch:
                    ref_lp = batch["ref_lp"]
                else:
                    with torch.no_grad():
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self.amp_enabled):
                            ref_enc = self.ref_model.encode_local_state(
                                batch["card_planes"],
                                batch["global_feat"],
                                batch["hist_disc"],
                                batch["hist_cont"],
                                batch["hist_len"],
                            )
                            ref_logits, _ = self.ref_model.score_actions(
                                ref_enc["state_ctx"],
                                ref_enc["per_card_ctx"],
                                batch["action_feats"],
                                batch["batch_idx"],
                                offsets=batch["offsets"],
                                max_actions=batch["max_actions"],
                            )
                        ref_lp, _ = segmented_log_softmax(ref_logits, batch["batch_idx"], B)

                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self.amp_enabled):
                    out = self.model.forward_act(
                        batch["card_planes"],
                        batch["global_feat"],
                        batch["hist_disc"],
                        batch["hist_cont"],
                        batch["hist_len"],
                        batch["action_feats"],
                        batch["batch_idx"],
                        oracle_cards=batch["oracle_cards"],
                        compute_belief=True,
                        offsets=batch["offsets"],
                        max_actions=batch["max_actions"],
                    )
                    ntp_c, ntp_r, ntp_n = self.model.predict_ntp(out["hist_seq"])

                log_probs, probs = segmented_log_softmax(out["logits"], batch["batch_idx"], B)
                chosen_global = batch["offsets"][:-1] + batch["action_idx"]
                new_lp = log_probs[chosen_global]

                mask_c = batch["has_choice"]
                denom_c = mask_c.sum().clamp_min(1.0)
                ratio = torch.exp(new_lp - batch["old_lp"])
                surr1 = ratio * batch["adv"]
                surr2 = ratio.clamp(1.0 - self.tcfg.clip_eps, 1.0 + self.tcfg.clip_eps) * batch["adv"]
                pol_loss = -(torch.min(surr1, surr2) * mask_c).sum() / denom_c

                approx_kl = (0.5 * (new_lp - batch["old_lp"]).pow(2) * mask_c).sum() / denom_c
                clip_frac = (
                    ((ratio - 1.0).abs() > self.tcfg.clip_eps).float() * mask_c
                ).sum() / denom_c

                ent, kl = segmented_entropy_and_kl(
                    log_probs, probs, ref_lp, batch["batch_idx"], B
                )
                kl_loss = (kl * mask_c).sum() / denom_c
                ent_mean = (ent * mask_c).sum() / denom_c
                log_a = torch.log(batch["act_counts"].clamp_min(2.0))
                ent_norm = ((ent / log_a) * mask_c).sum() / denom_c

                chosen_q = out["q_vals"][chosen_global].float()
                q_loss = F.mse_loss(chosen_q, batch["v_target"].clamp(-1.2, 1.2))
                q_all = out["q_vals"].float()
                q_l2 = q_all.pow(2).mean()
                q_pi_exp = torch.zeros((B,), device=self.device, dtype=torch.float32)
                q_pi_exp.scatter_add_(0, batch["batch_idx"], probs.detach() * q_all)
                q_consist = F.mse_loss(q_pi_exp, out["v_local"].detach().float())

                v_mask = torch.rand(B, device=self.device) < self.tcfg.value_subsample
                if not v_mask.any():
                    v_mask[0] = True
                v_ora_loss = F.cross_entropy(
                    out["v_oracle_logits"][v_mask].float(),
                    batch["y_deal"][v_mask],
                    label_smoothing=self.tcfg.value_label_smoothing,
                )
                v_loc_loss = F.cross_entropy(
                    out["v_local_logits"][v_mask].float(),
                    batch["y_deal"][v_mask],
                    label_smoothing=self.tcfg.value_label_smoothing,
                )
                # Match-winner BCE on episode-ending deals (masked where match_target >= 0)
                m_tgt = batch["match_target"]
                m_mask = m_tgt >= 0.0
                if m_mask.any():
                    v_ora_m = out["v_oracle_match"]
                    v_loc_m = out["v_local_match"]
                    match_loss = 0.5 * (
                        F.binary_cross_entropy_with_logits(v_ora_m[m_mask].float(), m_tgt[m_mask])
                        + F.binary_cross_entropy_with_logits(v_loc_m[m_mask].float(), m_tgt[m_mask])
                    )
                else:
                    match_loss = torch.zeros((), device=self.device)

                # Exact 54-card soft cross-entropy belief loss weighted by unseen copies
                cnt_3 = batch["oracle_cards"].float().permute(0, 2, 1) * 2.0
                unseen = cnt_3.sum(dim=-1)
                target_dist = cnt_3 / unseen.unsqueeze(-1).clamp_min(1.0)
                log_p_b = F.log_softmax(out["belief_logits"].float(), dim=-1)
                ce_card = -(target_dist * log_p_b).sum(dim=-1)
                belief_loss = (ce_card * unseen).sum() / unseen.sum().clamp_min(1.0)

                threat_target = _compute_threat_targets(batch["oracle_cards"], batch["card_planes"])
                threat_loss = F.binary_cross_entropy_with_logits(
                    out["threat_logits"].float(), threat_target
                )

                # Next-ply world-model loss
                L = batch["hist_disc"].size(1)
                if L > 0:
                    valid = (
                        torch.arange(L, device=self.device).unsqueeze(0)
                        < batch["hist_len"].unsqueeze(1)
                    )
                    if valid.any():
                        v_flat = valid.view(-1)
                        hd = batch["hist_disc"].long()
                        ntp_loss = (
                            F.cross_entropy(ntp_c.float().view(-1, ntp_c.size(-1))[v_flat], hd[:, :, 1].reshape(-1)[v_flat])
                            + F.cross_entropy(ntp_r.float().view(-1, ntp_r.size(-1))[v_flat], hd[:, :, 2].reshape(-1)[v_flat])
                            + F.cross_entropy(ntp_n.float().view(-1, ntp_n.size(-1))[v_flat], hd[:, :, 3].reshape(-1)[v_flat])
                        ) / 3.0
                    else:
                        ntp_loss = torch.zeros((), device=self.device)
                else:
                    ntp_loss = torch.zeros((), device=self.device)

                total_loss = (
                    pol_loss
                    + self.tcfg.q_loss_weight * q_loss
                    + self.tcfg.q_l2_weight * q_l2
                    + self.tcfg.q_consist_weight * q_consist
                    + self.tcfg.kl_coef * kl_loss
                    - ent_coef * ent_norm
                    + 0.5 * v_ora_loss
                    + 0.5 * v_loc_loss
                    + 0.1 * match_loss
                    + self.tcfg.belief_weight * belief_loss
                    + self.tcfg.threat_weight * threat_loss
                    + self.tcfg.ntp_weight * ntp_loss
                )

                (total_loss / accum).backward()
                if (mb_step + 1) % accum == 0 or (mb_step + 1) == len(mbs):
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                    self.optimizer.step()
                    self.optimizer.zero_grad(set_to_none=True)

                metrics["loss"] += float(total_loss.item())
                metrics["policy_loss"] += float(pol_loss.item())
                metrics["q_loss"] += float(q_loss.item())
                metrics["kl_loss"] += float(kl_loss.item())
                metrics["approx_kl"] += float(approx_kl.item())
                metrics["clip_frac"] += float(clip_frac.item())
                metrics["entropy"] += float(ent_mean.item())
                metrics["ent_norm"] += float(ent_norm.item())
                metrics["v_oracle_loss"] += float(v_ora_loss.item())
                metrics["v_local_loss"] += float(v_loc_loss.item())
                metrics["belief_loss"] += float(belief_loss.item())
                metrics["threat_loss"] += float(threat_loss.item())
                metrics["ntp_loss"] += float(ntp_loss.item())
                steps_count += 1

        # Update R-NaD magnetic reference policy ONCE per rollout update (~138-update half-life)
        with torch.no_grad():
            d = self.tcfg.ref_ema_decay
            for p_ref, p_cur in zip(self.ref_model.parameters(), self.model.parameters()):
                p_ref.data.mul_(d).add_(p_cur.data, alpha=1.0 - d)

        if steps_count > 0:
            for k in metrics:
                if k != "lr":
                    metrics[k] /= steps_count

        self.update_step += 1
        opp_snap_cpu: Optional[dict[str, torch.Tensor]] = None
        need_snap = self.update_step % self.tcfg.snapshot_interval == 0
        need_switch = self.update_step % max(1, self.tcfg.opp_switch_interval) == 0
        if need_snap or need_switch:
            with self._league_lock:
                if need_snap:
                    snap_sd = {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}
                    self.league_pool.append(
                        {"sd": snap_sd, "step": self.update_step, "wr": 0.5, "deals": 0, "pinned": False}
                    )
                    if len(self.league_pool) > 28:
                        # Evict the easiest non-pinned opponent among older snapshots while preserving the 6 newest
                        evict_cands = [
                            i for i in range(len(self.league_pool) - 6)
                            if not self.league_pool[i].get("pinned", False)
                        ]
                        if evict_cands:
                            evict_idx = max(evict_cands, key=lambda i: self.league_pool[i]["wr"])
                            del self.league_pool[evict_idx]
                            if evict_idx < self.active_opp_idx:
                                self.active_opp_idx -= 1
                            elif evict_idx == self.active_opp_idx:
                                self.active_opp_idx = len(self.league_pool) - 1
                if need_switch and self.league_pool:
                    if len(self.league_pool) == 1 or random.random() < 0.30:
                        self.active_opp_idx = len(self.league_pool) - 1
                    else:
                        weights = np.array(
                            [(1.0 - e["wr"]) ** 2 + 0.05 for e in self.league_pool],
                            dtype=np.float64,
                        )
                        weights /= weights.sum()
                        self.active_opp_idx = int(np.random.choice(len(self.league_pool), p=weights))
                    opp_snap_cpu = self.league_pool[self.active_opp_idx]["sd"]

        return metrics, opp_snap_cpu

    def quick_eval(
        self,
        opponent: str = "base5",
        num_seeds: int = 2,
        use_ema: bool = True,
        q_blend: float = 0.5,
        adhoc_partner: Optional[str] = None,
    ) -> tuple[float, float]:
        """Run fast batched-ring seat-swapped whole-game evaluation (2v2 or 1+1 ad-hoc)."""
        from egger.eval_runner import evaluate_system1_ring_inprocess

        eval_model = self.ref_model if use_ema else self.model
        eval_model.eval()
        models_list: list[EggerZeroNet] = [eval_model]
        if self.eval_human_model is not None:
            models_list.append(self.eval_human_model)

        jobs: list[tuple[int, int, bool]] = []
        idx = 0
        for seed in range(9000, 9000 + num_seeds):
            for swap in (False, True):
                jobs.append((idx, seed, swap))
                idx += 1

        def _cfg_for(spec: str) -> dict[str, Any]:
            if spec == "self":
                return {
                    "spec": "egger_ema" if use_ema else "egger",
                    "is_egger": True,
                    "use_search": False,
                    "model_id": 0,
                    "q_blend": float(q_blend),
                    "use_q_only": False,
                    "temp": 0.0,
                }
            if spec == "human_bc" and self.human_model is not None:
                return {
                    "spec": "human_bc",
                    "is_egger": True,
                    "use_search": False,
                    "model_id": 1,
                    "q_blend": 0.0,
                    "use_q_only": False,
                    "temp": 0.0,
                }
            return {
                "spec": spec,
                "is_egger": False,
                "use_search": False,
                "model_id": -1,
                "q_blend": 0.0,
                "use_q_only": False,
                "temp": 0.0,
            }

        side_a_cfg = _cfg_for("self")
        side_a2_cfg = _cfg_for(adhoc_partner) if adhoc_partner is not None else side_a_cfg
        side_b_cfg = _cfg_for(opponent)
        results = evaluate_system1_ring_inprocess(
            models=models_list,
            side_a_cfg=side_a_cfg,
            side_b_cfg=side_b_cfg,
            jobs=jobs,
            device=self.device,
            use_bf16=self.tcfg.use_bf16,
            ring_cap=len(jobs),
            side_a2_cfg=side_a2_cfg,
            side_b2_cfg=side_b_cfg,
        )
        total_games = len(results)
        game_wins = sum(r["a_won_game"] for r in results)
        deal_wins = sum(r["a_deal_wins"] for r in results)
        total_deals = sum(r["a_deal_wins"] + r["b_deal_wins"] for r in results)
        return game_wins / max(1, total_games), deal_wins / max(1, total_deals)

    def train(self) -> None:
        ctx = mp.get_context("spawn")
        parent_conns: list[Connection] = []
        procs: list[mp.Process] = []
        has_human = self.human_model is not None
        n_sota = max(0, min(self.tcfg.sota_workers, self.tcfg.actors - 1))
        for wid in range(self.tcfg.actors):
            w_mode = "sota" if wid < n_sota else "fast"
            w_ring = self.tcfg.sota_ring_size if w_mode == "sota" else self.tcfg.ring_size
            p_conn, c_conn = ctx.Pipe()
            proc = ctx.Process(
                target=actor_worker_loop,
                args=(
                    wid,
                    c_conn,
                    w_ring,
                    self.tcfg.seed,
                    self.tcfg.gamma,
                    self.tcfg.gae_lambda,
                    self.tcfg.mixed_level_prob,
                    self.tcfg.league_prob,
                    w_mode,
                    has_human,
                    self.tcfg.adhoc_human_prob,
                    self.tcfg.adhoc_fcp_prob,
                    self.tcfg.fast_ext_prob,
                ),
                daemon=True,
            )
            proc.start()
            c_conn.close()
            parent_conns.append(p_conn)
            procs.append(proc)

        n_params = sum(p.numel() for p in self.model.parameters())
        n_fast = self.tcfg.actors - n_sota
        tot_games = n_fast * self.tcfg.ring_size + n_sota * self.tcfg.sota_ring_size
        print(
            f"[EggerTrainer] Started {n_fast} fast x {self.tcfg.ring_size} + "
            f"{n_sota} SOTA x {self.tcfg.sota_ring_size} ({tot_games} concurrent) | "
            f"params={n_params:,} | device={self.device} | bf16={self.amp_enabled} | human_bc={has_human}",
            flush=True,
        )

        rollout: list[dict[str, Any]] = []
        rollout_queue: queue.Queue[list[dict[str, Any]]] = queue.Queue(maxsize=2)
        weights_lock = threading.Lock()
        stat_lock = threading.Lock()
        tag_tracker: dict[str, list[int]] = {}
        pending_infer_sd: Optional[dict[str, torch.Tensor]] = None
        pending_opp_sd: Optional[dict[str, torch.Tensor]] = None
        stop_event = threading.Event()
        learner_error: list[BaseException] = []

        is_cuda = self.device.type == "cuda"
        infer_stream = torch.cuda.Stream(device=self.device) if is_cuda else None
        learn_stream = torch.cuda.Stream(device=self.device) if is_cuda else None

        t_start = time.perf_counter()

        def _learner_loop() -> None:
            nonlocal pending_infer_sd, pending_opp_sd
            t_last_log = time.perf_counter()
            last_dec = 0
            last_deals = 0
            stream_ctx = torch.cuda.stream(learn_stream) if learn_stream is not None else nullcontext()
            try:
                while not stop_event.is_set() or not rollout_queue.empty():
                    if self.update_step >= self.tcfg.max_updates:
                        stop_event.set()
                        break
                    try:
                        train_batch = rollout_queue.get(timeout=0.2)
                    except queue.Empty:
                        continue

                    t_upd = time.perf_counter()
                    with stream_ctx:
                        metrics, opp_snap_cpu = self._update_from_rollout(train_batch)
                        if learn_stream is not None:
                            learn_stream.synchronize()
                        new_infer_sd = {k: v.detach().clone() for k, v in self.model.state_dict().items()}
                    upd_dt = time.perf_counter() - t_upd

                    with weights_lock:
                        pending_infer_sd = new_infer_sd
                        if opp_snap_cpu is not None:
                            pending_opp_sd = opp_snap_cpu

                    with stat_lock:
                        cur_dec = self.total_decisions
                        cur_deals = self.total_deals
                    now = time.perf_counter()
                    dt_log = max(1e-3, now - t_last_log)
                    dec_s = (cur_dec - last_dec) / dt_log
                    deal_s = (cur_deals - last_deals) / dt_log
                    last_dec = cur_dec
                    last_deals = cur_deals
                    t_last_log = now

                    vram_mb = (
                        torch.cuda.max_memory_allocated(self.device) / (1024 * 1024)
                        if is_cuda
                        else 0.0
                    )
                    print(
                        f"[upd {self.update_step:5d}] dec={cur_dec:,} deals={cur_deals:,} "
                        f"| {dec_s:,.0f} dec/s {deal_s:.1f} deals/s | upd={upd_dt:.2f}s | vram={vram_mb:.0f}MB "
                        f"| loss={metrics['loss']:.3f} pi={metrics['policy_loss']:.3f} "
                        f"q={metrics['q_loss']:.3f} vo={metrics['v_oracle_loss']:.3f} "
                        f"vl={metrics['v_local_loss']:.3f} bel={metrics['belief_loss']:.3f} "
                        f"ntp={metrics['ntp_loss']:.3f} kl={metrics['approx_kl']:.4f} "
                        f"clip={metrics['clip_frac']:.2f} ent={metrics['entropy']:.3f}",
                        flush=True,
                    )
                    for k, v in metrics.items():
                        self.writer.add_scalar(f"train/{k}", v, self.update_step)
                    self.writer.add_scalar("perf/dec_per_sec", dec_s, self.update_step)
                    self.writer.add_scalar("perf/deals_per_sec", deal_s, self.update_step)

                    if self.update_step % 10 == 0:
                        with stat_lock:
                            snap_tags = {k: (v[0], v[1]) for k, v in tag_tracker.items()}
                            tag_tracker.clear()
                        if snap_tags:
                            parts = []
                            for tk in sorted(snap_tags.keys()):
                                td, tw = snap_tags[tk]
                                if td > 0 and tk != "sp":
                                    wr = tw / td
                                    parts.append(f"{tk}={wr:.0%}({td})")
                                    self.writer.add_scalar(f"online_wr/{tk}", wr, self.update_step)
                            if parts:
                                print(f"  [online deal_WR] " + " | ".join(parts), flush=True)

                    if self.update_step % self.tcfg.save_interval == 0:
                        self.save_checkpoint("latest.pt")
                    if self.update_step % 200 == 0:
                        self.save_checkpoint(f"upd_{self.update_step}.pt")

                    if self.update_step % self.tcfg.eval_interval == 0:
                        with stream_ctx:
                            dz_g, dz_d = self.quick_eval(
                                "danzero", num_seeds=6, use_ema=True, q_blend=self.tcfg.eval_q_blend
                            )
                            h2_g = h2_d = h1_g = h1_d = 0.5
                            if self.human_model is not None:
                                h2_g, h2_d = self.quick_eval(
                                    "human_bc", num_seeds=6, use_ema=True, q_blend=self.tcfg.eval_q_blend
                                )
                                h1_g, h1_d = self.quick_eval(
                                    "human_bc",
                                    num_seeds=6,
                                    use_ema=True,
                                    q_blend=self.tcfg.eval_q_blend,
                                    adhoc_partner="human_bc",
                                )
                            dk_g = dk_d = 0.5
                            if self.tcfg.eval_danks:
                                dk_g, dk_d = self.quick_eval(
                                    "danks_v3pro", num_seeds=2, use_ema=True, q_blend=self.tcfg.eval_q_blend
                                )
                            if learn_stream is not None:
                                learn_stream.synchronize()
                        msg_eval = f"  [eval EMA @ upd {self.update_step}] 2v2_danzero={dz_g:.0%}/{dz_d:.1%}"
                        if self.human_model is not None:
                            msg_eval += f" | 2v2_hbc={h2_g:.0%}/{h2_d:.1%} | 1+1_hbc={h1_g:.0%}/{h1_d:.1%}"
                        if self.tcfg.eval_danks:
                            msg_eval += f" | 2v2_danksPro={dk_g:.0%}/{dk_d:.1%}"
                        print(msg_eval, flush=True)
                        self.writer.add_scalar("eval/danzero_game_wr", dz_g, self.update_step)
                        self.writer.add_scalar("eval/danzero_deal_wr", dz_d, self.update_step)
                        if self.human_model is not None:
                            self.writer.add_scalar("eval/hbc_2v2_game_wr", h2_g, self.update_step)
                            self.writer.add_scalar("eval/hbc_2v2_deal_wr", h2_d, self.update_step)
                            self.writer.add_scalar("eval/hbc_1v1_game_wr", h1_g, self.update_step)
                            self.writer.add_scalar("eval/hbc_1v1_deal_wr", h1_d, self.update_step)
                        if self.tcfg.eval_danks:
                            self.writer.add_scalar("eval/danks_2v2_game_wr", dk_g, self.update_step)
                            self.writer.add_scalar("eval/danks_2v2_deal_wr", dk_d, self.update_step)
                        if self.human_model is not None and self.tcfg.eval_danks:
                            score = 0.35 * dk_d + 0.30 * h1_d + 0.20 * h2_d + 0.15 * dz_d
                        elif self.human_model is not None:
                            score = 0.45 * h1_d + 0.30 * h2_d + 0.25 * dz_d
                        else:
                            score = dz_d
                        if score >= self.best_eval_wr:
                            self.best_eval_wr = score
                            self.save_checkpoint("best.pt")

                    if self.update_step >= self.tcfg.max_updates:
                        stop_event.set()
                        break
            except BaseException as exc:
                learner_error.append(exc)
                stop_event.set()

        learner_thread = threading.Thread(target=_learner_loop, name="EggerLearner", daemon=True)
        learner_thread.start()
        infer_ctx = torch.cuda.stream(infer_stream) if infer_stream is not None else nullcontext()

        try:
            while not stop_event.is_set() and self.update_step < self.tcfg.max_updates:
                if learner_error:
                    raise learner_error[0]
                if self.tcfg.max_minutes > 0 and (time.perf_counter() - t_start) >= self.tcfg.max_minutes * 60.0:
                    print("[EggerTrainer] Reached max_minutes limit, stopping.", flush=True)
                    stop_event.set()
                    break

                # Pull newly committed weights onto infer_model / opp_model
                sd_to_load = None
                opp_to_load = None
                with weights_lock:
                    if pending_infer_sd is not None:
                        sd_to_load = pending_infer_sd
                        pending_infer_sd = None
                    if pending_opp_sd is not None:
                        opp_to_load = pending_opp_sd
                        pending_opp_sd = None

                if sd_to_load is not None or opp_to_load is not None:
                    with infer_ctx:
                        if sd_to_load is not None:
                            self.infer_model.load_state_dict(sd_to_load)
                        if opp_to_load is not None:
                            self.opp_model.load_state_dict(
                                {k: v.to(self.device) for k, v in opp_to_load.items()}
                            )

                ready_conns = wait(parent_conns, timeout=0.01)
                if not ready_conns:
                    continue

                batched_reqs: list[dict[str, Any]] = []
                conn_slices: list[tuple[Connection, int, int]] = []

                for conn in ready_conns:
                    msg = conn.recv()
                    kind = msg[0]
                    if kind == "DATA":
                        _, samples, d_cnt, g_cnt, ld_cnt, lw_cnt = msg[:6]
                        t_stats = msg[6] if len(msg) > 6 else None
                        if samples:
                            rollout.extend(samples)
                        with stat_lock:
                            self.total_deals += d_cnt
                            self.total_games += g_cnt
                            if t_stats:
                                for tk, tv in t_stats.items():
                                    cur = tag_tracker.get(tk)
                                    if cur is None:
                                        tag_tracker[tk] = [tv[0], tv[1]]
                                    else:
                                        cur[0] += tv[0]
                                        cur[1] += tv[1]
                        if ld_cnt > 0:
                            with self._league_lock:
                                if self.league_pool and 0 <= self.active_opp_idx < len(self.league_pool):
                                    entry = self.league_pool[self.active_opp_idx]
                                    alpha = min(0.25, ld_cnt / 20.0)
                                    entry["wr"] = (1.0 - alpha) * entry["wr"] + alpha * (lw_cnt / ld_cnt)
                                    entry["deals"] += ld_cnt
                    elif kind == "REQ":
                        reqs = msg[1]
                        s_idx = len(batched_reqs)
                        batched_reqs.extend(reqs)
                        conn_slices.append((conn, s_idx, len(batched_reqs)))

                if batched_reqs:
                    with infer_ctx:
                        act_idx, lp, v_ora, v_loc = self._infer_requests(batched_reqs)
                        if infer_stream is not None:
                            infer_stream.synchronize()
                    n_req = len(batched_reqs)
                    with stat_lock:
                        self.total_decisions += n_req
                    for conn, s_idx, e_idx in conn_slices:
                        conn.send(
                            (
                                "ACT",
                                act_idx[s_idx:e_idx],
                                lp[s_idx:e_idx],
                                v_ora[s_idx:e_idx],
                                v_loc[s_idx:e_idx],
                            )
                        )

                while len(rollout) >= self.tcfg.rollout_size and not stop_event.is_set():
                    train_batch = rollout[: self.tcfg.rollout_size]
                    try:
                        rollout_queue.put(train_batch, timeout=0.5)
                        rollout = rollout[self.tcfg.rollout_size :]
                    except queue.Full:
                        if learner_error:
                            raise learner_error[0]
                        if self.tcfg.max_minutes > 0 and (time.perf_counter() - t_start) >= self.tcfg.max_minutes * 60.0:
                            stop_event.set()
                            break
                        break

        finally:
            stop_event.set()
            for conn in parent_conns:
                try:
                    conn.send(("STOP",))
                    conn.close()
                except Exception:
                    pass
            for proc in procs:
                proc.join(timeout=3.0)
                if proc.is_alive():
                    proc.terminate()
            learner_thread.join(timeout=60.0)
            if learner_error:
                raise learner_error[0]
            self.save_checkpoint("latest.pt")
            self.writer.close()

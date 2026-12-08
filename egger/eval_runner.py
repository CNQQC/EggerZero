"""Parallel multi-worker + unified single-backbone CUDA-Graph GPU mega-batch evaluator.

Supports:
1. Multi-process pure-CPU workers running interleaved multi-game rings (for BOTH
   System-1 and generator-stepped System-2 IS-Search) feeding ONE unified GPU
   backbone pass across ROOT + POLICY + SYS1 + LEAVES + BACK requests.
2. Zero-spawn in-process batched ring evaluator for `trainer.py:quick_eval` and
   fast single-process System-1 tournaments.
"""

from __future__ import annotations

import gc
import multiprocessing as mp
import os
import time
from multiprocessing.connection import Connection, wait
from typing import Any, Optional

import numpy as np
import torch
import torch.nn.functional as F

from guandan_rlcard.constants import CARD_RANK_INDEX
from guandan_rlcard.game.game import GuandanGame
from guandan_rlcard.game.player import GuandanPlayer

from egger.agent import EggerZeroAgent, load_egger_model
from egger.encoding import (
    HIST_CONT_DIM,
    HIST_DISC_DIM,
    HistoryTracker,
    card_objs_to_counts,
    cards_strs_to_counts,
    choose_best_tribute_action,
    encode_observation,
)
from egger.eval_worker import _build_back_act_features, eval_worker_main
from egger.model import EggerZeroNet, segmented_log_softmax, segmented_sample
from egger.opponents import make_external_agent
from egger.search_core import SearchConfig

_EGGER_PREFIXES = (
    "egger:",
    "egger_ema:",
    "egger_search:",
    "egger_search_ema:",
    "egger_temp:",
    "egger_ema_temp:",
    "human_bc:",
    "human_bc_temp:",
    "human_persona:",
)
_HEAVY_CPU_BASELINES = frozenset(("danzero", "danzero_plus", "perfectdan", "dmc", "danks_v3", "danks_v3pro"))


def parse_agent_spec(
    spec: str,
    model_registry: dict[tuple[str, bool], int],
    q_blend: float,
    use_q_only: bool,
) -> dict[str, Any]:
    if spec.startswith(_EGGER_PREFIXES):
        prefix, rest = spec.split(":", 1)
        temp = 0.0
        pass_bias = 0.0
        bomb_bias = 0.0
        if prefix == "human_persona":
            pb_s, bb_s, t_s, ckpt_path = rest.split(":", 3)
            pass_bias = float(pb_s)
            bomb_bias = float(bb_s)
            temp = float(t_s)
        elif prefix.endswith("_temp"):
            temp_str, ckpt_path = rest.split(":", 1)
            temp = float(temp_str)
        else:
            ckpt_path = rest
        is_human_bc = prefix.startswith("human_")
        use_search = "search" in prefix
        use_ema = "ema" in prefix
        key = (ckpt_path, use_ema)
        if key not in model_registry:
            model_registry[key] = len(model_registry)
        return {
            "spec": spec,
            "is_egger": True,
            "ckpt_path": ckpt_path,
            "use_search": use_search,
            "use_ema": use_ema,
            "model_id": model_registry[key],
            "q_blend": 0.0 if is_human_bc else float(q_blend),
            "use_q_only": False if is_human_bc else bool(use_q_only),
            "temp": temp,
            "pass_bias": pass_bias,
            "bomb_bias": bomb_bias,
        }
    return {
        "spec": spec,
        "is_egger": False,
        "use_search": False,
        "model_id": -1,
        "q_blend": 0.0,
        "use_q_only": False,
        "temp": 0.0,
        "pass_bias": 0.0,
        "bomb_bias": 0.0,
    }


def _bf16_i16_to_tensor(
    arr: np.ndarray, device: torch.device, f_dtype: torch.dtype
) -> torch.Tensor:
    """Zero-cast reinterpret of bit-exact BF16-in-int16 NumPy array to torch Tensor."""
    t = torch.from_numpy(arr).view(torch.bfloat16)
    if f_dtype == torch.bfloat16:
        return t.to(device=device, non_blocking=True)
    return t.to(device=device, dtype=f_dtype, non_blocking=True)


def _pad_and_concat_hists(
    uhd_list: list[np.ndarray],
    uhc_list: list[np.ndarray],
    uhl_list: list[np.ndarray],
    device: torch.device,
    f_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    u_tot = sum(int(x.shape[0]) for x in uhd_list)
    max_l = max((int(x.shape[1]) for x in uhd_list), default=0)
    hd = np.zeros((u_tot, max_l, HIST_DISC_DIM), dtype=np.int16)
    hc = np.zeros((u_tot, max_l, HIST_CONT_DIM), dtype=np.int16)
    off = 0
    for d_arr, c_arr in zip(uhd_list, uhc_list):
        u_i = int(d_arr.shape[0])
        l_i = int(d_arr.shape[1])
        if u_i > 0 and l_i > 0:
            hd[off : off + u_i, :l_i] = d_arr
            hc[off : off + u_i, :l_i] = c_arr
        off += u_i
    hl = np.concatenate(uhl_list, axis=0).astype(np.int64, copy=False)
    hd_t = torch.from_numpy(hd).to(device=device, non_blocking=True)
    hc_t = _bf16_i16_to_tensor(hc, device, f_dtype)
    hl_t = torch.from_numpy(hl).to(device=device, non_blocking=True)
    return hd_t, hc_t, hl_t


class _UnifiedGpuMegaBatchServer:
    """Executes ONE unified backbone mega-batch across ROOT, POLICY, SYS1, LEAVES, and BACK."""

    def __init__(
        self,
        models: list[EggerZeroNet],
        device: torch.device,
        use_bf16: bool = True,
    ) -> None:
        self.models = models
        self.device = device
        self.use_bf16 = use_bf16
        self.bf16_flags = [bool(getattr(m, "_bf16_weights", False)) for m in models]

    @torch.inference_mode()
    def run_unified_mega_batch(
        self,
        model_id: int,
        flat_reqs: list[tuple[int, int, tuple[Any, ...]]],
    ) -> list[tuple[int, int, tuple[Any, ...]]]:
        """Run ALL pending sub-requests for `model_id` in ONE shared encode_local_state call.

        Args:
            flat_reqs: list of (worker_slot, sub_idx, sub_req_tuple).
        Returns:
            list of (worker_slot, sub_idx, reply_tuple).
        """
        model = self.models[model_id]
        dev = self.device
        bf16_w = self.bf16_flags[model_id]
        fd = torch.bfloat16 if bf16_w else torch.float32
        use_ac = (not bf16_w) and self.use_bf16 and (dev.type == "cuda")

        cp_list: list[np.ndarray] = []
        gf_list: list[np.ndarray] = []
        uhd_list: list[np.ndarray] = []
        uhc_list: list[np.ndarray] = []
        uhl_list: list[np.ndarray] = []
        hg_list: list[np.ndarray] = []

        # Head-specific index slices
        pol_b_indices: list[int] = []
        pol_af_list: list[np.ndarray] = []
        pol_al_list: list[np.ndarray] = []
        pol_meta: list[tuple[int, str, int, int, int, int, float, bool, float, float, float]] = []

        root_b_indices: list[int] = []
        root_u_indices: list[int] = []
        root_req_pos: list[int] = []

        leaf_b_indices: list[int] = []
        leaf_oc_list: list[np.ndarray] = []
        leaf_meta: list[tuple[int, int, int]] = []  # (req_pos, leaf_off0, leaf_off1)

        back_b_indices: list[int] = []
        back_meta: list[tuple[int, int, int]] = []  # (req_pos, back_off0, back_off1)

        b_off = 0
        u_off = 0
        pol_b_off = 0
        pol_n_off = 0
        leaf_off = 0
        back_off = 0
        needs_hg = False

        empty_uhd = np.zeros((1, 0, HIST_DISC_DIM), dtype=np.int16)
        empty_uhc = np.zeros((1, 0, HIST_CONT_DIM), dtype=np.int16)
        empty_uhl = np.zeros((1,), dtype=np.int32)

        for req_pos, (_ws, _si, sub) in enumerate(flat_reqs):
            kind = sub[0]
            if kind == "POLICY":
                _, _, cp, gf, uhd, uhc, uhl, hg, af, al, q_blend = sub
                b_r = int(cp.shape[0])
                u_r = int(uhd.shape[0])
                n_r = int(af.shape[0])
                if u_r != b_r:
                    needs_hg = True
                cp_list.append(cp)
                gf_list.append(gf)
                uhd_list.append(uhd)
                uhc_list.append(uhc)
                uhl_list.append(uhl)
                hg_list.append(hg.astype(np.int64, copy=False) + u_off)

                pol_b_indices.extend(range(b_off, b_off + b_r))
                pol_af_list.append(af)
                pol_al_list.append(al)
                pol_meta.append(
                    (req_pos, "POLICY", pol_b_off, pol_b_off + b_r, pol_n_off, pol_n_off + n_r, float(q_blend), False, 0.0, 0.0, 0.0)
                )
                pol_b_off += b_r
                pol_n_off += n_r
                b_off += b_r
                u_off += u_r

            elif kind == "ROOT":
                _, _, cp, gf, hd, hc, hl, af, al, q_blend = sub
                n_r = int(af.shape[0])
                cp_list.append(cp)
                gf_list.append(gf)
                uhd_list.append(hd)
                uhc_list.append(hc)
                uhl_list.append(hl)
                hg_list.append(np.array([u_off], dtype=np.int64))

                pol_b_indices.append(b_off)
                pol_af_list.append(af)
                pol_al_list.append(al)
                pol_meta.append(
                    (req_pos, "ROOT", pol_b_off, pol_b_off + 1, pol_n_off, pol_n_off + n_r, float(q_blend), False, 0.0, 0.0, 0.0)
                )
                root_b_indices.append(b_off)
                root_u_indices.append(u_off)
                root_req_pos.append(req_pos)
                pol_b_off += 1
                pol_n_off += n_r
                b_off += 1
                u_off += 1

            elif kind == "SYS1":
                _, _, cp, gf, hd, hc, hl, af, al, q_blend, use_q_only = sub[:11]
                temp = float(sub[11]) if len(sub) > 11 else 0.0
                pass_bias = float(sub[12]) if len(sub) > 12 else 0.0
                bomb_bias = float(sub[13]) if len(sub) > 13 else 0.0
                b_r = int(cp.shape[0])
                n_r = int(af.shape[0])
                cp_list.append(cp)
                gf_list.append(gf)
                uhd_list.append(hd)
                uhc_list.append(hc)
                uhl_list.append(hl)
                hg_list.append(np.arange(u_off, u_off + b_r, dtype=np.int64))

                pol_b_indices.extend(range(b_off, b_off + b_r))
                pol_af_list.append(af)
                pol_al_list.append(al)
                pol_meta.append(
                    (req_pos, "SYS1", pol_b_off, pol_b_off + b_r, pol_n_off, pol_n_off + n_r, float(q_blend), bool(use_q_only), temp, pass_bias, bomb_bias)
                )
                pol_b_off += b_r
                pol_n_off += n_r
                b_off += b_r
                u_off += b_r

            elif kind == "LEAVES":
                _, _, cp, gf, oc, uhd, uhc, uhl, hg = sub
                b_r = int(cp.shape[0])
                u_r = int(uhd.shape[0])
                if u_r != b_r:
                    needs_hg = True
                cp_list.append(cp)
                gf_list.append(gf)
                uhd_list.append(uhd)
                uhc_list.append(uhc)
                uhl_list.append(uhl)
                hg_list.append(hg.astype(np.int64, copy=False) + u_off)

                leaf_b_indices.extend(range(b_off, b_off + b_r))
                leaf_oc_list.append(oc)
                leaf_meta.append((req_pos, leaf_off, leaf_off + b_r))
                leaf_off += b_r
                b_off += b_r
                u_off += u_r

            elif kind == "BACK_VAL":
                _, _, cp, gf = sub
                k_r = int(cp.shape[0])
                if k_r > 1:
                    needs_hg = True
                cp_list.append(cp)
                gf_list.append(gf)
                uhd_list.append(empty_uhd)
                uhc_list.append(empty_uhc)
                uhl_list.append(empty_uhl)
                hg_list.append(np.full(k_r, u_off, dtype=np.int64))

                back_b_indices.extend(range(b_off, b_off + k_r))
                back_meta.append((req_pos, back_off, back_off + k_r))
                back_off += k_r
                b_off += k_r
                u_off += 1
            else:
                raise ValueError(f"Unknown sub-request kind: {kind}")

        # 1. ONE shared backbone forward pass (CUDA-Graph accelerated on RTX!)
        cp_t = _bf16_i16_to_tensor(np.concatenate(cp_list, axis=0), dev, fd)
        gf_t = torch.from_numpy(np.concatenate(gf_list, axis=0)).to(
            device=dev, dtype=fd, non_blocking=True
        )
        hd_t, hc_t, hl_t = _pad_and_concat_hists(uhd_list, uhc_list, uhl_list, dev, fd)
        hg_t = (
            torch.from_numpy(np.concatenate(hg_list, axis=0)).to(device=dev, non_blocking=True)
            if needs_hg
            else None
        )

        # Prepare policy head inputs before entering GPU compute
        if pol_meta:
            al_all = np.concatenate(pol_al_list, axis=0).astype(np.int64, copy=False)
            max_a = int(al_all.max()) if al_all.size > 0 else 1
            offsets_np = np.zeros(pol_b_off + 1, dtype=np.int64)
            np.cumsum(al_all, out=offsets_np[1:])
            offsets_t = torch.from_numpy(offsets_np).to(device=dev, non_blocking=True)
            af_t = _bf16_i16_to_tensor(np.concatenate(pol_af_list, axis=0), dev, fd)
            al_t = torch.from_numpy(al_all).to(device=dev, non_blocking=True)
            b_idx_pol = torch.repeat_interleave(
                torch.arange(pol_b_off, device=dev, dtype=torch.long), al_t
            )
            pol_idx_t = (
                None
                if pol_b_off == b_off
                else torch.tensor(pol_b_indices, dtype=torch.long, device=dev)
            )
        if root_b_indices:
            root_idx_t = torch.tensor(root_b_indices, dtype=torch.long, device=dev)
            root_u_idx_t = torch.tensor(root_u_indices, dtype=torch.long, device=dev)
        if leaf_meta:
            leaf_idx_t = (
                None
                if leaf_off == b_off
                else torch.tensor(leaf_b_indices, dtype=torch.long, device=dev)
            )
            oc_t = _bf16_i16_to_tensor(np.concatenate(leaf_oc_list, axis=0), dev, fd)
        if back_meta:
            back_idx_t = torch.tensor(back_b_indices, dtype=torch.long, device=dev)

        def _forward_all() -> tuple[
            Optional[torch.Tensor],
            Optional[torch.Tensor],
            Optional[torch.Tensor],
            Optional[torch.Tensor],
            Optional[torch.Tensor],
            Optional[tuple[torch.Tensor, torch.Tensor]],
        ]:
            enc = model.encode_local_state(cp_t, gf_t, hd_t, hc_t, hl_t, hist_group_idx=hg_t)
            sctx = enc["state_ctx"]
            pcc = enc["per_card_ctx"]

            logits_out = q_out = belief_out = leaf_v_out = back_v_out = None
            p_ntp_out: Optional[tuple[torch.Tensor, torch.Tensor]] = None
            if pol_meta:
                s_p = sctx if pol_idx_t is None else sctx[pol_idx_t]
                p_p = pcc if pol_idx_t is None else pcc[pol_idx_t]
                logits_out, q_out = model.score_actions(
                    s_p, p_p, af_t, b_idx_pol, offsets=offsets_t, max_actions=max_a
                )
            if root_b_indices:
                s_r = sctx[root_idx_t]
                p_r = pcc[root_idx_t]
                mask_r = gf_t[root_idx_t, 43:46] > 0.0
                belief_out, _ = model.predict_belief(s_r, p_r, seat_alive_mask=mask_r)
                p_ntp_out = model.compute_partner_ntp_nll(
                    hd_t[root_u_idx_t], hc_t[root_u_idx_t], hl_t[root_u_idx_t]
                )
            if leaf_meta:
                s_l = sctx if leaf_idx_t is None else sctx[leaf_idx_t]
                cp_l = cp_t if leaf_idx_t is None else cp_t[leaf_idx_t]
                gf_l = gf_t if leaf_idx_t is None else gf_t[leaf_idx_t]
                _, v_loc_l, _ = model.evaluate_local_value(s_l)
                _, v_ora_l, _ = model.evaluate_oracle(cp_l, gf_l, s_l, oc_t)
                leaf_v_out = 0.5 * v_ora_l + 0.5 * v_loc_l
            if back_meta:
                _, back_v_out, _ = model.evaluate_local_value(sctx[back_idx_t])
            return logits_out, q_out, belief_out, leaf_v_out, back_v_out, p_ntp_out

        if use_ac:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits_t, q_t, belief_t, leaf_v_t, back_v_t, p_ntp_t = _forward_all()
        else:
            logits_t, q_t, belief_t, leaf_v_t, back_v_t, p_ntp_t = _forward_all()

        # 2. Post-process & transfer compact results back to CPU
        replies: list[Optional[tuple[Any, ...]]] = [None] * len(flat_reqs)

        if pol_meta:
            assert logits_t is not None and q_t is not None
            raw_lp, _ = segmented_log_softmax(logits_t, b_idx_pol, pol_b_off)
            q_f = q_t.float()

            # Compute shared blended log_probs if all policy/root items use same q_blend and no use_q_only
            qb0 = pol_meta[0][6]
            all_same_qb = all(m[6] == qb0 and not m[7] for m in pol_meta)
            shared_blp: Optional[torch.Tensor] = None
            if all_same_qb:
                if qb0 > 0.0:
                    shared_blp, _ = segmented_log_softmax(raw_lp + qb0 * q_f, b_idx_pol, pol_b_off)
                else:
                    shared_blp = raw_lp

            # Pre-transfer belief probs & partner NTP NLL once if any ROOT items exist
            belief_map: dict[int, np.ndarray] = {}
            p_ntp_map: dict[int, tuple[float, int]] = {}
            if root_b_indices and belief_t is not None:
                bp_all = F.softmax(belief_t.float(), dim=-1).cpu().numpy()
                pnll_np = p_ntp_t[0].cpu().numpy() if p_ntp_t is not None else np.zeros(len(root_req_pos), dtype=np.float32)
                pcnt_np = p_ntp_t[1].cpu().numpy() if p_ntp_t is not None else np.zeros(len(root_req_pos), dtype=np.int64)
                for i, rpos in enumerate(root_req_pos):
                    belief_map[rpos] = bp_all[i]
                    p_ntp_map[rpos] = (float(pnll_np[i]), int(pcnt_np[i]))

            # Transfer blended scores in bulk when shared, avoiding per-request GPU syncs!
            shared_blp_np: Optional[np.ndarray] = None
            if shared_blp is not None and any(m[1] in ("POLICY", "ROOT") for m in pol_meta):
                shared_blp_np = shared_blp.cpu().numpy()

            # For SYS1 items with shared_blp, do argmax/sampling directly on GPU in one shot!
            for req_pos, kind, b0, b1, n0, n1, qb, uqo, temp, pb, bb in pol_meta:
                if kind == "POLICY":
                    if shared_blp_np is not None:
                        replies[req_pos] = ("POLICY_RES", shared_blp_np[n0:n1].copy())
                    elif qb > 0.0:
                        sc, _ = segmented_log_softmax(
                            raw_lp[n0:n1] + qb * q_f[n0:n1], b_idx_pol[n0:n1] - b0, b1 - b0
                        )
                        replies[req_pos] = ("POLICY_RES", sc.cpu().numpy())
                    else:
                        replies[req_pos] = ("POLICY_RES", raw_lp[n0:n1].cpu().numpy())
                elif kind == "ROOT":
                    if shared_blp_np is not None:
                        blp_np = shared_blp_np[n0:n1].copy()
                        bp_np = np.exp(blp_np)
                    else:
                        if qb > 0.0:
                            blp = F.log_softmax(raw_lp[n0:n1] + qb * q_f[n0:n1], dim=0)
                        else:
                            blp = raw_lp[n0:n1]
                        blp_np = blp.cpu().numpy()
                        bp_np = np.exp(blp_np)
                    replies[req_pos] = ("ROOT_RES", bp_np, blp_np, belief_map[req_pos], p_ntp_map[req_pos])
                elif kind == "SYS1":
                    if uqo:
                        sc = q_f[n0:n1]
                    elif shared_blp is not None and pb == 0.0 and bb == 0.0:
                        sc = shared_blp[n0:n1]
                    elif qb > 0.0:
                        sc = raw_lp[n0:n1] + qb * q_f[n0:n1]
                    else:
                        sc = raw_lp[n0:n1]
                    if pb != 0.0 or bb != 0.0:
                        af_sub = af_t[n0:n1].float()
                        sc = sc + pb * af_sub[:, 121] + bb * (af_sub[:, 122] + af_sub[:, 123])
                    if temp > 0.0:
                        probs = F.softmax(sc / temp, dim=0)
                        chosen_idx = int(torch.multinomial(probs, 1).item())
                    elif (b1 - b0) == 1:
                        chosen_idx = int(torch.argmax(sc).item())
                    else:
                        chosen_idx = int(
                            segmented_sample(sc, b_idx_pol[n0:n1] - b0, offsets_t[b0 : b1 + 1] - n0, greedy=True)[0][0].item()
                        )
                    replies[req_pos] = ("SYS1_RES", chosen_idx)

        if leaf_meta and leaf_v_t is not None:
            lv_np = leaf_v_t.cpu().numpy()
            for req_pos, l0, l1 in leaf_meta:
                replies[req_pos] = ("LEAVES_RES", lv_np[l0:l1].copy())

        if back_meta and back_v_t is not None:
            bv_np = back_v_t.cpu().numpy()
            for req_pos, k0, k1 in back_meta:
                replies[req_pos] = ("BACK_RES", int(np.argmax(bv_np[k0:k1])))

        out: list[tuple[int, int, tuple[Any, ...]]] = []
        for req_pos, (ws, si, _) in enumerate(flat_reqs):
            rep = replies[req_pos]
            assert rep is not None
            out.append((ws, si, rep))
        return out


# ---------------------------------------------------------------------------
# In-process batched ring evaluator (zero subprocess spawn; used by quick_eval
# and fast single-process System-1 tournaments)
# ---------------------------------------------------------------------------


class _RingEggerPlayer(GuandanPlayer):
    """Lightweight in-process System-1 EggerZero player for batched ring evaluation."""

    name = "EggerZero"

    def __init__(
        self,
        player_id: int,
        np_random: np.random.RandomState,
        model: EggerZeroNet,
        model_id: int,
        device: torch.device,
        q_blend: float = 0.0,
        use_q_only: bool = False,
        use_bf16: bool = True,
        temp: float = 0.0,
        pass_bias: float = 0.0,
        bomb_bias: float = 0.0,
    ) -> None:
        super().__init__(player_id, np_random)
        self.use_raw = True
        self.model = model
        self.model_id = model_id
        self.device = device
        self.q_blend = float(q_blend)
        self.use_q_only = bool(use_q_only)
        self.use_bf16 = use_bf16
        self.temp = float(temp)
        self.pass_bias = float(pass_bias)
        self.bomb_bias = float(bomb_bias)
        self.tracker = HistoryTracker()
        self._game_ref: Any = None
        self._prev_deal_result: list[int] | None = None

    def attach_game(self, game: Any) -> None:
        self._game_ref = game

    def on_episode_end(self, deal_summary, winner_team) -> None:
        res = deal_summary.get("result") if isinstance(deal_summary, dict) else None
        self._prev_deal_result = list(res) if res else None
        self.tracker.reset()

    def tribute_act(self, actionLists, rank):
        cur_rank = CARD_RANK_INDEX[rank]
        if len(actionLists) == 1:
            act = actionLists[0]
        else:
            act = choose_best_tribute_action(actionLists, cards_strs_to_counts(self.current_hand_str), cur_rank)
        self.execute_tribute(act)
        receiver = -1
        if self._prev_deal_result and len(self._prev_deal_result) == 4:
            if ((self._prev_deal_result[-1] + self._prev_deal_result[-2]) & 1) != 0:
                receiver = int(self._prev_deal_result[0])
        self.tracker.record_tribute(self.player_id, receiver, act[2][0], cur_rank, is_back=False)
        return act

    @torch.inference_mode()
    def back_act(self, actionLists, rank, tribute_result):
        cur_rank = CARD_RANK_INDEX[rank]
        my_payer = -1
        for payer, receiver, card_str in tribute_result:
            self.tracker.record_tribute(int(payer), int(receiver), card_str, cur_rank, is_back=False)
            if int(receiver) == self.player_id:
                my_payer = int(payer)

        if len(actionLists) == 1:
            act = actionLists[0]
            self.execute_back(act)
            self.tracker.record_tribute(self.player_id, my_payer, act[2][0], cur_rank, is_back=True)
            return act

        planes, gf = _build_back_act_features(
            self.player_id, self.current_hand_str, actionLists, cur_rank, self._game_ref, tracker=self.tracker
        )
        K = len(actionLists)
        bf16_w = bool(getattr(self.model, "_bf16_weights", False))
        fd = torch.bfloat16 if bf16_w else torch.float32
        cp_t = torch.from_numpy(planes).to(device=self.device, dtype=fd, non_blocking=True)
        gf_t = torch.from_numpy(gf).to(device=self.device, dtype=fd, non_blocking=True)
        hd_t = torch.zeros((K, 0, HIST_DISC_DIM), dtype=torch.int16, device=self.device)
        hc_t = torch.zeros((K, 0, HIST_CONT_DIM), dtype=fd, device=self.device)
        hl_t = torch.zeros((K,), dtype=torch.long, device=self.device)
        if bf16_w:
            enc = self.model.encode_local_state(cp_t, gf_t, hd_t, hc_t, hl_t)
            _, v_loc, _ = self.model.evaluate_local_value(enc["state_ctx"])
        else:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self.use_bf16 and self.device.type == "cuda"):
                enc = self.model.encode_local_state(cp_t, gf_t, hd_t, hc_t, hl_t)
                _, v_loc, _ = self.model.evaluate_local_value(enc["state_ctx"])
        best_idx = int(torch.argmax(v_loc).item())
        act = actionLists[best_idx]
        self.execute_back(act)
        self.tracker.record_tribute(self.player_id, my_payer, act[2][0], cur_rank, is_back=True)
        return act

    def prepare_obs(self, state: dict[str, Any]) -> tuple[dict[str, Any] | None, int]:
        actions = state.get("actions", [])
        if not actions or not self.current_hand:
            return None, -1
        cur_rank = int(state["rank_list"][state["play_team"]])
        self.tracker.sync_from_state(state, cur_rank)
        self.tracker.apply_prev_deal_public_info(self._prev_deal_result, state, self.player_id)
        if len(actions) == 1:
            return None, 0
        hand_cnt = card_objs_to_counts(self.current_hand)
        return encode_observation(state, self.tracker, my_hand_counts=hand_cnt), -2

    def finish_action(self, state: dict[str, Any], chosen_idx: int) -> list[Any]:
        actions = state.get("actions", [])
        if not actions or chosen_idx < 0:
            return []
        cur_rank = int(state["rank_list"][state["play_team"]])
        chosen_act = actions[chosen_idx]
        is_lead = int(state["greaterPos"]) < 0 or int(state["greaterPos"]) == self.player_id
        is_out_after = chosen_act[0] != "PASS" and len(chosen_act[2]) == len(self.current_hand)
        self.tracker.record_ply(self.player_id, chosen_act, cur_rank, is_lead, is_out_after)
        self.tracker.trace_len = len(state.get("trace", [])) + 1
        return chosen_act


@torch.inference_mode()
def evaluate_system1_ring_inprocess(
    models: list[EggerZeroNet],
    side_a_cfg: dict[str, Any],
    side_b_cfg: dict[str, Any],
    jobs: list[tuple[int, int, bool]],
    device: torch.device,
    use_bf16: bool = True,
    ring_cap: int = 32,
    side_a2_cfg: Optional[dict[str, Any]] = None,
    side_b2_cfg: Optional[dict[str, Any]] = None,
) -> list[dict[str, Any]]:
    """Run System-1 games concurrently in-process, batching all Egger decisions onto GPU."""
    cls_cache: dict[str, Any] = {}
    cfg_a2 = side_a2_cfg if side_a2_cfg is not None else side_a_cfg
    cfg_b2 = side_b2_cfg if side_b2_cfg is not None else side_b_cfg

    def _build_seat(cfg: dict[str, Any], seat: int, seed: int) -> Any:
        s = seed + seat * 101
        if cfg["is_egger"]:
            mid = cfg["model_id"]
            return _RingEggerPlayer(
                player_id=seat,
                np_random=np.random.RandomState(s),
                model=models[mid],
                model_id=mid,
                device=device,
                q_blend=cfg["q_blend"],
                use_q_only=cfg["use_q_only"],
                use_bf16=use_bf16,
                temp=cfg.get("temp", 0.0),
                pass_bias=cfg.get("pass_bias", 0.0),
                bomb_bias=cfg.get("bomb_bias", 0.0),
            )
        return make_external_agent(cfg["spec"], seat, np.random.RandomState(s), cls_cache=cls_cache, device="cpu")

    job_iter = iter(jobs)
    active: list[dict[str, Any]] = []
    results: list[dict[str, Any]] = []

    def _refill() -> None:
        while len(active) < ring_cap:
            try:
                game_idx, seed, swap = next(job_iter)
            except StopIteration:
                break
            seats_a = (1, 3) if swap else (0, 2)
            seats_b = (0, 2) if swap else (1, 3)
            team_a = 1 if swap else 0
            team_b = 0 if swap else 1
            seat_map = {
                seats_a[0]: _build_seat(side_a_cfg, seats_a[0], seed),
                seats_a[1]: _build_seat(cfg_a2, seats_a[1], seed),
                seats_b[0]: _build_seat(side_b_cfg, seats_b[0], seed + 5000),
                seats_b[1]: _build_seat(cfg_b2, seats_b[1], seed + 5000),
            }
            players = [seat_map[i] for i in range(4)]
            game = GuandanGame()
            game.perfect_info = False
            game.np_random = np.random.RandomState(seed)
            state, pid = game.init_game(players)
            for p in players:
                if isinstance(p, _RingEggerPlayer):
                    p.attach_game(game)
            active.append(
                {
                    "game_idx": game_idx,
                    "seats_a": seats_a,
                    "team_a": team_a,
                    "team_b": team_b,
                    "players": players,
                    "game": game,
                    "state": state,
                    "pid": pid,
                    "time_a": 0.0,
                    "time_b": 0.0,
                    "dec_a": 0,
                    "dec_b": 0,
                }
            )

    _refill()

    while active:
        pending_by_key: dict[tuple[int, float, bool, float, float, float], list[tuple[dict[str, Any], dict[str, Any], float]]] = {}
        still_active: list[dict[str, Any]] = []

        for inst in active:
            game = inst["game"]
            players = inst["players"]
            seats_a = inst["seats_a"]

            while not game.is_over():
                pid = inst["pid"]
                state = inst["state"]
                p = players[pid]
                has_act = bool(state.get("actions"))

                if isinstance(p, _RingEggerPlayer):
                    t_enc = time.perf_counter()
                    enc, forced_idx = p.prepare_obs(state)
                    dt_enc = time.perf_counter() - t_enc
                    if enc is None:
                        act = p.finish_action(state, forced_idx) if forced_idx >= 0 else []
                        if pid in seats_a:
                            inst["time_a"] += dt_enc
                            if has_act:
                                inst["dec_a"] += 1
                        else:
                            inst["time_b"] += dt_enc
                            if has_act:
                                inst["dec_b"] += 1
                        inst["state"], inst["pid"] = game.step(act)
                        continue
                    key = (p.model_id, p.q_blend, p.use_q_only, p.temp, p.pass_bias, p.bomb_bias)
                    pending_by_key.setdefault(key, []).append((inst, enc, dt_enc))
                    break
                else:
                    ts = time.perf_counter()
                    act = p.step(state)
                    dt = time.perf_counter() - ts
                    if pid in seats_a:
                        inst["time_a"] += dt
                        if has_act:
                            inst["dec_a"] += 1
                    else:
                        inst["time_b"] += dt
                        if has_act:
                            inst["dec_b"] += 1
                    inst["state"], inst["pid"] = game.step(act)

            if game.is_over():
                team_a, team_b = inst["team_a"], inst["team_b"]
                results.append(
                    {
                        "game_idx": inst["game_idx"],
                        "a_won_game": int(game.winner_team == team_a),
                        "a_deal_wins": int(game.gwin[team_a]),
                        "b_deal_wins": int(game.gwin[team_b]),
                        "a_rank": int(game.team1_rank if team_a == 1 else game.team0_rank),
                        "b_rank": int(game.team1_rank if team_b == 1 else game.team0_rank),
                        "time_a": float(inst["time_a"]),
                        "time_b": float(inst["time_b"]),
                        "dec_a": int(inst["dec_a"]),
                        "dec_b": int(inst["dec_b"]),
                    }
                )
            else:
                still_active.append(inst)

        active = still_active
        _refill()

        for (model_id, q_blend, use_q_only, temp, pass_bias, bomb_bias), group in pending_by_key.items():
            model = models[model_id]
            bf16_w = bool(getattr(model, "_bf16_weights", False))
            fd = torch.bfloat16 if bf16_w else torch.float32
            use_ac = (not bf16_w) and use_bf16 and (device.type == "cuda")

            t_gpu = time.perf_counter()
            B = len(group)
            cp = np.stack([g[1]["card_planes"] for g in group])
            gf = np.stack([g[1]["global_feat"] for g in group])
            lens = np.array([int(g[1]["hist_disc"].shape[0]) for g in group], dtype=np.int64)
            max_l = int(lens.max()) if B > 0 else 0
            hd = np.zeros((B, max_l, HIST_DISC_DIM), dtype=np.int16)
            hc = np.zeros((B, max_l, HIST_CONT_DIM), dtype=np.float32)
            for i, (_, enc, _) in enumerate(group):
                li = int(lens[i])
                if li > 0:
                    hd[i, :li] = enc["hist_disc"]
                    hc[i, :li] = enc["hist_cont"]

            act_list = [g[1]["action_feats"] for g in group]
            al_np = np.array([int(a.shape[0]) for a in act_list], dtype=np.int64)
            max_a = int(al_np.max()) if B > 0 else 1
            offsets_np = np.zeros(B + 1, dtype=np.int64)
            np.cumsum(al_np, out=offsets_np[1:])

            cp_t = torch.from_numpy(cp).to(device=device, dtype=fd, non_blocking=True)
            gf_t = torch.from_numpy(gf).to(device=device, dtype=fd, non_blocking=True)
            hd_t = torch.from_numpy(hd).to(device=device, non_blocking=True)
            hc_t = torch.from_numpy(hc).to(device=device, dtype=fd, non_blocking=True)
            hl_t = torch.from_numpy(lens).to(device=device, non_blocking=True)
            af_t = torch.from_numpy(np.concatenate(act_list, axis=0)).to(
                device=device, dtype=fd, non_blocking=True
            )
            offsets_t = torch.from_numpy(offsets_np).to(device=device, non_blocking=True)
            al_t = torch.from_numpy(al_np).to(device=device, non_blocking=True)
            b_idx = torch.repeat_interleave(
                torch.arange(B, device=device, dtype=torch.long), al_t
            )

            if use_ac:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    enc_out = model.encode_local_state(cp_t, gf_t, hd_t, hc_t, hl_t)
                    logits, q_vals = model.score_actions(
                        enc_out["state_ctx"],
                        enc_out["per_card_ctx"],
                        af_t,
                        b_idx,
                        offsets=offsets_t,
                        max_actions=max_a,
                    )
            else:
                enc_out = model.encode_local_state(cp_t, gf_t, hd_t, hc_t, hl_t)
                logits, q_vals = model.score_actions(
                    enc_out["state_ctx"],
                    enc_out["per_card_ctx"],
                    af_t,
                    b_idx,
                    offsets=offsets_t,
                    max_actions=max_a,
                )

            if use_q_only:
                sc = q_vals.float()
            elif q_blend > 0.0:
                lp, _ = segmented_log_softmax(logits, b_idx, B)
                sc = lp + q_blend * q_vals.float()
            else:
                sc = logits.float()

            if pass_bias != 0.0 or bomb_bias != 0.0:
                af_f = af_t.float()
                sc = sc + pass_bias * af_f[:, 121] + bomb_bias * (af_f[:, 122] + af_f[:, 123])

            if temp > 0.0:
                lp_s, _ = segmented_log_softmax(sc / temp, b_idx, B)
                chosen_loc, _ = segmented_sample(lp_s, b_idx, offsets_t, greedy=False)
            else:
                chosen_loc, _ = segmented_sample(sc, b_idx, offsets_t, greedy=True)
            chosen_arr = chosen_loc.cpu().numpy()
            dt_gpu_each = (time.perf_counter() - t_gpu) / max(1, B)

            for (inst, _, dt_enc), c_idx in zip(group, chosen_arr):
                pid = inst["pid"]
                state = inst["state"]
                p = inst["players"][pid]
                act = p.finish_action(state, int(c_idx))
                if pid in inst["seats_a"]:
                    inst["time_a"] += dt_enc + dt_gpu_each
                    inst["dec_a"] += 1
                else:
                    inst["time_b"] += dt_enc + dt_gpu_each
                    inst["dec_b"] += 1
                inst["state"], inst["pid"] = inst["game"].step(act)

    return results


# ---------------------------------------------------------------------------
# High-level tournament orchestrator
# ---------------------------------------------------------------------------


def _aggregate_and_print(
    spec_a: str,
    spec_b: str,
    game_results: list[dict[str, Any]],
    wall: float,
    workers_used: int,
    verbose: bool = True,
) -> dict[str, Any]:
    games_played = len(game_results)
    a_game_wins = sum(r["a_won_game"] for r in game_results)
    a_deal_wins = sum(r["a_deal_wins"] for r in game_results)
    b_deal_wins = sum(r["b_deal_wins"] for r in game_results)
    a_rank_sum = sum(r["a_rank"] for r in game_results)
    b_rank_sum = sum(r["b_rank"] for r in game_results)
    time_a = sum(r["time_a"] for r in game_results)
    time_b = sum(r["time_b"] for r in game_results)
    dec_a = sum(r["dec_a"] for r in game_results)
    dec_b = sum(r["dec_b"] for r in game_results)

    total_deals = a_deal_wins + b_deal_wins
    res = {
        "games": games_played,
        "deals": total_deals,
        "a_game_wr": a_game_wins / max(1, games_played),
        "a_deal_wr": a_deal_wins / max(1, total_deals),
        "a_avg_rank": a_rank_sum / max(1, games_played),
        "b_avg_rank": b_rank_sum / max(1, games_played),
        "a_ms": time_a / max(1, dec_a) * 1000.0,
        "b_ms": time_b / max(1, dec_b) * 1000.0,
        "wall_s": wall,
        "deals_per_s": total_deals / max(1e-6, wall),
        "workers": workers_used,
    }
    if verbose:
        print(
            f"[{spec_a} vs {spec_b}] {games_played} games ({total_deals} deals) in {wall:.1f}s "
            f"({res['deals_per_s']:.2f} deals/s, workers={workers_used})\n"
            f"  A game_WR={a_game_wins}/{games_played} ({res['a_game_wr']:.1%}) | "
            f"deal_WR={a_deal_wins}/{total_deals} ({res['a_deal_wr']:.1%}) | "
            f"avg_rank={res['a_avg_rank']:.2f} vs {res['b_avg_rank']:.2f}\n"
            f"  latency: A={res['a_ms']:.2f} ms/dec ({dec_a} dec) | B={res['b_ms']:.2f} ms/dec ({dec_b} dec)",
            flush=True,
        )
    return res


def _run_single_proc_search(
    models: list[EggerZeroNet],
    dev: torch.device,
    side_a_cfg: dict[str, Any],
    side_b_cfg: dict[str, Any],
    jobs: list[tuple[int, int, bool]],
    search_cfg: SearchConfig,
    side_a2_cfg: Optional[dict[str, Any]] = None,
    side_b2_cfg: Optional[dict[str, Any]] = None,
) -> list[dict[str, Any]]:
    cls_cache: dict[str, Any] = {}
    results: list[dict[str, Any]] = []
    cfg_a2 = side_a2_cfg if side_a2_cfg is not None else side_a_cfg
    cfg_b2 = side_b2_cfg if side_b2_cfg is not None else side_b_cfg

    def _build_seat(cfg: dict[str, Any], seat: int, seed: int) -> Any:
        s = seed + seat * 101
        if cfg["is_egger"]:
            t = cfg.get("temp", 0.0)
            return EggerZeroAgent(
                player_id=seat,
                np_random=np.random.RandomState(s),
                model=models[cfg["model_id"]],
                device=str(dev),
                use_search=cfg["use_search"],
                search_cfg=search_cfg,
                greedy=(t <= 0.0),
                q_blend=cfg["q_blend"],
                use_q_only=cfg["use_q_only"],
            )
        return make_external_agent(cfg["spec"], seat, np.random.RandomState(s), cls_cache=cls_cache, device="cpu")

    for game_idx, seed, swap in jobs:
        seats_a = (1, 3) if swap else (0, 2)
        seats_b = (0, 2) if swap else (1, 3)
        team_a = 1 if swap else 0
        team_b = 0 if swap else 1
        seat_map = {
            seats_a[0]: _build_seat(side_a_cfg, seats_a[0], seed),
            seats_a[1]: _build_seat(cfg_a2, seats_a[1], seed),
            seats_b[0]: _build_seat(side_b_cfg, seats_b[0], seed + 5000),
            seats_b[1]: _build_seat(cfg_b2, seats_b[1], seed + 5000),
        }
        players = [seat_map[i] for i in range(4)]

        game = GuandanGame()
        game.perfect_info = False
        game.np_random = np.random.RandomState(seed)
        state, pid = game.init_game(players)
        for p in players:
            if isinstance(p, EggerZeroAgent):
                p.attach_game(game)
        ta = tb = 0.0
        da = db = 0
        while not game.is_over():
            has_act = bool(state.get("actions"))
            ts = time.perf_counter()
            act = players[pid].step(state)
            dt = time.perf_counter() - ts
            if pid in seats_a:
                ta += dt
                if has_act:
                    da += 1
            else:
                tb += dt
                if has_act:
                    db += 1
            state, pid = game.step(act)

        results.append(
            {
                "game_idx": game_idx,
                "a_won_game": int(game.winner_team == team_a),
                "a_deal_wins": int(game.gwin[team_a]),
                "b_deal_wins": int(game.gwin[team_b]),
                "a_rank": int(game.team1_rank if team_a == 1 else game.team0_rank),
                "b_rank": int(game.team1_rank if team_b == 1 else game.team0_rank),
                "time_a": ta,
                "time_b": tb,
                "dec_a": da,
                "dec_b": db,
            }
        )
    return results


def evaluate_matchup_fast(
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
    verbose: bool = True,
    spec_a2: Optional[str] = None,
    spec_b2: Optional[str] = None,
) -> dict[str, Any]:
    """Run duplicate-seed seat-swapped evaluation with optimal CPU+GPU parallelism.

    Supports both 2v2 (`spec_a2=None, spec_b2=None`) and 1+1 ad-hoc partner matchups
    (`(spec_a, spec_a2) vs (spec_b, spec_b2)`).
    """
    jobs: list[tuple[int, int, bool]] = []
    idx = 0
    for k in range(num_seeds):
        seed = base_seed + k * 37
        for swap in (False, True):
            jobs.append((idx, seed, swap))
            idx += 1
    total_games = len(jobs)

    eff_a2 = spec_a2 if spec_a2 is not None else spec_a
    eff_b2 = spec_b2 if spec_b2 is not None else spec_b
    label_a = spec_a if eff_a2 == spec_a else f"{spec_a}+{eff_a2}"
    label_b = spec_b if eff_b2 == spec_b else f"{spec_b}+{eff_b2}"

    model_registry: dict[tuple[str, bool], int] = {}
    side_a_cfg = parse_agent_spec(spec_a, model_registry, q_blend=q_blend, use_q_only=use_q_only)
    side_a2_cfg = parse_agent_spec(eff_a2, model_registry, q_blend=q_blend, use_q_only=use_q_only)
    side_b_cfg = parse_agent_spec(spec_b, model_registry, q_blend=q_blend, use_q_only=use_q_only)
    side_b2_cfg = parse_agent_spec(eff_b2, model_registry, q_blend=q_blend, use_q_only=use_q_only)

    all_cfgs = (side_a_cfg, side_a2_cfg, side_b_cfg, side_b2_cfg)
    uses_search = any(c["use_search"] for c in all_cfgs)
    has_heavy_cpu_opp = any(c["spec"].split(":", 1)[0] in _HEAVY_CPU_BASELINES for c in all_cfgs)

    dev = torch.device(device if (device != "cuda" or torch.cuda.is_available()) else "cpu")
    if dev.type == "cuda":
        torch.set_float32_matmul_precision("high")

    # Load each unique checkpoint ONCE on GPU in pre-cast BF16 + CUDA Graphs
    models: list[EggerZeroNet] = [None] * len(model_registry)  # type: ignore[list-item]
    for (ckpt_path, use_ema), mid in model_registry.items():
        m, dev = load_egger_model(ckpt_path, device=device, use_ema=use_ema, bf16_weights=True)
        models[mid] = m

    # Auto-select optimal worker count & per-worker concurrency
    cpu_cnt = os.cpu_count() or 1
    if workers <= 0:
        default_w = max(1, cpu_cnt - 1)
        if uses_search:
            n_workers = min(total_games, default_w)
        elif has_heavy_cpu_opp:
            n_workers = min(total_games, default_w)
        else:
            # Pure System-1 vs lightweight rule/Egger opponent: in-process ring avoids spawn & IPC
            # overhead up to 24 games; beyond that, multi-worker saturates all CPU cores.
            n_workers = 1 if total_games <= 24 else min(total_games, default_w)
    else:
        n_workers = min(total_games, max(1, workers))

    t0 = time.perf_counter()

    # Single-process paths
    if n_workers <= 1:
        try:
            if uses_search:
                game_results = _run_single_proc_search(
                    models, dev, side_a_cfg, side_b_cfg, jobs, search_cfg, side_a2_cfg, side_b2_cfg
                )
            else:
                game_results = evaluate_system1_ring_inprocess(
                    models=models,
                    side_a_cfg=side_a_cfg,
                    side_b_cfg=side_b_cfg,
                    jobs=jobs,
                    device=dev,
                    use_bf16=True,
                    ring_cap=min(32, max(1, total_games)),
                    side_a2_cfg=side_a2_cfg,
                    side_b2_cfg=side_b2_cfg,
                )
        finally:
            for m in models:
                if m is not None and getattr(m, "_cg_cache", None) is not None:
                    m._cg_cache = None
            models.clear()
            if dev.type == "cuda":
                gc.collect()
                torch.cuda.empty_cache()
        wall = time.perf_counter() - t0
        return _aggregate_and_print(label_a, label_b, game_results, wall, workers_used=1, verbose=verbose)

    # Per-worker concurrent game ring capacity:
    # - System-2: launch all games up to 3 per worker so zero wave-2 tail idle time & high mega-batching
    # - System-1: up to 16 games per worker
    if uses_search:
        ring_cap = max(1, min(3, (total_games + n_workers - 1) // n_workers))
    elif has_heavy_cpu_opp and not any(c["is_egger"] for c in all_cfgs):
        ring_cap = 1
    else:
        ring_cap = max(1, min(16, (total_games + n_workers - 1) // n_workers))

    ctx = mp.get_context("spawn")
    parent_conns: list[Connection] = []
    procs: list[mp.Process] = []

    prev_cuda_vis = os.environ.get("CUDA_VISIBLE_DEVICES")
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    try:
        for _ in range(n_workers):
            p_conn, c_conn = ctx.Pipe()
            proc = ctx.Process(
                target=eval_worker_main,
                args=(
                    c_conn,
                    side_a_cfg,
                    side_b_cfg,
                    search_cfg,
                    ring_cap,
                    side_a2_cfg,
                    side_b2_cfg,
                ),
                daemon=True,
            )
            proc.start()
            c_conn.close()
            parent_conns.append(p_conn)
            procs.append(proc)
    finally:
        if prev_cuda_vis is None:
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        else:
            os.environ["CUDA_VISIBLE_DEVICES"] = prev_cuda_vis

    gpu_server = _UnifiedGpuMegaBatchServer(models=models, device=dev, use_bf16=True)
    pending_jobs = list(jobs)
    remaining_init_workers = n_workers
    active_conns = list(parent_conns)
    game_results: list[dict[str, Any]] = []

    try:
        while len(game_results) < total_games and active_conns:
            ready = list(wait(active_conns, timeout=0.02))
            if not ready:
                if all(not p.is_alive() for p in procs) and len(game_results) < total_games:
                    raise RuntimeError(
                        f"All evaluation workers exited early ({len(game_results)}/{total_games} games done)."
                    )
                continue

            # Brief micro-coalesce window (0.5ms) to pull in sibling workers finishing CPU steps together
            if len(ready) < len(active_conns):
                remaining = [c for c in active_conns if c not in ready]
                extra = wait(remaining, timeout=0.0005)
                if extra:
                    ready.extend(extra)

            # Collect all GPU inference sub-requests across ready workers
            # worker_slots[ws] = (conn, msg_kind, n_subs, reply_slots)
            worker_slots: list[tuple[Connection, str, list[Any]]] = []
            reqs_by_model: dict[int, list[tuple[int, int, tuple[Any, ...]]]] = {}

            for conn in ready:
                try:
                    msg = conn.recv()
                except (EOFError, OSError):
                    if conn in active_conns:
                        active_conns.remove(conn)
                    continue

                kind = msg[0]
                if kind == "NEED_JOBS":
                    want = int(msg[1])
                    denom = max(1, remaining_init_workers)
                    take = min(want, (len(pending_jobs) + denom - 1) // denom) if pending_jobs else 0
                    remaining_init_workers = max(0, remaining_init_workers - 1)
                    batch_jobs = pending_jobs[:take]
                    del pending_jobs[:take]
                    conn.send(("JOBS", batch_jobs))
                elif kind == "GAME_DONE_REQ":
                    res = msg[1]
                    game_results.append(res)
                    if show_progress:
                        aw = sum(r["a_won_game"] for r in game_results)
                        ad = sum(r["a_deal_wins"] for r in game_results)
                        bd = sum(r["b_deal_wins"] for r in game_results)
                        el = time.perf_counter() - t0
                        print(
                            f"  [eval {len(game_results):2d}/{total_games}] "
                            f"A game={aw}/{len(game_results)} ({aw/len(game_results):.1%}) | "
                            f"deal={ad}/{ad+bd} ({ad/max(1,ad+bd):.1%}) | {el:.1f}s",
                            flush=True,
                        )
                    if pending_jobs:
                        conn.send(("JOB", pending_jobs.pop(0)))
                    else:
                        conn.send(("NO_JOB",))
                elif kind == "WORKER_EXIT":
                    if conn in active_conns:
                        active_conns.remove(conn)
                elif kind == "MULTI_REQ":
                    sub_reqs = msg[1]
                    ws = len(worker_slots)
                    worker_slots.append((conn, "MULTI_REQ", [None] * len(sub_reqs)))
                    for si, sub in enumerate(sub_reqs):
                        mid = int(sub[1])
                        reqs_by_model.setdefault(mid, []).append((ws, si, sub))
                elif kind == "BACK_VAL":
                    ws = len(worker_slots)
                    worker_slots.append((conn, "BACK_VAL", [None]))
                    mid = int(msg[1])
                    reqs_by_model.setdefault(mid, []).append((ws, 0, msg))

            # Execute ONE unified backbone mega-batch per model_id
            for mid, flat_reqs in reqs_by_model.items():
                flat_replies = gpu_server.run_unified_mega_batch(mid, flat_reqs)
                for ws, si, rep in flat_replies:
                    worker_slots[ws][2][si] = rep

            # Send replies back to each waiting worker
            for conn, msg_kind, rep_slots in worker_slots:
                if msg_kind == "MULTI_REQ":
                    conn.send(("MULTI_RES", rep_slots))
                else:
                    conn.send(rep_slots[0])
    finally:
        for conn in parent_conns:
            try:
                conn.send(("STOP",))
            except Exception:
                pass
            try:
                conn.close()
            except Exception:
                pass
        for proc in procs:
            proc.join(timeout=3.0)
        for m in models:
            if m is not None and getattr(m, "_cg_cache", None) is not None:
                m._cg_cache = None
        models.clear()
        if dev.type == "cuda":
            gc.collect()
            torch.cuda.empty_cache()
            if proc.is_alive():
                proc.terminate()

    wall = time.perf_counter() - t0
    return _aggregate_and_print(label_a, label_b, game_results, wall, workers_used=n_workers, verbose=verbose)

"""Parallel multi-worker + centralized GPU mega-batch evaluation engine for EggerZero.

Supports:
1. Multi-process CPU workers + centralized RTX 5080 BF16 mega-batch server for
   both System-1 (multi-game ring per worker) and System-2 (IS-Search with
   dynamic work stealing & cross-worker mega-batching).
2. Zero-spawn in-process batched ring evaluator for `trainer.py:quick_eval` and
   `--workers 1` System-1 evaluation.
"""

from __future__ import annotations

import multiprocessing as mp
import os
import time
from multiprocessing.connection import Connection, wait
from typing import Any, Optional

import numpy as np
import torch
import torch.nn.functional as F

from guandan_rlcard.baselines import get_agent_class
from guandan_rlcard.constants import CARD_RANK_INDEX
from guandan_rlcard.game.game import GuandanGame
from guandan_rlcard.game.player import GuandanPlayer

from egger.agent import EggerZeroAgent, load_egger_model
from egger.encoding import (
    HIST_CONT_DIM,
    HIST_DISC_DIM,
    HistoryTracker,
    card_objs_to_counts,
    encode_observation,
)
from egger.eval_worker import _build_back_act_features, eval_worker_main
from egger.model import EggerZeroNet, segmented_log_softmax, segmented_sample
from egger.search_core import SearchConfig

_EGGER_PREFIXES = ("egger:", "egger_ema:", "egger_search:", "egger_search_ema:")


def parse_agent_spec(
    spec: str,
    model_registry: dict[tuple[str, bool], int],
    q_blend: float,
    use_q_only: bool,
) -> dict[str, Any]:
    if spec.startswith(_EGGER_PREFIXES):
        prefix, ckpt_path = spec.split(":", 1)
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
            "q_blend": float(q_blend),
            "use_q_only": bool(use_q_only),
        }
    return {
        "spec": spec,
        "is_egger": False,
        "use_search": False,
        "model_id": -1,
        "q_blend": 0.0,
        "use_q_only": False,
    }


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
    hc = np.zeros((u_tot, max_l, HIST_CONT_DIM), dtype=np.float16)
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
    hc_t = torch.from_numpy(hc).to(device=device, dtype=f_dtype, non_blocking=True)
    hl_t = torch.from_numpy(hl).to(device=device, non_blocking=True)
    return hd_t, hc_t, hl_t


class _GpuMegaBatchServer:
    """Executes dynamically merged GPU mega-batches across multiple CPU eval workers."""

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

    def _dtype_and_autocast(self, model_id: int) -> tuple[torch.dtype, bool]:
        bf16_w = self.bf16_flags[model_id]
        fd = torch.bfloat16 if bf16_w else torch.float32
        use_ac = (not bf16_w) and self.use_bf16 and (self.device.type == "cuda")
        return fd, use_ac

    @torch.inference_mode()
    def run_policy_mega_batch(
        self,
        model_id: int,
        reqs: list[tuple[Connection, tuple[Any, ...]]],
    ) -> None:
        """Merge ALL ready SYS1_BATCH and SEARCH_POLICY requests for `model_id` into one GPU call."""
        model = self.models[model_id]
        dev = self.device
        fd, use_ac = self._dtype_and_autocast(model_id)

        cp_list: list[np.ndarray] = []
        gf_list: list[np.ndarray] = []
        uhd_list: list[np.ndarray] = []
        uhc_list: list[np.ndarray] = []
        uhl_list: list[np.ndarray] = []
        hg_list: list[np.ndarray] = []
        af_list: list[np.ndarray] = []
        al_list: list[np.ndarray] = []
        meta: list[tuple[Connection, str, int, int, int, int, float, bool]] = []

        b_off = 0
        u_off = 0
        n_off = 0
        needs_hg = False

        for conn, msg in reqs:
            kind = msg[0]
            if kind == "SEARCH_POLICY":
                _, _, cp, gf, uhd, uhc, uhl, hg, af, al, q_blend = msg
                use_q_only = False
                b_r = int(cp.shape[0])
                u_r = int(uhd.shape[0])
                n_r = int(af.shape[0])
                if u_r != b_r:
                    needs_hg = True
                hg_shifted = hg.astype(np.int64, copy=False) + u_off
            else:
                # SYS1_BATCH
                _, _, cp, gf, hd, hc, hl, af, al, q_blend, use_q_only = msg
                uhd, uhc, uhl = hd, hc, hl
                b_r = int(cp.shape[0])
                u_r = b_r
                n_r = int(af.shape[0])
                hg_shifted = np.arange(u_off, u_off + b_r, dtype=np.int64)

            cp_list.append(cp)
            gf_list.append(gf)
            uhd_list.append(uhd)
            uhc_list.append(uhc)
            uhl_list.append(uhl)
            hg_list.append(hg_shifted)
            af_list.append(af)
            al_list.append(al)
            meta.append((conn, kind, b_off, b_off + b_r, n_off, n_off + n_r, float(q_blend), bool(use_q_only)))
            b_off += b_r
            u_off += u_r
            n_off += n_r

        cp_t = torch.from_numpy(np.concatenate(cp_list, axis=0)).to(
            device=dev, dtype=fd, non_blocking=True
        )
        gf_t = torch.from_numpy(np.concatenate(gf_list, axis=0)).to(
            device=dev, dtype=fd, non_blocking=True
        )
        hd_t, hc_t, hl_t = _pad_and_concat_hists(uhd_list, uhc_list, uhl_list, dev, fd)
        hg_t = (
            torch.from_numpy(np.concatenate(hg_list, axis=0)).to(device=dev, non_blocking=True)
            if needs_hg
            else None
        )

        al_all = np.concatenate(al_list, axis=0).astype(np.int64, copy=False)
        max_a = int(al_all.max()) if al_all.size > 0 else 1
        offsets_np = np.zeros(b_off + 1, dtype=np.int64)
        np.cumsum(al_all, out=offsets_np[1:])
        offsets_t = torch.from_numpy(offsets_np).to(device=dev, non_blocking=True)
        af_t = torch.from_numpy(np.concatenate(af_list, axis=0)).to(
            device=dev, dtype=fd, non_blocking=True
        )
        al_t = torch.from_numpy(al_all).to(device=dev, non_blocking=True)
        b_idx = torch.repeat_interleave(
            torch.arange(b_off, device=dev, dtype=torch.long), al_t
        )

        if use_ac:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                enc = model.encode_local_state(
                    cp_t, gf_t, hd_t, hc_t, hl_t, hist_group_idx=hg_t
                )
                logits, q_vals = model.score_actions(
                    enc["state_ctx"],
                    enc["per_card_ctx"],
                    af_t,
                    b_idx,
                    offsets=offsets_t,
                    max_actions=max_a,
                )
        else:
            enc = model.encode_local_state(
                cp_t, gf_t, hd_t, hc_t, hl_t, hist_group_idx=hg_t
            )
            logits, q_vals = model.score_actions(
                enc["state_ctx"],
                enc["per_card_ctx"],
                af_t,
                b_idx,
                offsets=offsets_t,
                max_actions=max_a,
            )

        log_probs, _ = segmented_log_softmax(logits, b_idx, b_off)
        q_f = q_vals.float()

        # Fast path when all requests share identical q_blend and none use_q_only
        all_same_qb = all(m[6] == meta[0][6] and not m[7] for m in meta)
        shared_blended: Optional[torch.Tensor] = None
        if all_same_qb:
            qb0 = meta[0][6]
            if qb0 > 0.0:
                shared_blended, _ = segmented_log_softmax(log_probs + qb0 * q_f, b_idx, b_off)
            else:
                shared_blended = log_probs

        for conn, kind, b0, b1, n0, n1, qb, uqo in meta:
            if kind == "SEARCH_POLICY":
                if shared_blended is not None:
                    sc = shared_blended[n0:n1]
                elif qb > 0.0:
                    sc, _ = segmented_log_softmax(
                        log_probs[n0:n1] + qb * q_f[n0:n1], b_idx[n0:n1] - b0, b1 - b0
                    )
                else:
                    sc = log_probs[n0:n1]
                conn.send(("POLICY_RES", sc.cpu().numpy()))
            else:
                if uqo:
                    sc = q_f[n0:n1]
                elif shared_blended is not None:
                    sc = shared_blended[n0:n1]
                elif qb > 0.0:
                    sc = log_probs[n0:n1] + qb * q_f[n0:n1]
                else:
                    sc = log_probs[n0:n1]
                off_loc = offsets_t[b0 : b1 + 1] - n0
                chosen_loc, _ = segmented_sample(sc, b_idx[n0:n1] - b0, off_loc, greedy=True)
                conn.send(("SYS1_RES", chosen_loc.cpu().numpy()))

    @torch.inference_mode()
    def run_leaves_mega_batch(
        self,
        model_id: int,
        reqs: list[tuple[Connection, tuple[Any, ...]]],
    ) -> None:
        model = self.models[model_id]
        dev = self.device
        fd, use_ac = self._dtype_and_autocast(model_id)

        cp_list, gf_list, oc_list = [], [], []
        uhd_list, uhc_list, uhl_list, hg_list = [], [], [], []
        slices: list[tuple[Connection, int, int]] = []
        b_off = 0
        u_off = 0
        needs_hg = False

        for conn, msg in reqs:
            _, _, cp, gf, oc, uhd, uhc, uhl, hg = msg
            b_r = int(cp.shape[0])
            u_r = int(uhd.shape[0])
            if u_r != b_r:
                needs_hg = True
            cp_list.append(cp)
            gf_list.append(gf)
            oc_list.append(oc)
            uhd_list.append(uhd)
            uhc_list.append(uhc)
            uhl_list.append(uhl)
            hg_list.append(hg.astype(np.int64, copy=False) + u_off)
            slices.append((conn, b_off, b_off + b_r))
            b_off += b_r
            u_off += u_r

        cp_t = torch.from_numpy(np.concatenate(cp_list, axis=0)).to(
            device=dev, dtype=fd, non_blocking=True
        )
        gf_t = torch.from_numpy(np.concatenate(gf_list, axis=0)).to(
            device=dev, dtype=fd, non_blocking=True
        )
        oc_t = torch.from_numpy(np.concatenate(oc_list, axis=0)).to(
            device=dev, dtype=fd, non_blocking=True
        )
        hd_t, hc_t, hl_t = _pad_and_concat_hists(uhd_list, uhc_list, uhl_list, dev, fd)
        hg_t = (
            torch.from_numpy(np.concatenate(hg_list, axis=0)).to(device=dev, non_blocking=True)
            if needs_hg
            else None
        )

        if use_ac:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                enc = model.encode_local_state(
                    cp_t, gf_t, hd_t, hc_t, hl_t, hist_group_idx=hg_t
                )
                _, v_loc, _ = model.evaluate_local_value(enc["state_ctx"])
                _, v_ora, _ = model.evaluate_oracle(cp_t, gf_t, enc["state_ctx"], oc_t)
        else:
            enc = model.encode_local_state(
                cp_t, gf_t, hd_t, hc_t, hl_t, hist_group_idx=hg_t
            )
            _, v_loc, _ = model.evaluate_local_value(enc["state_ctx"])
            _, v_ora, _ = model.evaluate_oracle(cp_t, gf_t, enc["state_ctx"], oc_t)

        vals_np = (0.5 * v_ora + 0.5 * v_loc).cpu().numpy()
        for conn, b0, b1 in slices:
            conn.send(("LEAVES_RES", vals_np[b0:b1]))

    @torch.inference_mode()
    def run_root_mega_batch(
        self,
        model_id: int,
        reqs: list[tuple[Connection, tuple[Any, ...]]],
    ) -> None:
        model = self.models[model_id]
        dev = self.device
        fd, use_ac = self._dtype_and_autocast(model_id)

        B = len(reqs)
        cp = np.stack([m[2] for _, m in reqs])
        gf = np.stack([m[3] for _, m in reqs])
        hd_list = [m[4] for _, m in reqs]
        hc_list = [m[5] for _, m in reqs]
        lens = np.array([int(x.shape[0]) for x in hd_list], dtype=np.int64)
        max_l = int(lens.max()) if B > 0 else 0
        hd = np.zeros((B, max_l, HIST_DISC_DIM), dtype=np.int16)
        hc = np.zeros((B, max_l, HIST_CONT_DIM), dtype=np.float16)
        for i in range(B):
            li = int(lens[i])
            if li > 0:
                hd[i, :li] = hd_list[i]
                hc[i, :li] = hc_list[i]

        af_list = [m[6] for _, m in reqs]
        al_np = np.array([int(a.shape[0]) for a in af_list], dtype=np.int64)
        max_a = int(al_np.max()) if B > 0 else 1
        offsets_np = np.zeros(B + 1, dtype=np.int64)
        np.cumsum(al_np, out=offsets_np[1:])

        cp_t = torch.from_numpy(cp).to(device=dev, dtype=fd, non_blocking=True)
        gf_t = torch.from_numpy(gf).to(device=dev, dtype=fd, non_blocking=True)
        hd_t = torch.from_numpy(hd).to(device=dev, non_blocking=True)
        hc_t = torch.from_numpy(hc).to(device=dev, dtype=fd, non_blocking=True)
        hl_t = torch.from_numpy(lens).to(device=dev, non_blocking=True)
        af_t = torch.from_numpy(np.concatenate(af_list, axis=0)).to(
            device=dev, dtype=fd, non_blocking=True
        )
        offsets_t = torch.from_numpy(offsets_np).to(device=dev, non_blocking=True)
        al_t = torch.from_numpy(al_np).to(device=dev, non_blocking=True)
        b_idx = torch.repeat_interleave(
            torch.arange(B, device=dev, dtype=torch.long), al_t
        )

        if use_ac:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                st_out = model.encode_local_state(cp_t, gf_t, hd_t, hc_t, hl_t)
                logits, q_vals = model.score_actions(
                    st_out["state_ctx"],
                    st_out["per_card_ctx"],
                    af_t,
                    b_idx,
                    offsets=offsets_t,
                    max_actions=max_a,
                )
                seat_alive_mask = gf_t[:, 43:46] > 0.0
                belief_logits, _ = model.predict_belief(
                    st_out["state_ctx"], st_out["per_card_ctx"], seat_alive_mask=seat_alive_mask
                )
        else:
            st_out = model.encode_local_state(cp_t, gf_t, hd_t, hc_t, hl_t)
            logits, q_vals = model.score_actions(
                st_out["state_ctx"],
                st_out["per_card_ctx"],
                af_t,
                b_idx,
                offsets=offsets_t,
                max_actions=max_a,
            )
            seat_alive_mask = gf_t[:, 43:46] > 0.0
            belief_logits, _ = model.predict_belief(
                st_out["state_ctx"], st_out["per_card_ctx"], seat_alive_mask=seat_alive_mask
            )

        raw_lp, _ = segmented_log_softmax(logits, b_idx, B)
        q_f = q_vals.float()
        belief_probs_np = F.softmax(belief_logits.float(), dim=-1).cpu().numpy()

        for i, (conn, msg) in enumerate(reqs):
            n0 = int(offsets_np[i])
            n1 = int(offsets_np[i + 1])
            qb = float(msg[7])
            if qb > 0.0:
                blp = F.log_softmax(raw_lp[n0:n1] + qb * q_f[n0:n1], dim=0)
            else:
                blp = raw_lp[n0:n1]
            bp_np = torch.exp(blp).cpu().numpy()
            blp_np = blp.cpu().numpy()
            conn.send(("ROOT_RES", bp_np, blp_np, belief_probs_np[i]))

    @torch.inference_mode()
    def run_back_mega_batch(
        self,
        model_id: int,
        reqs: list[tuple[Connection, tuple[Any, ...]]],
    ) -> None:
        model = self.models[model_id]
        dev = self.device
        fd, use_ac = self._dtype_and_autocast(model_id)

        cp_list = [m[2] for _, m in reqs]
        gf_list = [m[3] for _, m in reqs]
        ks = [int(c.shape[0]) for c in cp_list]
        k_tot = sum(ks)

        cp_t = torch.from_numpy(np.concatenate(cp_list, axis=0)).to(
            device=dev, dtype=fd, non_blocking=True
        )
        gf_t = torch.from_numpy(np.concatenate(gf_list, axis=0)).to(
            device=dev, dtype=fd, non_blocking=True
        )
        hd_t = torch.zeros((k_tot, 0, HIST_DISC_DIM), dtype=torch.int16, device=dev)
        hc_t = torch.zeros((k_tot, 0, HIST_CONT_DIM), dtype=fd, device=dev)
        hl_t = torch.zeros((k_tot,), dtype=torch.long, device=dev)

        if use_ac:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                enc = model.encode_local_state(cp_t, gf_t, hd_t, hc_t, hl_t)
                _, v_loc, _ = model.evaluate_local_value(enc["state_ctx"])
        else:
            enc = model.encode_local_state(cp_t, gf_t, hd_t, hc_t, hl_t)
            _, v_loc, _ = model.evaluate_local_value(enc["state_ctx"])

        v_np = v_loc.cpu().numpy()
        off = 0
        for (conn, _), k_i in zip(reqs, ks):
            best_idx = int(np.argmax(v_np[off : off + k_i]))
            off += k_i
            conn.send(("BACK_RES", best_idx))


# ---------------------------------------------------------------------------
# In-process batched ring evaluator (zero subprocess spawn; used by quick_eval
# and --workers 1 System-1 tournaments)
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
    ) -> None:
        super().__init__(player_id, np_random)
        self.use_raw = True
        self.model = model
        self.model_id = model_id
        self.device = device
        self.q_blend = float(q_blend)
        self.use_q_only = bool(use_q_only)
        self.use_bf16 = use_bf16
        self.tracker = HistoryTracker()
        self._game_ref: Any = None

    def attach_game(self, game: Any) -> None:
        self._game_ref = game

    def on_episode_end(self, deal_summary, winner_team) -> None:
        self.tracker.reset()

    def tribute_act(self, actionLists, rank):
        act = actionLists[0] if len(actionLists) == 1 else sorted(actionLists, key=lambda a: a[2][0])[0]
        self.execute_tribute(act)
        self.tracker.record_tribute(self.player_id, -1, act[2][0], CARD_RANK_INDEX[rank], is_back=False)
        return act

    @torch.inference_mode()
    def back_act(self, actionLists, rank, tribute_result):
        cur_rank = CARD_RANK_INDEX[rank]
        if len(actionLists) == 1:
            act = actionLists[0]
            self.execute_back(act)
            self.tracker.record_tribute(self.player_id, -1, act[2][0], cur_rank, is_back=True)
            return act

        planes, gf = _build_back_act_features(
            self.player_id, self.current_hand_str, actionLists, cur_rank, self._game_ref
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
        for payer, receiver, _ in tribute_result:
            if receiver == self.player_id:
                self.tracker.received_tribute[receiver] = 1.0
                self.tracker.record_tribute(self.player_id, payer, act[2][0], cur_rank, is_back=True)
                break
        return act

    def prepare_obs(self, state: dict[str, Any]) -> tuple[dict[str, Any] | None, int]:
        actions = state.get("actions", [])
        if not actions or not self.current_hand:
            return None, -1
        cur_rank = int(state["rank_list"][state["play_team"]])
        self.tracker.sync_from_state(state, cur_rank)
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
) -> list[dict[str, Any]]:
    """Run System-1 games concurrently in-process, batching all Egger decisions onto GPU."""
    cls_cache: dict[str, Any] = {}

    def _build_side(cfg: dict[str, Any], seats: tuple[int, int], seed: int) -> dict[int, Any]:
        out: dict[int, Any] = {}
        for seat in seats:
            s = seed + seat * 101
            if cfg["is_egger"]:
                mid = cfg["model_id"]
                out[seat] = _RingEggerPlayer(
                    player_id=seat,
                    np_random=np.random.RandomState(s),
                    model=models[mid],
                    model_id=mid,
                    device=device,
                    q_blend=cfg["q_blend"],
                    use_q_only=cfg["use_q_only"],
                    use_bf16=use_bf16,
                )
            else:
                spec = cfg["spec"]
                if spec not in cls_cache:
                    cls_cache[spec] = get_agent_class(spec)
                out[seat] = cls_cache[spec](seat, np.random.RandomState(s))
        return out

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
            side_a = _build_side(side_a_cfg, seats_a, seed)
            side_b = _build_side(side_b_cfg, seats_b, seed + 5000)
            players = [side_a[i] if i in side_a else side_b[i] for i in range(4)]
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
        pending_by_key: dict[tuple[int, float, bool], list[tuple[dict[str, Any], dict[str, Any], float]]] = {}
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
                    key = (p.model_id, p.q_blend, p.use_q_only)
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

        for (model_id, q_blend, use_q_only), group in pending_by_key.items():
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
) -> list[dict[str, Any]]:
    cls_cache: dict[str, Any] = {}
    results: list[dict[str, Any]] = []

    def _build(cfg: dict[str, Any], seats: tuple[int, int], seed: int) -> dict[int, Any]:
        out: dict[int, Any] = {}
        for seat in seats:
            s = seed + seat * 101
            if cfg["is_egger"]:
                out[seat] = EggerZeroAgent(
                    player_id=seat,
                    np_random=np.random.RandomState(s),
                    model=models[cfg["model_id"]],
                    device=str(dev),
                    use_search=cfg["use_search"],
                    search_cfg=search_cfg,
                    greedy=True,
                    q_blend=cfg["q_blend"],
                    use_q_only=cfg["use_q_only"],
                )
            else:
                spec = cfg["spec"]
                if spec not in cls_cache:
                    cls_cache[spec] = get_agent_class(spec)
                out[seat] = cls_cache[spec](seat, np.random.RandomState(s))
        return out

    for game_idx, seed, swap in jobs:
        seats_a = (1, 3) if swap else (0, 2)
        seats_b = (0, 2) if swap else (1, 3)
        team_a = 1 if swap else 0
        team_b = 0 if swap else 1
        side_a = _build(side_a_cfg, seats_a, seed)
        side_b = _build(side_b_cfg, seats_b, seed + 5000)
        players = [side_a[i] if i in side_a else side_b[i] for i in range(4)]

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
) -> dict[str, Any]:
    """Run duplicate-seed seat-swapped evaluation with optimal CPU+GPU parallelism."""
    jobs: list[tuple[int, int, bool]] = []
    idx = 0
    for k in range(num_seeds):
        seed = base_seed + k * 37
        for swap in (False, True):
            jobs.append((idx, seed, swap))
            idx += 1
    total_games = len(jobs)

    model_registry: dict[tuple[str, bool], int] = {}
    side_a_cfg = parse_agent_spec(spec_a, model_registry, q_blend=q_blend, use_q_only=use_q_only)
    side_b_cfg = parse_agent_spec(spec_b, model_registry, q_blend=q_blend, use_q_only=use_q_only)
    uses_search = side_a_cfg["use_search"] or side_b_cfg["use_search"]

    dev = torch.device(device if (device != "cuda" or torch.cuda.is_available()) else "cpu")
    if dev.type == "cuda":
        torch.set_float32_matmul_precision("high")

    # Load each unique checkpoint ONCE on GPU in pre-cast BF16
    models: list[EggerZeroNet] = [None] * len(model_registry)  # type: ignore[list-item]
    for (ckpt_path, use_ema), mid in model_registry.items():
        m, dev = load_egger_model(ckpt_path, device=device, use_ema=use_ema, bf16_weights=True)
        models[mid] = m

    # Auto-select worker count
    cpu_cnt = os.cpu_count() or 1
    if workers <= 0:
        default_w = max(1, cpu_cnt - 1)
        if uses_search:
            n_workers = min(total_games, default_w)
        else:
            # For small System-1 batches (<= 4 games), in-process ring avoids Windows spawn overhead
            n_workers = 1 if total_games <= 4 else min(total_games, default_w)
    else:
        n_workers = min(total_games, max(1, workers))

    t0 = time.perf_counter()

    # Single-process paths
    if n_workers <= 1:
        if uses_search:
            game_results = _run_single_proc_search(
                models, dev, side_a_cfg, side_b_cfg, jobs, search_cfg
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
            )
        wall = time.perf_counter() - t0
        return _aggregate_and_print(spec_a, spec_b, game_results, wall, workers_used=1, verbose=verbose)

    # Multi-worker pure-CPU processes + centralized GPU Mega-Batch Server
    mode = "search" if uses_search else "sys1_ring"
    worker_job_lists: list[list[tuple[int, int, bool]]] = [[] for _ in range(n_workers)]
    if mode == "sys1_ring":
        for i, job in enumerate(jobs):
            worker_job_lists[i % n_workers].append(job)

    ctx = mp.get_context("spawn")
    parent_conns: list[Connection] = []
    procs: list[mp.Process] = []

    # Hide CUDA devices from spawned CPU workers so even baseline agents (e.g. danzero) never init CUDA
    prev_cuda_vis = os.environ.get("CUDA_VISIBLE_DEVICES")
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    try:
        for wid in range(n_workers):
            p_conn, c_conn = ctx.Pipe()
            proc = ctx.Process(
                target=eval_worker_main,
                args=(
                    c_conn,
                    side_a_cfg,
                    side_b_cfg,
                    search_cfg,
                    mode,
                    worker_job_lists[wid],
                    16,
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

    gpu_server = _GpuMegaBatchServer(models=models, device=dev, use_bf16=True)
    pending_jobs = list(jobs)
    active_conns = list(parent_conns)
    game_results: list[dict[str, Any]] = []

    try:
        while len(game_results) < total_games and active_conns:
            ready = wait(active_conns, timeout=0.02)
            if not ready:
                # Check if any worker died unexpectedly
                if all(not p.is_alive() for p in procs) and len(game_results) < total_games:
                    raise RuntimeError(
                        f"All evaluation workers exited early ({len(game_results)}/{total_games} games done)."
                    )
                continue

            policy_groups: dict[int, list[tuple[Connection, tuple[Any, ...]]]] = {}
            leaves_groups: dict[int, list[tuple[Connection, tuple[Any, ...]]]] = {}
            root_groups: dict[int, list[tuple[Connection, tuple[Any, ...]]]] = {}
            back_groups: dict[int, list[tuple[Connection, tuple[Any, ...]]]] = {}

            # Drain all currently ready messages across all worker pipes to maximize GPU mega-batch size
            for conn in list(ready):
                while True:
                    try:
                        msg = conn.recv()
                    except (EOFError, OSError):
                        if conn in active_conns:
                            active_conns.remove(conn)
                        break

                    kind = msg[0]
                    if kind == "READY":
                        if pending_jobs:
                            conn.send(("JOB", pending_jobs.pop(0)))
                        else:
                            conn.send(("STOP",))
                            active_conns.remove(conn)
                        break
                    elif kind == "GAME_DONE":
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
                        if mode == "search":
                            if pending_jobs:
                                conn.send(("JOB", pending_jobs.pop(0)))
                            else:
                                conn.send(("STOP",))
                                active_conns.remove(conn)
                            break
                        # In sys1_ring mode, GAME_DONE may be immediately followed by SYS1_BATCH or WORKER_EXIT
                        if not conn.poll():
                            break
                    elif kind == "WORKER_EXIT":
                        if conn in active_conns:
                            active_conns.remove(conn)
                        break
                    elif kind in ("SEARCH_POLICY", "SYS1_BATCH"):
                        policy_groups.setdefault(int(msg[1]), []).append((conn, msg))
                        break
                    elif kind == "SEARCH_LEAVES":
                        leaves_groups.setdefault(int(msg[1]), []).append((conn, msg))
                        break
                    elif kind == "SEARCH_ROOT":
                        root_groups.setdefault(int(msg[1]), []).append((conn, msg))
                        break
                    elif kind == "BACK_VAL":
                        back_groups.setdefault(int(msg[1]), []).append((conn, msg))
                        break
                    else:
                        break

            # Execute merged GPU mega-batches
            for mid, reqs in policy_groups.items():
                gpu_server.run_policy_mega_batch(mid, reqs)
            for mid, reqs in leaves_groups.items():
                gpu_server.run_leaves_mega_batch(mid, reqs)
            for mid, reqs in root_groups.items():
                gpu_server.run_root_mega_batch(mid, reqs)
            for mid, reqs in back_groups.items():
                gpu_server.run_back_mega_batch(mid, reqs)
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
            if proc.is_alive():
                proc.terminate()

    wall = time.perf_counter() - t0
    return _aggregate_and_print(spec_a, spec_b, game_results, wall, workers_used=n_workers, verbose=verbose)

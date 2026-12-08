"""Pure-CPU evaluation worker process for parallel batched EggerZero tournaments.

CRITICAL: This module MUST NEVER import torch at top level. Each spawned Windows
worker runs with single-threaded BLAS, interleaves multiple concurrent games
(both System-1 and generator-stepped System-2 IS-Search), and sends packed
float16/int16 MULTI_REQ batches to the main process's unified GPU server.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import time
from multiprocessing.connection import Connection
from typing import Any

import numpy as np

from guandan_rlcard.constants import CARD_RANK_INDEX
from guandan_rlcard.game.game import GuandanGame
from guandan_rlcard.game.player import GuandanPlayer

from egger.encoding import (
    CARD_STR_TO_IDX,
    GLOBAL_DIM,
    HIST_CONT_DIM,
    HIST_DISC_DIM,
    NUM_CARD_PLANES,
    NUM_CARDS_KIND,
    HistoryTracker,
    analyze_hand_structure,
    card_objs_to_counts,
    cards_strs_to_counts,
    choose_best_tribute_action,
    encode_observation,
)
from egger.opponents import make_external_agent
from egger.search_core import (
    SearchConfig,
    belief_is_search_gen,
)


def _f32_to_bf16_i16(arr: np.ndarray) -> np.ndarray:
    """Bit-exact IEEE round-to-nearest-even float32 -> bfloat16 stored as int16 (zero torch import)."""
    u32 = np.ascontiguousarray(arr, dtype=np.float32).view(np.uint32)
    u32_r = u32 + (np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1)))
    return (u32_r >> np.uint32(16)).astype(np.uint16).view(np.int16)


def _pack_unique_hists_np(
    unique_hists: list[tuple[np.ndarray, np.ndarray]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    u_cnt = len(unique_hists)
    lens = np.array([int(h[0].shape[0]) for h in unique_hists], dtype=np.int32)
    max_l = int(lens.max()) if u_cnt > 0 else 0
    hd = np.zeros((u_cnt, max_l, HIST_DISC_DIM), dtype=np.int16)
    hc_f32 = np.zeros((u_cnt, max_l, HIST_CONT_DIM), dtype=np.float32)
    for i, (d_arr, c_arr) in enumerate(unique_hists):
        li = int(lens[i])
        if li > 0:
            hd[i, :li] = d_arr
            hc_f32[i, :li] = c_arr
    return hd, _f32_to_bf16_i16(hc_f32), lens


def _build_back_act_features(
    player_id: int,
    current_hand_str: list[str],
    action_lists: list[list[Any]],
    cur_rank: int,
    game_ref: Any,
    tracker: HistoryTracker | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    base_hand = cards_strs_to_counts(current_hand_str)
    K = len(action_lists)
    planes = np.zeros((K, NUM_CARD_PLANES, NUM_CARDS_KIND), dtype=np.float32)
    gf = np.zeros((K, GLOBAL_DIM), dtype=np.float32)
    wc_idx = 13 + cur_rank

    my_team = player_id & 1
    if game_ref is not None:
        r0 = min(int(game_ref.team0_rank), 12)
        r1 = min(int(game_ref.team1_rank), 12)
        my_r = r0 if my_team == 0 else r1
        opp_r = r1 if my_team == 0 else r0
        play_team = int(game_ref.round.play_team)
    else:
        my_r = cur_rank
        opp_r = cur_rank
        play_team = my_team

    gf[:, cur_rank] = 1.0
    gf[:, 13 + my_r] = 1.0
    gf[:, 26 + opp_r] = 1.0
    gf[:, 39] = 1.0 if play_team == my_team else 0.0
    gf[:, 40] = 1.0 if my_r >= 12 else 0.0
    gf[:, 41] = 1.0 if opp_r >= 12 else 0.0
    gf[:, 42:46] = 1.0
    gf[:, 63] = 0.0
    gf[:, 68] = 1.0

    for i, a in enumerate(action_lists):
        c_idx = CARD_STR_TO_IDX[a[2][0]]
        h = base_hand.copy()
        h[c_idx] = max(0.0, h[c_idx] - 1.0)
        unseen = np.maximum(0.0, 2.0 - h)
        planes[i, 0] = h * 0.5
        planes[i, 1] = h >= 2.0
        planes[i, 2] = unseen * 0.5
        planes[i, 3] = unseen >= 2.0
        planes[i, 9, cur_rank] = 1.0
        planes[i, 9, 13 + cur_rank] = 1.0
        planes[i, 9, 26 + cur_rank] = 1.0
        planes[i, 9, 39 + cur_rank] = 1.0
        planes[i, 10, wc_idx] = 1.0
        if tracker is not None:
            known_o = tracker.known_cards_for(player_id, unseen_other=unseen)
            planes[i, 11:14] = known_o.astype(np.float32) * 0.5
            gf[i, 93] = float(known_o[0].sum()) * 0.5
            gf[i, 94] = float(known_o[1].sum()) * 0.5
            gf[i, 95] = float(known_o[2].sum()) * 0.5
        st = analyze_hand_structure(h, cur_rank)
        gf[i, 81] = h[wc_idx] * 0.5
        gf[i, 82] = unseen[wc_idx] * 0.5
        gf[i, 87] = 1.0
        gf[i, 88] = float(st[0]) / 12.0
        gf[i, 89] = float(st[1])
        gf[i, 90] = float(st[6]) / 6.0
    return planes, gf


def _pack_search_yield_to_subreq(
    model_id: int, yielded: tuple[Any, ...]
) -> tuple[tuple[Any, ...], Any]:
    """Convert a belief_is_search_gen yield into a compact Pipe sub-request + local metadata."""
    op = yielded[0]
    if op == "ROOT":
        _, enc_root, q_blend = yielded
        af = _f32_to_bf16_i16(enc_root["action_feats"])
        hd = enc_root["hist_disc"]
        hc = _f32_to_bf16_i16(enc_root["hist_cont"])
        sub = (
            "ROOT",
            model_id,
            _f32_to_bf16_i16(enc_root["card_planes"][None, ...]),
            enc_root["global_feat"][None, ...],
            hd[None, ...],
            hc[None, ...],
            np.array([hd.shape[0]], dtype=np.int32),
            af,
            np.array([af.shape[0]], dtype=np.int32),
            float(q_blend),
        )
        return sub, None
    elif op == "POLICY":
        _, items, unique_hists, hist_group_idx, q_blend = yielded
        cp = _f32_to_bf16_i16(np.stack([x["card_planes"] for x in items]))
        gf = np.stack([x["global_feat"] for x in items])
        uhd, uhc, uhl = _pack_unique_hists_np(unique_hists)
        hg = np.asarray(hist_group_idx, dtype=np.int32)
        act_list = [x["action_feats"] for x in items]
        act_lens = [int(a.shape[0]) for a in act_list]
        af = _f32_to_bf16_i16(np.concatenate(act_list, axis=0))
        al_arr = np.asarray(act_lens, dtype=np.int32)
        sub = (
            "POLICY",
            model_id,
            cp,
            gf,
            uhd,
            uhc,
            uhl,
            hg,
            af,
            al_arr,
            float(q_blend),
        )
        return sub, act_lens
    elif op == "LEAVES":
        _, items, unique_hists, hist_group_idx = yielded
        cp = _f32_to_bf16_i16(np.stack([x["card_planes"] for x in items]))
        gf = np.stack([x["global_feat"] for x in items])
        oc = _f32_to_bf16_i16(np.stack([x["oracle_cards"] for x in items]))
        uhd, uhc, uhl = _pack_unique_hists_np(unique_hists)
        hg = np.asarray(hist_group_idx, dtype=np.int32)
        sub = (
            "LEAVES",
            model_id,
            cp,
            gf,
            oc,
            uhd,
            uhc,
            uhl,
            hg,
        )
        return sub, None
    else:
        raise ValueError(f"Unexpected search yield op: {op}")


class _RemoteEggerPlayer(GuandanPlayer):
    """Pure-CPU GuandanPlayer participating in concurrent multi-game batched inference."""

    name = "EggerZero"

    def __init__(
        self,
        player_id: int,
        np_random: np.random.RandomState,
        conn: Connection,
        model_id: int,
        use_search: bool,
        search_cfg: SearchConfig,
        q_blend: float,
        use_q_only: bool,
        temp: float = 0.0,
        pass_bias: float = 0.0,
        bomb_bias: float = 0.0,
    ) -> None:
        super().__init__(player_id, np_random)
        self.use_raw = True
        self.conn = conn
        self.model_id = model_id
        self.use_search = use_search
        self.search_cfg = search_cfg
        self.q_blend = float(q_blend)
        self.use_q_only = bool(use_q_only)
        self.temp = float(temp)
        self.pass_bias = float(pass_bias)
        self.bomb_bias = float(bomb_bias)
        self.tracker = HistoryTracker()
        self.rng = np.random.default_rng(int(np_random.randint(0, 2**31 - 1)))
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
        self.conn.send(("BACK_VAL", self.model_id, _f32_to_bf16_i16(planes), gf))
        msg = self.conn.recv()
        assert msg[0] == "BACK_RES"
        best_idx = int(msg[1])
        act = actionLists[best_idx]
        self.execute_back(act)
        self.tracker.record_tribute(self.player_id, my_payer, act[2][0], cur_rank, is_back=True)
        return act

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


def _build_worker_seat(
    seat_cfg: dict[str, Any],
    seat: int,
    seed: int,
    conn: Connection,
    search_cfg: SearchConfig,
    cls_cache: dict[str, Any],
) -> Any:
    s = seed + seat * 101
    if seat_cfg["is_egger"]:
        return _RemoteEggerPlayer(
            player_id=seat,
            np_random=np.random.RandomState(s),
            conn=conn,
            model_id=seat_cfg["model_id"],
            use_search=seat_cfg["use_search"],
            search_cfg=search_cfg,
            q_blend=seat_cfg["q_blend"],
            use_q_only=seat_cfg["use_q_only"],
            temp=seat_cfg.get("temp", 0.0),
            pass_bias=seat_cfg.get("pass_bias", 0.0),
            bomb_bias=seat_cfg.get("bomb_bias", 0.0),
        )
    return make_external_agent(
        seat_cfg["spec"], seat, np.random.RandomState(s), cls_cache=cls_cache, device="cpu"
    )


def _init_game_instance(
    job: tuple[int, int, bool],
    side_a_cfg: dict[str, Any],
    side_b_cfg: dict[str, Any],
    conn: Connection,
    search_cfg: SearchConfig,
    cls_cache: dict[str, Any],
    side_a2_cfg: dict[str, Any] | None = None,
    side_b2_cfg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    game_idx, seed, swap = job
    seats_a = (1, 3) if swap else (0, 2)
    seats_b = (0, 2) if swap else (1, 3)
    team_a = 1 if swap else 0
    team_b = 0 if swap else 1

    cfg_a2 = side_a2_cfg if side_a2_cfg is not None else side_a_cfg
    cfg_b2 = side_b2_cfg if side_b2_cfg is not None else side_b_cfg

    seat_map = {
        seats_a[0]: _build_worker_seat(side_a_cfg, seats_a[0], seed, conn, search_cfg, cls_cache),
        seats_a[1]: _build_worker_seat(cfg_a2, seats_a[1], seed, conn, search_cfg, cls_cache),
        seats_b[0]: _build_worker_seat(side_b_cfg, seats_b[0], seed + 5000, conn, search_cfg, cls_cache),
        seats_b[1]: _build_worker_seat(cfg_b2, seats_b[1], seed + 5000, conn, search_cfg, cls_cache),
    }
    players = [seat_map[i] for i in range(4)]

    game = GuandanGame()
    game.perfect_info = False
    game.np_random = np.random.RandomState(seed)
    state, pid = game.init_game(players)
    for p in players:
        if isinstance(p, _RemoteEggerPlayer):
            p.attach_game(game)

    return {
        "game_idx": game_idx,
        "seats_a": seats_a,
        "team_a": team_a,
        "team_b": team_b,
        "players": players,
        "game": game,
        "state": state,
        "pid": pid,
        "search_gen": None,
        "search_meta": None,
        "time_a": 0.0,
        "time_b": 0.0,
        "dec_a": 0,
        "dec_b": 0,
    }


def _pack_game_result(inst: dict[str, Any]) -> dict[str, Any]:
    game = inst["game"]
    team_a = inst["team_a"]
    team_b = inst["team_b"]
    return {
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


def _advance_game_to_yield(
    inst: dict[str, Any],
    pending_resp: Any,
) -> tuple[str, Any, Any, float]:
    """Advance one game until it either finishes ('DONE') or yields a GPU sub-request ('REQ').

    Returns (status, sub_req_or_None, local_meta, cpu_dt_for_active_side).
    """
    game = inst["game"]
    players = inst["players"]
    seats_a = inst["seats_a"]

    # First resume an in-flight System-2 search generator if one is active
    if inst["search_gen"] is not None:
        gen = inst["search_gen"]
        pid = inst["pid"]
        p = players[pid]
        t0 = time.perf_counter()
        try:
            yielded = gen.send(pending_resp)
            dt = time.perf_counter() - t0
            if pid in seats_a:
                inst["time_a"] += dt
            else:
                inst["time_b"] += dt
            sub, lmeta = _pack_search_yield_to_subreq(p.model_id, yielded)
            inst["search_meta"] = lmeta
            return "REQ", sub, "SEARCH", dt
        except StopIteration as stop:
            chosen_idx = int(stop.value)
            inst["search_gen"] = None
            inst["search_meta"] = None
            act = p.finish_action(inst["state"], chosen_idx)
            dt = time.perf_counter() - t0
            if pid in seats_a:
                inst["time_a"] += dt
                inst["dec_a"] += 1
            else:
                inst["time_b"] += dt
                inst["dec_b"] += 1
            inst["state"], inst["pid"] = game.step(act)
    elif pending_resp is not None:
        # Finish a pending System-1 decision
        pid = inst["pid"]
        p = players[pid]
        t0 = time.perf_counter()
        act = p.finish_action(inst["state"], int(pending_resp))
        dt = time.perf_counter() - t0
        if pid in seats_a:
            inst["time_a"] += dt
            inst["dec_a"] += 1
        else:
            inst["time_b"] += dt
            inst["dec_b"] += 1
        inst["state"], inst["pid"] = game.step(act)

    # Now advance game steps until game over or next multi-action Egger turn
    while not game.is_over():
        pid = inst["pid"]
        state = inst["state"]
        p = players[pid]
        actions = state.get("actions", [])
        has_act = bool(actions)

        if isinstance(p, _RemoteEggerPlayer):
            if not actions or not p.current_hand:
                inst["state"], inst["pid"] = game.step([])
                continue
            t0 = time.perf_counter()
            cur_rank = int(state["rank_list"][state["play_team"]])
            p.tracker.sync_from_state(state, cur_rank)
            p.tracker.apply_prev_deal_public_info(p._prev_deal_result, state, pid)
            if len(actions) == 1:
                act = p.finish_action(state, 0)
                dt = time.perf_counter() - t0
                if pid in seats_a:
                    inst["time_a"] += dt
                    inst["dec_a"] += 1
                else:
                    inst["time_b"] += dt
                    inst["dec_b"] += 1
                inst["state"], inst["pid"] = game.step(act)
                continue

            if p.use_search and p._game_ref is not None:
                gen = belief_is_search_gen(p._game_ref, state, p.tracker, p.search_cfg, p.rng)
                try:
                    yielded = next(gen)
                    dt = time.perf_counter() - t0
                    if pid in seats_a:
                        inst["time_a"] += dt
                    else:
                        inst["time_b"] += dt
                    inst["search_gen"] = gen
                    sub, lmeta = _pack_search_yield_to_subreq(p.model_id, yielded)
                    inst["search_meta"] = lmeta
                    return "REQ", sub, "SEARCH", dt
                except StopIteration as stop:
                    act = p.finish_action(state, int(stop.value))
                    dt = time.perf_counter() - t0
                    if pid in seats_a:
                        inst["time_a"] += dt
                        inst["dec_a"] += 1
                    else:
                        inst["time_b"] += dt
                        inst["dec_b"] += 1
                    inst["state"], inst["pid"] = game.step(act)
                    continue
            else:
                hand_cnt = card_objs_to_counts(p.current_hand)
                enc = encode_observation(state, p.tracker, my_hand_counts=hand_cnt)
                af = _f32_to_bf16_i16(enc["action_feats"])
                hd = enc["hist_disc"]
                hc = _f32_to_bf16_i16(enc["hist_cont"])
                sub = (
                    "SYS1",
                    p.model_id,
                    _f32_to_bf16_i16(enc["card_planes"][None, ...]),
                    enc["global_feat"][None, ...],
                    hd[None, ...],
                    hc[None, ...],
                    np.array([hd.shape[0]], dtype=np.int32),
                    af,
                    np.array([af.shape[0]], dtype=np.int32),
                    p.q_blend,
                    p.use_q_only,
                    p.temp,
                    p.pass_bias,
                    p.bomb_bias,
                )
                dt = time.perf_counter() - t0
                if pid in seats_a:
                    inst["time_a"] += dt
                else:
                    inst["time_b"] += dt
                return "REQ", sub, "SYS1", dt
        else:
            t0 = time.perf_counter()
            act = p.step(state)
            dt = time.perf_counter() - t0
            if pid in seats_a:
                inst["time_a"] += dt
                if has_act:
                    inst["dec_a"] += 1
            else:
                inst["time_b"] += dt
                if has_act:
                    inst["dec_b"] += 1
            inst["state"], inst["pid"] = game.step(act)

    return "DONE", None, None, 0.0


def eval_worker_main(
    conn: Connection,
    side_a_cfg: dict[str, Any],
    side_b_cfg: dict[str, Any],
    search_cfg: SearchConfig,
    ring_cap: int = 2,
    side_a2_cfg: dict[str, Any] | None = None,
    side_b2_cfg: dict[str, Any] | None = None,
) -> None:
    """Unified multi-game concurrent worker supporting System-1, System-2, and work stealing."""
    cls_cache: dict[str, Any] = {}
    try:
        # Request initial batch of up to `ring_cap` jobs from main process
        conn.send(("NEED_JOBS", int(ring_cap)))
        init_msg = conn.recv()
        if init_msg[0] == "STOP":
            return
        assert init_msg[0] == "JOBS"
        active: list[dict[str, Any]] = [
            _init_game_instance(
                job, side_a_cfg, side_b_cfg, conn, search_cfg, cls_cache, side_a2_cfg, side_b2_cfg
            )
            for job in init_msg[1]
        ]
        pending_resps: list[Any] = [None] * len(active)
        no_more_jobs = len(active) < ring_cap

        while active:
            sub_reqs: list[tuple[Any, ...]] = []
            waiting_insts: list[dict[str, Any]] = []
            waiting_modes: list[str] = []
            waiting_weights: list[int] = []

            idx = 0
            while idx < len(active):
                inst = active[idx]
                resp = pending_resps[idx]
                status, sub, mode_tag, _ = _advance_game_to_yield(inst, resp)
                if status == "DONE":
                    conn.send(("GAME_DONE_REQ", _pack_game_result(inst)))
                    reply = conn.recv()
                    if reply[0] == "JOB":
                        active[idx] = _init_game_instance(
                            reply[1],
                            side_a_cfg,
                            side_b_cfg,
                            conn,
                            search_cfg,
                            cls_cache,
                            side_a2_cfg,
                            side_b2_cfg,
                        )
                        pending_resps[idx] = None
                        continue
                    elif reply[0] == "NO_JOB":
                        no_more_jobs = True
                        active.pop(idx)
                        pending_resps.pop(idx)
                        continue
                    else:
                        return
                else:
                    sub_reqs.append(sub)
                    waiting_insts.append(inst)
                    waiting_modes.append(mode_tag)
                    # Weight GPU latency attribution by batch size B of this sub-request
                    waiting_weights.append(int(sub[2].shape[0]))
                    idx += 1

            if not sub_reqs:
                break

            t_gpu = time.perf_counter()
            conn.send(("MULTI_REQ", sub_reqs))
            msg = conn.recv()
            dt_gpu = time.perf_counter() - t_gpu
            if msg[0] == "STOP":
                break
            assert msg[0] == "MULTI_RES"
            res_list = msg[1]

            tot_w = max(1, sum(waiting_weights))
            next_resps: list[Any] = []
            for inst, mode_tag, w, raw_res in zip(
                waiting_insts, waiting_modes, waiting_weights, res_list
            ):
                share = dt_gpu * (w / tot_w)
                if inst["pid"] in inst["seats_a"]:
                    inst["time_a"] += share
                else:
                    inst["time_b"] += share
                if mode_tag == "SEARCH":
                    r_kind = raw_res[0]
                    if r_kind == "ROOT_RES":
                        if len(raw_res) >= 5:
                            next_resps.append((raw_res[1], raw_res[2], raw_res[3], raw_res[4]))
                        else:
                            next_resps.append((raw_res[1], raw_res[2], raw_res[3]))
                    elif r_kind == "POLICY_RES":
                        next_resps.append((raw_res[1], inst["search_meta"]))
                    elif r_kind == "LEAVES_RES":
                        next_resps.append(raw_res[1])
                    else:
                        raise ValueError(f"Unknown search res kind: {r_kind}")
                else:
                    # SYS1_RES
                    next_resps.append(raw_res[1])

            active = waiting_insts
            pending_resps = next_resps

            # If a worker slot freed earlier and jobs remain? Already refilled on GAME_DONE_REQ!
            _ = no_more_jobs

        conn.send(("WORKER_EXIT",))
    except (EOFError, BrokenPipeError, OSError):
        pass
    finally:
        try:
            conn.close()
        except OSError:
            pass

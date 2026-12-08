"""Pure-CPU evaluation worker process for parallel batched EggerZero tournaments.

CRITICAL: This module MUST NEVER import torch at top level. Each spawned Windows
worker runs with single-threaded BLAS and sends compact float16/int16 neural-net
requests over a Pipe to the main process's centralized GPU mega-batch server.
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

from guandan_rlcard.baselines import get_agent_class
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
    card_objs_to_counts,
    cards_strs_to_counts,
    encode_observation,
)
from egger.search_core import (
    SearchConfig,
    belief_is_search_with_backend,
)


def _pack_unique_hists_np(
    unique_hists: list[tuple[np.ndarray, np.ndarray]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    u_cnt = len(unique_hists)
    lens = np.array([int(h[0].shape[0]) for h in unique_hists], dtype=np.int32)
    max_l = int(lens.max()) if u_cnt > 0 else 0
    hd = np.zeros((u_cnt, max_l, HIST_DISC_DIM), dtype=np.int16)
    hc = np.zeros((u_cnt, max_l, HIST_CONT_DIM), dtype=np.float16)
    for i, (d_arr, c_arr) in enumerate(unique_hists):
        li = int(lens[i])
        if li > 0:
            hd[i, :li] = d_arr
            hc[i, :li] = c_arr
    return hd, hc, lens


def _build_back_act_features(
    player_id: int,
    current_hand_str: list[str],
    action_lists: list[list[Any]],
    cur_rank: int,
    game_ref: Any,
) -> tuple[np.ndarray, np.ndarray]:
    base_hand = cards_strs_to_counts(current_hand_str)
    K = len(action_lists)
    planes = np.zeros((K, NUM_CARD_PLANES, NUM_CARDS_KIND), dtype=np.float16)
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
    gf[:, 63] = 1.0
    gf[:, 68] = 1.0

    for i, a in enumerate(action_lists):
        c_idx = CARD_STR_TO_IDX[a[2][0]]
        h = base_hand.copy()
        h[c_idx] = max(0.0, h[c_idx] - 1.0)
        unseen = np.maximum(0.0, 2.0 - h)
        planes[i, 0] = (h * 0.5).astype(np.float16)
        planes[i, 1] = (h >= 2.0).astype(np.float16)
        planes[i, 2] = (unseen * 0.5).astype(np.float16)
        planes[i, 3] = (unseen >= 2.0).astype(np.float16)
        planes[i, 9, cur_rank] = 1.0
        planes[i, 9, 13 + cur_rank] = 1.0
        planes[i, 9, 26 + cur_rank] = 1.0
        planes[i, 9, 39 + cur_rank] = 1.0
        planes[i, 10, wc_idx] = 1.0
        gf[i, 81] = h[wc_idx] * 0.5
        gf[i, 82] = unseen[wc_idx] * 0.5
        gf[i, 87] = 1.0
    return planes, gf


class PipeSearchBackend:
    """SearchInferenceBackend forwarding batched tensor requests over Pipe to GPU server."""

    def __init__(self, conn: Connection, model_id: int) -> None:
        self.conn = conn
        self.model_id = model_id

    def root_policy_and_belief(
        self,
        enc_root: dict[str, Any],
        q_blend: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        self.conn.send(
            (
                "SEARCH_ROOT",
                self.model_id,
                enc_root["card_planes"].astype(np.float16),
                enc_root["global_feat"],
                enc_root["hist_disc"],
                enc_root["hist_cont"].astype(np.float16),
                enc_root["action_feats"].astype(np.float16),
                float(q_blend),
            )
        )
        msg = self.conn.recv()
        assert msg[0] == "ROOT_RES"
        return msg[1], msg[2], msg[3]

    def rollout_policy_scores(
        self,
        items: list[dict[str, Any]],
        unique_hists: list[tuple[np.ndarray, np.ndarray]],
        hist_group_idx: list[int],
        q_blend: float,
    ) -> tuple[np.ndarray, list[int]]:
        cp = np.stack([x["card_planes"] for x in items]).astype(np.float16)
        gf = np.stack([x["global_feat"] for x in items])
        uhd, uhc, uhl = _pack_unique_hists_np(unique_hists)
        hg = np.asarray(hist_group_idx, dtype=np.int32)
        act_list = [x["action_feats"] for x in items]
        act_lens = [int(a.shape[0]) for a in act_list]
        af = np.concatenate(act_list, axis=0).astype(np.float16)
        al_arr = np.asarray(act_lens, dtype=np.int32)
        self.conn.send(
            (
                "SEARCH_POLICY",
                self.model_id,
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
        )
        msg = self.conn.recv()
        assert msg[0] == "POLICY_RES"
        return msg[1], act_lens

    def eval_oracle_leaves(
        self,
        items: list[dict[str, Any]],
        unique_hists: list[tuple[np.ndarray, np.ndarray]],
        hist_group_idx: list[int],
    ) -> np.ndarray:
        cp = np.stack([x["card_planes"] for x in items]).astype(np.float16)
        gf = np.stack([x["global_feat"] for x in items])
        oc = np.stack([x["oracle_cards"] for x in items]).astype(np.float16)
        uhd, uhc, uhl = _pack_unique_hists_np(unique_hists)
        hg = np.asarray(hist_group_idx, dtype=np.int32)
        self.conn.send(
            (
                "SEARCH_LEAVES",
                self.model_id,
                cp,
                gf,
                oc,
                uhd,
                uhc,
                uhl,
                hg,
            )
        )
        msg = self.conn.recv()
        assert msg[0] == "LEAVES_RES"
        return msg[1]


class _RemoteEggerPlayer(GuandanPlayer):
    """Pure-CPU GuandanPlayer delegating neural inference to the main GPU server."""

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
    ) -> None:
        super().__init__(player_id, np_random)
        self.use_raw = True
        self.conn = conn
        self.model_id = model_id
        self.use_search = use_search
        self.search_cfg = search_cfg
        self.q_blend = float(q_blend)
        self.use_q_only = bool(use_q_only)
        self.tracker = HistoryTracker()
        self.rng = np.random.default_rng(int(np_random.randint(0, 2**31 - 1)))
        self._game_ref: Any = None
        self._backend = PipeSearchBackend(conn, model_id) if use_search else None

    def attach_game(self, game: Any) -> None:
        self._game_ref = game

    def on_episode_end(self, deal_summary, winner_team) -> None:
        self.tracker.reset()

    def tribute_act(self, actionLists, rank):
        if len(actionLists) == 1:
            act = actionLists[0]
        else:
            act = sorted(actionLists, key=lambda a: a[2][0])[0]
        self.execute_tribute(act)
        cur_rank = CARD_RANK_INDEX[rank]
        self.tracker.record_tribute(self.player_id, -1, act[2][0], cur_rank, is_back=False)
        return act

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
        self.conn.send(("BACK_VAL", self.model_id, planes, gf))
        msg = self.conn.recv()
        assert msg[0] == "BACK_RES"
        best_idx = int(msg[1])
        act = actionLists[best_idx]
        self.execute_back(act)
        for payer, receiver, _ in tribute_result:
            if receiver == self.player_id:
                self.tracker.received_tribute[receiver] = 1.0
                self.tracker.record_tribute(self.player_id, payer, act[2][0], cur_rank, is_back=True)
                break
        return act

    def prepare_sys1_request(self, state: dict[str, Any]) -> tuple[dict[str, Any] | None, int]:
        """Prepare observation for System-1 batched inference; returns (enc_or_None, forced_idx)."""
        actions = state.get("actions", [])
        if not actions or not self.current_hand:
            return None, -1
        cur_rank = int(state["rank_list"][state["play_team"]])
        self.tracker.sync_from_state(state, cur_rank)
        if len(actions) == 1:
            return None, 0
        hand_cnt = card_objs_to_counts(self.current_hand)
        enc = encode_observation(state, self.tracker, my_hand_counts=hand_cnt)
        return enc, -2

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

    def step(self, state: dict[str, Any]) -> list[Any]:
        actions = state.get("actions", [])
        if not actions or not self.current_hand:
            return []
        cur_rank = int(state["rank_list"][state["play_team"]])
        self.tracker.sync_from_state(state, cur_rank)

        if len(actions) == 1:
            chosen_idx = 0
        elif self.use_search and self._game_ref is not None and self._backend is not None:
            chosen_idx = belief_is_search_with_backend(
                backend=self._backend,
                game=self._game_ref,
                state=state,
                tracker=self.tracker,
                cfg=self.search_cfg,
                rng=self.rng,
            )
        else:
            hand_cnt = card_objs_to_counts(self.current_hand)
            enc = encode_observation(state, self.tracker, my_hand_counts=hand_cnt)
            self.conn.send(
                (
                    "SYS1_BATCH",
                    self.model_id,
                    enc["card_planes"][None, ...].astype(np.float16),
                    enc["global_feat"][None, ...],
                    enc["hist_disc"][None, ...],
                    enc["hist_cont"][None, ...].astype(np.float16),
                    np.array([enc["hist_disc"].shape[0]], dtype=np.int32),
                    enc["action_feats"].astype(np.float16),
                    np.array([len(actions)], dtype=np.int32),
                    self.q_blend,
                    self.use_q_only,
                )
            )
            msg = self.conn.recv()
            assert msg[0] == "SYS1_RES"
            chosen_idx = int(msg[1][0])

        return self.finish_action(state, chosen_idx)


def _build_worker_side(
    side_cfg: dict[str, Any],
    seats: tuple[int, int],
    seed: int,
    conn: Connection,
    search_cfg: SearchConfig,
    cls_cache: dict[str, Any],
) -> dict[int, Any]:
    out: dict[int, Any] = {}
    is_egger = side_cfg["is_egger"]
    for seat in seats:
        s = seed + seat * 101
        if is_egger:
            out[seat] = _RemoteEggerPlayer(
                player_id=seat,
                np_random=np.random.RandomState(s),
                conn=conn,
                model_id=side_cfg["model_id"],
                use_search=side_cfg["use_search"],
                search_cfg=search_cfg,
                q_blend=side_cfg["q_blend"],
                use_q_only=side_cfg["use_q_only"],
            )
        else:
            spec = side_cfg["spec"]
            if spec not in cls_cache:
                cls_cache[spec] = get_agent_class(spec)
            out[seat] = cls_cache[spec](seat, np.random.RandomState(s))
    return out


def _init_game_instance(
    job: tuple[int, int, bool],
    side_a_cfg: dict[str, Any],
    side_b_cfg: dict[str, Any],
    conn: Connection,
    search_cfg: SearchConfig,
    cls_cache: dict[str, Any],
) -> dict[str, Any]:
    game_idx, seed, swap = job
    seats_a = (1, 3) if swap else (0, 2)
    seats_b = (0, 2) if swap else (1, 3)
    team_a = 1 if swap else 0
    team_b = 0 if swap else 1

    side_a = _build_worker_side(side_a_cfg, seats_a, seed, conn, search_cfg, cls_cache)
    side_b = _build_worker_side(side_b_cfg, seats_b, seed + 5000, conn, search_cfg, cls_cache)
    players = [side_a[i] if i in side_a else side_b[i] for i in range(4)]

    game = GuandanGame()
    game.perfect_info = False
    game.np_random = np.random.RandomState(seed)
    state, pid = game.init_game(players)
    for p in players:
        if isinstance(p, _RemoteEggerPlayer):
            p.attach_game(game)

    return {
        "game_idx": game_idx,
        "seed": seed,
        "swap": swap,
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


def _run_search_worker_loop(
    conn: Connection,
    side_a_cfg: dict[str, Any],
    side_b_cfg: dict[str, Any],
    search_cfg: SearchConfig,
    cls_cache: dict[str, Any],
) -> None:
    """Dynamic work-stealing loop for matchups containing System-2 search."""
    conn.send(("READY",))
    while True:
        msg = conn.recv()
        if msg[0] == "STOP":
            break
        assert msg[0] == "JOB"
        inst = _init_game_instance(msg[1], side_a_cfg, side_b_cfg, conn, search_cfg, cls_cache)
        game = inst["game"]
        players = inst["players"]
        seats_a = inst["seats_a"]
        state = inst["state"]
        pid = inst["pid"]

        while not game.is_over():
            has_act = bool(state.get("actions"))
            ts = time.perf_counter()
            act = players[pid].step(state)
            dt = time.perf_counter() - ts
            if pid in seats_a:
                inst["time_a"] += dt
                if has_act:
                    inst["dec_a"] += 1
            else:
                inst["time_b"] += dt
                if has_act:
                    inst["dec_b"] += 1
            state, pid = game.step(act)

        conn.send(("GAME_DONE", _pack_game_result(inst)))


def _run_sys1_ring_worker_loop(
    conn: Connection,
    side_a_cfg: dict[str, Any],
    side_b_cfg: dict[str, Any],
    search_cfg: SearchConfig,
    jobs: list[tuple[int, int, bool]],
    ring_cap: int,
    cls_cache: dict[str, Any],
) -> None:
    """Concurrent multi-game ring loop for System-1 matchups (batches all ready games on GPU)."""
    job_iter = iter(jobs)
    active: list[dict[str, Any]] = []

    def _refill() -> None:
        while len(active) < ring_cap:
            try:
                job = next(job_iter)
            except StopIteration:
                break
            active.append(
                _init_game_instance(job, side_a_cfg, side_b_cfg, conn, search_cfg, cls_cache)
            )

    _refill()

    while active:
        # Advance every active game until it either finishes or waits on a multi-action Egger step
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

                if isinstance(p, _RemoteEggerPlayer):
                    t_enc = time.perf_counter()
                    enc, forced_idx = p.prepare_sys1_request(state)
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
                    # Needs batched GPU inference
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
                conn.send(("GAME_DONE", _pack_game_result(inst)))
            else:
                still_active.append(inst)

        active = still_active
        _refill()

        # Dispatch one batched GPU request per (model_id, q_blend, use_q_only)
        for (model_id, q_blend, use_q_only), group in pending_by_key.items():
            B = len(group)
            cp = np.stack([g[1]["card_planes"] for g in group]).astype(np.float16)
            gf = np.stack([g[1]["global_feat"] for g in group])
            lens = np.array([int(g[1]["hist_disc"].shape[0]) for g in group], dtype=np.int32)
            max_l = int(lens.max()) if B > 0 else 0
            hd = np.zeros((B, max_l, HIST_DISC_DIM), dtype=np.int16)
            hc = np.zeros((B, max_l, HIST_CONT_DIM), dtype=np.float16)
            for i, (_, enc, _) in enumerate(group):
                li = int(lens[i])
                if li > 0:
                    hd[i, :li] = enc["hist_disc"]
                    hc[i, :li] = enc["hist_cont"]
            act_list = [g[1]["action_feats"] for g in group]
            act_lens = np.array([int(a.shape[0]) for a in act_list], dtype=np.int32)
            af = np.concatenate(act_list, axis=0).astype(np.float16)

            t_gpu = time.perf_counter()
            conn.send(
                (
                    "SYS1_BATCH",
                    model_id,
                    cp,
                    gf,
                    hd,
                    hc,
                    lens,
                    af,
                    act_lens,
                    q_blend,
                    use_q_only,
                )
            )
            msg = conn.recv()
            dt_gpu_each = (time.perf_counter() - t_gpu) / max(1, B)
            assert msg[0] == "SYS1_RES"
            chosen_arr = msg[1]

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

    conn.send(("WORKER_EXIT",))


def eval_worker_main(
    conn: Connection,
    side_a_cfg: dict[str, Any],
    side_b_cfg: dict[str, Any],
    search_cfg: SearchConfig,
    mode: str,
    assigned_jobs: list[tuple[int, int, bool]],
    ring_cap: int = 16,
) -> None:
    """Entry point executed inside a spawned CPU evaluation worker process."""
    cls_cache: dict[str, Any] = {}
    try:
        if mode == "search":
            _run_search_worker_loop(conn, side_a_cfg, side_b_cfg, search_cfg, cls_cache)
        else:
            _run_sys1_ring_worker_loop(
                conn, side_a_cfg, side_b_cfg, search_cfg, assigned_jobs, ring_cap, cls_cache
            )
    except (EOFError, BrokenPipeError, OSError):
        pass
    finally:
        try:
            conn.close()
        except OSError:
            pass

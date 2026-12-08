"""Pure-Python/NumPy multi-game actor worker for EggerZero.

CRITICAL: This module MUST NEVER import torch. Each spawned Windows worker
runs with single-threaded BLAS to avoid virtual memory commit exhaustion.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

from collections import Counter
from multiprocessing.connection import Connection
from typing import Any

import numpy as np

from guandan_rlcard.constants import CARD_RANK, CARD_RANK_INDEX
from guandan_rlcard.game.game import GuandanGame
from guandan_rlcard.game.player import GuandanPlayer

from egger.encoding import (
    HistoryTracker,
    card_objs_to_counts,
    encode_observation,
    encode_oracle_hands,
)


def _choose_tribute_action(action_lists: list[list[Any]]) -> list[Any]:
    if len(action_lists) == 1:
        return action_lists[0]
    # Break ties deterministically by suit order S/C/D/H
    return sorted(action_lists, key=lambda a: a[2][0])[0]


def _choose_back_action(
    action_lists: list[list[Any]],
    hand_strs: list[str],
    level_rank: str,
    rng: np.random.Generator,
) -> list[Any]:
    if len(action_lists) == 1:
        return action_lists[0]
    if rng.random() < 0.10:
        return action_lists[int(rng.integers(0, len(action_lists)))]

    rank_counts = Counter(c[-1] for c in hand_strs)
    straight_ranks = ("A", "2", "3", "4", "5", "6", "7", "8", "9", "T", "J", "Q", "K")
    rank_pos = {r: i for i, r in enumerate(straight_ranks)}
    non_lvl_present = {r for r, cnt in rank_counts.items() if cnt > 0 and r != level_rank and r not in ("B", "R")}

    def _in_straight_window(r: str) -> bool:
        if r == level_rank or r not in rank_pos:
            return False
        # Check if rank participates in a 4- or 5-card non-level straight window
        p = rank_pos[r]
        for start in range(max(0, p - 4), min(8, p) + 1):
            win = [straight_ranks[i] for i in range(start, start + 5)]
            if r in win and sum(1 for wr in win if wr in non_lvl_present) >= 4:
                return True
        if r in ("T", "J", "Q", "K", "A"):
            win_hi = ("T", "J", "Q", "K", "A")
            if sum(1 for wr in win_hi if wr in non_lvl_present) >= 4:
                return True
        return False

    # Prefer mid-low lone singletons (5..T) not in a straight window; rank 2 is stronger than 3..9 in Guandan
    mid_low_bonus = {"5": -3.0, "6": -3.0, "7": -2.5, "8": -2.0, "9": -1.5, "T": -1.0}
    best_act = action_lists[0]
    best_score = 1e9
    for act in action_lists:
        c = act[2][0]
        r = c[-1]
        cnt = rank_counts[r]
        in_str = 1 if _in_straight_window(r) else 0
        is_lvl = 1 if r == level_rank else 0
        # Penalize breaking pairs/trips/bombs strongly, straights moderately, hearts & level cards slightly
        score = (
            (cnt - 1) * 30.0
            + is_lvl * 25.0
            + in_str * 8.0
            + mid_low_bonus.get(r, 0.0)
            + CARD_RANK_INDEX[r] * 0.6
            + (2.0 if c[0] == "H" else 0.0)
        )
        if score < best_score:
            best_score = score
            best_act = act
    return best_act


class _ActorPlayer(GuandanPlayer):
    """Lightweight GuandanPlayer hooking tribute/return/end-of-deal into a slot."""

    def __init__(self, player_id: int, np_random: np.random.RandomState, slot_ref: _GameSlot) -> None:
        super().__init__(player_id, np_random)
        self._slot = slot_ref

    def tribute_act(self, actionLists, rank):
        act = _choose_tribute_action(actionLists)
        self.execute_tribute(act)
        cur_rank = CARD_RANK_INDEX[rank]
        self._slot.tracker.record_tribute(
            payer=self.player_id,
            receiver=-1,
            card_str=act[2][0],
            cur_rank=cur_rank,
            is_back=False,
        )
        return act

    def back_act(self, actionLists, rank, tribute_result):
        act = _choose_back_action(actionLists, self.current_hand_str, rank, self._slot.rng)
        self.execute_back(act)
        cur_rank = CARD_RANK_INDEX[rank]
        # Record receiver from tribute_result [[payer, receiver, card_str], ...]
        for payer, receiver, _ in tribute_result:
            if receiver == self.player_id:
                self._slot.tracker.received_tribute[receiver] = 1.0
                self._slot.tracker.record_tribute(
                    payer=self.player_id,
                    receiver=payer,
                    card_str=act[2][0],
                    cur_rank=cur_rank,
                    is_back=True,
                )
                break
        return act

    def on_episode_end(self, deal_summary, winner_team):
        if self.player_id == 0:
            self._slot.last_deal_summary = (deal_summary, int(winner_team))
            # Reset tracker BEFORE rank_update calls initiate_game() / _tribute_phase()
            self._slot.tracker.reset()


class _GameSlot:
    """Manages one concurrent GuandanGame and per-deal trajectory buffers."""

    def __init__(
        self,
        slot_id: int,
        seed: int,
        mixed_level_prob: float = 0.5,
        league_prob: float = 0.2,
    ) -> None:
        self.slot_id = slot_id
        self.rng = np.random.default_rng(seed)
        self.mixed_level_prob = mixed_level_prob
        self.league_prob = league_prob

        self.game = GuandanGame()
        self.game.perfect_info = False
        self.tracker = HistoryTracker()
        self.players = [
            _ActorPlayer(i, np.random.RandomState(seed + i * 31), self)
            for i in range(4)
        ]

        self.state: dict[str, Any] = {}
        self.pid: int = 0
        self.last_deal_summary: tuple[dict[str, Any], int] | None = None
        self.team_slots = [0, 0]  # 0=learner, 1=opp_snapshot
        self.player_traj: list[list[dict[str, Any]]] = [[] for _ in range(4)]
        self.pending_sample: dict[str, Any] | None = None

        # Pre-deal metadata snapshot (captured before rank_update mutates ranks)
        self.cur_rank_before: int = 0
        self.team_ranks_before: tuple[int, int] = (0, 0)
        self.play_team_before: int = 0

        self._reset_episode()

    def _reset_episode(self) -> None:
        self.game.np_random = np.random.RandomState(int(self.rng.integers(0, 2**31 - 1)))
        self.tracker.reset()
        self.last_deal_summary = None
        self.player_traj = [[] for _ in range(4)]

        # League assignment: 20% games pit learner (slot 0) vs frozen opponent (slot 1)
        if self.rng.random() < self.league_prob:
            opp_team = int(self.rng.integers(0, 2))
            self.team_slots = [1 if opp_team == 0 else 0, 1 if opp_team == 1 else 0]
        else:
            self.team_slots = [0, 0]

        self.state, self.pid = self.game.init_game(self.players)

        # 50% mixed-level curriculum covering mid/late levels & Level A gate
        if self.rng.random() < self.mixed_level_prob:
            play_team = int(self.rng.integers(0, 2))
            r0 = int(self.rng.integers(0, 13))
            r1 = int(self.rng.integers(0, 13))
            self.game.team0_rank = r0
            self.game.team1_rank = r1
            self.game.cur_rank = r0 if play_team == 0 else r1
            rnd = self.game.round
            rnd.team0_rank = r0
            rnd.team1_rank = r1
            rnd.play_team = play_team
            rnd.rank_list = [r0, r1]
            rnd.cur_rank = self.game.cur_rank
            rnd.public["rank_list"] = rnd.rank_list
            rnd.public["play_team"] = play_team
            rnd.public["rank_card"] = "H" + CARD_RANK[self.game.cur_rank]
            self.game.judger.reset(self.players, self.game.cur_rank)
            self.state = self.game.get_state(rnd.current_player)
            self.pid = rnd.current_player

        self._snapshot_deal_meta()
        self._skip_empty_turns()

    def _snapshot_deal_meta(self) -> None:
        self.cur_rank_before = int(self.game.cur_rank)
        self.team_ranks_before = (int(self.game.team0_rank), int(self.game.team1_rank))
        self.play_team_before = int(self.game.round.play_team)

    def _skip_empty_turns(
        self, gamma: float = 1.0, gae_lambda: float = 0.92
    ) -> tuple[list[dict[str, Any]], int, int, int, int]:
        extra_samples: list[dict[str, Any]] = []
        d_cnt = 0
        g_cnt = 0
        ld_cnt = 0
        lw_cnt = 0
        while not self.game.is_over():
            if self.state.get("actions") and self.players[self.pid].current_hand:
                return extra_samples, d_cnt, g_cnt, ld_cnt, lw_cnt
            self.state, self.pid = self.game.step([])
            if self.last_deal_summary is not None:
                # Deal ended on an empty wind-follow turn; tracker was already reset in on_episode_end
                s_fin, l_d, l_w = self._finalize_deal(gamma=gamma, gae_lambda=gae_lambda)
                extra_samples.extend(s_fin)
                d_cnt += 1
                ld_cnt += l_d
                lw_cnt += l_w
                if self.game.is_over():
                    g_cnt += 1
                    self._reset_episode()
                    return extra_samples, d_cnt, g_cnt, ld_cnt, lw_cnt
                if not self.tracker.plies:
                    self.tracker.record_resist()
                self._snapshot_deal_meta()
        return extra_samples, d_cnt, g_cnt, ld_cnt, lw_cnt

    def build_request(self) -> dict[str, Any]:
        self.tracker.sync_from_state(self.state, self.cur_rank_before)
        hand_cnt = card_objs_to_counts(self.players[self.pid].current_hand)
        enc = encode_observation(self.state, self.tracker, my_hand_counts=hand_cnt)
        hands_list = [p.current_hand for p in self.players]
        oracle_cards = encode_oracle_hands(hands_list, self.pid, are_strings=False)

        team_id = self.pid & 1
        policy_slot = self.team_slots[team_id]
        actions = self.state["actions"]

        self.pending_sample = {
            "pid": self.pid,
            "policy_slot": policy_slot,
            "actions": actions,
            "card_planes": enc["card_planes"].astype(np.float16),
            "global_feat": enc["global_feat"].astype(np.float32),
            "hist_disc": enc["hist_disc"],
            "hist_cont": enc["hist_cont"].astype(np.float16),
            "action_feats": enc["action_feats"].astype(np.float16),
            "oracle_cards": oracle_cards.astype(np.float16),
            "num_actions": len(actions),
        }
        return {
            "slot_id": self.slot_id,
            "policy_slot": policy_slot,
            "card_planes": self.pending_sample["card_planes"],
            "global_feat": self.pending_sample["global_feat"],
            "hist_disc": self.pending_sample["hist_disc"],
            "hist_cont": self.pending_sample["hist_cont"],
            "action_feats": self.pending_sample["action_feats"],
            "oracle_cards": self.pending_sample["oracle_cards"],
        }

    def apply_decision(
        self,
        action_idx: int,
        log_prob: float,
        v_oracle: float,
        v_local: float,
        gamma: float,
        gae_lambda: float,
    ) -> tuple[list[dict[str, Any]], int, int, int, int]:
        """Advance the game with chosen action_idx; return completed deal samples & stats."""
        assert self.pending_sample is not None
        sample = self.pending_sample
        self.pending_sample = None

        actions = sample["actions"]
        chosen_act = actions[action_idx]
        pid = sample["pid"]
        cur_rank = self.cur_rank_before

        # Track ply immediately for our own action
        is_lead = (
            self.game.round.greater_player is None
            or self.game.round.greater_player.player_id == pid
        )
        is_out_after = (
            chosen_act[0] != "PASS"
            and len(chosen_act[2]) == len(self.players[pid].current_hand)
        )

        if sample["policy_slot"] == 0:
            self.player_traj[pid].append(
                {
                    "card_planes": sample["card_planes"],
                    "global_feat": sample["global_feat"],
                    "hist_disc": sample["hist_disc"],
                    "hist_cont": sample["hist_cont"],
                    "action_feats": sample["action_feats"],
                    "action_idx": int(action_idx),
                    "log_prob": float(log_prob),
                    "v_oracle": float(v_oracle),
                    "v_local": float(v_local),
                    "oracle_cards": sample["oracle_cards"],
                    "has_choice": sample["num_actions"] > 1,
                }
            )

        self.tracker.record_ply(pid, chosen_act, cur_rank, is_lead, is_out_after)
        self.tracker.trace_len = len(self.game.round.trace) + 1

        self.state, self.pid = self.game.step(chosen_act)
        # Note: if deal ended inside game.step(), rank_update() already called reset()
        # on round, so trace was cleared; reset tracker cleanly on deal end.
        completed_samples: list[dict[str, Any]] = []
        deals_done = 0
        games_done = 0
        league_deals = 0
        league_wins = 0

        if self.last_deal_summary is not None:
            completed_samples, league_deals, league_wins = self._finalize_deal(
                gamma=gamma, gae_lambda=gae_lambda
            )
            deals_done = 1
            if self.game.is_over():
                games_done = 1
                self._reset_episode()
                return completed_samples, deals_done, games_done, league_deals, league_wins
            # If a non-first deal started without any tribute plies, resist occurred
            if not self.tracker.plies:
                self.tracker.record_resist()
            self._snapshot_deal_meta()

        ex_s, ex_d, ex_g, ex_ld, ex_lw = self._skip_empty_turns(gamma=gamma, gae_lambda=gae_lambda)
        if ex_s:
            completed_samples.extend(ex_s)
        deals_done += ex_d
        games_done += ex_g
        league_deals += ex_ld
        league_wins += ex_lw
        return completed_samples, deals_done, games_done, league_deals, league_wins

    def _finalize_deal(
        self, gamma: float = 1.0, gae_lambda: float = 0.92
    ) -> tuple[list[dict[str, Any]], int, int]:
        summary, winner_team = self.last_deal_summary
        self.last_deal_summary = None
        finish = summary["result"]
        if (finish[0] + finish[1]) % 2 == 0:
            gain = 3
        elif (finish[0] + finish[2]) % 2 == 0:
            gain = 2
        else:
            gain = 1

        episode_over = bool(self.game.is_over())
        declarer_on_a = self.team_ranks_before[self.play_team_before] >= 12
        failed_a = declarer_on_a and (winner_team == self.play_team_before) and (gain == 1)

        out: list[dict[str, Any]] = []
        for pid in range(4):
            traj = self.player_traj[pid]
            if not traj:
                continue
            my_team = pid & 1
            won_deal = my_team == winner_team

            if won_deal:
                y_deal = 2 + gain  # 3, 4, 5
                ret_scalar = 0.15 if failed_a else (gain / 3.0)
            else:
                y_deal = 3 - gain  # 2, 1, 0
                ret_scalar = -0.15 if failed_a else (-gain / 3.0)

            match_target = (1.0 if won_deal else 0.0) if episode_over else -1.0

            # Per-player Rao-Blackwellized GAE(lambda) using unbiased v_oracle
            T = len(traj)
            advs = np.zeros(T, dtype=np.float32)
            last_gae = 0.0
            for t in range(T - 1, -1, -1):
                if t == T - 1:
                    delta = ret_scalar - traj[t]["v_oracle"]
                else:
                    delta = gamma * traj[t + 1]["v_oracle"] - traj[t]["v_oracle"]
                last_gae = delta + gamma * gae_lambda * last_gae
                advs[t] = last_gae

            for t in range(T):
                item = traj[t]
                item["adv"] = float(advs[t])
                item["v_target"] = float(advs[t] + item["v_oracle"])
                item["mc_return"] = float(ret_scalar)
                item["y_deal"] = int(y_deal)
                item["match_target"] = float(match_target)
                out.append(item)

        league_deals = 1 if self.team_slots[0] != self.team_slots[1] else 0
        league_wins = 0
        if league_deals:
            learner_team = 0 if self.team_slots[0] == 0 else 1
            league_wins = 1 if winner_team == learner_team else 0

        self.player_traj = [[] for _ in range(4)]
        return out, league_deals, league_wins


def actor_worker_loop(
    worker_id: int,
    conn: Connection,
    ring_size: int,
    seed: int,
    gamma: float = 1.0,
    gae_lambda: float = 0.92,
    mixed_level_prob: float = 0.5,
    league_prob: float = 0.2,
) -> None:
    """Main loop executed inside a spawned CPU worker process."""
    slots = [
        _GameSlot(
            slot_id=i,
            seed=seed + worker_id * 10007 + i * 97,
            mixed_level_prob=mixed_level_prob,
            league_prob=league_prob,
        )
        for i in range(ring_size)
    ]

    try:
        while True:
            reqs = [s.build_request() for s in slots]
            conn.send(("REQ", reqs))
            msg = conn.recv()
            cmd = msg[0]
            if cmd == "STOP":
                break
            assert cmd == "ACT"
            _, act_indices, log_probs, v_oracles, v_locals = msg

            completed_batch: list[dict[str, Any]] = []
            deals_done = 0
            games_done = 0
            league_deals = 0
            league_wins = 0
            for idx, slot in enumerate(slots):
                samples, d_cnt, g_cnt, ld_cnt, lw_cnt = slot.apply_decision(
                    action_idx=int(act_indices[idx]),
                    log_prob=float(log_probs[idx]),
                    v_oracle=float(v_oracles[idx]),
                    v_local=float(v_locals[idx]),
                    gamma=gamma,
                    gae_lambda=gae_lambda,
                )
                if samples:
                    completed_batch.extend(samples)
                deals_done += d_cnt
                games_done += g_cnt
                league_deals += ld_cnt
                league_wins += lw_cnt

            if completed_batch or deals_done > 0:
                conn.send(("DATA", completed_batch, deals_done, games_done, league_deals, league_wins))
    except (EOFError, BrokenPipeError, OSError):
        pass
    finally:
        try:
            conn.close()
        except OSError:
            pass

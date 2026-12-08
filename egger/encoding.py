"""Lossless canonical Guandan state, play-history, action, and oracle encoders.

Pure Python + NumPy (NO torch import!) so CPU actor workers on Windows never map
CUDA DLLs into multiple spawned processes.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

SUITS = ("S", "H", "C", "D")
SUIT_TO_IDX = {s: i for i, s in enumerate(SUITS)}
RANKS = ("2", "3", "4", "5", "6", "7", "8", "9", "T", "J", "Q", "K", "A")
ALL_RANKS = RANKS + ("B", "R")
RANK_TO_NAT = {r: i for i, r in enumerate(ALL_RANKS)}

SMALL_JOKER = "SB"
BIG_JOKER = "HR"

IDX_TO_CARD_STR: tuple[str, ...] = tuple(
    f"{s}{r}" for s in SUITS for r in RANKS
) + (SMALL_JOKER, BIG_JOKER)

CARD_STR_TO_IDX: dict[str, int] = {c: i for i, c in enumerate(IDX_TO_CARD_STR)}

# Per-card natural rank (0..14) and suit (0..3, 4=joker) lookup arrays
CARD_NAT_RANK = np.array(
    [i % 13 for i in range(52)] + [13, 14], dtype=np.int32
)
CARD_SUIT_IDX = np.array(
    [i // 13 for i in range(52)] + [4, 4], dtype=np.int32
)

# LEVEL_ORDER_TABLE[cur_rank (0..12), nat_rank (0..14)] -> level strength (0..14)
LEVEL_ORDER_TABLE = np.zeros((13, 15), dtype=np.int32)
for _lv in range(13):
    _pos = 0
    for _r in range(13):
        if _r == _lv:
            LEVEL_ORDER_TABLE[_lv, _r] = 12
        else:
            LEVEL_ORDER_TABLE[_lv, _r] = _pos
            _pos += 1
    LEVEL_ORDER_TABLE[_lv, 13] = 13
    LEVEL_ORDER_TABLE[_lv, 14] = 14

COMBO_TYPES = (
    "PASS",
    "Single",
    "Pair",
    "Trips",
    "ThreeWithTwo",
    "ThreePair",
    "TwoTrips",
    "Straight",
    "StraightFlush",
    "Bomb",
)
COMBO_TO_ID = {c: i for i, c in enumerate(COMBO_TYPES)}

# History includes tribute/return events as tokens 10 and 11
HIST_COMBO_TYPES = COMBO_TYPES + ("tribute", "back")
HIST_COMBO_TO_ID = {c: i for i, c in enumerate(HIST_COMBO_TYPES)}

NUM_CARDS_KIND = 54
NUM_CARD_PLANES = 14
GLOBAL_DIM = 96
ACT_DIM = 180
MAX_HIST_LEN = 128
HIST_DISC_DIM = 7
HIST_CONT_DIM = 19

try:
    from egger import _native_fast as _NATIVE_FAST
except Exception:
    _NATIVE_FAST = None

# Precomputed identity matrix for super-fast card indexing
_EYE54 = np.eye(54, dtype=np.float32)

# Fast Python-tuple lookup tables (avoids NumPy scalar boxing inside tight loops)
_CARD_NAT_TUP: tuple[int, ...] = tuple(int(x) for x in CARD_NAT_RANK)
_CARD_SUIT_TUP: tuple[int, ...] = tuple(int(x) for x in CARD_SUIT_IDX)
_LEVEL_TUP: tuple[tuple[int, ...], ...] = tuple(
    tuple(int(x) for x in row) for row in LEVEL_ORDER_TABLE
)
_SEQ_ORDER_TUP: tuple[int, ...] = tuple(0 if r == 12 else r + 1 for r in range(15))
_SEQ_COMBOS = frozenset(("Straight", "ThreePair", "TwoTrips"))
_BACK_COMBO_ID: int = HIST_COMBO_TO_ID["back"]
_TRIBUTE_COMBO_ID: int = HIST_COMBO_TO_ID["tribute"]


def cards_strs_to_counts(card_strs: Sequence[str]) -> np.ndarray:
    """Convert a sequence of 2-char card strings into a (54,) float32 count vector."""
    cnt = np.zeros(54, dtype=np.float32)
    for c in card_strs:
        cnt[CARD_STR_TO_IDX[c]] += 1.0
    return cnt


def card_objs_to_counts(cards: Sequence[Any]) -> np.ndarray:
    """Convert RLCard Card objects into a (54,) float32 count vector."""
    cnt = np.zeros(54, dtype=np.float32)
    for card in cards:
        if card.rank == "":
            idx = 53 if card.suit == "RJ" else 52
        else:
            idx = SUIT_TO_IDX[card.suit] * 13 + RANK_TO_NAT[card.rank]
        cnt[idx] += 1.0
    return cnt


def level_power(rank_char: str, cur_rank: int, combo_type: str = "") -> int:
    """Return 0..14 rank power; sequences use natural rank order (A low)."""
    nat = RANK_TO_NAT.get(rank_char, -1)
    if nat < 0:
        return 0
    if combo_type in _SEQ_COMBOS:
        # Natural sequence order: A=1 -> 0, 2=2 -> 1, ..., K=13 -> 12
        return _SEQ_ORDER_TUP[nat]
    return _LEVEL_TUP[cur_rank][nat]


class HistoryTracker:
    """Tracks per-deal played card counts, ply history, and tribute flags.

    Uses contiguous pre-allocated NumPy growable buffers so encode_history()
    is a vectorized O(L) slice rather than a Python loop over tuples.
    """

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.played_counts = np.zeros((4, 54), dtype=np.float32)
        self._cap = 160
        self._disc = np.empty((self._cap, HIST_DISC_DIM), dtype=np.int16)
        self._cont = np.empty((self._cap, HIST_CONT_DIM), dtype=np.float32)
        self._len = 0
        self._back_meta: list[tuple[int, int, int]] = []
        self._tribute_seen: set[tuple[int, int, int, bool]] = set()
        self.public_known = np.zeros((4, 54), dtype=np.int32)
        self.private_known: list[tuple[int, int, int]] = []
        self.seat_pass_streak = [0, 0, 0, 0]
        self.trace_len = 0
        self.resist_flag = 0.0
        self.paid_tribute = [0.0, 0.0, 0.0, 0.0]
        self.received_tribute = [0.0, 0.0, 0.0, 0.0]
        self.first_out_pid = -1
        self._prev_info_applied = False

    @property
    def plies(self) -> range:
        """O(1) truthy/sized view preserving compatibility with `if not tracker.plies`."""
        return range(self._len)

    def _grow(self) -> None:
        new_cap = self._cap * 2
        new_disc = np.empty((new_cap, HIST_DISC_DIM), dtype=np.int16)
        new_cont = np.empty((new_cap, HIST_CONT_DIM), dtype=np.float32)
        n = self._len
        new_disc[:n] = self._disc[:n]
        new_cont[:n] = self._cont[:n]
        self._disc = new_disc
        self._cont = new_cont
        self._cap = new_cap

    def record_tribute(
        self,
        payer: int,
        receiver: int,
        card_str: str,
        cur_rank: int,
        is_back: bool = False,
    ) -> None:
        c_idx = CARD_STR_TO_IDX[card_str]
        dedup_key = (int(payer), int(receiver), int(c_idx), bool(is_back))
        if dedup_key in self._tribute_seen:
            return
        self._tribute_seen.add(dedup_key)

        combo_id = _BACK_COMBO_ID if is_back else _TRIBUTE_COMBO_ID
        if is_back:
            if 0 <= payer < 4:
                self.received_tribute[payer] = 1.0
            if 0 <= payer < 4 and 0 <= receiver < 4:
                # Only payer and receiver know receiver holds the back-tribute card
                self.private_known.append((payer, receiver, c_idx))
                self.private_known.append((receiver, receiver, c_idx))
        else:
            if 0 <= payer < 4:
                self.paid_tribute[payer] = 1.0
            if 0 <= receiver < 4:
                self.received_tribute[receiver] = 1.0
                # Public tribute card is known to ALL seats until receiver plays it
                self.public_known[receiver, c_idx] = min(2, int(self.public_known[receiver, c_idx]) + 1)
                # If an earlier receiver=-1 entry existed for same (payer, c_idx), don't duplicate token
                if (int(payer), -1, int(c_idx), False) in self._tribute_seen:
                    return

        nat_r = _CARD_NAT_TUP[c_idx]
        lvl_r = _LEVEL_TUP[cur_rank][nat_r]
        wc_used = 1 if c_idx == (13 + cur_rank) else 0

        idx = self._len
        if idx >= self._cap:
            self._grow()
        d = self._disc
        d[idx, 0] = payer
        d[idx, 1] = combo_id
        d[idx, 2] = lvl_r
        d[idx, 3] = 1
        d[idx, 4] = wc_used
        d[idx, 5] = 0
        d[idx, 6] = 0
        c_row = self._cont[idx]
        c_row.fill(0.0)
        c_row[lvl_r] = 0.25
        s_idx = _CARD_SUIT_TUP[c_idx]
        if s_idx < 4:
            c_row[15 + s_idx] = 0.20
        if is_back:
            self._back_meta.append((idx, payer, receiver))
        self._len = idx + 1

    def known_cards_for(
        self,
        self_pid: int,
        unseen_other: np.ndarray | None = None,
        seat_counts: Sequence[int] | None = None,
    ) -> np.ndarray:
        """Return exact (3, 54) int32 known-held cards for [rel=1, rel=2, rel=3] visible to self_pid."""
        known = np.zeros((3, NUM_CARDS_KIND), dtype=np.int32)
        for rel_i, rel in enumerate((1, 2, 3)):
            abs_p = (self_pid + rel) & 3
            known[rel_i] = self.public_known[abs_p]
        if self.private_known:
            for obs_p, holder_p, c_idx in self.private_known:
                if obs_p == self_pid and holder_p != self_pid:
                    rel = (holder_p - self_pid) & 3
                    if 1 <= rel <= 3:
                        known[rel - 1, c_idx] = min(2, int(known[rel - 1, c_idx]) + 1)
        if unseen_other is not None:
            u_int = np.rint(unseen_other).astype(np.int32)
            # Clamp per-card sum across 3 seats <= unseen_other
            for c_idx in np.flatnonzero(known.sum(axis=0) > u_int):
                avail = int(u_int[c_idx])
                for s in range(3):
                    take = min(int(known[s, c_idx]), avail)
                    known[s, c_idx] = take
                    avail -= take
        if seat_counts is not None:
            for s in range(3):
                q = int(seat_counts[s])
                if int(known[s].sum()) > q:
                    # Trim excess defensively
                    over = int(known[s].sum()) - q
                    for c_idx in np.flatnonzero(known[s] > 0):
                        drop = min(int(known[s, c_idx]), over)
                        known[s, c_idx] -= drop
                        over -= drop
                        if over <= 0:
                            break
        return known

    def record_resist(self) -> None:
        self.resist_flag = 1.0

    def apply_prev_deal_public_info(
        self,
        prev_result: Sequence[int] | None,
        state: dict[str, Any],
        self_pid: int,
    ) -> None:
        """Infer public resist/paid/received tribute flags from previous deal finish order and ply-0 leader."""
        if not prev_result or self._prev_info_applied:
            return
        self._prev_info_applied = True
        trace = state.get("trace", [])
        first_leader = int(trace[0][0]) if trace else int(self_pid)
        winner1 = int(prev_result[0])
        if first_leader == winner1:
            self.resist_flag = 1.0
            return
        loser1, loser2 = int(prev_result[-1]), int(prev_result[-2])
        if ((loser1 + loser2) & 1) == 0:
            winner2 = int(prev_result[1])
            self.paid_tribute[loser1] = 1.0
            self.paid_tribute[loser2] = 1.0
            self.received_tribute[winner1] = 1.0
            self.received_tribute[winner2] = 1.0
        else:
            self.paid_tribute[loser1] = 1.0
            self.received_tribute[winner1] = 1.0

    def record_ply(
        self,
        actor: int,
        action: Sequence[Any],
        cur_rank: int,
        is_lead: bool,
        is_out_after: bool,
    ) -> None:
        combo_str = action[0]
        combo_id = HIST_COMBO_TO_ID.get(combo_str, 0)
        idx = self._len
        if idx >= self._cap:
            self._grow()
        c_row = self._cont[idx]
        c_row.fill(0.0)
        if combo_str == "PASS":
            lvl_r = 15
            n_cards = 0
            wc_used = 0
            if 0 <= actor < 4:
                self.seat_pass_streak[actor] = min(6, self.seat_pass_streak[actor] + 1)
        else:
            if 0 <= actor < 4:
                self.seat_pass_streak[actor] = 0
            cards = action[2]
            n_cards = len(cards)
            wc_idx = 13 + cur_rank
            wc_used = 0
            lvl_tbl = _LEVEL_TUP[cur_rank]
            nat_tup = _CARD_NAT_TUP
            suit_tup = _CARD_SUIT_TUP
            c2i = CARD_STR_TO_IDX
            p_row = self.played_counts[actor]
            pk_row = self.public_known[actor]
            for c_str in cards:
                c_idx = c2i[c_str]
                p_row[c_idx] += 1.0
                if pk_row[c_idx] > 0:
                    pk_row[c_idx] -= 1
                if self.private_known:
                    # Remove one matching private_known entry for (any observer, actor, c_idx)
                    rem_obs: set[int] = set()
                    new_pk: list[tuple[int, int, int]] = []
                    for obs_p, holder_p, pk_c in self.private_known:
                        if holder_p == actor and pk_c == c_idx and obs_p not in rem_obs:
                            rem_obs.add(obs_p)
                            continue
                        new_pk.append((obs_p, holder_p, pk_c))
                    self.private_known = new_pk
                if c_idx == wc_idx:
                    wc_used += 1
                lvl = lvl_tbl[nat_tup[c_idx]]
                c_row[lvl] += 0.25
                s_idx = suit_tup[c_idx]
                if s_idx < 4:
                    c_row[15 + s_idx] += 0.20
            lvl_r = level_power(action[1], cur_rank, combo_str)
            if is_out_after and self.first_out_pid < 0:
                self.first_out_pid = actor

        d = self._disc
        d[idx, 0] = actor
        d[idx, 1] = combo_id
        d[idx, 2] = lvl_r
        d[idx, 3] = 10 if n_cards > 10 else n_cards
        d[idx, 4] = 2 if wc_used > 2 else wc_used
        d[idx, 5] = 1 if is_lead else 0
        d[idx, 6] = 1 if is_out_after else 0
        self._len = idx + 1

    def sync_from_state(self, state: dict[str, Any], cur_rank: int) -> None:
        """Synchronize incrementally from a raw rlcard-guandan state dict."""
        trace = state.get("trace", [])
        tlen = len(trace)
        if tlen < self.trace_len:
            # New deal started
            self.reset()
        if tlen == self.trace_len:
            return

        finished = set(state.get("finished_players", []))
        # Reconstruct lead status & out status for newly observed plies
        for idx in range(self.trace_len, tlen):
            actor, act = trace[idx]
            last_np = -1
            for j in range(idx - 1, -1, -1):
                if trace[j][1][0] != "PASS":
                    last_np = j
                    break
            if last_np < 0:
                is_lead = True
            else:
                prev_actor = trace[last_np][0]
                consec_passes = idx - 1 - last_np
                is_lead = (
                    prev_actor == actor
                    or consec_passes >= 3
                    or (prev_actor in finished and actor == ((prev_actor + 2) & 3) and consec_passes >= 2)
                )
            is_out_after = False
            if act[0] != "PASS" and actor in finished:
                is_out_after = all(
                    trace[j][0] != actor or trace[j][1][0] == "PASS"
                    for j in range(idx + 1, tlen)
                )
            self.record_ply(actor, act, cur_rank, is_lead, is_out_after)
        self.trace_len = tlen

    def encode_history(self, self_pid: int, max_len: int = MAX_HIST_LEN) -> tuple[np.ndarray, np.ndarray]:
        """Return (hist_disc [L, 7] int16, hist_cont [L, 19] float32) relative to self_pid."""
        n = self._len
        if n == 0:
            return (
                np.empty((0, HIST_DISC_DIM), dtype=np.int16),
                np.empty((0, HIST_CONT_DIM), dtype=np.float32),
            )
        start = n - max_len if n > max_len else 0
        disc = self._disc[start:n].copy()
        cont = self._cont[start:n].copy()
        disc[:, 0] = (disc[:, 0] - self_pid) & 3
        if self._back_meta:
            for r_idx, b_actor, b_recv in self._back_meta:
                if r_idx >= start and self_pid != b_actor and self_pid != b_recv:
                    li = r_idx - start
                    disc[li, 2] = 15
                    disc[li, 4] = 0
                    cont[li].fill(0.0)
        return disc, cont

    def clone(self) -> HistoryTracker:
        other = HistoryTracker.__new__(HistoryTracker)
        other.played_counts = self.played_counts.copy()
        n = self._len
        start = n - MAX_HIST_LEN if n > MAX_HIST_LEN else 0
        keep = n - start
        cap = max(keep + 28, 64)
        other._cap = cap
        other._disc = np.empty((cap, HIST_DISC_DIM), dtype=np.int16)
        other._cont = np.empty((cap, HIST_CONT_DIM), dtype=np.float32)
        if keep > 0:
            other._disc[:keep] = self._disc[start:n]
            other._cont[:keep] = self._cont[start:n]
        other._len = keep
        if self._back_meta:
            other._back_meta = [
                (r_idx - start, b_actor, b_recv)
                for r_idx, b_actor, b_recv in self._back_meta
                if r_idx >= start
            ]
        else:
            other._back_meta = []
        other._tribute_seen = set(self._tribute_seen)
        other.public_known = self.public_known.copy()
        other.private_known = list(self.private_known)
        other.seat_pass_streak = list(self.seat_pass_streak)
        other.trace_len = self.trace_len
        other.resist_flag = self.resist_flag
        other.paid_tribute = list(self.paid_tribute)
        other.received_tribute = list(self.received_tribute)
        other.first_out_pid = self.first_out_pid
        other._prev_info_applied = self._prev_info_applied
        return other


def encode_observation(
    state: dict[str, Any],
    tracker: HistoryTracker,
    my_hand_counts: np.ndarray | None = None,
    consec_pass: int | None = None,
    skip_actions: bool = False,
    skip_history: bool = False,
) -> dict[str, Any]:
    """Encode a decision state into canonical relative-seat NumPy arrays."""
    pid = int(state["self"])
    rank_list = state["rank_list"]
    play_team = int(state["play_team"])
    cur_rank = int(rank_list[play_team])
    my_team = pid & 1
    opp_team = 1 - my_team
    my_team_rank = int(rank_list[my_team])
    opp_team_rank = int(rank_list[opp_team])

    if my_hand_counts is None:
        my_hand_counts = cards_strs_to_counts(state["current_hand"])
    elif my_hand_counts.dtype != np.float32:
        my_hand_counts = np.asarray(my_hand_counts, dtype=np.float32)

    played = tracker.played_counts
    total_played_vec = played.sum(axis=0)
    unseen_other = np.maximum(0.0, 2.0 - total_played_vec - my_hand_counts)

    # 1. Card planes (14, 54)
    planes = np.zeros((NUM_CARD_PLANES, NUM_CARDS_KIND), dtype=np.float32)
    planes[0] = my_hand_counts * 0.5
    planes[1] = my_hand_counts >= 2.0
    planes[2] = unseen_other * 0.5
    planes[3] = unseen_other >= 2.0
    for rel in range(4):
        planes[4 + rel] = played[(pid + rel) & 3] * 0.5

    greater_pos = int(state["greaterPos"])
    greater_act = state["greaterAction"]
    is_leading = greater_pos < 0 or greater_pos == pid or not greater_act
    if not is_leading and len(greater_act) >= 3 and isinstance(greater_act[2], list):
        p8 = planes[8]
        c2i = CARD_STR_TO_IDX
        for c_str in greater_act[2]:
            p8[c2i[c_str]] += 0.5

    # Level card plane (all 4 suits) & wildcard plane (H + cur_rank)
    planes[9, cur_rank] = 1.0
    planes[9, 13 + cur_rank] = 1.0
    planes[9, 26 + cur_rank] = 1.0
    planes[9, 39 + cur_rank] = 1.0
    wc_idx = 13 + cur_rank
    planes[10, wc_idx] = 1.0

    num_left = state["num_cards_left"]
    r0 = int(num_left[pid])
    r1 = int(num_left[(pid + 1) & 3])
    r2 = int(num_left[(pid + 2) & 3])
    r3 = int(num_left[(pid + 3) & 3])
    rel_left = (r0, r1, r2, r3)

    # Exact known tribute/back cards held by [rel=1, rel=2, rel=3] -> planes[11..13]
    known_other = tracker.known_cards_for(pid, unseen_other=unseen_other, seat_counts=(r1, r2, r3))
    planes[11] = known_other[0] * 0.5
    planes[12] = known_other[1] * 0.5
    planes[13] = known_other[2] * 0.5

    # 2. Global vector (96,)
    gf = np.zeros(GLOBAL_DIM, dtype=np.float32)
    gf_mv = memoryview(gf)
    gf_mv[cur_rank] = 1.0
    gf_mv[13 + (12 if my_team_rank > 12 else my_team_rank)] = 1.0
    gf_mv[26 + (12 if opp_team_rank > 12 else opp_team_rank)] = 1.0
    if play_team == my_team:
        gf_mv[39] = 1.0
    if my_team_rank >= 12:
        gf_mv[40] = 1.0
    if opp_team_rank >= 12:
        gf_mv[41] = 1.0

    inv27 = 1.0 / 27.0
    gf_mv[42] = r0 * inv27
    gf_mv[43] = r1 * inv27
    gf_mv[44] = r2 * inv27
    gf_mv[45] = r3 * inv27

    # Danger indicators (<=1, <=2, <=5) for rel 1, 2, 3
    if r1 > 0:
        if r1 <= 1:
            gf_mv[46] = 1.0
        if r1 <= 2:
            gf_mv[47] = 1.0
        if r1 <= 5:
            gf_mv[48] = 1.0
    if r2 > 0:
        if r2 <= 1:
            gf_mv[49] = 1.0
        if r2 <= 2:
            gf_mv[50] = 1.0
        if r2 <= 5:
            gf_mv[51] = 1.0
    if r3 > 0:
        if r3 <= 1:
            gf_mv[52] = 1.0
        if r3 <= 2:
            gf_mv[53] = 1.0
        if r3 <= 5:
            gf_mv[54] = 1.0

    finished = state.get("finished_players", ())
    if finished:
        for fp in finished:
            gf_mv[55 + ((fp - pid) & 3)] = 1.0

    if tracker.first_out_pid >= 0:
        gf_mv[59 + ((tracker.first_out_pid - pid) & 3)] = 1.0

    if is_leading:
        gf_mv[63] = 1.0
        gf_mv[68] = 1.0
        g_bomb = 0.0
        g_pow = 0.0
    else:
        gf_mv[64 + ((greater_pos - pid) & 3)] = 1.0
        g_type = greater_act[0]
        gf_mv[68 + COMBO_TO_ID.get(g_type, 0)] = 1.0
        g_len = len(greater_act[2]) if len(greater_act) >= 3 and isinstance(greater_act[2], list) else 0
        g_bomb = g_len * 0.1 if g_type == "Bomb" else 0.0
        g_pow = level_power(greater_act[1], cur_rank, g_type) / 15.0

    gf_mv[78] = g_bomb
    gf_mv[79] = g_pow
    if consec_pass is None:
        cp_cnt = 0
        for _, act in reversed(state.get("trace", [])):
            if act[0] == "PASS":
                cp_cnt += 1
            else:
                break
        consec_pass = cp_cnt
    gf_mv[80] = (3 if consec_pass > 3 else consec_pass) / 3.0

    gf_mv[81] = float(my_hand_counts[wc_idx]) * 0.5
    gf_mv[82] = float(unseen_other[wc_idx]) * 0.5
    gf_mv[83] = float(total_played_vec.sum()) / 108.0

    gf_mv[84] = tracker.resist_flag
    gf_mv[85] = tracker.paid_tribute[pid]
    gf_mv[86] = tracker.paid_tribute[(pid + 2) & 3]
    gf_mv[87] = tracker.received_tribute[pid]

    # 3. Causal play history
    if skip_history:
        hist_disc = np.empty((0, HIST_DISC_DIM), dtype=np.int16)
        hist_cont = np.empty((0, HIST_CONT_DIM), dtype=np.float32)
    else:
        hist_disc, hist_cont = tracker.encode_history(pid, MAX_HIST_LEN)

    # 4. Legal action matrix (A, 180) + current-hand residual structure summary for gf[88..95]
    base_struct: np.ndarray | None = None
    if skip_actions:
        action_feats = np.empty((0, ACT_DIM), dtype=np.float32)
        base_struct = analyze_hand_structure(my_hand_counts, cur_rank)
    else:
        actions = state["actions"]
        action_feats, base_struct = encode_actions(
            actions=actions,
            my_hand_counts=my_hand_counts,
            cur_rank=cur_rank,
            rel_left=rel_left,
            greater_pos=greater_pos,
            self_pid=pid,
            unseen_other=unseen_other,
            greater_act=None if is_leading else greater_act,
            return_base_struct=True,
        )

    # v3 global features [88..95]: residual hand structure + pass streaks + known tribute counts
    gf_mv[88] = float(base_struct[0]) / 12.0  # cur_min_steps
    gf_mv[89] = float(base_struct[1])         # cur_has_sf
    gf_mv[90] = float(base_struct[6]) / 6.0   # cur_bomb_power
    gf_mv[91] = min(3, tracker.seat_pass_streak[(pid + 2) & 3]) / 3.0
    gf_mv[92] = min(3, tracker.seat_pass_streak[(pid + 3) & 3]) / 3.0
    gf_mv[93] = float(known_other[0].sum()) * 0.5
    gf_mv[94] = float(known_other[1].sum()) * 0.5
    gf_mv[95] = float(known_other[2].sum()) * 0.5

    return {
        "card_planes": planes,
        "global_feat": gf,
        "hist_disc": hist_disc,
        "hist_cont": hist_cont,
        "action_feats": action_feats,
        "unseen_other": unseen_other,
        "known_other": known_other,
    }


def _analyze_residual_py(
    hand_int: np.ndarray,
    act_cards_flat: list[int],
    act_offsets: list[int],
    cur_rank: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Pure-Python fallback when C++17 _native_fast extension is absent."""
    def _one(h: np.ndarray) -> np.ndarray:
        tot = int(h.sum())
        if tot == 0:
            return np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float32)
        wc_idx = 13 + cur_rank
        wc = int(h[wc_idx])
        rc = [int(h[r] + h[13 + r] + h[26 + r] + h[39 + r]) for r in range(13)]
        rc[cur_rank] -= wc
        j_b, j_r = int(h[52]), int(h[53])
        steps = 0
        bpow = 0.0
        if j_b >= 2 and j_r >= 2:
            steps += 1
            bpow += 3.5
            j_b -= 2
            j_r -= 2
        trips = pairs = singles = low_s = 0
        lvl_row = _LEVEL_TUP[cur_rank]
        for r in range(13):
            c = rc[r]
            if c >= 6:
                steps += 1; bpow += 2.5
            elif c >= 4:
                steps += 1; bpow += 1.5 if c >= 5 else 1.0
            elif c == 3:
                trips += 1
            elif c == 2:
                pairs += 1
            elif c == 1:
                singles += 1
                if lvl_row[r] < 9:
                    low_s += 1
        for jc in (j_b, j_r):
            if jc == 2:
                pairs += 1
            elif jc == 1:
                singles += 1
        fh = min(trips, pairs)
        unp = trips - fh
        steps += fh + unp + (pairs - fh) + singles
        if wc > 0:
            steps = max(1, steps - min(wc, singles + unp)) if steps > 0 else 1
        return np.array(
            [float(steps), 0.0, 0.0, float(low_s), float(unp), 0.0, bpow, 1.0 if steps <= 2 else 0.0],
            dtype=np.float32,
        )

    base_st = _one(hand_int)
    A = len(act_offsets) - 1
    out = np.empty((A, 8), dtype=np.float32)
    for i in range(A):
        s0, s1 = act_offsets[i], act_offsets[i + 1]
        if s0 == s1:
            out[i] = base_st
        else:
            rem = hand_int.copy()
            for k in range(s0, s1):
                ci = act_cards_flat[k]
                if rem[ci] > 0:
                    rem[ci] -= 1
            out[i] = _one(rem)
    return base_st, out


def analyze_hand_structure(hand_counts: np.ndarray, cur_rank: int) -> np.ndarray:
    """Return 8-dim structural summary [min_steps, has_sf, sf_cnt, low_singles, unp_trips, str_cnt, bomb_pow, out_in_2]."""
    h_int = np.rint(hand_counts).astype(np.int32, copy=False)
    if _NATIVE_FAST is not None:
        base_st, _ = _NATIVE_FAST.analyze_residual_batch(
            h_int, np.empty((0,), dtype=np.int32), np.zeros((1,), dtype=np.int32), int(cur_rank)
        )
        return base_st
    base_st, _ = _analyze_residual_py(h_int, [], [0], int(cur_rank))
    return base_st


def choose_best_tribute_action(
    action_lists: Sequence[Sequence[Any]],
    hand_counts: np.ndarray,
    cur_rank: int,
) -> Any:
    """Pick the tied tribute card that best preserves StraightFlushes and minimizes residual steps."""
    if len(action_lists) <= 1:
        return action_lists[0]
    h_int = np.rint(hand_counts).astype(np.int32, copy=False)
    flat = [CARD_STR_TO_IDX[a[2][0]] for a in action_lists]
    offs = list(range(len(action_lists) + 1))
    if _NATIVE_FAST is not None:
        base_st, rem_st = _NATIVE_FAST.analyze_residual_batch(
            h_int,
            np.asarray(flat, dtype=np.int32),
            np.asarray(offs, dtype=np.int32),
            int(cur_rank),
        )
    else:
        base_st, rem_st = _analyze_residual_py(h_int, flat, offs, int(cur_rank))
    best_idx = 0
    best_key = (1e9, 1e9, 1e9, 1e9, "")
    for i, a in enumerate(action_lists):
        breaks_sf = 1 if rem_st[i, 2] < (base_st[2] - 0.5) else 0
        key = (
            breaks_sf,
            float(rem_st[i, 0]),   # min_steps (lower better)
            -float(rem_st[i, 5]),  # straight_count (higher better)
            float(rem_st[i, 3]),   # low_singles (lower better)
            str(a[2][0]),
        )
        if key < best_key:
            best_key = key
            best_idx = i
    return action_lists[best_idx]


def encode_actions(
    actions: Sequence[Sequence[Any]],
    my_hand_counts: np.ndarray,
    cur_rank: int,
    rel_left: Sequence[int],
    greater_pos: int,
    self_pid: int,
    unseen_other: np.ndarray | None = None,
    greater_act: Sequence[Any] | None = None,
    return_base_struct: bool = False,
) -> Any:
    """Encode all A legal actions into a lossless (A, ACT_DIM=180) float32 array."""
    A = len(actions)
    feats = np.zeros((A, ACT_DIM), dtype=np.float32)
    if A == 0:
        if return_base_struct:
            return feats, analyze_hand_structure(my_hand_counts, cur_rank)
        return feats

    mv = memoryview(feats.ravel())
    h_list = my_hand_counts.tolist()
    hand_nat = [0] * 15
    for r in range(13):
        hand_nat[r] = int(h_list[r] + h_list[13 + r] + h_list[26 + r] + h_list[39 + r])
    hand_nat[13] = int(h_list[52])
    hand_nat[14] = int(h_list[53])
    hand_nat_bomb = [c >= 4 for c in hand_nat]

    cur_num_ranks = 0
    cur_singles = 0
    cur_pairs = 0
    cur_trips = 0
    cur_bombs = 0
    my_total = 0
    for r in range(15):
        c = hand_nat[r]
        if c > 0:
            my_total += c
            cur_num_ranks += 1
            if c == 1:
                cur_singles += 1
            elif c == 2:
                cur_pairs += 1
            elif c == 3:
                cur_trips += 1
            elif r < 13:
                cur_bombs += 1
    cur_joker_bomb = 1 if (hand_nat[13] >= 2 and hand_nat[14] >= 2) else 0
    cur_bombs += cur_joker_bomb
    cur_jokers = hand_nat[13] + hand_nat[14]
    cur_lvl = hand_nat[cur_rank]

    wc_idx = 13 + cur_rank
    my_wc = int(h_list[wc_idx])
    has_two_wc = my_wc >= 2
    partner_pid = (self_pid + 2) & 3
    next_left, partner_left, prev_left = rel_left[1], rel_left[2], rel_left[3]
    greater_is_partner = 1.0 if greater_pos == partner_pid else 0.0

    # Public card-counting upper bounds from unseen_other
    lvl_row = _LEVEL_TUP[cur_rank]
    has_unseen_info = unseen_other is not None
    max_unseen_single_lvl = -1
    max_unseen_pair_lvl = -1
    max_unseen_trips_lvl = -1
    if has_unseen_info:
        u_list = unseen_other.tolist()
        unseen_wc = int(u_list[wc_idx])
        for r in range(15):
            uc = (
                int(u_list[r] + u_list[13 + r] + u_list[26 + r] + u_list[39 + r])
                if r < 13
                else int(u_list[39 + r])
            )
            if uc <= 0:
                continue
            lvl_r = lvl_row[r]
            if lvl_r > max_unseen_single_lvl:
                max_unseen_single_lvl = lvl_r
            eff_pair = uc + (unseen_wc if (r < 13 and r != cur_rank) else 0)
            if eff_pair >= 2 and lvl_r > max_unseen_pair_lvl:
                max_unseen_pair_lvl = lvl_r
            if r < 13:
                eff_trips = uc + (unseen_wc if r != cur_rank else 0)
                if eff_trips >= 3 and lvl_r > max_unseen_trips_lvl:
                    max_unseen_trips_lvl = lvl_r

    card_to_idx = CARD_STR_TO_IDX
    nat_tup = _CARD_NAT_TUP
    combo_to_id = COMBO_TO_ID
    rank_to_nat = RANK_TO_NAT
    seq_tup = _SEQ_ORDER_TUP
    seq_combos = _SEQ_COMBOS

    inv15 = 1.0 / 15.0
    inv10 = 0.1
    inv27 = 1.0 / 27.0
    inv8 = 0.125
    inv6 = 1.0 / 6.0
    inv5 = 0.2
    inv4 = 0.25

    has_greater = greater_act is not None and len(greater_act) >= 2 and greater_act[0] != "PASS"
    greater_is_bomb = False
    greater_lvl = 0
    if has_greater:
        g_type = greater_act[0]
        greater_is_bomb = (g_type == "Bomb") or (g_type == "StraightFlush")
        greater_lvl = level_power(greater_act[1], cur_rank, g_type)

    act_cards_flat: list[int] = []
    act_offsets: list[int] = [0]

    for i, act in enumerate(actions):
        base = i * ACT_DIM
        combo = act[0]
        mv[base + 108 + combo_to_id.get(combo, 0)] = 1.0

        if combo == "PASS":
            act_offsets.append(len(act_cards_flat))
            mv[base + 121] = 1.0
            mv[base + 126] = my_total * inv27
            mv[base + 148] = cur_num_ranks * inv15
            mv[base + 149] = cur_singles * inv15
            mv[base + 150] = cur_pairs * inv10
            mv[base + 151] = cur_trips * inv8
            mv[base + 152] = cur_bombs * inv6
            mv[base + 155] = cur_jokers * inv4
            mv[base + 156] = cur_lvl * inv8
            mv[base + 157] = my_wc * 0.5
            mv[base + 163] = greater_is_partner
            continue

        cards = act[2]
        n_cards = len(cards)
        is_bomb = combo == "Bomb"
        is_sf = combo == "StraightFlush"
        not_bomb_sf = not is_bomb and not is_sf
        is_single = combo == "Single"
        is_sp = is_single or combo == "Pair"

        wc_used = 0
        breaks_bomb = False
        breaks_pair = False
        breaks_trip = False

        if n_cards == 1:
            c_idx = card_to_idx[cards[0]]
            act_cards_flat.append(c_idx)
            mv[base + c_idx] = 0.5
            nat_r = nat_tup[c_idx]
            mv[base + 133 + nat_r] = 0.25
            if not_bomb_sf and hand_nat_bomb[nat_r]:
                breaks_bomb = True
            hc_r = hand_nat[nat_r]
            if is_single and hc_r == 2:
                breaks_pair = True
            if is_sp and hc_r == 3:
                breaks_trip = True
            if c_idx == wc_idx:
                wc_used = 1
            touched = ((nat_r, 1),)
        else:
            touched_d: dict[int, int] = {}
            for c_str in cards:
                c_idx = card_to_idx[c_str]
                act_cards_flat.append(c_idx)
                mv[base + c_idx] += 0.5
                nat_r = nat_tup[c_idx]
                touched_d[nat_r] = touched_d.get(nat_r, 0) + 1
                mv[base + 133 + nat_r] += 0.25
                if not_bomb_sf and hand_nat_bomb[nat_r]:
                    breaks_bomb = True
                if is_sp:
                    hc_r = hand_nat[nat_r]
                    if is_single and hc_r == 2:
                        breaks_pair = True
                    if hc_r == 3:
                        breaks_trip = True
                if c_idx == wc_idx:
                    wc_used += 1
            touched = touched_d.items()
        act_offsets.append(len(act_cards_flat))

        key_char = act[1]
        nat_key = rank_to_nat.get(key_char, -1)
        if nat_key < 0:
            nat_key = 0
            lvl_key = 0
        elif combo in seq_combos:
            lvl_key = seq_tup[nat_key]
        else:
            lvl_key = lvl_row[nat_key]
        left_after = my_total - n_cards
        if left_after < 0:
            left_after = 0

        mv[base + 118] = lvl_key * inv15
        mv[base + 119] = nat_key * inv15
        mv[base + 120] = n_cards * inv10
        if is_bomb:
            mv[base + 122] = 1.0
        if is_sf:
            mv[base + 123] = 1.0
        if wc_used:
            mv[base + 124] = wc_used * 0.5
        if left_after == 0:
            mv[base + 125] = 1.0
        mv[base + 126] = left_after * inv27
        if n_cards == next_left:
            mv[base + 127] = 1.0
        if n_cards == prev_left:
            mv[base + 128] = 1.0
        if n_cards == partner_left:
            mv[base + 129] = 1.0
        if breaks_bomb:
            mv[base + 130] = 1.0
        if has_two_wc and wc_used == 1 and not is_bomb:
            mv[base + 131] = 1.0
        if greater_is_partner:
            mv[base + 132] = 1.0

        # O(touched ranks) delta update for remaining hand summary [148..163]
        rem_num_ranks = cur_num_ranks
        rem_singles = cur_singles
        rem_pairs = cur_pairs
        rem_trips = cur_trips
        rem_bombs = cur_bombs
        rem_jokers = cur_jokers
        rem_lvl = cur_lvl
        u13 = 0
        u14 = 0
        for r, u in touched:
            old_c = hand_nat[r]
            new_c = old_c - u
            if old_c == 1:
                rem_singles -= 1
            elif old_c == 2:
                rem_pairs -= 1
            elif old_c == 3:
                rem_trips -= 1
            elif old_c >= 4 and r < 13:
                rem_bombs -= 1
            if new_c <= 0:
                if old_c > 0:
                    rem_num_ranks -= 1
            elif new_c == 1:
                rem_singles += 1
            elif new_c == 2:
                rem_pairs += 1
            elif new_c == 3:
                rem_trips += 1
            elif r < 13:
                rem_bombs += 1
            if r == cur_rank:
                rem_lvl = new_c
            if r == 13:
                rem_jokers -= u
                u13 = u
            elif r == 14:
                rem_jokers -= u
                u14 = u
        if cur_joker_bomb and (u13 or u14):
            if (hand_nat[13] - u13) < 2 or (hand_nat[14] - u14) < 2:
                rem_bombs -= 1
        rem_wc = my_wc - wc_used
        if rem_wc < 0:
            rem_wc = 0

        mv[base + 148] = rem_num_ranks * inv15
        mv[base + 149] = rem_singles * inv15
        mv[base + 150] = rem_pairs * inv10
        mv[base + 151] = rem_trips * inv8
        mv[base + 152] = rem_bombs * inv6
        mv[base + 153] = (rem_singles - cur_singles) * inv5
        mv[base + 154] = (rem_num_ranks - cur_num_ranks) * inv5
        mv[base + 155] = rem_jokers * inv4
        mv[base + 156] = rem_lvl * inv8
        mv[base + 157] = rem_wc * 0.5
        if breaks_pair:
            mv[base + 158] = 1.0
        if breaks_trip:
            mv[base + 159] = 1.0

        if has_unseen_info:
            if (
                (combo == "Single" and lvl_key > max_unseen_single_lvl)
                or (combo == "Pair" and lvl_key > max_unseen_pair_lvl)
                or ((combo == "Trips" or combo == "ThreeWithTwo") and lvl_key > max_unseen_trips_lvl)
            ):
                mv[base + 160] = 1.0

        if next_left == 1:
            if combo == "Single":
                if has_unseen_info and lvl_key >= max_unseen_single_lvl:
                    mv[base + 161] = 1.0
                elif lvl_key < max_unseen_single_lvl and lvl_key < 10:
                    mv[base + 162] = 1.0
            else:
                mv[base + 161] = 1.0
        elif next_left == 2:
            if combo == "Pair":
                if has_unseen_info and lvl_key >= max_unseen_pair_lvl:
                    mv[base + 161] = 1.0
                elif lvl_key < max_unseen_pair_lvl and lvl_key < 10:
                    mv[base + 162] = 1.0
            else:
                mv[base + 161] = 1.0

        # v3 tactical features [175..179]
        if (
            partner_left in (1, 2, 3, 5)
            and n_cards == partner_left
            and lvl_key <= 8
            and not_bomb_sf
        ):
            mv[base + 175] = 1.0

        if prev_left == 1:
            if combo == "Single":
                if has_unseen_info and lvl_key >= max_unseen_single_lvl:
                    mv[base + 176] = 1.0
                elif lvl_key < 10 and (not has_unseen_info or lvl_key < max_unseen_single_lvl):
                    mv[base + 177] = 1.0
            else:
                mv[base + 176] = 1.0
        elif prev_left == 2:
            if combo == "Pair":
                if has_unseen_info and lvl_key >= max_unseen_pair_lvl:
                    mv[base + 176] = 1.0
                elif lvl_key < 10 and (not has_unseen_info or lvl_key < max_unseen_pair_lvl):
                    mv[base + 177] = 1.0
            else:
                mv[base + 176] = 1.0

        if has_greater:
            if (is_bomb or is_sf) and not greater_is_bomb:
                mv[base + 178] = 1.0
            elif lvl_key > greater_lvl:
                mv[base + 178] = (lvl_key - greater_lvl) * inv15

        if greater_is_partner and has_greater and left_after > 0 and (greater_lvl >= 11 or greater_is_bomb):
            mv[base + 179] = 1.0

    feats[:, 54:108] = (my_hand_counts * 0.5) - feats[:, :54]

    # v3 C++17 residual hand-structure analysis [164..174]
    hand_int = np.rint(my_hand_counts).astype(np.int32, copy=False)
    if _NATIVE_FAST is not None:
        base_st, rem_st = _NATIVE_FAST.analyze_residual_batch(
            hand_int,
            np.asarray(act_cards_flat, dtype=np.int32),
            np.asarray(act_offsets, dtype=np.int32),
            int(cur_rank),
        )
    else:
        base_st, rem_st = _analyze_residual_py(hand_int, act_cards_flat, act_offsets, int(cur_rank))

    feats[:, 164] = rem_st[:, 0] * (1.0 / 12.0)
    feats[:, 165] = (rem_st[:, 0] - base_st[0]) * 0.25
    feats[:, 166] = ((rem_st[:, 2] < (base_st[2] - 0.5)) & (feats[:, 123] < 0.5)).astype(np.float32)
    feats[:, 167] = rem_st[:, 1]
    feats[:, 168] = rem_st[:, 3] * 0.1
    feats[:, 169] = (rem_st[:, 3] - base_st[3]) * 0.25
    feats[:, 170] = rem_st[:, 4] * 0.25
    feats[:, 171] = rem_st[:, 6] * (1.0 / 6.0)
    feats[:, 172] = (rem_st[:, 6] - base_st[6]) * (1.0 / 3.0)
    feats[:, 173] = rem_st[:, 7]
    feats[:, 174] = rem_st[:, 5] * (1.0 / 3.0)

    if return_base_struct:
        return feats, base_st
    return feats


def encode_oracle_hands(
    players_hands: Sequence[Sequence[Any]],
    self_pid: int,
    are_strings: bool = False,
) -> np.ndarray:
    """Encode hidden hands of [next_opp, partner, prev_opp] as (3, 54) float32 (/2.0)."""
    oracle = np.zeros((3, NUM_CARDS_KIND), dtype=np.float32)
    for rel_idx, rel in enumerate((1, 2, 3)):
        abs_p = (self_pid + rel) & 3
        hand = players_hands[abs_p]
        if are_strings:
            oracle[rel_idx] = cards_strs_to_counts(hand) * 0.5
        else:
            oracle[rel_idx] = card_objs_to_counts(hand) * 0.5
    return oracle

"""Pure-Python/NumPy Belief-Guided Imperfect-Information Search core (ZERO torch import).

CRITICAL: This module MUST NEVER import torch so spawned Windows evaluation
worker processes can run System-2 search without mapping CUDA DLLs.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np

from guandan_rlcard.constants import (
    BIG_JOKER,
    CARD_RANK,
    NATURAL_SEQ_VALUE,
    SMALL_JOKER,
    make_card_values,
)

from egger.encoding import (
    CARD_STR_TO_IDX,
    IDX_TO_CARD_STR,
    LEVEL_ORDER_TABLE,
    RANKS,
    HistoryTracker,
    card_objs_to_counts,
    encode_observation,
)

# Precomputed card comparison tables for all 13 level ranks (0='2' .. 12='A')
_CARD_VALUES_BY_LEVEL: tuple[dict[str, int], ...] = tuple(
    make_card_values(CARD_RANK[lv]) for lv in range(13)
)
_SEQUENCE_TYPES = frozenset(("Straight", "ThreePair", "TwoTrips"))
_COMBO_ORDER: tuple[str, ...] = (
    "Single",
    "Pair",
    "Trips",
    "ThreePair",
    "ThreeWithTwo",
    "TwoTrips",
    "Bomb",
    "Straight",
    "StraightFlush",
)
# Map card_idx (0..53) -> (bit_for_1_copy, bits_for_2_copies)
_BIT1: tuple[int, ...] = tuple(1 << (2 * i) for i in range(54))
_BIT2: tuple[int, ...] = tuple(3 << (2 * i) for i in range(54))
# Card string -> suit index (0..3) for suited cards; jokers not used in straights
_CARD_SUIT_CHAR: tuple[str, ...] = tuple(c[0] for c in IDX_TO_CARD_STR)
# Straight windows: start in -1..8 -> 5 natural rank indices (0..12) and key_rank char
_STRAIGHT_WINDOWS: tuple[tuple[str, tuple[int, int, int, int, int]], ...] = tuple(
    (
        "A" if start == -1 else CARD_RANK[start],
        tuple(12 if r == -1 else r for r in range(start, start + 5)),
    )
    for start in range(-1, 9)
)
# Precomputed descending card power order per level rank for sample_consistent_worlds
_POWER_SORTED_CARDS_BY_LEVEL: tuple[tuple[int, ...], ...] = tuple(
    tuple(
        sorted(
            range(54),
            key=lambda c_idx, lv=lv: (
                (15, 0)
                if c_idx == 53
                else (14, 0)
                if c_idx == 52
                else (
                    int(LEVEL_ORDER_TABLE[lv, c_idx % 13])
                    + (1 if ((c_idx // 13) == 1 and (c_idx % 13) == lv) else 0),
                    -(c_idx // 13),
                )
            ),
            reverse=True,
        )
    )
    for lv in range(13)
)

MAX_BOMB_SIZE = 10


@dataclass
class SearchConfig:
    num_worlds: int = 20
    endgame_worlds: int = 32
    top_m: int = 6
    depth: int = 4
    endgame_depth: int = 24
    endgame_unseen_thresh: int = 36
    skip_prob_thresh: float = 0.88
    prior_weight: float = 0.12
    q_blend: float = 0.5
    opp_temp: float = 1.0
    opp_top_k: int = 4
    sinkhorn_iters: int = 10


class SearchInferenceBackend(Protocol):
    """Minimal NumPy-only inference interface decoupling search from PyTorch/IPC."""

    def root_policy_and_belief(
        self,
        enc_root: dict[str, Any],
        q_blend: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (blended_probs [A], blended_lp [A], belief_probs [54, 3])."""
        ...

    def rollout_policy_scores(
        self,
        items: list[dict[str, Any]],
        unique_hists: list[tuple[np.ndarray, np.ndarray]],
        hist_group_idx: list[int],
        q_blend: float,
    ) -> tuple[np.ndarray, list[int]]:
        """Return (flat_scores [N_act] float32, act_lens [B])."""
        ...

    def eval_oracle_leaves(
        self,
        items: list[dict[str, Any]],
        unique_hists: list[tuple[np.ndarray, np.ndarray]],
        hist_group_idx: list[int],
    ) -> np.ndarray:
        """Return leaf values [B] float32."""
        ...


# ---------------------------------------------------------------------------
# 108-bit exact 2-deck card-multiset bitmasks
# ---------------------------------------------------------------------------


def hand_counts_to_mask(hand_54: Any) -> int:
    """Encode a length-54 count array (values in {0, 1, 2}) as a 108-bit int mask."""
    mask = 0
    b1 = _BIT1
    b2 = _BIT2
    for idx in range(54):
        c = int(hand_54[idx])
        if c == 1:
            mask |= b1[idx]
        elif c >= 2:
            mask |= b2[idx]
    return mask


def action_cards_to_mask(cards: list[str]) -> int:
    """Encode an action's card string list (at most 2 copies each) as a 108-bit int mask."""
    mask = 0
    c2i = CARD_STR_TO_IDX
    b1 = _BIT1
    for c_str in cards:
        idx = c2i[c_str]
        bit = b1[idx]
        if mask & bit:
            mask |= bit << 1
        else:
            mask |= bit
    return mask


# ---------------------------------------------------------------------------
# Fast exact playable-action generator & action comparator
# ---------------------------------------------------------------------------


def _unique_combo_masks(
    pool_idx: list[int], size: int, wc_idx: int
) -> list[tuple[list[str], int, int]]:
    """Generate unique sorted combinations of `size` cards from `pool_idx`.

    Returns list of (sorted_card_strs, non_wc_mask, wc_used).
    """
    n = len(pool_idx)
    if n < size:
        return []
    seen: set[tuple[int, ...]] = set()
    out: list[tuple[list[str], int, int]] = []
    idx_to_str = IDX_TO_CARD_STR
    b1 = _BIT1
    for comb in itertools.combinations(pool_idx, size):
        # pool_idx is already sorted by card_str order (C < D < H < S), so comb is sorted
        if comb in seen:
            continue
        seen.add(comb)
        non_wc_mask = 0
        wc_used = 0
        c_strs: list[str] = []
        for idx in comb:
            c_strs.append(idx_to_str[idx])
            if idx == wc_idx:
                wc_used += 1
            else:
                bit = b1[idx]
                if non_wc_mask & bit:
                    non_wc_mask |= bit << 1
                else:
                    non_wc_mask |= bit
        out.append((c_strs, non_wc_mask, wc_used))
    return out


# Suit indices sorted lexicographically by suit char: 'C'=2, 'D'=3, 'H'=1, 'S'=0
_SUITS_LEX_ORDER: tuple[int, int, int, int] = (2, 3, 1, 0)


def playable_actions_from_counts(
    hand_54: Any, cur_rank: int
) -> dict[str, list[tuple[list[Any], int]]]:
    """Enumerate every legal combo from a 54-card count vector, grouped by combo type.

    100% rule-equivalent to GuandanJudger.playable_actions_from_hand, while returning
    precomputed 108-bit masks `(action, act_mask)` for O(1) hand filtering.
    """
    h = [int(x) for x in hand_54]
    wc_idx = 13 + cur_rank
    wc_cnt = h[wc_idx]
    wc_masks = (0, _BIT1[wc_idx], _BIT2[wc_idx])
    idx_to_str = IDX_TO_CARD_STR
    b1 = _BIT1
    b2 = _BIT2

    # Per-rank non-wildcard indices sorted in lexicographical card-string order (C < D < H < S)
    # and unique non-wildcard indices (for straight generation)
    rank_nat_pool: list[list[int]] = [[] for _ in range(13)]
    rank_uniq_nat: list[list[int]] = [[] for _ in range(13)]
    rank_counts = [0] * 15
    for r in range(13):
        pool_r = rank_nat_pool[r]
        uniq_r = rank_uniq_nat[r]
        rc = 0
        for s in _SUITS_LEX_ORDER:
            idx = s * 13 + r
            cnt = h[idx]
            if cnt > 0:
                rc += cnt
                if idx != wc_idx:
                    uniq_r.append(idx)
                    pool_r.append(idx)
                    if cnt >= 2:
                        pool_r.append(idx)
        rank_counts[r] = rc
    rank_counts[13] = h[52]
    rank_counts[14] = h[53]

    # 1. Singles
    singles: list[tuple[list[Any], int]] = []
    for idx in range(52):
        if h[idx] > 0:
            singles.append((["Single", RANKS[idx % 13], [idx_to_str[idx]]], b1[idx]))
    if h[52] > 0:
        singles.append((["Single", "B", [SMALL_JOKER]], b1[52]))
    if h[53] > 0:
        singles.append((["Single", "R", [BIG_JOKER]], b1[53]))

    # 2. Pairs
    pairs: list[tuple[list[Any], int]] = []
    pair_combs: dict[int, list[tuple[list[str], int, int]]] = {}
    joker_pairs: dict[int, list[tuple[list[str], int, int]]] = {}
    for r in range(13):
        if rank_counts[r] + wc_cnt >= 2:
            nat = rank_nat_pool[r]
            if r == cur_rank:
                # Insert wildcards in lex position (H comes after C, D and before S)
                pool = _insert_wc_lex(nat, wc_idx, wc_cnt)
            else:
                pool = _insert_wc_lex(nat, wc_idx, 1 if wc_cnt >= 1 else 0)
            combs = _unique_combo_masks(pool, 2, wc_idx)
            if combs:
                r_char = RANKS[r]
                pair_combs[r] = combs
                for c_strs, nm, w in combs:
                    pairs.append((["Pair", r_char, c_strs], nm | wc_masks[w]))
    if h[52] == 2:
        m52 = b2[52]
        pairs.append((["Pair", "B", [SMALL_JOKER, SMALL_JOKER]], m52))
        joker_pairs[13] = [([SMALL_JOKER, SMALL_JOKER], m52, 0)]
    if h[53] == 2:
        m53 = b2[53]
        pairs.append((["Pair", "R", [BIG_JOKER, BIG_JOKER]], m53))
        joker_pairs[14] = [([BIG_JOKER, BIG_JOKER], m53, 0)]

    # 3. Trips
    trips: list[tuple[list[Any], int]] = []
    trips_combs: dict[int, list[tuple[list[str], int, int]]] = {}
    for r in range(13):
        if rank_counts[r] + wc_cnt >= 3:
            pool = _insert_wc_lex(rank_nat_pool[r], wc_idx, wc_cnt)
            combs = _unique_combo_masks(pool, 3, wc_idx)
            if combs:
                r_char = RANKS[r]
                trips_combs[r] = combs
                for c_strs, nm, w in combs:
                    trips.append((["Trips", r_char, c_strs], nm | wc_masks[w]))

    # 4. ThreePair (A wraps to 2 for AA2233; K cannot start)
    three_pairs: list[tuple[list[Any], int]] = []
    if len(pair_combs) >= 3:
        for r, p0_list in pair_combs.items():
            if r == 11:  # 'K' cannot start
                continue
            r1 = (r + 1) % 13
            r2 = (r + 2) % 13
            p1_list = pair_combs.get(r1)
            if p1_list is None:
                continue
            p2_list = pair_combs.get(r2)
            if p2_list is None:
                continue
            r_char = RANKS[r]
            for c0, nm0, w0 in p0_list:
                for c1, nm1, w1 in p1_list:
                    w01 = w0 + w1
                    if w01 > wc_cnt:
                        continue
                    nm01 = nm0 | nm1
                    c01 = c0 + c1
                    for c2, nm2, w2 in p2_list:
                        w012 = w01 + w2
                        if w012 > wc_cnt:
                            continue
                        three_pairs.append(
                            (["ThreePair", r_char, c01 + c2], nm01 | nm2 | wc_masks[w012])
                        )

    # 5. ThreeWithTwo (includes joker pairs)
    three_with_two: list[tuple[list[Any], int]] = []
    if trips_combs:
        pair_pool_items = list(pair_combs.items())
        if joker_pairs:
            pair_pool_items.extend(joker_pairs.items())
        for r, t_list in trips_combs.items():
            r_char = RANKS[r]
            for tc, t_nm, t_w in t_list:
                rem_wc = wc_cnt - t_w
                for pr, p_list in pair_pool_items:
                    if pr == r:
                        continue
                    for pc, p_nm, p_w in p_list:
                        if p_w > rem_wc:
                            continue
                        three_with_two.append(
                            (["ThreeWithTwo", r_char, tc + pc], t_nm | p_nm | wc_masks[t_w + p_w])
                        )

    # 6. TwoTrips (A wraps to 2 for AAA222)
    two_trips: list[tuple[list[Any], int]] = []
    if len(trips_combs) >= 2:
        for r, t0_list in trips_combs.items():
            nr = (r + 1) % 13
            t1_list = trips_combs.get(nr)
            if t1_list is None:
                continue
            r_char = RANKS[r]
            for c0, nm0, w0 in t0_list:
                rem_wc = wc_cnt - w0
                for c1, nm1, w1 in t1_list:
                    if w1 > rem_wc:
                        continue
                    two_trips.append(
                        (["TwoTrips", r_char, c0 + c1], nm0 | nm1 | wc_masks[w0 + w1])
                    )

    # 7. Bombs (4..10 cards + four-joker bomb)
    bombs: list[tuple[list[Any], int]] = []
    for r in range(13):
        if rank_counts[r] + wc_cnt >= 4:
            pool = _insert_wc_lex(rank_nat_pool[r], wc_idx, wc_cnt)
            max_sz = min(len(pool), MAX_BOMB_SIZE)
            r_char = RANKS[r]
            for size in range(4, max_sz + 1):
                for c_strs, nm, w in _unique_combo_masks(pool, size, wc_idx):
                    bombs.append((["Bomb", r_char, c_strs], nm | wc_masks[w]))
    if h[52] == 2 and h[53] == 2:
        bombs.append((["Bomb", "R", [BIG_JOKER, BIG_JOKER, SMALL_JOKER, SMALL_JOKER]], b2[52] | b2[53]))

    # 8. Straights & StraightFlushes (zero duplicate products, early wildcard pruning)
    straights: list[tuple[list[Any], int]] = []
    straight_flushes: list[tuple[list[Any], int]] = []
    for key_rank, req in _STRAIGHT_WINDOWS:
        missing = 0
        for r in req:
            if not rank_uniq_nat[r]:
                missing += 1
        if missing > wc_cnt:
            continue
        # Build unique per-position options: (card_idx, card_str, suit_bit_or_0, is_wc)
        cands: list[list[tuple[int, str, int, int]]] = []
        wc_str = idx_to_str[wc_idx]
        for r in req:
            u = rank_uniq_nat[r]
            opts = [(idx, idx_to_str[idx], 1 << (idx // 13), 0) for idx in u]
            if wc_cnt > 0:
                opts.append((wc_idx, wc_str, 0, 1))
            cands.append(opts)

        # Unrolled 5-level loop with early wildcard-budget pruning
        c0_list, c1_list, c2_list, c3_list, c4_list = cands
        for i0, s0, sb0, w0 in c0_list:
            if w0 > wc_cnt:
                continue
            m0 = 0 if w0 else b1[i0]
            for i1, s1, sb1, w1 in c1_list:
                w01 = w0 + w1
                if w01 > wc_cnt:
                    continue
                m01 = m0 if w1 else (m0 | b1[i1])
                sb01 = sb0 | sb1
                for i2, s2, sb2, w2 in c2_list:
                    w012 = w01 + w2
                    if w012 > wc_cnt:
                        continue
                    m012 = m01 if w2 else (m01 | b1[i2])
                    sb012 = sb01 | sb2
                    for i3, s3, sb3, w3 in c3_list:
                        w0123 = w012 + w3
                        if w0123 > wc_cnt:
                            continue
                        m0123 = m012 if w3 else (m012 | b1[i3])
                        sb0123 = sb012 | sb3
                        for i4, s4, sb4, w4 in c4_list:
                            tw = w0123 + w4
                            if tw > wc_cnt:
                                continue
                            fmask = (m0123 if w4 else (m0123 | b1[i4])) | wc_masks[tw]
                            sb_all = sb0123 | sb4
                            # Bitcount of sb_all > 1 iff >= 2 distinct natural suits
                            if sb_all & (sb_all - 1):
                                straights.append((["Straight", key_rank, [s0, s1, s2, s3, s4]], fmask))
                            else:
                                straight_flushes.append(
                                    (["StraightFlush", key_rank, [s0, s1, s2, s3, s4]], fmask)
                                )

    return {
        "Single": singles,
        "Pair": pairs,
        "Trips": trips,
        "ThreePair": three_pairs,
        "ThreeWithTwo": three_with_two,
        "TwoTrips": two_trips,
        "Bomb": bombs,
        "Straight": straights,
        "StraightFlush": straight_flushes,
    }


def _insert_wc_lex(nat_sorted: list[int], wc_idx: int, n_wc: int) -> list[int]:
    """Insert `n_wc` copies of `wc_idx` (suit H, idx in 13..25) into lex-sorted `nat_sorted`."""
    if n_wc <= 0:
        return nat_sorted
    # Lex suit order is C (26..38) < D (39..51) < H (13..25) < S (0..12)
    # So H goes after all C/D (idx >= 26) and before all S (idx < 13)
    out: list[int] = []
    inserted = False
    for idx in nat_sorted:
        if not inserted and idx < 13:
            for _ in range(n_wc):
                out.append(wc_idx)
            inserted = True
        out.append(idx)
    if not inserted:
        for _ in range(n_wc):
            out.append(wc_idx)
    return out


def group_playable_actions_with_masks(
    actions: list[list[Any]],
) -> dict[str, list[tuple[list[Any], int]]]:
    """Group an existing flat playable_actions list by combo type and attach 108-bit masks."""
    grouped: dict[str, list[tuple[list[Any], int]]] = {ct: [] for ct in _COMBO_ORDER}
    for act in actions:
        grouped[act[0]].append((act, action_cards_to_mask(act[2])))
    return grouped


def get_gt_actions_fast(
    cur_rank: int,
    greater_act: list[Any],
    playable_by_type: dict[str, list[tuple[list[Any], int]]],
) -> list[list[Any]]:
    """Fast zero-deepcopy exact equivalent of guandan_rlcard.game.action_compare.get_gt_actions."""
    gt: list[list[Any]] = [["PASS", "PASS", "PASS"]]
    g_type = greater_act[0]
    g_key = greater_act[1]

    # Nothing beats the four-joker bomb
    if g_type == "Bomb" and g_key == "R":
        return gt

    card_values = _CARD_VALUES_BY_LEVEL[cur_rank]

    if g_type == "Bomb":
        g_len = len(greater_act[2])
        g_val = card_values[g_key]
        for act, _ in playable_by_type["Bomb"]:
            if act[1] == "R":
                gt.append(act)
            else:
                alen = len(act[2])
                if alen > g_len or (alen == g_len and card_values[act[1]] > g_val):
                    gt.append(act)
        if g_len < 6:
            for act, _ in playable_by_type["StraightFlush"]:
                gt.append(act)
        return gt

    if g_type == "StraightFlush":
        g_seq = NATURAL_SEQ_VALUE[g_key]
        for act, _ in playable_by_type["Bomb"]:
            if act[1] == "R" or len(act[2]) > 5:
                gt.append(act)
        for act, _ in playable_by_type["StraightFlush"]:
            if NATURAL_SEQ_VALUE[act[1]] > g_seq:
                gt.append(act)
        return gt

    # Normal combo (Single, Pair, Trips, ThreePair, ThreeWithTwo, TwoTrips, Straight)
    same_list = playable_by_type[g_type]
    if g_type in _SEQUENCE_TYPES:
        g_seq = NATURAL_SEQ_VALUE[g_key]
        for act, _ in same_list:
            if NATURAL_SEQ_VALUE[act[1]] > g_seq:
                gt.append(act)
    else:
        g_val = card_values[g_key]
        for act, _ in same_list:
            if card_values[act[1]] > g_val:
                gt.append(act)

    for act, _ in playable_by_type["Bomb"]:
        gt.append(act)
    for act, _ in playable_by_type["StraightFlush"]:
        gt.append(act)
    return gt


# ---------------------------------------------------------------------------
# Consistent world sampling (Sinkhorn + descending-power draw)
# ---------------------------------------------------------------------------


def sample_consistent_worlds(
    belief_probs: np.ndarray,
    unseen_counts: np.ndarray,
    seat_counts: tuple[int, int, int] | np.ndarray,
    cur_rank: int,
    num_worlds: int,
    rng: np.random.Generator,
    sinkhorn_iters: int = 10,
) -> np.ndarray:
    """Sample K exact (K, 3, 54) int32 hands matching unseen_counts and seat_counts."""
    unseen = np.asarray(unseen_counts, dtype=np.int32)
    quotas_init = np.asarray(seat_counts, dtype=np.int32)
    assert int(unseen.sum()) == int(quotas_init.sum()), (
        f"Unseen sum {unseen.sum()} != seat_counts sum {quotas_init.sum()}"
    )

    # Sinkhorn / IPF scaling to respect both card-copy marginals and seat-card-count marginals
    w = np.where(unseen[:, None] > 0, np.maximum(belief_probs.astype(np.float64), 1e-4), 0.0)
    for s in range(3):
        if quotas_init[s] == 0:
            w[:, s] = 0.0

    unseen_f = unseen.astype(np.float64)
    quotas_f = quotas_init.astype(np.float64)
    for _ in range(sinkhorn_iters):
        r_sum = w.sum(axis=1, keepdims=True)
        w = np.where(r_sum > 0, w * (unseen_f[:, None] / np.maximum(r_sum, 1e-12)), 0.0)
        c_sum = w.sum(axis=0, keepdims=True)
        w = np.where(c_sum > 0, w * (quotas_f[None, :] / np.maximum(c_sum, 1e-12)), 0.0)

    active_cards = [
        (c, int(unseen[c]), float(w[c, 0]), float(w[c, 1]), float(w[c, 2]))
        for c in _POWER_SORTED_CARDS_BY_LEVEL[cur_rank]
        if unseen[c] > 0
    ]

    q0_init = int(quotas_init[0])
    q1_init = int(quotas_init[1])
    q2_init = int(quotas_init[2])
    rand_u = rng.random((num_worlds, int(unseen.sum())))

    worlds = np.zeros((num_worlds, 3, 54), dtype=np.int32)
    for k in range(num_worlds):
        r0, r1, r2 = q0_init, q1_init, q2_init
        u_row = rand_u[k]
        u_i = 0
        wk = worlds[k]
        for c, n_copies, w0, w1, w2 in active_cards:
            for _ in range(n_copies):
                p0 = w0 * r0 if r0 > 0 else 0.0
                p1 = w1 * r1 if r1 > 0 else 0.0
                p2 = w2 * r2 if r2 > 0 else 0.0
                tot = p0 + p1 + p2
                if tot <= 0.0:
                    p0 = 1.0 if r0 > 0 else 0.0
                    p1 = 1.0 if r1 > 0 else 0.0
                    p2 = 1.0 if r2 > 0 else 0.0
                    tot = p0 + p1 + p2
                u = float(u_row[u_i]) * tot
                u_i += 1
                if u < p0 and r0 > 0:
                    s = 0
                    r0 -= 1
                elif u < p0 + p1 and r1 > 0:
                    s = 1
                    r1 -= 1
                elif r2 > 0:
                    s = 2
                    r2 -= 1
                elif r0 > 0:
                    s = 0
                    r0 -= 1
                else:
                    s = 1
                    r1 -= 1
                wk[s, c] += 1
    return worlds


# ---------------------------------------------------------------------------
# Ultra-fast exact single-deal search simulator
# ---------------------------------------------------------------------------


class _WorldPlayableCache:
    """Shared lazy per-world playable-action cache across all M root candidates."""

    __slots__ = ("cur_rank", "init_hands", "cached")

    def __init__(
        self,
        cur_rank: int,
        init_hands: list[np.ndarray],
        self_pid: int,
        self_playable: dict[str, list[tuple[list[Any], int]]],
    ) -> None:
        self.cur_rank = cur_rank
        self.init_hands = init_hands
        self.cached: list[dict[str, list[tuple[list[Any], int]]] | None] = [
            None,
            None,
            None,
            None,
        ]
        self.cached[self_pid] = self_playable

    def get_for_seat(self, seat: int) -> dict[str, list[tuple[list[Any], int]]]:
        p = self.cached[seat]
        if p is None:
            p = playable_actions_from_counts(self.init_hands[seat], self.cur_rank)
            self.cached[seat] = p
        return p


class FastSearchGame:
    """Zero-bloat, 100% rule-exact single-deal Guandan simulator for System-2 rollouts.

    Eliminates:
    - Wasted next-deal creation / judger rebuild in GuandanGame.rank_update
    - O(|A|) Counter allocations in GuandanJudger.calc_playable_actions (uses 108-bit masks)
    - Card object lists, RandomState allocations, and unused round.public dict rebuilds
    """

    __slots__ = (
        "cur_rank",
        "rank_list",
        "play_team",
        "hands_cnt",
        "hand_masks",
        "hand_lens",
        "world_cache",
        "playable",
        "greater_pid",
        "greater_act",
        "pub_greater_pid",
        "pub_greater_act",
        "out_flag",
        "real_out",
        "result",
        "pub_finished",
        "consec_pass",
        "current_player",
        "deal_over",
        "winner_team",
    )

    def __init__(
        self,
        cur_rank: int,
        rank_list: tuple[int, int],
        play_team: int,
        hands_cnt: list[np.ndarray],
        hand_masks: list[int],
        hand_lens: list[int],
        world_cache: _WorldPlayableCache,
        playable: list[dict[str, list[tuple[list[Any], int]]] | None],
        greater_pid: int,
        greater_act: list[Any],
        pub_greater_pid: int,
        pub_greater_act: list[Any],
        out_flag: list[bool],
        real_out: list[bool],
        result: list[int],
        pub_finished: list[int],
        consec_pass: int,
        current_player: int,
    ) -> None:
        self.cur_rank = cur_rank
        self.rank_list = rank_list
        self.play_team = play_team
        self.hands_cnt = hands_cnt
        self.hand_masks = hand_masks
        self.hand_lens = hand_lens
        self.world_cache = world_cache
        self.playable = playable
        self.greater_pid = greater_pid
        self.greater_act = greater_act
        self.pub_greater_pid = pub_greater_pid
        self.pub_greater_act = pub_greater_act
        self.out_flag = out_flag
        self.real_out = real_out
        self.result = result
        self.pub_finished = pub_finished
        self.consec_pass = consec_pass
        self.current_player = current_player
        self.deal_over = False
        self.winner_team = -1

    @classmethod
    def from_live_game(
        cls,
        src_game: Any,
        self_pid: int,
        self_hand_54: np.ndarray,
        world_hands_54: np.ndarray,
        self_playable_grouped: dict[str, list[tuple[list[Any], int]]],
        consec_pass: int,
    ) -> FastSearchGame:
        rnd = src_game.round
        cur_rank = int(src_game.cur_rank)
        rank_list = (int(rnd.rank_list[0]), int(rnd.rank_list[1]))
        play_team = int(rnd.play_team)

        hands_cnt: list[np.ndarray] = []
        hand_masks: list[int] = []
        hand_lens: list[int] = []
        for i in range(4):
            if i == self_pid:
                arr = np.rint(self_hand_54).astype(np.int32, copy=True)
            else:
                rel = (i - self_pid) & 3
                arr = np.asarray(world_hands_54[rel - 1], dtype=np.int32).copy()
            hands_cnt.append(arr)
            hand_masks.append(hand_counts_to_mask(arr))
            hand_lens.append(int(arr.sum()))

        world_cache = _WorldPlayableCache(cur_rank, hands_cnt, self_pid, self_playable_grouped)
        playable: list[dict[str, list[tuple[list[Any], int]]] | None] = [
            None,
            None,
            None,
            None,
        ]
        playable[self_pid] = self_playable_grouped

        gp = rnd.greater_player
        greater_pid = int(gp.player_id) if gp is not None else -1
        greater_act = gp.played_action if (gp is not None and gp.played_action) else []
        pub_greater_pid = int(rnd.public["greaterPos"])
        pub_greater_act = rnd.public["greaterAction"]
        out_flag = [bool(x) for x in rnd.out_flag]
        real_out = [bool(src_game.players[i].real_out) for i in range(4)]
        result = [int(x) for x in rnd.result[: rnd.win_count]]
        pub_finished = [int(x) for x in rnd.public["finished_players"]]

        return cls(
            cur_rank=cur_rank,
            rank_list=rank_list,
            play_team=play_team,
            hands_cnt=hands_cnt,
            hand_masks=hand_masks,
            hand_lens=hand_lens,
            world_cache=world_cache,
            playable=playable,
            greater_pid=greater_pid,
            greater_act=greater_act,
            pub_greater_pid=pub_greater_pid,
            pub_greater_act=pub_greater_act,
            out_flag=out_flag,
            real_out=real_out,
            result=result,
            pub_finished=pub_finished,
            consec_pass=consec_pass,
            current_player=int(rnd.current_player),
        )

    def clone(self) -> FastSearchGame:
        """Ultra-cheap branch clone (copy-on-write for hands_cnt and playable dicts)."""
        return FastSearchGame(
            cur_rank=self.cur_rank,
            rank_list=self.rank_list,
            play_team=self.play_team,
            hands_cnt=[a.copy() for a in self.hands_cnt],
            hand_masks=list(self.hand_masks),
            hand_lens=list(self.hand_lens),
            world_cache=self.world_cache,
            # Shallow reference to dict; replaced on play for that seat only!
            playable=list(self.playable),
            greater_pid=self.greater_pid,
            greater_act=self.greater_act,
            pub_greater_pid=self.pub_greater_pid,
            pub_greater_act=self.pub_greater_act,
            out_flag=list(self.out_flag),
            real_out=list(self.real_out),
            result=list(self.result),
            pub_finished=list(self.pub_finished),
            consec_pass=self.consec_pass,
            current_player=self.current_player,
        )

    def _ensure_playable(self, pid: int) -> dict[str, list[tuple[list[Any], int]]]:
        p = self.playable[pid]
        if p is None:
            p = self.world_cache.get_for_seat(pid)
            self.playable[pid] = p
        return p

    def legal_actions(self, pid: int | None = None) -> list[list[Any]]:
        if self.deal_over:
            return []
        if pid is None:
            pid = self.current_player
        if self.hand_lens[pid] == 0:
            return []
        p_dict = self._ensure_playable(pid)
        if self.greater_pid < 0 or self.greater_pid == pid:
            out: list[list[Any]] = []
            for ct in _COMBO_ORDER:
                lst = p_dict[ct]
                if lst:
                    out.extend(a for a, _ in lst)
            return out
        return get_gt_actions_fast(self.cur_rank, self.greater_act, p_dict)

    def build_obs_state(self, pid: int, actions: list[list[Any]]) -> dict[str, Any]:
        """Minimal state dict containing every field read by encode_observation."""
        return {
            "self": pid,
            "rank_list": self.rank_list,
            "play_team": self.play_team,
            "greaterPos": self.pub_greater_pid,
            "greaterAction": self.pub_greater_act,
            "num_cards_left": self.hand_lens,
            "finished_players": self.pub_finished,
            "actions": actions,
        }

    def oracle_hands(self, obs_pid: int) -> np.ndarray:
        """O(1) (3, 54) float32 oracle tensor for [next_opp, partner, prev_opp]."""
        oracle = np.empty((3, 54), dtype=np.float32)
        h = self.hands_cnt
        oracle[0] = h[(obs_pid + 1) & 3]
        oracle[1] = h[(obs_pid + 2) & 3]
        oracle[2] = h[(obs_pid + 3) & 3]
        oracle *= 0.5
        return oracle

    def step(self, action: list[Any]) -> None:
        """Advance one ply matching GuandanGame.step + GuandanRound.proceed_round exactly."""
        pid = self.current_player

        if action and self.hand_lens[pid] == 0:
            action = []

        if action:
            act_type = action[0]
            self.pub_finished = list(self.result)
            if (
                self.greater_pid >= 0
                and self.out_flag[self.greater_pid]
                and not self.real_out[self.greater_pid]
                and act_type != "PASS"
            ):
                self.real_out[self.greater_pid] = True

            if act_type != "PASS":
                cards = action[2]
                cnt = self.hands_cnt[pid]
                hmask = self.hand_masks[pid]
                c2i = CARD_STR_TO_IDX
                b1 = _BIT1
                for c_str in cards:
                    c_idx = c2i[c_str]
                    nv = int(cnt[c_idx]) - 1
                    cnt[c_idx] = nv
                    bit1 = b1[c_idx]
                    if nv == 1:
                        hmask &= ~(bit1 << 1)
                    else:
                        hmask &= ~(bit1 | (bit1 << 1))
                self.hand_masks[pid] = hmask
                self.hand_lens[pid] -= len(cards)
                self.greater_pid = pid
                self.greater_act = action
                self.pub_greater_pid = pid
                self.pub_greater_act = action
                self.consec_pass = 0

                if self.hand_lens[pid] == 0 and pid not in self.result:
                    self.result.append(pid)
                    wc = len(self.result)
                    if wc == 2 and ((self.result[0] + self.result[1]) & 1) == 0:
                        for p in range(4):
                            if p not in self.result:
                                self.result.append(p)
                        self.deal_over = True
                        self.winner_team = self.result[0] & 1
                        return
                    if wc == 3:
                        for p in range(4):
                            if p not in self.result:
                                self.result.append(p)
                                break
                        self.deal_over = True
                        self.winner_team = self.result[0] & 1
                        return

                # Filter playable actions for `pid` via O(1) 108-bit bitmask test!
                if self.hand_lens[pid] == 0:
                    self.playable[pid] = {ct: [] for ct in _COMBO_ORDER}
                elif self.playable[pid] is not None:
                    old_dict = self.playable[pid]
                    self.playable[pid] = {
                        ct: [pair for pair in lst if (pair[1] & hmask) == pair[1]]
                        for ct, lst in old_dict.items()
                    }
            else:
                self.pub_greater_pid = self.greater_pid
                self.pub_greater_act = self.greater_act
                self.consec_pass += 1

        # Wind-follow (接风) check
        if self.hand_lens[pid] == 0 and not self.real_out[pid]:
            if not self.out_flag[pid]:
                self.out_flag[pid] = True
            else:
                self.real_out[pid] = True
                self.greater_pid = -1
                self.greater_act = []
                self.current_player = (pid + 2) & 3
                return

        next_id = (pid + 1) & 3
        while next_id in self.result and self.real_out[next_id]:
            next_id = (next_id + 1) & 3
        self.current_player = next_id


def _terminal_reward_for_team(
    finish: list[int], winner_team: int, my_team: int, declarer_team: int, declarer_rank: int
) -> float:
    if (finish[0] + finish[1]) % 2 == 0:
        gain = 3
    elif (finish[0] + finish[2]) % 2 == 0:
        gain = 2
    else:
        gain = 1
    failed_a = (declarer_rank >= 12) and (winner_team == declarer_team) and (gain == 1)
    r = 0.15 if failed_a else (gain / 3.0)
    return r if winner_team == my_team else -r


def _select_actions_from_scores(
    lp_np: np.ndarray,
    act_lens: list[int],
    is_opp: list[bool],
    opp_temp: float,
    opp_top_k: int,
    rng: np.random.Generator,
) -> list[int]:
    out_idx: list[int] = []
    off = 0
    for i, n_a in enumerate(act_lens):
        sub_lp = lp_np[off : off + n_a]
        off += n_a
        if n_a <= 1:
            out_idx.append(0)
        elif is_opp[i] and opp_temp > 0.0:
            k = opp_top_k if opp_top_k < n_a else n_a
            top_k = np.argpartition(sub_lp, -k)[-k:]
            vals = sub_lp[top_k] / opp_temp
            vals = vals - vals.max()
            p = np.exp(vals)
            p /= p.sum()
            out_idx.append(int(top_k[int(rng.choice(k, p=p))]))
        else:
            out_idx.append(int(np.argmax(sub_lp)))
    return out_idx


def belief_is_search_with_backend(
    backend: SearchInferenceBackend,
    game: Any,
    state: dict[str, Any],
    tracker: HistoryTracker,
    cfg: SearchConfig,
    rng: np.random.Generator,
) -> int:
    """Zero-torch Belief-Guided Imperfect-Information Search using any inference backend."""
    actions = state["actions"]
    A = len(actions)
    if A <= 1:
        return 0

    self_pid = int(state["self"])
    my_team = self_pid & 1
    cur_rank = int(state["rank_list"][state["play_team"]])
    declarer_team = int(game.round.play_team)
    declarer_rank = int(game.team1_rank if declarer_team == 1 else game.team0_rank)

    hand_cnt = card_objs_to_counts(game.players[self_pid].current_hand)
    enc_root = encode_observation(state, tracker, my_hand_counts=hand_cnt)

    # 1. Root blueprint forward pass + belief prediction
    blended_probs, blended_lp_np, belief_probs = backend.root_policy_and_belief(
        enc_root, cfg.q_blend
    )
    top1_idx = int(np.argmax(blended_probs))
    if blended_probs[top1_idx] >= cfg.skip_prob_thresh:
        return top1_idx

    # 2. Candidate pruning: top-M by blended policy + PASS (if legal) + best Bomb/SF
    order = np.argsort(-blended_probs)
    cand_set: list[int] = list(order[: min(cfg.top_m, A)].tolist())
    for idx_a, act in enumerate(actions):
        if act[0] == "PASS" and idx_a not in cand_set:
            cand_set.append(idx_a)
            break
    best_bomb = -1
    best_bomb_p = -1.0
    for idx_a, act in enumerate(actions):
        if act[0] in ("Bomb", "StraightFlush") and blended_probs[idx_a] > best_bomb_p:
            best_bomb_p = float(blended_probs[idx_a])
            best_bomb = idx_a
    if best_bomb >= 0 and best_bomb not in cand_set:
        cand_set.append(best_bomb)

    # 3. Sample K consistent hidden-card worlds
    unseen_int = np.rint(enc_root["unseen_other"]).astype(np.int32)
    total_unseen = int(unseen_int.sum())
    num_left = state["num_cards_left"]
    seat_counts = (
        int(num_left[(self_pid + 1) & 3]),
        int(num_left[(self_pid + 2) & 3]),
        int(num_left[(self_pid + 3) & 3]),
    )
    if total_unseen == 0 or sum(seat_counts) != total_unseen:
        return top1_idx

    is_endgame = total_unseen <= cfg.endgame_unseen_thresh
    K = cfg.endgame_worlds if is_endgame else cfg.num_worlds
    depth = cfg.endgame_depth if is_endgame else cfg.depth
    worlds = sample_consistent_worlds(
        belief_probs, unseen_int, seat_counts, cur_rank, K, rng, cfg.sinkhorn_iters
    )

    # Compute root consec_pass once & reuse live self playable_actions with 108-bit masks
    root_consec_pass = 0
    for _, tr_act in reversed(state.get("trace", [])):
        if tr_act[0] == "PASS":
            root_consec_pass += 1
        else:
            break
    self_playable_grouped = group_playable_actions_with_masks(
        game.judger.playable_actions[self_pid]
    )

    # Instantiate K lightweight base world games (lazy per-seat playable cache!)
    base_games = [
        FastSearchGame.from_live_game(
            src_game=game,
            self_pid=self_pid,
            self_hand_54=hand_cnt,
            world_hands_54=worlds[k],
            self_playable_grouped=self_playable_grouped,
            consec_pass=root_consec_pass,
        )
        for k in range(K)
    ]

    # 4. Expand M candidates x K worlds = M*K branches
    # Track exact history signature IDs so identical histories skip duplicate Transformer runs!
    branches: list[dict[str, Any]] = []
    for m_i, act_idx in enumerate(cand_set):
        root_act = actions[act_idx]
        is_lead_root = (
            base_games[0].greater_pid < 0 or base_games[0].greater_pid == self_pid
        )
        is_out_root = (
            root_act[0] != "PASS" and len(root_act[2]) == base_games[0].hand_lens[self_pid]
        )
        # Pre-build post-root HistoryTracker ONCE per candidate m (identical across all K worlds!)
        cand_tracker = tracker.clone()
        cand_tracker.record_ply(self_pid, root_act, cur_rank, is_lead_root, is_out_root)
        cand_sig = (m_i,)

        for k in range(K):
            wg = base_games[k].clone()
            wg.step(root_act)
            br = {
                "m": m_i,
                "game": wg,
                "tracker": cand_tracker.clone(),
                "sig": cand_sig,
                "done": False,
                "val": 0.0,
            }
            if wg.deal_over:
                br["done"] = True
                br["val"] = _terminal_reward_for_team(
                    wg.result, wg.winner_team, my_team, declarer_team, declarer_rank
                )
            branches.append(br)

    # 5. Batched zero-cheating local-policy rollouts for depth - 1 plies
    def _advance_empty(br: dict[str, Any]) -> None:
        wg: FastSearchGame = br["game"]
        while not br["done"]:
            if wg.hand_lens[wg.current_player] > 0:
                return
            wg.step([])
            if wg.deal_over:
                br["done"] = True
                br["val"] = _terminal_reward_for_team(
                    wg.result, wg.winner_team, my_team, declarer_team, declarer_rank
                )

    for _ply in range(max(0, depth - 1)):
        active_items: list[dict[str, Any]] = []
        active_brs: list[dict[str, Any]] = []
        active_acts: list[list[Any]] = []
        active_is_opp: list[bool] = []
        unique_hists: list[tuple[np.ndarray, np.ndarray]] = []
        hist_group_idx: list[int] = []
        hist_key_to_id: dict[tuple[Any, int], int] = {}

        for br in branches:
            if br["done"]:
                continue
            _advance_empty(br)
            if br["done"]:
                continue
            wg: FastSearchGame = br["game"]
            p_turn = wg.current_player
            acts_list = wg.legal_actions(p_turn)
            if len(acts_list) == 1:
                act = acts_list[0]
                is_lead = wg.greater_pid < 0 or wg.greater_pid == p_turn
                is_out = act[0] != "PASS" and len(act[2]) == wg.hand_lens[p_turn]
                br["tracker"].record_ply(p_turn, act, cur_rank, is_lead, is_out)
                br["sig"] = (
                    br["sig"],
                    p_turn,
                    act[0],
                    act[1],
                    () if act[0] == "PASS" else tuple(act[2]),
                )
                wg.step(act)
                if wg.deal_over:
                    br["done"] = True
                    br["val"] = _terminal_reward_for_team(
                        wg.result, wg.winner_team, my_team, declarer_team, declarer_rank
                    )
                continue

            hkey = (br["sig"], p_turn)
            gid = hist_key_to_id.get(hkey, -1)
            obs_state = wg.build_obs_state(p_turn, acts_list)
            hc_turn = wg.hands_cnt[p_turn].astype(np.float32)
            if gid < 0:
                enc_turn = encode_observation(
                    obs_state,
                    br["tracker"],
                    my_hand_counts=hc_turn,
                    consec_pass=wg.consec_pass,
                    skip_history=False,
                )
                gid = len(unique_hists)
                hist_key_to_id[hkey] = gid
                unique_hists.append((enc_turn["hist_disc"], enc_turn["hist_cont"]))
            else:
                enc_turn = encode_observation(
                    obs_state,
                    br["tracker"],
                    my_hand_counts=hc_turn,
                    consec_pass=wg.consec_pass,
                    skip_history=True,
                )

            hist_group_idx.append(gid)
            active_items.append(enc_turn)
            active_brs.append(br)
            active_acts.append(acts_list)
            active_is_opp.append((p_turn & 1) != my_team)

        if active_items:
            scores_np, act_lens = backend.rollout_policy_scores(
                active_items, unique_hists, hist_group_idx, cfg.q_blend
            )
            chosen_indices = _select_actions_from_scores(
                scores_np, act_lens, active_is_opp, cfg.opp_temp, cfg.opp_top_k, rng
            )
            for br, acts_list, c_idx in zip(active_brs, active_acts, chosen_indices):
                wg = br["game"]
                p_turn = wg.current_player
                act = acts_list[c_idx]
                is_lead = wg.greater_pid < 0 or wg.greater_pid == p_turn
                is_out = act[0] != "PASS" and len(act[2]) == wg.hand_lens[p_turn]
                br["tracker"].record_ply(p_turn, act, cur_rank, is_lead, is_out)
                br["sig"] = (
                    br["sig"],
                    p_turn,
                    act[0],
                    act[1],
                    () if act[0] == "PASS" else tuple(act[2]),
                )
                wg.step(act)
                if wg.deal_over:
                    br["done"] = True
                    br["val"] = _terminal_reward_for_team(
                        wg.result, wg.winner_team, my_team, declarer_team, declarer_rank
                    )

        if all(br["done"] for br in branches):
            break

    # 6. Evaluate remaining non-terminal leaves via On-Policy Oracle Critic from active obs_pid
    leaf_items: list[dict[str, Any]] = []
    leaf_brs: list[dict[str, Any]] = []
    leaf_unique_hists: list[tuple[np.ndarray, np.ndarray]] = []
    leaf_hist_group_idx: list[int] = []
    leaf_hist_map: dict[tuple[Any, int], int] = {}

    for br in branches:
        if br["done"]:
            continue
        _advance_empty(br)
        if br["done"]:
            continue
        wg = br["game"]
        obs_pid = wg.current_player
        hkey = (br["sig"], obs_pid)
        gid = leaf_hist_map.get(hkey, -1)
        obs_state = wg.build_obs_state(obs_pid, [])
        hc_obs = wg.hands_cnt[obs_pid].astype(np.float32)
        if gid < 0:
            enc_obs = encode_observation(
                obs_state,
                br["tracker"],
                my_hand_counts=hc_obs,
                consec_pass=wg.consec_pass,
                skip_actions=True,
                skip_history=False,
            )
            gid = len(leaf_unique_hists)
            leaf_hist_map[hkey] = gid
            leaf_unique_hists.append((enc_obs["hist_disc"], enc_obs["hist_cont"]))
        else:
            enc_obs = encode_observation(
                obs_state,
                br["tracker"],
                my_hand_counts=hc_obs,
                consec_pass=wg.consec_pass,
                skip_actions=True,
                skip_history=True,
            )
        enc_obs["oracle_cards"] = wg.oracle_hands(obs_pid)
        br["leaf_sign"] = 1.0 if (obs_pid & 1) == my_team else -1.0
        leaf_hist_group_idx.append(gid)
        leaf_items.append(enc_obs)
        leaf_brs.append(br)

    if leaf_items:
        leaf_vals = backend.eval_oracle_leaves(
            leaf_items, leaf_unique_hists, leaf_hist_group_idx
        )
        for br, val in zip(leaf_brs, leaf_vals):
            br["val"] = float(val) * br["leaf_sign"]

    # 7. Aggregate Q_search across worlds + small prior tie-breaker
    sums = np.zeros(len(cand_set), dtype=np.float64)
    for br in branches:
        sums[br["m"]] += br["val"]
    q_mean = sums / K
    scores = [
        q_mean[m_i] + cfg.prior_weight * float(blended_lp_np[act_idx])
        for m_i, act_idx in enumerate(cand_set)
    ]
    best_m = int(np.argmax(scores))
    return cand_set[best_m]

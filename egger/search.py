"""Zero-cheating Belief-Guided Imperfect-Information Search (System-2) for EggerZero."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from guandan_rlcard.game.card_utils import card_from_str
from guandan_rlcard.game.game import GuandanGame
from guandan_rlcard.game.judger import GuandanJudger
from guandan_rlcard.game.player import GuandanPlayer
from guandan_rlcard.game.round import GuandanRound

from egger.encoding import (
    HIST_CONT_DIM,
    HIST_DISC_DIM,
    IDX_TO_CARD_STR,
    HistoryTracker,
)
from egger.model import EggerZeroNet, segmented_log_softmax
from egger.search_core import (
    FastSearchGame,
    SearchConfig,
    SearchInferenceBackend,
    action_cards_to_mask,
    belief_is_search_with_backend,
    get_gt_actions_fast,
    group_playable_actions_with_masks,
    hand_counts_to_mask,
    playable_actions_from_counts,
    sample_consistent_worlds,
)

# Precomputed prototype Card objects sorted by natural_card_cmp (kept for clone_game_with_world compat)
_CARD_PROTOS = [card_from_str(c) for c in IDX_TO_CARD_STR]
_NAT_SORTED_INDICES = [s * 13 + r for r in range(13) for s in range(4)] + [52, 53]


def _hand_54_to_sorted_cards(hand_54: np.ndarray) -> list[Any]:
    cards: list[Any] = []
    for idx in _NAT_SORTED_INDICES:
        cnt = int(hand_54[idx])
        if cnt > 0:
            proto = _CARD_PROTOS[idx]
            for _ in range(cnt):
                cards.append(proto)
    return cards


class _SearchPlayer(GuandanPlayer):
    """Plain GuandanPlayer that records deal finish inside on_episode_end."""

    def __init__(self, player_id: int, np_random: np.random.RandomState, holder: list[Any]) -> None:
        super().__init__(player_id, np_random)
        self._holder = holder

    def tribute_act(self, actionLists, rank):
        act = actionLists[0]
        self.execute_tribute(act)
        return act

    def back_act(self, actionLists, rank, tribute_result):
        act = actionLists[0]
        self.execute_back(act)
        return act

    def on_episode_end(self, deal_summary, winner_team):
        if self.player_id == 0:
            self._holder.append((deal_summary, int(winner_team)))


def _copy_round(src_round: GuandanRound, new_players: list[_SearchPlayer]) -> GuandanRound:
    r = GuandanRound.__new__(GuandanRound)
    r.np_random = src_round.np_random
    r.players = new_players
    r.dealer = src_round.dealer
    r.game_over = src_round.game_over
    r.episode_over = src_round.episode_over
    r.first_game = src_round.first_game
    r.team0_rank = src_round.team0_rank
    r.team1_rank = src_round.team1_rank
    r.play_team = src_round.play_team
    r.rank_list = list(src_round.rank_list)
    r.cur_rank = src_round.cur_rank
    r.result = list(src_round.result)
    r.win_count = src_round.win_count
    r.out_flag = list(src_round.out_flag)
    r.pass_num = list(src_round.pass_num)
    r.my_pass_num = list(src_round.my_pass_num)
    r.current_player = src_round.current_player
    r.greater_player = (
        new_players[src_round.greater_player.player_id]
        if src_round.greater_player is not None
        else None
    )
    r.global_turn_count = src_round.global_turn_count
    r.turn_winner = src_round.turn_winner
    r.last_non_pass_player = src_round.last_non_pass_player
    r.trace = list(src_round.trace)
    r.last_trick_plays = list(src_round.last_trick_plays)
    r.last_trick_winner = src_round.last_trick_winner
    r.deck_str = src_round.deck_str
    r.remain_cards = {k: list(v) for k, v in src_round.remain_cards.items()}
    r.played_cards = [arr.copy() for arr in src_round.played_cards]

    pub = src_round.public
    r.public = {
        "deck": pub["deck"],
        "play_team": pub["play_team"],
        "trace": r.trace,
        "rank_list": r.rank_list,
        "played_cards": {k: list(v) for k, v in pub["played_cards"].items()},
        "greaterPos": pub["greaterPos"],
        "greaterAction": pub["greaterAction"],
        "remain_cards": r.remain_cards,
        "pass_num": r.pass_num,
        "my_pass_num": r.my_pass_num,
        "played_actions": [
            {ct: list(ranks) for ct, ranks in d.items()} for d in pub["played_actions"]
        ],
        "last_trick_plays": r.last_trick_plays,
        "last_trick_winner": r.last_trick_winner,
        "bomb_history": list(pub["bomb_history"]),
        "last_actions": dict(pub["last_actions"]),
        "rank_card": pub["rank_card"],
        "finished_players": list(pub["finished_players"]),
        "recent_plays": dict(pub["recent_plays"]),
        "jiefeng_status": {
            "out_flags": list(pub["jiefeng_status"]["out_flags"]),
            "real_out": list(pub["jiefeng_status"]["real_out"]),
        },
    }
    return r


def clone_game_with_world(
    src_game: GuandanGame,
    self_pid: int,
    world_hands_54: np.ndarray,
    recompute_other_actions: bool = True,
) -> tuple[GuandanGame, list[Any]]:
    """Build a lightweight, decoupled GuandanGame clone with sampled hidden hands."""
    holder: list[Any] = []
    g = GuandanGame()
    g.perfect_info = False
    g.np_random = np.random.RandomState(0)
    g.team0_rank = src_game.team0_rank
    g.team1_rank = src_game.team1_rank
    g.cur_rank = src_game.cur_rank
    g.game_count = src_game.game_count
    g.gwin = list(src_game.gwin)
    g.winner_team = src_game.winner_team

    players: list[_SearchPlayer] = []
    for i in range(4):
        sp = src_game.players[i]
        p = _SearchPlayer(i, np.random.RandomState(i), holder)
        p.teamid = i & 1
        p.real_out = sp.real_out
        p.played_action = sp.played_action
        if i == self_pid:
            p.set_current_hand(list(sp.current_hand))
        else:
            rel = (i - self_pid) & 3
            p.set_current_hand(_hand_54_to_sorted_cards(world_hands_54[rel - 1]))
        players.append(p)

    g.players = players
    g.played_cards = [arr.copy() for arr in src_game.played_cards]
    g.round = _copy_round(src_game.round, players)

    judger = GuandanJudger.__new__(GuandanJudger)
    judger.playable_actions = [[] for _ in range(4)]
    for i in range(4):
        if i == self_pid or not recompute_other_actions:
            judger.playable_actions[i] = list(src_game.judger.playable_actions[i])
        else:
            judger.playable_actions[i] = GuandanJudger.playable_actions_from_hand(
                players[i].current_hand, g.cur_rank
            )
    g.judger = judger
    g.state = g.get_state(g.round.current_player)
    return g, holder


# ---------------------------------------------------------------------------
# Fast local PyTorch inference backend for System-2 search
# ---------------------------------------------------------------------------


def _pack_unique_histories(
    unique_hists: list[tuple[np.ndarray, np.ndarray]],
    device: torch.device,
    f_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    U = len(unique_hists)
    lens = [int(h[0].shape[0]) for h in unique_hists]
    max_l = max(lens) if lens else 0
    hd = np.zeros((U, max_l, HIST_DISC_DIM), dtype=np.int16)
    hc = np.zeros((U, max_l, HIST_CONT_DIM), dtype=np.float32)
    for i, (d_arr, c_arr) in enumerate(unique_hists):
        li = lens[i]
        if li > 0:
            hd[i, :li] = d_arr
            hc[i, :li] = c_arr
    hd_t = torch.from_numpy(hd).to(device=device, non_blocking=True)
    hc_t = torch.from_numpy(hc).to(device=device, dtype=f_dtype, non_blocking=True)
    hl_t = torch.tensor(lens, dtype=torch.long, device=device)
    return hd_t, hc_t, hl_t


class LocalTorchBackend:
    """In-process GPU/CPU inference backend supporting pre-cast BF16 weights & history dedup."""

    def __init__(
        self,
        model: EggerZeroNet,
        device: torch.device,
        use_bf16: bool = True,
    ) -> None:
        self.model = model
        self.device = device
        self.use_bf16 = use_bf16
        self.bf16_w = bool(getattr(model, "_bf16_weights", False))
        self.f_dtype = torch.bfloat16 if self.bf16_w else torch.float32
        self.use_autocast = (not self.bf16_w) and use_bf16 and (device.type == "cuda")

    @torch.inference_mode()
    def root_policy_and_belief(
        self,
        enc_root: dict[str, Any],
        q_blend: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        dev = self.device
        fd = self.f_dtype
        A = int(enc_root["action_feats"].shape[0])
        cp = torch.from_numpy(enc_root["card_planes"]).unsqueeze(0).to(
            device=dev, dtype=fd, non_blocking=True
        )
        gf = torch.from_numpy(enc_root["global_feat"]).unsqueeze(0).to(
            device=dev, dtype=fd, non_blocking=True
        )
        hd = torch.from_numpy(enc_root["hist_disc"]).unsqueeze(0).to(
            device=dev, non_blocking=True
        )
        hc = torch.from_numpy(enc_root["hist_cont"]).unsqueeze(0).to(
            device=dev, dtype=fd, non_blocking=True
        )
        hl = torch.tensor([enc_root["hist_disc"].shape[0]], dtype=torch.long, device=dev)
        af = torch.from_numpy(enc_root["action_feats"]).to(
            device=dev, dtype=fd, non_blocking=True
        )
        b_idx = torch.zeros(A, dtype=torch.long, device=dev)

        if self.use_autocast:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                st_out = self.model.encode_local_state(cp, gf, hd, hc, hl)
                logits, q_vals = self.model.score_actions(
                    st_out["state_ctx"], st_out["per_card_ctx"], af, b_idx, max_actions=A
                )
                seat_alive_mask = gf[:, 43:46] > 0.0
                belief_logits, _ = self.model.predict_belief(
                    st_out["state_ctx"], st_out["per_card_ctx"], seat_alive_mask=seat_alive_mask
                )
                p_nll, p_cnt = self.model.compute_partner_ntp_nll(hd, hc, hl)
        else:
            st_out = self.model.encode_local_state(cp, gf, hd, hc, hl)
            logits, q_vals = self.model.score_actions(
                st_out["state_ctx"], st_out["per_card_ctx"], af, b_idx, max_actions=A
            )
            seat_alive_mask = gf[:, 43:46] > 0.0
            belief_logits, _ = self.model.predict_belief(
                st_out["state_ctx"], st_out["per_card_ctx"], seat_alive_mask=seat_alive_mask
            )
            p_nll, p_cnt = self.model.compute_partner_ntp_nll(hd, hc, hl)

        raw_lp = F.log_softmax(logits.float(), dim=0)
        if q_blend > 0.0:
            blended_lp = F.log_softmax(raw_lp + q_blend * q_vals.float(), dim=0)
        else:
            blended_lp = raw_lp
        blended_probs = torch.exp(blended_lp).cpu().numpy()
        blended_lp_np = blended_lp.cpu().numpy()
        belief_probs = F.softmax(belief_logits[0].float(), dim=-1).cpu().numpy()
        p_ntp = (float(p_nll[0].item()), int(p_cnt[0].item()))
        return blended_probs, blended_lp_np, belief_probs, p_ntp

    @torch.inference_mode()
    def rollout_policy_scores(
        self,
        items: list[dict[str, Any]],
        unique_hists: list[tuple[np.ndarray, np.ndarray]],
        hist_group_idx: list[int],
        q_blend: float,
    ) -> tuple[np.ndarray, list[int]]:
        dev = self.device
        fd = self.f_dtype
        B = len(items)
        cp = torch.from_numpy(np.stack([x["card_planes"] for x in items])).to(
            device=dev, dtype=fd, non_blocking=True
        )
        gf = torch.from_numpy(np.stack([x["global_feat"] for x in items])).to(
            device=dev, dtype=fd, non_blocking=True
        )
        hd_t, hc_t, hl_t = _pack_unique_histories(unique_hists, dev, fd)
        hg_t = (
            torch.tensor(hist_group_idx, dtype=torch.long, device=dev)
            if len(unique_hists) != B
            else None
        )

        act_list = [x["action_feats"] for x in items]
        act_lens = [int(a.shape[0]) for a in act_list]
        max_a = max(act_lens) if act_lens else 1
        af_t = torch.from_numpy(np.concatenate(act_list, axis=0)).to(
            device=dev, dtype=fd, non_blocking=True
        )
        offsets_np = np.zeros(B + 1, dtype=np.int64)
        np.cumsum(act_lens, out=offsets_np[1:])
        offsets_t = torch.from_numpy(offsets_np).to(device=dev, non_blocking=True)
        b_idx = torch.repeat_interleave(
            torch.arange(B, device=dev, dtype=torch.long),
            torch.tensor(act_lens, device=dev, dtype=torch.long),
        )

        if self.use_autocast:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                enc = self.model.encode_local_state(
                    cp, gf, hd_t, hc_t, hl_t, hist_group_idx=hg_t
                )
                logits, q_vals = self.model.score_actions(
                    enc["state_ctx"],
                    enc["per_card_ctx"],
                    af_t,
                    b_idx,
                    offsets=offsets_t,
                    max_actions=max_a,
                )
        else:
            enc = self.model.encode_local_state(
                cp, gf, hd_t, hc_t, hl_t, hist_group_idx=hg_t
            )
            logits, q_vals = self.model.score_actions(
                enc["state_ctx"],
                enc["per_card_ctx"],
                af_t,
                b_idx,
                offsets=offsets_t,
                max_actions=max_a,
            )

        log_probs, _ = segmented_log_softmax(logits, b_idx, B)
        if q_blend > 0.0:
            scores, _ = segmented_log_softmax(log_probs + q_blend * q_vals.float(), b_idx, B)
        else:
            scores = log_probs
        return scores.cpu().numpy(), act_lens

    @torch.inference_mode()
    def eval_oracle_leaves(
        self,
        items: list[dict[str, Any]],
        unique_hists: list[tuple[np.ndarray, np.ndarray]],
        hist_group_idx: list[int],
    ) -> np.ndarray:
        dev = self.device
        fd = self.f_dtype
        B = len(items)
        cp = torch.from_numpy(np.stack([x["card_planes"] for x in items])).to(
            device=dev, dtype=fd, non_blocking=True
        )
        gf = torch.from_numpy(np.stack([x["global_feat"] for x in items])).to(
            device=dev, dtype=fd, non_blocking=True
        )
        oc = torch.from_numpy(np.stack([x["oracle_cards"] for x in items])).to(
            device=dev, dtype=fd, non_blocking=True
        )
        hd_t, hc_t, hl_t = _pack_unique_histories(unique_hists, dev, fd)
        hg_t = (
            torch.tensor(hist_group_idx, dtype=torch.long, device=dev)
            if len(unique_hists) != B
            else None
        )

        if self.use_autocast:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                enc = self.model.encode_local_state(
                    cp, gf, hd_t, hc_t, hl_t, hist_group_idx=hg_t
                )
                _, v_loc, _ = self.model.evaluate_local_value(enc["state_ctx"])
                _, v_ora, _ = self.model.evaluate_oracle(cp, gf, enc["state_ctx"], oc)
        else:
            enc = self.model.encode_local_state(
                cp, gf, hd_t, hc_t, hl_t, hist_group_idx=hg_t
            )
            _, v_loc, _ = self.model.evaluate_local_value(enc["state_ctx"])
            _, v_ora, _ = self.model.evaluate_oracle(cp, gf, enc["state_ctx"], oc)
        return (0.5 * v_ora + 0.5 * v_loc).cpu().numpy()


@torch.inference_mode()
def belief_is_search(
    model: EggerZeroNet,
    game: GuandanGame,
    state: dict[str, Any],
    tracker: HistoryTracker,
    cfg: SearchConfig,
    device: torch.device,
    rng: np.random.Generator,
    use_bf16: bool = True,
) -> int:
    """Select an action using Belief-Guided Imperfect-Information Search."""
    backend = LocalTorchBackend(model=model, device=device, use_bf16=use_bf16)
    return belief_is_search_with_backend(
        backend=backend,
        game=game,
        state=state,
        tracker=tracker,
        cfg=cfg,
        rng=rng,
    )


__all__ = [
    "FastSearchGame",
    "LocalTorchBackend",
    "SearchConfig",
    "SearchInferenceBackend",
    "action_cards_to_mask",
    "belief_is_search",
    "belief_is_search_with_backend",
    "clone_game_with_world",
    "get_gt_actions_fast",
    "group_playable_actions_with_masks",
    "hand_counts_to_mask",
    "playable_actions_from_counts",
    "sample_consistent_worlds",
]

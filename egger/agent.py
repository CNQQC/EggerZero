"""Deployable EggerZeroAgent for rlcard-guandan (System-1 & System-2 IS-Search)."""

from __future__ import annotations

from dataclasses import fields as dataclass_fields
from typing import Any, Optional

import numpy as np
import torch
import torch.nn.functional as F

from guandan_rlcard.constants import CARD_RANK_INDEX
from guandan_rlcard.game.player import GuandanPlayer

from egger.encoding import (
    ACT_DIM,
    CARD_STR_TO_IDX,
    GLOBAL_DIM,
    HistoryTracker,
    NUM_CARD_PLANES,
    NUM_CARDS_KIND,
    analyze_hand_structure,
    card_objs_to_counts,
    cards_strs_to_counts,
    choose_best_tribute_action,
    encode_observation,
)
from egger.model import EggerZeroNet, ModelConfig, expand_state_dict_compat
from egger.search import SearchConfig, belief_is_search


def load_egger_model(
    ckpt_path: str,
    device: str = "cuda",
    use_ema: bool = False,
    bf16_weights: bool = True,
) -> tuple[EggerZeroNet, torch.device]:
    dev = torch.device(device if (device != "cuda" or torch.cuda.is_available()) else "cpu")
    if dev.type == "cuda":
        torch.set_float32_matmul_precision("high")
    ckpt = torch.load(ckpt_path, map_location=dev, weights_only=False)
    mcfg_dict = dict(ckpt.get("model_config", {}))
    valid_keys = {f.name for f in dataclass_fields(ModelConfig)}
    mcfg_clean = {k: v for k, v in mcfg_dict.items() if k in valid_keys}
    # Always build with current v3 input dimensions and expand older v1/v2 weights losslessly
    mcfg_clean["num_card_planes"] = NUM_CARD_PLANES
    mcfg_clean["global_dim"] = GLOBAL_DIM
    mcfg_clean["act_dim"] = ACT_DIM
    mcfg = ModelConfig(**mcfg_clean)
    model = EggerZeroNet(mcfg).to(dev)
    sd = ckpt["ref_state_dict"] if (use_ema and "ref_state_dict" in ckpt) else ckpt["model_state_dict"]
    model.load_state_dict(expand_state_dict_compat(model, sd))
    model.eval()
    if bf16_weights and dev.type == "cuda":
        model.to_inference_bf16()
    return model, dev


class EggerZeroAgent(GuandanPlayer):
    """GuandanPlayer powered by EggerZero (System-1 blueprint or System-2 IS-Search)."""

    name = "EggerZero"

    def __init__(
        self,
        player_id: int,
        np_random: np.random.RandomState,
        model: Optional[EggerZeroNet] = None,
        ckpt_path: Optional[str] = None,
        device: str = "cuda",
        use_search: bool = False,
        search_cfg: Optional[SearchConfig] = None,
        greedy: bool = True,
        use_bf16: bool = True,
        q_blend: float = 0.0,
        use_q_only: bool = False,
        use_ema: bool = False,
    ) -> None:
        super().__init__(player_id, np_random)
        self.use_raw = True
        self.greedy = greedy
        self.use_search = use_search
        self.search_cfg = search_cfg or SearchConfig()
        self.use_bf16 = use_bf16
        self.q_blend = float(q_blend)
        self.use_q_only = bool(use_q_only)

        if model is not None:
            self.model = model
            self.device = next(model.parameters()).device
        elif ckpt_path is not None:
            self.model, self.device = load_egger_model(ckpt_path, device=device, use_ema=use_ema)
        else:
            raise ValueError("Provide either model or ckpt_path to EggerZeroAgent")

        self.tracker = HistoryTracker()
        self.rng = np.random.default_rng(int(np_random.randint(0, 2**31 - 1)))
        self._game_ref: Any = None
        self._cur_rank_hint: int = 0
        self._prev_deal_result: list[int] | None = None

    def attach_game(self, game: Any) -> None:
        self._game_ref = game

    def reset(self) -> None:
        super().reset()

    def on_episode_end(self, deal_summary, winner_team) -> None:
        # Save finish order for public resist/tribute inference, then reset tracker
        res = deal_summary.get("result") if isinstance(deal_summary, dict) else None
        self._prev_deal_result = list(res) if res else None
        self.tracker.reset()

    def tribute_act(self, actionLists, rank):
        cur_rank = CARD_RANK_INDEX[rank]
        self._cur_rank_hint = cur_rank
        if len(actionLists) == 1:
            act = actionLists[0]
        else:
            hand_cnt = cards_strs_to_counts(self.current_hand_str)
            act = choose_best_tribute_action(actionLists, hand_cnt, cur_rank)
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
        self._cur_rank_hint = cur_rank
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

        # Value-guided return tribute: score resulting 27-card hand with v_local_head
        base_hand = cards_strs_to_counts(self.current_hand_str)
        K = len(actionLists)
        planes = np.zeros((K, NUM_CARD_PLANES, NUM_CARDS_KIND), dtype=np.float32)
        gf = np.zeros((K, GLOBAL_DIM), dtype=np.float32)
        wc_idx = 1 * 13 + cur_rank

        # Fill post-tribute state global context (tribute receiver does NOT lead)
        my_team = self.player_id & 1
        if self._game_ref is not None:
            r0 = min(int(self._game_ref.team0_rank), 12)
            r1 = min(int(self._game_ref.team1_rank), 12)
            my_r = r0 if my_team == 0 else r1
            opp_r = r1 if my_team == 0 else r0
            play_team = int(self._game_ref.round.play_team)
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
        gf[:, 42:46] = 1.0  # 27/27 cards each
        gf[:, 63] = 0.0  # tribute receiver never leads ply 0
        gf[:, 68] = 1.0  # no greater action yet

        for i, a in enumerate(actionLists):
            c_idx = CARD_STR_TO_IDX[a[2][0]]
            h = base_hand.copy()
            h[c_idx] = max(0.0, h[c_idx] - 1.0)
            unseen = np.maximum(0.0, 2.0 - h)
            planes[i, 0] = h * 0.5
            planes[i, 1] = (h >= 2.0).astype(np.float32)
            planes[i, 2] = unseen * 0.5
            planes[i, 3] = (unseen >= 2.0).astype(np.float32)
            for s_i in range(4):
                planes[i, 9, s_i * 13 + cur_rank] = 1.0
            planes[i, 10, wc_idx] = 1.0
            known_o = self.tracker.known_cards_for(self.player_id, unseen_other=unseen)
            planes[i, 11:14] = known_o.astype(np.float32) * 0.5
            st = analyze_hand_structure(h, cur_rank)
            gf[i, 81] = h[wc_idx] * 0.5
            gf[i, 82] = unseen[wc_idx] * 0.5
            gf[i, 87] = 1.0  # received_tribute
            gf[i, 88] = float(st[0]) / 12.0
            gf[i, 89] = float(st[1])
            gf[i, 90] = float(st[6]) / 6.0
            gf[i, 93] = float(known_o[0].sum()) * 0.5
            gf[i, 94] = float(known_o[1].sum()) * 0.5
            gf[i, 95] = float(known_o[2].sum()) * 0.5

        bf16_w = bool(getattr(self.model, "_bf16_weights", False))
        f_dtype = torch.bfloat16 if bf16_w else torch.float32
        cp_t = torch.from_numpy(planes).to(device=self.device, dtype=f_dtype, non_blocking=True)
        gf_t = torch.from_numpy(gf).to(device=self.device, dtype=f_dtype, non_blocking=True)
        hd_t = torch.zeros((K, 0, 7), dtype=torch.int16, device=self.device)
        hc_t = torch.zeros((K, 0, 19), dtype=f_dtype, device=self.device)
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

    @torch.inference_mode()
    def step(self, state: dict[str, Any]) -> list[Any]:
        actions = state.get("actions", [])
        if not actions or not self.current_hand:
            return []

        cur_rank = int(state["rank_list"][state["play_team"]])
        self._cur_rank_hint = cur_rank
        self.tracker.sync_from_state(state, cur_rank)
        self.tracker.apply_prev_deal_public_info(self._prev_deal_result, state, self.player_id)

        if len(actions) == 1:
            chosen_idx = 0
        elif self.use_search and self._game_ref is not None:
            chosen_idx = belief_is_search(
                model=self.model,
                game=self._game_ref,
                state=state,
                tracker=self.tracker,
                cfg=self.search_cfg,
                device=self.device,
                rng=self.rng,
                use_bf16=self.use_bf16,
            )
        else:
            hand_cnt = card_objs_to_counts(self.current_hand)
            enc = encode_observation(state, self.tracker, my_hand_counts=hand_cnt)
            bf16_w = bool(getattr(self.model, "_bf16_weights", False))
            f_dtype = torch.bfloat16 if bf16_w else torch.float32
            cp = torch.from_numpy(enc["card_planes"]).unsqueeze(0).to(
                device=self.device, dtype=f_dtype, non_blocking=True
            )
            gf = torch.from_numpy(enc["global_feat"]).unsqueeze(0).to(
                device=self.device, dtype=f_dtype, non_blocking=True
            )
            hd = torch.from_numpy(enc["hist_disc"]).unsqueeze(0).to(
                device=self.device, non_blocking=True
            )
            hc = torch.from_numpy(enc["hist_cont"]).unsqueeze(0).to(
                device=self.device, dtype=f_dtype, non_blocking=True
            )
            hl = torch.tensor([enc["hist_disc"].shape[0]], dtype=torch.long, device=self.device)
            af = torch.from_numpy(enc["action_feats"]).to(
                device=self.device, dtype=f_dtype, non_blocking=True
            )
            b_idx = torch.zeros(len(actions), dtype=torch.long, device=self.device)

            if bf16_w:
                st = self.model.encode_local_state(cp, gf, hd, hc, hl)
                logits, q_vals = self.model.score_actions(
                    st["state_ctx"], st["per_card_ctx"], af, b_idx, max_actions=len(actions)
                )
            else:
                with torch.amp.autocast(
                    "cuda", dtype=torch.bfloat16, enabled=self.use_bf16 and self.device.type == "cuda"
                ):
                    st = self.model.encode_local_state(cp, gf, hd, hc, hl)
                    logits, q_vals = self.model.score_actions(
                        st["state_ctx"], st["per_card_ctx"], af, b_idx, max_actions=len(actions)
                    )

            if self.use_q_only:
                scores = q_vals.float()
            elif self.q_blend > 0.0:
                scores = F.log_softmax(logits.float(), dim=0) + self.q_blend * q_vals.float()
            else:
                scores = logits.float()

            if self.greedy:
                chosen_idx = int(torch.argmax(scores).item())
            else:
                probs = F.softmax(scores, dim=0)
                chosen_idx = int(torch.multinomial(probs, 1).item())

        chosen_act = actions[chosen_idx]
        is_lead = int(state["greaterPos"]) < 0 or int(state["greaterPos"]) == self.player_id
        is_out_after = chosen_act[0] != "PASS" and len(chosen_act[2]) == len(self.current_hand)
        self.tracker.record_ply(self.player_id, chosen_act, cur_rank, is_lead, is_out_after)
        self.tracker.trace_len = len(state.get("trace", [])) + 1
        return chosen_act

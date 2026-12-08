"""External SOTA opponent adapters for rlcard-guandan (DanKS V3 / V3Pro, PerfectDan, etc.).

IMPORTANT: Avoid importing torch at module top-level so pure-CPU spawned worker
processes only import torch lazily when an opponent actually requires it.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any, Callable

import numpy as np

from guandan_rlcard.baselines import get_agent_class
from guandan_rlcard.constants import CARD_RANK
from guandan_rlcard.game.player import GuandanPlayer

_REPO_ROOT = Path(__file__).resolve().parent.parent
_DANKS_ROOT = _REPO_ROOT / "third_party" / "DanKS"
_DANKS_V3_ROOT = _DANKS_ROOT / "versions" / "v3"
_DANKS_V3PRO_ROOT = _DANKS_ROOT / "versions" / "v3pro"
_NJUPT_ROOT = _REPO_ROOT / "third_party" / "DanLM" / "baselines" / "fin-njupt-guandan-ai"
_DEFAULT_DANKS_CKPT = _REPO_ROOT / "weights" / "danks" / "top10_selector_v3_online.pt"
_DEFAULT_PERFECTDAN_CKPT = _REPO_ROOT / "weights" / "perfectdan" / "models_v0.pt"

# Per-process cached DanKS ProPolicy instances keyed by (ckpt_path, enhanced, device)
_DANKS_POLICY_CACHE: dict[tuple[str, bool, str], Any] = {}
_PERFECTDAN_CKPT_CACHE: dict[str, dict[str, Any]] = {}


def _ensure_danks_sys_path() -> None:
    for p in (_DANKS_V3PRO_ROOT, _DANKS_V3_ROOT, _DANKS_ROOT):
        ps = str(p)
        if ps not in sys.path:
            sys.path.insert(0, ps)


def _rlcard_action_to_danks_wire(act: list[Any]) -> list[Any]:
    """Translate an rlcard-guandan [kind, rank, cards] action to DanKS wire format."""
    kind, rank, cards = act[0], act[1], act[2]
    if kind == "PASS":
        return ["PASS", "PASS", []]
    # rlcard encodes four-joker bomb as ["Bomb", "R", ["HR", "HR", "SB", "SB"]]
    if kind == "Bomb" and rank == "R":
        return ["FourKings", "R", list(cards)]
    return [kind, rank, list(cards)]


def _get_danks_policy(
    ckpt_path: str | None = None,
    enhanced: bool = True,
    device: str = "cpu",
) -> Any:
    resolved = str(Path(ckpt_path) if ckpt_path else _DEFAULT_DANKS_CKPT)
    key = (resolved, bool(enhanced), str(device))
    cached = _DANKS_POLICY_CACHE.get(key)
    if cached is not None:
        return cached

    os.environ.setdefault("DANKS_NATIVE_BATCH_INCLUDE_BEFORE_HAND", "1")
    os.environ.setdefault("DANKS_NATIVE_BATCH_REUSE_COVER_INPUTS", "1")
    os.environ.setdefault("DANKS_NATIVE_BEAM_BATCH", "1")
    os.environ.setdefault("DANKS_NATIVE_BEAM_SUPER_BATCH", "1")
    _ensure_danks_sys_path()
    import torch

    # Keep CPU threads=1 inside multi-worker processes to prevent oversubscription
    if str(device) == "cpu":
        try:
            torch.set_num_threads(1)
        except RuntimeError:
            pass

    from DanKSPro import ProPolicy

    policy = ProPolicy.from_checkpoints(
        resolved,
        device=device,
        trusted=True,
        enabled=bool(enhanced),
    )
    policy.ranker.exact_best_cache_size = 8192
    _DANKS_POLICY_CACHE[key] = policy
    return policy


class DanKSAgent(GuandanPlayer):
    """GuandanPlayer wrapping official pretrained DanKS V3 / V3Pro (Kingsoft AI)."""

    name = "DanKS"

    def __init__(
        self,
        player_id: int,
        np_random: np.random.RandomState,
        ckpt_path: str | None = None,
        enhanced: bool = True,
        device: str = "cpu",
    ) -> None:
        super().__init__(player_id, np_random)
        self.use_raw = True
        self.enhanced = bool(enhanced)
        self.name = "DanKS_V3Pro" if enhanced else "DanKS_V3"
        self._policy = _get_danks_policy(ckpt_path=ckpt_path, enhanced=enhanced, device=device)
        self._trace_len = 0
        self._history: list[dict[str, Any]] = []

    def reset(self) -> None:
        super().reset()
        self._trace_len = 0
        self._history = []

    def on_episode_end(self, deal_summary, winner_team) -> None:
        self._trace_len = 0
        self._history = []

    def tribute_act(self, actionLists, rank):
        if len(actionLists) == 1:
            act = actionLists[0]
        else:
            # Prefer keeping heart suit / straight-flush potential; pick least connected card
            act = sorted(actionLists, key=lambda a: (1 if a[2][0][0] == "H" else 0, a[2][0]))[0]
        self.execute_tribute(act)
        return act

    def back_act(self, actionLists, rank, tribute_result):
        if len(actionLists) == 1:
            act = actionLists[0]
            self.execute_back(act)
            return act
        # Use deterministic strong structural back-tribute heuristic (never handicaps DanKS)
        from egger.actor_worker import _choose_back_action

        class _ZeroRng:
            def random(self) -> float:
                return 1.0  # Disable exploration so DanKS plays deterministically optimal

            def integers(self, low: int, high: int) -> int:
                return low

        act = _choose_back_action(actionLists, self.current_hand_str, rank, _ZeroRng())  # type: ignore[arg-type]
        self.execute_back(act)
        return act

    def _sync_history(self, state: dict[str, Any]) -> None:
        trace = state.get("trace", [])
        tlen = len(trace)
        if tlen < self._trace_len:
            self._trace_len = 0
            self._history = []
        if tlen == self._trace_len:
            return

        _ensure_danks_sys_path()
        from DanKSPro.adapter import wire_actions

        for idx in range(self._trace_len, tlen):
            actor, act = trace[idx]
            move = wire_actions([_rlcard_action_to_danks_wire(act)])[0]
            self._history.append(
                {
                    "pos": int(actor),
                    "kind": move.kind,
                    "rank": move.rank,
                    "cards": list(move.cards),
                }
            )
        self._trace_len = tlen

    def step(self, state: dict[str, Any]) -> list[Any]:
        actions = state.get("actions", [])
        if not actions or not self.current_hand:
            return []

        self._sync_history(state)
        if len(actions) == 1:
            return actions[0]

        _ensure_danks_sys_path()
        from DanKSPro.adapter import policy_cards, public_context, wire_actions

        cur_rank_idx = int(state["rank_list"][state["play_team"]])
        cur_rank_char = CARD_RANK[cur_rank_idx]
        greater_pos = int(state["greaterPos"])
        greater_act = state["greaterAction"]
        greater_wire = (
            _rlcard_action_to_danks_wire(greater_act)
            if (greater_pos >= 0 and greater_pos != self.player_id and greater_act)
            else None
        )

        wire_acts = wire_actions([_rlcard_action_to_danks_wire(a) for a in actions])
        hand = policy_cards(state["current_hand"])
        obs = {
            "seat": int(self.player_id),
            "rank": cur_rank_char,
            "public_counts": [int(x) for x in state["num_cards_left"]],
            "greater_pos": greater_pos,
            "greater_action": greater_wire,
        }
        context, events = public_context(obs, self._history, wire_acts)
        chosen_id, _record = self._policy.act(
            hand, context, wire_acts, history=events, enhanced=self.enhanced
        )
        return actions[int(chosen_id)]


def _build_perfectdan_agent(
    player_id: int,
    np_random: np.random.RandomState,
    ckpt_path: str | None = None,
    device: str = "cpu",
) -> GuandanPlayer:
    import torch
    from guandan_rlcard.baselines.perfectdan.ppo_agent import PPOGuandanAgent

    resolved = str(Path(ckpt_path) if ckpt_path else _DEFAULT_PERFECTDAN_CKPT)
    ckpt = _PERFECTDAN_CKPT_CACHE.get(resolved)
    if ckpt is None:
        ckpt = torch.load(resolved, map_location=device, weights_only=False)
        _PERFECTDAN_CKPT_CACHE[resolved] = ckpt

    agent = PPOGuandanAgent(
        player_id=player_id,
        np_random=np_random,
        state_dim=673,
        action_dim=143,
        abstract_action_dim=336,
        perfect_info_dim=165,
        device=device,
        verbose=False,
    )
    agent.policy_network.load_state_dict(ckpt[f"policy_player{player_id}"])
    agent.value_network.load_state_dict(ckpt[f"value_player{player_id}"])
    agent.train_mode = False
    agent.policy_network.eval()
    agent.value_network.eval()
    return agent


class NjuptAgent(GuandanPlayer):
    """Strongest competition rule bot (`fin-njupt-guandan-ai` from DanLM benchmark)."""

    name = "NJUPT"

    def __init__(self, player_id: int, np_random: np.random.RandomState) -> None:
        super().__init__(player_id, np_random)
        self.use_raw = True
        p = str(_NJUPT_ROOT)
        if p not in sys.path:
            sys.path.insert(0, p)
        from lxw.action_v2 import Action as NjuptAction

        self._act = NjuptAction()

    def tribute_act(self, actionLists, rank):
        act = actionLists[0] if len(actionLists) == 1 else sorted(actionLists, key=lambda a: a[2][0])[0]
        self.execute_tribute(act)
        return act

    def back_act(self, actionLists, rank, tribute_result):
        if len(actionLists) == 1:
            act = actionLists[0]
            self.execute_back(act)
            return act
        from egger.actor_worker import _choose_back_action

        class _ZeroRng:
            def random(self) -> float:
                return 1.0

            def integers(self, low: int, high: int) -> int:
                return low

        act = _choose_back_action(actionLists, self.current_hand_str, rank, _ZeroRng())  # type: ignore[arg-type]
        self.execute_back(act)
        return act

    def step(self, state: dict[str, Any]) -> list[Any]:
        actions = state.get("actions", [])
        if not actions or not self.current_hand:
            return []
        if len(actions) == 1:
            return actions[0]
        cur_rank = CARD_RANK[int(state["rank_list"][state["play_team"]])]
        msg = {
            "actionList": actions,
            "indexRange": len(actions) - 1,
            "curRank": cur_rank,
            "handCards": list(state["current_hand"]),
            "greaterPos": int(state["greaterPos"]),
            "greaterAction": state["greaterAction"] if state["greaterAction"] else None,
        }
        rest = [int(x) for x in state["num_cards_left"]]
        self._act.all_match = 0
        idx = int(self._act.parse(msg, self.player_id, rest))
        if idx < 0 or idx >= len(actions):
            idx = 0
        return actions[idx]


def make_external_agent(
    spec: str,
    player_id: int,
    np_random: np.random.RandomState,
    cls_cache: dict[str, Any] | None = None,
    device: str = "cpu",
) -> GuandanPlayer:
    """Instantiate any non-Egger opponent/partner agent by spec string.

    Supported external specs:
      - `danks_v3` or `danks_v3:<ckpt_path>`
      - `danks_v3pro` or `danks_v3pro:<ckpt_path>`
      - `perfectdan` or `perfectdan:<ckpt_path>`
      - `njupt` (bug-fixed #1 competition rule bot from DanLM benchmark)
      - Any rlcard-guandan registered baseline (`danzero`, `base1`..`base8`, `random`, ...)
    """
    if spec == "danks_v3" or spec.startswith("danks_v3:"):
        ckpt = spec.split(":", 1)[1] if ":" in spec else None
        return DanKSAgent(player_id, np_random, ckpt_path=ckpt, enhanced=False, device=device)
    if spec == "danks_v3pro" or spec.startswith("danks_v3pro:"):
        ckpt = spec.split(":", 1)[1] if ":" in spec else None
        return DanKSAgent(player_id, np_random, ckpt_path=ckpt, enhanced=True, device=device)
    if spec == "perfectdan" or spec.startswith("perfectdan:"):
        ckpt = spec.split(":", 1)[1] if ":" in spec else None
        return _build_perfectdan_agent(player_id, np_random, ckpt_path=ckpt, device=device)
    if spec == "njupt":
        return NjuptAgent(player_id, np_random)

    cache = cls_cache if cls_cache is not None else {}
    if spec not in cache:
        cache[spec] = get_agent_class(spec)
    return cache[spec](player_id, np_random)

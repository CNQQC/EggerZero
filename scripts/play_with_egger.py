"""Interactive 1 AI + 1 Real Human Guandan match in the terminal.

Seat 0 = You (Real Human)
Seat 2 = EggerZero v3 (Your AI Partner — System-1 or System-2 Partner-Adaptive Search)
Seats 1 & 3 = Opponents (DanKS_V3Pro, Human-BC, DanZero, NJUPT, EggerZero v3, etc.)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np

_ROOT = str(Path(__file__).resolve().parent.parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from guandan_rlcard.constants import CARD_RANK
from guandan_rlcard.game.game import GuandanGame
from guandan_rlcard.game.player import GuandanPlayer

from egger.agent import EggerZeroAgent, load_egger_model
from egger.opponents import make_external_agent
from egger.search_core import SearchConfig

_SUIT_SYM = {"S": "♠", "H": "♥", "C": "♣", "D": "♦"}
_COMBO_CN = {
    "PASS": "过牌 (PASS)",
    "Single": "单张",
    "Pair": "对子",
    "Trips": "三张",
    "ThreeWithTwo": "三带二",
    "ThreePair": "三连对",
    "TwoTrips": "钢板",
    "Straight": "顺子",
    "StraightFlush": "同花顺",
    "Bomb": "炸弹",
}


def _fmt_card(c: str) -> str:
    if c == "HR":
        return "大王"
    if c == "SB":
        return "小王"
    return f"{_SUIT_SYM.get(c[0], c[0])}{c[1:]}"


def _fmt_act(act: list[Any]) -> str:
    if not act or act[0] == "PASS":
        return "PASS（不出）"
    cn = _COMBO_CN.get(act[0], act[0])
    cards = " ".join(_fmt_card(c) for c in act[2])
    return f"[{cn}] {cards}"


class _CliHumanPlayer(GuandanPlayer):
    name = "Human"

    def __init__(self, player_id: int, np_random: np.random.RandomState) -> None:
        super().__init__(player_id, np_random)
        self.use_raw = True

    def tribute_act(self, actionLists, rank):
        print(f"\n=== 进贡阶段（当前级牌 {rank}）===")
        for i, a in enumerate(actionLists):
            print(f"  [{i}] 进贡 {_fmt_card(a[2][0])}")
        idx = self._ask_idx(len(actionLists), default=0)
        act = actionLists[idx]
        self.execute_tribute(act)
        return act

    def back_act(self, actionLists, rank, tribute_result):
        print(f"\n=== 还贡阶段（当前级牌 {rank}，收到进贡：{tribute_result}）===")
        print("当前手牌:", " ".join(_fmt_card(c) for c in self.current_hand_str))
        for i, a in enumerate(actionLists):
            print(f"  [{i}] 还贡 {_fmt_card(a[2][0])}")
        idx = self._ask_idx(len(actionLists), default=0)
        act = actionLists[idx]
        self.execute_back(act)
        return act

    @staticmethod
    def _ask_idx(n: int, default: int = 0) -> int:
        if n == 1:
            return 0
        while True:
            raw = input(f"请输入选项编号 (0..{n-1}，直接回车选 {default}): ").strip().lower()
            if raw == "":
                return default
            if raw in ("p", "pass"):
                return 0
            if raw.isdigit() and 0 <= int(raw) < n:
                return int(raw)
            print("输入无效，请重新输入。")

    def step(self, state: dict[str, Any]) -> list[Any]:
        actions = state.get("actions", [])
        if not actions:
            return []
        cur_rank = CARD_RANK[int(state["rank_list"][state["play_team"]])]
        r0 = CARD_RANK[min(12, int(state["rank_list"][0]))]
        r1 = CARD_RANK[min(12, int(state["rank_list"][1]))]
        left = state["num_cards_left"]
        print("\n" + "-" * 72)
        print(
            f"级牌: ♥{cur_rank} (逢人配) | 我方(你+Egger)打 {r0} vs 对手打 {r1} | "
            f"剩牌: 你={left[0]} 下家={left[1]} 队友(Egger)={left[2]} 上家={left[3]}"
        )
        gpos = int(state["greaterPos"])
        gact = state["greaterAction"]
        seat_names = {0: "你", 1: "下家(对手)", 2: "队友(Egger)", 3: "上家(对手)"}
        if gpos >= 0 and gpos != 0 and gact:
            print(f"当前最大牌: {seat_names[gpos]} -> {_fmt_act(gact)}")
        else:
            print("当前由你【自由领出】！")
        print("你的手牌:", " ".join(_fmt_card(c) for c in state["current_hand"]))
        print("可选动作:")
        for i, a in enumerate(actions):
            print(f"  [{i:2d}] {_fmt_act(a)}")
        idx = self._ask_idx(len(actions), default=0)
        return actions[idx]


def main() -> None:
    p = argparse.ArgumentParser(description="Play 1 AI + 1 Human Guandan paired with EggerZero v3")
    p.add_argument("--ckpt", type=str, default="checkpoints/egger_v3_sota/latest.pt")
    p.add_argument("--opp", type=str, default="danks_v3pro", help="Opponent spec: danks_v3pro, danzero, njupt, human_bc, egger_v3")
    p.add_argument("--search", action="store_true", help="Enable System-2 Partner-Adaptive Search + Exact Endgame Solver")
    p.add_argument("--q-blend", type=float, default=0.3)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--device", type=str, default="cuda")
    args = p.parse_args()

    model, dev = load_egger_model(args.ckpt, device=args.device, use_ema=False, bf16_weights=True)
    scfg = SearchConfig()
    cls_cache: dict[str, Any] = {}

    def _make_opp(seat: int) -> Any:
        if args.opp == "egger_v3":
            return EggerZeroAgent(seat, np.random.RandomState(args.seed + seat), model=model, device=str(dev), q_blend=args.q_blend)
        if args.opp == "human_bc":
            hm, _ = load_egger_model("weights/human_bc_v3/best.pt", device=args.device, use_ema=False, bf16_weights=True)
            return EggerZeroAgent(seat, np.random.RandomState(args.seed + seat), model=hm, device=str(dev), q_blend=0.0)
        return make_external_agent(args.opp, seat, np.random.RandomState(args.seed + seat), cls_cache=cls_cache, device="cpu")

    players = [
        _CliHumanPlayer(0, np.random.RandomState(args.seed)),
        _make_opp(1),
        EggerZeroAgent(
            2,
            np.random.RandomState(args.seed + 2),
            model=model,
            device=str(dev),
            use_search=args.search,
            search_cfg=scfg,
            q_blend=args.q_blend,
        ),
        _make_opp(3),
    ]

    game = GuandanGame()
    game.perfect_info = False
    game.np_random = np.random.RandomState(args.seed)
    state, pid = game.init_game(players)
    for pl in players:
        if isinstance(pl, EggerZeroAgent):
            pl.attach_game(game)

    seat_names = {0: "你", 1: f"下家({args.opp})", 2: "队友(Egger v3)", 3: f"上家({args.opp})"}
    print("=" * 72)
    print(f"开局！你(0号位) + EggerZero v3(2号位, search={args.search}) vs 双 {args.opp}")
    print("=" * 72)
    while not game.is_over():
        act = players[pid].step(state)
        if pid != 0 and act:
            print(f"  {seat_names[pid]}: {_fmt_act(act)}")
        state, pid = game.step(act)

    winner = "我方（你 + EggerZero v3）" if game.winner_team == 0 else f"对手（双 {args.opp}）"
    print("\n" + "=" * 72)
    print(f"整局结束！胜者：{winner} | 小局比分：{game.gwin[0]} : {game.gwin[1]}")
    print("=" * 72)


if __name__ == "__main__":
    main()

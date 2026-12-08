"""Milestone 1 benchmark: state/action schema, engine throughput, cProfile, and SOTA baselines."""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import cProfile
import io
import multiprocessing as mp
import pstats
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
FABLEDAN_ROOT = ROOT / "third_party" / "fabledan"
PERFECTDAN_CKPT = ROOT / "weights" / "perfectdan" / "models_v0.pt"

if str(FABLEDAN_ROOT) not in sys.path:
    sys.path.insert(0, str(FABLEDAN_ROOT))

import guandan_rlcard
from guandan_rlcard.baselines import get_agent_class
from guandan_rlcard.baselines.random_agent import RandomAgent
from guandan_rlcard.game.game import GuandanGame


# ---------------------------------------------------------------------------
# A. State & Action Schema Dump
# ---------------------------------------------------------------------------

class _SchemaSpyAgent(RandomAgent):
    """RandomAgent that records tribute/back/on_episode_end invocations."""

    def __init__(self, player_id: int, np_random: np.random.RandomState, logs: dict[str, list[Any]]):
        super().__init__(player_id, np_random)
        self._logs = logs

    def tribute_act(self, actionLists, rank):
        act = super().tribute_act(actionLists, rank)
        self._logs["tribute"].append({
            "player": self.player_id,
            "rank": rank,
            "legal_sample": actionLists[:3],
            "chosen": act,
        })
        return act

    def back_act(self, actionLists, rank, tribute_result):
        act = super().back_act(actionLists, rank, tribute_result)
        self._logs["back"].append({
            "player": self.player_id,
            "rank": rank,
            "tribute_result": tribute_result,
            "legal_sample": actionLists[:4],
            "chosen": act,
        })
        return act

    def on_episode_end(self, deal_summary, winner_team):
        self._logs["on_episode_end"].append({
            "player": self.player_id,
            "winner_team": winner_team,
            "deal_summary": deal_summary,
        })


def _summarize_value(v: Any) -> str:
    if isinstance(v, np.ndarray):
        return f"ndarray(shape={v.shape}, dtype={v.dtype})"
    if isinstance(v, list):
        preview = repr(v[:2]) if len(v) > 2 else repr(v)
        return f"list(len={len(v)}, sample={preview})"
    if isinstance(v, dict):
        keys = list(v.keys())
        sample = {k: v[k] for k in keys[:2]}
        return f"dict(keys={keys}, sample={repr(sample)[:120]})"
    return f"{type(v).__name__}({repr(v)[:120]})"


def dump_state_schema() -> None:
    print("\n" + "=" * 72)
    print("A. rlcard-guandan STATE & ACTION SCHEMA DUMP")
    print("=" * 72)

    for perfect_info in (True, False):
        logs: dict[str, list[Any]] = {"tribute": [], "back": [], "on_episode_end": []}
        game = GuandanGame()
        game.perfect_info = perfect_info
        game.np_random = np.random.RandomState(42)
        players = [_SchemaSpyAgent(i, np.random.RandomState(100 + i), logs) for i in range(4)]
        state, pid = game.init_game(players)

        # Play until first deal completes AND tribute has fired (at least 2 deals if needed)
        target_deals = 4 if perfect_info else 1
        step_count = 0
        sample_actions_state = None
        while not game.is_over() and sum(game.gwin) < target_deals:
            if sample_actions_state is None and state.get("actions") and step_count >= 4:
                sample_actions_state = state
            act = players[pid].step(state)
            state, pid = game.step(act)
            step_count += 1
            if perfect_info and logs["tribute"] and logs["back"] and sum(game.gwin) >= 1:
                break

        print(f"\n--- State schema (perfect_info={perfect_info}) ---")
        s = sample_actions_state or state
        for k in sorted(s.keys()):
            print(f"  {k:22s}: {_summarize_value(s[k])}")

        if perfect_info:
            acts = s.get("actions", [])
            print(f"\nSample legal actions (count={len(acts)}, first 6):")
            for a in acts[:6]:
                print(f"  {a}")
            print(f"\ntribute_act events captured: {len(logs['tribute'])}")
            if logs["tribute"]:
                print("  example:", logs["tribute"][0])
            print(f"back_act events captured: {len(logs['back'])}")
            if logs["back"]:
                print("  example:", logs["back"][0])
            print(f"on_episode_end events captured: {len(logs['on_episode_end'])}")
            if logs["on_episode_end"]:
                print("  example:", logs["on_episode_end"][0])


# ---------------------------------------------------------------------------
# B. Engine Throughput & cProfile Hotspots
# ---------------------------------------------------------------------------

def _rlcard_worker(args: tuple[str, int, int]) -> tuple[int, int, int, float]:
    mode, seed, num_games = args
    t0 = time.perf_counter()
    decisions = 0
    deals = 0
    games = 0

    if mode == "env_perfect":
        env = guandan_rlcard.make({"seed": seed, "perfect_info": True})
        agents = [RandomAgent(i, np.random.RandomState(seed + i)) for i in range(4)]
        env.set_agents(agents)
        for _ in range(num_games):
            state, pid = env.reset()
            while not env.is_over():
                act = agents[pid].step(state)
                decisions += 1
                state, pid = env.step(act)
            deals += sum(env.game.gwin)
            games += 1
    elif mode == "game_fast":
        game = GuandanGame()
        game.perfect_info = False
        game.np_random = np.random.RandomState(seed)
        agents = [RandomAgent(i, np.random.RandomState(seed + i)) for i in range(4)]
        for g in range(num_games):
            game.np_random = np.random.RandomState(seed + g * 17)
            state, pid = game.init_game(agents)
            while not game.is_over():
                # Confirm direct hand access works when perfect_info=False
                _ = len(game.players[pid].current_hand)
                act = agents[pid].step(state)
                decisions += 1
                state, pid = game.step(act)
            deals += sum(game.gwin)
            games += 1
    else:
        raise ValueError(mode)

    dt = time.perf_counter() - t0
    return decisions, deals, games, dt


def _fabledan_worker(args: tuple[int, int, int]) -> tuple[int, int, float]:
    seed, ring, target_deals = args
    from fabledan.ring import RingRunner

    runner = RingRunner(ring=ring, seed=seed, eps=0.0, top_k=1)
    rng = random.Random(seed)
    decisions = 0
    t0 = time.perf_counter()
    while runner.episodes_done < target_deals:
        reqs = runner.collect_requests()
        results = {}
        for slot, _toks, feats in reqs:
            n = feats.shape[0]
            q = np.zeros(n, dtype=np.float32)
            q[rng.randrange(n)] = 1.0
            results[slot] = q
            decisions += 1
        runner.step(results)
    dt = time.perf_counter() - t0
    return decisions, runner.episodes_done, dt


def run_throughput_and_profile() -> None:
    print("\n" + "=" * 72)
    print("B. ENGINE THROUGHPUT & cProfile HOTSPOTS")
    print("=" * 72)

    # 1. Single-process rlcard-guandan (env_perfect vs game_fast)
    for mode, n_games in (("env_perfect", 12), ("game_fast", 12)):
        dec, deals, games, dt = _rlcard_worker((mode, 1000, n_games))
        print(
            f"[rlcard 1-proc | {mode:11s}] {games} games, {deals} deals, {dec} dec in {dt:.2f}s "
            f"-> {dec/dt:,.1f} dec/s | {deals/dt:.2f} deals/s | {games/dt:.2f} games/s"
        )

    # 2. Multi-process (6 workers) rlcard-guandan
    ctx = mp.get_context("spawn")
    for mode, games_per_worker in (("env_perfect", 8), ("game_fast", 8)):
        t0 = time.perf_counter()
        with ctx.Pool(processes=6) as pool:
            res = pool.map(_rlcard_worker, [(mode, 2000 + i * 100, games_per_worker) for i in range(6)])
        wall = time.perf_counter() - t0
        tot_dec = sum(r[0] for r in res)
        tot_deals = sum(r[1] for r in res)
        tot_games = sum(r[2] for r in res)
        print(
            f"[rlcard 6-proc | {mode:11s}] {tot_games} games, {tot_deals} deals, {tot_dec} dec in {wall:.2f}s "
            f"-> {tot_dec/wall:,.1f} dec/s | {tot_deals/wall:.2f} deals/s | {tot_games/wall:.2f} games/s"
        )

    # 3. FableDan RingRunner(ring=32) 1-proc and 6-proc
    dec1, deals1, dt1 = _fabledan_worker((42, 32, 400))
    print(
        f"[fabledan 1-proc | ring=32] {deals1} deals, {dec1} dec in {dt1:.2f}s "
        f"-> {dec1/dt1:,.1f} dec/s | {deals1/dt1:.2f} deals/s"
    )
    t0 = time.perf_counter()
    with ctx.Pool(processes=6) as pool:
        res_f = pool.map(_fabledan_worker, [(100 + i, 32, 300) for i in range(6)])
    wall_f = time.perf_counter() - t0
    tot_dec_f = sum(r[0] for r in res_f)
    tot_deals_f = sum(r[1] for r in res_f)
    print(
        f"[fabledan 6-proc | ring=32] {tot_deals_f} deals, {tot_dec_f} dec in {wall_f:.2f}s "
        f"-> {tot_dec_f/wall_f:,.1f} dec/s | {tot_deals_f/wall_f:.2f} deals/s"
    )

    # 4. cProfile top-12 cumulative functions for 1-proc GuandanGame (perfect_info=False)
    print("\n--- cProfile Top-12 Cumulative Hotspots (GuandanGame, perfect_info=False, 5 games) ---")
    pr = cProfile.Profile()
    pr.enable()
    _rlcard_worker(("game_fast", 9999, 5))
    pr.disable()
    sio = io.StringIO()
    ps = pstats.Stats(pr, stream=sio).sort_stats("cumulative")
    ps.print_stats(12)
    print(sio.getvalue())


# ---------------------------------------------------------------------------
# C. Verified SOTA Baseline Mini-Benchmark (rlcard-guandan)
# ---------------------------------------------------------------------------

def _load_perfectdan(player_id: int, seed: int, ckpt: dict[str, Any], device: str) -> Any:
    from guandan_rlcard.baselines.perfectdan.ppo_agent import PPOGuandanAgent

    agent = PPOGuandanAgent(
        player_id=player_id,
        np_random=np.random.RandomState(seed),
        state_dim=673,
        action_dim=143,
        abstract_action_dim=336,
        perfect_info_dim=165,
        device=device,
        verbose=False,
    )
    p_key = f"policy_player{player_id}"
    v_key = f"value_player{player_id}"
    agent.policy_network.load_state_dict(ckpt[p_key])
    agent.value_network.load_state_dict(ckpt[v_key])
    agent.train_mode = False
    agent.policy_network.eval()
    agent.value_network.eval()
    return agent


def _build_team(name: str, seats: tuple[int, int], seed: int, ckpt: dict[str, Any] | None, device: str) -> dict[int, Any]:
    out = {}
    for idx, seat in enumerate(seats):
        s = seed + seat * 101
        if name == "perfectdan":
            assert ckpt is not None
            out[seat] = _load_perfectdan(seat, s, ckpt, device)
        else:
            cls = get_agent_class(name)
            out[seat] = cls(seat, np.random.RandomState(s))
    return out


def _eval_pairing(
    name_a: str,
    name_b: str,
    seeds: list[int],
    ckpt: dict[str, Any] | None,
    device: str,
) -> None:
    print(f"\n--- Pairing: {name_a} vs {name_b} ({len(seeds)} seeds x 2 seat-swaps = {len(seeds)*2} whole games) ---", flush=True)
    a_game_wins = 0
    b_game_wins = 0
    a_deal_wins = 0
    b_deal_wins = 0
    a_level_sum = 0
    b_level_sum = 0

    time_a = 0.0
    calls_a = 0
    nonempty_a = 0
    time_b = 0.0
    calls_b = 0
    nonempty_b = 0

    t_pair_start = time.perf_counter()
    games_played = 0

    for seed in seeds:
        for swap in (False, True):
            seats_a = (1, 3) if swap else (0, 2)
            seats_b = (0, 2) if swap else (1, 3)
            team_a_idx = 1 if swap else 0
            team_b_idx = 0 if swap else 1

            team_a = _build_team(name_a, seats_a, seed, ckpt, device)
            team_b = _build_team(name_b, seats_b, seed + 5000, ckpt, device)
            players = [team_a[i] if i in team_a else team_b[i] for i in range(4)]

            # Need perfect_info=False when neither uses it? Safe to keep True (matches official env)
            env = guandan_rlcard.make({"seed": seed, "perfect_info": True})
            env.set_agents(players)
            state, pid = env.reset()

            while not env.is_over():
                has_actions = bool(state.get("actions"))
                t0 = time.perf_counter()
                act = players[pid].step(state)
                dt = time.perf_counter() - t0
                if pid in seats_a:
                    time_a += dt
                    calls_a += 1
                    if has_actions:
                        nonempty_a += 1
                else:
                    time_b += dt
                    calls_b += 1
                    if has_actions:
                        nonempty_b += 1
                state, pid = env.step(act)

            winner = env.game.winner_team
            if winner == team_a_idx:
                a_game_wins += 1
            else:
                b_game_wins += 1
            a_deal_wins += env.game.gwin[team_a_idx]
            b_deal_wins += env.game.gwin[team_b_idx]
            # Final rank index (0='2' .. 12='A', 13=passed A)
            rank_a = env.game.team1_rank if team_a_idx == 1 else env.game.team0_rank
            rank_b = env.game.team1_rank if team_b_idx == 1 else env.game.team0_rank
            a_level_sum += rank_a
            b_level_sum += rank_b
            games_played += 1

        elapsed_pair = time.perf_counter() - t_pair_start
        print(f"  progress: {games_played}/{len(seeds)*2} games ({a_game_wins}-{b_game_wins}), {elapsed_pair:.1f}s", flush=True)
        if elapsed_pair > 180.0 and games_played < len(seeds) * 2:
            print(f"  [cap] Pairing exceeded 180s at {games_played} games; stopping early.", flush=True)
            break

    total_deals = a_deal_wins + b_deal_wins
    wall = time.perf_counter() - t_pair_start
    print(f"  Completed: {games_played} whole games, {total_deals} deals in {wall:.1f}s")
    print(
        f"  {name_a} whole-game WR: {a_game_wins}/{games_played} ({a_game_wins/games_played:.1%}) | "
        f"single-deal WR: {a_deal_wins}/{total_deals} ({a_deal_wins/max(total_deals,1):.1%}) | "
        f"avg final rank idx: {a_level_sum/games_played:.2f}"
    )
    print(
        f"  {name_b} whole-game WR: {b_game_wins}/{games_played} ({b_game_wins/games_played:.1%}) | "
        f"single-deal WR: {b_deal_wins}/{total_deals} ({b_deal_wins/max(total_deals,1):.1%}) | "
        f"avg final rank idx: {b_level_sum/games_played:.2f}"
    )
    print(
        f"  Latency {name_a}: {time_a/max(nonempty_a,1)*1000:.2f} ms/decision "
        f"({time_a/max(calls_a,1)*1000:.2f} ms/step, {nonempty_a} decisions)"
    )
    print(
        f"  Latency {name_b}: {time_b/max(nonempty_b,1)*1000:.2f} ms/decision "
        f"({time_b/max(calls_b,1)*1000:.2f} ms/step, {nonempty_b} decisions)"
    )


def run_sota_baselines() -> None:
    import torch

    print("\n" + "=" * 72, flush=True)
    print("C. VERIFIED SOTA BASELINE MINI-BENCHMARK (rlcard-guandan)", flush=True)
    print("=" * 72, flush=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading PerfectDan checkpoint from {PERFECTDAN_CKPT} (device={device})", flush=True)
    ckpt = torch.load(PERFECTDAN_CKPT, map_location=device, weights_only=False)

    seeds = [101, 202, 303, 404, 505]  # 5 seeds x 2 seat swaps = 10 whole games
    _eval_pairing("perfectdan", "base5", seeds, ckpt, device)
    _eval_pairing("perfectdan", "danzero", seeds, ckpt, device)
    _eval_pairing("danzero", "base5", seeds, ckpt, device)


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--only-sota", action="store_true", help="Skip schema & throughput sections")
    args = parser.parse_args()

    if not args.only_sota:
        dump_state_schema()
        run_throughput_and_profile()
    run_sota_baselines()


if __name__ == "__main__":
    main()

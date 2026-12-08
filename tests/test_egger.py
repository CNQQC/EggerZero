"""Comprehensive invariant, architecture, search, and end-to-end tests for EggerZero."""

from __future__ import annotations

import time
import numpy as np
import pytest
import torch
import torch.nn.functional as F

from guandan_rlcard.baselines import get_agent_class
from guandan_rlcard.baselines.random_agent import RandomAgent
from guandan_rlcard.game.game import GuandanGame
from guandan_rlcard.game.player import GuandanPlayer

from egger.agent import EggerZeroAgent
from egger.encoding import (
    ACT_DIM,
    GLOBAL_DIM,
    HistoryTracker,
    NUM_CARD_PLANES,
    card_objs_to_counts,
    encode_observation,
    encode_oracle_hands,
)
from egger.model import EggerZeroNet, ModelConfig, segmented_log_softmax, segmented_sample
from egger.search import SearchConfig, sample_consistent_worlds


class _TestPlayer(RandomAgent):
    def __init__(self, pid: int, rng: np.random.RandomState, tracker: HistoryTracker, deals: list):
        super().__init__(pid, rng)
        self.tracker = tracker
        self.deals = deals

    def on_episode_end(self, deal_summary, winner_team):
        if self.player_id == 0:
            self.deals.append((deal_summary, winner_team))
            self.tracker.reset()

    def tribute_act(self, actionLists, rank):
        act = super().tribute_act(actionLists, rank)
        from guandan_rlcard.constants import CARD_RANK_INDEX
        self.tracker.record_tribute(self.player_id, -1, act[2][0], CARD_RANK_INDEX[rank], is_back=False)
        return act

    def back_act(self, actionLists, rank, tribute_result):
        act = super().back_act(actionLists, rank, tribute_result)
        from guandan_rlcard.constants import CARD_RANK_INDEX
        self.tracker.record_tribute(self.player_id, -1, act[2][0], CARD_RANK_INDEX[rank], is_back=True)
        return act


def test_card_conservation_oracle_and_no_aliasing():
    """Verify exact 2-deck card conservation, oracle sum, and zero aliasing across multi-deal game."""
    tracker = HistoryTracker()
    deals = []
    players = [_TestPlayer(i, np.random.RandomState(200 + i), tracker, deals) for i in range(4)]
    game = GuandanGame()
    game.perfect_info = False
    game.np_random = np.random.RandomState(77)
    state, pid = game.init_game(players)

    two_decks = np.full(54, 2.0, dtype=np.float32)
    snapshots = []
    plies = 0
    while not game.is_over() and plies < 600:
        if state.get("actions") and players[pid].current_hand:
            cur_rank = int(state["rank_list"][state["play_team"]])
            tracker.sync_from_state(state, cur_rank)
            hc = card_objs_to_counts(players[pid].current_hand)
            enc = encode_observation(state, tracker, my_hand_counts=hc)
            oracle = encode_oracle_hands([p.current_hand for p in players], pid, are_strings=False)

            assert enc["card_planes"].shape == (NUM_CARD_PLANES, 54)
            assert enc["global_feat"].shape == (GLOBAL_DIM,)
            assert NUM_CARD_PLANES == 14 and GLOBAL_DIM == 96 and ACT_DIM == 180
            assert enc["action_feats"].shape == (len(state["actions"]), ACT_DIM)

            # Conservation: my_hand + unseen_other + all_4_played == 2 decks
            my_h = enc["card_planes"][0] * 2.0
            unseen = enc["card_planes"][2] * 2.0
            played_4 = enc["card_planes"][4:8].sum(axis=0) * 2.0
            np.testing.assert_allclose(my_h + unseen + played_4, two_decks, atol=1e-5)

            # Oracle sum == unseen_other
            oracle_sum = oracle.sum(axis=0) * 2.0
            np.testing.assert_allclose(oracle_sum, unseen, atol=1e-5)

            if len(snapshots) < 3:
                snapshots.append((enc["card_planes"].copy(), enc["card_planes"], enc["global_feat"].copy(), enc["global_feat"]))

            act = players[pid].step(state)
            is_lead = game.round.greater_player is None or game.round.greater_player.player_id == pid
            is_out = act[0] != "PASS" and len(act[2]) == len(players[pid].current_hand)
            tracker.record_ply(pid, act, cur_rank, is_lead, is_out)
            tracker.trace_len = len(game.round.trace) + 1
            plies += 1
        else:
            act = []
        state, pid = game.step(act)

    assert plies > 50
    for cp_copy, cp_ref, gf_copy, gf_ref in snapshots:
        np.testing.assert_array_equal(cp_copy, cp_ref)
        np.testing.assert_array_equal(gf_copy, gf_ref)


def test_model_bf16_detach_and_latency():
    """Verify BF16 forward/backward, strict zero oracle->policy gradient, and measure latency."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = ModelConfig()
    model = EggerZeroNet(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"\n[EggerZeroNet default] params = {n_params:,}")

    B = 8
    rng = np.random.default_rng(123)
    act_lens = [1, 15, 42, 120, 350, 7, 64, 210]
    L_max = 48
    cp = torch.rand(B, NUM_CARD_PLANES, 54, device=device)
    gf = torch.rand(B, GLOBAL_DIM, device=device)
    hd = torch.zeros(B, L_max, 7, dtype=torch.int16, device=device)
    hd[:, :, 0] = torch.randint(0, 4, (B, L_max), device=device)
    hd[:, :, 1] = torch.randint(0, 12, (B, L_max), device=device)
    hd[:, :, 2] = torch.randint(0, 16, (B, L_max), device=device)
    hd[:, :, 3] = torch.randint(0, 11, (B, L_max), device=device)
    hd[:, :, 4] = torch.randint(0, 3, (B, L_max), device=device)
    hd[:, :, 5] = torch.randint(0, 2, (B, L_max), device=device)
    hd[:, :, 6] = torch.randint(0, 2, (B, L_max), device=device)
    hc = torch.rand(B, L_max, 19, device=device)
    hl = torch.tensor([0, 5, 12, 48, 33, 1, 20, 40], dtype=torch.long, device=device)
    oc = torch.rand(B, 3, 54, device=device)
    af = torch.rand(sum(act_lens), ACT_DIM, device=device)
    b_idx = torch.repeat_interleave(
        torch.arange(B, device=device), torch.tensor(act_lens, device=device)
    )
    offsets = torch.zeros(B + 1, dtype=torch.long, device=device)
    offsets[1:] = torch.cumsum(torch.tensor(act_lens, device=device), dim=0)

    # 1. Strict detach test: backward ONLY from v_oracle_logits -> policy/backbone grads MUST be None or 0
    model.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
        out = model.forward_act(cp, gf, hd, hc, hl, af, b_idx, oracle_cards=oc, compute_belief=True)
    loss_ora = F.cross_entropy(out["v_oracle_logits"].float(), torch.randint(0, 6, (B,), device=device))
    loss_ora.backward()

    for name, p in model.named_parameters():
        if name.startswith("oracle_card_encoder.") or name.startswith("v_oracle_trunk.") or name.startswith("v_oracle_dist."):
            assert p.grad is not None and torch.isfinite(p.grad).all(), f"Missing grad on {name}"
        elif not name.startswith("v_oracle_match."):
            assert p.grad is None or float(p.grad.abs().max().item()) == 0.0, (
                f"Oracle gradient leaked into {name}!"
            )

    # 2. Full multi-head backward test (including Q head and v2 action residual block)
    model.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
        out = model.forward_act(cp, gf, hd, hc, hl, af, b_idx, oracle_cards=oc, compute_belief=True)
        ntp_c, ntp_r, ntp_n = model.predict_ntp(out["hist_seq"])
    lp, _ = segmented_log_softmax(out["logits"], b_idx, B)
    chosen, chosen_lp = segmented_sample(lp, b_idx, offsets, greedy=False)
    assert chosen.shape == (B,)
    assert out["q_vals"].shape == (sum(act_lens),)
    total = (
        -chosen_lp.mean()
        + out["q_vals"].float().pow(2).mean()
        + F.cross_entropy(out["v_oracle_logits"].float(), torch.zeros(B, dtype=torch.long, device=device))
        + F.cross_entropy(out["v_local_logits"].float(), torch.zeros(B, dtype=torch.long, device=device))
        + out["v_local_match"].float().pow(2).mean()
        + out["v_oracle_match"].float().pow(2).mean()
        + out["belief_logits"].float().pow(2).mean()
        + out["threat_logits"].float().pow(2).mean()
        + ntp_c.float().pow(2).mean()
        + ntp_r.float().pow(2).mean()
        + ntp_n.float().pow(2).mean()
    )
    total.backward()
    for name, p in model.named_parameters():
        if p.requires_grad:
            assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad grad on {name}"

    # 3. Latency micro-benchmark (B=1 and B=128)
    model.eval()
    with torch.no_grad():
        for b_test in (1, 128):
            cp_t = torch.rand(b_test, NUM_CARD_PLANES, 54, device=device)
            gf_t = torch.rand(b_test, GLOBAL_DIM, device=device)
            hd_t = torch.zeros(b_test, 32, 7, dtype=torch.int16, device=device)
            hc_t = torch.rand(b_test, 32, 19, device=device)
            hl_t = torch.full((b_test,), 32, dtype=torch.long, device=device)
            af_t = torch.rand(b_test * 50, ACT_DIM, device=device)
            bi_t = torch.repeat_interleave(torch.arange(b_test, device=device), 50)
            oc_t = torch.rand(b_test, 3, 54, device=device)
            for _ in range(5):
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    model.forward_act(cp_t, gf_t, hd_t, hc_t, hl_t, af_t, bi_t, oracle_cards=oc_t)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(30):
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    model.forward_act(cp_t, gf_t, hd_t, hc_t, hl_t, af_t, bi_t, oracle_cards=oc_t)
            if device.type == "cuda":
                torch.cuda.synchronize()
            dt = (time.perf_counter() - t0) / 30.0 * 1000.0
            print(f"[Latency B={b_test:3d} x 50 acts] {dt:.2f} ms/batch ({dt/b_test:.3f} ms/dec)")


def test_sample_consistent_worlds_invariants():
    """Verify Sinkhorn + descending-power world sampler hits 100% multiset & count consistency."""
    rng = np.random.default_rng(99)
    for trial in range(50):
        # Generate random true split of remaining cards across 3 seats
        n_total = int(rng.integers(3, 82))
        deck = []
        for c in range(54):
            deck.extend([c, c])
        chosen = rng.choice(deck, size=n_total, replace=False)
        true_hands = np.zeros((3, 54), dtype=np.int32)
        cuts = sorted(rng.integers(0, n_total + 1, size=2).tolist())
        splits = [chosen[: cuts[0]], chosen[cuts[0] : cuts[1]], chosen[cuts[1] :]]
        for s_i, arr in enumerate(splits):
            for c in arr:
                true_hands[s_i, int(c)] += 1
        unseen = true_hands.sum(axis=0)
        seat_counts = true_hands.sum(axis=1)
        belief_probs = rng.dirichlet([1.0, 1.0, 1.0], size=54)
        cur_rank = int(rng.integers(0, 13))

        worlds = sample_consistent_worlds(
            belief_probs, unseen, seat_counts, cur_rank, num_worlds=12, rng=rng
        )
        assert worlds.shape == (12, 3, 54)
        for k in range(12):
            np.testing.assert_array_equal(worlds[k].sum(axis=0), unseen)
            np.testing.assert_array_equal(worlds[k].sum(axis=1), seat_counts)
            assert (worlds[k] >= 0).all()


def test_history_tracker_tribute_safety_and_private_back_mask():
    """Verify receiver=-1 safety on tribute and strict private masking of back-tribute cards."""
    tr = HistoryTracker()
    tr.record_tribute(payer=0, receiver=-1, card_str="HR", cur_rank=0, is_back=False)
    assert tr.paid_tribute[0] == 1.0
    assert tr.received_tribute == [0.0, 0.0, 0.0, 0.0]

    # Seat 2 pays back-tribute to receiver 0; only seats 0 and 2 should see card rank/suit
    tr.record_tribute(payer=2, receiver=0, card_str="D5", cur_rank=0, is_back=True)
    assert tr.received_tribute[2] == 1.0
    for pid in range(4):
        disc, cont = tr.encode_history(pid)
        assert disc.shape == (2, 7)
        if pid in (0, 2):
            assert disc[1, 2] != 15
            assert float(np.abs(cont[1]).sum()) > 0.0
        else:
            assert disc[1, 2] == 15
            assert disc[1, 4] == 0
            assert float(np.abs(cont[1]).sum()) == 0.0


def test_choose_back_action_all_ranks():
    """Verify _choose_back_action handles all ranks 2..A (pairs, straights, level cards) without IndexError."""
    from egger.actor_worker import _choose_back_action

    rng = np.random.default_rng(7)
    hand = [
        "SA", "H2", "C3", "D4", "S5", "H6", "C7", "D8", "S9", "HT",
        "CJ", "DQ", "SK", "DK", "HA", "SB", "HR",
    ]
    all_ranks = ("2", "3", "4", "5", "6", "7", "8", "9", "T", "J", "Q", "K", "A")
    action_lists = [["back", c[-1], [c]] for c in hand[:10]]
    for lvl in all_ranks:
        for _ in range(5):
            act = _choose_back_action(action_lists, hand, lvl, rng)
            assert act in action_lists


def test_agent_full_game_system1_and_system2():
    """Verify EggerZeroAgent completes full 2->A games in both System-1 and System-2 search modes."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = EggerZeroNet(ModelConfig.small()).to(device).eval()
    base5_cls = get_agent_class("base5")

    for use_search in (False, True):
        scfg = SearchConfig(
            num_worlds=4,
            endgame_worlds=6,
            top_m=3,
            depth=4,
            endgame_depth=4,
            opp_temp=0.7,
            skip_prob_thresh=0.999,
        )
        players = [
            EggerZeroAgent(0, np.random.RandomState(10), model=model, device=device, use_search=use_search, search_cfg=scfg),
            base5_cls(1, np.random.RandomState(11)),
            EggerZeroAgent(2, np.random.RandomState(12), model=model, device=device, use_search=use_search, search_cfg=scfg),
            base5_cls(3, np.random.RandomState(13)),
        ]
        game = GuandanGame()
        game.perfect_info = False
        game.np_random = np.random.RandomState(42)
        state, pid = game.init_game(players)
        for p in players:
            if isinstance(p, EggerZeroAgent):
                p.attach_game(game)
        steps = 0
        while not game.is_over():
            act = players[pid].step(state)
            state, pid = game.step(act)
            steps += 1
        assert game.winner_team in (0, 1)
        assert sum(game.gwin) >= 4
        assert steps > 50


def test_fast_search_simulator_exact_equivalence():
    """Verify FastSearchGame, playable_actions_from_counts, and get_gt_actions_fast match RLCard 100%."""
    from guandan_rlcard.game.judger import GuandanJudger
    from egger.search import _hand_54_to_sorted_cards
    from egger.search_core import (
        FastSearchGame,
        _COMBO_ORDER,
        group_playable_actions_with_masks,
        playable_actions_from_counts,
    )

    def _canon(acts):
        return sorted(
            (a[0], a[1], tuple(sorted(a[2])) if isinstance(a[2], list) else a[2])
            for a in acts
        )

    rng = np.random.default_rng(2026)
    deck = [c for c in range(54) for _ in range(2)]
    for t in range(100):
        lv = t % 13
        n_cards = int(rng.integers(1, 28))
        chosen = rng.choice(deck, size=n_cards, replace=False)
        h54 = np.zeros(54, dtype=np.int32)
        for c in chosen:
            h54[int(c)] += 1
        ref = GuandanJudger.playable_actions_from_hand(_hand_54_to_sorted_cards(h54), lv)
        fast_dict = playable_actions_from_counts(h54, lv)
        fast = [a for ct in _COMBO_ORDER for a, _ in fast_dict[ct]]
        assert _canon(ref) == _canon(fast), f"Playable action mismatch at trial {t} lv={lv}"

    for d in range(10):
        game = GuandanGame()
        game.perfect_info = False
        game.np_random = np.random.RandomState(800 + d)
        players = [RandomAgent(i, np.random.RandomState(900 + d * 10 + i)) for i in range(4)]
        state, pid = game.init_game(players)
        h0 = card_objs_to_counts(players[0].current_hand)
        other_w = np.stack(
            [np.rint(card_objs_to_counts(players[i].current_hand)).astype(np.int32) for i in (1, 2, 3)]
        )
        fsg = FastSearchGame.from_live_game(
            game, 0, h0, other_w, group_playable_actions_with_masks(game.judger.playable_actions[0]), 0
        )
        tr = HistoryTracker()
        while sum(game.gwin) < 1 and not game.is_over():
            assert fsg.current_player == pid
            assert fsg.hand_lens == state["num_cards_left"]
            assert fsg.pub_greater_pid == state["greaterPos"]
            ref_acts = state["actions"]
            fast_acts = fsg.legal_actions(pid)
            assert _canon(ref_acts) == _canon(fast_acts)
            if ref_acts:
                hc = card_objs_to_counts(players[pid].current_hand)
                enc_r = encode_observation(state, tr, my_hand_counts=hc)
                obs_f = fsg.build_obs_state(pid, ref_acts)
                enc_f = encode_observation(
                    obs_f,
                    tr,
                    my_hand_counts=fsg.hands_cnt[pid].astype(np.float32),
                    consec_pass=fsg.consec_pass,
                )
                np.testing.assert_allclose(enc_f["card_planes"], enc_r["card_planes"], atol=0)
                np.testing.assert_allclose(enc_f["global_feat"], enc_r["global_feat"], atol=0)
                np.testing.assert_allclose(enc_f["action_feats"], enc_r["action_feats"], atol=0)
            act = players[pid].step(state)
            if act:
                cur_rank = int(state["rank_list"][state["play_team"]])
                is_lead = fsg.greater_pid < 0 or fsg.greater_pid == pid
                is_out = act[0] != "PASS" and len(act[2]) == fsg.hand_lens[pid]
                tr.record_ply(pid, act, cur_rank, is_lead, is_out)
            state, pid = game.step(act)
            fsg.step(act)
        assert fsg.deal_over
        assert game.gwin[fsg.winner_team] == 1


def test_bf16_cuda_graphs_and_parallel_eval_runner(tmp_path):
    """Verify BF16 CUDA-Graph inference, bit-exact BF16 IPC packing, and multi-worker eval_runner."""
    from dataclasses import asdict
    from egger.eval_runner import evaluate_matchup_fast
    from egger.eval_worker import _f32_to_bf16_i16

    # 1. Verify bit-exact NumPy f32 -> bf16_i16 round-to-nearest-even
    rng = np.random.default_rng(7)
    arr = rng.standard_normal((128, ACT_DIM)).astype(np.float32)
    packed = _f32_to_bf16_i16(arr)
    t_ref = torch.from_numpy(arr).to(dtype=torch.bfloat16)
    t_got = torch.from_numpy(packed).view(torch.bfloat16)
    assert torch.equal(t_ref, t_got)

    # 2. Save tiny checkpoint and verify System-1 ring + multi-worker System-2 eval_runner
    device = "cuda" if torch.cuda.is_available() else "cpu"
    mcfg = ModelConfig.small()
    model = EggerZeroNet(mcfg).to(device).eval()
    ckpt_path = tmp_path / "small_test.pt"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "ref_state_dict": model.state_dict(),
            "model_config": asdict(mcfg),
        },
        ckpt_path,
    )

    scfg = SearchConfig(
        num_worlds=4,
        endgame_worlds=4,
        top_m=3,
        depth=3,
        endgame_depth=4,
        skip_prob_thresh=0.99,
    )
    res_sys1 = evaluate_matchup_fast(
        f"egger_ema:{ckpt_path}",
        "random",
        num_seeds=1,
        base_seed=100,
        device=device,
        search_cfg=scfg,
        q_blend=0.5,
        workers=1,
        verbose=False,
    )
    assert res_sys1["games"] == 2 and res_sys1["deals"] >= 8

    res_sys2 = evaluate_matchup_fast(
        f"egger_search_ema:{ckpt_path}",
        f"egger_ema:{ckpt_path}",
        num_seeds=1,
        base_seed=100,
        device=device,
        search_cfg=scfg,
        q_blend=0.5,
        workers=2,
        verbose=False,
    )
    assert res_sys2["games"] == 2 and res_sys2["deals"] >= 8


def test_v2_to_v3_zero_init_expansion_equivalence():
    """Verify v2 (11/88/164) -> v3 (14/96/180) zero-init expansion is mathematically lossless."""
    from egger.model import expand_state_dict_compat

    torch.manual_seed(42)
    cfg_v2 = ModelConfig.small()
    cfg_v2.num_card_planes = 11
    cfg_v2.global_dim = 88
    cfg_v2.act_dim = 164
    m2 = EggerZeroNet(cfg_v2).eval()

    cfg_v3 = ModelConfig.small()
    assert (cfg_v3.num_card_planes, cfg_v3.global_dim, cfg_v3.act_dim) == (14, 96, 180)
    m3 = EggerZeroNet(cfg_v3).eval()
    m3.load_state_dict(expand_state_dict_compat(m3, m2.state_dict()))

    B = 4
    L = 12
    act_lens = [10, 25, 8, 17]
    cp2 = torch.randn(B, 11, 54)
    gf2 = torch.randn(B, 88)
    af2 = torch.randn(sum(act_lens), 164)
    cp3 = torch.cat([cp2, torch.randn(B, 3, 54)], dim=1)
    gf3 = torch.cat([gf2, torch.randn(B, 8)], dim=1)
    af3 = torch.cat([af2, torch.randn(sum(act_lens), 16)], dim=1)
    hd = torch.zeros(B, L, 7, dtype=torch.int16)
    hd[:, :, 0] = torch.randint(0, 4, (B, L))
    hd[:, :, 1] = torch.randint(0, 10, (B, L))
    hd[:, :, 2] = torch.randint(0, 15, (B, L))
    hd[:, :, 3] = torch.randint(0, 10, (B, L))
    hc = torch.randn(B, L, 19)
    hl = torch.tensor([0, 4, 8, 12], dtype=torch.long)
    oc = torch.randn(B, 3, 54)
    b_idx = torch.repeat_interleave(torch.arange(B), torch.tensor(act_lens))

    with torch.no_grad():
        o2 = m2.forward_act(cp2, gf2, hd, hc, hl, af2, b_idx, oracle_cards=oc, compute_belief=True)
        o3 = m3.forward_act(cp3, gf3, hd, hc, hl, af3, b_idx, oracle_cards=oc, compute_belief=True)
        for k in ("logits", "q_vals", "v_local", "v_oracle", "belief_logits", "threat_logits"):
            diff = float((o2[k] - o3[k]).abs().max().item())
            assert diff < 1e-5, f"Mismatch on {k}: max_diff={diff}"
        nll, cnt = m3.compute_partner_ntp_nll(hd, hc, hl)
        assert nll.shape == (B,) and cnt.shape == (B,)
        assert torch.isfinite(nll).all()


def test_known_cards_tracking_and_native_fast():
    """Verify public/private tribute known-card tracking, play decrement, and C++17 _native_fast."""
    from egger.encoding import CARD_STR_TO_IDX, analyze_hand_structure, cards_strs_to_counts

    tr = HistoryTracker()
    # Public tribute: seat 1 gives HR to seat 0
    tr.record_tribute(payer=1, receiver=0, card_str="HR", cur_rank=0, is_back=False)
    # Private back: seat 0 returns D5 to seat 1 (only seats 0 and 1 should know)
    tr.record_tribute(payer=0, receiver=1, card_str="D5", cur_rank=0, is_back=True)

    hr_idx = CARD_STR_TO_IDX["HR"]
    d5_idx = CARD_STR_TO_IDX["D5"]
    # Seat 0 sees seat 1 (rel=1) holding D5
    k0 = tr.known_cards_for(0)
    assert k0[0, d5_idx] == 1 and k0[0, hr_idx] == 0
    # Seat 1 sees seat 0 (rel=3) holding HR
    k1 = tr.known_cards_for(1)
    assert k1[2, hr_idx] == 1 and k1[2, d5_idx] == 0
    # Seat 2 (partner of 0) sees seat 0 (rel=2) holding HR, does NOT see D5
    k2 = tr.known_cards_for(2)
    assert k2[1, hr_idx] == 1 and k2[:, d5_idx].sum() == 0

    # Once seat 0 plays HR and seat 1 plays D5, both known entries decrement to 0
    tr.record_ply(0, ["Single", "R", ["HR"]], cur_rank=0, is_lead=True, is_out_after=False)
    tr.record_ply(1, ["Single", "5", ["D5"]], cur_rank=0, is_lead=False, is_out_after=False)
    assert tr.known_cards_for(2)[1, hr_idx] == 0
    assert tr.known_cards_for(0)[0, d5_idx] == 0

    # Verify hand structure analyzer detects a StraightFlush
    sf_hand = cards_strs_to_counts(["S3", "S4", "S5", "S6", "S7", "HA", "CA"])
    st = analyze_hand_structure(sf_hand, cur_rank=0)
    assert st.shape == (8,)
    assert st[1] >= 1.0 and st[2] >= 1.0  # has_sf & sf_count
    assert st[0] <= 3.0  # SF + pair A = 2 steps

    # Verify hard known_cards pinning in sample_consistent_worlds
    rng = np.random.default_rng(7)
    unseen = np.zeros(54, dtype=np.int32)
    unseen[:12] = 1
    unseen[53] = 1
    unseen[52] = 1
    seat_counts = np.array([5, 5, 4], dtype=np.int32)
    known = np.zeros((3, 54), dtype=np.int32)
    known[0, 53] = 1  # seat 0 definitely holds HR
    known[1, 52] = 1  # seat 1 definitely holds SB
    belief = np.full((54, 3), 1.0 / 3.0, dtype=np.float32)
    worlds = sample_consistent_worlds(
        belief, unseen, seat_counts, cur_rank=0, num_worlds=16, rng=rng, known_cards=known
    )
    assert (worlds[:, 0, 53] == 1).all()
    assert (worlds[:, 1, 52] == 1).all()
    for k in range(16):
        np.testing.assert_array_equal(worlds[k].sum(axis=0), unseen)
        np.testing.assert_array_equal(worlds[k].sum(axis=1), seat_counts)

    # Verify compute_asset_safe_mask eliminates wildcard-wasting duplicates while keeping zero-cost identical play
    from egger.encoding import encode_actions
    from egger.search_core import compute_asset_safe_mask

    hand_wc = cards_strs_to_counts(["S7", "C7", "H2", "SA", "DA", "CK", "DK"])
    acts = [
        ["Pair", "7", ["C7", "S7"]],
        ["Pair", "7", ["C7", "H2"]],
        ["Pair", "7", ["H2", "S7"]],
        ["Single", "A", ["SA"]],
    ]
    af = encode_actions(acts, hand_wc, cur_rank=0, rel_left=[7, 7, 7, 7], greater_pos=-1, self_pid=0)
    mask = compute_asset_safe_mask(acts, af)
    assert bool(mask[0]) is True
    assert bool(mask[1]) is False and bool(mask[2]) is False
    assert bool(mask[3]) is True



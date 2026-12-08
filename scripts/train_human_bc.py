"""Replay KSCB human Guandan matches (899 matches / 840K decisions) and train a Human-BC EggerZeroNet.

Usage:
    python scripts/train_human_bc.py --out weights/human_bc --epochs 4 --max-matches 899
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import random
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

_ROOT = str(Path(__file__).resolve().parent.parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from egger.encoding import (
    HIST_CONT_DIM,
    HIST_DISC_DIM,
    HistoryTracker,
    encode_observation,
)
from egger.model import EggerZeroNet, ModelConfig, segmented_log_softmax
from egger.search_core import (
    FastSearchGame,
    _WorldPlayableCache,
    action_cards_to_mask,
    hand_counts_to_mask,
    playable_actions_from_counts,
)
from egger.trainer import _compute_threat_targets

# Verified KSCB tile encoding:
# suit_nibble: 1=D, 2=H (verified heart wildcard), 3=C, 4=S
# rank_nibble: 1=A, 2=2, ..., 9=9, 10=T, 11=J, 12=Q, 13=K
# jokers: 0x5e (94)=SB, 0x5f (95)=HR
_SUIT_MAP = {1: "D", 2: "H", 3: "C", 4: "S"}
_RANK_MAP = {
    1: "A",
    2: "2",
    3: "3",
    4: "4",
    5: "5",
    6: "6",
    7: "7",
    8: "8",
    9: "9",
    10: "T",
    11: "J",
    12: "Q",
    13: "K",
}
# KSCB level int (1=A, 2=2, ..., 13=K, 14=A) -> EggerZero cur_rank (0='2' .. 11='K', 12='A')
_LVL_TO_CUR_RANK = {1: 12, 14: 12, **{r: r - 2 for r in range(2, 14)}}
# KSCB pattern ID -> EggerZero combo type
_PATTERN_TO_COMBO = {
    1: "Single",
    2: "Pair",
    3: "ThreePair",
    4: "Trips",
    5: "TwoTrips",
    6: "Straight",
    7: "ThreeWithTwo",
    8: "StraightFlush",
}


def _tile_to_card_str(tile: int) -> str:
    if tile == 94:
        return "SB"
    if tile == 95:
        return "HR"
    suit = _SUIT_MAP[tile >> 4]
    rank = _RANK_MAP[tile & 0x0F]
    return suit + rank


def _make_fast_game_from_kscb(
    hands_cnt: list[np.ndarray],
    cur_rank: int,
    rank_list: tuple[int, int],
    play_team: int,
    first_player: int,
) -> FastSearchGame:
    hand_masks = [hand_counts_to_mask(h) for h in hands_cnt]
    hand_lens = [int(h.sum()) for h in hands_cnt]
    self_playable = playable_actions_from_counts(hands_cnt[0], cur_rank)
    world_cache = _WorldPlayableCache(cur_rank, hands_cnt, 0, self_playable)
    playable: list[Any] = [self_playable, None, None, None]
    return FastSearchGame(
        cur_rank=cur_rank,
        rank_list=rank_list,
        play_team=play_team,
        hands_cnt=[h.copy() for h in hands_cnt],
        hand_masks=hand_masks,
        hand_lens=hand_lens,
        world_cache=world_cache,
        playable=playable,
        greater_pid=-1,
        greater_act=[],
        pub_greater_pid=-1,
        pub_greater_act=[],
        out_flag=[False, False, False, False],
        real_out=[False, False, False, False],
        result=[],
        pub_finished=[],
        consec_pass=0,
        current_player=first_player,
    )


def replay_kscb_round(
    round_obj: dict[str, Any],
    keep_prob: float,
    rng: np.random.Generator,
) -> tuple[list[dict[str, Any]], int, int]:
    """Replay one KSCB human round through exact FastSearchGame.

    Returns (samples, matched_decisions, total_decisions).
    """
    from egger.encoding import CARD_STR_TO_IDX

    players_meta = round_obj.get("players", [])
    res_players = round_obj.get("result", {}).get("players", [])
    if len(players_meta) != 4 or len(res_players) != 4:
        return [], 0, 0

    uid_to_seat = {p["uid"]: int(p["chair_id"]) - 1 for p in players_meta}
    if sorted(uid_to_seat.values()) != [0, 1, 2, 3]:
        return [], 0, 0

    banker_seats = [uid_to_seat[p["uid"]] for p in res_players if p.get("is_banker")]
    if not banker_seats:
        return [], 0, 0
    play_team = banker_seats[0] & 1

    # Finish order & deal outcome class per team (win_index: 1=1st, 2=2nd, 3=3rd, 0 or 4=4th/unfinished)
    win_order = sorted(
        res_players,
        key=lambda p: (4 if int(p.get("win_index", 0) or 0) <= 0 else int(p.get("win_index", 4))),
    )
    finish_seats = [uid_to_seat[p["uid"]] for p in win_order]
    winner_team = finish_seats[0] & 1
    if (finish_seats[0] + finish_seats[1]) % 2 == 0:
        gain = 3
    elif (finish_seats[0] + finish_seats[2]) % 2 == 0:
        gain = 2
    else:
        gain = 1

    events = round_obj.get("events", [])
    cur_rank = 0
    rank_list = (0, 0)
    hands_cnt = [np.zeros(54, dtype=np.int32) for _ in range(4)]
    dealt_seats = 0
    tracker = HistoryTracker()
    play_events: list[tuple[int, int, list[int], int]] = []
    tribute_transfers: list[dict[str, Any]] = []
    resist = False

    for ev in events:
        eid = ev.get("event_id")
        if eid == 1:
            if ev.get("uid") in uid_to_seat:
                play_team = uid_to_seat[ev["uid"]] & 1
            if ev.get("tiles"):
                t = ev["tiles"]
                lvl_b = _LVL_TO_CUR_RANK.get(int(t[0]), 0)
                lvl_o = _LVL_TO_CUR_RANK.get(int(t[1]), 0) if len(t) > 1 else lvl_b
                cur_rank = lvl_b
                rank_list = (lvl_b, lvl_o) if play_team == 0 else (lvl_o, lvl_b)
            elif isinstance(ev.get("data"), dict) and "hostteam" in ev["data"]:
                d = ev["data"]
                lvl_b = _LVL_TO_CUR_RANK.get(int(d["hostteam"].get("level", 2)), 0)
                lvl_o = _LVL_TO_CUR_RANK.get(int(d.get("guestteam", {}).get("level", 2)), 0)
                cur_rank = lvl_b
                rank_list = (lvl_b, lvl_o) if play_team == 0 else (lvl_o, lvl_b)
        elif eid == 2 and ev.get("uid") in uid_to_seat:
            seat = uid_to_seat[ev["uid"]]
            hands_cnt[seat].fill(0)
            for tile in ev.get("tiles", []):
                hands_cnt[seat][CARD_STR_TO_IDX[_tile_to_card_str(int(tile))]] += 1
            dealt_seats += 1
        elif eid == 5:
            resist = True
        elif eid == 8 and isinstance(ev.get("data"), list):
            tribute_transfers.extend(ev["data"])
        elif eid == 3 and ev.get("uid") in uid_to_seat:
            play_events.append(
                (3, uid_to_seat[ev["uid"]], list(ev.get("tiles", [])), int(ev.get("pattern", 0)))
            )
        elif eid == 4 and ev.get("uid") in uid_to_seat:
            play_events.append((4, uid_to_seat[ev["uid"]], [], 0))

    if dealt_seats != 4 or not play_events:
        return [], 0, 0

    # Apply tribute & back-tribute transfers to initial hands + HistoryTracker
    if resist:
        tracker.record_resist()
    for tr in tribute_transfers:
        f_uid = tr.get("from")
        t_uid = tr.get("uid")
        tile = tr.get("tile")
        t_type = int(tr.get("type", 2))
        if f_uid in uid_to_seat and t_uid in uid_to_seat and tile is not None:
            payer = uid_to_seat[f_uid]
            recv = uid_to_seat[t_uid]
            c_str = _tile_to_card_str(int(tile))
            c_idx = CARD_STR_TO_IDX[c_str]
            if hands_cnt[payer][c_idx] > 0:
                hands_cnt[payer][c_idx] -= 1
                hands_cnt[recv][c_idx] += 1
            is_back = t_type == 1
            tracker.record_tribute(payer, recv, c_str, cur_rank, is_back=is_back)

    first_actor = play_events[0][1]
    fg = _make_fast_game_from_kscb(hands_cnt, cur_rank, rank_list, play_team, first_actor)

    samples: list[dict[str, Any]] = []
    matched = 0
    total = 0

    for eid, actor, tiles, pattern in play_events:
        if fg.deal_over:
            break
        # Advance empty wind-follow seats automatically
        guard = 0
        while not fg.deal_over and fg.hand_lens[fg.current_player] == 0 and guard < 8:
            fg.step([])
            guard += 1
        if fg.deal_over or fg.current_player != actor:
            # Rule edge mismatch (e.g. slight regional wind-follow/tie diff); stop this round cleanly
            break

        total += 1
        acts = fg.legal_actions(actor)
        if not acts:
            break

        chosen_idx = -1
        if eid == 4:
            for i, a in enumerate(acts):
                if a[0] == "PASS":
                    chosen_idx = i
                    break
        else:
            played_strs = [_tile_to_card_str(int(t)) for t in tiles]
            target_mask = action_cards_to_mask(played_strs)
            want_combo = _PATTERN_TO_COMBO.get(pattern, "")
            cands: list[int] = []
            for i, a in enumerate(acts):
                if a[0] != "PASS" and action_cards_to_mask(a[2]) == target_mask:
                    cands.append(i)
            if len(cands) == 1:
                chosen_idx = cands[0]
            elif len(cands) > 1:
                chosen_idx = cands[0]
                if want_combo:
                    for i in cands:
                        if acts[i][0] == want_combo:
                            chosen_idx = i
                            break

        if chosen_idx < 0:
            break

        matched += 1
        chosen_act = acts[chosen_idx]
        if len(acts) > 1 and (keep_prob >= 1.0 or rng.random() < keep_prob):
            obs_state = fg.build_obs_state(actor, acts)
            hc = fg.hands_cnt[actor].astype(np.float32)
            enc = encode_observation(
                obs_state,
                tracker,
                my_hand_counts=hc,
                consec_pass=fg.consec_pass,
            )
            my_team = actor & 1
            y_deal = (2 + gain) if my_team == winner_team else (3 - gain)
            samples.append(
                {
                    "card_planes": enc["card_planes"].astype(np.float16),
                    "global_feat": enc["global_feat"].astype(np.float32),
                    "hist_disc": enc["hist_disc"],
                    "hist_cont": enc["hist_cont"].astype(np.float16),
                    "action_feats": enc["action_feats"].astype(np.float16),
                    "oracle_cards": fg.oracle_hands(actor).astype(np.float16),
                    "action_idx": int(chosen_idx),
                    "y_deal": int(y_deal),
                }
            )

        is_lead = fg.greater_pid < 0 or fg.greater_pid == actor
        is_out = chosen_act[0] != "PASS" and len(chosen_act[2]) == fg.hand_lens[actor]
        tracker.record_ply(actor, chosen_act, cur_rank, is_lead, is_out)
        fg.step(chosen_act)

    return samples, matched, total


def _collate_bc(items: list[dict[str, Any]], device: torch.device) -> dict[str, Any]:
    B = len(items)
    cp = torch.from_numpy(np.stack([x["card_planes"] for x in items])).to(
        device=device, dtype=torch.float32, non_blocking=True
    )
    gf = torch.from_numpy(np.stack([x["global_feat"] for x in items])).to(
        device=device, dtype=torch.float32, non_blocking=True
    )
    oc = torch.from_numpy(np.stack([x["oracle_cards"] for x in items])).to(
        device=device, dtype=torch.float32, non_blocking=True
    )
    lens = [int(x["hist_disc"].shape[0]) for x in items]
    max_l = max(lens) if lens else 0
    hd_np = np.zeros((B, max_l, HIST_DISC_DIM), dtype=np.int16)
    hc_np = np.zeros((B, max_l, HIST_CONT_DIM), dtype=np.float16)
    for i, x in enumerate(items):
        li = lens[i]
        if li > 0:
            hd_np[i, :li] = x["hist_disc"]
            hc_np[i, :li] = x["hist_cont"]
    hd = torch.from_numpy(hd_np).to(device=device, non_blocking=True)
    hc = torch.from_numpy(hc_np).to(device=device, dtype=torch.float32, non_blocking=True)
    hl = torch.tensor(lens, dtype=torch.long, device=device)

    act_list = [x["action_feats"] for x in items]
    act_lens = [int(a.shape[0]) for a in act_list]
    max_a = max(act_lens) if act_lens else 1
    af = torch.from_numpy(np.concatenate(act_list, axis=0)).to(
        device=device, dtype=torch.float32, non_blocking=True
    )
    offs_np = np.zeros(B + 1, dtype=np.int64)
    np.cumsum(act_lens, out=offs_np[1:])
    offsets = torch.from_numpy(offs_np).to(device=device, non_blocking=True)
    b_idx = torch.repeat_interleave(
        torch.arange(B, device=device, dtype=torch.long),
        torch.tensor(act_lens, device=device, dtype=torch.long),
    )
    a_idx = torch.tensor([x["action_idx"] for x in items], dtype=torch.long, device=device)
    y_deal = torch.tensor([x["y_deal"] for x in items], dtype=torch.long, device=device)
    return {
        "card_planes": cp,
        "global_feat": gf,
        "oracle_cards": oc,
        "hist_disc": hd,
        "hist_cont": hc,
        "hist_len": hl,
        "action_feats": af,
        "batch_idx": b_idx,
        "offsets": offsets,
        "max_actions": max_a,
        "action_idx": a_idx,
        "y_deal": y_deal,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Train Human-BC EggerZeroNet from KSCB human dataset")
    p.add_argument("--data", type=str, default="data/kscb/guandan_matches.jsonl.gz")
    p.add_argument("--out", type=str, default="weights/human_bc")
    p.add_argument("--skip-matches", type=int, default=0, help="Skip first N matches (for strictly disjoint blind human models)")
    p.add_argument("--max-matches", type=int, default=400, help="Number of human matches to replay")
    p.add_argument("--val-matches", type=int, default=40, help="Held-out validation matches")
    p.add_argument("--keep-prob", type=float, default=1.0)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--small", action="store_true", help="Use compact ModelConfig.small()")
    p.add_argument("--seed", type=int, default=2026)
    args = p.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(args.seed)
    train_samples: list[dict[str, Any]] = []
    val_samples: list[dict[str, Any]] = []
    tot_matched = 0
    tot_dec = 0
    tot_rounds = 0
    t0 = time.perf_counter()

    start_m = int(args.skip_matches)
    end_m = start_m + args.max_matches + args.val_matches
    val_start_m = start_m + args.max_matches
    with gzip.open(args.data, "rt", encoding="utf-8") as f:
        for m_idx, line in enumerate(f):
            if m_idx < start_m:
                continue
            if m_idx >= end_m:
                break
            match = json.loads(line)
            is_val = m_idx >= val_start_m
            for rnd in match.get("rounds", []):
                tot_rounds += 1
                s_list, m_cnt, d_cnt = replay_kscb_round(
                    rnd, keep_prob=1.0 if is_val else args.keep_prob, rng=rng
                )
                tot_matched += m_cnt
                tot_dec += d_cnt
                if is_val:
                    val_samples.extend(s_list)
                else:
                    train_samples.extend(s_list)
            rel_m = m_idx - start_m + 1
            if rel_m % 50 == 0:
                print(
                    f"[KSCB replay] {rel_m}/{args.max_matches + args.val_matches} matches | rounds={tot_rounds} "
                    f"| matched={tot_matched}/{tot_dec} ({tot_matched/max(1,tot_dec):.1%}) "
                    f"| train={len(train_samples):,} val={len(val_samples):,} | {time.perf_counter()-t0:.1f}s",
                    flush=True,
                )

    print(
        f"[KSCB replay DONE] train={len(train_samples):,} val={len(val_samples):,} "
        f"match_rate={tot_matched/max(1,tot_dec):.2%} in {time.perf_counter()-t0:.1f}s",
        flush=True,
    )

    mcfg = ModelConfig.small() if args.small else ModelConfig()
    model = EggerZeroNet(mcfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-3)
    steps_per_epoch = max(1, len(train_samples) // args.batch_size)
    total_steps = steps_per_epoch * args.epochs
    best_top1 = -1.0
    step_num = 0

    for ep in range(1, args.epochs + 1):
        model.train()
        # Length-bucketed mini-batches for high BF16 Transformer throughput
        keys = np.array(
            [x["hist_disc"].shape[0] + int(rng.integers(0, 16)) for x in train_samples],
            dtype=np.int32,
        )
        order = np.argsort(keys, kind="mergesort")
        mbs = [
            order[s : s + args.batch_size]
            for s in range(0, len(order), args.batch_size)
            if len(order) - s >= 16
        ]
        rng.shuffle(mbs)

        t_ep = time.perf_counter()
        loss_sum = ce_sum = bel_sum = v_sum = 0.0
        for mb_idx in mbs:
            step_num += 1
            prog = min(1.0, step_num / max(1, total_steps))
            lr_now = args.lr * (0.1 + 0.45 * (1.0 + math.cos(math.pi * prog)))
            for pg in opt.param_groups:
                pg["lr"] = lr_now

            sub = [train_samples[int(i)] for i in mb_idx]
            batch = _collate_bc(sub, device)
            B = len(sub)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                out = model.forward_act(
                    batch["card_planes"],
                    batch["global_feat"],
                    batch["hist_disc"],
                    batch["hist_cont"],
                    batch["hist_len"],
                    batch["action_feats"],
                    batch["batch_idx"],
                    oracle_cards=batch["oracle_cards"],
                    compute_belief=True,
                    offsets=batch["offsets"],
                    max_actions=batch["max_actions"],
                )
                ntp_c, ntp_r, ntp_n = model.predict_ntp(out["hist_seq"])

            log_probs, _ = segmented_log_softmax(out["logits"], batch["batch_idx"], B)
            chosen_global = batch["offsets"][:-1] + batch["action_idx"]
            ce_loss = -log_probs[chosen_global].mean()

            q_tgt = model.outcome_values[batch["y_deal"]]
            q_loss = F.smooth_l1_loss(out["q_vals"][chosen_global].float(), q_tgt, beta=0.5)

            v_loc_loss = F.cross_entropy(out["v_local_logits"].float(), batch["y_deal"], label_smoothing=0.05)
            v_ora_loss = F.cross_entropy(out["v_oracle_logits"].float(), batch["y_deal"], label_smoothing=0.05)

            cnt_3 = batch["oracle_cards"].float().permute(0, 2, 1) * 2.0
            unseen = cnt_3.sum(dim=-1)
            target_dist = cnt_3 / unseen.unsqueeze(-1).clamp_min(1.0)
            log_p_b = F.log_softmax(out["belief_logits"].float(), dim=-1)
            bel_loss = (-(target_dist * log_p_b).sum(dim=-1) * unseen).sum() / unseen.sum().clamp_min(1.0)

            threat_tgt = _compute_threat_targets(batch["oracle_cards"], batch["card_planes"])
            thr_loss = F.binary_cross_entropy_with_logits(out["threat_logits"].float(), threat_tgt)

            L = batch["hist_disc"].size(1)
            if L > 0:
                valid = torch.arange(L, device=device).unsqueeze(0) < batch["hist_len"].unsqueeze(1)
                if valid.any():
                    vf = valid.view(-1)
                    hd = batch["hist_disc"].long()
                    ntp_loss = (
                        F.cross_entropy(ntp_c.float().view(-1, ntp_c.size(-1))[vf], hd[:, :, 1].reshape(-1)[vf])
                        + F.cross_entropy(ntp_r.float().view(-1, ntp_r.size(-1))[vf], hd[:, :, 2].reshape(-1)[vf])
                        + F.cross_entropy(ntp_n.float().view(-1, ntp_n.size(-1))[vf], hd[:, :, 3].reshape(-1)[vf])
                    ) / 3.0
                else:
                    ntp_loss = torch.zeros((), device=device)
            else:
                ntp_loss = torch.zeros((), device=device)

            loss = (
                ce_loss
                + 0.25 * q_loss
                + 0.35 * v_loc_loss
                + 0.35 * v_ora_loss
                + 0.35 * bel_loss
                + 0.08 * thr_loss
                + 0.10 * ntp_loss
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            loss_sum += float(loss.item())
            ce_sum += float(ce_loss.item())
            bel_sum += float(bel_loss.item())
            v_sum += float(v_loc_loss.item())

        # Validation Top-1 and Top-3 human action match rate
        model.eval()
        val_top1 = 0
        val_top3 = 0
        val_ce = 0.0
        val_n = 0
        with torch.inference_mode():
            for s in range(0, len(val_samples), args.batch_size):
                sub = val_samples[s : s + args.batch_size]
                batch = _collate_bc(sub, device)
                B = len(sub)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    out = model.forward_act(
                        batch["card_planes"],
                        batch["global_feat"],
                        batch["hist_disc"],
                        batch["hist_cont"],
                        batch["hist_len"],
                        batch["action_feats"],
                        batch["batch_idx"],
                        offsets=batch["offsets"],
                        max_actions=batch["max_actions"],
                    )
                lp, _ = segmented_log_softmax(out["logits"], batch["batch_idx"], B)
                offs = batch["offsets"].cpu().numpy()
                lp_np = lp.cpu().numpy()
                tgt_np = batch["action_idx"].cpu().numpy()
                for i in range(B):
                    seg = lp_np[offs[i] : offs[i + 1]]
                    t_i = int(tgt_np[i])
                    val_ce -= float(seg[t_i])
                    if int(np.argmax(seg)) == t_i:
                        val_top1 += 1
                    k = min(3, seg.size)
                    if t_i in np.argpartition(seg, -k)[-k:]:
                        val_top3 += 1
                    val_n += 1

        top1_acc = val_top1 / max(1, val_n)
        top3_acc = val_top3 / max(1, val_n)
        val_ce_avg = val_ce / max(1, val_n)
        print(
            f"[Epoch {ep}/{args.epochs}] {time.perf_counter()-t_ep:.1f}s | "
            f"train_ce={ce_sum/len(mbs):.3f} bel={bel_sum/len(mbs):.3f} vloc={v_sum/len(mbs):.3f} | "
            f"val_ce={val_ce_avg:.3f} val_top1={top1_acc:.2%} val_top3={top3_acc:.2%}",
            flush=True,
        )
        if top1_acc > best_top1:
            best_top1 = top1_acc
            ckpt = {
                "model_state_dict": model.state_dict(),
                "ref_state_dict": model.state_dict(),
                "model_config": asdict(mcfg),
                "val_top1": top1_acc,
                "val_top3": top3_acc,
                "val_ce": val_ce_avg,
                "epoch": ep,
            }
            torch.save(ckpt, out_dir / "best.pt")

    print(f"[Human-BC DONE] Saved best checkpoint to {out_dir / 'best.pt'} (val_top1={best_top1:.2%})")


if __name__ == "__main__":
    main()

"""EggerZero neural architecture: 2D Suit-Rank ConvNet + RoPE Causal Transformer +
Rao-Blackwellized On-Policy Oracle Critic + 54-Card Exact Belief + Next-Ply World Model.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from egger.encoding import (
    ACT_DIM,
    GLOBAL_DIM,
    HIST_COMBO_TYPES,
    HIST_CONT_DIM,
    MAX_HIST_LEN,
    NUM_CARD_PLANES,
    NUM_CARDS_KIND,
)

# Normalized deal rewards corresponding to 6 outcomes:
# 0: -3 (double-down loss), 1: -2 (1st+3rd loss), 2: -1 (1st+4th loss),
# 3: +1 (1st+4th win), 4: +2 (1st+3rd win), 5: +3 (double-down win)
OUTCOME_VALUES = (-1.0, -2.0 / 3.0, -1.0 / 3.0, 1.0 / 3.0, 2.0 / 3.0, 1.0)


@dataclass
class ModelConfig:
    card_channels: int = 64
    card_blocks: int = 3
    d_model: int = 256
    n_layers: int = 6
    n_heads: int = 8
    d_ff: int = 688
    state_dim: int = 384
    act_hidden: int = 192
    pol_hidden: int = 256
    pol_ff: int = 384
    oracle_channels: int = 64
    max_hist_len: int = MAX_HIST_LEN
    num_card_planes: int = NUM_CARD_PLANES
    global_dim: int = GLOBAL_DIM
    act_dim: int = ACT_DIM

    @classmethod
    def small(cls) -> ModelConfig:
        """Compact preset for fast CPU/GPU unit tests."""
        return cls(
            card_channels=32,
            card_blocks=2,
            d_model=128,
            n_layers=2,
            n_heads=4,
            d_ff=352,
            state_dim=192,
            act_hidden=96,
            pol_hidden=128,
            pol_ff=192,
            oracle_channels=32,
        )


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.weight if self.weight.dtype == x.dtype else self.weight.to(x.dtype)
        return F.rms_norm(x, (x.shape[-1],), w, self.eps)


class SwiGLU(nn.Module):
    def __init__(self, dim: int, hidden_dim: int, out_dim: Optional[int] = None) -> None:
        super().__init__()
        out_dim = out_dim or dim
        self.w_gate_up = nn.Linear(dim, hidden_dim * 2, bias=False)
        self.w_down = nn.Linear(hidden_dim, out_dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.w_gate_up(x).chunk(2, dim=-1)
        return self.w_down(F.silu(gate) * up)


class SwiGLUResBlock(nn.Module):
    def __init__(self, dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.norm = RMSNorm(dim)
        self.ffn = SwiGLU(dim, hidden_dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.ffn(self.norm(x))


def _build_rope_cache(seq_len: int, head_dim: int, base: float = 10000.0) -> tuple[torch.Tensor, torch.Tensor]:
    half = head_dim // 2
    inv_freq = 1.0 / (base ** (torch.arange(0, half, dtype=torch.float32) / half))
    pos = torch.arange(seq_len, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)  # [seq_len, half]
    return torch.cos(freqs), torch.sin(freqs)


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: [B, H, S, D], cos/sin: [S, D//2] or pre-sliced [1, 1, S, D//2]
    if cos.ndim == 2:
        S = x.size(2)
        c = cos[:S]
        s = sin[:S]
        if c.dtype != x.dtype or c.device != x.device:
            c = c.to(dtype=x.dtype, device=x.device)
            s = s.to(dtype=x.dtype, device=x.device)
        c = c.unsqueeze(0).unsqueeze(0)
        s = s.unsqueeze(0).unsqueeze(0)
    else:
        c = cos
        s = sin
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([x1 * c - x2 * s, x2 * c + x1 * s], dim=-1)


class CausalTransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.norm1 = RMSNorm(d_model)
        self.qkv = nn.Linear(d_model, d_model * 3, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.norm2 = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, d_ff, d_model)

    def forward(self, x: torch.Tensor, rope_cos: torch.Tensor, rope_sin: torch.Tensor) -> torch.Tensor:
        B, S, D = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(B, S, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = self.q_norm(q).transpose(1, 2)  # [B, H, S, Dh]
        k = self.k_norm(k).transpose(1, 2)
        v = v.transpose(1, 2)
        q = _apply_rope(q, rope_cos, rope_sin)
        k = _apply_rope(k, rope_cos, rope_sin)
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        attn = attn.transpose(1, 2).contiguous().view(B, S, D)
        x = x + self.proj(attn)
        x = x + self.ffn(self.norm2(x))
        return x


class SuitRankResBlock(nn.Module):
    """Residual block over [B, C, 4, 13] combining 1x5 rank conv and 4x1 suit pool."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.rank_conv = nn.Conv2d(channels, channels, kernel_size=(1, 5), padding=(0, 2), bias=False)
        self.suit_conv = nn.Conv2d(channels, channels, kernel_size=(4, 1), padding=0, bias=False)
        self.fuse = nn.Conv2d(channels, channels, kernel_size=1, bias=False)
        self.norm = nn.GroupNorm(num_groups=8 if channels >= 8 else 1, num_channels=channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        r = self.rank_conv(h)
        s = self.suit_conv(h).expand(-1, -1, 4, -1)
        out = self.fuse(F.silu(r + s))
        return x + out


class CardPlaneEncoder(nn.Module):
    """Encodes [B, C_in, 54] into per-card [B, 54, C] and summary [B, out_dim]."""

    def __init__(self, in_channels: int, channels: int, num_blocks: int, out_dim: int) -> None:
        super().__init__()
        self.channels = channels
        self.stem = nn.Conv2d(in_channels, channels, kernel_size=1, bias=False)
        self.blocks = nn.ModuleList([SuitRankResBlock(channels) for _ in range(num_blocks)])
        self.joker_mlp = nn.Sequential(
            nn.Linear(in_channels + channels, channels),
            nn.SiLU(),
            nn.Linear(channels, channels),
        )
        self.rank_proj = nn.Linear(13 * channels, out_dim // 2)
        self.summary_proj = nn.Linear(channels * 2 + out_dim // 2, out_dim)

    def forward(self, card_planes: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B, C_in, _ = card_planes.shape
        suited = card_planes[:, :, :52].view(B, C_in, 4, 13)
        h = self.stem(suited)
        for blk in self.blocks:
            h = blk(h)

        # Per-card suited embeddings [B, 52, C]
        suited_flat = h.permute(0, 2, 3, 1).contiguous().view(B, 52, self.channels)
        suited_mean = suited_flat.mean(dim=1)  # [B, C]

        # Joker embeddings [B, 2, C]
        jokers = card_planes[:, :, 52:].transpose(1, 2)  # [B, 2, C_in]
        joker_in = torch.cat([jokers, suited_mean.unsqueeze(1).expand(-1, 2, -1)], dim=-1)
        joker_emb = self.joker_mlp(joker_in)  # [B, 2, C]

        per_card_ctx = torch.cat([suited_flat, joker_emb], dim=1)  # [B, 54, C]

        # Pooled summary [B, out_dim]
        mean_pool = per_card_ctx.mean(dim=1)
        max_pool = per_card_ctx.amax(dim=1)
        suit_collapsed = h.mean(dim=2).permute(0, 2, 1).contiguous().view(B, 13 * self.channels)
        rank_feat = F.silu(self.rank_proj(suit_collapsed))
        summary = F.silu(self.summary_proj(torch.cat([mean_pool, max_pool, rank_feat], dim=-1)))
        return per_card_ctx, summary


class HistoryEncoder(nn.Module):
    """Causal RoPE + QK-Norm Transformer over 1-ply-per-token game history."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.d_model = cfg.d_model
        self.emb_actor = nn.Embedding(4, 32)
        self.emb_combo = nn.Embedding(len(HIST_COMBO_TYPES), 48)
        self.emb_rank = nn.Embedding(16, 48)
        self.emb_ncards = nn.Embedding(11, 32)
        self.emb_wc = nn.Embedding(3, 16)
        self.emb_lead = nn.Embedding(2, 16)
        self.emb_out = nn.Embedding(2, 16)
        self.cont_proj = nn.Linear(HIST_CONT_DIM, 48)
        self.in_proj = nn.Linear(208 + 48, cfg.d_model)
        self.bos_token = nn.Parameter(torch.randn(1, 1, cfg.d_model) * 0.02)

        self.blocks = nn.ModuleList(
            [CausalTransformerBlock(cfg.d_model, cfg.n_heads, cfg.d_ff) for _ in range(cfg.n_layers)]
        )
        self.out_norm = RMSNorm(cfg.d_model)

        head_dim = cfg.d_model // cfg.n_heads
        cos, sin = _build_rope_cache(cfg.max_hist_len + 8, head_dim)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

    def forward(
        self,
        hist_disc: torch.Tensor,
        hist_cont: torch.Tensor,
        hist_len: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, L, _ = hist_disc.shape
        bos = self.bos_token.expand(B, 1, -1)
        if L > 0:
            d_long = hist_disc.long()
            tok = torch.cat(
                [
                    self.emb_actor(d_long[:, :, 0]),
                    self.emb_combo(d_long[:, :, 1]),
                    self.emb_rank(d_long[:, :, 2]),
                    self.emb_ncards(d_long[:, :, 3]),
                    self.emb_wc(d_long[:, :, 4]),
                    self.emb_lead(d_long[:, :, 5]),
                    self.emb_out(d_long[:, :, 6]),
                    F.silu(self.cont_proj(hist_cont)),
                ],
                dim=-1,
            )
            seq = torch.cat([bos, self.in_proj(tok)], dim=1)  # [B, L+1, D]
        else:
            seq = bos

        S = seq.size(1)
        c = self.rope_cos[:S]
        s = self.rope_sin[:S]
        if c.dtype != seq.dtype or c.device != seq.device:
            c = c.to(dtype=seq.dtype, device=seq.device)
            s = s.to(dtype=seq.dtype, device=seq.device)
        c = c.unsqueeze(0).unsqueeze(0)
        s = s.unsqueeze(0).unsqueeze(0)
        for blk in self.blocks:
            seq = blk(seq, c, s)
        seq = self.out_norm(seq)

        idx = hist_len.long().clamp(min=0, max=seq.size(1) - 1)
        hist_ctx = seq[torch.arange(B, device=seq.device), idx]
        return hist_ctx, seq


class EggerZeroNet(nn.Module):
    """Full EggerZero architecture with Policy, Local Value, Oracle Critic, Belief, and NTP."""

    def __init__(self, cfg: Optional[ModelConfig] = None) -> None:
        super().__init__()
        self.cfg = cfg or ModelConfig()
        c = self.cfg

        self.register_buffer(
            "outcome_values",
            torch.tensor(OUTCOME_VALUES, dtype=torch.float32),
            persistent=False,
        )

        self.card_encoder = CardPlaneEncoder(c.num_card_planes, c.card_channels, c.card_blocks, c.d_model)
        self.history_encoder = HistoryEncoder(c)
        self.global_mlp = nn.Sequential(
            nn.Linear(c.global_dim, 128),
            nn.SiLU(),
            nn.Linear(128, 128),
        )
        self.state_fuse = nn.Sequential(
            nn.Linear(c.d_model * 2 + 128, c.state_dim),
            SwiGLUResBlock(c.state_dim, c.state_dim * 2),
            SwiGLUResBlock(c.state_dim, c.state_dim * 2),
            RMSNorm(c.state_dim),
        )

        # 1. Factored Gated Variable-action Policy & Q Head (zero [N_act, 54, C] gather)
        self.pol_state_val = nn.Linear(c.state_dim, c.pol_hidden)
        self.pol_state_gate = nn.Linear(c.state_dim, c.pol_hidden)
        self.pol_act_mlp = nn.Sequential(
            nn.Linear(c.act_dim, c.pol_hidden),
            nn.SiLU(),
            nn.Linear(c.pol_hidden, c.pol_hidden),
        )
        self.pol_card_proj = nn.Linear(c.card_channels, c.pol_hidden, bias=False)
        self.pol_res = SwiGLUResBlock(c.pol_hidden, c.pol_ff)
        self.pol_norm = RMSNorm(c.pol_hidden)
        self.pol_out = nn.Linear(c.pol_hidden, 1)
        self.q_out = nn.Linear(c.pol_hidden, 1)

        # 2. Local Distributional Value Head
        self.v_local_trunk = nn.Sequential(
            nn.Linear(c.state_dim, 256),
            nn.SiLU(),
            nn.Linear(256, 256),
            nn.SiLU(),
        )
        self.v_local_dist = nn.Linear(256, 6)
        self.v_local_match = nn.Linear(256, 1)

        # 3. Rao-Blackwellized On-Policy Oracle Critic (strictly detached from local trunk)
        self.oracle_card_encoder = CardPlaneEncoder(
            c.num_card_planes + 3, c.oracle_channels, 2, c.d_model
        )
        oracle_in = c.d_model + c.state_dim + c.global_dim
        self.v_oracle_trunk = nn.Sequential(
            nn.Linear(oracle_in, c.state_dim),
            SwiGLUResBlock(c.state_dim, c.state_dim * 2),
            SwiGLUResBlock(c.state_dim, c.state_dim * 2),
            RMSNorm(c.state_dim),
        )
        self.v_oracle_dist = nn.Linear(c.state_dim, 6)
        self.v_oracle_match = nn.Linear(c.state_dim, 1)

        # 4. Exact 54-Card Belief Head + Threat Head
        self.card_pos_emb = nn.Parameter(torch.randn(1, NUM_CARDS_KIND, 32) * 0.02)
        self.belief_state_proj = nn.Linear(c.state_dim, 128)
        self.belief_mlp = nn.Sequential(
            nn.Linear(c.card_channels + 128 + 32, 160),
            nn.SiLU(),
            nn.Linear(160, 128),
            nn.SiLU(),
            nn.Linear(128, 3),
        )
        self.threat_head = nn.Sequential(
            nn.Linear(c.state_dim, 128),
            nn.SiLU(),
            nn.Linear(128, 9),
        )

        # 5. Next-Ply World-Model Head (over history sequence)
        self.ntp_combo = nn.Linear(c.d_model, len(HIST_COMBO_TYPES))
        self.ntp_rank = nn.Linear(c.d_model, 16)
        self.ntp_ncards = nn.Linear(c.d_model, 11)
        self._bf16_weights: bool = False
        self._cg_cache: Optional[_CudaGraphInferenceCache] = None

    def to_inference_bf16(self, use_cuda_graphs: bool = True) -> EggerZeroNet:
        """Convert weights and RoPE caches to pure BF16 for fast CUDA inference (keeps outcome_values FP32)."""
        self.eval()
        for p in self.parameters():
            p.requires_grad_(False)
        self.to(dtype=torch.bfloat16)
        self.outcome_values = self.outcome_values.float()
        self._bf16_weights = True
        dev = next(self.parameters()).device
        if use_cuda_graphs and dev.type == "cuda":
            self._cg_cache = _CudaGraphInferenceCache(self, dev)
        else:
            self._cg_cache = None
        return self

    def encode_local_state(
        self,
        card_planes: torch.Tensor,
        global_feat: torch.Tensor,
        hist_disc: torch.Tensor,
        hist_cont: torch.Tensor,
        hist_len: torch.Tensor,
        hist_group_idx: Optional[torch.Tensor] = None,
    ) -> dict[str, torch.Tensor]:
        if (
            self._cg_cache is not None
            and not self.training
            and not torch.is_grad_enabled()
            and card_planes.is_cuda
            and card_planes.dtype == torch.bfloat16
        ):
            return self._cg_cache.encode_local_state(
                card_planes, global_feat, hist_disc, hist_cont, hist_len, hist_group_idx
            )
        per_card_ctx, card_summary = self.card_encoder(card_planes)
        hist_ctx, hist_seq = self.history_encoder(hist_disc, hist_cont, hist_len)
        if hist_group_idx is not None:
            hist_ctx = hist_ctx[hist_group_idx]
        g_emb = F.silu(self.global_mlp(global_feat))
        state_ctx = self.state_fuse(torch.cat([card_summary, hist_ctx, g_emb], dim=-1))
        return {
            "state_ctx": state_ctx,
            "per_card_ctx": per_card_ctx,
            "hist_seq": hist_seq,
        }

    def score_actions(
        self,
        state_ctx: torch.Tensor,
        per_card_ctx: torch.Tensor,
        action_feats: torch.Tensor,
        action_batch_idx: torch.Tensor,
        offsets: Optional[torch.Tensor] = None,
        max_actions: Optional[int] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Score N_act packed variable-length legal actions -> (logits [N_act], q_vals [N_act])."""
        B = state_ctx.size(0)
        if B == 1:
            act_card_emb = torch.matmul(action_feats[:, :54].to(per_card_ctx.dtype), per_card_ctx[0])
            s_val = self.pol_state_val(state_ctx)
            s_gate = torch.sigmoid(self.pol_state_gate(state_ctx))
            a_val = self.pol_act_mlp(action_feats)
            c_val = self.pol_card_proj(act_card_emb)
            h0 = F.silu(s_val + a_val + c_val) * s_gate
            h = self.pol_norm(self.pol_res(h0))
            return self.pol_out(h).squeeze(-1), self.q_out(h).squeeze(-1)

        N_act = action_feats.size(0)
        if offsets is None:
            counts = torch.bincount(action_batch_idx, minlength=B)
            offsets = torch.zeros(B + 1, dtype=torch.long, device=action_feats.device)
            offsets[1:] = torch.cumsum(counts, dim=0)

        if max_actions is None:
            lengths = offsets[1:] - offsets[:-1]
            max_A = max(1, int(lengths.max().item()))
        else:
            max_A = max(1, int(max_actions))
        local_idx = torch.arange(N_act, device=action_feats.device, dtype=torch.long) - offsets[action_batch_idx]

        act_pad = torch.zeros(
            (B, max_A, NUM_CARDS_KIND), device=action_feats.device, dtype=per_card_ctx.dtype
        )
        act_pad[action_batch_idx, local_idx] = action_feats[:, :54].to(per_card_ctx.dtype)
        emb_pad = torch.bmm(act_pad, per_card_ctx)  # [B, max_A, C]
        act_card_emb = emb_pad[action_batch_idx, local_idx]

        s_val = self.pol_state_val(state_ctx)
        s_gate = torch.sigmoid(self.pol_state_gate(state_ctx))
        a_val = self.pol_act_mlp(action_feats)
        c_val = self.pol_card_proj(act_card_emb)
        h0 = F.silu(s_val[action_batch_idx] + a_val + c_val) * s_gate[action_batch_idx]
        h = self.pol_norm(self.pol_res(h0))
        return self.pol_out(h).squeeze(-1), self.q_out(h).squeeze(-1)

    def evaluate_local_value(self, state_ctx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.v_local_trunk(state_ctx)
        logits = self.v_local_dist(h)
        match_logit = self.v_local_match(h).squeeze(-1)
        probs = F.softmax(logits.float(), dim=-1)
        expected = (probs * self.outcome_values).sum(dim=-1)
        return logits, expected, match_logit

    def evaluate_oracle(
        self,
        card_planes: torch.Tensor,
        global_feat: torch.Tensor,
        state_ctx: torch.Tensor,
        oracle_cards: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Rao-Blackwellized On-Policy Oracle Critic. Strictly detaches state_ctx."""
        if (
            self._cg_cache is not None
            and not self.training
            and not torch.is_grad_enabled()
            and card_planes.is_cuda
            and card_planes.dtype == torch.bfloat16
        ):
            return self._cg_cache.evaluate_oracle(card_planes, global_feat, state_ctx, oracle_cards)
        x_oracle = torch.cat([card_planes, oracle_cards], dim=1)
        _, oracle_card_summary = self.oracle_card_encoder(x_oracle)
        oracle_in = torch.cat([oracle_card_summary, state_ctx.detach(), global_feat], dim=-1)
        h = self.v_oracle_trunk(oracle_in)
        logits = self.v_oracle_dist(h)
        match_logit = self.v_oracle_match(h).squeeze(-1)
        probs = F.softmax(logits.float(), dim=-1)
        expected = (probs * self.outcome_values).sum(dim=-1)
        return logits, expected, match_logit

    def predict_belief(
        self,
        state_ctx: torch.Tensor,
        per_card_ctx: torch.Tensor,
        seat_alive_mask: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B = state_ctx.size(0)
        st = F.silu(self.belief_state_proj(state_ctx)).unsqueeze(1).expand(-1, NUM_CARDS_KIND, -1)
        pos = self.card_pos_emb.expand(B, -1, -1)
        b_in = torch.cat([per_card_ctx, st, pos], dim=-1)
        belief_logits = self.belief_mlp(b_in)  # [B, 54, 3]
        if seat_alive_mask is not None:
            any_alive = seat_alive_mask.any(dim=-1, keepdim=True)
            safe_mask = torch.where(any_alive, seat_alive_mask, torch.ones_like(seat_alive_mask))
            belief_logits = belief_logits.masked_fill(~safe_mask.unsqueeze(1), -1e4)
        threat_logits = self.threat_head(state_ctx).view(B, 3, 3)
        return belief_logits, threat_logits

    def predict_ntp(self, hist_seq: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # Predict ply t+1 from sequence position t (positions 0..L-1)
        if hist_seq.size(1) <= 1:
            empty = hist_seq[:, :0, :]
            return self.ntp_combo(empty), self.ntp_rank(empty), self.ntp_ncards(empty)
        h = hist_seq[:, :-1, :]
        return self.ntp_combo(h), self.ntp_rank(h), self.ntp_ncards(h)

    @torch.inference_mode()
    def compute_partner_ntp_nll(
        self,
        hist_disc: torch.Tensor,
        hist_cont: torch.Tensor,
        hist_len: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute mean NTP negative log-likelihood on partner (rel==2) past play tokens.

        Returns (mean_nll [B] float32, token_count [B] int64). Used at search root for
        online zero-shot detection of ad-hoc / non-self-clone partners.
        """
        B, L, _ = hist_disc.shape
        dev = hist_disc.device
        if L == 0:
            return (
                torch.zeros((B,), dtype=torch.float32, device=dev),
                torch.zeros((B,), dtype=torch.long, device=dev),
            )
        _, hist_seq = self.history_encoder(hist_disc, hist_cont, hist_len)
        ntp_c, ntp_r, ntp_n = self.predict_ntp(hist_seq)
        hd = hist_disc.long()
        valid = torch.arange(L, device=dev).unsqueeze(0) < hist_len.unsqueeze(1)
        pmask = valid & (hd[:, :, 0] == 2) & (hd[:, :, 1] < 10)
        cnt = pmask.sum(dim=1)
        if not pmask.any():
            return torch.zeros((B,), dtype=torch.float32, device=dev), cnt
        ce_c = F.cross_entropy(
            ntp_c.float().reshape(-1, ntp_c.size(-1)), hd[:, :, 1].reshape(-1), reduction="none"
        ).view(B, L)
        ce_r = F.cross_entropy(
            ntp_r.float().reshape(-1, ntp_r.size(-1)), hd[:, :, 2].reshape(-1), reduction="none"
        ).view(B, L)
        ce_n = F.cross_entropy(
            ntp_n.float().reshape(-1, ntp_n.size(-1)), hd[:, :, 3].reshape(-1), reduction="none"
        ).view(B, L)
        tok_nll = (ce_c + ce_r + ce_n) * (1.0 / 3.0)
        sum_nll = (tok_nll * pmask.float()).sum(dim=1)
        mean_nll = sum_nll / cnt.clamp_min(1).float()
        return mean_nll, cnt

    def forward_act(
        self,
        card_planes: torch.Tensor,
        global_feat: torch.Tensor,
        hist_disc: torch.Tensor,
        hist_cont: torch.Tensor,
        hist_len: torch.Tensor,
        action_feats: torch.Tensor,
        action_batch_idx: torch.Tensor,
        oracle_cards: Optional[torch.Tensor] = None,
        compute_belief: bool = False,
        offsets: Optional[torch.Tensor] = None,
        max_actions: Optional[int] = None,
    ) -> dict[str, torch.Tensor]:
        enc = self.encode_local_state(card_planes, global_feat, hist_disc, hist_cont, hist_len)
        logits, q_vals = self.score_actions(
            enc["state_ctx"],
            enc["per_card_ctx"],
            action_feats,
            action_batch_idx,
            offsets=offsets,
            max_actions=max_actions,
        )
        v_loc_logits, v_loc, v_loc_match = self.evaluate_local_value(enc["state_ctx"])
        out: dict[str, torch.Tensor] = {
            "logits": logits,
            "q_vals": q_vals,
            "v_local": v_loc,
            "v_local_logits": v_loc_logits,
            "v_local_match": v_loc_match,
            "state_ctx": enc["state_ctx"],
            "per_card_ctx": enc["per_card_ctx"],
            "hist_seq": enc["hist_seq"],
        }
        if oracle_cards is not None:
            v_ora_logits, v_ora, v_ora_match = self.evaluate_oracle(
                card_planes, global_feat, enc["state_ctx"], oracle_cards
            )
            out["v_oracle"] = v_ora
            out["v_oracle_logits"] = v_ora_logits
            out["v_oracle_match"] = v_ora_match
        if compute_belief:
            seat_alive_mask = global_feat[:, 43:46] > 0.0
            b_logits, t_logits = self.predict_belief(
                enc["state_ctx"], enc["per_card_ctx"], seat_alive_mask=seat_alive_mask
            )
            out["belief_logits"] = b_logits
            out["threat_logits"] = t_logits
        return out


class _CudaGraphInferenceCache:
    """Bucketed CUDA Graph cache for static-shape BF16 inference modules.

    Decouples HistoryEncoder (keyed by (U_bucket, L_bucket)), CardPlane+Fuse
    (keyed by B_bucket), and OracleCritic (keyed by B_bucket) to avoid shape
    combinatorial explosion while eliminating Windows WDDM kernel-launch overhead.
    """

    _U_BUCKETS = (1, 4, 8, 16, 32, 64, 128, 256, 512)
    _L_BUCKETS = (0, 16, 32, 64, 96, 128)
    _B_BUCKETS = (1, 4, 8, 16, 32, 64, 128, 256, 512, 1024)

    def __init__(self, model: EggerZeroNet, device: torch.device) -> None:
        self.model = model
        self.device = device
        self._hist_graphs: dict[tuple[int, int], tuple[Any, ...]] = {}
        self._fuse_graphs: dict[int, tuple[Any, ...]] = {}
        self._oracle_graphs: dict[int, tuple[Any, ...]] = {}

    @staticmethod
    def _next_bucket(val: int, buckets: tuple[int, ...]) -> int:
        for b in buckets:
            if val <= b:
                return b
        return -1

    def _run_history(
        self, hd: torch.Tensor, hc: torch.Tensor, hl: torch.Tensor
    ) -> torch.Tensor:
        U, L, _ = hd.shape
        ub = self._next_bucket(U, self._U_BUCKETS)
        lb = self._next_bucket(L, self._L_BUCKETS)
        if ub < 0 or lb < 0:
            hist_ctx, _ = self.model.history_encoder(hd, hc, hl)
            return hist_ctx

        key = (ub, lb)
        entry = self._hist_graphs.get(key)
        if entry is None:
            dev = self.device
            hd_buf = torch.zeros((ub, lb, 7), dtype=torch.int16, device=dev)
            hc_buf = torch.zeros((ub, lb, HIST_CONT_DIM), dtype=torch.bfloat16, device=dev)
            hl_buf = torch.zeros((ub,), dtype=torch.long, device=dev)
            s = torch.cuda.Stream(device=dev)
            s.wait_stream(torch.cuda.current_stream(dev))
            with torch.cuda.stream(s), torch.inference_mode():
                for _ in range(3):
                    _ = self.model.history_encoder(hd_buf, hc_buf, hl_buf)
            torch.cuda.current_stream(dev).wait_stream(s)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g), torch.inference_mode():
                hctx_buf, _ = self.model.history_encoder(hd_buf, hc_buf, hl_buf)
            entry = (g, hd_buf, hc_buf, hl_buf, hctx_buf)
            self._hist_graphs[key] = entry

        g, hd_buf, hc_buf, hl_buf, hctx_buf = entry
        if lb > 0:
            if U < ub or L < lb:
                hd_buf.zero_()
                hc_buf.zero_()
            if L > 0:
                hd_buf[:U, :L].copy_(hd, non_blocking=True)
                hc_buf[:U, :L].copy_(hc, non_blocking=True)
        if U < ub:
            hl_buf.zero_()
        hl_buf[:U].copy_(hl, non_blocking=True)
        g.replay()
        return hctx_buf[:U]

    def _run_card_and_fuse(
        self, cp: torch.Tensor, gf: torch.Tensor, hist_ctx: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B = cp.size(0)
        bb = self._next_bucket(B, self._B_BUCKETS)
        if bb < 0:
            per_card_ctx, card_summary = self.model.card_encoder(cp)
            g_emb = F.silu(self.model.global_mlp(gf))
            state_ctx = self.model.state_fuse(torch.cat([card_summary, hist_ctx, g_emb], dim=-1))
            return state_ctx, per_card_ctx

        entry = self._fuse_graphs.get(bb)
        if entry is None:
            dev = self.device
            d_m = self.model.cfg.d_model
            n_cp = self.model.cfg.num_card_planes
            g_dim = self.model.cfg.global_dim
            cp_buf = torch.zeros((bb, n_cp, NUM_CARDS_KIND), dtype=torch.bfloat16, device=dev)
            gf_buf = torch.zeros((bb, g_dim), dtype=torch.bfloat16, device=dev)
            hctx_buf = torch.zeros((bb, d_m), dtype=torch.bfloat16, device=dev)

            def _fn() -> tuple[torch.Tensor, torch.Tensor]:
                pcc, cs = self.model.card_encoder(cp_buf)
                ge = F.silu(self.model.global_mlp(gf_buf))
                sctx = self.model.state_fuse(torch.cat([cs, hctx_buf, ge], dim=-1))
                return sctx, pcc

            s = torch.cuda.Stream(device=dev)
            s.wait_stream(torch.cuda.current_stream(dev))
            with torch.cuda.stream(s), torch.inference_mode():
                for _ in range(3):
                    _fn()
            torch.cuda.current_stream(dev).wait_stream(s)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g), torch.inference_mode():
                sctx_buf, pcc_buf = _fn()
            entry = (g, cp_buf, gf_buf, hctx_buf, sctx_buf, pcc_buf)
            self._fuse_graphs[bb] = entry

        g, cp_buf, gf_buf, hctx_buf, sctx_buf, pcc_buf = entry
        cp_buf[:B].copy_(cp, non_blocking=True)
        gf_buf[:B].copy_(gf, non_blocking=True)
        hctx_buf[:B].copy_(hist_ctx, non_blocking=True)
        g.replay()
        return sctx_buf[:B].clone(), pcc_buf[:B].clone()

    def encode_local_state(
        self,
        card_planes: torch.Tensor,
        global_feat: torch.Tensor,
        hist_disc: torch.Tensor,
        hist_cont: torch.Tensor,
        hist_len: torch.Tensor,
        hist_group_idx: Optional[torch.Tensor] = None,
    ) -> dict[str, torch.Tensor]:
        hist_ctx = self._run_history(hist_disc, hist_cont, hist_len)
        if hist_group_idx is not None:
            hist_ctx = hist_ctx[hist_group_idx]
        state_ctx, per_card_ctx = self._run_card_and_fuse(card_planes, global_feat, hist_ctx)
        return {
            "state_ctx": state_ctx,
            "per_card_ctx": per_card_ctx,
            "hist_seq": hist_ctx.unsqueeze(1),
        }

    def evaluate_oracle(
        self,
        card_planes: torch.Tensor,
        global_feat: torch.Tensor,
        state_ctx: torch.Tensor,
        oracle_cards: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B = card_planes.size(0)
        bb = self._next_bucket(B, self._B_BUCKETS)
        if bb < 0:
            x_oracle = torch.cat([card_planes, oracle_cards], dim=1)
            _, oracle_card_summary = self.model.oracle_card_encoder(x_oracle)
            oracle_in = torch.cat([oracle_card_summary, state_ctx.detach(), global_feat], dim=-1)
            h = self.model.v_oracle_trunk(oracle_in)
            logits = self.model.v_oracle_dist(h)
            match_logit = self.model.v_oracle_match(h).squeeze(-1)
            probs = F.softmax(logits.float(), dim=-1)
            expected = (probs * self.model.outcome_values).sum(dim=-1)
            return logits, expected, match_logit

        entry = self._oracle_graphs.get(bb)
        if entry is None:
            dev = self.device
            s_dim = self.model.cfg.state_dim
            n_cp = self.model.cfg.num_card_planes
            g_dim = self.model.cfg.global_dim
            cp_buf = torch.zeros((bb, n_cp, NUM_CARDS_KIND), dtype=torch.bfloat16, device=dev)
            gf_buf = torch.zeros((bb, g_dim), dtype=torch.bfloat16, device=dev)
            sctx_buf = torch.zeros((bb, s_dim), dtype=torch.bfloat16, device=dev)
            oc_buf = torch.zeros((bb, 3, NUM_CARDS_KIND), dtype=torch.bfloat16, device=dev)

            def _fn() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
                x_o = torch.cat([cp_buf, oc_buf], dim=1)
                _, ocs = self.model.oracle_card_encoder(x_o)
                oin = torch.cat([ocs, sctx_buf, gf_buf], dim=-1)
                h = self.model.v_oracle_trunk(oin)
                lg = self.model.v_oracle_dist(h)
                ml = self.model.v_oracle_match(h).squeeze(-1)
                pr = F.softmax(lg.float(), dim=-1)
                ex = (pr * self.model.outcome_values).sum(dim=-1)
                return lg, ex, ml

            s = torch.cuda.Stream(device=dev)
            s.wait_stream(torch.cuda.current_stream(dev))
            with torch.cuda.stream(s), torch.inference_mode():
                for _ in range(3):
                    _fn()
            torch.cuda.current_stream(dev).wait_stream(s)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g), torch.inference_mode():
                lg_buf, ex_buf, ml_buf = _fn()
            entry = (g, cp_buf, gf_buf, sctx_buf, oc_buf, lg_buf, ex_buf, ml_buf)
            self._oracle_graphs[bb] = entry

        g, cp_buf, gf_buf, sctx_buf, oc_buf, lg_buf, ex_buf, ml_buf = entry
        cp_buf[:B].copy_(card_planes, non_blocking=True)
        gf_buf[:B].copy_(global_feat, non_blocking=True)
        sctx_buf[:B].copy_(state_ctx, non_blocking=True)
        oc_buf[:B].copy_(oracle_cards, non_blocking=True)
        g.replay()
        return lg_buf[:B].clone(), ex_buf[:B].clone(), ml_buf[:B].clone()


# ---------------------------------------------------------------------------
# Vectorized jagged-action segmented probability operations (FP32)
# ---------------------------------------------------------------------------

def segmented_log_softmax(
    logits: torch.Tensor, batch_idx: torch.Tensor, batch_size: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute segmented log_probs and probs over [N_act] jagged groups in FP32."""
    lf = logits.float()
    m = torch.full((batch_size,), -1e9, device=lf.device, dtype=torch.float32)
    m.scatter_reduce_(0, batch_idx, lf, reduce="amax", include_self=True)
    shifted = lf - m[batch_idx]
    exp_s = torch.exp(shifted)
    z = torch.zeros((batch_size,), device=lf.device, dtype=torch.float32)
    z.scatter_add_(0, batch_idx, exp_s)
    log_z = torch.log(z.clamp_min(1e-12))
    log_probs = shifted - log_z[batch_idx]
    probs = torch.exp(log_probs)
    return log_probs, probs


def segmented_sample(
    log_probs: torch.Tensor,
    batch_idx: torch.Tensor,
    offsets: torch.Tensor,
    greedy: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Vectorized GPU sampling (or greedy argmax) over jagged groups -> (local_idx [B], chosen_lp [B])."""
    B = offsets.numel() - 1
    N = log_probs.numel()
    if greedy:
        scores = log_probs
    else:
        u = torch.rand(N, device=log_probs.device, dtype=torch.float32).clamp_(1e-6, 1.0 - 1e-6)
        scores = log_probs - torch.log(-torch.log(u))

    max_s = torch.full((B,), -1e9, device=log_probs.device, dtype=torch.float32)
    max_s.scatter_reduce_(0, batch_idx, scores, reduce="amax", include_self=True)
    is_max = scores >= max_s[batch_idx]
    pos = torch.arange(N, device=log_probs.device, dtype=torch.long)
    cand = torch.where(is_max, pos, torch.full_like(pos, N))
    chosen_global = torch.full((B,), N, device=log_probs.device, dtype=torch.long)
    chosen_global.scatter_reduce_(0, batch_idx, cand, reduce="amin", include_self=True)
    # Fallback safety if numerical edge case ever occurs
    chosen_global = torch.minimum(chosen_global, offsets[1:] - 1)
    chosen_local = chosen_global - offsets[:-1]
    chosen_lp = log_probs[chosen_global]
    return chosen_local, chosen_lp


def expand_state_dict_compat(
    model: EggerZeroNet,
    src_sd: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    """Losslessly expand a v1/v2 checkpoint state_dict (e.g. 11/88/164) into a wider v3 model (14/96/180).

    All newly added input columns are initialized strictly to zero while preserving exact channel
    alignment for concatenated inputs (`joker_mlp`, `oracle_card_encoder`, `v_oracle_trunk`), so
    a v2 checkpoint loaded into a v3 model produces mathematically identical outputs on all v3 inputs.
    """
    dst_sd = model.state_dict()
    out: dict[str, torch.Tensor] = {}
    for k, dst in dst_sd.items():
        if k not in src_sd:
            out[k] = dst.clone()
            continue
        src = src_sd[k]
        if src.shape == dst.shape:
            out[k] = src
            continue

        # Dimension mismatch: perform exact zero-padded channel expansion
        new_t = torch.zeros_like(dst)
        src_cast = src.to(dtype=dst.dtype, device=dst.device)

        if k == "card_encoder.stem.weight" and src.ndim == 4 and src.shape[1] < dst.shape[1]:
            new_t[:, : src.shape[1], :, :] = src_cast
        elif k == "card_encoder.joker_mlp.0.weight" and src.ndim == 2 and src.shape[1] < dst.shape[1]:
            # Concat order: [jokers (C_in), suited_mean (C)]
            c_ch = dst.shape[0]
            src_in = src.shape[1] - c_ch
            dst_in = dst.shape[1] - c_ch
            assert src_in > 0 and dst_in > src_in
            new_t[:, :src_in] = src_cast[:, :src_in]
            new_t[:, dst_in:] = src_cast[:, src_in:]
        elif k == "oracle_card_encoder.stem.weight" and src.ndim == 4 and src.shape[1] < dst.shape[1]:
            # Concat order: [card_planes (C_in), oracle_cards (3)]
            src_in = src.shape[1] - 3
            dst_in = dst.shape[1] - 3
            assert src_in > 0 and dst_in > src_in
            new_t[:, :src_in, :, :] = src_cast[:, :src_in, :, :]
            new_t[:, dst_in:, :, :] = src_cast[:, src_in:, :, :]
        elif k == "oracle_card_encoder.joker_mlp.0.weight" and src.ndim == 2 and src.shape[1] < dst.shape[1]:
            # Concat order: [card_planes_jokers (C_in), oracle_jokers (3), suited_mean (C_o)]
            c_ch = dst.shape[0]
            tail = 3 + c_ch
            src_in = src.shape[1] - tail
            dst_in = dst.shape[1] - tail
            assert src_in > 0 and dst_in > src_in
            new_t[:, :src_in] = src_cast[:, :src_in]
            new_t[:, dst_in:] = src_cast[:, src_in:]
        elif k in ("global_mlp.0.weight", "v_oracle_trunk.0.weight", "pol_act_mlp.0.weight") and src.ndim == 2 and src.shape[1] < dst.shape[1]:
            # New features strictly appended at the end of global_feat / action_feats
            new_t[:, : src.shape[1]] = src_cast
        else:
            raise ValueError(
                f"Incompatible parameter shape for '{k}': checkpoint {tuple(src.shape)} vs model {tuple(dst.shape)}"
            )
        out[k] = new_t
    return out


def segmented_entropy_and_kl(
    log_probs: torch.Tensor,
    probs: torch.Tensor,
    ref_log_probs: torch.Tensor,
    batch_idx: torch.Tensor,
    batch_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute per-item entropy H(pi) and KL(pi || pi_ref) in FP32."""
    ent = torch.zeros((batch_size,), device=log_probs.device, dtype=torch.float32)
    ent.scatter_add_(0, batch_idx, -probs * log_probs)
    kl = torch.zeros((batch_size,), device=log_probs.device, dtype=torch.float32)
    kl.scatter_add_(0, batch_idx, probs * (log_probs - ref_log_probs))
    return ent, kl

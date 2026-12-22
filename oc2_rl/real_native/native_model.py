"""v4 Hybrid Ego-Terrain CNN + Pre-LN Entity Transformer + RL^2 GRU + Pointer Skill Head + Independent CTDE Dual-Head Critic.

Key v4 architectural upgrades:
  1. ZERO nn.Dropout everywhere (exact PPO logp ratio == 1.0 + clean High-UTD compatibility).
  2. EgoTerrainResNet over live 9x9 PhysX terrain (10 ch) — zero static GridManager, full obstacle/chasm/belt vision.
  3. Dynamic Pointer Skill Head over MAX_ENT=112 live entity tokens x 3 skills (INTERACT, WORK, THROW_AT)
     + 9 universal escape actions (WAIT + 8-dir RAW_MOVE for moving-platform piloting / unsticking).
  4. COMPLETELY INDEPENDENT CTDE Centralized Critic Transformer (`V_ext`, `V_int` with Dual PopArt):
     fixes v3's shared-backbone gradient corruption where non-stationary V_int destroyed Actor features!
  5. Exact Chunked Recurrent BPTT (`forward_seq`) with episode-boundary GRU hidden resets.
"""
from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from oc2_rl.real_native.native_obs import (
    D_ENT,
    D_ENT_V414,
    D_GLOB,
    EGO_GRID_C,
    MAX_ACTIONS,
    MAX_ENT,
    MAX_ING_SLOTS,
    NUM_COOK_STEPS,
    NUM_ENTITY_SKILLS,
    NUM_ESCAPE_ACTIONS,
    V414_SLOT_CHOP_OFF,
    V414_SLOT_QTY_OFF,
    V414_SLOT_STG1_OFF,
    V414_SLOT_STG2_OFF,
)


class PopArtValueHead(nn.Module):
    """Output-preserving PopArt value head (van Hasselt et al., 2016)."""

    def __init__(self, in_dim: int, beta: float = 0.01, min_std: float = 0.1):
        super().__init__()
        self.linear = nn.Linear(in_dim, 1)
        nn.init.orthogonal_(self.linear.weight, gain=1.0)
        nn.init.zeros_(self.linear.bias)
        self.beta = float(beta)
        self.min_std = float(min_std)
        self.register_buffer("mu", torch.zeros(1))
        self.register_buffer("nu", torch.ones(1))
        self.register_buffer("sigma", torch.ones(1))
        self.register_buffer("initialized", torch.zeros(1, dtype=torch.bool))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x) * self.sigma + self.mu

    def normalize(self, v: torch.Tensor) -> torch.Tensor:
        return (v - self.mu) / self.sigma

    @torch.no_grad()
    def update_stats(self, targets: torch.Tensor) -> None:
        if targets.numel() == 0:
            return
        flat = targets.detach().float().reshape(-1)
        batch_mean = flat.mean()
        batch_sq = (flat ** 2).mean()
        old_mu = self.mu.clone()
        old_sigma = self.sigma.clone()
        if not bool(self.initialized.item()):
            self.mu.copy_(batch_mean.view(1))
            self.nu.copy_(batch_sq.view(1))
            self.initialized.fill_(True)
        else:
            self.mu.mul_(1.0 - self.beta).add_(batch_mean.view(1) * self.beta)
            self.nu.mul_(1.0 - self.beta).add_(batch_sq.view(1) * self.beta)
        var = torch.clamp(self.nu - self.mu ** 2, min=self.min_std ** 2)
        new_sigma = torch.sqrt(var)
        self.sigma.copy_(new_sigma)
        # Preserve denormalized output exactly
        self.linear.weight.mul_(old_sigma / new_sigma)
        self.linear.bias.mul_(old_sigma).add_(old_mu - self.mu).div_(new_sigma)


def _ortho_init(m: nn.Module, gain: float = math.sqrt(2.0)) -> None:
    if isinstance(m, (nn.Linear, nn.Conv2d)):
        nn.init.orthogonal_(m.weight, gain=gain)
        if m.bias is not None:
            nn.init.zeros_(m.bias)
    elif isinstance(m, nn.GRU):
        for name, param in m.named_parameters():
            if "weight_ih" in name:
                nn.init.orthogonal_(param, gain=1.0)
            elif "weight_hh" in name:
                nn.init.orthogonal_(param, gain=1.0)
            elif "bias" in name:
                nn.init.zeros_(param)


class ResBlock2D(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.conv1 = nn.Conv2d(ch, ch, kernel_size=3, padding=1)
        self.gn1 = nn.GroupNorm(8, ch)
        self.conv2 = nn.Conv2d(ch, ch, kernel_size=3, padding=1)
        self.gn2 = nn.GroupNorm(8, ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.gn1(self.conv1(x)))
        h = self.gn2(self.conv2(h))
        return F.gelu(x + h)


class EgoTerrainResNet(nn.Module):
    """Compact zero-BatchNorm, zero-Dropout ResNet over live 9x9 PhysX ego terrain (10 ch)."""

    def __init__(self, in_ch: int = EGO_GRID_C, out_dim: int = 192):
        super().__init__()
        self.stem = nn.Conv2d(in_ch, 32, kernel_size=3, padding=1)
        self.gn0 = nn.GroupNorm(8, 32)
        self.b1 = ResBlock2D(32)
        self.down = nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1)  # 9x9 -> 5x5
        self.gn1 = nn.GroupNorm(8, 64)
        self.b2 = ResBlock2D(64)
        self.pool = nn.AdaptiveAvgPool2d((3, 3))  # 64 * 9 = 576
        self.proj = nn.Sequential(
            nn.Linear(64 * 9, out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.gn0(self.stem(x)))
        h = self.b1(h)
        h = F.gelu(self.gn1(self.down(h)))
        h = self.b2(h)
        return self.proj(self.pool(h).flatten(1))


class PreLNTransformerBlock(nn.Module):
    """Zero-dropout Pre-LayerNorm Multi-Head Self-Attention with affine-free QK-Norm + GELU FFN.

    Affine-free QK-Norm (Dehghani et al. 2023) with a bounded per-head logit scale plus 1/sqrt(2*L)
    residual projection scaling prevents late-stage attention cliffs and residual-stream norm blowup.
    """

    def __init__(self, d_model: int, n_heads: int, n_layers: int = 4):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self._resid_scale = 1.0 / math.sqrt(2.0 * max(int(n_layers), 1))

        self.ln1 = nn.LayerNorm(d_model)
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.q_norm = nn.LayerNorm(self.head_dim, elementwise_affine=False)
        self.k_norm = nn.LayerNorm(self.head_dim, elementwise_affine=False)
        self.attn_scale = nn.Parameter(torch.full((1, n_heads, 1, 1), 1.5))

        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Linear(d_model * 2, d_model),
        )

    def init_residual_projections(self) -> None:
        _ortho_init(self.out_proj, gain=self._resid_scale)
        _ortho_init(self.ffn[2], gain=self._resid_scale)

    def forward(
        self,
        x: torch.Tensor,
        key_padding_mask: torch.Tensor,
        attn_bias: Optional[torch.Tensor] = None,
        sdpa_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        N, K, D = x.shape
        h = self.ln1(x)
        q = self.q_norm(self.q_proj(h).view(N, K, self.n_heads, self.head_dim)).transpose(1, 2)
        k = self.k_norm(self.k_proj(h).view(N, K, self.n_heads, self.head_dim)).transpose(1, 2)
        v = self.v_proj(h).view(N, K, self.n_heads, self.head_dim).transpose(1, 2)
        q = q * self.attn_scale.clamp(0.5, 3.0).to(q.dtype)
        # key_padding_mask is True for padded tokens (col 0 is always valid).
        if sdpa_mask is None:
            if attn_bias is None:
                sdpa_mask = ~key_padding_mask[:, None, None, :]
            else:
                sdpa_mask = attn_bias.to(q.dtype).masked_fill(key_padding_mask[:, None, None, :], float("-inf"))
        attn_out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=sdpa_mask,
            scale=1.0 / math.sqrt(self.head_dim),
        ).transpose(1, 2).reshape(N, K, D)
        x = x + self.out_proj(attn_out)
        x = x + self.ffn(self.ln2(x))
        return x


PAIR_EDGE_DIM = 44  # 18 same-channel multiset metrics + 13 fwd (i->j) + 13 rev (j->i) cross-channel processing bindings


class ThermometerPairwiseKernel(nn.Module):
    """Parameter-free, strictly (S_K x S_N x D4)-invariant pairwise multiset + processing metric kernel (v4.14).

    Applies thermometer lifting T(u)_{k,r} = I[u_k >= r] (r=1..3) to the lossless per-slot tensor
    `entities[..., 72:184]` and computes:
      - [0..17]: exact same-channel intersection, directed excess, directed deficit, subset & match indicators
                 for `(qty, chop, stg1, stg2)` across all entity pairs `(i, j)` with `i != j`.
      - [18..30]: directed cross-channel remaining-processing contractions `(i -> j)` summed over slot k:
                    * `need_chop[i,j]    = sum_k I[qty_{i,k}>=1] (1 - chop_{i,k}) chop_{j,k}`          (1 dim)
                    * `need_stg1[i,j,c]  = sum_k I[qty_{i,k}>=1] (1 - stg1_{i,k,c}) stg1_{j,k,c}`      (6 dims)
                    * `need_stg2[i,j,c]  = sum_k I[qty_{i,k}>=1] (1 - stg2_{i,k,c}) stg2_{j,k,c}`      (6 dims)
                  so any raw/chopped ingredient or stage-1 mixed batter directly reads which cooker modality
                  `c in {Pot, FryingPan, Oven, DeepFatFryer, Steamer, Mixer}` entity `j` (e.g. an order) requires
                  for its specific ingredients — with ZERO human domain priors and exact S_K invariance.
      - [31..43]: symmetric reverse contractions `(j -> i)` via zero-cost transpose.
    """

    def __init__(self, max_ent: int = MAX_ENT):
        super().__init__()
        self.register_buffer("qty_thresh", torch.tensor([0.5, 1.5, 2.5], dtype=torch.float32))
        not_self = 1.0 - torch.eye(max_ent, dtype=torch.float32)
        self.register_buffer("not_self", not_self.unsqueeze(0))  # (1, K, K)

    def forward(self, entities: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        """Return strictly S_K-invariant pairwise edge features E of shape (N, K, K, 44) in fp32."""
        N, K, _ = entities.shape
        vf = valid_mask.unsqueeze(-1).float()  # (N, K, 1)

        qty = entities[..., V414_SLOT_QTY_OFF : V414_SLOT_QTY_OFF + MAX_ING_SLOTS].float()
        b_qty1 = (qty >= 0.5).float() * vf  # (N, K, 8)
        t_qty = (qty.unsqueeze(-1) >= self.qty_thresh).float().reshape(N, K, MAX_ING_SLOTS * 3) * vf
        b_chop = (entities[..., V414_SLOT_CHOP_OFF : V414_SLOT_CHOP_OFF + MAX_ING_SLOTS].float() > 0.5).float() * vf
        b_stg1 = (entities[..., V414_SLOT_STG1_OFF : V414_SLOT_STG1_OFF + MAX_ING_SLOTS * NUM_COOK_STEPS].float() > 0.5).float() * vf
        b_stg2 = (entities[..., V414_SLOT_STG2_OFF : V414_SLOT_STG2_OFF + MAX_ING_SLOTS * NUM_COOK_STEPS].float() > 0.5).float() * vf

        g_qty = torch.bmm(t_qty, t_qty.transpose(1, 2))
        g_chop = torch.bmm(b_chop, b_chop.transpose(1, 2))
        g_stg1 = torch.bmm(b_stg1, b_stg1.transpose(1, 2))
        g_stg2 = torch.bmm(b_stg2, b_stg2.transpose(1, 2))

        s_qty = t_qty.sum(dim=-1)
        s_chop = b_chop.sum(dim=-1)
        s_stg1 = b_stg1.sum(dim=-1)
        s_stg2 = b_stg2.sum(dim=-1)

        not_self = self.not_self[:, :K, :K]
        pair_gate = ((s_qty.unsqueeze(2) > 0.5) & (s_qty.unsqueeze(1) > 0.5)).float() * not_self

        feats = []
        tot_exc = torch.zeros_like(g_qty)
        tot_def = torch.zeros_like(g_qty)
        for g_m, s_m in ((g_qty, s_qty), (g_chop, s_chop), (g_stg1, s_stg1), (g_stg2, s_stg2)):
            exc = (s_m.unsqueeze(2) - g_m).clamp_min(0.0)
            dfc = (s_m.unsqueeze(1) - g_m).clamp_min(0.0)
            tot_exc = tot_exc + exc
            tot_def = tot_def + dfc
            feats.append((g_m * 0.25).clamp(0.0, 2.0) * pair_gate)
            feats.append((exc * 0.25).clamp(0.0, 2.0) * pair_gate)
            feats.append((dfc * 0.25).clamp(0.0, 2.0) * pair_gate)
            feats.append((exc < 0.5).float() * pair_gate)

        full_subset = (tot_exc < 0.5).float() * pair_gate
        full_match = ((tot_exc < 0.5) & (tot_def < 0.5)).float() * pair_gate
        feats.append(full_subset)
        feats.append(full_match)
        same_ch = torch.stack(feats, dim=-1)  # (N, K, K, 18)

        # Cross-channel S_K-invariant remaining-processing contractions (i -> j) and transpose (j -> i)
        pg_u = pair_gate.unsqueeze(-1)
        u_chop = b_qty1 * (1.0 - b_chop)  # (N, K, 8)
        need_chop_f = (torch.bmm(u_chop, b_chop.transpose(1, 2)) * 0.25).clamp(0.0, 2.0) * pair_gate  # (N, K, K)

        b_stg1_3d = b_stg1.view(N, K, MAX_ING_SLOTS, NUM_COOK_STEPS)
        b_stg2_3d = b_stg2.view(N, K, MAX_ING_SLOTS, NUM_COOK_STEPS)
        q1_4d = b_qty1.unsqueeze(-1)  # (N, K, 8, 1)
        u_stg1 = (q1_4d * (1.0 - b_stg1_3d)).permute(0, 3, 1, 2)  # (N, 6, K, 8)
        u_stg2 = (q1_4d * (1.0 - b_stg2_3d)).permute(0, 3, 1, 2)  # (N, 6, K, 8)
        need_stg1_f = (
            torch.matmul(u_stg1, b_stg1_3d.permute(0, 3, 2, 1)).permute(0, 2, 3, 1) * 0.25
        ).clamp(0.0, 2.0) * pg_u  # (N, K, K, 6)
        need_stg2_f = (
            torch.matmul(u_stg2, b_stg2_3d.permute(0, 3, 2, 1)).permute(0, 2, 3, 1) * 0.25
        ).clamp(0.0, 2.0) * pg_u  # (N, K, K, 6)

        fwd_cross = torch.cat([need_chop_f.unsqueeze(-1), need_stg1_f, need_stg2_f], dim=-1)  # (N, K, K, 13)
        rev_cross = fwd_cross.transpose(1, 2)  # (N, K, K, 13)
        return torch.cat([same_ch, fwd_cross, rev_cross], dim=-1)  # (N, K, K, 44)


class RelationalPairModule(nn.Module):
    """Strictly S_K-invariant relational edge-value readout + bounded Transformer attention bias (zero Dropout)."""

    def __init__(self, d_model: int, n_heads: int, n_layers: int = 4, rel_heads: int = 4, d_edge: int = 24):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.rel_heads = rel_heads
        self.d_edge = d_edge
        self._resid_scale = 1.0 / math.sqrt(2.0 * max(int(n_layers), 1))

        self.ln_h = nn.LayerNorm(d_model)
        self.bias_proj = nn.Sequential(
            nn.Linear(PAIR_EDGE_DIM, d_edge),
            nn.GELU(),
            nn.Linear(d_edge, n_heads),
        )
        self.ev_proj = nn.Linear(PAIR_EDGE_DIM, d_edge)
        self.ev_max_proj = nn.Linear(PAIR_EDGE_DIM, d_edge)
        self.sender_gate = nn.Linear(d_model, d_edge)

        self.rq_proj = nn.Linear(d_model, rel_heads * d_edge)
        self.rk_proj = nn.Linear(d_model, rel_heads * d_edge)
        self.rq_norm = nn.LayerNorm(d_edge, elementwise_affine=False)
        self.rk_norm = nn.LayerNorm(d_edge, elementwise_affine=False)
        self.rel_scale = nn.Parameter(torch.full((1, rel_heads, 1, 1), 1.5))
        self.rel_bias = nn.Linear(PAIR_EDGE_DIM, rel_heads)

        self.out_proj = nn.Linear(rel_heads * d_edge + d_edge, d_model)

    def init_residual_projections(self) -> None:
        _ortho_init(self.out_proj, gain=self._resid_scale)
        _ortho_init(self.bias_proj[2], gain=0.25)

    def forward(
        self,
        h: torch.Tensor,         # (N, K, d_model)
        pad_mask: torch.Tensor,  # (N, K) True=padded
        edges: torch.Tensor,     # (N, K, K, 18)
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        N, K, _ = h.shape
        e_in = edges.to(h.dtype)
        # Bounded per-head attention bias for downstream Transformer blocks
        raw_bias = self.bias_proj(e_in).permute(0, 3, 1, 2)  # (N, n_heads, K, K)
        attn_bias = 8.0 * torch.tanh(raw_bias / 8.0)

        hn = self.ln_h(h)
        ev = F.gelu(self.ev_proj(e_in))  # (N, K, K, d_edge)
        rq = self.rq_norm(self.rq_proj(hn).view(N, K, self.rel_heads, self.d_edge)).transpose(1, 2)
        rk = self.rk_norm(self.rk_proj(hn).view(N, K, self.rel_heads, self.d_edge)).transpose(1, 2)
        r_sc = self.rel_scale.clamp(0.5, 3.0).to(rq.dtype) / math.sqrt(self.d_edge)
        r_logits = torch.matmul(rq, rk.transpose(-2, -1)) * r_sc + self.rel_bias(e_in).permute(0, 3, 1, 2)
        r_logits_f = r_logits.float().masked_fill(pad_mask[:, None, None, :], -1e9)
        alpha = torch.softmax(r_logits_f, dim=-1).to(ev.dtype)  # (N, rel_heads, K, K)
        rel_mean = torch.einsum("nrij,nijd->nird", alpha, ev).reshape(N, K, self.rel_heads * self.d_edge)

        # Existential max readout over distinct valid entities j (exact exists_j aggregator)
        sg = torch.sigmoid(self.sender_gate(hn))  # (N, K, d_edge)
        valid_k = (~pad_mask).to(ev.dtype)[:, None, :, None]
        ev_pos = F.relu(self.ev_max_proj(e_in))
        rel_max = (ev_pos * sg.unsqueeze(1) * valid_k).amax(dim=2)  # (N, K, d_edge)

        h = h + self.out_proj(torch.cat([rel_mean, rel_max], dim=-1))
        return h, attn_bias


class NativeV4PointerActor(nn.Module):
    """Ego Terrain CNN + QK-Norm Entity Transformer + RL^2 GRU + Bounded Pointer Skill Head (3*MAX_ENT + 9)."""

    def __init__(
        self,
        d_model: int = 192,
        n_heads: int = 6,
        n_layers: int = 4,
        hidden_dim: int = 256,
        logit_softcap: float = 15.0,
        sk_equivariant: bool = False,
    ):
        super().__init__()
        self.d_model = d_model
        self.hidden_dim = hidden_dim
        self.logit_softcap = float(logit_softcap)
        self.sk_equivariant = bool(sk_equivariant)

        self.cnn = EgoTerrainResNet(EGO_GRID_C, out_dim=d_model)
        self.ent_proj = nn.Sequential(
            nn.Linear(D_ENT, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.pair_kernel = ThermometerPairwiseKernel(MAX_ENT) if self.sk_equivariant else None
        self.pair_rel = RelationalPairModule(d_model, n_heads, n_layers=n_layers) if self.sk_equivariant else None
        self.glob_proj = nn.Sequential(
            nn.Linear(D_GLOB, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.blocks = nn.ModuleList([PreLNTransformerBlock(d_model, n_heads, n_layers=n_layers) for _ in range(n_layers)])
        self.final_ln = nn.LayerNorm(d_model)

        self.pool_q = nn.Linear(d_model, d_model)
        self.pool_k = nn.Linear(d_model, d_model)
        self.pool_v = nn.Linear(d_model, d_model)
        self.pool_q_norm = nn.LayerNorm(d_model, elementwise_affine=False)
        self.pool_k_norm = nn.LayerNorm(d_model, elementwise_affine=False)
        self.pool_scale = nn.Parameter(torch.tensor(1.5))

        self.pre_gru = nn.Sequential(
            nn.Linear(d_model * 4, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.gru = nn.GRU(hidden_dim, hidden_dim, batch_first=True)
        self.post_gru_ln = nn.LayerNorm(hidden_dim)

        # Dynamic Pointer Skill Head (INTERACT, WORK, THROW_AT per live entity) + 9 escape actions
        # Affine-free QK-Norm + bounded ptr_scale + tanh logit soft-cap prevent late-stage logit/KL blowup.
        self.skill_queries = nn.Linear(hidden_dim, NUM_ENTITY_SKILLS * d_model)
        self.ent_keys = nn.Linear(d_model, d_model)
        self.sq_norm = nn.LayerNorm(d_model, elementwise_affine=False)
        self.ek_norm = nn.LayerNorm(d_model, elementwise_affine=False)
        self.ptr_scale = nn.Parameter(torch.tensor(0.25))
        self.ent_skill_bias = nn.Linear(d_model, NUM_ENTITY_SKILLS)
        self.escape_head = nn.Linear(hidden_dim, NUM_ESCAPE_ACTIONS)

        self.apply(lambda m: _ortho_init(m, gain=math.sqrt(2.0)))
        for blk in self.blocks:
            blk.init_residual_projections()
        if self.pair_rel is not None:
            self.pair_rel.init_residual_projections()
        _ortho_init(self.skill_queries, gain=0.5)
        _ortho_init(self.ent_skill_bias, gain=0.01)
        _ortho_init(self.escape_head, gain=0.01)

    def encode_frame(
        self,
        ego_grid: torch.Tensor,     # (N, C, 9, 9)
        entities: torch.Tensor,     # (N, K, D_ENT or D_ENT_V414)
        entity_mask: torch.Tensor,  # (N, K) True=valid
        globals_vec: torch.Tensor,  # (N, D_GLOB)
        precomputed_edges: Optional[torch.Tensor] = None,  # (N, K, K, PAIR_EDGE_DIM)
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        cnn_feat = self.cnn(ego_grid)
        h = self.ent_proj(entities[..., :D_ENT])
        g = self.glob_proj(globals_vec)

        valid = entity_mask.clone()
        valid[:, 0] = True
        pad_mask = ~valid
        attn_bias: Optional[torch.Tensor] = None
        if self.pair_kernel is not None and self.pair_rel is not None:
            edges = precomputed_edges if precomputed_edges is not None else self.pair_kernel(entities, valid)
            h, attn_bias = self.pair_rel(h, pad_mask, edges)
        sdpa_mask = (
            ~pad_mask[:, None, None, :]
            if attn_bias is None
            else attn_bias.to(h.dtype).masked_fill(pad_mask[:, None, None, :], float("-inf"))
        )
        for blk in self.blocks:
            h = blk(h, key_padding_mask=pad_mask, sdpa_mask=sdpa_mask)
        h = self.final_ln(h)  # (N, K, d)

        q = self.pool_q_norm(self.pool_q(g)).unsqueeze(1)
        k = self.pool_k_norm(self.pool_k(h))
        v = self.pool_v(h)
        p_scale = self.pool_scale.clamp(0.5, 3.0) / math.sqrt(self.d_model)
        scores = torch.matmul(q, k.transpose(-2, -1)) * p_scale
        scores_f = scores.float().masked_fill(pad_mask.unsqueeze(1), -1e9)
        w = torch.softmax(scores_f, dim=-1).to(v.dtype)
        pooled = torch.matmul(w, v).squeeze(1)

        self_tok = h[:, 0, :]
        fused = self.pre_gru(torch.cat([cnn_feat, self_tok, pooled, g], dim=-1))  # (N, hidden_dim)
        return fused, h

    def forward_seq(
        self,
        ego_grid: torch.Tensor,     # (B, L, C, 9, 9)
        entities: torch.Tensor,     # (B, L, K, D_ENT)
        entity_mask: torch.Tensor,  # (B, L, K)
        globals_vec: torch.Tensor,  # (B, L, D_GLOB)
        h_in: torch.Tensor,         # (1, B, hidden_dim)
        resets: Optional[torch.Tensor] = None,  # (B, L) float 1.0 where episode reset BEFORE step t
        precomputed_edges: Optional[torch.Tensor] = None,  # (B, L, K, K, PAIR_EDGE_DIM)
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, L, K, De = entities.shape
        M = B * L
        edges_flat = precomputed_edges.reshape(M, K, K, PAIR_EDGE_DIM) if precomputed_edges is not None else None
        feat_flat, h_ent_flat = self.encode_frame(
            ego_grid.reshape(M, *ego_grid.shape[2:]),
            entities.reshape(M, K, De),
            entity_mask.reshape(M, K),
            globals_vec.reshape(M, D_GLOB),
            precomputed_edges=edges_flat,
        )
        feat = feat_flat.reshape(B, L, self.hidden_dim)

        if resets is None or not torch.any(resets > 0.5):
            out, h_next = self.gru(feat, h_in)
        else:
            outs = []
            h_cur = h_in
            for t in range(L):
                m = (1.0 - resets[:, t]).view(1, B, 1)
                h_cur = h_cur * m
                o_t, h_cur = self.gru(feat[:, t : t + 1, :], h_cur)
                outs.append(o_t)
            out = torch.cat(outs, dim=1)
            h_next = h_cur

        # Pointer skill logits over all K entities (post-GRU LN + QK-Norm + tanh soft-cap)
        out_flat = self.post_gru_ln(out.reshape(M, self.hidden_dim))
        sq = self.sq_norm(self.skill_queries(out_flat).view(M, NUM_ENTITY_SKILLS, self.d_model))
        ek = self.ek_norm(self.ent_keys(h_ent_flat))  # (M, K, d)
        ptr_sc = self.ptr_scale.clamp(0.1, 3.0) / math.sqrt(self.d_model)
        ptr = torch.einsum("msd,mkd->mks", sq, ek) * ptr_sc
        ptr = ptr + self.ent_skill_bias(h_ent_flat)  # (M, K, 3)
        ptr_flat = ptr.reshape(M, K * NUM_ENTITY_SKILLS)
        if K < MAX_ENT:
            pad_ptr = ptr_flat.new_zeros((M, (MAX_ENT - K) * NUM_ENTITY_SKILLS))
            ptr_flat = torch.cat([ptr_flat, pad_ptr], dim=-1)
        esc_flat = self.escape_head(out_flat)  # (M, 9)
        raw_logits = torch.cat([ptr_flat, esc_flat], dim=-1)
        if self.logit_softcap > 0.0:
            cap = self.logit_softcap
            raw_logits = cap * torch.tanh(raw_logits / cap)
        logits = raw_logits.reshape(B, L, MAX_ACTIONS)
        return logits, out, h_next


class NativeV4IndependentDualCritic(nn.Module):
    """Independent Centralized Dual-Head CTDE Critic (zero weight sharing with Actor!).

    Consumes Chef 0's global entity view + BOTH chefs' ego terrain & global vectors so
    V_ext and V_int never corrupt the Actor's Transformer/GRU representation!
    """

    def __init__(
        self,
        d_model: int = 160,
        n_heads: int = 4,
        n_layers: int = 2,
        hidden_dim: int = 256,
        sk_equivariant: bool = False,
    ):
        super().__init__()
        self.d_model = d_model
        self.sk_equivariant = bool(sk_equivariant)
        self.cnn = EgoTerrainResNet(EGO_GRID_C, out_dim=d_model // 2)
        self.ent_proj = nn.Sequential(
            nn.Linear(D_ENT, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.pair_kernel = ThermometerPairwiseKernel(MAX_ENT) if self.sk_equivariant else None
        self.pair_rel = RelationalPairModule(d_model, n_heads, n_layers=n_layers, rel_heads=4, d_edge=24) if self.sk_equivariant else None
        self.blocks = nn.ModuleList([PreLNTransformerBlock(d_model, n_heads, n_layers=n_layers) for _ in range(n_layers)])
        self.final_ln = nn.LayerNorm(d_model)
        self.pool1 = nn.Linear(d_model, 1)
        self.pool2 = nn.Linear(d_model, 1)

        # Features: p0_tok(d) + p1_tok(d) + pool1(d) + pool2(d) + cnn0(d/2) + cnn1(d/2) + g0(32) + g1(32)
        in_dim = d_model * 5 + D_GLOB * 2
        self.trunk = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.v_ext_head = PopArtValueHead(hidden_dim, beta=0.01, min_std=0.1)
        self.v_int_head = PopArtValueHead(hidden_dim, beta=0.02, min_std=0.1)
        self.apply(lambda m: _ortho_init(m, gain=math.sqrt(2.0)))
        for blk in self.blocks:
            blk.init_residual_projections()
        if self.pair_rel is not None:
            self.pair_rel.init_residual_projections()

    def _attn_pool(self, h: torch.Tensor, pad_mask: torch.Tensor, scorer: nn.Linear) -> torch.Tensor:
        w = scorer(h).squeeze(-1).float()
        w = 15.0 * torch.tanh(w / 15.0)
        w = w.masked_fill(pad_mask, -1e9)
        alpha = torch.softmax(w, dim=-1).to(h.dtype).unsqueeze(-1)
        return (h * alpha).sum(dim=1)

    def forward(
        self,
        ego0: torch.Tensor,        # (N, C, 9, 9)
        ego1: torch.Tensor,        # (N, C, 9, 9)
        ent0: torch.Tensor,        # (N, K, D_ENT or D_ENT_V414)
        emask0: torch.Tensor,      # (N, K) True=valid
        g0: torch.Tensor,          # (N, D_GLOB)
        g1: torch.Tensor,          # (N, D_GLOB)
        precomputed_edges: Optional[torch.Tensor] = None,  # (N, K, K, PAIR_EDGE_DIM)
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        c0 = self.cnn(ego0)
        c1 = self.cnn(ego1)
        h = self.ent_proj(ent0[..., :D_ENT])
        valid = emask0.clone()
        valid[:, 0] = True
        pad_mask = ~valid
        attn_bias: Optional[torch.Tensor] = None
        if self.pair_kernel is not None and self.pair_rel is not None:
            edges = precomputed_edges if precomputed_edges is not None else self.pair_kernel(ent0, valid)
            h, attn_bias = self.pair_rel(h, pad_mask, edges)
        sdpa_mask = (
            ~pad_mask[:, None, None, :]
            if attn_bias is None
            else attn_bias.to(h.dtype).masked_fill(pad_mask[:, None, None, :], float("-inf"))
        )
        for blk in self.blocks:
            h = blk(h, key_padding_mask=pad_mask, sdpa_mask=sdpa_mask)
        h = self.final_ln(h)

        p0_tok = h[:, 0, :]
        p1_tok = h[:, 1, :]
        g_pool1 = self._attn_pool(h, pad_mask, self.pool1)
        g_pool2 = self._attn_pool(h, pad_mask, self.pool2)

        feat = self.trunk(torch.cat([p0_tok, p1_tok, g_pool1, g_pool2, c0, c1, g0, g1], dim=-1))
        return self.v_ext_head(feat).squeeze(-1), self.v_int_head(feat).squeeze(-1)


class NativeRealMAPPOAgent(nn.Module):
    """v4 Native Real-Unity 2P Co-op MAPPO Agent (Pointer Actor + Independent Dual-Head CTDE Critic)."""

    def __init__(
        self,
        d_model: int = 192,
        n_heads: int = 6,
        actor_layers: int = 4,
        critic_d_model: int = 160,
        critic_layers: int = 2,
        hidden_dim: int = 256,
        logit_softcap: float = 15.0,
        sk_equivariant: bool = False,
    ):
        super().__init__()
        self.sk_equivariant = bool(sk_equivariant)
        self.actor = NativeV4PointerActor(
            d_model=d_model, n_heads=n_heads, n_layers=actor_layers, hidden_dim=hidden_dim,
            logit_softcap=logit_softcap, sk_equivariant=self.sk_equivariant,
        )
        self.critic = NativeV4IndependentDualCritic(
            d_model=critic_d_model, n_heads=4, n_layers=critic_layers, hidden_dim=hidden_dim,
            sk_equivariant=self.sk_equivariant,
        )
        self.hidden_dim = hidden_dim

    def init_hidden(self, batch_agents: int, device: torch.device) -> torch.Tensor:
        return torch.zeros(1, batch_agents, self.hidden_dim, device=device)

    def critic_values(
        self,
        ego_grid: torch.Tensor,     # (E, 2, C, 9, 9)
        entities: torch.Tensor,     # (E, 2, K, D_ENT)
        entity_mask: torch.Tensor,  # (E, 2, K)
        globals_vec: torch.Tensor,  # (E, 2, D_GLOB)
        precomputed_edges0: Optional[torch.Tensor] = None,  # (E, K, K, PAIR_EDGE_DIM)
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.critic(
            ego_grid[:, 0], ego_grid[:, 1],
            entities[:, 0], entity_mask[:, 0],
            globals_vec[:, 0], globals_vec[:, 1],
            precomputed_edges=precomputed_edges0,
        )

    def act_actor_only(
        self,
        ego_grid: torch.Tensor,     # (E*2, C, 9, 9)
        entities: torch.Tensor,     # (E*2, K, D_ENT)
        entity_mask: torch.Tensor,  # (E*2, K)
        globals_vec: torch.Tensor,  # (E*2, D_GLOB)
        action_mask: torch.Tensor,  # (E*2, MAX_ACTIONS)
        h_in: torch.Tensor,         # (1, E*2, H)
        deterministic: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Zero-sync, CUDA-Graph-safe Actor-only sampling for async rollout server (skips unused Critic)."""
        logits, _, h_next = self.actor.forward_seq(
            ego_grid.unsqueeze(1),
            entities.unsqueeze(1),
            entity_mask.unsqueeze(1),
            globals_vec.unsqueeze(1),
            h_in,
        )
        # Branchless WAIT fallback if an action mask row is all-False (zero GPU->CPU sync!)
        safe_mask = action_mask.clone()
        safe_mask[:, MAX_ENT * NUM_ENTITY_SKILLS] |= ~safe_mask.any(dim=-1)
        logits_f = logits.squeeze(1).float().masked_fill(~safe_mask, -1e9)
        log_probs = F.log_softmax(logits_f, dim=-1)
        if deterministic:
            acts = logits_f.argmax(dim=-1)
        else:
            # Exact Categorical sampling via Gumbel-Max (100% CUDA-Graph capture safe!)
            u = torch.empty_like(logits_f).uniform_(1e-6, 1.0 - 1e-6)
            gumbel = -torch.log(-torch.log(u))
            acts = (logits_f + gumbel).argmax(dim=-1)
        logp = log_probs.gather(-1, acts.unsqueeze(-1)).squeeze(-1)
        return acts, logp, h_next

    def act(
        self,
        ego_grid: torch.Tensor,     # (E*2, C, 9, 9)
        entities: torch.Tensor,     # (E*2, K, D_ENT)
        entity_mask: torch.Tensor,  # (E*2, K)
        globals_vec: torch.Tensor,  # (E*2, D_GLOB)
        action_mask: torch.Tensor,  # (E*2, MAX_ACTIONS)
        h_in: torch.Tensor,         # (1, E*2, H)
        deterministic: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        logits, _, h_next = self.actor.forward_seq(
            ego_grid.unsqueeze(1),
            entities.unsqueeze(1),
            entity_mask.unsqueeze(1),
            globals_vec.unsqueeze(1),
            h_in,
        )
        safe_mask = action_mask.clone()
        safe_mask[:, MAX_ENT * NUM_ENTITY_SKILLS] |= ~safe_mask.any(dim=-1)
        logits_f = logits.squeeze(1).float().masked_fill(~safe_mask, -1e9)
        dist = torch.distributions.Categorical(logits=logits_f)
        acts = logits_f.argmax(dim=-1) if deterministic else dist.sample()
        logp = dist.log_prob(acts)

        E = ego_grid.shape[0] // 2
        v_ext, v_int = self.critic_values(
            ego_grid.reshape(E, 2, *ego_grid.shape[1:]),
            entities.reshape(E, 2, *entities.shape[1:]),
            entity_mask.reshape(E, 2, *entity_mask.shape[1:]),
            globals_vec.reshape(E, 2, *globals_vec.shape[1:]),
        )
        return acts, logp, v_ext, v_int, h_next

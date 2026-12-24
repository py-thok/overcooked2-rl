"""PPO math, advantage normalization, entropy schedules, optimizer, and checkpoint helpers."""
from __future__ import annotations

import math
import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from oc2_rl.real_native.native_obs import MAX_ENT, NUM_ENTITY_SKILLS
from oc2_rl.real_native.real_plr import RealCampaignPLR


def compute_gae_vec_exact(
    rewards: np.ndarray,      # (T, E)
    values: np.ndarray,       # (T, E)
    last_val: np.ndarray,     # (E,)
    terminated: np.ndarray,   # (T, E) bool — TRUE episode end (round over -> NO bootstrap)
    truncated: np.ndarray,    # (T, E) bool — artificial cutoff -> bootstrap `final_values[t]`!
    final_values: np.ndarray, # (T, E) float32 — critic value of pre-reset terminal obs where truncated[t] is True
    gamma: float,
    lam: float,
    dt_used: Optional[np.ndarray] = None,  # (T, E) real game seconds per macro step (Semi-MDP continuous-time discounting!)
    dt_ref: float = 0.65,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact Gymnasium-compliant Semi-MDP GAE separating terminated vs truncated with pre-reset final_values.

    When `dt_used` is provided, uses exact continuous-time discounting `gamma_t = gamma ** (dt_used / dt_ref)`
    AND trace decay `lambda_t = lam ** (dt_used / dt_ref)` (v4.4) so the credit horizon is measured in game
    seconds: a burst of 0.08s micro-steps (stall / fall) no longer decays lambda^k credit of a long skill.
    """
    T, E = rewards.shape
    adv = np.zeros((T, E), dtype=np.float32)
    last_gae = np.zeros(E, dtype=np.float32)
    ref = max(float(dt_ref), 1e-3)
    for t in reversed(range(T)):
        next_is_last = (t == T - 1)
        next_val_roll = last_val if next_is_last else values[t + 1]
        term_f = terminated[t].astype(np.float32)
        done_f = np.logical_or(terminated[t], truncated[t]).astype(np.float32)
        if dt_used is not None:
            dt_t = np.clip(dt_used[t], 0.04, 2.0).astype(np.float32)
            g_t = np.power(np.float32(gamma), dt_t / np.float32(ref))
            l_t = np.power(np.float32(lam), dt_t / np.float32(ref))
        else:
            g_t = np.float32(gamma)
            l_t = np.float32(lam)
        # If terminated -> bootstrap 0.0; if truncated -> bootstrap final_values[t]; else -> next_val_roll!
        nxt_v = np.where(truncated[t], final_values[t], next_val_roll) * (1.0 - term_f)
        delta = rewards[t] + g_t * nxt_v - values[t]
        last_gae = delta + g_t * l_t * (1.0 - done_f) * last_gae
        adv[t] = last_gae
    ret = adv + values
    return adv, ret


class RunningAdvantageRMS:
    """Slow-EMA advantage RMS tracker for EV-debiased extrinsic/intrinsic advantage combination (v4.14).

    Corrects the sqrt((1 - EV_int) / (1 - EV_ext)) inflation caused by dividing advantages by PopArt
    RETURN standard deviation sigma_R, while the floor `floor_frac * sigma_R` guarantees strict
    boundedness on zero-delivery batches and as EV -> 1.
    """

    def __init__(self, beta: float = 0.02):
        self.beta = float(beta)
        self.ms = 0.0
        self.initialized = False

    def update(self, adv: np.ndarray) -> float:
        if adv.size == 0:
            return self.rms
        b_ms = float(np.mean(np.square(adv.astype(np.float64))))
        if not self.initialized:
            self.ms = b_ms
            self.initialized = True
        else:
            self.ms = (1.0 - self.beta) * self.ms + self.beta * b_ms
        return self.rms

    @property
    def rms(self) -> float:
        return float(math.sqrt(max(self.ms, 0.0)))

    def effective_scale(self, popart_sigma: float, floor_frac: float = 0.25) -> float:
        return float(max(self.rms, float(floor_frac) * float(popart_sigma), 1e-3))

    def state_dict(self) -> Dict[str, Any]:
        return {"ms": self.ms, "initialized": self.initialized, "beta": self.beta}

    def load_state_dict(self, st: Optional[Dict[str, Any]]) -> None:
        if not st:
            return
        self.ms = float(st.get("ms", self.ms))
        self.initialized = bool(st.get("initialized", self.initialized))


def combine_advantages_scaled(
    adv_ext: np.ndarray,       # (T, B)
    adv_int: np.ndarray,       # (T, B)
    traj_scenes: List[str],
    plr: Optional[RealCampaignPLR],
    int_coef_start: float,
    int_coef_end: float,
    fallback_int_coef: float,
    ext_scale: float,
    int_scale: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return-scale combination of extrinsic + intrinsic advantages followed by ONE batch normalization (v4.4).

    Hands-on Modern RL ch.10 (PPO math / GAE): normalize the GAE advantage once. v4.1-v4.3 zeroed A_ext on
    every trajectory without an extrinsic reward (discarding the critic's TD bootstrap signal on 90% of
    64-step slices), re-standardized negative-only trajectories with a 0.35 std floor, unit-scaled a nearly
    pure-noise A_int, then divided each trajectory by its own RMS -- amplifying deterministic-timeout noise of
    unsolved scenes up to 2.5x while shrinking the rare delivery trajectories. Here each stream is divided by
    its PopArt return scale (so ext/int are commensurate and beta keeps its meaning), and the sum is
    standardized once over the whole batch.
    """
    T, B = adv_ext.shape
    betas = np.empty((B,), dtype=np.float32)
    for b in range(B):
        sc = traj_scenes[b] if b < len(traj_scenes) else ""
        if plr is not None and sc:
            betas[b] = plr.curiosity_coef(sc, int_coef_start, int_coef_end)
        else:
            betas[b] = float(fallback_int_coef)
    a_e = adv_ext.astype(np.float32) / float(max(ext_scale, 1e-3))
    a_i = adv_int.astype(np.float32) / float(max(int_scale, 1e-3))
    adv_raw = a_e + betas[None, :] * a_i
    std = float(adv_raw.std())
    if std > 1e-6:
        adv_comb = ((adv_raw - float(adv_raw.mean())) / (std + 1e-8)).astype(np.float32)
    else:
        adv_comb = np.zeros_like(adv_raw, dtype=np.float32)
    return adv_comb, betas


def compute_guarded_ent_coef(
    ent_start: float,
    ent_end: float,
    progress: float,
    plr: Optional[RealCampaignPLR] = None,
    recent_scores: Optional[List[float]] = None,
    ema_full_score: float = 150.0,
) -> float:
    """Zero-Delivery Entropy Guard (v4.4): anneal entropy only as fast as the frontier tier actually delivers.

    eff_prog = min(progress, frontier success rate), where the success rate is the mean per-scene fraction of
    episodes with >= 1 delivery. v4.3 used the frontier MEAN SCORE EMA, which stays <= 0 forever once timeout
    penalties are counted (8 unsolved Tier-1 scenes at -150), locking ent_coef at ent_start indefinitely.
    """
    if plr is not None:
        deliv_prog = float(np.clip(plr.frontier_success(), 0.0, 1.0))
    else:
        frontier_ema = float(np.mean(recent_scores[-50:])) if recent_scores else 0.0
        deliv_prog = float(np.clip(frontier_ema / max(float(ema_full_score), 1.0), 0.0, 1.0))
    eff_prog = min(float(np.clip(progress, 0.0, 1.0)), deliv_prog)
    return float(ent_start) + (float(ent_end) - float(ent_start)) * eff_prog


def compute_per_traj_ent_coefs(
    traj_scenes: List[str],
    plr: Optional[RealCampaignPLR],
    ent_start: float,
    ent_end: float,
    progress: float,
    fallback_ent_coef: float,
) -> np.ndarray:
    """Per-trajectory entropy coefficients aligned with per-scene `curiosity_coef`.

    Each trajectory uses its own scene's confidence-gated `plr.ent_coef(...)` so already-mastered
    review scenes anneal smoothly toward `ent_end` while unsolved/new-tier scenes retain `ent_start`.
    """
    out = np.full((len(traj_scenes),), float(fallback_ent_coef), dtype=np.float32)
    if plr is None:
        return out
    for b, sc in enumerate(traj_scenes):
        if sc and sc in plr.succ_ema:
            out[b] = float(plr.ent_coef(sc, ent_start, ent_end, progress))
    return out


def compute_hierarchical_entropy(
    logits_f: torch.Tensor,
    safe_am: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute `(ent_bonus_step, ent_flat_step)` in FP32 with chain-rule RAW_MOVE debiasing.

    By the chain rule of Shannon entropy, flat entropy over `[entity_skills, WAIT, 8x RAW_MOVE]` is:
        H_flat = H_macro(p_ent, p_wait, Q) + Q * H_dir(q_1/Q .. q_8/Q),   Q = sum(q_1..q_8).
    In flat PPO, `Q * H_dir` injects an artificial `+ln(8) ~= +2.08` nat gradient subsidy toward
    raising total RAW_MOVE probability Q on non-piloting steps.

    Replacing `Q * H_dir` with `Q.detach() * H_dir` eliminates the spurious `+ln(8)` bias on Q
    in BOTH normal walking AND piloting states (preventing 8:1 entropy-subsidized terminal camping
    on MovingPlatform2-5 where 1 exit action competes against 8 RAW_MOVE directions!), while keeping
    all 8 RAW_MOVE directions legal and uniformly explored whenever driving/moving is chosen.
    """
    raw_start = MAX_ENT * NUM_ENTITY_SKILLS + 1  # 289 (WAIT is 288)
    masked_logits = logits_f.masked_fill(~safe_am, -1e9)
    log_p = F.log_softmax(masked_logits, dim=-1)
    p = torch.exp(log_p) * safe_am.float()
    ent_flat = -(p * log_p).sum(dim=-1)

    p_non_raw = p[..., :raw_start]
    log_p_non_raw = log_p[..., :raw_start]
    h_non_raw = -(p_non_raw * log_p_non_raw).sum(dim=-1)

    raw_mask = safe_am[..., raw_start:]
    raw_count = raw_mask.sum(dim=-1)
    q = p[..., raw_start:].sum(dim=-1)
    q_clamped = q.clamp_min(1e-12)
    h_q = torch.where(q > 1e-12, -q * torch.log(q_clamped), torch.zeros_like(q))
    h_macro = h_non_raw + h_q

    has_raw2 = raw_count >= 2
    safe_raw_mask = raw_mask.clone()
    safe_raw_mask[..., 0] |= ~raw_mask.any(dim=-1)
    raw_logits = logits_f[..., raw_start:].masked_fill(~safe_raw_mask, -1e9)
    log_q_cond = F.log_softmax(raw_logits, dim=-1)
    q_cond = torch.exp(log_q_cond) * safe_raw_mask.float()
    h_dir = -(q_cond * log_q_cond).sum(dim=-1)
    h_dir = torch.where(has_raw2, h_dir, torch.zeros_like(h_dir))

    ent_hier = h_macro + q.detach() * h_dir
    return ent_hier, ent_flat


def build_ppo_optimizer(
    agent: nn.Module,
    lr_actor: float,
    lr_critic: float,
    weight_decay: float = 1e-4,
) -> torch.optim.Optimizer:
    """Decoupled AdamW with weight decay on 2D+ weights only (zero decay on biases, Norms, scales, and PopArt heads)."""
    wd = max(float(weight_decay), 0.0)

    def _split(mod: nn.Module, skip_prefixes: Tuple[str, ...] = ()) -> Tuple[List[nn.Parameter], List[nn.Parameter]]:
        decay_p: List[nn.Parameter] = []
        nodecay_p: List[nn.Parameter] = []
        for name, p in mod.named_parameters():
            if not p.requires_grad:
                continue
            if (
                p.ndim < 2
                or name.endswith(".bias")
                or "norm" in name.lower()
                or ".ln" in name.lower()
                or ".gn" in name.lower()
                or any(name.startswith(pref) for pref in skip_prefixes)
            ):
                nodecay_p.append(p)
            else:
                decay_p.append(p)
        return decay_p, nodecay_p

    a_dec, a_nod = _split(agent.actor)
    c_dec, c_nod = _split(agent.critic, skip_prefixes=("v_ext_head.", "v_int_head."))
    groups = [
        {"params": a_dec, "lr": float(lr_actor), "weight_decay": wd, "role": "actor"},
        {"params": a_nod, "lr": float(lr_actor), "weight_decay": 0.0, "role": "actor"},
        {"params": c_dec, "lr": float(lr_critic), "weight_decay": wd, "role": "critic"},
        {"params": c_nod, "lr": float(lr_critic), "weight_decay": 0.0, "role": "critic"},
    ]
    groups = [g for g in groups if g["params"]]
    return torch.optim.AdamW(groups, eps=1e-5)


def set_ppo_lr(opt: torch.optim.Optimizer, lr_actor: float, lr_critic: float, lr_scale: float) -> None:
    for pg in opt.param_groups:
        base = float(lr_actor) if pg.get("role") == "actor" else float(lr_critic)
        pg["lr"] = base * float(lr_scale)


def make_plr_from_cfg(plr_cfg: Dict[str, Any], tiers: List[List[str]], seed: int) -> RealCampaignPLR:
    return RealCampaignPLR(
        tiers=tiers,
        ema_alpha=float(plr_cfg.get("ema_alpha", 0.15)),
        seed=seed,
        start_unlocked_tiers=int(plr_cfg.get("start_unlocked_tiers", 1)),
        unlock_min_deliv=float(plr_cfg.get("unlock_min_deliv", 1.0)),
        unlock_frac=float(plr_cfg.get("unlock_frac", 0.8)),
        unsolved_floor=float(plr_cfg.get("unsolved_floor", 0.3)),
        frontier_mix=float(plr_cfg.get("frontier_mix", 0.75)),
        step_normalize=bool(plr_cfg.get("step_normalize", True)),
    )


def adapt_state_dict_for_warm_start(sd: Dict[str, torch.Tensor], agent: nn.Module, tag: str = "") -> Dict[str, torch.Tensor]:
    """Function-preserving checkpoint surgery for input-width growth (v4.13 D_ENT 64 -> 72).

    Any parameter whose shape differs from the live model ONLY by a larger trailing (input) dimension is
    zero-padded on the new input columns, so the warm-started network computes exactly the same outputs as
    the source checkpoint until gradients start using the new features. Every other mismatch raises.
    """
    tgt = agent.state_dict()
    out: Dict[str, torch.Tensor] = {}
    padded: List[str] = []
    for k, v in sd.items():
        if k not in tgt:
            out[k] = v
            continue
        tv = tgt[k]
        if tuple(v.shape) == tuple(tv.shape):
            out[k] = v
            continue
        if v.dim() == tv.dim() and v.dim() >= 2 and tuple(v.shape[:-1]) == tuple(tv.shape[:-1]) and v.shape[-1] < tv.shape[-1]:
            nv = torch.zeros(tv.shape, dtype=v.dtype, device=v.device)
            nv[..., : v.shape[-1]] = v
            out[k] = nv
            padded.append(f"{k}:{tuple(v.shape)}->{tuple(tv.shape)}")
            continue
        raise RuntimeError(f"[{tag}] incompatible checkpoint tensor {k}: {tuple(v.shape)} vs model {tuple(tv.shape)}")
    if padded:
        print(f"[{tag}] Warm-start zero-padded new input columns: {padded}", flush=True)
    return out


def resume_training_state(
    cfg: Dict[str, Any],
    plr_cfg: Dict[str, Any],
    device: torch.device,
    agent: nn.Module,
    rnd: nn.Module,
    plr: Optional[RealCampaignPLR],
    tag: str,
    adv_ext_rms: Optional["RunningAdvantageRMS"] = None,
    adv_int_rms: Optional["RunningAdvantageRMS"] = None,
) -> Tuple[int, int]:
    """Load model / RND / PLR / adv RMS state from `cfg['resume_ckpt']`; returns (start_upd, global_steps)."""
    resume_ckpt = cfg.get("resume_ckpt")
    start_upd, global_steps = 1, 0
    if not (resume_ckpt and os.path.exists(resume_ckpt)):
        return start_upd, global_steps
    ck = torch.load(resume_ckpt, map_location=device, weights_only=False)
    agent.load_state_dict(adapt_state_dict_for_warm_start(ck["model"], agent, tag=tag))
    if "rnd" in ck and ck["rnd"] is not None:
        # strict=False: pre-v4.4 checkpoints lack the NGU modulator error stats (initialized on first update).
        missing, unexpected = rnd.load_state_dict(ck["rnd"], strict=False)
        if missing or unexpected:
            print(f"[{tag}] RND resume: missing={list(missing)} unexpected={list(unexpected)}", flush=True)
    if plr is not None and "plr" in ck and ck["plr"] is not None:
        plr.load_state_dict(ck["plr"], reset_unlocked=bool(plr_cfg.get("reset_unlocked_on_resume", False)))
        print(f"[{tag}] PLR resumed: unlocked_tiers={plr.unlocked_tiers}", flush=True)
    if adv_ext_rms is not None and ck.get("adv_ext_rms") is not None:
        adv_ext_rms.load_state_dict(ck["adv_ext_rms"])
    if adv_int_rms is not None and ck.get("adv_int_rms") is not None:
        adv_int_rms.load_state_dict(ck["adv_int_rms"])
    if bool(cfg.get("resume_keep_step", True)):
        start_upd = int(ck.get("update", 0)) + 1
        global_steps = int(ck.get("global_steps", 0))
    print(f"[{tag}] Resumed from {resume_ckpt} (start_upd={start_upd}, global_steps={global_steps:,})", flush=True)
    return start_upd, global_steps



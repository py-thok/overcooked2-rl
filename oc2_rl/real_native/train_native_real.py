"""v4 Native Real-Unity 2P Co-op Trainer (Single Closed-Loop CTDE MAPPO + Pointer Skills + RND x NGU + PLR).

Fixes ALL 15 architectural & mathematical bugs identified across v3:
  1. True 2P Co-op mode (1x normal chop speed = 1.4s) + 0-step intro freeze + 25Hz C# skill execution.
  2. Live dynamic stations + 9x9 live PhysX Ego Terrain Grid + zero-collision IngSlots + structured order trees.
  3. COMPLETELY INDEPENDENT Critic Transformer (zero V_int gradient corruption of Actor features!).
  4. Exact `terminated` vs `truncated` GAE with pre-reset `final_v` bootstrapping (zero cross-episode leakage!).
  5. Exact pre-reset `terminal_curiosity_state` scoring for RND x Episodic NGU (zero end-of-episode spike!).
  6. Combined advantage re-normalization + zero-delivery negative-timeout variance guard + healthy `ent_coef` (`0.012 -> 0.002`).
  7. Dynamic port pool + single-slot fault isolation + rich real-time cooking funnel telemetry.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import datetime
import json
import math
import os
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from oc2_rl.algo.curiosity import (
    EpisodicNoveltyTracker,
    FactoredEpisodicNoveltyTracker,
    FactoredRNDModule,
    RNDModule,
)
from oc2_rl.algo.sil import SILReplay
from oc2_rl.real_native.native_env import (
    ALL_44_REAL_SCENES,
    MVP_4_SCENES,
    ParallelNativeRealVecEnv,
    make_native_vec_env,
)
from oc2_rl.real_native.native_model import NativeRealMAPPOAgent
from oc2_rl.real_native.native_obs import (
    D_ENT,
    D_GLOB,
    EGO_GRID_C,
    EGO_GRID_SZ,
    MAX_ACTIONS,
    MAX_ENT,
    NATIVE_CURIOSITY_DIM,
    NUM_ENTITY_SKILLS,
    V414_CUR_SLICES,
    ent_dim_for_version,
)
from oc2_rl.real_native.real_plr import REAL_CAMPAIGN_TIERS, RealCampaignPLR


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
    is_piloting: torch.Tensor,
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
    _ = is_piloting  # kept in signature for caller compatibility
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
        unlock_threshold=float(plr_cfg.get("unlock_threshold", 40.0)),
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
) -> Tuple[int, int]:
    """Load model / RND / PLR state from `cfg['resume_ckpt']`; returns (start_upd, global_steps)."""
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
    if bool(cfg.get("resume_keep_step", True)):
        start_upd = int(ck.get("update", 0)) + 1
        global_steps = int(ck.get("global_steps", 0))
    print(f"[{tag}] Resumed from {resume_ckpt} (start_upd={start_upd}, global_steps={global_steps:,})", flush=True)
    return start_upd, global_steps


class NativeV4RolloutBuffer:
    def __init__(self, T: int, E: int, hidden_dim: int, obs_dtype: Any = np.float32, d_ent: int = D_ENT):
        self.T, self.E, self.H, self.d_ent = T, E, hidden_dim, int(d_ent)
        self.ego_grid = np.zeros((T, E, 2, EGO_GRID_C, EGO_GRID_SZ, EGO_GRID_SZ), dtype=obs_dtype)
        self.entities = np.zeros((T, E, 2, MAX_ENT, self.d_ent), dtype=obs_dtype)
        self.entity_mask = np.zeros((T, E, 2, MAX_ENT), dtype=bool)
        self.globals_vec = np.zeros((T, E, 2, D_GLOB), dtype=obs_dtype)
        self.action_mask = np.zeros((T, E, 2, MAX_ACTIONS), dtype=bool)
        self.curiosity_state = np.zeros((T, E, NATIVE_CURIOSITY_DIM), dtype=np.float32)
        self.h_in = np.zeros((T, E, 2, hidden_dim), dtype=np.float32)
        self.resets = np.zeros((T, E), dtype=np.float32)
        self.actions = np.zeros((T, E, 2), dtype=np.int64)
        self.logp = np.zeros((T, E, 2), dtype=np.float32)
        self.v_ext = np.zeros((T, E), dtype=np.float32)
        self.v_int = np.zeros((T, E), dtype=np.float32)
        self.final_v_ext = np.zeros((T, E), dtype=np.float32)
        self.final_v_int = np.zeros((T, E), dtype=np.float32)
        self.r_ext = np.zeros((T, E), dtype=np.float32)
        self.r_int = np.zeros((T, E), dtype=np.float32)
        self.terminated = np.zeros((T, E), dtype=bool)
        self.truncated = np.zeros((T, E), dtype=bool)
        self.dt_used = np.full((T, E), 0.65, dtype=np.float32)


def sil_ingest_slot(sil: "SILReplay", views: Dict[str, np.ndarray], item: Dict[str, Any]) -> None:
    """Copy one async chunk (fresh OR stale) out of SHM into the SIL episode stitcher BEFORE its slot is released."""
    sl = int(item["slot_id"])
    sil.ingest_chunk(
        gid=int(item["env_id"]),
        chunk={
            "ego_grid": views["ego_grid"][sl],
            "entities": views["entities"][sl],
            "entity_mask": views["entity_mask"][sl],
            "globals_vec": views["globals_vec"][sl],
            "action_mask": views["action_mask"][sl],
            "h_in": views["h_in"][sl],
            "actions": views["actions"][sl],
        },
        r_ext=views["r_ext"][sl],
        dt_used=views["dt_used"][sl],
        terminated=views["terminated"][sl],
        truncated=views["truncated"][sl],
        ep_records=item.get("ep_records") or [],
        last_entities=views["last_entities"][sl],
        last_globals=views["last_globals_vec"][sl],
    )


def run_sil_updates(
    sil: "SILReplay",
    agent: "NativeRealMAPPOAgent",
    opt: torch.optim.Optimizer,
    scaler: Any,
    s_cfg: Dict[str, Any],
    chunk_len: int,
    device: torch.device,
    use_amp: bool,
    amp_dtype: Any,
    max_grad_norm: float,
) -> Dict[str, float]:
    """Self-Imitation Learning updates (Oh et al. 2018) on scene-balanced chunks of stored delivering episodes.

    L_sil = coef * [ -log pi(a|s) * clip((R - V)/sigma_ext, 0, adv_clip)  +  value_coef * 0.5 * max(R_n - V_n, 0)^2 ]
    in the critic's PopArt-normalised units, restricted to genuine decision steps (>= 2 legal actions).
    """
    stats = {"sil_pol": 0.0, "sil_val": 0.0, "sil_pos": 0.0, "sil_adv": 0.0, "sil_n": 0.0}
    n_upd = int(s_cfg.get("updates_per_iter", 2))
    n_chunks = int(s_cfg.get("batch_chunks", 32))
    coef = float(s_cfg.get("coef", 0.5))
    v_coef = float(s_cfg.get("value_coef", 0.1))
    adv_clip = float(s_cfg.get("adv_clip", 3.0))
    done = 0
    for _ in range(n_upd):
        smp = sil.sample(n_chunks, chunk_len)
        if smp is None:
            break
        n = int(smp["returns"].shape[0])
        L = chunk_len
        ego = torch.as_tensor(smp["ego_grid"], device=device).float()        # (n, L, 2, C, 9, 9)
        ent = torch.as_tensor(smp["entities"], device=device).float()        # (n, L, 2, K, D)
        em = torch.as_tensor(smp["entity_mask"], device=device)      # (n, L, 2, K)
        gv = torch.as_tensor(smp["globals_vec"], device=device).float()      # (n, L, 2, G)
        am = torch.as_tensor(smp["action_mask"], device=device)      # (n, L, 2, A)
        act = torch.as_tensor(smp["actions"], device=device).long()  # (n, L, 2)
        h0 = torch.as_tensor(smp["h0"], device=device).float()       # (n, 2, H)
        rst = torch.as_tensor(smp["resets"], device=device)          # (n, L)
        ret = torch.as_tensor(smp["returns"], device=device).float() # (n, L)
        agent.train()
        de = int(ent.shape[-1])
        with torch.amp.autocast("cuda", enabled=(use_amp and device.type == "cuda"), dtype=amp_dtype):
            logits, _, _ = agent.actor.forward_seq(
                ego.transpose(1, 2).reshape(n * 2, L, EGO_GRID_C, EGO_GRID_SZ, EGO_GRID_SZ),
                ent.transpose(1, 2).reshape(n * 2, L, MAX_ENT, de),
                em.transpose(1, 2).reshape(n * 2, L, MAX_ENT),
                gv.transpose(1, 2).reshape(n * 2, L, D_GLOB),
                h0.reshape(1, n * 2, agent.hidden_dim),
                resets=rst.unsqueeze(1).expand(n, 2, L).reshape(n * 2, L),
            )
            ve_pred, _ = agent.critic(
                ego[:, :, 0].reshape(n * L, EGO_GRID_C, EGO_GRID_SZ, EGO_GRID_SZ),
                ego[:, :, 1].reshape(n * L, EGO_GRID_C, EGO_GRID_SZ, EGO_GRID_SZ),
                ent[:, :, 0].reshape(n * L, MAX_ENT, de),
                em[:, :, 0].reshape(n * L, MAX_ENT),
                gv[:, :, 0].reshape(n * L, D_GLOB),
                gv[:, :, 1].reshape(n * L, D_GLOB),
            )
        am_f = am.transpose(1, 2).reshape(n * 2, L, MAX_ACTIONS).clone()
        am_f[..., MAX_ENT * NUM_ENTITY_SKILLS] |= ~am_f.any(dim=-1)
        dist = torch.distributions.Categorical(logits=logits.float().masked_fill(~am_f, -1e9))
        lp = dist.log_prob(act.transpose(1, 2).reshape(n * 2, L))
        dec = (am_f.sum(dim=-1) > 1).float()
        r_n = agent.critic.v_ext_head.normalize(ret.reshape(n * L))
        v_n = agent.critic.v_ext_head.normalize(ve_pred.float().reshape(n * L))
        gap = (r_n - v_n).reshape(n, L)
        adv = gap.detach().clamp(min=0.0, max=adv_clip)
        adv_a = adv.unsqueeze(1).expand(n, 2, L).reshape(n * 2, L)
        den = dec.sum().clamp_min(1.0)
        pol_loss = -(lp * adv_a * dec).sum() / den
        val_loss = 0.5 * (gap.clamp(min=0.0) ** 2).mean()
        loss = coef * (pol_loss + v_coef * val_loss)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        nn.utils.clip_grad_norm_(agent.parameters(), max_grad_norm)
        scaler.step(opt)
        scaler.update()
        done += 1
        stats["sil_pol"] += float(pol_loss.item())
        stats["sil_val"] += float(val_loss.item())
        stats["sil_pos"] += float(((adv_a > 0).float() * dec).sum().item() / den.item())
        stats["sil_adv"] += float(adv.mean().item())
    if done:
        for k in ("sil_pol", "sil_val", "sil_pos", "sil_adv"):
            stats[k] = round(stats[k] / done, 5)
    stats["sil_n"] = float(done)
    return stats


def train_native(cfg: Dict[str, Any]) -> str:
    if bool((cfg.get("env") or {}).get("async_mode", False)):
        return train_native_async(cfg)
    seed = int(cfg.get("seed", 42))
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    device = torch.device(cfg.get("device", "cuda" if torch.cuda.is_available() else "cpu"))
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    exp_name = str(cfg.get("exp_name", "native_v4_2p"))
    run_dir = os.path.join(cfg.get("runs_root", "runs"), f"{ts}_{exp_name}")
    os.makedirs(run_dir, exist_ok=True)
    with open(os.path.join(run_dir, "config.yaml"), "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)

    e_cfg = cfg["env"]
    m_cfg = cfg.get("model", {})
    p_cfg = cfg["ppo"]
    c_cfg = cfg.get("curiosity", {})

    obs_version = str(e_cfg.get("obs_version", "v413"))
    sk_equivariant = bool(m_cfg.get("sk_equivariant", obs_version == "v414"))
    sk_augment = bool(e_cfg.get("sk_augment", sk_equivariant))
    d_ent = ent_dim_for_version(obs_version)
    factored_cur = bool(c_cfg.get("factored", obs_version == "v414"))
    cur_slices = V414_CUR_SLICES
    cur_weights = (
        float(c_cfg.get("w_chop", 0.5)),
        float(c_cfg.get("w_cook", 1.0)),
        float(c_cfg.get("w_plate", 1.2)),
        float(c_cfg.get("w_topo", 1.0)),
    )
    episodic_int = bool(p_cfg.get("episodic_int", obs_version == "v414"))
    ev_debiased_adv = bool(p_cfg.get("ev_debiased_adv", obs_version == "v414"))
    ev_floor_frac = float(p_cfg.get("ev_floor_frac", 0.25))

    agent = NativeRealMAPPOAgent(
        d_model=int(m_cfg.get("d_model", 192)),
        n_heads=int(m_cfg.get("n_heads", 6)),
        actor_layers=int(m_cfg.get("actor_layers", 4)),
        critic_d_model=int(m_cfg.get("critic_d_model", 160)),
        critic_layers=int(m_cfg.get("critic_layers", 2)),
        hidden_dim=int(m_cfg.get("hidden_dim", 256)),
        logit_softcap=float(m_cfg.get("logit_softcap", 15.0)),
        sk_equivariant=sk_equivariant,
    ).to(device)
    n_params = sum(p.numel() for p in agent.parameters())
    n_act = sum(p.numel() for p in agent.actor.parameters())
    n_cri = sum(p.numel() for p in agent.critic.parameters())
    print(
        f"[NativeV4-2P] Device={device} | obs={obs_version} sk_eq={sk_equivariant} factCur={factored_cur} "
        f"epInt={episodic_int} evDebias={ev_debiased_adv} | Params={n_params:,} (Actor={n_act:,}, IndepCritic={n_cri:,})",
        flush=True,
    )

    if factored_cur:
        rnd: nn.Module = FactoredRNDModule(
            slices=cur_slices,
            weights=cur_weights,
            feat_dim=int(c_cfg.get("feat_dim", 128)),
            lr=float(c_cfg.get("rnd_lr", 3e-4)),
            min_rms=float(c_cfg.get("min_rms", 0.25)),
        ).to(device)
    else:
        rnd = RNDModule(
            in_dim=NATIVE_CURIOSITY_DIM,
            feat_dim=int(c_cfg.get("feat_dim", 128)),
            lr=float(c_cfg.get("rnd_lr", 3e-4)),
            min_rms=float(c_cfg.get("min_rms", 0.25)),
        ).to(device)

    scenes = list(e_cfg.get("scenes", MVP_4_SCENES))
    plr_cfg = cfg.get("plr", {})
    use_plr = bool(plr_cfg.get("enabled", len(scenes) >= 2))
    plr: Optional[RealCampaignPLR] = None
    if use_plr:
        scene_set = set(scenes)
        custom_tiers = plr_cfg.get("custom_tiers")
        if custom_tiers:
            filtered_tiers = [[s for s in tier if s in scene_set] for tier in custom_tiers]
            filtered_tiers = [t for t in filtered_tiers if t]
        else:
            filtered_tiers = [[s for s in tier if s in scene_set] for tier in REAL_CAMPAIGN_TIERS]
            filtered_tiers = [t for t in filtered_tiers if t]
        if not filtered_tiers:
            filtered_tiers = [list(scenes)]
        plr = make_plr_from_cfg(plr_cfg, filtered_tiers, seed)

    start_upd, global_steps = resume_training_state(cfg, plr_cfg, device, agent, rnd, plr, tag="NativeV4-2P")
    resume_ckpt = cfg.get("resume_ckpt")

    opt = build_ppo_optimizer(
        agent,
        lr_actor=float(p_cfg.get("lr_actor", 2.5e-4)),
        lr_critic=float(p_cfg.get("lr_critic", 4e-4)),
        weight_decay=float(p_cfg.get("weight_decay", 1e-4)),
    )
    use_amp = bool(p_cfg.get("use_amp", device.type == "cuda"))
    amp_dtype = torch.bfloat16 if (use_amp and device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and device.type == "cuda" and amp_dtype == torch.float16))

    E = int(e_cfg.get("num_envs", 24))
    T = int(p_cfg.get("rollout_steps", 64))
    chunk_len = int(p_cfg.get("chunk_len", 16))
    assert T % chunk_len == 0

    skill_timescale = float(e_cfg.get("skill_timescale", 2.0))
    use_subproc = bool(e_cfg.get("use_subproc", True))
    num_proc_shards = int(e_cfg.get("num_proc_shards", 0))
    vec_env = make_native_vec_env(
        game_dir=str(e_cfg["game_dir"]),
        num_envs=E,
        base_port=int(e_cfg.get("base_port", 8810)),
        port_max=int(e_cfg.get("port_max", 9600)),
        scenes=scenes,
        max_skill_dt=float(e_cfg.get("max_skill_dt", 1.0)),
        skill_timescale=skill_timescale,
        max_steps=int(e_cfg.get("max_steps", 360)),
        d4_augment=bool(e_cfg.get("d4_augment", True)),
        max_rss_mb=float(e_cfg.get("max_rss_mb", 1500.0)),
        pin_cores=bool(e_cfg.get("pin_cores", False)),
        fake_nprocs=int(e_cfg.get("fake_nprocs", 2)),
        stagger_episodes=bool(e_cfg.get("stagger_episodes", True)),
        use_subproc=use_subproc,
        num_proc_shards=num_proc_shards,
        seed=seed,
        obs_version=obs_version,
        sk_augment=sk_augment,
    )

    if factored_cur:
        ep_nov: Any = FactoredEpisodicNoveltyTracker(
            num_envs=E,
            slices=cur_slices,
            weights=cur_weights,
            capacity=int(c_cfg.get("ep_capacity", 128)),
            k=int(c_cfg.get("ep_k", 5)),
        )
    else:
        ep_nov = EpisodicNoveltyTracker(
            num_envs=E,
            state_dim=NATIVE_CURIOSITY_DIM,
            capacity=int(c_cfg.get("ep_capacity", 128)),
            k=int(c_cfg.get("ep_k", 5)),
        )
    adv_ext_rms = RunningAdvantageRMS(beta=0.02)
    adv_int_rms = RunningAdvantageRMS(beta=0.02)

    buf = NativeV4RolloutBuffer(T=T, E=E, hidden_dim=agent.hidden_dim, d_ent=d_ent)
    term_cs_sync = np.zeros((T, E, NATIVE_CURIOSITY_DIM), dtype=np.float32)
    total_steps = int(cfg.get("total_steps", 4_000_000))
    rem_steps = max(T * E, total_steps - global_steps)
    num_updates = start_upd - 1 + max(1, rem_steps // (T * E))
    stop_file = os.path.join(run_dir, "STOP")
    metrics_path = os.path.join(run_dir, "metrics.jsonl")
    archive_dir = cfg.get("archive_dir")
    archive_pool: Optional[concurrent.futures.ThreadPoolExecutor] = None
    if archive_dir:
        os.makedirs(archive_dir, exist_ok=True)
        archive_pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)

    print(
        f"[NativeV4-2P] Booting {E} real headless 2P Overcooked! 2 instances across {len(scenes)} scenes "
        f"(PLR={use_plr}, max_skill_dt={e_cfg.get('max_skill_dt', 1.0)}s, skill_ts={skill_timescale}x, "
        f"subproc={use_subproc}, shards={getattr(vec_env, 'num_shards', 1)})...",
        flush=True,
    )
    init_scenes = [plr.sample() for _ in range(E)] if plr is not None else [scenes[i % len(scenes)] for i in range(E)]
    obs = vec_env.reset(scene_list=init_scenes)
    if not (resume_ckpt and os.path.exists(resume_ckpt)):
        rnd.warmup_stats(torch.as_tensor(obs["curiosity_state"], device=device))
    if factored_cur:
        ep_nov.seed_batch(obs["curiosity_state"])
    else:
        ep_nov.score_and_add(obs["curiosity_state"])
    h = agent.init_hidden(E * 2, device)
    prev_done = np.zeros(E, dtype=bool)

    recent_scores: List[float] = []
    recent_delivs: List[int] = []
    best_score50 = -1e9
    t_start = time.time()

    def _save_archive_atomic(path: str, payload: Dict[str, np.ndarray]) -> None:
        tmp = path + ".tmp.npz"
        np.savez_compressed(tmp, **payload)
        os.replace(tmp, path)

    try:
        for upd in range(start_upd, num_updates + 1):
            _gstop = os.environ.get("OC2_GLOBAL_STOP_FILE", "/tmp/oc2_stop_all")
            if (
                os.path.exists(stop_file)
                or os.path.exists(os.path.join(os.path.dirname(run_dir), "STOP_ALL"))
                or (_gstop and os.path.exists(_gstop))
            ):
                print(f"[NativeV4-2P] STOP detected at upd {upd}, saving & shutting down workers cleanly...", flush=True)
                break

            progress = min(1.0, global_steps / max(total_steps, 1))
            lr_scale = 1.0 - 0.70 * progress
            set_ppo_lr(opt, float(p_cfg.get("lr_actor", 2.5e-4)), float(p_cfg.get("lr_critic", 4e-4)), lr_scale)

            ent_coef = compute_guarded_ent_coef(
                float(p_cfg.get("ent_coef_start", 0.015)),
                float(p_cfg.get("ent_coef_end", 0.004)),
                progress,
                plr=plr,
                recent_scores=recent_scores,
                ema_full_score=float(p_cfg.get("ent_guard_full_score", 150.0)),
            )
            int_coef = float(c_cfg.get("int_coef_start", 0.35)) + (
                float(c_cfg.get("int_coef_end", 0.04)) - float(c_cfg.get("int_coef_start", 0.35))
            ) * progress

            agent.eval()
            t_r0 = time.time()
            roll_game_dt = 0.0
            op_counts = np.zeros(5, dtype=np.int64)
            changed_sum = 0.0
            changed_cnt = 0
            z_eff_sync = np.zeros_like(term_cs_sync)
            chg_sync = [np.zeros((T, E), dtype=np.float32) for _ in cur_slices] if factored_cur else []

            for t in range(T):
                buf.ego_grid[t] = obs["ego_grid"]
                buf.entities[t] = obs["entities"]
                buf.entity_mask[t] = obs["entity_mask"]
                buf.globals_vec[t] = obs["globals_vec"]
                buf.action_mask[t] = obs["action_mask"]
                buf.curiosity_state[t] = obs["curiosity_state"]
                buf.resets[t] = prev_done.astype(np.float32)

                if np.any(prev_done):
                    mask_h = torch.as_tensor(np.repeat(~prev_done, 2), device=device, dtype=torch.float32).view(1, E * 2, 1)
                    h = h * mask_h
                buf.h_in[t] = h.squeeze(0).detach().cpu().numpy().reshape(E, 2, -1)

                with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(use_amp and device.type == "cuda")):
                    ego_t = torch.as_tensor(obs["ego_grid"].reshape(E * 2, EGO_GRID_C, EGO_GRID_SZ, EGO_GRID_SZ), device=device)
                    ent_t = torch.as_tensor(obs["entities"].reshape(E * 2, MAX_ENT, d_ent), device=device)
                    em_t = torch.as_tensor(obs["entity_mask"].reshape(E * 2, MAX_ENT), device=device)
                    g_t = torch.as_tensor(obs["globals_vec"].reshape(E * 2, D_GLOB), device=device)
                    am_t = torch.as_tensor(obs["action_mask"].reshape(E * 2, MAX_ACTIONS), device=device)
                    acts, logp, ve, vi, h = agent.act(ego_t, ent_t, em_t, g_t, am_t, h, deterministic=False)
                h = h.float()

                acts_np = acts.cpu().numpy().reshape(E, 2)
                buf.actions[t] = acts_np
                buf.logp[t] = logp.float().cpu().numpy().reshape(E, 2)
                buf.v_ext[t] = ve.float().cpu().numpy()
                buf.v_int[t] = vi.float().cpu().numpy()

                obs, r_ext, term, trunc, infos = vec_env.step(
                    acts_np,
                    scene_sampler=(plr.sample if plr is not None else None),
                )
                done = np.logical_or(term, trunc)
                buf.r_ext[t] = r_ext
                buf.terminated[t] = term
                buf.truncated[t] = trunc
                buf.final_v_ext[t].fill(0.0)
                buf.final_v_int[t].fill(0.0)

                # Gather PRE-RESET terminal curiosity states (ZERO cross-episode/cross-level spike!)
                # Pure discrete-milestone gating: r_int fires ONLY on genuine kitchen state change
                # ||term_cs - cur_cs|| > 1e-3 (step-rate invariant, zero idle/stalled/spam exploit!)
                term_cs = np.stack([inf["terminal_curiosity_state"] for inf in infos], axis=0)
                term_cs_sync[t] = term_cs
                if factored_cur:
                    step_chg: List[List[bool]] = []
                    for idx_e in range(E):
                        z_e, chg_e = ep_nov.advance_one(idx_e, buf.curiosity_state[t, idx_e], term_cs[idx_e])
                        z_eff_sync[t, idx_e] = z_e
                        step_chg.append(chg_e)
                        for g_i, c_flag in enumerate(chg_e):
                            if c_flag:
                                chg_sync[g_i][t, idx_e] = 1.0
                    with torch.no_grad():
                        alphas_l = [a.cpu().numpy() for a in rnd.compute_modulators(torch.as_tensor(z_eff_sync[t], device=device))]
                    for idx_e in range(E):
                        r_val, _ = ep_nov.score_advanced_one(
                            idx_e, z_eff_sync[t, idx_e], step_chg[idx_e],
                            [float(al[idx_e]) for al in alphas_l],
                        )
                        buf.r_int[t, idx_e] = r_val
                else:
                    delta_cs = np.linalg.norm(term_cs - buf.curiosity_state[t], axis=-1)
                    chg_cs = (delta_cs > 1e-3).astype(np.float32)
                    with torch.no_grad():
                        r_rnd = rnd.compute_modulator(torch.as_tensor(term_cs, device=device)).cpu().numpy()
                    r_ep = np.zeros(E, dtype=np.float32)
                    for idx_e in range(E):
                        if chg_cs[idx_e] > 0.5:
                            r_ep[idx_e] = ep_nov.score_and_add_one(idx_e, term_cs[idx_e])
                    buf.r_int[t] = np.clip(r_ep * r_rnd * chg_cs, 0.0, 5.0)

                # Exact truncated bootstrapping using PRE-RESET final_obs!
                trunc_idxs = [
                    int(idx_d)
                    for idx_d in np.where(trunc)[0]
                    if (infos[int(idx_d)].get("has_final_obs") or infos[int(idx_d)].get("final_obs") is not None)
                ]
                if trunc_idxs:
                    f_pack = vec_env.get_final_obs_batch(trunc_idxs, infos)
                    if f_pack is not None:
                        with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(use_amp and device.type == "cuda")):
                            f_ve, f_vi = agent.critic_values(
                                torch.as_tensor(f_pack["ego_grid"], device=device),
                                torch.as_tensor(f_pack["entities"], device=device),
                                torch.as_tensor(f_pack["entity_mask"], device=device),
                                torch.as_tensor(f_pack["globals_vec"], device=device),
                            )
                        f_ve_np = f_ve.float().cpu().numpy()
                        f_vi_np = f_vi.float().cpu().numpy()
                        for k_i, idx_d in enumerate(trunc_idxs):
                            buf.final_v_ext[t, idx_d] = float(f_ve_np[k_i])
                            buf.final_v_int[t, idx_d] = float(f_vi_np[k_i])

                for idx_e, inf in enumerate(infos):
                    dt_e = float(inf.get("dt_used", 0.65))
                    buf.dt_used[t, idx_e] = dt_e
                    roll_game_dt += dt_e
                    ops_e = inf.get("ops")
                    if ops_e:
                        for op_v in ops_e:
                            if 0 <= int(op_v) < 5:
                                op_counts[int(op_v)] += 1
                    chg_e = inf.get("changed")
                    if chg_e:
                        changed_sum += float(chg_e[0]) + float(chg_e[1])
                        changed_cnt += 2

                if np.any(done):
                    for idx_d in np.where(done)[0]:
                        ep_nov.reset_env(int(idx_d))
                        # Seed fresh episode's step 0 into this exact env's episodic memory cleanly
                        if factored_cur:
                            ep_nov.seed_one(int(idx_d), obs["curiosity_state"][idx_d])
                        else:
                            ep_nov.score_and_add_one(int(idx_d), obs["curiosity_state"][idx_d])
                        if "episode_score" in infos[idx_d] and not infos[idx_d].get("is_stagger_ep", False):
                            ep_sc = float(infos[idx_d]["episode_score"])
                            recent_scores.append(ep_sc)
                            recent_delivs.append(int(infos[idx_d].get("episode_deliveries", 0)))
                            if plr is not None and infos[idx_d].get("scene"):
                                plr.record_episode(
                                    str(infos[idx_d]["scene"]), ep_sc, float(infos[idx_d].get("episode_deliveries", 0))
                                )
                prev_done = done

            roll_sec = time.time() - t_r0
            global_steps += T * E

            # Bootstrap final step values
            with torch.no_grad():
                last_ve, last_vi = agent.critic_values(
                    torch.as_tensor(obs["ego_grid"], device=device),
                    torch.as_tensor(obs["entities"], device=device),
                    torch.as_tensor(obs["entity_mask"], device=device),
                    torch.as_tensor(obs["globals_vec"], device=device),
                )
                last_ve_np = last_ve.cpu().numpy()
                last_vi_np = last_vi.cpu().numpy()

            dt_ref = float(p_cfg.get("dt_ref", 0.65))
            adv_ext, ret_ext = compute_gae_vec_exact(
                buf.r_ext, buf.v_ext, last_ve_np, buf.terminated, buf.truncated, buf.final_v_ext,
                gamma=float(p_cfg.get("gamma", 0.995)),
                lam=float(p_cfg.get("gae_lambda_ext", p_cfg.get("gae_lambda", 0.95))),
                dt_used=buf.dt_used, dt_ref=dt_ref,
            )
            int_term = buf.terminated if episodic_int else np.zeros_like(buf.terminated)
            int_trunc = buf.truncated if episodic_int else np.zeros_like(buf.truncated)
            adv_int, ret_int = compute_gae_vec_exact(
                buf.r_int, buf.v_int, last_vi_np, int_term, int_trunc, buf.final_v_int,
                gamma=float(p_cfg.get("gamma_int", 0.99)), lam=float(p_cfg.get("gae_lambda", 0.95)),
                dt_used=buf.dt_used, dt_ref=dt_ref,
            )

            def _ev(y_pred: np.ndarray, y_true: np.ndarray) -> float:
                var_y = float(np.var(y_true))
                if var_y < 1e-8:
                    return 0.0
                return float(np.clip(1.0 - float(np.var(y_true - y_pred)) / var_y, -1.0, 1.0))

            ev_ext = _ev(buf.v_ext, ret_ext)
            ev_int = _ev(buf.v_int, ret_int)

            ret_ext_t = torch.as_tensor(ret_ext, device=device)
            ret_int_t = torch.as_tensor(ret_int, device=device)
            agent.critic.v_ext_head.update_stats(ret_ext_t.reshape(-1))
            agent.critic.v_int_head.update_stats(ret_int_t.reshape(-1))
            if factored_cur:
                rnd_loss = rnd.update_predictors(
                    torch.as_tensor(z_eff_sync, device=device),
                    chg_sync,
                    update_proportion=float(c_cfg.get("rnd_update_proportion", 0.25)),
                )
            else:
                rnd_loss = rnd.update_predictor(
                    torch.as_tensor(buf.curiosity_state.reshape(-1, NATIVE_CURIOSITY_DIM), device=device),
                    update_proportion=float(c_cfg.get("rnd_update_proportion", 0.25)),
                )

            sync_scenes = list(getattr(vec_env, "cur_scenes", [""] * E))
            if len(sync_scenes) != E:
                sync_scenes = [""] * E
            ent_coefs_b = compute_per_traj_ent_coefs(
                traj_scenes=sync_scenes,
                plr=plr,
                ent_start=float(p_cfg.get("ent_coef_start", 0.015)),
                ent_end=float(p_cfg.get("ent_coef_end", 0.004)),
                progress=progress,
                fallback_ent_coef=ent_coef,
            )
            ent_coef = float(np.mean(ent_coefs_b)) if ent_coefs_b.size > 0 else float(ent_coef)
            ext_sig = float(agent.critic.v_ext_head.sigma.item())
            int_sig = float(agent.critic.v_int_head.sigma.item())
            adv_ext_rms.update(adv_ext)
            adv_int_rms.update(adv_int)
            eff_ext_scale = adv_ext_rms.effective_scale(ext_sig, ev_floor_frac) if ev_debiased_adv else ext_sig
            eff_int_scale = adv_int_rms.effective_scale(int_sig, ev_floor_frac) if ev_debiased_adv else int_sig
            adv_comb, _ = combine_advantages_scaled(
                adv_ext, adv_int, [""] * E, None, int_coef, int_coef, int_coef,
                ext_scale=eff_ext_scale,
                int_scale=eff_int_scale,
            )

            # Chunked Recurrent BPTT PPO update
            agent.train()
            n_chunks_t = T // chunk_len
            N_chunks = n_chunks_t * E

            def to_chunks(arr):
                rest = arr.shape[2:]
                return arr.reshape(n_chunks_t, chunk_len, E, *rest).transpose(0, 2, 1, *range(3, len(rest) + 3)).reshape(N_chunks, chunk_len, *rest)

            c_ego = torch.as_tensor(to_chunks(buf.ego_grid), device=device).float()
            c_ent = torch.as_tensor(to_chunks(buf.entities), device=device).float()
            c_em = torch.as_tensor(to_chunks(buf.entity_mask), device=device)
            c_g = torch.as_tensor(to_chunks(buf.globals_vec), device=device).float()
            c_am = torch.as_tensor(to_chunks(buf.action_mask), device=device)
            c_h0 = torch.as_tensor(buf.h_in[::chunk_len].reshape(N_chunks, 2, agent.hidden_dim), device=device)
            c_rst = torch.as_tensor(to_chunks(buf.resets), device=device)
            c_act = torch.as_tensor(to_chunks(buf.actions), device=device)
            c_old_lp = torch.as_tensor(to_chunks(buf.logp), device=device)
            c_adv = torch.as_tensor(to_chunks(adv_comb), device=device)
            c_ret_e = torch.as_tensor(to_chunks(ret_ext), device=device)
            c_ret_i = torch.as_tensor(to_chunks(ret_int), device=device)
            c_ec = torch.as_tensor(np.tile(ent_coefs_b, n_chunks_t), device=device, dtype=torch.float32)

            batch_chunks = min(int(p_cfg.get("batch_chunks", 32)), N_chunks)
            ppo_epochs = int(p_cfg.get("ppo_epochs", 4))
            clip_eps = float(p_cfg.get("clip_eps", 0.2))
            target_kl = float(p_cfg.get("target_kl", 0.025))

            pg_l, vf_l, ent_m, kl_m = [], [], [], []
            t_u0 = time.time()
            early_stop = False
            for _ep in range(ppo_epochs):
                perm = torch.randperm(N_chunks, device=device)
                for start in range(0, N_chunks, batch_chunks):
                    mb = perm[start : start + batch_chunks]
                    B = mb.shape[0]
                    BL = B * chunk_len

                    # Actor sequences (B*2, L, ...)
                    mb_ego = c_ego[mb].transpose(1, 2).reshape(B * 2, chunk_len, EGO_GRID_C, EGO_GRID_SZ, EGO_GRID_SZ)
                    mb_ent = c_ent[mb].transpose(1, 2).reshape(B * 2, chunk_len, MAX_ENT, d_ent)
                    mb_em = c_em[mb].transpose(1, 2).reshape(B * 2, chunk_len, MAX_ENT)
                    mb_g = c_g[mb].transpose(1, 2).reshape(B * 2, chunk_len, D_GLOB)
                    mb_am = c_am[mb].transpose(1, 2).reshape(B * 2, chunk_len, MAX_ACTIONS)
                    mb_h0 = c_h0[mb].reshape(1, B * 2, agent.hidden_dim)
                    mb_rst = c_rst[mb].unsqueeze(1).expand(B, 2, chunk_len).reshape(B * 2, chunk_len)
                    mb_act = c_act[mb].transpose(1, 2).reshape(B * 2, chunk_len)
                    mb_old_lp = c_old_lp[mb].transpose(1, 2).reshape(B * 2, chunk_len)
                    mb_adv = c_adv[mb].unsqueeze(1).expand(B, 2, chunk_len).reshape(B * 2, chunk_len)

                    # Independent Critic flat batch (B*L, ...)
                    cr_ego0 = c_ego[mb, :, 0].reshape(BL, EGO_GRID_C, EGO_GRID_SZ, EGO_GRID_SZ)
                    cr_ego1 = c_ego[mb, :, 1].reshape(BL, EGO_GRID_C, EGO_GRID_SZ, EGO_GRID_SZ)
                    cr_ent0 = c_ent[mb, :, 0].reshape(BL, MAX_ENT, d_ent)
                    cr_em0 = c_em[mb, :, 0].reshape(BL, MAX_ENT)
                    cr_g0 = c_g[mb, :, 0].reshape(BL, D_GLOB)
                    cr_g1 = c_g[mb, :, 1].reshape(BL, D_GLOB)

                    with torch.amp.autocast("cuda", enabled=(use_amp and device.type == "cuda"), dtype=amp_dtype):
                        logits, _, _ = agent.actor.forward_seq(mb_ego, mb_ent, mb_em, mb_g, mb_h0, resets=mb_rst)
                        ve_pred, vi_pred = agent.critic(cr_ego0, cr_ego1, cr_ent0, cr_em0, cr_g0, cr_g1)

                    # Exact FP32 masking, Categorical, log_prob, entropy, KL, and PPO/VF losses (zero bf16 quantization or fp16 overflow!)
                    safe_am = mb_am.clone()
                    safe_am[..., MAX_ENT * 3] |= ~safe_am.any(dim=-1)
                    logits_f = logits.float().masked_fill(~safe_am, -1e9)
                    dist = torch.distributions.Categorical(logits=logits_f)
                    new_lp = dist.log_prob(mb_act)
                    dec_mask = (safe_am.sum(dim=-1) > 1).float()
                    dec_denom = dec_mask.sum().clamp_min(1.0)
                    ent_step_bonus, ent_step = compute_hierarchical_entropy(logits.float(), safe_am, mb_g[..., 11].float())
                    ent_val = (ent_step * dec_mask).sum() / dec_denom
                    mb_ec = c_ec[mb].unsqueeze(1).expand(B, 2).reshape(B * 2, 1)
                    ent_bonus = (mb_ec * ent_step_bonus * dec_mask).sum() / dec_denom

                    log_ratio = new_lp - mb_old_lp.float()
                    ratio = torch.exp(log_ratio.clamp(-20.0, 20.0))
                    approx_kl = (((ratio - 1.0) - log_ratio) * dec_mask).sum() / dec_denom
                    surr1 = ratio * mb_adv.float()
                    surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * mb_adv.float()
                    pg_loss = -(torch.min(surr1, surr2) * dec_mask).sum() / dec_denom

                    ve_t = agent.critic.v_ext_head.normalize(c_ret_e[mb].reshape(BL).float())
                    vi_t = agent.critic.v_int_head.normalize(c_ret_i[mb].reshape(BL).float())
                    ve_p_n = agent.critic.v_ext_head.normalize(ve_pred.float())
                    vi_p_n = agent.critic.v_int_head.normalize(vi_pred.float())
                    vf_loss = 0.5 * F.smooth_l1_loss(ve_p_n, ve_t, beta=1.0) + 0.5 * F.smooth_l1_loss(vi_p_n, vi_t, beta=1.0)
                    loss = pg_loss + 0.5 * vf_loss - ent_bonus

                    opt.zero_grad(set_to_none=True)
                    scaler.scale(loss).backward()
                    scaler.unscale_(opt)
                    nn.utils.clip_grad_norm_(agent.parameters(), float(p_cfg.get("max_grad_norm", 0.5)))
                    scaler.step(opt)
                    scaler.update()

                    pg_l.append(float(pg_loss.item()))
                    vf_l.append(float(vf_loss.item()))
                    ent_m.append(float(ent_val.item()))
                    kl_m.append(float(approx_kl.item()))
                    if float(approx_kl.item()) > target_kl * 1.5:
                        early_stop = True
                        break
                if early_stop:
                    break
            upd_sec = time.time() - t_u0

            # Optional trajectory lake archive
            if archive_dir and archive_pool is not None and (upd % int(cfg.get("archive_every_updates", 10)) == 0):
                shard_path = os.path.join(archive_dir, f"v4_s{global_steps:010d}_u{upd:06d}.npz")
                payload = {
                    "ego_grid": buf.ego_grid.astype(np.float16).copy(),
                    "entities": buf.entities.astype(np.float16).copy(),
                    "entity_mask": buf.entity_mask.copy(),
                    "globals_vec": buf.globals_vec.astype(np.float16).copy(),
                    "curiosity_state": buf.curiosity_state.astype(np.float16).copy(),
                    "actions": buf.actions.astype(np.uint16).copy(),
                    "r_ext": buf.r_ext.copy(),
                    "r_int": buf.r_int.astype(np.float16).copy(),
                    "terminated": buf.terminated.copy(),
                    "truncated": buf.truncated.copy(),
                }
                archive_pool.submit(_save_archive_atomic, shard_path, payload)

            # Cooking funnel diagnostics straight from clean curiosity_state!
            cs_flat = buf.curiosity_state.reshape(-1, NATIVE_CURIOSITY_DIM)
            held_pct = 100.0 * float(np.mean(np.any(buf.globals_vec[..., 29] > 0.5, axis=-1)))
            if obs_version == "v414":
                chop_pct = 100.0 * float(np.mean(cs_flat[:, 1] > 0.01))
                pot_pct = 100.0 * float(np.mean(cs_flat[:, 4] > 0.01))
                plate_pct = 100.0 * float(np.mean(cs_flat[:, 20] > 0.01))
            else:
                chop_pct = 100.0 * float(np.mean(cs_flat[:, 31] > 0.01))
                pot_pct = 100.0 * float(np.mean(cs_flat[:, 32] > 0.01))
                plate_pct = 100.0 * float(np.mean(cs_flat[:, 36] > 0.01))
            chg_pct = 100.0 * (changed_sum / max(changed_cnt, 1))
            tot_ops = max(int(op_counts.sum()), 1)
            op_pcts = (100.0 * op_counts / tot_ops).round(0).astype(int)

            wall_tot = max(roll_sec + upd_sec, 1e-3)
            macro_tps = (T * E) / wall_tot
            game_speed_x = roll_game_dt / max(roll_sec, 1e-3)
            rss_gb = vec_env.get_total_rss_mb() / 1024.0
            rec = {
                "update": upd,
                "global_steps": global_steps,
                "episodes": len(recent_scores),
                "elapsed_sec": round(time.time() - t_start, 1),
                "roll_sec": round(roll_sec, 2),
                "upd_sec": round(upd_sec, 2),
                "macro_tps": round(macro_tps, 1),
                "game_speed_x": round(game_speed_x, 1),
                "rss_gb": round(rss_gb, 2),
                "score_50": round(float(np.mean(recent_scores[-50:])) if recent_scores else 0.0, 1),
                "score_max": round(float(max(recent_scores)) if recent_scores else 0.0, 1),
                "deliv_50": round(float(np.mean(recent_delivs[-50:])) if recent_delivs else 0.0, 2),
                "held_pct": round(held_pct, 1),
                "chop_pct": round(chop_pct, 1),
                "pot_pct": round(pot_pct, 1),
                "plate_pct": round(plate_pct, 1),
                "chg_pct": round(chg_pct, 1),
                "r_int": round(float(buf.r_int.mean()), 4),
                "pg_loss": round(float(np.mean(pg_l)), 5),
                "vf_loss": round(float(np.mean(vf_l)), 5),
                "ev_ext": round(ev_ext, 3),
                "ev_int": round(ev_int, 3),
                "ent": round(float(np.mean(ent_m)), 4),
                "ent_coef": round(float(ent_coef), 5),
                "kl": round(float(np.mean(kl_m)), 5),
                "rnd_loss": round(float(rnd_loss), 5),
                **(plr.summary() if plr is not None else {}),
            }
            with open(metrics_path, "a", encoding="utf-8") as mf:
                mf.write(json.dumps(rec) + "\n")
            if upd == 1 or upd % 2 == 0:
                plr_str = (
                    f" | PLR=T{int(plr.unlocked_tiers)}[{plr.tier_mean_ema(0):.0f}]"
                    if plr is not None else ""
                )
                print(
                    f"[upd {upd:4d}/{num_updates}] msteps={global_steps:8,d} ep={rec['episodes']:4d} | "
                    f"{macro_tps:5.1f} mstep/s ({game_speed_x:4.1f}x RT, roll={roll_sec:.1f}s upd={upd_sec:.2f}s) rss={rss_gb:.1f}G | "
                    f"sc50={rec['score_50']:5.1f} (max={rec['score_max']:.0f}) del={rec['deliv_50']:4.2f} | "
                    f"funnel[h={held_pct:4.1f}% c={chop_pct:4.1f}% p={pot_pct:4.1f}% pl={plate_pct:4.1f}% chg={chg_pct:4.0f}%] "
                    f"op[W/I/WK/T/M={op_pcts[0]}/{op_pcts[1]}/{op_pcts[2]}/{op_pcts[3]}/{op_pcts[4]}%] | "
                    f"ev={ev_ext:.2f}/{ev_int:.2f} ent={rec['ent']:.2f}(ec={ent_coef:.3f}) kl={rec['kl']:.4f}{plr_str}",
                    flush=True,
                )
            if upd % int(cfg.get("save_every_updates", 20)) == 0 or upd == num_updates:
                ckpt_payload = {
                    "arch": "v4_2p_pointer_ego",
                    "model": agent.state_dict(),
                    "rnd": rnd.state_dict(),
                    "plr": plr.state_dict() if plr is not None else None,
                    "update": upd,
                    "global_steps": global_steps,
                    "score_50": rec["score_50"],
                }
                torch.save(ckpt_payload, os.path.join(run_dir, "latest.pt"))
                if len(recent_scores) >= 8 and rec["score_50"] > best_score50:
                    best_score50 = rec["score_50"]
                    torch.save(ckpt_payload, os.path.join(run_dir, "best.pt"))
                if upd % 200 == 0:
                    torch.save(ckpt_payload, os.path.join(run_dir, f"ckpt_upd_{upd:05d}.pt"))
    finally:
        if archive_pool is not None:
            archive_pool.shutdown(wait=True)
        torch.save(
            {
                "arch": "v4_2p_pointer_ego",
                "model": agent.state_dict(),
                "rnd": rnd.state_dict(),
                "plr": plr.state_dict() if plr is not None else None,
                "update": upd if "upd" in locals() else start_upd - 1,
                "global_steps": global_steps,
            },
            os.path.join(run_dir, "final.pt"),
        )
        vec_env.close()
    return run_dir


def train_native_async(cfg: Dict[str, Any]) -> str:
    """Zero-Barrier Async Actor-Learner Trainer (32 independent Unity actors + coalesced GPU inference + Learner)."""
    from oc2_rl.real_native.async_env import AsyncNativeV4Pool

    seed = int(cfg.get("seed", 42))
    np.random.seed(seed)
    torch.manual_seed(seed)

    device = torch.device(cfg.get("device", "cuda:0" if torch.cuda.is_available() else "cpu"))
    infer_dev_raw = str(cfg.get("infer_device", "auto"))
    if infer_dev_raw == "auto":
        if device.type == "cuda" and torch.cuda.device_count() >= 2:
            infer_device = torch.device("cuda:1" if device.index != 1 else "cuda:0")
        else:
            infer_device = device
    else:
        infer_device = torch.device(infer_dev_raw)

    e_cfg = cfg["env"]
    m_cfg = cfg.get("model", {})
    p_cfg = cfg.get("ppo", {})
    c_cfg = cfg.get("curiosity", {})
    plr_cfg = cfg.get("plr", {})

    exp_name = cfg.get("exp_name", "native_v4_2p_async")
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join(cfg.get("runs_root", "runs"), f"{exp_name}_{ts}")
    os.makedirs(run_dir, exist_ok=True)
    with open(os.path.join(run_dir, "config.yaml"), "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)

    obs_version = str(e_cfg.get("obs_version", "v413"))
    sk_equivariant = bool(m_cfg.get("sk_equivariant", obs_version == "v414"))
    sk_augment = bool(e_cfg.get("sk_augment", sk_equivariant))
    d_ent = ent_dim_for_version(obs_version)
    factored_cur = bool(c_cfg.get("factored", obs_version == "v414"))
    cur_slices = V414_CUR_SLICES
    cur_weights = (
        float(c_cfg.get("w_chop", 0.5)),
        float(c_cfg.get("w_cook", 1.0)),
        float(c_cfg.get("w_plate", 1.2)),
        float(c_cfg.get("w_topo", 1.0)),
    )
    episodic_int = bool(p_cfg.get("episodic_int", obs_version == "v414"))
    ev_debiased_adv = bool(p_cfg.get("ev_debiased_adv", obs_version == "v414"))
    ev_floor_frac = float(p_cfg.get("ev_floor_frac", 0.25))

    model_kw = dict(
        d_model=int(m_cfg.get("d_model", 192)),
        n_heads=int(m_cfg.get("n_heads", 6)),
        actor_layers=int(m_cfg.get("actor_layers", 4)),
        critic_d_model=int(m_cfg.get("critic_d_model", 160)),
        critic_layers=int(m_cfg.get("critic_layers", 2)),
        hidden_dim=int(m_cfg.get("hidden_dim", 256)),
        logit_softcap=float(m_cfg.get("logit_softcap", 15.0)),
        sk_equivariant=sk_equivariant,
    )
    agent = NativeRealMAPPOAgent(**model_kw).to(device)
    infer_agent = NativeRealMAPPOAgent(**model_kw).to(infer_device).eval()

    n_actor = sum(p.numel() for p in agent.actor.parameters())
    n_critic = sum(p.numel() for p in agent.critic.parameters())
    print(
        f"[NativeV4-2P-ASYNC] Learner={device} | InferServer={infer_device} | "
        f"obs={obs_version} sk_eq={sk_equivariant} sk_aug={sk_augment} factCur={factored_cur} "
        f"epInt={episodic_int} evDebias={ev_debiased_adv} | "
        f"Params={n_actor + n_critic:,} (Actor={n_actor:,}, IndepCritic={n_critic:,}) | ZERO Sync Barrier",
        flush=True,
    )

    if factored_cur:
        rnd: nn.Module = FactoredRNDModule(
            slices=cur_slices,
            weights=cur_weights,
            feat_dim=int(c_cfg.get("feat_dim", 128)),
            lr=float(c_cfg.get("rnd_lr", 3e-4)),
            min_rms=float(c_cfg.get("min_rms", 0.25)),
        ).to(device)
    else:
        rnd = RNDModule(
            in_dim=NATIVE_CURIOSITY_DIM,
            feat_dim=int(c_cfg.get("feat_dim", 128)),
            lr=float(c_cfg.get("rnd_lr", 3e-4)),
            min_rms=float(c_cfg.get("min_rms", 0.25)),
        ).to(device)

    scenes = list(e_cfg.get("scenes", MVP_4_SCENES))
    use_plr = bool(plr_cfg.get("enabled", True))
    plr: Optional[RealCampaignPLR] = None
    if use_plr:
        custom_tiers = plr_cfg.get("custom_tiers")
        if custom_tiers:
            tiers = [list(t) for t in custom_tiers]
        else:
            scene_set = set(scenes)
            tiers = [[s for s in t if s in scene_set] for t in REAL_CAMPAIGN_TIERS]
            tiers = [t for t in tiers if t]
            if not tiers:
                tiers = [scenes]
        plr = make_plr_from_cfg(plr_cfg, tiers, seed)

    resume_ckpt = cfg.get("resume_ckpt")
    start_upd, global_steps = resume_training_state(cfg, plr_cfg, device, agent, rnd, plr, tag="NativeV4-2P-ASYNC")

    opt = build_ppo_optimizer(
        agent,
        lr_actor=float(p_cfg.get("lr_actor", 2.5e-4)),
        lr_critic=float(p_cfg.get("lr_critic", 4e-4)),
        weight_decay=float(p_cfg.get("weight_decay", 1e-4)),
    )
    use_amp = bool(p_cfg.get("use_amp", device.type == "cuda"))
    amp_dtype = torch.bfloat16 if (use_amp and device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and device.type == "cuda" and amp_dtype == torch.float16))

    E = int(e_cfg.get("num_envs", 32))
    T = int(p_cfg.get("rollout_steps", 64))
    B_TRAJ = int(p_cfg.get("batch_trajs", E))
    chunk_len = int(p_cfg.get("chunk_len", 16))
    max_policy_lag = int(p_cfg.get("max_policy_lag", 4))
    assert T % chunk_len == 0

    init_scenes = [plr.sample() for _ in range(E)] if plr is not None else [scenes[i % len(scenes)] for i in range(E)]
    infer_agent.load_state_dict({k: v.detach().to(infer_device) for k, v in agent.state_dict().items()})

    pool = AsyncNativeV4Pool(
        game_dir=str(e_cfg["game_dir"]),
        num_envs=E,
        rollout_steps=T,
        hidden_dim=agent.hidden_dim,
        infer_agent=infer_agent,
        infer_device=infer_device,
        use_amp=use_amp,
        base_port=int(e_cfg.get("base_port", 8810)),
        port_max=int(e_cfg.get("port_max", 9600)),
        scenes=scenes,
        init_scenes=init_scenes,
        max_skill_dt=float(e_cfg.get("max_skill_dt", 1.0)),
        skill_timescale=float(e_cfg.get("skill_timescale", 2.0)),
        max_steps=int(e_cfg.get("max_steps", 360)),
        d4_augment=bool(e_cfg.get("d4_augment", True)),
        max_rss_mb=float(e_cfg.get("max_rss_mb", 1350.0)),
        fake_nprocs=int(e_cfg.get("fake_nprocs", 2)),
        num_proc_shards=int(e_cfg.get("num_proc_shards", 0)),
        max_batch_wait_ms=float(e_cfg.get("max_batch_wait_ms", 1.5)),
        episodes_per_scene=int(e_cfg.get("episodes_per_scene", 1)),
        seed=seed,
        obs_version=obs_version,
        sk_augment=sk_augment,
    )
    if plr is not None:
        sc_p, pr_p = plr.sampling_distribution()
        pool.update_scene_probs(sc_p, pr_p)

    print(
        f"[NativeV4-2P-ASYNC] Booting {E} independent 2P Unity actors across {pool.num_shards} OS shards "
        f"(ring={pool.n_slots} slots = {pool.shm_mb:.0f} MB SHM, skill_ts={e_cfg.get('skill_timescale', 2.0)}x, "
        f"B_TRAJ={B_TRAJ}, max_lag={max_policy_lag})...",
        flush=True,
    )

    if factored_cur:
        ep_nov: Any = FactoredEpisodicNoveltyTracker(
            num_envs=E,
            slices=cur_slices,
            weights=cur_weights,
            capacity=int(c_cfg.get("ep_capacity", 128)),
            k=int(c_cfg.get("ep_k", 5)),
        )
    else:
        ep_nov = EpisodicNoveltyTracker(
            num_envs=E,
            state_dim=NATIVE_CURIOSITY_DIM,
            capacity=int(c_cfg.get("ep_capacity", 128)),
            k=int(c_cfg.get("ep_k", 5)),
        )
    adv_ext_rms = RunningAdvantageRMS(beta=0.02)
    adv_int_rms = RunningAdvantageRMS(beta=0.02)
    if resume_ckpt and os.path.exists(resume_ckpt):
        try:
            _ck_rms = torch.load(resume_ckpt, map_location="cpu", weights_only=False)
            adv_ext_rms.load_state_dict(_ck_rms.get("adv_ext_rms"))
            adv_int_rms.load_state_dict(_ck_rms.get("adv_int_rms"))
        except Exception:
            pass
    seeded_envs: set[int] = set()

    # v4.13 Self-Imitation Learning success replay (optional, config `sil.enabled`)
    s_cfg = cfg.get("sil") or {}
    sil: Optional[SILReplay] = None
    if bool(s_cfg.get("enabled", False)):
        sil = SILReplay(
            gamma=float(p_cfg.get("gamma", 0.995)),
            dt_ref=float(p_cfg.get("dt_ref", 0.65)),
            top_k=int(s_cfg.get("top_k", 8)),
            min_len=chunk_len,
            seed=seed,
        )
        print(f"[NativeV4-2P-ASYNC] SIL enabled: {s_cfg}", flush=True)
    sil_stats: Dict[str, float] = {}
    _sil_spec = [str(x) for x in (s_cfg.get("scenes") or [])]

    def _refresh_sil_filter() -> None:
        """`sil.scenes` may list scene names and/or the token `frontier` (= live PLR frontier pool, incl. un-iced holdouts)."""
        if sil is None or not _sil_spec:
            return
        names = {x for x in _sil_spec if x != "frontier"}
        if "frontier" in _sil_spec and plr is not None:
            names.update(plr.frontier_scenes())
        sil.set_scene_filter(sorted(names))

    _refresh_sil_filter()

    # Match SHM float16 storage in async mode: eliminates ~552ms CPU fp16->fp32 cast & halves PCIe H2D traffic!
    buf = NativeV4RolloutBuffer(T=T, E=B_TRAJ, hidden_dim=agent.hidden_dim, obs_dtype=np.float16, d_ent=d_ent)
    term_cs_buf = np.zeros((T, B_TRAJ, NATIVE_CURIOSITY_DIM), dtype=np.float32)
    last_ego_buf = np.zeros((B_TRAJ, 2, EGO_GRID_C, EGO_GRID_SZ, EGO_GRID_SZ), dtype=np.float16)
    last_ent_buf = np.zeros((B_TRAJ, 2, MAX_ENT, d_ent), dtype=np.float16)
    last_em_buf = np.zeros((B_TRAJ, 2, MAX_ENT), dtype=bool)
    last_g_buf = np.zeros((B_TRAJ, 2, D_GLOB), dtype=np.float16)
    last_cs_buf = np.zeros((B_TRAJ, NATIVE_CURIOSITY_DIM), dtype=np.float32)

    total_steps = int(cfg.get("total_steps", 4_000_000))
    rem_steps = max(T * B_TRAJ, total_steps - global_steps)
    num_updates = start_upd - 1 + max(1, rem_steps // (T * B_TRAJ))
    stop_file = os.path.join(run_dir, "STOP")
    metrics_path = os.path.join(run_dir, "metrics.jsonl")
    archive_dir = cfg.get("archive_dir")
    archive_pool: Optional[concurrent.futures.ThreadPoolExecutor] = None
    if archive_dir:
        os.makedirs(archive_dir, exist_ok=True)
        archive_pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)

    def _save_archive_atomic(path: str, payload: Dict[str, np.ndarray]) -> None:
        tmp = path + ".tmp.npz"
        np.savez_compressed(tmp, **payload)
        os.replace(tmp, path)

    recent_scores: List[float] = []
    recent_delivs: List[int] = []
    best_score50 = -1e9
    t_start = time.time()
    scene_win: Dict[str, Dict[str, float]] = {}

    def _reset_scene_win() -> None:
        scene_win.clear()

    def _acc_scene(sc: str, key: str, val: float) -> None:
        if not sc:
            return
        d = scene_win.get(sc)
        if d is None:
            d = {"trajs": 0.0, "steps": 0.0, "cook_steps": 0.0, "done_pot_steps": 0.0,
                 "cpl_steps": 0.0, "pl2_steps": 0.0, "pl3_steps": 0.0, "plat_steps": 0.0,
                 "stalled": 0.0, "moving": 0.0, "falls": 0.0, "incap": 0.0, "cdmask": 0.0, "dt_sum": 0.0,
                 "ep_cnt": 0.0, "deliv_sum": 0.0, "beta_sum": 0.0}
            scene_win[sc] = d
        d[key] += float(val)

    try:
        # Wait until at least half the envs have booted so initial RND stats are representative
        n_boot = pool.wait_booted(min_ready=max(1, (E * 3) // 4), timeout=240.0)
        print(f"[NativeV4-2P-ASYNC] {n_boot}/{E} actors booted in {time.time() - t_start:.1f}s -> starting async training!", flush=True)
        if pool.booted_curiosities and not (resume_ckpt and os.path.exists(resume_ckpt)):
            cs_init = np.stack(list(pool.booted_curiosities.values()), axis=0)
            rnd.warmup_stats(torch.as_tensor(cs_init, device=device))
        for gid, cs0 in list(pool.booted_curiosities.items()):
            if factored_cur:
                ep_nov.seed_one(gid, cs0)
            else:
                ep_nov.score_and_add_one(gid, cs0)
            seeded_envs.add(gid)

        t_prev_upd = time.time()
        for upd in range(start_upd, num_updates + 1):
            _gstop = os.environ.get("OC2_GLOBAL_STOP_FILE", "/tmp/oc2_stop_all")
            if (
                os.path.exists(stop_file)
                or os.path.exists(os.path.join(os.path.dirname(run_dir), "STOP_ALL"))
                or (_gstop and os.path.exists(_gstop))
            ):
                print(f"[NativeV4-2P-ASYNC] STOP detected at upd {upd}, shutting down cleanly...", flush=True)
                break

            progress = min(1.0, global_steps / max(total_steps, 1))
            lr_scale = 1.0 - 0.70 * progress
            set_ppo_lr(opt, float(p_cfg.get("lr_actor", 2.5e-4)), float(p_cfg.get("lr_critic", 4e-4)), lr_scale)
            ent_coef = compute_guarded_ent_coef(
                float(p_cfg.get("ent_coef_start", 0.015)),
                float(p_cfg.get("ent_coef_end", 0.004)),
                progress,
                plr=plr,
                recent_scores=recent_scores,
                ema_full_score=float(p_cfg.get("ent_guard_full_score", 150.0)),
            )
            int_coef = float(c_cfg.get("int_coef_start", 0.35)) + (
                float(c_cfg.get("int_coef_end", 0.04)) - float(c_cfg.get("int_coef_start", 0.35))
            ) * progress

            _refresh_sil_filter()
            # 1. Gather B_TRAJ fresh completed length-T trajectories (ZERO barrier wait for slow/resetting actors!)
            t_w0 = time.time()
            collected: List[Dict[str, Any]] = []
            stale_dropped = 0
            lags: List[int] = []
            while len(collected) < B_TRAJ:
                if pool._server_error is not None:
                    raise RuntimeError(f"GPU Inference Server error: {pool._server_error}") from pool._server_error
                _gstop_w = os.environ.get("OC2_GLOBAL_STOP_FILE", "/tmp/oc2_stop_all")
                if os.path.exists(stop_file) or (_gstop_w and os.path.exists(_gstop_w)):
                    break
                try:
                    item = pool.ready_trajs.get(timeout=0.5)
                except Exception:
                    continue
                cur_pv = pool.policy_version
                lag = max(0, cur_pv - int(item["min_pol_ver"]))
                # Always record episode scores & PLR even if chunk is stale
                for ep_rec in item["ep_records"]:
                    ep_sc_name, ep_sc, ep_del = ep_rec[0], ep_rec[1], ep_rec[2]
                    ep_steps = int(ep_rec[3]) if len(ep_rec) > 3 else None
                    recent_scores.append(float(ep_sc))
                    recent_delivs.append(int(ep_del))
                    if ep_sc_name:
                        _acc_scene(str(ep_sc_name), "ep_cnt", 1.0)
                        _acc_scene(str(ep_sc_name), "deliv_sum", float(ep_del))
                    if plr is not None and ep_sc_name:
                        plr.record_episode(str(ep_sc_name), float(ep_sc), float(ep_del), steps=ep_steps)
                if sil is not None:
                    sil_ingest_slot(sil, pool.views, item)
                if lag > max_policy_lag:
                    stale_dropped += 1
                    # Keep episodic memory aligned on reset boundaries
                    sl_drop = int(item["slot_id"])
                    gid_drop = int(item["env_id"])
                    if np.any(pool.views["terminated"][sl_drop] | pool.views["truncated"][sl_drop]):
                        ep_nov.reset_env(gid_drop)
                        if factored_cur:
                            ep_nov.seed_one(gid_drop, pool.views["last_curiosity"][sl_drop])
                        else:
                            ep_nov.score_and_add_one(gid_drop, pool.views["last_curiosity"][sl_drop])
                    pool.release_slot(sl_drop)
                    continue
                lags.append(lag)
                collected.append(item)

            if len(collected) < B_TRAJ:
                for it in collected:
                    pool.release_slot(int(it["slot_id"]))
                break

            wait_sec = time.time() - t_w0

            # 2. Fast contiguous copy out of SharedMemory + IMMEDIATELY release slots back to actors!
            roll_game_dt = 0.0
            op_counts = np.zeros(5, dtype=np.int64)
            changed_sum = 0.0
            changed_cnt = 0
            buf.final_v_ext.fill(0.0)
            buf.final_v_int.fill(0.0)
            trunc_eval_meta: List[Tuple[int, int]] = []  # (t, b)
            trunc_ego_l, trunc_ent_l, trunc_em_l, trunc_g_l = [], [], [], []

            v = pool.views
            for b, item in enumerate(collected):
                sl = int(item["slot_id"])
                buf.ego_grid[:, b] = v["ego_grid"][sl]
                buf.entities[:, b] = v["entities"][sl]
                buf.entity_mask[:, b] = v["entity_mask"][sl]
                buf.globals_vec[:, b] = v["globals_vec"][sl]
                buf.action_mask[:, b] = v["action_mask"][sl]
                buf.curiosity_state[:, b] = v["curiosity_state"][sl]
                term_cs_buf[:, b] = v["term_curiosity"][sl]
                buf.h_in[:, b] = v["h_in"][sl]
                buf.resets[:, b] = v["resets"][sl]
                buf.actions[:, b] = v["actions"][sl]
                buf.logp[:, b] = v["logp"][sl]
                buf.v_ext[:, b] = v["v_ext"][sl]
                buf.v_int[:, b] = v["v_int"][sl]
                buf.r_ext[:, b] = v["r_ext"][sl]
                buf.terminated[:, b] = v["terminated"][sl]
                buf.truncated[:, b] = v["truncated"][sl]
                buf.dt_used[:, b] = v["dt_used"][sl]

                last_ego_buf[b] = v["last_ego_grid"][sl]
                last_ent_buf[b] = v["last_entities"][sl]
                last_em_buf[b] = v["last_entity_mask"][sl]
                last_g_buf[b] = v["last_globals_vec"][sl]
                last_cs_buf[b] = v["last_curiosity"][sl]

                roll_game_dt += float(v["dt_used"][sl].sum())
                ops_sl = v["ops"][sl].reshape(-1)
                for op_v in range(5):
                    op_counts[op_v] += int(np.sum(ops_sl == op_v))
                changed_sum += float(v["changed"][sl].sum())
                changed_cnt += T * 2

                tc = int(v["trunc_count"][sl])
                for k in range(tc):
                    tk = int(v["trunc_t"][sl, k])
                    if 0 <= tk < T:
                        trunc_eval_meta.append((tk, b))
                        trunc_ego_l.append(v["final_ego_grid"][sl, k].astype(np.float32, copy=True))
                        trunc_ent_l.append(v["final_entities"][sl, k].astype(np.float32, copy=True))
                        trunc_em_l.append(v["final_entity_mask"][sl, k].copy())
                        trunc_g_l.append(v["final_globals_vec"][sl, k].astype(np.float32, copy=True))

                # Release slot immediately BEFORE GPU backward pass so all 32 Unity actors run non-stop!
                pool.release_slot(sl)

            # 3. Exact per-env ordered RND x NGU intrinsic rewards!
            #    In v4.14 factored mode, Channel 0 (physical transforms) and Channel 1 (monotonic topology)
            #    use completely disjoint episodic hash tables & RND predictors (zero Cartesian state resurrection!).
            done_arr = np.logical_or(buf.terminated, buf.truncated)
            rint_proc_mean = 0.0
            rint_topo_mean = 0.0
            rint_ch_means = [0.0, 0.0, 0.0, 0.0]
            if factored_cur:
                # Pass 1: advance per-env monotonic high-water marks in exact chronological order
                # (also resets on buf.resets[0, b] > 0.5 to close async stale-drop episode desync!)
                z_eff_buf = np.zeros_like(term_cs_buf)
                chg_masks_f = [np.zeros((T, B_TRAJ), dtype=np.float32) for _ in cur_slices]
                seeded_hwm_new: set[int] = set()
                for b, item in enumerate(collected):
                    gid = int(item["env_id"])
                    if (gid not in seeded_envs and gid not in seeded_hwm_new) or (buf.resets[0, b] > 0.5):
                        ep_nov.reset_hwm_env(gid)
                        ep_nov.seed_hwm_one(gid, buf.curiosity_state[0, b])
                        seeded_hwm_new.add(gid)
                    for t in range(T):
                        z_e, chg_e = ep_nov.advance_one(gid, buf.curiosity_state[t, b], term_cs_buf[t, b])
                        z_eff_buf[t, b] = z_e
                        for g_i, c_flag in enumerate(chg_e):
                            if c_flag:
                                chg_masks_f[g_i][t, b] = 1.0
                        if done_arr[t, b]:
                            ep_nov.reset_hwm_env(gid)
                            nxt_cs = buf.curiosity_state[t + 1, b] if (t + 1 < T) else last_cs_buf[b]
                            ep_nov.seed_hwm_one(gid, nxt_cs)
                # Pass 2: single batched GPU RND modulation strictly over monotonic envelope z_eff_buf
                with torch.no_grad():
                    alphas_f = [
                        a.cpu().numpy().reshape(T, B_TRAJ)
                        for a in rnd.compute_modulators(
                            torch.as_tensor(z_eff_buf.reshape(-1, NATIVE_CURIOSITY_DIM), device=device)
                        )
                    ]
                # Pass 3: score episodic kNN against exact matching episode trackers
                r_ch_sum = np.zeros(len(cur_slices), dtype=np.float64)
                for b, item in enumerate(collected):
                    gid = int(item["env_id"])
                    if (gid not in seeded_envs) or (buf.resets[0, b] > 0.5):
                        ep_nov.reset_tracker_env(gid)
                        ep_nov.seed_tracker_one(gid, buf.curiosity_state[0, b])
                        seeded_envs.add(gid)
                    for t in range(T):
                        chg_t = [bool(chg_masks_f[g_i][t, b] > 0.5) for g_i in range(len(cur_slices))]
                        r_val, r_ch = ep_nov.score_advanced_one(
                            gid, z_eff_buf[t, b], chg_t, [float(al[t, b]) for al in alphas_f],
                        )
                        buf.r_int[t, b] = r_val
                        for ci_g, rv_g in enumerate(r_ch):
                            r_ch_sum[ci_g] += rv_g
                        if done_arr[t, b]:
                            ep_nov.reset_tracker_env(gid)
                            nxt_cs = buf.curiosity_state[t + 1, b] if (t + 1 < T) else last_cs_buf[b]
                            ep_nov.seed_tracker_one(gid, nxt_cs)
                denom_tb = max(T * B_TRAJ, 1)
                rint_ch_means = [float(r_ch_sum[i] / denom_tb) for i in range(len(cur_slices))]
                rint_proc_mean = float(sum(rint_ch_means[:-1]))
                rint_topo_mean = float(rint_ch_means[-1]) if len(rint_ch_means) > 1 else 0.0
            else:
                delta_cs = np.linalg.norm(term_cs_buf - buf.curiosity_state, axis=-1)
                changed_mask = (delta_cs > 1e-3).astype(np.float32)
                with torch.no_grad():
                    r_rnd_flat = rnd.compute_modulator(
                        torch.as_tensor(term_cs_buf.reshape(-1, NATIVE_CURIOSITY_DIM), device=device)
                    ).cpu().numpy()
                r_rnd = r_rnd_flat.reshape(T, B_TRAJ)
                r_ep = np.zeros((T, B_TRAJ), dtype=np.float32)
                for b, item in enumerate(collected):
                    gid = int(item["env_id"])
                    if gid not in seeded_envs:
                        ep_nov.score_and_add_one(gid, buf.curiosity_state[0, b])
                        seeded_envs.add(gid)
                    for t in range(T):
                        if changed_mask[t, b] > 0.5:
                            r_ep[t, b] = ep_nov.score_and_add_one(gid, term_cs_buf[t, b])
                        if done_arr[t, b]:
                            ep_nov.reset_env(gid)
                            nxt_cs = buf.curiosity_state[t + 1, b] if (t + 1 < T) else last_cs_buf[b]
                            ep_nov.score_and_add_one(gid, nxt_cs)
                buf.r_int = np.clip(r_ep * r_rnd * changed_mask, 0.0, 5.0)

            # 3b. Re-evaluate V(s) with the CURRENT learner critic (async rollouts carry values from a critic up to
            #     max_policy_lag versions old; last/final bootstrap values below already use the learner critic,
            #     so GAE targets are now computed from one consistent value function).
            agent.eval()
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(use_amp and device.type == "cuda")):
                flat_n = T * B_TRAJ
                ego_f = buf.ego_grid.reshape(flat_n, 2, EGO_GRID_C, EGO_GRID_SZ, EGO_GRID_SZ)
                ent_f = buf.entities.reshape(flat_n, 2, MAX_ENT, d_ent)
                em_f = buf.entity_mask.reshape(flat_n, 2, MAX_ENT)
                g_f = buf.globals_vec.reshape(flat_n, 2, D_GLOB)
                v_ext_new = np.empty((flat_n,), dtype=np.float32)
                v_int_new = np.empty((flat_n,), dtype=np.float32)
                for s0 in range(0, flat_n, 512):
                    s1 = min(s0 + 512, flat_n)
                    ve_c, vi_c = agent.critic_values(
                        torch.as_tensor(ego_f[s0:s1], device=device).float(),
                        torch.as_tensor(ent_f[s0:s1], device=device).float(),
                        torch.as_tensor(em_f[s0:s1], device=device),
                        torch.as_tensor(g_f[s0:s1], device=device).float(),
                    )
                    v_ext_new[s0:s1] = ve_c.float().cpu().numpy()
                    v_int_new[s0:s1] = vi_c.float().cpu().numpy()
            buf.v_ext = v_ext_new.reshape(T, B_TRAJ)
            buf.v_int = v_int_new.reshape(T, B_TRAJ)

            # 4. Exact Critic bootstrap values (last_obs + truncated final_obs)
            agent.eval()
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(use_amp and device.type == "cuda")):
                last_ve, last_vi = agent.critic_values(
                    torch.as_tensor(last_ego_buf, device=device).float(),
                    torch.as_tensor(last_ent_buf, device=device).float(),
                    torch.as_tensor(last_em_buf, device=device),
                    torch.as_tensor(last_g_buf, device=device).float(),
                )
                last_ve_np = last_ve.float().cpu().numpy()
                last_vi_np = last_vi.float().cpu().numpy()
                if trunc_eval_meta:
                    f_ve, f_vi = agent.critic_values(
                        torch.as_tensor(np.stack(trunc_ego_l, axis=0), device=device),
                        torch.as_tensor(np.stack(trunc_ent_l, axis=0), device=device),
                        torch.as_tensor(np.stack(trunc_em_l, axis=0), device=device),
                        torch.as_tensor(np.stack(trunc_g_l, axis=0), device=device),
                    )
                    f_ve_np = f_ve.float().cpu().numpy()
                    f_vi_np = f_vi.float().cpu().numpy()
                    for k_i, (tk, b_i) in enumerate(trunc_eval_meta):
                        buf.final_v_ext[tk, b_i] = float(f_ve_np[k_i])
                        buf.final_v_int[tk, b_i] = float(f_vi_np[k_i])

            dt_ref = float(p_cfg.get("dt_ref", 0.65))
            adv_ext, ret_ext = compute_gae_vec_exact(
                buf.r_ext, buf.v_ext, last_ve_np, buf.terminated, buf.truncated, buf.final_v_ext,
                gamma=float(p_cfg.get("gamma", 0.995)),
                lam=float(p_cfg.get("gae_lambda_ext", p_cfg.get("gae_lambda", 0.95))),
                dt_used=buf.dt_used, dt_ref=dt_ref,
            )
            int_term = buf.terminated if episodic_int else np.zeros_like(buf.terminated)
            int_trunc = buf.truncated if episodic_int else np.zeros_like(buf.truncated)
            adv_int, ret_int = compute_gae_vec_exact(
                buf.r_int, buf.v_int, last_vi_np, int_term, int_trunc, buf.final_v_int,
                gamma=float(p_cfg.get("gamma_int", 0.99)), lam=float(p_cfg.get("gae_lambda", 0.95)),
                dt_used=buf.dt_used, dt_ref=dt_ref,
            )

            def _ev(y_pred: np.ndarray, y_true: np.ndarray) -> float:
                var_y = float(np.var(y_true))
                if var_y < 1e-8:
                    return 0.0
                return float(np.clip(1.0 - float(np.var(y_true - y_pred)) / var_y, -1.0, 1.0))

            ev_ext = _ev(buf.v_ext, ret_ext)
            ev_int = _ev(buf.v_int, ret_int)

            ret_ext_t = torch.as_tensor(ret_ext, device=device)
            ret_int_t = torch.as_tensor(ret_int, device=device)
            # PopArt statistics are updated on EVERY batch (skipping reward-free batches biased mu/sigma).
            agent.critic.v_ext_head.update_stats(ret_ext_t.reshape(-1))
            agent.critic.v_int_head.update_stats(ret_int_t.reshape(-1))
            if factored_cur:
                rnd_loss = rnd.update_predictors(
                    torch.as_tensor(z_eff_buf, device=device),
                    chg_masks_f,
                    update_proportion=float(c_cfg.get("rnd_update_proportion", 0.25)),
                )
            else:
                rnd_train_arr = term_cs_buf[changed_mask > 0.5]
                if rnd_train_arr.shape[0] < 32:
                    rnd_train_arr = term_cs_buf.reshape(-1, NATIVE_CURIOSITY_DIM)
                rnd_loss = rnd.update_predictor(
                    torch.as_tensor(rnd_train_arr, device=device),
                    update_proportion=float(c_cfg.get("rnd_update_proportion", 0.25)),
                )

            traj_scenes = [str(it.get("scene", "")) for it in collected]
            ent_c_start = float(p_cfg.get("ent_coef_start", 0.015))
            ent_c_end = float(p_cfg.get("ent_coef_end", 0.004))
            ent_coefs_b = compute_per_traj_ent_coefs(
                traj_scenes=traj_scenes,
                plr=plr,
                ent_start=ent_c_start,
                ent_end=ent_c_end,
                progress=progress,
                fallback_ent_coef=ent_coef,
            )
            ent_coef = float(np.mean(ent_coefs_b)) if ent_coefs_b.size > 0 else float(ent_coef)
            int_c_start = float(c_cfg.get("int_coef_start", 0.35))
            int_c_end = float(c_cfg.get("int_coef_end", 0.04))
            ext_sig = float(agent.critic.v_ext_head.sigma.item())
            int_sig = float(agent.critic.v_int_head.sigma.item())
            adv_ext_rms.update(adv_ext)
            adv_int_rms.update(adv_int)
            eff_ext_scale = adv_ext_rms.effective_scale(ext_sig, ev_floor_frac) if ev_debiased_adv else ext_sig
            eff_int_scale = adv_int_rms.effective_scale(int_sig, ev_floor_frac) if ev_debiased_adv else int_sig
            adv_comb, betas_b = combine_advantages_scaled(
                adv_ext=adv_ext,
                adv_int=adv_int,
                traj_scenes=traj_scenes,
                plr=plr,
                int_coef_start=int_c_start,
                int_coef_end=int_c_end,
                fallback_int_coef=int_coef,
                ext_scale=eff_ext_scale,
                int_scale=eff_int_scale,
            )
            rms_ae_scaled = float(np.sqrt(np.mean(np.square(adv_ext.astype(np.float64) / max(eff_ext_scale, 1e-3)))))
            rms_ai_scaled = float(np.sqrt(np.mean(np.square((betas_b[None, :] * adv_int).astype(np.float64) / max(eff_int_scale, 1e-3)))))
            beta_eff_ratio = rms_ai_scaled / max(rms_ae_scaled, 1e-6)
            adv_abs_gt2 = float(np.mean(np.abs(adv_comb) > 2.0))
            rint_nz = float(np.mean(buf.r_int > 1e-5))
            int_dead_trajs = int(np.sum(buf.r_int.sum(axis=0) < 1e-5))
            pos_ext_trajs = int(np.sum(np.any(buf.r_ext > 1e-4, axis=0)))
            for b, item in enumerate(collected):
                sc_b = traj_scenes[b]
                if not sc_b:
                    continue
                if plr is not None:
                    lp_b = float(np.mean(np.abs(adv_ext[:, b]))) + 0.5 * float(np.mean(np.abs(adv_int[:, b])))
                    plr.record_learning_potential(sc_b, lp_b)
                cs_b = buf.curiosity_state[:, b]
                _acc_scene(sc_b, "trajs", 1.0)
                _acc_scene(sc_b, "steps", float(T))
                if obs_version == "v414":
                    _acc_scene(sc_b, "cook_steps", float(np.sum(cs_b[:, 4] > 0.01)))
                    _acc_scene(sc_b, "done_pot_steps", float(np.sum((cs_b[:, 8] > 0.01) | (cs_b[:, 13] > 0.01))))
                    _acc_scene(sc_b, "cpl_steps", float(np.sum(cs_b[:, 25] > 0.01)))
                    _acc_scene(sc_b, "pl2_steps", float(np.sum((cs_b[:, 23] > 0.01) | (cs_b[:, 24] > 0.01))))
                    _acc_scene(sc_b, "pl3_steps", float(np.sum(cs_b[:, 24] > 0.01)))
                    _acc_scene(sc_b, "plat_steps", float(np.sum(np.any(cs_b[:, 32:48] > 0.01, axis=-1))))
                else:
                    _acc_scene(sc_b, "cook_steps", float(np.sum(cs_b[:, 32] > 0.01)))
                    _acc_scene(sc_b, "done_pot_steps", float(np.sum(cs_b[:, 35] > 0.01)))
                    _acc_scene(sc_b, "cpl_steps", float(np.sum(cs_b[:, 45] > 0.01)))
                    _acc_scene(sc_b, "pl2_steps", float(np.sum((cs_b[:, 38] > 0.01) | (cs_b[:, 39] > 0.01))))
                    _acc_scene(sc_b, "pl3_steps", float(np.sum(cs_b[:, 39] > 0.01)))
                    _acc_scene(sc_b, "plat_steps", float(np.sum((cs_b[:, 46] > 0.01) | (cs_b[:, 47] > 0.01))))
                _acc_scene(sc_b, "stalled", float(item.get("stalled", 0)))
                _acc_scene(sc_b, "moving", float(item.get("moving", 0)))
                _acc_scene(sc_b, "falls", float(item.get("falls", 0)))
                _acc_scene(sc_b, "incap", float(item.get("incap", 0)))
                _acc_scene(sc_b, "cdmask", float(item.get("cdmask", 0)))
                _acc_scene(sc_b, "dt_sum", float(buf.dt_used[:, b].sum()))
                _acc_scene(sc_b, "beta_sum", float(betas_b[b]))

            # 5. Chunked Recurrent BPTT PPO update on Learner GPU
            agent.train()
            n_chunks_t = T // chunk_len
            N_chunks = n_chunks_t * B_TRAJ

            def to_chunks(arr):
                rest = arr.shape[2:]
                return arr.reshape(n_chunks_t, chunk_len, B_TRAJ, *rest).transpose(0, 2, 1, *range(3, len(rest) + 3)).reshape(N_chunks, chunk_len, *rest)

            c_ego = torch.as_tensor(to_chunks(buf.ego_grid), device=device).float()
            c_ent = torch.as_tensor(to_chunks(buf.entities), device=device).float()
            c_em = torch.as_tensor(to_chunks(buf.entity_mask), device=device)
            c_g = torch.as_tensor(to_chunks(buf.globals_vec), device=device).float()
            c_am = torch.as_tensor(to_chunks(buf.action_mask), device=device)
            c_h0 = torch.as_tensor(buf.h_in[::chunk_len].reshape(N_chunks, 2, agent.hidden_dim), device=device)
            c_rst = torch.as_tensor(to_chunks(buf.resets), device=device)
            c_act = torch.as_tensor(to_chunks(buf.actions), device=device)
            c_old_lp = torch.as_tensor(to_chunks(buf.logp), device=device)
            c_adv = torch.as_tensor(to_chunks(adv_comb), device=device)
            c_ret_e = torch.as_tensor(to_chunks(ret_ext), device=device)
            c_ret_i = torch.as_tensor(to_chunks(ret_int), device=device)
            c_ec = torch.as_tensor(np.tile(ent_coefs_b, n_chunks_t), device=device, dtype=torch.float32)

            batch_chunks = min(int(p_cfg.get("batch_chunks", 64)), N_chunks)
            ppo_epochs = int(p_cfg.get("ppo_epochs", 4))
            clip_eps = float(p_cfg.get("clip_eps", 0.2))
            target_kl = float(p_cfg.get("target_kl", 0.025))

            # Decoupled PPO (Hilton et al. 2022; Hands-on Modern RL async-training: bounded staleness + truncated
            # importance correction): the trust region is centred on the CURRENT learner policy pi_prox (computed
            # once, no-grad) instead of the stale behaviour policy, and each sample is re-weighted by
            # min(1, pi_prox / pi_behav). Otherwise any lag >= 1 inflates the very first minibatch KL and clips
            # the gradient of off-policy samples to zero.
            c_prox_lp = torch.empty_like(c_old_lp)
            kl_lag_num = 0.0
            kl_lag_den = 0.0
            dec_cnt = 0.0
            agent.eval()
            with torch.no_grad():
                for p0 in range(0, N_chunks, batch_chunks):
                    idx = torch.arange(p0, min(p0 + batch_chunks, N_chunks), device=device)
                    Bp = int(idx.shape[0])
                    with torch.amp.autocast("cuda", enabled=(use_amp and device.type == "cuda"), dtype=amp_dtype):
                        lg_p, _, _ = agent.actor.forward_seq(
                            c_ego[idx].transpose(1, 2).reshape(Bp * 2, chunk_len, EGO_GRID_C, EGO_GRID_SZ, EGO_GRID_SZ),
                            c_ent[idx].transpose(1, 2).reshape(Bp * 2, chunk_len, MAX_ENT, d_ent),
                            c_em[idx].transpose(1, 2).reshape(Bp * 2, chunk_len, MAX_ENT),
                            c_g[idx].transpose(1, 2).reshape(Bp * 2, chunk_len, D_GLOB),
                            c_h0[idx].reshape(1, Bp * 2, agent.hidden_dim),
                            resets=c_rst[idx].unsqueeze(1).expand(Bp, 2, chunk_len).reshape(Bp * 2, chunk_len),
                        )
                    am_p = c_am[idx].transpose(1, 2).reshape(Bp * 2, chunk_len, MAX_ACTIONS).clone()
                    am_p[..., MAX_ENT * 3] |= ~am_p.any(dim=-1)
                    dist_p = torch.distributions.Categorical(logits=lg_p.float().masked_fill(~am_p, -1e9))
                    lp_p = dist_p.log_prob(c_act[idx].transpose(1, 2).reshape(Bp * 2, chunk_len))
                    c_prox_lp[idx] = lp_p.reshape(Bp, 2, chunk_len).transpose(1, 2)
                    dm_p = (am_p.sum(dim=-1) > 1).float()
                    old_p = c_old_lp[idx].transpose(1, 2).reshape(Bp * 2, chunk_len).float()
                    lr_p = (lp_p - old_p).clamp(-20.0, 20.0)
                    kl_lag_num += float((((torch.exp(lr_p) - 1.0) - lr_p) * dm_p).sum().item())
                    kl_lag_den += float(dm_p.sum().item())
                    dec_cnt += float(dm_p.numel())
            kl_lag = kl_lag_num / max(kl_lag_den, 1.0)
            dec_frac = kl_lag_den / max(dec_cnt, 1.0)
            agent.train()
            clip_m, gn_m, w_m = [], [], []

            pg_l, vf_l, ent_m, kl_m = [], [], [], []
            t_u0 = time.time()
            early_stop = False
            for _ep in range(ppo_epochs):
                perm = torch.randperm(N_chunks, device=device)
                for start in range(0, N_chunks, batch_chunks):
                    mb = perm[start : start + batch_chunks]
                    B = mb.shape[0]
                    BL = B * chunk_len

                    mb_ego = c_ego[mb].transpose(1, 2).reshape(B * 2, chunk_len, EGO_GRID_C, EGO_GRID_SZ, EGO_GRID_SZ)
                    mb_ent = c_ent[mb].transpose(1, 2).reshape(B * 2, chunk_len, MAX_ENT, d_ent)
                    mb_em = c_em[mb].transpose(1, 2).reshape(B * 2, chunk_len, MAX_ENT)
                    mb_g = c_g[mb].transpose(1, 2).reshape(B * 2, chunk_len, D_GLOB)
                    mb_am = c_am[mb].transpose(1, 2).reshape(B * 2, chunk_len, MAX_ACTIONS)
                    mb_h0 = c_h0[mb].reshape(1, B * 2, agent.hidden_dim)
                    mb_rst = c_rst[mb].unsqueeze(1).expand(B, 2, chunk_len).reshape(B * 2, chunk_len)
                    mb_act = c_act[mb].transpose(1, 2).reshape(B * 2, chunk_len)
                    mb_old_lp = c_old_lp[mb].transpose(1, 2).reshape(B * 2, chunk_len)
                    mb_adv = c_adv[mb].unsqueeze(1).expand(B, 2, chunk_len).reshape(B * 2, chunk_len)

                    cr_ego0 = c_ego[mb, :, 0].reshape(BL, EGO_GRID_C, EGO_GRID_SZ, EGO_GRID_SZ)
                    cr_ego1 = c_ego[mb, :, 1].reshape(BL, EGO_GRID_C, EGO_GRID_SZ, EGO_GRID_SZ)
                    cr_ent0 = c_ent[mb, :, 0].reshape(BL, MAX_ENT, d_ent)
                    cr_em0 = c_em[mb, :, 0].reshape(BL, MAX_ENT)
                    cr_g0 = c_g[mb, :, 0].reshape(BL, D_GLOB)
                    cr_g1 = c_g[mb, :, 1].reshape(BL, D_GLOB)

                    with torch.amp.autocast("cuda", enabled=(use_amp and device.type == "cuda"), dtype=amp_dtype):
                        logits, _, _ = agent.actor.forward_seq(mb_ego, mb_ent, mb_em, mb_g, mb_h0, resets=mb_rst)
                        ve_pred, vi_pred = agent.critic(cr_ego0, cr_ego1, cr_ent0, cr_em0, cr_g0, cr_g1)

                    # Exact FP32 masking, Categorical, log_prob, entropy, KL, and PPO/VF losses (zero bf16 quantization or fp16 overflow!)
                    safe_am = mb_am.clone()
                    safe_am[..., MAX_ENT * 3] |= ~safe_am.any(dim=-1)
                    logits_f = logits.float().masked_fill(~safe_am, -1e9)
                    dist = torch.distributions.Categorical(logits=logits_f)
                    new_lp = dist.log_prob(mb_act)
                    dec_mask = (safe_am.sum(dim=-1) > 1).float()
                    dec_denom = dec_mask.sum().clamp_min(1.0)
                    ent_step_bonus, ent_step = compute_hierarchical_entropy(logits.float(), safe_am, mb_g[..., 11].float())
                    ent_val = (ent_step * dec_mask).sum() / dec_denom
                    mb_ec = c_ec[mb].unsqueeze(1).expand(B, 2).reshape(B * 2, 1)
                    ent_bonus = (mb_ec * ent_step_bonus * dec_mask).sum() / dec_denom

                    mb_prox_lp = c_prox_lp[mb].transpose(1, 2).reshape(B * 2, chunk_len).float()
                    log_ratio = new_lp - mb_prox_lp
                    ratio = torch.exp(log_ratio.clamp(-20.0, 20.0))
                    behav_w = torch.exp((mb_prox_lp - mb_old_lp.float()).clamp(-20.0, 20.0)).clamp(max=1.0)
                    approx_kl = (((ratio - 1.0) - log_ratio) * dec_mask).sum() / dec_denom
                    surr1 = ratio * mb_adv.float()
                    surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * mb_adv.float()
                    pg_loss = -(behav_w * torch.min(surr1, surr2) * dec_mask).sum() / dec_denom
                    clip_frac = ((((ratio - 1.0).abs() > clip_eps).float()) * dec_mask).sum() / dec_denom

                    ve_t = agent.critic.v_ext_head.normalize(c_ret_e[mb].reshape(BL).float())
                    vi_t = agent.critic.v_int_head.normalize(c_ret_i[mb].reshape(BL).float())
                    ve_p_n = agent.critic.v_ext_head.normalize(ve_pred.float())
                    vi_p_n = agent.critic.v_int_head.normalize(vi_pred.float())
                    vf_loss = 0.5 * F.smooth_l1_loss(ve_p_n, ve_t, beta=1.0) + 0.5 * F.smooth_l1_loss(vi_p_n, vi_t, beta=1.0)
                    loss = pg_loss + 0.5 * vf_loss - ent_bonus

                    opt.zero_grad(set_to_none=True)
                    scaler.scale(loss).backward()
                    scaler.unscale_(opt)
                    gnorm = nn.utils.clip_grad_norm_(agent.parameters(), float(p_cfg.get("max_grad_norm", 0.5)))
                    scaler.step(opt)
                    scaler.update()

                    pg_l.append(float(pg_loss.item()))
                    vf_l.append(float(vf_loss.item()))
                    ent_m.append(float(ent_val.item()))
                    kl_m.append(float(approx_kl.item()))
                    clip_m.append(float(clip_frac.item()))
                    gn_m.append(float(gnorm))
                    w_m.append(float(((behav_w * dec_mask).sum() / dec_denom).item()))
                    if target_kl > 0 and float(approx_kl.item()) > 1.5 * target_kl:
                        early_stop = True
                        break
                if early_stop:
                    break

            if sil is not None and upd >= start_upd + int(s_cfg.get("start_after_updates", 0)):
                sil_stats = run_sil_updates(
                    sil, agent, opt, scaler, s_cfg, chunk_len, device, use_amp, amp_dtype,
                    float(p_cfg.get("max_grad_norm", 0.5)),
                )

            upd_sec = time.time() - t_u0

            # 6. Atomic weight sync to GPU Inference Server + live PLR probabilities broadcast!
            pool.sync_weights(agent)
            if plr is not None:
                sc_p, pr_p = plr.sampling_distribution()
                pool.update_scene_probs(sc_p, pr_p)

            global_steps += T * B_TRAJ
            t_now = time.time()
            cycle_sec = max(t_now - t_prev_upd, 1e-3)
            t_prev_upd = t_now

            if archive_pool is not None and upd % int(cfg.get("archive_every_updates", 10)) == 0:
                shard_path = os.path.join(archive_dir, f"v4_s{global_steps:010d}_u{upd:06d}.npz")
                payload = {
                    "ego_grid": buf.ego_grid.astype(np.float16).copy(),
                    "entities": buf.entities.astype(np.float16).copy(),
                    "entity_mask": buf.entity_mask.copy(),
                    "globals_vec": buf.globals_vec.astype(np.float16).copy(),
                    "action_mask": buf.action_mask.copy(),
                    "curiosity_state": buf.curiosity_state.astype(np.float16).copy(),
                    "actions": buf.actions.astype(np.uint16).copy(),
                    "r_ext": buf.r_ext.copy(),
                    "r_int": buf.r_int.astype(np.float16).copy(),
                    "terminated": buf.terminated.copy(),
                    "truncated": buf.truncated.copy(),
                }
                archive_pool.submit(_save_archive_atomic, shard_path, payload)

            cs_flat = buf.curiosity_state.reshape(-1, NATIVE_CURIOSITY_DIM)
            held_pct = 100.0 * float(np.mean(np.any(buf.globals_vec[..., 29] > 0.5, axis=-1)))
            if obs_version == "v414":
                chop_pct = 100.0 * float(np.mean(cs_flat[:, 1] > 0.01))
                pot_pct = 100.0 * float(np.mean(cs_flat[:, 4] > 0.01))
                plate_pct = 100.0 * float(np.mean(cs_flat[:, 20] > 0.01))
            else:
                chop_pct = 100.0 * float(np.mean(cs_flat[:, 31] > 0.01))
                pot_pct = 100.0 * float(np.mean(cs_flat[:, 32] > 0.01))
                plate_pct = 100.0 * float(np.mean(cs_flat[:, 36] > 0.01))
            chg_pct = 100.0 * (changed_sum / max(changed_cnt, 1))
            tot_ops = max(int(op_counts.sum()), 1)
            op_pcts = (100.0 * op_counts / tot_ops).round(0).astype(int)

            macro_tps = (T * B_TRAJ) / cycle_sec
            game_speed_x = roll_game_dt / cycle_sec
            rss_gb = pool.get_total_rss_mb() / 1024.0
            avg_lag = float(np.mean(lags)) if lags else 0.0
            infer_b_mean, _ = pool.pop_infer_stats()
            q_ready = pool.ready_trajs.qsize()

            rec = {
                "update": upd,
                "global_steps": global_steps,
                "episodes": len(recent_scores),
                "elapsed_sec": round(t_now - t_start, 1),
                "cycle_sec": round(cycle_sec, 2),
                "wait_sec": round(wait_sec, 2),
                "upd_sec": round(upd_sec, 2),
                "macro_tps": round(macro_tps, 1),
                "game_speed_x": round(game_speed_x, 1),
                "rss_gb": round(rss_gb, 2),
                "avg_lag": round(avg_lag, 2),
                "stale_dropped": stale_dropped,
                "kl_lag": round(float(kl_lag), 5),
                "clip_frac": round(float(np.mean(clip_m)) if clip_m else 0.0, 4),
                "grad_norm": round(float(np.mean(gn_m)) if gn_m else 0.0, 4),
                "behav_w": round(float(np.mean(w_m)) if w_m else 1.0, 4),
                "dec_frac": round(float(dec_frac), 4),
                "adv_abs_gt2": round(adv_abs_gt2, 4),
                "rint_nz": round(rint_nz, 4),
                "int_dead_trajs": int_dead_trajs,
                "pos_ext_trajs": pos_ext_trajs,
                "stall_frac": round(float(sum(int(it.get("stalled", 0)) for it in collected)) / float(2 * T * B_TRAJ), 4),
                "incap_frac": round(float(sum(int(it.get("incap", 0)) for it in collected)) / float(T * B_TRAJ), 4),
                "cd_masked": round(float(sum(float(it.get("cdmask", 0.0)) for it in collected)) / float(T * B_TRAJ), 4),
                "ext_sigma": round(float(agent.critic.v_ext_head.sigma.item()), 4),
                "int_sigma": round(float(agent.critic.v_int_head.sigma.item()), 4),
                "eff_ext_scale": round(float(eff_ext_scale), 4),
                "eff_int_scale": round(float(eff_int_scale), 4),
                "beta_eff_ratio": round(float(beta_eff_ratio), 4),
                "rint_proc": round(float(rint_proc_mean), 4),
                "rint_chop": round(float(rint_ch_means[0]), 4),
                "rint_cook": round(float(rint_ch_means[1]), 4),
                "rint_plate": round(float(rint_ch_means[2]), 4),
                "rint_topo": round(float(rint_topo_mean), 4),
                "infer_batch": round(infer_b_mean, 1),
                "q_ready": q_ready,
                "score_50": round(float(np.mean(recent_scores[-50:])) if recent_scores else 0.0, 1),
                "score_max": round(float(max(recent_scores)) if recent_scores else 0.0, 1),
                "deliv_50": round(float(np.mean(recent_delivs[-50:])) if recent_delivs else 0.0, 2),
                "held_pct": round(held_pct, 1),
                "chop_pct": round(chop_pct, 1),
                "pot_pct": round(pot_pct, 1),
                "plate_pct": round(plate_pct, 1),
                "chg_pct": round(chg_pct, 1),
                "r_int": round(float(buf.r_int.mean()), 4),
                "pg_loss": round(float(np.mean(pg_l)), 5),
                "vf_loss": round(float(np.mean(vf_l)), 5),
                "ev_ext": round(ev_ext, 3),
                "ev_int": round(ev_int, 3),
                "ent": round(float(np.mean(ent_m)), 4),
                "ent_coef": round(float(ent_coef), 5),
                "kl": round(float(np.mean(kl_m)), 5),
                "rnd_loss": round(float(rnd_loss), 5),
                **(plr.summary() if plr is not None else {}),
                **(sil_stats if sil is not None else {}),
                **({k: v for k, v in sil.summary().items() if k != "sil_by_scene"} if sil is not None else {}),
            }
            if sil is not None and upd % int(cfg.get("save_every_updates", 20)) == 0:
                rec["sil_by_scene"] = sil.summary()["sil_by_scene"]
            with open(metrics_path, "a", encoding="utf-8") as mf:
                mf.write(json.dumps(rec) + "\n")
            if upd == 1 or upd % 2 == 0:
                plr_str = (
                    f" | PLR=T{int(plr.unlocked_tiers)}[{plr.tier_mean_ema(0):.0f}]"
                    if plr is not None else ""
                )
                print(
                    f"[upd {upd:4d}/{num_updates}] msteps={global_steps:8,d} ep={rec['episodes']:4d} | "
                    f"{macro_tps:5.1f} mstep/s ({game_speed_x:5.1f}x RT, cyc={cycle_sec:.1f}s wait={wait_sec:.1f}s upd={upd_sec:.2f}s) "
                    f"rss={rss_gb:.1f}G lag={avg_lag:.1f} ib={infer_b_mean:.1f} q={q_ready} | "
                    f"sc50={rec['score_50']:5.1f} (max={rec['score_max']:.0f}) del={rec['deliv_50']:4.2f} | "
                    f"funnel[h={held_pct:4.1f}% c={chop_pct:4.1f}% p={pot_pct:4.1f}% pl={plate_pct:4.1f}% chg={chg_pct:4.0f}%] "
                    f"op[W/I/WK/T/M={op_pcts[0]}/{op_pcts[1]}/{op_pcts[2]}/{op_pcts[3]}/{op_pcts[4]}%] | "
                    f"ev={ev_ext:.2f}/{ev_int:.2f} ent={rec['ent']:.2f}(ec={ent_coef:.3f}) kl={rec['kl']:.4f}{plr_str}",
                    flush=True,
                )
                print(
                    f"    diag: kl_lag={kl_lag:.4f} clip={rec['clip_frac']:.3f} gn={rec['grad_norm']:.2f} w={rec['behav_w']:.3f} "
                    f"dec={rec['dec_frac']:.2f} |A|>2={rec['adv_abs_gt2']:.3f} posExt={pos_ext_trajs}/{B_TRAJ} "
                    f"intDead={int_dead_trajs}/{B_TRAJ} rintNZ={rint_nz:.3f} r_int={rec['r_int']:.4f} "
                    f"stl={rec['stall_frac']:.3f} incap={rec['incap_frac']:.3f} cdMask={rec['cd_masked']:.3f} "
                    f"sig_e/i={rec['ext_sigma']:.3f}/{rec['int_sigma']:.3f}"
                    + (f" succT{int(plr.unlocked_tiers) - 1}={plr.frontier_success():.2f}" if plr is not None else ""),
                    flush=True,
                )
                if sil is not None:
                    print(
                        f"    sil: eps={rec['sil_eps']} scenes={rec['sil_scenes']} seen={rec['sil_seen']} succ={rec['sil_succ']} "
                        f"ins={rec['sil_ins']} gaps={rec['sil_gaps']} mism={rec['sil_mismatch']} | "
                        f"n={sil_stats.get('sil_n', 0):.0f} pol={sil_stats.get('sil_pol', 0.0):.4f} val={sil_stats.get('sil_val', 0.0):.4f} "
                        f"pos={sil_stats.get('sil_pos', 0.0):.3f} adv={sil_stats.get('sil_adv', 0.0):.3f}",
                        flush=True,
                    )

            if upd % int(cfg.get("save_every_updates", 20)) == 0:
                tot_tr = sum(d["trajs"] for d in scene_win.values()) or 1.0
                print(f"  [Scene Audit @ upd {upd:4d} (last window)]", flush=True)
                for sc_k in sorted(scene_win.keys()):
                    d = scene_win[sc_k]
                    st_n = max(d["steps"], 1.0)
                    tr_n = max(d["trajs"], 1.0)
                    ep_n = max(d["ep_cnt"], 1.0)
                    ema_v = plr.ema_score.get(sc_k, 0.0) if plr is not None else 0.0
                    succ_v = plr.succ_ema.get(sc_k, 0.0) if plr is not None else 0.0
                    dema_v = plr.deliv_ema.get(sc_k, 0.0) if plr is not None else 0.0
                    print(
                        f"    {sc_k:20s} | samp={100.0*d['trajs']/tot_tr:4.1f}% ema={ema_v:6.1f} succ={succ_v:4.2f} dEMA={dema_v:4.1f} "
                        f"del={d['deliv_sum']/ep_n:4.1f}({int(d['ep_cnt']):3d}ep) | "
                        f"hobPot={100.0*d['cook_steps']/st_n:4.1f}% ckd={100.0*d['done_pot_steps']/st_n:4.1f}% "
                        f"cPl={100.0*d['cpl_steps']/st_n:4.1f}% pl2={100.0*d['pl2_steps']/st_n:4.1f}% "
                        f"pl3={100.0*d['pl3_steps']/st_n:4.1f}% plat={100.0*d['plat_steps']/st_n:4.1f}% | "
                        f"stl={100.0*d['stalled']/(2.0*st_n):4.1f}% fall={int(d['falls']):3d} incap={100.0*d['incap']/st_n:4.1f}% "
                        f"cd={100.0*d['cdmask']/st_n:4.1f}% "
                        f"dt={d['dt_sum']/st_n:.2f}s b_int={d['beta_sum']/tr_n:.2f}",
                        flush=True,
                    )
                _reset_scene_win()
                ckpt = {
                    "model": agent.state_dict(),
                    "rnd": rnd.state_dict(),
                    "plr": plr.state_dict() if plr is not None else None,
                    "adv_ext_rms": adv_ext_rms.state_dict(),
                    "adv_int_rms": adv_int_rms.state_dict(),
                    "update": upd,
                    "global_steps": global_steps,
                    "cfg": cfg,
                }
                torch.save(ckpt, os.path.join(run_dir, "latest.pt"))
                if len(recent_scores) >= 10 and rec["score_50"] > best_score50:
                    best_score50 = rec["score_50"]
                    torch.save(ckpt, os.path.join(run_dir, "best.pt"))
                # Periodic restorable curriculum checkpoints (mirrors the sync path).
                if upd % 200 == 0:
                    torch.save(ckpt, os.path.join(run_dir, f"ckpt_upd_{upd:05d}.pt"))
    finally:
        try:
            if archive_pool is not None:
                archive_pool.shutdown(wait=True)
            os.makedirs(run_dir, exist_ok=True)
            torch.save(
                {
                    "model": agent.state_dict(),
                    "rnd": rnd.state_dict(),
                    "plr": plr.state_dict() if plr is not None else None,
                    "adv_ext_rms": adv_ext_rms.state_dict(),
                    "adv_int_rms": adv_int_rms.state_dict(),
                    "update": upd if "upd" in locals() else start_upd - 1,
                    "global_steps": global_steps,
                    "cfg": cfg,
                },
                os.path.join(run_dir, "final.pt"),
            )
        finally:
            pool.close()
    return run_dir


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--resume", default=None, help="Optional checkpoint path to resume from")
    args = ap.parse_args()
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if args.resume:
        cfg["resume_ckpt"] = args.resume
    train_native(cfg)

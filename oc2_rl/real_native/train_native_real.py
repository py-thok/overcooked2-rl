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
from oc2_rl.real_native.native_env import MVP_4_SCENES
from oc2_rl.real_native.native_model import NativeRealMAPPOAgent
from oc2_rl.real_native.native_obs import (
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


from oc2_rl.real_native.ppo_utils import (
    RunningAdvantageRMS,
    adapt_state_dict_for_warm_start,
    build_ppo_optimizer,
    combine_advantages_scaled,
    compute_gae_vec_exact,
    compute_guarded_ent_coef,
    compute_hierarchical_entropy,
    compute_per_traj_ent_coefs,
    make_plr_from_cfg,
    resume_training_state,
    set_ppo_lr,
)


def train_native(cfg: Dict[str, Any]) -> str:
    return train_native_async(cfg)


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
        ).to(device)
    else:
        rnd = RNDModule(
            in_dim=NATIVE_CURIOSITY_DIM,
            feat_dim=int(c_cfg.get("feat_dim", 128)),
            lr=float(c_cfg.get("rnd_lr", 3e-4)),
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
    adv_ext_rms = RunningAdvantageRMS(beta=0.02)
    adv_int_rms = RunningAdvantageRMS(beta=0.02)
    start_upd, global_steps = resume_training_state(
        cfg, plr_cfg, device, agent, rnd, plr, tag="NativeV4-2P-ASYNC",
        adv_ext_rms=adv_ext_rms, adv_int_rms=adv_int_rms,
    )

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
    seeded_envs: set[int] = set()

    # Match SHM float16 storage + slot-major pinned CPU staging buffers:
    #   - Eliminates strided `buf.entities[:, b] = v["entities"][sl]` scatter writes (6,144 strided copies -> 64 contiguous memcpys!)
    #   - Eliminates `to_chunks` 434MB CPU transpose copy (slot-major `(B_TRAJ, T, ...)` IS already `(N_chunks, chunk_len, ...)`!)
    #   - Eliminates double pageable H2D + 12 blocking `.cpu().numpy()` syncs in critic_values!
    n_chunks_t = T // chunk_len
    N_chunks = n_chunks_t * B_TRAJ
    use_pin = (device.type == "cuda")
    pin_ego = torch.empty((B_TRAJ, T, 2, EGO_GRID_C, EGO_GRID_SZ, EGO_GRID_SZ), dtype=torch.float16, pin_memory=use_pin)
    pin_ent = torch.empty((B_TRAJ, T, 2, MAX_ENT, d_ent), dtype=torch.float16, pin_memory=use_pin)
    pin_em = torch.empty((B_TRAJ, T, 2, MAX_ENT), dtype=torch.bool, pin_memory=use_pin)
    pin_g = torch.empty((B_TRAJ, T, 2, D_GLOB), dtype=torch.float16, pin_memory=use_pin)
    pin_am = torch.empty((B_TRAJ, T, 2, MAX_ACTIONS), dtype=torch.bool, pin_memory=use_pin)
    pin_h0 = torch.empty((B_TRAJ, n_chunks_t, 2, agent.hidden_dim), dtype=torch.float32, pin_memory=use_pin)
    pin_rst = torch.empty((B_TRAJ, T), dtype=torch.float32, pin_memory=use_pin)
    pin_act = torch.empty((B_TRAJ, T, 2), dtype=torch.int64, pin_memory=use_pin)
    pin_old_lp = torch.empty((B_TRAJ, T, 2), dtype=torch.float32, pin_memory=use_pin)

    pin_ego_np = pin_ego.numpy()
    pin_ent_np = pin_ent.numpy()
    pin_em_np = pin_em.numpy()
    pin_g_np = pin_g.numpy()
    pin_am_np = pin_am.numpy()
    pin_h0_np = pin_h0.numpy()
    pin_rst_np = pin_rst.numpy()
    pin_act_np = pin_act.numpy()
    pin_old_lp_np = pin_old_lp.numpy()

    # Compact scalar/curiosity arrays in (T, B_TRAJ) layout for exact GAE & episodic novelty
    cs_buf = np.zeros((T, B_TRAJ, NATIVE_CURIOSITY_DIM), dtype=np.float32)
    term_cs_buf = np.zeros((T, B_TRAJ, NATIVE_CURIOSITY_DIM), dtype=np.float32)
    r_ext_buf = np.zeros((T, B_TRAJ), dtype=np.float32)
    r_int_buf = np.zeros((T, B_TRAJ), dtype=np.float32)
    v_ext_buf = np.zeros((T, B_TRAJ), dtype=np.float32)
    v_int_buf = np.zeros((T, B_TRAJ), dtype=np.float32)
    final_v_ext_buf = np.zeros((T, B_TRAJ), dtype=np.float32)
    final_v_int_buf = np.zeros((T, B_TRAJ), dtype=np.float32)
    terminated_buf = np.zeros((T, B_TRAJ), dtype=bool)
    truncated_buf = np.zeros((T, B_TRAJ), dtype=bool)
    dt_used_buf = np.ones((T, B_TRAJ), dtype=np.float32)

    last_ego_buf = np.zeros((B_TRAJ, 2, EGO_GRID_C, EGO_GRID_SZ, EGO_GRID_SZ), dtype=np.float16)
    last_ent_buf = np.zeros((B_TRAJ, 2, MAX_ENT, d_ent), dtype=np.float16)
    last_em_buf = np.zeros((B_TRAJ, 2, MAX_ENT), dtype=bool)
    last_g_buf = np.zeros((B_TRAJ, 2, D_GLOB), dtype=np.float16)
    last_cs_buf = np.zeros((B_TRAJ, NATIVE_CURIOSITY_DIM), dtype=np.float32)
    # Precompute parameter-free pairwise edges once per update on GPU (>=16GB VRAM) for 5x-10x edge reuse!
    precompute_edges_enabled = bool(
        agent.sk_equivariant
        and (
            device.type != "cuda"
            or torch.cuda.get_device_properties(device).total_memory >= 16 * (1024 ** 3)
        )
    )
    dynamic_token_min = int(p_cfg.get("dynamic_token_min", 72))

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
                 "stalled": 0.0, "falls": 0.0, "incap": 0.0, "cdmask": 0.0, "dt_sum": 0.0,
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

            # 2. Contiguous slot-major copy out of SharedMemory into pinned buffers + IMMEDIATELY release slots!
            roll_game_dt = 0.0
            op_counts = np.zeros(5, dtype=np.int64)
            changed_sum = 0.0
            changed_cnt = 0
            final_v_ext_buf.fill(0.0)
            final_v_int_buf.fill(0.0)
            trunc_eval_meta: List[Tuple[int, int]] = []  # (t, b)
            trunc_ego_l, trunc_ent_l, trunc_em_l, trunc_g_l = [], [], [], []

            v = pool.views
            for b, item in enumerate(collected):
                sl = int(item["slot_id"])
                pin_ego_np[b] = v["ego_grid"][sl]
                pin_ent_np[b] = v["entities"][sl]
                pin_em_np[b] = v["entity_mask"][sl]
                pin_g_np[b] = v["globals_vec"][sl]
                pin_am_np[b] = v["action_mask"][sl]
                pin_h0_np[b] = v["h_in"][sl, ::chunk_len]
                pin_rst_np[b] = v["resets"][sl]
                pin_act_np[b] = v["actions"][sl]
                pin_old_lp_np[b] = v["logp"][sl]

                cs_buf[:, b] = v["curiosity_state"][sl]
                term_cs_buf[:, b] = v["term_curiosity"][sl]
                r_ext_buf[:, b] = v["r_ext"][sl]
                terminated_buf[:, b] = v["terminated"][sl]
                truncated_buf[:, b] = v["truncated"][sl]
                dt_used_buf[:, b] = v["dt_used"][sl]

                last_ego_buf[b] = v["last_ego_grid"][sl]
                last_ent_buf[b] = v["last_entities"][sl]
                last_em_buf[b] = v["last_entity_mask"][sl]
                last_g_buf[b] = v["last_globals_vec"][sl]
                last_cs_buf[b] = v["last_curiosity"][sl]

                roll_game_dt += float(v["dt_used"][sl].sum())
                ops_sl = v["ops"][sl].reshape(-1)
                op_counts += np.bincount(np.clip(ops_sl, 0, 4), minlength=5)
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

                # Release slot immediately BEFORE GPU backward pass so all Unity actors run non-stop!
                pool.release_slot(sl)

            # Determine conservative 8-aligned active token width K_batch in {dynamic_token_min..MAX_ENT}
            # (100% lossless: every slot >= K_batch is invalid across the entire batch!)
            any_slot_valid = pin_em_np.any(axis=(0, 1, 2))
            valid_idxs = np.flatnonzero(any_slot_valid)
            max_valid_k = int(valid_idxs[-1]) + 1 if valid_idxs.size > 0 else 2
            K_batch = min(MAX_ENT, max(2, dynamic_token_min, ((max_valid_k + 7) // 8) * 8))

            # Single async H2D transfer of all observation & rollout tensors (overlaps with CPU curiosity pass!)
            g_ego_all = pin_ego.to(device, non_blocking=True)
            g_ent_all = pin_ent.to(device, non_blocking=True)
            g_em_all = pin_em.to(device, non_blocking=True)
            g_gv_all = pin_g.to(device, non_blocking=True)
            g_am_all = pin_am.to(device, non_blocking=True)
            g_h0_all = pin_h0.to(device, non_blocking=True)
            g_rst_all = pin_rst.to(device, non_blocking=True)
            g_act_all = pin_act.to(device, non_blocking=True)
            g_old_lp_all = pin_old_lp.to(device, non_blocking=True)

            if K_batch < MAX_ENT:
                g_ent_k = g_ent_all[:, :, :, :K_batch, :].contiguous()
                g_em_k = g_em_all[:, :, :, :K_batch].contiguous()
            else:
                g_ent_k = g_ent_all
                g_em_k = g_em_all

            # Precompute parameter-free ThermometerPairwiseKernel ONCE per update on GPU (bf16/fp16 is bit-exact for n/4 in [0,2]!)
            # Eliminates 90% of pairwise kernel calls across critic_values (1x), pi_prox (1x), and 4 PPO epochs (4x Actor + 4x Critic)!
            g_edges_all: Optional[torch.Tensor] = None
            if precompute_edges_enabled and agent.actor.pair_kernel is not None:
                edge_dtype = amp_dtype if (use_amp and device.type == "cuda") else torch.float32
                flat_ent_2 = g_ent_k.reshape(B_TRAJ * T * 2, K_batch, d_ent)
                flat_em_2 = g_em_k.reshape(B_TRAJ * T * 2, K_batch)
                n_e2 = B_TRAJ * T * 2
                g_edges_flat = torch.empty((n_e2, K_batch, K_batch, 44), device=device, dtype=edge_dtype)
                with torch.no_grad():
                    for e0 in range(0, n_e2, 512):
                        e1 = min(e0 + 512, n_e2)
                        v_sub = flat_em_2[e0:e1].clone()
                        v_sub[:, 0] = True
                        g_edges_flat[e0:e1] = agent.actor.pair_kernel(flat_ent_2[e0:e1], v_sub).to(edge_dtype)
                g_edges_all = g_edges_flat.view(B_TRAJ, T, 2, K_batch, K_batch, 44)

            # 3. Exact per-env ordered RND x NGU intrinsic rewards!
            #    In v4.14 factored mode, Channel 0 (physical transforms) and Channel 1 (monotonic topology)
            #    use completely disjoint episodic hash tables & RND predictors (zero Cartesian state resurrection!).
            done_arr = np.logical_or(terminated_buf, truncated_buf)
            rint_proc_mean = 0.0
            rint_topo_mean = 0.0
            rint_ch_means = [0.0, 0.0, 0.0, 0.0]
            if factored_cur:
                # Pass 1: exact fast trajectory-level HWM advance (bit-identical to advance_one, skips ~95% unchanged steps!)
                z_eff_buf = np.zeros_like(term_cs_buf)
                chg_masks_f = [np.zeros((T, B_TRAJ), dtype=np.float32) for _ in cur_slices]
                seeded_hwm_new: set[int] = set()
                for b, item in enumerate(collected):
                    gid = int(item["env_id"])
                    if (gid not in seeded_envs and gid not in seeded_hwm_new) or (pin_rst_np[b, 0] > 0.5):
                        ep_nov.reset_hwm_env(gid)
                        ep_nov.seed_hwm_one(gid, cs_buf[0, b])
                        seeded_hwm_new.add(gid)
                    ep_nov.advance_trajectory(
                        gid, cs_buf[:, b], term_cs_buf[:, b], done_arr[:, b], last_cs_buf[b],
                        z_eff_buf, chg_masks_f, b,
                    )
                # Pass 2: single batched GPU RND modulation strictly over monotonic envelope z_eff_buf
                with torch.no_grad():
                    alphas_f = [
                        a.cpu().numpy().reshape(T, B_TRAJ)
                        for a in rnd.compute_modulators(
                            torch.as_tensor(z_eff_buf.reshape(-1, NATIVE_CURIOSITY_DIM), device=device)
                        )
                    ]
                # Pass 3: score episodic kNN ONLY on changed/done steps (~88% fewer Python calls, 100% bit-exact!)
                r_int_buf.fill(0.0)
                any_chg_arr = np.zeros((T, B_TRAJ), dtype=bool)
                for cm in chg_masks_f:
                    any_chg_arr |= (cm > 0.5)
                event_arr = any_chg_arr | done_arr
                r_ch_sum = np.zeros(len(cur_slices), dtype=np.float64)
                n_cur_ch = len(cur_slices)
                for b, item in enumerate(collected):
                    gid = int(item["env_id"])
                    if (gid not in seeded_envs) or (pin_rst_np[b, 0] > 0.5):
                        ep_nov.reset_tracker_env(gid)
                        ep_nov.seed_tracker_one(gid, cs_buf[0, b])
                        seeded_envs.add(gid)
                    ev_ts = np.flatnonzero(event_arr[:, b])
                    for t_idx in ev_ts:
                        t = int(t_idx)
                        if any_chg_arr[t, b]:
                            chg_t = [bool(chg_masks_f[g_i][t, b] > 0.5) for g_i in range(n_cur_ch)]
                            r_val, r_ch = ep_nov.score_advanced_one(
                                gid, z_eff_buf[t, b], chg_t, [float(al[t, b]) for al in alphas_f],
                            )
                            r_int_buf[t, b] = r_val
                            for ci_g, rv_g in enumerate(r_ch):
                                r_ch_sum[ci_g] += rv_g
                        if done_arr[t, b]:
                            ep_nov.reset_tracker_env(gid)
                            nxt_cs = cs_buf[t + 1, b] if (t + 1 < T) else last_cs_buf[b]
                            ep_nov.seed_tracker_one(gid, nxt_cs)
                denom_tb = max(T * B_TRAJ, 1)
                rint_ch_means = [float(r_ch_sum[i] / denom_tb) for i in range(n_cur_ch)]
                rint_proc_mean = float(sum(rint_ch_means[:-1]))
                rint_topo_mean = float(rint_ch_means[-1]) if n_cur_ch > 1 else 0.0
            else:
                delta_cs = np.linalg.norm(term_cs_buf - cs_buf, axis=-1)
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
                        ep_nov.score_and_add_one(gid, cs_buf[0, b])
                        seeded_envs.add(gid)
                    for t in range(T):
                        if changed_mask[t, b] > 0.5:
                            r_ep[t, b] = ep_nov.score_and_add_one(gid, term_cs_buf[t, b])
                        if done_arr[t, b]:
                            ep_nov.reset_env(gid)
                            nxt_cs = cs_buf[t + 1, b] if (t + 1 < T) else last_cs_buf[b]
                            ep_nov.score_and_add_one(gid, nxt_cs)
                r_int_buf = np.clip(r_ep * r_rnd * changed_mask, 0.0, 5.0)

            # 3b. Re-evaluate V(s) with the CURRENT learner critic directly on GPU-resident tensors + precomputed edges
            #     (single D2H copy at the end; zero pageable H2D copies, zero redundant pairwise kernels!).
            agent.eval()
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(use_amp and device.type == "cuda")):
                flat_n = B_TRAJ * T
                ego_f = g_ego_all.reshape(flat_n, 2, EGO_GRID_C, EGO_GRID_SZ, EGO_GRID_SZ)
                ent_f = g_ent_k.reshape(flat_n, 2, K_batch, d_ent)
                em_f = g_em_k.reshape(flat_n, 2, K_batch)
                g_f = g_gv_all.reshape(flat_n, 2, D_GLOB)
                ed0_f = g_edges_all[:, :, 0].reshape(flat_n, K_batch, K_batch, 44) if g_edges_all is not None else None
                ve_gpu = torch.empty((flat_n,), device=device, dtype=torch.float32)
                vi_gpu = torch.empty((flat_n,), device=device, dtype=torch.float32)
                for s0 in range(0, flat_n, 1024):
                    s1 = min(s0 + 1024, flat_n)
                    ve_c, vi_c = agent.critic_values(
                        ego_f[s0:s1].float(),
                        ent_f[s0:s1].float(),
                        em_f[s0:s1],
                        g_f[s0:s1].float(),
                        precomputed_edges0=(ed0_f[s0:s1] if ed0_f is not None else None),
                    )
                    ve_gpu[s0:s1] = ve_c.float()
                    vi_gpu[s0:s1] = vi_c.float()
                v_ext_buf = ve_gpu.view(B_TRAJ, T).T.cpu().numpy()
                v_int_buf = vi_gpu.view(B_TRAJ, T).T.cpu().numpy()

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
                        final_v_ext_buf[tk, b_i] = float(f_ve_np[k_i])
                        final_v_int_buf[tk, b_i] = float(f_vi_np[k_i])

            dt_ref = float(p_cfg.get("dt_ref", 0.65))
            adv_ext, ret_ext = compute_gae_vec_exact(
                r_ext_buf, v_ext_buf, last_ve_np, terminated_buf, truncated_buf, final_v_ext_buf,
                gamma=float(p_cfg.get("gamma", 0.995)),
                lam=float(p_cfg.get("gae_lambda_ext", p_cfg.get("gae_lambda", 0.95))),
                dt_used=dt_used_buf, dt_ref=dt_ref,
            )
            int_term = terminated_buf if episodic_int else np.zeros_like(terminated_buf)
            int_trunc = truncated_buf if episodic_int else np.zeros_like(truncated_buf)
            adv_int, ret_int = compute_gae_vec_exact(
                r_int_buf, v_int_buf, last_vi_np, int_term, int_trunc, final_v_int_buf,
                gamma=float(p_cfg.get("gamma_int", 0.99)), lam=float(p_cfg.get("gae_lambda", 0.95)),
                dt_used=dt_used_buf, dt_ref=dt_ref,
            )

            def _ev(y_pred: np.ndarray, y_true: np.ndarray) -> float:
                var_y = float(np.var(y_true))
                if var_y < 1e-8:
                    return 0.0
                return float(np.clip(1.0 - float(np.var(y_true - y_pred)) / var_y, -1.0, 1.0))

            ev_ext = _ev(v_ext_buf, ret_ext)
            ev_int = _ev(v_int_buf, ret_int)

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
            rint_nz = float(np.mean(r_int_buf > 1e-5))
            int_dead_trajs = int(np.sum(r_int_buf.sum(axis=0) < 1e-5))
            pos_ext_trajs = int(np.sum(np.any(r_ext_buf > 1e-4, axis=0)))
            for b, item in enumerate(collected):
                sc_b = traj_scenes[b]
                if not sc_b:
                    continue
                cs_b = cs_buf[:, b]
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
                _acc_scene(sc_b, "falls", float(item.get("falls", 0)))
                _acc_scene(sc_b, "incap", float(item.get("incap", 0)))
                _acc_scene(sc_b, "cdmask", float(item.get("cdmask", 0)))
                _acc_scene(sc_b, "dt_sum", float(dt_used_buf[:, b].sum()))
                _acc_scene(sc_b, "beta_sum", float(betas_b[b]))

            # 5. Chunked Recurrent BPTT PPO update on Learner GPU (zero-copy slot-major chunk views!)
            agent.train()

            def to_chunks_bt(arr: np.ndarray) -> np.ndarray:
                # Convert (T, B_TRAJ) -> (B_TRAJ, n_chunks_t, chunk_len) -> (N_chunks, chunk_len) matching slot-major GPU views!
                return arr.T.reshape(N_chunks, chunk_len)

            c_ego = g_ego_all.view(N_chunks, chunk_len, 2, EGO_GRID_C, EGO_GRID_SZ, EGO_GRID_SZ)
            c_ent = g_ent_k.view(N_chunks, chunk_len, 2, K_batch, d_ent)
            c_em = g_em_k.view(N_chunks, chunk_len, 2, K_batch)
            c_g = g_gv_all.view(N_chunks, chunk_len, 2, D_GLOB)
            c_am = g_am_all.view(N_chunks, chunk_len, 2, MAX_ACTIONS)
            c_h0 = g_h0_all.view(N_chunks, 2, agent.hidden_dim)
            c_rst = g_rst_all.view(N_chunks, chunk_len)
            c_act = g_act_all.view(N_chunks, chunk_len, 2)
            c_old_lp = g_old_lp_all.view(N_chunks, chunk_len, 2)
            c_edges = g_edges_all.view(N_chunks, chunk_len, 2, K_batch, K_batch, 44) if g_edges_all is not None else None
            c_adv = torch.as_tensor(to_chunks_bt(adv_comb), device=device)
            c_ret_e = torch.as_tensor(to_chunks_bt(ret_ext), device=device)
            c_ret_i = torch.as_tensor(to_chunks_bt(ret_int), device=device)
            c_ec = torch.as_tensor(np.repeat(ent_coefs_b, n_chunks_t), device=device, dtype=torch.float32)

            batch_chunks = min(int(p_cfg.get("batch_chunks", 64)), N_chunks)
            ppo_epochs = int(p_cfg.get("ppo_epochs", 4))
            clip_eps = float(p_cfg.get("clip_eps", 0.2))
            target_kl = float(p_cfg.get("target_kl", 0.025))

            # Decoupled PPO: compute pi_prox once using precomputed edges & trimmed K_batch (single GPU->CPU sync!)
            c_prox_lp = torch.empty_like(c_old_lp)
            kl_lag_num_t = torch.zeros((), device=device, dtype=torch.float64)
            kl_lag_den_t = torch.zeros((), device=device, dtype=torch.float64)
            dec_cnt = 0.0
            agent.eval()
            with torch.no_grad():
                for p0 in range(0, N_chunks, batch_chunks):
                    p1 = min(p0 + batch_chunks, N_chunks)
                    Bp = p1 - p0
                    p_edges = (
                        c_edges[p0:p1].transpose(1, 2).reshape(Bp * 2, chunk_len, K_batch, K_batch, 44)
                        if c_edges is not None
                        else None
                    )
                    with torch.amp.autocast("cuda", enabled=(use_amp and device.type == "cuda"), dtype=amp_dtype):
                        lg_p, _, _ = agent.actor.forward_seq(
                            c_ego[p0:p1].transpose(1, 2).reshape(Bp * 2, chunk_len, EGO_GRID_C, EGO_GRID_SZ, EGO_GRID_SZ).float(),
                            c_ent[p0:p1].transpose(1, 2).reshape(Bp * 2, chunk_len, K_batch, d_ent).float(),
                            c_em[p0:p1].transpose(1, 2).reshape(Bp * 2, chunk_len, K_batch),
                            c_g[p0:p1].transpose(1, 2).reshape(Bp * 2, chunk_len, D_GLOB).float(),
                            c_h0[p0:p1].reshape(1, Bp * 2, agent.hidden_dim),
                            resets=c_rst[p0:p1].unsqueeze(1).expand(Bp, 2, chunk_len).reshape(Bp * 2, chunk_len),
                            precomputed_edges=p_edges,
                        )
                    am_p = c_am[p0:p1].transpose(1, 2).reshape(Bp * 2, chunk_len, MAX_ACTIONS).clone()
                    am_p[..., MAX_ENT * 3] |= ~am_p.any(dim=-1)
                    dist_p = torch.distributions.Categorical(logits=lg_p.float().masked_fill(~am_p, -1e9))
                    lp_p = dist_p.log_prob(c_act[p0:p1].transpose(1, 2).reshape(Bp * 2, chunk_len))
                    c_prox_lp[p0:p1] = lp_p.reshape(Bp, 2, chunk_len).transpose(1, 2)
                    dm_p = (am_p.sum(dim=-1) > 1).float()
                    old_p = c_old_lp[p0:p1].transpose(1, 2).reshape(Bp * 2, chunk_len).float()
                    lr_p = (lp_p - old_p).clamp(-20.0, 20.0)
                    kl_lag_num_t += (((torch.exp(lr_p) - 1.0) - lr_p) * dm_p).sum(dtype=torch.float64)
                    kl_lag_den_t += dm_p.sum(dtype=torch.float64)
                    dec_cnt += float(dm_p.numel())
            kl_lag_num = float(kl_lag_num_t.item())
            kl_lag_den = float(kl_lag_den_t.item())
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

                    mb_ego = c_ego[mb].transpose(1, 2).reshape(B * 2, chunk_len, EGO_GRID_C, EGO_GRID_SZ, EGO_GRID_SZ).float()
                    mb_ent = c_ent[mb].transpose(1, 2).reshape(B * 2, chunk_len, K_batch, d_ent).float()
                    mb_em = c_em[mb].transpose(1, 2).reshape(B * 2, chunk_len, K_batch)
                    mb_g = c_g[mb].transpose(1, 2).reshape(B * 2, chunk_len, D_GLOB).float()
                    mb_am = c_am[mb].transpose(1, 2).reshape(B * 2, chunk_len, MAX_ACTIONS)
                    mb_h0 = c_h0[mb].reshape(1, B * 2, agent.hidden_dim)
                    mb_rst = c_rst[mb].unsqueeze(1).expand(B, 2, chunk_len).reshape(B * 2, chunk_len)
                    mb_act = c_act[mb].transpose(1, 2).reshape(B * 2, chunk_len)
                    mb_old_lp = c_old_lp[mb].transpose(1, 2).reshape(B * 2, chunk_len)
                    mb_adv = c_adv[mb].unsqueeze(1).expand(B, 2, chunk_len).reshape(B * 2, chunk_len)
                    mb_edges = (
                        c_edges[mb].transpose(1, 2).reshape(B * 2, chunk_len, K_batch, K_batch, 44)
                        if c_edges is not None
                        else None
                    )

                    cr_ego0 = c_ego[mb, :, 0].reshape(BL, EGO_GRID_C, EGO_GRID_SZ, EGO_GRID_SZ).float()
                    cr_ego1 = c_ego[mb, :, 1].reshape(BL, EGO_GRID_C, EGO_GRID_SZ, EGO_GRID_SZ).float()
                    cr_ent0 = c_ent[mb, :, 0].reshape(BL, K_batch, d_ent).float()
                    cr_em0 = c_em[mb, :, 0].reshape(BL, K_batch)
                    cr_g0 = c_g[mb, :, 0].reshape(BL, D_GLOB).float()
                    cr_g1 = c_g[mb, :, 1].reshape(BL, D_GLOB).float()
                    cr_edges0 = (
                        c_edges[mb, :, 0].reshape(BL, K_batch, K_batch, 44)
                        if c_edges is not None
                        else None
                    )

                    with torch.amp.autocast("cuda", enabled=(use_amp and device.type == "cuda"), dtype=amp_dtype):
                        logits, _, _ = agent.actor.forward_seq(
                            mb_ego, mb_ent, mb_em, mb_g, mb_h0, resets=mb_rst, precomputed_edges=mb_edges
                        )
                        ve_pred, vi_pred = agent.critic(
                            cr_ego0, cr_ego1, cr_ent0, cr_em0, cr_g0, cr_g1, precomputed_edges=cr_edges0
                        )

                    # Exact FP32 masking, Categorical, log_prob, entropy, KL, and PPO/VF losses (zero bf16 quantization or fp16 overflow!)
                    safe_am = mb_am.clone()
                    safe_am[..., MAX_ENT * 3] |= ~safe_am.any(dim=-1)
                    logits_f = logits.float().masked_fill(~safe_am, -1e9)
                    dist = torch.distributions.Categorical(logits=logits_f)
                    new_lp = dist.log_prob(mb_act)
                    dec_mask = (safe_am.sum(dim=-1) > 1).float()
                    dec_denom = dec_mask.sum().clamp_min(1.0)
                    ent_step_bonus, ent_step = compute_hierarchical_entropy(logits.float(), safe_am)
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

                    # Single batched GPU->CPU scalar readback per minibatch (instead of 8 blocking .item() stalls!)
                    w_mean_t = (behav_w * dec_mask).sum() / dec_denom
                    gn_t = gnorm if isinstance(gnorm, torch.Tensor) else torch.tensor(float(gnorm), device=device)
                    s_vals = torch.stack([
                        pg_loss.detach(), vf_loss.detach(), ent_val.detach(),
                        approx_kl.detach(), clip_frac.detach(), gn_t.detach().float(), w_mean_t.detach(),
                    ]).cpu().tolist()
                    pg_l.append(s_vals[0])
                    vf_l.append(s_vals[1])
                    ent_m.append(s_vals[2])
                    kl_m.append(s_vals[3])
                    clip_m.append(s_vals[4])
                    gn_m.append(s_vals[5])
                    w_m.append(s_vals[6])
                    if target_kl > 0 and s_vals[3] > 1.5 * target_kl:
                        early_stop = True
                        break
                if early_stop:
                    break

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
                    "ego_grid": pin_ego_np.swapaxes(0, 1).copy(),
                    "entities": pin_ent_np.swapaxes(0, 1).copy(),
                    "entity_mask": pin_em_np.swapaxes(0, 1).copy(),
                    "globals_vec": pin_g_np.swapaxes(0, 1).copy(),
                    "action_mask": pin_am_np.swapaxes(0, 1).copy(),
                    "curiosity_state": cs_buf.astype(np.float16).copy(),
                    "actions": pin_act_np.swapaxes(0, 1).astype(np.uint16).copy(),
                    "r_ext": r_ext_buf.copy(),
                    "r_int": r_int_buf.astype(np.float16).copy(),
                    "terminated": terminated_buf.copy(),
                    "truncated": truncated_buf.copy(),
                }
                archive_pool.submit(_save_archive_atomic, shard_path, payload)

            cs_flat = cs_buf.reshape(-1, NATIVE_CURIOSITY_DIM)
            held_pct = 100.0 * float(np.mean(np.any(pin_g_np[..., 29] > 0.5, axis=-1)))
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
                "r_int": round(float(r_int_buf.mean()), 4),
                "k_batch": int(K_batch),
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

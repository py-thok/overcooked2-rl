"""v4 Zero-Barrier Asynchronous Actor-Learner Pool (Sample-Factory / Async-PPO Architecture).

Eliminates BOTH synchronous bottlenecks measured on a100:
  1. Zero cross-worker reset / crash barrier: when 1 Unity env resets (6.3s) or respawns from rc=-11 (25s),
     the remaining 31 envs keep stepping at 100% full speed!
  2. Zero max(E) variable-dt straggler barrier: fast INTERACT steps (0.12s = ~10ms wall) immediately get their
     next GPU action via a dedicated coalescing GPU Inference Server without waiting for slow 1.0s walks!
  3. Zero Python GIL & Zero observation pickling: `num_proc_shards` OS processes (each running 4 independent
     per-env threads) write observations directly into a single pre-allocated SharedMemory trajectory ring buffer
     (`N_SLOTS` chunks of length `T`).
  4. Dual-GPU aware: runs GPU Inference Server on `infer_device` (auto `cuda:1` when 2 GPUs exist, else `cuda:0`
     dedicated stream) with `bf16` dynamic micro-batching (1..16 envs per forward pass, <1ms on A100!).
"""
from __future__ import annotations

from collections import deque
import mmap
import multiprocessing as mp
from multiprocessing.connection import wait as mp_wait
import os
import queue
import random
import tempfile
import threading
import time
import traceback
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from oc2_rl.real_native.native_env import (
    MVP_4_SCENES,
    DynamicPortPool,
    OC2NativeRealEnv,
    _read_rss_mb,
)
from oc2_rl.real_native.native_obs import (
    D_ENT,
    D_GLOB,
    EGO_GRID_C,
    EGO_GRID_SZ,
    MAX_ACTIONS,
    MAX_ENT,
    NATIVE_CURIOSITY_DIM,
    NUM_ENTITY_SKILLS,
    NativeObsV4,
    ent_dim_for_version,
)

MAX_TRUNCS_PER_CHUNK = 4
_INFER_GRAPH_BUCKETS = (8, 16, 24, 32, 48)


class _CudaGraphActorRunner:
    """Fixed-bucket CUDA Graph runner for Actor-only async inference (eliminates Python/CUDA launch overhead)."""

    def __init__(
        self,
        infer_agent: torch.nn.Module,
        device: torch.device,
        stream: torch.cuda.Stream,
        hidden_dim: int,
        use_amp: bool,
        amp_dtype: torch.dtype,
        buckets: Sequence[int] = _INFER_GRAPH_BUCKETS,
        d_ent: int = D_ENT,
    ):
        self.device = device
        self.stream = stream
        self.hidden_dim = int(hidden_dim)
        self.d_ent = int(d_ent)
        self.buckets = tuple(sorted(set(int(b) for b in buckets if int(b) > 0)))
        self.max_b = self.buckets[-1]
        self._wait_idx = MAX_ENT * NUM_ENTITY_SKILLS

        # Single shared pinned CPU staging buffers (fp16 obs directly from SHM -> zero CPU fp32 cast!)
        self.ego_pin = torch.zeros((self.max_b, 2, EGO_GRID_C, EGO_GRID_SZ, EGO_GRID_SZ), dtype=torch.float16, pin_memory=True)
        self.ent_pin = torch.zeros((self.max_b, 2, MAX_ENT, self.d_ent), dtype=torch.float16, pin_memory=True)
        self.em_pin = torch.zeros((self.max_b, 2, MAX_ENT), dtype=torch.bool, pin_memory=True)
        self.gv_pin = torch.zeros((self.max_b, 2, D_GLOB), dtype=torch.float16, pin_memory=True)
        self.am_pin = torch.zeros((self.max_b, 2, MAX_ACTIONS), dtype=torch.bool, pin_memory=True)
        self.h_pin = torch.zeros((self.max_b, 2, self.hidden_dim), dtype=torch.float32, pin_memory=True)
        self.em_pin[:, :, 0] = True
        self.am_pin[:, :, self._wait_idx] = True

        self.ego_np = self.ego_pin.numpy()
        self.ent_np = self.ent_pin.numpy()
        self.em_np = self.em_pin.numpy()
        self.gv_np = self.gv_pin.numpy()
        self.am_np = self.am_pin.numpy()
        self.h_np = self.h_pin.numpy()

        # Pre-capture one static CUDA Graph per bucket size on `stream`
        self._graphs: Dict[int, Dict[str, Any]] = {}
        with torch.cuda.stream(stream), torch.no_grad():
            for K in self.buckets:
                ego_g = torch.zeros((K * 2, EGO_GRID_C, EGO_GRID_SZ, EGO_GRID_SZ), device=device, dtype=torch.float16)
                ent_g = torch.zeros((K * 2, MAX_ENT, self.d_ent), device=device, dtype=torch.float16)
                em_g = torch.zeros((K * 2, MAX_ENT), device=device, dtype=torch.bool)
                em_g[:, 0] = True
                gv_g = torch.zeros((K * 2, D_GLOB), device=device, dtype=torch.float16)
                am_g = torch.zeros((K * 2, MAX_ACTIONS), device=device, dtype=torch.bool)
                am_g[:, self._wait_idx] = True
                h_g = torch.zeros((1, K * 2, self.hidden_dim), device=device, dtype=torch.float32)

                def _run_step() -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
                    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                        return infer_agent.act_actor_only(
                            ego_g.float(), ent_g.float(), em_g, gv_g.float(), am_g, h_g, deterministic=False
                        )

                for _ in range(3):
                    _run_step()
                stream.synchronize()

                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, stream=stream):
                    acts_out, logp_out, h_out = _run_step()
                stream.synchronize()

                self._graphs[K] = {
                    "graph": g,
                    "ego": ego_g,
                    "ent": ent_g,
                    "em": em_g,
                    "gv": gv_g,
                    "am": am_g,
                    "h": h_g,
                    "acts": acts_out,
                    "logp": logp_out,
                    "h_out": h_out,
                }

    def run(self, B: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Replay smallest bucket >= B (caller already populated `*_np[:B]`) under infer_lock."""
        K = self.max_b
        for bk in self.buckets:
            if bk >= B:
                K = bk
                break
        if B < K:
            self.em_np[B:K, :, 0] = True
            self.am_np[B:K, :, self._wait_idx] = True

        slot = self._graphs[K]
        with torch.cuda.stream(self.stream), torch.no_grad():
            slot["ego"].copy_(self.ego_pin[:K].reshape(K * 2, EGO_GRID_C, EGO_GRID_SZ, EGO_GRID_SZ), non_blocking=True)
            slot["ent"].copy_(self.ent_pin[:K].reshape(K * 2, MAX_ENT, self.d_ent), non_blocking=True)
            slot["em"].copy_(self.em_pin[:K].reshape(K * 2, MAX_ENT), non_blocking=True)
            slot["gv"].copy_(self.gv_pin[:K].reshape(K * 2, D_GLOB), non_blocking=True)
            slot["am"].copy_(self.am_pin[:K].reshape(K * 2, MAX_ACTIONS), non_blocking=True)
            slot["h"].copy_(self.h_pin[:K].reshape(1, K * 2, self.hidden_dim), non_blocking=True)
            slot["graph"].replay()
            n2 = B * 2
            acts_cpu = slot["acts"][:n2].cpu()
            logp_cpu = slot["logp"][:n2].cpu()
            hout_cpu = slot["h_out"][0, :n2].float().cpu()
        return (
            acts_cpu.numpy().reshape(B, 2),
            logp_cpu.numpy().reshape(B, 2),
            hout_cpu.numpy().reshape(B, 2, self.hidden_dim),
        )


def async_traj_shm_layout(
    n_slots: int,
    T: int,
    hidden_dim: int,
    d_ent: int = D_ENT,
) -> Tuple[int, Dict[str, Tuple[int, Tuple[int, ...], Any]]]:
    """8-byte-aligned mmap ring-buffer layout for `n_slots` independent length-T trajectories.

    Large observation tensors use float16 (~182 MB for 80x64 slots, 2x higher memory bandwidth);
    scalars, rewards, logps, values, curiosity & GRU states remain exact float32.
    """
    de = int(d_ent)
    specs = [
        ("ego_grid", (n_slots, T, 2, EGO_GRID_C, EGO_GRID_SZ, EGO_GRID_SZ), np.float16),
        ("entities", (n_slots, T, 2, MAX_ENT, de), np.float16),
        ("entity_mask", (n_slots, T, 2, MAX_ENT), np.bool_),
        ("globals_vec", (n_slots, T, 2, D_GLOB), np.float16),
        ("action_mask", (n_slots, T, 2, MAX_ACTIONS), np.bool_),
        ("curiosity_state", (n_slots, T, NATIVE_CURIOSITY_DIM), np.float32),
        ("term_curiosity", (n_slots, T, NATIVE_CURIOSITY_DIM), np.float32),
        ("h_in", (n_slots, T, 2, hidden_dim), np.float32),
        ("resets", (n_slots, T), np.float32),
        ("actions", (n_slots, T, 2), np.int64),
        ("logp", (n_slots, T, 2), np.float32),
        ("v_ext", (n_slots, T), np.float32),
        ("v_int", (n_slots, T), np.float32),
        ("r_ext", (n_slots, T), np.float32),
        ("terminated", (n_slots, T), np.bool_),
        ("truncated", (n_slots, T), np.bool_),
        ("dt_used", (n_slots, T), np.float32),
        ("ops", (n_slots, T, 2), np.int8),
        ("changed", (n_slots, T, 2), np.float32),
        # Bootstrap obs after step T-1 (used for last_val & seeding step-0 if done[T-1])
        ("last_ego_grid", (n_slots, 2, EGO_GRID_C, EGO_GRID_SZ, EGO_GRID_SZ), np.float16),
        ("last_entities", (n_slots, 2, MAX_ENT, de), np.float16),
        ("last_entity_mask", (n_slots, 2, MAX_ENT), np.bool_),
        ("last_globals_vec", (n_slots, 2, D_GLOB), np.float16),
        ("last_curiosity", (n_slots, NATIVE_CURIOSITY_DIM), np.float32),
        # Pre-reset terminal obs for up to MAX_TRUNCS_PER_CHUNK truncated steps inside this chunk
        ("trunc_t", (n_slots, MAX_TRUNCS_PER_CHUNK), np.int16),
        ("trunc_count", (n_slots,), np.int16),
        ("final_ego_grid", (n_slots, MAX_TRUNCS_PER_CHUNK, 2, EGO_GRID_C, EGO_GRID_SZ, EGO_GRID_SZ), np.float16),
        ("final_entities", (n_slots, MAX_TRUNCS_PER_CHUNK, 2, MAX_ENT, de), np.float16),
        ("final_entity_mask", (n_slots, MAX_TRUNCS_PER_CHUNK, 2, MAX_ENT), np.bool_),
        ("final_globals_vec", (n_slots, MAX_TRUNCS_PER_CHUNK, 2, D_GLOB), np.float16),
    ]
    layout: Dict[str, Tuple[int, Tuple[int, ...], Any]] = {}
    off = 0
    for name, shape, dtype in specs:
        off = (off + 7) & ~7
        nbytes = int(np.prod(shape)) * np.dtype(dtype).itemsize
        layout[name] = (off, shape, dtype)
        off += nbytes
    return max(off, 64), layout


def attach_async_shm_views(
    buf: Any, layout: Dict[str, Tuple[int, Tuple[int, ...], Any]]
) -> Dict[str, np.ndarray]:
    return {name: np.ndarray(shape, dtype=dtype, buffer=buf, offset=off) for name, (off, shape, dtype) in layout.items()}


def _async_shard_main(
    conn,
    ring_path: str,
    n_slots: int,
    T: int,
    hidden_dim: int,
    s0: int,
    s1: int,
    shard_idx: int,
    init_slots: List[int],
    init_scenes: List[str],
    env_kwargs: Dict[str, Any],
    global_boot_sem: Any = None,
) -> None:
    """OS process hosting `local_n = s1 - s0` COMPLETELY INDEPENDENT Unity env threads (ZERO cross-env barrier!)."""
    d_ent = ent_dim_for_version(str(env_kwargs.get("obs_version", "v413")))
    nbytes, layout = async_traj_shm_layout(n_slots, T, hidden_dim, d_ent=d_ent)
    ring_f = open(ring_path, "r+b")
    ring_mm = mmap.mmap(ring_f.fileno(), nbytes)
    views = attach_async_shm_views(ring_mm, layout)
    local_n = s1 - s0

    port_pool = DynamicPortPool(port_min=env_kwargs["port_min"], port_max=env_kwargs["port_max"])
    send_lock = threading.Lock()
    stop_evt = threading.Event()
    boot_sem = global_boot_sem if global_boot_sem is not None else threading.Semaphore(2)

    # Per-local-env response mailboxes (each thread wakes independently as soon as GPU replies!)
    infer_events = [threading.Event() for _ in range(local_n)]
    infer_results: List[Optional[Tuple[int, int, int]]] = [None] * local_n  # (a0, a1, pol_ver)
    slot_events = [threading.Event() for _ in range(local_n)]
    next_slots: List[int] = [-1] * local_n

    # Live PLR scene weights updated asynchronously from parent.
    # NOTE: held in a mutable 1-element holder. v4.0-v4.3 rebound `cur_probs` inside `_reader_loop`, which only
    # created a LOCAL variable -> actors never saw any PLR weights and sampled unlocked scenes UNIFORMLY.
    scene_lock = threading.Lock()
    cur_scenes: List[str] = list(env_kwargs["scenes"])
    cur_probs_box: List[Optional[np.ndarray]] = [None]

    def _sample_scene(rng: random.Random) -> str:
        with scene_lock:
            sc_list = list(cur_scenes)
            probs = cur_probs_box[0]
        if probs is None or len(probs) != len(sc_list):
            return rng.choice(sc_list)
        r = rng.random()
        acc = 0.0
        for sc, p in zip(sc_list, probs):
            acc += float(p)
            if r <= acc:
                return sc
        return sc_list[-1]

    def _write_step_obs(slot: int, t: int, pair: List[NativeObsV4]) -> None:
        for p in range(2):
            views["ego_grid"][slot, t, p] = pair[p].ego_grid
            views["entities"][slot, t, p] = pair[p].entities
            views["entity_mask"][slot, t, p] = pair[p].entity_mask
            views["globals_vec"][slot, t, p] = pair[p].globals_vec
            views["action_mask"][slot, t, p] = pair[p].action_mask
        views["curiosity_state"][slot, t] = pair[0].curiosity_state

    def _write_last_obs(slot: int, pair: List[NativeObsV4]) -> None:
        for p in range(2):
            views["last_ego_grid"][slot, p] = pair[p].ego_grid
            views["last_entities"][slot, p] = pair[p].entities
            views["last_entity_mask"][slot, p] = pair[p].entity_mask
            views["last_globals_vec"][slot, p] = pair[p].globals_vec
        views["last_curiosity"][slot] = pair[0].curiosity_state

    def _write_final_obs(slot: int, k: int, t: int, pair: List[NativeObsV4]) -> None:
        views["trunc_t"][slot, k] = t
        for p in range(2):
            views["final_ego_grid"][slot, k, p] = pair[p].ego_grid
            views["final_entities"][slot, k, p] = pair[p].entities
            views["final_entity_mask"][slot, k, p] = pair[p].entity_mask
            views["final_globals_vec"][slot, k, p] = pair[p].globals_vec

    # Shared list of env handles so reader thread / shutdown can inspect RSS and cleanly close
    envs: List[Optional[OC2NativeRealEnv]] = [None] * local_n
    env_rss_mb: List[float] = [0.0] * local_n

    def _reader_loop() -> None:
        """Demultiplexes parent messages (ACT, NEXT_SLOT, SCENE_PROBS, STOP) to individual env threads."""
        try:
            while not stop_evt.is_set():
                if not conn.poll(0.05):
                    continue
                msg = conn.recv()
                tag = msg[0]
                if tag == "ACT":
                    # ("ACT", loc_i, a0, a1, pol_ver)
                    _, li, a0, a1, pv = msg
                    infer_results[li] = (int(a0), int(a1), int(pv))
                    infer_events[li].set()
                elif tag == "ACT_BATCH":
                    # ("ACT_BATCH", [(li, a0, a1, pv), ...])
                    for li, a0, a1, pv in msg[1]:
                        infer_results[li] = (int(a0), int(a1), int(pv))
                        infer_events[li].set()
                elif tag == "SLOT":
                    _, li, new_slot = msg
                    next_slots[li] = int(new_slot)
                    slot_events[li].set()
                elif tag == "PROBS":
                    with scene_lock:
                        cur_scenes[:] = msg[1]
                        cur_probs_box[0] = np.asarray(msg[2], dtype=np.float64) if msg[2] is not None else None
                elif tag == "STOP":
                    stop_evt.set()
                    for e in envs:
                        if e is not None:
                            e._closing = True
                    for ev in infer_events:
                        ev.set()
                    for ev in slot_events:
                        ev.set()
                    break
        except (EOFError, OSError):
            stop_evt.set()
            for e in envs:
                if e is not None:
                    e._closing = True
            for ev in infer_events:
                ev.set()
            for ev in slot_events:
                ev.set()

    def _env_loop(loc_i: int) -> None:
        g_i = s0 + loc_i
        rng = random.Random(int(env_kwargs["seed"]) + g_i * 131 + 17)
        max_steps = int(env_kwargs["max_steps"])
        max_rss = float(env_kwargs["max_rss_mb"])
        total_envs = int(env_kwargs["total_envs"])
        rss_cap = max_rss * (0.86 + 0.24 * (g_i / max(total_envs - 1, 1))) if max_rss > 0 else 0.0
        env = OC2NativeRealEnv(
            game_dir=env_kwargs["game_dir"],
            port=env_kwargs["port_min"] + loc_i,
            port_pool=port_pool,
            scenes=env_kwargs["scenes"],
            max_skill_dt=env_kwargs["max_skill_dt"],
            skill_timescale=env_kwargs["skill_timescale"],
            max_steps=max_steps,
            d4_augment=env_kwargs["d4_augment"],
            max_rss_mb=rss_cap,
            cpu_core=None,
            fake_nprocs=env_kwargs["fake_nprocs"],
            first_ep_max_steps=max_steps,  # No artificial stagger needed in async mode!
            ep_jitter_steps=16,
            seed=int(env_kwargs["seed"]) + g_i * 97,
            boot_sem=boot_sem,
            obs_version=str(env_kwargs.get("obs_version", "v413")),
            sk_augment=bool(env_kwargs.get("sk_augment", False)),
        )
        envs[loc_i] = env

        # Paced cold boot (env.reset itself acquires global cross-shard boot_sem whenever spawning!)
        time.sleep(0.08 * (shard_idx % 8) + 0.08 * loc_i)
        episodes_per_scene = max(1, int(env_kwargs.get("episodes_per_scene", 1)))
        cur_assigned_scene = str(init_scenes[loc_i])
        eps_on_scene = 1
        obs_pair = None
        _gstop = os.environ.get("OC2_GLOBAL_STOP_FILE", "/tmp/oc2_stop_all")
        while not stop_evt.is_set() and not (_gstop and os.path.exists(_gstop)):
            try:
                obs_pair = env.reset(scene=cur_assigned_scene)
                break
            except Exception as e:
                if stop_evt.is_set() or (_gstop and os.path.exists(_gstop)):
                    break
                print(f"[AsyncShard {shard_idx} env={g_i}] initial boot retry after error: {e}", flush=True)
                time.sleep(2.0)
        if stop_evt.is_set() or obs_pair is None:
            try:
                env.close()
            except Exception:
                pass
            return

        if env._proc is not None:
            env_rss_mb[loc_i] = _read_rss_mb(env._proc.pid)

        # Notify parent that this env is booted & ready (carries initial step-0 curiosity state!)
        with send_lock:
            conn.send(("BOOTED", loc_i, g_i, obs_pair[0].curiosity_state.copy()))

        cur_slot = init_slots[loc_i]
        prev_done = False

        while not stop_evt.is_set():
            views["trunc_count"][cur_slot] = 0
            ep_records: List[Tuple[str, float, int]] = []
            min_pol_ver = 1 << 30
            max_pol_ver = -1
            chunk_scene_counts: Dict[str, int] = {}
            chunk_stalled = 0
            chunk_moving = 0
            chunk_falls = 0
            chunk_incap = 0
            chunk_cdmask = 0
            t_chunk0 = time.monotonic()

            for t in range(T):
                if stop_evt.is_set():
                    return
                _write_step_obs(cur_slot, t, obs_pair)
                views["resets"][cur_slot, t] = 1.0 if prev_done else 0.0

                infer_events[loc_i].clear()
                with send_lock:
                    if stop_evt.is_set():
                        return
                    conn.send(("INFER", loc_i, g_i, cur_slot, t, prev_done))

                infer_events[loc_i].wait()
                if stop_evt.is_set():
                    return
                res = infer_results[loc_i]
                assert res is not None
                a0, a1, pol_ver = res
                if pol_ver < min_pol_ver:
                    min_pol_ver = pol_ver
                if pol_ver > max_pol_ver:
                    max_pol_ver = pol_ver

                # Step this Unity instance COMPLETELY INDEPENDENTLY of all other 31 envs!
                try:
                    next_obs, r, term, trunc, info = env.step((a0, a1))
                    dt_u = float(info["dt_used"])
                    op0, op1 = info["ops"]
                    ch0, ch1 = info["changed"]
                    ep_sc = float(info["score"])
                    ep_del = int(info["deliveries"])
                    ep_scene = str(info["scene"])
                    for st_s in info.get("skill_statuses") or ():
                        if st_s == "stalled":
                            chunk_stalled += 1
                        elif st_s == "moving":
                            chunk_moving += 1
                    if info.get("fell"):
                        chunk_falls += 1
                    if any(info.get("incap") or ()):
                        chunk_incap += 1
                    chunk_cdmask += float(info.get("stall_masked_frac", 0.0))
                    if ep_scene:
                        chunk_scene_counts[ep_scene] = chunk_scene_counts.get(ep_scene, 0) + 1
                    is_err = False
                except Exception as e:
                    prev_obs = env._last_obs or obs_pair
                    next_obs = prev_obs
                    r = 0.0
                    term = False
                    trunc = True
                    dt_u = 0.0
                    op0, op1 = 0, 0
                    ch0, ch1 = 0.0, 0.0
                    ep_sc = env._prev_score
                    ep_del = 0
                    ep_scene = env._current_scene or ""
                    is_err = True
                    print(f"[AsyncShard {shard_idx} env={g_i} port={env.port}] step error -> recovering solo: {e}", flush=True)

                views["r_ext"][cur_slot, t] = float(r)
                views["terminated"][cur_slot, t] = bool(term)
                views["truncated"][cur_slot, t] = bool(trunc)
                views["term_curiosity"][cur_slot, t] = next_obs[0].curiosity_state
                views["dt_used"][cur_slot, t] = dt_u
                views["ops"][cur_slot, t, 0] = int(op0)
                views["ops"][cur_slot, t, 1] = int(op1)
                views["changed"][cur_slot, t, 0] = float(ch0)
                views["changed"][cur_slot, t, 1] = float(ch1)

                if term or trunc:
                    if trunc:
                        k = int(views["trunc_count"][cur_slot])
                        if k < MAX_TRUNCS_PER_CHUNK:
                            _write_final_obs(cur_slot, k, t, next_obs)
                            views["trunc_count"][cur_slot] = k + 1
                    if not is_err:
                        ep_records.append((ep_scene, ep_sc, ep_del, int(env._step_count)))
                    if stop_evt.is_set():
                        return
                    with scene_lock:
                        still_valid = cur_assigned_scene in cur_scenes
                    if (not is_err) and still_valid and eps_on_scene < episodes_per_scene:
                        next_scene = cur_assigned_scene
                        eps_on_scene += 1
                    else:
                        next_scene = _sample_scene(rng)
                        cur_assigned_scene = next_scene
                        eps_on_scene = 1
                    while not stop_evt.is_set():
                        try:
                            obs_pair = env.reset(scene=next_scene)
                            break
                        except Exception as e:
                            print(f"[AsyncShard {shard_idx} env={g_i}] reset failed (retrying): {e}", flush=True)
                            time.sleep(2.0)
                    if stop_evt.is_set():
                        return
                    prev_done = True
                else:
                    obs_pair = next_obs
                    prev_done = False

            if stop_evt.is_set():
                return

            _write_last_obs(cur_slot, obs_pair)
            if env._proc is not None:
                env_rss_mb[loc_i] = _read_rss_mb(env._proc.pid)
            chunk_wall = time.monotonic() - t_chunk0

            # Deliver finished T-step trajectory to Learner and acquire next free slot!
            dom_scene = max(chunk_scene_counts.items(), key=lambda kv: kv[1])[0] if chunk_scene_counts else (env._current_scene or "")
            chunk_diag = (dom_scene, int(chunk_stalled), int(chunk_moving), int(chunk_falls), int(chunk_incap), float(chunk_cdmask))
            slot_events[loc_i].clear()
            with send_lock:
                if stop_evt.is_set():
                    return
                conn.send(
                    (
                        "TRAJ_READY",
                        loc_i,
                        g_i,
                        cur_slot,
                        int(min_pol_ver),
                        int(max_pol_ver),
                        ep_records,
                        float(sum(env_rss_mb)),
                        float(chunk_wall),
                        chunk_diag,
                    )
                )
            slot_events[loc_i].wait()
            if stop_evt.is_set():
                return
            cur_slot = next_slots[loc_i]
            if cur_slot < 0:
                return

    reader = threading.Thread(target=_reader_loop, daemon=True)
    reader.start()
    workers = [threading.Thread(target=_env_loop, args=(li,), daemon=True) for li in range(local_n)]
    for w in workers:
        w.start()

    # Wait until stop_evt is signaled or all workers exit
    for w in workers:
        w.join()
    stop_evt.set()
    reader.join(timeout=2.0)

    # Cleanly close all local Unity instances via TCP QUIT!
    close_threads = []
    for e in envs:
        if e is not None:
            th = threading.Thread(target=e.close, daemon=True)
            th.start()
            close_threads.append(th)
    for th in close_threads:
        th.join(timeout=6.0)

    del views
    try:
        ring_mm.close()
    except Exception:
        pass
    try:
        ring_f.close()
    except Exception:
        pass
    try:
        conn.send(("CLOSED", shard_idx))
    except Exception:
        pass
    try:
        conn.close()
    except Exception:
        pass


class AsyncNativeV4Pool:
    """Zero-Barrier Async Actor-Learner Pool with Dynamic Coalesced GPU Inference Server."""

    def __init__(
        self,
        game_dir: str,
        num_envs: int,
        rollout_steps: int,
        hidden_dim: int,
        infer_agent: torch.nn.Module,
        infer_device: torch.device,
        use_amp: bool = True,
        base_port: int = 8810,
        port_max: int = 9600,
        scenes: Sequence[str] = MVP_4_SCENES,
        init_scenes: Optional[Sequence[str]] = None,
        max_skill_dt: float = 1.0,
        skill_timescale: float = 2.0,
        max_steps: int = 360,
        d4_augment: bool = True,
        max_rss_mb: float = 1350.0,
        fake_nprocs: int = 2,
        num_proc_shards: int = 0,
        max_batch_wait_ms: float = 1.5,
        episodes_per_scene: int = 1,
        seed: int = 42,
        obs_version: str = "v413",
        sk_augment: bool = False,
    ):
        self.num_envs = int(num_envs)
        self.T = int(rollout_steps)
        self.hidden_dim = int(hidden_dim)
        self.obs_version = str(obs_version)
        self.sk_augment = bool(sk_augment)
        self.d_ent = ent_dim_for_version(self.obs_version)
        self.scenes = list(scenes)
        self.infer_agent = infer_agent
        self.infer_device = infer_device
        self.use_amp = bool(use_amp and infer_device.type == "cuda")
        self.amp_dtype = (
            torch.bfloat16
            if (self.use_amp and torch.cuda.is_bf16_supported())
            else torch.float16
        )
        self.max_batch_wait_s = float(max_batch_wait_ms) / 1000.0

        if num_proc_shards <= 0:
            num_proc_shards = max(1, min(self.num_envs, (self.num_envs + 3) // 4))
        self.num_shards = min(int(num_proc_shards), self.num_envs)

        # File-backed mmap ring buffer in /tmp (immune to Docker's 64MB /dev/shm SIGBUS limit!)
        self.n_slots = self.num_envs * 2 + 16
        nbytes, self._layout = async_traj_shm_layout(self.n_slots, self.T, self.hidden_dim, d_ent=self.d_ent)
        self._ring_path = os.path.join(
            tempfile.gettempdir(), f"oc2_async_ring_{os.getpid()}_{int(time.time() * 1000)}.bin"
        )
        self._ring_file = open(self._ring_path, "w+b")
        self._ring_file.truncate(nbytes)
        self._ring_mm = mmap.mmap(self._ring_file.fileno(), nbytes)
        self.views = attach_async_shm_views(self._ring_mm, self._layout)
        self.shm_mb = nbytes / (1024.0 * 1024.0)

        # Slot management & ready trajectory queue (single lock -> 100% deadlock-free!)
        self._slot_lock = threading.Lock()
        self._free_slots: deque[int] = deque(range(self.num_envs, self.n_slots))
        self._pending_slot_reqs: deque[Tuple[int, int]] = deque()
        self.ready_trajs: "queue.Queue[Dict[str, Any]]" = queue.Queue()
        self.booted_curiosities: Dict[int, np.ndarray] = {}
        self._booted_event = threading.Event()

        # Inference state & weight sync lock
        self._infer_lock = threading.Lock()
        self._policy_version = 0
        # Keep GRU hidden states on CPU (256*2*4 = 2KB/env): eliminates pre-forward h_in.cpu() GPU sync!
        self._h_infer_cpu = np.zeros((self.num_envs, 2, self.hidden_dim), dtype=np.float32)
        self._infer_stream = None  # Created inside _inference_server_loop AFTER torch.cuda.set_device!
        self._graph_runner: Optional[_CudaGraphActorRunner] = None
        self._server_error: Optional[BaseException] = None
        self._shard_rss_mb = [0.0] * self.num_shards
        self._infer_batches = 0
        self._infer_items = 0
        self._stop_evt = threading.Event()
        self._closed = False

        # Spawn shard processes with a shared cross-shard cold-boot semaphore (14 concurrent cold boots:
        # fast ~24s boot without StartScreen CPU starvation/Broken_unengaged, never acquired on warm resets!)
        ctx = mp.get_context("spawn")
        # Cross-shard cold-boot concurrency (override via OC2_BOOT_SEM, e.g. small side experiments sharing the host)
        self._boot_sem = ctx.Semaphore(max(1, int(os.environ.get("OC2_BOOT_SEM", "14"))))
        self._conns: List[Any] = []
        self._conn_locks: List[threading.Lock] = []
        self._procs: List[Any] = []
        self._slices: List[Tuple[int, int]] = []
        total_ports = max(self.num_envs * 2, int(port_max) - int(base_port) + 1)
        port_stride = max(4, total_ports // self.num_shards)

        init_sc_full = (
            list(init_scenes)
            if (init_scenes is not None and len(init_scenes) >= self.num_envs)
            else [self.scenes[i % len(self.scenes)] for i in range(self.num_envs)]
        )

        cursor = 0
        for s_idx in range(self.num_shards):
            rem_envs = self.num_envs - cursor
            rem_shards = self.num_shards - s_idx
            cnt = (rem_envs + rem_shards - 1) // rem_shards
            s0, s1 = cursor, cursor + cnt
            cursor = s1
            self._slices.append((s0, s1))

            p_min = int(base_port) + s_idx * port_stride
            p_max = int(port_max) if (s_idx == self.num_shards - 1) else (p_min + port_stride - 1)
            parent_conn, child_conn = ctx.Pipe(duplex=True)
            env_kw = {
                "game_dir": os.path.abspath(game_dir),
                "port_min": p_min,
                "port_max": p_max,
                "total_envs": self.num_envs,
                "scenes": self.scenes,
                "max_skill_dt": float(max_skill_dt),
                "skill_timescale": float(skill_timescale),
                "max_steps": int(max_steps),
                "d4_augment": bool(d4_augment),
                "max_rss_mb": float(max_rss_mb),
                "fake_nprocs": int(fake_nprocs),
                "episodes_per_scene": max(1, int(episodes_per_scene)),
                "seed": int(seed),
                "obs_version": self.obs_version,
                "sk_augment": self.sk_augment,
            }
            p = ctx.Process(
                target=_async_shard_main,
                args=(
                    child_conn,
                    self._ring_path,
                    self.n_slots,
                    self.T,
                    self.hidden_dim,
                    s0,
                    s1,
                    s_idx,
                    list(range(s0, s1)),
                    init_sc_full[s0:s1],
                    env_kw,
                    self._boot_sem,
                ),
                daemon=False,
            )
            p.start()
            child_conn.close()
            self._conns.append(parent_conn)
            self._conn_locks.append(threading.Lock())
            self._procs.append(p)

        self._conn_to_shard = {c: i for i, c in enumerate(self._conns)}
        self._server_thread = threading.Thread(target=self._inference_server_loop, daemon=True)
        self._server_thread.start()

    def wait_booted(self, min_ready: Optional[int] = None, timeout: float = 240.0) -> int:
        """Wait until at least `min_ready` (default: all E) envs finish cold boot."""
        target = self.num_envs if min_ready is None else int(min_ready)
        t0 = time.time()
        _gstop = os.environ.get("OC2_GLOBAL_STOP_FILE", "/tmp/oc2_stop_all")
        while time.time() - t0 < timeout:
            if self._server_error is not None:
                raise RuntimeError(f"GPU Inference Server crashed during boot: {self._server_error}") from self._server_error
            if _gstop and os.path.exists(_gstop):
                return len(self.booted_curiosities)
            if len(self.booted_curiosities) >= target:
                return len(self.booted_curiosities)
            time.sleep(0.25)
        return len(self.booted_curiosities)

    def sync_weights(self, train_agent: torch.nn.Module) -> int:
        """Copy latest Learner weights to GPU Inference Server atomically (<1ms on NVLink/CUDA).

        `load_state_dict` updates parameters in-place (`copy_()`), preserving CUDA Graph tensor addresses.
        """
        sd = {k: v.detach().to(self.infer_device, non_blocking=True) for k, v in train_agent.state_dict().items()}
        with self._infer_lock:
            if self._infer_stream is not None:
                self._infer_stream.synchronize()
            self.infer_agent.load_state_dict(sd)
            if self.infer_device.type == "cuda":
                torch.cuda.synchronize(self.infer_device)
            self._policy_version += 1
            return self._policy_version

    @property
    def policy_version(self) -> int:
        return self._policy_version

    def update_scene_probs(self, scenes: Sequence[str], probs: Optional[Sequence[float]]) -> None:
        sc_list = list(scenes)
        p_list = [float(x) for x in probs] if probs is not None else None
        for s_idx, conn in enumerate(self._conns):
            with self._conn_locks[s_idx]:
                try:
                    conn.send(("PROBS", sc_list, p_list))
                except Exception:
                    pass

    def release_slot(self, slot_id: int) -> None:
        """Return a consumed trajectory slot to the ring buffer (and wake any waiting actor atomically)."""
        wake_target: Optional[Tuple[int, int]] = None
        with self._slot_lock:
            if self._pending_slot_reqs:
                wake_target = self._pending_slot_reqs.popleft()
            else:
                self._free_slots.append(int(slot_id))
        if wake_target is not None:
            s_idx, loc_i = wake_target
            with self._conn_locks[s_idx]:
                try:
                    self._conns[s_idx].send(("SLOT", loc_i, int(slot_id)))
                except Exception:
                    with self._slot_lock:
                        self._free_slots.append(int(slot_id))

    def get_total_rss_mb(self) -> float:
        return float(sum(self._shard_rss_mb))

    def pop_infer_stats(self) -> Tuple[float, int]:
        b = self._infer_batches
        n = self._infer_items
        self._infer_batches = 0
        self._infer_items = 0
        return (float(n) / max(b, 1)), n

    def _run_infer_batch(self, batch: List[Tuple[int, int, int, int, int, bool]]) -> None:
        """Execute ONE coalesced Actor-only GPU forward pass for `B = len(batch)` ready envs.

        Async PPO unconditionally re-evaluates V_ext/V_int with the learner's current critic before GAE,
        so skipping the critic on the inference server + using fixed-bucket CUDA Graphs + CPU h_in tracking
        cuts per-batch latency from ~18.8ms -> ~3.1ms (~14x higher inference ceiling).
        """
        B = len(batch)
        if B == 0:
            return
        self._infer_batches += 1
        self._infer_items += B

        runner = self._graph_runner
        use_graph = (runner is not None) and (B <= runner.max_b)

        if use_graph:
            ego_dst = runner.ego_np
            ent_dst = runner.ent_np
            em_dst = runner.em_np
            gv_dst = runner.gv_np
            am_dst = runner.am_np
            h_dst = runner.h_np
        else:
            ego_dst = np.empty((B, 2, EGO_GRID_C, EGO_GRID_SZ, EGO_GRID_SZ), dtype=np.float16)
            ent_dst = np.empty((B, 2, MAX_ENT, self.d_ent), dtype=np.float16)
            em_dst = np.empty((B, 2, MAX_ENT), dtype=bool)
            gv_dst = np.empty((B, 2, D_GLOB), dtype=np.float16)
            am_dst = np.empty((B, 2, MAX_ACTIONS), dtype=bool)
            h_dst = np.empty((B, 2, self.hidden_dim), dtype=np.float32)

        views = self.views
        h_cpu = self._h_infer_cpu
        for i in range(B):
            _, _, g_i, sl, t, prev_done = batch[i]
            if prev_done:
                h_cpu[g_i].fill(0.0)
            # Write h_in to SHM directly from CPU shadow (ZERO pre-forward GPU sync!)
            views["h_in"][sl, t] = h_cpu[g_i]
            h_dst[i] = h_cpu[g_i]
            ego_dst[i] = views["ego_grid"][sl, t]
            ent_dst[i] = views["entities"][sl, t]
            em_dst[i] = views["entity_mask"][sl, t]
            gv_dst[i] = views["globals_vec"][sl, t]
            am_dst[i] = views["action_mask"][sl, t]

        with self._infer_lock:
            pol_ver = self._policy_version
            if use_graph:
                acts_np, logp_np, hout_np = runner.run(B)
            else:
                stream_ctx = (
                    torch.cuda.stream(self._infer_stream)
                    if self._infer_stream is not None
                    else _NullCtx()
                )
                with stream_ctx, torch.no_grad():
                    ego_t = torch.as_tensor(ego_dst.reshape(B * 2, EGO_GRID_C, EGO_GRID_SZ, EGO_GRID_SZ), device=self.infer_device).float()
                    ent_t = torch.as_tensor(ent_dst.reshape(B * 2, MAX_ENT, self.d_ent), device=self.infer_device).float()
                    em_t = torch.as_tensor(em_dst.reshape(B * 2, MAX_ENT), device=self.infer_device)
                    gv_t = torch.as_tensor(gv_dst.reshape(B * 2, D_GLOB), device=self.infer_device).float()
                    am_t = torch.as_tensor(am_dst.reshape(B * 2, MAX_ACTIONS), device=self.infer_device)
                    h_flat = torch.as_tensor(h_dst.reshape(1, B * 2, self.hidden_dim), device=self.infer_device)
                    with torch.amp.autocast("cuda", dtype=self.amp_dtype, enabled=self.use_amp):
                        acts, logp, h_out = self.infer_agent.act_actor_only(
                            ego_t, ent_t, em_t, gv_t, am_t, h_flat, deterministic=False
                        )
                    acts_np = acts.cpu().numpy().reshape(B, 2)
                    logp_np = logp.float().cpu().numpy().reshape(B, 2)
                    hout_np = h_out.squeeze(0).float().cpu().numpy().reshape(B, 2, self.hidden_dim)

        # Update CPU hidden states + write actions/logp into SharedMemory and dispatch ACT replies!
        replies_by_shard: Dict[int, List[Tuple[int, int, int, int]]] = {}
        for i in range(B):
            s_idx, loc_i, g_i, sl, t, _ = batch[i]
            h_cpu[g_i] = hout_np[i]
            views["actions"][sl, t] = acts_np[i]
            views["logp"][sl, t] = logp_np[i]
            replies_by_shard.setdefault(s_idx, []).append((loc_i, int(acts_np[i, 0]), int(acts_np[i, 1]), pol_ver))

        for s_idx, items in replies_by_shard.items():
            with self._conn_locks[s_idx]:
                try:
                    self._conns[s_idx].send(("ACT_BATCH", items))
                except Exception:
                    pass

    def _inference_server_loop(self) -> None:
        """High-frequency event loop coalescing inference requests from all shard pipes with CUDA Graph acceleration."""
        try:
            if self.infer_device.type == "cuda":
                torch.cuda.set_device(self.infer_device)
                self._infer_stream = torch.cuda.Stream(device=self.infer_device)
                if hasattr(self.infer_agent, "act_actor_only"):
                    try:
                        with self._infer_lock:
                            self._graph_runner = _CudaGraphActorRunner(
                                infer_agent=self.infer_agent,
                                device=self.infer_device,
                                stream=self._infer_stream,
                                hidden_dim=self.hidden_dim,
                                use_amp=self.use_amp,
                                amp_dtype=self.amp_dtype,
                                d_ent=self.d_ent,
                            )
                        print(
                            f"[AsyncNativeV4Pool] CUDA Graph inference enabled on {self.infer_device} "
                            f"(buckets={self._graph_runner.buckets})",
                            flush=True,
                        )
                    except Exception as cg_exc:
                        self._graph_runner = None
                        print(f"[AsyncNativeV4Pool] CUDA Graph init skipped (using eager actor-only): {cg_exc}", flush=True)
            active_conns = list(self._conns)
            pending_infer: List[Tuple[int, int, int, int, int, bool]] = []
            batch_deadline = 0.0
            max_batch = self._graph_runner.max_b if self._graph_runner is not None else 48
            flush_batch = min(16, max(8, self.num_envs // 4))

            while not self._stop_evt.is_set() and active_conns:
                timeout = 0.005
                if pending_infer:
                    rem = batch_deadline - time.perf_counter()
                    if rem <= 0.0:
                        self._run_infer_batch(pending_infer)
                        pending_infer.clear()
                        continue
                    timeout = min(timeout, rem)

                try:
                    ready = mp_wait(active_conns, timeout=timeout)
                except (OSError, ValueError):
                    break

                for conn in ready:
                    s_idx = self._conn_to_shard[conn]
                    # Drain all immediately queued messages on this pipe without blocking!
                    while True:
                        try:
                            if not conn.poll(0.0):
                                break
                            msg = conn.recv()
                        except (EOFError, OSError):
                            if conn in active_conns:
                                active_conns.remove(conn)
                            break

                        tag = msg[0]
                        if tag == "INFER":
                            # ("INFER", loc_i, g_i, slot, t, prev_done)
                            if not pending_infer:
                                batch_deadline = time.perf_counter() + self.max_batch_wait_s
                            pending_infer.append((s_idx, int(msg[1]), int(msg[2]), int(msg[3]), int(msg[4]), bool(msg[5])))
                            if len(pending_infer) >= max_batch:
                                self._run_infer_batch(pending_infer)
                                pending_infer.clear()
                        elif tag == "TRAJ_READY":
                            _, loc_i, g_i, slot_id, min_pv, max_pv, ep_recs, shard_rss, chunk_wall, chunk_diag = msg
                            dom_scene, c_stl, c_mov, c_fall = chunk_diag[:4]
                            c_incap = int(chunk_diag[4]) if len(chunk_diag) > 4 else 0
                            c_cdm = float(chunk_diag[5]) if len(chunk_diag) > 5 else 0.0
                            self._shard_rss_mb[s_idx] = float(shard_rss)
                            self.ready_trajs.put(
                                {
                                    "env_id": int(g_i),
                                    "slot_id": int(slot_id),
                                    "min_pol_ver": int(min_pv),
                                    "max_pol_ver": int(max_pv),
                                    "ep_records": ep_recs,
                                    "chunk_wall": float(chunk_wall),
                                    "scene": str(dom_scene),
                                    "stalled": int(c_stl),
                                    "moving": int(c_mov),
                                    "falls": int(c_fall),
                                    "incap": c_incap,
                                    "cdmask": c_cdm,
                                }
                            )
                            # Assign next free slot atomically if available, else queue backpressure request!
                            new_sl: Optional[int] = None
                            with self._slot_lock:
                                if self._free_slots:
                                    new_sl = self._free_slots.popleft()
                                else:
                                    self._pending_slot_reqs.append((s_idx, int(loc_i)))
                            if new_sl is not None:
                                with self._conn_locks[s_idx]:
                                    conn.send(("SLOT", int(loc_i), int(new_sl)))
                        elif tag == "BOOTED":
                            _, _, g_i, cs0 = msg
                            self.booted_curiosities[int(g_i)] = cs0
                            if len(self.booted_curiosities) >= self.num_envs:
                                self._booted_event.set()
                        elif tag == "CLOSED":
                            if conn in active_conns:
                                active_conns.remove(conn)
                            break

                # Flush immediately if we reached coalesced batch target OR deadline elapsed
                if pending_infer and (len(pending_infer) >= flush_batch or time.perf_counter() >= batch_deadline):
                    self._run_infer_batch(pending_infer)
                    pending_infer.clear()
        except BaseException as exc:
            self._server_error = exc
            print(f"[AsyncNativeV4Pool] FATAL in GPU Inference Server: {exc}", flush=True)
            traceback.print_exc()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._stop_evt.set()
        for s_idx, conn in enumerate(self._conns):
            with self._conn_locks[s_idx]:
                try:
                    conn.send(("STOP",))
                except Exception:
                    pass
        self._server_thread.join(timeout=3.0)
        for conn in self._conns:
            try:
                conn.close()
            except Exception:
                pass
        # Wait for all shards in parallel with a single shared 14s deadline (never N * 10s serial hang!)
        deadline = time.time() + 14.0
        for p in self._procs:
            try:
                rem = max(0.05, deadline - time.time())
                p.join(timeout=rem)
            except Exception:
                pass
        for p in self._procs:
            try:
                if p.is_alive():
                    p.terminate()
            except Exception:
                pass
        for p in self._procs:
            try:
                p.join(timeout=1.5)
            except Exception:
                pass
        self.views = {}
        try:
            self._ring_mm.close()
        except Exception:
            pass
        try:
            self._ring_file.close()
        except Exception:
            pass
        try:
            if os.path.exists(self._ring_path):
                os.unlink(self._ring_path)
        except Exception:
            pass


class _NullCtx:
    def __enter__(self):
        return None

    def __exit__(self, *args):
        return False

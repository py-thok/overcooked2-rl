"""v4 Zero-Sim-Gap Native Real-Unity 2P Co-op Environment & Fault-Isolated Parallel Pool.

Key v4 upgrades:
  1. True 2-Player Local Co-op (`SETUP_2P`, `user_count=2`, 1x normal chop speed = 1.4s not 7.0s!).
  2. Instant playable Step 0: uses lightweight `GET_STATUS` (ZERO PhysX calls during scene unload ->
     eliminates SIGSEGV!) and waits for true `round_active == True` (intro & tutorial auto-skipped!).
  3. 1-RTT 25Hz In-Engine Pure-Geometry Skill Execution (`STEP_SKILL_2P`):
       - Decodes Pointer Skill actions `(ent_id, INTERACT/WORK/THROW_AT)` + 9 Escape actions `(WAIT, RAW_MOVE_8)`
       - Zero 1-step interaction lag (3 settle frames inside C# before snapshot)
       - Live dynamic station positions + 9x9 live PhysX Ego Terrain Grid every step
  4. Dynamic Port Pool (`8800..9600`) + Per-Slot Fault Isolation:
       - Deadlocked zombie port under Seccomp:2 (like port 8806) is immediately bypassed with a fresh port!
       - Single worker crash/RSS recycle NEVER kills training.
  5. Strict `terminated` vs `truncated` separation + Pre-Reset `final_obs` & `terminal_curiosity_state`:
       - Fixes v3's cross-episode/cross-level GAE bootstrap bug and end-of-episode `r_int` spike bug!
"""
from __future__ import annotations

import concurrent.futures
import math
import multiprocessing as mp
from multiprocessing import shared_memory
import os
import platform
import random
import shutil
import socket
import subprocess
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from oc2_rl.bridge.client import BridgeClient
from oc2_rl.real_native.native_obs import (
    D_ENT,
    D_GLOB,
    EGO_GRID_C,
    EGO_GRID_SZ,
    MAX_ACTIONS,
    MAX_ENT,
    MAX_ING_SLOTS,
    NATIVE_CURIOSITY_DIM,
    NUM_ENTITY_SKILLS,
    OP_INTERACT,
    OP_THROW_AT,
    OP_WAIT,
    OP_WORK,
    NativeObsBuilderV4,
    NativeObsV4,
    apply_intent_features,
    decode_skill_action,
    ent_dim_for_version,
)


def apply_chef_commitment_mask(
    obs: NativeObsV4,
    op: int,
    tid: int,
    status: str,
    commit_dt: float,
    stall_dt: float,
    max_commit_dt: float = 3.6,
    max_stall_dt: float = 0.50,
) -> bool:
    """Lock `obs.action_mask` to a single 1-hot continuing action when chef is mid-execution.

    Returns True iff commitment remains active (mask was locked to 1-hot `(op, tid)`).
    100% on-policy exact Semi-MDP option execution: `logp = 0`, `entropy = 0`, zero credit
    corruption, and teammate fast actions (0.16s) can NEVER interrupt long walks or chops!
    """
    if status not in ("moving", "working"):
        return False
    if op not in (OP_INTERACT, OP_WORK, OP_THROW_AT) or tid == 0:
        return False
    if commit_dt >= max_commit_dt or stall_dt >= max_stall_dt:
        return False
    sk_off = 0 if op == OP_INTERACT else (1 if op == OP_WORK else 2)
    matches = np.where(obs.entity_ids == int(tid))[0]
    if matches.size == 0:
        return False
    chosen_act = -1
    for m_idx in matches:
        act_idx = int(m_idx) * NUM_ENTITY_SKILLS + sk_off
        if 0 <= act_idx < MAX_ACTIONS and bool(obs.action_mask[act_idx]):
            chosen_act = act_idx
            break
    if chosen_act < 0:
        return False
    obs.action_mask[:] = False
    obs.action_mask[chosen_act] = True
    return True


def apply_stall_cooldown_mask(obs: NativeObsV4, blocked: Dict[int, set]) -> int:
    """Mask skills the executor just reported as physically unreachable (`stalled`) for this chef.

    `blocked` maps entity id -> set of opcodes (OP_INTERACT/OP_WORK/OP_THROW_AT). INTERACT and WORK share
    reachability (both need to walk next to the target) so blocking either blocks both; THROW_AT is only
    blocked when the throw itself stalled (a target across a river usually stays throwable).
    Escape actions (WAIT + RAW_MOVE) are never touched, so the mask can never become empty.
    Returns the number of action bits cleared.
    """
    if not blocked:
        return 0
    cleared = 0
    for tid, ops in blocked.items():
        if tid == 0:
            continue
        offs: List[int] = []
        if (OP_INTERACT in ops) or (OP_WORK in ops):
            offs.extend((0, 1))
        if OP_THROW_AT in ops:
            offs.append(2)
        for m_idx in np.where(obs.entity_ids == int(tid))[0]:
            for off in offs:
                a = int(m_idx) * NUM_ENTITY_SKILLS + off
                if 0 <= a < MAX_ENT * NUM_ENTITY_SKILLS and obs.action_mask[a]:
                    obs.action_mask[a] = False
                    cleared += 1
    return cleared

ALL_44_REAL_SCENES: List[str] = [
    # Tier 0: World 1 (Sashimi, Sushi, Dynamic Earthquake, Balloon Pasta)
    "s_sushi_1_1", "s_sushi_1_2", "s_sushi_1_3", "s_sushi_1_4", "s_dynamic_Stage_01", "s_balloon_1_5",
    # Tier 1: World 2 (Fryer, Burrito, Pasta, Rafts, Mines)
    "s_rapids_2_1", "s_balloon_2_3", "s_balloon_2_2", "s_mine_2_4", "s_mine_2_5", "s_mine_2_6", "s_mine_5_3", "s_rapids_3_5",
    # Tier 2: World 3 & 4 (Ovens, Pizza, Portals, Conveyors, Auto-Spawners, Dynamic Earthquakes)
    "s_wizard_3_1", "s_wizard_3_2", "s_wizard_3_3", "s_wizard_5_5",
    "s_dynamic_stage_02", "s_sushi_4_1", "s_rapids_4_2A", "s_mine_4_3",
    "s_sushi_4_5", "s_mine_4_6",
    # Tier 3: Moving Platforms, Mixers, Cakes, Pancakes, DimSum, Space, All 8 Kevin Levels
    "MovingPlatform2", "MovingPlatform3", "MovingPlatform4", "MovingPlatform5",
    "s_balloon_5_2", "s_wizard_school_3_4", "s_dynamic_stage_03",
    "s_balloon_6_4", "s_space_6_2", "s_sushi_5_1", "s_space_6_5_GTG",
    "s_city_h1", "s_city_h2", "s_city_h3", "s_city_h4",
    "s_city_h5", "s_city_h6", "s_city_h7", "s_city_h8",
    "s_tutorial_01",
]

MVP_4_SCENES: List[str] = [
    "s_sushi_1_1",          # Simple sashimi (chop + plate + serve)
    "s_sushi_1_4",          # Full sushi + travelators + dishwashing + 3 pots
    "s_dynamic_Stage_01",   # Dynamic earthquake splitting kitchen mid-round
    "MovingPlatform2",      # Pilotable moving platform (tests RAW_MOVE escape hatch + live stations)
]


def _port_open(port: int, host: str = "127.0.0.1") -> bool:
    try:
        with socket.create_connection((host, port), timeout=0.25):
            return True
    except OSError:
        return False


def _port_busy(port: int, host: str = "127.0.0.1") -> bool:
    """True iff `port` has an active LISTEN socket in the kernel (catches dead-accept-queue zombies in <0.1ms!).

    On Linux, `SO_REUSEADDR` allows rebinding transient 60s `TIME_WAIT` sockets after a clean restart or `rc=-11`
    crash while STILL returning `EADDRINUSE` for any live/zombie `LISTEN` process on `(host, port)`.
    """
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            s.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        else:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind((host, int(port)))
        return False
    except OSError:
        return True
    finally:
        try:
            s.close()
        except Exception:
            pass


def _read_rss_mb(pid: int) -> float:
    if platform.system() == "Linux":
        try:
            with open(f"/proc/{pid}/status", "r", encoding="utf-8") as f:
                for line in f:
                    if line.startswith("VmRSS:"):
                        return float(line.split()[1]) / 1024.0
        except Exception:
            return 0.0
    try:
        import psutil
        return psutil.Process(pid).memory_info().rss / (1024.0 * 1024.0)
    except Exception:
        return 0.0


class DynamicPortPool:
    """Thread-safe rotating TCP port allocator (bypasses seccomp-immortal zombie ports cleanly!)."""

    def __init__(self, port_min: int = 8800, port_max: int = 9600):
        self.port_min = int(port_min)
        self.port_max = int(port_max)
        self._lock = threading.Lock()
        self._in_use: set[int] = set()
        self._cursor = self.port_min

    def acquire(self, preferred: Optional[int] = None) -> int:
        with self._lock:
            if (
                preferred is not None
                and self.port_min <= preferred <= self.port_max
                and preferred not in self._in_use
                and not _port_busy(preferred)
            ):
                self._in_use.add(preferred)
                return preferred

            span = self.port_max - self.port_min + 1
            for _ in range(span):
                p = self._cursor
                self._cursor = self.port_min + ((self._cursor - self.port_min + 1) % span)
                if p not in self._in_use and not _port_busy(p):
                    self._in_use.add(p)
                    return p
            raise RuntimeError(f"No free TCP port in [{self.port_min}, {self.port_max}]")

    def release(self, port: int) -> None:
        with self._lock:
            self._in_use.discard(port)


def _prepare_linux_worker_dir(base_dir: str, port: int) -> str:
    """Zero-copy per-worker Linux directory with isolated Mono .wapi, HOME, BepInEx config & Goldberg save."""
    worker_root = os.path.join(os.path.dirname(base_dir), ".oc2_workers", f"w_{port}")
    data_dst = os.path.join(worker_root, "Overcooked2_Data")
    plug_dst = os.path.join(data_dst, "Plugins", "x86_64")
    ss_dst = os.path.join(plug_dst, "steam_settings")
    os.makedirs(ss_dst, exist_ok=True)

    def _ensure_link(src: str, dst: str, hard: bool = False) -> None:
        if not os.path.exists(src):
            return
        if os.path.lexists(dst):
            if (not hard) and os.path.islink(dst):
                try:
                    if os.readlink(dst) != src:
                        os.unlink(dst)
                    else:
                        return
                except OSError:
                    return
            else:
                return
        if hard:
            try:
                os.link(src, dst)
                return
            except OSError:
                pass
        os.symlink(src, dst)

    _ensure_link(os.path.join(base_dir, "Overcooked2.x86_64"), os.path.join(worker_root, "Overcooked2.x86_64"), hard=True)
    for name in ("libdoorstop.so", "liboc2_cpucap.so", ".doorstop_version", "steam_appid.txt"):
        _ensure_link(os.path.join(base_dir, name), os.path.join(worker_root, name), hard=False)

    bep_src = os.path.join(base_dir, "BepInEx")
    bep_dst = os.path.join(worker_root, "BepInEx")
    if os.path.islink(bep_dst):
        os.unlink(bep_dst)
    os.makedirs(os.path.join(bep_dst, "config"), exist_ok=True)
    os.makedirs(os.path.join(bep_dst, "cache"), exist_ok=True)
    for sub in ("core", "plugins", "patchers"):
        _ensure_link(os.path.join(bep_src, sub), os.path.join(bep_dst, sub), hard=False)
    cfg_src = os.path.join(bep_src, "config", "BepInEx.cfg")
    cfg_dst = os.path.join(bep_dst, "config", "BepInEx.cfg")
    if os.path.isfile(cfg_src) and not os.path.exists(cfg_dst):
        shutil.copy2(cfg_src, cfg_dst)

    os.makedirs(os.path.join(worker_root, "home", ".config"), exist_ok=True)
    os.makedirs(os.path.join(worker_root, "home", ".local", "share"), exist_ok=True)
    os.makedirs(os.path.join(worker_root, "wapi"), exist_ok=True)

    data_src = os.path.join(base_dir, "Overcooked2_Data")
    for entry in os.listdir(data_src):
        if entry == "Plugins":
            continue
        _ensure_link(os.path.join(data_src, entry), os.path.join(data_dst, entry), hard=False)

    plug_src = os.path.join(data_src, "Plugins", "x86_64")
    if os.path.isdir(plug_src):
        for entry in os.listdir(plug_src):
            if entry in ("steam_settings", "local_save.txt"):
                continue
            _ensure_link(
                os.path.join(plug_src, entry),
                os.path.join(plug_dst, entry),
                hard=(entry == "libsteam_api.so"),
            )

    with open(os.path.join(plug_dst, "local_save.txt"), "w", encoding="utf-8") as f:
        f.write(f"oc2_save_p{port}\n")
    with open(os.path.join(ss_dst, "steam_appid.txt"), "w", encoding="utf-8") as f:
        f.write("728880\n")
    with open(os.path.join(ss_dst, "disable_networking.txt"), "w", encoding="utf-8") as f:
        f.write("1\n")
    with open(os.path.join(ss_dst, "offline.txt"), "w", encoding="utf-8") as f:
        f.write("1\n")

    return worker_root


def _disable_core_dumps() -> None:
    try:
        import resource
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    except Exception:
        pass


class OC2NativeRealEnv:
    """Single headless real Overcooked! 2 (2P Co-op) instance with v4 dynamic skills & observations."""

    def __init__(
        self,
        game_dir: str,
        port: int,
        port_pool: Optional[DynamicPortPool] = None,
        scenes: Sequence[str] = MVP_4_SCENES,
        max_skill_dt: float = 1.0,
        skill_timescale: float = 2.0,
        max_steps: int = 360,
        d4_augment: bool = True,
        max_rss_mb: float = 1500.0,
        max_idle_sec: float = 180.0,
        watchdog_sec: float = 45.0,
        cpu_core: Optional[int] = None,
        fake_nprocs: int = 2,
        first_ep_max_steps: Optional[int] = None,
        ep_jitter_steps: int = 0,
        commit_skills: bool = True,
        max_commit_dt: float = 3.6,
        commit_stall_dt: float = 0.50,
        stall_cooldown_sec: float = 3.0,
        stall_cooldown_move: float = 3.0,  # 1.5m released too early on rafts/travelators carrying the chef
        seed: int = 0,
        windowed: bool = False,
        boot_sem: Any = None,
        obs_version: str = "v413",
        sk_augment: bool = False,
    ):
        self.game_dir = os.path.abspath(game_dir)
        self.obs_version = str(obs_version)
        self.sk_augment = bool(sk_augment)
        self._port_pool = port_pool
        self.port = self._port_pool.acquire(preferred=int(port)) if self._port_pool is not None else int(port)
        self.scenes = list(scenes)
        self.max_skill_dt = float(max_skill_dt)
        self.skill_timescale = float(skill_timescale)
        self.max_steps = int(max_steps)
        self.first_ep_max_steps = int(first_ep_max_steps) if first_ep_max_steps is not None else int(max_steps)
        self.ep_jitter_steps = int(ep_jitter_steps)
        self._cur_ep_max_steps = int(self.first_ep_max_steps)
        self.d4_augment = bool(d4_augment)
        self.max_rss_mb = float(max_rss_mb)
        self.max_idle_sec = float(max_idle_sec)
        self.watchdog_sec = float(watchdog_sec)
        self.cpu_core = cpu_core
        self.fake_nprocs = int(fake_nprocs)
        self.commit_skills = bool(commit_skills)
        self.max_commit_dt = float(max_commit_dt)
        self.commit_stall_dt = float(commit_stall_dt)
        self.stall_cooldown_sec = float(stall_cooldown_sec)
        self.stall_cooldown_move = float(stall_cooldown_move)
        # Per-chef {target_id: [expire_game_t, anchor_x, anchor_z, {ops}]} of skills the executor reported stalled.
        self._stall_cd: List[Dict[int, list]] = [{}, {}]
        self._prev_incap: Tuple[bool, bool] = (False, False)
        self._eps_since_spawn: int = 0
        self._last_rss_mb: float = 0.0
        self._spawn_time: float = time.time()
        self.rng = random.Random(seed)
        self.windowed = bool(windowed)
        self._boot_sem = boot_sem

        self._proc: Optional[subprocess.Popen] = None
        self._cli: Optional[BridgeClient] = None
        self._kill_file: Optional[str] = None
        self._spawn_seq: int = 0
        self._current_scene: Optional[str] = None
        self._obs_builder: Optional[NativeObsBuilderV4] = None
        self._last_obs: Optional[List[NativeObsV4]] = None
        self._sym_id: int = 0
        self._prev_score: float = 0.0
        self._prev_ops: Tuple[int, int] = (OP_WAIT, OP_WAIT)
        self._prev_changed: Tuple[float, float] = (1.0, 1.0)
        self._prev_reward: float = 0.0
        self._prev_score_delta: float = 0.0
        self._step_count: int = 0
        self._ep_game_dt: float = 0.0
        self._episode_count: int = 0
        self._is_stagger_ep: bool = False
        self._closing: bool = False
        self._force_rotate_port: bool = False
        self._commit_op: List[int] = [0, 0]
        self._commit_tid: List[int] = [0, 0]
        self._commit_dt: List[float] = [0.0, 0.0]
        self._commit_stall_dt: List[float] = [0.0, 0.0]
        self._commit_was_working: List[bool] = [False, False]
        self._commit_anchor: List[Optional[Tuple[float, float, float]]] = [None, None]
        self._last_player_xyz: List[Optional[Tuple[float, float, float]]] = [None, None]

    def _rotate_port_if_stuck(self) -> None:
        if self._port_pool is None:
            return
        forced = self._force_rotate_port
        self._force_rotate_port = False
        busy = _port_busy(self.port)
        if busy or forced:
            old_port = self.port
            new_port = self._port_pool.acquire(preferred=None)
            reason = "occupied/zombie" if busy else "boot-failure"
            print(f"[NativeEnv v4] Port {old_port} stuck ({reason}) -> rotating cleanly to port {new_port}", flush=True)
            self.port = new_port
            # ALWAYS release `old_port` back out of `_in_use`: `acquire()` live-checks `_port_busy(p)` on every
            # candidate, so real zombies remain skipped while transient TIME_WAIT ports recycle cleanly (zero leak!).
            self._port_pool.release(old_port)

    def _spawn_process(self) -> None:
        self.close(release_port=False, for_respawn=True)
        _gstop = os.environ.get("OC2_GLOBAL_STOP_FILE", "/tmp/oc2_stop_all")
        if self._closing or (_gstop and os.path.exists(_gstop)):
            raise RuntimeError(f"Env closing or {_gstop} detected — aborting spawn cleanly")
        self._rotate_port_if_stuck()
        self._eps_since_spawn = 0
        self._spawn_time = time.time()
        is_linux = platform.system() == "Linux"
        env = os.environ.copy()
        env["OC2BRIDGE_PORT"] = str(self.port)
        env["OC2BRIDGE_SLIM"] = "1"
        env["OC2BRIDGE_MAX_IDLE_SEC"] = str(int(self.max_idle_sec))
        env["OC2BRIDGE_WATCHDOG_SEC"] = str(int(self.watchdog_sec))

        if is_linux:
            run_dir = _prepare_linux_worker_dir(self.game_dir, self.port)
            exe = os.path.join(run_dir, "Overcooked2.x86_64")
            env["HOME"] = os.path.join(run_dir, "home")
            env["XDG_CONFIG_HOME"] = os.path.join(run_dir, "home", ".config")
            env["XDG_DATA_HOME"] = os.path.join(run_dir, "home", ".local", "share")
            env["MONO_SHARED_DIR"] = os.path.join(run_dir, "wapi")
            env["MONO_DISABLE_SHM"] = "1"
            env["DOORSTOP_ENABLED"] = "1"
            env["DOORSTOP_TARGET_ASSEMBLY"] = os.path.join(run_dir, "BepInEx", "core", "BepInEx.Preloader.dll")
            plugins_x64 = os.path.join(run_dir, "Overcooked2_Data", "Plugins", "x86_64")
            env["LD_LIBRARY_PATH"] = f"{run_dir}:{plugins_x64}:" + env.get("LD_LIBRARY_PATH", "")
            preload_libs = [os.path.join(run_dir, "libdoorstop.so")]
            cpucap_so = os.path.join(run_dir, "liboc2_cpucap.so")
            if self.fake_nprocs > 0 and os.path.exists(cpucap_so):
                preload_libs.append(cpucap_so)
                env["OC2_FAKE_NPROCS"] = str(self.fake_nprocs)
                env["GC_NPROCS"] = "1"
                # Native pre-BepInEx watchdog: self-terminates via _exit() if parent dies or early boot hangs
                # before Plugin.Awake() starts the C# watchdog (prevents immortal 100%-CPU Seccomp zombies!).
                ready_flag = os.path.join(run_dir, "bridge_ready.flag")
                try:
                    if os.path.exists(ready_flag):
                        os.unlink(ready_flag)
                except OSError:
                    pass
                env["OC2_PARENT_PID"] = str(os.getpid())
                env["OC2_BOOT_TIMEOUT_SEC"] = "75"
                env["OC2_READY_FILE"] = ready_flag
                # Per-spawn unique kill sentinel watched by pure-C pthread (immune to Mono/Unity teardown hangs!)
                self._spawn_seq += 1
                try:
                    for fn in os.listdir(run_dir):
                        if fn.startswith("kill_") and fn.endswith(".flag"):
                            try:
                                os.unlink(os.path.join(run_dir, fn))
                            except OSError:
                                pass
                except OSError:
                    pass
                kill_flag = os.path.join(run_dir, f"kill_{self.port}_{self._spawn_seq}_{int(time.time() * 1000)}.flag")
                self._kill_file = kill_flag
                env["OC2_KILL_FILE"] = kill_flag
            env["LD_PRELOAD"] = ":".join(preload_libs)
            env["GC_DONT_GC"] = "1"
            cmd = [exe, "-batchmode", "-nographics", "-logFile", "/dev/null"]
            if self.cpu_core is not None:
                cmd = ["taskset", "-c", str(int(self.cpu_core))] + cmd
            popen_kwargs: Dict[str, Any] = {"preexec_fn": _disable_core_dumps}
        else:
            run_dir = self.game_dir
            exe = os.path.join(self.game_dir, "Overcooked2.exe")
            if self.windowed:
                # Visible 720p window for screen recording (no -batchmode/-nographics).
                cmd = [exe, "-screen-width", "1280", "-screen-height", "720", "-screen-fullscreen", "0", "-logFile", "NUL"]
            else:
                cmd = [exe, "-batchmode", "-nographics", "-logFile", "NUL"]
            popen_kwargs = {}

        self._proc = subprocess.Popen(
            cmd,
            cwd=run_dir,
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            **popen_kwargs,
        )
        t0 = time.time()
        while time.time() - t0 < 45.0:
            if _port_open(self.port):
                break
            if self._proc.poll() is not None:
                raise RuntimeError(f"Overcooked2 exited early (rc={self._proc.returncode}) on port {self.port}")
            time.sleep(0.25)
        else:
            raise RuntimeError(f"Timeout waiting for OC2StateBridge on port {self.port}")

        time.sleep(0.35)
        self._cli = BridgeClient(port=self.port, timeout=20.0).connect()
        if self._closing:
            self._cli.quit()
            raise RuntimeError("Env closing during boot")
        assert self._cli.ping(), f"PING failed on port {self.port}"
        self._cli.set_config("janitor", 0)
        self._cli.set_config("clean_interact", 1)
        self._cli.set_config("skill_timescale", float(self.skill_timescale))
        self._cli.set_timescale(8.0)
        self._cli.set_paused(False)
        self._current_scene = None

    def _ensure_alive(self) -> None:
        if self._proc is None or self._proc.poll() is not None or self._cli is None:
            self._spawn_process()
            return
        if self.max_rss_mb > 0:
            self._last_rss_mb = _read_rss_mb(self._proc.pid)
            if self._last_rss_mb > self.max_rss_mb:
                self._spawn_process()

    def _load_or_reset_scene(self, scene: str, timeout: float = 22.0) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """Load/reset scene using ZERO-PhysX `GET_STATUS` polling until true `round_active == True` (2P Co-op)."""
        assert self._cli is not None
        self._cli.set_config("capture_fps", 0)
        self._cli.set_paused(False)
        self._cli.set_timescale(8.0)

        st_stat = self._cli.get_status()
        t_boot = time.time()
        from_cold_boot = False
        while st_stat.get("scene") in ("Boot", "Ident", "", None) and time.time() - t_boot < 55.0:
            from_cold_boot = True
            time.sleep(0.45)
            st_stat = self._cli.get_status()
        if st_stat.get("scene") in ("Boot", "Ident", "", None):
            raise RuntimeError(f"Timeout waiting for StartScreen on port {self.port} (scene={st_stat.get('scene')!r})")

        if st_stat.get("scene") == "StartScreen":
            from_cold_boot = True
            time.sleep(0.45)
            self._cli.engage()
            t_eng = time.time()
            while time.time() - t_eng < 4.5:
                time.sleep(0.25)
                try:
                    st_stat = self._cli.get_status()
                except Exception:
                    break
                if int(st_stat.get("user_count", 0)) >= 1 and (time.time() - t_eng) >= 0.70:
                    break
            self._cli.setup_2p()
            t_2p = time.time()
            while time.time() - t_2p < 0.8:
                time.sleep(0.15)
                try:
                    if int(self._cli.get_status().get("user_count", 0)) >= 2:
                        break
                except Exception:
                    break
            self._current_scene = None
        elif int(st_stat.get("user_count", 0)) < 2:
            self._cli.setup_2p()

        eff_timeout = max(timeout, 60.0) if from_cold_boot else timeout
        same_scene = (self._current_scene == scene)
        prev_t_el = float(st_stat.get("time_elapsed", -1.0)) if same_scene else -1.0

        if same_scene:
            self._cli.reset_level()
            time.sleep(0.85)
        else:
            self._cli.load_level(scene)
            time.sleep(1.00)

        t0 = time.time()
        last_retry = t0
        saw_reload = not same_scene
        loading_since: Optional[float] = None
        last_dbg = ""
        consec_stat_errs = 0
        max_consec_errs = 4 if from_cold_boot else 3
        set_to = getattr(self._cli, "set_timeout", None)
        if callable(set_to):
            set_to(5.0)
        try:
            while time.time() - t0 < eff_timeout:
                time.sleep(0.30)
                if self._proc is not None and self._proc.poll() is not None:
                    raise RuntimeError(f"Overcooked2 exited (rc={self._proc.returncode}) while loading {scene} on port {self.port}")
                try:
                    st_stat = self._cli.get_status()
                    consec_stat_errs = 0
                except Exception as e:
                    if self._proc is not None and self._proc.poll() is not None:
                        raise RuntimeError(f"Overcooked2 exited (rc={self._proc.returncode}) while loading {scene} on port {self.port}") from e
                    consec_stat_errs += 1
                    if consec_stat_errs >= max_consec_errs:
                        raise RuntimeError(
                            f"Unresponsive bridge ({consec_stat_errs} consecutive status errors: {e}) "
                            f"while loading {scene} on port {self.port} ({last_dbg})"
                        ) from e
                    # Cleanly reconnect TCP socket with short poll timeout (5s) so a frozen bridge fails fast!
                    try:
                        self._cli.close()
                    except Exception:
                        pass
                    try:
                        self._cli = BridgeClient(port=self.port, timeout=5.0).connect()
                    except Exception:
                        pass
                    continue

                cur_sc = st_stat.get("scene")
                # C# EnvControl already defers and retries LOADLEVEL automatically while FrontendFlow boots;
                # retrying at 4s collided with in-flight level loads and double-spawned pl=4 / flow=False scenes!
                if cur_sc == "StartScreen" and (time.time() - last_retry) > 22.0:
                    last_retry = time.time()
                    try:
                        self._cli.engage()
                        time.sleep(0.5)
                        self._cli.setup_2p()
                        time.sleep(0.2)
                        self._cli.load_level(scene)
                    except Exception:
                        pass
                    continue

                round_active = bool(st_stat.get("round_active", False))
                t_el = float(st_stat.get("time_elapsed", -1.0))
                score = float(st_stat.get("score", 0.0) or 0.0)
                n_pl = int(st_stat.get("players", 0) or 0)
                n_users = int(st_stat.get("user_count", 0) or 0)

                if same_scene and not saw_reload:
                    if (
                        (not round_active)
                        or (t_el >= 0.0 and (prev_t_el < 0.0 or t_el < prev_t_el - 0.05))
                        or (prev_t_el <= 0.05 and (time.time() - t0) >= 0.45 and cur_sc == scene and round_active)
                    ):
                        saw_reload = True

                last_dbg = (
                    f"cur={cur_sc} active={round_active} flow={st_stat.get('flow_in_round')} "
                    f"mp={st_stat.get('main_paused')} pl={n_pl} u={n_users} t_el={t_el:.2f} sc={score:.0f} saw={saw_reload}"
                )
                # Fail fast if a warm scene transition hangs on the Unity `Loading` screen >10.5s (normal load is 1.5-4.0s).
                if not from_cold_boot:
                    if cur_sc == "Loading":
                        if loading_since is None:
                            loading_since = time.time()
                        elif (time.time() - loading_since) > 10.5:
                            raise RuntimeError(f"Hung on Loading screen >10.5s while loading {scene} on port {self.port} ({last_dbg})")
                    else:
                        loading_since = None
                # Fail fast if scene loaded into broken unengaged state (pl>=4, flow=False, active=False) after 18s
                if cur_sc == scene and not round_active and not st_stat.get("flow_in_round") and n_pl >= 4 and (time.time() - t0) > 18.0:
                    raise RuntimeError(f"Broken unengaged load of {scene} on port {self.port} ({last_dbg})")
                if saw_reload and cur_sc == scene and round_active and n_pl >= 2 and t_el < 12.0 and score == 0.0:
                    set_to_ok = getattr(self._cli, "set_timeout", None)
                    if callable(set_to_ok):
                        set_to_ok(20.0)
                    self._cli.set_paused(True)
                    self._cli.set_headless(not self.windowed)
                    self._cli.set_mode("drive")
                    self._cli.set_paused(True)
                    # 1 tiny 0.12s warmup tick at 25Hz so initial orders/utensils are 100% settled!
                    st_v4 = self._cli.step_skill_2p(OP_WAIT, 0, 0.0, 0.0, OP_WAIT, 0, 0.0, 0.0, 0.12)
                    li_json = self._cli.get_level_info_fresh()
                    self._current_scene = scene
                    return st_v4, li_json
        finally:
            set_to_end = getattr(self._cli, "set_timeout", None)
            if callable(set_to_end):
                set_to_end(20.0)

        raise RuntimeError(f"Timeout loading/resetting {scene} on port {self.port} ({last_dbg})")

    def _needs_spawn(self) -> bool:
        if self._proc is None or self._proc.poll() is not None or self._cli is None:
            return True
        if self.max_rss_mb > 0:
            self._last_rss_mb = _read_rss_mb(self._proc.pid)
            if self._last_rss_mb > self.max_rss_mb:
                return True
        return False

    def reset(self, scene: Optional[str] = None, sym_id: Optional[int] = None) -> List[NativeObsV4]:
        target_scene = scene or self.rng.choice(self.scenes)
        for attempt in range(7):
            acquired_sem = False
            try:
                if self._needs_spawn():
                    # Close old (>max_rss_mb or dead) Unity process IMMEDIATELY BEFORE waiting on _boot_sem
                    # so ~1.8-2.0GB RAM is freed right away instead of sitting idle in the boot queue!
                    if self._proc is not None or self._cli is not None:
                        self.close(release_port=False, for_respawn=True)
                    if self._boot_sem is not None:
                        while not self._closing:
                            if self._boot_sem.acquire(timeout=0.5):
                                acquired_sem = True
                                break
                        if self._closing:
                            raise RuntimeError("Env closing while waiting for boot semaphore")
                    self._spawn_process()
                # Hold _boot_sem through first cold StartScreen + ENGAGE + LOADLEVEL (never on warm resets)
                # so at most ~12 workers hit StartScreen/LOADLEVEL concurrently -> zero Broken_unengaged / watchdog storms!
                st, li_json = self._load_or_reset_scene(target_scene)
                break
            except Exception as e:
                rss_now = _read_rss_mb(self._proc.pid) if (self._proc is not None and self._proc.poll() is None) else -1.0
                print(
                    f"[NativeEnv v4 port={self.port}] reset attempt {attempt + 1} ({self._current_scene} -> {target_scene}) failed: {e} "
                    f"[eps_since_spawn={self._eps_since_spawn} last_rss={self._last_rss_mb:.0f}MB rss_now={rss_now:.0f}MB "
                    f"proc_age={time.time() - self._spawn_time:.0f}s]",
                    flush=True,
                )
                if attempt == 6 or self._closing:
                    raise
                err_s = str(e)
                if (
                    "Timeout waiting for OC2StateBridge" in err_s
                    or "PING failed" in err_s
                    or "EOF from bridge" in err_s
                    or "exited early" in err_s
                    or "Hung on Loading" in err_s
                    or "Unresponsive bridge" in err_s
                    or "Broken unengaged load" in err_s
                    or "Timeout loading/resetting" in err_s
                ):
                    self._force_rotate_port = True
                self.close(release_port=False, for_respawn=True)
                time.sleep(0.35 * (attempt + 1))
            finally:
                if acquired_sem:
                    try:
                        self._boot_sem.release()
                    except Exception:
                        pass

        slot_perm = None
        if self.sk_augment:
            slot_perm = list(range(MAX_ING_SLOTS))
            self.rng.shuffle(slot_perm)
        self._obs_builder = NativeObsBuilderV4(li_json, obs_version=self.obs_version, slot_perm=slot_perm)
        self._eps_since_spawn += 1
        self._sym_id = int(sym_id) if sym_id is not None else (self.rng.randint(0, 7) if self.d4_augment else 0)
        rnd = st.get("round") or {}
        self._prev_score = float(rnd.get("score", 0.0) or 0.0)
        self._prev_ops = (OP_WAIT, OP_WAIT)
        self._prev_changed = (1.0, 1.0)
        self._prev_reward = 0.0
        self._prev_score_delta = 0.0
        self._step_count = 0
        self._ep_game_dt = 0.0
        self._episode_count += 1
        pls0 = st.get("players") or []
        p_min_y = min((float(p["pos"][1]) for p in pls0 if p.get("pos") and len(p["pos"]) >= 3), default=0.0)
        st_min_y = min((float(s["pos"][1]) for s in (st.get("stations") or []) if s.get("pos") and len(s["pos"]) >= 3), default=p_min_y)
        self._init_min_y = min(p_min_y, st_min_y)
        self._commit_op = [0, 0]
        self._commit_tid = [0, 0]
        self._commit_dt = [0.0, 0.0]
        self._commit_stall_dt = [0.0, 0.0]
        self._commit_was_working = [False, False]
        self._commit_anchor = [None, None]
        self._stall_cd = [{}, {}]
        self._prev_incap = (False, False)
        self._last_player_xyz = [
            (float(pls0[ci]["pos"][0]), float(pls0[ci]["pos"][1]), float(pls0[ci]["pos"][2]))
            if (ci < len(pls0) and pls0[ci].get("pos") and len(pls0[ci]["pos"]) >= 3) else None
            for ci in range(2)
        ]

        if self._episode_count == 1 and self.first_ep_max_steps < self.max_steps:
            self._cur_ep_max_steps = self.first_ep_max_steps
            self._is_stagger_ep = True
        else:
            self._is_stagger_ep = False
            if self.ep_jitter_steps > 0:
                self._cur_ep_max_steps = max(
                    120, self.max_steps + self.rng.randint(-self.ep_jitter_steps, self.ep_jitter_steps)
                )
            else:
                self._cur_ep_max_steps = self.max_steps

        self._last_obs = self._obs_builder.build_pair(
            st, self._prev_ops, self._prev_changed, 0.0, 0.0, self._sym_id
        )
        return self._last_obs

    def step(self, actions: Sequence[int]) -> Tuple[List[NativeObsV4], float, bool, bool, Dict[str, Any]]:
        assert self._cli is not None and self._obs_builder is not None and self._last_obs is not None
        a0, a1 = int(actions[0]), int(actions[1])
        op0, tid0, dx0, dz0 = decode_skill_action(a0, self._last_obs[0].entity_ids, self._sym_id)
        op1, tid1, dx1, dz1 = decode_skill_action(a1, self._last_obs[1].entity_ids, self._sym_id)
        for ci, (opi, tidi) in enumerate(((op0, tid0), (op1, tid1))):
            if opi != self._commit_op[ci] or tidi != self._commit_tid[ci]:
                self._commit_op[ci] = opi
                self._commit_tid[ci] = tidi
                self._commit_dt[ci] = 0.0
                self._commit_stall_dt[ci] = 0.0
                self._commit_was_working[ci] = False
                self._commit_anchor[ci] = self._last_player_xyz[ci]

        st = self._cli.step_skill_2p(
            op0, tid0, dx0, dz0,
            op1, tid1, dx1, dz1,
            max_dt=self.max_skill_dt,
        )
        self._step_count += 1
        meta = st.get("skill_meta") or {}
        dt_used = float(meta.get("dt", 0.20) or 0.20)
        self._ep_game_dt += dt_used
        chefs_meta = meta.get("chefs") or []
        chg0 = 1.0 if (len(chefs_meta) > 0 and chefs_meta[0].get("changed", True)) else 0.0
        chg1 = 1.0 if (len(chefs_meta) > 1 and chefs_meta[1].get("changed", True)) else 0.0

        rnd = st.get("round") or {}
        score = float(rnd.get("score", 0.0) or 0.0)
        d_score = score - self._prev_score
        self._prev_score = score

        # 100% Pure Real Game Score Reward (ZERO shaping!)
        reward = d_score / 20.0
        self._prev_ops = (op0, op1)
        self._prev_changed = (chg0, chg1)
        self._prev_reward = reward
        self._prev_score_delta = d_score

        raw_trem = rnd.get("time_remaining")
        t_rem = float(raw_trem) if (raw_trem is not None and float(raw_trem) >= 0.0) else 999.0
        round_active = bool(st.get("round_active", st.get("in_round", False)))

        # Strict terminated (true round over) vs truncated (artificial step cap)!
        terminated = (not round_active) or (self._step_count >= 5 and t_rem <= 0.05)
        truncated = (not terminated) and (self._step_count >= self._cur_ep_max_steps)

        skill_statuses = [c.get("status", "") for c in chefs_meta]
        pinned_ids = (
            self._commit_tid[0] if (self.commit_skills and not (terminated or truncated) and len(skill_statuses) > 0 and skill_statuses[0] in ("moving", "working")) else 0,
            self._commit_tid[1] if (self.commit_skills and not (terminated or truncated) and len(skill_statuses) > 1 and skill_statuses[1] in ("moving", "working")) else 0,
        )
        obs_pair = self._obs_builder.build_pair(
            st, self._prev_ops, self._prev_changed, reward, d_score, self._sym_id, pinned_ids=pinned_ids,
        )
        pls_now = st.get("players") or []
        now_xyz = [
            (float(pls_now[ci]["pos"][0]), float(pls_now[ci]["pos"][1]), float(pls_now[ci]["pos"][2]))
            if (ci < len(pls_now) and pls_now[ci].get("pos") and len(pls_now[ci]["pos"]) >= 3) else None
            for ci in range(2)
        ]
        self._last_player_xyz = now_xyz

        # Stall cooldown: an INTERACT/WORK/THROW the C# executor reported `stalled` (target across a river,
        # behind the teammate in a 1-cell corridor, no safe path...) is masked for this chef until it moved
        # >= stall_cooldown_move metres or stall_cooldown_sec game seconds passed. Without it the policy
        # re-samples the same unreachable target dozens of times (33 consecutive stalls observed on 1-4).
        n_cd_masked = 0
        cd_legal_before = 0
        if not (terminated or truncated):
            for ci, (opi, tidi) in enumerate(((op0, tid0), (op1, tid1))):
                cd = self._stall_cd[ci]
                cd_legal_before += int(obs_pair[ci].action_mask[: MAX_ENT * NUM_ENTITY_SKILLS].sum())
                st_ci = skill_statuses[ci] if ci < len(skill_statuses) else ""
                if st_ci == "stalled" and tidi != 0 and opi in (OP_INTERACT, OP_WORK, OP_THROW_AT) and now_xyz[ci] is not None:
                    ent_cd = cd.get(int(tidi))
                    ops = set(ent_cd[3]) if ent_cd else set()
                    ops.add(int(opi))
                    cd[int(tidi)] = [self._ep_game_dt + self.stall_cooldown_sec, now_xyz[ci][0], now_xyz[ci][2], ops]
                if cd:
                    for k_tid in list(cd.keys()):
                        exp_t, ax, az, _ = cd[k_tid]
                        moved = math.hypot(now_xyz[ci][0] - ax, now_xyz[ci][2] - az) if now_xyz[ci] is not None else 0.0
                        if self._ep_game_dt >= exp_t or moved >= self.stall_cooldown_move:
                            del cd[k_tid]
                    if cd:
                        n_cd_masked += apply_stall_cooldown_mask(obs_pair[ci], {k: v[3] for k, v in cd.items()})

        # Per-Chef Event-Driven Commitment: keep busy chef locked onto its active target so
        # teammate's fast 0.16s interactions/stalls NEVER interrupt long cross-kitchen walks, chops, or lift rides!
        committed_flags = [False, False]
        if self.commit_skills and not (terminated or truncated):
            lift_pos_by_id: Dict[int, Tuple[float, float, float]] = {}
            for s_st in (st.get("stations") or []):
                sid_l = int(s_st.get("id") or 0)
                if sid_l != 0 and (
                    s_st.get("is_lift")
                    or (s_st.get("kind") == "switch_portal" and s_st.get("is_portal") and s_st.get("is_dyn"))
                ):
                    lp_s = s_st.get("pos")
                    if lp_s and len(lp_s) >= 3:
                        lift_pos_by_id[sid_l] = (float(lp_s[0]), float(lp_s[1]), float(lp_s[2]))
            for ci, (opi, tidi) in enumerate(((op0, tid0), (op1, tid1))):
                st_ci = skill_statuses[ci] if ci < len(skill_statuses) else ""
                is_lift_ride = (opi == OP_INTERACT and int(tidi) in lift_pos_by_id)
                max_commit_eff = max(self.max_commit_dt, 7.5) if is_lift_ride else self.max_commit_dt
                if st_ci == "working":
                    if not self._commit_was_working[ci]:
                        # Grant full working budget when transitioning from moving -> working!
                        self._commit_dt[ci] = 0.0
                        self._commit_was_working[ci] = True
                    self._commit_dt[ci] += dt_used
                    self._commit_stall_dt[ci] = 0.0
                else:
                    self._commit_was_working[ci] = False
                    self._commit_dt[ci] += dt_used
                    riding_on_slab = False
                    if is_lift_ride and now_xyz[ci] is not None:
                        lx, ly, lz = lift_pos_by_id[int(tidi)]
                        px, py, pz = now_xyz[ci]
                        if math.hypot(px - lx, pz - lz) <= 0.90 and abs(py - ly) <= 0.70:
                            riding_on_slab = True
                    if riding_on_slab:
                        self._commit_anchor[ci] = now_xyz[ci]
                        self._commit_stall_dt[ci] = 0.0
                    elif now_xyz[ci] is not None and self._commit_anchor[ci] is not None:
                        dx_c = now_xyz[ci][0] - self._commit_anchor[ci][0]
                        dy_c = now_xyz[ci][1] - self._commit_anchor[ci][1]
                        dz_c = now_xyz[ci][2] - self._commit_anchor[ci][2]
                        moved3 = math.sqrt(dx_c * dx_c + dy_c * dy_c + dz_c * dz_c)
                        if moved3 >= 0.18:
                            self._commit_anchor[ci] = now_xyz[ci]
                            self._commit_stall_dt[ci] = 0.0
                        else:
                            self._commit_stall_dt[ci] += dt_used
                    elif now_xyz[ci] is not None:
                        self._commit_anchor[ci] = now_xyz[ci]
                kept = apply_chef_commitment_mask(
                    obs_pair[ci], opi, tidi, st_ci,
                    self._commit_dt[ci], self._commit_stall_dt[ci],
                    max_commit_dt=max_commit_eff, max_stall_dt=self.commit_stall_dt,
                )
                committed_flags[ci] = kept
                if not kept:
                    self._commit_op[ci] = 0
                    self._commit_tid[ci] = 0
                    self._commit_dt[ci] = 0.0
                    self._commit_stall_dt[ci] = 0.0
                    self._commit_was_working[ci] = False
                    self._commit_anchor[ci] = now_xyz[ci]
        else:
            self._commit_op = [0, 0]
            self._commit_tid = [0, 0]
            self._commit_dt = [0.0, 0.0]
            self._commit_stall_dt = [0.0, 0.0]
            self._commit_was_working = [False, False]
            self._commit_anchor = [None, None]

        # v4.13 teammate-intent token features: expose both chefs' latest decoded skill targets/status.
        apply_intent_features(
            obs_pair,
            ((op0, tid0, dx0, dz0), (op1, tid1, dx1, dz1)),
            skill_statuses,
            tuple(int(pls_now[ci].get("id") or 0) if ci < len(pls_now) else 0 for ci in range(2)),
            self._sym_id,
        )

        self._last_obs = obs_pair
        min_y_now = min((float(p["pos"][1]) for p in pls_now if p.get("pos") and len(p["pos"]) >= 3), default=0.0)
        incap_now = tuple(
            bool(pls_now[ci].get("incap", False)) if ci < len(pls_now) else False for ci in range(2)
        )
        if not any(incap_now):
            # Fallback for bridges without the `incap` field: deep below the initial floor.
            incap_now = tuple(
                bool(ci < len(pls_now) and pls_now[ci].get("pos") and float(pls_now[ci]["pos"][1]) < getattr(self, "_init_min_y", 0.0) - 1.5)
                for ci in range(2)
            )
        # Count fall EVENTS (transition into incapacitated), not steps spent falling.
        fell_now = any(incap_now[ci] and not self._prev_incap[ci] for ci in range(2))
        self._prev_incap = (bool(incap_now[0]), bool(incap_now[1]))
        info = {
            "scene": self._current_scene or "",
            "score": score,
            "deliveries": int(rnd.get("deliveries", 0) or 0),
            "combo": int(rnd.get("combo", 0) or 0),
            "time_remaining": t_rem,
            "fires": len(st.get("fires") or []),
            "step": self._step_count,
            "dt_used": dt_used,
            "ep_game_dt": self._ep_game_dt,
            "user_count": int(st.get("user_count", 0) or 0),
            "ops": (op0, op1),
            "changed": (chg0, chg1),
            "is_stagger_ep": self._is_stagger_ep,
            "skill_statuses": skill_statuses,
            "committed": tuple(committed_flags),
            "fell": fell_now,
            "incap": incap_now,
            "stall_masked": n_cd_masked,
            # Fraction of physically legal entity actions removed by the stall cooldown this step (v4.5 metric;
            # v4.4's `cd_masked` counted steps with >= 1 masked bit, which overstated the effect).
            "stall_masked_frac": float(n_cd_masked) / float(max(cd_legal_before, 1)),
            "min_y": min_y_now,
        }
        return obs_pair, reward, terminated, truncated, info

    def close(self, release_port: bool = True, for_respawn: bool = False) -> None:
        if not for_respawn:
            self._closing = True
        if self._cli is not None:
            try:
                self._cli.quit()
            except Exception:
                pass
            try:
                self._cli.close()
            except Exception:
                pass
            self._cli = None
        else:
            try:
                with socket.create_connection(("127.0.0.1", self.port), timeout=0.4) as s:
                    s.sendall(b"QUIT\n")
            except OSError:
                pass
        kill_flag = self._kill_file
        self._kill_file = None
        if kill_flag:
            try:
                with open(kill_flag, "w", encoding="utf-8") as kf:
                    kf.write("1\n")
            except OSError:
                pass
        if self._proc is not None:
            try:
                self._proc.wait(timeout=3.5)
            except Exception:
                try:
                    self._proc.terminate()
                except Exception:
                    pass
            self._proc = None
        if kill_flag:
            try:
                if os.path.exists(kill_flag):
                    os.unlink(kill_flag)
            except OSError:
                pass
        t_w = time.time()
        while _port_open(self.port) and time.time() - t_w < 3.0:
            try:
                with socket.create_connection(("127.0.0.1", self.port), timeout=0.25) as s:
                    s.sendall(b"QUIT\n")
            except OSError:
                pass
            time.sleep(0.15)
        if release_port and self._port_pool is not None and not _port_busy(self.port):
            self._port_pool.release(self.port)


class ParallelNativeRealVecEnv:
    """Fault-isolated N-instance headless Overcooked! 2 (2P Co-op) vectorized environment.

    Critical v4 correctness guarantees:
      - Dynamic port pool (8800..9600): deadlocked seccomp ports NEVER kill sibling workers!
      - Returns pre-reset `terminal_curiosity_state` and `final_obs` on done steps so GAE
        truncation bootstrapping and RND/NGU episodic novelty have ZERO cross-episode leakage!
    """

    def __init__(
        self,
        game_dir: str,
        num_envs: int,
        base_port: int = 8800,
        port_max: int = 9600,
        scenes: Sequence[str] = MVP_4_SCENES,
        max_skill_dt: float = 1.0,
        skill_timescale: float = 2.0,
        max_steps: int = 360,
        d4_augment: bool = True,
        max_rss_mb: float = 1500.0,
        pin_cores: bool = False,
        fake_nprocs: int = 2,
        stagger_episodes: bool = True,
        seed: int = 42,
        obs_version: str = "v413",
        sk_augment: bool = False,
    ):
        self.num_envs = int(num_envs)
        self.scenes = list(scenes)
        self.obs_version = str(obs_version)
        self.sk_augment = bool(sk_augment)
        self.port_pool = DynamicPortPool(port_min=base_port, port_max=port_max)
        self.envs: List[OC2NativeRealEnv] = []
        n_cpus = os.cpu_count() or 64
        for i in range(self.num_envs):
            core = (i % n_cpus) if (pin_cores and platform.system() == "Linux") else None
            if stagger_episodes and self.num_envs > 1:
                first_max = max(120, int(max_steps * (i + 1) / self.num_envs))
                rss_cap = max_rss_mb * (0.86 + 0.24 * (i / max(self.num_envs - 1, 1))) if max_rss_mb > 0 else 0.0
                jitter = 12
            else:
                first_max = max_steps
                rss_cap = max_rss_mb
                jitter = 0
            self.envs.append(
                OC2NativeRealEnv(
                    game_dir=game_dir,
                    port=base_port + i,
                    port_pool=self.port_pool,
                    scenes=self.scenes,
                    max_skill_dt=max_skill_dt,
                    skill_timescale=skill_timescale,
                    max_steps=max_steps,
                    d4_augment=d4_augment,
                    max_rss_mb=rss_cap,
                    cpu_core=core,
                    fake_nprocs=fake_nprocs,
                    first_ep_max_steps=first_max,
                    ep_jitter_steps=jitter,
                    seed=seed + i * 97,
                    obs_version=self.obs_version,
                    sk_augment=self.sk_augment,
                )
            )
        self._pool = concurrent.futures.ThreadPoolExecutor(max_workers=self.num_envs)
        self._sampler_lock = threading.Lock()

    @staticmethod
    def pack_obs(obs_pairs: List[List[NativeObsV4]]) -> Dict[str, np.ndarray]:
        E = len(obs_pairs)
        d_ent = int(obs_pairs[0][0].entities.shape[-1]) if E > 0 else D_ENT
        ego = np.zeros((E, 2, EGO_GRID_C, EGO_GRID_SZ, EGO_GRID_SZ), dtype=np.float32)
        ent = np.zeros((E, 2, MAX_ENT, d_ent), dtype=np.float32)
        emask = np.zeros((E, 2, MAX_ENT), dtype=bool)
        gvec = np.zeros((E, 2, D_GLOB), dtype=np.float32)
        amask = np.zeros((E, 2, MAX_ACTIONS), dtype=bool)
        cstate = np.zeros((E, NATIVE_CURIOSITY_DIM), dtype=np.float32)
        for i, pair in enumerate(obs_pairs):
            for p in range(2):
                ego[i, p] = pair[p].ego_grid
                ent[i, p] = pair[p].entities
                emask[i, p] = pair[p].entity_mask
                gvec[i, p] = pair[p].globals_vec
                amask[i, p] = pair[p].action_mask
            cstate[i] = pair[0].curiosity_state
        return {
            "ego_grid": ego,
            "entities": ent,
            "entity_mask": emask,
            "globals_vec": gvec,
            "action_mask": amask,
            "curiosity_state": cstate,
        }

    def reset(self, scene_list: Optional[Sequence[Optional[str]]] = None) -> Dict[str, np.ndarray]:
        boot_sem = threading.Semaphore(8)

        def _reset_i(i: int) -> List[NativeObsV4]:
            sc = scene_list[i] if (scene_list is not None and i < len(scene_list)) else None
            if self.envs[i]._proc is None:
                with boot_sem:
                    time.sleep(0.15 * (i % 8))
                    return self.envs[i].reset(scene=sc)
            return self.envs[i].reset(scene=sc)

        futs = [self._pool.submit(_reset_i, i) for i in range(self.num_envs)]
        obs_pairs = [f.result() for f in futs]
        return self.pack_obs(obs_pairs)

    def step(
        self,
        actions: np.ndarray,
        next_scenes: Optional[Sequence[Optional[str]]] = None,
        scene_sampler: Optional[Callable[[], str]] = None,
    ) -> Tuple[Dict[str, np.ndarray], np.ndarray, np.ndarray, np.ndarray, List[Dict[str, Any]]]:
        def _pick_scene(i: int) -> Optional[str]:
            if next_scenes is not None and i < len(next_scenes) and next_scenes[i] is not None:
                return next_scenes[i]
            if scene_sampler is not None:
                with self._sampler_lock:
                    return scene_sampler()
            return None

        def _step_i(i: int):
            try:
                obs_p, r, term, trunc, info = self.envs[i].step((int(actions[i, 0]), int(actions[i, 1])))
            except Exception as e:
                # Single-slot fault isolation: rotate port & recover cleanly without crashing siblings!
                prev_obs = self.envs[i]._last_obs
                info = {
                    "scene": self.envs[i]._current_scene or "",
                    "score": self.envs[i]._prev_score,
                    "deliveries": 0,
                    "dt_used": 0.0,
                    "error": str(e),
                    "is_stagger_ep": True,  # do not pollute PLR on crash
                    "terminal_curiosity_state": prev_obs[0].curiosity_state.copy() if prev_obs else np.zeros(NATIVE_CURIOSITY_DIM, dtype=np.float32),
                    "final_obs": prev_obs,
                }
                sc = _pick_scene(i)
                obs_p = self.envs[i].reset(scene=sc)
                return obs_p, 0.0, False, True, info

            info["terminal_curiosity_state"] = obs_p[0].curiosity_state.copy()
            if term or trunc:
                info["episode_score"] = info["score"]
                info["episode_deliveries"] = info["deliveries"]
                info["final_obs"] = obs_p  # pre-reset terminal obs for exact truncated bootstrap!
                sc = _pick_scene(i)
                obs_p = self.envs[i].reset(scene=sc)
            return obs_p, r, term, trunc, info

        futs = [self._pool.submit(_step_i, i) for i in range(self.num_envs)]
        out = [f.result() for f in futs]
        obs_pairs = [x[0] for x in out]
        rewards = np.array([x[1] for x in out], dtype=np.float32)
        terms = np.array([x[2] for x in out], dtype=bool)
        truncs = np.array([x[3] for x in out], dtype=bool)
        infos = [x[4] for x in out]
        return self.pack_obs(obs_pairs), rewards, terms, truncs, infos

    def get_final_obs_batch(
        self, trunc_idxs: Sequence[int], infos: Sequence[Dict[str, Any]]
    ) -> Optional[Dict[str, np.ndarray]]:
        valid = [infos[i]["final_obs"] for i in trunc_idxs if infos[i].get("final_obs") is not None]
        if not valid:
            return None
        return self.pack_obs(valid)

    def get_total_rss_mb(self) -> float:
        return float(sum(_read_rss_mb(e._proc.pid) for e in self.envs if e._proc is not None))

    def close(self) -> None:
        futs = [self._pool.submit(e.close) for e in self.envs]
        for f in futs:
            try:
                f.result(timeout=6.0)
            except Exception:
                pass
        self._pool.shutdown(wait=False)


def _shm_layout(E: int, d_ent: int = D_ENT) -> Tuple[int, Dict[str, Tuple[int, Tuple[int, ...], Any]]]:
    """Compute 8-byte-aligned SharedMemory layout for zero-copy multi-process v4 observations."""
    specs = [
        ("ego_grid", (E, 2, EGO_GRID_C, EGO_GRID_SZ, EGO_GRID_SZ), np.float32),
        ("entities", (E, 2, MAX_ENT, int(d_ent)), np.float32),
        ("entity_mask", (E, 2, MAX_ENT), np.bool_),
        ("globals_vec", (E, 2, D_GLOB), np.float32),
        ("action_mask", (E, 2, MAX_ACTIONS), np.bool_),
        ("curiosity_state", (E, NATIVE_CURIOSITY_DIM), np.float32),
        ("term_curiosity", (E, NATIVE_CURIOSITY_DIM), np.float32),
        ("final_ego_grid", (E, 2, EGO_GRID_C, EGO_GRID_SZ, EGO_GRID_SZ), np.float32),
        ("final_entities", (E, 2, MAX_ENT, int(d_ent)), np.float32),
        ("final_entity_mask", (E, 2, MAX_ENT), np.bool_),
        ("final_globals_vec", (E, 2, D_GLOB), np.float32),
    ]
    layout: Dict[str, Tuple[int, Tuple[int, ...], Any]] = {}
    off = 0
    for name, shape, dtype in specs:
        off = (off + 7) & ~7
        nbytes = int(np.prod(shape)) * np.dtype(dtype).itemsize
        layout[name] = (off, shape, dtype)
        off += nbytes
    return max(off, 64), layout


def _attach_shm_views(buf: memoryview, layout: Dict[str, Tuple[int, Tuple[int, ...], Any]]) -> Dict[str, np.ndarray]:
    views: Dict[str, np.ndarray] = {}
    for name, (off, shape, dtype) in layout.items():
        views[name] = np.ndarray(shape, dtype=dtype, buffer=buf, offset=off)
    return views


def _shard_worker_main(
    conn,
    shm_name: str,
    total_envs: int,
    s0: int,
    s1: int,
    shard_idx: int,
    env_kwargs: Dict[str, Any],
) -> None:
    """Independent OS process owning a slice [s0:s1] of Unity instances (ZERO Python GIL contention!)."""
    shm = shared_memory.SharedMemory(name=shm_name)
    d_ent = ent_dim_for_version(str(env_kwargs.get("obs_version", "v413")))
    _, layout = _shm_layout(total_envs, d_ent=d_ent)
    views = _attach_shm_views(shm.buf, layout)
    local_n = s1 - s0

    port_pool = DynamicPortPool(port_min=env_kwargs["port_min"], port_max=env_kwargs["port_max"])
    envs: List[OC2NativeRealEnv] = []
    for loc_i in range(local_n):
        g_i = s0 + loc_i
        stagger = bool(env_kwargs["stagger_episodes"])
        max_steps = int(env_kwargs["max_steps"])
        max_rss = float(env_kwargs["max_rss_mb"])
        if stagger and total_envs > 1:
            first_max = max(120, int(max_steps * (g_i + 1) / total_envs))
            rss_cap = max_rss * (0.86 + 0.24 * (g_i / max(total_envs - 1, 1))) if max_rss > 0 else 0.0
            jitter = 12
        else:
            first_max = max_steps
            rss_cap = max_rss
            jitter = 0
        envs.append(
            OC2NativeRealEnv(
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
                first_ep_max_steps=first_max,
                ep_jitter_steps=jitter,
                seed=int(env_kwargs["seed"]) + g_i * 97,
                obs_version=str(env_kwargs.get("obs_version", "v413")),
                sk_augment=bool(env_kwargs.get("sk_augment", False)),
            )
        )

    pool = concurrent.futures.ThreadPoolExecutor(max_workers=max(1, local_n))

    def _write_obs(g_i: int, pair: List[NativeObsV4]) -> None:
        for p in range(2):
            views["ego_grid"][g_i, p] = pair[p].ego_grid
            views["entities"][g_i, p] = pair[p].entities
            views["entity_mask"][g_i, p] = pair[p].entity_mask
            views["globals_vec"][g_i, p] = pair[p].globals_vec
            views["action_mask"][g_i, p] = pair[p].action_mask
        views["curiosity_state"][g_i] = pair[0].curiosity_state

    def _write_final(g_i: int, pair: List[NativeObsV4]) -> None:
        for p in range(2):
            views["final_ego_grid"][g_i, p] = pair[p].ego_grid
            views["final_entities"][g_i, p] = pair[p].entities
            views["final_entity_mask"][g_i, p] = pair[p].entity_mask
            views["final_globals_vec"][g_i, p] = pair[p].globals_vec

    try:
        while True:
            msg = conn.recv()
            cmd = msg[0]
            if cmd == "RESET":
                scene_slice = msg[1]
                # Gentle stagger across shards & local slots to prevent 48-way Mono cold-boot stampede
                boot_sem = threading.Semaphore(2)

                def _reset_loc(loc_i: int) -> None:
                    sc = scene_slice[loc_i] if scene_slice is not None else None
                    if envs[loc_i]._proc is None:
                        with boot_sem:
                            time.sleep(0.18 * (shard_idx % 6) + 0.12 * loc_i)
                            pair = envs[loc_i].reset(scene=sc)
                    else:
                        pair = envs[loc_i].reset(scene=sc)
                    _write_obs(s0 + loc_i, pair)

                futs = [pool.submit(_reset_loc, li) for li in range(local_n)]
                for f in futs:
                    f.result()
                rss_mb = float(sum(_read_rss_mb(e._proc.pid) for e in envs if e._proc is not None))
                conn.send(("OK", rss_mb))

            elif cmd == "STEP":
                acts_slice = msg[1]      # (local_n, 2) int64
                cand_scenes = msg[2]     # List[Optional[str]] len local_n

                def _step_loc(loc_i: int):
                    g_i = s0 + loc_i
                    try:
                        obs_p, r, term, trunc, info = envs[loc_i].step((int(acts_slice[loc_i, 0]), int(acts_slice[loc_i, 1])))
                    except Exception as e:
                        prev_obs = envs[loc_i]._last_obs
                        if prev_obs is not None:
                            views["term_curiosity"][g_i] = prev_obs[0].curiosity_state
                            _write_final(g_i, prev_obs)
                        else:
                            views["term_curiosity"][g_i].fill(0.0)
                        light_info = {
                            "scene": envs[loc_i]._current_scene or "",
                            "score": envs[loc_i]._prev_score,
                            "deliveries": 0,
                            "dt_used": 0.0,
                            "error": str(e),
                            "is_stagger_ep": True,
                            "has_final_obs": prev_obs is not None,
                        }
                        sc = cand_scenes[loc_i] if cand_scenes is not None else None
                        obs_p = envs[loc_i].reset(scene=sc)
                        _write_obs(g_i, obs_p)
                        return 0.0, False, True, light_info

                    views["term_curiosity"][g_i] = obs_p[0].curiosity_state
                    light_info = {
                        "scene": info["scene"],
                        "score": info["score"],
                        "deliveries": info["deliveries"],
                        "dt_used": info["dt_used"],
                        "ops": info["ops"],
                        "changed": info["changed"],
                        "is_stagger_ep": info["is_stagger_ep"],
                        "has_final_obs": False,
                    }
                    if term or trunc:
                        light_info["episode_score"] = info["score"]
                        light_info["episode_deliveries"] = info["deliveries"]
                        if trunc:
                            _write_final(g_i, obs_p)
                            light_info["has_final_obs"] = True
                        sc = cand_scenes[loc_i] if cand_scenes is not None else None
                        obs_p = envs[loc_i].reset(scene=sc)
                    _write_obs(g_i, obs_p)
                    return float(r), bool(term), bool(trunc), light_info

                futs = [pool.submit(_step_loc, li) for li in range(local_n)]
                res = [f.result() for f in futs]
                rss_mb = float(sum(_read_rss_mb(e._proc.pid) for e in envs if e._proc is not None))
                conn.send(("OK", res, rss_mb))

            elif cmd == "CLOSE":
                break
    except EOFError:
        pass
    finally:
        futs = [pool.submit(e.close) for e in envs]
        for f in futs:
            try:
                f.result(timeout=6.0)
            except Exception:
                pass
        pool.shutdown(wait=False)
        try:
            shm.close()
        except Exception:
            pass
        try:
            conn.send(("CLOSED",))
        except Exception:
            pass
        try:
            conn.close()
        except Exception:
            pass


class ShardedSubprocNativeVecEnv:
    """Zero-GIL, Zero-Copy SharedMemory Multi-Process VecEnv for 16–64 Real Headless Unity Instances.

    Eliminates the 117ms/step Python GIL bottleneck by running `num_proc_shards` independent OS worker
    processes (each owning 3–5 Unity instances) that parse JSON and build `NativeObsV4` tensors in true
    parallel and write straight into a single pre-allocated SharedMemory buffer.
    """

    def __init__(
        self,
        game_dir: str,
        num_envs: int,
        base_port: int = 8810,
        port_max: int = 9600,
        scenes: Sequence[str] = MVP_4_SCENES,
        max_skill_dt: float = 1.0,
        skill_timescale: float = 2.0,
        max_steps: int = 360,
        d4_augment: bool = True,
        max_rss_mb: float = 1500.0,
        pin_cores: bool = False,
        fake_nprocs: int = 2,
        stagger_episodes: bool = True,
        num_proc_shards: int = 0,
        seed: int = 42,
        obs_version: str = "v413",
        sk_augment: bool = False,
    ):
        self.num_envs = int(num_envs)
        self.scenes = list(scenes)
        self.obs_version = str(obs_version)
        self.sk_augment = bool(sk_augment)
        self.d_ent = ent_dim_for_version(self.obs_version)
        if num_proc_shards <= 0:
            # Target ~3–4 Unity envs per Python process (e.g. 48 envs -> 12 processes, 24 envs -> 8 processes)
            num_proc_shards = max(1, min(self.num_envs, (self.num_envs + 3) // 4))
        self.num_shards = min(int(num_proc_shards), self.num_envs)

        nbytes, self._layout = _shm_layout(self.num_envs, d_ent=self.d_ent)
        self._shm = shared_memory.SharedMemory(create=True, size=nbytes)
        self._views = _attach_shm_views(self._shm.buf, self._layout)
        self._obs_dict = {
            "ego_grid": self._views["ego_grid"],
            "entities": self._views["entities"],
            "entity_mask": self._views["entity_mask"],
            "globals_vec": self._views["globals_vec"],
            "action_mask": self._views["action_mask"],
            "curiosity_state": self._views["curiosity_state"],
        }
        self._total_rss_mb: float = 0.0
        self._closed: bool = False

        ctx = mp.get_context("spawn")
        self._conns: List[Any] = []
        self._procs: List[Any] = []
        self._slices: List[Tuple[int, int]] = []

        total_ports = max(self.num_envs * 2, int(port_max) - int(base_port) + 1)
        port_stride = max(4, total_ports // self.num_shards)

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
                "scenes": self.scenes,
                "max_skill_dt": float(max_skill_dt),
                "skill_timescale": float(skill_timescale),
                "max_steps": int(max_steps),
                "d4_augment": bool(d4_augment),
                "max_rss_mb": float(max_rss_mb),
                "fake_nprocs": int(fake_nprocs),
                "stagger_episodes": bool(stagger_episodes),
                "seed": int(seed),
                "obs_version": self.obs_version,
                "sk_augment": self.sk_augment,
            }
            p = ctx.Process(
                target=_shard_worker_main,
                args=(child_conn, self._shm.name, self.num_envs, s0, s1, s_idx, env_kw),
                daemon=False,
            )
            p.start()
            child_conn.close()
            self._conns.append(parent_conn)
            self._procs.append(p)

    def reset(self, scene_list: Optional[Sequence[Optional[str]]] = None) -> Dict[str, np.ndarray]:
        for s_idx, (s0, s1) in enumerate(self._slices):
            sc_slice = list(scene_list[s0:s1]) if scene_list is not None else None
            self._conns[s_idx].send(("RESET", sc_slice))
        rss = 0.0
        for s_idx in range(self.num_shards):
            tag, shard_rss = self._conns[s_idx].recv()
            assert tag == "OK"
            rss += float(shard_rss)
        self._total_rss_mb = rss
        return self._obs_dict

    def step(
        self,
        actions: np.ndarray,
        next_scenes: Optional[Sequence[Optional[str]]] = None,
        scene_sampler: Optional[Callable[[], str]] = None,
    ) -> Tuple[Dict[str, np.ndarray], np.ndarray, np.ndarray, np.ndarray, List[Dict[str, Any]]]:
        cand_all: Optional[List[Optional[str]]] = None
        if next_scenes is not None:
            cand_all = [next_scenes[i] if i < len(next_scenes) else None for i in range(self.num_envs)]
        elif scene_sampler is not None:
            cand_all = [scene_sampler() for _ in range(self.num_envs)]

        for s_idx, (s0, s1) in enumerate(self._slices):
            cs = cand_all[s0:s1] if cand_all is not None else None
            self._conns[s_idx].send(("STEP", np.asarray(actions[s0:s1], dtype=np.int64), cs))

        rewards = np.zeros(self.num_envs, dtype=np.float32)
        terms = np.zeros(self.num_envs, dtype=bool)
        truncs = np.zeros(self.num_envs, dtype=bool)
        infos: List[Dict[str, Any]] = [{} for _ in range(self.num_envs)]
        rss = 0.0
        term_cs = self._views["term_curiosity"]

        for s_idx, (s0, s1) in enumerate(self._slices):
            tag, res, shard_rss = self._conns[s_idx].recv()
            assert tag == "OK"
            rss += float(shard_rss)
            for loc_i, (r, tm, tr, inf) in enumerate(res):
                g_i = s0 + loc_i
                rewards[g_i] = r
                terms[g_i] = tm
                truncs[g_i] = tr
                inf["terminal_curiosity_state"] = term_cs[g_i].copy()
                infos[g_i] = inf

        self._total_rss_mb = rss
        return self._obs_dict, rewards, terms, truncs, infos

    def get_final_obs_batch(
        self, trunc_idxs: Sequence[int], infos: Sequence[Dict[str, Any]]
    ) -> Optional[Dict[str, np.ndarray]]:
        valid = [int(i) for i in trunc_idxs if infos[int(i)].get("has_final_obs", False)]
        if not valid:
            return None
        idx_arr = np.asarray(valid, dtype=np.int64)
        return {
            "ego_grid": self._views["final_ego_grid"][idx_arr].copy(),
            "entities": self._views["final_entities"][idx_arr].copy(),
            "entity_mask": self._views["final_entity_mask"][idx_arr].copy(),
            "globals_vec": self._views["final_globals_vec"][idx_arr].copy(),
        }

    def get_total_rss_mb(self) -> float:
        return float(self._total_rss_mb)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for c in self._conns:
            try:
                c.send(("CLOSE",))
            except Exception:
                pass
        for c in self._conns:
            try:
                if c.poll(8.0):
                    c.recv()
            except Exception:
                pass
            try:
                c.close()
            except Exception:
                pass
        for p in self._procs:
            try:
                p.join(timeout=8.0)
                if p.is_alive():
                    p.terminate()
                    p.join(timeout=2.0)
            except Exception:
                pass
        try:
            self._shm.close()
        except Exception:
            pass
        try:
            self._shm.unlink()
        except Exception:
            pass


def make_native_vec_env(
    game_dir: str,
    num_envs: int,
    base_port: int = 8810,
    port_max: int = 9600,
    scenes: Sequence[str] = MVP_4_SCENES,
    max_skill_dt: float = 1.0,
    skill_timescale: float = 2.0,
    max_steps: int = 360,
    d4_augment: bool = True,
    max_rss_mb: float = 1500.0,
    pin_cores: bool = False,
    fake_nprocs: int = 2,
    stagger_episodes: bool = True,
    use_subproc: bool = True,
    num_proc_shards: int = 0,
    seed: int = 42,
    obs_version: str = "v413",
    sk_augment: bool = False,
):
    """Create ShardedSubprocNativeVecEnv (zero-GIL) for >=4 envs, else in-process ParallelNativeRealVecEnv."""
    if use_subproc and int(num_envs) >= 4:
        return ShardedSubprocNativeVecEnv(
            game_dir=game_dir,
            num_envs=num_envs,
            base_port=base_port,
            port_max=port_max,
            scenes=scenes,
            max_skill_dt=max_skill_dt,
            skill_timescale=skill_timescale,
            max_steps=max_steps,
            d4_augment=d4_augment,
            max_rss_mb=max_rss_mb,
            pin_cores=pin_cores,
            fake_nprocs=fake_nprocs,
            stagger_episodes=stagger_episodes,
            num_proc_shards=num_proc_shards,
            seed=seed,
            obs_version=obs_version,
            sk_augment=sk_augment,
        )
    return ParallelNativeRealVecEnv(
        game_dir=game_dir,
        num_envs=num_envs,
        base_port=base_port,
        port_max=port_max,
        scenes=scenes,
        max_skill_dt=max_skill_dt,
        skill_timescale=skill_timescale,
        max_steps=max_steps,
        d4_augment=d4_augment,
        max_rss_mb=max_rss_mb,
        pin_cores=pin_cores,
        fake_nprocs=fake_nprocs,
        stagger_episodes=stagger_episodes,
        seed=seed,
        obs_version=obs_version,
        sk_augment=sk_augment,
    )

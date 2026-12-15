"""Self-Imitation Learning success replay (Oh et al. 2018, "Self-Imitation Learning") for the async v4 trainer.

Motivation (v4.10-v4.12 audit): hard scenes (s_balloon_2_2, s_city_h8, s_sushi_5_1, MovingPlatform4, ...)
repeatedly produce rare delivering episodes, but on-policy PPO uses each one for 4 epochs and discards it, and
GAE(lambda) only credits ~20 steps before the delivery. SIL keeps the best delivering episodes per scene and
adds  L = -log pi(a|s) * max(R - V(s), 0) + 0.5 * beta * max(R - V(s), 0)^2  with full-episode Monte-Carlo
returns R, so the whole 100-300 step logistics chain that led to the delivery keeps receiving credit until the
critic catches up (at which point max(R - V, 0) -> 0 and the loss switches itself off).

Task-agnostic: no reward shaping, no scene heuristics. Episodes are kept iff they contain >= 1 positive
extrinsic reward (a real score increase), ranked per scene by real game score.
"""
from __future__ import annotations

import random
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

# Per-step arrays stitched into episodes (leading dim = time).
SIL_KEYS: Tuple[str, ...] = ("ego_grid", "entities", "entity_mask", "globals_vec", "action_mask", "h_in", "actions")


class SILEpisode:
    __slots__ = ("scene", "score", "deliveries", "data", "returns", "length")

    def __init__(self, scene: str, score: float, deliveries: float, data: Dict[str, np.ndarray], returns: np.ndarray):
        self.scene = scene
        self.score = float(score)
        self.deliveries = float(deliveries)
        self.data = data
        self.returns = returns
        self.length = int(returns.shape[0])


class SILReplay:
    """Per-env episode stitcher over async T-step chunks + per-scene top-K delivering-episode buffer."""

    def __init__(
        self,
        gamma: float = 0.995,
        dt_ref: float = 0.65,
        top_k: int = 8,
        min_len: int = 16,
        max_ep_steps: int = 4000,
        seed: int = 0,
        scenes: Optional[Sequence[str]] = None,
    ):
        self.gamma = float(gamma)
        self.dt_ref = float(dt_ref)
        self.top_k = int(top_k)
        self.min_len = int(min_len)
        self.max_ep_steps = int(max_ep_steps)
        self.rng = random.Random(seed)
        # Optional whitelist: only store delivering episodes of these scenes (e.g. the Tier-3 frontier).
        self.scene_filter: Optional[set] = set(scenes) if scenes else None
        # Per-env pending episode: list of per-step segment dicts + rewards/dt/terminated pieces
        self._pend: Dict[int, Dict[str, List[np.ndarray]]] = {}
        self._last_fp: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
        self.buffers: Dict[str, List[SILEpisode]] = {}
        # Diagnostics
        self.n_eps_seen = 0
        self.n_eps_success = 0
        self.n_eps_inserted = 0
        self.n_gaps = 0
        self.n_mismatch = 0

    def set_scene_filter(self, scenes: Optional[Sequence[str]]) -> None:
        """Replace the whitelist (already-stored episodes of dropped scenes are kept until evicted)."""
        self.scene_filter = set(scenes) if scenes else None

    # ------------------------------------------------------------------ ingestion
    def _reset_pending(self, gid: int) -> None:
        self._pend[gid] = {k: [] for k in SIL_KEYS + ("r_ext", "dt", "terminated")}

    def _pending_len(self, gid: int) -> int:
        p = self._pend.get(gid)
        return int(sum(x.shape[0] for x in p["r_ext"])) if p else 0

    def ingest_chunk(
        self,
        gid: int,
        chunk: Dict[str, np.ndarray],
        r_ext: np.ndarray,
        dt_used: np.ndarray,
        terminated: np.ndarray,
        truncated: np.ndarray,
        ep_records: Sequence[Sequence[Any]],
        last_entities: np.ndarray,
        last_globals: np.ndarray,
    ) -> None:
        """Append one length-T chunk of env `gid` (arrays are COPIED; caller may release SHM afterwards)."""
        gid = int(gid)
        T = int(r_ext.shape[0])
        # Continuity: step-0 obs of this chunk must equal the post-final-step obs of this env's previous chunk.
        fp = self._last_fp.get(gid)
        if fp is not None and gid in self._pend:
            if not (np.array_equal(fp[0], chunk["entities"][0]) and np.array_equal(fp[1], chunk["globals_vec"][0])):
                self.n_gaps += 1
                self._reset_pending(gid)
                self._pend[gid]["_skip"] = [np.zeros(1)]  # drop partial episode until next boundary
        self._last_fp[gid] = (np.array(last_entities, copy=True), np.array(last_globals, copy=True))
        if gid not in self._pend:
            # First chunk seen for this env: we joined mid-episode -> skip until the first boundary.
            self._reset_pending(gid)
            self._pend[gid]["_skip"] = [np.zeros(1)]

        done = np.logical_or(terminated, truncated)
        recs = list(ep_records)
        n_done = int(done.sum())
        recs_ok = len(recs) == n_done
        if not recs_ok:
            self.n_mismatch += 1
        rec_i = 0
        t0 = 0
        for t in range(T):
            if not done[t]:
                continue
            self._append(gid, chunk, r_ext, dt_used, terminated, t0, t + 1)
            rec = recs[rec_i] if (recs_ok and rec_i < len(recs)) else None
            rec_i += 1
            self._finalize(gid, rec)
            self._reset_pending(gid)
            t0 = t + 1
        if t0 < T:
            self._append(gid, chunk, r_ext, dt_used, terminated, t0, T)
            if self._pending_len(gid) > self.max_ep_steps:
                self._reset_pending(gid)
                self._pend[gid]["_skip"] = [np.zeros(1)]

    def _append(self, gid: int, chunk: Dict[str, np.ndarray], r_ext, dt_used, terminated, a: int, b: int) -> None:
        p = self._pend[gid]
        if "_skip" in p:
            return
        for k in SIL_KEYS:
            p[k].append(np.array(chunk[k][a:b], copy=True))
        p["r_ext"].append(np.array(r_ext[a:b], dtype=np.float32, copy=True))
        p["dt"].append(np.array(dt_used[a:b], dtype=np.float32, copy=True))
        p["terminated"].append(np.array(terminated[a:b], dtype=bool, copy=True))

    def _finalize(self, gid: int, rec: Optional[Sequence[Any]]) -> None:
        p = self._pend.get(gid)
        if p is None or "_skip" in p or not p["r_ext"]:
            return
        self.n_eps_seen += 1
        r = np.concatenate(p["r_ext"])
        if not np.any(r > 1e-6) or rec is None:
            return
        if self.scene_filter is not None and str(rec[0]) not in self.scene_filter:
            return
        self.n_eps_success += 1
        L = int(r.shape[0])
        if L < self.min_len:
            return
        dt = np.concatenate(p["dt"])
        term = np.concatenate(p["terminated"])
        # Exact semi-MDP Monte-Carlo return (same continuous-time discount as the GAE stream); truncated
        # episodes bootstrap 0 -> R is a lower bound, which is what SIL's max(R - V, 0) wants.
        g_t = np.power(np.float32(self.gamma), np.maximum(dt, 1e-3) / np.float32(self.dt_ref)).astype(np.float32)
        R = np.zeros(L, dtype=np.float32)
        acc = 0.0
        for t in range(L - 1, -1, -1):
            if term[t] and t == L - 1:
                acc = 0.0
            acc = float(r[t]) + float(g_t[t]) * acc
            R[t] = acc
        data = {k: np.concatenate(p[k]) for k in SIL_KEYS}
        scene, score = str(rec[0]), float(rec[1])
        deliv = float(rec[2]) if len(rec) > 2 else float(np.sum(r > 1e-6))
        if not scene:
            return
        if self.scene_filter is not None and scene not in self.scene_filter:
            return
        ep = SILEpisode(scene, score, deliv, data, R)
        lst = self.buffers.setdefault(scene, [])
        if len(lst) < self.top_k:
            lst.append(ep)
            self.n_eps_inserted += 1
        else:
            worst = min(range(len(lst)), key=lambda i: lst[i].score)
            if ep.score >= lst[worst].score:
                lst[worst] = ep
                self.n_eps_inserted += 1
        lst.sort(key=lambda e: -e.score)

    # ------------------------------------------------------------------ sampling
    def num_episodes(self) -> int:
        return int(sum(len(v) for v in self.buffers.values()))

    def summary(self) -> Dict[str, Any]:
        return {
            "sil_eps": self.num_episodes(),
            "sil_scenes": len(self.buffers),
            "sil_seen": self.n_eps_seen,
            "sil_succ": self.n_eps_success,
            "sil_ins": self.n_eps_inserted,
            "sil_gaps": self.n_gaps,
            "sil_mismatch": self.n_mismatch,
            "sil_by_scene": {s: [len(v), round(v[0].score, 1) if v else 0.0] for s, v in sorted(self.buffers.items())},
        }

    def sample(self, n_chunks: int, chunk_len: int) -> Optional[Dict[str, np.ndarray]]:
        """Scene-balanced chunk sample -> arrays shaped (n, L, 2, ...) mirroring the PPO chunk layout."""
        scenes = [s for s, v in self.buffers.items() if any(e.length >= chunk_len for e in v)]
        if not scenes:
            return None
        out: Dict[str, List[np.ndarray]] = {k: [] for k in SIL_KEYS}
        h0, rets, rst = [], [], []
        for _ in range(int(n_chunks)):
            sc = self.rng.choice(scenes)
            eps = [e for e in self.buffers[sc] if e.length >= chunk_len]
            ep = self.rng.choice(eps)
            t0 = self.rng.randint(0, ep.length - chunk_len)
            for k in SIL_KEYS:
                if k == "h_in":
                    continue
                out[k].append(ep.data[k][t0 : t0 + chunk_len])
            h = ep.data["h_in"][t0].copy()
            r0 = np.zeros(chunk_len, dtype=np.float32)
            if t0 == 0:
                r0[0] = 1.0  # episode start: GRU starts from zeros (forward_seq applies the reset)
            h0.append(h)
            rst.append(r0)
            rets.append(ep.returns[t0 : t0 + chunk_len])
        res = {k: np.stack(v, axis=0) for k, v in out.items() if k != "h_in"}
        res["h0"] = np.stack(h0, axis=0)        # (n, 2, H)
        res["resets"] = np.stack(rst, axis=0)    # (n, L)
        res["returns"] = np.stack(rets, axis=0)  # (n, L)
        return res

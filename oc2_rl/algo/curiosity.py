"""Task-Agnostic Dual-Timescale Intrinsic Curiosity (Ch 12.1: RND x Episodic NGU).

Strictly follows Hands-on Modern RL Ch 12.1 (Burda et al. 2018 RND + Badia et al. 2020 NGU):
  - Life-long novelty r_RND(z): MSE between a trainable predictor MLP and a frozen random
    target MLP over noise-free kitchen physical state z (zero clock timers -> zero Noisy TV!).
  - Episodic novelty r_ep(z): kNN distance in an episodic memory ring buffer per parallel env
    so revisiting the same state within an episode rapidly exhausts intrinsic reward.
  - Combined intrinsic reward: r_int = r_ep(z) * clip(r_RND_norm(z), 0.0, 5.0).
  - ZERO domain heuristics, ZERO recipe-specific rewards — works identically on every Overcooked! 2 mechanic!
"""
from __future__ import annotations

import math
from typing import List, Sequence, Tuple
import numpy as np
import torch
import torch.nn as nn


class EpisodicNoveltyTracker:
    """Per-environment episodic kNN novelty memory (NGU short-term exhaustible exploration).

    Strictly zero-revisit: revisiting an already-visited milestone fingerprint `z` within the
    same episode returns `0.0` and does NOT consume a ring-buffer slot, closing all reversible
    `A <-> B` ping-pong curiosity exploits (pot-to-pot pouring, board lift/drop, platform jiggle,
    trash-bin cycling) across every level.
    """

    def __init__(
        self,
        num_envs: int,
        state_dim: int,
        capacity: int = 128,
        k: int = 5,
        c: float = 0.05,
        revisit_tol: float = 1e-4,
    ):
        self.num_envs = num_envs
        self.state_dim = state_dim
        self.capacity = capacity
        self.k = k
        self.c = c
        self.revisit_tol = float(revisit_tol)
        self._mem = np.zeros((num_envs, capacity, state_dim), dtype=np.float32)
        self._len = np.zeros((num_envs,), dtype=np.int32)
        self._ptr = np.zeros((num_envs,), dtype=np.int32)
        # Unbounded per-episode visited fingerprint set so ring wraparound never resurrects old states
        self._seen: list[set[bytes]] = [set() for _ in range(num_envs)]

    def reset_env(self, env_idx: int) -> None:
        e = int(env_idx)
        self._len[e] = 0
        self._ptr[e] = 0
        self._seen[e].clear()

    @staticmethod
    def _quant_key(z: np.ndarray) -> bytes:
        # Quantize to 1e-3 grid (matches discrete-milestone `delta_cs > 1e-3` gate)
        return np.rint(z * 1000.0).astype(np.int32).tobytes()

    def score_and_add_one(self, env_idx: int, z: np.ndarray) -> float:
        """Compute episodic novelty r_ep in {0.0} U [0.05, 1.5] for a single env slot and insert if novel."""
        e = int(env_idx)
        zf = np.asarray(z, dtype=np.float32)
        key = self._quant_key(zf)
        if key in self._seen[e]:
            return 0.0

        n = int(self._len[e])
        val = 1.0
        if n > 0:
            mem = self._mem[e, :n]
            d2 = np.sum((mem - zf[None, :]) ** 2, axis=-1)
            if float(np.min(d2)) < self.revisit_tol * self.revisit_tol:
                self._seen[e].add(key)
                return 0.0
            if n > self.k:
                top_d2 = np.partition(d2, self.k)[: self.k]
            else:
                top_d2 = d2
            eps = 0.02
            sim_sum = float(np.sum(eps / (top_d2 + eps)))
            val = float(1.0 / (math.sqrt(sim_sum) + self.c))

        self._seen[e].add(key)
        p = int(self._ptr[e])
        self._mem[e, p] = zf
        self._ptr[e] = (p + 1) % self.capacity
        if n < self.capacity:
            self._len[e] = n + 1
        return float(np.clip(val * 0.5, 0.05, 1.5))

    def score_and_add(self, z_batch: np.ndarray) -> np.ndarray:
        """Compute episodic novelty r_ep in [0.05, 1.5] for batch (E, D) and insert into episodic memory."""
        E = z_batch.shape[0]
        out = np.empty((E,), dtype=np.float32)
        for e in range(E):
            out[e] = self.score_and_add_one(e, z_batch[e])
        return out


class RNDModule(nn.Module):
    """Random Network Distillation (Burda et al. 2018) with ZERO Dropout."""

    def __init__(self, in_dim: int = 48, feat_dim: int = 128, lr: float = 3e-4, min_rms: float = 0.25):
        super().__init__()
        self.in_dim = in_dim
        self.feat_dim = feat_dim
        self.min_rms = float(min_rms)

        # Frozen random target network (never updated!)
        self.target = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.LeakyReLU(0.1),
            nn.Linear(128, 128),
            nn.LeakyReLU(0.1),
            nn.Linear(128, feat_dim),
        )
        for p in self.target.parameters():
            p.requires_grad_(False)

        # Trainable predictor network
        self.predictor = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.GELU(),
            nn.Linear(128, 128),
            nn.GELU(),
            nn.Linear(128, feat_dim),
        )
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=math.sqrt(2.0))
                nn.init.zeros_(m.bias)

        self.register_buffer("obs_mean", torch.zeros(in_dim))
        self.register_buffer("obs_var", torch.ones(in_dim))
        self.register_buffer("obs_count", torch.tensor(1e-4))
        self.register_buffer("rew_var", torch.ones(1))
        self.register_buffer("rew_count", torch.tensor(1e-4))
        # Centered running stats of the raw prediction error for the NGU life-long modulator
        # alpha = clip(1 + (err - mu) / sigma, 1, L) (Badia et al. 2020).
        self.register_buffer("err_mean", torch.zeros(1))
        self.register_buffer("err_var", torch.ones(1))
        self.register_buffer("err_count", torch.zeros(1))
        self.max_modulator = 5.0

        self.optimizer = torch.optim.Adam(self.predictor.parameters(), lr=lr, eps=1e-5)

    @torch.no_grad()
    def _normalize_obs(self, z: torch.Tensor) -> torch.Tensor:
        std = torch.sqrt(self.obs_var.clamp_min(1e-4))
        return ((z - self.obs_mean) / std).clamp(-5.0, 5.0)

    @torch.no_grad()
    def update_obs_stats(self, z: torch.Tensor) -> None:
        flat = z.detach().reshape(-1, self.in_dim).float()
        if flat.shape[0] < 2:
            return
        b_mean = flat.mean(dim=0)
        b_var = flat.var(dim=0, unbiased=False)
        b_cnt = float(flat.shape[0])
        delta = b_mean - self.obs_mean
        tot = self.obs_count + b_cnt
        new_mean = self.obs_mean + delta * (b_cnt / tot)
        m2 = self.obs_var * self.obs_count + b_var * b_cnt + delta.pow(2) * (self.obs_count * b_cnt / tot)
        self.obs_mean.copy_(new_mean)
        self.obs_var.copy_(m2 / tot)
        self.obs_count.copy_(tot)

    @torch.no_grad()
    def warmup_stats(self, z: torch.Tensor) -> None:
        """Initialize obs & RMS scale once before Update 1 so r_int is unit-scaled from step 0."""
        self.update_obs_stats(z)
        zn = self._normalize_obs(z.detach().reshape(-1, self.in_dim).float())
        raw_err = (self.predictor(zn) - self.target(zn)).pow(2).mean(dim=-1)
        b_ms = raw_err.pow(2).mean().clamp_min(1e-4)
        self.rew_var.copy_(b_ms.view(1))
        self.rew_count.fill_(1.0)
        self.err_mean.copy_(raw_err.mean().view(1))
        self.err_var.copy_(raw_err.var(unbiased=False).clamp_min(1e-8).view(1))
        self.err_count.fill_(1.0)

    @torch.no_grad()
    def compute_modulator(self, z: torch.Tensor) -> torch.Tensor:
        """NGU life-long novelty modulator alpha = clip(1 + (err - mu_err) / sigma_err, 1, L).

        Unlike a plain `err / rms` product, alpha only AMPLIFIES episodic novelty for life-long rare states
        and never multiplies it towards 0 once the predictor has learned common milestones (which collapsed
        v4.3's r_int to ~0.01 and left 10-15 of 32 trajectories with zero intrinsic signal).
        """
        orig_shape = z.shape[:-1]
        zn = self._normalize_obs(z.reshape(-1, self.in_dim).float())
        raw_err = (self.predictor(zn) - self.target(zn)).pow(2).mean(dim=-1)
        if float(self.err_count.item()) < 0.5:
            return torch.ones_like(raw_err).reshape(orig_shape)
        sig = torch.sqrt(self.err_var.clamp_min(1e-8))
        alpha = (1.0 + (raw_err - self.err_mean) / sig).clamp(1.0, float(self.max_modulator))
        return alpha.reshape(orig_shape)

    def update_predictor(self, z: torch.Tensor, update_proportion: float = 0.25) -> float:
        """Train RND predictor on a random subset of fresh states & update uncentered RMS scale (Burda et al. 2018)."""
        self.update_obs_stats(z)
        flat = z.detach().reshape(-1, self.in_dim).float()
        zn = self._normalize_obs(flat)
        with torch.no_grad():
            tgt = self.target(zn)
        pred = self.predictor(zn)
        per_sample = (pred - tgt).pow(2).mean(dim=-1)

        # Update running uncentered second moment E[err^2] (true RMS scale, immune to small-variance blowup!)
        with torch.no_grad():
            b_ms = per_sample.detach().pow(2).mean().clamp_min(1e-4)
            if self.rew_count.item() < 1.0:
                self.rew_var.copy_(b_ms.view(1))
                self.rew_count.fill_(1.0)
            else:
                self.rew_var.mul_(0.95).add_(b_ms.view(1) * 0.05)
                self.rew_count.add_(1.0)
            e_mean = per_sample.detach().mean().view(1)
            e_var = per_sample.detach().var(unbiased=False).clamp_min(1e-8).view(1)
            if self.err_count.item() < 0.5:
                self.err_mean.copy_(e_mean)
                self.err_var.copy_(e_var)
            else:
                d = e_mean - self.err_mean
                self.err_mean.add_(0.05 * d)
                self.err_var.mul_(0.95).add_(0.05 * (e_var + 0.95 * d * d))
            self.err_count.add_(1.0)

        if update_proportion < 1.0:
            mask = (torch.rand_like(per_sample) < update_proportion).float()
            loss = (per_sample * mask).sum() / mask.sum().clamp_min(1.0)
        else:
            loss = per_sample.mean()
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.predictor.parameters(), 1.0)
        self.optimizer.step()
        return float(loss.item())


class FactoredRNDModule(nn.Module):
    """Additively factored multi-channel RND (v4.14): independent target/predictor/stats per orthogonal subspace."""

    def __init__(
        self,
        slices: Sequence[Tuple[int, int]] = ((0, 32), (32, 48)),
        weights: Sequence[float] = (1.0, 1.0),
        feat_dim: int = 128,
        lr: float = 3e-4,
        min_rms: float = 0.25,
    ):
        super().__init__()
        self.slices: Tuple[Tuple[int, int], ...] = tuple((int(s), int(e)) for s, e in slices)
        self.weights: Tuple[float, ...] = tuple(float(w) for w in weights)
        assert len(self.slices) == len(self.weights) and len(self.slices) >= 1
        sub_feat = max(32, int(feat_dim) // len(self.slices))
        self.channels = nn.ModuleList([
            RNDModule(in_dim=e - s, feat_dim=sub_feat, lr=lr, min_rms=min_rms)
            for s, e in self.slices
        ])

    @torch.no_grad()
    def warmup_stats(self, z: torch.Tensor) -> None:
        for (s, e), ch in zip(self.slices, self.channels):
            ch.warmup_stats(z[..., s:e])

    @torch.no_grad()
    def compute_modulators(self, z: torch.Tensor) -> List[torch.Tensor]:
        return [ch.compute_modulator(z[..., s:e]) for (s, e), ch in zip(self.slices, self.channels)]

    def update_predictors(
        self,
        z_after: torch.Tensor,
        changed_masks: Sequence[np.ndarray],
        update_proportion: float = 0.25,
    ) -> float:
        losses: List[float] = []
        flat_z = z_after.reshape(-1, z_after.shape[-1])
        for idx, ((s, e), ch) in enumerate(zip(self.slices, self.channels)):
            sub = flat_z[:, s:e]
            m = np.asarray(changed_masks[idx]).reshape(-1) > 0.5
            if int(m.sum()) >= 16:
                sub_train = sub[torch.as_tensor(m, device=sub.device)]
            else:
                sub_train = sub
            losses.append(ch.update_predictor(sub_train, update_proportion=update_proportion))
        return float(sum(losses) / max(len(losses), 1))


class FactoredEpisodicNoveltyTracker:
    """Additively factored, component-wise monotonic per-channel episodic kNN memory (v4.14).

    Each channel `g` maintains an independent `_seen` hash set, kNN ring buffer, and (when `monotonic=True`)
    an episode-monotonic component-wise high-water mark `hwm[g][e] = max_{tau <= t} z[tau, s_g:e_g]`:
      1. Zero Cartesian cross-subspace state resurrection (advancing topology NEVER resurrects chopping/cooking).
      2. Zero burn / overmix / trash-bin / drop-off state-drop resurrection: any action that only DECREASES
         instantaneous progress leaves `hwm[g][e]` unchanged (`||z_mono - hwm|| == 0 -> r_int == 0.0`).
      3. Strict linear upper bound on harvestable novelty per episode (`<= sum_d L_d` instead of `prod_d L_d`).
    """

    def __init__(
        self,
        num_envs: int,
        slices: Sequence[Tuple[int, int]] = ((0, 32), (32, 48)),
        weights: Sequence[float] = (1.0, 1.0),
        capacity: int = 128,
        k: int = 5,
        c: float = 0.05,
        revisit_tol: float = 1e-4,
        monotonic: bool = True,
    ):
        self.num_envs = int(num_envs)
        self.slices: Tuple[Tuple[int, int], ...] = tuple((int(s), int(e)) for s, e in slices)
        self.weights: Tuple[float, ...] = tuple(float(w) for w in weights)
        self.monotonic = bool(monotonic)
        assert len(self.slices) == len(self.weights) and len(self.slices) >= 1
        self.trackers = [
            EpisodicNoveltyTracker(
                num_envs=num_envs, state_dim=e - s, capacity=capacity, k=k, c=c, revisit_tol=revisit_tol
            )
            for s, e in self.slices
        ]
        self._hwm: List[np.ndarray] = [
            np.zeros((num_envs, e - s), dtype=np.float32) for (s, e) in self.slices
        ]

    def reset_hwm_env(self, env_idx: int) -> None:
        e = int(env_idx)
        for g in range(len(self.slices)):
            self._hwm[g][e].fill(0.0)

    def reset_tracker_env(self, env_idx: int) -> None:
        e = int(env_idx)
        for tr in self.trackers:
            tr.reset_env(e)

    def reset_env(self, env_idx: int) -> None:
        self.reset_hwm_env(env_idx)
        self.reset_tracker_env(env_idx)

    def seed_hwm_one(self, env_idx: int, z: np.ndarray) -> None:
        e = int(env_idx)
        zf = np.asarray(z, dtype=np.float32)
        for g, (s, end) in enumerate(self.slices):
            self._hwm[g][e] = zf[s:end]

    def seed_tracker_one(self, env_idx: int, z: np.ndarray) -> None:
        e = int(env_idx)
        zf = np.asarray(z, dtype=np.float32)
        for (s, end), tr in zip(self.slices, self.trackers):
            tr.score_and_add_one(e, zf[s:end])

    def seed_one(self, env_idx: int, z: np.ndarray) -> None:
        self.seed_hwm_one(env_idx, z)
        self.seed_tracker_one(env_idx, z)

    def seed_batch(self, z_batch: np.ndarray) -> None:
        for e in range(z_batch.shape[0]):
            self.seed_one(e, z_batch[e])

    def advance_one(
        self,
        env_idx: int,
        z_before: np.ndarray,
        z_after: np.ndarray,
        delta_tol: float = 1e-3,
    ) -> Tuple[np.ndarray, List[bool]]:
        """Advance episode high-water marks (if monotonic) and return `(z_eff, changed_per_channel)`.

        `z_eff` is guaranteed non-decreasing per coordinate when `monotonic=True`, so both RND modulation
        and episodic kNN operate strictly on the reward-hack-proof monotone envelope.
        """
        e = int(env_idx)
        zb = np.asarray(z_before, dtype=np.float32)
        za = np.asarray(z_after, dtype=np.float32)
        z_eff = za.copy()
        changed: List[bool] = []
        for g, (s, end) in enumerate(self.slices):
            sub_a = za[s:end]
            if self.monotonic:
                prev = self._hwm[g][e]
                nxt = np.maximum(prev, sub_a)
                z_eff[s:end] = nxt
                chg = float(np.linalg.norm(nxt - prev)) > delta_tol
                if chg:
                    self._hwm[g][e] = nxt
                changed.append(chg)
            else:
                changed.append(float(np.linalg.norm(sub_a - zb[s:end])) > delta_tol)
        return z_eff, changed

    def advance_trajectory(
        self,
        env_idx: int,
        z_before_seq: np.ndarray,
        z_after_seq: np.ndarray,
        done_seq: np.ndarray,
        last_z: np.ndarray,
        z_eff_out: np.ndarray,
        chg_out: Sequence[np.ndarray],
        col_idx: int,
        delta_tol: float = 1e-3,
    ) -> None:
        """Exact fast trajectory-level HWM advance (bit-identical to step-by-step `advance_one`, skipping unchanged steps)."""
        e = int(env_idx)
        T = int(z_after_seq.shape[0])
        done_idxs = np.flatnonzero(done_seq)
        # Build contiguous episode segments [s0, s1) ending at each done step (inclusive) and trailing tail.
        seg_start = 0
        seg_ends = [int(di) + 1 for di in done_idxs]
        if seg_start < T and (not seg_ends or seg_ends[-1] < T):
            seg_ends.append(T)
        done_set = set(int(di) for di in done_idxs)

        for seg_end in seg_ends:
            if seg_end > seg_start:
                za_seg = z_after_seq[seg_start:seg_end]
                zb_seg = z_before_seq[seg_start:seg_end]
                z_eff_out[seg_start:seg_end, col_idx] = za_seg
                for g, (s, end) in enumerate(self.slices):
                    sub_a = za_seg[:, s:end]
                    if self.monotonic:
                        prev = self._hwm[g][e]
                        # Fast skip: if no step in this episode segment exceeds `prev`, fill constant HWM in 1 C call!
                        if not np.any(sub_a > prev[None, :]):
                            z_eff_out[seg_start:seg_end, col_idx, s:end] = prev
                        else:
                            cand_ts = np.flatnonzero(np.any(sub_a > prev[None, :], axis=-1))
                            cursor = 0
                            for rel_t in cand_ts:
                                rt = int(rel_t)
                                if rt > cursor:
                                    z_eff_out[seg_start + cursor : seg_start + rt, col_idx, s:end] = prev
                                nxt = np.maximum(prev, sub_a[rt])
                                z_eff_out[seg_start + rt, col_idx, s:end] = nxt
                                if float(np.linalg.norm(nxt - prev)) > delta_tol:
                                    prev = nxt
                                    self._hwm[g][e] = prev
                                    chg_out[g][seg_start + rt, col_idx] = 1.0
                                cursor = rt + 1
                            if cursor < (seg_end - seg_start):
                                z_eff_out[seg_start + cursor : seg_end, col_idx, s:end] = prev
                    else:
                        norms = np.linalg.norm(sub_a - zb_seg[:, s:end], axis=-1)
                        chg_out[g][seg_start:seg_end, col_idx] = (norms > delta_tol).astype(np.float32)
            # If this segment ended with done[seg_end - 1], reset & seed HWM identically to advance_one loop
            last_t = seg_end - 1
            if last_t in done_set:
                self.reset_hwm_env(e)
                nxt_cs = z_before_seq[last_t + 1] if (last_t + 1 < T) else last_z
                self.seed_hwm_one(e, nxt_cs)
            seg_start = seg_end

    def score_advanced_one(
        self,
        env_idx: int,
        z_eff: np.ndarray,
        changed: Sequence[bool],
        alphas: Sequence[float],
    ) -> Tuple[float, List[float]]:
        """Score an already-advanced transition using pre-computed RND modulators `alphas`."""
        e = int(env_idx)
        per_ch: List[float] = []
        tot = 0.0
        for (s, end), w, tr, chg, al in zip(self.slices, self.weights, self.trackers, changed, alphas):
            if chg:
                r_g = w * tr.score_and_add_one(e, z_eff[s:end]) * float(al)
            else:
                r_g = 0.0
            per_ch.append(float(r_g))
            tot += r_g
        return float(np.clip(tot, 0.0, 5.0)), per_ch

    def score_transition_one(
        self,
        env_idx: int,
        z_before: np.ndarray,
        z_after: np.ndarray,
        alphas: Sequence[float],
        delta_tol: float = 1e-3,
    ) -> Tuple[float, List[float]]:
        """Advance & score one transition across all additive channels; returns `(r_int_clipped, per_channel_rewards)`."""
        z_eff, changed = self.advance_one(env_idx, z_before, z_after, delta_tol=delta_tol)
        return self.score_advanced_one(env_idx, z_eff, changed, alphas)

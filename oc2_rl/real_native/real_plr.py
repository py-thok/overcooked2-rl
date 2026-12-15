"""Learnability-Prioritized Level Replay (PLR) + Ice-Breaking Curriculum Across All 43 Real Campaign Scenes (v4.4).

Purely task-agnostic (ZERO human cooking heuristics), following Hands-on Modern RL ch.10 "long-horizon
planning" (prioritise levels whose learning signal is strongest / "not too far" from current ability) and the
"bad curriculum is worse than no curriculum" warning:

  - Per-scene success-rate EMA `p(s)` = fraction of recent episodes with >= 1 real delivery, and delivery EMA.
  - Priority u(s) = floor + 4 p (1 - p)  (learnability, maximal at p = 0.5), so:
      * unsolved p ~= 0 scenes keep a bounded exploration floor (never swallow the whole batch),
      * scenes currently being learned (0 < p < 1) receive the bulk of compute,
      * mastered scenes (p ~= 1 and high score) decay to an anti-forgetting floor.
  - Bounded staleness mixing (rho_stale = 0.12).
  - Tier unlock requires >= `unlock_frac` of the frontier scenes to have broken the ice
    (delivery EMA >= `unlock_min_deliv`, >= 10 visits each).  v4.3 used the MEAN score EMA, which a single
    ~350-point scene (s_sushi_1_1) plus frozen-timer zeros pushed over the threshold at upd 271, sending
    ~65% of all compute to 8 unsolved Tier-1 scenes for 3.4M steps.
  - `curiosity_coef(scene, start, end)` anneals per-scene exploration with p(s).
"""
from __future__ import annotations

import math
import random
from typing import Dict, List, Optional, Tuple


REAL_CAMPAIGN_TIERS: List[List[str]] = [
    # Tier 0: World 1 (Sashimi, Salad/Simple Pot transitions 1-2/1-3, Full Sushi 1-4, Earthquake, Balloon)
    ["s_sushi_1_1", "s_sushi_1_2", "s_sushi_1_3", "s_sushi_1_4", "s_dynamic_Stage_01", "s_balloon_1_5"],
    # Tier 1: World 2 (Fryer, Burrito, Pasta, Rafts, Mines)
    ["s_rapids_2_1", "s_balloon_2_3", "s_balloon_2_2", "s_mine_2_4", "s_mine_2_5", "s_mine_2_6", "s_mine_5_3", "s_rapids_3_5"],
    # Tier 2: World 3 & 4 (Pizza Ovens, Portals, Conveyors, Auto-Spawners, Dynamic Earthquakes)
    ["s_wizard_3_1", "s_wizard_3_2", "s_wizard_3_3", "s_wizard_5_5", "s_dynamic_stage_02",
     "s_sushi_4_1", "s_rapids_4_2A", "s_mine_4_3", "s_sushi_4_5", "s_mine_4_6"],
    # Tier 3: World 5 & 6 + Moving Platforms + All 8 Kevin Levels (Mixers, Cakes, Pancakes, DimSum, Multi-Grid)
    ["MovingPlatform2", "MovingPlatform3", "MovingPlatform4", "MovingPlatform5",
     "s_balloon_5_2", "s_wizard_school_3_4", "s_dynamic_stage_03", "s_balloon_6_4",
     "s_space_6_2", "s_sushi_5_1", "s_space_6_5_GTG",
     "s_city_h1", "s_city_h2", "s_city_h3", "s_city_h4",
     "s_city_h5", "s_city_h6", "s_city_h7", "s_city_h8"],
]


class RealCampaignPLR:
    """Ice-breaking tier unlock + learnability-weighted PLR with bounded staleness."""

    def __init__(
        self,
        tiers: Optional[List[List[str]]] = None,
        unlock_threshold: float = 40.0,
        ema_alpha: float = 0.15,
        staleness_coef: float = 0.12,
        mastered_ema: float = 120.0,
        seed: int = 42,
        start_unlocked_tiers: int = 1,
        unlock_min_deliv: float = 1.0,
        unlock_frac: float = 0.8,
        unsolved_floor: float = 0.3,
        frontier_mix: float = 0.75,
        step_normalize: bool = True,
    ):
        self.tiers = tiers or REAL_CAMPAIGN_TIERS
        self.unlock_threshold = float(unlock_threshold)  # kept for config/back-compat (score-based, informational)
        self.ema_alpha = float(ema_alpha)
        self.staleness_coef = float(staleness_coef)
        self.mastered_ema = float(mastered_ema)
        self.unlock_min_deliv = float(unlock_min_deliv)
        self.unlock_frac = float(unlock_frac)
        self.unsolved_floor = float(unsolved_floor)
        self.frontier_mix = float(frontier_mix)
        # v4.5: PLR priorities are meant as shares of COMPUTE (env steps), but sampling picks EPISODES. Scenes where
        # the agent stalls (dt ~0.36s) produce ~2x more macro steps per episode than healthy ones (dt ~0.75s), so in
        # v4.4 stuck Tier-1 scenes silently got double weight. Divide by the per-scene episode-length EMA.
        self.step_normalize = bool(step_normalize)
        self.steps_ema: Dict[str, float] = {}
        self.rng = random.Random(seed)
        self.start_unlocked_tiers = max(1, min(int(start_unlocked_tiers), len(self.tiers)))
        self.unlocked_tiers = self.start_unlocked_tiers
        self.all_scenes: List[str] = [s for t in self.tiers for s in t]
        self.ema_score: Dict[str, float] = {s: 0.0 for s in self.all_scenes}
        self.deliv_ema: Dict[str, float] = {s: 0.0 for s in self.all_scenes}
        self.succ_ema: Dict[str, float] = {s: 0.0 for s in self.all_scenes}
        self.deliv_visits: Dict[str, int] = {s: 0 for s in self.all_scenes}
        self.lp_ema: Dict[str, float] = {s: 1.0 for s in self.all_scenes}
        self.visits: Dict[str, int] = {s: 0 for s in self.all_scenes}
        self.last_visit: Dict[str, int] = {s: 0 for s in self.all_scenes}
        self.total_episodes = 0

    # ------------------------------------------------------------------ stats
    def unlocked_scenes(self) -> List[str]:
        out: List[str] = []
        for ti in range(self.unlocked_tiers):
            out.extend(self.tiers[ti])
        return out

    def tier_mean_ema(self, tier_idx: int) -> float:
        scs = self.tiers[tier_idx]
        return sum(self.ema_score[s] for s in scs) / max(len(scs), 1)

    def tier_success(self, tier_idx: int) -> float:
        """Mean per-scene success-rate EMA (fraction of episodes with >= 1 delivery) of a tier, in [0, 1]."""
        scs = self.tiers[tier_idx]
        return sum(self.succ_ema[s] for s in scs) / max(len(scs), 1)

    def frontier_success(self) -> float:
        return self.tier_success(max(0, int(self.unlocked_tiers) - 1))

    def tier_iced_fraction(self, tier_idx: int) -> float:
        scs = self.tiers[tier_idx]
        ok = sum(1 for s in scs if self.visits[s] >= 10 and self.deliv_ema[s] >= self.unlock_min_deliv)
        return ok / max(len(scs), 1)

    def curiosity_coef(self, scene: str, coef_start: float, coef_end: float) -> float:
        """Per-scene success-gated curiosity weight (unsolved frontier scenes keep full exploration)."""
        if scene not in self.succ_ema or self.visits.get(scene, 0) == 0:
            return float(coef_start)
        frac = min(max(self.succ_ema[scene], 0.0), 1.0)
        return float(coef_start + (coef_end - coef_start) * frac)

    def ent_coef(self, scene: str, ent_start: float, ent_end: float, progress: float) -> float:
        """Per-scene confidence-gated entropy coefficient.

        Solved scenes (`visits >= 10` and high `succ_ema`) anneal smoothly with global `progress` toward `ent_end`,
        never jumping back up when a later tier unlocks. Unsolved or newly unlocked scenes (`visits < 10` or low
        `succ_ema`) keep full exploration near `ent_start`, with a 10-episode confidence ramp preventing a single
        lucky delivery on visit 1 from prematurely collapsing entropy.
        """
        prog = min(max(float(progress), 0.0), 1.0)
        if scene not in self.succ_ema or self.visits.get(scene, 0) == 0:
            return float(ent_start)
        conf = min(1.0, float(self.visits[scene]) / 10.0)
        deliv_prog = conf * min(max(self.succ_ema[scene], 0.0), 1.0)
        eff_prog = min(prog, deliv_prog)
        return float(ent_start + (ent_end - ent_start) * eff_prog)

    def record_learning_potential(self, scene: str, lp: float) -> None:
        if scene in self.lp_ema and math.isfinite(lp):
            val = max(0.05, min(float(lp), 10.0))
            self.lp_ema[scene] = 0.80 * self.lp_ema[scene] + 0.20 * val

    def record_episode(self, scene: str, score: float, deliveries: Optional[float] = None, steps: Optional[int] = None) -> None:
        if scene not in self.ema_score:
            return
        if steps is not None and int(steps) > 0:
            prev = self.steps_ema.get(scene)
            self.steps_ema[scene] = float(steps) if prev is None else 0.9 * prev + 0.1 * float(steps)
        if deliveries is None:
            # Back-compat callers without delivery counts: positive score <=> at least one delivery.
            deliveries = 1.0 if float(score) > 0.0 else 0.0
        d = max(float(deliveries), 0.0)
        succ = 1.0 if d >= 1.0 else 0.0
        a = self.ema_alpha
        self.total_episodes += 1
        self.visits[scene] += 1
        self.last_visit[scene] = self.total_episodes
        if self.visits[scene] == 1:
            self.ema_score[scene] = float(score)
        else:
            self.ema_score[scene] = (1.0 - a) * self.ema_score[scene] + a * float(score)
        self.deliv_visits[scene] += 1
        if self.deliv_visits[scene] == 1:
            self.deliv_ema[scene] = d
            self.succ_ema[scene] = succ
        else:
            self.deliv_ema[scene] = (1.0 - a) * self.deliv_ema[scene] + a * d
            self.succ_ema[scene] = (1.0 - a) * self.succ_ema[scene] + a * succ
        self._maybe_unlock()

    def _maybe_unlock(self) -> None:
        while self.unlocked_tiers < len(self.tiers):
            frontier = self.unlocked_tiers - 1
            if self.tier_iced_fraction(frontier) >= self.unlock_frac - 1e-9:
                self.unlocked_tiers += 1
            else:
                break

    # --------------------------------------------------------------- sampling
    def _priority(self, s: str) -> float:
        if self.visits[s] == 0:
            return 2.0
        p = min(max(self.succ_ema[s], 0.0), 1.0)
        if p >= 0.95 and self.ema_score[s] >= self.mastered_ema:
            # Mastered: exponentially decay toward anti-forgetting floor.
            return max(0.08, math.exp(-(self.ema_score[s] - 60.0) / 150.0))
        return self.unsolved_floor + 4.0 * p * (1.0 - p)

    def _pool_probs(self, pool: List[str]) -> Dict[str, float]:
        if not pool:
            return {}
        u_raw = {s: self._priority(s) for s in pool}
        st_raw = {s: float(max(1, self.total_episodes - self.last_visit[s] + 1)) for s in pool}
        sum_u = sum(u_raw.values()) or 1.0
        sum_st = sum(st_raw.values()) or 1.0
        rho = self.staleness_coef
        out = {s: (1.0 - rho) * (u_raw[s] / sum_u) + rho * (st_raw[s] / sum_st) for s in pool}
        if self.step_normalize and self.steps_ema:
            known = [self.steps_ema[s] for s in pool if s in self.steps_ema]
            if known:
                ref = sum(known) / len(known)
                out = {s: p * (ref / max(self.steps_ema.get(s, ref), 1.0)) for s, p in out.items()}
        tot = sum(out.values()) or 1.0
        return {s: p / tot for s, p in out.items()}

    def frontier_scenes(self) -> List[str]:
        """Current frontier pool: newest unlocked tier + any lower-tier scene that has not broken the ice yet."""
        pool = list(self.tiers[self.unlocked_tiers - 1])
        for ti in range(self.unlocked_tiers - 1):
            for s in self.tiers[ti]:
                if self.visits[s] < 10 or self.deliv_ema[s] < self.unlock_min_deliv:
                    pool.append(s)
        return pool

    def sampling_distribution(self) -> Tuple[List[str], List[float]]:
        """Return exact normalized (scenes, probs) distribution for async actor shards."""
        unlocked = self.unlocked_scenes()
        if not unlocked:
            return [], []
        if self.unlocked_tiers > 1:
            # Keep any un-iced lower-tier holdouts (e.g. the 1 remaining Tier-1 scene when unlock_frac=0.8
            # opened Tier 2) inside the active frontier pool until they break the ice, instead of starving them!
            frontier_pool = list(self.tiers[self.unlocked_tiers - 1])
            for ti in range(self.unlocked_tiers - 1):
                for s in self.tiers[ti]:
                    if self.visits[s] < 10 or self.deliv_ema[s] < self.unlock_min_deliv:
                        frontier_pool.append(s)
            fw = self._pool_probs(frontier_pool)
            aw = self._pool_probs(unlocked)
            m = self.frontier_mix
            probs = [m * fw.get(s, 0.0) + (1.0 - m) * aw.get(s, 0.0) for s in unlocked]
        else:
            aw = self._pool_probs(unlocked)
            probs = [aw[s] for s in unlocked]
        tot_p = sum(probs) or 1.0
        return unlocked, [p / tot_p for p in probs]

    def sample(self) -> str:
        scenes, probs = self.sampling_distribution()
        return self.rng.choices(scenes, weights=probs, k=1)[0]

    def summary(self) -> Dict[str, float]:
        out: Dict[str, float] = {"unlocked_tiers": float(self.unlocked_tiers)}
        for i in range(len(self.tiers)):
            out[f"tier{i}_ema"] = round(self.tier_mean_ema(i), 1)
            out[f"tier{i}_succ"] = round(self.tier_success(i), 3)
        return out

    # ------------------------------------------------------------- checkpoint
    def state_dict(self) -> Dict[str, object]:
        return {
            "unlocked_tiers": self.unlocked_tiers,
            "ema_score": dict(self.ema_score),
            "deliv_ema": dict(self.deliv_ema),
            "succ_ema": dict(self.succ_ema),
            "deliv_visits": dict(self.deliv_visits),
            "steps_ema": dict(self.steps_ema),
            "lp_ema": dict(self.lp_ema),
            "visits": dict(self.visits),
            "last_visit": dict(self.last_visit),
            "total_episodes": self.total_episodes,
        }

    def load_state_dict(self, st: Dict[str, object], reset_unlocked: bool = False) -> None:
        if not st:
            return
        self.unlocked_tiers = max(1, min(int(st.get("unlocked_tiers", self.unlocked_tiers)), len(self.tiers)))
        self.total_episodes = int(st.get("total_episodes", self.total_episodes))
        for name, tgt, cast in (
            ("ema_score", self.ema_score, float),
            ("deliv_ema", self.deliv_ema, float),
            ("succ_ema", self.succ_ema, float),
            ("deliv_visits", self.deliv_visits, int),
            ("lp_ema", self.lp_ema, float),
            ("visits", self.visits, int),
            ("last_visit", self.last_visit, int),
        ):
            for k, v in (st.get(name) or {}).items():
                if k in tgt:
                    tgt[k] = cast(v)
        for k, v in (st.get("steps_ema") or {}).items():
            if k in self.ema_score:
                self.steps_ema[k] = float(v)
        if reset_unlocked:
            # Re-lock to the configured start tier; deliveries-based unlock re-evaluates from fresh evidence
            # (pre-v4.4 checkpoints carry no delivery EMA, so their deliv_visits start at 0).
            self.unlocked_tiers = self.start_unlocked_tiers
            self._maybe_unlock()

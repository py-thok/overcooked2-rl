"""v4.1 Zero-Static-Grid Dynamic Entity + Ego Terrain + Pointer Skill Codec (2P Co-op).

Key v4.1 upgrades (100% The Bitter Lesson, zero cooking heuristics):
  1. 4-Tier Priority Token Packing into `MAX_ENT = 96` (ZERO truncation even on 114-station `s_sushi_4_5`!):
       - Tier 0: self, teammate, active orders (<=6), live fires
       - Tier 1: ALL core functional stations (<=26 across all 44 levels) + ALL live `PilotMovement` platforms
       - Tier 2: ALL live dynamic items (with exact Unity `host_kind` & `on_cooker` truth!)
       - Tier 3: Nearest `K=6` empty plain counters (+ up to 2 mid-range throwable counters) + nearest `K=4` empty conveyors
  2. One-Action-Per-Occupied-Tile Deduplication:
       - When a station holds an item matched in Tier 2, the top `item` token owns `INTERACT`/`WORK`
         (eliminating overlapping cooker/pot and board/fish duplicate targets, with automatic fail-safe).
  3. Full Physical Observability:
       - `on_cooker` exact Unity truth on every utensil/cookable item (distinguishes pot on hob vs dead pot on counter!)
       - Live `PilotMovement`/`PilotRotation` platform tokens + `Terminal.exit_pos` (fixes remote platform blindness!)
       - Clean `switch_portal` masks separating Terminals, Switches, Player Portals, and Item Portals.
  4. 48-Dim D4-Invariant, Clock-Free, Noisy-TV-Free `curiosity_state`:
       - Restores v2 per-IngSlot granularity (chopped / on-cooker cooking / plated), strictly gates cooking curiosity
         on `on_cooker=True` (no dead-pot novelty exploit!), and tracks quantized D4-invariant platform displacement!
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


def canonical_cook_step(raw: Optional[str]) -> str:
    """Normalize cooker / utensil / OrderNode cooking_step names into canonical step names."""
    if not raw:
        return ""
    s = str(raw).strip().lower().replace("_", "").replace(" ", "")
    if "fryer" in s or "frier" in s or "deepfat" in s or "fryingstation" in s:
        return "DeepFatFryer"
    if "fryingpan" in s or "pan" in s:
        return "FryingPan"
    if "oven" in s or "bake" in s:
        return "Oven"
    if "mixer" in s:
        return "Mixer"
    if "steamer" in s or "steam" in s:
        return "Steamer"
    if "pot" in s or "boil" in s or "hob" in s:
        return "Pot"
    return "Pot"


def canonical_ingredient_name(raw: Optional[str]) -> str:
    """Canonicalize ingredient / item names across crates, items, and OrderDefinitionNodes."""
    if not raw:
        return ""
    s = raw.strip()
    for prefix in ("Chopped", "Cooked", "Boiled", "Fried", "Steamed", "Burnt", "Raw", "Sliced", "Diced", "Uncooked", "Stew"):
        if s.startswith(prefix) and len(s) > len(prefix):
            s = s[len(prefix):]
    if "(" in s:
        s = s.split("(")[0].strip()
    if s.endswith("_Raw"):
        s = s[:-4]
    aliases = {
        "Nori": "Seaweed",
        "Rice": "SushiRice",
        "Fish": "SushiFish",
        "Prawn": "SushiPrawn",
        "Shrimp": "SushiPrawn",
        "PastaTomato": "Tomato",
    }
    return aliases.get(s, s)

# Entity & Observation dimensions (v4.1 / v4.13 / v4.14)
MAX_ENT = 96
D_ENT = 72               # v4.13: +8 teammate/self intent dims (64..71), see apply_intent_features()
D_ENT_V412 = 64          # pre-v4.13 checkpoints (zero-padded on warm start)
NUM_COOK_STEPS = 6       # Pot, FryingPan, Oven, DeepFatFryer, Steamer, Mixer
V414_SLOT_QTY_MAX = 3
V414_SLOT_OFFSET = 72    # v4.14 lossless per-slot tensor [72..183]: qty(8) + chop(8) + stg1(48) + stg2(48)
V414_SLOT_QTY_OFF = 72
V414_SLOT_CHOP_OFF = 80
V414_SLOT_STG1_OFF = 88
V414_SLOT_STG2_OFF = 136
V414_SLOT_DIM = 8 + 8 + 8 * NUM_COOK_STEPS * 2  # 112
D_ENT_V414 = D_ENT + V414_SLOT_DIM              # 184
V414_CUR_CHOP_SLICE = (0, 4)     # Channel 0: bounded chopping subspace (<=12 monotonic steps)
V414_CUR_COOK_SLICE = (4, 20)    # Channel 1: mixing/cooking + detached-done + distinct cooker modalities (S_K-inv)
V414_CUR_PLATE_SLICE = (20, 32)  # Channel 2: plating + plated cooker modalities + washing + deliveries (S_K-inv)
V414_CUR_TOPO_SLICE = (32, 48)   # Channel 3: strictly monotonic physical topology & platform boarding subspace
V414_CUR_SLICES = (V414_CUR_CHOP_SLICE, V414_CUR_COOK_SLICE, V414_CUR_PLATE_SLICE, V414_CUR_TOPO_SLICE)
V414_CUR_PROC_DIM = 32          # Legacy boundary: proc [0..32) vs topo [32..48)
V414_CUR_TOPO_DIM = 16
D_GLOB = 32
EGO_GRID_C = 10
EGO_GRID_SZ = 9
MAX_ING_SLOTS = 8
NUM_ENTITY_SKILLS = 3       # 0=INTERACT, 1=WORK, 2=THROW_AT
NUM_ESCAPE_ACTIONS = 9      # 0=WAIT, 1..8=RAW_MOVE (N, NE, E, SE, S, SW, W, NW)
MAX_ACTIONS = MAX_ENT * NUM_ENTITY_SKILLS + NUM_ESCAPE_ACTIONS  # 297
NATIVE_CURIOSITY_DIM = 48


def ent_dim_for_version(obs_version: str = "v413") -> int:
    return D_ENT_V414 if str(obs_version) == "v414" else D_ENT

# Pure spatial nearest-K bounds for empty surfaces (Tier 3) & live fires (Tier 0)
MAX_FIRES = 8
MAX_EMPTY_COUNTERS = 6
MAX_THROW_COUNTERS = 2
MAX_EMPTY_CONVEYORS = 4


def _dist3(x0: float, y0: float, z0: float, x1: float, y1: float, z1: float) -> float:
    """Floor-aware 3D distance (heavily penalizes different floors on multi-story maps)."""
    return math.hypot(x0 - x1, z0 - z1) + 3.0 * abs(y0 - y1)

# C# SkillExecutor opcodes
OP_WAIT = 0
OP_INTERACT = 1
OP_WORK = 2
OP_THROW_AT = 3
OP_RAW_MOVE = 4

_S2 = 0.70710678
RAW_MOVE_DIRS: List[Tuple[float, float]] = [
    (0.0, 0.0),    # 0: WAIT
    (0.0, 1.0),    # 1: N  (+Z)
    (_S2, _S2),    # 2: NE
    (1.0, 0.0),    # 3: E  (+X)
    (_S2, -_S2),   # 4: SE
    (0.0, -1.0),   # 5: S  (-Z)
    (-_S2, -_S2),  # 6: SW
    (-1.0, 0.0),   # 7: W  (-X)
    (-_S2, _S2),   # 8: NW
]

COOK_STEP_TO_IDX: Dict[str, int] = {
    "Pot": 0,
    "FryingPan": 1,
    "Oven": 2,
    "DeepFatFryer": 3,
    "Steamer": 4,
    "Mixer": 5,
}

# 16 entity categories (dims 0..15)
ENT_KINDS = [
    "self",            # 0
    "teammate",        # 1
    "crate",           # 2
    "chopping_board",  # 3
    "cooker_station",  # 4
    "serving",         # 5
    "washing",         # 6
    "plate_slot",      # 7 (drying / plate_return)
    "bin",             # 8
    "conveyor",        # 9
    "switch_portal",   # 10 (switch / portal / pilot console / cannon)
    "counter",         # 11 (plain counter)
    "item",            # 12 (plate / utensil / ingredient / extinguisher)
    "fire",            # 13
    "order",           # 14
    "platform",        # 15 (PilotMovement / PilotRotation live moving platform!)
]
ENT_KIND_TO_IDX = {k: i for i, k in enumerate(ENT_KINDS)}


def _clip(x: float, lo: float, hi: float) -> float:
    return lo if x < lo else (hi if x > hi else x)


def apply_d4_vec(vx: float, vz: float, sym_id: int) -> Tuple[float, float]:
    """Apply D4 planar symmetry (sym_id in 0..7: rot = sym_id % 4, flip_x = sym_id >= 4)."""
    if sym_id == 0:
        return vx, vz
    x, z = (-vx, vz) if sym_id >= 4 else (vx, vz)
    rot = sym_id & 3
    if rot == 1:
        return -z, x
    if rot == 2:
        return -x, -z
    if rot == 3:
        return z, -x
    return x, z


def invert_d4_vec(vx: float, vz: float, sym_id: int) -> Tuple[float, float]:
    """Exact inverse of apply_d4_vec."""
    if sym_id == 0:
        return vx, vz
    rot = sym_id & 3
    if rot == 1:
        x, z = vz, -vx
    elif rot == 2:
        x, z = -vx, -vz
    elif rot == 3:
        x, z = -vz, vx
    else:
        x, z = vx, vz
    if sym_id >= 4:
        x = -x
    return x, z


def apply_d4_grid(grid: np.ndarray, sym_id: int) -> np.ndarray:
    """Apply exact same D4 symmetry to a (C, 9, 9) ego grid where row 0 = +Z (North), col 8 = +X (East)."""
    if sym_id == 0:
        return grid
    out = grid
    if sym_id >= 4:
        out = out[:, :, ::-1]
    rot = sym_id & 3
    if rot > 0:
        out = np.rot90(out, k=rot, axes=(1, 2))
    out = np.ascontiguousarray(out)
    vx = out[5].copy()
    vz = out[6].copy()
    if sym_id >= 4:
        vx = -vx
    if rot == 1:
        out[5], out[6] = -vz, vx
    elif rot == 2:
        out[5], out[6] = -vx, -vz
    elif rot == 3:
        out[5], out[6] = vz, -vx
    else:
        out[5], out[6] = vx, vz
    return out


def _flatten_recipe_tree(
    node: Optional[Dict[str, Any]], cur_steps: Tuple[str, ...] = ()
) -> List[Tuple[str, Tuple[str, ...]]]:
    """Extract list of (canonical_ingredient, (cook_step_1, ...)) from LEVELINFO recipe tree."""
    if not node:
        return []
    ntype = node.get("type", "")
    step = node.get("cooking_step")
    next_steps = cur_steps
    if ntype == "MixedCompositeOrderNode" and "Mixer" not in next_steps:
        next_steps = next_steps + ("Mixer",)
    if step:
        cstep = canonical_cook_step(str(step))
        if cstep and cstep not in next_steps:
            next_steps = next_steps + (cstep,)
    children = node.get("children") or []
    if not children and ntype in ("IngredientOrderNode", "ItemOrderNode"):
        return [(canonical_ingredient_name(node.get("name", "")), next_steps)]
    out: List[Tuple[str, Tuple[str, ...]]] = []
    for ch in children:
        out.extend(_flatten_recipe_tree(ch, next_steps))
    return out


def _flatten_assembled_contents(
    nodes: Optional[List[Dict[str, Any]]]
) -> Tuple[List[Tuple[str, bool, bool, bool]], bool, bool, bool, str]:
    """Parse Unity AssembledDefinitionNode[] -> ([(ing, cooked, mixed, burned)], any_cooked, any_mixed, any_burned, cook_step)."""
    items: List[Tuple[str, bool, bool, bool]] = []
    any_cooked = False
    any_mixed = False
    any_burned = False
    cstep = ""

    def _walk(n: Optional[Dict[str, Any]], in_cooked: bool, in_mixed: bool, in_burned: bool):
        nonlocal any_cooked, any_mixed, any_burned, cstep
        if not n or not isinstance(n, dict):
            return
        k = n.get("kind", "")
        if k in ("ingredient", "item"):
            nm = n.get("name")
            if nm:
                items.append((canonical_ingredient_name(str(nm)), in_cooked, in_mixed, in_burned))
            return
        prog = str(n.get("progress") or "")
        st = n.get("cooking_step")
        if st:
            cs = canonical_cook_step(str(st))
            if cs:
                cstep = cs
        c_here = in_cooked
        m_here = in_mixed
        b_here = in_burned
        if "Mixed" in k or cstep == "Mixer":
            if prog in ("Mixed", "OverMixed"):
                m_here = True
                any_mixed = True
        elif "Cooked" in k:
            if prog in ("Cooked", "Burnt"):
                c_here = True
                any_cooked = True
            if prog == "Burnt":
                b_here = True
                any_burned = True
        for ch in (n.get("children") or []):
            _walk(ch, c_here, m_here, b_here)

    for item in (nodes or []):
        _walk(item, False, False, False)
    return items, any_cooked, any_mixed, any_burned, cstep


def _flatten_assembled_contents_v414(
    nodes: Optional[List[Dict[str, Any]]]
) -> Tuple[List[Tuple[str, bool, bool, bool, Tuple[str, ...]]], bool, bool, bool, str]:
    """Lossless Unity AssembledDefinitionNode[] parser returning exact chronological completed steps per leaf.

    Returns `(items, any_cooked, any_mixed, any_burned, outer_cstep)` where each item is
    `(canonical_ing, cooked_ok, mixed_ok, burned, done_steps_chronological)` with `done_steps_chronological`
    in inner-to-outer execution order (e.g. `('Mixer', 'Oven')` for baked cake, `('Pot',)` for boiled pasta),
    matching `tuple(reversed(steps))` of `_flatten_recipe_tree`.
    """
    items: List[Tuple[str, bool, bool, bool, Tuple[str, ...]]] = []
    any_cooked = False
    any_mixed = False
    any_burned = False
    outer_cstep = ""

    def _walk(
        n: Optional[Dict[str, Any]],
        in_cooked: bool,
        in_mixed: bool,
        in_burned: bool,
        steps_outer: Tuple[str, ...],
    ) -> None:
        nonlocal any_cooked, any_mixed, any_burned, outer_cstep
        if not n or not isinstance(n, dict):
            return
        k = str(n.get("kind") or "")
        if k in ("ingredient", "item"):
            nm = n.get("name")
            if nm:
                chron = tuple(reversed(steps_outer))
                items.append((canonical_ingredient_name(str(nm)), in_cooked, in_mixed, in_burned, chron))
            return
        prog = str(n.get("progress") or "")
        st = n.get("cooking_step")
        cs = canonical_cook_step(str(st)) if st else ""
        if cs:
            outer_cstep = cs
        c_here = in_cooked
        m_here = in_mixed
        b_here = in_burned
        next_steps = steps_outer
        if "Mixed" in k or cs == "Mixer":
            if prog == "OverMixed":
                b_here = True
                any_burned = True
            elif prog == "Mixed":
                m_here = True
                any_mixed = True
                if "Mixer" not in next_steps:
                    next_steps = next_steps + ("Mixer",)
        elif "Cooked" in k:
            if prog == "Burnt":
                b_here = True
                any_burned = True
            elif prog == "Cooked":
                c_here = True
                any_cooked = True
                if cs and cs not in next_steps:
                    next_steps = next_steps + (cs,)
        for ch in (n.get("children") or []):
            _walk(ch, c_here, m_here, b_here, next_steps)

    for item in (nodes or []):
        _walk(item, False, False, False, ())
    return items, any_cooked, any_mixed, any_burned, outer_cstep


@dataclass
class NativeObsV4:
    ego_grid: np.ndarray         # (EGO_GRID_C, 9, 9) float32
    entities: np.ndarray         # (MAX_ENT, D_ENT) float32
    entity_mask: np.ndarray      # (MAX_ENT,) bool
    entity_ids: np.ndarray       # (MAX_ENT,) int64 — Unity InstanceID per token for SkillExecutor!
    globals_vec: np.ndarray      # (D_GLOB,) float32
    action_mask: np.ndarray      # (MAX_ACTIONS,) bool — pure physical legality mask!
    curiosity_state: np.ndarray  # (NATIVE_CURIOSITY_DIM,) float32 — 48d D4-invariant, zero Noisy-TV!


def decode_skill_action(
    action_idx: int,
    entity_ids: np.ndarray,
    sym_id: int = 0,
) -> Tuple[int, int, float, float]:
    """Decode policy discrete action -> C# STEP_SKILL_2P (op, target_id, world_dx, world_dz)."""
    a = int(action_idx)
    ptr_end = MAX_ENT * NUM_ENTITY_SKILLS
    if 0 <= a < ptr_end:
        e_idx = a // NUM_ENTITY_SKILLS
        sk = a % NUM_ENTITY_SKILLS
        tid = int(entity_ids[e_idx]) if e_idx < len(entity_ids) else 0
        if tid == 0:
            return OP_WAIT, 0, 0.0, 0.0
        op = OP_INTERACT if sk == 0 else (OP_WORK if sk == 1 else OP_THROW_AT)
        return op, tid, 0.0, 0.0
    esc = a - ptr_end
    if 1 <= esc < NUM_ESCAPE_ACTIONS:
        dx_s, dz_s = RAW_MOVE_DIRS[esc]
        wx, wz = invert_d4_vec(dx_s, dz_s, sym_id)
        return OP_RAW_MOVE, 0, float(wx), float(wz)
    return OP_WAIT, 0, 0.0, 0.0


class NativeObsBuilderV4:
    """Zero-Static-Grid, Collision-Free Dynamic Observation & Pure-Physics Action Mask Builder (v4.1 / v4.14)."""

    def __init__(
        self,
        levelinfo_json: Dict[str, Any],
        fallback_stations_json: Optional[Dict[str, Any]] = None,
        obs_version: str = "v413",
        slot_perm: Optional[Sequence[int]] = None,
    ):
        self.obs_version = str(obs_version)
        self.d_ent = ent_dim_for_version(self.obs_version)
        self.scene = str(levelinfo_json.get("scene") or (fallback_stations_json or {}).get("scene") or "unknown")
        self.time_limit = max(float(levelinfo_json.get("time_limit", 180.0) or 180.0), 1.0)
        self.recipes_before_timer = int(levelinfo_json.get("recipes_before_timer_starts", 0) or 0)

        self.recipe_specs: Dict[str, List[Tuple[str, Tuple[str, ...]]]] = {}
        raw_ings: set[str] = set()
        for rec in (levelinfo_json.get("recipes") or []):
            rname = str(rec.get("name") or "")
            if rname:
                reqs = _flatten_recipe_tree(rec.get("tree"))
                self.recipe_specs[rname] = reqs
                for ing, _ in reqs:
                    if ing:
                        raw_ings.add(ing)

        self.choppable_ings: set[str] = set()
        self._fallback_stations: List[Dict[str, Any]] = []
        self._fallback_platforms: List[Dict[str, Any]] = []
        if fallback_stations_json:
            self._parse_fallback_stations(fallback_stations_json, raw_ings)

        if slot_perm is not None and len(slot_perm) == MAX_ING_SLOTS:
            self._slot_perm = [int(x) % MAX_ING_SLOTS for x in slot_perm]
        else:
            self._slot_perm = list(range(MAX_ING_SLOTS))

        # Deterministic (or episode-permuted under S_K) per-level anonymous IngSlot 0..7
        self.ing_slot: Dict[str, int] = {}
        for idx, name in enumerate(sorted(raw_ings)):
            self.ing_slot[name] = self._slot_perm[idx % MAX_ING_SLOTS]

        # Monotonic per-episode topology trackers for v4.14 Channel-1 curiosity (reset per episode)
        self.reset_episode_state()

    def reset_episode_state(self) -> None:
        """Reset monotonic per-episode physical topology & cooker-modality trackers (v4.14 curiosity)."""
        self._ever_on_dyn = np.zeros(4, dtype=np.float32)
        self._ever_transferred = np.zeros(4, dtype=np.float32)
        self._ever_dyn_moved = np.zeros(4, dtype=np.float32)
        self._ever_boarded_platform = np.zeros(2, dtype=np.float32)
        self._init_on_plat_mask: Optional[int] = None
        self._item_init_reach: Dict[Tuple[int, int], int] = {}
        self._item_dyn_origin: Dict[Tuple[int, int], Tuple[float, float, float]] = {}
        self._ever_cooker_mod_active: set[str] = set()
        self._ever_cooker_mod_done: set[str] = set()

    def _parse_fallback_stations(self, stations_json: Dict[str, Any], raw_ings: set[str]) -> None:
        """Offline fallback when building observations from exported static data/levels/* JSONs in tests."""
        seen_ids = set()
        for s in (stations_json.get("stations") or []):
            pos = s.get("pos")
            if not pos or len(pos) < 3:
                continue
            sid = int(s.get("id") or (len(self._fallback_stations) + 100000))
            if sid in seen_ids:
                continue
            seen_ids.add(sid)
            spawns = s.get("spawns_order_node") or s.get("spawns")
            kind = "counter"
            if spawns:
                kind = "crate"
                cn = canonical_ingredient_name(spawns)
                raw_ings.add(cn)
                if s.get("spawns_choppable"):
                    self.choppable_ings.add(cn)
            elif s.get("is_serving"):
                kind = "serving"
            elif s.get("is_washing"):
                kind = "washing"
            elif s.get("is_drying") or s.get("is_plate_return"):
                kind = "plate_slot"
            elif s.get("is_chopping_board"):
                kind = "chopping_board"
            elif s.get("is_mixer") or s.get("is_cooker"):
                kind = "cooker_station"
            elif s.get("is_bin"):
                kind = "bin"
            elif s.get("is_conveyor"):
                kind = "conveyor"
            elif s.get("is_switch"):
                kind = "switch_portal"

            self._fallback_stations.append({
                "id": sid,
                "kind": kind,
                "pos": [float(pos[0]), float(pos[1]), float(pos[2])],
                "has_item": False,
                "spawns": canonical_ingredient_name(spawns) if spawns else "",
                "choppable": bool(s.get("spawns_choppable", False)),
                "throwable": bool(s.get("spawns_throwable", False)),
                "is_prep": bool(s.get("spawns_is_prep", False)),
                "is_cookable_prep": bool(s.get("spawns_is_cookable_prep", False)),
                "cooker_type": canonical_cook_step(str(s.get("cooker_type") or ("Mixer" if s.get("is_mixer") else ""))),
                "conv_next": s.get("conveyor_next_pos"),
                "is_drying": bool(s.get("is_drying", False)),
                "is_flammable": bool(s.get("is_flammable", False)),
                "is_switch": bool(s.get("is_switch", False)),
            })
        for pt in (stations_json.get("portals") or []):
            pos = pt.get("pos")
            if not pos or len(pos) < 3:
                continue
            sid = int(pt.get("id") or (len(self._fallback_stations) + 200000))
            if sid in seen_ids:
                continue
            seen_ids.add(sid)
            self._fallback_stations.append({
                "id": sid,
                "kind": "switch_portal",
                "pos": [float(pos[0]), float(pos[1]), float(pos[2])],
                "has_item": False,
                "is_portal": True,
                "accepts_player": bool(pt.get("accepts_player", True)),
                "accepts_item": bool(pt.get("accepts_item", False)),
                "exit_pos": pt.get("exit_pos"),
            })
        for gi, g in enumerate(stations_json.get("dynamic_gimmicks") or []):
            if g.get("kind") in ("pilot_movement", "pilot_rotation") and g.get("pos"):
                p = [float(g["pos"][0]), float(g["pos"][1]), float(g["pos"][2])]
                self._fallback_platforms.append({
                    "id": 300000 + gi,
                    "name": str(g.get("name") or f"platform_{gi}"),
                    "is_rot": g.get("kind") == "pilot_rotation",
                    "pos": p,
                    "rot_y": 0.0,
                    "init_pos": list(p),
                    "init_rot_y": 0.0,
                })

    def _slot_of(self, name: Optional[str]) -> int:
        if not name:
            return -1
        cn = canonical_ingredient_name(str(name))
        if not cn:
            return -1
        slot = self.ing_slot.get(cn)
        if slot is None:
            slot = self._slot_perm[len(self.ing_slot) % MAX_ING_SLOTS]
            self.ing_slot[cn] = slot
        return slot

    def _sync_dynamic_ing_props(self, state: Dict[str, Any]) -> None:
        for st in (state.get("stations") or []):
            sp = st.get("spawns")
            if sp:
                cn = canonical_ingredient_name(str(sp))
                self._slot_of(cn)
                if st.get("choppable"):
                    self.choppable_ings.add(cn)
        for it in (state.get("items") or []):
            on = it.get("order_node")
            if on:
                cn = canonical_ingredient_name(str(on))
                self._slot_of(cn)
                if it.get("is_workable") or (it.get("work_progress") is not None):
                    self.choppable_ings.add(cn)

    def _resolve_stations_and_platforms(self, state: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        stations_live = state.get("stations")
        stations = stations_live if (stations_live is not None and len(stations_live) > 0) else self._fallback_stations
        plats_live = state.get("platforms")
        platforms = plats_live if plats_live is not None else self._fallback_platforms
        return stations, platforms

    @staticmethod
    def _is_item_on_cooker(it: Dict[str, Any], cooker_xyz: List[Tuple[float, float, float]]) -> bool:
        """Exact Unity `on_cooker` truth (with 3D offline fallback for legacy static JSONs)."""
        if "on_cooker" in it:
            return bool(it.get("on_cooker", False))
        if it.get("is_held"):
            return False
        pos = it.get("pos")
        if not pos or len(pos) < 3:
            return False
        ix, iy, iz = float(pos[0]), float(pos[1]), float(pos[2])
        return any(abs(ix - cx) < 0.65 and abs(iz - cz) < 0.65 and abs(iy - cy) < 1.2 for cx, cy, cz in cooker_xyz)

    def build_pair(
        self,
        state: Dict[str, Any],
        prev_ops: Tuple[int, int] = (OP_WAIT, OP_WAIT),
        prev_changed: Tuple[float, float] = (1.0, 1.0),
        prev_reward: float = 0.0,
        prev_score_delta: float = 0.0,
        sym_id: int = 0,
        pinned_ids: Tuple[int, int] = (0, 0),
    ) -> List[NativeObsV4]:
        self._sync_dynamic_ing_props(state)
        stations, platforms = self._resolve_stations_and_platforms(state)
        if self.obs_version == "v414":
            curiosity_vec = self._build_curiosity_state_v414(state, stations, platforms)
        else:
            curiosity_vec = self._build_curiosity_state(state, stations, platforms)
        return [
            self._build_one(
                state, stations, platforms, 0,
                prev_ops[0], prev_changed[0], prev_reward, prev_score_delta, sym_id, curiosity_vec,
                pinned_id=int(pinned_ids[0]) if pinned_ids else 0,
            ),
            self._build_one(
                state, stations, platforms, 1,
                prev_ops[1], prev_changed[1], prev_reward, prev_score_delta, sym_id, curiosity_vec,
                pinned_id=int(pinned_ids[1]) if pinned_ids else 0,
            ),
        ]

    def _build_curiosity_state(
        self,
        state: Dict[str, Any],
        stations: List[Dict[str, Any]],
        platforms: List[Dict[str, Any]],
    ) -> np.ndarray:
        """48-Dim Pure D4-Invariant, Clock-Free, Zero-Noisy-TV Kitchen Transformation Fingerprint (v4.3).

        Strictly immune to:
          - Zero-cost reversible flip bits (holding/dropping dish/plate/extinguisher, interacting flag) -> [0..5] = 0
          - Overcooking/burning/fire-spreading Noisy-TV (`cook_prog/mix_prog` capped at 1.0, burnt/on-fire utensils
            excluded, active fire count [42] = 0)
          - Raw-crate counter-littering, empty-plate shuffling, and terminal-toggle jiggling!
        Every non-zero transition corresponds to a genuine irreversible physical kitchen milestone
        (chopping, on-cooker cooking/mixing up to 100%, clean plating, cooked-in-plate, washing,
        delivering, or coarse 1.0m platform displacement).

        Layout (48 dims):
          [0..5]   : reserved 0.0 (zero reversible flip-bit exploits!)
          [6..13]  : per-IngSlot chopped ingredient count
          [14..21] : per-IngSlot actively cooking/mixing ON COOKER (or finished non-burnt cooked/mixed) count
          [22..29] : per-IngSlot clean-plated non-burnt ingredient count
          [30..31] : raw workable items on board, continuous work_progress sum (incl. m_subProgress)
          [32..35] : ON-COOKER non-burnt utensil contents, cook_prog (<=1.0), mix_prog (<=1.0), cooked/mixed utensils
          [36..39] : plated total ings, plates_1, plates_2 (>=2 ings), plates_3p (>=3 ings)
          [40..43] : dirty plates IN SINK (irreversible load), wash progress, reserved 0.0 (NO fire Noisy-TV!), deliveries
          [44..45] : multi-ingredient non-burnt pots (len>=2 on cooker/cooked), cooked/mixed ingredients inside clean plates
          [46..47] : reserved 0.0 (zero reversible platform-wiggle Noisy-TV!)
        """
        v = np.zeros(NATIVE_CURIOSITY_DIM, dtype=np.float32)

        board_xyz: List[Tuple[float, float, float]] = [
            (float(s["pos"][0]), float(s["pos"][1]), float(s["pos"][2]))
            for s in stations if s.get("kind") == "chopping_board" and s.get("pos") and len(s["pos"]) >= 3
        ]
        cooker_xyz: List[Tuple[float, float, float]] = [
            (float(s["pos"][0]), float(s["pos"][1]), float(s["pos"][2]))
            for s in stations if s.get("kind") == "cooker_station" and s.get("pos") and len(s["pos"]) >= 3
        ]
        fire_ids: set[int] = {int(fl.get("id") or 0) for fl in (state.get("fires") or []) if int(fl.get("id") or 0) != 0}

        items = state.get("items") or []
        n_raw_on_board = 0
        work_prog_sum = 0.0
        n_in_pots_active = 0
        n_pots_cooked = 0
        n_pots_multi = 0
        cook_prog_sum = 0.0
        mix_prog_sum = 0.0
        n_plated_ings = 0
        n_plated_cooked_ings = 0
        n_plates_1 = 0
        n_plates_2 = 0
        n_plates_3p = 0

        for it in items:
            k = str(it.get("kind", ""))
            nm_l = str(it.get("name", "")).lower()
            is_workable = bool(it.get("is_workable", False)) or (it.get("work_progress") is not None)
            is_plate = k in ("plate", "clean_plate_stack", "dirty_plate_stack") or bool(it.get("is_plate", False)) or ("plate" in nm_l)
            is_dirty = (k == "dirty_plate_stack") or bool(it.get("is_dirty_stack", False)) or ("dirty" in nm_l)
            # Check is_workable BEFORE is_utensil so raw Pizza Dough (is_workable=True & is_cookable_prep=True) scores chopping!
            is_utensil = (not is_plate) and (not is_workable) and (
                (k == "utensil") or bool(it.get("is_cookable_prep", False)) or ("cook_time" in it) or ("mix_time" in it)
            )

            if is_dirty:
                continue
            elif is_plate:
                cnts = it.get("contents") or []
                c_items, _, _, _, _ = _flatten_assembled_contents(cnts)
                clean_c = [(ing, ic, im, ib) for (ing, ic, im, ib) in c_items if not ib]
                nc = len(clean_c) if c_items else len(cnts)
                n_plated_ings += nc
                if nc == 1:
                    n_plates_1 += 1
                elif nc == 2:
                    n_plates_2 += 1
                elif nc >= 3:
                    n_plates_3p += 1
                for ing, ic, im, _ in clean_c:
                    if ic or im:
                        n_plated_cooked_ings += 1
                    sl = self._slot_of(ing)
                    if sl >= 0:
                        v[22 + sl] = min(v[22 + sl] + 0.5, 1.5)
            elif is_utensil:
                cnts = it.get("contents") or []
                c_items, _, _, c_burned, _ = _flatten_assembled_contents(cnts)
                cp = float(it.get("cook_progress", 0.0) or 0.0)
                ct = max(float(it.get("cook_time", 12.0) or 12.0), 1.0)
                mp = float(it.get("mix_progress", 0.0) or 0.0)
                mt = max(float(it.get("mix_time", 12.0) or 12.0), 1.0)
                iid = int(it.get("id") or 0)
                hid = int(it.get("host_id") or 0)
                is_burnt = (
                    bool(it.get("is_burning", False))
                    or bool(it.get("is_overmixed", False))
                    or bool(it.get("on_fire", False))
                    or bool(it.get("host_on_fire", False))
                    or (iid != 0 and iid in fire_ids)
                    or (hid != 0 and hid in fire_ids)
                    or c_burned
                    or (cp > 2.0 * ct)
                    or (mp > 2.0 * mt)
                )
                if not is_burnt:
                    on_cooker = self._is_item_on_cooker(it, cooker_xyz)
                    is_cooked_done = bool(it.get("is_cooked"))
                    is_mixed_done = bool(it.get("is_mixed"))
                    is_done_any = is_cooked_done or is_mixed_done
                    # Preserve active_cook once cooking/mixing has actually started (>0.01s) so lifting or
                    # pouring half-cooked/mixed contents into an oven/pan NEVER flips cooking dims back to 0!
                    # Raw unstarted food (cp==0, mp==0) in an off-cooker dead pot still scores strictly 0 (B17).
                    has_started_cook = bool(cnts) and ((cp > 0.01) or (mp > 0.01))
                    active_cook = on_cooker or is_done_any or has_started_cook
                    # Count flattened non-burnt ingredients so MixedCompositeAssembledNode poured into a FryingPan
                    # keeps its true ingredient count (e.g. 2 for Egg+Flour) instead of collapsing to len(cnts)==1!
                    clean_ut_items = [(ing, ic, im, ib) for (ing, ic, im, ib) in c_items if not ib]
                    n_ing_ut = len(clean_ut_items) if clean_ut_items else len(cnts)
                    if active_cook and n_ing_ut > 0:
                        n_in_pots_active += n_ing_ut
                        if n_ing_ut >= 2:
                            n_pots_multi += 1
                        # Distinguish actively cooking/mixing (+0.25) < mixed batter (+0.40) < truly baked/fried (+0.65)
                        # so Mixer -> Oven (Cake) and Mixer -> FryingPan (Pancake) retain a clear novelty step!
                        inc = 0.65 if is_cooked_done else (0.40 if is_mixed_done else 0.25)
                        for ing, _, _, _ in clean_ut_items:
                            sl = self._slot_of(ing)
                            if sl >= 0:
                                v[14 + sl] = min(v[14 + sl] + inc, 1.5)
                    if is_done_any and n_ing_ut > 0:
                        n_pots_cooked += 1.0 if is_cooked_done else 0.5
                    if active_cook and n_ing_ut > 0:
                        # Cap normalized cooking/mixing progress strictly at 1.0 (NEVER reward 100%->200% burning!)
                        cook_prog_sum += math.floor(min(max(cp, 0.0) / ct, 1.0) * 4.0) * 0.25
                        mix_prog_sum += math.floor(min(max(mp, 0.0) / mt, 1.0) * 4.0) * 0.25
            else:
                if "extinguisher" in nm_l:
                    continue
                on = it.get("order_node")
                cn = canonical_ingredient_name(str(on)) if on else ""
                if is_workable:
                    wp = float(it.get("work_progress") or 0.0)
                    work_prog_sum += math.floor(min(max(wp, 0.0), 1.0) * 8.0) * 0.125
                    if not it.get("is_held"):
                        if "host_kind" in it:
                            on_brd = (str(it.get("host_kind") or "") == "chopping_board")
                        else:
                            pos = it.get("pos")
                            on_brd = bool(pos and len(pos) >= 3) and any(
                                abs(float(pos[0]) - bx) < 0.75 and abs(float(pos[2]) - bz) < 0.75 and abs(float(pos[1]) - by) < 1.2
                                for bx, by, bz in board_xyz
                            )
                        if on_brd:
                            n_raw_on_board += 1
                elif cn and (cn in self.choppable_ings):
                    work_prog_sum += 1.0
                    sl = self._slot_of(cn)
                    if sl >= 0:
                        v[6 + sl] = min(v[6 + sl] + 0.5, 1.5)

        sinks = state.get("sinks") or []
        sink_dirty = sum(int(sk.get("plate_count", 0) or 0) for sk in sinks)
        sink_clean_prog = sum(
            math.floor(
                min(max(float(sk.get("cleaning_timer", 0.0) or 0.0), 0.0) / max(float(sk.get("clean_plate_time", 2.5) or 2.5), 0.5), 1.0) * 4.0
            ) * 0.25
            for sk in sinks
        )
        rnd = state.get("round") or {}

        v[30] = min(n_raw_on_board / 4.0, 2.0)
        v[31] = min(work_prog_sum / 4.0, 2.5)
        v[32] = min(n_in_pots_active / 6.0, 2.0)
        v[33] = min(cook_prog_sum / 4.0, 2.5)
        v[34] = min(mix_prog_sum / 4.0, 2.5)
        v[35] = min(n_pots_cooked / 4.0, 2.0)
        v[36] = min(n_plated_ings / 8.0, 2.5)
        v[37] = min(n_plates_1 / 4.0, 2.0)
        v[38] = min(n_plates_2 / 4.0, 2.0)
        v[39] = min(n_plates_3p / 4.0, 2.0)
        v[40] = min(sink_dirty / 6.0, 2.0)
        v[41] = min(sink_clean_prog / 2.0, 2.0)
        v[42] = 0.0  # Strictly zero: fire count / spreading is a non-stationary Noisy-TV!
        v[43] = min(float(rnd.get("deliveries", 0) or 0) / 10.0, 3.0)
        v[44] = min(n_pots_multi / 3.0, 2.0)
        v[45] = min(n_plated_cooked_ings / 4.0, 2.0)

        # [46..47]: Monotonic per-episode geometric reachability expansion (exported by C# `ever_reach_core`).
        # Strictly non-decreasing within an episode -> immune to reversible platform-wiggle & periodic-bridge
        # Cartesian Noisy-TV, 100% D4-invariant & held-item independent, while providing genuine curiosity
        # when docking a MovingPlatform or riding a vertical lift unlocks previously unreachable core stations!
        erc = state.get("ever_reach_core")
        if isinstance(erc, (list, tuple)) and len(erc) >= 2:
            v[46] = min(float(erc[0] or 0.0) / 20.0, 2.0)
            v[47] = min(float(erc[1] or 0.0) / 20.0, 2.0)
        return v

    def _build_curiosity_state_v414(
        self,
        state: Dict[str, Any],
        stations: List[Dict[str, Any]],
        platforms: List[Dict[str, Any]],
    ) -> np.ndarray:
        """48-Dim Additively Factored, Strictly (D4 x S_K)-Invariant, Order-Free Curiosity State (v4.14).

        Partitioned into TWO orthogonal subspaces hashed by SEPARATE EpisodicNoveltyTrackers & RND modules
        (zero Cartesian product state resurrection!):
          - Channel 0 [0..31]  (V414_CUR_PROC_DIM=32): S_K-invariant physical transformation subspace.
              * Replaces 24-dim per-IngSlot counts with S_K-invariant (||u||_1, ||u||_0) multiset norms,
                collapsing 125-state combinatorial mixer farming basins while preserving multi-ingredient progress.
              * Reads `any_mixed` from `_flatten_assembled_contents_v414` so pouring finished batter into a
                stage-2 cooker (OvenCakeTin / FryingPan / Steamer) advances cleanly instead of regressing to 0.
              * Strictly ZERO access to `state['orders']`, clocks, positions, or fire counts (zero Noisy-TV).
          - Channel 1 [32..47] (V414_CUR_TOPO_DIM=16): Strictly monotonic per-episode physical topology subspace.
              * [32..33]: `ever_reach_core` (chef reachability expansion).
              * [34..45]: 12 strictly non-decreasing binary indicators across 4 generic transformation levels
                (0=worked, 1=processed utensil, 2=assembled plate, 3=assembled cooked/mixed):
                  - [34..37]: `ever_on_dyn[l]`       (level-l item ever hosted on `host_is_dyn`)
                  - [38..41]: `ever_transferred[l]`  (level-l item ever reachable/held by agent outside initial reach mask)
                  - [42..45]: `ever_dyn_moved[l]`    (level-l item transported >=2.5m planar or >=1.5m vertical on dynamic host)
              * Total changes in [34..45] are strictly <= 12 per episode (zero ping-pong, zero raw-item littering).
        """
        _ = platforms
        v = np.zeros(NATIVE_CURIOSITY_DIM, dtype=np.float32)

        board_xyz: List[Tuple[float, float, float]] = [
            (float(s["pos"][0]), float(s["pos"][1]), float(s["pos"][2]))
            for s in stations if s.get("kind") == "chopping_board" and s.get("pos") and len(s["pos"]) >= 3
        ]
        cooker_xyz: List[Tuple[float, float, float]] = [
            (float(s["pos"][0]), float(s["pos"][1]), float(s["pos"][2]))
            for s in stations if s.get("kind") == "cooker_station" and s.get("pos") and len(s["pos"]) >= 3
        ]
        dyn_station_ids: set[int] = {
            int(s.get("id") or 0) for s in stations if s.get("is_dyn") and int(s.get("id") or 0) != 0
        }
        fire_ids: set[int] = {
            int(fl.get("id") or 0) for fl in (state.get("fires") or []) if int(fl.get("id") or 0) != 0
        }
        players = state.get("players") or []
        held_id_0 = int((players[0].get("held") or {}).get("id") or 0) if len(players) > 0 else 0
        held_id_1 = int((players[1].get("held") or {}).get("id") or 0) if len(players) > 1 else 0
        # Exact physical same-island detector: if ANY station is simultaneously reachable by both chefs,
        # holding & dropping an item on that shared island is NOT a cross-island transfer!
        same_island_now = any(
            ("p_int" in s) and ((int(s.get("p_int") or 0) & 3) == 3)
            for s in stations
        )
        # Track monotonic boarding of PilotMovement / PilotRotation platforms for chefs that started OFF them
        on_plat_mask = 0
        for pl_obj in platforms:
            on_plat_mask |= int(pl_obj.get("on_mask", 0) or 0)
        if self._init_on_plat_mask is None:
            self._init_on_plat_mask = on_plat_mask
        for ci_p in range(2):
            bit_p = 1 << ci_p
            if (on_plat_mask & bit_p) and not (self._init_on_plat_mask & bit_p):
                self._ever_boarded_platform[ci_p] = 1.0

        items = state.get("items") or []
        n_raw_on_board = 0
        work_prog_sum = 0.0
        n_chopped_total = 0
        chopped_distinct: set[str] = set()

        n_in_pots_active = 0
        n_ut_dist_sum = 0
        max_ut_dist = 0
        n_pots_multi = 0
        mix_prog_sum = 0.0
        cook_prog_sum = 0.0
        n_mixed_done_ut = 0
        n_mixed_in_stg2_ut = 0
        n_mixed_on_stg2_cooker = 0
        n_cooked_done_ut = 0
        n_stg2_cooked_done_ut = 0
        max_cooked_dist = 0
        n_done_off_source_ut = 0

        n_plated_ings = 0
        n_plated_dist_sum = 0
        max_plate_dist = 0
        max_plate_cook_mods = 0
        n_plates_1 = 0
        n_plates_2 = 0
        n_plates_3p = 0
        n_plated_cooked_ings = 0
        n_plated_stg2_ings = 0

        def _update_topo(it_obj: Dict[str, Any], iid_v: int, levels: Tuple[int, ...]) -> None:
            if not levels:
                return
            if iid_v != 0 and (iid_v == held_id_0 or iid_v == held_id_1):
                rmask = 3 if same_island_now else (1 if iid_v == held_id_0 else 2)
            elif "p_int" in it_obj:
                rmask = int(it_obj["p_int"]) & 3
            else:
                rmask = 0
            hid_v = int(it_obj.get("host_id") or 0)
            on_dyn = bool(it_obj.get("host_is_dyn", False)) or (hid_v != 0 and hid_v in dyn_station_ids)
            pos_v = it_obj.get("pos")
            has_pos = bool(pos_v and len(pos_v) >= 3)
            for lv in levels:
                if iid_v != 0 and rmask != 0:
                    key = (iid_v, lv)
                    prev_rm = self._item_init_reach.get(key)
                    if prev_rm is None:
                        self._item_init_reach[key] = rmask
                    elif (rmask & ~prev_rm) != 0:
                        self._ever_transferred[lv] = 1.0
                if on_dyn:
                    self._ever_on_dyn[lv] = 1.0
                    if iid_v != 0 and has_pos:
                        px, py, pz = float(pos_v[0]), float(pos_v[1]), float(pos_v[2])
                        key = (iid_v, lv)
                        orig = self._item_dyn_origin.get(key)
                        if orig is None:
                            self._item_dyn_origin[key] = (px, py, pz)
                        elif math.hypot(px - orig[0], pz - orig[2]) >= 2.5 or abs(py - orig[1]) >= 1.5:
                            self._ever_dyn_moved[lv] = 1.0

        for it in items:
            k = str(it.get("kind", ""))
            nm_l = str(it.get("name", "")).lower()
            iid = int(it.get("id") or 0)
            hid = int(it.get("host_id") or 0)
            is_workable = bool(it.get("is_workable", False)) or (it.get("work_progress") is not None)
            is_plate = k in ("plate", "clean_plate_stack", "dirty_plate_stack") or bool(it.get("is_plate", False)) or ("plate" in nm_l)
            is_dirty = (k == "dirty_plate_stack") or bool(it.get("is_dirty_stack", False)) or ("dirty" in nm_l)
            is_utensil = (not is_plate) and (not is_workable) and (
                (k == "utensil") or bool(it.get("is_cookable_prep", False)) or ("cook_time" in it) or ("mix_time" in it)
            )

            if is_dirty:
                continue
            elif is_plate:
                cnts = it.get("contents") or []
                c_items, _, _, _, _ = _flatten_assembled_contents_v414(cnts)
                clean_c = [x for x in c_items if not x[3]]
                nc = len(clean_c) if c_items else len(cnts)
                nd = len({x[0] for x in clean_c}) if clean_c else (1 if cnts else 0)
                n_plated_ings += nc
                n_plated_dist_sum += nd
                if nd > max_plate_dist:
                    max_plate_dist = nd
                if nc == 1:
                    n_plates_1 += 1
                elif nc == 2:
                    n_plates_2 += 1
                elif nc >= 3:
                    n_plates_3p += 1
                has_ck_or_mx = False
                plate_mods: set[str] = set()
                for _, ic, im, _, dsteps in clean_c:
                    if ic or im:
                        n_plated_cooked_ings += 1
                        has_ck_or_mx = True
                    if ic and im:
                        n_plated_stg2_ings += 1
                    for ds in dsteps:
                        if ds in COOK_STEP_TO_IDX:
                            plate_mods.add(ds)
                if len(plate_mods) > max_plate_cook_mods:
                    max_plate_cook_mods = len(plate_mods)
                if nc > 0:
                    _update_topo(it, iid, (2, 3) if has_ck_or_mx else (2,))
            elif is_utensil:
                cnts = it.get("contents") or []
                c_items, c_cooked, c_mixed, c_burned, _ = _flatten_assembled_contents_v414(cnts)
                cp = float(it.get("cook_progress", 0.0) or 0.0)
                ct = max(float(it.get("cook_time", 12.0) or 12.0), 1.0)
                mp = float(it.get("mix_progress", 0.0) or 0.0)
                mt = max(float(it.get("mix_time", 12.0) or 12.0), 1.0)
                is_burnt = (
                    bool(it.get("is_burning", False))
                    or bool(it.get("is_overmixed", False))
                    or bool(it.get("on_fire", False))
                    or bool(it.get("host_on_fire", False))
                    or (iid != 0 and iid in fire_ids)
                    or (hid != 0 and hid in fire_ids)
                    or c_burned
                    or (cp > 2.0 * ct)
                    or (mp > 2.0 * mt)
                )
                if not is_burnt:
                    on_cooker = self._is_item_on_cooker(it, cooker_xyz)
                    is_held_any = bool(it.get("is_held")) or (iid != 0 and (iid == held_id_0 or iid == held_id_1))
                    is_cooked_done = bool(it.get("is_cooked")) or c_cooked
                    is_mixed_done = bool(it.get("is_mixed")) or c_mixed
                    is_done_any = is_cooked_done or is_mixed_done
                    has_started_cook = bool(cnts) and ((cp > 0.01) or (mp > 0.01))
                    active_cook = on_cooker or is_done_any or has_started_cook
                    clean_ut_items = [x for x in c_items if not x[3]]
                    n_ing_ut = len(clean_ut_items) if clean_ut_items else len(cnts)
                    n_dist_ut = len({x[0] for x in clean_ut_items}) if clean_ut_items else (1 if cnts else 0)
                    is_stg2_pour_container = ("cook_time" in it) and ("mix_time" not in it)
                    hk_str = str(it.get("host_kind") or "")
                    # Dual-handler utensils (e.g. utensil_mixer_01 on s_balloon_6_4 has BOTH mix_time & cook_time=OvenCakeTin!)
                    # transition to stage 2 when placed onto a non-mixing cooker station (host_kind != "mixing_station").
                    if "host_kind" in it:
                        on_mixing_st = on_cooker and (hk_str == "mixing_station")
                        on_non_mixer_cooker = on_cooker and (hk_str != "mixing_station")
                    else:
                        on_mixing_st = on_cooker and ("mix_time" in it) and (cp <= 0.01)
                        on_non_mixer_cooker = on_cooker and (is_stg2_pour_container or (cp > 0.01))
                    raw_ut_cs = it.get("cook_step") or it.get("cook_station_type")
                    ut_cs = canonical_cook_step(str(raw_ut_cs)) if raw_ut_cs else ""
                    if active_cook and n_ing_ut > 0:
                        n_in_pots_active += n_ing_ut
                        n_ut_dist_sum += n_dist_ut
                        if n_dist_ut > max_ut_dist:
                            max_ut_dist = n_dist_ut
                        if n_dist_ut >= 2:
                            n_pots_multi += 1
                        cook_prog_sum += math.floor(min(max(cp, 0.0) / ct, 1.0) * 4.0) * 0.25
                        mix_prog_sum += math.floor(min(max(mp, 0.0) / mt, 1.0) * 4.0) * 0.25
                        # Track distinct physical cooker modalities activated / completed (order-free, S_K-invariant!)
                        if ("mix_time" in it) and (mp > 0.01 or is_mixed_done or on_mixing_st):
                            self._ever_cooker_mod_active.add("Mixer")
                        if ut_cs in COOK_STEP_TO_IDX and ut_cs != "Mixer" and (cp > 0.01 or is_cooked_done or on_non_mixer_cooker):
                            self._ever_cooker_mod_active.add(ut_cs)
                        if is_mixed_done:
                            n_mixed_done_ut += 1
                            self._ever_cooker_mod_done.add("Mixer")
                        if c_mixed and is_stg2_pour_container:
                            n_mixed_in_stg2_ut += 1
                        if is_mixed_done and ("cook_time" in it) and on_non_mixer_cooker:
                            n_mixed_on_stg2_cooker += 1
                        if is_cooked_done:
                            n_cooked_done_ut += 1
                            if ut_cs in COOK_STEP_TO_IDX and ut_cs != "Mixer":
                                self._ever_cooker_mod_done.add(ut_cs)
                            if n_dist_ut > max_cooked_dist:
                                max_cooked_dist = n_dist_ut
                            if is_mixed_done:
                                n_stg2_cooked_done_ut += 1
                        # Generic detached-from-source-station indicator (prevents 12s overmix / burn trap!):
                        # Fires when a finished non-burnt utensil is lifted/removed from its active source station.
                        if (is_mixed_done and (not is_cooked_done) and (is_held_any or not on_mixing_st)) or (
                            is_cooked_done and (is_held_any or not on_cooker)
                        ):
                            n_done_off_source_ut += 1
                    if is_done_any and n_ing_ut > 0:
                        _update_topo(it, iid, (1,))
            else:
                if "extinguisher" in nm_l:
                    continue
                on = it.get("order_node")
                cn = canonical_ingredient_name(str(on)) if on else ""
                if is_workable:
                    wp = float(it.get("work_progress") or 0.0)
                    # Coarse 1/4 quantization keeps Channel-0 chopping strictly bounded (<=12 states, zero chop-spam!)
                    work_prog_sum += math.floor(min(max(wp, 0.0), 1.0) * 4.0) * 0.25
                    if not it.get("is_held"):
                        if "host_kind" in it:
                            on_brd = (str(it.get("host_kind") or "") == "chopping_board")
                        else:
                            pos = it.get("pos")
                            on_brd = bool(pos and len(pos) >= 3) and any(
                                abs(float(pos[0]) - bx) < 0.75 and abs(float(pos[2]) - bz) < 0.75 and abs(float(pos[1]) - by) < 1.2
                                for bx, by, bz in board_xyz
                            )
                        if on_brd:
                            n_raw_on_board += 1
                elif cn and (cn in self.choppable_ings):
                    work_prog_sum += 1.0
                    n_chopped_total += 1
                    chopped_distinct.add(cn)
                    _update_topo(it, iid, (0,))

        sinks = state.get("sinks") or []
        sink_dirty = sum(int(sk.get("plate_count", 0) or 0) for sk in sinks)
        sink_clean_prog = sum(
            math.floor(
                min(max(float(sk.get("cleaning_timer", 0.0) or 0.0), 0.0) / max(float(sk.get("clean_plate_time", 2.5) or 2.5), 0.5), 1.0) * 4.0
            ) * 0.25
            for sk in sinks
        )
        rnd = state.get("round") or {}

        # Channel 0 [0..3]: Bounded S_K-invariant chopping subspace (capped at 2 items -> exhausts cleanly!)
        v[0] = min(n_raw_on_board / 2.0, 1.0)
        v[1] = min(work_prog_sum / 2.0, 1.0)
        v[2] = min(n_chopped_total / 2.0, 1.0)
        v[3] = min(len(chopped_distinct) / 2.0, 1.0)
        # Channel 1 [4..19]: S_K-invariant mixing/cooking + detached-done + distinct cooker modalities
        v[4] = min(n_in_pots_active / 6.0, 2.0)
        v[5] = min(max_ut_dist / 4.0, 2.0)
        v[6] = min(n_ut_dist_sum / 6.0, 2.0)
        v[7] = min(mix_prog_sum / 4.0, 2.5)
        v[8] = min(n_mixed_done_ut / 4.0, 2.0)
        v[9] = min(n_mixed_in_stg2_ut / 4.0, 2.0)
        v[10] = min(n_mixed_on_stg2_cooker / 4.0, 2.0)
        v[11] = min(n_pots_multi / 3.0, 2.0)
        v[12] = min(cook_prog_sum / 4.0, 2.5)
        v[13] = min(n_cooked_done_ut / 4.0, 2.0)
        v[14] = min(n_stg2_cooked_done_ut / 4.0, 2.0)
        v[15] = min(max_cooked_dist / 4.0, 2.0)
        v[16] = min(n_done_off_source_ut / 4.0, 2.0)
        v[17] = min(len(self._ever_cooker_mod_active) / 4.0, 1.5)
        v[18] = min(len(self._ever_cooker_mod_done) / 4.0, 1.5)
        v[19] = 0.0
        # Channel 2 [20..31]: S_K-invariant plating, plated cooker modalities, washing & deliveries
        v[20] = min(n_plated_ings / 8.0, 2.5)
        v[21] = min(n_plated_dist_sum / 8.0, 2.5)
        v[22] = min(n_plates_1 / 4.0, 2.0)
        v[23] = min(n_plates_2 / 4.0, 2.0)
        v[24] = min(n_plates_3p / 4.0, 2.0)
        v[25] = min(n_plated_cooked_ings / 4.0, 2.0)
        v[26] = min(n_plated_stg2_ings / 4.0, 2.0)
        v[27] = min(max_plate_dist / 4.0, 2.0)
        v[28] = min(max_plate_cook_mods / 3.0, 2.0)
        v[29] = min(sink_dirty / 6.0, 2.0)
        v[30] = min(sink_clean_prog / 2.0, 2.0)
        v[31] = min(float(rnd.get("deliveries", 0) or 0) / 10.0, 3.0)

        # Channel 3 [32..47]: strictly monotonic physical topology & platform-boarding subspace
        erc = state.get("ever_reach_core")
        if isinstance(erc, (list, tuple)) and len(erc) >= 2:
            v[32] = min(float(erc[0] or 0.0) / 20.0, 2.0)
            v[33] = min(float(erc[1] or 0.0) / 20.0, 2.0)
        v[34:38] = self._ever_on_dyn
        v[38:42] = self._ever_transferred
        v[42:46] = self._ever_dyn_moved
        v[46:48] = self._ever_boarded_platform
        return v

    @staticmethod
    def _write_v414_slot(
        ent: np.ndarray,
        row: int,
        slot: int,
        qty_inc: float = 1.0,
        chopped: bool = False,
        chron_steps: Tuple[str, ...] = (),
    ) -> None:
        """Write lossless, alias-free per-slot features into `ent[row, 72:184]`."""
        if slot < 0 or slot >= MAX_ING_SLOTS:
            return
        ent[row, V414_SLOT_QTY_OFF + slot] = min(ent[row, V414_SLOT_QTY_OFF + slot] + qty_inc, float(V414_SLOT_QTY_MAX))
        if chopped:
            ent[row, V414_SLOT_CHOP_OFF + slot] = 1.0
        if len(chron_steps) >= 1 and chron_steps[0] in COOK_STEP_TO_IDX:
            ent[row, V414_SLOT_STG1_OFF + slot * NUM_COOK_STEPS + COOK_STEP_TO_IDX[chron_steps[0]]] = 1.0
        if len(chron_steps) >= 2 and chron_steps[1] in COOK_STEP_TO_IDX:
            ent[row, V414_SLOT_STG2_OFF + slot * NUM_COOK_STEPS + COOK_STEP_TO_IDX[chron_steps[1]]] = 1.0

    @staticmethod
    def _merge_utensil_steps(
        done_steps: Tuple[str, ...],
        it_is_mixed: bool,
        it_is_cooked: bool,
        ut_cstep: str,
        is_burnt: bool,
    ) -> Tuple[str, ...]:
        """Combine AssembledDefinitionNode chronological steps with outer utensil cooked/mixed truth."""
        if is_burnt:
            return ()
        steps = list(done_steps)
        if it_is_mixed and "Mixer" not in steps:
            steps.insert(0, "Mixer")
        if it_is_cooked and ut_cstep and ut_cstep != "Mixer" and ut_cstep not in steps:
            steps.append(ut_cstep)
        return tuple(steps)

    @staticmethod
    def _finalize_v414_node_summaries(ent: np.ndarray, n_valid: int) -> None:
        """Populate strictly S_K-invariant node-level slot norms into `ent[:n_valid, 28:36]` and clear `36:52`."""
        if n_valid <= 0:
            return
        qty = ent[:n_valid, V414_SLOT_QTY_OFF : V414_SLOT_QTY_OFF + MAX_ING_SLOTS]
        chop = ent[:n_valid, V414_SLOT_CHOP_OFF : V414_SLOT_CHOP_OFF + MAX_ING_SLOTS]
        stg1 = ent[:n_valid, V414_SLOT_STG1_OFF : V414_SLOT_STG1_OFF + MAX_ING_SLOTS * NUM_COOK_STEPS]
        stg2 = ent[:n_valid, V414_SLOT_STG2_OFF : V414_SLOT_STG2_OFF + MAX_ING_SLOTS * NUM_COOK_STEPS]
        q_l1 = qty.sum(axis=-1)
        q_l0 = (qty > 0.5).sum(axis=-1).astype(np.float32)
        c_l1 = chop.sum(axis=-1)
        s1_l1 = stg1.sum(axis=-1)
        s2_l1 = stg2.sum(axis=-1)
        ent[:n_valid, 28] = np.minimum(q_l1 / 4.0, 2.5)
        ent[:n_valid, 29] = np.minimum(q_l0 / 4.0, 2.0)
        ent[:n_valid, 30] = np.minimum(c_l1 / 4.0, 2.0)
        ent[:n_valid, 31] = np.minimum(s1_l1 / 4.0, 2.0)
        ent[:n_valid, 32] = np.minimum(s2_l1 / 4.0, 2.0)
        ent[:n_valid, 33] = (q_l1 > 0.5).astype(np.float32)
        ent[:n_valid, 34] = (s2_l1 > 0.5).astype(np.float32)
        ent[:n_valid, 35] = 0.0
        ent[:n_valid, 36:52] = 0.0

    def _build_ego_grid(
        self,
        state: Dict[str, Any],
        self_idx: int,
        sx: float,
        sz: float,
        stations: List[Dict[str, Any]],
        sym_id: int,
    ) -> np.ndarray:
        grid = np.zeros((EGO_GRID_C, EGO_GRID_SZ, EGO_GRID_SZ), dtype=np.float32)
        ego_list = state.get("ego_grids") or []
        if self_idx < len(ego_list) and isinstance(ego_list[self_idx], dict):
            eg = ego_list[self_idx]
            flags = eg.get("flags") or []
            dys = eg.get("dy") or []
            if len(flags) == 81:
                fl_arr = np.asarray(flags, dtype=np.int32).reshape(9, 9)
                grid[0] = ((fl_arr & 1) != 0).astype(np.float32)   # walkable
                grid[1] = ((fl_arr & 2) != 0).astype(np.float32)   # solid_high
                grid[2] = ((fl_arr & 4) != 0).astype(np.float32)   # counter_low
                grid[3] = ((fl_arr & 8) != 0).astype(np.float32)   # hazard/chasm
            if len(dys) == 81:
                grid[4] = np.clip(np.asarray(dys, dtype=np.float32).reshape(9, 9) / 20.0, -1.0, 1.0)
            for tr in (eg.get("trav") or []):
                if len(tr) >= 3:
                    idx = int(tr[0])
                    if 0 <= idx < 81:
                        r, c = divmod(idx, 9)
                        grid[5, r, c] = _clip(float(tr[1]) / 4.0, -2.0, 2.0)
                        grid[6, r, c] = _clip(float(tr[2]) / 4.0, -2.0, 2.0)
        else:
            grid[0, 4, 4] = 1.0

        def _world_to_rc(wx: float, wz: float) -> Tuple[int, int]:
            c = int(round((wx - sx) / 1.2)) + 4
            r = 4 - int(round((wz - sz) / 1.2))
            return r, c

        players = state.get("players") or []
        mate_idx = 1 - self_idx if len(players) > 1 else -1
        if mate_idx >= 0:
            mp = players[mate_idx].get("pos")
            if mp and len(mp) >= 3:
                mr, mc = _world_to_rc(float(mp[0]), float(mp[2]))
                if 0 <= mr < 9 and 0 <= mc < 9:
                    grid[7, mr, mc] = 1.0

        for st in stations:
            pos = st.get("pos")
            if pos and len(pos) >= 3:
                sr, sc = _world_to_rc(float(pos[0]), float(pos[2]))
                if 0 <= sr < 9 and 0 <= sc < 9:
                    grid[8, sr, sc] = 0.5 if st.get("kind") == "counter" and not st.get("has_item") else 1.0

        for fl in (state.get("fires") or []):
            pos = fl.get("pos")
            if pos and len(pos) >= 3:
                fr, fc = _world_to_rc(float(pos[0]), float(pos[2]))
                if 0 <= fr < 9 and 0 <= fc < 9:
                    grid[9, fr, fc] = float(fl.get("intensity", 1.0) or 1.0)

        return apply_d4_grid(grid, sym_id)

    def _build_one(
        self,
        state: Dict[str, Any],
        stations: List[Dict[str, Any]],
        platforms: List[Dict[str, Any]],
        self_idx: int,
        prev_op: int,
        prev_changed: float,
        prev_reward: float,
        prev_score_delta: float,
        sym_id: int,
        curiosity_vec: np.ndarray,
        pinned_id: int = 0,
    ) -> NativeObsV4:
        is_v414 = (self.obs_version == "v414")
        ent = np.zeros((MAX_ENT, self.d_ent), dtype=np.float32)
        emask = np.zeros(MAX_ENT, dtype=bool)
        eids = np.zeros(MAX_ENT, dtype=np.int64)
        amask = np.zeros(MAX_ACTIONS, dtype=bool)
        # Escape actions (WAIT + 8 RAW_MOVE) are ALWAYS physically legal!
        amask[MAX_ENT * NUM_ENTITY_SKILLS :] = True

        players = state.get("players") or []
        if len(players) <= self_idx:
            return NativeObsV4(
                np.zeros((EGO_GRID_C, EGO_GRID_SZ, EGO_GRID_SZ), dtype=np.float32),
                ent, emask, eids, np.zeros(D_GLOB, dtype=np.float32), amask, curiosity_vec,
            )

        p_self = players[self_idx]
        sx, sy, sz = float(p_self["pos"][0]), float(p_self["pos"][1]), float(p_self["pos"][2])
        SCALE = 10.0

        ego_grid = self._build_ego_grid(state, self_idx, sx, sz, stations, sym_id)

        held_self = p_self.get("held")
        held_id_self = (held_self or {}).get("id")
        self_holding = held_self is not None
        h_kind = str((held_self or {}).get("kind", ""))
        h_name = str((held_self or {}).get("name", "")).lower()
        h_contents = (held_self or {}).get("contents") or []
        self_holding_ext = self_holding and (bool(held_self.get("is_extinguisher")) or ("extinguisher" in h_name))
        self_holding_dirty = self_holding and (
            (h_kind == "dirty_plate_stack") or bool(held_self.get("is_dirty_stack")) or ("dirty" in h_name)
        )
        self_holding_clean_stack = self_holding and (
            (h_kind == "clean_plate_stack")
            or bool(held_self.get("is_clean_stack"))
            or ("platestack" in h_name and not self_holding_dirty)
        )
        self_holding_single_plate = (
            self_holding
            and (not self_holding_dirty)
            and (not self_holding_clean_stack)
            and ((h_kind == "plate") or bool(held_self.get("is_plate")) or ("plate" in h_name))
        )
        self_holding_plate = self_holding_single_plate or self_holding_clean_stack
        self_holding_plate_nonempty = self_holding_single_plate and (len(h_contents) > 0)
        self_holding_prep = self_holding and bool(held_self.get("is_prep_container") or held_self.get("is_cookable_prep"))
        # Pure Unity physics: PreparationContainer.AllowThrowing() == (contents.Count == 0)
        self_holding_throwable = (
            self_holding
            and bool(held_self.get("is_throwable", False))
            and not (self_holding_prep and len(h_contents) > 0)
        )
        self_holding_utensil = False
        if self_holding and not self_holding_plate and not self_holding_dirty and not self_holding_ext:
            if (
                (h_kind == "utensil")
                or bool(held_self.get("is_utensil"))
                or bool(held_self.get("is_cookable_prep"))
                or any(w in h_name for w in ("pot", "pan", "utensil", "mixer", "steamer", "frier", "fryer"))
            ):
                self_holding_utensil = True
        self_is_piloting = bool(p_self.get("is_piloting", False))

        mate_idx = 1 - self_idx if len(players) > 1 else -1
        held_id_mate = (players[mate_idx].get("held") or {}).get("id") if mate_idx >= 0 else None

        tok = 0

        def add_tok(uid: int = 0) -> int:
            nonlocal tok
            if tok >= MAX_ENT:
                return -1
            idx = tok
            tok += 1
            emask[idx] = True
            eids[idx] = int(uid)
            return idx

        def set_skill_mask(t_idx: int, can_interact: bool, can_work: bool, can_throw: bool) -> None:
            if t_idx < 0 or eids[t_idx] == 0:
                return
            base = t_idx * NUM_ENTITY_SKILLS
            if can_interact:
                amask[base + 0] = True
            if can_work:
                amask[base + 1] = True
            if can_throw:
                amask[base + 2] = True

        # =====================================================================
        # TIER 0: Self, Teammate, Active Orders (<=6), Live Fires (<=MAX_FIRES)
        # =====================================================================
        mate_thr_arr = state.get("mate_thr")
        for pi, kname in ((self_idx, "self"), (mate_idx, "teammate")):
            if pi < 0 or pi >= len(players):
                continue
            pl = players[pi]
            uid = int(pl.get("id") or 0) if kname == "teammate" else 0
            i = add_tok(uid)
            if i < 0:
                break
            ent[i, ENT_KIND_TO_IDX[kname]] = 1.0
            if kname == "teammate" and uid != 0 and isinstance(mate_thr_arr, list) and self_idx < len(mate_thr_arr):
                if bool(mate_thr_arr[self_idx]):
                    set_skill_mask(i, can_interact=False, can_work=False, can_throw=True)
            rx, rz = apply_d4_vec(float(pl["pos"][0]) - sx, float(pl["pos"][2]) - sz, sym_id)
            ent[i, 16] = _clip(rx / SCALE, -2.5, 2.5)
            ent[i, 17] = _clip(rz / SCALE, -2.5, 2.5)
            ent[i, 18] = _clip((float(pl["pos"][1]) - sy) / 3.0, -1.5, 1.5)
            ent[i, 19] = min(math.hypot(rx, rz) / SCALE, 3.0)
            fwd = pl.get("fwd") or [0.0, 0.0, -1.0]
            fx, fz = apply_d4_vec(float(fwd[0]), float(fwd[2]), sym_id)
            ent[i, 20] = fx
            ent[i, 21] = fz
            ent[i, 62] = 1.0 if pl.get("is_interacting") else 0.0
            ent[i, 63] = 1.0 if pl.get("is_piloting") else 0.0
            held = pl.get("held")
            if held is not None:
                h_nm = str(held.get("name", "")).lower()
                h_is_dirty = bool(held.get("is_dirty_stack")) or ("dirty" in h_nm)
                h_is_ext = bool(held.get("is_extinguisher")) or ("extinguisher" in h_nm)
                h_is_pl = (not h_is_dirty) and (bool(held.get("is_plate")) or bool(held.get("is_clean_stack")) or ("plate" in h_nm))
                h_is_workable = bool(held.get("is_workable")) or (held.get("work_progress") is not None)
                h_is_ut = (not h_is_pl) and (not h_is_dirty) and (not h_is_ext) and (not h_is_workable) and (
                    (str(held.get("kind", "")) == "utensil")
                    or bool(held.get("is_utensil"))
                    or bool(held.get("is_cookable_prep"))
                    or ("cook_time" in held)
                    or ("mix_time" in held)
                )
                h_is_cooked = bool(held.get("is_cooked", False))
                h_is_mixed = bool(held.get("is_mixed", False))
                h_is_overmixed = bool(held.get("is_overmixed", False))
                ent[i, 52] = 1.0 if h_is_pl else (-1.0 if h_is_ext else 0.5)
                ent[i, 53] = 1.0 if (h_is_dirty or h_is_overmixed) else 0.0
                ent[i, 54] = 1.0 if h_is_workable else 0.0
                ent[i, 61] = 1.0 if (held.get("is_throwable") or held.get("is_cookable_prep")) else 0.0
                on = held.get("order_node")
                h_cn = canonical_ingredient_name(str(on)) if on else ""
                h_is_finished_chop = (not h_is_pl) and (not h_is_ut) and (not h_is_ext) and (not h_is_dirty) and (not h_is_workable) and bool(h_cn) and (h_cn in self.choppable_ings)
                h_wp = float(held.get("work_progress") or 0.0) if h_is_workable else (1.0 if h_is_finished_chop else 0.0)
                ent[i, 55] = _clip(h_wp, 0.0, 1.0)
                if "cook_time" in held:
                    ct_h = max(float(held.get("cook_time", 12.0) or 12.0), 1.0)
                    ent[i, 56] = _clip(float(held.get("cook_progress", 0.0) or 0.0) / ct_h, 0.0, 2.5)
                if "mix_time" in held:
                    mt_h = max(float(held.get("mix_time", 12.0) or 12.0), 1.0)
                    ent[i, 57] = _clip(float(held.get("mix_progress", 0.0) or 0.0) / mt_h, 0.0, 2.5)
                raw_hcs = held.get("cook_step") or held.get("cook_station_type")
                hcs = canonical_cook_step(str(raw_hcs)) if raw_hcs else ""
                if hcs in COOK_STEP_TO_IDX:
                    ent[i, 22 + COOK_STEP_TO_IDX[hcs]] = 1.0
                if "mix_time" in held:
                    ent[i, 22 + COOK_STEP_TO_IDX["Mixer"]] = 1.0
                if is_v414:
                    h_burnt_outer = bool(held.get("is_burning", False)) or h_is_overmixed
                    if h_cn:
                        self._write_v414_slot(ent, i, self._slot_of(h_cn), qty_inc=1.0, chopped=h_is_finished_chop)
                    c_items4, cooked, mixed, burned, cs = _flatten_assembled_contents_v414(held.get("contents"))
                    for ing, ic, im, ib, dsteps in c_items4:
                        sl = self._slot_of(ing)
                        m_steps = self._merge_utensil_steps(dsteps, h_is_mixed or im, h_is_cooked or ic, hcs, ib or h_burnt_outer)
                        self._write_v414_slot(
                            ent, i, sl, qty_inc=1.0,
                            chopped=(ing in self.choppable_ings),
                            chron_steps=m_steps,
                        )
                    if cs in COOK_STEP_TO_IDX:
                        ent[i, 22 + COOK_STEP_TO_IDX[cs]] = 1.0
                    if cooked or h_is_cooked or h_is_finished_chop:
                        ent[i, 58] = 1.0
                    elif mixed or h_is_mixed:
                        ent[i, 58] = 0.5
                    if burned or h_burnt_outer:
                        ent[i, 53] = 1.0
                else:
                    if h_cn:
                        sl = self._slot_of(h_cn)
                        if sl >= 0:
                            ent[i, 28 + sl] = 1.0
                    c_items, cooked, mixed, burned, cs = _flatten_assembled_contents(held.get("contents"))
                    for ing, ic, im, ib in c_items:
                        sl = self._slot_of(ing)
                        if sl >= 0:
                            ent[i, 28 + sl] = min(ent[i, 28 + sl] + 1.0, 2.0)
                            if ic or h_is_cooked:
                                ent[i, 36 + sl] = 1.0
                            if im or h_is_mixed:
                                ent[i, 44 + sl] = 1.0
                    if cs in COOK_STEP_TO_IDX:
                        ent[i, 22 + COOK_STEP_TO_IDX[cs]] = 1.0
                    if cooked or h_is_cooked or h_is_finished_chop:
                        ent[i, 58] = 1.0
                    elif mixed or h_is_mixed:
                        ent[i, 58] = 0.5
                    if burned or bool(held.get("is_burning", False)) or h_is_overmixed:
                        ent[i, 53] = 1.0

        orders = state.get("orders") or []
        for oi, od in enumerate(orders[:6]):
            i = add_tok(0)
            if i < 0:
                break
            ent[i, ENT_KIND_TO_IDX["order"]] = 1.0
            rem = float(od.get("remaining", 60.0) or 60.0)
            life = max(float(od.get("lifetime", 100.0) or 100.0), 1.0)
            ent[i, 59] = _clip(rem / life, 0.0, 1.5)
            ent[i, 60] = (oi + 1) / 5.0
            rname = str(od.get("recipe") or "")
            reqs = self.recipe_specs.get(rname, [])
            for ing, steps in reqs:
                sl = self._slot_of(ing)
                if is_v414:
                    # Chronological inner-to-outer order: ('Oven', 'Mixer') -> ('Mixer', 'Oven')
                    self._write_v414_slot(
                        ent, i, sl, qty_inc=1.0,
                        chopped=(ing in self.choppable_ings),
                        chron_steps=tuple(reversed(steps)),
                    )
                else:
                    if sl >= 0:
                        ent[i, 28 + sl] = min(ent[i, 28 + sl] + 1.0, 3.0)
                        if ing in self.choppable_ings:
                            ent[i, 36 + sl] = 1.0
                        if steps:
                            last_st = steps[-1]
                            code = (COOK_STEP_TO_IDX.get(last_st, 0) + 1) / 6.0
                            ent[i, 44 + sl] = -code if len(steps) >= 2 else code
                for st_name in steps:
                    if st_name in COOK_STEP_TO_IDX:
                        ent[i, 22 + COOK_STEP_TO_IDX[st_name]] = 1.0

        # Track ALL live fire IDs/positions so burning stations/items are ALWAYS masked,
        # but cap emitted Tier-0 fire tokens to MAX_FIRES nearest so runaway fire can NEVER evict items/counters!
        fire_ids: set[int] = set()
        fire_xyz: List[Tuple[float, float, float]] = []
        valid_fires: List[Tuple[int, float, Dict[str, Any]]] = []
        for fl in (state.get("fires") or []):
            pos = fl.get("pos")
            if not pos or len(pos) < 3:
                continue
            fid = int(fl.get("id") or 0)
            fx, fy, fz = float(pos[0]), float(pos[1]), float(pos[2])
            if fid != 0:
                fire_ids.add(fid)
            fire_xyz.append((fx, fy, fz))
            prio = 0 if (pinned_id != 0 and fid == pinned_id) else 1
            valid_fires.append((prio, _dist3(fx, fy, fz, sx, sy, sz), fl))
        valid_fires.sort(key=lambda x: (x[0], x[1]))
        for _, _, fl in valid_fires[:MAX_FIRES]:
            pos = fl["pos"]
            fid = int(fl.get("id") or 0)
            i = add_tok(fid)
            if i < 0:
                break
            ent[i, ENT_KIND_TO_IDX["fire"]] = 1.0
            rx, rz = apply_d4_vec(float(pos[0]) - sx, float(pos[2]) - sz, sym_id)
            ent[i, 16] = _clip(rx / SCALE, -2.5, 2.5)
            ent[i, 17] = _clip(rz / SCALE, -2.5, 2.5)
            ent[i, 18] = _clip((float(pos[1]) - sy) / 3.0, -1.5, 1.5)
            ent[i, 19] = min(math.hypot(rx, rz) / SCALE, 3.0)
            ent[i, 59] = float(fl.get("intensity", 1.0) or 1.0)
            # Tier-0 `fire` tokens exclusively own OP_WORK extinguish (zero duplicate WRK on stations/items!)
            set_skill_mask(i, can_interact=False, can_work=self_holding_ext, can_throw=False)

        # Pre-index boards, cookers, sinks in 3D
        board_xyz: List[Tuple[float, float, float]] = []
        cooker_xyz: List[Tuple[float, float, float]] = []
        for st in stations:
            pos = st.get("pos")
            if not pos or len(pos) < 3:
                continue
            if st.get("kind") == "chopping_board":
                board_xyz.append((float(pos[0]), float(pos[1]), float(pos[2])))
            elif st.get("kind") == "cooker_station":
                cooker_xyz.append((float(pos[0]), float(pos[1]), float(pos[2])))

        sink_by_id: Dict[int, Tuple[int, float]] = {}
        sink_by_xyz: List[Tuple[float, float, float, int, float]] = []
        for sk in (state.get("sinks") or []):
            pc = int(sk.get("plate_count", 0) or 0)
            prog = float(sk.get("cleaning_timer", 0.0) or 0.0) / max(float(sk.get("clean_plate_time", 2.5) or 2.5), 0.5)
            skid = int(sk.get("id") or 0)
            if skid != 0:
                sink_by_id[skid] = (pc, prog)
            pos = sk.get("pos")
            if pos and len(pos) >= 3:
                sink_by_xyz.append((float(pos[0]), float(pos[1]), float(pos[2]), pc, prog))

        # =====================================================================
        # TIER 1A: Live Moving Platforms (`PilotMovement` / `PilotRotation`)
        # =====================================================================
        for pl in platforms:
            bpos = pl.get("board_pos") or pl.get("pos")
            pos = pl.get("pos") or bpos
            if not bpos or len(bpos) < 3 or not pos or len(pos) < 3:
                continue
            pid_pl = int(pl.get("id") or 0)
            has_pl_mask = ("p_int" in pl) and (pid_pl != 0)
            i = add_tok(pid_pl if has_pl_mask else 0)
            if i < 0:
                break
            ent[i, ENT_KIND_TO_IDX["platform"]] = 1.0
            px, py, pz = float(bpos[0]), float(bpos[1]), float(bpos[2])
            rx, rz = apply_d4_vec(px - sx, pz - sz, sym_id)
            ent[i, 16] = _clip(rx / SCALE, -2.5, 2.5)
            ent[i, 17] = _clip(rz / SCALE, -2.5, 2.5)
            ent[i, 18] = _clip((py - sy) / 3.0, -1.5, 1.5)
            ent[i, 19] = min(math.hypot(rx, rz) / SCALE, 3.0)
            ipos = pl.get("init_pos") or pos
            dvx, dvz = apply_d4_vec(float(pos[0]) - float(ipos[0]), float(pos[2]) - float(ipos[2]), sym_id)
            ent[i, 20] = _clip(dvx / 5.0, -2.0, 2.0)
            ent[i, 21] = _clip(dvz / 5.0, -2.0, 2.0)
            ent[i, 62] = 1.0 if pl.get("is_rot") else 0.0
            if has_pl_mask:
                can_board = bool(int(pl["p_int"]) & (1 << self_idx))
                ent[i, 63] = 1.0 if can_board else 0.0
                set_skill_mask(i, can_interact=can_board, can_work=False, can_throw=False)

        # Split stations into Core Functional (Tier 1B) vs Empty Plain Counters & Empty Conveyors (Tier 3)
        core_st: List[Dict[str, Any]] = []
        empty_counters: List[Tuple[float, float, Dict[str, Any]]] = []
        empty_conveyors: List[Tuple[float, Dict[str, Any]]] = []

        for st in stations:
            pos = st.get("pos")
            if not pos or len(pos) < 3:
                continue
            skind = str(st.get("kind") or "counter")
            stx, sty, stz = float(pos[0]), float(pos[1]), float(pos[2])
            d2_self = math.hypot(stx - sx, stz - sz)
            d3_self = _dist3(stx, sty, stz, sx, sy, sz)
            if skind == "counter":
                if not st.get("has_item", False):
                    empty_counters.append((d3_self, d2_self, st))
                # Occupied plain counter is already represented by its Tier-2 live item token!
            elif skind == "conveyor":
                if not st.get("has_item", False):
                    empty_conveyors.append((d3_self, st))
                # Occupied conveyor tile is already represented by its Tier-2 live item token!
            else:
                core_st.append(st)

        core_st.sort(key=lambda st: _dist3(float(st["pos"][0]), float(st["pos"][1]), float(st["pos"][2]), sx, sy, sz))

        # Prioritize Tier-2 items BEFORE pre-computing `item_host_ids` so that if Tier 2 ever hits MAX_ENT,
        # stations whose items did NOT fit are NEVER ghost-deduped into dead tiles!
        raw_items = [it for it in (state.get("items") or []) if it.get("pos") and len(it["pos"]) >= 3]

        def _item_sort_key(it: Dict[str, Any]) -> Tuple[int, float]:
            iid = int(it.get("id") or 0)
            pos = it["pos"]
            d3 = _dist3(float(pos[0]), float(pos[1]), float(pos[2]), sx, sy, sz)
            if pinned_id != 0 and iid == pinned_id:
                return (0, d3)
            is_h = bool(it.get("is_held")) or (iid != 0 and (iid == held_id_self or iid == held_id_mate))
            if is_h:
                return (3, d3)
            hk = str(it.get("host_kind") or "")
            if hk and hk not in ("floor", "counter", "conveyor"):
                return (1, d3)
            return (2, d3)

        raw_items.sort(key=_item_sort_key)
        tier2_budget = max(0, MAX_ENT - tok - len(core_st))
        items_to_emit = raw_items[:tier2_budget]

        item_host_ids: set[int] = set()
        unheld_item_xyz: List[Tuple[float, float, float]] = []
        workable_on_board_ids: set[int] = set()
        workable_on_board_xyz: List[Tuple[float, float, float]] = []
        for it in items_to_emit:
            iid = int(it.get("id") or 0)
            is_h = bool(it.get("is_held")) or (iid != 0 and (iid == held_id_self or iid == held_id_mate))
            if is_h or bool(it.get("is_flying", False)):
                continue
            hid = int(it.get("host_id") or 0)
            if hid != 0:
                item_host_ids.add(hid)
            pos = it["pos"]
            ix, iy, iz = float(pos[0]), float(pos[1]), float(pos[2])
            unheld_item_xyz.append((ix, iy, iz))
            is_workable = bool(it.get("is_workable", False)) or (it.get("work_progress") is not None)
            if is_workable:
                if "host_kind" in it:
                    if str(it.get("host_kind") or "") == "chopping_board":
                        if hid != 0:
                            workable_on_board_ids.add(hid)
                        workable_on_board_xyz.append((ix, iy, iz))
                elif any(abs(ix - bx) < 0.75 and abs(iz - bz) < 0.75 and abs(iy - by) < 1.2 for bx, by, bz in board_xyz):
                    workable_on_board_xyz.append((ix, iy, iz))

        piloting_exit_candidates: List[Tuple[float, int]] = []

        def _emit_station(st: Dict[str, Any], throw_only: bool = False) -> None:
            pos = st["pos"]
            sid = int(st.get("id") or 0)
            i = add_tok(sid)
            if i < 0:
                return
            skind = str(st.get("kind") or "counter")
            kidx = ENT_KIND_TO_IDX.get(skind, ENT_KIND_TO_IDX["counter"])
            ent[i, kidx] = 1.0
            stx, sty, stz = float(pos[0]), float(pos[1]), float(pos[2])
            rx, rz = apply_d4_vec(stx - sx, stz - sz, sym_id)
            ent[i, 16] = _clip(rx / SCALE, -2.5, 2.5)
            ent[i, 17] = _clip(rz / SCALE, -2.5, 2.5)
            ent[i, 18] = _clip((sty - sy) / 3.0, -1.5, 1.5)
            ent[i, 19] = min(math.hypot(rx, rz) / SCALE, 3.0)

            if skind == "switch_portal" and (not st.get("is_portal")):
                piloting_exit_candidates.append((_dist3(stx, sty, stz, sx, sy, sz), i))

            nxt = st.get("exit_pos") or st.get("conv_next")
            if nxt and len(nxt) >= 3:
                cdx, cdz = apply_d4_vec(float(nxt[0]) - stx, float(nxt[2]) - stz, sym_id)
                ent[i, 20] = _clip(cdx / SCALE, -2.0, 2.0)
                ent[i, 21] = _clip(cdz / SCALE, -2.0, 2.0)
            else:
                svel = st.get("vel")
                if svel and len(svel) >= 2:
                    svx, svz = apply_d4_vec(float(svel[0]), float(svel[1]), sym_id)
                    ent[i, 20] = _clip(svx / 5.0, -2.0, 2.0)
                    ent[i, 21] = _clip(svz / 5.0, -2.0, 2.0)

            sp = st.get("spawns")
            if sp:
                sl = self._slot_of(sp)
                if is_v414:
                    self._write_v414_slot(ent, i, sl, qty_inc=1.0, chopped=False)
                elif sl >= 0:
                    ent[i, 28 + sl] = 1.0
            ctype = canonical_cook_step(str(st.get("cooker_type") or ""))
            if ctype in COOK_STEP_TO_IDX:
                ent[i, 22 + COOK_STEP_TO_IDX[ctype]] = 1.0

            has_item = bool(st.get("has_item", False))
            ent[i, 52] = 1.0 if st.get("is_dyn") else 0.0
            ent[i, 53] = 1.0 if st.get("is_flammable") else 0.0
            ent[i, 54] = 1.0 if st.get("choppable") else 0.0
            ent[i, 58] = 1.0 if st.get("is_prep") else 0.0
            ent[i, 60] = 1.0 if has_item else 0.0
            ent[i, 61] = 1.0 if (st.get("is_drying") or st.get("is_terminal") or st.get("throwable") or st.get("is_cookable_prep")) else 0.0
            ent[i, 62] = 1.0 if (st.get("is_portal") or st.get("is_switch")) else 0.0
            # Pure vertical D4-invariant lift observability: target-floor delta-Y & live vertical velocity vy
            if skind == "switch_portal" and (st.get("is_lift") or (st.get("vy") is not None)):
                ep_l = st.get("exit_pos")
                if ep_l and len(ep_l) >= 3:
                    ent[i, 55] = _clip((float(ep_l[1]) - sty) / 3.0, -1.5, 1.5)
                if st.get("vy") is not None:
                    ent[i, 56] = _clip(float(st.get("vy") or 0.0) / 3.0, -2.0, 2.0)

            sink_dirty_here = 0
            if skind == "washing":
                if sid != 0 and sid in sink_by_id:
                    pc, prog = sink_by_id[sid]
                    sink_dirty_here = pc
                    ent[i, 60] = min(pc / 4.0, 2.0)
                    ent[i, 55] = _clip(prog, 0.0, 1.0)
                else:
                    for skx, sky, skz, pc, prog in sink_by_xyz:
                        if abs(skx - stx) < 0.85 and abs(skz - stz) < 0.85 and abs(sky - sty) < 1.2:
                            sink_dirty_here = pc
                            ent[i, 60] = min(pc / 4.0, 2.0)
                            ent[i, 55] = _clip(prog, 0.0, 1.0)
                            break

            has_exact_masks = ("p_int" in st) and ("p_wrk" in st) and ("p_thr" in st)
            on_fire_here = bool(st.get("on_fire", False)) or (sid != 0 and sid in fire_ids)
            if (not on_fire_here) and (not has_exact_masks) and fire_xyz:
                on_fire_here = any(abs(fx - stx) < 0.55 and abs(fz - stz) < 0.55 and abs(fy - sty) < 1.2 for fx, fy, fz in fire_xyz)
            if on_fire_here:
                ent[i, 59] = 1.0

            # Pure physical legality mask with ONE-ACTION-PER-OCCUPIED-TILE deduplication!
            # Fire extinguishing is exclusively owned by Tier-0 `fire` tokens (zero duplicate WRK!).
            if on_fire_here:
                can_int = False
                can_wrk = False
                can_thr = False
            else:
                item_owns_tile = has_item and (
                    (sid != 0 and sid in item_host_ids)
                    or (
                        (not has_exact_masks)
                        and any(abs(ix - stx) < 0.65 and abs(iz - stz) < 0.65 and abs(iy - sty) < 1.2 for ix, iy, iz in unheld_item_xyz)
                    )
                )
                if has_exact_masks:
                    bit = 1 << self_idx
                    can_int = bool(int(st["p_int"]) & bit)
                    can_wrk = bool(int(st["p_wrk"]) & bit)
                    can_thr = bool(int(st["p_thr"]) & bit)
                    if item_owns_tile:
                        can_int = False
                        can_wrk = False
                        can_thr = False
                    if throw_only:
                        can_int = False
                        can_wrk = False
                else:
                    can_wrk = False
                    can_thr = False
                    if skind == "crate":
                        can_int = False if item_owns_tile else ((not self_holding) or (not has_item))
                    elif skind == "serving":
                        # Pure physical legality: single clean plate with contents > 0 (never stack, dirty, or empty!)
                        can_int = self_holding_plate_nonempty
                    elif skind == "bin":
                        # Bin rejects extinguisher/dirty stack and is a pure no-op on empty plate/pot
                        is_empty_container = (self_holding_plate or self_holding_utensil) and (len(h_contents) == 0)
                        can_int = self_holding and (not self_holding_ext) and (not self_holding_dirty) and (not is_empty_container)
                    elif skind == "washing":
                        can_int = self_holding_dirty
                        can_wrk = (not self_holding) and (sink_dirty_here > 0)
                    elif skind == "plate_slot":
                        can_int = False if item_owns_tile else ((not self_holding) and has_item)
                    elif skind == "chopping_board":
                        if item_owns_tile:
                            can_int = False
                            can_wrk = False
                            can_thr = False
                        else:
                            has_workable_here = (sid != 0 and sid in workable_on_board_ids) or any(
                                abs(wx - stx) < 0.75 and abs(wz - stz) < 0.75 and abs(wy - sty) < 1.2
                                for wx, wy, wz in workable_on_board_xyz
                            )
                            can_int = self_holding or has_item
                            can_wrk = (not self_holding) and has_workable_here
                            can_thr = self_holding_throwable and (not has_item)
                    elif skind == "switch_portal":
                        if st.get("is_portal"):
                            if st.get("accepts_player", True):
                                can_int = True
                            else:
                                can_int = self_holding and bool(st.get("accepts_item", False))
                            can_thr = self_holding_throwable and bool(st.get("accepts_item", False))
                        else:
                            # Terminal / SwitchStation / Cannon: empty-handed INTERACT (USE button), never duplicate WORK!
                            can_int = not self_holding
                            can_thr = False
                    elif skind == "cooker_station":
                        if item_owns_tile:
                            can_int = False
                        elif not has_item:
                            # Empty Hob/Oven/Mixer/Fryer only accepts compatible utensils/cookable_prep (never raw fish/plate/ext!)
                            can_int = self_holding_utensil
                        else:
                            can_int = True
                        can_thr = False
                    elif skind in ("counter", "conveyor"):
                        if item_owns_tile:
                            can_int = False
                        else:
                            can_int = self_holding or has_item
                        can_thr = self_holding_throwable and (not has_item)
                    else:
                        can_int = self_holding or has_item
                    if throw_only:
                        can_int = False
                        can_wrk = False

            ent[i, 63] = 1.0 if (can_int or can_wrk or can_thr) else 0.0
            set_skill_mask(i, can_interact=can_int, can_work=can_wrk, can_throw=can_thr)

        # =====================================================================
        # TIER 1B: ALL Core Functional Stations (100% preserved, max ~26!)
        # =====================================================================
        for st in core_st:
            _emit_station(st)

        # =====================================================================
        # TIER 2: ALL Live Dynamic Items (exact Unity masks + host_on_fire!)
        # =====================================================================
        for it in items_to_emit:
            pos = it["pos"]
            iid = int(it.get("id") or 0)
            i = add_tok(iid)
            if i < 0:
                break
            ent[i, ENT_KIND_TO_IDX["item"]] = 1.0
            ix, iy, iz = float(pos[0]), float(pos[1]), float(pos[2])
            rx, rz = apply_d4_vec(ix - sx, iz - sz, sym_id)
            ent[i, 16] = _clip(rx / SCALE, -2.5, 2.5)
            ent[i, 17] = _clip(rz / SCALE, -2.5, 2.5)
            ent[i, 18] = _clip((iy - sy) / 3.0, -1.5, 1.5)
            ent[i, 19] = min(math.hypot(rx, rz) / SCALE, 3.0)
            hvel = it.get("host_vel")
            if hvel and len(hvel) >= 2:
                hvx, hvz = apply_d4_vec(float(hvel[0]), float(hvel[1]), sym_id)
                ent[i, 20] = _clip(hvx / 5.0, -2.0, 2.0)
                ent[i, 21] = _clip(hvz / 5.0, -2.0, 2.0)

            kind = str(it.get("kind", ""))
            nm_l = str(it.get("name", "")).lower()
            is_workable = bool(it.get("is_workable", False)) or (it.get("work_progress") is not None)
            is_plate = kind in ("plate", "clean_plate_stack", "dirty_plate_stack") or bool(it.get("is_plate", False)) or ("plate" in nm_l)
            is_dirty = (kind == "dirty_plate_stack") or bool(it.get("is_dirty_stack", False)) or ("dirty" in nm_l)
            is_ext = bool(it.get("is_extinguisher", False)) or ("extinguisher" in nm_l)
            is_utensil = (not is_plate) and (not is_workable) and (
                (kind == "utensil") or bool(it.get("is_cookable_prep", False)) or ("cook_time" in it) or ("mix_time" in it)
            )
            is_held_self = (iid != 0 and iid == held_id_self)
            is_held_mate = (iid != 0 and iid == held_id_mate)
            is_flying = bool(it.get("is_flying", False))
            hid = int(it.get("host_id") or 0)
            has_exact_it_masks = ("p_int" in it) and ("p_wrk" in it) and ("p_thr" in it)
            is_on_fire = (
                bool(it.get("on_fire", False))
                or bool(it.get("host_on_fire", False))
                or (iid != 0 and iid in fire_ids)
                or (hid != 0 and hid in fire_ids)
            )
            if (not is_on_fire) and (not has_exact_it_masks) and (not is_held_self) and (not is_held_mate) and fire_xyz:
                is_on_fire = any(abs(fx - ix) < 0.55 and abs(fz - iz) < 0.55 and abs(fy - iy) < 1.2 for fx, fy, fz in fire_xyz)
            on_cooker = self._is_item_on_cooker(it, cooker_xyz) if is_utensil else False

            on = it.get("order_node")
            cn = canonical_ingredient_name(str(on)) if on else ""
            is_finished_chop = (not is_plate) and (not is_utensil) and (not is_ext) and (not is_workable) and bool(cn) and (cn in self.choppable_ings)

            ent[i, 52] = 1.0 if is_plate else (0.5 if is_utensil else (-1.0 if is_ext else 0.0))
            ent[i, 53] = 1.0 if (is_dirty or bool(it.get("is_burning", False)) or bool(it.get("is_overmixed", False))) else 0.0
            ent[i, 54] = 1.0 if is_workable else 0.0
            wp = float(it.get("work_progress") or 0.0) if is_workable else (1.0 if is_finished_chop else 0.0)
            ent[i, 55] = _clip(wp, 0.0, 1.0)
            if "cook_time" in it:
                ct = max(float(it.get("cook_time", 12.0) or 12.0), 1.0)
                ent[i, 56] = _clip(float(it.get("cook_progress", 0.0) or 0.0) / ct, 0.0, 2.5)
            if "mix_time" in it:
                mt = max(float(it.get("mix_time", 12.0) or 12.0), 1.0)
                ent[i, 57] = _clip(float(it.get("mix_progress", 0.0) or 0.0) / mt, 0.0, 2.5)
            it_is_cooked = bool(it.get("is_cooked", False))
            it_is_mixed = bool(it.get("is_mixed", False))
            ent[i, 58] = 1.0 if (it_is_cooked or is_finished_chop) else (0.5 if it_is_mixed else 0.0)
            ent[i, 59] = float(it.get("fire_strength", 1.0) if is_on_fire else 0.0)
            # CRITICAL v4.1 PHYSICAL FEATURE: ent[60] = exact `on_cooker` for utensils/cookables, or plate_count for plates!
            ent[i, 60] = (1.0 if on_cooker else 0.0) if is_utensil else (min(float(it.get("plate_count", 1) or 1) / 4.0, 2.0) if is_plate else 0.0)
            ent[i, 61] = 1.0 if (it.get("is_throwable") or it.get("is_cookable_prep")) else 0.0
            ent[i, 62] = 1.0 if is_held_self else 0.0
            ent[i, 63] = 1.0 if is_held_mate else 0.0

            raw_cs = it.get("cook_step") or it.get("cook_station_type")
            ut_cs = canonical_cook_step(str(raw_cs)) if raw_cs else ""
            if ut_cs in COOK_STEP_TO_IDX:
                ent[i, 22 + COOK_STEP_TO_IDX[ut_cs]] = 1.0
            if "mix_time" in it:
                ent[i, 22 + COOK_STEP_TO_IDX["Mixer"]] = 1.0

            if is_v414:
                it_burnt_outer = bool(it.get("is_burning", False)) or bool(it.get("is_overmixed", False))
                if cn:
                    self._write_v414_slot(ent, i, self._slot_of(cn), qty_inc=1.0, chopped=is_finished_chop)
                if it.get("contents"):
                    c_items4, cooked, mixed, burned, cs2 = _flatten_assembled_contents_v414(it.get("contents"))
                    for ing, ic, im, ib, dsteps in c_items4:
                        sl = self._slot_of(ing)
                        m_steps = self._merge_utensil_steps(dsteps, it_is_mixed or im, it_is_cooked or ic, ut_cs, ib or it_burnt_outer)
                        self._write_v414_slot(
                            ent, i, sl, qty_inc=1.0,
                            chopped=(ing in self.choppable_ings),
                            chron_steps=m_steps,
                        )
                    if cs2 in COOK_STEP_TO_IDX:
                        ent[i, 22 + COOK_STEP_TO_IDX[cs2]] = 1.0
                    if cooked:
                        ent[i, 58] = 1.0
                    elif mixed and ent[i, 58] < 0.5:
                        ent[i, 58] = 0.5
                    if burned:
                        ent[i, 53] = 1.0
            else:
                if cn:
                    sl = self._slot_of(cn)
                    if sl >= 0:
                        ent[i, 28 + sl] = 1.0
                if it.get("contents"):
                    c_items, cooked, mixed, burned, cs2 = _flatten_assembled_contents(it.get("contents"))
                    for ing, ic, im, ib in c_items:
                        sl = self._slot_of(ing)
                        if sl >= 0:
                            ent[i, 28 + sl] = min(ent[i, 28 + sl] + 1.0, 3.0)
                            if ic or it_is_cooked:
                                ent[i, 36 + sl] = 1.0
                            if im or it_is_mixed:
                                ent[i, 44 + sl] = 1.0
                    if cs2 in COOK_STEP_TO_IDX:
                        ent[i, 22 + COOK_STEP_TO_IDX[cs2]] = 1.0
                    if cooked:
                        ent[i, 58] = 1.0
                    elif mixed and ent[i, 58] < 0.5:
                        ent[i, 58] = 0.5
                    if burned:
                        ent[i, 53] = 1.0

            # Pure physical legality mask for item token (never duplicate fire WRK; trust host_kind when present!)
            if "host_kind" in it:
                on_board = is_workable and (not is_held_self) and (not is_held_mate) and (str(it.get("host_kind") or "") == "chopping_board")
            else:
                on_board = is_workable and (not is_held_self) and (not is_held_mate) and any(
                    abs(ix - bx) < 0.75 and abs(iz - bz) < 0.75 and abs(iy - by) < 1.2 for bx, by, bz in board_xyz
                )

            if (not is_held_self) and (not is_held_mate) and (not is_flying) and (not is_on_fire):
                if has_exact_it_masks:
                    bit = 1 << self_idx
                    can_int = bool(int(it["p_int"]) & bit)
                    can_wrk = bool(int(it["p_wrk"]) & bit)
                    can_thr = bool(int(it["p_thr"]) & bit)
                else:
                    mid_chop = is_workable and (0.01 < wp < 0.99)
                    if not self_holding:
                        can_int = not mid_chop
                    elif self_holding_ext:
                        can_int = False
                    elif self_holding_dirty:
                        can_int = is_dirty
                    elif is_ext or is_dirty:
                        can_int = False
                    elif self_holding_plate:
                        can_int = (not is_plate) and (not is_workable)
                    elif self_holding_utensil:
                        can_int = (is_plate and len(h_contents) > 0) or (not is_plate and not is_utensil and not mid_chop)
                    else:
                        can_int = is_plate or is_utensil or bool(it.get("is_prep_container", False))
                    can_wrk = on_board and (not self_holding)
                    can_thr = self_holding_throwable and (is_plate or is_utensil or bool(it.get("is_prep_container", False)))
                set_skill_mask(i, can_interact=can_int, can_work=can_wrk, can_throw=can_thr)

        # =====================================================================
        # TIER 3: Floor-Aware Nearest-K Empty Plain Counters & Empty Conveyors
        # (with commitment pinning, dynamic shuttle preservation, & cross-gap throw counters!)
        # =====================================================================
        self_bit = 1 << self_idx
        empty_counters.sort(key=lambda x: x[0])
        chosen_counters: List[Dict[str, Any]] = []
        chosen_ids: set[int] = set()
        if pinned_id != 0:
            for _, _, c in empty_counters:
                cid = int(c.get("id") or 0)
                if cid == pinned_id:
                    chosen_counters.append(c)
                    chosen_ids.add(cid)
                    break
        # v4.6: Always reserve up to 2 slots for moving/secondary-GridManager counters (e.g. s_balloon_2_2
        # Server_Balloon shuttle counters), preferring currently interact-reachable ones first so stationary
        # counters around the hobs can never evict the shuttle (neither when docked nor while approaching!).
        dyn_added = 0
        for only_reachable_dyn in (True, False):
            for _, _, c in empty_counters:
                if len(chosen_counters) >= MAX_EMPTY_COUNTERS or dyn_added >= 2:
                    break
                cid = int(c.get("id") or 0)
                if cid in chosen_ids or not c.get("is_dyn"):
                    continue
                if only_reachable_dyn and ("p_int" in c) and not (int(c["p_int"]) & self_bit):
                    continue
                chosen_counters.append(c)
                chosen_ids.add(cid)
                dyn_added += 1
        # Fill remaining slots preferring interact-reachable counters before unreachable cross-island ones.
        for only_reachable in (True, False):
            for _, _, c in empty_counters:
                if len(chosen_counters) >= MAX_EMPTY_COUNTERS:
                    break
                cid = int(c.get("id") or 0)
                if cid in chosen_ids:
                    continue
                if only_reachable and ("p_int" in c) and not (int(c["p_int"]) & self_bit):
                    continue
                chosen_counters.append(c)
                chosen_ids.add(cid)
        for st in chosen_counters:
            _emit_station(st, throw_only=False)

        if self_holding_throwable and len(empty_counters) > len(chosen_counters):
            # v4.6: Expose up to MAX_THROW_COUNTERS throw-reachable empty counters as THROW-ONLY targets.
            # When live C# `p_thr` masks are present, trust exact bank-to-target reachability (up to 7.6m,
            # NOT chef's current d2_c <= 4.6m!) and prioritize cross-island (p_int == 0) landing counters.
            thr_cands: List[Tuple[int, float, Dict[str, Any]]] = []
            for _, d2_c, c in empty_counters:
                cid = int(c.get("id") or 0)
                if cid in chosen_ids:
                    continue
                if "p_thr" in c:
                    if int(c["p_thr"]) & self_bit:
                        is_cross = 0 if not (int(c.get("p_int", 0)) & self_bit) else 1
                        thr_cands.append((is_cross, d2_c, c))
                else:
                    cy = float(c["pos"][1])
                    if 2.0 <= d2_c <= 7.6 and abs(cy - sy) < 1.5:
                        thr_cands.append((0, d2_c, c))
            thr_cands.sort(key=lambda x: (x[0], x[1]))
            for _, _, c in thr_cands[:MAX_THROW_COUNTERS]:
                _emit_station(c, throw_only=True)
                chosen_ids.add(int(c.get("id") or 0))

        # Reachable + flow-direction-diverse empty conveyor selection (mirrors empty_counters reachability priority
        # and guarantees every reachable belt direction — e.g. s_city_h8 eastbound pass belt — gets represented!).
        def _conv_dir_bucket(st_c: Dict[str, Any]) -> int:
            cn = st_c.get("conv_next")
            if not cn or len(cn) < 3:
                return 4
            p_c = st_c["pos"]
            cdx = float(cn[0]) - float(p_c[0])
            cdz = float(cn[2]) - float(p_c[2])
            if abs(cdx) >= abs(cdz):
                if cdx > 0.2:
                    return 0
                if cdx < -0.2:
                    return 1
            else:
                if cdz > 0.2:
                    return 2
                if cdz < -0.2:
                    return 3
            return 4

        empty_conveyors.sort(key=lambda x: x[0])
        chosen_conv: List[Dict[str, Any]] = []
        chosen_conv_ids: set[int] = set()
        seen_conv_dirs: set[int] = set()
        if pinned_id != 0:
            for _, st in empty_conveyors:
                cid = int(st.get("id") or 0)
                if cid == pinned_id:
                    chosen_conv.append(st)
                    chosen_conv_ids.add(cid)
                    seen_conv_dirs.add(_conv_dir_bucket(st))
                    break
        for only_reachable_conv in (True, False):
            # Pass 1: pick the nearest conveyor from each distinct flow direction in this reachability tier
            for _, st in empty_conveyors:
                if len(chosen_conv) >= MAX_EMPTY_CONVEYORS:
                    break
                cid = int(st.get("id") or 0)
                if cid in chosen_conv_ids:
                    continue
                if only_reachable_conv and ("p_int" in st) and not (int(st["p_int"]) & self_bit):
                    continue
                db = _conv_dir_bucket(st)
                if db in seen_conv_dirs:
                    continue
                chosen_conv.append(st)
                chosen_conv_ids.add(cid)
                seen_conv_dirs.add(db)
            # Pass 2: fill any remaining slots by nearest d3 in this reachability tier
            for _, st in empty_conveyors:
                if len(chosen_conv) >= MAX_EMPTY_CONVEYORS:
                    break
                cid = int(st.get("id") or 0)
                if cid in chosen_conv_ids:
                    continue
                if only_reachable_conv and ("p_int" in st) and not (int(st["p_int"]) & self_bit):
                    continue
                chosen_conv.append(st)
                chosen_conv_ids.add(cid)
        for st in chosen_conv:
            _emit_station(st, throw_only=False)

        # Piloting Mode (`is_piloting == True`): ANY entity action immediately ejects from the Terminal!
        # Keep all 9 escape actions (WAIT + 8 RAW_MOVE to drive the platform) + ONLY 1 canonical exit terminal!
        if self_is_piloting:
            amask[: MAX_ENT * NUM_ENTITY_SKILLS] = False
            if piloting_exit_candidates:
                piloting_exit_candidates.sort(key=lambda x: x[0])
                exit_tok = piloting_exit_candidates[0][1]
                if eids[exit_tok] != 0:
                    amask[exit_tok * NUM_ENTITY_SKILLS + 0] = True

        # Incapacitated chef (falling into a chasm / waiting for native respawn, exported by C# `incap`):
        # no physical action exists -> 1-hot WAIT (excluded from PPO decision steps via dec_mask).
        if bool(p_self.get("incap", False)):
            amask[:] = False
            amask[MAX_ENT * NUM_ENTITY_SKILLS + 0] = True
        elif (p_self.get("raw_ok") is not None) and (not self_is_piloting):
            # v4.5 RAW_MOVE physical legality: C# exports an 8-bit world-frame mask of directions whose next
            # 0.5-1.5m is NOT an open chasm (same cliff guard the executor enforces -> such a move would only
            # return `stalled`). Map each D4-frame escape action back to its world direction bit.
            ok_bits = int(p_self.get("raw_ok") or 0)
            base_esc = MAX_ENT * NUM_ENTITY_SKILLS
            for esc in range(1, NUM_ESCAPE_ACTIONS):
                dx_s, dz_s = RAW_MOVE_DIRS[esc]
                wx, wz = invert_d4_vec(dx_s, dz_s, sym_id)
                j = int(round(math.degrees(math.atan2(wx, wz)) / 45.0)) % 8
                if not ((ok_bits >> j) & 1):
                    amask[base_esc + esc] = False

        # =====================================================================
        # Global + RL^2 Vector (D_GLOB = 32)
        # =====================================================================
        g = np.zeros(D_GLOB, dtype=np.float32)
        rnd = state.get("round") or {}
        t_rem = float(rnd.get("time_remaining", self.time_limit) or self.time_limit)
        g[0] = _clip(t_rem / self.time_limit, 0.0, 1.0)
        g[1] = _clip(float(rnd.get("score", 0) or 0) / 200.0, -1.0, 10.0)
        g[2] = min(float(rnd.get("combo", 0) or 0) / 5.0, 2.0)
        g[3] = min(float(rnd.get("multiplier", 1) or 1) / 4.0, 1.0)
        g[4] = min(float(rnd.get("deliveries", 0) or 0) / 10.0, 3.0)
        g[5] = min(len(orders) / 5.0, 1.0)
        g[6] = min(len(state.get("fires") or []) / 5.0, 2.0)
        g[7] = float(self_idx)
        vel = p_self.get("vel") or [0.0, 0.0, 0.0]
        vx, vz = apply_d4_vec(float(vel[0]), float(vel[2]), sym_id)
        g[8] = _clip(vx / 10.0, -2.0, 2.0)
        g[9] = _clip(vz / 10.0, -2.0, 2.0)
        g[10] = 1.0 if p_self.get("is_interacting") else 0.0
        g[11] = 1.0 if p_self.get("is_piloting") else 0.0
        g[12] = _clip(float(prev_reward), -5.0, 5.0)
        g[13] = _clip(float(prev_score_delta) / 20.0, -5.0, 5.0)
        g[14] = float(prev_changed)
        op_clamped = max(0, min(int(prev_op), 4))
        g[15 + op_clamped] = 1.0
        g[20] = 1.0 if prev_changed < 0.5 else 0.0
        if is_v414:
            self._finalize_v414_node_summaries(ent, tok)
            if tok > 0:
                g[21:29] = ent[0, 28:36]
        elif held_self is not None:
            on = held_self.get("order_node")
            if on:
                sl = self._slot_of(on)
                if sl >= 0:
                    g[21 + sl] = 1.0
            c_items, _, _, _, _ = _flatten_assembled_contents(held_self.get("contents"))
            for ing, _, _, _ in c_items:
                sl = self._slot_of(ing)
                if sl >= 0:
                    g[21 + sl] = 1.0
        g[29] = 1.0 if self_holding else 0.0
        g[30] = 1.0 if self_holding_plate else 0.0
        g[31] = 1.0 if self_holding_utensil else (-1.0 if self_holding_ext else 0.0)

        return NativeObsV4(
            ego_grid=ego_grid,
            entities=ent,
            entity_mask=emask,
            entity_ids=eids,
            globals_vec=g,
            action_mask=amask,
            curiosity_state=curiosity_vec,
        )


# =====================================================================
# v4.13 Teammate-Intent Token Features (entity dims 64..71)
# =====================================================================
INTENT_MATE_SKILL0 = 64   # 64/65/66: teammate's latest INTERACT / WORK / THROW_AT targets this entity
INTENT_SELF = 67          # my own latest entity action targets this entity (any skill)
INTENT_MATE_WAIT = 68     # (teammate token only) teammate's latest action was WAIT
INTENT_MATE_DX = 69       # (teammate token only) teammate's latest RAW_MOVE direction, D4 frame
INTENT_MATE_DZ = 70
INTENT_MATE_STATUS = 71   # (teammate token only) +1 skill in progress, -1 stalled, 0 idle/done

_ACTIVE_STATUSES = ("moving", "working")


def apply_intent_features(
    obs_pair: List[NativeObsV4],
    acts: Sequence[Tuple[int, int, float, float]],
    statuses: Sequence[str],
    player_ids: Sequence[int],
    sym_id: int = 0,
) -> None:
    """Write both chefs' latest decoded skill intents into each chef's entity tokens (in place).

    Pure decentralised-execution signal: each actor sees WHICH entity its teammate is currently working
    towards (and with which skill) plus its own latest target, so the two independent actors can avoid
    duplicating work and coordinate hand-offs/boarding without any shared policy. `acts[ci]` is the
    decoded `(op, target_id, world_dx, world_dz)` of chef ci; `statuses[ci]` the C# skill status.
    """
    for self_idx in range(min(2, len(obs_pair))):
        mate_idx = 1 - self_idx
        ob = obs_pair[self_idx]
        ent, eids, emask = ob.entities, ob.entity_ids, ob.entity_mask
        ent[:, INTENT_MATE_SKILL0 : INTENT_MATE_SKILL0 + 8] = 0.0
        n_valid = int(emask.sum())

        def _strength(ci: int) -> float:
            st = statuses[ci] if ci < len(statuses) else ""
            return 1.0 if st in _ACTIVE_STATUSES else 0.5

        # Teammate's entity-targeted intent
        if mate_idx < len(acts):
            m_op, m_tid, m_dx, m_dz = acts[mate_idx]
            m_tid = int(m_tid)
            if m_op in (OP_INTERACT, OP_WORK, OP_THROW_AT) and m_tid != 0:
                sk = 0 if m_op == OP_INTERACT else (1 if m_op == OP_WORK else 2)
                val = _strength(mate_idx)
                hit = (eids[:n_valid] == m_tid)
                # Self token carries uid 0: mark it when the teammate targets ME (e.g. throws/passes to me).
                my_pid = int(player_ids[self_idx]) if self_idx < len(player_ids) else 0
                if my_pid != 0 and m_tid == my_pid and n_valid > 0:
                    hit = hit.copy()
                    hit[0] = True
                ent[:n_valid][hit, INTENT_MATE_SKILL0 + sk] = val
            # Teammate token summary (WAIT / RAW_MOVE direction / skill status)
            mate_tok = np.nonzero(ent[:n_valid, ENT_KIND_TO_IDX["teammate"]] > 0.5)[0]
            if mate_tok.size > 0:
                mt = int(mate_tok[0])
                if m_op == OP_WAIT:
                    ent[mt, INTENT_MATE_WAIT] = 1.0
                elif m_op == OP_RAW_MOVE:
                    dx_s, dz_s = apply_d4_vec(float(m_dx), float(m_dz), sym_id)
                    ent[mt, INTENT_MATE_DX] = _clip(dx_s, -1.0, 1.0)
                    ent[mt, INTENT_MATE_DZ] = _clip(dz_s, -1.0, 1.0)
                st_m = statuses[mate_idx] if mate_idx < len(statuses) else ""
                ent[mt, INTENT_MATE_STATUS] = 1.0 if st_m in _ACTIVE_STATUSES else (-1.0 if st_m == "stalled" else 0.0)

        # My own latest entity-targeted intent (explicit self-commitment memory)
        if self_idx < len(acts):
            s_op, s_tid, _, _ = acts[self_idx]
            s_tid = int(s_tid)
            if s_op in (OP_INTERACT, OP_WORK, OP_THROW_AT) and s_tid != 0:
                ent[:n_valid][eids[:n_valid] == s_tid, INTENT_SELF] = _strength(self_idx)


# Backward-compatible aliases
NativeObs = NativeObsV4
NativeObsBuilder = NativeObsBuilderV4
NATIVE_ACTIONS = MAX_ACTIONS

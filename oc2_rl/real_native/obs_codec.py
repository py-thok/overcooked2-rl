"""Observation codec constants, canonicalizers, D4 symmetry, recipe parsers, action decoding, and intent features."""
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

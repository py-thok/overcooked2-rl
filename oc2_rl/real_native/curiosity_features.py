"""48-dim D4-invariant, clock-free curiosity state extractors (v4.3 / v4.14)."""
from __future__ import annotations

import math
from typing import Any, Dict, List, Tuple

import numpy as np

from oc2_rl.real_native.obs_codec import (
    COOK_STEP_TO_IDX,
    NATIVE_CURIOSITY_DIM,
    _clip,
    _flatten_assembled_contents,
    _flatten_assembled_contents_v414,
    canonical_cook_step,
    canonical_ingredient_name,
)


def build_curiosity_state(
    builder,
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
                sl = builder._slot_of(ing)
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
                on_cooker = builder._is_item_on_cooker(it, cooker_xyz)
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
                        sl = builder._slot_of(ing)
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
            elif cn and (cn in builder.choppable_ings):
                work_prog_sum += 1.0
                sl = builder._slot_of(cn)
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



def build_curiosity_state_v414(
    builder,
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
    if builder._init_on_plat_mask is None:
        builder._init_on_plat_mask = on_plat_mask
    for ci_p in range(2):
        bit_p = 1 << ci_p
        if (on_plat_mask & bit_p) and not (builder._init_on_plat_mask & bit_p):
            builder._ever_boarded_platform[ci_p] = 1.0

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
                prev_rm = builder._item_init_reach.get(key)
                if prev_rm is None:
                    builder._item_init_reach[key] = rmask
                elif (rmask & ~prev_rm) != 0:
                    builder._ever_transferred[lv] = 1.0
            if on_dyn:
                builder._ever_on_dyn[lv] = 1.0
                if iid_v != 0 and has_pos:
                    px, py, pz = float(pos_v[0]), float(pos_v[1]), float(pos_v[2])
                    key = (iid_v, lv)
                    orig = builder._item_dyn_origin.get(key)
                    if orig is None:
                        builder._item_dyn_origin[key] = (px, py, pz)
                    elif math.hypot(px - orig[0], pz - orig[2]) >= 2.5 or abs(py - orig[1]) >= 1.5:
                        builder._ever_dyn_moved[lv] = 1.0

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
                on_cooker = builder._is_item_on_cooker(it, cooker_xyz)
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
                        builder._ever_cooker_mod_active.add("Mixer")
                    if ut_cs in COOK_STEP_TO_IDX and ut_cs != "Mixer" and (cp > 0.01 or is_cooked_done or on_non_mixer_cooker):
                        builder._ever_cooker_mod_active.add(ut_cs)
                    if is_mixed_done:
                        n_mixed_done_ut += 1
                        builder._ever_cooker_mod_done.add("Mixer")
                    if c_mixed and is_stg2_pour_container:
                        n_mixed_in_stg2_ut += 1
                    if is_mixed_done and ("cook_time" in it) and on_non_mixer_cooker:
                        n_mixed_on_stg2_cooker += 1
                    if is_cooked_done:
                        n_cooked_done_ut += 1
                        if ut_cs in COOK_STEP_TO_IDX and ut_cs != "Mixer":
                            builder._ever_cooker_mod_done.add(ut_cs)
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
            elif cn and (cn in builder.choppable_ings):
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
    v[17] = min(len(builder._ever_cooker_mod_active) / 4.0, 1.5)
    v[18] = min(len(builder._ever_cooker_mod_done) / 4.0, 1.5)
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
    v[34:38] = builder._ever_on_dyn
    v[38:42] = builder._ever_transferred
    v[42:46] = builder._ever_dyn_moved
    v[46:48] = builder._ever_boarded_platform
    return v

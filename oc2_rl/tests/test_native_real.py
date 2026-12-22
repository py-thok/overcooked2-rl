"""Comprehensive unit tests for v4 Native Real-Unity 2P Co-op Pointer-Skill RL stack."""
from __future__ import annotations

import glob
import json
import os

import numpy as np
import torch
import torch.nn as nn

from oc2_rl.real_native.native_env import DynamicPortPool
from oc2_rl.real_native.native_model import NativeRealMAPPOAgent
from oc2_rl.real_native.native_obs import (
    D_ENT,
    D_GLOB,
    EGO_GRID_C,
    EGO_GRID_SZ,
    ENT_KIND_TO_IDX,
    MAX_ACTIONS,
    MAX_EMPTY_CONVEYORS,
    MAX_EMPTY_COUNTERS,
    MAX_ENT,
    MAX_FIRES,
    MAX_THROW_COUNTERS,
    NATIVE_CURIOSITY_DIM,
    NUM_ENTITY_SKILLS,
    OP_INTERACT,
    OP_RAW_MOVE,
    OP_THROW_AT,
    OP_WAIT,
    OP_WORK,
    NativeObsBuilderV4,
    apply_d4_grid,
    apply_d4_vec,
    decode_skill_action,
    invert_d4_vec,
)
from oc2_rl.real_native.real_plr import REAL_CAMPAIGN_TIERS, RealCampaignPLR
from oc2_rl.real_native.train_native_real import (
    combine_advantages_scaled,
    compute_gae_vec_exact,
    compute_guarded_ent_coef,
)


def test_d4_vec_and_grid_equivariance():
    for sym in range(8):
        for vx, vz in [(1.0, 0.0), (0.0, 1.0), (-0.7, 0.3), (0.5, -0.8)]:
            tx, tz = apply_d4_vec(vx, vz, sym)
            rx, rz = invert_d4_vec(tx, tz, sym)
            assert abs(rx - vx) < 1e-6 and abs(rz - vz) < 1e-6

        # Verify grid cell (dx=+1, dz=0) -> row=4, col=5 rotates identically to apply_d4_vec!
        g = np.zeros((EGO_GRID_C, EGO_GRID_SZ, EGO_GRID_SZ), dtype=np.float32)
        g[0, 4, 5] = 1.0   # East (+X=1, +Z=0)
        g[5, 4, 5] = 1.0   # travelator vel (+1, 0)
        g[6, 4, 5] = 0.5   # travelator vel (1, 0.5)
        g2 = apply_d4_grid(g, sym)
        ex, ez = apply_d4_vec(1.0, 0.0, sym)
        exp_r = 4 - int(round(ez))
        exp_c = 4 + int(round(ex))
        assert g2[0, exp_r, exp_c] == 1.0, f"D4 grid cell mismatch for sym={sym}"
        tvx, tvz = apply_d4_vec(1.0, 0.5, sym)
        assert abs(g2[5, exp_r, exp_c] - tvx) < 1e-5
        assert abs(g2[6, exp_r, exp_c] - tvz) < 1e-5


def test_all_44_exported_levels_zero_ing_collisions_and_valid_obs():
    lvl_dirs = sorted(glob.glob(os.path.join("data", "levels", "*")))
    assert len(lvl_dirs) >= 40, f"Expected >=40 exported campaign levels, got {len(lvl_dirs)}"
    for d in lvl_dirs:
        sc = os.path.basename(d)
        st = json.load(open(os.path.join(d, "stations.json"), "r", encoding="utf-8"))
        li = json.load(open(os.path.join(d, "levelinfo.json"), "r", encoding="utf-8"))
        sn = json.load(open(os.path.join(d, "init_state.json"), "r", encoding="utf-8"))
        builder = NativeObsBuilderV4(li, fallback_stations_json=st)
        pair = builder.build_pair(sn, sym_id=3)
        assert len(pair) == 2

        # Assert ZERO intra-level ingredient slot collisions!
        by_slot: dict[int, list[str]] = {}
        for ing, sl in builder.ing_slot.items():
            by_slot.setdefault(sl, []).append(ing)
        collisions = {k: v for k, v in by_slot.items() if len(v) > 1}
        assert not collisions, f"Intra-level IngSlot collision in {sc}: {collisions}"

        for o in pair:
            assert o.ego_grid.shape == (EGO_GRID_C, EGO_GRID_SZ, EGO_GRID_SZ)
            assert o.entities.shape == (MAX_ENT, D_ENT)
            assert o.entity_mask.shape == (MAX_ENT,)
            assert o.entity_ids.shape == (MAX_ENT,)
            assert o.globals_vec.shape == (D_GLOB,)
            assert o.action_mask.shape == (MAX_ACTIONS,)
            assert o.curiosity_state.shape == (NATIVE_CURIOSITY_DIM,)
            assert np.isfinite(o.ego_grid).all()
            assert np.isfinite(o.entities).all()
            assert np.isfinite(o.globals_vec).all()
            assert np.isfinite(o.curiosity_state).all()
            assert o.action_mask[MAX_ENT * NUM_ENTITY_SKILLS :].all()  # Escape actions always legal

    # Explicit regression check for pizza Dough vs Tomato!
    for sc in ("s_wizard_3_1", "s_wizard_3_2", "MovingPlatform3"):
        d = os.path.join("data", "levels", sc)
        if os.path.isdir(d):
            st = json.load(open(os.path.join(d, "stations.json"), "r", encoding="utf-8"))
            li = json.load(open(os.path.join(d, "levelinfo.json"), "r", encoding="utf-8"))
            b = NativeObsBuilderV4(li, fallback_stations_json=st)
            assert b.ing_slot["Dough"] != b.ing_slot["Tomato"], f"Dough collided with Tomato in {sc}"


def test_curiosity_zero_noisy_tv_and_chop_subprogress():
    li = {
        "scene": "s_sushi_1_2",
        "time_limit": 150.0,
        "recipes": [{
            "name": "Sushi_Fish",
            "tree": {
                "type": "CompositeOrderNode",
                "children": [
                    {"type": "IngredientOrderNode", "name": "Seaweed"},
                    {"type": "IngredientOrderNode", "name": "SushiFish"},
                    {"type": "CookedCompositeOrderNode", "cooking_step": "Pot",
                     "children": [{"type": "IngredientOrderNode", "name": "SushiRice"}]},
                ],
            },
        }],
    }
    stations = [
        {"id": 101, "kind": "crate", "pos": [1.0, 0.0, 1.0], "spawns": "SushiFish", "choppable": True},
        {"id": 102, "kind": "crate", "pos": [2.0, 0.0, 1.0], "spawns": "Seaweed", "choppable": False},
        {"id": 103, "kind": "crate", "pos": [3.0, 0.0, 1.0], "spawns": "SushiRice", "choppable": False},
        {"id": 104, "kind": "chopping_board", "pos": [4.0, 0.0, 1.0], "has_item": True},
    ]
    base_state = {
        "round": {"score": 0, "combo": 0, "multiplier": 1, "deliveries": 0, "time_remaining": 150.0},
        "players": [
            {"pos": [0.0, 0.0, 0.0], "fwd": [0.0, 0.0, 1.0], "vel": [0.0, 0.0, 0.0], "held": None},
            {"pos": [5.0, 0.0, 5.0], "fwd": [0.0, 0.0, 1.0], "vel": [0.0, 0.0, 0.0], "held": None},
        ],
        "stations": stations,
        "items": [],
        "orders": [{"recipe": "Sushi_Fish", "remaining": 120.0, "lifetime": 150.0}],
        "fires": [],
        "sinks": [],
    }
    b = NativeObsBuilderV4(li)
    c0 = b.build_pair(base_state)[0].curiosity_state

    # Moving chefs around, order expiring (-10 score), new order spawning -> ZERO change in curiosity_state!
    moved_state = json.loads(json.dumps(base_state))
    moved_state["players"][0]["pos"] = [12.5, 0.0, -7.3]
    moved_state["players"][1]["pos"] = [-4.2, 0.0, 9.1]
    moved_state["round"]["score"] = -20
    moved_state["round"]["time_remaining"] = 45.0
    moved_state["orders"].append({"recipe": "Sushi_Fish", "remaining": 150.0, "lifetime": 150.0})
    c_moved = b.build_pair(moved_state)[0].curiosity_state
    assert np.allclose(c0, c_moved), f"Noisy-TV leaked into curiosity_state: diff={c_moved - c0}"

    # Spawning naturally unchoppable Seaweed / SushiRice MUST NOT inflate work_progress or ready_chopped!
    nori_state = json.loads(json.dumps(base_state))
    nori_state["items"] = [
        {"id": 201, "name": "Seaweed", "kind": "carryable", "order_node": "Seaweed", "pos": [2.0, 0.0, 1.0]},
        {"id": 202, "name": "SushiRice", "kind": "carryable", "order_node": "SushiRice", "pos": [3.0, 0.0, 1.0]},
    ]
    c_nori = b.build_pair(nori_state)[0].curiosity_state
    assert c_nori[31] == 0.0 and float(c_nori[6:14].sum()) == 0.0, "Seaweed/Rice falsely counted as chopped!"

    # Raw fish on board with 1 sub-chop (work_progress=0.14) -> immediate curiosity increase!
    chop_state = json.loads(json.dumps(base_state))
    chop_state["items"] = [
        {"id": 203, "name": "SushiFish", "kind": "carryable", "order_node": "SushiFish",
         "is_workable": True, "work_progress": 0.14, "pos": [4.0, 0.0, 1.0], "host_id": 104, "host_kind": "chopping_board"},
    ]
    o_chop = b.build_pair(chop_state)[0]
    assert o_chop.curiosity_state[31] > 0.0, "Sub-chop progress missing from curiosity_state!"
    # Pure physical WORK action on that fish item MUST be legal, while underlying board is deduplicated!
    item_tok_idx = int(np.where(o_chop.entity_ids == 203)[0][0])
    board_tok_idx = int(np.where(o_chop.entity_ids == 104)[0][0])
    assert o_chop.action_mask[item_tok_idx * NUM_ENTITY_SKILLS + 1], "WORK on workable fish on board should be legal!"
    assert not o_chop.action_mask[board_tok_idx * NUM_ENTITY_SKILLS + 0], "Occupied board should be deduped!"
    assert not o_chop.action_mask[board_tok_idx * NUM_ENTITY_SKILLS + 1], "Occupied board WORK should be deduped!"

    # Finished ChoppedSushiFish (no WorkableItem left) -> increments per-IngSlot chopped & work_prog!
    done_state = json.loads(json.dumps(base_state))
    done_state["items"] = [
        {"id": 204, "name": "ChoppedSushiFish", "kind": "carryable", "order_node": "SushiFish", "pos": [4.0, 0.0, 1.0]},
    ]
    c_done = b.build_pair(done_state)[0].curiosity_state
    assert float(c_done[6:14].sum()) > 0.0 and c_done[31] > o_chop.curiosity_state[31]


def test_model_zero_dropout_independent_critic_and_bptt_equivalence():
    agent = NativeRealMAPPOAgent(d_model=64, n_heads=4, actor_layers=2, critic_d_model=64, critic_layers=2, hidden_dim=64)
    # 1. Zero Dropout strictly enforced!
    dropouts = [m for m in agent.modules() if isinstance(m, (nn.Dropout, nn.Dropout2d, nn.Dropout3d))]
    assert len(dropouts) == 0, f"Found forbidden Dropout layers: {dropouts}"

    # 2. Critic loss MUST produce exact zero gradient on Actor!
    E = 2
    ego = torch.randn(E, 2, EGO_GRID_C, EGO_GRID_SZ, EGO_GRID_SZ)
    ent = torch.randn(E, 2, MAX_ENT, D_ENT)
    em = torch.ones(E, 2, MAX_ENT, dtype=torch.bool)
    gv = torch.randn(E, 2, D_GLOB)
    ve, vi = agent.critic_values(ego, ent, em, gv)
    (ve.sum() + vi.sum()).backward()
    actor_grad_norm = sum(p.grad.abs().sum().item() for p in agent.actor.parameters() if p.grad is not None)
    assert actor_grad_norm == 0.0, f"Critic leaked gradients into Actor! norm={actor_grad_norm}"
    agent.zero_grad()

    # 3. Chunked BPTT forward_seq with resets == step-by-step rollout!
    agent.eval()
    B, L = 2, 4
    ego_s = torch.randn(B, L, EGO_GRID_C, EGO_GRID_SZ, EGO_GRID_SZ)
    ent_s = torch.randn(B, L, MAX_ENT, D_ENT)
    em_s = torch.ones(B, L, MAX_ENT, dtype=torch.bool)
    g_s = torch.randn(B, L, D_GLOB)
    resets = torch.tensor([[0.0, 0.0, 1.0, 0.0], [0.0, 1.0, 0.0, 0.0]])
    h0 = torch.randn(1, B, 64)
    with torch.no_grad():
        seq_logits, _, seq_h = agent.actor.forward_seq(ego_s, ent_s, em_s, g_s, h0, resets=resets)
        h_cur = h0.clone()
        step_logits = []
        for t in range(L):
            h_cur = h_cur * (1.0 - resets[:, t]).view(1, B, 1)
            lg_t, _, h_cur = agent.actor.forward_seq(
                ego_s[:, t : t + 1], ent_s[:, t : t + 1], em_s[:, t : t + 1], g_s[:, t : t + 1], h_cur
            )
            step_logits.append(lg_t)
        step_logits = torch.cat(step_logits, dim=1)
        assert torch.allclose(seq_logits, step_logits, atol=1e-5)
        assert torch.allclose(seq_h, h_cur, atol=1e-5)


def test_exact_gae_terminated_vs_truncated():
    # T=4, E=2:
    # Env 0: terminated at t=1 (round over -> NO bootstrap from t=2!)
    # Env 1: truncated at t=1 (artificial cap -> bootstrap final_values[1, 1] = 10.0, NOT values[2, 1] = 999.0!)
    rewards = np.array([[1.0, 1.0], [2.0, 2.0], [0.0, 0.0], [0.0, 0.0]], dtype=np.float32)
    values = np.array([[0.5, 0.5], [1.0, 1.0], [500.0, 999.0], [0.0, 0.0]], dtype=np.float32)
    last_val = np.array([0.0, 0.0], dtype=np.float32)
    terminated = np.array([[False, False], [True, False], [False, False], [False, False]], dtype=bool)
    truncated = np.array([[False, False], [False, True], [False, False], [False, False]], dtype=bool)
    final_vals = np.array([[0.0, 0.0], [123.0, 10.0], [0.0, 0.0], [0.0, 0.0]], dtype=np.float32)

    adv, ret = compute_gae_vec_exact(rewards, values, last_val, terminated, truncated, final_vals, gamma=0.9, lam=0.95)
    # Env 0 at t=1 (terminated): delta = 2.0 + 0.9*0 - 1.0 = 1.0 -> ret = 2.0 (NEVER sees 500.0 or 123.0!)
    assert abs(adv[1, 0] - 1.0) < 1e-5 and abs(ret[1, 0] - 2.0) < 1e-5
    # Env 1 at t=1 (truncated): delta = 2.0 + 0.9*10.0 - 1.0 = 10.0 -> ret = 11.0 (NEVER sees 999.0!)
    assert abs(adv[1, 1] - 10.0) < 1e-5 and abs(ret[1, 1] - 11.0) < 1e-5


def test_decode_skill_action_and_dynamic_port_pool():
    eids = np.zeros(MAX_ENT, dtype=np.int64)
    eids[5] = 77777
    assert decode_skill_action(5 * 3 + 0, eids, sym_id=0) == (OP_INTERACT, 77777, 0.0, 0.0)
    assert decode_skill_action(5 * 3 + 1, eids, sym_id=0) == (OP_WORK, 77777, 0.0, 0.0)
    assert decode_skill_action(5 * 3 + 2, eids, sym_id=0) == (OP_THROW_AT, 77777, 0.0, 0.0)
    assert decode_skill_action(MAX_ENT * 3 + 0, eids, sym_id=0) == (OP_WAIT, 0, 0.0, 0.0)
    # RAW_MOVE N (esc=1 -> (0, 1) in sym=1 frame -> inverted back to world (1, 0)!)
    op, tid, wx, wz = decode_skill_action(MAX_ENT * 3 + 1, eids, sym_id=1)
    assert op == OP_RAW_MOVE and tid == 0 and abs(wx - 1.0) < 1e-5 and abs(wz) < 1e-5

    pool = DynamicPortPool(port_min=19100, port_max=19110)
    p1 = pool.acquire(preferred=19100)
    p2 = pool.acquire(preferred=19100)
    assert p1 == 19100 and p2 != p1
    pool.release(p1)
    assert pool.acquire(preferred=19100) == 19100


def test_plr_curriculum_unlock():
    plr = RealCampaignPLR(unlock_threshold=40.0, start_unlocked_tiers=1, seed=7)
    assert plr.unlocked_tiers == 1
    for sc in REAL_CAMPAIGN_TIERS[0]:
        for _ in range(15):
            plr.record_episode(sc, 60.0)
    assert plr.unlocked_tiers == 2


def test_shm_layout_alignment_and_zero_overlap():
    from multiprocessing import shared_memory
    from oc2_rl.real_native.native_env import _shm_layout, _attach_shm_views

    E = 8
    nbytes, layout = _shm_layout(E)
    assert nbytes > 0
    intervals = []
    for name, (off, shape, dtype) in layout.items():
        assert off % 8 == 0, f"{name} offset {off} not 8-byte aligned"
        sz = int(np.prod(shape)) * np.dtype(dtype).itemsize
        intervals.append((off, off + sz, name))
    intervals.sort()
    for i in range(len(intervals) - 1):
        assert intervals[i][1] <= intervals[i + 1][0], f"Overlap between {intervals[i][2]} and {intervals[i + 1][2]}"

    shm = shared_memory.SharedMemory(create=True, size=nbytes)
    try:
        v1 = _attach_shm_views(shm.buf, layout)
        v2 = _attach_shm_views(shm.buf, layout)
        v1["ego_grid"][3, 1, 2, 4, 4] = 7.5
        v1["entities"][5, 0, 10, 3] = -2.25
        v1["action_mask"][7, 1, MAX_ACTIONS - 1] = True
        v1["term_curiosity"][2, 11] = 0.875
        assert v2["ego_grid"][3, 1, 2, 4, 4] == 7.5
        assert v2["entities"][5, 0, 10, 3] == -2.25
        assert bool(v2["action_mask"][7, 1, MAX_ACTIONS - 1]) is True
        assert v2["term_curiosity"][2, 11] == 0.875
    finally:
        shm.close()
        shm.unlink()


def test_async_ring_buffer_layout_plr_dist_and_ep_nov_single():
    from multiprocessing import shared_memory
    from oc2_rl.algo.curiosity import EpisodicNoveltyTracker
    from oc2_rl.real_native.async_env import async_traj_shm_layout, attach_async_shm_views

    nbytes, layout = async_traj_shm_layout(n_slots=6, T=16, hidden_dim=64)
    intervals = []
    for name, (off, shape, dtype) in layout.items():
        assert off % 8 == 0, f"{name} not 8-byte aligned"
        sz = int(np.prod(shape)) * np.dtype(dtype).itemsize
        intervals.append((off, off + sz, name))
    intervals.sort()
    for i in range(len(intervals) - 1):
        assert intervals[i][1] <= intervals[i + 1][0], f"Overlap: {intervals[i][2]} vs {intervals[i + 1][2]}"

    shm = shared_memory.SharedMemory(create=True, size=nbytes)
    try:
        v = attach_async_shm_views(shm.buf, layout)
        v["actions"][4, 15, 1] = MAX_ACTIONS - 2
        v["trunc_t"][4, 0] = 7
        assert v["actions"][4, 15, 1] == MAX_ACTIONS - 2
        assert v["trunc_t"][4, 0] == 7
    finally:
        shm.close()
        shm.unlink()

    # Per-env episodic novelty isolation
    ep = EpisodicNoveltyTracker(num_envs=4, state_dim=8, capacity=32, k=3)
    z = np.ones(8, dtype=np.float32)
    r_first_e2 = ep.score_and_add_one(2, z)
    r_repeat_e2 = ep.score_and_add_one(2, z)
    r_first_e0 = ep.score_and_add_one(0, z)
    assert r_repeat_e2 < r_first_e2
    assert abs(r_first_e0 - r_first_e2) < 1e-6

    # PLR sampling distribution sums to 1.0
    plr = RealCampaignPLR(unlock_threshold=40.0, start_unlocked_tiers=2, seed=7)
    scs, probs = plr.sampling_distribution()
    assert len(scs) == len(probs) and len(scs) > 6
    assert abs(sum(probs) - 1.0) < 1e-6
    assert all(p > 0.0 for p in probs)


def test_semi_mdp_continuous_time_gae_no_time_dilation():
    """Verify Semi-MDP discounting gamma^(dt/dt_ref) gives IDENTICAL return whether 1.0s is 1 step or 5 x 0.2s steps."""
    gamma = 0.99
    dt_ref = 0.65
    # Trajectory A: 1 step of 1.0s followed by terminal penalty -0.5 at t=1.0s
    r_a = np.array([[0.0], [-0.5]], dtype=np.float32)
    v_a = np.zeros_like(r_a)
    term_a = np.array([[False], [True]], dtype=bool)
    trunc_a = np.zeros_like(term_a)
    fv_a = np.zeros_like(r_a)
    dt_a = np.array([[1.0], [0.4]], dtype=np.float32)
    _, ret_a = compute_gae_vec_exact(r_a, v_a, np.zeros(1, dtype=np.float32), term_a, trunc_a, fv_a, gamma=gamma, lam=1.0, dt_used=dt_a, dt_ref=dt_ref)

    # Trajectory B: 5 short 0.2s RAW_MOVE steps summing to 1.0s followed by same terminal penalty -0.5
    r_b = np.array([[0.0], [0.0], [0.0], [0.0], [0.0], [-0.5]], dtype=np.float32)
    v_b = np.zeros_like(r_b)
    term_b = np.array([[False], [False], [False], [False], [False], [True]], dtype=bool)
    trunc_b = np.zeros_like(term_b)
    fv_b = np.zeros_like(r_b)
    dt_b = np.array([[0.2], [0.2], [0.2], [0.2], [0.2], [0.4]], dtype=np.float32)
    _, ret_b = compute_gae_vec_exact(r_b, v_b, np.zeros(1, dtype=np.float32), term_b, trunc_b, fv_b, gamma=gamma, lam=1.0, dt_used=dt_b, dt_ref=dt_ref)

    assert abs(float(ret_a[0, 0]) - float(ret_b[0, 0])) < 1e-5, f"Time-dilation mismatch: {ret_a[0,0]} vs {ret_b[0,0]}"


def test_v41_zero_eviction_on_114_station_levels_and_empty_surface_caps():
    """Verify across ALL 44 exported levels (incl. 114-station s_sushi_4_5 & 45-counter s_sushi_1_4):
      1. ZERO core functional stations are ever evicted from MAX_ENT=96!
      2. Empty plain counters capped at MAX_EMPTY_COUNTERS (+ throwable bonus) and empty conveyors at MAX_EMPTY_CONVEYORS.
    """
    lvl_dirs = sorted(glob.glob(os.path.join("data", "levels", "*")))
    checked = 0
    for d in lvl_dirs:
        sc = os.path.basename(d)
        st = json.load(open(os.path.join(d, "stations.json"), "r", encoding="utf-8"))
        li = json.load(open(os.path.join(d, "levelinfo.json"), "r", encoding="utf-8"))
        sn = json.load(open(os.path.join(d, "init_state.json"), "r", encoding="utf-8"))
        if len(sn.get("players") or []) < 2:
            continue
        checked += 1
        builder = NativeObsBuilderV4(li, fallback_stations_json=st)
        obs = builder.build_pair(sn, sym_id=0)[0]

        n_valid = int(obs.entity_mask.sum())
        assert n_valid <= MAX_ENT, f"{sc}: {n_valid} > {MAX_ENT}"

        # Count core functional stations expected vs present in entity_ids!
        expected_core_ids = {
            int(s["id"]) for s in builder._fallback_stations
            if s.get("kind") not in ("counter", "conveyor")
        }
        present_ids = {int(x) for x in obs.entity_ids if int(x) != 0}
        missing = expected_core_ids - present_ids
        assert not missing, f"{sc}: Core functional stations evicted! missing={len(missing)}"

        n_cnt = int(np.sum(obs.entities[:n_valid, ENT_KIND_TO_IDX["counter"]] > 0.5))
        n_conv = int(np.sum(obs.entities[:n_valid, ENT_KIND_TO_IDX["conveyor"]] > 0.5))
        assert n_cnt <= MAX_EMPTY_COUNTERS + MAX_THROW_COUNTERS, f"{sc}: too many empty counters ({n_cnt})"
        assert n_conv <= MAX_EMPTY_CONVEYORS, f"{sc}: too many empty conveyors ({n_conv})"
    assert checked >= 43, f"Expected >=43 playable levels checked, got {checked}"


def test_v41_on_cooker_dedup_and_no_dead_pot_curiosity():
    """Pot on Hob vs Pot dumped on plain counter:
      - Pot on Hob: ent[60]==1.0, underlying Hob deduped, Rice in Pot -> curiosity[32] > 0 & per-slot cooking > 0.
      - Dead Pot on counter: ent[60]==0.0, Rice in dead Pot -> curiosity[32] == 0.0 & per-slot cooking == 0.0!
    """
    li = {"scene": "s_sushi_1_4", "time_limit": 210.0, "recipes": []}
    stations = [
        {"id": 10, "kind": "cooker_station", "cooker_type": "Hob", "pos": [20.4, 0.0, -10.8], "has_item": True},
        {"id": 11, "kind": "counter", "pos": [10.0, 0.0, -10.8], "has_item": False},
    ]
    base = {
        "round": {"score": 0, "deliveries": 0, "time_remaining": 200.0},
        "players": [
            {"pos": [15.0, 0.0, -5.0], "fwd": [0.0, 0.0, -1.0], "vel": [0.0, 0.0, 0.0], "held": None},
            {"pos": [16.0, 0.0, -5.0], "fwd": [0.0, 0.0, -1.0], "vel": [0.0, 0.0, 0.0], "held": None},
        ],
        "stations": stations,
        "orders": [],
        "fires": [],
        "sinks": [],
        "platforms": [],
    }
    b = NativeObsBuilderV4(li)

    # Case 1: Pot with Rice sitting ON Hob (on_cooker=True)
    st_hob = json.loads(json.dumps(base))
    st_hob["items"] = [{
        "id": 500, "name": "utensil_pot_01", "kind": "utensil", "pos": [20.4, 0.6, -10.8],
        "cook_time": 12.0, "cook_progress": 2.0, "cook_step": "Pot", "is_cooked": False,
        "host_id": 10, "host_kind": "cooker_station", "on_cooker": True,
        "contents": [{"kind": "ingredient", "name": "SushiRice"}],
    }]
    o_hob = b.build_pair(st_hob)[0]
    pot_idx = int(np.where(o_hob.entity_ids == 500)[0][0])
    hob_idx = int(np.where(o_hob.entity_ids == 10)[0][0])
    assert o_hob.entities[pot_idx, 60] == 1.0, "Pot on Hob must have on_cooker=1.0"
    assert o_hob.action_mask[pot_idx * NUM_ENTITY_SKILLS + 0], "Pot must be interactable"
    assert not o_hob.action_mask[hob_idx * NUM_ENTITY_SKILLS + 0], "Occupied Hob must be deduped!"
    assert o_hob.curiosity_state[32] > 0.0 and float(o_hob.curiosity_state[14:22].sum()) > 0.0

    # Case 2: Same Pot with Rice dumped on plain counter (on_cooker=False) -> ZERO cooking curiosity!
    st_dead = json.loads(json.dumps(base))
    st_dead["stations"][0]["has_item"] = False
    st_dead["stations"][1]["has_item"] = True
    st_dead["items"] = [{
        "id": 500, "name": "utensil_pot_01", "kind": "utensil", "pos": [10.0, 0.6, -10.8],
        "cook_time": 12.0, "cook_progress": 0.0, "cook_step": "Pot", "is_cooked": False,
        "host_id": 11, "host_kind": "counter", "on_cooker": False,
        "contents": [{"kind": "ingredient", "name": "SushiRice"}],
    }]
    o_dead = b.build_pair(st_dead)[0]
    pot_idx2 = int(np.where(o_dead.entity_ids == 500)[0][0])
    assert o_dead.entities[pot_idx2, 60] == 0.0, "Pot on counter must have on_cooker=0.0"
    assert o_dead.curiosity_state[32] == 0.0 and float(o_dead.curiosity_state[14:22].sum()) == 0.0, \
        "Dead pot off hob MUST yield ZERO cooking curiosity!"


def test_v41_platform_observability_and_d4_invariance():
    li = {"scene": "MovingPlatform2", "time_limit": 210.0, "recipes": []}
    st0 = {
        "round": {"score": 0, "deliveries": 0, "time_remaining": 200.0},
        "players": [
            {"pos": [4.0, 0.0, 8.0], "fwd": [0.0, 0.0, -1.0], "vel": [0.0, 0.0, 0.0], "held": None},
            {"pos": [16.0, 0.0, 1.0], "fwd": [0.0, 0.0, -1.0], "vel": [0.0, 0.0, 0.0], "held": None},
        ],
        "stations": [
            {"id": 901, "kind": "switch_portal", "pos": [3.6, 0.0, 9.6], "is_terminal": True,
             "exit_pos": [13.2, 0.0, 1.2], "has_item": False},
        ],
        "platforms": [
            {"id": 801, "name": "MovingSection", "is_rot": False, "pos": [13.2, 0.0, 1.2], "rot_y": 0.0,
             "init_pos": [13.2, 0.0, 1.2], "init_rot_y": 0.0},
        ],
        "items": [], "orders": [], "fires": [], "sinks": [],
    }
    st1 = json.loads(json.dumps(st0))
    st1["platforms"][0]["pos"] = [13.2, 0.0, 4.4]
    st1["stations"][0]["exit_pos"] = [13.2, 0.0, 4.4]

    b = NativeObsBuilderV4(li)
    o0 = b.build_pair(st0, sym_id=0)[0]
    o1 = b.build_pair(st1, sym_id=0)[0]
    assert o0.curiosity_state[46] == 0.0
    assert o1.curiosity_state[46] == 0.0, "Reversible platform displacement must NOT trigger curiosity Noisy-TV!"

    # Must be strictly D4-invariant across all 8 symmetries!
    for sym in range(8):
        osym = b.build_pair(st1, sym_id=sym)[0]
        assert np.allclose(osym.curiosity_state, o1.curiosity_state, atol=1e-6), f"curiosity not D4-invariant at sym={sym}"
        # Platform token exists and is non-clickable observation token
        p_rows = np.where(osym.entities[:, ENT_KIND_TO_IDX["platform"]] > 0.5)[0]
        assert len(p_rows) == 1
        assert osym.entity_ids[p_rows[0]] == 0
        # Terminal has can_int=True and can_wrk=False (no duplicate WORK!)
        t_idx = int(np.where(osym.entity_ids == 901)[0][0])
        assert osym.action_mask[t_idx * 3 + 0] and (not osym.action_mask[t_idx * 3 + 1])


def test_v41_plr_frontier_concentration_and_balanced_advantages():
    tiers = [["s_sushi_1_1", "s_sushi_1_4", "s_dynamic_Stage_01", "MovingPlatform2"]]
    plr = RealCampaignPLR(tiers=tiers, start_unlocked_tiers=1, seed=7)
    for _ in range(30):
        plr.record_episode("s_sushi_1_1", 520.0)
        plr.record_episode("s_dynamic_Stage_01", -25.0)
        plr.record_episode("s_sushi_1_4", -150.0)
        plr.record_episode("MovingPlatform2", -150.0)

    scs, probs = plr.sampling_distribution()
    pmap = dict(zip(scs, probs))
    assert pmap["s_sushi_1_1"] < 0.12, f"Mastered 1-1 still getting too much compute: {pmap}"
    assert pmap["s_dynamic_Stage_01"] + pmap["s_sushi_1_4"] + pmap["MovingPlatform2"] > 0.85, f"Unsolved scenes under-sampled: {pmap}"

    # Per-scene success-gated curiosity_coef
    assert abs(plr.curiosity_coef("s_sushi_1_1", 0.35, 0.04) - 0.04) < 1e-3
    assert abs(plr.curiosity_coef("s_sushi_1_4", 0.35, 0.04) - 0.35) < 1e-6
    assert abs(plr.curiosity_coef("MovingPlatform2", 0.35, 0.04) - 0.35) < 1e-6

    # v4.4 advantage synthesis: each stream divided by its return scale, then ONE batch normalization.
    # A delivery trajectory with a large ext advantage must DOMINATE a reward-free noise trajectory
    # (v4.3 per-trajectory RMS balancing inflated the noise trajectory to unit scale).
    rng = np.random.default_rng(0)
    T, B = 64, 4
    adv_ext = np.zeros((T, B), dtype=np.float32)
    adv_ext[:, 0] = rng.normal(0, 2.0, size=T)
    adv_ext[:, 1] = rng.normal(0, 0.01, size=T)
    adv_int = rng.normal(0, 0.05, size=(T, B)).astype(np.float32)
    adv_comb, betas = combine_advantages_scaled(
        adv_ext, adv_int,
        ["s_sushi_1_1", "s_sushi_1_4", "s_dynamic_Stage_01", "MovingPlatform2"],
        plr, 0.35, 0.04, 0.2, ext_scale=1.0, int_scale=1.0,
    )
    rms_0 = float(np.sqrt(np.mean(adv_comb[:, 0] ** 2)))
    rms_1 = float(np.sqrt(np.mean(adv_comb[:, 1] ** 2)))
    assert rms_0 > 5.0 * rms_1, f"Delivery signal drowned by noise: rms_0={rms_0:.3f}, rms_1={rms_1:.3f}"
    assert abs(float(adv_comb.mean())) < 1e-4 and abs(float(adv_comb.std()) - 1.0) < 1e-3
    assert betas[1] == np.float32(0.35) and betas[0] < 0.05


def test_v42_per_chef_commitment_mask_and_exact_on_policy_act():
    from oc2_rl.real_native.native_env import apply_chef_commitment_mask
    from oc2_rl.real_native.native_obs import OP_INTERACT, OP_WORK

    li = {"scene": "s_sushi_1_4", "time_limit": 180.0, "recipes": []}
    st = {
        "round": {"score": 0, "deliveries": 0, "time_remaining": 175.0},
        "players": [
            {"pos": [6.0, 0.0, -5.0], "fwd": [1.0, 0.0, 0.0], "vel": [0.0, 0.0, 0.0], "held": None},
            {"pos": [18.0, 0.0, -5.0], "fwd": [0.0, 0.0, -1.0], "vel": [0.0, 0.0, 0.0], "held": None},
        ],
        "stations": [
            {"id": 10, "kind": "cooker_station", "cooker_type": "Hob", "pos": [20.4, 0.0, -10.8], "has_item": True},
            {"id": 11, "kind": "ingredient_crate", "pos": [5.0, 0.0, -5.0], "ingredient": "SushiRice", "has_item": False},
        ],
        "items": [{
            "id": 500, "name": "utensil_pot_01", "kind": "utensil", "pos": [20.4, 0.6, -10.8],
            "cook_time": 12.0, "cook_progress": 0.0, "cook_step": "Pot", "is_cooked": False,
            "host_id": 10, "host_kind": "cooker_station", "on_cooker": True, "contents": [],
        }],
        "orders": [], "fires": [], "sinks": [], "platforms": [],
    }
    b = NativeObsBuilderV4(li)
    obs0, obs1 = b.build_pair(st)
    pot_slot = int(np.where(obs0.entity_ids == 500)[0][0])
    expected_act = pot_slot * NUM_ENTITY_SKILLS + 0

    # Moving chef must be locked strictly to 1-hot continuing action (WAIT must NOT be unlocked!)
    kept = apply_chef_commitment_mask(obs0, OP_INTERACT, 500, "moving", commit_dt=0.8, stall_dt=0.0)
    assert kept is True
    assert int(obs0.action_mask.sum()) == 1 and bool(obs0.action_mask[expected_act])

    # Agent.act() must preserve 1-hot mask -> deterministic continuing action with exact logp == 0!
    agent = NativeRealMAPPOAgent(d_model=64, n_heads=4, actor_layers=1, critic_d_model=64, critic_layers=1, hidden_dim=64)
    ego = torch.as_tensor(np.stack([obs0.ego_grid, obs1.ego_grid], axis=0))
    ent = torch.as_tensor(np.stack([obs0.entities, obs1.entities], axis=0))
    em = torch.as_tensor(np.stack([obs0.entity_mask, obs1.entity_mask], axis=0))
    gv = torch.as_tensor(np.stack([obs0.globals_vec, obs1.globals_vec], axis=0))
    am = torch.as_tensor(np.stack([obs0.action_mask, obs1.action_mask], axis=0))
    h0 = torch.zeros(1, 2, 64)
    acts, logp, _, _, _ = agent.act(ego, ent, em, gv, am, h0, deterministic=False)
    assert int(acts[0].item()) == expected_act
    assert abs(float(logp[0].item())) < 1e-5, f"Committed action must have logp=0, got {float(logp[0].item())}"
    assert int(obs1.action_mask.sum()) > 1

    # Commitment releases cleanly on done / stalled / stall timeout / max_commit_dt / vanished target
    obs_fresh = b.build_pair(st)[0]
    assert apply_chef_commitment_mask(obs_fresh, OP_INTERACT, 500, "done", 0.5, 0.0) is False
    assert apply_chef_commitment_mask(obs_fresh, OP_INTERACT, 500, "stalled", 0.5, 0.0) is False
    assert apply_chef_commitment_mask(obs_fresh, OP_INTERACT, 500, "moving", 0.5, 0.55) is False
    assert apply_chef_commitment_mask(obs_fresh, OP_INTERACT, 500, "moving", 3.7, 0.0) is False
    assert apply_chef_commitment_mask(obs_fresh, OP_INTERACT, 999999, "moving", 0.5, 0.0) is False
    assert apply_chef_commitment_mask(obs_fresh, OP_WORK, 500, "working", 0.5, 0.0) is False  # pot cannot WORK


def test_v42_purified_curiosity_zero_noisy_tv():
    li = {"scene": "s_sushi_1_4", "time_limit": 180.0, "recipes": []}
    base = {
        "round": {"score": 0, "deliveries": 0, "time_remaining": 170.0},
        "players": [
            {"pos": [6.0, 0.0, -5.0], "fwd": [1.0, 0.0, 0.0], "vel": [0.0, 0.0, 0.0], "held": None, "is_piloting": False},
            {"pos": [18.0, 0.0, -5.0], "fwd": [0.0, 0.0, -1.0], "vel": [0.0, 0.0, 0.0], "held": None, "is_piloting": False},
        ],
        "stations": [
            {"id": 10, "kind": "cooker_station", "cooker_type": "Hob", "pos": [20.4, 0.0, -10.8], "has_item": True},
            {"id": 11, "kind": "counter", "pos": [10.0, 0.0, -10.8], "has_item": False},
        ],
        "items": [
            {"id": 500, "name": "utensil_pot_01", "kind": "utensil", "pos": [20.4, 0.6, -10.8],
             "cook_time": 12.0, "cook_progress": 0.0, "cook_step": "Pot", "is_cooked": False,
             "host_id": 10, "host_kind": "cooker_station", "on_cooker": True, "contents": []},
            {"id": 501, "name": "utensil_fire_extinguisher_01", "kind": "item", "pos": [12.0, 0.6, -10.8]},
        ],
        "orders": [], "fires": [], "sinks": [],
        "platforms": [{"id": 801, "name": "MovingSection", "is_rot": False, "pos": [13.2, 0.0, 1.2],
                       "rot_y": 0.0, "init_pos": [13.2, 0.0, 1.2], "init_rot_y": 0.0}],
    }
    b = NativeObsBuilderV4(li)
    z0 = b.build_pair(base)[0].curiosity_state

    # 1. Grabbing fire extinguisher with NO fire -> ZERO curiosity delta!
    st_ext = json.loads(json.dumps(base))
    st_ext["players"][0]["held"] = {"name": "utensil_fire_extinguisher_01", "is_plate": False, "contents": []}
    assert np.allclose(b.build_pair(st_ext)[0].curiosity_state, z0, atol=1e-6), "Extinguisher with no fire must give 0 delta!"

    # 2. Littering raw Cucumber onto empty counter & holding raw Cucumber -> ZERO curiosity delta!
    st_lit = json.loads(json.dumps(base))
    st_lit["players"][0]["held"] = {"name": "Cucumber", "is_plate": False, "contents": []}
    st_lit["items"].append({"id": 502, "name": "Cucumber", "kind": "item", "order_node": "Cucumber",
                            "pos": [10.0, 0.6, -10.8], "is_workable": True, "work_progress": 0.0})
    assert np.allclose(b.build_pair(st_lit)[0].curiosity_state, z0, atol=1e-6), "Raw counter-littering must give 0 delta!"

    # 3. Toggling is_piloting + 0.25m tiny platform jiggle -> ZERO curiosity delta!
    st_jig = json.loads(json.dumps(base))
    st_jig["players"][0]["is_piloting"] = True
    st_jig["platforms"][0]["pos"] = [13.2, 0.0, 1.45]
    assert np.allclose(b.build_pair(st_jig)[0].curiosity_state, z0, atol=1e-6), "Terminal toggle + 0.25m jiggle must give 0 delta!"

    # 4. Putting SushiRice into hob pot -> STRONG positive delta, and small cook_progress 0.0->0.10 gives 0 extra tick!
    st_rice = json.loads(json.dumps(base))
    st_rice["items"][0]["contents"] = [{"kind": "ingredient", "name": "SushiRice"}]
    z_rice = b.build_pair(st_rice)[0].curiosity_state
    assert float(np.linalg.norm(z_rice - z0)) > 0.25
    st_rice_tick = json.loads(json.dumps(st_rice))
    st_rice_tick["items"][0]["cook_progress"] = 1.0  # 1/12 = 0.083 < 0.25 bucket
    assert np.allclose(b.build_pair(st_rice_tick)[0].curiosity_state, z_rice, atol=1e-6)
    st_rice_q1 = json.loads(json.dumps(st_rice))
    st_rice_q1["items"][0]["cook_progress"] = 3.1  # 3.1/12 = 0.258 -> hits 0.25 milestone!
    assert float(np.linalg.norm(b.build_pair(st_rice_q1)[0].curiosity_state - z_rice)) > 0.05

    # 5. Plating cooked SushiRice sets v[45] > 0!
    st_pl = json.loads(json.dumps(base))
    st_pl["items"].append({
        "id": 503, "name": "utensil_plate_01", "kind": "plate", "pos": [10.0, 0.6, -10.8],
        "contents": [{
            "kind": "CookedCompositeAssembledNode", "progress": "Cooked", "cooking_step": "Pot",
            "children": [{"kind": "ingredient", "name": "SushiRice"}],
        }],
    })
    z_pl = b.build_pair(st_pl)[0].curiosity_state
    assert z_pl[45] > 0.2, f"Cooked rice in clean plate must light up cs[45], got {z_pl[45]}"


def test_v43_curiosity_zero_burn_fire_flipbit_and_raw_dough():
    """Verify all 3 v4.3 curiosity invariants + raw Pizza Dough chopping fix."""
    li = {"scene": "s_sushi_1_4", "time_limit": 210.0, "recipes": []}
    base = {
        "round": {"score": 0, "deliveries": 0, "time_remaining": 200.0},
        "players": [
            {"pos": [6.0, 0.0, -5.0], "fwd": [1.0, 0.0, 0.0], "vel": [0.0, 0.0, 0.0], "held": None, "is_interacting": False},
            {"pos": [18.0, 0.0, -5.0], "fwd": [0.0, 0.0, -1.0], "vel": [0.0, 0.0, 0.0], "held": None, "is_interacting": False},
        ],
        "stations": [
            {"id": 10, "kind": "cooker_station", "cooker_type": "Hob", "pos": [20.4, 0.0, -10.8], "has_item": True},
            {"id": 11, "kind": "chopping_board", "pos": [10.0, 0.0, -10.8], "has_item": False},
        ],
        "items": [
            {
                "id": 500, "name": "utensil_pot_01", "kind": "utensil", "pos": [20.4, 0.6, -10.8],
                "cook_time": 12.0, "cook_progress": 12.0, "cook_step": "Pot", "is_cooked": True, "is_burning": False,
                "host_id": 10, "host_kind": "cooker_station", "on_cooker": True,
                "contents": [{"kind": "CookedCompositeAssembledNode", "progress": "Cooked", "cooking_step": "Pot",
                              "children": [{"kind": "ingredient", "name": "SushiRice"}]}],
            },
            {
                "id": 501, "name": "utensil_plate_01", "kind": "plate", "pos": [12.0, 0.6, -10.8],
                "contents": [
                    {"kind": "ingredient", "name": "Seaweed"},
                    {"kind": "CookedCompositeAssembledNode", "progress": "Cooked", "cooking_step": "Pot",
                     "children": [{"kind": "ingredient", "name": "SushiRice"}]},
                ],
            },
        ],
        "orders": [], "fires": [], "sinks": [], "platforms": [],
    }
    b = NativeObsBuilderV4(li)
    z_cooked = b.build_pair(base)[0].curiosity_state
    assert np.all(z_cooked[:6] == 0.0), f"Reversible flip bits v[0..5] must be strictly 0, got {z_cooked[:6]}"
    assert z_cooked[33] > 0.0 and z_cooked[35] > 0.0

    # 1. Overcooking 100% -> 150% -> 195% MUST produce ZERO additional curiosity!
    for cp in (15.0, 18.0, 23.4):
        st_oc = json.loads(json.dumps(base))
        st_oc["items"][0]["cook_progress"] = cp
        assert np.allclose(b.build_pair(st_oc)[0].curiosity_state, z_cooked, atol=1e-6), \
            f"Overcooking at cp={cp} leaked extra curiosity!"

    # 2. Burnt pot (even with Unity is_cooked=True!) MUST drop cooking dims to 0 & NOT score v[35]/v[42]!
    st_burnt = json.loads(json.dumps(base))
    st_burnt["items"][0]["cook_progress"] = 24.5
    st_burnt["items"][0]["is_cooked"] = True
    st_burnt["items"][0]["is_burning"] = True
    st_burnt["items"][0]["host_on_fire"] = True
    st_burnt["fires"] = [{"id": 10, "pos": [20.4, 0.0, -10.8], "intensity": 1.0}]
    z_burnt = b.build_pair(st_burnt)[0].curiosity_state
    assert z_burnt[32] == 0.0 and z_burnt[33] == 0.0 and z_burnt[35] == 0.0 and z_burnt[42] == 0.0
    assert float(z_burnt[14:22].sum()) == 0.0

    # 3. Spreading fire (1 -> 20 fires) + grabbing extinguisher + grabbing plated dish + toggling is_interacting = ZERO delta!
    st_chaos = json.loads(json.dumps(st_burnt))
    st_chaos["fires"] = [{"id": 1000 + k, "pos": [float(k), 0.0, 0.0], "intensity": 1.0} for k in range(20)]
    st_chaos["players"][0]["held"] = {
        "id": 501, "name": "utensil_plate_01", "is_plate": True, "contents": base["items"][1]["contents"],
    }
    st_chaos["players"][1]["held"] = {
        "id": 509, "name": "utensil_fire_extinguisher_01", "is_extinguisher": True, "contents": [],
    }
    st_chaos["players"][0]["is_interacting"] = True
    z_chaos = b.build_pair(st_chaos)[0].curiosity_state
    assert np.allclose(z_chaos, z_burnt, atol=1e-6), f"Fire spread / flip-bits leaked novelty: diff={z_chaos - z_burnt}"

    # 4. Raw Pizza Dough (both is_workable=True AND is_cookable_prep=True) MUST score chopping progress!
    st_dough = json.loads(json.dumps(base))
    st_dough["items"].append({
        "id": 600, "name": "Dough", "kind": "carryable", "order_node": "Dough",
        "is_workable": True, "is_cookable_prep": True, "work_progress": 0.5,
        "pos": [10.0, 0.6, -10.8], "host_id": 11, "host_kind": "chopping_board",
    })
    z_dough = b.build_pair(st_dough)[0].curiosity_state
    assert z_dough[30] > 0.0 and z_dough[31] > 0.0, "Raw Dough must count as workable on chopping board!"


def test_v43_mask_audit_exact_csharp_fire_piloting_serving_3d_pinning():
    """Verify every audited mask-formation invariant: fire cap/dedup, C# p_int/p_wrk/p_thr,
    serving/cooker/bin/prep legality, piloting mode, host_kind exactness, 3D counters & pinning.
    """
    li = {"scene": "s_sushi_1_4", "time_limit": 210.0, "recipes": []}
    b = NativeObsBuilderV4(li)

    # A. 25 active fires -> capped to MAX_FIRES=8, items preserved, fire exclusively owns WRK (no duplicate on station/pot!)
    st_fire = {
        "round": {"score": 0, "deliveries": 0, "time_remaining": 190.0},
        "players": [
            {"pos": [0.0, 0.0, 0.0], "fwd": [1.0, 0.0, 0.0], "vel": [0.0, 0.0, 0.0],
             "held": {"id": 999, "name": "utensil_fire_extinguisher_01", "is_extinguisher": True, "contents": []}},
            {"pos": [5.0, 0.0, 0.0], "fwd": [0.0, 0.0, -1.0], "vel": [0.0, 0.0, 0.0], "held": None},
        ],
        "stations": [
            {"id": 10, "kind": "cooker_station", "cooker_type": "Hob", "pos": [1.0, 0.0, 0.0], "has_item": True, "on_fire": True},
            {"id": 11, "kind": "counter", "pos": [2.0, 0.0, 0.0], "has_item": False},
        ],
        "items": [
            {"id": 500, "name": "utensil_pot_01", "kind": "utensil", "pos": [1.0, 0.6, 0.0],
             "host_id": 10, "host_kind": "cooker_station", "on_cooker": True, "host_on_fire": True, "contents": []},
        ],
        "fires": [{"id": 10, "pos": [1.0, 0.0, 0.0], "intensity": 1.0}] + [
            {"id": 2000 + k, "pos": [float(k + 3), 0.0, 0.0], "intensity": 1.0} for k in range(24)
        ],
        "orders": [], "sinks": [], "platforms": [],
    }
    o_f0 = b.build_pair(st_fire)[0]
    n_fire_toks = int(np.sum(o_f0.entities[: int(o_f0.entity_mask.sum()), ENT_KIND_TO_IDX["fire"]] > 0.5))
    assert n_fire_toks == MAX_FIRES, f"Fires must be capped at {MAX_FIRES}, got {n_fire_toks}"
    pot_idx = int(np.where(o_f0.entity_ids == 500)[0][0])
    assert o_f0.entities[pot_idx, 59] > 0.5, "Pot on burning hob must have fire indicator ent[59]>0"
    assert not np.any(o_f0.action_mask[pot_idx * 3 : pot_idx * 3 + 3]), "Pot on burning hob must have 0 legal actions!"
    # Station id=10 appears as BOTH Tier-0 fire (WRK=True) and Tier-1B cooker_station (all False -> zero duplicate WRK!)
    slots_10 = np.where(o_f0.entity_ids == 10)[0]
    assert len(slots_10) == 2
    wrk_flags = [bool(o_f0.action_mask[int(s) * 3 + 1]) for s in slots_10]
    assert wrk_flags.count(True) == 1, f"Fire id=10 must have exactly 1 WRK action (Tier-0 only), got {wrk_flags}"

    # B. Serving/Bin/Cooker/host_kind/PreparationContainer offline physics + exact C# bitmasks
    st_mask = {
        "round": {"score": 0, "deliveries": 0, "time_remaining": 190.0},
        "players": [
            {"pos": [0.0, 0.0, 0.0], "fwd": [1.0, 0.0, 0.0], "vel": [0.0, 0.0, 0.0],
             "held": {"id": 701, "name": "utensil_plate_01", "kind": "plate", "is_plate": True, "contents": []}},
            {"pos": [0.0, 0.0, 2.0], "fwd": [1.0, 0.0, 0.0], "vel": [0.0, 0.0, 0.0],
             "held": {"id": 702, "name": "DirtyPlateStack", "kind": "dirty_plate_stack", "is_dirty_stack": True, "contents": []}},
        ],
        "stations": [
            {"id": 20, "kind": "serving", "pos": [2.0, 0.0, 0.0], "has_item": False},
            {"id": 21, "kind": "bin", "pos": [3.0, 0.0, 0.0], "has_item": False},
            {"id": 22, "kind": "cooker_station", "cooker_type": "Hob", "pos": [4.0, 0.0, 0.0], "has_item": False},
            {"id": 23, "kind": "chopping_board", "pos": [5.0, 0.0, 0.0], "has_item": False},
            {"id": 24, "kind": "counter", "pos": [6.0, 0.0, 0.0], "has_item": False, "p_int": 2, "p_wrk": 0, "p_thr": 0},
        ],
        "items": [
            # Floor fish right next to chopping board (host_kind='floor') -> must NOT get WRK=True!
            {"id": 801, "name": "SushiFish", "kind": "carryable", "order_node": "SushiFish",
             "is_workable": True, "work_progress": 0.0, "pos": [5.2, 0.1, 0.2], "host_id": 0, "host_kind": "floor"},
        ],
        "orders": [], "fires": [], "sinks": [], "platforms": [],
    }
    o0, o1 = b.build_pair(st_mask)
    s_serv = int(np.where(o0.entity_ids == 20)[0][0])
    s_bin = int(np.where(o0.entity_ids == 21)[0][0])
    s_hob = int(np.where(o0.entity_ids == 22)[0][0])
    s_cnt = int(np.where(o0.entity_ids == 24)[0][0])
    assert not o0.action_mask[s_serv * 3 + 0], "Empty plate MUST NOT be servable!"
    assert not o0.action_mask[s_bin * 3 + 0], "Empty plate into bin is a no-op -> must be masked!"
    assert not o0.action_mask[s_hob * 3 + 0], "Plate onto empty Hob must be masked!"
    # Exact C# p_int=2 (bit 0=0 for chef 0, bit 1=1 for chef 1)
    assert not o0.action_mask[s_cnt * 3 + 0]
    s_cnt1 = int(np.where(o1.entity_ids == 24)[0][0])
    assert o1.action_mask[s_cnt1 * 3 + 0]
    assert o1.globals_vec[30] == 0.0, "DirtyPlateStack must NOT set g[30]=1.0!"

    # Empty-handed chef checking floor fish near chopping board -> WRK must be False!
    st_floor_fish = json.loads(json.dumps(st_mask))
    st_floor_fish["players"][0]["held"] = None
    o_ff = b.build_pair(st_floor_fish)[0]
    f_idx = int(np.where(o_ff.entity_ids == 801)[0][0])
    assert o_ff.action_mask[f_idx * 3 + 0] and (not o_ff.action_mask[f_idx * 3 + 1]), \
        "Floor fish next to chopping board must NOT allow WORK!"

    # Filled PreparationContainer (Tortilla with Rice) must NOT allow THROW_AT!
    st_prep = json.loads(json.dumps(st_mask))
    st_prep["players"][0]["held"] = {
        "id": 703, "name": "Tortilla", "is_prep_container": True, "is_throwable": True,
        "contents": [{"kind": "ingredient", "name": "SushiRice"}],
    }
    o_prep = b.build_pair(st_prep)[0]
    assert not np.any(o_prep.action_mask[2 : MAX_ENT * 3 : 3]), "Filled PreparationContainer cannot be thrown!"

    # C. Piloting mode (`is_piloting=True`) -> ONLY 1 exit terminal INTERACT + 9 escape actions!
    st_pilot = {
        "round": {"score": 0, "deliveries": 0, "time_remaining": 190.0},
        "players": [
            {"pos": [3.6, 0.0, 9.6], "fwd": [0.0, 0.0, -1.0], "vel": [0.0, 0.0, 0.0], "held": None, "is_piloting": True},
            {"pos": [16.0, 0.0, 1.0], "fwd": [0.0, 0.0, -1.0], "vel": [0.0, 0.0, 0.0], "held": None, "is_piloting": False},
        ],
        "stations": [
            {"id": 901, "kind": "switch_portal", "pos": [3.6, 0.0, 9.6], "is_terminal": True, "has_item": False},
            {"id": 902, "kind": "crate", "pos": [1.0, 0.0, 1.0], "spawns": "SushiFish", "has_item": False},
            {"id": 903, "kind": "counter", "pos": [2.0, 0.0, 1.0], "has_item": False},
        ],
        "items": [], "orders": [], "fires": [], "sinks": [], "platforms": [],
    }
    o_p = b.build_pair(st_pilot)[0]
    n_ent_legal = int(o_p.action_mask[: MAX_ENT * 3].sum())
    t_slot = int(np.where(o_p.entity_ids == 901)[0][0])
    assert n_ent_legal == 1 and bool(o_p.action_mask[t_slot * 3 + 0]), \
        f"Piloting mode must expose exactly 1 exit action (terminal), got {n_ent_legal}"
    assert o_p.action_mask[MAX_ENT * 3 :].all(), "All 9 escape actions must remain legal while piloting!"

    # D. 3D floor-aware counters + commitment pinning + throw-only extra counters
    st_3d = {
        "round": {"score": 0, "deliveries": 0, "time_remaining": 190.0},
        "players": [
            {"pos": [0.0, 0.0, 0.0], "fwd": [1.0, 0.0, 0.0], "vel": [0.0, 0.0, 0.0],
             "held": {"id": 710, "name": "SushiFish", "is_throwable": True, "contents": []}},
            {"pos": [10.0, 0.0, 0.0], "fwd": [0.0, 0.0, -1.0], "vel": [0.0, 0.0, 0.0], "held": None},
        ],
        "stations": (
            [{"id": 300 + k, "kind": "counter", "pos": [0.5 + 0.2 * k, 0.0, 0.0], "has_item": False} for k in range(6)]
            + [{"id": 400, "kind": "counter", "pos": [0.1, 4.0, 0.1], "has_item": False}]   # Different floor!
            + [{"id": 401, "kind": "counter", "pos": [3.5, 0.0, 0.0], "has_item": False}]   # Mid-range throw-only!
            + [{"id": 402, "kind": "counter", "pos": [20.0, 0.0, 0.0], "has_item": False}]  # Far pinned counter!
        ),
        "items": [], "orders": [], "fires": [], "sinks": [], "platforms": [],
    }
    o_3d = b.build_pair(st_3d, pinned_ids=(402, 0))[0]
    present = set(int(x) for x in o_3d.entity_ids if int(x) != 0)
    assert 400 not in present, "Upper-floor counter (dy=4.0) must NOT beat same-floor counters!"
    assert 402 in present, "Pinned committed counter 402 must NEVER be evicted!"
    thr_slot = int(np.where(o_3d.entity_ids == 401)[0][0])
    assert (not o_3d.action_mask[thr_slot * 3 + 0]) and bool(o_3d.action_mask[thr_slot * 3 + 2]), \
        "Mid-range extra throw counter must be THROW-ONLY (can_int=False, can_thr=True)!"


def test_v43_amp_fp16_bf16_safety_and_entropy_guard_and_dup_commit():
    """Verify fp16/bf16 attention & Categorical safety, 0-delivery entropy guard, and dup-id commitment."""
    from oc2_rl.real_native.native_env import apply_chef_commitment_mask
    from oc2_rl.real_native.native_obs import NativeObsV4

    agent = NativeRealMAPPOAgent(d_model=64, n_heads=4, actor_layers=1, critic_d_model=64, critic_layers=1, hidden_dim=64)
    ego = torch.randn(2, EGO_GRID_C, EGO_GRID_SZ, EGO_GRID_SZ)
    ent = torch.randn(2, MAX_ENT, D_ENT)
    em = torch.zeros(2, MAX_ENT, dtype=torch.bool)
    em[:, :10] = True
    gv = torch.randn(2, D_GLOB)
    am = torch.zeros(2, MAX_ACTIONS, dtype=torch.bool)
    am[:, MAX_ENT * 3 :] = True
    h0 = torch.zeros(1, 2, 64)

    # bfloat16 autocast must run cleanly with exact fp32 logp
    with torch.no_grad(), torch.amp.autocast("cpu", dtype=torch.bfloat16, enabled=True):
        acts, logp, ve, vi, h1 = agent.act(ego, ent, em, gv, am, h0)
    assert logp.dtype == torch.float32
    assert torch.isfinite(logp).all() and torch.isfinite(ve).all() and torch.isfinite(vi).all()

    # Zero-delivery entropy guard
    plr = RealCampaignPLR(tiers=[["s_sushi_1_4"]], start_unlocked_tiers=1, seed=0)
    assert abs(compute_guarded_ent_coef(0.015, 0.004, progress=0.8, plr=plr) - 0.015) < 1e-6
    for _ in range(10):
        plr.record_episode("s_sushi_1_4", 0.0)
    assert abs(compute_guarded_ent_coef(0.015, 0.004, progress=0.8, plr=plr) - 0.015) < 1e-6
    for _ in range(25):
        plr.record_episode("s_sushi_1_4", 160.0)
    ec_post = compute_guarded_ent_coef(0.015, 0.004, progress=0.8, plr=plr)
    assert ec_post < 0.007, f"Entropy coef should decay once frontier EMA > 0, got {ec_post}"

    # Duplicate entity_id in commitment mask: slot 0 has mask=False, slot 1 has mask=True -> MUST lock slot 1!
    eids = np.zeros(MAX_ENT, dtype=np.int64)
    eids[2] = 77
    eids[5] = 77
    am_dup = np.zeros(MAX_ACTIONS, dtype=bool)
    am_dup[5 * 3 + 1] = True
    dummy_obs = NativeObsV4(
        np.zeros((EGO_GRID_C, EGO_GRID_SZ, EGO_GRID_SZ), dtype=np.float32),
        np.zeros((MAX_ENT, D_ENT), dtype=np.float32),
        np.ones(MAX_ENT, dtype=bool),
        eids,
        np.zeros(D_GLOB, dtype=np.float32),
        am_dup,
        np.zeros(NATIVE_CURIOSITY_DIM, dtype=np.float32),
    )
    assert apply_chef_commitment_mask(dummy_obs, OP_WORK, 77, "working", 0.5, 0.0) is True
    assert bool(dummy_obs.action_mask[5 * 3 + 1]) and int(dummy_obs.action_mask.sum()) == 1


def test_v43_no_pot_to_pot_exploit_zero_revisit_ngu_and_sink_milestone():
    """Regression test for:
      1. Pouring mid-cooked rice between hob pot & held pot produces ZERO curiosity delta (while raw dead-pot remains 0).
      2. EpisodicNoveltyTracker returns exact 0.0 on any revisit within an episode (even after ring-buffer wraparound).
      3. Dishwashing curiosity: passive dirty-plate spawn gives 0 delta, loading dirty plate into sink fires v[40] > 0.
    """
    from oc2_rl.algo.curiosity import EpisodicNoveltyTracker

    li = {"scene": "s_sushi_1_4", "time_limit": 210.0, "recipes": []}
    base = {
        "round": {"score": 0, "deliveries": 0, "time_remaining": 190.0},
        "players": [
            {"pos": [19.2, 0.0, -9.6], "fwd": [1.0, 0.0, 0.0], "vel": [0.0, 0.0, 0.0], "held": None},
            {"pos": [10.0, 0.0, -5.0], "fwd": [0.0, 0.0, -1.0], "vel": [0.0, 0.0, 0.0], "held": None},
        ],
        "stations": [
            {"id": 10, "kind": "cooker_station", "cooker_type": "Hob", "pos": [20.4, 0.0, -9.6], "has_item": True},
            {"id": 11, "kind": "counter", "pos": [10.0, 0.0, -10.8], "has_item": False},
            {"id": 12, "kind": "washing", "pos": [6.0, 0.0, -7.2], "has_item": False},
        ],
        "items": [],
        "orders": [],
        "fires": [],
        "sinks": [{"id": 12, "pos": [6.0, 0.0, -7.2], "plate_count": 0, "cleaning_timer": 0.0, "clean_plate_time": 3.0}],
        "platforms": [],
    }
    b = NativeObsBuilderV4(li)

    # 1. Mid-cooked rice (cp=4.5/12.0, 37.5%) on Hob Pot A while holding empty Pot B
    st_on_hob = json.loads(json.dumps(base))
    st_on_hob["items"] = [
        {
            "id": 500, "name": "utensil_pot_01", "kind": "utensil", "pos": [20.4, 0.6, -9.6],
            "cook_time": 12.0, "cook_progress": 4.5, "cook_step": "Pot", "is_cooked": False,
            "host_id": 10, "host_kind": "cooker_station", "on_cooker": True,
            "contents": [{"kind": "ingredient", "name": "SushiRice"}],
        },
        {
            "id": 501, "name": "utensil_pot_01 (1)", "kind": "utensil", "pos": [19.2, 0.6, -9.6],
            "cook_time": 12.0, "cook_progress": 0.0, "cook_step": "Pot", "is_cooked": False,
            "is_held": True, "host_id": 0, "host_kind": "held", "on_cooker": False,
            "contents": [],
        },
    ]
    z_on_hob = b.build_pair(st_on_hob)[0].curiosity_state

    # Pour mid-cooked rice from Hob Pot A into held Pot B (on_cooker=False, cp=4.5 preserved by Unity!)
    st_in_hand = json.loads(json.dumps(base))
    st_in_hand["items"] = [
        {
            "id": 500, "name": "utensil_pot_01", "kind": "utensil", "pos": [20.4, 0.6, -9.6],
            "cook_time": 12.0, "cook_progress": 0.0, "cook_step": "Pot", "is_cooked": False,
            "host_id": 10, "host_kind": "cooker_station", "on_cooker": True,
            "contents": [],
        },
        {
            "id": 501, "name": "utensil_pot_01 (1)", "kind": "utensil", "pos": [19.2, 0.6, -9.6],
            "cook_time": 12.0, "cook_progress": 4.5, "cook_step": "Pot", "is_cooked": False,
            "is_held": True, "host_id": 0, "host_kind": "held", "on_cooker": False,
            "contents": [{"kind": "ingredient", "name": "SushiRice"}],
        },
    ]
    z_in_hand = b.build_pair(st_in_hand)[0].curiosity_state
    assert np.allclose(z_on_hob, z_in_hand, atol=1e-6), \
        f"Pot-to-pot mid-cook transfer must produce ZERO curiosity delta, got diff={z_in_hand - z_on_hob}"

    # B17 invariant still holds: raw unstarted rice (cp=0.0) in off-cooker dead pot scores strictly 0!
    st_dead_raw = json.loads(json.dumps(base))
    st_dead_raw["items"] = [
        {
            "id": 501, "name": "utensil_pot_01", "kind": "utensil", "pos": [10.0, 0.6, -10.8],
            "cook_time": 12.0, "cook_progress": 0.0, "cook_step": "Pot", "is_cooked": False,
            "host_id": 11, "host_kind": "counter", "on_cooker": False,
            "contents": [{"kind": "ingredient", "name": "SushiRice"}],
        },
    ]
    z_dead_raw = b.build_pair(st_dead_raw)[0].curiosity_state
    assert z_dead_raw[32] == 0.0 and float(z_dead_raw[14:22].sum()) == 0.0

    # 2. EpisodicNoveltyTracker: exact revisits ALWAYS return 0.0 (even in A<->B loops & after capacity wraparound!)
    ep = EpisodicNoveltyTracker(num_envs=2, state_dim=8, capacity=8, k=3)
    za = np.zeros(8, dtype=np.float32)
    zb = np.array([0.25, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    assert ep.score_and_add_one(0, za) > 0.0  # seed step-0
    assert ep.score_and_add_one(0, zb) > 0.0  # first visit to zb
    for _ in range(20):
        assert ep.score_and_add_one(0, za) == 0.0
        assert ep.score_and_add_one(0, zb) == 0.0
    # Push 12 distinct states to overflow capacity=8 ring buffer -> za/zb MUST STILL return 0.0!
    for k in range(1, 13):
        zk = np.array([0.0, float(k) * 0.25, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
        assert ep.score_and_add_one(0, zk) > 0.0
    assert ep.score_and_add_one(0, za) == 0.0
    assert ep.score_and_add_one(0, zb) == 0.0
    # After reset_env, za/zb are novel again in the next episode
    ep.reset_env(0)
    assert ep.score_and_add_one(0, za) > 0.0
    assert ep.score_and_add_one(0, zb) > 0.0

    # 3. Dishwashing curiosity: passive dirty plate spawn outside sink gives 0 delta; loading sink lights up v[40]!
    z_empty = b.build_pair(base)[0].curiosity_state
    st_dirty_return = json.loads(json.dumps(base))
    st_dirty_return["items"] = [
        {"id": 601, "name": "DirtyPlateStack", "kind": "dirty_plate_stack", "is_dirty_stack": True,
         "plate_count": 1, "pos": [13.2, 0.6, -12.0]},
    ]
    z_dirty_ret = b.build_pair(st_dirty_return)[0].curiosity_state
    assert np.allclose(z_dirty_ret, z_empty, atol=1e-6), "Passive dirty plate return must not cause curiosity noise!"

    st_in_sink = json.loads(json.dumps(base))
    st_in_sink["sinks"][0]["plate_count"] = 1
    z_in_sink = b.build_pair(st_in_sink)[0].curiosity_state
    assert z_in_sink[40] > 0.1 and float(np.linalg.norm(z_in_sink - z_dirty_ret)) > 0.1, \
        "Loading dirty plate into sink must produce positive curiosity milestone!"





def test_v44_plr_unlock_requires_ice_breaking_not_mean_outlier():
    """One ~350-point scene + frozen zeros must NOT unlock the next tier (v4.3 premature-unlock regression)."""
    plr = RealCampaignPLR(start_unlocked_tiers=1, seed=3)
    t0 = REAL_CAMPAIGN_TIERS[0]
    for _ in range(20):
        plr.record_episode(t0[0], 350.0, 13)          # 1-1 mastered
        plr.record_episode(t0[1], 120.0, 2)           # 1-2 learning
        for sc in t0[2:]:
            plr.record_episode(sc, 0.0, 0)            # 4 scenes with zero deliveries
    assert plr.tier_mean_ema(0) > 40.0, "precondition: mean score EMA exceeds old unlock threshold"
    assert plr.unlocked_tiers == 1, "Mean-score outlier must not unlock Tier 1 anymore"
    # Learnability: a 50%-success scene outranks both the 0%-success and the mastered scene.
    for _ in range(30):
        plr.record_episode(t0[2], 10.0 if _ % 2 == 0 else -40.0, 1 if _ % 2 == 0 else 0)
    pmap = dict(zip(*plr.sampling_distribution()))
    assert pmap[t0[2]] > pmap[t0[3]] > 0.0 and pmap[t0[2]] > pmap[t0[0]]
    # >= 80% of the frontier broken ice -> unlock.
    for _ in range(40):
        for sc in t0:
            plr.record_episode(sc, 30.0, 2)
    assert plr.unlocked_tiers == 2
    # Resume can re-lock to the start tier; old checkpoints without delivery stats stay locked.
    st = plr.state_dict()
    st_old = {k: v for k, v in st.items() if k not in ("deliv_ema", "succ_ema", "deliv_visits")}
    p2 = RealCampaignPLR(start_unlocked_tiers=1, seed=3)
    p2.load_state_dict(st_old, reset_unlocked=True)
    assert p2.unlocked_tiers == 1
    p3 = RealCampaignPLR(start_unlocked_tiers=1, seed=3)
    p3.load_state_dict(st, reset_unlocked=True)
    assert p3.unlocked_tiers == 2


def test_v44_incap_chef_wait_only_and_stall_cooldown_mask():
    from oc2_rl.real_native.native_env import apply_stall_cooldown_mask

    li = {"scene": "s_mine_5_3", "time_limit": 210.0, "recipes": []}
    st = {
        "round": {"score": 0, "deliveries": 0, "time_remaining": 190.0},
        "players": [
            {"pos": [15.5, -40.0, -9.3], "fwd": [1.0, 0.0, 0.0], "vel": [0.0, -90.0, 0.0], "held": None, "incap": True},
            {"pos": [8.0, 0.0, -6.0], "fwd": [1.0, 0.0, 0.0], "vel": [0.0, 0.0, 0.0], "held": None, "incap": False},
        ],
        "stations": [
            {"id": 31, "kind": "chopping_board", "pos": [7.2, 0.0, -4.8], "has_item": False, "p_int": 3, "p_wrk": 0, "p_thr": 0},
            {"id": 32, "kind": "counter", "pos": [9.6, 0.0, -4.8], "has_item": False, "p_int": 3, "p_wrk": 0, "p_thr": 3},
        ],
        "items": [], "orders": [], "fires": [], "sinks": [], "platforms": [],
    }
    o0, o1 = NativeObsBuilderV4(li).build_pair(st)
    wait_idx = MAX_ENT * NUM_ENTITY_SKILLS + 0
    assert int(o0.action_mask.sum()) == 1 and bool(o0.action_mask[wait_idx]), "Falling chef must be WAIT-only"
    assert int(o1.action_mask.sum()) > 9, "Healthy chef keeps its full action set"

    s31 = int(np.where(o1.entity_ids == 31)[0][0])
    s32 = int(np.where(o1.entity_ids == 32)[0][0])
    assert o1.action_mask[s31 * 3 + 0] and o1.action_mask[s32 * 3 + 0] and o1.action_mask[s32 * 3 + 2]
    n = apply_stall_cooldown_mask(o1, {31: {OP_INTERACT}, 32: {OP_THROW_AT}})
    assert n == 2
    assert not o1.action_mask[s31 * 3 + 0], "Stalled INTERACT target must be masked"
    assert o1.action_mask[s32 * 3 + 0] and not o1.action_mask[s32 * 3 + 2], "Only the stalled THROW is masked"
    assert o1.action_mask[MAX_ENT * NUM_ENTITY_SKILLS:].all(), "Escape actions are never masked"


def test_v44_ngu_modulator_and_lambda_dt_scaling():
    from oc2_rl.algo.curiosity import RNDModule

    torch.manual_seed(0)
    rnd = RNDModule(in_dim=8, feat_dim=16)
    z = torch.randn(256, 8)
    rnd.warmup_stats(z)
    for _ in range(50):
        rnd.update_predictor(z, update_proportion=1.0)
    alpha_seen = rnd.compute_modulator(z)
    alpha_new = rnd.compute_modulator(torch.randn(64, 8) * 6.0 + 4.0)
    assert float(alpha_seen.min()) >= 1.0 - 1e-6 and float(alpha_seen.max()) <= 5.0 + 1e-6
    assert float(alpha_new.mean()) > float(alpha_seen.mean()), "Life-long novel states must be amplified"

    # lambda^(dt/dt_ref): 10 x 0.065s micro-steps carry the same trace decay as one 0.65s step.
    r = np.zeros((11, 1), dtype=np.float32)
    r[10, 0] = 1.0
    v = np.zeros_like(r)
    term = np.zeros((11, 1), dtype=bool)
    term[10, 0] = True
    z0 = np.zeros_like(term)
    fv = np.zeros_like(r)
    dt = np.full((11, 1), 0.065, dtype=np.float32)
    adv, _ = compute_gae_vec_exact(r, v, np.zeros(1, np.float32), term, z0, fv, gamma=1.0, lam=0.5, dt_used=dt, dt_ref=0.65)
    assert abs(float(adv[0, 0]) - 0.5) < 1e-4, f"lambda not dt-scaled: {adv[0, 0]}"


def test_v45_raw_move_safety_mask_d4_and_plr_step_normalization():
    """RAW_MOVE escape actions follow the C# world-frame `raw_ok` bits under every D4 symmetry;
    piloting chefs keep all 8 directions; PLR divides episode probabilities by episode length."""
    li = {"scene": "s_rapids_2_1", "time_limit": 140.0, "recipes": []}
    # Only world East (+X, bit 2) and North (+Z, bit 0) are safe.
    st = {
        "round": {"score": 0, "deliveries": 0, "time_remaining": 130.0},
        "players": [
            {"pos": [0.0, 0.0, 0.0], "fwd": [1.0, 0.0, 0.0], "vel": [0.0, 0.0, 0.0], "held": None, "raw_ok": 0b00000101},
            {"pos": [3.0, 0.0, 0.0], "fwd": [1.0, 0.0, 0.0], "vel": [0.0, 0.0, 0.0], "held": None, "raw_ok": 0b00000101, "is_piloting": True},
        ],
        "stations": [], "items": [], "orders": [], "fires": [], "sinks": [], "platforms": [],
    }
    b = NativeObsBuilderV4(li)
    base = MAX_ENT * NUM_ENTITY_SKILLS
    for sym in range(8):
        o0, o1 = b.build_pair(st, sym_id=sym)
        assert o0.action_mask[base + 0], "WAIT always legal"
        legal_world = set()
        for esc in range(1, 9):
            if o0.action_mask[base + esc]:
                op, _, wx, wz = decode_skill_action(base + esc, o0.entity_ids, sym)
                assert op == OP_RAW_MOVE
                legal_world.add((round(wx, 3), round(wz, 3)))
        assert legal_world == {(0.0, 1.0), (1.0, 0.0)}, f"sym={sym}: {legal_world}"
        assert o1.action_mask[base:].all(), "Piloting chef keeps all escape directions"

    plr = RealCampaignPLR(tiers=[["a", "b"]], start_unlocked_tiers=1, seed=0)
    for _ in range(20):
        plr.record_episode("a", -100.0, 0, steps=600)   # stalling scene: 600 macro steps / episode
        plr.record_episode("b", -100.0, 0, steps=300)
    pmap = dict(zip(*plr.sampling_distribution()))
    assert abs(pmap["a"] * 600 - pmap["b"] * 300) / (pmap["b"] * 300) < 0.15, f"step shares not equalized: {pmap}"


def test_v46_teammate_throw_dynamic_shuttle_and_cross_gap_throw_counters():
    """Verify v4.6 obs invariants:
      1. Teammate exposes real Unity id and THROW_AT legality gated by C# `mate_thr` (never INT/WRK).
      2. Dynamic docked shuttle counters (`is_dyn=True`, `p_int` set) survive Tier-3 eviction by nearby static counters.
      3. Cross-island throwable counters (`p_thr` set, `p_int=0`) >4.6m from chef's current pos appear as THROW-ONLY.
    """
    li = {"scene": "s_rapids_2_1", "time_limit": 140.0, "recipes": []}
    # 8 nearby static empty counters (d=1..3m) + 2 far dynamic docked shuttle counters (d=10m)
    # + 2 cross-river throw-only counters (d=9m, p_int=0, p_thr=1).
    stations = [
        {"id": 100 + k, "kind": "counter", "pos": [1.0 + 0.3 * k, 0.0, 0.0], "has_item": False, "p_int": 1, "p_wrk": 0, "p_thr": 1}
        for k in range(8)
    ] + [
        {"id": 201, "kind": "counter", "pos": [0.0, 0.0, -10.0], "has_item": False, "is_dyn": True, "p_int": 1, "p_wrk": 0, "p_thr": 0},
        {"id": 202, "kind": "counter", "pos": [1.2, 0.0, -10.0], "has_item": False, "is_dyn": True, "p_int": 1, "p_wrk": 0, "p_thr": 0},
        {"id": 301, "kind": "counter", "pos": [0.0, 0.0, 9.0], "has_item": False, "p_int": 0, "p_wrk": 0, "p_thr": 1},
        {"id": 302, "kind": "counter", "pos": [1.2, 0.0, 9.0], "has_item": False, "p_int": 0, "p_wrk": 0, "p_thr": 1},
    ]
    st = {
        "round": {"score": 0, "deliveries": 0, "time_remaining": 130.0},
        "mate_thr": [1, 0],
        "players": [
            {
                "id": 9001, "pos": [0.0, 0.0, 0.0], "fwd": [0.0, 0.0, 1.0], "vel": [0.0, 0.0, 0.0],
                "held": {"id": 501, "name": "NuggetChicken", "kind": "carryable", "is_throwable": True},
            },
            {
                "id": 9002, "pos": [0.0, 0.0, 8.5], "fwd": [0.0, 0.0, -1.0], "vel": [0.0, 0.0, 0.0],
                "held": None,
            },
        ],
        "stations": stations, "items": [], "orders": [], "fires": [], "sinks": [], "platforms": [],
    }
    o0, o1 = NativeObsBuilderV4(li).build_pair(st)

    # 1. Teammate THROW_AT legality
    assert o0.entity_ids[0] == 0, "self token must stay uid=0"
    assert o0.entity_ids[1] == 9002, "teammate token must carry real Unity id"
    assert not o0.action_mask[1 * 3 + 0] and not o0.action_mask[1 * 3 + 1]
    assert o0.action_mask[1 * 3 + 2], "mate_thr[0]=1 must enable THROW_AT(teammate)"
    assert decode_skill_action(1 * 3 + 2, o0.entity_ids, 0) == (OP_THROW_AT, 9002, 0.0, 0.0)
    assert not o1.action_mask[1 * 3 + 2], "mate_thr[1]=0 must keep THROW_AT(teammate) masked"

    # 2. Dynamic shuttle counters (201, 202) preserved despite 8 closer static counters!
    emitted_ids = set(int(x) for x in o0.entity_ids[o0.entity_mask] if x != 0)
    assert 201 in emitted_ids and 202 in emitted_ids, f"Dynamic shuttle counters evicted: {emitted_ids}"
    t201 = int(np.where(o0.entity_ids == 201)[0][0])
    assert o0.action_mask[t201 * 3 + 0], "Docked dynamic shuttle counter must have INTERACT legal"

    # 3. Cross-river throw-only counters (301, 302) at d=9.0m emitted as THROW-ONLY!
    assert 301 in emitted_ids and 302 in emitted_ids, f"Cross-river throw counters missing: {emitted_ids}"
    t301 = int(np.where(o0.entity_ids == 301)[0][0])
    assert not o0.action_mask[t301 * 3 + 0] and not o0.action_mask[t301 * 3 + 1] and o0.action_mask[t301 * 3 + 2]
    # Total empty counters strictly respects MAX_EMPTY_COUNTERS + MAX_THROW_COUNTERS!
    n_cnt = int(np.sum(o0.entities[o0.entity_mask, ENT_KIND_TO_IDX["counter"]] > 0.5))
    assert n_cnt <= MAX_EMPTY_COUNTERS + MAX_THROW_COUNTERS


def test_v46_lipschitz_stability_softcap_and_adamw_param_groups():
    """Verify QK-Norm + post-GRU LN + tanh logit soft-cap + AdamW split prevent KL/logit explosions."""
    from oc2_rl.real_native.train_native_real import build_ppo_optimizer, set_ppo_lr

    torch.manual_seed(7)
    agent = NativeRealMAPPOAgent(
        d_model=64, n_heads=4, actor_layers=2, critic_d_model=64, critic_layers=2, hidden_dim=64, logit_softcap=15.0
    )
    B, L = 4, 16
    ego = torch.randn(B, L, EGO_GRID_C, EGO_GRID_SZ, EGO_GRID_SZ) * 20.0
    ent = torch.randn(B, L, MAX_ENT, D_ENT) * 50.0
    em = torch.zeros(B, L, MAX_ENT, dtype=torch.bool)
    em[:, :, :16] = True
    gv = torch.randn(B, L, D_GLOB) * 20.0
    h0 = torch.zeros(1, B, 64)

    # 1. Even under 20x-50x extreme inputs & artificially inflated weights, logits stay strictly within (-15, 15)!
    with torch.no_grad():
        agent.actor.skill_queries.weight.mul_(50.0)
        agent.actor.ent_keys.weight.mul_(50.0)
        agent.actor.escape_head.weight.mul_(50.0)
        logits, _, _ = agent.actor.forward_seq(ego, ent, em, gv, h0)
    assert torch.isfinite(logits).all()
    assert float(logits.abs().max()) <= 15.0 + 1e-5, f"Logit soft-cap violated: {logits.abs().max()}"

    # 2. Fresh network 1-step AdamW update has tightly bounded approx_kl (no 100k KL spikes)!
    agent2 = NativeRealMAPPOAgent(
        d_model=64, n_heads=4, actor_layers=2, critic_d_model=64, critic_layers=2, hidden_dim=64, logit_softcap=15.0
    )
    opt = build_ppo_optimizer(agent2, lr_actor=2.5e-4, lr_critic=4e-4, weight_decay=1e-4)
    assert isinstance(opt, torch.optim.AdamW)
    assert len(opt.param_groups) == 4
    wds = {(g["role"], g["weight_decay"]) for g in opt.param_groups}
    assert wds == {("actor", 1e-4), ("actor", 0.0), ("critic", 1e-4), ("critic", 0.0)}
    # PopArt value heads must NOT receive weight decay!
    popart_ids = {id(p) for p in agent2.critic.v_ext_head.parameters()} | {id(p) for p in agent2.critic.v_int_head.parameters()}
    for g in opt.param_groups:
        if g["weight_decay"] > 0:
            assert all(id(p) not in popart_ids for p in g["params"]), "PopArt head must not have weight decay!"
    set_ppo_lr(opt, 2.5e-4, 4e-4, 0.5)
    for g in opt.param_groups:
        expected = 1.25e-4 if g["role"] == "actor" else 2.0e-4
        assert abs(g["lr"] - expected) < 1e-9

    am = torch.zeros(B, L, MAX_ACTIONS, dtype=torch.bool)
    am[:, :, :48] = True
    am[:, :, MAX_ENT * 3 :] = True
    ego_n = torch.randn(B, L, EGO_GRID_C, EGO_GRID_SZ, EGO_GRID_SZ)
    ent_n = torch.randn(B, L, MAX_ENT, D_ENT)
    gv_n = torch.randn(B, L, D_GLOB)
    with torch.no_grad():
        lg0, _, _ = agent2.actor.forward_seq(ego_n, ent_n, em, gv_n, h0)
        d0 = torch.distributions.Categorical(logits=lg0.float().masked_fill(~am, -1e9))
        act = d0.sample()
        lp0 = d0.log_prob(act)
    lg1, _, _ = agent2.actor.forward_seq(ego_n, ent_n, em, gv_n, h0)
    lp1 = torch.distributions.Categorical(logits=lg1.float().masked_fill(~am, -1e9)).log_prob(act)
    loss = -(lp1 * torch.randn_like(lp1)).mean()
    opt.zero_grad()
    loss.backward()
    nn.utils.clip_grad_norm_(agent2.parameters(), 0.5)
    opt.step()
    with torch.no_grad():
        lg2, _, _ = agent2.actor.forward_seq(ego_n, ent_n, em, gv_n, h0)
        lp2 = torch.distributions.Categorical(logits=lg2.float().masked_fill(~am, -1e9)).log_prob(act)
        lr_t = (lp2 - lp0).clamp(-20.0, 20.0)
        approx_kl = float(((torch.exp(lr_t) - 1.0) - lr_t).mean())
    assert approx_kl < 0.05, f"1-step approx_kl too large: {approx_kl}"


def test_v46_chopped_bun_no_curiosity_exploit_and_always_visible_shuttle_and_plr_holdout():
    """Regression tests for 3 bugs diagnosed in Tier-1/Tier-2 training:
      1. Raw Unity prefab `ChoppedBun` (from unchoppable Bun crate) MUST NOT score chopped curiosity or ent[55/58]!
      2. Moving `is_dyn` shuttle counters (s_balloon_2_2) MUST stay visible even when undocked (`p_int=0`).
      3. Un-iced lower-tier holdouts (e.g. s_balloon_2_2 after Tier 2 unlocks) MUST stay in the PLR frontier pool.
    """
    # 1. ChoppedBun curiosity / feature regression
    li = {"scene": "s_mine_4_3", "time_limit": 240.0, "recipes": []}
    stations = [
        {"id": 10, "kind": "crate", "pos": [7.2, 0.0, 8.4], "spawns": "Bun", "choppable": False, "is_prep": True, "p_int": 3, "p_wrk": 0, "p_thr": 0},
        {"id": 11, "kind": "crate", "pos": [7.2, 0.0, 4.8], "spawns": "Meat", "choppable": True, "p_int": 3, "p_wrk": 0, "p_thr": 0},
    ]
    base_state = {
        "round": {"score": 0, "deliveries": 0, "time_remaining": 240.0},
        "players": [
            {"pos": [8.0, 0.0, 6.0], "fwd": [1.0, 0.0, 0.0], "vel": [0.0, 0.0, 0.0], "held": None},
            {"pos": [10.0, 0.0, 6.0], "fwd": [1.0, 0.0, 0.0], "vel": [0.0, 0.0, 0.0], "held": None},
        ],
        "stations": stations,
        "items": [
            {"id": 501, "name": "ChoppedBun", "kind": "carryable", "order_node": "Bun",
             "is_prep_container": True, "pos": [9.0, 0.0, 6.0], "p_int": 3, "p_wrk": 0, "p_thr": 0},
            {"id": 502, "name": "ChoppedBun", "kind": "carryable", "order_node": "Bun",
             "is_prep_container": True, "pos": [9.5, 0.0, 6.0], "p_int": 3, "p_wrk": 0, "p_thr": 0},
        ],
        "orders": [],
        "fires": [],
        "sinks": [],
        "platforms": [],
    }
    b = NativeObsBuilderV4(li)
    o_bun = b.build_pair(base_state)[0]
    assert o_bun.curiosity_state[31] == 0.0, f"Raw ChoppedBun inflated work_prog_sum: {o_bun.curiosity_state[31]}"
    assert float(o_bun.curiosity_state[6:14].sum()) == 0.0, "Raw ChoppedBun inflated chopped IngSlot!"
    bun_tok = int(np.where(o_bun.entity_ids == 501)[0][0])
    assert o_bun.entities[bun_tok, 55] == 0.0 and o_bun.entities[bun_tok, 58] == 0.0

    # Real chopped Meat MUST still score chopped curiosity & features!
    meat_state = json.loads(json.dumps(base_state))
    meat_state["items"].append({
        "id": 503, "name": "ChoppedMeat", "kind": "carryable", "order_node": "Meat",
        "pos": [10.0, 0.0, 6.0], "p_int": 3, "p_wrk": 0, "p_thr": 0,
    })
    o_meat = b.build_pair(meat_state)[0]
    assert o_meat.curiosity_state[31] > 0.0 and float(o_meat.curiosity_state[6:14].sum()) > 0.0
    meat_tok = int(np.where(o_meat.entity_ids == 503)[0][0])
    assert o_meat.entities[meat_tok, 55] == 1.0 and o_meat.entities[meat_tok, 58] == 1.0

    # 2. Moving undocked `is_dyn` shuttle counters stay visible despite 10 closer stationary counters
    sh_stations = [
        {"id": 100 + i, "kind": "counter", "pos": [20.0 + 0.3 * i, 0.0, 12.0], "has_item": False,
         "is_dyn": False, "p_int": 1, "p_wrk": 0, "p_thr": 0}
        for i in range(10)
    ] + [
        {"id": 901, "kind": "counter", "pos": [8.0, 0.0, 4.8], "has_item": False,
         "is_dyn": True, "p_int": 0, "p_wrk": 0, "p_thr": 0},
        {"id": 902, "kind": "counter", "pos": [9.2, 0.0, 4.8], "has_item": False,
         "is_dyn": True, "p_int": 0, "p_wrk": 0, "p_thr": 0},
    ]
    sh_state = {
        "round": {"score": 0, "deliveries": 0, "time_remaining": 200.0},
        "players": [
            {"pos": [20.0, 0.0, 12.0], "fwd": [0.0, 0.0, -1.0], "vel": [0.0, 0.0, 0.0], "held": None},
            {"pos": [4.0, 0.0, 10.0], "fwd": [0.0, 0.0, -1.0], "vel": [0.0, 0.0, 0.0], "held": None},
        ],
        "stations": sh_stations,
        "items": [],
        "orders": [],
        "fires": [],
        "sinks": [],
        "platforms": [],
    }
    o_sh = NativeObsBuilderV4({"scene": "s_balloon_2_2", "time_limit": 210.0, "recipes": []}).build_pair(sh_state)[0]
    eids0 = {int(x) for x in o_sh.entity_ids if int(x) != 0}
    assert 901 in eids0 and 902 in eids0, f"Undocked dynamic shuttle evicted from chef 0 obs: {eids0}"
    t901 = int(np.where(o_sh.entity_ids == 901)[0][0])
    assert not o_sh.action_mask[t901 * 3 + 0], "Undocked shuttle must remain masked (p_int=0) while visible!"

    # 3. PLR un-iced lower-tier holdout protection (s_balloon_2_2 stays in active frontier!)
    plr = RealCampaignPLR(start_unlocked_tiers=1, unlock_frac=0.8, unlock_min_deliv=1.0, seed=42)
    for sc in REAL_CAMPAIGN_TIERS[0]:
        for _ in range(15):
            plr.record_episode(sc, score=150.0, deliveries=5.0)
    assert plr.unlocked_tiers == 2
    for sc in REAL_CAMPAIGN_TIERS[1]:
        for _ in range(15):
            if sc == "s_balloon_2_2":
                plr.record_episode(sc, score=-150.0, deliveries=0.0)
            else:
                plr.record_episode(sc, score=100.0, deliveries=3.0)
    assert plr.unlocked_tiers == 3
    # Record initial Tier-2 episodes (steady-state Tier-2 training, half solved & half unsolved)
    for idx, sc in enumerate(REAL_CAMPAIGN_TIERS[2]):
        for _ in range(12):
            if idx < 5:
                plr.record_episode(sc, score=150.0, deliveries=4.0)
            else:
                plr.record_episode(sc, score=-150.0, deliveries=0.0)
    scs, probs = plr.sampling_distribution()
    pmap = dict(zip(scs, probs))
    assert pmap["s_balloon_2_2"] > 0.05, f"Un-iced Tier-1 holdout starved: p={pmap['s_balloon_2_2']:.4f}"
    # Once s_balloon_2_2 breaks the ice, it graduates out of the frontier pool
    for _ in range(20):
        plr.record_episode("s_balloon_2_2", score=150.0, deliveries=4.0)
    scs2, probs2 = plr.sampling_distribution()
    pmap2 = dict(zip(scs2, probs2))
    assert pmap2["s_balloon_2_2"] < pmap["s_balloon_2_2"], "Graduated holdout should leave frontier pool!"


def test_per_scene_confidence_gated_ent_coef():
    """Per-scene ent_coef must keep mastered review scenes smoothly annealed when a new tier unlocks,
    keep unsolved/new scenes at ent_start, and resist premature collapse from a single lucky delivery."""
    from oc2_rl.real_native.train_native_real import compute_per_traj_ent_coefs

    plr = RealCampaignPLR(
        tiers=[["s_sushi_1_1"], ["s_wizard_3_1", "s_wizard_3_2"]],
        start_unlocked_tiers=1,
        unlock_frac=0.8,
        unlock_min_deliv=1.0,
        seed=0,
    )
    # Master Tier 0 (15 episodes with deliveries) -> unlocks Tier 1
    for _ in range(15):
        plr.record_episode("s_sushi_1_1", score=200.0, deliveries=5.0)
    assert plr.unlocked_tiers == 2

    # Late in training (progress=0.8), Tier 1 just unlocked with 0% delivery:
    # - Solved review scene `s_sushi_1_1` MUST anneal to 0.012 + (0.003 - 0.012) * 0.8 = 0.0048
    # - Brand-new `s_wizard_3_1` MUST stay at full ent_start = 0.012
    ecs = compute_per_traj_ent_coefs(
        ["s_sushi_1_1", "s_wizard_3_1", "unknown_scene"],
        plr=plr,
        ent_start=0.012,
        ent_end=0.003,
        progress=0.8,
        fallback_ent_coef=0.012,
    )
    assert abs(float(ecs[0]) - 0.0048) < 1e-6, f"Solved review scene failed to anneal: {ecs[0]}"
    assert abs(float(ecs[1]) - 0.012) < 1e-6, f"Unsolved frontier scene dropped prematurely: {ecs[1]}"
    assert abs(float(ecs[2]) - 0.012) < 1e-6

    # Single lucky delivery on visit 1 of `s_wizard_3_1`: conf=0.1 -> ent_coef stays near ent_start (0.0111)
    plr.record_episode("s_wizard_3_1", score=20.0, deliveries=1.0)
    ec_lucky = plr.ent_coef("s_wizard_3_1", 0.012, 0.003, progress=0.8)
    assert abs(ec_lucky - (0.012 + (0.003 - 0.012) * 0.1)) < 1e-6, f"1-visit lucky spike collapsed ent_coef: {ec_lucky}"

    # After 12 consistent deliveries on `s_wizard_3_1`, it smoothly anneals to match progress=0.8
    for _ in range(12):
        plr.record_episode("s_wizard_3_1", score=150.0, deliveries=4.0)
    ec_solved = plr.ent_coef("s_wizard_3_1", 0.012, 0.003, progress=0.8)
    assert abs(ec_solved - 0.0048) < 1e-6, f"Consistently solved scene failed to anneal: {ec_solved}"


def test_dynamic_port_pool_skips_bound_zombie_port():
    """DynamicPortPool must detect kernel-bound ports via bind() (even with unaccepted/dead queues) and rotate."""
    import socket
    from oc2_rl.real_native.native_env import DynamicPortPool, _port_busy

    # Bind an ephemeral port without calling accept() (simulates a dead-queue zombie LISTEN socket!)
    zombie = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    zombie.bind(("127.0.0.1", 0))
    zombie.listen(1)
    zport = zombie.getsockname()[1]
    try:
        assert _port_busy(zport) is True
        pool = DynamicPortPool(port_min=zport, port_max=zport + 10)
        got = pool.acquire(preferred=zport)
        assert got != zport, f"DynamicPortPool handed out bound zombie port {zport}!"
        assert _port_busy(got) is False
    finally:
        zombie.close()


def test_hierarchical_entropy_removes_raw_move_bias():
    """Chain-rule hierarchical entropy must eliminate the +ln(8) flat-softmax subsidy on RAW_MOVE
    in BOTH normal walking and piloting states while preserving directional exploration within RAW_MOVE."""
    import math
    from oc2_rl.real_native.train_native_real import compute_hierarchical_entropy
    from oc2_rl.real_native.native_obs import MAX_ACTIONS, MAX_ENT, NUM_ENTITY_SKILLS

    raw_start = MAX_ENT * NUM_ENTITY_SKILLS + 1  # 289
    B = 4
    am = torch.zeros((B, MAX_ACTIONS), dtype=torch.bool)
    # 7 legal entity skills + WAIT (288) + all 8 RAW_MOVE (289..296)
    am[0, [0, 3, 6, 9, 12, 15, 18, raw_start - 1]] = True
    am[0, raw_start:] = True          # non-piloting, all 8 RAW_MOVE legal
    # Piloting: ONLY 1 exit terminal + WAIT (288) + all 8 RAW_MOVE (289..296)
    am[1, [0, raw_start - 1]] = True
    am[1, raw_start:] = True
    am[2, [0, 3, 6, 9, 12, 15, 18, raw_start - 1]] = True
    am[2, raw_start] = True           # non-piloting, only 1 RAW_MOVE legal -> exact match with H_flat
    am[3, [0, 3, 6, 9, 12, 15, 18, raw_start - 1]] = True
    # row 3: non-piloting, 0 RAW_MOVE legal -> exact match with H_flat, zero NaN

    # At macro-uniform equilibrium (raw_logits = -ln(8) relative to 0.0), gradient of H_hier wrt uniform shift
    # of all 8 RAW_MOVE logits MUST be 0 for BOTH normal walking AND piloting (eliminating 8:1 terminal camping!).
    base = torch.zeros((B, MAX_ACTIONS), dtype=torch.float32)
    base[0, raw_start:] = -math.log(8.0)
    base[1, raw_start:] = -math.log(8.0)
    shift = torch.zeros((B, 1), dtype=torch.float32, requires_grad=True)
    logits = base.clone()
    logits = logits + torch.cat([torch.zeros((B, raw_start)), shift.expand(B, 8)], dim=-1)
    is_pil = torch.tensor([0.0, 1.0, 0.0, 0.0], dtype=torch.float32)

    ent_bonus, ent_flat = compute_hierarchical_entropy(logits, am, is_pil)
    assert torch.isfinite(ent_bonus).all() and torch.isfinite(ent_flat).all()
    # 1-raw and 0-raw rows must match H_flat exactly
    assert torch.allclose(ent_bonus[2], ent_flat[2], atol=1e-6)
    assert torch.allclose(ent_bonus[3], ent_flat[3], atol=1e-6)

    # Non-piloting row 0: ZERO gradient on uniform shift of RAW_MOVE logits at Q = 1/(K_ent+2)!
    ent_bonus[0].backward(retain_graph=True)
    assert abs(float(shift.grad[0].item())) < 1e-5, f"Non-piloting H_hier still biased Q: grad={shift.grad[0].item()}"
    # Piloting row 1: ZERO 8:1 terminal-camping subsidy at macro-uniform (1/3 exit, 1/3 WAIT, 1/3 drive)!
    shift.grad.zero_()
    ent_bonus[1].backward()
    assert abs(float(shift.grad[1].item())) < 1e-5, f"Piloting H_hier still biased toward camping: grad={shift.grad[1].item()}"

    # Directional exploration gradient MUST still push an uneven RAW_MOVE direction back toward uniform (even while piloting)!
    lg2 = torch.zeros((1, MAX_ACTIONS), dtype=torch.float32, requires_grad=True)
    am2 = am[1:2]
    lg2_in = lg2 + torch.tensor([[0.0] * raw_start + [2.0] + [0.0] * 7], dtype=torch.float32)
    eb2, _ = compute_hierarchical_entropy(lg2_in, am2, torch.tensor([1.0]))
    eb2.sum().backward()
    g_dom = float(lg2.grad[0, raw_start].item())
    g_other = float(lg2.grad[0, raw_start + 1].item())
    assert g_dom < g_other, f"Directional exploration gradient lost: g_dom={g_dom}, g_other={g_other}"


def test_dynamic_carrier_is_dyn_and_velocity_d4_equivariant():
    """Dynamic moving stations/items must encode is_dyn and D4-equivariant velocity into entity dims
    without mutating curiosity_state (zero Noisy-TV)."""
    import copy
    import json
    from oc2_rl.real_native.native_obs import apply_d4_vec

    li_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
        "data", "levels", "s_balloon_2_2", "levelinfo.json",
    )
    with open(li_path, "r", encoding="utf-8") as f:
        li = json.load(f)
    builder = NativeObsBuilderV4(li)
    base_state = {
        "round": {"time_remaining": 180.0, "score": 0, "combo": 0, "multiplier": 1, "deliveries": 0},
        "players": [
            {"id": 10, "pos": [15.0, 0.0, 5.0], "fwd": [0.0, 0.0, -1.0], "vel": [0.0, 0.0, 0.0], "held": None, "raw_ok": 255},
            {"id": 11, "pos": [2.0, 0.0, 5.0], "fwd": [0.0, 0.0, 1.0], "vel": [0.0, 0.0, 0.0], "held": None, "raw_ok": 255},
        ],
        "stations": [
            {"id": 100, "kind": "counter", "pos": [14.0, 0.0, 5.0], "has_item": False, "p_int": 1, "p_wrk": 0, "p_thr": 0},
            {"id": 101, "kind": "counter", "pos": [12.0, 0.0, 4.8], "has_item": False, "is_dyn": True, "vel": [-2.5, 1.0], "p_int": 1, "p_wrk": 0, "p_thr": 0},
            {"id": 102, "kind": "counter", "pos": [11.0, 0.0, 4.8], "has_item": True, "is_dyn": True, "vel": [-2.5, 1.0], "p_int": 0, "p_wrk": 0, "p_thr": 0},
        ],
        "items": [
            {"id": 200, "kind": "plate", "name": "Plate", "pos": [11.0, 0.5, 4.8], "host_id": 102, "host_kind": "counter",
             "host_is_dyn": True, "host_vel": [-2.5, 1.0], "contents": [], "p_int": 1, "p_wrk": 0, "p_thr": 0},
        ],
        "orders": [],
        "fires": [],
        "sinks": [],
        "platforms": [],
    }
    static_state = copy.deepcopy(base_state)
    static_state["stations"][1].pop("is_dyn"); static_state["stations"][1].pop("vel")
    static_state["stations"][2].pop("is_dyn"); static_state["stations"][2].pop("vel")
    static_state["items"][0].pop("host_is_dyn"); static_state["items"][0].pop("host_vel")

    obs_stat = builder.build_pair(static_state, (0, 0), (1.0, 1.0), 0.0, 0.0, sym_id=0)[0]
    for sym_id in range(8):
        obs = builder.build_pair(base_state, (0, 0), (1.0, 1.0), 0.0, 0.0, sym_id=sym_id)[0]
        # ZERO curiosity Noisy-TV!
        assert np.allclose(obs.curiosity_state, obs_stat.curiosity_state, atol=1e-7)
        evx, evz = apply_d4_vec(-2.5, 1.0, sym_id)
        idx_stat_c = int(np.where(obs.entity_ids == 100)[0][0])
        idx_dyn_c = int(np.where(obs.entity_ids == 101)[0][0])
        idx_item = int(np.where(obs.entity_ids == 200)[0][0])
        assert obs.entities[idx_stat_c, 52] == 0.0
        assert obs.entities[idx_dyn_c, 52] == 1.0
        assert abs(float(obs.entities[idx_dyn_c, 20]) - evx / 5.0) < 1e-5
        assert abs(float(obs.entities[idx_dyn_c, 21]) - evz / 5.0) < 1e-5
        assert abs(float(obs.entities[idx_item, 20]) - evx / 5.0) < 1e-5
        assert abs(float(obs.entities[idx_item, 21]) - evz / 5.0) < 1e-5


def test_port_pool_never_leaks_and_respawn_close_preserves_closing_flag():
    """Port rotation must ALWAYS release the previous port back out of _in_use (relying on live _port_busy),
    and internal respawn close(for_respawn=True) must never permanently brick an env with _closing=True."""
    import socket
    from oc2_rl.real_native.native_env import DynamicPortPool, OC2NativeRealEnv

    # Allocate a tiny 3-port pool and rotate 20 times while port+0 is transiently busy -> NEVER exhausts!
    probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    probe.bind(("127.0.0.1", 0))
    base = probe.getsockname()[1]
    probe.close()

    pool = DynamicPortPool(port_min=base, port_max=base + 3)
    env = OC2NativeRealEnv(game_dir=".", port=base, port_pool=pool, scenes=["s_sushi_1_1"])
    for _ in range(15):
        env._force_rotate_port = True
        env._rotate_port_if_stuck()
    assert len(pool._in_use) == 1 and env.port in pool._in_use

    # Internal respawn close MUST NOT set _closing=True!
    env.close(release_port=False, for_respawn=True)
    assert env._closing is False
    # External close MUST set _closing=True!
    env.close(release_port=True)
    assert env._closing is True


def test_mixer_to_oven_and_pan_curiosity_milestones_distinct():
    """Mixed batter must be distinguishable from truly baked/fried food in curiosity_state,
    and pouring MixedCompositeAssembledNode into a FryingPan must preserve flattened ingredient count."""
    li = {
        "scene": "s_balloon_6_4",
        "recipes": [
            {"name": "Cake_Plain", "ingredients": ["Flour", "Egg", "Honeycomb"]},
            {"name": "Pancake_Plain", "ingredients": ["Flour", "Egg"]},
        ],
    }
    b = NativeObsBuilderV4(li)
    def _mk(items):
        return {
            "round": {"score": 0, "deliveries": 0, "time_remaining": 160.0},
            "players": [
                {"pos": [5.0, 0.0, 5.0], "fwd": [1.0, 0.0, 0.0], "vel": [0.0, 0.0, 0.0], "held": None},
                {"pos": [8.0, 0.0, 5.0], "fwd": [1.0, 0.0, 0.0], "vel": [0.0, 0.0, 0.0], "held": None},
            ],
            "stations": [], "items": items, "orders": [], "fires": [], "sinks": [], "platforms": [],
        }

    # 1. Mixed batter in Mixer vs truly Baked in Oven -> MUST strictly increase curiosity[35] & [14..21]!
    st_mixed = _mk([{
        "id": 10, "kind": "utensil", "name": "utensil_mixer_01", "pos": [6.0, 0.6, 5.0],
        "on_cooker": True, "mix_time": 12.0, "mix_progress": 12.2, "is_mixed": True,
        "cook_time": 10.0, "cook_progress": 0.0, "is_cooked": False,
        "contents": [{"kind": "ingredient", "name": "Egg"}, {"kind": "ingredient", "name": "Flour"}, {"kind": "ingredient", "name": "Honeycomb"}],
    }])
    st_baked = _mk([{
        "id": 10, "kind": "utensil", "name": "utensil_mixer_01", "pos": [6.0, 0.6, 5.0],
        "on_cooker": True, "mix_time": 12.0, "mix_progress": 12.2, "is_mixed": True,
        "cook_time": 10.0, "cook_progress": 10.2, "is_cooked": True,
        "contents": [{"kind": "ingredient", "name": "Egg"}, {"kind": "ingredient", "name": "Flour"}, {"kind": "ingredient", "name": "Honeycomb"}],
    }])
    z_mix = b.build_pair(st_mixed, sym_id=0)[0].curiosity_state
    z_bak = b.build_pair(st_baked, sym_id=0)[0].curiosity_state
    assert z_bak[35] > z_mix[35], f"Baked must exceed mixed-only in v[35]: {z_bak[35]} vs {z_mix[35]}"
    assert z_bak[14:22].sum() > z_mix[14:22].sum(), "Baked must exceed mixed-only in per-slot v[14..21]!"

    # 2. Pouring MixedCompositeAssembledNode(Egg, Flour) into FryingPan must preserve n_ing=2 (v[32] & v[44])!
    st_pan = _mk([{
        "id": 20, "kind": "utensil", "name": "utensil_frying_pan_01", "pos": [6.0, 0.6, 5.0],
        "on_cooker": True, "cook_time": 12.0, "cook_progress": 3.5, "is_cooked": False,
        "contents": [{"kind": "MixedCompositeAssembledNode", "cooking_step": "Mixer", "progress": "Mixed",
                      "children": [{"kind": "ingredient", "name": "Egg"}, {"kind": "ingredient", "name": "Flour"}]}],
    }])
    z_pan = b.build_pair(st_pan, sym_id=0)[0].curiosity_state
    assert abs(float(z_pan[32]) - 2.0 / 6.0) < 1e-5, f"Flattened n_ing collapsed: v[32]={z_pan[32]}"
    assert z_pan[44] > 0.0, "2-ingredient mixed batter in pan must count as multi-ingredient pot!"


def test_hung_loading_screen_fast_fails_and_forces_port_rotation(monkeypatch):
    """A warm scene transition stuck on Unity's `Loading` screen >10.5s must fail fast and rotate port."""
    import pytest
    from oc2_rl.real_native import native_env as ne

    env = ne.OC2NativeRealEnv(game_dir=".", port=9200, scenes=["s_sushi_1_4", "s_wizard_3_1"])
    env._current_scene = "s_sushi_1_4"

    class _FakeCli:
        def set_config(self, *a, **kw): pass
        def set_paused(self, *a, **kw): pass
        def set_timescale(self, *a, **kw): pass
        def load_level(self, *a, **kw): pass
        def reset_level(self, *a, **kw): pass
        def get_status(self):
            return {"scene": "Loading", "user_count": 2, "round_active": False, "time_elapsed": -1.0, "score": 0.0, "players": 0}

    env._cli = _FakeCli()
    fake_t = [100.0]

    def _fake_time():
        return fake_t[0]

    def _fake_sleep(dt):
        fake_t[0] += float(dt)

    monkeypatch.setattr(ne.time, "time", _fake_time)
    monkeypatch.setattr(ne.time, "sleep", _fake_sleep)
    with pytest.raises(RuntimeError, match="Hung on Loading screen"):
        env._load_or_reset_scene("s_wizard_3_1", timeout=22.0)
    # Must fail around ~10.95s (0.25s initial + 10.6s Loading), well before the 22s full timeout!
    assert 10.5 < (fake_t[0] - 100.0) < 13.5


def test_unresponsive_bridge_fast_fails_before_full_timeout(monkeypatch):
    """Repeated get_status() socket timeouts during load must fail fast instead of burning 60-90s."""
    import pytest
    from oc2_rl.real_native import native_env as ne

    env = ne.OC2NativeRealEnv(game_dir=".", port=9201, scenes=["s_sushi_1_4", "s_wizard_3_1"])
    env._current_scene = "s_sushi_1_4"

    class _FrozenCli:
        def __init__(self):
            self.timeouts = []
            self.calls = 0
        def set_timeout(self, t): self.timeouts.append(float(t))
        def set_config(self, *a, **kw): pass
        def set_paused(self, *a, **kw): pass
        def set_timescale(self, *a, **kw): pass
        def load_level(self, *a, **kw): pass
        def reset_level(self, *a, **kw): pass
        def close(self): pass
        def get_status(self):
            self.calls += 1
            if self.calls == 1:
                return {"scene": "s_sushi_1_4", "user_count": 2, "round_active": True, "time_elapsed": 5.0, "score": 0.0, "players": 2}
            raise TimeoutError("timed out")

    cli = _FrozenCli()
    env._cli = cli
    fake_t = [200.0]
    monkeypatch.setattr(ne.time, "time", lambda: fake_t[0])
    monkeypatch.setattr(ne.time, "sleep", lambda dt: fake_t.__setitem__(0, fake_t[0] + float(dt)))
    monkeypatch.setattr(ne, "BridgeClient", lambda *a, **kw: cli)
    cli.connect = lambda: cli

    with pytest.raises(RuntimeError, match="Unresponsive bridge"):
        env._load_or_reset_scene("s_wizard_3_1", timeout=60.0)
    assert 5.0 in cli.timeouts and cli.timeouts[-1] == 20.0
    assert (fake_t[0] - 200.0) < 5.0


def test_v49_held_utensil_mixed_vs_cooked_and_lift_obs_and_conveyor_diversity():
    """Verify structural fixes E1-E5:
      1. Held & Tier-2 mixer bowls cleanly distinguish raw / mixed / baked / overmixed (incl. self token!).
      2. Vertical lift encodes D4-invariant delta-Y (ent[55]) and vy (ent[56]).
      3. Reachable + flow-direction-diverse empty_conveyors preserves eastbound pass belt on s_city_h8 across all 8 D4 syms.
      4. Monotonic ever_reach_core lights up curiosity[46..47] strictly D4-invariantly.
    """
    li = {
        "scene": "s_balloon_6_4",
        "time_limit": 210.0,
        "recipes": [
            {"name": "Cake_Honey", "tree": {
                "type": "CookedCompositeOrderNode", "cooking_step": "Oven",
                "children": [{
                    "type": "MixedCompositeOrderNode",
                    "children": [
                        {"type": "IngredientOrderNode", "name": "Egg"},
                        {"type": "IngredientOrderNode", "name": "Flour"},
                        {"type": "IngredientOrderNode", "name": "Honeycomb"},
                    ],
                }],
            }},
        ],
    }
    b = NativeObsBuilderV4(li)
    egg_sl = b._slot_of("Egg")
    flour_sl = b._slot_of("Flour")
    honey_sl = b._slot_of("Honeycomb")

    def _mk_held(is_mixed: bool, mix_p: float, is_cooked: bool, cook_p: float, overmixed: bool = False):
        return {
            "id": 401, "name": "utensil_mixer_01", "kind": "utensil", "is_utensil": True,
            "cook_station_type": "Oven", "cook_step": "Oven", "cook_time": 10.0, "cook_progress": cook_p,
            "is_cooked": is_cooked, "is_burning": False,
            "mix_time": 12.0, "mix_progress": mix_p, "is_mixed": is_mixed, "is_overmixed": overmixed,
            "contents": [
                {"kind": "ingredient", "name": "Egg"},
                {"kind": "ingredient", "name": "Flour"},
                {"kind": "ingredient", "name": "Honeycomb"},
            ],
        }

    def _mk_state(held_obj, item_on_oven=False, ever_rc=None):
        st = {
            "round": {"score": 0, "deliveries": 0, "time_remaining": 190.0},
            "players": [
                {"id": 1, "pos": [5.0, 0.0, 5.0], "fwd": [1.0, 0.0, 0.0], "vel": [0.0, 0.0, 0.0], "held": held_obj},
                {"id": 2, "pos": [8.0, 0.0, 5.0], "fwd": [1.0, 0.0, 0.0], "vel": [0.0, 0.0, 0.0], "held": None},
            ],
            "stations": [
                {"id": 901, "kind": "switch_portal", "pos": [10.0, -2.0, 5.0], "exit_pos": [10.0, 0.0, 5.0],
                 "is_portal": True, "is_lift": True, "is_dyn": True, "vy": 1.5, "p_int": 1, "p_wrk": 0, "p_thr": 0},
            ],
            "items": [dict(held_obj, pos=[5.0, 0.5, 5.0], is_held=not item_on_oven, on_cooker=item_on_oven)] if held_obj else [],
            "orders": [], "fires": [], "sinks": [], "platforms": [],
        }
        if ever_rc is not None:
            st["ever_reach_core"] = ever_rc
        return st

    # 1. Raw vs Mixed vs Baked vs Overmixed on self token (ent[0]) AND Tier-2 token!
    o_raw = b.build_pair(_mk_state(_mk_held(False, 0.0, False, 0.0)))[0]
    o_mix = b.build_pair(_mk_state(_mk_held(True, 12.0, False, 0.0)))[0]
    o_bak = b.build_pair(_mk_state(_mk_held(True, 12.0, True, 10.0)))[0]
    o_ovm = b.build_pair(_mk_state(_mk_held(True, 25.0, False, 0.0, overmixed=True)))[0]

    for tok_idx in (0, int(np.where(o_raw.entity_ids == 401)[0][0])):
        assert o_raw.entities[tok_idx, 56] == 0.0 and o_raw.entities[tok_idx, 57] == 0.0 and o_raw.entities[tok_idx, 58] == 0.0
        assert o_raw.entities[tok_idx, 36 + egg_sl] == 0.0 and o_raw.entities[tok_idx, 44 + egg_sl] == 0.0

        assert o_mix.entities[tok_idx, 56] == 0.0 and abs(o_mix.entities[tok_idx, 57] - 1.0) < 1e-5
        assert abs(o_mix.entities[tok_idx, 58] - 0.5) < 1e-5, "Mixed-only must set ent[58]=0.5, distinct from cooked=1.0!"
        assert o_mix.entities[tok_idx, 36 + egg_sl] == 0.0 and o_mix.entities[tok_idx, 44 + egg_sl] == 1.0
        assert o_mix.entities[tok_idx, 44 + flour_sl] == 1.0 and o_mix.entities[tok_idx, 44 + honey_sl] == 1.0

        assert abs(o_bak.entities[tok_idx, 56] - 1.0) < 1e-5 and abs(o_bak.entities[tok_idx, 57] - 1.0) < 1e-5
        assert abs(o_bak.entities[tok_idx, 58] - 1.0) < 1e-5, "Baked cake must set ent[58]=1.0!"
        assert o_bak.entities[tok_idx, 36 + egg_sl] == 1.0 and o_bak.entities[tok_idx, 36 + honey_sl] == 1.0
        assert o_bak.entities[tok_idx, 44 + egg_sl] == 1.0

        assert o_ovm.entities[tok_idx, 53] == 1.0, "Overmixed bowl must set ruined flag ent[53]=1.0!"

    # Self token must also encode Oven (24) and Mixer (27) station types for held utensil!
    assert o_mix.entities[0, 24] == 1.0 and o_mix.entities[0, 27] == 1.0

    # 2. Vertical lift D4-invariant delta-Y (ent[55]) and vy (ent[56])
    for sym in range(8):
        o_sym = b.build_pair(_mk_state(None, ever_rc=[14, 6]), sym_id=sym)[0]
        l_idx = int(np.where(o_sym.entity_ids == 901)[0][0])
        assert abs(o_sym.entities[l_idx, 55] - (2.0 / 3.0)) < 1e-5, f"Lift delta-Y wrong at sym={sym}"
        assert abs(o_sym.entities[l_idx, 56] - (1.5 / 3.0)) < 1e-5, f"Lift vy wrong at sym={sym}"
        assert abs(o_sym.curiosity_state[46] - 14.0 / 20.0) < 1e-5
        assert abs(o_sym.curiosity_state[47] - 6.0 / 20.0) < 1e-5

    # 3. Reachable + flow-direction-diverse empty_conveyors (s_city_h8 pattern!)
    convs = [
        # 2 closer UNREACHABLE conveyors (p_int=0)
        {"id": 601, "kind": "conveyor", "pos": [8.4, 0.0, -6.0], "conv_next": [7.2, 0.0, -6.0], "has_item": False, "p_int": 0, "p_wrk": 0, "p_thr": 0},
        {"id": 602, "kind": "conveyor", "pos": [8.4, 0.0, -5.0], "conv_next": [7.2, 0.0, -5.0], "has_item": False, "p_int": 0, "p_wrk": 0, "p_thr": 0},
        # 4 closer reachable WESTBOUND (-X) conveyors
        {"id": 610, "kind": "conveyor", "pos": [10.8, 0.0, -3.6], "conv_next": [9.6, 0.0, -3.6], "has_item": False, "p_int": 1, "p_wrk": 0, "p_thr": 0},
        {"id": 611, "kind": "conveyor", "pos": [12.0, 0.0, -3.6], "conv_next": [10.8, 0.0, -3.6], "has_item": False, "p_int": 1, "p_wrk": 0, "p_thr": 0},
        {"id": 612, "kind": "conveyor", "pos": [13.2, 0.0, -3.6], "conv_next": [12.0, 0.0, -3.6], "has_item": False, "p_int": 1, "p_wrk": 0, "p_thr": 0},
        # 1 closer reachable SOUTHBOUND (-Z) conveyor
        {"id": 620, "kind": "conveyor", "pos": [14.4, 0.0, -7.2], "conv_next": [14.4, 0.0, -8.4], "has_item": False, "p_int": 1, "p_wrk": 0, "p_thr": 0},
        # 1 slightly further reachable EASTBOUND (+X) pass conveyor (CRITICAL for s_city_h8!)
        {"id": 630, "kind": "conveyor", "pos": [9.6, 0.0, -1.2], "conv_next": [10.8, 0.0, -1.2], "has_item": False, "p_int": 1, "p_wrk": 0, "p_thr": 0},
    ]
    st_h8 = {
        "round": {"score": 0, "deliveries": 0, "time_remaining": 190.0},
        "players": [
            {"id": 1, "pos": [8.2, 0.0, -7.3], "fwd": [1.0, 0.0, 0.0], "vel": [0.0, 0.0, 0.0],
             "held": {"id": 701, "name": "utensil_plate_01", "kind": "plate", "is_plate": True, "contents": []}},
            {"id": 2, "pos": [17.0, 0.0, -5.0], "fwd": [1.0, 0.0, 0.0], "vel": [0.0, 0.0, 0.0], "held": None},
        ],
        "stations": convs, "items": [], "orders": [], "fires": [], "sinks": [], "platforms": [],
    }
    chosen_sets = []
    for sym in range(8):
        o_h8 = b.build_pair(st_h8, sym_id=sym)[0]
        eids = {int(x) for x in o_h8.entity_ids if int(x) != 0}
        c_eids = eids & {c["id"] for c in convs}
        assert len(c_eids) == MAX_EMPTY_CONVEYORS
        assert 630 in c_eids, f"Eastbound pass conveyor 630 evicted at sym={sym}: {c_eids}"
        assert 601 not in c_eids and 602 not in c_eids, f"Unreachable conveyors beat reachable ones: {c_eids}"
        chosen_sets.append(c_eids)
    assert all(s == chosen_sets[0] for s in chosen_sets), "Conveyor selection must be D4-invariant!"


def test_v49_3d_lift_commitment_survives_dwell_and_ascent():
    """Standing on an automatic vertical lift (Delta_xz=0, 3s dwell + 2s ascent) must NOT break commitment."""
    from oc2_rl.real_native.native_env import OC2NativeRealEnv

    env = OC2NativeRealEnv(game_dir=".", port=9205, scenes=["s_city_h3"], d4_augment=False)
    env._obs_builder = NativeObsBuilderV4({"scene": "s_city_h3", "time_limit": 200.0, "recipes": []})
    env._current_scene = "s_city_h3"
    env._init_min_y = -2.2

    def _mk_snap(chef_y: float, lift_y: float, status: str, dt: float):
        return {
            "round": {"score": 0, "deliveries": 0, "time_remaining": 180.0},
            "round_active": True,
            "user_count": 2,
            "players": [
                {"id": 1, "pos": [24.5, chef_y, 1.2], "fwd": [0.0, 0.0, 1.0], "vel": [0.0, 0.0, 0.0], "held": None},
                {"id": 2, "pos": [10.0, 0.0, 1.2], "fwd": [0.0, 0.0, 1.0], "vel": [0.0, 0.0, 0.0], "held": None},
            ],
            "stations": [
                {"id": 532980, "kind": "switch_portal", "pos": [24.5, lift_y, 1.2], "exit_pos": [24.5, 0.0, 1.2],
                 "is_portal": True, "is_lift": True, "is_dyn": True, "p_int": 1, "p_wrk": 0, "p_thr": 0},
            ],
            "items": [], "orders": [], "fires": [], "sinks": [], "platforms": [],
            "skill_meta": {"dt": dt, "chefs": [{"status": status, "changed": True}, {"status": "done", "changed": True}]},
        }

    seq = [
        _mk_snap(-2.14, -2.14, "moving", 1.80),  # step 1: boarded lift, dwelling at bottom (Delta_xz=0, Delta_y=0!)
        _mk_snap(-2.14, -2.14, "moving", 1.80),  # step 2: still dwelling at 3.60s total (> old 0.50s stall & 3.6s cap!)
        _mk_snap(-1.20, -1.20, "moving", 1.50),  # step 3: ascending vertically at 5.10s total
        _mk_snap(0.05, 0.05, "done", 0.90),      # step 4: arrived on upper floor!
    ]
    idx = [0]

    class _MockCli:
        def step_skill_2p(self, *a, **kw):
            out = seq[idx[0]]
            idx[0] += 1
            return out

    env._cli = _MockCli()
    init_st = _mk_snap(-2.20, -2.14, "done", 0.12)
    env._last_player_xyz = [(24.5, -2.20, 1.2), (10.0, 0.0, 1.2)]
    env._last_obs = env._obs_builder.build_pair(init_st, sym_id=0)

    lift_slot = int(np.where(env._last_obs[0].entity_ids == 532980)[0][0])
    act_lift = lift_slot * 3 + 0
    wait_act = MAX_ENT * 3

    for k in range(3):
        obs, _, _, _, info = env.step([act_lift, wait_act])
        assert info["committed"][0] is True, f"Lift commitment broke prematurely on step {k+1}!"
        assert int(obs[0].action_mask.sum()) == 1 and bool(obs[0].action_mask[act_lift])
    obs_done, _, _, _, info_done = env.step([act_lift, wait_act])
    assert info_done["committed"][0] is False, "Commitment must release cleanly once lift arrives (done)!"
    assert int(obs_done[0].action_mask.sum()) > 1


def test_actor_only_matches_act_and_handles_empty_mask():
    """act_actor_only must match act() exactly on deterministic actions/logp/h_out, respect masks, and handle all-False masks."""
    torch.manual_seed(0)
    agent = NativeRealMAPPOAgent(d_model=64, n_heads=4, actor_layers=2, critic_d_model=64, critic_layers=1, hidden_dim=64).eval()
    B = 4
    ego = torch.randn(B * 2, EGO_GRID_C, EGO_GRID_SZ, EGO_GRID_SZ)
    ent = torch.randn(B * 2, MAX_ENT, D_ENT)
    em = torch.zeros(B * 2, MAX_ENT, dtype=torch.bool)
    em[:, :12] = True
    gv = torch.randn(B * 2, D_GLOB)
    am = torch.zeros(B * 2, MAX_ACTIONS, dtype=torch.bool)
    am[:, [0, 3, 7, MAX_ENT * NUM_ENTITY_SKILLS]] = True
    # Make row 3 completely empty to test branchless WAIT fallback!
    am[3, :] = False
    h0 = torch.randn(1, B * 2, 64)

    with torch.no_grad():
        a_full, lp_full, _, _, h_full = agent.act(ego, ent, em, gv, am, h0, deterministic=True)
        a_ao, lp_ao, h_ao = agent.act_actor_only(ego, ent, em, gv, am, h0, deterministic=True)
    assert torch.equal(a_full, a_ao)
    assert torch.allclose(lp_full, lp_ao, atol=1e-5)
    assert torch.allclose(h_full, h_ao, atol=1e-5)
    assert int(a_ao[3].item()) == MAX_ENT * NUM_ENTITY_SKILLS

    # Stochastic Gumbel-Max sampling must stay strictly inside legal mask and vary across draws!
    draws = []
    with torch.no_grad():
        for _ in range(24):
            a_s, lp_s, _ = agent.act_actor_only(ego, ent, em, gv, am, h0, deterministic=False)
            assert torch.isfinite(lp_s).all()
            assert int(a_s[3].item()) == MAX_ENT * NUM_ENTITY_SKILLS
            for r in range(B * 2):
                if r != 3:
                    assert bool(am[r, int(a_s[r].item())]), f"Sampled masked action {a_s[r]} in row {r}"
            draws.append(int(a_s[0].item()))
    assert len(set(draws)) >= 2, f"Expected stochastic variety across draws, got {draws}"


def test_sdpa_block_matches_manual_attention_and_backward():
    """SDPA PreLNTransformerBlock must match manual matmul+softmax attention and produce clean gradients."""
    import math
    from oc2_rl.real_native.native_model import PreLNTransformerBlock

    torch.manual_seed(7)
    blk = PreLNTransformerBlock(d_model=64, n_heads=4, n_layers=2)
    x = torch.randn(3, 16, 64, requires_grad=True)
    pad = torch.zeros(3, 16, dtype=torch.bool)
    pad[:, 10:] = True

    out_sdpa = blk(x, pad)
    with torch.no_grad():
        h = blk.ln1(x)
        q = blk.q_norm(blk.q_proj(h).view(3, 16, 4, 16)).transpose(1, 2)
        k = blk.k_norm(blk.k_proj(h).view(3, 16, 4, 16)).transpose(1, 2)
        v = blk.v_proj(h).view(3, 16, 4, 16).transpose(1, 2)
        sc = blk.attn_scale.clamp(0.5, 3.0) / math.sqrt(16)
        scores = (torch.matmul(q, k.transpose(-2, -1)) * sc).float().masked_fill(pad[:, None, None, :], -1e9)
        w = torch.softmax(scores, dim=-1).to(v.dtype)
        ref = x + blk.out_proj(torch.matmul(w, v).transpose(1, 2).reshape(3, 16, 64))
        ref = ref + blk.ffn(blk.ln2(ref))
    assert torch.allclose(out_sdpa, ref, atol=1e-5, rtol=1e-4)
    out_sdpa.sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all() and float(x.grad.abs().sum()) > 0.0


def test_fp16_rollout_buffer_and_kill_flag_cleanup(tmp_path):
    """Async fp16 RolloutBuffer preserves fp32 scalars and env.close() writes/cleans per-spawn kill sentinel."""
    from oc2_rl.real_native.native_env import OC2NativeRealEnv
    from oc2_rl.real_native.train_native_real import NativeV4RolloutBuffer

    buf = NativeV4RolloutBuffer(T=8, E=4, hidden_dim=32, obs_dtype=np.float16)
    assert buf.ego_grid.dtype == np.float16
    assert buf.entities.dtype == np.float16
    assert buf.globals_vec.dtype == np.float16
    assert buf.curiosity_state.dtype == np.float32
    assert buf.h_in.dtype == np.float32
    assert buf.r_ext.dtype == np.float32

    env = OC2NativeRealEnv(game_dir=str(tmp_path), port=9455, scenes=["s_sushi_1_1"])
    kf = tmp_path / "kill_9455_1.flag"
    env._kill_file = str(kf)
    seen_during_wait = []

    class _FakeProc:
        def wait(self, timeout=None):
            seen_during_wait.append(kf.exists())
            return 0

    env._proc = _FakeProc()
    env.close(release_port=False, for_respawn=True)
    assert seen_during_wait == [True], "kill sentinel must exist before proc.wait() so native C watchdog exits!"
    assert not kf.exists(), "kill sentinel must be cleaned up after proc exits!"
    assert env._kill_file is None


def test_reset_closes_before_boot_sem_and_holds_sem_only_on_cold_boot():
    """Cold respawn closes old proc BEFORE boot_sem, holds sem through first load, and warm reset skips sem."""
    from oc2_rl.real_native.native_env import OC2NativeRealEnv

    events = []

    class _FakeSem:
        def acquire(self, timeout=None):
            events.append("sem_acquire")
            return True

        def release(self):
            events.append("sem_release")

    env = OC2NativeRealEnv(game_dir=".", port=9456, scenes=["s_sushi_1_1"], d4_augment=False, boot_sem=_FakeSem())
    env._proc = object()
    need_spawn = [True]
    env._needs_spawn = lambda: need_spawn[0]

    def _fake_close(release_port=True, for_respawn=False):
        events.append("close_old")
        env._proc = None

    def _fake_spawn():
        events.append("spawn")
        need_spawn[0] = False

    def _fake_load(sc):
        events.append("load_scene")
        st = {
            "round": {"score": 0, "deliveries": 0, "time_remaining": 180.0},
            "round_active": True,
            "user_count": 2,
            "players": [
                {"id": 1, "pos": [0.0, 0.0, 0.0], "fwd": [0.0, 0.0, 1.0], "vel": [0.0, 0.0, 0.0], "held": None},
                {"id": 2, "pos": [2.0, 0.0, 0.0], "fwd": [0.0, 0.0, 1.0], "vel": [0.0, 0.0, 0.0], "held": None},
            ],
            "stations": [], "items": [], "orders": [], "fires": [], "sinks": [], "platforms": [],
        }
        li = {"scene": sc, "time_limit": 180.0, "recipes": []}
        return st, li

    env.close = _fake_close
    env._spawn_process = _fake_spawn
    env._load_or_reset_scene = _fake_load
    env.reset(scene="s_sushi_1_1")
    assert events == ["close_old", "sem_acquire", "spawn", "load_scene", "sem_release"], f"Wrong cold boot order: {events}"

    events.clear()
    env.reset(scene="s_sushi_1_1")
    assert events == ["load_scene"], f"Warm reset must not acquire boot_sem: {events}"


def test_v412_portal_lift_held_masks_and_bridge_invariants():
    """Regression guard for Bug A (held-item lift/portal mask) & Bugs B/C/D/E bridge guards."""
    from pathlib import Path

    # 1. Python obs builder must preserve INTERACT/THROW_AT on lifts & portals when holding an item.
    li = {"scene": "s_city_h3", "time_limit": 240.0, "recipes": []}
    b = NativeObsBuilderV4(li)
    st = {
        "round": {"score": 0, "deliveries": 0, "time_remaining": 220.0},
        "players": [
            {
                "id": 1, "pos": [20.0, -2.2, 1.0], "fwd": [1.0, 0.0, 0.0], "vel": [0.0, 0.0, 0.0],
                "held": {"id": 900, "name": "Fish", "kind": "carryable", "is_throwable": True, "contents": []},
                "is_piloting": False,
            },
            {
                "id": 2, "pos": [21.0, -2.2, 1.0], "fwd": [1.0, 0.0, 0.0], "vel": [0.0, 0.0, 0.0],
                "held": None, "is_piloting": False,
            },
        ],
        "stations": [
            {"id": 101, "kind": "switch_portal", "is_lift": True, "is_dyn": True, "pos": [24.5, -2.2, 1.2], "p_int": 3, "p_wrk": 0, "p_thr": 0},
            {"id": 102, "kind": "switch_portal", "is_portal": True, "pos": [18.0, -2.2, 1.2], "p_int": 3, "p_wrk": 0, "p_thr": 1},
            {"id": 103, "kind": "switch_portal", "is_terminal": True, "pos": [16.0, -2.2, 1.2], "p_int": 2, "p_wrk": 0, "p_thr": 0},
        ],
        "items": [], "orders": [], "fires": [], "sinks": [], "platforms": [],
    }
    o0, o1 = b.build_pair(st)
    lift_i = int(np.where(o0.entity_ids == 101)[0][0])
    port_i = int(np.where(o0.entity_ids == 102)[0][0])
    term_i = int(np.where(o0.entity_ids == 103)[0][0])
    assert bool(o0.action_mask[lift_i * 3 + 0]), "Held-item chef must be allowed to INTERACT with automatic lift!"
    assert bool(o0.action_mask[port_i * 3 + 0]), "Held-item chef must be allowed to walk through teleportal!"
    assert bool(o0.action_mask[port_i * 3 + 2]), "Held-item chef must be allowed to THROW_AT item teleportal!"
    assert not bool(o0.action_mask[term_i * 3 + 0]), "Held-item chef must remain masked from plain terminal!"

    # 2. C# bridge source-level regression guards against re-introducing Bug A/B/C/E.
    repo_root = Path(__file__).resolve().parents[2]
    masks_cs = (repo_root / "mod/OC2StateBridge/src/StateExtractor/StateExtractor.ActionMasks.cs").read_text(encoding="utf-8")
    assert 'st.Kind == "switch_portal" && st.Portal == null && !st.IsLift' in masks_cs, \
        "ComputeStationMasks must NEVER skip portals or vertical lifts when held != null!"
    step_cs = (repo_root / "mod/OC2StateBridge/src/SkillExecutor/SkillExecutor.StepChef.cs").read_text(encoding="utf-8")
    cliff_cs = (repo_root / "mod/OC2StateBridge/src/SkillExecutor/SkillExecutor.CliffGuard.cs").read_text(encoding="utf-8")
    assert "SkillExecutor.ComputeRawMoveOkMask(" in masks_cs, \
        "ComputeRawMoveOk must delegate to unified SkillExecutor.ComputeRawMoveOkMask!"
    assert step_cs.count("ChooseSafeMove(") >= 5, \
        "StepChef must route RAW_MOVE, lift, platform, portal, and close-range servo through unified ChooseSafeMove!"
    assert "TryFindSinkingEscapeDir(" in step_cs and "TryFindSinkingEscapeDir(" in cliff_cs, \
        "Both OP_THROW_AT and unified ChooseSafeMove must invoke BFS TryFindSinkingEscapeDir!"
    assert "TryCompensateTravelator(" in cliff_cs and "ChooseSafeMove(" in cliff_cs, \
        "ChooseSafeMove must apply unified unit-circle TryCompensateTravelator!"













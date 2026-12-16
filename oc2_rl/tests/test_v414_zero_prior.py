"""v4.14 Mathematical Invariant & Zero-Prior Unit Tests.

Explicitly verifies every theorem derived for v4.14:
  1. Bijective, alias-free, non-negative recipe/item encoding across all 44 campaign levels.
  2. Exact S_8 permutation invariance of Actor logits, Critic (V_ext, V_int), and Curiosity state.
  3. Exact ThermometerPairwiseKernel multiset semantics (subset, excess, deficit, wrong-cooker, exact match).
  4. Zero Dropout, Independent Critic gradient isolation, BPTT equivalence, & act_actor_only parity.
  5. Curiosity: zero exogenous order Noisy-TV, D4 invariance, 125-state mixer basin collapse,
     POUR_MIX -> OvenCakeTin/FryingPan advancement (no regression), and zero Cartesian state resurrection.
  6. RL stability: EV-debiased RunningAdvantageRMS calibration & episodic adv_int cross-scene isolation.
  7. Sync & Async SHM layout alignment for D_ENT_V414=184.
"""
from __future__ import annotations

import glob
import json
import os
import random

import numpy as np
import torch
import torch.nn as nn

from oc2_rl.algo.curiosity import FactoredEpisodicNoveltyTracker, FactoredRNDModule
from oc2_rl.real_native.async_env import async_traj_shm_layout
from oc2_rl.real_native.native_env import _shm_layout
from oc2_rl.real_native.native_model import PAIR_EDGE_DIM, NativeRealMAPPOAgent, ThermometerPairwiseKernel
from oc2_rl.real_native.native_obs import (
    COOK_STEP_TO_IDX,
    D_ENT,
    D_ENT_V414,
    D_GLOB,
    EGO_GRID_C,
    EGO_GRID_SZ,
    ENT_KIND_TO_IDX,
    MAX_ACTIONS,
    MAX_ENT,
    MAX_ING_SLOTS,
    NATIVE_CURIOSITY_DIM,
    NUM_ENTITY_SKILLS,
    V414_CUR_PROC_DIM,
    V414_CUR_SLICES,
    V414_SLOT_OFFSET,
    NativeObsBuilderV4,
    apply_intent_features,
    OP_INTERACT,
    OP_WORK,
)
from oc2_rl.real_native.train_native_real import (
    RunningAdvantageRMS,
    combine_advantages_scaled,
    compute_gae_vec_exact,
)


def _cake_level_info():
    return json.load(open(os.path.join("data", "levels", "s_balloon_6_4", "levelinfo.json"), "r", encoding="utf-8"))


def _cake_stations():
    return [
        {"id": 101, "kind": "crate", "pos": [1.0, 0.0, 1.0], "spawns": "Flour", "choppable": False},
        {"id": 102, "kind": "crate", "pos": [2.0, 0.0, 1.0], "spawns": "Egg", "choppable": False},
        {"id": 103, "kind": "crate", "pos": [3.0, 0.0, 1.0], "spawns": "Honeycomb", "choppable": False},
        {"id": 104, "kind": "crate", "pos": [4.0, 0.0, 1.0], "spawns": "Chocolate", "choppable": True},
        {"id": 105, "kind": "crate", "pos": [5.0, 0.0, 1.0], "spawns": "Carrot", "choppable": True},
        {"id": 106, "kind": "cooker_station", "pos": [1.0, 0.0, 4.0], "cooker_type": "Mixer"},
        {"id": 107, "kind": "cooker_station", "pos": [3.0, 0.0, 4.0], "cooker_type": "Oven"},
        {"id": 108, "kind": "counter", "pos": [6.0, 0.0, 2.0], "is_dyn": True},
    ]


def _rich_cake_state():
    return {
        "round": {"score": 100, "combo": 1, "multiplier": 1, "deliveries": 1, "time_remaining": 180.0},
        "players": [
            {
                "id": 901,
                "pos": [1.0, 0.0, 2.0],
                "fwd": [0.0, 0.0, 1.0],
                "vel": [0.0, 0.0, 0.0],
                "held": {
                    "id": 301,
                    "name": "OvenCakeTin",
                    "kind": "utensil",
                    "cook_time": 12.0,
                    "cook_progress": 12.0,
                    "cook_step": "OvenCakeTin",
                    "is_cooked": True,
                    "contents": [
                        {
                            "kind": "MixedCompositeAssembledNode",
                            "cooking_step": "Mixer",
                            "progress": "Mixed",
                            "children": [
                                {"kind": "ingredient", "name": "Flour"},
                                {"kind": "ingredient", "name": "Egg"},
                                {"kind": "ingredient", "name": "Honeycomb"},
                            ],
                        }
                    ],
                },
            },
            {"id": 902, "pos": [4.0, 0.0, 2.0], "fwd": [0.0, 0.0, -1.0], "vel": [0.0, 0.0, 0.0], "held": None},
        ],
        "stations": _cake_stations(),
        "items": [
            {
                "id": 302,
                "name": "MixerBowl",
                "kind": "utensil",
                "pos": [1.0, 0.0, 4.0],
                "host_id": 106,
                "host_kind": "mixing_station",
                "on_cooker": True,
                "mix_time": 12.0,
                "mix_progress": 12.0,
                "is_mixed": True,
                "contents": [
                    {"kind": "ingredient", "name": "Flour"},
                    {"kind": "ingredient", "name": "Egg"},
                    {"kind": "ingredient", "name": "Honeycomb"},
                    {"kind": "ingredient", "name": "Carrot"},
                ],
                "p_int": 3,
                "p_wrk": 0,
                "p_thr": 0,
            },
            {
                "id": 303,
                "name": "Plate",
                "kind": "plate",
                "pos": [6.0, 0.0, 2.0],
                "host_id": 108,
                "host_kind": "counter",
                "host_is_dyn": True,
                "contents": [
                    {
                        "kind": "CookedCompositeAssembledNode",
                        "cooking_step": "OvenCakeTin",
                        "progress": "Cooked",
                        "children": [
                            {
                                "kind": "MixedCompositeAssembledNode",
                                "cooking_step": "Mixer",
                                "progress": "Mixed",
                                "children": [
                                    {"kind": "ingredient", "name": "Flour"},
                                    {"kind": "ingredient", "name": "Egg"},
                                    {"kind": "ingredient", "name": "Honeycomb"},
                                ],
                            }
                        ],
                    }
                ],
                "p_int": 1,
                "p_wrk": 0,
                "p_thr": 0,
            },
        ],
        "orders": [
            {"recipe": "Cake_Plain", "remaining": 150.0, "lifetime": 210.0},
            {"recipe": "Cake_Chocolate", "remaining": 180.0, "lifetime": 210.0},
            {"recipe": "Cake_Carrot", "remaining": 200.0, "lifetime": 210.0},
        ],
        "fires": [],
        "sinks": [],
        "ever_reach_core": [10, 4],
    }


def test_v414_all_44_levels_bijective_order_encoding_zero_negatives():
    """Every distinct recipe within every campaign level maps injectively into non-negative slot features."""
    lvl_dirs = sorted(glob.glob(os.path.join("data", "levels", "*")))
    assert len(lvl_dirs) >= 40
    for d in lvl_dirs:
        sc = os.path.basename(d)
        st = json.load(open(os.path.join(d, "stations.json"), "r", encoding="utf-8"))
        li = json.load(open(os.path.join(d, "levelinfo.json"), "r", encoding="utf-8"))
        sn = json.load(open(os.path.join(d, "init_state.json"), "r", encoding="utf-8"))
        if len(sn.get("players") or []) < 2:
            continue
        b = NativeObsBuilderV4(li, fallback_stations_json=st, obs_version="v414")
        # Feed every recipe in this level as an active order and verify strict injectivity
        recs = [r["name"] for r in (li.get("recipes") or []) if r.get("name")]
        seen_vecs: dict[bytes, str] = {}
        for rname in recs:
            sn_one = dict(sn)
            sn_one["orders"] = [{"recipe": rname, "remaining": 100.0, "lifetime": 150.0}]
            obs = b.build_pair(sn_one, sym_id=0)[0]
            assert obs.entities.shape == (MAX_ENT, D_ENT_V414)
            # Zero column aliasing: dims 36..51 strictly zero across all valid entities
            n_val = int(obs.entity_mask.sum())
            assert np.all(obs.entities[:n_val, 36:52] == 0.0), f"Non-zero aliased slice 36:52 in {sc}"
            # Zero negative OOD values in the lossless slot tensor 72..184
            assert np.all(obs.entities[:n_val, V414_SLOT_OFFSET:] >= 0.0), f"Negative slot value in {sc}"
            ord_rows = np.where(obs.entity_mask & (obs.entities[:, ENT_KIND_TO_IDX["order"]] > 0.5))[0]
            assert len(ord_rows) == 1
            vec = obs.entities[ord_rows[0], V414_SLOT_OFFSET:]
            key = vec.tobytes()
            if key in seen_vecs:
                # Two distinct recipe names in the same level can only share vec if they have identical flattened trees
                assert sorted(b.recipe_specs[seen_vecs[key]]) == sorted(b.recipe_specs[rname]), (
                    f"Order encoding collision in {sc}: {seen_vecs[key]} vs {rname}"
                )
            else:
                seen_vecs[key] = rname


def test_v414_strict_sk_invariance_actor_critic_curiosity():
    """Theorem 2: Arbitrary S_8 permutations of anonymous ingredient slots produce IDENTICAL Actor logits, Critic values, and Curiosity."""
    torch.manual_seed(123)
    agent = NativeRealMAPPOAgent(
        d_model=64, n_heads=4, actor_layers=2, critic_d_model=48, critic_layers=2, hidden_dim=64, sk_equivariant=True
    ).eval()

    li = _cake_level_info()
    state = _rich_cake_state()
    rng = random.Random(2026)

    def _eval_perm(perm):
        b = NativeObsBuilderV4(li, obs_version="v414", slot_perm=perm)
        pair = b.build_pair(state, sym_id=2)
        apply_intent_features(pair, ((OP_INTERACT, 302, 0.0, 0.0), (OP_WORK, 303, 0.0, 0.0)), ["moving", "working"], (901, 902), sym_id=2)
        ego = torch.as_tensor(np.stack([o.ego_grid for o in pair]))
        ent = torch.as_tensor(np.stack([o.entities for o in pair]))
        em = torch.as_tensor(np.stack([o.entity_mask for o in pair]))
        gv = torch.as_tensor(np.stack([o.globals_vec for o in pair]))
        h0 = torch.zeros(1, 2, agent.hidden_dim)
        with torch.no_grad():
            logits, _, h1 = agent.actor.forward_seq(ego[:, None], ent[:, None], em[:, None], gv[:, None], h0)
            ve, vi = agent.critic_values(ego[None], ent[None], em[None], gv[None])
        return logits, h1, ve, vi, pair[0].curiosity_state, pair[0].entities[:, V414_SLOT_OFFSET:]

    lg0, h0_out, ve0, vi0, cs0, slot0 = _eval_perm(list(range(MAX_ING_SLOTS)))
    for _ in range(8):
        perm = list(range(MAX_ING_SLOTS))
        rng.shuffle(perm)
        if perm == list(range(MAX_ING_SLOTS)):
            perm = perm[1:] + perm[:1]
        lg1, h1_out, ve1, vi1, cs1, slot1 = _eval_perm(perm)
        # Confirm the raw slot tensor actually permuted!
        assert not np.allclose(slot0, slot1), "Permutation did not change slot tensor!"
        # Actor logits, GRU state, Critic V_ext & V_int, and Curiosity state MUST be strictly invariant!
        assert torch.allclose(lg0, lg1, atol=1e-5), f"Actor logits broke S_8 invariance! max diff={(lg0 - lg1).abs().max().item()}"
        assert torch.allclose(h0_out, h1_out, atol=1e-5), "Actor GRU broke S_8 invariance!"
        assert torch.allclose(ve0, ve1, atol=1e-5), f"Critic V_ext broke S_8 invariance! diff={(ve0 - ve1).abs().max().item()}"
        assert torch.allclose(vi0, vi1, atol=1e-5), f"Critic V_int broke S_8 invariance! diff={(vi0 - vi1).abs().max().item()}"
        assert np.array_equal(cs0, cs1), "v4.14 curiosity_state broke S_8 invariance!"


def test_v414_thermometer_pairwise_kernel_exact_multiset_semantics():
    """Verify ThermometerPairwiseKernel computes exact subset, excess, deficit, wrong-cooker, and match without cosine inversion."""
    li = _cake_level_info()
    b = NativeObsBuilderV4(li, obs_version="v414")
    # Build a state with:
    #   Order 0 = Cake_Plain (Flour, Egg, Honeycomb -> Mixer -> Oven)
    #   Order 1 = Cake_Carrot (Flour, Egg, Honeycomb, Carrot -> Mixer -> Oven)
    #   Item 401 = valid partial batter {Flour, Egg} mixed (subset of Order 0 & 1)
    #   Item 402 = spoiled superset batter {Flour, Egg, Honeycomb, Carrot} vs Order 0 (excess=1 on Order 0, valid subset of Order 1!)
    #   Item 403 = finished baked Cake_Plain on plate (exact full_match on Order 0!)
    #   Item 404 = wrong-cooker boiled {Flour, Egg, Honeycomb} in Pot (stg1=Pot != Mixer -> full_subset=0 on Order 0!)
    st = _rich_cake_state()
    st["players"][0]["held"] = None
    st["orders"] = [
        {"recipe": "Cake_Plain", "remaining": 150.0, "lifetime": 210.0},
        {"recipe": "Cake_Carrot", "remaining": 180.0, "lifetime": 210.0},
    ]
    st["items"] = [
        {
            "id": 401, "name": "MixerBowl", "kind": "utensil", "pos": [1.0, 0.0, 4.0],
            "mix_time": 12.0, "mix_progress": 12.0, "is_mixed": True,
            "contents": [{"kind": "ingredient", "name": "Flour"}, {"kind": "ingredient", "name": "Egg"}],
        },
        {
            "id": 402, "name": "MixerBowl", "kind": "utensil", "pos": [2.0, 0.0, 4.0],
            "mix_time": 12.0, "mix_progress": 12.0, "is_mixed": True,
            "contents": [
                {"kind": "ingredient", "name": "Flour"}, {"kind": "ingredient", "name": "Egg"},
                {"kind": "ingredient", "name": "Honeycomb"}, {"kind": "ingredient", "name": "Carrot"},
            ],
        },
        {
            "id": 403, "name": "Plate", "kind": "plate", "pos": [3.0, 0.0, 4.0],
            "contents": [{
                "kind": "CookedCompositeAssembledNode", "cooking_step": "OvenCakeTin", "progress": "Cooked",
                "children": [{
                    "kind": "MixedCompositeAssembledNode", "cooking_step": "Mixer", "progress": "Mixed",
                    "children": [
                        {"kind": "ingredient", "name": "Flour"},
                        {"kind": "ingredient", "name": "Egg"},
                        {"kind": "ingredient", "name": "Honeycomb"},
                    ],
                }],
            }],
        },
        {
            "id": 404, "name": "Pot", "kind": "utensil", "pos": [4.0, 0.0, 4.0],
            "cook_time": 12.0, "cook_progress": 12.0, "cook_step": "Pot", "is_cooked": True,
            "contents": [
                {"kind": "ingredient", "name": "Flour"},
                {"kind": "ingredient", "name": "Egg"},
                {"kind": "ingredient", "name": "Honeycomb"},
            ],
        },
    ]
    obs = b.build_pair(st, sym_id=0)[0]
    kern = ThermometerPairwiseKernel(MAX_ENT)
    ent_t = torch.from_numpy(obs.entities).unsqueeze(0)
    em_t = torch.from_numpy(obs.entity_mask).unsqueeze(0)
    E = kern(ent_t, em_t)[0].numpy()  # (96, 96, 44)
    assert E.shape == (MAX_ENT, MAX_ENT, PAIR_EDGE_DIM) and PAIR_EDGE_DIM == 44

    ord_rows = np.where(obs.entity_mask & (obs.entities[:, ENT_KIND_TO_IDX["order"]] > 0.5))[0]
    o_plain, o_carrot = int(ord_rows[0]), int(ord_rows[1])
    i_part = int(np.where(obs.entity_ids == 401)[0][0])
    i_super = int(np.where(obs.entity_ids == 402)[0][0])
    i_baked = int(np.where(obs.entity_ids == 403)[0][0])
    i_wrong = int(np.where(obs.entity_ids == 404)[0][0])

    # Self-diagonal strictly zero
    assert np.all(E[i_baked, i_baked] == 0.0) and np.all(E[o_plain, o_plain] == 0.0)

    # Edge channel layout: [0..3]=qty(inter,exc,def,sub), [4..7]=chop, [8..11]=stg1, [12..15]=stg2, 16=full_sub, 17=full_match
    # 1. Partial valid batter vs Cake_Plain: qty_exc=0, qty_def=1/4, full_subset=1, full_match=0
    assert E[i_part, o_plain, 1] == 0.0 and abs(E[i_part, o_plain, 2] - 0.25) < 1e-6
    assert E[i_part, o_plain, 16] == 1.0 and E[i_part, o_plain, 17] == 0.0

    # 2. Superset batter (with Carrot) vs Cake_Plain: qty_exc=1/4 > 0, full_subset=0!
    assert abs(E[i_super, o_plain, 1] - 0.25) < 1e-6 and E[i_super, o_plain, 16] == 0.0
    #    Yet vs Cake_Carrot: qty_exc=0, stg1_exc=0, stg2_def=4/4=1.0, full_subset=1, full_match=0!
    assert E[i_super, o_carrot, 1] == 0.0 and abs(E[i_super, o_carrot, 14] - 1.0) < 1e-6
    assert E[i_super, o_carrot, 16] == 1.0 and E[i_super, o_carrot, 17] == 0.0

    # 3. Baked Cake_Plain vs Cake_Plain: exact full_subset=1 AND full_match=1, zero excess/deficit!
    assert E[i_baked, o_plain, 16] == 1.0 and E[i_baked, o_plain, 17] == 1.0
    assert E[i_baked, o_plain, 1] == 0.0 and E[i_baked, o_plain, 2] == 0.0
    assert E[i_baked, o_plain, 13] == 0.0 and E[i_baked, o_plain, 14] == 0.0

    # 4. Wrong-cooker Pot-boiled vs Cake_Plain (needs Mixer -> Oven): stg1_exc > 0 -> full_subset=0!
    assert E[i_wrong, o_plain, 9] > 0.0 and E[i_wrong, o_plain, 16] == 0.0


def test_v414_zero_dropout_independent_critic_bptt_and_actor_only():
    torch.manual_seed(7)
    agent = NativeRealMAPPOAgent(
        d_model=64, n_heads=4, actor_layers=2, critic_d_model=48, critic_layers=2, hidden_dim=64, sk_equivariant=True
    )
    assert len([m for m in agent.modules() if isinstance(m, (nn.Dropout, nn.Dropout2d, nn.Dropout3d))]) == 0

    E = 2
    ego = torch.randn(E, 2, EGO_GRID_C, EGO_GRID_SZ, EGO_GRID_SZ)
    ent = torch.abs(torch.randn(E, 2, MAX_ENT, D_ENT_V414))
    em = torch.ones(E, 2, MAX_ENT, dtype=torch.bool)
    gv = torch.randn(E, 2, D_GLOB)
    ve, vi = agent.critic_values(ego, ent, em, gv)
    (ve.sum() + vi.sum()).backward()
    actor_gn = sum(p.grad.abs().sum().item() for p in agent.actor.parameters() if p.grad is not None)
    assert actor_gn == 0.0, f"Critic leaked gradient into sk_equivariant Actor: {actor_gn}"
    agent.zero_grad()

    # Chunked BPTT equivalence + act_actor_only parity
    agent.eval()
    B, L = 2, 4
    ego_s = torch.randn(B, L, EGO_GRID_C, EGO_GRID_SZ, EGO_GRID_SZ)
    ent_s = torch.abs(torch.randn(B, L, MAX_ENT, D_ENT_V414))
    em_s = torch.ones(B, L, MAX_ENT, dtype=torch.bool)
    g_s = torch.randn(B, L, D_GLOB)
    resets = torch.tensor([[0.0, 0.0, 1.0, 0.0], [0.0, 1.0, 0.0, 0.0]])
    h0 = torch.randn(1, B, 64)
    with torch.no_grad():
        lg_seq, _, h_seq = agent.actor.forward_seq(ego_s, ent_s, em_s, g_s, h0, resets=resets)
        h_cur = h0.clone()
        step_lgs = []
        for t in range(L):
            h_cur = h_cur * (1.0 - resets[:, t]).view(1, B, 1)
            lg_t, _, h_cur = agent.actor.forward_seq(ego_s[:, t:t+1], ent_s[:, t:t+1], em_s[:, t:t+1], g_s[:, t:t+1], h_cur)
            step_lgs.append(lg_t)
        assert torch.allclose(lg_seq, torch.cat(step_lgs, dim=1), atol=1e-5)
        assert torch.allclose(h_seq, h_cur, atol=1e-5)

        am = torch.ones(B, MAX_ACTIONS, dtype=torch.bool)
        a_only, lp_only, h_only = agent.act_actor_only(ego_s[:, 0], ent_s[:, 0], em_s[:, 0], g_s[:, 0], am, h0, deterministic=True)
        a_full, lp_full, _, _, h_full = agent.act(ego_s[:, 0], ent_s[:, 0], em_s[:, 0], g_s[:, 0], am, h0, deterministic=True)
        assert torch.equal(a_only, a_full) and torch.allclose(lp_only, lp_full, atol=1e-5) and torch.allclose(h_only, h_full, atol=1e-5)


def test_v414_curiosity_order_free_zero_noisy_tv_and_d4_invariant():
    """Curiosity must be 100% blind to exogenous orders, clocks, chef moves, fires, and D4 rotations."""
    li = _cake_level_info()
    b = NativeObsBuilderV4(li, obs_version="v414")
    st0 = _rich_cake_state()
    c0 = b.build_pair(st0, sym_id=0)[0].curiosity_state

    # Exogenous order queue changes + clock + score timeout + chef movement + fires -> ZERO change!
    st1 = json.loads(json.dumps(st0))
    st1["orders"] = [{"recipe": "Cake_Carrot", "remaining": 10.0, "lifetime": 210.0}]
    st1["round"]["time_remaining"] = 12.0
    st1["round"]["score"] = -90
    st1["players"][0]["pos"] = [9.0, 0.0, -3.0]
    st1["fires"] = [{"id": 777, "pos": [0.0, 0.0, 0.0], "intensity": 1.0}]
    c1 = b.build_pair(st1, sym_id=0)[0].curiosity_state
    assert np.allclose(c0, c1, atol=1e-7), f"Noisy-TV leaked into v4.14 curiosity: {c1 - c0}"

    # Strict D4 invariance across all 8 symmetries
    for sym in range(8):
        cs = b.build_pair(st0, sym_id=sym)[0].curiosity_state
        assert np.allclose(c0, cs, atol=1e-7), f"v4.14 curiosity broke D4 invariance at sym={sym}"


def test_v414_curiosity_collapses_combinatorial_mixer_basin_and_fixes_pour_mix():
    """Theorem 3 + POUR_MIX fix: different 3-ingredient combos hash identically, while pouring into OvenCakeTin advances."""
    li = _cake_level_info()
    b = NativeObsBuilderV4(li, obs_version="v414")

    def _mk_mixer_state(ings):
        st = _rich_cake_state()
        st["players"][0]["held"] = None
        st["items"] = [{
            "id": 501, "name": "MixerBowl", "kind": "utensil", "pos": [1.0, 0.0, 4.0],
            "host_id": 106, "host_kind": "mixing_station", "on_cooker": True,
            "mix_time": 12.0, "mix_progress": 12.0, "is_mixed": True,
            "contents": [{"kind": "ingredient", "name": x} for x in ings],
        }]
        return st

    # 1. Any two distinct 3-ingredient combinations produce the EXACT SAME Channel-0 z_proc vector!
    z_a = b.build_pair(_mk_mixer_state(["Flour", "Egg", "Honeycomb"]))[0].curiosity_state[:V414_CUR_PROC_DIM]
    z_b = b.build_pair(_mk_mixer_state(["Carrot", "Chocolate", "Flour"]))[0].curiosity_state[:V414_CUR_PROC_DIM]
    assert np.array_equal(z_a, z_b), "Combinatorial mixer permutations should collapse to identical z_proc!"

    # Yet 3 distinct ingredients strictly differs from 3 duplicate ingredients (||u||_0=3 vs ||u||_0=1)
    z_dup = b.build_pair(_mk_mixer_state(["Flour", "Flour", "Flour"]))[0].curiosity_state[:V414_CUR_PROC_DIM]
    assert z_a[5] > z_dup[5], "max_ut_distinct (||u||_0) must separate 3 distinct ings from 3 duplicates!"

    # 2. POUR_MIX -> OvenCakeTin (off-cooker, cook_progress=0, is_mixed=False on outer tin!) MUST NOT regress to empty!
    st_empty = _rich_cake_state()
    st_empty["players"][0]["held"] = None
    st_empty["items"] = []
    z_empty = b.build_pair(st_empty)[0].curiosity_state[:V414_CUR_PROC_DIM]

    st_poured = json.loads(json.dumps(st_empty))
    st_poured["items"] = [{
        "id": 502, "name": "OvenCakeTin", "kind": "utensil", "pos": [2.0, 0.0, 2.0],
        "on_cooker": False, "cook_time": 12.0, "cook_progress": 0.0, "is_cooked": False,
        "contents": [{
            "kind": "MixedCompositeAssembledNode", "cooking_step": "Mixer", "progress": "Mixed",
            "children": [
                {"kind": "ingredient", "name": "Flour"},
                {"kind": "ingredient", "name": "Egg"},
                {"kind": "ingredient", "name": "Honeycomb"},
            ],
        }],
    }]
    z_poured = b.build_pair(st_poured)[0].curiosity_state[:V414_CUR_PROC_DIM]
    assert not np.allclose(z_poured, z_empty), "POUR_MIX into off-cooker OvenCakeTin regressed to empty state!"
    assert z_poured[8] > 0.0 and z_poured[9] > 0.0 and z_poured[10] == 0.0

    # Putting that OvenCakeTin onto the Oven advances z[10] > 0!
    st_on_oven = json.loads(json.dumps(st_poured))
    st_on_oven["items"][0]["on_cooker"] = True
    st_on_oven["items"][0]["host_kind"] = "cooker_station"
    z_on_oven = b.build_pair(st_on_oven)[0].curiosity_state[:V414_CUR_PROC_DIM]
    assert z_on_oven[10] > 0.0

    # Dual-handler utensil_mixer_01 (s_balloon_6_4: has BOTH mix_time AND cook_time=OvenCakeTin!):
    # On mixing_station -> z[10] == 0.0; moved onto Oven (host_kind == "cooker_station") -> z[10] > 0.0!
    st_dual_mix = json.loads(json.dumps(st_empty))
    st_dual_mix["items"] = [{
        "id": 503, "name": "utensil_mixer_01", "kind": "utensil", "pos": [1.0, 0.0, 4.0],
        "host_id": 106, "host_kind": "mixing_station", "on_cooker": True,
        "mix_time": 12.0, "mix_progress": 12.0, "is_mixed": True,
        "cook_time": 10.0, "cook_progress": 0.0, "cook_step": "OvenCakeTin", "is_cooked": False,
        "contents": [
            {"kind": "ingredient", "name": "Flour"},
            {"kind": "ingredient", "name": "Egg"},
            {"kind": "ingredient", "name": "Honeycomb"},
        ],
    }]
    z_dual_mix = b.build_pair(st_dual_mix)[0].curiosity_state[:V414_CUR_PROC_DIM]
    assert z_dual_mix[8] > 0.0 and z_dual_mix[10] == 0.0
    st_dual_oven = json.loads(json.dumps(st_dual_mix))
    st_dual_oven["items"][0]["host_id"] = 107
    st_dual_oven["items"][0]["host_kind"] = "cooker_station"
    z_dual_oven = b.build_pair(st_dual_oven)[0].curiosity_state[:V414_CUR_PROC_DIM]
    assert z_dual_oven[10] > 0.0, "Dual-handler utensil_mixer_01 placed in Oven must advance mix_on_stg2 (dim 10)!"

    # Finishing baking advances z[13] & z[14] > 0!
    st_baked = json.loads(json.dumps(st_on_oven))
    st_baked["items"][0]["cook_progress"] = 12.0
    st_baked["items"][0]["is_cooked"] = True
    z_baked = b.build_pair(st_baked)[0].curiosity_state[:V414_CUR_PROC_DIM]
    assert z_baked[13] > 0.0 and z_baked[14] > 0.0


def test_v414_factored_curiosity_zero_cartesian_resurrection():
    """Theorem 4 (4-way): Chopping, cooking/mixing, plating, and topology NEVER resurrect each other."""
    slices = V414_CUR_SLICES
    tr = FactoredEpisodicNoveltyTracker(num_envs=1, slices=slices, weights=(0.5, 1.0, 1.2, 1.0))
    rnd = FactoredRNDModule(slices=slices, weights=(0.5, 1.0, 1.2, 1.0), feat_dim=128)

    z0 = np.zeros(NATIVE_CURIOSITY_DIM, dtype=np.float32)
    z_chop1 = z0.copy(); z_chop1[1] = 0.5; z_chop1[2] = 0.5
    z_chop1_mix1 = z_chop1.copy(); z_chop1_mix1[4] = 0.5; z_chop1_mix1[7] = 0.25
    z_chop0_mix1 = z0.copy(); z_chop0_mix1[4] = 0.5; z_chop0_mix1[7] = 0.25
    z_chop1_mix1_topo1 = z_chop1_mix1.copy(); z_chop1_mix1_topo1[34] = 1.0

    tr.seed_one(0, z0)
    # Step 1: chop 0 -> chop1 (Channel 0 novel!)
    r1, ch1 = tr.score_transition_one(0, z0, z_chop1, [1.0, 1.0, 1.0, 1.0])
    assert ch1[0] > 0.0 and ch1[1] == 0.0 and ch1[2] == 0.0 and ch1[3] == 0.0 and r1 > 0.0

    # Step 2: start mixing while chopped stays chop1 (ONLY Channel 1 fires!)
    r2, ch2 = tr.score_transition_one(0, z_chop1, z_chop1_mix1, [1.0, 1.0, 1.0, 1.0])
    assert ch2[0] == 0.0 and ch2[1] > 0.0 and ch2[2] == 0.0 and ch2[3] == 0.0 and r2 > 0.0

    # Step 3: chop returns to 0 while mixing stays mix1 (chop=0 ALREADY seen in Channel 0 -> 0.0!)
    r3, ch3 = tr.score_transition_one(0, z_chop1_mix1, z_chop0_mix1, [1.0, 1.0, 1.0, 1.0])
    assert r3 == 0.0 and all(x == 0.0 for x in ch3), f"Chopping resurrected by mixing! ch3={ch3}"

    # Step 4: chop returns to chop1 while mixing stays mix1 (chop1 ALREADY seen in Channel 0 -> 0.0!)
    r4, ch4 = tr.score_transition_one(0, z_chop0_mix1, z_chop1_mix1, [1.0, 1.0, 1.0, 1.0])
    assert r4 == 0.0 and all(x == 0.0 for x in ch4), f"Chopping resurrected by mixing! ch4={ch4}"

    # Step 5: topo flips 0 -> 1 (ONLY Channel 3 fires!)
    r5, ch5 = tr.score_transition_one(0, z_chop1_mix1, z_chop1_mix1_topo1, [1.0, 1.0, 1.0, 1.0])
    assert ch5[0] == 0.0 and ch5[1] == 0.0 and ch5[2] == 0.0 and ch5[3] > 0.0 and r5 > 0.0

    # Verify FactoredRNDModule forward + predictor update runs cleanly across all 4 channels
    z_batch = torch.from_numpy(np.stack([z0, z_chop1, z_chop1_mix1, z_chop1_mix1_topo1], axis=0))
    rnd.warmup_stats(z_batch)
    mods = rnd.compute_modulators(z_batch)
    assert len(mods) == 4 and all(m.shape == (4,) and torch.all(m >= 1.0) for m in mods)
    loss = rnd.update_predictors(z_batch, [np.array([0, 1, 0, 0]), np.array([0, 0, 1, 0]), np.array([0, 0, 0, 0]), np.array([0, 0, 0, 1])])
    assert np.isfinite(loss)


def test_v414_curiosity_end_to_end_monotonic_shuttle_topology():
    """Verify monotonic topology channel fires cleanly on shuttle boarding -> >=2.5m ride -> cross-chef arrival, and never regresses."""
    li = _cake_level_info()
    b = NativeObsBuilderV4(li, obs_version="v414")
    base = _rich_cake_state()
    base["players"][0]["held"] = None
    # Start: cooked plate on static counter reachable only by chef 0 (p_int=1)
    plate = {
        "id": 601, "name": "Plate", "kind": "plate", "pos": [1.0, 0.0, 2.0],
        "host_id": 106, "host_kind": "counter", "host_is_dyn": False, "p_int": 1,
        "contents": [{
            "kind": "CookedCompositeAssembledNode", "cooking_step": "OvenCakeTin", "progress": "Cooked",
            "children": [{"kind": "ingredient", "name": "Flour"}],
        }],
    }
    base["items"] = [plate]
    c0 = b.build_pair(base)[0].curiosity_state
    assert np.all(c0[34:46] == 0.0)

    # Step 1: place plate onto dynamic shuttle at x=2.0 -> ever_on_dyn[2,3] flip 0->1
    st1 = json.loads(json.dumps(base))
    st1["items"][0]["host_is_dyn"] = True
    st1["items"][0]["pos"] = [2.0, 0.0, 2.0]
    c1 = b.build_pair(st1)[0].curiosity_state
    assert c1[36] == 1.0 and c1[37] == 1.0 and c1[44] == 0.0 and c1[40] == 0.0

    # Step 2: shuttle rides 3.0m across gap -> ever_dyn_moved[2,3] flip 0->1
    st2 = json.loads(json.dumps(st1))
    st2["items"][0]["pos"] = [5.0, 0.0, 2.0]
    c2 = b.build_pair(st2)[0].curiosity_state
    assert c2[44] == 1.0 and c2[45] == 1.0 and c2[40] == 0.0

    # Step 3: shuttle docks on chef 1's island (p_int=2) -> ever_transferred[2,3] flip 0->1
    st3 = json.loads(json.dumps(st2))
    st3["items"][0]["p_int"] = 2
    c3 = b.build_pair(st3)[0].curiosity_state
    assert c3[40] == 1.0 and c3[41] == 1.0

    # Step 4: returning plate back to chef 0's static counter NEVER decreases monotonic bits (zero ping-pong!)
    c4 = b.build_pair(base)[0].curiosity_state
    assert np.all(c4[34:46] >= c3[34:46]) and np.array_equal(c4[34:46], c3[34:46])


def test_v414_ev_debiased_advantage_rms_corrects_inflation_and_bounds_zero_delivery():
    """Theorem 5: RunningAdvantageRMS corrects sqrt((1-EV_int)/(1-EV_ext)) inflation and stays bounded when adv_ext == 0."""
    rng = np.random.default_rng(0)
    sigma_ext, sigma_int = 6.0, 1.5
    ev_ext, ev_int = 0.95, 0.36
    beta = 0.35

    # Construct advantages matching EV_ext=0.95 (std = sqrt(0.05)*sigma_ext) and EV_int=0.36 (std = sqrt(0.64)*sigma_int)
    adv_ext = rng.normal(0.0, np.sqrt(1.0 - ev_ext) * sigma_ext, size=(96, 64)).astype(np.float32)
    adv_int = rng.normal(0.0, np.sqrt(1.0 - ev_int) * sigma_int, size=(96, 64)).astype(np.float32)

    # Legacy PopArt return-std scaling: effective ratio inflates > 3.2x nominal beta!
    old_ratio = (beta * np.sqrt(np.mean((adv_int / sigma_int) ** 2))) / np.sqrt(np.mean((adv_ext / sigma_ext) ** 2))
    assert old_ratio > 3.2 * beta

    # v4.14 EV-debiased RunningAdvantageRMS with 0.25*sigma floor
    rms_e = RunningAdvantageRMS(beta=0.5)
    rms_i = RunningAdvantageRMS(beta=0.5)
    rms_e.update(adv_ext)
    rms_i.update(adv_int)
    eff_e = rms_e.effective_scale(sigma_ext, floor_frac=0.25)
    eff_i = rms_i.effective_scale(sigma_int, floor_frac=0.25)
    new_ratio = (beta * np.sqrt(np.mean((adv_int / eff_i) ** 2))) / np.sqrt(np.mean((adv_ext / eff_e) ** 2))
    assert 0.9 * beta <= new_ratio <= 1.25 * beta, f"Expected ~beta={beta}, got {new_ratio}"

    # Zero-delivery batch: adv_ext == 0 -> effective_scale strictly floored at 0.25 * sigma_ext (no div-by-zero blowup)
    rms_zero = RunningAdvantageRMS(beta=0.02)
    rms_zero.update(np.zeros((96, 64), dtype=np.float32))
    assert abs(rms_zero.effective_scale(sigma_ext, floor_frac=0.25) - 0.25 * sigma_ext) < 1e-6


def test_v414_episodic_int_gae_blocks_cross_scene_leakage():
    """Theorem 6: Episodic adv_int never bootstraps across scene switches on terminated episodes."""
    r = np.array([[0.5, 0.5], [1.0, 1.0], [0.0, 0.0]], dtype=np.float32)
    v = np.array([[0.2, 0.2], [0.4, 0.4], [999.0, 999.0]], dtype=np.float32)
    last_v = np.zeros(2, dtype=np.float32)
    term = np.array([[False, False], [True, False], [False, False]], dtype=bool)
    trunc = np.array([[False, False], [False, True], [False, False]], dtype=bool)
    fv = np.array([[0.0, 0.0], [888.0, 2.0], [0.0, 0.0]], dtype=np.float32)

    adv_ep, ret_ep = compute_gae_vec_exact(r, v, last_v, term, trunc, fv, gamma=0.9, lam=0.95)
    # Terminated env 0 at t=1: ret = 1.0 (completely isolated from next scene's v=999.0!)
    assert abs(ret_ep[1, 0] - 1.0) < 1e-5
    # Truncated env 1 at t=1: bootstraps final_v=2.0 -> ret = 1.0 + 0.9*2.0 = 2.8 (isolated from v=999.0!)
    assert abs(ret_ep[1, 1] - 2.8) < 1e-5


def test_v414_async_and_sync_shm_layouts():
    """Verify 8-byte alignment and zero overlap for D_ENT_V414=184 SHM layouts."""
    for nbytes, layout in (_shm_layout(8, d_ent=D_ENT_V414), async_traj_shm_layout(8, 16, 64, d_ent=D_ENT_V414)):
        assert nbytes > 0
        assert layout["entities"][1][-1] == D_ENT_V414
        intervals = []
        for name, (off, shape, dtype) in layout.items():
            assert off % 8 == 0, f"{name} not 8-byte aligned"
            sz = int(np.prod(shape)) * np.dtype(dtype).itemsize
            intervals.append((off, off + sz, name))
        intervals.sort()
        for i in range(len(intervals) - 1):
            assert intervals[i][1] <= intervals[i + 1][0], f"Overlap: {intervals[i][2]} vs {intervals[i + 1][2]}"


def test_v414_cross_channel_kernel_binds_ingredient_to_required_cooker_under_s8():
    """Flaw #1 Fix: ThermometerPairwiseKernel binds raw/chopped/mixed entities to required chop/stg1/stg2 cookers."""
    li = {
        "scene": "s_mixed_test",
        "time_limit": 210,
        "recipes": [
            {
                "name": "Pasta_Meat",
                "tree": {
                    "type": "CompositeOrderNode", "name": "Pasta_Meat",
                    "children": [
                        {"type": "CookedCompositeOrderNode", "cooking_step": "Pot", "progress": "Cooked",
                         "children": [{"type": "IngredientOrderNode", "name": "Pasta"}]},
                        {"type": "CookedCompositeOrderNode", "cooking_step": "FryingPan", "progress": "Cooked",
                         "children": [{"type": "IngredientOrderNode", "name": "BurritoMeat"}]},
                        {"type": "IngredientOrderNode", "name": "Tortilla"},
                    ],
                },
            },
            {
                "name": "Pancake_Plain",
                "tree": {
                    "type": "CookedCompositeOrderNode", "cooking_step": "FryingPan", "progress": "Cooked",
                    "children": [{
                        "type": "MixedCompositeOrderNode", "cooking_step": "Mixer", "progress": "Mixed",
                        "children": [
                            {"type": "IngredientOrderNode", "name": "Flour"},
                            {"type": "IngredientOrderNode", "name": "Egg"},
                        ],
                    }],
                },
            },
            {
                "name": "Cake_Plain",
                "tree": {
                    "type": "CookedCompositeOrderNode", "cooking_step": "OvenCakeTin", "progress": "Cooked",
                    "children": [{
                        "type": "MixedCompositeOrderNode", "cooking_step": "Mixer", "progress": "Mixed",
                        "children": [
                            {"type": "IngredientOrderNode", "name": "Flour"},
                            {"type": "IngredientOrderNode", "name": "Egg"},
                            {"type": "IngredientOrderNode", "name": "Honeycomb"},
                        ],
                    }],
                },
            },
        ],
    }
    st = {
        "round": {"time_remaining": 180.0, "score": 0, "deliveries": 0},
        "players": [
            {"id": 901, "pos": [0.0, 0.0, 0.0], "fwd": [0.0, 0.0, 1.0], "held": None},
            {"id": 902, "pos": [2.0, 0.0, 0.0], "fwd": [0.0, 0.0, 1.0], "held": None},
        ],
        "orders": [
            {"recipe": "Pasta_Meat", "remaining": 150.0, "lifetime": 185.0},
            {"recipe": "Pancake_Plain", "remaining": 150.0, "lifetime": 185.0},
            {"recipe": "Cake_Plain", "remaining": 150.0, "lifetime": 185.0},
        ],
        "stations": [
            {"id": 101, "kind": "crate", "pos": [1.0, 0.0, 0.0], "spawns": "Pasta", "choppable": False, "p_int": 3, "p_wrk": 0, "p_thr": 0},
            {"id": 102, "kind": "crate", "pos": [2.0, 0.0, 0.0], "spawns": "BurritoMeat", "choppable": True, "p_int": 3, "p_wrk": 0, "p_thr": 0},
            {"id": 103, "kind": "crate", "pos": [3.0, 0.0, 0.0], "spawns": "Tortilla", "choppable": False, "p_int": 3, "p_wrk": 0, "p_thr": 0},
        ],
        "items": [
            {
                "id": 501, "name": "MixerBowl", "kind": "utensil", "pos": [4.0, 0.0, 0.0],
                "mix_time": 12.0, "mix_progress": 12.0, "is_mixed": True,
                "contents": [{"kind": "ingredient", "name": "Flour"}, {"kind": "ingredient", "name": "Egg"}],
            },
            {
                "id": 502, "name": "MixerBowl", "kind": "utensil", "pos": [5.0, 0.0, 0.0],
                "mix_time": 12.0, "mix_progress": 12.0, "is_mixed": True,
                "contents": [
                    {"kind": "ingredient", "name": "Flour"},
                    {"kind": "ingredient", "name": "Egg"},
                    {"kind": "ingredient", "name": "Honeycomb"},
                ],
            },
        ],
        "fires": [], "sinks": [], "platforms": [],
    }
    kern = ThermometerPairwiseKernel(MAX_ENT)
    b0 = NativeObsBuilderV4(li, obs_version="v414", slot_perm=[0, 1, 2, 3, 4, 5, 6, 7])
    obs0 = b0.build_pair(st, sym_id=0)[0]
    E0 = kern(torch.from_numpy(obs0.entities).unsqueeze(0), torch.from_numpy(obs0.entity_mask).unsqueeze(0))[0].numpy()

    ord_rows = np.where(obs0.entity_mask & (obs0.entities[:, ENT_KIND_TO_IDX["order"]] > 0.5))[0]
    o_pasta, o_pancake, o_cake = int(ord_rows[0]), int(ord_rows[1]), int(ord_rows[2])
    c_pasta = int(np.where(obs0.entity_ids == 101)[0][0])
    c_meat = int(np.where(obs0.entity_ids == 102)[0][0])
    c_tort = int(np.where(obs0.entity_ids == 103)[0][0])
    m_pan = int(np.where(obs0.entity_ids == 501)[0][0])
    m_cake = int(np.where(obs0.entity_ids == 502)[0][0])

    # Cross-channel layout [18..30]: 18=need_chop, 19..24=need_stg1[Pot..Mixer], 25..30=need_stg2[Pot..Mixer]
    assert E0[c_pasta, o_pasta, 18] == 0.0
    assert abs(E0[c_pasta, o_pasta, 19 + COOK_STEP_TO_IDX["Pot"]] - 0.25) < 1e-6
    assert E0[c_pasta, o_pasta, 19 + COOK_STEP_TO_IDX["FryingPan"]] == 0.0
    assert abs(E0[c_meat, o_pasta, 18] - 0.25) < 1e-6
    assert abs(E0[c_meat, o_pasta, 19 + COOK_STEP_TO_IDX["FryingPan"]] - 0.25) < 1e-6
    assert E0[c_meat, o_pasta, 19 + COOK_STEP_TO_IDX["Pot"]] == 0.0
    assert E0[c_tort, o_pasta, 0] > 0.0 and np.all(E0[c_tort, o_pasta, 18:31] == 0.0)
    assert E0[m_pan, o_pancake, 19 + COOK_STEP_TO_IDX["Mixer"]] == 0.0
    assert abs(E0[m_pan, o_pancake, 25 + COOK_STEP_TO_IDX["FryingPan"]] - 0.50) < 1e-6
    assert E0[m_pan, o_pancake, 25 + COOK_STEP_TO_IDX["Oven"]] == 0.0
    assert E0[m_cake, o_cake, 19 + COOK_STEP_TO_IDX["Mixer"]] == 0.0
    assert abs(E0[m_cake, o_cake, 25 + COOK_STEP_TO_IDX["Oven"]] - 0.75) < 1e-6
    assert E0[m_cake, o_cake, 25 + COOK_STEP_TO_IDX["FryingPan"]] == 0.0
    assert np.allclose(E0[o_pasta, c_pasta, 31:44], E0[c_pasta, o_pasta, 18:31], atol=1e-6)

    b1 = NativeObsBuilderV4(li, obs_version="v414", slot_perm=[5, 7, 1, 6, 0, 3, 2, 4])
    obs1 = b1.build_pair(st, sym_id=0)[0]
    E1 = kern(torch.from_numpy(obs1.entities).unsqueeze(0), torch.from_numpy(obs1.entity_mask).unsqueeze(0))[0].numpy()
    assert np.allclose(E0, E1, atol=1e-6), f"Cross-channel kernel broke S_8 invariance! max={np.abs(E0 - E1).max()}"


def test_v414_adversarial_zero_reward_hacks():
    """Adversarial audit: overmix/burn drops, trash-bin cycling, lift/drop ping-pong, and single-island drops yield 0.0."""
    li = _cake_level_info()
    b = NativeObsBuilderV4(li, obs_version="v414")
    tr = FactoredEpisodicNoveltyTracker(num_envs=1, slices=V414_CUR_SLICES, weights=(0.5, 1.0, 1.2, 1.0), monotonic=True)

    st_empty = _rich_cake_state()
    st_empty["players"][0]["held"] = None
    st_empty["items"] = []
    for s in st_empty["stations"]:
        s["p_int"] = 3
    z0 = b.build_pair(st_empty)[0].curiosity_state
    tr.seed_one(0, z0)

    st_mix2 = json.loads(json.dumps(st_empty))
    st_mix2["items"] = [
        {
            "id": 701, "name": "utensil_mixer_01", "kind": "utensil", "pos": [1.0, 0.0, 4.0],
            "host_id": 106, "host_kind": "mixing_station", "on_cooker": True, "p_int": 3,
            "mix_time": 12.0, "mix_progress": 12.0, "is_mixed": True, "cook_time": 10.0, "cook_step": "OvenCakeTin",
            "contents": [{"kind": "ingredient", "name": x} for x in ("Flour", "Egg", "Honeycomb")],
        },
        {
            "id": 702, "name": "utensil_mixer_01", "kind": "utensil", "pos": [2.0, 0.0, 4.0],
            "host_id": 106, "host_kind": "mixing_station", "on_cooker": True, "p_int": 3,
            "mix_time": 12.0, "mix_progress": 3.0, "is_mixed": False, "cook_time": 10.0, "cook_step": "OvenCakeTin",
            "contents": [{"kind": "ingredient", "name": "Flour"}],
        },
    ]
    z_mix2 = b.build_pair(st_mix2)[0].curiosity_state
    _, ch_m = tr.score_transition_one(0, z0, z_mix2, [1.0, 1.0, 1.0, 1.0])
    assert ch_m[1] > 0.0 and z_mix2[16] == 0.0

    # Attack A (OVERMIX / BURN DROP): Mixer 1 overmixes -> instantaneous counts drop -> monotonic r_int == 0.0!
    st_overmix = json.loads(json.dumps(st_mix2))
    st_overmix["items"][0]["mix_progress"] = 24.5
    st_overmix["items"][0]["is_overmixed"] = True
    z_over = b.build_pair(st_overmix)[0].curiosity_state
    r_ov, ch_ov = tr.score_transition_one(0, z_mix2, z_over, [1.0, 1.0, 1.0, 1.0])
    assert r_ov == 0.0 and all(x == 0.0 for x in ch_ov), f"Overmix burn-drop leaked curiosity: {ch_ov}"

    # Attack B (LIFT OFF SOURCE STATION -> PING-PONG): fires ONCE > 0, then 0.0 forever!
    st_lifted = json.loads(json.dumps(st_mix2))
    st_lifted["items"][0]["is_held"] = True
    st_lifted["items"][0]["host_kind"] = ""
    st_lifted["items"][0]["on_cooker"] = False
    st_lifted["players"][0]["held"] = st_lifted["items"][0]
    z_lift = b.build_pair(st_lifted)[0].curiosity_state
    assert z_lift[16] > 0.0
    _, ch_l1 = tr.score_transition_one(0, z_mix2, z_lift, [1.0, 1.0, 1.0, 1.0])
    assert ch_l1[1] > 0.0 and ch_l1[3] == 0.0, f"Single-island hold falsely fired topo or missed lift: {ch_l1}"
    r_back, _ = tr.score_transition_one(0, z_lift, z_mix2, [1.0, 1.0, 1.0, 1.0])
    r_l2, _ = tr.score_transition_one(0, z_mix2, z_lift, [1.0, 1.0, 1.0, 1.0])
    assert r_back == 0.0 and r_l2 == 0.0, f"Lift/drop ping-pong leaked curiosity: {r_back}, {r_l2}"

    # Attack C (TRASH BIN DUMP & RE-COOK): strictly 0.0!
    z_bin = b.build_pair(st_empty)[0].curiosity_state
    r_bin, _ = tr.score_transition_one(0, z_lift, z_bin, [1.0, 1.0, 1.0, 1.0])
    r_redo, _ = tr.score_transition_one(0, z_bin, z_mix2, [1.0, 1.0, 1.0, 1.0])
    assert r_bin == 0.0 and r_redo == 0.0, f"Trash-bin cycling leaked curiosity: {r_bin}, {r_redo}"

    # Attack D (SINGLE-ISLAND HOLD & DROP PLATE + COOKER MODALITY DIVERSITY)
    st_pl_held = json.loads(json.dumps(st_empty))
    pl_obj = {
        "id": 709, "name": "Plate", "kind": "plate", "pos": [1.0, 0.0, 1.0], "p_int": 3, "is_held": True,
        "contents": [
            {"kind": "CookedCompositeAssembledNode", "cooking_step": "Pot", "progress": "Cooked",
             "children": [{"kind": "ingredient", "name": "Flour"}]},
            {"kind": "CookedCompositeAssembledNode", "cooking_step": "FryingPan", "progress": "Cooked",
             "children": [{"kind": "ingredient", "name": "Egg"}]},
        ],
    }
    st_pl_held["items"] = [pl_obj]
    st_pl_held["players"][0]["held"] = pl_obj
    b.build_pair(st_pl_held)
    st_pl_drop = json.loads(json.dumps(st_pl_held))
    st_pl_drop["items"][0]["is_held"] = False
    st_pl_drop["players"][0]["held"] = None
    z_pd = b.build_pair(st_pl_drop)[0].curiosity_state
    assert np.all(z_pd[38:42] == 0.0), f"Single-island hold->drop spuriously triggered _ever_transferred: {z_pd[38:42]}"
    assert abs(z_pd[28] - (2.0 / 3.0)) < 1e-5, f"Expected max_plate_cook_mods=2/3, got {z_pd[28]}"

    # Cooker modality diversity: 2x FryingPan < (Pot + FryingPan) on dims [17, 18]
    b_pan = NativeObsBuilderV4(li, obs_version="v414")
    st_2pan = json.loads(json.dumps(st_empty))
    st_2pan["items"] = [
        {"id": 801, "name": "Pan1", "kind": "utensil", "pos": [1.0, 0.0, 4.0], "on_cooker": True,
         "cook_time": 10.0, "cook_progress": 10.0, "cook_step": "FryingPan", "is_cooked": True,
         "contents": [{"kind": "ingredient", "name": "Egg"}]},
        {"id": 802, "name": "Pan2", "kind": "utensil", "pos": [2.0, 0.0, 4.0], "on_cooker": True,
         "cook_time": 10.0, "cook_progress": 10.0, "cook_step": "FryingPan", "is_cooked": True,
         "contents": [{"kind": "ingredient", "name": "Carrot"}]},
    ]
    z_2pan = b_pan.build_pair(st_2pan)[0].curiosity_state
    b_both = NativeObsBuilderV4(li, obs_version="v414")
    st_both = json.loads(json.dumps(st_2pan))
    st_both["items"][1]["cook_step"] = "Pot"
    z_both = b_both.build_pair(st_both)[0].curiosity_state
    assert z_both[17] > z_2pan[17] and z_both[18] > z_2pan[18]


def test_v414_moving_platform_boarding_mask_and_monotonic_curiosity():
    """Flaw #3 Fix: Station-less PilotMovement platforms emit clickable board action & monotonic boarding curiosity."""
    li = _cake_level_info()
    b = NativeObsBuilderV4(li, obs_version="v414")
    st = _rich_cake_state()
    st["players"][0]["held"] = None
    st["items"] = []
    st["platforms"] = [{
        "id": 888, "name": "MovingSection", "is_rot": False,
        "pos": [3.0, 0.0, 2.0], "board_pos": [3.0, 0.0, 2.0],
        "init_pos": [3.0, 0.0, 2.0], "p_int": 1, "on_mask": 0,
    }]
    pair0 = b.build_pair(st, sym_id=0)
    idx0 = int(np.where(pair0[0].entity_ids == 888)[0][0])
    idx1 = int(np.where(pair0[1].entity_ids == 888)[0][0])
    assert pair0[0].action_mask[idx0 * NUM_ENTITY_SKILLS + 0], "Chef 0 must have legal INTERACT to board docked platform!"
    assert not pair0[1].action_mask[idx1 * NUM_ENTITY_SKILLS + 0], "Chef 1 must NOT be allowed to board unreachable platform!"
    assert pair0[0].curiosity_state[46] == 0.0 and pair0[0].curiosity_state[47] == 0.0

    st_on = json.loads(json.dumps(st))
    st_on["platforms"][0]["on_mask"] = 1
    st_on["platforms"][0]["p_int"] = 0
    pair_on = b.build_pair(st_on, sym_id=0)
    idx_on = int(np.where(pair_on[0].entity_ids == 888)[0][0])
    assert not pair_on[0].action_mask[idx_on * NUM_ENTITY_SKILLS + 0], "Already-on-platform chef should not re-click board!"
    assert pair_on[0].curiosity_state[46] == 1.0 and pair_on[0].curiosity_state[47] == 0.0

    pair_off = b.build_pair(st, sym_id=0)
    assert pair_off[0].curiosity_state[46] == 1.0

    b2 = NativeObsBuilderV4(li, obs_version="v414")
    st_mp5 = json.loads(json.dumps(st))
    st_mp5["platforms"][0]["on_mask"] = 3
    st_mp5["platforms"][0]["p_int"] = 0
    assert np.all(b2.build_pair(st_mp5, sym_id=0)[0].curiosity_state[46:48] == 0.0)

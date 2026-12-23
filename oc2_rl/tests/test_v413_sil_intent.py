"""v4.13 unit tests: teammate-intent token features, function-preserving warm start, and PLR frontier scenes."""
from __future__ import annotations

import numpy as np
import torch

from oc2_rl.real_native.native_model import NativeRealMAPPOAgent
from oc2_rl.real_native.native_obs import (
    D_ENT,
    D_ENT_V412,
    D_GLOB,
    EGO_GRID_C,
    EGO_GRID_SZ,
    ENT_KIND_TO_IDX,
    INTENT_MATE_DX,
    INTENT_MATE_SKILL0,
    INTENT_MATE_STATUS,
    INTENT_MATE_WAIT,
    INTENT_SELF,
    MAX_ACTIONS,
    MAX_ENT,
    NATIVE_CURIOSITY_DIM,
    OP_INTERACT,
    OP_RAW_MOVE,
    OP_THROW_AT,
    OP_WAIT,
    OP_WORK,
    NativeObsV4,
    apply_intent_features,
)
from oc2_rl.real_native.train_native_real import adapt_state_dict_for_warm_start

H = 32


def _fake_obs(eids, kinds):
    ent = np.zeros((MAX_ENT, D_ENT), dtype=np.float32)
    em = np.zeros(MAX_ENT, dtype=bool)
    ids = np.zeros(MAX_ENT, dtype=np.int64)
    for i, (e, k) in enumerate(zip(eids, kinds)):
        ent[i, ENT_KIND_TO_IDX[k]] = 1.0
        em[i] = True
        ids[i] = e
    return NativeObsV4(
        ego_grid=np.zeros((EGO_GRID_C, EGO_GRID_SZ, EGO_GRID_SZ), np.float32),
        entities=ent, entity_mask=em, entity_ids=ids,
        globals_vec=np.zeros(D_GLOB, np.float32),
        action_mask=np.ones(MAX_ACTIONS, bool),
        curiosity_state=np.zeros(NATIVE_CURIOSITY_DIM, np.float32),
    )


def test_d_ent_grew_by_intent_dims():
    assert D_ENT == D_ENT_V412 + 8


def test_intent_features_mark_teammate_and_self_targets():
    # chef0 sees: self(0), teammate(pid 902), crate 11, board 12 ; chef1 sees: self, teammate(pid 901), board 12, crate 11
    o0 = _fake_obs([0, 902, 11, 12], ["self", "teammate", "crate", "chopping_board"])
    o1 = _fake_obs([0, 901, 12, 11], ["self", "teammate", "chopping_board", "crate"])
    acts = ((OP_WORK, 12, 0.0, 0.0), (OP_INTERACT, 11, 0.0, 0.0))
    apply_intent_features([o0, o1], acts, ["working", "moving"], (901, 902), sym_id=0)
    e0, e1 = o0.entities, o1.entities
    # chef0's view: teammate (chef1) INTERACT-targets crate 11 (row 2), in progress -> 1.0
    assert e0[2, INTENT_MATE_SKILL0 + 0] == 1.0 and e0[3, INTENT_MATE_SKILL0:INTENT_MATE_SKILL0 + 3].sum() == 0
    # chef0's own WORK target: board 12 (row 3)
    assert e0[3, INTENT_SELF] == 1.0 and e0[2, INTENT_SELF] == 0.0
    # chef1's view: teammate (chef0) WORK-targets board 12 (row 2 in chef1's list)
    assert e1[2, INTENT_MATE_SKILL0 + 1] == 1.0
    assert e1[3, INTENT_SELF] == 1.0
    # teammate token status
    assert e0[1, INTENT_MATE_STATUS] == 1.0 and e1[1, INTENT_MATE_STATUS] == 1.0


def test_intent_features_throw_to_me_wait_and_rawmove():
    o0 = _fake_obs([0, 902, 11], ["self", "teammate", "crate"])
    o1 = _fake_obs([0, 901, 11], ["self", "teammate", "crate"])
    # chef1 throws to chef0 (target = chef0's player id); chef0 raw-moves east
    acts = ((OP_RAW_MOVE, 0, 1.0, 0.0), (OP_THROW_AT, 901, 0.0, 0.0))
    apply_intent_features([o0, o1], acts, ["moving", "stalled"], (901, 902), sym_id=0)
    assert o0.entities[0, INTENT_MATE_SKILL0 + 2] == 0.5  # stalled -> 0.5 strength, marked on MY self token
    assert o0.entities[1, INTENT_MATE_STATUS] == -1.0
    assert o1.entities[1, INTENT_MATE_DX] == 1.0
    # re-application clears stale marks
    apply_intent_features([o0, o1], ((OP_WAIT, 0, 0.0, 0.0), (OP_WAIT, 0, 0.0, 0.0)), ["", ""], (901, 902), 0)
    assert o0.entities[:, INTENT_MATE_SKILL0:].sum() == 1.0  # only teammate WAIT flag
    assert o0.entities[1, INTENT_MATE_WAIT] == 1.0


def _agent():
    torch.manual_seed(0)
    return NativeRealMAPPOAgent(d_model=48, n_heads=4, actor_layers=2, critic_d_model=32, critic_layers=1, hidden_dim=H)


def test_warm_start_padding_is_function_preserving():
    agent = _agent()
    old_sd = {k: v.clone() for k, v in agent.state_dict().items()}
    for k in list(old_sd):
        if k.endswith("ent_proj.0.weight"):
            old_sd[k] = old_sd[k][:, :D_ENT_V412].contiguous()
    new_sd = adapt_state_dict_for_warm_start(old_sd, agent, tag="t")
    agent.load_state_dict(new_sd)
    agent.eval()
    E = 3
    ego = torch.randn(E * 2, EGO_GRID_C, EGO_GRID_SZ, EGO_GRID_SZ)
    ent = torch.randn(E * 2, MAX_ENT, D_ENT)
    em = torch.ones(E * 2, MAX_ENT, dtype=torch.bool)
    g = torch.randn(E * 2, D_GLOB)
    h = torch.zeros(1, E * 2, H)
    with torch.no_grad():
        l1, _, _ = agent.actor.forward_seq(ego[:, None], ent[:, None], em[:, None], g[:, None], h)
        v1 = agent.critic_values(ego.view(E, 2, *ego.shape[1:]), ent.view(E, 2, *ent.shape[1:]), em.view(E, 2, -1), g.view(E, 2, -1))[0]
        ent2 = ent.clone()
        ent2[..., D_ENT_V412:] = torch.randn_like(ent2[..., D_ENT_V412:]) * 5.0
        l2, _, _ = agent.actor.forward_seq(ego[:, None], ent2[:, None], em[:, None], g[:, None], h)
        v2 = agent.critic_values(ego.view(E, 2, *ego.shape[1:]), ent2.view(E, 2, *ent2.shape[1:]), em.view(E, 2, -1), g.view(E, 2, -1))[0]
    assert torch.allclose(l1, l2, atol=1e-5) and torch.allclose(v1, v2, atol=1e-5)


def test_plr_frontier_scenes_include_uniced_holdouts():
    from oc2_rl.real_native.real_plr import RealCampaignPLR
    plr = RealCampaignPLR(tiers=[["a", "b"], ["c", "d"]], start_unlocked_tiers=2)
    for _ in range(12):
        plr.record_episode("a", 50.0, 2.0)
        plr.record_episode("b", -150.0, 0.0)
    assert set(plr.frontier_scenes()) == {"c", "d", "b"}

"""Unit tests for v4.14 throughput optimizations:
  1. Dynamic conservative token width K_batch + precomputed ThermometerPairwiseKernel edges
     produce bit/FP32-equivalent Actor logits, Critic values, and gradients vs full K=96.
  2. Fast trajectory-level FactoredEpisodicNoveltyTracker.advance_trajectory is bit-identical
     to step-by-step advance_one across multi-episode done boundaries.
  3. AsyncNativeV4Pool TRAJ_READY sender/receiver tuple arity & slot-major chunk ordering parity.
"""
from __future__ import annotations

import ast
import inspect
import numpy as np
import torch

from oc2_rl.algo.curiosity import FactoredEpisodicNoveltyTracker
from oc2_rl.real_native import async_env
from oc2_rl.real_native.native_model import NativeRealMAPPOAgent
from oc2_rl.real_native.native_obs import (
    D_ENT_V414,
    D_GLOB,
    EGO_GRID_C,
    EGO_GRID_SZ,
    MAX_ACTIONS,
    MAX_ENT,
    NUM_ENTITY_SKILLS,
)


def _make_synthetic_batch(B: int, L: int, valid_k: int, seed: int = 123):
    g = torch.Generator().manual_seed(seed)
    ego = torch.randn((B, L, 2, EGO_GRID_C, EGO_GRID_SZ, EGO_GRID_SZ), generator=g)
    ent = torch.zeros((B, L, 2, MAX_ENT, D_ENT_V414), dtype=torch.float32)
    ent[:, :, :, :valid_k, :72] = torch.randn((B, L, 2, valid_k, 72), generator=g)
    # Discrete thermometer multiset channels [72:184] (qty in {0..3}, binary flags in {0,1})
    ent[:, :, :, :valid_k, 72:80] = torch.randint(0, 4, (B, L, 2, valid_k, 8), generator=g).float()
    ent[:, :, :, :valid_k, 80:184] = torch.randint(0, 2, (B, L, 2, valid_k, 104), generator=g).float()
    em = torch.zeros((B, L, 2, MAX_ENT), dtype=torch.bool)
    em[:, :, :, :valid_k] = True
    # Put non-zero garbage in padded slots to prove masking + K_batch trimming ignore them identically
    ent[:, :, :, valid_k:, :] = 9.0
    gv = torch.randn((B, L, 2, D_GLOB), generator=g)
    am = torch.zeros((B, L, 2, MAX_ACTIONS), dtype=torch.bool)
    am[:, :, :, : valid_k * NUM_ENTITY_SKILLS] = torch.rand((B, L, 2, valid_k * NUM_ENTITY_SKILLS), generator=g) > 0.5
    am[:, :, :, MAX_ENT * NUM_ENTITY_SKILLS :] = True
    h0 = torch.randn((1, B * 2, 256), generator=g)
    rst = (torch.rand((B, L), generator=g) > 0.85).float()
    return ego, ent, em, gv, am, h0, rst


def test_trimmed_k_and_precomputed_edges_exact_parity():
    torch.manual_seed(7)
    agent = NativeRealMAPPOAgent(sk_equivariant=True)
    agent.eval()

    B, L, valid_k, K_batch = 3, 8, 52, 72
    ego, ent, em, gv, am, h0, rst = _make_synthetic_batch(B, L, valid_k)

    # Full K=96 reference path (recomputing pair_kernel internally)
    mb_ego = ego.transpose(1, 2).reshape(B * 2, L, EGO_GRID_C, EGO_GRID_SZ, EGO_GRID_SZ)
    mb_ent = ent.transpose(1, 2).reshape(B * 2, L, MAX_ENT, D_ENT_V414)
    mb_em = em.transpose(1, 2).reshape(B * 2, L, MAX_ENT)
    mb_gv = gv.transpose(1, 2).reshape(B * 2, L, D_GLOB)
    mb_rst = rst.unsqueeze(1).expand(B, 2, L).reshape(B * 2, L)
    mb_am = am.transpose(1, 2).reshape(B * 2, L, MAX_ACTIONS)

    with torch.no_grad():
        lg_full, _, hn_full = agent.actor.forward_seq(mb_ego, mb_ent, mb_em, mb_gv, h0, resets=mb_rst)
        ve_full, vi_full = agent.critic_values(
            ego.reshape(B * L, 2, EGO_GRID_C, EGO_GRID_SZ, EGO_GRID_SZ),
            ent.reshape(B * L, 2, MAX_ENT, D_ENT_V414),
            em.reshape(B * L, 2, MAX_ENT),
            gv.reshape(B * L, 2, D_GLOB),
        )

    # Trimmed K_batch=72 + precomputed bfloat16 pairwise edges (exact representation for n/4 in [0, 2]!)
    ent_k = ent[:, :, :, :K_batch, :]
    em_k = em[:, :, :, :K_batch]
    with torch.no_grad():
        v_flat = em_k.reshape(B * L * 2, K_batch).clone()
        v_flat[:, 0] = True
        edges_bf16 = agent.actor.pair_kernel(ent_k.reshape(B * L * 2, K_batch, D_ENT_V414), v_flat).to(torch.bfloat16)
        edges_bt2 = edges_bf16.view(B, L, 2, K_batch, K_batch, 44)

        mb_ent_k = ent_k.transpose(1, 2).reshape(B * 2, L, K_batch, D_ENT_V414)
        mb_em_k = em_k.transpose(1, 2).reshape(B * 2, L, K_batch)
        mb_edges = edges_bt2.transpose(1, 2).reshape(B * 2, L, K_batch, K_batch, 44)
        lg_fast, _, hn_fast = agent.actor.forward_seq(
            mb_ego, mb_ent_k, mb_em_k, mb_gv, h0, resets=mb_rst, precomputed_edges=mb_edges
        )
        ve_fast, vi_fast = agent.critic_values(
            ego.reshape(B * L, 2, EGO_GRID_C, EGO_GRID_SZ, EGO_GRID_SZ),
            ent_k.reshape(B * L, 2, K_batch, D_ENT_V414),
            em_k.reshape(B * L, 2, K_batch),
            gv.reshape(B * L, 2, D_GLOB),
            precomputed_edges0=edges_bt2[:, :, 0].reshape(B * L, K_batch, K_batch, 44),
        )

    # Valid action probabilities, escape logits, hidden state, and critic values must match to FP32 tolerance!
    assert lg_fast.shape == (B * 2, L, MAX_ACTIONS)
    probs_full = torch.softmax(lg_full.masked_fill(~mb_am, -1e9), dim=-1)
    probs_fast = torch.softmax(lg_fast.masked_fill(~mb_am, -1e9), dim=-1)
    assert float((probs_full - probs_fast).abs().max()) < 1e-5
    assert float((hn_full - hn_fast).abs().max()) < 1e-5
    assert float((ve_full - ve_fast).abs().max()) < 1e-5
    assert float((vi_full - vi_fast).abs().max()) < 1e-5


def test_trimmed_k_backward_gradients_match():
    torch.manual_seed(11)
    agent_ref = NativeRealMAPPOAgent(sk_equivariant=True)
    agent_fast = NativeRealMAPPOAgent(sk_equivariant=True)
    agent_fast.load_state_dict(agent_ref.state_dict())

    B, L, valid_k, K_batch = 2, 4, 40, 72
    ego, ent, em, gv, am, h0, rst = _make_synthetic_batch(B, L, valid_k, seed=99)
    mb_ego = ego.transpose(1, 2).reshape(B * 2, L, EGO_GRID_C, EGO_GRID_SZ, EGO_GRID_SZ)
    mb_gv = gv.transpose(1, 2).reshape(B * 2, L, D_GLOB)
    mb_rst = rst.unsqueeze(1).expand(B, 2, L).reshape(B * 2, L)
    mb_am = am.transpose(1, 2).reshape(B * 2, L, MAX_ACTIONS)

    # Full K=96 backward
    lg1, _, _ = agent_ref.actor.forward_seq(
        mb_ego, ent.transpose(1, 2).reshape(B * 2, L, MAX_ENT, D_ENT_V414),
        em.transpose(1, 2).reshape(B * 2, L, MAX_ENT), mb_gv, h0, resets=mb_rst,
    )
    ve1, vi1 = agent_ref.critic_values(
        ego.reshape(B * L, 2, EGO_GRID_C, EGO_GRID_SZ, EGO_GRID_SZ),
        ent.reshape(B * L, 2, MAX_ENT, D_ENT_V414),
        em.reshape(B * L, 2, MAX_ENT),
        gv.reshape(B * L, 2, D_GLOB),
    )
    loss1 = torch.log_softmax(lg1.masked_fill(~mb_am, -1e9), dim=-1)[mb_am].mean() + ve1.mean() + vi1.mean()
    loss1.backward()

    # Trimmed K=72 + precomputed edges backward
    ent_k = ent[:, :, :, :K_batch, :]
    em_k = em[:, :, :, :K_batch]
    with torch.no_grad():
        v_flat = em_k.reshape(B * L * 2, K_batch).clone()
        v_flat[:, 0] = True
        edges_bt2 = agent_fast.actor.pair_kernel(
            ent_k.reshape(B * L * 2, K_batch, D_ENT_V414), v_flat
        ).to(torch.bfloat16).view(B, L, 2, K_batch, K_batch, 44)

    lg2, _, _ = agent_fast.actor.forward_seq(
        mb_ego, ent_k.transpose(1, 2).reshape(B * 2, L, K_batch, D_ENT_V414),
        em_k.transpose(1, 2).reshape(B * 2, L, K_batch), mb_gv, h0, resets=mb_rst,
        precomputed_edges=edges_bt2.transpose(1, 2).reshape(B * 2, L, K_batch, K_batch, 44),
    )
    ve2, vi2 = agent_fast.critic_values(
        ego.reshape(B * L, 2, EGO_GRID_C, EGO_GRID_SZ, EGO_GRID_SZ),
        ent_k.reshape(B * L, 2, K_batch, D_ENT_V414),
        em_k.reshape(B * L, 2, K_batch),
        gv.reshape(B * L, 2, D_GLOB),
        precomputed_edges0=edges_bt2[:, :, 0].reshape(B * L, K_batch, K_batch, 44),
    )
    loss2 = torch.log_softmax(lg2.masked_fill(~mb_am, -1e9), dim=-1)[mb_am].mean() + ve2.mean() + vi2.mean()
    loss2.backward()

    for (n1, p1), (n2, p2) in zip(agent_ref.named_parameters(), agent_fast.named_parameters()):
        assert n1 == n2
        assert (p1.grad is None) == (p2.grad is None)
        if p1.grad is not None:
            assert float((p1.grad - p2.grad).abs().max()) < 1e-4, f"grad mismatch on {n1}"


def test_factored_curiosity_advance_trajectory_bit_identical():
    rng = np.random.RandomState(42)
    slices = ((0, 4), (4, 20), (20, 32), (32, 48))
    weights = (0.3, 1.0, 1.5, 1.0)
    T, B, D = 96, 8, 48

    tr_ref = FactoredEpisodicNoveltyTracker(num_envs=B, slices=slices, weights=weights, monotonic=True)
    tr_fast = FactoredEpisodicNoveltyTracker(num_envs=B, slices=slices, weights=weights, monotonic=True)

    # Sparse milestone jumps + occasional decreases + multiple done boundaries (including t=0 and t=T-1)
    z_before = np.zeros((T, B, D), dtype=np.float32)
    z_after = np.zeros((T, B, D), dtype=np.float32)
    done = np.zeros((T, B), dtype=bool)
    last_z = rng.uniform(0.0, 0.2, size=(B, D)).astype(np.float32)
    for b in range(B):
        cur = rng.uniform(0.0, 0.1, size=(D,)).astype(np.float32)
        for t in range(T):
            z_before[t, b] = cur
            nxt = cur.copy()
            if rng.rand() < 0.12:
                idx = rng.randint(0, D)
                nxt[idx] += float(rng.choice([0.0004, 0.05, 0.25, -0.1]))
                nxt[idx] = max(0.0, nxt[idx])
            z_after[t, b] = nxt
            if (t == 0 and b == 0) or (t == T - 1 and b == 1) or (rng.rand() < 0.03):
                done[t, b] = True
                cur = rng.uniform(0.0, 0.1, size=(D,)).astype(np.float32)
            else:
                cur = nxt

    z_eff_ref = np.zeros_like(z_after)
    chg_ref = [np.zeros((T, B), dtype=np.float32) for _ in slices]
    z_eff_fast = np.zeros_like(z_after)
    chg_fast = [np.zeros((T, B), dtype=np.float32) for _ in slices]

    for b in range(B):
        tr_ref.seed_hwm_one(b, z_before[0, b])
        tr_fast.seed_hwm_one(b, z_before[0, b])
        for t in range(T):
            ze, ch = tr_ref.advance_one(b, z_before[t, b], z_after[t, b])
            z_eff_ref[t, b] = ze
            for g_i, cf in enumerate(ch):
                if cf:
                    chg_ref[g_i][t, b] = 1.0
            if done[t, b]:
                tr_ref.reset_hwm_env(b)
                tr_ref.seed_hwm_one(b, z_before[t + 1, b] if (t + 1 < T) else last_z[b])

        tr_fast.advance_trajectory(b, z_before[:, b], z_after[:, b], done[:, b], last_z[b], z_eff_fast, chg_fast, b)

    np.testing.assert_array_equal(z_eff_ref, z_eff_fast)
    for g_i in range(len(slices)):
        np.testing.assert_array_equal(chg_ref[g_i], chg_fast[g_i])
        np.testing.assert_array_equal(tr_ref._hwm[g_i], tr_fast._hwm[g_i])


def test_async_env_traj_ready_tuple_arity_matches():
    """Guard against TRAJ_READY sender/receiver tuple unpack mismatch in async_env.py."""
    src = inspect.getsource(async_env)
    tree = ast.parse(src)
    send_arities = []
    recv_arities = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "send":
            if node.args and isinstance(node.args[0], ast.Tuple) and node.args[0].elts:
                first = node.args[0].elts[0]
                if isinstance(first, ast.Constant) and first.value == "TRAJ_READY":
                    send_arities.append(len(node.args[0].elts))
        if isinstance(node, ast.If):
            test = node.test
            if (
                isinstance(test, ast.Compare)
                and isinstance(test.left, ast.Name)
                and test.left.id == "tag"
                and len(test.comparators) == 1
                and isinstance(test.comparators[0], ast.Constant)
                and test.comparators[0].value == "TRAJ_READY"
            ):
                for stmt in node.body:
                    if isinstance(stmt, ast.Assign) and isinstance(stmt.value, ast.Name) and stmt.value.id == "msg":
                        if isinstance(stmt.targets[0], ast.Tuple):
                            recv_arities.append(len(stmt.targets[0].elts))
    assert send_arities and recv_arities
    assert send_arities == recv_arities

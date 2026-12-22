# Overcooked! 2 Native Real-Game RL (v4)

Train a 2-Player Co-op Multi-Agent RL policy **directly on real headless Overcooked! 2** (`0% Sim-to-Real Gap`, `100% The Bitter Lesson`: zero Python clone simulator, zero cooking heuristics, zero reward shaping, zero scripted demos, zero Dropout).

## Architecture Overview

```
Headless Linux Overcooked! 2 (72 parallel 2P instances = 18 shards × 4 threads, Unity 2017.4 + BepInEx)
 └─ mod/OC2StateBridge/ (net35 C# Mod, 18 modules)
      ├─ Plugin.cs          2P lifecycle & background deadlock watchdog (thread-safe HardExit)
      ├─ StateServer.cs     Low-latency loopback TCP server (GET_STATUS / GET_V4 / STEP_SKILL_2P)
      ├─ EnvControl.cs      SETUP_2P, zero-freeze IntroSkip, lockstep stepping
      ├─ StateExtractor/    Modular v4 snapshot, items(on_cooker), platforms(board_pos/on_mask), reachability, physics probes & server masks (8 files)
      ├─ SkillExecutor/     Modular 25Hz pure-geometry navigation, unified cliff/travelator/stairs/sinking guards, platform boarding & target interaction (4 files)
      └─ InputInjector.cs   Direct PlayerControls input-slot injection

Python RL Engine (oc2_rl/)
 ├─ oc2_rl/bridge/client.py               TCP BridgeClient
 ├─ oc2_rl/algo/curiosity.py              Factored RND + monotonic zero-revisit Episodic NGU novelty
 ├─ oc2_rl/algo/sil.py                    Optional Self-Imitation Learning success replay
 └─ oc2_rl/real_native/
      ├─ native_obs.py                    4-tier MAX_ENT=96 tokenizer, v414 184d slot tensor, 4-way curiosity
      ├─ native_env.py                    Dynamic port pool, RSS recycle, per-chef commitment mask, S_K slot augmentation
      ├─ async_env.py                     18-shard 72-env zero-barrier async pool + 160×96 mmap SHM + CUDA Graph actor-only infer server
      ├─ native_model.py                  Zero-Dropout dual-tower Actor/Critic (Ego ResNet + 44d S_K pairwise kernel + Entity Transformer + GRU)
      ├─ real_plr.py                      43-level learning-potential PLR curriculum
      ├─ train_native_real.py             Continuous-time Semi-MDP MAPPO trainer (EV-debiased advantages, factored curiosity)
      └─ eval_native_real.py              Deterministic real-game evaluator
```

## Documentation

- [docs/01_SYSTEM_ARCHITECTURE.md](docs/01_SYSTEM_ARCHITECTURE.md) — Current architecture (v4.14): observation/action schema, v414 entity layout & intents, S_K pairwise kernel, per-chef commitment & dual-tower network
- [docs/02_RL_ALGORITHM_AND_CURRICULUM.md](docs/02_RL_ALGORITHM_AND_CURRICULUM.md) — Semi-MDP MAPPO, zero-delivery entropy guard, 4-way monotonic milestone curiosity (factored RND × zero-revisit NGU), EV-debiased advantages, optional SIL & 43-level PLR
- [docs/03_UNITY_BRIDGE_AND_INFRA.md](docs/03_UNITY_BRIDGE_AND_INFRA.md) — Unity C# Mod protocol, Linux A100 deployment, seccomp rules, CUDA Graph inference & ops commands
- [docs/04_DESIGN_AUDIT_AND_INVARIANTS.md](docs/04_DESIGN_AUDIT_AND_INVARIANTS.md) — 44-level mechanics coverage, architecture invariants & 3-gate release checks
- [docs/05_HISTORY_AND_EVOLUTION.md](docs/05_HISTORY_AND_EVOLUTION.md) — Standalone history archive: v1–v4.14 evolution, changelogs, throughput progression & bug postmortems (`B01`–`B60`)
- [docs/learn/03_zero_score_bridge_geometry_audit.md](docs/learn/03_zero_score_bridge_geometry_audit.md) — Postmortem & 12/12 real-Unity verification report for `s_dynamic_stage_02` falls and all 9 zero-score campaign levels

## Quick Start

```powershell
# 1. Build C# Mod (Windows, requires Overcooked! 2 Managed DLLs)
dotnet build mod\OC2StateBridge\OC2StateBridge.csproj -c Release

# 2. Run offline regression test suite (covers all 44 exported campaign levels in data/levels/)
python -m pytest oc2_rl/tests -q
```

```bash
# 3. Train on Linux A100 (dual-GPU 72-env async 2P Co-op; verify4 uses 48 envs)
cd ~/overcooked-agent
.venv_a100/bin/python -u -m oc2_rl.real_native.train_native_real \
  --config oc2_rl/configs/a100_v414_verify4.yaml

# 4. Graceful stop (saves checkpoint cleanly)
touch ~/overcooked-agent/runs/<run_dir>/STOP
```

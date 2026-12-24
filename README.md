<p align="center">
  <img src="assets/banner.png" alt="Overcooked! 2 Real-Game RL" width="100%">
</p>

<p align="center">
  <b>Overcooked! 2 Real-Game RL</b>: Two-player cooperative reinforcement learning directly inside real Overcooked! 2
</p>

<p align="center">
  <a href="README.md"><b>English</b></a> ·
  <a href="README-zh.md">简体中文</a>
</p>

<br>

## Demo

<!-- GIF teaser links to the full highlight reel MP4; drag-and-drop the MP4 into GitHub's README editor to swap in a native video player if desired. -->
<p align="center">
  <a href="assets/demo_highlights.mp4">
    <img src="assets/demo_highlights.gif" alt="Overcooked! 2 highlight reel with policy HUD overlay" width="88%">
  </a>
</p>
<p align="center">
  <sub>Click to open the full highlight reel <a href="assets/demo_highlights.mp4">MP4</a>.</sub>
</p>

## How It Works

This repo hooks directly into **Overcooked! 2** via a BepInEx C# mod (`OC2StateBridge`) and launches parallel headless 2P game instances to train a PyTorch PPO policy.

```mermaid
flowchart LR
    G["Headless Overcooked! 2 (2P)"] <-->|"TCP (state / skills)"| P["Async Rollout Pool"]
    P <-->|"rollouts"| L["PyTorch PPO Learner"]
    L -->|"policy weights"| P
```

- **In-game C# bridge (`mod/OC2StateBridge/`)**: Runs inside Unity 2017.4 to read live scene state (chefs, items, stations, orders, local terrain) over loopback TCP and execute navigation, interaction, work, and throwing skills directly in the game's physics loop.
- **Parallel collection (`oc2_rl/real_native/`)**: Manages multiple headless 2P instances asynchronously, writes trajectories into shared mmap buffers, and batches policy inference on GPU.
- **Training (`oc2_rl/`)**: Independent dual-tower Actor/Critic (Ego CNN + entity Transformer + GRU) trained with continuous-time Semi-MDP PPO, automatic curriculum sampling, and episodic curiosity.

## Highlights

- **Real game engine**: Runs on the actual Unity binary with original physics, fires, moving platforms, conveyors, portals, and game score. **To the best of our knowledge, no prior reinforcement learning work runs directly inside the original Overcooked! 2 game.**
- **True 2P co-op**: Controls both chefs in a local co-op session, with independent per-chef skill execution and live replanning.
- **Live decision HUD**: Evaluation tools render real-time action probabilities, logits, and value curves alongside gameplay.

## Quick Start

### Requirements

- A copy of **Overcooked! 2** (not included in this repository)
- **.NET SDK** (for building the C# mod)
- **Python 3.11+** and PyTorch (`pip install -r requirements.txt`)
- **BepInEx 5.4.23** and **Doorstop 4.3.0** (for headless Linux runs)

### Build the Mod

```powershell
dotnet build mod\OC2StateBridge\OC2StateBridge.csproj -c Release `
  -p:OC2Dir="C:\Path\To\Overcooked! 2"
```

Copy the built `OC2StateBridge.dll` into the game's `BepInEx/plugins/` folder.

### Run Tests

```bash
python -m pytest oc2_rl/tests -q
```

### Train

Copy the example config [`oc2_rl/configs/example.yaml`](oc2_rl/configs/example.yaml) to a local file (other files in `oc2_rl/configs/` are git-ignored) and edit `env.game_dir` / `env.scenes`:

```bash
cp oc2_rl/configs/example.yaml oc2_rl/configs/local.yaml
python -m oc2_rl.real_native.train_native_real \
  --config oc2_rl/configs/local.yaml
```

Stop a run cleanly and save a final checkpoint:

```bash
touch runs/<run>/STOP
```

### Evaluate

```bash
python -m oc2_rl.real_native.eval_native_real \
  --ckpt runs/<run>/best.pt \
  --scenes s_sushi_1_4 MovingPlatform2 \
  --max-steps 2500
```

## Note

Overcooked! 2 and its game assets belong to Ghost Town Games and Team17. This repository only contains the bridge mod and RL code; you need your own copy of the game to run it.

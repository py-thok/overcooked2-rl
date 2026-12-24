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

- **Overcooked! 2**
- **BepInEx 5.4.23 x64**
- **Python 3.11+**, `pip install -r requirements.txt`
- **.NET SDK**
- Linux headless training also needs Doorstop 4.3.0 and a Linux game folder

### Run the Pretrained Policy (Windows)

1. Download BepInEx 5.4.23 x64 from [BepInEx Releases](https://github.com/BepInEx/BepInEx/releases) and extract it into the game folder.
2. Download [`OC2StateBridge.dll`](https://github.com/py-thok/overcooked2-rl/releases/latest/download/OC2StateBridge.dll) and [`latest.pt`](https://github.com/py-thok/overcooked2-rl/releases/latest/download/latest.pt) from [Releases](https://github.com/py-thok/overcooked2-rl/releases/latest): put the DLL in `BepInEx/plugins/`.
3. Run:

```powershell
python -m oc2_rl.real_native.eval_native_real `
  --ckpt path\to\latest.pt `
  --game-dir "C:\Program Files (x86)\Steam\steamapps\common\Overcooked! 2" `
  --scenes s_sushi_1_4 `
  --windowed --skill-timescale 1.0 --max-steps 2500
```

Both chefs are controlled by the model. `--scenes` can be `s_sushi_1_1`, `s_city_h5`, `s_wizard_3_2`, etc.; the checkpoint was trained on the 40 scenes in [`example.yaml`](oc2_rl/configs/example.yaml).

### Build the Mod

```powershell
dotnet build mod\OC2StateBridge\OC2StateBridge.csproj -c Release `
  -p:OC2Dir="C:\Path\To\Overcooked! 2"
```

### Run Tests

```bash
python -m pytest oc2_rl/tests -q
```

### Train

Needs an NVIDIA GPU with CUDA PyTorch.

```bash
cp oc2_rl/configs/example.yaml oc2_rl/configs/local.yaml
python -m oc2_rl.real_native.train_native_real --config oc2_rl/configs/local.yaml
```

### Evaluate

```powershell
python -m oc2_rl.real_native.eval_native_real --ckpt runs\<run>\final.pt --game-dir "C:\Program Files (x86)\Steam\steamapps\common\Overcooked! 2" --scenes s_sushi_1_4 --windowed --skill-timescale 1.0 --max-steps 2500
```

## Note

Overcooked! 2 and its game assets belong to Ghost Town Games and Team17. This repository only contains the bridge mod and RL code; you need your own copy of the game to run it.

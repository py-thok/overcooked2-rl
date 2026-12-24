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
- **BepInEx 5.4.23 x64** installed in the game folder (required on all platforms to load the mod)
- **Python 3.11+** and PyTorch (`pip install -r requirements.txt`; CPU is enough to run a policy, CUDA GPU required for training)
- **.NET SDK** (only if you build the mod from source)
- **Doorstop 4.3.0** and a Linux game directory (only for headless Linux training)

### Run the Pretrained Policy (Windows)

1. Install [BepInEx 5.4.23 x64](https://github.com/BepInEx/BepInEx/releases) into your Overcooked! 2 folder (extract `BepInEx_win_x64_5.4.23.*.zip` next to `Overcooked2.exe`).
2. Download from [Releases](https://github.com/py-thok/overcooked2-rl/releases/latest): put [`OC2StateBridge.dll`](https://github.com/py-thok/overcooked2-rl/releases/latest/download/OC2StateBridge.dll) into `BepInEx/plugins/`, and save [`oc2_v414_60m_policy.pt`](https://github.com/py-thok/overcooked2-rl/releases/latest/download/oc2_v414_60m_policy.pt) anywhere on disk.
3. Run the policy in a visible game window (it starts a 2P local co-op session and drives both chefs):

```powershell
python -m oc2_rl.real_native.eval_native_real `
  --ckpt path\to\oc2_v414_60m_policy.pt `
  --game-dir "C:\Program Files (x86)\Steam\steamapps\common\Overcooked! 2" `
  --scenes s_sushi_1_4 `
  --windowed --skill-timescale 1.0 --max-steps 2500
```

The policy was trained on 40 campaign scenes (all scenes in [`oc2_rl/configs/example.yaml`](oc2_rl/configs/example.yaml) except `MovingPlatform2`, `MovingPlatform5`, and `s_mine_4_3`); try `s_sushi_1_1`, `s_city_h5`, `s_wizard_3_2`, or pass multiple `--scenes`.

### Build the Mod

Skip this when using the release `OC2StateBridge.dll`. To build it yourself:

```powershell
dotnet build mod\OC2StateBridge\OC2StateBridge.csproj -c Release `
  -p:OC2Dir="C:\Path\To\Overcooked! 2"
```

The DLL is written to `mod\OC2StateBridge\bin\Release\net35\OC2StateBridge.dll` and copied to `BepInEx\plugins\` automatically when BepInEx is installed in the game folder.

### Run Tests

Optional offline unit tests (the game is not required):

```bash
python -m pytest oc2_rl/tests -q
```

### Train

Training requires an NVIDIA GPU with CUDA PyTorch plus enough RAM/CPU for the parallel game instances. Copy the example config [`oc2_rl/configs/example.yaml`](oc2_rl/configs/example.yaml) to a local file (other files in `oc2_rl/configs/` are git-ignored) and edit `env.game_dir` / `env.scenes` (`C:\...\Overcooked! 2` on Windows, `~/oc2_linux` on Linux). On smaller machines lower `env.num_envs` and `env.num_proc_shards` together (e.g. 16 and 4); the default config targets a 128-core host with 72 parallel instances:

```bash
cp oc2_rl/configs/example.yaml oc2_rl/configs/local.yaml
python -m oc2_rl.real_native.train_native_real \
  --config oc2_rl/configs/local.yaml
```

Runs are written to `runs/<exp_name>_<timestamp>/` (`latest.pt`, `best.pt` when evaluation improves, and `final.pt`). Stop a run cleanly and save a final checkpoint:

```bash
touch runs/<run>/STOP
```

On Windows PowerShell: `New-Item runs\<run>\STOP -ItemType File`.

### Evaluate

```powershell
python -m oc2_rl.real_native.eval_native_real --ckpt runs\<run>\final.pt --game-dir "C:\Program Files (x86)\Steam\steamapps\common\Overcooked! 2" --scenes s_sushi_1_4 --windowed --skill-timescale 1.0 --max-steps 2500
```

Use `final.pt` or `latest.pt` for your own runs; `best.pt` is written only after enough evaluation updates. Omit `--windowed` to run headless; on Linux `--game-dir` defaults to `~/oc2_linux`.

## Note

Overcooked! 2 and its game assets belong to Ghost Town Games and Team17. This repository only contains the bridge mod and RL code; you need your own copy of the game to run it.

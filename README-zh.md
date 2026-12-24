<p align="center">
  <img src="assets/banner.png" alt="Overcooked! 2 Real-Game RL" width="100%">
</p>

<p align="center">
  <b>Overcooked! 2 Real-Game RL</b>：直接在原版《Overcooked! 2》里训练双人合作强化学习智能体
</p>

<p align="center">
  <a href="README.md">English</a> ·
  <a href="README-zh.md"><b>简体中文</b></a>
</p>

<br>

## 演示视频

<!-- GIF 预览链接到完整集锦 MP4；需要时可直接把 MP4 拖进 GitHub README 编辑器替换成原生视频播放器。 -->
<p align="center">
  <a href="assets/demo_highlights.mp4">
    <img src="assets/demo_highlights.gif" alt="Overcooked! 2 多关卡精彩集锦与策略 HUD 叠加" width="88%">
  </a>
</p>
<p align="center">
  <sub>点击打开完整精彩集锦 <a href="assets/demo_highlights.mp4">MP4</a>。</sub>
</p>

## 工作原理

项目通过 BepInEx C# 插件（`OC2StateBridge`）直接接入原版 **《Overcooked! 2》**，并行启动多个无头 2P 游戏实例，使用 PyTorch 训练 PPO 策略。

```mermaid
flowchart LR
    G["无头 Overcooked! 2 (2P)"] <-->|"TCP（状态 / 技能）"| P["异步采样池"]
    P <-->|"轨迹批次"| L["PyTorch PPO 训练"]
    L -->|"策略权重"| P
```

- **游戏内 C# 插件（`mod/OC2StateBridge/`）**：运行在 Unity 2017.4 游戏进程内，通过本地回环 TCP 暴露厨师、物品、台面、订单和局部地形状态，并在物理循环里执行寻路、交互、加工与投掷技能。
- **并行采样（`oc2_rl/real_native/`）**：异步管理多个无头 2P 实例，把轨迹写入共享内存映射文件，并在 GPU 上合批执行策略推理。
- **强化学习训练（`oc2_rl/`）**：独立双塔 Actor/Critic（局部地形 CNN + 实体 Transformer + GRU），采用连续时间 Semi-MDP PPO，结合自动课程采样与回合内好奇心探索。

## 特点

- **直接运行在原版游戏里**：完整保留原版物理碰撞、火灾、移动平台、传送带、传送门与订单计分。**据我们所知，目前尚无能够直接在原版《Overcooked! 2》游戏中真机运行的强化学习工作。**
- **真实 2P 本地合作**：同时控制两名厨师，支持单厨异步技能执行与随时重规划。
- **实时决策回放**：评测工具可同步叠加展示双厨动作概率、Logits 与价值曲线。

## 快速开始

### 环境依赖

- 正版 **《Overcooked! 2》**（自备，仓库不含游戏本体）
- 游戏目录装好 **BepInEx 5.4.23 x64**
- **Python 3.11+**，`pip install -r requirements.txt`（跑模型用 CPU 也行，训练要 CUDA GPU）
- **.NET SDK**（自己编译 Mod 才需要）
- Linux 无头训练另需 Doorstop 4.3.0 和 Linux 版游戏目录

### 体验预训练策略（Windows）

1. 从 [BepInEx Releases](https://github.com/BepInEx/BepInEx/releases) 下载 5.4.23 x64，解压到游戏目录（`Overcooked2.exe` 旁边）。
2. 从 [Releases](https://github.com/py-thok/overcooked2-rl/releases/latest) 下载 [`OC2StateBridge.dll`](https://github.com/py-thok/overcooked2-rl/releases/latest/download/OC2StateBridge.dll) 和 [`latest.pt`](https://github.com/py-thok/overcooked2-rl/releases/latest/download/latest.pt)：DLL 放进 `BepInEx/plugins/`，权重放哪都行。
3. 运行：

```powershell
python -m oc2_rl.real_native.eval_native_real `
  --ckpt path\to\latest.pt `
  --game-dir "C:\Program Files (x86)\Steam\steamapps\common\Overcooked! 2" `
  --scenes s_sushi_1_4 `
  --windowed --skill-timescale 1.0 --max-steps 2500
```

会开一局 2P 本地合作，两个厨师都由模型操作。`--scenes` 可以换成 `s_sushi_1_1`、`s_city_h5`、`s_wizard_3_2` 等；权重在 [`example.yaml`](oc2_rl/configs/example.yaml) 的 40 个关卡上训练（除了 `MovingPlatform2`、`MovingPlatform5`、`s_mine_4_3`）。

### 编译 Mod

用 Release 里的 DLL 就不用编：

```powershell
dotnet build mod\OC2StateBridge\OC2StateBridge.csproj -c Release `
  -p:OC2Dir="C:\Path\To\Overcooked! 2"
```

产物在 `mod\OC2StateBridge\bin\Release\net35\OC2StateBridge.dll`；装了 BepInEx 会自动复制到 `BepInEx\plugins\`。

### 运行测试

```bash
python -m pytest oc2_rl/tests -q
```

### 训练

需要 NVIDIA GPU 和 CUDA 版 PyTorch。复制 `oc2_rl/configs/example.yaml` 为 `oc2_rl/configs/local.yaml`，改 `env.game_dir` 和 `env.scenes`（Windows 填游戏目录，Linux 填 `~/oc2_linux`）。机器小就把 `env.num_envs` 和 `env.num_proc_shards` 一起调小（默认 72 路 / 18 分片，按 128 核机器配的）：

```bash
cp oc2_rl/configs/example.yaml oc2_rl/configs/local.yaml
python -m oc2_rl.real_native.train_native_real --config oc2_rl/configs/local.yaml
```

输出在 `runs/<exp_name>_<timestamp>/`。停训：`touch runs/<run>/STOP`（PowerShell 用 `New-Item runs\<run>\STOP -ItemType File`），会存 `final.pt`。

### 评测

```powershell
python -m oc2_rl.real_native.eval_native_real --ckpt runs\<run>\final.pt --game-dir "C:\Program Files (x86)\Steam\steamapps\common\Overcooked! 2" --scenes s_sushi_1_4 --windowed --skill-timescale 1.0 --max-steps 2500
```

自己训的用 `final.pt` 或 `latest.pt`（`best.pt` 评估分数提升后才有）。去掉 `--windowed` 是无头模式；Linux 下 `--game-dir` 默认 `~/oc2_linux`。

## 说明

《Overcooked! 2》及其游戏资产版权归 Ghost Town Games 与 Team17 所有。本仓库仅包含桥接插件和训练代码，运行前需自行准备游戏本体。

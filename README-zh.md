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

- 正版 **《Overcooked! 2》**（本仓库不包含游戏本体和资源文件）
- 游戏目录中已安装 **BepInEx 5.4.23 x64**（全平台加载 Mod 都需要）
- **Python 3.11+** 及 PyTorch（`pip install -r requirements.txt`；只跑策略用 CPU 即可，训练需要 CUDA GPU）
- **.NET SDK**（仅在自行编译 Mod 时需要）
- **Doorstop 4.3.0** 与 Linux 版游戏目录（仅 Linux 无头训练需要）

### 体验预训练策略（Windows）

1. 在《Overcooked! 2》游戏目录（`Overcooked2.exe` 同级）安装 [BepInEx 5.4.23 x64](https://github.com/BepInEx/BepInEx/releases)（将 `BepInEx_win_x64_5.4.23.*.zip` 解压到游戏目录）。
2. 从 [Releases](https://github.com/py-thok/overcooked2-rl/releases/latest) 下载：[`OC2StateBridge.dll`](https://github.com/py-thok/overcooked2-rl/releases/latest/download/OC2StateBridge.dll) 放进 `BepInEx/plugins/`，[`oc2_v414_60m_policy.pt`](https://github.com/py-thok/overcooked2-rl/releases/latest/download/oc2_v414_60m_policy.pt) 存到任意目录。
3. 在有窗模式下运行策略（会建立 2P 本地合作会话，由策略同时控制两名厨师）：

```powershell
python -m oc2_rl.real_native.eval_native_real `
  --ckpt path\to\oc2_v414_60m_policy.pt `
  --game-dir "C:\Program Files (x86)\Steam\steamapps\common\Overcooked! 2" `
  --scenes s_sushi_1_4 `
  --windowed --skill-timescale 1.0 --max-steps 2500
```

该权重在 40 个战役关卡上训练（[`oc2_rl/configs/example.yaml`](oc2_rl/configs/example.yaml) 中除 `MovingPlatform2`、`MovingPlatform5`、`s_mine_4_3` 外的全部关卡）；可尝试 `s_sushi_1_1`、`s_city_h5`、`s_wizard_3_2`，或传入多个 `--scenes`。

### 编译 Mod

使用 Release 中的 `OC2StateBridge.dll` 时可跳过本节。自行编译：

```powershell
dotnet build mod\OC2StateBridge\OC2StateBridge.csproj -c Release `
  -p:OC2Dir="C:\Path\To\Overcooked! 2"
```

生成的 DLL 位于 `mod\OC2StateBridge\bin\Release\net35\OC2StateBridge.dll`；若游戏目录已安装 BepInEx，构建时也会自动复制到 `BepInEx\plugins\`。

### 运行测试

可选的离线单元测试（不需要游戏）：

```bash
python -m pytest oc2_rl/tests -q
```

### 训练

训练需要 NVIDIA GPU 与 CUDA 版 PyTorch，并按并行实例数准备足够的内存和 CPU。复制示例配置 [`oc2_rl/configs/example.yaml`](oc2_rl/configs/example.yaml) 为本地文件（`oc2_rl/configs/` 下除示例外的实际配置均已被 Git 忽略），修改 `env.game_dir` 与 `env.scenes`（Windows 填 `C:\...\Overcooked! 2`，Linux 填 `~/oc2_linux`）。小机器请同时调小 `env.num_envs` 与 `env.num_proc_shards`（如 16 与 4）；默认配置面向 128 核主机、72 路并行实例：

```bash
cp oc2_rl/configs/example.yaml oc2_rl/configs/local.yaml
python -m oc2_rl.real_native.train_native_real \
  --config oc2_rl/configs/local.yaml
```

每次运行的输出位于 `runs/<exp_name>_<timestamp>/`（含 `latest.pt`、评估提升时的 `best.pt` 以及 `final.pt`）。安全停训并保存最终权重：

```bash
touch runs/<run>/STOP
```

Windows PowerShell 可使用：`New-Item runs\<run>\STOP -ItemType File`。

### 评测

```powershell
python -m oc2_rl.real_native.eval_native_real --ckpt runs\<run>\final.pt --game-dir "C:\Program Files (x86)\Steam\steamapps\common\Overcooked! 2" --scenes s_sushi_1_4 --windowed --skill-timescale 1.0 --max-steps 2500
```

自己的训练结果请使用 `final.pt` 或 `latest.pt`（`best.pt` 需要足够多次评估且分数提升才会生成）。去掉 `--windowed` 为无头评测；Linux 上 `--game-dir` 默认为 `~/oc2_linux`。

## 说明

《Overcooked! 2》及其游戏资产版权归 Ghost Town Games 与 Team17 所有。本仓库仅包含桥接插件和训练代码，运行前需自行准备游戏本体。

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
- **.NET SDK**（用于编译 C# Mod）
- **Python 3.11+** 及 PyTorch（安装依赖：`pip install -r requirements.txt`）
- **BepInEx 5.4.23** 与 **Doorstop 4.3.0**（Linux 无头运行需要）

### 编译 Mod

```powershell
dotnet build mod\OC2StateBridge\OC2StateBridge.csproj -c Release `
  -p:OC2Dir="C:\Path\To\Overcooked! 2"
```

将生成的 `OC2StateBridge.dll` 放进游戏目录的 `BepInEx/plugins/` 下。

### 运行测试

```bash
python -m pytest oc2_rl/tests -q
```

### 训练

复制示例配置 [`oc2_rl/configs/example.yaml`](oc2_rl/configs/example.yaml) 为本地文件（`oc2_rl/configs/` 下除示例外的实际配置均已被 Git 忽略），按需修改 `env.game_dir` 与 `env.scenes`：

```bash
cp oc2_rl/configs/example.yaml oc2_rl/configs/local.yaml
python -m oc2_rl.real_native.train_native_real \
  --config oc2_rl/configs/local.yaml
```

安全停训并保存权重：

```bash
touch runs/<run>/STOP
```

### 评测

```bash
python -m oc2_rl.real_native.eval_native_real \
  --ckpt runs/<run>/best.pt \
  --scenes s_sushi_1_4 MovingPlatform2 \
  --max-steps 2500
```

## 说明

《Overcooked! 2》及其游戏资产版权归 Ghost Town Games 与 Team17 所有。本仓库仅包含桥接插件和训练代码，运行前需自行准备游戏本体。

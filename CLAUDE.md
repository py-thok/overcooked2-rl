# CLAUDE.md — Overcooked! 2 RL 项目运行与架构总览（v4.14 生产主线）

> **最后更新**：2026-12-22（全仓为纯 v4 原生真机架构；Bridge C# Mod 为 18 个高内聚模块，已完成全战役 0 分关与 `s_dynamic_stage_02` 纯几何闭环修复，见 [mod/README.md](./mod/README.md) 与 [docs/learn/03_zero_score_bridge_geometry_audit.md](./docs/learn/03_zero_score_bridge_geometry_audit.md)）

---

## 1. 权威文档索引（先读文档，再动代码）

项目文档分为 **4 份纯最新架构文档（v4.14）+ 1 份独立历史演进文档 + 1 份专题学习笔记（`docs/learn/`）**，严格按分层查阅：

1. **[docs/01_SYSTEM_ARCHITECTURE.md](./docs/01_SYSTEM_ARCHITECTURE.md)** — 当前端到端系统架构、观测/动作空间（4 级裁剪、3D 距离、服务端精确掩码与去重、v414 184 维逐槽张量与厨师意图特征）、逐厨师技能承诺与零 Dropout 独立双塔网络（S_K 成对核 + FP32 关键路径保护）。
2. **[docs/02_RL_ALGORITHM_AND_CURRICULUM.md](./docs/02_RL_ALGORITHM_AND_CURRICULUM.md)** — 连续时间 Semi-MDP 双头 GAE、分场景 EMA 门控探索与轨迹均衡、零出餐熵守卫、48 维四通道单调里程碑好奇心（Factored RND × 零回访 NGU）、EV 去偏优势尺度、可选 SIL 成功回放与 43 关 PLR 课程。
3. **[docs/03_UNITY_BRIDGE_AND_INFRA.md](./docs/03_UNITY_BRIDGE_AND_INFRA.md)** — Unity C# Mod 协议与模块契约、Linux A100 部署、Seccomp 沙箱六条约束、CUDA Graph 推理与运维/评测命令。
4. **[docs/04_DESIGN_AUDIT_AND_INVARIANTS.md](./docs/04_DESIGN_AUDIT_AND_INVARIANTS.md)** — 全 44 关 10 大极限机制覆盖矩阵、不可违背的架构不变量清单与三级发版门禁。
5. **[docs/05_HISTORY_AND_EVOLUTION.md](./docs/05_HISTORY_AND_EVOLUTION.md)** — 独立历史档案：代际演进（v1 → v4.14）、版本变更录、历史吞吐对照、历史 Bug 根因库（`B01`–`B60`）与已废弃设计记录。
6. **[docs/learn/](./docs/learn/README.md)** — 专题学习笔记：从真实故障中沉淀的原理与审计报告（[01 Lipschitz KL 爆炸](./docs/learn/01_lipschitz_kl_explosion.md) · [02 RAW_MOVE 熵套利](./docs/learn/02_raw_move_entropy_arbitrage.md) · [03 全 0 分关与动态裂地 275 坠落审计](./docs/learn/03_zero_score_bridge_geometry_audit.md)）。

*(本地 `docs/hands-on-modern-rl/` 与 `work/decomp/` 为离线参考书与反编译参考目录，已在 `.gitignore` 忽略不入库。)*

---

## 2. 不可违背的四条红线

1. **0% Sim-to-Real Gap**：物理与关卡 100% 跑原生 Linux 无头真机 Unity（`~/oc2_linux`, 44 关瘦身资产 `1.02 GB`），永不写 Python 克隆模拟器。
2. **严格 2P 本地合作**：必须走 `SETUP_2P`（`user_count=2`），绝不退回 1P（`5×` 切菜惩罚）。
3. **100% *The Bitter Lesson***：零菜谱保姆掩码、零人工烹饪规则、零脚本专家示范、零奖励塑形（纯真实游戏得分 `d_score / 20.0`）、全网 `dropout = 0.0`。
4. **先测再训**：每次改完 C# Mod 或 `oc2_rl/real_native/`，必须先 100% 通过 `pytest oc2_rl/tests -q`（含全 44 关离线回归单测），C# 编译必须 0 警告 0 错误。

---

## 3. 活跃代码模块地图

| 层级 | 核心文件 | 职责 |
| :--- | :--- | :--- |
| **C# 真机桥接 Mod** (`net35`) | `mod/OC2StateBridge/src/{Plugin,StateServer,EnvControl,InputInjector,JsonParser,JsonWriter}.cs`<br>`src/StateExtractor/*.cs`（8 模块）· `src/SkillExecutor/*.cs`（4 模块） | 后台心跳看门狗、2P 会话与零冻结 IntroSkip、零 PhysX `GET_STATUS`、服务端权威同步与实时 `stations/items(on_cooker)/platforms(board_pos/on_mask/p_int)/ego_grid`、25Hz 统一悬崖/传送带/楼梯/下沉/平台登板纯几何技能执行 |
| **v4 观测、环境与异步池** | `oc2_rl/bridge/client.py`<br>`oc2_rl/real_native/{native_obs,native_env,async_env}.py` | TCP 客户端、v414 `(96,184)` 4 级裁剪去重观测与 48 维四通道单调好奇心、动态端口池/RSS 换血/逐厨师承诺掩码、18 分片 72 路零屏障异步池 + `/tmp mmap`（`160×96`）+ CUDA Graph `cuda:1` actor-only 推理服务 |
| **双塔网络与训练引擎** | `oc2_rl/real_native/{native_model,train_native_real,real_plr,eval_native_real}.py`<br>`oc2_rl/algo/{curiosity,sil}.py` | 零 Dropout 独立双塔 Actor/Critic、44 维 S_K 等变成对核、连续时间 Semi-MDP GAE（`episodic_int`/`gae_lambda_ext`）、EV 去偏优势、分场景门控探索与均衡、真 PLR 43 关课程、可选 SIL 成功回放、真机确定性评测 |
| **配置与回归单测** | `oc2_rl/configs/a100_{v414_verify4,native_v414_all43,native_v414_all43_cont40m}.yaml`<br>`oc2_rl/tests/`<br>`data/levels/*` | 4 关快速验证 / 全战役 43 关 / 40M 续训配置、离线回归单测与导出元数据 |

---

## 4. 常用构建、部署与运维命令

```powershell
# 本地编译 C# Mod（必须 0 警告 0 错误）并部署到 a100
dotnet build mod\OC2StateBridge\OC2StateBridge.csproj -c Release
scp mod\OC2StateBridge\bin\Release\net35\OC2StateBridge.dll a100:~/oc2_linux/BepInEx/plugins/OC2StateBridge.dll

# 本地运行回归单测
python -m pytest oc2_rl/tests -q
```

```bash
# A100 启动 / 优雅停机
cd ~/overcooked-agent
.venv_a100/bin/python -u -m oc2_rl.real_native.train_native_real \
  --config oc2_rl/configs/a100_v414_verify4.yaml
touch ~/overcooked-agent/runs/<run_dir>/STOP
```

---

## 5. Commit 规范

英文、尽量短；作者固定为 `py-thok <13313720778@163.com>`，提交信息不附加任何 AI 共同作者署名。

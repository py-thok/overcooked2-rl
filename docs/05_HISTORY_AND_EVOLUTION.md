# 05 — 架构演进史、版本变更录与历史 Bug 根因档案库

> **文档定位**：本文件集中保存项目的全部历史演进、版本变更记录、旧版缺陷分析、性能演进对照与历史 Bug 根因库。主线文档 [01](./01_SYSTEM_ARCHITECTURE.md)–[04](./04_DESIGN_AUDIT_AND_INVARIANTS.md) 始终仅描述当前最新架构（v4.14），不再混杂历史叙述。
> **最后更新**：2026-12-22

---

## 1. 项目代际演进总览（v1 → v4.14）

| 代际 | 核心范式 | 已验证的阶段性结论 | 暴露的本质缺陷 / 驱动下一代演进的原因 |
| :--- | :--- | :--- | :--- |
| **v1** | Python 克隆仿真 + 静态网格宏技能 + PBRS 塑形 + 专家行为克隆 | 通用 Transformer 底座可在静态关高分泛化（`s_sushi_1_4` 达 `797.6`） | 含 6 处人工烹饪启发式；手写模拟器与原生 Unity 物理存在显著 Sim-to-Real 差距 |
| **v2** | Python 克隆仿真 + Procgen + 零专家/零塑形 + RND×NGU + 真 PLR | 纯自探索 Transformer 可零样本通关 `s_sushi_1_4`；验证了 RND×NGU 与解耦 PLR 的有效性 | 导出全战役 44 关后发现 15 个多 `GridManager`、4 个移动平台、3 个动态地震、3 个传送门、8 个薄墙——Python 克隆模拟器根本无法覆盖全战役物理 |
| **v3** | 原生 Linux 无头真机（1P）+ 16 原生微动作 + 零网格 Transformer + 离线 Stage-2 UTD | 攻克资产瘦身（`8.6 GB → 1.02 GB`，`-88.1%`）与 Linux `32×` 并发真机 + Seccomp 基础设施 | ① 1P 模式下 `SingleplayerChopTimeMultiplier = 5`（35 刀 7.0s）；② 开局 100 步教学/倒计时冻结；③ `ent = 0.03` 使策略僵化于均匀随机；④ 84 万步 0 切菜 0 出餐；⑤ 离线 Stage-2 在 0 分轨迹上空转过拟合且存在 Q_ext 熵膨胀 |
| **v4.0** | 真 2P 真机 + C# `12.5Hz/50Hz` 纯几何宏技能 + `9×9` Ego 地形 + 独立双塔 + 异步双卡 | 32 路聚合吞吐达 `288 macro/s`（`180×` 实时）；1 小时内 `s_sushi_1_1` 升至 `912` 分、`s_dynamic_Stage_01` 破冰至 `-24.5`；引入连续时间 Semi-MDP GAE 根治 `RAW_MOVE` 时间膨胀套利 | 44 关全量审计与实机运行暴露 10 类缺口：跨深渊跳崖至 `-1143m`；移动平台不可见且 0 好奇心；锅无 `on_cooker` 位且与灶台重复生成动作；45 个空台面稀释与 83 格传送带挤爆 Token；`SwitchStation` 按错键、`Teleportal` 进不去；`1-1` 高分梯度压制未破冰关且 PLR 退化均分 |
| **v4.1** | 完整物理可观测 + 全 44 关悬崖护栏（含非操盘 `RAW_MOVE`）+ 4 级裁剪去重 + 48 维好奇心 + 分场景均衡 & 真 PLR + `max_steps=2500` | 一次性闭合 v4.0 的 10 类物理与 RL 缺口；彻底消灭 `max_steps` 截断躲超时套利；在全 44 关离线测试与真机 5 高风险关建立三道门禁 | `STEP_SKILL_2P` 任一厨师早停（`0.16s`）导致另一名长距走位/切菜厨师频繁被打断重采样；连续步进好奇心在高频短步下仍有步频膨胀与环表冲刷 |
| **v4.2** | 逐厨师事件驱动 1-hot 技能承诺 + 离散里程碑好奇心门控（`||Δz|| > 1e-3`）+ `dec_mask` 真决策步更新 | 彻底阻断队友短动作对长距寻路与切菜的中断；好奇心严格步频不变；新增 `1-4` 单关验证配置与 `ckd / cPl / pl3` 细粒度漏斗审计 | 随后进一步审计暴露出深度探索作弊面与掩码精度缺口：可逆 `A↔B` 往返刷分（含半熟倒锅、拿放盘/灭火器、环表回绕复活）；过煮 `100%→200%`/烧焦/火势蔓延 Noisy-TV；Python 启发式掩码与 Unity 服务端真值存在边角偏差；0 出餐长跑线性退火易早坍缩；AMP 下 bf16/fp16 掩码数值漂移 |
| **v4.3** | C# 原生服务端精确掩码（`p_int/p_wrk/p_thr`）+ 零翻转位/零烧焦/零火势里程碑指纹 + 严格零回访 NGU + 零出餐熵守卫 + FP32 关键路径 + 3D 距离与承诺防驱逐 | 掩码 100% 对齐 Unity 服务端真值；永久封死所有可逆往返与火势/烧焦 Noisy-TV；零出餐探索期熵不坍缩；支持本地有窗评测录屏 | 全 43 关 370 万步长跑停滞：Tier-1 被均分 EMA 提前解锁、异步 PLR 概率从未下发（实际均匀采样）、优势管线把无奖励片段清零并放大噪声、坠落厨师引发 0.08s 微步风暴、`stalled` 25–40% |
| **v4.4** | Bridge 坠落/重生被动化 + A\* 队友回退 + 同步请求防错位；破冰解锁 + 可学习性 PLR（修复异步概率下发）；回报尺度单次标准化优势 + Decoupled PPO + 当前 critic 重估值；NGU 放大式调制 + 非回合内在流；`λ^{Δt}` 与成功率熵守卫；stall 冷却掩码 | 对照《Hands-on Modern RL》ch.9/10/14 与工业附录逐项审计后的系统性修复 | 动态分割地形下掩码不管"人能不能走到"：对岸目标仍被标成可交互，执行器 stall，冷却掩码接管探索 |
| **v4.5** | 逐厨师 PhysX 泛洪可达性门控 `p_int / p_wrk / p_thr` + `raw_ok` 8 方向安全位 + PLR 步数归一化 + 训练监控面板 | `s_rapids_2_1` stall 31.5% → 3.9%，`s_balloon_2_2` 27.3% → 4.3%；RAW_MOVE 17–24% 被掩码 | 可达性阈值（`1.45m / 4.4m`）与防坠崖探针（零半径）在窄接缝上互相矛盾，形成空气墙；本地 A\* 窗口绕不过 9.6m 长吧台；投掷射程被截断在 4.4m；动态摆渡台面被挤出 Token |
| **v4.6** | 可达性单一真值源（`1.85m / 7.6m`、`0.24m` 探针、窄缝桥接）+ 全局 BFS 兜底 + 真实抛物线投掷 + 队友投掷 + QK-Norm/Soft-cap | 解决空气墙、跨河投掷、Lipschitz KL 爆炸与短视界信用分配 | 72 路扩容后暴露出 `RAW_MOVE` 扁平熵套利、Mono WAPI 僵死、Client 1 帧滞后与多关物理盲点 |
| **v4.7–v4.9** | 分层去偏 `RAW_MOVE` 熵 + 原生 C 启动/孤儿看门狗 + `Monitor` 替换 WAPI + 服务端零滞后真值源 + `Phase 1/2` 结算宽限 + 自动垂直电梯/传送带缩放 + Bridge 18 模块拆分（`fcea6f3`） | 72 路长跑至 22M 步零僵尸残留；37 项单测全过；单大类拆分为 `StateExtractor/`（8）与 `SkillExecutor/`（4） | pre-`fcea6f3` 22M 训练仍留 `s_dynamic_stage_02` 275 坠落与 9 个 0 分关 |
| **v4.11** | `0.52m` 精确窄缝 + 伽利略移动地板前瞻 + 2D 墙滑角守卫 + 全局居中 Dijkstra + 传送门实墙直通门控 + 跨鸿沟掩码同源 + 阻尼动量刹车 + 胶囊拐角脱困 + `HasSafeFloorBeneath` | 全 9 个 0 分关 + 3 个非回归关 **12/12 实机 PASS**；`s_dynamic_stage_02` 180 步随机策略由 275 坠落降至 **0 坠落（0.00% incap）** | 后续 72 路长跑暴露启动/停机线程安全、v413 意图缺失与 v414 顺序依赖刷分面（详见 [learn/03](./learn/03_zero_score_bridge_geometry_audit.md)） |
| **v4.12** | CUDA Graph actor-only 推理（固定 buckets 8/16/24/32/48 + Gumbel-Max 无分支采样）+ fp16/SDPA learner + 零泄漏停机（`Monitor` 替换 WaitHandle、`HardExit` libc `_exit`、后台线程禁 BepInEx Logger）+ 冷启动信号量/预关旧进程 + 两遍零 PhysX 可达性 + 纯物理传送带/移动平台/持物电梯传送门修复 | 72 路启动/重启不再因后台日志 SIGSEGV、Loading 扫描与 boot_sem 队列崩溃；单步推理延迟显著降低；`StateServer` 无 WaitHandle 泄漏 | 实体特征仍为逐 IngSlot 索引（`D_ENT=64`），无队友意图信号，且顺序依赖带来组合刷分面 |
| **v4.13** | 厨师意图 Token（`D_ENT 64→72`）+ 可选 SIL 成功回放（`sil.py`，含 `frontier` 场景过滤器）+ 独立 `gae_lambda_ext` + 温启动尾维零填充手术（`adapt_state_dict_for_warm_start`） | 两个无共享策略演员可直接看到队友最新目标/技能/方向/状态；困难关偶发成功轨迹可被 MC 回放；v4.12 检查点可函数保持温启到 72 维；SIL 前沿过滤覆盖未破冰 holdout | 顺序依赖特征仍导致 Mixer 125 状态组合盆地刷分与双用途厨具倒料回退；跨通道好奇心存在笛卡尔复活；PopArt 回报尺度在 EV 差异下膨胀优势 |
| **v4.14（当前）** | `obs_version=v414`（`D_ENT=184` 无损时序槽张量 `72..183` + S_K 不变节点摘要）+ 无参数 44 维 `ThermometerPairwiseKernel` / `RelationalPairModule`（Actor+Critic）+ 每回合 S_K 槽置换增广 + 四通道单调高水位好奇心（`FactoredRNDModule` / `FactoredEpisodicNoveltyTracker`）+ `episodic_int` + EV 去偏优势尺度（`RunningAdvantageRMS`）+ 平台登板/同父 `MovingFloor` 映射 + 楼梯过冲/沉地逃逸/墙角夹/传送带护栏 | 实体与好奇心严格 S_K × D4 不变；零先验跨通道关系核；组合刷分盆地压缩；EV 尺度修正；72 路 `160 × 96` 环池（`≈1.16 GiB`）、`max_policy_lag=6`、`max_batch_wait_ms=4.0`、CUDA Graph；65 项离线单测 | 当前生产主线（43 关 22M 步 → 40M 温热续训，`a100_native_v414_all43_cont40m.yaml`） |

---

## 2. v4 主线版本变更录

### 2.1 v4.0 → v4.1（`ca80496`, `c970f96`, `20222c6`）

针对 v4.0 在 4 关混合训练及 44 关静态审计中暴露的问题，完成架构级闭合：

- **C# 物理与可观测性**：
  - `SkillExecutor` 删除无路径时的 `wp = goalPos` 盲走回退，新增零半径 `IsPointOpenChasm` 多点探地、动量刹车与 `6.6m×2.2m` 真朝向冲刺保护，并将同一悬崖护栏补齐到非操盘 `OP_RAW_MOVE`（`c970f96`）；
  - 修复 `SwitchStation` 因先判 `ClientAttachStation` 导致按 `PICKUP` 失效的缺陷，补齐 `TeleportalPlayerSender` 走入逻辑，严禁出餐口与持物态 `fallbackClose`；
  - `StateExtractor` 新增 `platforms[]`、控制台 `exit_pos`（`m_pilotableObject`）与物品精确 `host_kind / on_cooker`。
- **观测与动作空间**：`MAX_ENT` 由 `112` 优化为 `96`，实施 4 级优先级装填（空台面 `K = 6` + 远端 `2`，空传送带 `K = 4`）与一格一动作物理去重；`max_skill_dt` 由 `1.0s` 提升至 `1.8s`。
- **RL 算法与课程**：
  - `max_steps` 由 `360 / 600` 提至 `2500`（`20222c6`），配合连续时间 Semi-MDP GAE 彻底封死任何拆步截断躲超时套利；
  - 将全局线性衰减的 `int_coef` 与全局 `adv_ext` 标准化升级为**分场景 EMA 门控探索系数 $\beta_b$ + 轨迹组优势均衡 + 轨迹级 RMS 软均衡**；
  - 将 v4.0 的 `w(s) = 0.35 * sqrt(staleness) + 0.65 / (1 + max(EMA, 0)/80)`（导致 4 关退化为 25% 均匀采样）替换为解耦优先度 + 有界陈旧度（`rho_stale = 0.12`）真 PLR，将 >85% 算力集中到未破冰前沿关。

### 2.2 v4.1 → v4.2（`d3e86dc`）

- **逐厨师技能承诺（`apply_chef_commitment_mask`）**：解决双厨共用 `STEP_SKILL_2P` 时，一名厨师 `0.16s` 完成拿放/卡死打断另一名厨师长距走位或切菜的根因；在 PPO 更新中引入 `dec_mask = (safe_am.sum(-1) > 1)`，仅在真实决策步计梯度/熵/KL。
- **离散里程碑好奇心门控**：引入 `||term_cs - cur_cs|| > 1e-3` 门控与进度量化（切菜 `1/8`、烹饪/搅拌/洗碗 `1/4`），仅对真实里程碑跃迁计内在奖励、写入 NGU 记忆与训练 RND，新增 `curiosity[45]` 追踪已装入洁净盘的熟料。
- **单关证明配置与审计增强**：新增 `oc2_rl/configs/a100_native_v4_1_4_proof.yaml`，`[Scene Audit]` 增加 `ckd%`（已熟锅）、`cPl%`（熟料入盘）、`pl3%`（三料盘）。

### 2.3 仓内历史代码清零（`02b540e`）

- 全面移除 v1–v3 遗留代码（共删除 87 个旧文件、17,533 行）：Python 模拟器 `oc2_rl/sim/*`、`oc2_rl/core/*`、`oc2_rl/skills/*`、`oc2_rl/models/*`、`oc2_rl/eval/*`、`oc2_rl/tools/*`、离线 UTD `train_native_utd.py`、旧桥接 `src/`、`oc2_rl/bridge/real_env.py`、旧版配置与单测、旧部署文档 `docs/LINUX_DEPLOYMENT_A100.md`。
- 精简 C# Mod，移除废弃的 `Discovery.cs`、`Janitor.cs`、`SemanticActions.cs` 与 `0Harmony20.dll`。

### 2.4 v4.2 → v4.3

- **Unity 服务端精确掩码与快照净化（`StateExtractor.cs` / `SkillExecutor.cs`）**：
  - 直接查询 Unity 原生服务端接口（`IHandlePickup / IHandlePlacement / ClientInteractable / IHandleCatch / CanHandleThrow`）导出逐厨师位掩码 `p_int / p_wrk / p_thr`；
  - 过滤预留盘、盘堆内部子盘、垃圾桶/传送门转交幽灵物品，透出 `CleanPlateStack` 顶盘内容物；
  - 补充 `host_on_fire`、`is_flying`、`is_throwable`（调用 `CanHandleThrow` 准确排除已装料 `PreparationContainer`）、丰富手持物品字段；`SkillExecutor` 同步升级 `OP_THROW_AT` 校验与 `ReadTargetFireLit` 父节点火源查找。
- **观测装填与掩码审计加固（`native_obs.py` / `native_env.py`）**：
  - 火焰 Token 限流 `MAX_FIRES = 8` 且 Tier-0 `fire` 独占灭火 `OP_WORK`（燃烧站点/物品掩码全屏蔽）；
  - Tier-2 物品先于 `item_host_ids` 完成优先级排序与预算截断，杜绝未装入物品幽灵去重底层站点；
  - 统一改用 Floor-aware 3D 距离 `_dist3`；引入承诺目标 `pinned_id` 全层级防驱逐；持可抛物时新增的远端空台面严格标为 `throw_only`；操盘模式仅留 1 个规范化退出控制台 + 9 兜底动作；修正 `DirtyPlateStack` 误置 `g[30]`。
- **好奇心终极净化与零回访 NGU（`native_obs.py` / `curiosity.py`）**：
  - `curiosity_state[0..5]` 与 `[42]` 严格归零（清除可逆拿放/灭火器/火势蔓延 Noisy-TV）；
  - `cook_prog / mix_prog` 严格封顶 `1.0` 并彻底剔除烧焦/过搅拌/着火厨具；
  - 引入 `has_started_cook`（`cp > 0.01 or mp > 0.01`）实现半熟料离火/换锅不变性，同时保持未加热死锅严格为 `0`；
  - 修正生披萨面团（同时带 `is_workable` 与 `is_cookable_prep`）误归厨具的问题；
  - `[40]` 改为仅计水槽内脏盘（被动回盘口刷脏盘产生 `0` 变化）；平台位移量化由 `0.4m` 放宽至 `1.0m / 30°`；
  - `EpisodicNoveltyTracker` 新增无界每回合 `_seen` 集合（`1e-3` 量化 + `revisit_tol = 1e-4`），任何重访返回精确 `0.0`，即使超过 128 槽回绕也永不复活。
- **训练稳定性与评测工具（`native_model.py` / `train_native_real.py` / `native_env.py` / `eval_native_real.py`）**：
  - 注意力/动作 `-1e9` 掩码、`softmax`、`Categorical`、`log_prob`、`entropy`、KL 与 PopArt 损失全部移出 AMP 强制 FP32 执行；
  - 新增零出餐熵守卫 `compute_guarded_ent_coef`（前沿层 `EMA <= 0` 锁住 `ent_start`）；
  - 技能承诺新增 `moving → working` 时长预算重置与同 ID 多槽合法匹配；`held_pct` 指标改由 `globals_vec[..., 29]` 统计；
  - `eval_native_real.py` 与 `OC2NativeRealEnv` 支持 `--windowed`（Windows 720p 有窗渲染，用于可视化评测与录屏）。

### 2.5 v4.3 → v4.4

触发原因：全 43 关从 `u1367` 续训到 `u1801`（368 万步）后，指标看起来"越训越差"。逐关审计 + 真机 probe + 对照《Hands-on Modern RL》（ch.9 critic/advantage、ch.10 PPO/GAE/长程规划、ch.14 内在动机/MARL/分层、工业附录 async-training/training-debugging/monitoring）得出以下根因与修复：

- **Bridge（C# Mod）**：
  - `StateExtractor.IsChefIncapacitated`：同时满足"无地面接触且竖直速度 `< -3 m/s`"，或者人已低于场景最低台面 `2.5m`，即判为坠落/等待重生，并在快照里导出 `players[i].incap`。`SkillExecutor` 对这样的厨师改为被动 WAIT（状态 `falling`），**不再触发早停**。旧逻辑下，下落厨师每帧都报 `stalled`，双人宏步被切成 0.08s：`s_mine_5_3` 有 40% 决策步花在别人下落上，审计里 `fall=3276` 就是这么来的。
  - `NavigateToward`：避开队友的 A\* 失败时，改为不避让队友再规划一次，两次都失败才报 `stalled`。旧逻辑下，队友站在 1 格宽通道里会让目标被判"不可达"，开局 0.16s 就直接 stalled。
  - `StateServer`：每条同步指令都用新的 `SyncRequest`；超时后标记 `Abandoned`，主线程跳过不执行。旧逻辑复用同一个请求对象，超时后迟到的回复会填进下一条指令的回复槽，造成请求和回复错位。Python 端 `step_skill_2p` 收到 `{"error":...}` 时改为抛异常，由 env 层按截断恢复；旧逻辑会被误判成 `round_active=False` 的终局，并产生 `-score` 的伪奖励。
- **课程 / PLR**：
  - **异步 PLR 概率从未生效**：`async_env._reader_loop` 里 `cur_probs = ...` 只创建了局部变量，Actor 端一直在已解锁关卡上**均匀**采样。现改为可变容器下发。
  - 解锁条件由"前沿层平均分 EMA ≥ 40"改为"≥ 80% 的关卡出餐 EMA ≥ 1 且访问 ≥ 10 次"。旧条件下，`u271` 时一关 `1_1`（约 344 分）加上计时冻结关的 0 分，把均值推过了线。
  - 优先级改为可学习性 `0.3 + 4p(1-p)`（`p` 是有出餐回合的比例 EMA），已掌握的关卡衰减到 0.08。
  - 新增配置项 `reset_unlocked_on_resume`。
- **PPO / 优势**：
  - 删掉分组标准化、逐轨迹 RMS 均衡和无奖励片段清零，改为 `A = A_ext/σ_ext + β·A_int/σ_int`（σ 取自 PopArt），再做一次批级标准化。
  - **Decoupled PPO**：信赖域以当前 learner 策略 `π_prox` 为中心，每个样本乘 `min(1, π_prox/π_behav)`，KL 早停也相对 `π_prox` 计算。
  - GAE 前用当前 critic 重估 `V(s)`；PopArt 统计每批都更新。
  - `λ_t = λ^{Δt/Δt_ref}`。
- **内在动机**：
  - RND 项由 `err/rms` 改为 NGU 调制 `α = clip(1 + (err-μ)/σ, 1, 5)`，只放大、不压低。
  - 内在 GAE 改为非回合式（RND 原文做法）。
- **熵守卫**：退火进度改为 `min(progress, 前沿层成功率)`。旧版用前沿层平均分 EMA，在计入超时扣分后永远 ≤ 0，`ent_coef` 被锁死在 0.012。
- **Env**：
  - 新增 stall 冷却掩码：某厨师对目标 X 报 `stalled` 后，在它移动 ≥ 1.5m 或经过 3s 游戏时间之前，屏蔽对 X 的同类技能；INTERACT/WORK 共用可达性，THROW 单独计。旧版在 `1-4` 上观察到连续 33 次 stall。
  - fall 改为按"事件次数"计数；坠落厨师的掩码锁成只能 WAIT。
- **监控**：新增 `kl_lag / clip_frac / grad_norm / behav_w / dec_frac / adv_abs_gt2 / rint_nz / int_dead_trajs / pos_ext_trajs / stall_frac / incap_frac / cd_masked / ext_sigma / int_sigma / tier*_succ`，并在 Scene Audit 中输出逐关的 `succ / dEMA / incap / cd`。

### 2.6 v4.4 → v4.5

触发原因：v4.4 在 `u2376`（4.86M）解锁 Tier 1 后，又跑了 3.1M 步：`rapids_2_1 / balloon_2_2 / balloon_2_3` 的成功率始终是 0，Tier 1 逐关 `cd=36–92%`、`stl=12–32%`，RAW_MOVE 占比 17–24%。

- **根因 1：动态分割地形下，掩码不管"人能不能走到"**。Tier 1 的厨房会分开：rapids 的筏子会漂走，balloon 的吊篮会脱离，mine 的地面会裂开。Unity 的 `CanHandlePickup/Placement` 不考虑距离，这些对岸目标仍然被标成可交互，结果是执行器 stall，接着冷却掩码代替策略做了探索。
  - **修复**：C# 每次快照都从每个厨师出发，在实时 PhysX 地面上做 0.6m 网格泛洪填充（共享探测缓存，跟随玩家传送门，实测平均 1–2ms，p95 ≤ 5ms），然后用结果门控：
    - `p_int / p_wrk`：目标 1.45m 内必须有可达的站位格（v4.6 修正为 1.95m，见 2.7）；
    - `p_thr`：目标 1.2–4.4m 内必须有可达的站位格（v4.6 修正为 1.2–7.6m，见 2.7）。
  - `THROW_AT` 的站位改为在可达格中挑选。旧的 4 射线搜索常常直接返回对岸的目标本身。
  - 实测（同一个 v4.4 策略，只换新 DLL）：`rapids_2_1` stall 31.5% → 3.9%，`balloon_2_2` 27.3% → 4.3%。
- **根因 2：RAW_MOVE 朝悬崖方向也是"合法"的**。C# 新增导出 `players[i].raw_ok`（8 个世界方向的安全位，判定与执行器护栏一致），Python 按 D4 变换反解映射到各个兵底动作。操盘时不屏蔽，WAIT 始终合法。
- **根因 3：PLR 按回合采样，算力却按步数消耗**。常 stall 的关卡 `dt` 只有约 0.36s，每回合的步数是健康关卡的 2 倍，卡死的关卡因此占了双倍算力。修复：采样概率除以每关的回合步数 EMA（`step_normalize`）。
- **指标口径修正**：`cd_masked` / Scene Audit 的 `cd` 改为"被冷却掩码移除的合法实体动作占比"。v4.4 统计的是"至少屏蔽了 1 个动作的步数占比"，夸大了影响。重置失败日志新增 `eps_since_spawn / last_rss / proc_age`，用于定位 rc=-11 崩溃。
- **仍属于策略学习问题、而非物理 bug 的部分**（probe 证据）：
  - `balloon_2_3`：策略已经能做出完整的 Marinara（虾 + 鱼 + 意面），手持满盘 42 步，其中 10 步出餐口可达且合法，但一次出餐都没尝试。
  - `rapids_2_1`：另一个岛上的厨师没有任何可做的物理动作，这是关卡设计如此。
  - 这两类需要的是探索与信用分配上的改进。
- **训练**：从零重训至 `upd 5088`（10.42M 步，`a100_native_v45_all43_20261212_153952`）后平滑停机并保存 `final.pt` 供 v4.6 热续训。

### 2.7 v4.5 → v4.6

触发原因：v4.4 的 8M 步 run（`20261212_073710`）在 `u2376` 解锁 Tier 1 后，`cdMask` 从 0.24–0.42（均值 ≈0.33）升到 0.55–0.72；`s_rapids_2_1 / s_rapids_3_5 / s_balloon_2_2` 的 `cd = 79–95%`、`stl = 27–39%`、出餐始终为 0，`s_balloon_1_5` 单局 `stalled` 达 24.3%。随后用 v4.5 的可达性掩码 DLL 做真机 probe（同一策略、只换 DLL），定位出以下 5 个根因。

- **根因 1：两套探针口径矛盾（空气墙）**。`ProbeCellFast`（可达性泛洪）用 `0.16m` 半径 `SphereCast`，跨过 `s_balloon_1_5` `x≈15.8` 的地板拼接缝；`IsPointOpenChasm`（防坠崖 / `raw_ok`）用零半径 `Raycast`，一针扎进缝里判悬崖。于是可达性报"通"（`alias1=0`，95.9% 步数），安全护栏却把 `x=14.5` 的东移、`x=17.2` 的西移全部屏蔽。裸摇杆实测双厨师能在 `x=14.5 ↔ 21.0` 无缝来回（0 掉落），证明缝本身可走。
  - **修复**：探针半径统一为 `0.24m`；`REACH_INTERACT_R 1.45 → 1.95m`（原生 `GetFacingGridOccupant` 允许 `1.64m` 停靠 + `0.6m` 格量化 `hypot(0.6,1.8)=1.90m`）；给 `IsPointOpenChasm` 增加窄缝桥接（`0.18/0.36/0.54/0.72m` 双侧共面、总跨 `≤ 0.90m`、`|Δy| ≤ 0.65m`），真悬崖（`≥ 1.20m`）仍 0 误报。
- **根因 2：本地 A\* 窗口绕不过长吧台**。`15×15` 窗口半径 `5.95m`，`s_balloon_1_5` 中央长台 `9.6m`。
  - **修复**：新增 `StateExtractor.TryPlanReachPath`，本地规划失败时在可达格图上做全局 BFS（最长 32 个路径点，支持降采样）。
- **根因 3：投掷射程被截断**。`REACH_THROW_MAX = 4.4m`，而真实抛物线 `v=18m/s, 12°` 在台面约 `6.8m`、地板约 `7.4m`；且 `teammate` Token 的 `uid=0`，无法 `THROW_AT(teammate)` 利用原生接物。
  - **修复**：`REACH_THROW_MAX 4.4 → 7.6m`；`TryFindThrowStand` 改为遍历全部可达格（`1.3–7.6m`，优先 `≤ 5.8m` 可靠落点）；`SkillExecutor` 松手判定改为 `1.1–6.2m` 直接松手、`6.2–7.6m` 需已站上可达抛掷位/岸边；导出逐厨师 `mate_thr`，`teammate` 只开放 `THROW_AT`；Tier-3 跨岛仅抛掷台面改用实时 `p_thr`（不再是 `2.0..4.6m`），并按 `(跨岛, 距离)` 优先。
- **根因 4：摆渡台面停靠距离超阈值**。`s_balloon_2_2` 双厨师走到南侧栏杆极限 `z=6.44m`，距台面中心 `1.64m`，而 `REACH_INTERACT_R=1.45m`、执行器近场 `1.48 / 1.25 / 1.55m` 全部小于 `1.64m`，`p_int` 整局为 0。
  - **修复**：`REACH_INTERACT_R = 1.95m`，执行器近场统一 `1.85m`（含 `dGoal / PathReachedGoal`）；站点导出 `is_dyn`（移动 / 副 `GridManager`，或相对初始位姿位移 `> 0.2m`），Tier 3 预留 2 个槽位防止摆渡台面被静态台面挤出。
- **根因 5：投掷 LOS 用了玩家障碍掩码**。只挡玩家的隐形围栏（`TableBlock / Water / PlateStationBlock`）会把抛掷射线挡住。
  - **修复**：`HasClearThrowLOS` 改用 Unity `Attachments` 层碰撞矩阵（`GetThrowObstacleMask`），只认真实实体墙。
- **根因 6（v4.5 `u2000+` 平台期核心元凶）：网络 Lipschitz 常数爆炸与单步 `approx_kl` 爆到 `199,165`**。在 `u5000` 检查点上做 FP32 单步 `lr=1e-4` 复现证实：参数最大变动仅 `0.0001`，但经无 QK-Norm 的注意力（`blk1 Δ=8.83`）→ 未正交初始化/无权重衰减的 GRU（`W_hh=19.1`，隐态 `±1` 翻转 `Δ=1.75`）→ 无界双线性指针头（`sq` 范数 `0.01→8.51`，合法 logit `absmax=71.24`）三级放大出 `Δptr_dot=33.69`、`Δlogp=22.14`，单样本直接把 `approx_kl` 炸到 `236,937`，导致 `u4000+` 有 `77.6%` 更新被早停腰斩、`grad_norm` 膨胀 `4.3×`、`clip_frac` 萎缩到 `0.041`。
  - **修复**：Actor 与 Critic 全部 Transformer 块与池化/指针头升级为**无仿射 QK-Norm**（`elementwise_affine=False`）+ 有界头缩放 + `1/√(2L)` 残差出口初始化；GRU 正交初始化 + 后置 `LayerNorm`；全部动作 logits 加 **`15.0 * tanh(logits / 15.0)` soft-cap**；优化器升级为解耦 **`AdamW(weight_decay=1e-4)`**（仅 2D+ 权重衰减，PopArt/LN/bias 不衰减），`lr_scale` 下限放宽至 `0.30`。
- **根因 7（矿洞跨裂沟停错边 + 64 步短视界信用分配）**：真机测 `s_mine_2_5`（`stl=15.6%`）发现厨师走到距目标 `1.3m` 但中间隔着 `1.2m` 矿洞裂沟的对侧时，近场伺服与 A\* 误判已达 `≤1.85m` 而不绕桥；同时 `T=64`（~40s）切片中 `89%` 无正外在分，而 `int_coef_start=0.35` 持续牵引“只做菜不上菜”。
  - **修复**：`PlanLocalAStar` 与 `TryPlanReachPath` 拒绝中点为 `IsPointOpenChasm` 的隔沟站位，近场伺服遇隔沟 `!IsSafeStepDirection` 回退 `NavigateToward` 绕桥；`rollout_steps: 64 → 96`（`batch_chunks: 64 → 96`，视界 ~60s）、`int_coef_start: 0.35 → 0.25`。
- **真机验收**：
  - `s_balloon_1_5`：脚本往返跨缝 + 绕 9.6m 吧台 `stalls = 0`；原 v4.5 策略零重训直接出餐 1 单（`score -120 → -45`，`stl 24.3% → 1.4%`，`falls = 0`）；
  - `s_balloon_2_2`：4 格摆渡台 `is_dyn=[True]*4`、`p_int=[1,1,1,1]`，P0 放盘 → 自动摆渡 → P1 取盘端到端全部 `True`；
  - `s_rapids_2_1`：P0 跨河抛出鸡块由 P1 空中接住，P1 通过 `THROW_AT(P0)` 反向回抛由 P0 空中接住（双向各 1 步完成）；
  - `s_rapids_3_5 / s_mine_2_4 / s_mine_5_3`：`3_5` `stl` 从 `22.9% → 8.1%`，`2_4` `stl` 从 `17.4% → 9.1%`（160 步出 2 单得 170 分），`5_3` 悬崖安全回归通过（`deliv = 1, falls = 1, incap = 2.7%`）。
- **测试**：新增 `test_v46_teammate_throw_dynamic_shuttle_and_cross_gap_throw_counters` 与 `test_v46_lipschitz_stability_softcap_and_adamw_param_groups`，全套 **26 项**通过。
- **训练**：因网络架构升级（QK-Norm / post-GRU LN / soft-cap）且避免旧权重分布偏移，**从零重训**（待容器内存扩容后按 64 路启动）。

### 2.8 v4.6 → v4.9（`45d76a5`, `5c3da47`, `56b76f7`, `1094d22`, `fcea6f3`）

- **算法与基础设施（v4.7–v4.8）**：修复 `RAW_MOVE` 扁平 Softmax 熵套利（`Q.detach()` 分层去偏，见 [learn/02](./learn/02_raw_move_entropy_arbitrage.md)）、静盘到空盘无操作过滤、自动垂直电梯追踪与跨步原点记忆、平台可达高水位 `ever_reach_core`；在 `liboc2_cpucap.c` 加入原生 C 启动/孤儿看门狗，并用 C# `Monitor` 替换 Mono WAPI `WaitHandle`，彻底解决 72 路长跑残留僵尸进程问题；容器扩容至 `128 GiB / 128 核`，稳定跑通 72 路 22M 步。
- **服务端权威同步与 Bridge 模块化拆分（v4.9, `fcea6f3`）**：
  - 掩码与状态提取统一优先查 `ServerAttachStation / ServerInteractable / ServerPlayerAttachmentCarrier`，配合 `_knownItemIds` 即时重扫，消灭 1 帧滞后与 0.3s 新生食材盲窗；
  - `SkillExecutor.Tick` 为已按交互键的 `Phase 1/2` 提供 `+0.35s` 结算宽限且不被队友早停截断；
  - 手持/地面厨具共享 `WriteUtensilCookMixFields()`，真实 `on_cooker` 查服务端加热/搅拌开关；
  - `ComputeTravelatorCompensatedMove` 修正单位化油门导致的 11 m/s 甩出；
  - 将 4398 行 `StateExtractor.cs` 与 1579 行 `SkillExecutor.cs` 按职责域拆分为 `src/StateExtractor/`（8 模块）与 `src/SkillExecutor/`（4 模块），单测增至 37 项全过。

### 2.9 v4.9 → v4.11（0 分关与动态裂地 275 坠落纯几何闭环）

触发原因：对 pre-`fcea6f3` 22M 步训练中 `s_dynamic_stage_02` 单局 275 坠落以及全部 9 个长期 0 出餐关执行真实 headless Unity 逐关审计与 5 轮"假设 → 修复 → 复测"闭环（完整报告见 [learn/03](./learn/03_zero_score_bridge_geometry_audit.md)）：

- **动态裂地防坠（`s_dynamic_stage_02` R1–R5 & F1–F3）**：
  - 窄缝桥接上限由 `0.90m` 收紧至胶囊几何安全值 `≤ 0.52m`（0.10m 细步），拦住 `0.61–0.65m` 浅水河缝同时保留 docked 摆渡缝；
  - 新增 `GridManager` 速度追踪 + 伽利略相对位移前瞻 `IsPointOpenChasmMoving` + 2D 墙壁切向滑行角守卫 + 缝中跳过反推刹车 + `m_bRespawning / IsRespawning` 权威判别。
- **9 个 0 分关寻路、掩码与控制阻尼闭环**：
  - 取消局部 A\* `clippedAtWindow` 贪心抢占，未达目标优先走统一零 PhysX 居中裕度 Dijkstra（`+0.85 * miss4 + 0.20 * missDiag`）；
  - 新增 `FindWalkablePortalEntryCell` / `IsPlayerPortalReachableFor` 实墙直通校验；`IsReachableFor` 统一开启 `!IsGoalAcrossOpenChasm`；跨宏步维护 `_wasTeleporting`；
  - `TryApplyMomentumBrake` 升级为伽利略相对速度阻尼刹车（消除 2m 窄楼梯 `±6 m/s` 极限环震荡）；`IsSafeDashPath` 加坡度守卫；`NavigateToward` 加 `±0.30m` 胶囊肩宽拐角滑行脱困；`HasSafeFloorBeneath` 消除陡楼梯冲顶自然腾空的假 `falling`。
- **最终版 DLL 实机验收**：9 个 0 分关 + 3 个非回归关（`s_wizard_3_3`、`s_wizard_5_5`、`s_dynamic_stage_02`）**12/12 全通过**，其中 `s_dynamic_stage_02` 180 步随机合法策略降至 **`0` 坠落（`0.00%` incap）**。
- **训练**：部署最新 Python 与 `OC2StateBridge.dll` 至 `a100`，72 路全战役 43 关**从零开始重训**并建立每小时自动巡检。

### 2.10 v4.11 → v4.12（`868c3cc`, `f56d223`, `7c90fb0`, `f43bace`, `cf6fac5`, `8dd3da6`, `edaba5c`）

- **推理/训练性能与零泄漏停机（`868c3cc` 等）**：
  - 新增 `_CudaGraphActorRunner`：固定 bucket `(8, 16, 24, 32, 48)` 预捕获 Actor-only CUDA Graph，pinned CPU `float16` 暂存层直读 SHM，跳过未使用的 Critic；`act_actor_only` 采用无分支 Gumbel-Max 采样并保证全空掩码行回退 `WAIT`（零 GPU→CPU 同步）；异步推理服务 `max_batch_wait_ms = 4.0`、`flush_batch = min(16, max(8, E//4))`。
  - Learner 引入 fp16/SDPA 优化；`liboc2_cpucap.c` 增加原生启动/孤儿看门狗；`OC2_KILL_FILE` / `QUIT` 零泄漏清理；`StateServer` 纯托管 `Monitor` 替换 WAPI `WaitHandle`；`Plugin` 增加 Linux 优先 libc `_exit` 的 `HardExit`，后台线程彻底禁止调用 BepInEx Logger。
  - 冷启动：修复 `boot_sem` 排队崩溃（预关闭旧进程、仅 spawn 阶段持有信号量、默认 `OC2_BOOT_SEM=14`）；`CollectStatus` 在 Loading 期消除 `FindObjectOfType` 并恢复安全加载轮询；可达性掩码改为两遍零 PhysX 计算；`WriteItems` 与 Collider 扫描约 20× 提速。
- **纯几何物理修复**：
  - `8dd3da6`：纯物理传送带运动学、缝后守卫与锐角路点处理；
  - `edaba5c`：恢复持物状态下的电梯/传送门掩码，修复移动平台、传送带、楼梯与下沉地板坠落；
  - 新增 `test_v412_portal_lift_held_masks_and_bridge_invariants` 等单测。

### 2.11 v4.12 → v4.13（`38069f1`, `378afc6`）

- **厨师意图 Token（`D_ENT 64 → 72`）**：`apply_intent_features` 把队友最新技能目标/技能类型/`WAIT`/`RAW_MOVE` 方向/`stalled` 状态以及自身最新实体目标写入实体 Token `64..71`，为两个独立演员提供纯去中心化协作信号。
- **SIL 成功回放（可选）**：新增 [sil.py](../oc2_rl/algo/sil.py)；异步训练池在释放 SHM 槽位前把每条块拷入 per-env episode stitcher，仅保留含正外在奖励的回合，按场景保存真实得分 Top-K，用连续时间 Monte-Carlo 回报做自模仿更新（默认 `sil.enabled = false`）。`378afc6` 让 `sil.scenes: [frontier]` 跟随实时 PLR 前沿池，包含低层未破冰 holdout。
- **训练工程**：新增独立 `gae_lambda_ext`；`adapt_state_dict_for_warm_start` 对仅尾维增大的权重做零填充（函数保持温启动，如 64→72）；新增 `test_v413_sil_intent.py`（9 项）。
- **清理**：随后的配置清理移除 v4.13 临时 A/B 与旧 v4 配置；当前仅保留 v4.14 三份生产配置。

### 2.12 v4.13 → v4.14（当前版本：`0733a30`, `2b62c65`, `d5cb6ed`, `18a6539`, `2cac753`, `124ed84`, `bd1be5c`, `ea16c2f`, `98ea88a`, `6ff6e68`）

- **观测 v414（`D_ENT = 184`）**：
  - 新增 112 维逐槽无损时序张量 `72..183`（`qty 8 + chop 8 + stg1 48 + stg2 48`），订单需求按时间顺序（由内到外反转）编码两阶段工序，消除负号编码；
  - `28..51` 改为 S_K 不变节点多重集摘要与零位（`_finalize_v414_node_summaries`），`Globals g[21:29]` 同步改为自身节点摘要；
  - `sk_augment = true` 每回合随机置换 `IngSlot` 标签（`slot_perm`）做 S_K 数据增广；`sk_equivariant = true` 在 Actor 与 Critic 挂接无参数 `ThermometerPairwiseKernel`（44 维成对多重集/剩余工序收缩边）与 `RelationalPairModule`（4 头 QK-Norm 边值注意力 + sender-gated 存在最大值读出 + `8·tanh` 注意力偏置）；`0733a30`/`d5cb6ed` 增加跨通道 S8 核与平台登板。
- **四通道单调好奇心与 EV 去偏（`0733a30`, `2b62c65`, `d5cb6ed`）**：
  - `V414_CUR_SLICES` 将 48 维状态分为切菜 `0..3` / 烹饪 `4..19` / 装盘洗碗 `20..31` / 单调拓扑 `32..47` 四通道，独立 `FactoredRNDModule` 与 `FactoredEpisodicNoveltyTracker`；各通道独立 `_seen`/kNN 环表与分量高水位 `hwm = max(prev, z)`（零笛卡尔复活、零状态回落复活）；`2b62c65` 修复双用途厨具 `utensil_mixer_01` 倒料入二阶段 `Mixer → Oven/Steamer` 的进度回退；
  - `episodic_int: true` 在回合边界切断内在 GAE；`ev_debiased_adv: true` 用 `RunningAdvantageRMS`（慢 EMA β=0.02，下限 `0.25·σ_PopArt`）替代 PopArt 回报标准差，修正 $\sqrt{(1-\text{EV}_{\text{int}})/(1-\text{EV}_{\text{ext}})}$ 优势尺度膨胀。
- **Bridge 与平台/地形纯物理修复**：
  - `d5cb6ed` / `18a6539`：`PilotMovement / PilotRotation` 平台导出 `board_pos / on_mask / p_int`，新增纯物理登板状态机；修复同父级 `MovingFloor` 兄弟平台映射与 worker 软链接刷新；`StateExtractor` 导出平台 `on_mask`；
  - `98ea88a`（2026-12-18）：修复陡楼梯过冲、下沉踏步石逃逸（`6.40m` 细扫、`refY = pPos.y`、`≤0.36m` 窄缝 + `±0.18m` 肩宽）、墙角夹持与传送带实时带面守卫。
- **生产配置与运维**：
  - 新增 `a100_native_v414_all43.yaml`（72 路、18 分片、22M 步）、`a100_v414_verify4.yaml`（48 路、12 分片、2M 步）与 `a100_native_v414_all43_cont40m.yaml`（从 22M 检查点温热续训至 40M，`resume_keep_step: true`，`max_rss_mb = 1750`）；
  - `bd1be5c` 支持可配置 `OC2_GLOBAL_STOP_FILE`（默认 `/tmp/oc2_stop_all`）与端口隔离；`124ed84` 保证异步池停机清理；`ea16c2f` 恢复 40M 续训的 72 路配置；
  - `6ff6e68`（2026-12-22）清理死代码与过期配置（删除 `bench_linux_a100.py`、旧 v4/v413/v414 A/B 配置及若干无用接口），同步部分 v4.14 文档；
  - 新增 `test_v414_zero_prior.py`（14 项），全套离线回归 **65 项** 通过收集。

---

## 3. 历史性能与吞吐演进对照

以下为 `ssh a100` 32 路真机在不同代际的实测/设计对照数据：

| 指标 | v3（32 路同步微动作） | v4.0 实测（32 路异步，`max_skill_dt=1.0s`, 112 ent） | v4.1+ 标准（32 路异步，`max_skill_dt=1.8s`, 96 ent） |
| :--- | :---: | :---: | :---: |
| **聚合步速** | `~65–165 micro/s` | `267–288 macro/s` | `~230–270 macro/s` |
| **等效实时倍速（RT）** | `13–33× RT` | `165–185× RT` | `~200–240× RT` |
| **单轮 PPO 更新耗时** | `~1.8s` | `1.34–1.44s`（`cuda:0` bf16） | `~1.1–1.3s`（注意力计算降 ~25%） |
| **容器总内存（Anon/RSS）** | `32–42 GiB` | `28.7–31.2 GiB / 64 GiB` | `~28–32 GiB / 64 GiB` |
| **CPU / GPU 利用率** | `40/64 核`，单卡 | `~26/64 核`（0 限流），双卡分离 | `~26/64 核`（0 限流），双卡分离 |
| **有效决策视界（`T = 64`）** | `12.8s` | `42–55s` | `55–80s` |

> **v4.14 72 路参考规格**（配置模板见 `oc2_rl/configs/example.yaml`，实际配置已忽略）：`num_envs = 72`、`num_proc_shards = 18`（每进程 4 个独立 env 线程）、端口池 `8810..10610`、`T = 96`、`n_slots = 160`、`d_ent = 184`；稳态聚合吞吐 `~650–1200 macro/s`（`~500–900× RT`），容器内存 `~55–80 GiB / 128 GiB`（警戒线 `105 GiB`），单轮 PPO 更新 `~1.4–1.9s`，有效决策视界 `~60–90s`（详见 [03_UNITY_BRIDGE_AND_INFRA.md](./03_UNITY_BRIDGE_AND_INFRA.md) §3）。

### 3.1 v4.14 实测训练数据归档（2026-12-16 ~ 2026-12-23）

| 运行批次 | 关卡数 / DLL | 进度（`upd` / 步数 / 回合） | `T0` succ (ema) | `T1` succ (ema) | `T2` succ (ema) | `T3` succ (ema) | `peak_T3` | `stl` / `incap` | `score_max` / `del50` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `v414_all43_22m` | 43 关 | `u3580` / `21,995,520` / `87,936` | `100.0%` (`335.5`) | `89.5%` (`108.7`) | `77.2%` (`-7.5`) | `65.9%` (`-38.9`) | `70.5%@u3559` | `3.64%` / `2.82%` | `1176` / `1.32` |
| `v414_cont40m` | 43 关（续训） | `u6510` / `39,997,440` / `68,137` | `100.0%` (`394.3`) | `97.0%` (`131.1`) | `80.2%` (`-26.8`) | `74.5%` (`0.7`) | `76.5%@u6346` | `4.33%` / `3.73%` | `1160` / `2.08` |
| `v414_refactored_cont15m` | 43 关（`d908021c` 续训） | `u2441` / `14,997,504` / `61,620` | `100.0%` (`388.8`) | `92.7%` (`119.2`) | `79.3%` (`26.8`) | `68.7%` (`-1.3`) | `75.7%@u1` | `3.44%` / `1.17%` | `1080` / `1.66` |
| `v414_new1_40s_60m`（进行中快照） | 40 关*（`NEW1 0f567051` 从 0） | `u5955` / `36,587,520` / `156,379` | `100.0%` (`350.9`) | `95.6%` (`104.1`) | `88.6%` (`26.9`) | `66.3%` (`-0.7`) | `74.4%@u5781` | `1.77%` / `2.85%` | `1104` / `1.58` |

> `*` `v414_new1_40s_60m` 排除 `MovingPlatform2`、`MovingPlatform5`、`s_mine_4_3`（40 关：`T0=6, T1=8, T2=9, T3=17`）。

**传送带弯道修复（`9b62e48` → `NEW1/NEW5`）实机对比记录**：
- 17 关 34 局同策略配对 A/B（基于 `cont15m u1185` 快照）：`OLD (d908021c)` 跌落 `21` / stall `406` / inv `15` / 总分 `-1189` / 交付 `40`；`NEW1 (0f567051，仅修 relRbVel)` 跌落 `63`（其中 `s_mine_4_3` 占 `47`）/ stall `319` / inv `12` / 总分 `-137` / 交付 `52`；`NEW2 (c535f281)` 跌落 `32` / stall `543` / inv `19` / 总分 `+252` / 交付 `53`；`NEW5 (086215fd，s==1 单帧中心滞后)` 跌落 `33` / stall `453` / inv `14` / 总分 `-1580` / 交付 `38`。
- `s_mine_4_3` 确定性实机录屏对比（`cont15m final.pt`，`seed=42`，`90s` 游戏时间，零重训）：`OLD (d908021c)` `0` 分 / `0` 交付 / `41` stall / `0` fall → `NEW5 (086215fd)` **`+161` 分 / `3` 交付 / `5` stall / `0` fall**。

> **历史环境备忘**：A100 容器历史上因 v3 阶段未配后台看门狗且受 `Seccomp: 2` 禁止 `kill()` 限制，曾遗留旧僵尸进程（PID 124427）占用端口 `8806`；因此 v4 生产配置将端口池统一起始于 `base_port: 8810`（v4.11 起动态范围 `8810..9600`，v4.14 扩展至 `8810..10610`）以永久避开。

---

## 4. 历史 Bug 根因档案库（`B01` – `B60`）

每一条历史灾难均已沉淀为 [04_DESIGN_AUDIT_AND_INVARIANTS.md](./04_DESIGN_AUDIT_AND_INVARIANTS.md) 中的永久性不变量与自动化回归测试：

| 编号 | 暴露代际 | 曾引发的故障现象 | 根本原因 | 解决版本与永久性方案 |
| :-: | :-: | :--- | :--- | :--- |
| **B01** | v3 | 84 万步切菜率 `0.0%` | 1P 模式 `SingleplayerChopTimeMultiplier = 5`（35 刀 7s）+ `ent = 0.03` 僵化于均匀随机 | v4.0：`SETUP_2P`（`user_count = 2`）+ 健康熵区间 + 合成优势再标准化 |
| **B02** | v3 | 每局前 100 步全员冻结 | `in_round` 误判为 `flow != null`，未跳过 15s 教学弹窗与 Ready/Go | v4.0：`round_active = flow.InRound && !TimeManager.IsPaused(Main)` + `TickIntroSkip` |
| **B03** | v3 | 切关后前 5–10 步输入被吞 | `InputInjector` 用 `Time.time + 2f` 节流重挂 | v4.0：场景名变化瞬间零延迟 `ForceRehook` |
| **B04** | v3 | 拾取/放下滞后 1 步 | 5Hz 单帧步进，`ChefEventMessage` 下一帧才在 Server 生效 | v4.0：`12.5Hz Update / 50Hz PhysX` + `2` 帧（`0.16s`）settle |
| **B05** | v3 | 切菜前 5 步 0 反馈 | `GetProgress()` 忽略 `m_subProgress` | v4.0：反射计算 `(m_progress * m_chopsPerSlice + m_subProgress) / (m_chopsPerSlice * (m_stages - 1))` |
| **B06** | v3 | 乱冲刺刷好奇心 + 海苔误算已切 | `curiosity_state` 混入厨师 `(x, z)`、得分、订单数；未判 `is_workable` | v4.0/v4.3：严禁坐标/时钟/得分/订单数；严格限定 `choppable_ings` |
| **B07** | v3 | 11 关食材特征碰撞（如 `Dough == Tomato`） | 全局 `idx % 16` 哈希冲突 | v4.0：关卡内确定性匿名 `IngSlot 0..7`（全 44 关 0 碰撞） |
| **B08** | v3 | `V_int` 破坏 Actor 特征 | Actor/Critic 共享 Transformer + GRU | v4.0：双塔零权重共享 + 双独立 PopArt + SmoothL1 |
| **B09** | v3 | 跨回合价值泄漏 & 重置好奇心假峰 | 混用 `terminated / truncated`；在 reset 后新状态计算 `r_int` | v4.0：严格分离 `terminated / truncated` + pre-reset `final_obs` & `term_curiosity_state` |
| **B10** | v3 | 切关高频 `SIGSEGV (rc = -11)` | 加载期间轮询 `GET_FRESH` 触发 PhysX 射线命中半销毁 Collider | v4.0：切关轮询严格仅用零 PhysX `GET_STATUS` |
| **B11** | v3 | 单 Worker 僵死拖垮 32 路 | 看门狗锁在 Unity 主线程 + 固定端口重拉 | v4.0：独立后台心跳看门狗线程（45s 强退）+ 动态端口池 `8810..9600` |
| **B12** | v4.0 | 加速下拾取冷却被拉长至 7.5s | `ClientTime.m_fLocalRunningTime` 读墙钟而非游戏时间 | v4.0：`SkillExecutor` 每帧同步推进 `m_fLocalRunningTime` |
| **B13** | v4.0 | 异步池启动瞬间 `SIGBUS` 崩溃 | 容器 `/dev/shm` 硬限 `64 MB`，SHM 缓冲需 `~185 MB` | v4.0：环形缓冲一律使用 `/tmp` 文件映射 `float16 mmap` |
| **B14** | v4.0/v4.1 | `RAW_MOVE` / `0.16s` 短步刷步截断躲超时 | 定步折扣 + 人为 `max_steps = 360 / 600` 截断提前结束回合 | v4.0/v4.1：连续时间 Semi-MDP 折扣 $\gamma^{\Delta t / 0.65}$ + `max_steps = 2500` |
| **B15** | v4.0 | `MovingPlatform2` 厨师跳崖至 `-1143m` | A\* 无路径时回退 `wp = goalPos` 且无地板探针；非操盘 `RAW_MOVE` 无护栏 | v4.1：删回退 + 全域零半径 `IsPointOpenChasm` + 动量急停 + `6.6m×2.2m` 真朝向冲刺包络（含非操盘 `RAW_MOVE`） |
| **B16** | v4.0 | 操盘对岸浮桥 100% 盲 + 0 好奇心 | `StateExtractor` 未导出 `PilotMovement` 及 `Terminal.m_pilotableObject` | v4.1：导出 `platforms[]` + `exit_pos` + 独立 `platform` Token + `curiosity[46..47]` 位姿变化 |
| **B17** | v4.0 | `1-4` 开局 14 步端走 3 口锅且死锅刷好奇心 | 锅无 `on_cooker` 位 + 灶/锅双重复动作 + 死锅照计 `n_in_pots` | v4.1：导出 `host_kind / on_cooker` + 一格一动作去重 + 未加热死锅严格归零 |
| **B18** | v4.0 | `1-4` 45 空台面稀释 + `4-5` 83 格传送带挤爆 Token | 空普通台面与空传送带未分级裁剪 | v4.1：4 级优先级装填（空台面 `K=6`、空传送带 `K=4`），全 44 关恒 `≤ 68 < 96` |
| **B19** | v4.0 | `4-5 / 5-1` 开关失效 & `3-3` 传送门进不去 | `SwitchStation` 被 `ClientAttachStation` 抢先判 `false`；传送门停在 1.48m 外 | v4.1：`ShouldUseButton` 优先判开关/会话交互；`TeleportalPlayerSender` 导航至中心走入 |
| **B20** | v4.0 | `1-1` 高分压制 `1-4 / MP2` 且 PLR 退化均分 | 全局 `int_coef` 过早衰减 + 全局 `adv_ext` 覆盖 + `staleness` 权重过大 | v4.1：分场景 EMA 门控 `int_coef` + 轨迹 RMS 均衡 + 解耦有界陈旧度真 PLR |
| **B21** | v4.1 | 跨厨房寻路与切菜被队友 `0.16s` 快动作反复打断 | 双厨共用 `STEP_SKILL_2P` 早停，未对忙碌厨师实施动作承诺 | v4.2/v4.3：逐厨师 1-hot 技能承诺 + `moving→working` 预算重置 + `dec_mask` 真决策步更新 |
| **B22** | v4.1/v4.2 | 高频短步刷内在分 + `A ↔ B` 可逆循环与环表回绕复活刷分 | 每步无条件调用 NGU 导致步频膨胀；`EpisodicNoveltyTracker` 对已访态仍返 `≥ 0.05` 且 128 槽回绕后遗忘旧态 | v4.2/v4.3：离散里程碑门控（`||Δz|| > 1e-3`）+ 无界每回合 `_seen` 集合严格零回访 NGU |
| **B23** | v4.2 | 拿放盘/灭火器、故意过煮烧焦与火势蔓延刷爆好奇心 | `curiosity[0..5]` 含可逆持物/交互位；`cook_prog` 未封顶 `1.0` 且烧焦/着火仍计分；`curiosity[42]` 计火点 | v4.3：`[0..5]` 与 `[42]` 严格归零；`cook_prog/mix_prog` 封顶 `1.0` 且剔除一切烧焦/着火厨具 |
| **B24** | v4.2 | 半熟倒锅刷分、回盘口脏盘噪声、生披萨面团漏计切菜 | 仅靠 `on_cooker` 使半熟离火/倒锅来回翻转；脏盘未区分回盘口与水槽；`is_utensil` 早于 `is_workable` 截胡生面团 | v4.3：`has_started_cook` 保持倒锅不变性（死锅仍为 0）；`[40]` 仅计水槽脏盘；先判 `is_workable` 再判 `is_utensil` |
| **B25** | v4.2 | 失控火场挤爆 Token、火焰重复动作、幽灵物品与启发式掩码偏差 | 火焰未设 Token 上限且站/物重复开放灭火；未过滤预留盘/堆内盘；Python 离线规则难覆盖全部 Unity 交互边角（如已装料 `PreparationContainer` 抛掷、脏盘堆误置 `g[30]`、操盘多出口） | v4.3：C# 直查 Unity 服务端原生接口输出 `p_int / p_wrk / p_thr` + 幽灵过滤 + `MAX_FIRES = 8` 火焰独占 + 操盘单出口 |
| **B26** | v4.2 | 0 出餐长跑过早熵坍缩 + AMP 下 `fp16` 溢出 / `bf16` log-prob 漂移 | `ent_coef` 按全局步数无条件线性衰减；`-1e9` 掩码与 `Categorical` 落在 autocast 内 | v4.3：零出餐熵守卫 `compute_guarded_ent_coef` + 掩码/`softmax`/`Categorical`/Loss 强制 FP32 |
| **B27** | v4.2 | 多层关跨楼层误裁剪、承诺目标被驱逐、同 ID 多槽承诺失效 | 2D 距离未计楼层高度差；Tier-3/火焰排序未保活 `commit_tid`；燃烧站同 ID 双槽时只查 `matches[0]`；Tier-2 截断晚于 `item_host_ids` | v4.3：Floor-aware `_dist3` + `pinned_id` 全层级防驱逐 + 遍历所有同 ID 槽匹配合法动作 + Tier-2 先预算再建去重表 |
| **B28** | v4.0–v4.3 | 异步训练 PLR 完全失效（实际按已解锁关均匀采样） | `_reader_loop` 内 `cur_probs = ...` 只创建了局部变量，`_sample_scene` 永远读到 `None` | v4.4：用可变容器 `cur_probs_box` 下发 |
| **B29** | v4.3 | 370 万步停滞，65% 算力喂给 8 个 0 出餐关 | 解锁看平均分 EMA，一关高分离群值加计时冻结关的 0 分把均值推过线 | v4.4：≥ 80% 前沿关出餐 EMA ≥ 1 才解锁 + 可学习性 `4p(1-p)` 优先级 + 续训可重新锁层 |
| **B30** | v4.1–v4.3 | 熵长期约 2.0，出餐轨迹的梯度被淹没 | 无奖励片段 `A_ext` 被清零；仅负分轨迹按 0.35 下限标准化；逐轨迹 RMS 把噪声放大到 2.5 倍；多次重复标准化 | v4.4：按回报尺度合成后只做一次批级标准化 |
| **B31** | v4.1–v4.3 | `s_mine_5_3` 有 40% 决策步是 0.08s 微步，`fall=3276` | 下落厨师每帧报 `stalled` 并早停双人宏步，fall 又按步计数 | v4.4：`IsChefIncapacitated` 后改为被动 WAIT 且不早停，导出 `incap`，Python 侧锁成只能 WAIT，fall 按事件计数 |
| **B32** | v4.1–v4.3 | 窄通道开局即 `stalled`；同一不可达目标被反复选择 | A\* 硬性避开队友所在格；策略看不到"不可达" | v4.4：避让失败后不避让队友重规划 + stall 冷却掩码 |
| **B33** | v4.0–v4.3 | 极端卡顿后偶发请求/回复错位、伪终局与伪负奖励 | `StateServer` 复用同一个 `SyncRequest`，超时后迟到的回复填进下一条指令；Python 把 `{"error"}` 当成状态解析 | v4.4：每条指令新建请求 + `Abandoned` 标记 + 客户端遇错抛异常 |
| **B34** | v4.0–v4.3 | 异步 PPO 首个 minibatch KL 就虚高并触发早停，旧样本梯度被裁成 0 | ratio 与 KL 以滞后的行为策略为基准；GAE 用旧 critic 的值 | v4.4：Decoupled PPO（`π_prox` + `min(1, π_prox/π_behav)`）+ 当前 critic 重估值 |
| **B35** | v4.3 | `r_int ≈ 0.01`，每批 10–15 条轨迹没有任何内在信号 | `r_ep × err/rms`：predictor 学会常见里程碑后，乘积被压到接近 0 | v4.4：NGU 放大式调制 `α ∈ [1, 5]` + 非回合式内在 GAE |
| **B36** | v4.0–v4.4 | Tier 1 分割地形关 `cd=36–92%`、`stl` 最高 32%，3 关成功率始终为 0 | Unity 交互接口不考虑可达性；对岸目标也被标成可交互；抛掷站位搜索会返回不可达的点 | v4.5：每次快照做逐厨师 PhysX 泛洪可达性，门控 `p_int/p_wrk/p_thr`，抛掷站位从可达格中选 |
| **B37** | v4.0–v4.4 | RAW_MOVE 占比 17–24%，大量朝悬崖方向的即时 stall | 兵底动作永远全部合法 | v4.5：导出 `raw_ok` 8 方向安全位，并做 D4 反解映射 |
| **B38** | v4.4 | 常 stall 的关卡拿到约 2 倍算力 | PLR 按回合采样，而低 `dt` 关卡每回合的步数翻倍 | v4.5：`step_normalize`，采样概率除以回合步数 EMA |
| **B39** | v4.5 | `s_balloon_1_5` `x≈15.8` 出现空气墙：可达性放行、防坠崖屏蔽，单局 `stalled` 24.3% | 两套探针口径矛盾：`ProbeCellFast` 半径 `0.16m` 跨过地板拼接缝，`IsPointOpenChasm` 零半径扎进缝里判悬崖；`REACH_INTERACT_R=1.45m` 也小于原生 `1.64m` 停靠距离 | v4.6：探针统一 `0.24m` + 窄缝桥接（双侧共面、总跨 `≤ 0.90m`、`|Δy| ≤ 0.65m`）+ `REACH_INTERACT_R=1.95m` |
| **B40** | v4.5 | `s_balloon_1_5` 中央 `9.6m` 长台绕不过去，贴台面 `stalled` | 本地 `15×15` A\* 窗口半径仅 `5.95m` | v4.6：`TryPlanReachPath` 全局 BFS 兜底（最长 32 个路径点） |
| **B41** | v4.5 | `s_rapids_2_1` 双筏之间无法传递食材，出餐恒为 0 | 投掷射程截断在 `4.4m`（真实 `6.8–7.4m`）；`teammate` Token `uid=0` 无法 `THROW_AT(teammate)`；Tier-3 跨岛台面用 `2.0..4.6m` 过滤 | v4.6：`REACH_THROW_MAX=7.6m` + `TryFindThrowStand` 遍历可达格（优先 `≤ 5.8m`）+ `mate_thr` 队友投掷 + 实时 `p_thr` 跨岛优先 |
| **B42** | v4.5 | `s_balloon_2_2` 摆渡台面 `p_int` 整局为 0，动态台面被挤出 Token；抛掷被隐形围栏挡住 | 交互半径 `1.45m` 与执行器近场 `1.48/1.25/1.55m` 全部小于 `1.64m` 停靠距离；空台面按距离裁剪无动态保护；`HasClearThrowLOS` 用玩家障碍掩码 | v4.6：`REACH_INTERACT_R=1.95m` / 近场 `1.85m` + 站点导出 `is_dyn` 并预留 2 槽 + `GetThrowObstacleMask()` 改用 `Attachments` 层碰撞矩阵 + 动筏岸边判定 |
| **B43** | v4.5 | `u2000+` 后长期平台期，`grad_norm` 涨 `4.3×`、`kl` 峰值 `199,165`、`77.6%` 更新被早停腰斩 | 无 QK-Norm 注意力形成 1-hot 悬崖、GRU 无正交初始化与权重衰减致隐态 `±1` 翻转、无界指针头 logit 膨至 `±71` 致单步 `1e-4` 扰动放大出 `Δlogp=22` | v4.6：无仿射 QK-Norm + `1/√(2L)` 残差初始化 + GRU 正交初始化与后置 LN + `15.0*tanh` logit soft-cap + 解耦 `AdamW(wd=1e-4)`（原理详见 [learn/01](./learn/01_lipschitz_kl_explosion.md)） |
| **B44** | v4.5/v4.6 | `s_mine_2_4 / 2_5` 走到矿洞裂沟对侧仍反复 `stalled`；`T=64` 短视界 `89%` 切片无正外在分 | 近场伺服与 A\* 仅看欧氏距离 `≤1.85m`，未检查站位与台面中点是否隔着开放裂沟；`T=64` 视界偏短且 `int_coef_start=0.35` 牵引过度 | v4.6：A\* / 全局 BFS 拒绝中点为深渊的隔沟站位，近场遇深渊回退 `NavigateToward` 绕桥；`rollout_steps=96`、`int_coef_start=0.25` |
| **B45** | v4.6/v4.7 | 非操盘 `op[M]` 突破 26% 红线，策略靠短步 `RAW_MOVE` 刷熵 | 297 维扁平 softmax 链式熵补贴 `Q·ln 8` 且短步无承诺 | v4.7：分层去偏熵 `Q.detach()`（详见 [learn/02](./learn/02_raw_move_entropy_arbitrage.md)） |
| **B46** | v4.7–v4.9 | 刚放上菜板 1 帧 `p_wrk=0`、刚入烤炉被队友早停端出、高速传送带被甩出 11 m/s | Client 同步滞后 1 帧 + 0.3s 新生食材扫描间隔；`Phase 1/2` 缺少结算宽限；传送带前馈单位化丢失油门缩放 | v4.9（`fcea6f3`）：`Server*` 优先权威同步 + `_knownItemIds` 即时重扫 + `Phase 1/2` `+0.35s` 宽限 + `ComputeTravelatorCompensatedMove` 精确缩放 |
| **B47** | v4.6–v4.9 | `s_dynamic_stage_02` 单局高达 275 次坠落 | 窄缝桥接 `0.90m` 放过 `0.61–0.65m` 真河缝；滑动浮筏缺伽利略前瞻；缺 2D 墙壁切向滑行角守卫；缝中反推刹车；未查 `m_bRespawning` 致隐形重生假恢复 | v4.11：窄缝收紧至 `≤ 0.52m` + `IsPointOpenChasmMoving` + 墙滑切向守卫 + 缝中免反推 + `m_bRespawning / IsRespawning`（180 步随机策略降至 **0 坠落**） |
| **B48** | v4.6–v4.9 | `s_wizard_school_3_4` 去二楼面粉箱在西侧楼梯 20 步无限折返死循环 | `PlanLocalAStar` 窗口截断 `clippedAtWindow` 强行置 `PathReachedGoal=true`，屏蔽了全局可达图 `TryPlanReachPath` | v4.11：移除 `clippedAtWindow` 抢占，未达目标优先走全局 `TryPlanReachPath`（3 步直达二楼面粉箱） |
| **B49** | v4.6–v4.9 | `s_wizard_school_3_4` 3 个墙后传送门标为 `p_int != 0`，选中即 0.08s 卡死 | 可达性泛洪与掩码仅查距离未查 `DistanceToSolidBarrier` 门口直通性 | v4.11：`FindWalkablePortalEntryCell` / `IsPlayerPortalReachableFor` 实墙校验单一真源（墙后 3 门精准置 0，真传送门无回归） |
| **B50** | v4.11 *(复测拦截)* | `s_space_6_2` 过 22m 消失桥贴东侧悬崖边缘乒乓弹墙；`MovingPlatform3` 隔 1.5m 鸿沟 `Cheese` 仍报 `p_int != 0` | 全局无权 BFS 贴悬崖边走最短路；`IsReachableFor` 未开启 `checkChasm = true` | v4.11：统一零 PhysX 居中裕度 Dijkstra（`+0.85*miss4 + 0.20*missDiag`）+ `IsReachableFor` 开启 `!IsGoalAcrossOpenChasm` |
| **B51** | v4.11 *(复测拦截)* | `s_wizard_3_3` 跨 `max_dt=1.0s` 边界传送落地后重新走回传送门 | `t.PrevPos` 随新宏步重置导致跨步瞬移位移丢失 | v4.11：跨宏步维护 `_wasTeleporting[2]` 与 `_teleportStartPos[2]`，落地正确报 `done` |
| **B52** | v4.11 *(复测拦截)* | 2m 宽双侧悬崖楼梯上出现 `±6 m/s`（`0.48m`）25Hz 左右极限环剧烈震荡；下楼拐角偶发卡死 | Unity 速度给定环叠加 `-1.0` 全力反推刹车形成极限环；零半径中心射线漏检 `0.40m` 胶囊斜撞栏杆角 | v4.11：阻尼动量刹车（非紧急/双侧悬崖零速停稳 `(0,0)`）+ 陡坡禁 Dash + `StallTimer >= 0.18s` `±0.30m` 胶囊肩宽滑行脱困 |
| **B53** | v4.11 *(复测拦截)* | `s_wizard_5_5` 陡楼梯冲顶健康落地却报 1 帧假 `ss=falling` | 爬陡楼梯垂直动量将厨师抛起 `0.6–1.3m`，落回 `y=2.0` 瞬间 `vy < -3.5`，零半径 `TrySnapToFloor(<=1.25m)` 漏检 | v4.11：`HasSafeFloorBeneath`（`0.18m` 球扫向下 `2.25m`，排除下沉板与 `RespawnCollider`） |
| **B54** | v4.11–v4.12 | 72 路启动/重启偶发 `SIGSEGV (rc=-11)`、stuck 端口与启动排队崩溃、Loading 期崩溃 | 后台线程调用非线程安全 BepInEx Logger → `pthread_exit`；`WaitHandle`/WAPI 资源泄漏；`HardExit` 走 `Application.Quit()` 在 `GC_DONT_GC=1` 下析构死锁；`boot_sem` 跨阶段持有致排队塌缩；Loading 期 `CollectStatus` 调 `FindObjectOfType` 触发 PhysX 销毁崩溃 | v4.12：禁止后台日志 + `StateServer` 纯托管 `Monitor` + `HardExit` 优先 libc `_exit` + 预关旧进程/仅 spawn 持 `boot_sem`（默认 14）+ Loading 期零 `FindObjectOfType` 安全轮询与两遍零 PhysX 可达性（`868c3cc` 等） |
| **B55** | v4.11–v4.12 | 高速传送带/移动平台边上被甩出或卡在缝后、锐角路点往返 | 纯物理传送带运动学前馈未覆盖缝后/锐角路点，单位化油门导致合速度过大 | v4.12（`8dd3da6`）：传送带运动学重写 + 缝后守卫 + 锐角路点处理 |
| **B56** | v4.11–v4.14 | 持物时电梯/传送门掩码缺失；移动平台/传送带/楼梯/下沉地板坠落；陡楼梯过冲、沉地踏板逃逸落沟、墙角夹死；同父 `MovingFloor` 平台映射错乱 | 掩码未区分持物状态；运动学与逃逸扫描使用错误参考高度/距离、未校肩宽，墙角被夹；平台宿主仅按名字/首组件匹配无法区分同父兄弟 `MovingFloor` | v4.12–v4.14：恢复持物电梯/传送门掩码；`edaba5c`/`18a6539` 修复平台/楼梯/沉地坠落与兄弟平台映射；`98ea88a` 楼梯过冲、`6.40m/0.40m` `refY=pPos.y` / `≤0.36m` 缝 + `±0.18m` 肩宽沉地逃逸、墙角夹与传送带实时带面守卫 |
| **B57** | v4.13–v4.14 | 逐 IngSlot 顺序特征形成 125 状态 Mixer 组合投料刷分盆地；双用途厨具 `utensil_mixer_01` 完成混合倒入二阶段灶时进度回退 | 实体与好奇心按 `IngSlot` 槽索引计数，对槽标签顺序 S_K 敏感；`any_mixed` 与二阶段容器状态未衔接 | v4.14：v414 槽张量按时间顺序编码两阶段工序、`28..51` 改为 S_K 不变节点多重集摘要；好奇心 `‖u‖₁/‖u‖₀` 顺序无关子空间压缩组合盆地；`2b62c65` 修复双用途厨具倒料二阶段（`ever_cooker_mod_*`、`n_mixed_on_stg2_cooker`） |
| **B58** | v4.14 | 四通道状态在笛卡尔组合下互相复活（推进拓扑复活已消费的切菜/烹饪新颖度）；烧焦/过搅拌/倒料/乱丢只降低瞬时进度却被再次计分 | 单通道指纹无单调性，通道间共享同一 NGU 记忆；瞬时状态下降引发 `A↔B` 复活 | v4.14：`FactoredEpisodicNoveltyTracker` 四通道独立 `_seen`/kNN 环表 + 逐分量单调高水位 `hwm = max(prev, z)`；任何只降低瞬时进度的动作高水位不变，精确返回 `0.0` |
| **B59** | v4.14 | 外在/内在优势尺度随 `EV_ext` 与 `EV_int` 差异被 $\sqrt{(1-\text{EV}_{\text{int}})/(1-\text{EV}_{\text{ext}})}$ 膨胀，零出餐批或 `EV → 1` 时不稳定 | 直接用 PopArt **回报**标准差 $\sigma^{\text{PopArt}}$ 归一化 GAE 优势，而非优势自身 RMS | v4.14：`RunningAdvantageRMS`（慢 EMA β=0.02）作为分母并设下限 `0.25·σ_PopArt`（`ev_floor_frac`），随 checkpoint 持久化；`test_v414_ev_debiased_advantage_rms_corrects_inflation_and_bounds_zero_delivery` 回归 |
| **B60** | v4.13 | Tier 解锁后低层未破冰 holdout 关卡被前沿池与 SIL 白名单遗忘，长期 0 出餐 | PLR 前沿采样与 SIL 过滤仅看最新已解锁层，`unlock_frac=0.8` 允许少量低层未破冰关留在前一层 | v4.13（`378afc6`）：`RealCampaignPLR.frontier_scenes()` = 最新层 + 所有低层未破冰 holdout（`visits < 10` 或 `deliv_ema < unlock_min_deliv`）；SIL `frontier` 令牌复用该集合 |

---

## 5. 已废弃设计决策记录

1. **Python 克隆模拟器（v1–v2，已移除）**：Overcooked! 2 全战役 44 关包含大量 Unity 特有刚体、多 `GridManager`、动态分裂地块与移动平台逻辑，维护克隆模拟器的工程成本与 Sim-to-Real 风险远高于直接运行瘦身后的原生无头 Unity 真机。
2. **1P 单人模式（v3，已禁用）**：Unity 官方对 1P 施加 `SingleplayerChopTimeMultiplier = 5`（切菜速度降为 1/5）且依赖切人管理，全面切换为 `SETUP_2P` 原生 2P 本地合作。
3. **独立离线 Stage-2 高 UTD 训练（v3，已移除）**：在 Stage-1 尚未覆盖目标关稳定出餐前，离线高 UTD 只会在零分轨迹上空转过拟合且引发 Q_ext 熵膨胀；当前 `cuda:1` 专职异步合并微批推理服务，未来仅在 Stage-1 全目标关稳定出餐、归档池具备足量高分多模态样本后再评估是否引入闭环精调。

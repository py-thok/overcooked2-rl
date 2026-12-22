# 03 — C# Mod 协议、Linux A100 部署与运维

> **当前基础设施版本**：v4.14（实时对齐当前生产代码；Bridge Mod 为 18 个零外部依赖模块；含 v4.12 CUDA Graph actor-only 推理 / 后台线程安全停机、v4.13–v4.14 纯几何运动与平台登板修复、72 路 160 槽 × 96 步环形池）
> **更新日期**：2026-12-22
> **相关文档**：[01_SYSTEM_ARCHITECTURE.md](./01_SYSTEM_ARCHITECTURE.md) · [04_DESIGN_AUDIT_AND_INVARIANTS.md](./04_DESIGN_AUDIT_AND_INVARIANTS.md) · **历史演进**：[05_HISTORY_AND_EVOLUTION.md](./05_HISTORY_AND_EVOLUTION.md)

---

## 1. Unity C# Mod 架构与协议契约

- **源码目录**：`mod/OC2StateBridge/src/`（共 18 个零外部依赖 C# 模块，详见 [mod/README.md](../mod/README.md)）
- **编译目标**：`net35`（Unity 2017.4 Mono），Release 编译必须 0 警告 0 错误
- **插件加载器**：BepInEx 5.4.23 + Doorstop **4.3.0**
- **渲染裁剪**：无头模式下静音全部渲染、粒子、灯光、UI 与音频（`NullGfxDevice` + `NoSound` + `StripVisualsAndAudio`），同时 **100% 保留 `Mesh` / `Collider` / `Animator` / `PhysX`**，物理行为与官方客户端逐 tick 一致；本地评测/录屏时支持切换有窗模式（`HEADLESS 0`）。

### 1.1 模块职责表

| 文件 | 核心职责 |
| :--- | :--- |
| [Plugin.cs](../mod/OC2StateBridge/src/Plugin.cs) | BepInEx 入口（`com.oc2.statebridge`）、环境参数解析（`OC2BRIDGE_PORT / OC2BRIDGE_SLIM / OC2BRIDGE_MAX_IDLE_SEC / OC2BRIDGE_WATCHDOG_SEC`）、**独立后台心跳线程看门狗**（主线程停顿 `> 45s` 或无指令超时即强制 `HardExit(0)`，Linux 优先 libc `_exit`）、TCP 指令分发、以及有窗评测录屏/截图协程（`REC_* / SCREENSHOT`）。**禁止后台线程调用 BepInEx Logger**（非线程安全，v4.12 起所有日志仅主线程输出） |
| [StateServer.cs](../mod/OC2StateBridge/src/StateServer.cs) | 回环 TCP 文本协议服务：`TCP_NODELAY`、单次 syscall `WriteLineFast`、**纯托管 `Monitor.Wait / PulseAll` 同步**（零 WaitHandle 分配/泄漏，v4.12 替换旧 WAPI 事件）、每条同步指令独立 `SyncRequest` + 15s 超时 `Abandoned`、记录原子指令活跃时间戳供后台看门狗检测 |
| [EnvControl.cs](../mod/OC2StateBridge/src/EnvControl.cs) | `SETUP_2P` 真实双人本地会话（`ServerUserSystem.SplitUser` / `SplitPadGuest` + `UsersChanged` + `BuildGameInputConfig`）；`IsRoundActive` 真回合判定；`TickIntroSkip` 自动跳过教学弹窗与 Ready/Go（含 `_introTargetScene` / `_introSawUnload` 状态机）；`SkipFirstOrderTimerFreeze` 在开局释放 `ServerCampaignMode` 的 `recipes_before_timer_starts` Suppressor（否则首单前倒计时与订单超时永久冻结，形成“不出餐 = 0 分优于出餐 = -30/单”的奖励倒挂，且单局硬跑满 `max_steps`）；`captureFramerate = 25, SkillTimeScale = 2.0` → **`12.5Hz Update`（`dt = 0.08s`）+ `50Hz 精确 PhysX`（`fixedDeltaTime = 0.02s`）** |
| [InputInjector.cs](../mod/OC2StateBridge/src/InputInjector.cs) | 零盲区输入钩子（切关或 scheme 失配瞬间自动 `ForceRehook`）；`ApplyWorldMove` 自动适配各关 `XAxisAllignment / YAxisAllignment` 相机轴反转，在操盘状态（`!pc.enabled`）下直通 `(wx, -wz)` 适配 `ServerPilotMovement` 原生坐标系 |
| [StateExtractor/StateExtractor.cs](../mod/OC2StateBridge/src/StateExtractor/StateExtractor.cs) | V4 热路径入口（零 PhysX `GET_STATUS`、`CollectLevelInfoSafe`、`CollectStepV4`）与回合、厨师、活体站点（含 `is_dyn / is_lift / vy / ever_reach_core / mate_thr`）、移动平台（v4.14 导出 `board_pos / on_mask / p_int` 登板信息）、`9×9 ego_grids`、水槽、火源、订单序列化 |
| [StateExtractor/StateExtractor.Items.cs](../mod/OC2StateBridge/src/StateExtractor/StateExtractor.Items.cs) | 地面物品（`WriteItems`）与手持物品（`WriteItem`）序列化：**共享唯一 `WriteUtensilCookMixFields()`** 杜绝手持/地面厨具进度漂移；`_knownItemIds` 零盲窗即时重扫新生/切好物品；精确物理宿主 `host_id / host_kind` 与真实 `on_cooker`（空锅保持 `true`，非空锅查 `ServerCookingStation.m_isTurnedOn` / `ServerMixingStation.m_bMixerOn`） |
| [StateExtractor/StateExtractor.SceneRegistry.cs](../mod/OC2StateBridge/src/StateExtractor/StateExtractor.SceneRegistry.cs) | 全场景静态缓存、结构体（`CachedStationInfo / CachedPlatformInfo / CachedItemComps`）、统一 `Time.realtimeSinceStartup` 计时器、自动垂直电梯与下沉地板追踪（`UpdateAutomaticLiftTracking`，`spanY >= 0.55m` + 双层站点拓扑判别）、站点运动速度、服务端优先宿主表 `RefreshItemHostMap`（v4.14 支持同父级 `MovingFloor` 兄弟平台映射）、平台 `board_pos / on_mask / p_int` 计算与**唯一集中式 `InvalidateSceneCache()`** |
| [StateExtractor/StateExtractor.PhysicsProbes.cs](../mod/OC2StateBridge/src/StateExtractor/StateExtractor.PhysicsProbes.cs) | 零 GC PhysX 层掩码（含 `Attachments` 抛掷遮挡掩码）、危险触发区与角色缓存、`ProbeCellFast`（`0.24m`）、`TrySnapToFloor`、`HasSafeFloorBeneath`（`0.18m` 球扫向下 `2.25m` 消除陡楼梯腾空误判）、`0.52m` 精确窄缝桥接 `IsPointOpenChasm` + 伽利略动态地板前瞻 `IsPointOpenChasmMoving`、障碍射线（含法线）`DistanceToSolidBarrier` 与移动/下沉地板速度追踪（v4.12–v4.14 增补楼梯过冲、落点/邻接平台判定） |
| [StateExtractor/StateExtractor.Reachability.cs](../mod/OC2StateBridge/src/StateExtractor/StateExtractor.Reachability.cs) | 逐厨师实时 PhysX 地面泛洪（`0.6m` 格，`p_int / p_wrk ≤ 1.95m` 且开启跨鸿沟校验 `!IsGoalAcrossOpenChasm`、`p_thr 1.2–7.6m`，传送门实墙直通门控 `FindWalkablePortalEntryCell`）、v4.12 两遍零 PhysX 可达性掩码、传送门路由、抛掷站位搜索、统一零 PhysX 居中裕度 + 传送带感知全局 Dijkstra `TryPlanReachPath` 与单调高水位 `UpdateEverReachCore` |
| [StateExtractor/StateExtractor.ActionMasks.cs](../mod/OC2StateBridge/src/StateExtractor/StateExtractor.ActionMasks.cs) | **服务端权威动作掩码**（`ComputeStationMasks` / `ComputeItemMasks` / `ComputeRawMoveOk`）：优先直查 `ServerInteractable` / `ServerAttachStation` / `ServerPlayerAttachmentCarrier` / `IHandlePickup` / `IHandlePlacement` / `IHandleCatch` / `CanHandleThrow` 消除 Client 1 帧同步滞后；传送门实墙可达单一真源 `IsPlayerPortalReachableFor`；幽灵/预留/堆内子盘过滤（`IsGhostOrStackedItem`）；恢复持物状态下的电梯/传送门掩码（v4.12）、双用途厨具 `Mixer→Oven` 二阶段掩码（v4.14）；接入引擎权威 `m_bRespawning / IsRespawning` 与 `HasSafeFloorBeneath` 的瞬移/坠落失能判定 |
| [StateExtractor/StateExtractor.Legacy.cs](../mod/OC2StateBridge/src/StateExtractor/StateExtractor.Legacy.cs) · [StateExtractor/StateExtractor.Reflection.cs](../mod/OC2StateBridge/src/StateExtractor/StateExtractor.Reflection.cs) | 历史全量快照与静态站点/配方/可行走性导出（与 V4 热路径隔离）；缓存反射访问器（`GetField / GetProp`）与名称/标量工具 |
| [SkillExecutor/SkillExecutor.cs](../mod/OC2StateBridge/src/SkillExecutor/SkillExecutor.cs) | 宏步生命周期（`Cancel` / `StartSkillStep` / `InitTask` / `Tick`）：`ClientTime` 同步、拾取冷却检查、**`Phase 1/2` 结算宽限 `+0.35s`**（禁止 `_maxDt` 或队友 `EarlyStop` 截断刚触发的 `PICKUP/USE/THROW`）、3D 位移与操盘平台实际移动判定的 `ComputeChanged` |
| [SkillExecutor/SkillExecutor.StepChef.cs](../mod/OC2StateBridge/src/SkillExecutor/SkillExecutor.StepChef.cs) | 逐厨师状态机：`WAIT`、非操盘/操盘 `RAW_MOVE`（操盘最长 `0.85s`、撞轨道端点 `0.24s` 早停 `stalled`）、跨宏步传送完成追踪（`_wasTeleporting / _teleportStartPos`）、自动垂直电梯乘梯等待、传送门走入、**操盘平台纯物理登板**（v4.14：走上 `board_pos`，站上平台且 `on_mask` 命中即 `done`）、`THROW_AT`（真实抛物线 `1.1–7.6m`）、`WORK`（含 `≤ 2.3m` 灭火与完成早停）、近场原生高亮闭环伺服及 `Server*` 优先持物/进度辅助 |
| [SkillExecutor/SkillExecutor.CliffGuard.cs](../mod/OC2StateBridge/src/SkillExecutor/SkillExecutor.CliffGuard.cs) | **统一纯几何防坠护栏**（供 `OP_RAW_MOVE`、近距伺服、`NavigateToward` 共用）：多点零半径探地 + 2D 墙壁切向滑行守卫 + 伽利略移动地板前瞻、`IsSafeEffectiveMove`（在高速传送带上校验真实合速度 `resDir`）、**共享 `ComputeTravelatorCompensatedMove`**（精确油门缩放并限速 `4.2 m/s`）、伽利略相对速度**阻尼动量刹车**、`6.6m × 2.2m` 带坡度守卫冲刺包络、空闲/卡死防坠保护；v4.12–v4.14 增补纯物理传送带运动学/缝后守卫、陡楼梯过冲抑制、下沉踏板连通逃逸（`6.40m` 内 `0.40m` 步进、`refY = pPos.y`、`≤ 0.36m` 窄缝 + `±0.18m` 肩宽校验）、墙角夹持与传送带实时速度守卫 |
| [SkillExecutor/SkillExecutor.Navigation.cs](../mod/OC2StateBridge/src/SkillExecutor/SkillExecutor.Navigation.cs) | 零 GC `15×15`（`0.85m`、上限 140 扩展）动态局部 PhysX A\*、Pure-Pursuit `NavigateToward`（未直达目标优先回退全局居中 Dijkstra `TryPlanReachPath`，取消 `clippedAtWindow` 贪心抢占；`StallTimer >= 0.18s` 时启用 `±0.30m` 胶囊肩宽无遮挡拐角脱困滑行）、v4.12+ 锐角路点处理、抛掷视线 `HasClearThrowLOS` 与抛掷站位搜索 |
| [JsonParser.cs](../mod/OC2StateBridge/src/JsonParser.cs) / [JsonWriter.cs](../mod/OC2StateBridge/src/JsonWriter.cs) | 零第三方依赖、低分配轻量 JSON 编解码（配合预分配 `StringBuilder`） |

### 1.2 TCP 协议指令集

> **v4.4 Bridge 修复要点**（详见 [05](./05_HISTORY_AND_EVOLUTION.md) B31–B33）：
> - **坠落/重生被动化**：`StateExtractor.IsChefIncapacitated` 的判定条件是"无 `GroundCast` 地面接触且 `vy < -3 m/s`"，或者"低于场景最低台面 2.5m"。快照导出 `players[i].incap`；`SkillExecutor` 把这样的厨师处理成状态 `falling` 的被动 WAIT，**不触发早停**。
> - **A\* 队友回退**：避开队友的规划失败时，先不避让队友重规划，再交给物理与 `CheckStall` 裁决。
> - **同步指令防错位**：每条同步指令新建 `SyncRequest`；15s 超时后标记 `Abandoned`，主线程跳过不执行。Python `step_skill_2p` 收到 `{"error"}` 会抛异常，由 env 层按截断恢复。

> **v4.6 Bridge 修复要点**（详见 [05](./05_HISTORY_AND_EVOLUTION.md) B39–B42）：
> - **空气墙**：v4.5 的可达性掩码用 `1.45m / 4.4m`，且 `ProbeCellFast` 半径 `0.16m`，与零半径 `IsPointOpenChasm` 在 `s_balloon_1_5` `x≈15.8` 的地板拼接缝上互相矛盾（前者判通、后者判悬崖）。v4.6 改为 `1.85m / 7.6m`、探针半径 `0.24m`，并给 `IsPointOpenChasm` 增加窄缝桥接（双侧共面、总跨 `≤ 0.90m`、`|Δy| ≤ 0.65m`）。
> - **长吧台绕行**：本地 `15×15` A\* 够不到 `s_balloon_1_5` 的 `9.6m` 中央长台，新增从可达格图出发的全局 BFS（`TryPlanReachPath`）。
> - **投掷射程**：真实抛物线约 `6.8m`（台面）/ `7.4m`（地板），v4.5 的 `4.4m` 截断导致 `s_rapids_2_1` 双筏之间无法传递；v4.6 放开到 `7.6m`，并优先 `≤ 5.8m` 的可靠落点。`HasClearThrowLOS` 改用 `Attachments` 层掩码，不再被只挡玩家的隐形围栏误挡。
> - **队友投掷**：`teammate` Token 带真实 `id`，由 `mate_thr` 门控 `THROW_AT(teammate)`（`INTERACT / WORK` 永远屏蔽）。
> - **动态台面**：站点导出 `is_dyn`（移动 / 副 `GridManager`，或相对初始位姿位移 `> 0.2m`），Tier 3 预留 2 个槽位，摆渡台面不再被静态台面挤出。

> **v4.9 Bridge 同步、感知与模块化修复要点**：
> - **服务端零滞后真值源**：`RefreshItemHostMap`、`ComputeStationMasks`、`ComputeItemMasks`、`WritePlayers` 与 `SkillExecutor` 全部优先查询 `ServerAttachStation` / `ServerInteractable` / `ServerPlayerAttachmentCarrier`，并新增 `_knownItemIds` 即时重扫，彻底根除刚放上菜板 1 帧 `p_wrk=0` 滞后与 0.3s 新生食材盲窗。
> - **`SettleFrames` 宽限防承诺撤销**：`SkillExecutor.Tick` 对处于 `Phase 1/2`（已按下 `PICKUP/USE/THROW` 等待结算）的任务授予 `+0.35s` 宽限且不被队友 `EarlyStop` 截断，杜绝刚放入烤炉却因返回 `moving` 触发承诺锁定又端出的现象。
> - **手持/地面厨具同源 + 真实 `on_cooker`**：`WriteItem` 与 `WriteItems` 共享 `WriteUtensilCookMixFields()`，完整导出 `cook_*` 与 `mix_*`；非空厨具查 `ServerCookingStation.m_isTurnedOn` / `ServerMixingStation.m_bMixerOn` 消除假阳性。
> - **垂直电梯、操盘与高速带物理闭环**：导出 `is_lift / vy / ever_reach_core`；3D `ComputeChanged()` 与操盘平台实测位移早停；`SkillExecutor.CliffGuard` 统一精确油门缩放的传送带前馈（修复单位化导致 11 m/s 甩出）与下沉/移动地板防坠。
> - **单一真值源模块化拆分**：`StateExtractor/`（8 文件）与 `SkillExecutor/`（4 文件）已分目录拆分为 `partial` 模块，`InvalidateSceneCache()` 集中于 `StateExtractor/StateExtractor.SceneRegistry.cs` 并统一使用 `Time.realtimeSinceStartup`。

> **v4.11 Bridge 纯几何防坠、全局寻路与控制阻尼修复要点**（详见 [learn/03](./learn/03_zero_score_bridge_geometry_audit.md) 与 [05](./05_HISTORY_AND_EVOLUTION.md) B46–B53）：
> - **动态裂地防坠（`s_dynamic_stage_02` 275 坠落 → 0 坠落）**：窄缝桥接上限由 `0.90m` 收紧至胶囊安全阈值 `≤ 0.52m`；新增 `GridManager` 速度追踪与伽利略相对位移前瞻 `IsPointOpenChasmMoving`；`IsSafeStepDirection` 新增 2D 墙壁切向滑行角守卫；跨拼接缝中段跳过反推刹车；`IsChefIncapacitated` 接入引擎权威 `m_bRespawning / IsRespawning`。
> - **全 0 分关寻路与掩码同源**：移除局部 A\* `clippedAtWindow` 贪心覆盖，未达目标优先走全局居中裕度 Dijkstra（`+0.85 * miss4 + 0.20 * missDiag`，消除 `s_wizard_school_3_4` 20 步错侧楼梯死循环与 `s_space_6_2` 桥边弹墙）；传送门新增 `FindWalkablePortalEntryCell` 实墙直通校验（`s_wizard_school_3_4` 墙后 3 门精准置 0）；`IsReachableFor` 统一开启 `!IsGoalAcrossOpenChasm`（`MovingPlatform3` 隔沟拒斥与掩码同源）；跨宏步追踪 `_wasTeleporting`（`s_wizard_3_3` 零折返）。
> - **控制阻尼与陡楼梯防误判**：`TryApplyMomentumBrake` 改为伽利略相对速度阻尼刹车（双侧悬崖/非紧急态零速停稳 `(0,0)`，消除 2m 窄楼梯 `±6 m/s` 极限环震荡）；`IsSafeDashPath` 增加坡度守卫；`NavigateToward` 增加 `±0.30m` 胶囊肩宽拐角滑行脱困；`HasSafeFloorBeneath`（`0.18m` 球扫向下 `2.25m`）消除陡楼梯冲顶自然腾空误报 `falling`（`s_wizard_5_5` 0 误报）。

> **v4.12–v4.14 Bridge 稳定性与纯几何修复要点**（详见 [05](./05_HISTORY_AND_EVOLUTION.md) §2.10–2.12 与 B54–B60）：
> - **线程安全与零泄漏停机（v4.12）**：彻底禁止后台线程调用 BepInEx `Logger`（消除 Linux Mono `pthread_exit` / `SIGSEGV rc=-11`）；`StateServer` 同步改为纯托管 `Monitor.Wait/PulseAll` 零 WaitHandle 泄漏；`HardExit(0)` 在 Linux 优先 libc `_exit` 规避 `Application.Quit()` 原生析构死锁；`OC2_KILL_FILE` / `QUIT` 零泄漏路径保证残留进程被回收。`CollectStatus` 在 `Loading` 期零 `FindObjectOfType`（恢复安全加载轮询）；可达性掩码改为两遍零 PhysX 计算；`WriteItems` 与 Collider 扫描约 20× 提速。
> - **传送带/移动平台/楼梯/沉地纯物理闭环（v4.12–v4.14）**：纯物理传送带运动学、缝后守卫与锐角路点处理；恢复持物状态下的电梯/传送门掩码；修复移动平台、传送带、楼梯与下沉地板上的坠落；同父级 `MovingFloor` 兄弟平台宿主映射与 worker 软链接刷新；`PilotMovement / PilotRotation` 纯物理登板（`board_pos / on_mask / p_int`）；双用途厨具（`utensil_mixer_01`）`Mixer → Oven/Steamer` 二阶段倒料掩码修复。
> - **楼梯过冲 / 沉没踏板逃逸 / 墙角夹 / 传送带守卫（`98ea88a`, 2026-12-18）**：`IsTravelatorCoastSafeAhead` 增加实时带面判定避免静态地面误触传送带滑行；下沉踏步石逃逸改为 `6.40m` / `0.40m` 细扫、用 `pPos.y` 作 `refY`（不再用 `+0.75m` 致下楼梯落点失明）、最多 `≤ 0.36m` 停靠缝并校验 `±0.18m` 肩宽；`NavigateToward` 拒绝反向 180° 无限 stall 回退；墙角夹持与传送带加速度守卫补强。

| 类别 | 指令 | 返回 | 说明 |
| :--- | :--- | :--- | :--- |
| **连通与计时** | `PING` / `TIMING` | `PONG` / JSON | 存活检测与单步耗时统计 |
| **会话与关卡** | `ENGAGE` / `SETUP_2P` / `LOADLEVEL <scene>` / `RESET` | `OK` | 跳过标题、建立 2P 本地合作、切关/重开并自动启动 IntroSkip |
| **环境配置** | `PAUSE 0\|1` / `HEADLESS 0\|1` / `MODE drive\|sniff` / `TIMESCALE <f>` / `CONFIG <k>=<v>` | `OK` | 锁步暂停、无头/有窗切换、输入模式与 `skill_timescale` 配置 |
| **轻量查询** | `GET_STATUS` / `GET_LEVELINFO_FRESH` | JSON | 零 PhysX 状态探针（切关轮询专用）与配方树提取 |
| **快照与步进** | `GET_V4` / `STEP_SKILL_2P <op0> <tid0> <dx0> <dz0> <op1> <tid1> <dx1> <dz1> <max_dt>` | JSON | 全量动态实体/平台/Ego 地形快照与单 RTT 双厨并发技能执行（返回 v4 快照 + `skill_meta{ticks, dt, chefs[{status, changed}]}`） |
| **录屏与退出** | `REC_START <path>` / `REC_FRAME` / `REC_STOP` / `SCREENSHOT <path>` / `QUIT` | `OK` | 有窗模式帧采集；`QUIT` 主动触发 `Application.Quit()` 并在 `200ms` 后 `Environment.Exit(0)`（Linux 走 `HardExit` 安全路径） |

> **运行时环境变量**：Bridge 读取 `OC2BRIDGE_PORT / OC2BRIDGE_SLIM / OC2BRIDGE_MAX_IDLE_SEC / OC2BRIDGE_WATCHDOG_SEC / OC2_READY_FILE`；Python 侧读取 `OC2_GLOBAL_STOP_FILE`（全局停止哨兵文件，默认 `/tmp/oc2_stop_all`）、`OC2_BOOT_SEM`（跨分片冷启动并发信号量，默认 `14`）、`OC2_KILL_FILE / OC2_PARENT_PID / OC2_BOOT_TIMEOUT_SEC / OC2_READY_FILE`（由 `liboc2_cpucap.so` 启动/孤儿看门狗消费）与 `OC2_FAKE_NPROCS`（默认 `2`）。

---

## 2. Linux A100 部署与 Seccomp 沙箱约束

### 2.1 硬件规格与资产部署

- **训练主机（`ssh a100`）**：`128` 核 CPU（Xeon Platinum 8358P）、**`128.0 GiB` 容器 cgroup 内存上限**、`2× NVIDIA A100-SXM4-80GB`、`3.6 TB` NVMe、`/dev/shm` **硬限 `64 MB`**。
- **游戏部署目录**：`~/oc2_linux`。全 44 关资产经 AssetBundle 依赖闭包裁剪 + 纹理降采 + 音频清空压缩至 **`1.02 GB`**，单进程常驻 RSS `480–750 MB`，切关耗时约 `2.3s`。
- **ELF 与离线环境**：
  - `Overcooked2.x86_64` 已修补 ELF `e_entry` 指向 glibc `_start`（`0x46d1e0`），绕过原版 `.bind` stub；
  - `Overcooked2_Data/Plugins/x86_64/libsteam_api.so` 使用 Goldberg v0.2.5 + `steam_settings/{steam_appid.txt=728880, disable_networking.txt=1, offline.txt=1}`；
  - Doorstop 固定为 **4.3.0**。

### 2.2 Seccomp 沙箱六条运行约束

容器启用 `Seccomp: 2`，**内核禁止一切 `kill` / `pthread_kill` 信号投递**。全链路在 [native_env.py](../oc2_rl/real_native/native_env.py) 与 [async_env.py](../oc2_rl/real_native/async_env.py) 中强制执行以下六条约束：

1. **`GC_DONT_GC=1` + 回合间隙 `max_rss_mb = 1750` 主动换血**（`verify4` 配置 `1650`；v4.11 历史值 `1150`）：Boehm GC 依赖 `pthread_kill` 执行 stop-the-world，在沙箱内必崩；关闭 GC 后于回合间隙巡检 `/proc/<pid>/status` `VmRSS`，超阈值即发 TCP `QUIT` 主动退出并在当前槽位独立拉起新实例（各槽位阈值按 `0.86..1.10×` 错峰防雪崩）。
2. **后台线程看门狗 + 动态端口轮换池（`8810..10610`）**：Unity 主线程僵死超过 `45s` 或指令空闲超时由 C# 后台线程 `HardExit` 自毁退出；若偶发僵死占住端口，`DynamicPortPool` 自动跳过已占端口并轮换新端口，确保单槽位故障零扩散。
3. **每 Worker 严格目录与 `.wapi` 隔离**：每个端口在 `~/.oc2_workers/w_<port>/` 下硬链接可执行文件与 `libsteam_api.so`、软链接大资产（v4.14 修复 worker 软链接刷新），独立分配 `MONO_DISABLE_SHM=1`、`MONO_SHARED_DIR`、`HOME`、`XDG_*`、`BepInEx/config` 与 `local_save.txt`，并设 `RLIMIT_CORE = (0, 0)` 禁止写出核心转储。
4. **`liboc2_cpucap.so` 限核 + 原生启动/孤儿看门狗 + `pin_cores = false`**：通过 `LD_PRELOAD = libdoorstop.so:liboc2_cpucap.so`（`OC2_FAKE_NPROCS = 2, GC_NPROCS = 1`，源码见 [liboc2_cpucap.c](../oc2_rl/real_native/liboc2_cpucap.c)）拦截 `sysconf / get_nprocs / sched_getaffinity`，将单 Unity 进程线程数由 `~313` 压至 `~31`，大幅消除 futex 争抢；C 层启动器同时消费 `OC2_PARENT_PID / OC2_BOOT_TIMEOUT_SEC / OC2_READY_FILE / OC2_KILL_FILE` 负责超时/孤儿回收；不做单核 `taskset` 绑定。
5. **零拷贝 `/tmp` `mmap` 环形轨迹池**：`AsyncNativeV4Pool` 的环池规格为 `n_slots = num_envs*2 + 16`（72 路 → `160` 槽）× `T = 96` 步；v414 实体 `d_ent = 184`，大观测张量存 `float16`、标量/奖励/logp/好奇心/GRU 隐态存 `float32`，并含 `last_*` 与最多 `MAX_TRUNCS_PER_CHUNK = 4` 份 pre-reset `final_*` 观测，当前总大小约 **`1189 MiB ≈ 1.16 GiB`**（`ego_grid` 47.5 / `entities` 1035 / `h_in` 30 / `last_entities` 10.8 / `final_entities` 43.1 MiB 等），映射在 `/tmp` NVMe 文件上，完全绕开 `64 MB` `/dev/shm` 上限（避免 `SIGBUS`）。
6. **双卡独立上下文初始化 + CUDA Graph actor-only 推理（v4.12）**：推理服务线程（`cuda:1`）启动后先在线程内显式执行 `torch.cuda.set_device(infer_device)` 再创建独立 `torch.cuda.Stream`，与主线程训练上下文（`cuda:0`）完全隔离；`_CudaGraphActorRunner` 为固定 bucket `(8, 16, 24, 32, 48)` 预捕获 Actor-only 静态 CUDA Graph（pinned CPU `float16` 暂存缓冲直读 SHM → `graph.replay()`，无 Python/CUDA 启动开销、跳过未用的 Critic），`act_actor_only` 采用无分支 Gumbel-Max 采样并保证全空掩码行回退 `WAIT` 零 GPU→CPU 同步；权重同步用 `load_state_dict` 原地 `copy_()` 保持 Graph 张量地址不变，`_policy_version` 原子递增（`max_policy_lag = 6`）。

---

## 3. 异步双卡系统配置与资源画像

当前全战役 72 路高吞吐生产配置（`oc2_rl/configs/a100_native_v414_all43.yaml`：`18 OS 分片 × 4 独立 Unity 线程`，`T = 96`，`B_TRAJ = 64`，`n_slots = 160`，`max_skill_dt = 1.8s`，`max_rss_mb = 1750`）：

| 维度 | 当前 72 路标准规格 / 稳态区间 |
| :--- | :--- |
| **并发拓扑** | `num_envs = 72`、`num_proc_shards = 18`（每进程 4 个完全无屏障独立 env 线程，端口池 `8810..10610`） |
| **GPU 分工** | `cuda:0`（Learner，bf16 前向 + fp16/SDPA 优化 + FP32 关键损失）+ `cuda:1`（合并微批推理服务，`max_batch_wait_ms = 4.0`，`flush_batch = min(16, max(8, E//4)) = 16`，CUDA Graph固定 bucket `8/16/24/32/48` actor-only） |
| **策略滞后控制** | `max_policy_lag = 6`（Decoupled PPO `π_prox` + 重要度截断，超限陈旧轨迹仅记分与 PLR 后丢弃） |
| **轨迹环池** | `n_slots = 160`、`T = 96`、`d_ent = 184`（v414），`/tmp` 文件映射 `≈ 1.16 GiB` |
| **内存稳态** | 72 路总容器内存稳定在 `~55–80 GiB / 128 GiB`（警戒线 `105 GiB / 128 GiB`） |
| **CPU 稳态** | 约 `55–80 / 128` 核（`liboc2_cpucap.so` 限核 `OC2_FAKE_NPROCS = 2`，含原生 C 启动/孤儿看门狗） |
| **有效吞吐与视界** | 稳态 `~650–1200 macro/s`（`~500–900× RT`），单次 `T = 96` 轨迹有效决策视界 `~60–90s` 游戏时间，单轮 PPO 更新耗时 `~1.4–1.9s` |

---

## 4. 构建、测试、训练与评测命令速查

### 4.1 本地开发（Windows）

```powershell
# 1. Release 编译 C# Mod（必须 0 警告 0 错误）
dotnet build mod\OC2StateBridge\OC2StateBridge.csproj -c Release

# 2. 部署 Mod 至 A100 无头目录
scp mod\OC2StateBridge\bin\Release\net35\OC2StateBridge.dll a100:~/oc2_linux/BepInEx/plugins/OC2StateBridge.dll

# 3. 执行离线全 44 关单测回归
python -m pytest oc2_rl/tests -q

# 4. 本地有窗可视化评测 / 录屏（720p 窗口，不启用 headless）
python -m oc2_rl.real_native.eval_native_real `
  --ckpt runs/<run_dir>/best.pt `
  --game-dir "C:\Path\To\Overcooked! 2" `
  --scenes s_sushi_1_4 `
  --windowed --skill-timescale 1.0 --max-steps 2500
```

### 4.2 A100 训练与运维（Linux）

```bash
# 1. 启动训练（按需选择 verify4 / all43 配置）
cd ~/overcooked-agent
nohup setsid .venv_a100/bin/python -u -m oc2_rl.real_native.train_native_real \
  --config oc2_rl/configs/a100_v414_verify4.yaml \
  > logs/v414_verify4.log 2>&1 < /dev/null &

# 2. 断点续训（all43_cont40m 已配置 resume_ckpt 与 reset_unlocked_on_resume=false）
nohup setsid .venv_a100/bin/python -u -m oc2_rl.real_native.train_native_real \
  --config oc2_rl/configs/a100_native_v414_all43_cont40m.yaml \
  > logs/native_v414_all43_cont40m.log 2>&1 < /dev/null &

# 3. 真机确定性无头评测
.venv_a100/bin/python -u -m oc2_rl.real_native.eval_native_real \
  --ckpt runs/<run_dir>/best.pt \
  --game-dir ~/oc2_linux \
  --scenes s_sushi_1_1 s_sushi_1_4 s_dynamic_Stage_01 MovingPlatform2 \
  --max-steps 2500

# 4. 优雅停训（保存 final.pt 并向全部 72 路 Unity 发送 TCP QUIT）
touch ~/overcooked-agent/runs/<run_dir>/STOP

# 5. 全局急停哨兵（多任务并行时用自定义路径隔离；默认 /tmp/oc2_stop_all）
OC2_GLOBAL_STOP_FILE=/tmp/oc2_stop_v414_all43 touch /tmp/oc2_stop_v414_all43
```

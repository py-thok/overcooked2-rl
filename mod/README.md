# OC2StateBridge — BepInEx 游戏内原生状态桥与技能执行器（v4）

直接运行在 Overcooked! 2（Unity 2017.4 / Mono）进程内的 BepInEx 插件（`net35`），提供零静态网格的动态实体采集、9×9 自我中心物理地形网格与 25Hz 纯几何技能执行，支持 Linux 无头多实例并发训练。

## 模块结构（`mod/OC2StateBridge/src/`，共 18 个模块）

核心大类 `StateExtractor`（8 个 `partial` 文件）与 `SkillExecutor`（4 个 `partial` 文件）已按职责域拆分，所有 V4 热路径文件均控制在 ~360–780 行内，便于精确检索与单一真值源维护。

### 1. 入口、通信与会话控制

| 文件 | 职责 |
| :--- | :--- |
| `Plugin.cs` | BepInEx 入口、TCP 指令分发与独立后台死锁/空闲看门狗（主线程卡死 >45s 强制 `HardExit(0)`，Linux 优先 libc `_exit`） |
| `StateServer.cs` | 回环 TCP 文本协议服务（`TCP_NODELAY`、纯托管 `Monitor.Wait`/`PulseAll` 零 WaitHandle 泄漏） |
| `EnvControl.cs` | 2P 本地合作初始化（`SETUP_2P`）、零冻结开场跳过（IntroSkip）、锁步推进与 headless 控制 |
| `InputInjector.cs` | 替换 `PlayerControls.ControlScheme` 输入槽位，切关即刻重挂，自动适配相机轴反转与操盘坐标 |
| `JsonParser.cs` / `JsonWriter.cs` | 零外部依赖轻量 JSON 编解码 |

### 2. 状态采集器（`src/StateExtractor/`，`public static partial class StateExtractor`）

| 文件 | 职责与维护契约 |
| :--- | :--- |
| `StateExtractor/StateExtractor.cs` | V4 热路径入口（`CollectStepV4` / `CollectStatus` / `CollectLevelInfoSafe`）及回合、厨师、活体站点、移动平台、9×9 Ego 网格、水槽、火源、订单序列化 |
| `StateExtractor/StateExtractor.Items.cs` | 地面物品（`WriteItems`）与手持物品（`WriteItem`）序列化，**共享唯一 `WriteUtensilCookMixFields()`**（杜绝手持与地面厨具字段漂移），并负责 `_knownItemIds` 零盲窗新物品即时重扫与真实 `on_cooker`（查 `ServerCookingStation.m_isTurnedOn` / `ServerMixingStation.m_bMixerOn`） |
| `StateExtractor/StateExtractor.SceneRegistry.cs` | 全场景静态缓存、数据结构、统一 `Time.realtimeSinceStartup` 扫描计时器、站点/自动垂直电梯/下沉地板/运动速度/宿主映射维护，以及**唯一集中式 `InvalidateSceneCache()`** |
| `StateExtractor/StateExtractor.PhysicsProbes.cs` | 零 GC PhysX 掩码、危险触发区、碰撞体角色缓存、`ProbeCellFast`、`TrySnapToFloor`、`HasSafeFloorBeneath`（陡楼梯腾空守卫）、`0.52m` 精确窄缝 `IsPointOpenChasm` + 伽利略动态地板前瞻 `IsPointOpenChasmMoving`、障碍射线（含法线）与移动/下沉地板速度追踪 |
| `StateExtractor/StateExtractor.Reachability.cs` | 逐厨师实时 PhysX 地面泛洪可达性（开启 `!IsGoalAcrossOpenChasm` 跨沟校验与 `FindWalkablePortalEntryCell` 实墙直通校验）、传送门路由、抛掷站位搜索、统一居中裕度 + 传送带感知全局 Dijkstra `TryPlanReachPath` 与单调高水位 `ever_reach_core` |
| `StateExtractor/StateExtractor.ActionMasks.cs` | 服务端权威合法性掩码（优先直查 `ServerInteractable` / `ServerAttachStation` / `ServerPlayerAttachmentCarrier` / `IHandlePickup` / `IHandlePlacement` / `IHandleCatch`）、传送门实墙可达单一真源 `IsPlayerPortalReachableFor`、幽灵/堆内子盘过滤、接入 `m_bRespawning / IsRespawning` 与 `HasSafeFloorBeneath` 的瞬移/坠落失能判定 |
| `StateExtractor/StateExtractor.Legacy.cs` | 历史全量快照（`Collect` / `CollectStep`）、静态站点/可行走性导出（`CollectStations` / `CollectLevelInfo`）及 `WriteOrderDefNode`/`WriteCookers`/`WriteMixers`；注：V4 的 `GET_LEVELINFO_FRESH` 仍复用其中的 `CollectLevelInfo` + `WriteOrderDefNode` |
| `StateExtractor/StateExtractor.Reflection.cs` | 缓存反射字段/属性访问器（`GetField` / `GetProp`）与名称/标量转换工具 |

### 3. 技能执行器（`src/SkillExecutor/`，`public static partial class SkillExecutor`）

| 文件 | 职责与维护契约 |
| :--- | :--- |
| `SkillExecutor/SkillExecutor.cs` | 技能操作码、`ChefTask` 状态、宏步生命周期（`Cancel` / `StartSkillStep` / `InitTask` / `Tick` 含 `Phase 1/2` 结算宽限 `+0.35s` 防中断撤销）、`ClientTime` 同步、3D 与操盘平台 `ComputeChanged` |
| `SkillExecutor/SkillExecutor.StepChef.cs` | 逐厨师状态机（`WAIT`、`RAW_MOVE` & 操盘驾驶、跨宏步传送完成追踪 `_wasTeleporting`、垂直电梯乘梯、传送门走入、`THROW_AT`、`WORK`、近场高亮闭环伺服）及 `Server*` 优先目标/持物读取工具 |
| `SkillExecutor/SkillExecutor.CliffGuard.cs` | **唯一防坠与运动安全真值源**：`IsSafeStepDirection`（含 2D 墙壁切向滑行角守卫与伽利略移动地板前瞻）、`IsSafeEffectiveMove`、**共享 `ComputeTravelatorCompensatedMove`**、伽利略相对速度**阻尼动量刹车**（消除窄楼梯 `±6 m/s` 极限环震荡）、带坡度守卫的 `6.6m` 冲刺包络、下沉地板逃逸与空闲/卡死防坠保护 |
| `SkillExecutor/SkillExecutor.Navigation.cs` | 零 GC 15×15 动态局部 PhysX A\*、Pure-Pursuit `NavigateToward`（未直达目标优先回退全局居中 Dijkstra `TryPlanReachPath`，取消窗口截断抢占；`StallTimer >= 0.18s` 时启用 `±0.30m` 胶囊肩宽拐角脱困滑行）与抛掷视线/站位搜索 |

## 核心协议指令

- `PING` → `PONG`
- `SETUP_2P` → `OK`（启用真实 2P 本地合作，消除 1P 的 5× 切菜惩罚）
- `LOADLEVEL <scene>` / `RESET` → `OK`
- `GET_STATUS` → 零 PhysX 轻量状态 JSON（切关轮询专用，规避卸载期段错误）
- `GET_LEVELINFO_FRESH` → 关卡配方树与基础信息 JSON
- `GET_V4` → 全量动态实体 / 平台（含 `board_pos / on_mask / p_int`） / 9×9 Ego 地形快照
- `STEP_SKILL_2P <op0> <tid0> <dx0> <dz0> <op1> <tid1> <dx1> <dz1> <max_dt>` → 单次 RTT 双厨并发技能推进并返回 `v4` 快照 + `skill_meta`
- `QUIT` → 优雅退出当前实例

## 构建与部署

```powershell
# 本地 Release 编译（必须 0 警告 0 错误）
dotnet build mod\OC2StateBridge\OC2StateBridge.csproj -c Release

# 部署至 A100 Linux 无头游戏目录
scp mod\OC2StateBridge\bin\Release\net35\OC2StateBridge.dll a100:~/oc2_linux/BepInEx/plugins/OC2StateBridge.dll
```

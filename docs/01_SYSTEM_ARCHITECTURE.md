# 01 — 系统架构、观测/动作空间与双塔网络

> **当前架构版本**：v4.14（实时对齐当前生产代码）
> **更新日期**：2026-12-22
> **文档导航**：
> - **本文**：全局架构、观测空间、动作与掩码、逐厨师技能承诺、独立双塔网络
> - [02_RL_ALGORITHM_AND_CURRICULUM.md](./02_RL_ALGORITHM_AND_CURRICULUM.md)：连续时间 Semi-MDP GAE、多场景均衡、零出餐熵守卫、48 维四通道单调里程碑好奇心与 43 关 PLR 课程
> - [03_UNITY_BRIDGE_AND_INFRA.md](./03_UNITY_BRIDGE_AND_INFRA.md)：Unity C# Mod 协议契约、Linux A100 部署、Seccomp 约束与运维命令
> - [04_DESIGN_AUDIT_AND_INVARIANTS.md](./04_DESIGN_AUDIT_AND_INVARIANTS.md)：全 44 关机制覆盖矩阵、核心不变量清单与三级发版门禁
> - [05_HISTORY_AND_EVOLUTION.md](./05_HISTORY_AND_EVOLUTION.md)：代际演进（v1 → v4.14）、版本变更录、历史性能对照与历史 Bug 根因档案库

---

## 1. 项目目标与设计原则

### 1.1 目标

在原生真机 Overcooked! 2（2P 本地合作模式）上训练通用双厨师协作智能体，同时满足两个核心目标：

- **0% Sim-to-Real Gap**：训练与评测全部运行于原生 Unity 物理，不使用任何 Python 克隆模拟器；
- **完全遵循 *The Bitter Lesson***：不注入人工烹饪经验，依靠通用物理表征、通用 RL 算法与并行算力获得能力。

智能体目标覆盖全部 **43 个真实战役关卡**（仅排除含强制剧情教学的 `s_tutorial_01`），原生兼容移动平台、动态地震裂地形、双向传送门、大规模传送带回路、两阶段搅拌/烘烤/蒸煮、火灾与洗碗等全部游戏机制。

### 1.2 设计原则

1. **物理与机制 100% 运行于原生 Unity 真机**：完整保留刚体物理、抛物线投掷、火灾蔓延、多 `GridManager` 与全战役动态机关，无模拟误差。
2. **严格使用 2P 本地合作模式**：通过 `SETUP_2P`（`user_count = 2`）建立真实双人会话，保持正常 1× 切菜速率（7 刀、约 `1.4s`）与独立双厨控制槽位。
3. **完全遵循 *The Bitter Lesson*（零人工烹饪经验）**：
   - 不使用基于菜谱匹配的启发式掩码，不使用人工状态机或规则策略，不使用脚本专家示范，不做奖励塑形；外部奖励仅取真实游戏得分差分 $r_t^{\text{ext}} = \Delta\text{score} / 20.0$；全网强制 `dropout = 0.0`。
   - 仅投入三类领域无关基础能力：**① 高吞吐、物理保真的真机基础设施；② 完整、客观、无盲区的物理观测与服务端物理合法性掩码；③ 纯几何低层技能与任务无关 RL 算法**。
4. **先审计、再编码、过门禁、后开训**：所有改动必须通过离线全 44 关回归单测与发版门禁（见 [04_DESIGN_AUDIT_AND_INVARIANTS.md](./04_DESIGN_AUDIT_AND_INVARIANTS.md)）。

*(项目从 v1 至 v4.14 的代际演进与历史教训统一归档于 [05_HISTORY_AND_EVOLUTION.md](./05_HISTORY_AND_EVOLUTION.md)。)*

---

## 2. 端到端数据流

```mermaid
flowchart TD
    subgraph ACTORS["1. 零屏障异步真机采集层（18 个 OS 分片 × 4 独立 Unity 线程 = 72 路 2P 真机）"]
        U["72× Overcooked2.x86_64（Linux 无头 · 1.02 GB 瘦身资产）<br/>独立 wapi/HOME/Save · liboc2_cpucap（2 核）· max_rss=1750MB 换血"]
        MOD["OC2StateBridge.dll（C# / net35 · 18 模块）<br/>SETUP_2P · 零冻结 IntroSkip · 零 PhysX GET_STATUS · 后台线程安全停机<br/>12.5Hz Update / 50Hz PhysX · 统一悬崖/传送带/下沉/楼梯护栏 A* & RAW_MOVE · 传送门/开关/平台登板<br/>每步输出：stations/items（host_id/on_cooker/host_on_fire & 精确 p_int/p_wrk/p_thr）+ platforms(board_pos/on_mask/p_int) + 9×9 ego_grid"]
        OBS["NativeObsBuilderV4 + OC2NativeRealEnv<br/>Ego (10,9,9) · Entities (96,184) v414（v413 兼容 72）4 级裁剪/3D 距离/承诺防驱逐 · 精确掩码 & 去重 (297,)<br/>Globals+RL² (32,) · 48 维四通道单调里程碑好奇心 · 逐厨师 1-hot 技能承诺 · 精确 8× D4 × 每回合 S_K 槽置换增广"]
        U <--> MOD
        MOD <-->|TCP NoDelay ~0.1ms| OBS
    end

    subgraph INFER["2. 独立 GPU 推理服务（cuda:1 · 独立 CUDA Stream）"]
        SRV["合并微批推理服务（max_wait=4.0ms · 满 16 即刷 · CUDA Graph buckets 8/16/24/32/48 actor-only）<br/>动态合批 72 路独立 Actor 请求 · 精确 FP32 掩码/Categorical · 原子热更新（max_policy_lag=6）"]
    end

    subgraph SHM["3. 零拷贝轨迹环形池（/tmp 文件映射 float16 mmap · 160 槽位 × 96 步 ≈ 1.16 GiB）"]
        RING["160 槽位 × 96 步轨迹块（v414 184 维实体；含 pre-reset last/final_obs & term_curiosity & dt_used & scene_id）"]
    end

    subgraph LEARN["4. 异步在线学习器（cuda:0 · bf16 前向 + FP32 关键损失）"]
        NET["完全独立双塔网络（dropout=0.0）<br/>Actor：EgoResNet + Pairwise 44d 核/RelationalPair(S_K) + 4L Pre-LN Transformer + RL² GRU + Pointer(96×3) + Escape(9)<br/>Critic：独立 EgoResNet + Pairwise 核 + 2L Transformer + 双 PopArt（V_ext, V_int）"]
        ALGO["学习引擎（train_native_real.py · async）<br/>连续时间 Semi-MDP 双头 GAE（gamma^(dt/0.65)，ext gae_lambda_ext）· 仅真决策步 dec_mask 计 Actor 梯度<br/>四通道单调里程碑 48d Factored RND × 零回访 Episodic NGU · EV 去偏优势尺度 · 分场景 EMA 门控 & 轨迹均衡 · 零出餐熵守卫<br/>Chunked BPTT（chunk=16）+ Schulman KL 早停 · 可选 SIL 成功回放"]
        PLR["Learning-Potential PLR（real_plr.py）<br/>前沿未掌握聚焦 + 有界陈旧度（rho=0.12）+ 43 关 4 层自动解锁"]
        RING --> ALGO
        ALGO <--> NET
        ALGO --> PLR
    end

    OBS <-->|单步推理请求/动作| SRV
    OBS -->|满 96 步异步写入并立即释放槽位| RING
    NET -.->|每轮更新原子同步权重| SRV
    PLR -.->|异步广播最新采样概率| ACTORS
```

---

## 3. 观测空间设计

观测层采用完全动态的"零静态网格"表征（实现见 [native_obs.py](../oc2_rl/real_native/native_obs.py)），由局部物理地形栅格 `ego_grid`、动态实体序列 `entities` 与全局 RL² 向量 `globals_vec` 三部分组成。每回合开始随机采样一个平面 D4 对称群变换 `sym_id ∈ {0..7}`（训练开启，评测固定 `0`），全部相对坐标、方向、速度与地形栅格均精确等变变换。v4.14 在训练（`sk_augment=true`）时还会每回合随机置换 8 个匿名食材槽的标签 `slot_perm`（S_K 数据增广；评测固定恒等置换），与 v414 的 S_K 不变节点摘要 / 等变槽张量 / 成对核配套。

### 3.1 Ego 地形栅格

以当前厨师世界坐标 `(sx, sz)` 为中心、步长 `1.2m`（覆盖 `±4.8m` 局部物理视野），由 C# 侧 `ProbeCellFast` 实时射线探测后经 `apply_d4_grid(sym_id)` 旋转对齐，输出 `ego_grid (10, 9, 9)`：

| 通道 | 物理含义 | 说明 |
| :---: | :--- | :--- |
| `0` | `walkable` | 有合法地板、无深渊/毒障、无障碍物 |
| `1` | `solid_high` | 高墙/不可越过阻挡（`bounds.max.y > floor + 1.25m`） |
| `2` | `counter_low` | 低矮台面（阻挡行走，但允许隔空抛掷 `THROW_AT`） |
| `3` | `hazard / chasm` | `RespawnCollider` 触发区或无地板悬崖 |
| `4` | `dy / 20.0` | 相对地板高度差（截断至 `[-1, 1]`，兼容多层/斜坡/阶梯关） |
| `5..6` | `trav_vx, trav_vz` | 传送带地板 `Travelator` 实时速度 `/ 4.0`（随 D4 精确旋转） |
| `7` | `teammate` | 队友所在的局部格 |
| `8` | `station_overlay` | 局部站点覆盖（空普通台面 `0.5`，功能站或占物台面 `1.0`） |
| `9` | `fire_intensity` | 局部着火强度 |

### 3.2 实体 Token 序列

#### 3.2.1 四级优先级装填与 3D 空间裁剪

实体上限为 `MAX_ENT = 96`。全部距离排序统一使用**多层楼感知 3D 距离**：
$$d_3(p_0, p_1) = \sqrt{(x_1 - x_0)^2 + (z_1 - z_0)^2} + 3.0 \cdot |y_1 - y_0|$$
以防多层关卡中不同楼层的实体挤占同楼层候选。同时支持传入当前厨师正在执行的承诺目标 `pinned_id`，确保执行中的目标在任何层级都不会被空间裁剪驱逐。

| 优先级 | 包含实体 | 数量界限（全 44 关实测） | 装填与防驱逐策略 |
| :---: | :--- | :---: | :--- |
| **Tier 0** | `self`、`teammate`、活跃 `orders`（最多 `6`）、最近活 `fires`（上限 `MAX_FIRES = 8`） | `2 + ≤6 + ≤8` | 100% 必装；火焰按 `pinned_id` 优先 + `d_3` 裁剪至最多 `8` 个 Token，避免失控火场挤爆后续槽位（同时仍保留全量火源 ID/坐标用于屏蔽燃烧站点与物品） |
| **Tier 1A** | 活体移动平台 `platform`（`PilotMovement` / `PilotRotation`） | 通常 `0..4` | 100% 必装；坐标以 `board_pos` 登板点为准。v4.14 起 C# 导出 `p_int / board_pos / on_mask`，平台 Token 携带真实 `id`，仅当本厨师 `p_int` 位为 1 时开放 `OP_INTERACT` 纯物理登板（`can_wrk/can_thr` 恒 False，`[63]` 标记 `can_board`）；缺失掩码时回退 `entity_id = 0` 纯观测 |
| **Tier 1B** | **全部核心功能站**：`crate`, `serving`, `chopping_board`, `cooker_station`, `washing`, `plate_slot`, `bin`, `switch_portal` | 全 44 关最多 `26` | 按 `d_3` 排序 100% 必装，永不截断 |
| **Tier 2** | **活体动态物品**：`plate`, `utensil`, `ingredient`, `extinguisher`（已剔除幽灵/预留/堆内子盘） | 预算 `MAX_ENT - tok - len(core_st)` | **在计算去重表 `item_host_ids` 之前**完成排序与预算截断，优先级：`(0) pinned_id > (1) 核心站点上物品 > (2) 地面/台面/传送带物品 > (3) 厨师手持物品`，同级按 `d_3` 排序。保证未装入的物品绝不会幽灵去重底层站点 |
| **Tier 3** | **空普通台面 & 空传送带**（仅无物品格子；占物格子已由 Tier 2 物品代表） | 空台面 `K = 6` + 远端仅抛掷空台面 `≤ MAX_THROW_COUNTERS` + 空传送带 `K = 4` | 按 `d_3` 取最近 `K` 个（优先保活 `pinned_id`）；**动态摆渡台面保护**：最多 `2` 个 `is_dyn=True` 且 `p_int` 可达的移动/副 `GridManager` 台面先占位；空传送带按**可达优先 + 四向流向多样性（`+X/-X/+Z/-Z` 每向先取最近 1 格再补齐）**挑选，避免单向近距空带挤掉跨区传递带。持可抛物时额外暴露最多 `MAX_THROW_COUNTERS` 个同楼层（`|dy| < 1.5m`）空台面作为**仅抛掷目标**（`can_int = can_wrk = False, can_thr = True`），优先跨岛目标（`p_int == 0`）。全 44 关常规状态 Token 总数稳定 `≤ 68 < 96` |

#### 3.2.2 实体特征布局（`D_ENT` 随 `obs_version` 变化）

基础块为 v4.1 的 `(96, 64)`；**v4.13** 起默认 `D_ENT = 72`（追加 `64..71` 厨师意图 8 维）；**v4.14** 生产配置使用 `obs_version = "v414"`，`D_ENT = 184`（在 72 维之后追加 `72..183` 逐槽无损张量 112 维）。Actor/Critic 的 `ent_proj` 只消费前 `72` 维（`0..71`）；当 `sk_equivariant = true`（v4.14 默认）时，`ThermometerPairwiseKernel` 读取完整 184 维槽张量 `72..183`。

**基础布局 `0..63`（v4.1；v4.14 将 `28..51` 覆写为 S_K 不变摘要 / 零）**：

| 维段 | 维度 | 内容 |
| :---: | :---: | :--- |
| `0..15` | 16 | 实体类别 one-hot：`self(0), teammate(1), crate(2), chopping_board(3), cooker_station(4), serving(5), washing(6), plate_slot(7), bin(8), conveyor(9), switch_portal(10), counter(11), item(12), fire(13), order(14), platform(15)` |
| `16..21` | 6 | 经 D4 变换的相对坐标 `(dx, dz)/10`（`[-2.5, 2.5]`）、相对高度 `dy/3`（`[-1.5, 1.5]`）、平面距离 `dist/10`（`≤ 3.0`）、次级向量 `(vx, vz)`：厨师朝向 / 平台相对初始位姿位移 `(p - p_init)/5` / 传送带流向 / 传送门出口位移 / 控制台所绑移动平台位移 `(m_pilotableObject.pos - terminal.pos)/10`（平台坐标取 `board_pos`） |
| `22..27` | 6 | 6 类标准厨具工序 one-hot：`Pot(22), FryingPan(23), Oven(24), DeepFatFryer(25), Steamer(26), Mixer(27)` |
| `28..35` | 8 | **v413**：关卡内匿名食材槽 `IngSlot 0..7`（按本关菜谱与料箱食材名规范化后字典序确定性分配；全 44 关单关最多 8 种食材，0 碰撞）<br>**v414**：S_K 不变节点范数（见下），不改写底层槽索引 |
| `36..43` | 8 | **v413**：逐 `IngSlot` 状态位 A（订单需切 / 物品已熟）；**v414**：恒 `0.0` |
| `44..51` | 8 | **v413**：逐 `IngSlot` 状态位 B（订单工序编码，负号标记两阶段 / 物品已搅拌）；**v414**：恒 `0.0`（改由 `72..183` 无损时序槽张量编码） |
| `52..63` | 12 | 客观物理状态位：<br>• `[52]` 物体身份：洁净盘/盘堆 `+1.0`、厨具 `+0.5`、灭火器 `-1.0`（手持时其他 carryable 置 `+0.5`）<br>• `[53]` 脏盘/烧焦/过搅拌/站点易燃<br>• `[54]` 物品 `is_workable` / 料箱 `choppable`<br>• `[55]` 切菜总进度 `work_progress`（含 `m_subProgress`，切完为 `1.0`）、水槽洗碗进度或垂直电梯上下层高度差 `(exit_y - y)/3`<br>• `[56]` `cook_progress / cook_time`（`[0, 2.5]`，手持与地面厨具同源）或垂直电梯实时速度 `vy / 3`<br>• `[57]` `mix_progress / mix_time`（`[0, 2.5]`，手持与地面厨具同源）<br>• `[58]` 状态分级：已熟/切好 `1.0`、仅搅拌完成 `0.5`、生料 `0.0`（或料箱 `is_prep`）<br>• `[59]` 火势强度 / 着火指示 / 订单剩余紧迫度 `remaining / lifetime`<br>• `[60]` 厨具精确物理宿主标志 **`on_cooker`**（空锅在匹配灶上为 `1.0`，非空厨具严格查 `ServerCookingStation.m_isTurnedOn` / `ServerMixingStation.m_bMixerOn`）；盘子叠盘数 `plate_count / 4`；站点 `has_item` 或水槽 `sink_dirty / 4`；订单序号 `(oi + 1) / 5`<br>• `[61]` 物品 `is_throwable / is_cookable_prep`；站点 `is_drying / is_terminal / throwable / is_cookable_prep`<br>• `[62]` 本人持有 / 厨师 `is_interacting` / 平台 `is_rot` / 站点 `is_portal | is_switch`<br>• `[63]` 队友持有 / 厨师 `is_piloting` / 站点当前是否至少存在一个合法动作 / **平台 `can_board`（v4.14）** |

**`64..71` 厨师意图特征（v4.13，`apply_intent_features`）**：

| 维段 | 维度 | 内容 |
| :---: | :---: | :--- |
| `64..66` | 3 | 队友最新 `INTERACT / WORK / THROW_AT` 技能目标指向本实体（`moving/working` 进行中为 `1.0`，其余 `0.5`；队友瞄准自己时标在 `self` Token） |
| `67` | 1 | 自己最新实体技能目标指向本实体（显式自我承诺记忆，强度同上） |
| `68` | 1 | 队友 Token：队友上一步为 `WAIT` |
| `69..70` | 2 | 队友 Token：队友 `RAW_MOVE` 方向（D4 帧，截断 `[-1,1]`） |
| `71` | 1 | 队友 Token：`+1` 技能执行中 / `-1` `stalled` / `0` 空闲或完成 |

**`72..183` v4.14 逐槽无损槽张量（112 维 = `8 + 8 + 48 + 48`）**：

| 维段 | 维度 | 内容 |
| :---: | :---: | :--- |
| `72..79` | 8 | 逐 `IngSlot` 数量（每个实体每槽封顶 `3`） |
| `80..87` | 8 | 逐 `IngSlot` 是否已切（`1.0`） |
| `88..135` | 8×6 | 逐 `IngSlot` **第一阶段**工序 one-hot（`Pot, FryingPan, Oven, DeepFatFryer, Steamer, Mixer`） |
| `136..183` | 8×6 | 逐 `IngSlot` **第二阶段**工序 one-hot |

- **v414 `28..35` S_K 不变节点摘要**：`[28]` 总数量 `/4`（封顶 2.5）、`[29]` 非空槽数 `/4`（封顶 2.0）、`[30]` 已切总数 `/4`（封顶 2.0）、`[31]` 第一阶段工序总数 `/4`（封顶 2.0）、`[32]` 第二阶段工序总数 `/4`（封顶 2.0）、`[33]` 是否含料、`[34]` 是否含第二阶段工序、`[35]` 恒 `0.0`；`[36..51]` 恒 `0.0`。这些是对槽标签次序无关的多重集范数，配合 `sk_augment=true` 的每回合 `slot_perm` 随机置换构成 **S_K 数据增广**（`IngSlot` 标签置换不改变摘要，槽张量随置换等变）。
- **时序编码**：订单需求直接把配方步骤按由内到外反转成时间顺序写入槽张量（如 `('Oven','Mixer') → 阶段1 Mixer、阶段2 Oven`），**不再使用负号工序编码**；厨具/手持/盘子物品把组装节点步骤与 `mixed / cooked` 合并为时间顺序，烧焦/过搅拌实体清零阶段位。
- **v4.14 全局向量 `g[21:29]`** 同步改为自身 `self` Token 的 `ent[0, 28:36]` 节点摘要（v413 仍为手持物 `IngSlot` one-hot）。

### 3.3 全局与 RL² 向量 `(32,)`

| 维段 | 内容 |
| :---: | :--- |
| `0..7` | 剩余时间比 `t_rem / time_limit`、当前分 `/ 200`、连击 `/ 5`、倍率 `/ 4`、交付数 `/ 10`、活跃订单数 `/ 5`、活跃火源数 `/ 5`、自身厨师槽位 `self_idx ∈ {0, 1}` |
| `8..11` | 经 D4 变换的自身速度 `(vx, vz) / 10`、`is_interacting`、`is_piloting` |
| `12..20` | RL² 上步反馈：`prev_reward`、`prev_score_delta / 20`、`prev_changed`、`prev_op` 5 维 one-hot（`WAIT / INTERACT / WORK / THROW_AT / RAW_MOVE`）、显式卡死指示位（`prev_changed < 0.5`） |
| `21..28` | **v413**：本人手持物品（及其容器内容）对应的 `IngSlot 0..7` one-hot<br>**v414**：直接复制自身 `self` Token 的 S_K 不变节点摘要 `ent[0, 28:36]`（总量/非空槽/已切/两阶段工序范数与标志） |
| `29..31` | 手持摘要：`[29]` 是否持物、`[30]` 是否持洁净盘/洁净盘堆（脏盘堆严格为 `0.0`）、`[31]` 持厨具 `+1.0` / 持灭火器 `-1.0` / 其他 `0.0` |

---

## 4. 动作空间、物理掩码与技能承诺

### 4.1 动作空间

`MAX_ACTIONS = 96 × 3 + 9 = 297`：

- **实体指针技能 `0 .. 287`**：对每个实体 Token `e ∈ [0, 95]` 映射 3 种纯几何技能（动作索引 `3e + sk`）：
  - `sk = 0 → OP_INTERACT(entity_id)`：动态局部 A\* 导航对齐并执行原生交互（拾取/放置/合盘/倒料/上菜/切开关/进入或退出操盘台/走入玩家传送门/登上操盘移动平台 `board_pos`）；
  - `sk = 1 → OP_WORK(entity_id)`：导航对齐并持续按住 `USE`（切菜/洗碗/灭火器远程喷射，完成瞬间早停）；
  - `sk = 2 → OP_THROW_AT(entity_id)`：导航至无遮挡抛掷位、转向对齐并释放可抛食材。**v4.6**：`teammate` Token 携带真实 Unity `id`，当 C# `mate_thr` 判定"队友可接 / 跨岛落点可达"时额外开放 `THROW_AT(teammate)`（`can_int = can_wrk = False`），用于 `s_rapids_2_1` 这类两筏分离关卡把食材直接扔给队友。
- **全局兜底动作 `288 .. 296`**：
  - `288 → OP_WAIT`（原地等待约 `0.24s`）；
  - `289..296 → OP_RAW_MOVE`（D4 空间 8 方向原始移动，经 `invert_d4_vec` 反变换回世界坐标，各约 `0.40s`），用于 `is_piloting == True` 时精确驾驶 `PilotMovement / PilotRotation` 移动平台，或在极端窄缝中微调脱困。

### 4.2 精确物理合法性掩码与去重规则

掩码 **100% 基于客观物理交互能力，不含任何菜谱匹配规则**，遵循以下五条规则：

1. **优先直采 Unity 原生服务端真值**：真机运行时，C# 侧 `StateExtractor.ActionMasks` 优先直查 Unity 服务端原生接口（`IHandlePickup.CanHandlePickup`、`IHandlePlacement.CanHandlePlacement`、`ServerInteractable.CanInteract`、`ServerAttachStation.CanAttachToSelf`、`IHandleCatch.CanHandleCatch`、`ServerThrowableItem.CanHandleThrow`），为每个站点和物品输出逐厨师位掩码 `p_int / p_wrk / p_thr`（bit 0 = 厨师 0，bit 1 = 厨师 1），消除 Client 1 帧同步滞后，Python 侧直接解码使用。同时导出逐厨师 `mate_thr`、站点 `id`、`is_dyn` 与 `is_lift / vy`。离线静态单测回退至等价纯物理规则。
2. **一格一动作去重（物理所有者原则）**：当某可放置站点 `has_item == True` 且其承载物品已进入 Tier 2（`sid ∈ item_host_ids`）时，该格子的 `INTERACT / WORK / THROW_AT` 合法性统一归属顶层 `item` Token，底层站点 Token 保留供空间注意力感知，但全部动作置 `False`；若因预算极端受限物品未装入，自动保留底层站点合法性，防止死锁。
3. **火焰独占与燃烧隔离**：Tier-0 `fire` Token 独占灭火 `OP_WORK`（`can_work = self_holding_ext`）；所有正在燃烧的站点（`on_fire`）及着火/位于燃烧站点上的物品（`on_fire | host_on_fire`）全部 3 类技能均屏蔽为 `False`，避免重复灭火动作与误触火场。
4. **特殊物理实体约束**：
   - **出餐口（`serving`）**：仅持装有内容物的单个洁净盘（`contents > 0`）合法；空盘、脏盘堆、洁净盘堆均不可上菜。
   - **垃圾桶（`bin`）**：拒绝灭火器、脏盘堆及空容器（空盘/空锅投入垃圾桶为物理空操作）。
   - **可抛物（`PreparationContainer`）**：仅容器内无内容物时可投掷（严格匹配 `PreparationContainer.AllowThrowing()`）。
   - **空热源/搅拌台（`cooker_station`）**：仅接受匹配厨具或可烹饪容器，拒绝生食材/盘子/灭火器。
   - **远端仅抛掷空台面（v4.6）**：Tier 3 额外暴露的空台面仅开放 `THROW_AT`（`can_int = can_wrk = False`）。是否合法不再看厨师当前位置的 `d2_c <= 4.6m`，而是直接查 C# 实时 `p_thr`（1.2–7.6m 内存在该厨师的可达站位格），并按 `(是否跨岛, d_2)` 排序优先装跨岛目标，最后按 `MAX_THROW_COUNTERS` 截断。这样 `s_rapids_2_1` 站在木筏上也能看到对岸的落点，杜绝"跨深渊行走卡死"。
   - **操盘移动平台登板（v4.14）**：`PilotMovement / PilotRotation` 平台 Token 仅在本厨师对应 `p_int` 位为 1（该厨师能可达平台 `board_pos` 且尚未在平台上）时开放 `OP_INTERACT`，执行器走上 `board_pos`，站上平台即 `done`；在平台上时 `p_int` 对应位为 0（`on_mask` 置位）。
5. **操盘模式极简掩码（`is_piloting == True`）**：操盘状态下对任何实体发起技能都会立刻退出控制台；因此仅保留全部 9 个兜底动作（`WAIT` + 8 方向 `RAW_MOVE` 驾驶浮桥）以及**距离最近的 1 个非传送门 `switch_portal` 的 `INTERACT`（规范化退出控制台动作）**，其余所有实体动作全部屏蔽。

### 4.3 逐厨师事件驱动技能承诺（Per-Chef Skill Commitment）

> **v4.4 补充**：
> - **不可行动厨师**：快照中 `players[i].incap == True` 的厨师（坠落/等待重生）动作掩码被锁成 1-hot WAIT。因为是 1-hot，这些步不计入 `dec_mask` 决策步。
> - **stall 冷却掩码**（`apply_stall_cooldown_mask`）：执行器报 `stalled` 的 `(目标, 技能)`，对该厨师屏蔽 3s 游戏时间，或直到它移动 ≥ 3m。INTERACT/WORK 共用可达性；THROW 只在投掷本身 stall 时才屏蔽，所以对岸目标仍可以扔过去。兼底动作从不被屏蔽。

`STEP_SKILL_2P` 在任一厨师完成交互、触发早停或卡死时会立刻返回快照（可能短至 `0.16s`）。若另一名厨师正处于跨厨房长距寻路（`moving`）或连续切菜/洗碗（`working`）中，不加约束会导致其频繁重采样、来回折返。

`OC2NativeRealEnv`（[native_env.py](../oc2_rl/real_native/native_env.py)）通过 `apply_chef_commitment_mask` 实现 **100% 精确 On-Policy Semi-MDP 技能承诺**：

- **触发条件**：当某厨师返回 `status ∈ {"moving", "working"}` 且 `op ∈ {OP_INTERACT, OP_WORK, OP_THROW_AT}`、`tid ≠ 0` 时，将该厨师下一步的 `action_mask` 锁定为仅指向 `(op, tid)` 的 **1-hot 掩码**（不解锁 `WAIT`，也不允许中途切换其他目标）。
- **目标保活与多槽匹配**：将活跃的 `commit_tid` 作为 `pinned_ids` 传入 `NativeObsBuilderV4.build_pair`，保证目标不会被 Tier-0 火焰或 Tier-2/Tier-3 空间裁剪驱逐；若同一 Unity InstanceID 同时出现在多个 Token 槽位（例如燃烧站点同时作为 Tier-0 `fire` 与 Tier-1B `station`），遍历所有匹配槽位并锁定其中动作合法的槽位。
- **预算与释放条件**：
  - 达到最大承诺时长 `max_commit_dt = 3.6s` 时释放；当状态由 `moving` 切入 `working` 时，**重置 `commit_dt = 0.0`**，保证长距走到砧板后仍享有完整切菜预算；
  - `moving` 状态下若持续 `commit_stall_dt = 0.50s` 水平位移不足 `0.18m` 则释放（`working` 期间 `stall_dt` 恒清零）；
  - 目标完成（`done`）、底层报告 `stalled / invalid`、目标消失或掩码不再合法时立即释放。
- **精确梯度零污染**：在推理与 PPO 更新中，仅当某行掩码全空时才回退开放 `WAIT`，绝不破坏 1-hot 承诺掩码；承诺续步自然产生 `logp = 0, entropy = 0`，并在 PPO 损失中通过 `dec_mask = (safe_am.sum(-1) > 1)` **仅对真实决策步计算策略梯度、熵与 KL**，彻底消除对信用分配的干扰。

---

## 5. 独立双塔网络架构与数值精度

网络实现于 [native_model.py](../oc2_rl/real_native/native_model.py)（`NativeRealMAPPOAgent`），全网严格禁止 `nn.Dropout`，保证推理与训练 log-prob 精确一致。

### 5.1 Actor（`NativeV4PointerActor`）

1. **`EgoTerrainResNet`**：输入 `(10, 9, 9)`，经 `Conv(10→32) → GroupNorm(8) → ResBlock2D(32) → Stride-2 Conv(32→64, 9×9→5×5) → GroupNorm(8) → ResBlock2D(64) → AdaptiveAvgPool(3×3) → Linear(576→192) → LN → GELU`。
2. **实体编码与 S_K 等变成对核（v4.14）**：`ent_proj (72 → 192 → 192)` 编码前 72 维；当 `sk_equivariant = true`（v4.14 生产默认）时，额外运行**无参数**的 `ThermometerPairwiseKernel` 与 `RelationalPairModule`：
   - **`ThermometerPairwiseKernel`**：对完整槽张量 `entities[..., 72:184]` 做温度计提升 $T(u)_{k,r} = \mathbb{I}[u_k \ge r]$（`r=1..3`），对全部实体对 $(i,j),\,i\ne j$ 计算 **44 维成对边特征**（FP32）：`[0..17]` 为 `qty / chop / stg1 / stg2` 四通道的精确多重集交集、有向超出、有向缺失、子集与完全匹配指示；`[18..30]` 为跨通道**剩余工序收缩** $(i\to j)$：`need_chop`（1 维）+ `need_stg1[c]`（6 维）+ `need_stg2[c]`（6 维），`c` 为 6 类厨具；`[31..43]` 为反向 $(j\to i)$ 转置。该核严格满足 $(S_K \times S_N \times D4)$ 不变性且零人工菜谱先验：订单 Token 即可直接读到原料/半成品对自身各工序的需求。
   - **`RelationalPairModule`**：先以 4 个关系头 + 无仿射 QK-Norm 的边值注意力聚合 44 维成对边并残差更新实体表示（含 sender-gated `exists_j` 最大值读出），再输出每头有界注意力偏置 `8.0 * tanh(raw / 8.0)` 供后续全部 Transformer 块使用。
3. **QK-Norm Transformer**：过 **4 层 Pre-LN Transformer**（`d_model = 192, n_heads = 6, ffn = 384, dropout = 0.0`），每层自注意力内置**无仿射 QK-Norm**（`LayerNorm(head_dim, elementwise_affine=False)` + 有界头缩放 `[0.5, 3.0]`）、FP32 掩码 `softmax` 与上节成对注意力偏置，残差出口 `out_proj / ffn[2]` 按 `1/√(2L)` 正交缩放，防止长跑注意力 1-hot 悬崖与残差流膨胀。
4. **全局条件注意力池化 + 正交 RL² GRU**：由 `glob_proj(32 → 192)` 与实体经无仿射 QK-Norm 做缩放点积池化，拼接 `[cnn_feat, self_tok, pooled, glob_feat]`（`4 × 192 = 768`）经 `Linear → LN → GELU` 投影至 `256` 维，送入**正交初始化单层 `GRU(256)` + 后置 `LayerNorm(256)`**；`forward_seq` 在回合边界 `resets` 处精确清零隐态，支持 Chunked BPTT。
5. **有界 Pointer Skill Head + Escape Head**：3 个 Skill Query 与 96 个实体 Key 均过无仿射 QK-Norm，配合有界缩放 `ptr_scale ∈ [0.1, 3.0]`（初值 `0.25`）并叠加实体技能偏置 `ent_skill_bias`、拼接 9 维 `escape_head` 后，全部 297 维动作 logits 经 **`15.0 * tanh(logits / 15.0)` soft-cap** 封顶，数学上杜绝长跑 logit 爆炸与单步 KL 毛刺。

### 5.2 独立 CTDE Critic（`NativeV4IndependentDualCritic`）

- 与 Actor **零权重共享**，避免非平稳的内在价值梯度污染 Actor 的空间/实体表征。
- 拥有独立的 `EgoTerrainResNet(10 → 80)`（分别编码双厨 `ego0, ego1`）与独立的 **2 层 QK-Norm Pre-LN Transformer**（`d_model = 160, n_heads = 4, ffn = 320, dropout = 0.0`，残差出口 `1/√(2L)` 缩放，消费 Chef 0 的完整实体视图 `ent0`）；`sk_equivariant = true` 时同样在 2 层 Transformer 之前挂接共享同一 44 维边定义的 `ThermometerPairwiseKernel` + `RelationalPairModule`（4 关系头、`d_edge = 24`），`ent_proj` 消费 `ent0[..., :72]`。
- 通过两个独立注意力池化头（`15.0 * tanh(w / 15.0)` 有界打分）提取 `g_pool1, g_pool2`，拼接 `[p0_tok, p1_tok, g_pool1, g_pool2, c0, c1, g0, g1]`（`160 × 5 + 32 × 2 = 864` 维），经两层 `Linear(256) → LN → GELU` 躯干后，由两套完全独立的保输出 **`PopArtValueHead`** 分别输出外在价值 `V_ext`（`beta = 0.01, min_std = 0.1`）与内在价值 `V_int`（`beta = 0.02, min_std = 0.1`）。

### 5.3 混合精度（AMP）关键路径 FP32 保护

前向主体在 A100 上启用 `bfloat16` autocast 加速，但以下数值敏感算子强制提升至 **`float32` 精确计算**，杜绝 `fp16` 下 `-1e9` 溢出与 `bf16` 下 log-prob 量化漂移：

- Actor 与 Critic 的注意力池化 / 成对核 `-1e9` 掩码与 `softmax`（`ThermometerPairwiseKernel` 全量 FP32 输出）；
- 动作 logits 的 `-1e9` 掩码、`Categorical` 构造、`log_prob`、`entropy` 与 Schulman `approx_kl`；
- PPO 裁剪目标、PopArt 归一化与 `SmoothL1` 价值损失。
- 异步推理服务调用 `act_actor_only` 时使用 **Gumbel-Max 无分支采样**（`logits_f + gumbel` 后 `argmax`，全空掩码行无 GPU→CPU 同步地回退 `WAIT`），保证固定 bucket **CUDA Graph** 可捕获（buckets `8/16/24/32/48`）。

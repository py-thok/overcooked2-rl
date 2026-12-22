# 02 — RL 算法、探索机制与自动课程

> **当前算法版本**：v4.6（实时对齐当前生产代码；对照《Hands-on Modern RL》ch.9/10/14 审计）
> **更新日期**：2026-12-12
> **前置阅读**：[01_SYSTEM_ARCHITECTURE.md](./01_SYSTEM_ARCHITECTURE.md) · **历史演进**：[05_HISTORY_AND_EVOLUTION.md](./05_HISTORY_AND_EVOLUTION.md)

---

## 1. 外部奖励、连续时间 Semi-MDP GAE 与 PPO 更新

### 1.1 纯真实得分奖励

$$r_t^{\text{ext}} = \frac{\text{score}_{t+1} - \text{score}_t}{20.0}$$

- 不设任何切菜、装锅、煮熟、合盘、挪桥、灭火的人工塑形加分，避免 Goodhart 型分数投机。
- 订单超时扣分原样保留；在零出餐探索阶段，通过优势方差保护防止孤立超时扣分破坏探索梯度。

### 1.2 连续时间 Semi-MDP 精确 GAE

实现于 [train_native_real.py](../oc2_rl/real_native/train_native_real.py) 的 `compute_gae_vec_exact`：

1. **连续时间步长折扣**：每一步技能消耗的真实游戏时长 $\Delta t_t$ 不同（`WAIT ≈ 0.24s`、`RAW_MOVE ≈ 0.40s`、长距技能可达 `1.80s`）。折扣 **与 GAE 迹衰减均按游戏秒计**（v4.4），数学上消除短步拆解套利，且一串 0.08s 微步不再把长技能的功劳按 $\lambda^k$ 衰减掉：
   $$\gamma_t = \gamma^{\,\text{clip}(\Delta t_t,\, 0.04,\, 2.0) / \Delta t_{\text{ref}}}, \qquad \lambda_t = \lambda^{\,\text{clip}(\Delta t_t,\, 0.04,\, 2.0) / \Delta t_{\text{ref}}}, \qquad \Delta t_{\text{ref}} = 0.65\text{s}$$
2. **终局与截断严格分离**：
   - `terminated = True`（Unity 真实倒计时结束或 `round_active == False`）：$V_{\text{next}} = 0$，不做 bootstrap；
   - `truncated = True`（仅在安全上限 `max_steps = 2500` 或单槽故障恢复时触发）：使用 reset **之前**同一回合终态的 `final_obs` 计算 $V_{\text{final}}$ 做 bootstrap，绝不用下一局 step 0 污染本局；
   - 生产配置统一设置 `max_steps = 2500` 作为安全上限；由于 C# 侧 `SkipFirstOrderTimerFreeze` 在开局即释放 `recipes_before_timer_starts` 的倒计时 Suppressor，所有关卡（含 8 个 `recipes_before_timer_starts > 0` 的新手关）都从 `t=0` 起按真实 `time_limit` 自然结束回合，杜绝“首单前倒计时冻结 → 硬跑满 2500 步”的算力黑洞与“不出餐 0 分优于出餐 -30/单”的奖励倒挂。
3. **双路独立 GAE + 双 PopArt + SmoothL1**：
   - 外在流（$\gamma_{\text{ext}} = 0.995, \lambda = 0.95$）按回合截断；内在流（$\gamma_{\text{int}} = 0.99, \lambda = 0.95$）按 RND 原文做法**非回合式**（不在回合边界截断）；
   - 异步路径在 GAE 前用**当前 learner critic** 重新评估整批 $V(s)$，与 `last/final` bootstrap 使用同一个价值函数；
   - 两套独立的 `PopArtValueHead` **每批都更新** $(\mu, \sigma)$ 并做保输出重参数化；Critic 损失在归一化空间采用 `0.5 * SmoothL1(V_ext) + 0.5 * SmoothL1(V_int)`（`beta = 1.0`）。

### 1.3 Decoupled PPO（异步离策略修正，v4.4）

异步 Actor 的采样策略最多滞后 learner `max_policy_lag = 4` 个版本。按书中 async-training 的建议，在"有界陈旧度"之外再叠加截断重要性修正：

$$L^{\text{clip}} = -\,\mathbb{E}\Big[\underbrace{\min\!\big(1, \tfrac{\pi_{\text{prox}}}{\pi_{\text{behav}}}\big)}_{\text{截断 IS}} \cdot \min\!\big(r A,\; \text{clip}(r, 1\pm\epsilon) A\big)\Big], \qquad r = \frac{\pi_\theta}{\pi_{\text{prox}}}$$

- $\pi_{\text{prox}}$：更新前用当前 learner 做一次 no-grad 前向得到；KL 早停也相对 $\pi_{\text{prox}}$ 计算。这样只要有一点 lag，首个 minibatch 的 KL 也不会虚高，旧样本的梯度也不会被裁成 0。
- 监控：`kl_lag`（$\pi_{\text{prox}}$ 与 $\pi_{\text{behav}}$ 的 KL）、`behav_w`（平均 IS 权重）、`clip_frac`、`grad_norm`。

### 1.4 Chunked BPTT 与决策步过滤

- 轨迹长度 `T = 96`（约 60s 完整出餐闭环），按 `chunk_len = 16` 切片执行 Chunked Recurrent BPTT（默认 `batch_trajs = 32` → `192` chunks，每轮 `batch_chunks = 96`, `ppo_epochs = 4`）。
- `dec_mask = (safe_am.sum(dim=-1) > 1).float()` 严格剔除技能承诺产生的 1-hot 续步，**仅在真实决策步上平均 PPO 策略损失、策略熵与 Schulman 近似 KL**。
- 当单 minibatch 近似 KL 超过 `1.5 * target_kl`（默认 `target_kl = 0.025`）时触发早停；优化器使用解耦 **`AdamW(weight_decay = 1e-4)`**（仅作用于 2D+ 权重，不衰减 bias、LayerNorm/GroupNorm、缩放标量与 PopArt 值头）；Actor / Critic 使用独立学习率（默认 `2.5e-4` / `4e-4`）并随全局进度线性衰减至 `30%`（`lr_scale = 1 - 0.70 * progress`）；梯度裁剪 `max_grad_norm = 0.5`。

---

## 2. 多场景均衡与零出餐熵守卫

### 2.1 分场景成功率门控探索与回报尺度优势合成（v4.4）

实现于 `combine_advantages_scaled`（[train_native_real.py](../oc2_rl/real_native/train_native_real.py)）与 `RealCampaignPLR.curiosity_coef`（[real_plr.py](../oc2_rl/real_native/real_plr.py)）：

1. **分场景门控探索系数 $\beta_b$**：按轨迹主导场景的成功率 EMA $p(s_b)$（有 ≥ 1 次出餐的回合占比）线性退火：
   $$\beta_b = \beta_{\text{start}} + (\beta_{\text{end}} - \beta_{\text{start}}) \cdot p(s_b), \qquad \beta_{\text{start}} = 0.25,\; \beta_{\text{end}} = 0.04$$
2. **回报尺度合成 + 单次批级标准化**（《Hands-on Modern RL》ch.10：GAE 后只做一次标准化）：
   $$A^{\text{raw}}_{t,b} = \frac{A^{\text{ext}}_{t,b}}{\sigma^{\text{PopArt}}_{\text{ext}}} + \beta_b \frac{A^{\text{int}}_{t,b}}{\sigma^{\text{PopArt}}_{\text{int}}}, \qquad A = \frac{A^{\text{raw}} - \mu}{\sigma}$$
   - 无奖励片段保留 critic 的 TD 自举信号（v4.1–v4.3 直接清零）；
   - 不再做分组标准化和逐轨迹 RMS 均衡：旧做法会把未破冰关因超时扣分产生的确定性噪声放大到 2.5 倍，反而把稀少的出餐轨迹压小。

### 2.2 零出餐熵守卫（Zero-Delivery Entropy Guard）

实现于 `compute_guarded_ent_coef`（[train_native_real.py](../oc2_rl/real_native/train_native_real.py)）：

$$\text{eff\_prog} = \min\!\left(\text{clip}(\text{progress}, 0, 1),\; \bar p_{\text{frontier}}\right), \qquad \bar p_{\text{frontier}} = \frac{1}{|\text{tier}|}\sum_{s \in \text{tier}} p(s)$$
$$\text{ent\_coef} = \text{ent\_start} + (\text{ent\_end} - \text{ent\_start}) \cdot \text{eff\_prog}$$

- 前沿层全部关卡成功率为 0 时，`ent_coef` 锁定在 `ent_start`，避免零出餐阶段按步数线性退火导致熵过早坍缩；
- v4.4 起用**前沿层平均成功率**代替**平均分 EMA**。超时扣分计入后，平均分 EMA 对未破冰层永远 ≤ 0，v4.3 的 `ent_coef` 因此被永久锁死在 `0.012`。

---

## 3. 离散里程碑好奇心（RND × 零回访 Episodic NGU）

内在探索模块由 **48 维纯里程碑物理指纹**（[native_obs.py](../oc2_rl/real_native/native_obs.py)）、**离散里程碑变化门控**（[train_native_real.py](../oc2_rl/real_native/train_native_real.py)）与 **RND × 零回访 Episodic NGU**（[curiosity.py](../oc2_rl/algo/curiosity.py)）构成。

### 3.1 48 维纯里程碑指纹 `curiosity_state`

设计遵循五条硬性原则：**100% D4 不变、零时钟/零坐标/零得分、零可逆翻转位、零过煮/烧焦/火势 Noisy-TV、仅响应真实不可逆厨房物理里程碑**：

| 维段 | 维度 | 物理含义 | 关键反作弊与量化规则 |
| :---: | :---: | :--- | :--- |
| `0..5` | 6 | 保留，恒为 `0.0` | 彻底排除厨师拿放盘/菜/灭火器、切换 `is_interacting / is_piloting` 等零成本可逆翻转位 |
| `6..13` | 8 | 逐 `IngSlot 0..7` 已切完食材数（`+0.5`/个，封顶 `1.5`） | 严格限定可切食材（`choppable_ings` 或 `chopped`），生海苔/生米绝不误计 |
| `14..21` | 8 | 逐 `IngSlot 0..7` 有效烹饪/搅拌中或已完成的**未烧焦**食材数（进行中 `+0.25`，已完成 `+0.5`，封顶 `1.5`） | **① 剔除烧焦/过搅拌/着火厨具**（`is_burning / is_overmixed / on_fire / host_on_fire / cp > 2*ct`）；**② 死锅归零 + 倒锅不变**：`active_cook = on_cooker or is_done_cook or has_started_cook`（`cp > 0.01 or mp > 0.01`），未加热死锅严格为 `0`，已开煮半熟料离火或换锅不回退为 `0` |
| `22..29` | 8 | 逐 `IngSlot 0..7` 已装入洁净盘的**未烧焦**食材数（`+0.5`/个，封顶 `1.5`） | 过滤脏盘与烧焦内容物 |
| `30..31` | 2 | `[30]` 砧板上待切生料数 `/ 4`（封顶 `2.0`）；`[31]` 切菜总进度 `/ 4`（封顶 `2.5`） | 先判 `is_workable` 再判 `is_utensil`（确保生披萨面团计入切菜）；进度按 `1/8 = 0.125` 量化（含 `m_subProgress`），切完 `+1.0` |
| `32..35` | 4 | `[32]` 有效未烧焦厨具内总料数 `/ 6`；`[33]` 烹饪进度和 `/ 4`；`[34]` 搅拌进度和 `/ 4`；`[35]` 已熟/已搅完未烧焦厨具数 `/ 4` | `cook_prog / cook_time` 与 `mix_prog / mix_time` **严格封顶 `1.0`** 并按 `1/4 = 0.25` 量化，绝不奖励 `100% → 200%` 过煮烧焦 |
| `36..39` | 4 | `[36]` 洁净盘内总料数 `/ 8`；`[37]` 1 料盘数 `/ 4`；`[38]` 2 料盘数 `/ 4`；`[39]` `≥ 3` 料盘数 `/ 4` | 清晰刻画多料合成装配阶梯 |
| `40..43` | 4 | `[40]` **水槽内脏盘数** `/ 6`；`[41]` 洗碗进度（`0.25` 量化）`/ 2`；`[42]` **保留恒为 `0.0`**；`[43]` 真实交付数 `/ 10` | 出餐后被动刷出的回盘口脏盘不触发变化，仅装入水槽（不可逆操作）触发 `[40]`；`[42]` 严格归零消除火势蔓延 Noisy-TV |
| `44..45` | 2 | `[44]` 多料有效未烧焦厨具数（`len(contents) >= 2`，`/ 3`）；`[45]` **已装入洁净盘的熟料/已搅拌料数** `/ 4` | `[44]` 覆盖多料合煮/合搅；`[45]` 直接桥接"锅熟 → 熟料入盘"关键里程碑 |
| `46..47` | 2 | 移动平台 D4 不变粗量化位姿变化（最多 2 座平台，按 ID 排序） | 相对开局位姿的欧氏位移按 **`1.0m`** 量化（`/ 4.0`）、旋转角按 **`30°`** 量化（`× 0.5`），总和截断 `[0, 3.0]`，消除微幅抖动刷分且 100% D4 不变 |

### 3.2 离散里程碑门控与零回访 NGU × RND

所有内在打分均基于 `step` 结束且 **reset 之前** 的 `term_curiosity_state` $z_{t+1}^{\text{term}}$，彻底避免跨回合重置假峰：

1. **离散里程碑变化门控**：
   $$m_t = \mathbb{I}\!\left(\|z_{t+1}^{\text{term}} - z_t\|_2 > 10^{-3}\right)$$
   - 仅当 $m_t = 1$（发生了真实厨房里程碑跃迁）时才调用 NGU 打分、写入情景记忆并计入内在奖励，从根源实现**步频不变性**（高频 `0.16s` 动作无法膨胀内在分）。
   - RND predictor 训练也优先仅采样 $m_t = 1$ 的真实跃迁状态（当批内跃迁样本 `< 32` 时回退全批）。
2. **严格零回访 Episodic NGU（`EpisodicNoveltyTracker`）**：
   - 每个并行环境维护独立环形表（`capacity = 128, k = 5, c = 0.05, eps = 0.02`）与**无界每回合已访问指纹集合 `_seen[e]`**（按 `1e-3` 网格量化为字节键，辅以 `revisit_tol = 1e-4` 欧氏距离校验）。
   - **同一回合内重访任何已到达过的里程碑状态，直接返回精确 `0.0` 且不消耗环形表槽位**（即使超过 128 步回绕也不会复活旧状态），彻底封死一切 `A ↔ B` 可逆循环刷分；新状态返回 $r_{\text{ep}} \in [0.05, 1.5]$。回合结束时清零该环境记忆并注入新回合 step 0。
3. **RND 与 NGU 长期调制（`RNDModule`，v4.4）**：
   - 冻结随机目标网（`48 → 128 → 128 → 128`, LeakyReLU）与可训练预测网（`48 → 128 → 128 → 128`, GELU, `dropout = 0.0`, `lr = 3e-4`, 每轮随机更新 `25%` 样本，只在里程碑跃迁状态上训练）。
   - 输入经在线均值/方差标准化后截断至 `[-5, 5]`。预测误差按带中心化的滑动均值/方差（`0.95 / 0.05`）换算成 NGU 长期调制因子：
     $$\alpha(z) = \text{clip}\!\left(1 + \frac{\text{err}(z) - \mu_{\text{err}}}{\sigma_{\text{err}}},\; 1,\; L = 5\right)$$
     $\alpha$ 只放大终身罕见状态的情景新颖度，不会像 v4.3 的 `err/rms` 那样，在 predictor 学会常见里程碑后把乘积压到接近 0。
4. **合成内在奖励**：
   $$r_t^{\text{int}} = \text{clip}\!\left(r_{\text{ep}}(z_{t+1}^{\text{term}}) \cdot \alpha(z_{t+1}^{\text{term}}) \cdot m_t,\; 0.0,\; 5.0\right)$$
   内在 GAE 是非回合式的，最终按 PopArt 的 $\sigma_{\text{int}}$ 换算尺度（见 2.1）。

---

## 4. Learning-Potential PLR 与自动课程

### 4.1 采样分布公式

实现于 [real_plr.py](../oc2_rl/real_native/real_plr.py)（`RealCampaignPLR`）。对当前活跃池内每个关卡 $s$：

1. **可学习性优先度 $u(s)$（v4.4）**：记 $p(s)$ 为成功率 EMA（有 ≥ 1 次出餐的回合占比，`ema_alpha = 0.15`，首个样本直接赋值）：
   - **未访问关**：$u(s) = 2.0$；
   - **已掌握复习关**（$p \ge 0.95$ 且得分 EMA $\ge$ `mastered_ema = 120`）：$u(s) = \max\!\left(0.08,\; e^{-(\text{EMA}(s) - 60)/150}\right)$；
   - **其余关**：$u(s) = 0.3 + 4\,p(s)\,(1 - p(s))$。$p = 0.5$ 的"正在学"关卡优先级最高；$p \approx 0$ 的关卡保留 `unsolved_floor = 0.3` 的有界探索量，不会像 v4.3 那样按负分越低、优先级越高，把整批数据吞掉。
2. **有界陈旧度混合**：
   $$P_{\text{pool}}(s) = (1 - \rho_{\text{stale}})\,\frac{u(s)}{\sum_{s'} u(s')} + \rho_{\text{stale}}\,\frac{\text{stale}(s)}{\sum_{s'} \text{stale}(s')}, \qquad \rho_{\text{stale}} = 0.12$$
   其中 $\text{stale}(s) = \max(1,\; N_{\text{ep}} - \text{last\_visit}[s] + 1)$。
3. **跨层采样与破冰解锁**：
   - 已解锁多层时，最终分布按 `0.75 * P(前沿层) + 0.25 * P(全已解锁池)` 混合，并通过 `cur_probs_box` 异步广播给全部 Actor 分片。v4.0–v4.3 这里有闭包 bug，实际一直是均匀采样（B28）。
   - **v4.5 步数归一化**：常 stall 的关卡 `dt` 只有约 `0.36s`，每回合步数是健康关卡的 2 倍。最终概率再除以每关的回合步数 EMA（`step_normalize: true`），使算力分配按"步"而不是按"回合"计（B38）。
   - 前沿层**至少 `unlock_frac = 80%` 的关卡出餐 EMA ≥ `unlock_min_deliv = 1.0` 且访问 ≥ 10 次**时，解锁下一层。v4.3 的"层均分 EMA ≥ 40"会被单关高分离群值推过线（B29）。
   - 续训时可用 `reset_unlocked_on_resume: true` 重新锁回起始层，由新的出餐证据重新评估解锁。

### 4.2 全战役 43 关 4 层课程表

| 层级 | 关卡数 | 关卡集合 | 核心机制递增 |
| :--- | :---: | :--- | :--- |
| **Tier 0** | 6 | `s_sushi_1_1`, `1_2`, `1_3`, `1_4`, `s_dynamic_Stage_01`, `s_balloon_1_5` | 切菜合盘 → 单锅煮饭 → 三料寿司 + 传送带地板 + 洗碗 → 地震裂地形 → 双厨具 |
| **Tier 1** | 8 | `s_rapids_2_1`, `s_balloon_2_3`, `2_2`, `s_mine_2_4`, `2_5`, `2_6`, `s_mine_5_3`, `s_rapids_3_5` | 油炸篮、先切后炒、卷饼 `prep_crate`、漂流筏与矿车 |
| **Tier 2** | 10 | `s_wizard_3_1`, `3_2`, `3_3`, `s_wizard_5_5`, `s_dynamic_stage_02`, `s_sushi_4_1`, `s_rapids_4_2A`, `s_mine_4_3`, `s_sushi_4_5`, `s_mine_4_6` | 内置披萨烤炉、双向传送门、83 格开关传送带、自动刷料机、中阶地震 |
| **Tier 3** | 19 | `MovingPlatform2~5`, `s_balloon_5_2`, `s_wizard_school_3_4`, `s_dynamic_stage_03`, `s_balloon_6_4`, `s_space_6_2`, `s_sushi_5_1`, `s_space_6_5_GTG`, `s_city_h1~h8` | 连续操盘移动平台、两阶段 `Mixer → Oven/Steamer` 蛋糕/点心、密集薄墙与全部 8 个凯文关 |

### 4.3 生产配置总览与在线训练定位

| 配置文件 | 场景集合 | `total_steps` | `ent_coef`（受零出餐守卫） | `int_coef`（按场景 EMA 门控） | 轨迹归档 | 用途 |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| [a100_v414_verify4.yaml](../oc2_rl/configs/a100_v414_verify4.yaml) | `1_4, 2_2, 6_4, MP2`（4 关） | `2,000,000` | `0.012 → 0.003` | `0.25 → 0.04` | 每 25 upd | 4 类核心诊断轴（订单/跨岛双厨具/蛋糕/操盘平台）快速验证 |
| [a100_native_v414_all43.yaml](../oc2_rl/configs/a100_native_v414_all43.yaml) | 全部 43 战役关（4 层） | `22,000,000` | `0.012 → 0.003` | `0.25 → 0.04` | 每 20 upd | 全战役通用智能体正式训练（v4.14 主线） |
| [a100_native_v414_all43_cont40m.yaml](../oc2_rl/configs/a100_native_v414_all43_cont40m.yaml) | 全部 43 战役关（4 层） | `40,000,000` | `0.012 → 0.003` | `0.25 → 0.04` | 每 20 upd | 从 22M 检查点温热续训至 40M |

当前生产管线为**纯在线异步闭环**：`cuda:0` 专职 Learner 训练，`cuda:1` 专职低延迟合并推理服务（零显存与算力争抢）；离线精调仅作为未来全部目标关稳定出餐后的可选扩展。

# 02 — RL 算法、探索机制与自动课程

> **当前算法版本**：v4.14（实时对齐当前生产代码；对照《Hands-on Modern RL》ch.9/10/14 审计）
> **更新日期**：2026-12-22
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
   - 外在流（$\gamma_{\text{ext}} = 0.995$，$\lambda_{\text{ext}}$ 由独立配置 `gae_lambda_ext` 控制，v4.13 起与内在 $\lambda$ 解耦，当前生产值 `0.95`）按回合截断；
   - 内在流（$\gamma_{\text{int}} = 0.99, \lambda = 0.95$）：v4.14 生产配置 `episodic_int: true` 下**按回合截断**（`terminated / truncated` 均切断内在 GAE 迹，杜绝跨回合/跨场景内在回报泄漏）；仅当 `episodic_int: false` 时回退 v4.6 的非回合式 RND 做法；
   - 异步路径在 GAE 前用**当前 learner critic** 重新评估整批 $V(s)$，与 `last/final` bootstrap 使用同一个价值函数（`truncated` 用 pre-reset `final_obs` 做 bootstrap）；
   - 两套独立的 `PopArtValueHead` **每批都更新** $(\mu, \sigma)$ 并做保输出重参数化；Critic 损失在归一化空间采用 `0.5 * SmoothL1(V_ext) + 0.5 * SmoothL1(V_int)`（`beta = 1.0`）。

### 1.3 Decoupled PPO（异步离策略修正，v4.4）

异步 Actor 的采样策略最多滞后 learner `max_policy_lag = 6` 个版本（v4.14 生产配置；超过的陈旧轨迹仍记录得分与 PLR 后丢弃）。按书中 async-training 的建议，在"有界陈旧度"之外再叠加截断重要性修正：

$$L^{\text{clip}} = -\,\mathbb{E}\Big[\underbrace{\min\!\big(1, \tfrac{\pi_{\text{prox}}}{\pi_{\text{behav}}}\big)}_{\text{截断 IS}} \cdot \min\!\big(r A,\; \text{clip}(r, 1\pm\epsilon) A\big)\Big], \qquad r = \frac{\pi_\theta}{\pi_{\text{prox}}}$$

- $\pi_{\text{prox}}$：更新前用当前 learner 做一次 no-grad 前向得到；KL 早停也相对 $\pi_{\text{prox}}$ 计算。这样只要有一点 lag，首个 minibatch 的 KL 也不会虚高，旧样本的梯度也不会被裁成 0。
- 监控：`kl_lag`（$\pi_{\text{prox}}$ 与 $\pi_{\text{behav}}$ 的 KL）、`behav_w`（平均 IS 权重）、`clip_frac`、`grad_norm`。

### 1.4 Chunked BPTT 与决策步过滤

- 轨迹长度 `T = 96`（约 60s 完整出餐闭环），按 `chunk_len = 16` 切片执行 Chunked Recurrent BPTT（v4.14 生产配置 `batch_trajs = 64` → 每条更新消费 64 条并行轨迹，每轨迹 6 个 chunks；每个 PPO epoch 采样 `batch_chunks = 64`、`ppo_epochs = 4`）。
- `dec_mask = (safe_am.sum(dim=-1) > 1).float()` 严格剔除技能承诺产生的 1-hot 续步，**仅在真实决策步上平均 PPO 策略损失、策略熵与 Schulman 近似 KL**。
- 当单 minibatch 近似 KL 超过 `1.5 * target_kl`（默认 `target_kl = 0.025`）时触发早停；优化器使用解耦 **`AdamW(weight_decay = 1e-4)`**（仅作用于 2D+ 权重，不衰减 bias、LayerNorm/GroupNorm、缩放标量与 PopArt 值头）；Actor / Critic 使用独立学习率（默认 `2.5e-4` / `4e-4`）并随全局进度线性衰减至 `30%`（`lr_scale = 1 - 0.70 * progress`）；梯度裁剪 `max_grad_norm = 0.5`。
- **分层熵去偏（v4.7）**：`compute_hierarchical_entropy` 按链式法则把扁平熵拆为 $H_{\text{macro}} + Q \cdot H_{\text{dir}}$，把方向熵项改为 $Q_{\text{detach}} \cdot H_{\text{dir}}$，消除 297 维扁平 softmax 对总 `RAW_MOVE` 概率 $Q$ 的 $+\ln 8$ 人工补贴（详见 [learn/02](./learn/02_raw_move_entropy_arbitrage.md)）。

---

## 2. 多场景均衡与零出餐熵守卫

### 2.1 分场景成功率门控探索与回报尺度优势合成（v4.4）

实现于 `combine_advantages_scaled`（[train_native_real.py](../oc2_rl/real_native/train_native_real.py)）与 `RealCampaignPLR.curiosity_coef`（[real_plr.py](../oc2_rl/real_native/real_plr.py)）：

1. **分场景门控探索系数 $\beta_b$**：按轨迹主导场景的成功率 EMA $p(s_b)$（有 ≥ 1 次出餐的回合占比）线性退火：
   $$\beta_b = \beta_{\text{start}} + (\beta_{\text{end}} - \beta_{\text{start}}) \cdot p(s_b), \qquad \beta_{\text{start}} = 0.25,\; \beta_{\text{end}} = 0.04$$
2. **回报尺度合成 + EV 去偏优势尺度（v4.14）+ 单次批级标准化**（《Hands-on Modern RL》ch.10：GAE 后只做一次标准化）：
   $$s_k = \max\!\Big(\text{RMS}^{\text{EMA}}_{\beta=0.02}(A^k),\; 0.25\,\sigma^{\text{PopArt}}_k,\; 10^{-3}\Big),\quad k\in\{\text{ext},\text{int}\}$$
   $$A^{\text{raw}}_{t,b} = \frac{A^{\text{ext}}_{t,b}}{s_{\text{ext}}} + \beta_b \frac{A^{\text{int}}_{t,b}}{s_{\text{int}}}, \qquad A = \frac{A^{\text{raw}} - \mu}{\sigma}$$
   - `RunningAdvantageRMS`（慢 EMA `beta = 0.02`，随 checkpoint 持久化）替代直接用 PopArt **回报**标准差 $\sigma^{\text{PopArt}}_k$ 作分母：后者会因 $\sqrt{(1-\text{EV}_{\text{int}})/(1-\text{EV}_{\text{ext}})}$ 放大内在/外在相对尺度而膨胀优势；下限 `ev_floor_frac = 0.25 * σ_PopArt` 保证零出餐批与 `EV → 1` 时严格有界。开关 `ev_debiased_adv: true`（v414 默认），关闭时回退旧 $\sigma^{\text{PopArt}}$ 口径。
   - 无奖励片段保留 critic 的 TD 自举信号（v4.1–v4.3 直接清零）；
   - 不再做分组标准化和逐轨迹 RMS 均衡：旧做法会把未破冰关因超时扣分产生的确定性噪声放大到 2.5 倍，反而把稀少的出餐轨迹压小。

### 2.2 零出餐熵守卫（Zero-Delivery Entropy Guard）

实现于 `compute_guarded_ent_coef`（[train_native_real.py](../oc2_rl/real_native/train_native_real.py)）：

$$\text{eff\_prog} = \min\!\left(\text{clip}(\text{progress}, 0, 1),\; \bar p_{\text{frontier}}\right), \qquad \bar p_{\text{frontier}} = \frac{1}{|\text{tier}|}\sum_{s \in \text{tier}} p(s)$$
$$\text{ent\_coef} = \text{ent\_start} + (\text{ent\_end} - \text{ent\_start}) \cdot \text{eff\_prog}$$

- 前沿层全部关卡成功率为 0 时，`ent_coef` 锁定在 `ent_start`，避免零出餐阶段按步数线性退火导致熵过早坍缩；
- v4.4 起用**前沿层平均成功率**代替**平均分 EMA**。超时扣分计入后，平均分 EMA 对未破冰层永远 ≤ 0，v4.3 的 `ent_coef` 因此被永久锁死在 `0.012`。
- **分轨迹熵系数（`compute_per_traj_ent_coefs` / `plr.ent_coef`）**：每条轨迹使用所在场景的置信门控 `ent_coef`——已掌握场景（`visits ≥ 10` 且成功率高）随全局 `progress` 平滑退火到 `ent_end`；未破冰或新解锁场景保持接近 `ent_start`，并带 10 回合置信爬坡，避免一次幸运出餐就把熵压塌；批级记录值取各轨迹均值。

---

## 3. 四通道单调里程碑好奇心（Factored RND × 零回访 Episodic NGU，v4.14）

内在探索模块由 **48 维 S_K × D4 不变里程碑指纹**（[native_obs.py](../oc2_rl/real_native/native_obs.py)）、**四通道加性分解**（`V414_CUR_SLICES`）、**分量单调高水位零回访 Episodic NGU**（`FactoredEpisodicNoveltyTracker`，[curiosity.py](../oc2_rl/algo/curiosity.py)）与 **四通道 RND**（`FactoredRNDModule`）构成。旧版 `obs_version="v413"` 兼容路径仍保留单通道指纹 + `EpisodicNoveltyTracker` / `RNDModule`。

### 3.1 48 维 S_K × D4 不变指纹 `curiosity_state`（v414 四通道）

设计遵循硬性原则：**100% D4 不变且对食材槽置换 S_K 不变、零时钟/坐标/得分/订单、零可逆翻转位、零过煮/烧焦/火势 Noisy-TV、仅响应真实不可逆厨房物理里程碑**。四个子空间由**独立** RND 预测器与情景记忆分别打分（权重取自配置 `w_chop / w_cook / w_plate / w_topo`）：

| 通道 | 维段 | 权重 | 物理含义与反作弊规则 |
| :---: | :---: | :---: | :--- |
| **0 切菜** | `0..3`（4） | `0.5` | `[0]` 砧板待切生料数 `/2`、`[1]` 切菜进度和 `/2`、`[2]` 已切总数 `/2`、`[3]` 不同已切食材数 `/2`，均封顶 `1.0`。有界量化至 ≤12 个里程碑状态，彻底封死切菜刷分；先判 `is_workable` 再判 `is_utensil` |
| **1 烹饪/搅拌** | `4..19`（16） | `1.0` | S_K 不变（不再按 IngSlot 计数）：`[4]` 有效厨具内料数 `/6`（≤2）、`[5]` 单锅最大不同食材数 `/4`、`[6]` 不同食材计数和 `/6`、`[7]` 搅拌进度和 `/4`（≤2.5）、`[8]` 已搅完厨具 `/4`、`[9]` 二阶段容器内已混料 `/4`、`[10]` 二阶段灶上已混合 `/4`、`[11]` 多料厨具 `/3`、`[12]` 烹饪进度和 `/4`（≤2.5）、`[13]` 已熟厨具 `/4`、`[14]` 二阶段已熟 `/4`、`[15]` 单锅已熟最大不同食材 `/4`、`[16]` 完成并离开活跃源灶的厨具 `/4`（防 12s 过煮/烧焦陷阱）、`[17]` 已激活厨具模态数 `/4`（≤1.5）、`[18]` 已完成模态数 `/4`（≤1.5）、`[19]` 恒 `0.0`。剔除烧焦/过搅拌/着火厨具，`cook_prog/mix_prog` 封顶 `1.0` 并按 `0.25` 量化；死锅归零、半熟料倒锅/换锅不回退 |
| **2 装盘/洗碗/交付** | `20..31`（12） | `1.2` | S_K 不变：`[20]` 洁净盘总料数 `/8`（≤2.5）、`[21]` 盘内不同食材和 `/8`（≤2.5）、`[22..24]` 1 / 2 / ≥3 料盘数 `/4`、`[25]` 盘内熟料 `/4`、`[26]` 盘内二阶段料 `/4`、`[27]` 单盘最大不同食材 `/4`、`[28]` 单盘工序模态数 `/3`、`[29]` 水槽内脏盘 `/6`（仅水槽装载计入）、`[30]` 洗碗进度（`0.25` 量化）`/2`、`[31]` 真实交付数 `/10`（≤3）。过滤脏盘与烧焦内容物 |
| **3 拓扑** | `32..47`（16） | `1.0` | **回合内逐分量严格单调**的物理拓扑与平台登板：`[32..33]` `ever_reach_core / 20`（双厨可达核心格扩展，≤2.0）；`[34..37]` `ever_on_dyn[0..3]`（0=已切、1=加工厨具、2=组装盘、3=已熟/已混盘 四级变换物品曾处于动态宿主）；`[38..41]` `ever_transferred[0..3]`（首次被初始可达掩码之外的厨师触达/持有）；`[42..45]` `ever_dyn_moved[0..3]`（动态宿主上平面位移 `≥ 2.5m` 或垂直位移 `≥ 1.5m`）；`[46..47]` `ever_boarded_platform[0..1]`（开局不在 `PilotMovement/PilotRotation` 平台上、回合中首次登板）。每回合最多 12 个拓扑位翻转，零乒乓、零微抖 Noisy-TV |

- **S_K 不变多重集范数替代逐 IngSlot 计数**：v4.14 把旧版 24 维逐槽计数替换为多重集范数（`‖u‖₁, ‖u‖₀`），把 `Mixer` 组合投料类 125 状态刷分盆地压缩掉，同时保留多料进度信息；`_flatten_assembled_contents_v414` 读取 `any_mixed`，修复双用途厨具（`utensil_mixer_01` 同时带 `mix_time` 与 `cook_time`）完成混合倒入二阶段 `Oven / FryingPan / Steamer` 时进度回退为 0 的 bug。
- v4.14 同时在实体特征 `72..183` 保存无损逐槽时序张量（见 [01_SYSTEM_ARCHITECTURE.md](./01_SYSTEM_ARCHITECTURE.md) §3.2.2），烧焦/过搅拌实体的阶段位清零。
- 所有内在打分仍基于 `step` 结束且 **reset 之前** 的 `term_curiosity_state`（避免跨回合重置假峰）。

### 3.2 分量单调高水位与四通道离散里程碑门控

`FactoredEpisodicNoveltyTracker.advance_one`（`monotonic = true`，`delta_tol = 1e-3`）：

1. **逐通道高水位**：对每个通道 $g$ 维护每环境分量高水位 $h_g \leftarrow \max(h_g, z^{\text{term}}_{t+1,\,g})$（逐坐标取最大）；有效指纹 $z^{\text{eff}}_{t+1,\,g} = h_g$。只有当该通道高水位发生 $\|h_g^{\text{new}} - h_g^{\text{old}}\|_2 > 10^{-3}$ 的跃迁时才标记 `changed[g] = true`；任何只降低瞬时进度的动作（烧焦/过搅拌/倒料/乱丢/垃圾桶刷卡）不改变高水位，直接产生精确 `0` 内在奖励。
2. **零笛卡尔复活 & 线性上界**：每个通道拥有独立的 `_seen` 无界集合（`1e-3` 量化字节键 + `revisit_tol = 1e-4` 欧氏距离校验）与独立 kNN 环形表（`capacity = 128, k = 5, c = 0.05, eps = 0.02`）。跨通道状态不再做笛卡尔组合（推进拓扑不会复活已消费的切菜/烹饪新颖度），每回合可收获里程碑数上界由指数乘积降为各通道维度之和；同回合重访仍返回精确 `0.0` 且不占环表槽位；回合结束清空并按新回合 step 0 重新 seed。
3. **逐通道合成**：仅对 `changed[g]` 通道评分
   $$r_t^{\text{int}} = \text{clip}\!\left(\sum_{g\in\{0..3\}} w_g \cdot r_{\text{ep},g}\!\left(z^{\text{eff}}_{t+1,g}\right) \cdot \alpha_g\!\left(z^{\text{eff}}_{t+1,g}\right) \cdot m_{t,g},\; 0.0,\; 5.0\right)$$
   其中 $r_{\text{ep},g} \in \{0.0\}\cup[0.05,1.5]$，$m_{t,g}=\mathbb{I}[\text{changed}[g]]$。
4. **RND 与 NGU 长期调制（`FactoredRNDModule`）**：
   - 每个通道独立一个 `RNDModule`：冻结随机目标 MLP（`d_g → 128 → 128 → 128`, LeakyReLU）与可训练预测 MLP（GELU, `dropout = 0.0`, `lr = 3e-4`）；`feat_dim = 128` 按 4 通道均分 `max(32, 128 // 4) = 32`。
   - 输入经各通道在线均值/方差标准化后截断 `[-5, 5]`；预测误差按滑动均值/方差换算成放大式调制因子 $\alpha_g(z) = \text{clip}(1 + (\text{err}_g - \mu_{\text{err},g})/\sigma_{\text{err},g},\; 1,\; 5)$（只放大、不压低）。
   - 每个通道仅在自身 `changed[g]` 的样本上训练 predictor（该通道有效跃迁样本 `< 16` 时回退全批），每轮随机更新 `rnd_update_proportion = 25%` 样本。
5. **内在 GAE**：v4.14 默认 `episodic_int: true`，内在流在 `terminated / truncated` 处切断（防止跨场景/跨回合内在回报泄漏）；尺度换算使用 EV 去偏优势分母 $s_{\text{int}}$（见 2.1）。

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
   - 已解锁多层时，最终分布按 `0.75 * P(前沿池) + 0.25 * P(全已解锁池)` 混合，并通过 `cur_probs_box` 异步广播给全部 Actor 分片。v4.0–v4.3 这里有闭包 bug，实际一直是均匀采样（B28）。
   - **v4.13 前沿池包含未破冰 holdout**：`frontier_scenes()` 为「最新已解锁层 + 所有更低层中 `visits < 10` 或 `deliv_ema < unlock_min_deliv` 的未破冰关卡」，避免 `unlock_frac = 0.8` 解锁下一层后剩余的 1–2 个 holdout 被永久饿死；SIL 场景过滤器的 `frontier` 令牌复用同一集合。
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

实际训练配置已加入 `.gitignore`（仅保留通用模板 [example.yaml](../oc2_rl/configs/example.yaml) 入库），历史/在跑实验配置摘要如下：

| 配置名称（本地忽略） | 场景集合 | `total_steps` | `ent_coef`（受零出餐守卫） | `int_coef`（按场景 EMA 门控） | 轨迹归档 | 用途 |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `a100_v414_verify4.yaml` | `1_4, 2_2, 6_4, MP2`（4 关） | `2,000,000` | `0.012 → 0.003` | `0.25 → 0.04` | 每 25 upd | 4 类核心诊断轴（订单/跨岛双厨具/蛋糕/操盘平台）快速验证 |
| `a100_native_v414_all43.yaml` | 全部 43 战役关（4 层） | `22,000,000` | `0.012 → 0.003` | `0.25 → 0.04` | 每 20 upd | 全战役通用智能体正式训练（v4.14 主线） |
| `a100_native_v414_all43_cont40m.yaml` | 全部 43 战役关（4 层） | `40,000,000` | `0.012 → 0.003` | `0.25 → 0.04` | 每 20 upd | 从 22M 检查点温热续训至 40M |
| `a100_native_v414_refactored_cont15m.yaml` | 全部 43 战役关（4 层） | `15,000,000` | `0.010 → 0.003` | `0.15 → 0.04` | 每 20 upd | 重构后从 40M 权重温热续训 15M（已完训） |
| `a100_native_v414_new1_40s_60m.yaml` | 40 关（排除 `MP2/MP5/mine_4_3`） | `60,000,000` | `0.012 → 0.002` | `0.25 → 0.03` | 每 40 upd | `NEW1` DLL 从 0 冲分训练（实测数据见 [05_HISTORY_AND_EVOLUTION.md](./05_HISTORY_AND_EVOLUTION.md)） |

当前生产管线为**纯在线异步闭环**：`cuda:0` 专职 Learner 训练，`cuda:1` 专职低延迟合并推理服务（零显存与算力争抢）；离线精调仅作为未来全部目标关稳定出餐后的可选扩展。常规主线超参（模板见 `example.yaml`）：`obs_version = v414`、`sk_equivariant = true`、`sk_augment = true`、72 路（18 分片 × 4）、`T = 96`、`max_policy_lag = 6`、`factored: true` 四通道好奇心、`ev_debiased_adv: true`、`episodic_int: true`、`sil.enabled: false`。

---

## 5. Self-Imitation Learning 成功回放（SIL，v4.13，可选）

实现于 [sil.py](../oc2_rl/algo/sil.py) 与 `train_native_real.py` 的 `sil_ingest_slot / run_sil_updates`。针对困难场景偶发成功回合被 on-policy PPO 用完即弃、`GAE(λ)` 仅回溯 ~20 步的问题，把成功回合保存进按场景平衡的回放池做离策略 MC 回报复训：

- **采集与拼接**：异步池每条轨迹块（fresh 或 stale 均包括）在释放共享内存槽位前拷入 per-env episode stitcher；用块首观测（`entities / globals_vec`）与上一块末观测指纹做连续性校验，不连续则丢弃残段并从下一个回合边界重新开始。仅当回合包含 `≥ 1` 次正外在奖励（真实得分增长）时保留，按场景（`sil.scenes` 可列关卡名和/或 `frontier` 令牌，后者实时跟随 PLR 前沿池含未破冰 holdout）按真实游戏得分保留 Top-K（默认 `top_k = 8`）。
- **回报与损失**：对保存回合计算连续时间折扣的 Monte-Carlo return $R_t$；在 PopArt 归一化空间、仅真实决策步 `dec_mask` 上计算
  $$L_{\text{SIL}} = \text{coef}\cdot\Big[-\log\pi(a|s)\,\text{clip}\!\left(\frac{R-V}{\sigma_{\text{ext}}},\,0,\,\text{adv\_clip}\right) + \frac{1}{2}\,\text{value\_coef}\,\max\!\left(\frac{R-V}{\sigma_{\text{ext}}},\,0\right)^2\Big]$$
  默认 `updates_per_iter = 2, batch_chunks = 32, coef = 0.5, value_coef = 0.1, adv_clip = 3.0`，由 `sil.enabled` 开关（当前 v4.14 三份生产配置均为 `false`）。当 critic 追上 $R$ 时 $R - V \to 0$，损失自动关闭；随后仍执行常规 PPO 更新。
- **可选附加信号（默认关闭依赖）**：`sil.scenes: [frontier]` 只回放当前前沿池（含低层未破冰 holdout）的成功回合。

---

## 6. v4.13–v4.14 对称性、温启动与训练工程

- **厨师意图特征**：`D_ENT` 由 64 增至 72（`64..71`，见 [01_SYSTEM_ARCHITECTURE.md](./01_SYSTEM_ARCHITECTURE.md) §3.2.2），把队友最新技能目标/技能类型/`WAIT`/`RAW_MOVE` 方向/`stalled` 状态与自身最新目标写入实体 Token，形成纯去中心化执行的协作信号（无共享策略）。
- **S_K 槽置换增广**：`sk_augment = true` 时每个回合重置随机打乱 `IngSlot 0..7` 标签映射（`slot_perm`），强迫策略与网络对食材身份置换等变；评测固定恒等置换。
- **S_K 等变网络**：`sk_equivariant = true` 时 Actor 与 Critic 均使用无参数 44 维成对核 `ThermometerPairwiseKernel`（多重集交/差/缺失度量 + 13 维有向跨通道剩余工序收缩及其转置）+ `RelationalPairModule`（4 关系头 QK-Norm 边值注意力、sender-gated 存在最大值读出、有界 `8·tanh` 注意力偏置），详见 [01_SYSTEM_ARCHITECTURE.md](./01_SYSTEM_ARCHITECTURE.md) §5。所有算子严格对槽标签置换 S_K 与实体槽置换 S_N 不变。
- **温启动零填充手术（`adapt_state_dict_for_warm_start`）**：当输入宽度增长（如 v4.12→v4.13 `D_ENT` 64→72）时，对形状仅在最后一维变大的权重做**零填充**，使温启动后的网络输出与旧检查点逐位一致，直到梯度开始利用新列；其他形状不匹配直接报错。该手术只处理尾维增长，不处理 v4.14 新增的成对核模块参数（旧检查点缺这些键时 `load_state_dict` 严格模式会报错）。
- **续训状态完整性**：checkpoint 保存 `model / rnd / plr / adv_ext_rms / adv_int_rms / update / global_steps / cfg`（`latest.pt / best.pt / final.pt`，每 200 updates 另存 `ckpt_upd_xxxxx.pt`）；`resume_keep_step: true` 保留全局步数与更新计数；`cont40m` 配置从 22M `final.pt` 温热续训至 40M（`max_rss_mb = 1750`，独立 `OC2_GLOBAL_STOP_FILE` 隔离停机信号）。

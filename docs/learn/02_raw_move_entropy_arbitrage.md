# 02 — RAW_MOVE 扁平 Softmax 熵套利：`+ln 8` 补贴与宏步时长放大

> **关联红线**：[Gate C `op[M] > 25%`](../04_DESIGN_AUDIT_AND_INVARIANTS.md#L116)
> **涉及代码**：[native_obs.py](../../oc2_rl/real_native/native_obs.py#L72) · [train_native_real.py](../../oc2_rl/real_native/train_native_real.py#L180) · [native_env.py](../../oc2_rl/real_native/native_env.py#L55) · [SkillExecutor.cs](../../mod/OC2StateBridge/src/SkillExecutor/SkillExecutor.cs#L139) · [real_plr.py](../../oc2_rl/real_native/real_plr.py#L119)
> **状态**：链式熵去偏已随 v4.7 提交（`45d76a5`，未 A/B 验证）；宏步 `dt` 归一化仍开放
> **最后更新**：2026-12-14

---

## 0. TL;DR

`u1004` 左右，全局 `op[M]`（`RAW_MOVE` 占比）升到 **`26%`**，击穿 Gate C 的 **`25%`** 红线；在 `s_balloon_2_2` 上，`P0` 空手时 **`51.0%`**、`P0` 持成品盘 **`36.0%`**、`P1` **`41.6%`**。这不是"模型突然变懒"，而是两个独立机制叠在一起：

1. **链式熵补贴**：297 维扁平 softmax 的熵按链式法则分解为
   \[
   H_{\text{flat}} = H_{\text{macro}}(p_{\text{ent}}, p_{\text{wait}}, Q) + Q \cdot H_{\text{dir}},
   \]
   其中 \(Q=\sum_{d=1}^{8} q_d\) 是总 `RAW_MOVE` 概率。第二项 \(Q\cdot H_{\text{dir}}\) 对 \(Q\) 的梯度，等于凭空给"提高总移动概率"发 **`+ln 8 ≈ +2.08` nat** 的熵奖金（精确梯度在均匀点上是 \(Q(1-Q)\ln 8\)）。策略不需要靠移动拿分，只要把 8 个方向摊平就能白拿这部分熵。
2. **宏步时长放大**：双方均为移动/等待时，`RAW_MOVE` 步长被 C# 执行器压到 **`0.40s`** 且不进入承诺（每步 `dec_mask = 1`）；真实跨场 `INTERACT`（含走位）耗时 **`1.0–1.8s`**，后继步被 1-hot 承诺锁死（`dec_mask = 0`）。熵奖励按**决策步平均**，不按游戏时间积分，于是同样 1 秒游戏时间里 `RAW_MOVE` 拿到的熵权重是长交互的 **3–4 倍**。

修复分两层：链式熵去偏（`Q.detach() * H_dir`）已随 v4.7 提交并通过单测；**`dt` 归一化还没有做**，所以本篇的状态是"一个根因已修、另一个仍开放"。

一句话：

> 不是模型学会了走路，是扁平动作空间给 8 个逃逸方向发了一张 `ln 8` 的熵代金券，而执行器让这张券每 `0.40s` 就能兑一次。

---

## 1. 现象：`op[M]` 击穿 Gate C

`op[M]` 是训练日志里 `op[W/I/WK/T/M=...]` 的最后一列（[train_native_real.py:873](../../oc2_rl/real_native/train_native_real.py#L873)），表示最近窗口内采样宏动作中 `RAW_MOVE` 的占比。Gate C 规定：

> 非操盘场景 `op[M]` 持续 `> 25%` → 检查 Semi-MDP 折扣或技能卡死。
>
> — [04_DESIGN_AUDIT_AND_INVARIANTS.md:116](../04_DESIGN_AUDIT_AND_INVARIANTS.md#L116)

本篇只拆解这一条红线的一个可复现根因；Semi-MDP 折扣配置、技能卡死等其它检查项不在此展开。

修复前的审计读数：

| 范围 | `RAW_MOVE` 占比 | 说明 |
| :--- | ---: | :--- |
| 全局 `op[M]`（`u1004`） | **`26%`** | 刚越过 `25%` 红线 |
| `s_balloon_2_2` · `P0` 空手 | **`51.0%`** | 摆渡台面等待/走位阶段 |
| `s_balloon_2_2` · `P0` 持成品盘 | **`36.0%`** | 本应去交付/上菜 |
| `s_balloon_2_2` · `P1` | **`41.6%`** | 队友位 |

这里要强调：`op[M]` 高本身不等于"策略坏"。移动是合法且必要的；红线是在说"**非操盘场景里移动占比**异常高，优先怀疑时间折扣/技能执行链"。本篇给出的是其中一个可精确复现的来源。

---

## 2. 证据：`RAW_MOVE` 占比贴着"合法动作均匀分布"走

修复前从最新 5 个分片抽了 **`31,384` 个非操盘决策步**（排除 `working`/操盘状态），按每步合法实体动作数 `ent_ok` 分箱，统计 `RAW_MOVE` 实际执行占比。均匀分布的基线很简单：

- 合法动作 = `ent_ok` 个实体动作 + `WAIT` + 8 个 `RAW_MOVE`；
- 若策略在合法动作上均匀，则 `RAW_MOVE` 总概率
  \[
  Q_{\text{uniform}} = \frac{8}{ent\_ok + 9}.
  \]

| `ent_ok` 区间 | 样本数 | 实测 `RAW_MOVE` | 均匀基线 `8/(mid+9)` |
| :--- | ---: | ---: | ---: |
| `[0, 2]` | `1,880` | **`68.8%`** | `80.0%` |
| `[3, 5]` | `3,533` | **`49.6%`** | `61.5%` |
| `[6, 8]` | `6,146` | **`40.3%`** | `50.0%` |
| `[9, 11]` | `6,563` | **`30.2%`** | `42.1%` |
| `[12, 14]` | `6,377` | **`23.9%`** | `36.4%` |
| `[21, 23]` | `1,358` | **`9.4%`** | `25.8%` |

（表中只摘录了部分分箱；`31,384` 是全部样本数。）

两个观察：

1. **低 `ent_ok` 区间几乎被逃逸动作占满**：`ent_ok ≤ 2` 时实测 `68.8%`，`ent_ok ∈ [6,8]`（`s_balloon_2_2` 的中位区间）实测 `40.3%`。这正好是"实体动作少、逃逸块大"的状态，也是熵套利最便宜的地方。
2. **高 `ent_ok` 区间明显低于均匀基线**：`ent_ok ∈ [21,23]` 实测 `9.4%`，说明策略并不是无脑均匀——有大量实体动作时它仍偏好实体。问题在于低 `ent_ok` 状态足够常见，加权后全局仍被推到 `26%`。

这条曲线是"熵驱动"而不是"任务驱动"的直接旁证：如果 `RAW_MOVE` 是为了拿分，它不应该随 `ent_ok` 单调地贴着 `8/(ent_ok+9)` 走。

---

## 3. 数学：`Q · H_dir` 为什么是白送的熵

### 3.1 链式分解

设实体动作 + `WAIT` 的概率为 \(p_1,\dots,p_M\)，8 个 `RAW_MOVE` 方向概率为 \(q_1,\dots,q_8\)，总移动概率 \(Q=\sum_d q_d\)。扁平 softmax 的熵：

\[
H_{\text{flat}}
= -\sum_{i=1}^{M} p_i \ln p_i - \sum_{d=1}^{8} q_d \ln q_d.
\]

令 \(r_d = q_d / Q\)（方向条件分布），则

\[
-\sum_d q_d \ln q_d
= -Q \ln Q - Q \sum_d r_d \ln r_d
= -Q \ln Q + Q H_{\text{dir}},
\]

而

\[
H_{\text{macro}}
= -\sum_i p_i \ln p_i - Q \ln Q,
\]

所以

\[
\boxed{H_{\text{flat}} = H_{\text{macro}} + Q \cdot H_{\text{dir}}.}
\]

### 3.2 对总移动概率的梯度

在"宏动作均匀"点：每个实体/`WAIT` 概率 \(p_i=1/(M+1)\)，\(Q=1/(M+1)\)，8 个方向均匀 \(r_d=1/8\)。给 8 个 `RAW_MOVE` logit 同时加一个共同位移 \(\delta\)，则

\[
\frac{\partial H_{\text{flat}}}{\partial \delta}
= Q(1-Q)\ln 8 > 0,
\qquad
\frac{\partial H_{\text{hier}}}{\partial \delta} = 0.
\]

以 `M=8`（8 个非移动合法动作）为例，\(Q=1/9\)：

\[
\frac{\partial H_{\text{flat}}}{\partial \delta}
= \frac{1}{9}\cdot\frac{8}{9}\ln 8
\approx 0.205 \ \text{nat / logit}.
\]

这就是"`+ln 8` 补贴"的精确形式：方向熵的上限是 \(\ln 8\)，而共同位移抬高 \(Q\) 的速率是 \(Q(1-Q)\)。策略只要让 8 个方向保持摊平，就能持续获得正梯度去**提高总移动概率**；它不需要对"往哪走"更有信息，只需要"多走"。

### 3.3 为什么这是套利，而不是正常探索

标准 PPO 的熵正则默认动作空间是同质的：每个动作的"决策成本"相同。这里不是：

- 实体动作是**有目标、有承诺、有时长**的 option；
- `RAW_MOVE` 是**无目标、无承诺、0.40s 封顶**的短步；
- 8 个方向在局部几乎对称，方向熵接近 \(\ln 8\) 的上限；
- 逃逸动作**永远合法**（[native_obs.py:780](../../oc2_rl/real_native/native_obs.py#L780)），不会因为无路可走而被 mask。

于是"摊平 8 个方向"成了整个 297 维动作空间里**最便宜的高熵状态**。熵系数越高、场景越难（越不需要精细实体操作），这个套利越划算。

### 3.4 时间度量：熵奖励按"决策步"而不是"游戏秒"

连续时间 Semi-MDP 的回报用 \( \gamma^{dt/dt_{\text{ref}}}\) 折扣（[train_native_real.py:60-79](../../oc2_rl/real_native/train_native_real.py#L60-L79)），但熵奖励是：

\[
\text{ent\_bonus}
= \frac{\sum_t ec \cdot H_t \cdot \text{dec\_mask}_t}
       {\sum_t \text{dec\_mask}_t}.
\]

这是**每个决策步的平均熵**，不是**每游戏秒的熵率**。两种度量的差别在动作时长不均时是致命的：

| 动作 | 典型 `dt` | 承诺 | `dec_mask` | 每游戏秒决策步数 |
| :--- | ---: | :--- | ---: | ---: |
| `RAW_MOVE` | `0.40–0.55s` | 无 | `1` | `1.8–2.5` |
| 跨场 `INTERACT`（含走位） / `WORK` / `THROW_AT` | `1.0–1.8s` | 1-hot 锁定 | 发起步 `1`，后继 `0` | 约 `0.6–1.0`（且后继不计熵） |

> 原地快速交互可以短至 `~0.16s`（执行器注释里的 "fast 0.16s interactions"）；套利的来源不是"所有交互都慢"，而是**跨场长 option 的承诺步完全不领熵**，而 `RAW_MOVE` 每一步都领。

`dec_mask` 的定义是 `safe_am.sum(dim=-1) > 1`（[train_native_real.py:762](../../oc2_rl/real_native/train_native_real.py#L762)）。承诺步被锁成 1-hot（[native_env.py:55-91](../../oc2_rl/real_native/native_env.py#L55-L91)），`dec_mask=0`，既不贡献熵也不贡献 KL；`RAW_MOVE` 永远有 `WAIT + 8` 个合法逃逸，`dec_mask=1`。结果就是：**熵预算几乎全部花在移动/等待决策上**，长交互只贡献一个"发起"步。

---

## 4. 级联拆解：从 C# 执行器到 52.8s 的轨迹视界

### 4.1 执行器把 `RAW_MOVE` 压成短步

[SkillExecutor.cs:138-142](../../mod/OC2StateBridge/src/SkillExecutor/SkillExecutor.cs#L138-L142)：

```csharp
// If both are WAIT, run a short 0.24s tick so game timers/pots progress smoothly
if (op0 == OP_WAIT && op1 == OP_WAIT) _maxDt = Mathf.Min(_maxDt, 0.24f);
// If either is RAW_MOVE and the other is WAIT/RAW_MOVE, cap at 0.40s for responsive steering/piloting
if ((op0 == OP_RAW_MOVE || op0 == OP_WAIT) && (op1 == OP_RAW_MOVE || op1 == OP_WAIT))
    _maxDt = Mathf.Min(_maxDt, 0.40f);
```

`max_skill_dt = 1.8`、`skill_timescale = 2.0`、`dt_ref = 0.65`（当时全 43 关配置 `a100_native_v4_all43.yaml:25-26,94`，现已归档移除）。`0.40s` 本身是为了响应式转向/驾驶浮台，不是错误；错误在于它和"每步熵奖励"叠加后，变成了高频领奖通道。

### 4.2 `dt` 压缩轨迹视界：52.8s < 60s

`rollout_steps = 96`（当时 `a100_native_v4_all43.yaml:83`，现已归档移除）。在 `s_balloon_2_2` 上，`RAW_MOVE` 占比升高把平均 `dt` 压到约 **`0.55s`**：

\[
96 \times 0.55\text{s} = 52.8\text{s} < 60\text{s（一个完整摆渡周期）}.
\]

轨迹视界从 `~80s`（`dt≈0.83s`）缩水到 `52.8s`，覆盖不了一个完整的摆渡"开走—停靠—返回"周期。于是：

- 策略在轨迹内看不到"停靠窗口"的完整因果链；
- 看不到兑现，就更容易继续用移动/等待去"探索"；
- 继续移动又进一步压低 `dt`，形成正反馈。

这不是单独的"熵"问题，而是**动作频率改变了信用分配视界**。即使 `+ln 8` 修掉，52.8s 的视界仍然可能不够。

### 4.3 分场景熵系数把套利放大到最难的场景

`compute_per_traj_ent_coefs` 对每条轨迹使用所在场景的 `plr.ent_coef`（[train_native_real.py:157-177](../../oc2_rl/real_native/train_native_real.py#L157-L177)）。未解决/新解锁场景返回 `ent_start`（当时全 43 关配置为 `0.012`，`a100_native_v4_all43.yaml:97`），因为 `plr.ent_coef` 的 `eff_prog = min(progress, conf * succ_ema)`，成功率低时 `eff_prog` 小（[real_plr.py:119-133](../../oc2_rl/real_native/real_plr.py#L119-L133)）。`s_balloon_2_2` 正是 Tier-1 里未掌握的场景，于是它拿到**最高的熵系数**，同时又是"低 `ent_ok` + 长摆渡周期"的场景——套利的三要素（高 `ec`、高 `Q` 收益、短步高频）在同一关重合。

### 4.4 部分方向被 `raw_ok` 屏蔽时

C# 会导出 8 位 `raw_ok`，把下一步会掉进深渊的方向 mask 掉（[native_obs.py:1505-1516](../../oc2_rl/real_native/native_obs.py#L1505-L1516)）。若合法方向数为 \(k<8\)，补贴从 \(Q\ln 8\) 变成 \(Q\ln k\)，均匀基线也变成 \(k/(ent\_ok+k+1)\)。本篇的 `ln 8` 是上界；在悬崖边，实际补贴更小，但机制不变。

---

## 5. 修复

### 5.1 已实现：链式熵去偏（v4.7 已提交）

[train_native_real.py:180-226](../../oc2_rl/real_native/train_native_real.py#L180-L226) 新增：

```python
def compute_hierarchical_entropy(logits_f, safe_am, is_piloting):
    ...
    ent_hier = h_macro + q.detach() * h_dir
    ent_for_bonus = torch.where(is_piloting > 0.5, ent_flat, ent_hier)
    return ent_for_bonus, ent_flat
```

也就是把奖励项从 \(Q\cdot H_{\text{dir}}\) 改成 \(\operatorname{detach}(Q)\cdot H_{\text{dir}}\)：

- **去掉对总移动概率 \(Q\) 的梯度**：策略不再因为"多走"而拿到熵奖金；
- **保留方向分布的梯度**：`H_dir` 仍然对 8 个方向的相对概率求导，只是权重 \(Q\) 被当成常数，所以"把方向摊平"仍然受鼓励——探索没有丢；
- **驾驶浮台例外**：`is_piloting`（`g[11]`，[native_obs.py:1536](../../oc2_rl/real_native/native_obs.py#L1536)）为真时保留完整 `H_flat`，因为 8 方向就是浮台的控制接口，不能去偏；
- **部分 mask 安全**：0 或 1 个合法 `RAW_MOVE` 时 `H_dir` 为 0/不适用，退回 `H_flat`，不会出现 `ln 0` 或虚假的 `ln k`。

两个训练入口（同步/异步）都已接入：

- [train_native_real.py:764](../../oc2_rl/real_native/train_native_real.py#L764)
- [train_native_real.py:1508](../../oc2_rl/real_native/train_native_real.py#L1508)

监控口径保持不变：`ent_step` 仍是扁平熵（dashboard 的 `ent` 可比），只有 `ent_bonus` 用去偏后的值。

单测：[`test_hierarchical_entropy_removes_raw_move_bias`](../../oc2_rl/tests/test_native_real.py#L1495) 断言：

1. 非驾驶、8 方向全合法时，对 `RAW_MOVE` logit 的共同位移梯度为 **0**（`< 1e-5`）；
2. 驾驶时保留完整扁平熵梯度（`> 0.15`）；
3. 方向不均匀时，梯度仍把主导方向往回压（方向探索未丢）；
4. 1 个/0 个合法方向时与 `H_flat` 精确一致，无 NaN。

当前 `pytest oc2_rl/tests -q`：**31 passed**。

### 5.2 仍开放：按游戏时间归一化熵奖励

去偏只解决了"提高 \(Q\) 有正梯度"，没有解决"短步领奖更频繁"。候选改法：

\[
\text{ent\_bonus}
= \frac{\sum_t ec \cdot H_t \cdot \text{dec\_mask}_t \cdot dt_t}
       {\sum_t \text{dec\_mask}_t \cdot dt_t}.
\]

把熵正则从"每决策步平均"改成"每游戏秒平均"，与 Semi-MDP 的 \(dt\) 折扣同度量。需要处理：

- `dt_t` 裁剪（如 `[0.04, 2.0]`，与 GAE 一致），避免 `dt=0`；
- 分母为 0 时回退到 `1`；
- `ec` 的尺度会变（短步不再被重复计权），可能需要重新标定 `ent_coef_start/end`，**不要和去偏同时调**；
- 驾驶步、承诺步的 `dt` 语义要单独核对。

### 5.3 备选：给 `RAW_MOVE` 最小承诺时长

例如把 `RAW_MOVE` 的最小步长从 `0.40s` 提到 `0.6–0.8s`，或给连续同方向移动一个短 cooldown。好处是直接降低决策频率；代价是：

- 改变执行器语义，影响响应式转向/浮台驾驶；
- 必须重调 0.65m 路径点半径与 A* 追踪；
- 必须重跑 Gate B 的浮台/激流/矿洞关卡。

这不是"改一行"的修复，**不建议**在没有 A/B 的情况下直接上。

### 5.4 明确不做的事

- **不硬 mask `RAW_MOVE`**：会破坏驾驶浮台和掉坑逃生；
- **不对所有步恢复扁平熵**：等于把 `+ln 8` 请回来；
- **不加"移动惩罚"奖励**：那是奖励塑形，违反 Bitter Lesson；本篇的修复只动熵项的梯度路径。

---

## 6. 验收：怎么证明修好了

### 6.1 单测（已完成）

- `pytest oc2_rl/tests -q` → **31 passed**；
- 重点用例：`test_hierarchical_entropy_removes_raw_move_bias`。

### 6.2 A/B（待做）

同 seed、同配置，旧版 vs 去偏版各跑 **2M steps**，比较：

| 指标 | 目标 | 说明 |
| :--- | :--- | :--- |
| 全局 `op[M]` | `≤ 25%`，目标 `15–18%` | 至少回到红线内 |
| `s_balloon_2_2` `P0` 空手 | `≤ 30%` | 修复前 `51.0%` |
| `s_balloon_2_2` `P1` | `≤ 25%` | 修复前 `41.6%` |
| `s_balloon_2_2` `deliv_ema` / `succ` | 不低于旧版 | 不能靠"少移动"牺牲出餐 |
| Tier-1 / Tier-2 `succ_ema` | 不低于旧版 | 检查探索是否被过度压掉 |
| Tier-0 `ema` / `deliv_ema` | 无回归 | 已掌握场景不能被拖累 |
| `ent` | 不坍缩（如 `≥ 0.8`，按旧版基线定） | 去偏会降低熵，需确认仍有探索 |
| `approx_kl` / `clip_frac` | 不恶化 | 熵项变小后策略更新应更稳 |
| `stall_frac` / `cd_masked` | 不上升 | 移动变少不应导致卡死 |
| `dt` / 96 步视界 | 视界 `≥ 60s` 更好 | 若仍 `52.8s`，需单独处理 |

判定：`op[M]` 回到红线内 + 场景成功率不降 + `ent` 未坍缩，才算通过。若 `op[M]` 降了但 `s_balloon_2_2` 出餐也降了，说明去偏过度，需要调 `ec` 或保留一部分方向熵。

### 6.3 回滚

若 `ent` 坍缩或 Tier-1/2 成功率下降：把两处 `compute_hierarchical_entropy` 调用退回 `dist.entropy()`，保留 `ent_step` 监控口径，先确认是去偏本身还是 `ec` 尺度问题。

---

## 7. 残留风险

1. **`dt` 归一化未做**：去偏只去掉 \(Q\) 的梯度，短步仍然按决策步平均领熵。`op[M]` 可能下降但不会归零；若仍 `> 25%`，下一步就是 5.2 的时间归一化。
2. **52.8s 视界是独立问题**：即使熵修好，96 步 × 0.55s 仍覆盖不了 60s 摆渡周期。需要 `rollout_steps` 128 或 `dt` 下限，二者都会改变显存/吞吐，必须实测。
3. **驾驶门控依赖 `g[11]`**：若 `is_piloting` 标志抖动，个别驾驶步会走 `H_hier`，方向梯度被 \(Q\) 加权而不是完整扁平熵；通常仍可控制，但要在 `MovingPlatform2/3/4/5` 上验收。
4. **部分方向 mask**：`raw_ok` 会把悬崖方向去掉，实际补贴是 \(Q\ln k\)；去偏对任意 \(k\) 都成立，但均匀基线要按 \(k\) 重算。
5. **分场景 `ec` 的交互**：未掌握场景 `ec` 最高，去偏后这些场景的探索压力下降最多；要盯 `visits` 与 `deliv_ema`，必要时单独调 `ent_coef_start`，而不是全局调。
6. **动作空间同质性**：根因是 297 维扁平 softmax 把"8 个近似对称的短步"和"有目标的长 option"放在同一熵尺度上。去偏是会计修正，不是结构修正；长期看，因子化动作头（实体/逃逸分离）或连续移动才是根治，但那是更大的改动。
7. **与容量/干扰无关**：本篇没有证据指向模型容量；`op[M]` 是熵会计问题，不要用"加大模型"去解。

---

## 8. 与项目红线的关系

- 这是**熵正则的度量/梯度修正**，不是奖励塑形、不是菜谱掩码、不是专家规则；纯真实得分 `d_score/20.0` 未动。
- 修复对所有场景一致生效，没有按场景名特判；`is_piloting` 是物理控制模式，不是关卡白名单。
- 仍然遵守"先测再训"：改动已通过 `pytest oc2_rl/tests -q` 并随 v4.7（`45d76a5`）提交，但**训练 A/B 尚未做**，所以本篇不宣称"已解决"，只宣称"根因已定位、第一层已修、第二层待验证"。

---

## 9. 一句话总结

> `RAW_MOVE` 的高占比不是策略"想走路"，而是扁平 297 维 softmax 的链式熵给 8 个逃逸方向发了一张 `Q·ln 8` 的代金券；执行器又用 0.40s 短步和不承诺让它每游戏秒兑 3–4 次。`Q.detach()` 撕掉了代金券上"提高总移动概率"的那一半，但"短步兑得更快"的 `dt` 权重还在——下一步要验证的是时间归一化，而不是继续调熵系数。

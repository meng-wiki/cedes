# CEDES 输运优化复盘：dmod 移植线 → tp1d 重设计（M0–M3 封板）

> 文档状态：M3 输运集成封板复盘（2026-12-19）
> 对应 tag：`tp1d-m3-frozen-baseline`；旧线 tag：`dmod-frozen-m0-baseline`（de85027）
> 关联文档：`transport_architecture.md`、`m2_solver_spec.md`、`m3_coupling_spec.md`、`work_log_2026-12-17.md`
> 图中 `assets/` 由 Coder_Cedes 并行绘制，正文以占位引用，文件名与图注为约定接口。

---

## 1. 项目背景与目标

CEDES 是可控核聚变全放电模拟器，输运模块承担芯部能量/粒子平衡的推进核心。项目输运线走 dmod 路线（不采用 EXL-50U 路线），目标算例为 ITER 15 MA 基线：

- **验收锚**：Eriksson et al. 2024（Nucl. Fusion 64 126033）基准——平顶 Ti0 = 14.8 keV @ Q = 10.3；
- **加热配置**：NBI 33 MW（1 MeV D⁰ 双注入器）+ ECRH 20 MW（170 GHz O 模，上/中/下三排赤道发射器）；
- **电磁配置**：15 MA / 5.3 T，q95≈3；
- **加料**：D 气喷 + DT 弹丸（HFS 上轨道）。

输运模块的验收目标分三层递进：**机器精度 parity**（与 dmod 参考同源对照）、**守恒闭合**（账本 <1e-3）、**物理合理**（Ti* 收敛于 Eriksson 锚点附近，全程有界不失控）。

本章的核心张力在于：P0–P3 阶段账本与源项接口全部验收通过，但输运模块本身质量差（详见第 2 章），最终走向脱离 dmod 的重设计（第 3 章）与 tp1d 新架构（第 4 章）。

![CEDES 输运模块架构演进：旧 dmod 移植线 → tp1d 新架构 M0–M3 分层](assets/01_architecture.png)

## 2. 旧 dmod 输运线回顾

旧线是 DINA 代码的移植线，里程碑依次为：

| 里程碑 | 内容 | 状态 |
|---|---|---|
| P0 | 账本 14/14 通道，机器精度 parity | 通过 |
| P1 | NBI 源项注入 dmod 1-D 阶段 | 通过 |
| P2 | ECCD 源项 | 通过 |
| P3 | 加料（气喷+弹丸）全闭环 | 通过 |

接口与账本层面质量达标，但输运核心暴露出结构性问题，典型证据：

- **χ 分支爆炸（W60）**：生产 config `bohm_gbohm=1` 走 Bohm/gyro-Bohm 分支（dxq=10·xi_bgb·gra²+dxq_neo），而 `coefficients` 的 "enit_nb" 档只实现了 `_enit_nb.py` 的 k_bohm=0 路径（dxq=2·dxe_CT），χ_i 被低估 ~1280× → Ti 爆炸。短期处置为回退到已验收的 "enit" 档（Coppi–Tang + 3·新经典）。
- **多档并存的验收口径混乱**：enit / enit_nb 等档位并存，qce 系数 1.5× vs 1.0× 的分叉直到 W61（§16.5 裁定）才统一——enit 档补 k_bohm=1 BGB 后 tp1d 与 dmod 参考同模型，enit_nb 档退出 gate。
- **单位与接口约定不统一**：温度（eV/keV）、时间（ms/s）、功率（MW/cm³×PNOR）多套约定散落各 m* 模块，为后文第 5 章 dt 单位 bug 埋下伏笔。

上述问题的共性是**移植保真，但物理模型与软件结构质量差**：功能全、账本对，可输运模块内部的分支正确性、单位一致性、数值稳定性都不可信。经综合评估，在 de85027 处以 tag `dmod-frozen-m0-baseline` 冻结旧线作为 parity 参照基准——冻结不是废弃，旧线此后承担「同源对照」职责。

![CEDES 输运模块架构演进：旧 dmod 移植线 → tp1d 新架构 M0–M3 分层](assets/01_architecture.png)

（图左半为本章回顾的 dmod 移植线：P0–P3 里程碑在旧线上完成并冻结。）

## 3. 脱离 dmod 重构决策

**用户授权**：输运模块脱离 dmod 架构、自行重设计。用户判断的依据是 DINA 输运模块本身质量差——继续在宿主架构内打补丁，分支正确性与单位一致性问题无法根治。

决策要点：

1. **架构独立**：新建 `tp1d` 包，自持求解器与系数计算，不 import dmod 运行时对象（parity 测试通过 checkpoint 剖面构造输入，duck-typed，见 `tp1d/coefficients.py` 的 `CoeffInput` 设计）。
2. **dmod 降级为参照物**：旧线不再演进，仅作为机器精度/窗口对照的基准（T1/T2/T3 对照对象）。
3. **接口统一先行**：源项统一接口（M1）、求解器（M2）、集成编排（M3）分阶段落地，每阶段设 gate 验收，问题在 gate 前拦截。

![CEDES 输运模块架构演进：旧 dmod 移植线 → tp1d 新架构 M0–M3 分层](assets/01_architecture.png)

（图右半为 tp1d 新架构：M0 骨架 → M1 源项接口 → M2 求解器 → M3 集成，自下而上分层。）

## 4. tp1d 新架构 M0–M3

### M0 冻结骨架
cbd17ff：`tp1d` 包骨架 + `stage.py` 耦合层接口骨架。确立模块边界：`coefficients`（系数）/ `solver`（求解）/ `sources`（源项）/ `ledger`（账本）/ `stage`（集成编排）。

### M1 源项统一接口
138e2dd：`SourceSpec / Provider / SourceSet` 三层接口 + 账本重写 + parity。所有加热/加料/聚变源项以统一规格挂载，账本通道在接口层定义（en16/en17/en21/en26 等通道名即定于此），杜绝源项在输运模块内散落硬编码。

### M2 求解器（三关 gate）
a4eb6bb（W45）：1.5D 输运求解器落地——5×5 块三对角（`block_thomas`，θ=1 全隐式），`legacy_dmod` 档逐点对照。6825f16（M2b）：整改收口。三关 gate 验收（`m2_solver_spec.md` §13）：

| 关 | 测试 | 判据 | 结果 |
|---|---|---|---|
| ① 系数 parity | coefficients vs enit_kav 同存点全通道 | <1e-9（机器精度；pow/log 通道 <1e-6） | 通过 |
| ② 单步/短程 parity | tp1d legacy 档 vs dmod ENERGY 同源同系数 | 1 步 <1e-9；10 步 <1e-6 | 通过 |
| ③ 守恒 | 窗口累计能量残差（无边界修正） | <1e-3；实测闭合 1.79e-4 | 通过 |

gate 2 通过附带条件：差异清单逐条归因（0D 密度 vs 1.5D、fe/fq 松弛项、对流通量中心 vs DINA 加权等，均已文档化）。

### M3 集成
- c448574（M3a）：`stage` 落地——`read_geom / write_handoff / write_profiles / write_diag / suggest_dt` + 边界条件 + 单位单测；
- 27115dd（M3b）：**TransportStage 一步编排接管**——`read_geom → read_view → [亚步 assemble+advance] → write_profiles → write_handoff → write_diag`，含密度演化、弹丸事件亚步、sawtooth 钩子、equil2 替换；
- f192e31（M3b gate 1 整改）：P1 TransportStage 实例缓存跨步复用（锯齿 Δ 触发状态 `_last_q0/_last_dm0_axis` 跨步存活）、P2 j_ni=ss.j_cd、P3 事件诊断行、P4 cfg 挂载与告警护栏、P5/P6 docstring/accessor/单测。

M3 封板意味着：输运步在 `m10_equil2.py` 的能量调用处被整体替换为 TransportStage（`m10_equil2.py:1513–1527`），密度、弹丸、锯齿与温度方程在同一编排下推进。

![CEDES 输运模块架构演进：旧 dmod 移植线 → tp1d 新架构 M0–M3 分层](assets/01_architecture.png)

## 5. 数值稳定性攻关（核心故事：四个 bug）

M3 集成进入 nkuai 全集成环境后，输运模块出现「首步爆 / 中段失控」两类现象。本章按根因排查顺序记录四个 bug——每一个都对应一次探针复现、一个修复 commit，构成 M3 封板前最关键的攻关段。

### Bug 1：dt 单位错配（b3f593d）
`m10_equil2.py:1522`：`S.ge2.tay` 是**毫秒**（tay_ms=2.0），但 `TransportStage.step` 的 dt 形参是**秒**（read_view 返回 t_s=tt·1e-3 秒）。原调用 `stage.step(S, st, tay)` 把 2.0 ms 当 2.0 s 灌进求解器 → c_time=1.5k/dt 缩小 1000× → **源项过注入 1000×**，Ti 首步 6.5 → 338 keV（×52）。

修复：`stage.step(S, st, tay * 1.0e-3)`，与 `m7_zerod.py:278` 的 `tay*1.0e-3` 同一约定。commit b3f593d（W79）。

### Bug 2：负 χ 反扩散（7abc799）
BGB 系数 χ∝gra² 在某些网格上可为负；新经典项 `sqrt(vi0/ve0)` 在反常剖面下亦可为负。`clamp_diffusivity` 旧实现用 `np.minimum` **只钳上限**——负 χ 原样穿透，扩散项变号成**反扩散**：温度梯度被当热源放大、非守恒造能（探针：Ti→1.5e52）。

修复：改 `np.clip(χ, 0, cap)` 同时钳下限 0，NaN→0（NaN 会穿透 clip，需先置 0）。commit 7abc799。此修复的「下界 0」不可回退——即使后文 CFL 上界被移除（Bug 4），下界仍保留（`solver.py:196–228` 中 CFL_CLAMP 关闭分支仍执行 `np.maximum(che, 0.0)`）。

![负 χ 反扩散机制探针：χ 取负时 Ti 反扩散放大 vs 钳 [0,cap] 稳定](assets/04_negative_chi.png)

### Bug 3：sqrt 负数污染（96c1e83）
负密度/NaN 温度被喂进碰撞频率 `nue/nui/vi0/ve0` 的 sqrt 计算，产生 NaN 并污染下游系数矩阵。修复：碰撞频率入口 floor。commit 96c1e83（W71）。

### Bug 4：CFL 钳废掉物理稳定化机制（e3d46f4）
`cap = 0.4·Δρ²/dt` 的 CFL 上界每步钳掉 44–47/50 个网格点。钳制本身让数值稳定，但它废掉了模型自带的物理稳定化机制：

> χ∝T^1.5 ⇒ 损耗 ∝T^2.5 渐近快于 ⟨σv⟩ 聚变加热的饱和 ⇒ 存在**有限固定点**。

CFL 上界把 χ 的增长截断在人工 cap 上，固定点机制失效，Ti 冲 45.9 keV——这是该失控现象的**真根因**（前三个 bug 修复后仍复现）。而 θ=1 全隐式块 Thomas 求解器本身无条件稳定，CFL 上界实为显式格式的残留约束。

修复：移除 CFL 上界，仅保留下界 0；默认关闭、环境门回退（`CEDES_CFL_CLAMP="1"` 重开）。commit e3d46f4（W88），4802545（W90）定稿默认翻关。移除后 Ti 钉住 13.08 keV（见下图与第 6 章 F 重扫）。

![CFL 钳制机制：钳制废掉 T^1.5 稳定化（Ti 冲 45.9keV）vs 移除后钉住（13.08keV）](assets/05_cfl_clamp.png)

### 攻关方法论
四个 bug 的共性：**探针（probe）复现驱动**——nkuai 全集成现象 → 本地最小复现探针 → 单变量归因 → 修复 → 回归。诊断探针在 W81 保留进代码库（`solver.py` 的 `_w81_probe`），作为后续回归护栏（随 3c9c477 一并落盘）。

## 6. χ_BGB 标定因子 F 的演进

BGB 系数在 DINA 参考常数下给 χ_BGB(15 keV)≈5e-3 m²/s，而 33 MW NBI+α 平顶平衡需要 ITER 量级的 χ_i≈0.5–1 m²/s。处置方式：整体放大因子 F（hb/hg 同乘，保留 √T/T^1.5 标度与 q² 结构），F 用 M3 案例 Ti*∈[12,25] keV 定标、锚 Eriksson Ti0=14.8 keV。

**F 演进：F=20（W67）→ 50（W72）→ 150（W74）→ 300（W75）→ 500（W90）**，对应 commits 54c1b28（F=20 + fail-fast 收敛判据 Ti*∈[12,25]keV）、d25385f（F=300 + 窗口验收判据）、4802545（F=500 定稿）。

**关键转折——F=300 作废**：本地冻结 harness 跑不了 numba（nbi_calc 不执行），标定时**源项里没有 NBI 33 MW**；live 环境一加进 NBI，alpha∝n² 点火到 89.9 MW → Ti 失控（22.9 keV，见 `coefficients.py:40` 注释）。教训：**标定 harness 必须与生产源项同源**，缺源标定会给出虚假的固定点。

改到 nkuai live 环境重扫后，F=500 使 Ti@100s=14.5 keV 钉住（环境变量 `CEDES_CHI_BGB_SCALE` 默认 500.0）。

**密度无关问题**：BGB χ 对均匀 n 的标度不变（χ_BGB 与 n 无显式依赖），而 live 的 alpha∝n² 随密度爬升剧烈变化——单一 F 无法同时压住低密度段与高密度段。由此引出第 7 章的 χ_eff∝1/n 修正。

![Ti 中心温度轨迹对比：F=300 失控（冲 171.9keV）vs F=500 钉住（14.5keV@100s）](assets/02_ti_trajectory.png)

![χ_BGB 标定因子 F 扫描：Ti* 随 F 演化，失控→钉住过渡在 300–600](assets/03_F_scan.png)

## 7. 密度演化 + χ_eff∝1/n 刚度仿真

### 密度冻结是探针伪影
早期探针固定 ne=4.3e19，结论「Ti 钉不住」其实是伪影——**真实的 75→100 s 是密度爬升段：ne 从 4.4e19 爬到 9.76e19**（气喷+弹丸加料）。冻结密度 = 冻结 alpha∝n² 的驱动，固定点性质完全不同。

### 启用密度演化
evolve_density（W84/W85，commit b2eaa8d）：M3 密度演化启用（density evolve + gas S_T/值跟踪），`stage.py` 的 `evolve_density()` 与求解器 `_density_substep` 接线。密度成为真实演化变量后，F=500 在低密度段仍偏热、高密度段偏冷的矛盾完整暴露。

### χ_eff∝1/n 刚度仿真闭合（3c9c477）
修正形式（`coefficients.py:42–46`）：

```
χ_eff = χ_BGB · (n_ref / n_e)，  n_ref = 1e20 m⁻³，n_e 下钳 1e19 m⁻³
```

物理依据（临界梯度刚度仿真闭合，而非 BGB 本身的密度依赖——BGB 对均匀 n 标度不变）：临界梯度刚度下 χ_eff = q/(n·∇T) = P/(n·T·V·|∇T/T|) ∝ 1/n，即**损耗与密度反比**是刚度机制的宏观表现。实现上 pne 以 1e19 m⁻³ 为单位：STIFFNESS_NREF=10.0、STIFFNESS_NMIN=1.0，电子/离子双通道同式。

这一闭合让 F=500 全窗（含密度爬升段）同时满足有界与锚点收敛，是 M3 封板前最后一处物理模型修正。

![75→100s 全窗剖面演化：Ti/Te/ne 随时间的物理轨迹](assets/06_profiles.png)

## 8. 最终成果（M3 封板数据）

W92（8997e6c）收尾：`write_profiles` 账本回写（en16/en17/en21/en26）+ alpha 分量改用 live Bosch–Hale（`transport/sources.py` 的 `reactivity_bosch_hale`，非 coeff.qae/qaq 的 sech 旧值）+ dt=4 ms 应力 smoke。

**F=500 全窗 75→100 s（12500 步）最终数字**：

| 量 | 值 | 对照/判据 |
|---|---|---|
| Ti@100s | **14.50 keV** | 贴 Eriksson 锚 14.8 keV（判据带 [12,20] ✓） |
| Te@100s | 24.08 keV | 判据带 [10,50] ✓ |
| ne@100s | 9.76e19 m⁻³ | 密度爬升终点 |
| P_alpha | 0.54 → 30.86 MW | live Bosch–Hale，**有界非点火** |
| P_exch | 28.3 MW | 有界 |
| P_ohm / P_nbi / P_ech | 3.18 / 32.1 / 20 MW | 账本各通道 |
| clamp WARN | 0 | gate 判据 ✓ |
| sqrt 负数/NaN | 0 | gate 判据 ✓ |
| 账本闭合 | **1.79e-4** | 判据 <1e-3 ✓ |
| 锯齿峰值 | 5.5 → 14.9 keV | 增量递减收敛（钉住非点火） |

gate 3 判据终版（W91 口径，`m2_solver_spec.md` §16.7d）逐项达成：Ti 轨迹**包络有界**（锯齿调制下峰值包络增量递减收敛，锯齿崩落不计失败）；Ti/Te 落在判据带内；alpha 有界非点火；clamp WARN=0；NaN/失稳=0；Ti 账本闭合在 write_profiles 回写后复验通过（回写前以 live alpha 27.3 MW 为准的诊断伪影已解除）。

至此 M3 gate 3 **PASS**，tag `tp1d-m3-frozen-baseline` 封板。F=600 留作备用档。

![源项账本各通道功率演化（live 回写后）：P_ohm/P_ech/P_nbi/P_alpha/P_exch](assets/07_ledger.png)

## 9. 已知限制与后续（M4）

1. **χ_eff∝1/n 是刚度仿真的替身，不是机理模型**：它复现了临界梯度刚度下的宏观损耗标度，但真正的机制是 **R/L_T,crit 钉住剖面**（临界梯度附近 χ 陡增）。M4 应接入理论基模型（TGLF/QualiKiz），根治密度外推问题——χ_eff∝1/n 在远离标定密度区间（低密度启动段、密度爬升前段）的外推能力有限。
2. **alpha 近点火下的固定点收敛门**：F 标定依赖「损耗∝T^2.5 快于 ⟨σv⟩ 饱和」的有限固定点机制，接近点火工况时该门失效（F=300 的 89.9 MW 点火即此病理）。M4 需恢复近点火区的收敛门与安全兜底。
3. **CFL 上界默认关闭**是 θ=1 全隐式下的正确选择，但极端源项（如弹丸亚步瞬时源）仍需 stress test 验证无超冲（dt=4 ms 应力 smoke 已过，更大应力谱待补）。

![χ_BGB 标定因子 F 扫描：Ti* 随 F 演化，失控→钉住过渡在 300–600](assets/03_F_scan.png)

（F 扫描在 M4 将由理论基模型的刚度预测取代：F 退化为接口兼容参数或直接退役。）

## 10. 附录

### A. commit 链（主线关键 commit，按依赖顺序）

```
de85027 → c448574 → 27115dd → f192e31 → d2013ec → e1abd30 → 2347de1
→ 54c1b28 → 96c1e83 → d25385f → b3f593d → 3c9c477 → b2eaa8d
→ e3d46f4 → 4802545 → 8997e6c
```

- de85027：W32 修复收尾 + 冻结 dmod 线基准（tag `dmod-frozen-m0-baseline`）
- c448574：M3a stage 落地（read_geom/write_handoff/write_profiles/write_diag/suggest_dt）
- 27115dd：M3b 输运步接管（TransportStage 编排 + 密度演化 + 弹丸亚步 + sawtooth 钩子 + equil2 替换）
- f192e31：M3b gate 1 整改（实例缓存 P1 / j_ni P2 / 事件诊断行 P3 / cfg 护栏 P4 / 文档与单测 P5/P6）
- d2013ec：provider 注册修复（stage 副作用 import + 回归测试）
- e1abd30：BGB + 对流项（W62，含 W61 §16 规格落盘）
- 2347de1：W65 交换项根因纠正（Ti 失控=alpha）+ ECH 未注入修复
- 54c1b28：W67 χ_BGB 标定 F=20 + fail-fast（Ti* 收敛 [12,25]keV）
- 96c1e83：碰撞频率 sqrt 负数 floor（W71）
- d25385f：W75/W76 χ_BGB 满密度标定 F=300 + 窗口验收判据
- b3f593d：W79 dt 单位修复（tay ms→s，源项过注入 1000×）
- 3c9c477：W83 χ_eff∝1/n 刚度仿真闭合 + W81 诊断探针保留
- b2eaa8d：W85 启用 M3 密度演化（density evolve + gas S_T/值跟踪）
- e3d46f4：W88 CFL 上界环境门（关闭后 Ti 钉住、alpha 点火失控修复）+ W86 防双计前置
- 4802545：W90 关 CFL 重扫 F 定稿 F=500（Ti@100s=14.5 keV）+ CFL 默认翻关
- 8997e6c：W92 write_profiles 账本回写 + alpha Bosch–Hale + dt=4ms 应力 smoke

（M0–M2 里程碑 commits：cbd17ff「tp1d 包骨架」、138e2dd「M1 源项统一接口」、a4eb6bb「M2 1.5D 求解器」、6825f16「M2b 整改收口」位于 de85027 与 c448574 之间的主线上。）

### B. 验收数据表

| 验收项 | 判据 | 实测 |
|---|---|---|
| M2 系数 parity（T1） | <1e-9 | 通过（机器精度） |
| M2 单步 parity（T2） | 1 步 <1e-9 / 10 步 <1e-6 | 通过 |
| M2 守恒（T6） | 窗口累计 <1e-3 | 1.79e-4 |
| M3 Ti@100s（gate 3） | ∈[12,20] keV | 14.50 ✓ |
| M3 Te@100s | ∈[10,50] keV | 24.08 ✓ |
| M3 alpha | 有界非点火 | 0.54→30.86 MW ✓ |
| M3 clamp WARN | <1%（终版 0） | 0 ✓ |
| M3 NaN/sqrt/失稳 | 0 | 0 ✓ |
| M3 Ti 账本闭合 | <1e-3 | 1.79e-4 ✓ |
| 应力 smoke | dt=4 ms | 通过 ✓ |

### C. 基线 tags

| tag | 含义 | 锚 commit |
|---|---|---|
| `dmod-frozen-m0-baseline` | 旧 dmod 移植线冻结（parity 参照基准） | de85027 |
| `tp1d-m3-frozen-baseline` | tp1d 新架构 M3 集成封板 | 8997e6c |

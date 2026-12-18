# M3 耦合规格：difmf3 电流扩散耦合 + 全放电编排

版本 v1.2 ｜ 2026-12-18 ｜ Architect ｜ 状态：待评审（gate 1）；v1.1 = W61 enit_nb 弃用联动（§1/§5.1/§6.1/§7）；v1.2 = W84 密度演化启用规格（新 §11，W82 裁定 (c) 落地）
前置：docs/transport_architecture.md v2.0（§5/§8）、docs/m2_solver_spec.md v1.0
（§13A 容差 + §16 BGB/对流修复方案）、work_log_2026-12-17.md（W48 gate 3 盯点清单）、docs/run_on_nkuai.md。

---

## 1. M3 目标与范围

**目标**：把 tp1d 1.5D 输运求解器接入 dmod 保留件的全放电时间推进，打通
「输运 ↔ 电流扩散（difmf3/tpl_cal）」双向耦合，在 nkuai 上跑通 0–520 s 五阶段
全放电并给出验收门槛。

**做**：
1. stage 三个落地桩（read_geom / write_handoff / write_profiles）实现；
2. CurrentHandoff → dmod 电流扩散输入数组的通道映射与单位换算；
3. 1-D 相（tt > tt_kavin_c）步序接管：tp1d 1.5D 能量+密度演化替换 0-D energy()；
4. 五阶段源项波形 → SourceSet 应用；弹丸事件亚步；
5. sawtooth 事件钩子（计划式 li_d + 物理式 zyb）与几何重建/剖面重映射；
6. T2 numba parity 在 nkuai 补执行；500–1000 步 smoke；
7. M3 验收门槛（T1–T6）与三关 gate。

**不做（留 M4+）**：
- 0-D 相（tt ≤ 3500 ms）接管——free_step 的 en_01 块原样保留；
- 辐射模块（qpr/line）进能量方程（W48 ⑧ 明确 M4 统一）；
- χ_i 物理档（新经典）标定——M3 只跑 enit 唯一档（补 BGB 后与 dmod 参考同模型，§7-②）；
- σ↔ψ 外层 Picard 迭代默认关闭（§3.4 预留开关）。

---

## 2. 现状勘误与保留件事实（写规格前必须知道）

对架构 v2.0 §8 的两处**勘误**（代码核读结论，2026-12-18）：

**K1 — M3 集成点不在 free_step，而在 equil2 步序。**
dmod 线分两相（m9_driver.py:207+ dina2 分派）：
- 0-D 相（tt ≤ tt_kavin_c=3500 ms，key_equil∉(2,3)）：`equil()` → `free_step()`，
  其中 m9_driver.py:145-166 的 en_01 1-D 块**只在这一相运行**；
- 1-D 相（tt > 3500 ms）：`equil2()` 自己的步序（m10_equil2.py:1325-1487），
  **不调用 free_step 也不跑 en_01**。其输运侧现状：
  `dens_prog_dt`（:1439，编程密度缩放）+ `ech_power_calc→pow_emo→nbi_calc`
  （:1447-1449，源预置）+ **`energy()`（:1450，0-D 能量方程**，m10_equil2.py:693，
  zu0_w.f:178 移植）。
  这解释了 W30/W32 的全部旧线症状（P_emo=53 恒定、EC 不进能量方程、Te 振荡、
  密度不演化）。**五阶段全放电的 B–E 相（tt>3.5s）全部落在 1-D 相**，所以
  M3 的接管点 = m10_equil2.py 步序，替换 `dens_prog_dt` + `energy()`。

**K2 — 电流扩散在 dmod 线是 tpl_cal/DIFMF_1，不是 cde/difmf3.py。**
- dmod 线每步在平衡环内调 `tpl_cal`（m6_tpl_cal.py:226，n_dif=0 分支 →
  `difmf_1` → `_difmf_nb.difmf_numeric`），两相都是（free_step:128、equil2:1415）；
- `cde/difmf3.py`（DIFMF_3_c + difmf1_edge）是 cde 线的 wrapper，**dmod 线不调用**。
  架构 v2.0 §5.2 的「difmf3+cde/sawtooth」表述按保留件分类有效，但 dmod 线
  电流扩散的实际入口是 tpl_cal。本规格的耦合通道以 tpl_cal/difmf_1 为准，
  cde/difmf3.py 仅在「未来 DIFMF_3 等价性」处引用。

**K3 — 电流扩散输入通道现状（谁读、谁写）**：
| 通道 | dmod 数组 | 读方 | 现状写方 |
|---|---|---|---|
| 归一电导 σ | dfm8.sigk | tpl_cal→difmf_1→difmf_numeric | enit_kav（m7_enit.py:153，**仅 0-D 相运行**；1-D 相 sigk/ajb 冻结在切相前最后值 = M3 修复点）|
| 自举电流 j_bs | dfm8.ajb | difmf_1（kbu=1 当 ntay≥4，进 fji；kbu=0 时不用）| enit_kav（m7_enit.py:199 Sauter）+ m6_tpl_cal:169 轴修正 |
| 非感应驱动 j_ni | dfm9.aj0 | difmf_1 读入但 **kuv=0 → DIFMF_1 不使用**（cde 线 DIFMF_3 才用 aj0=aj0_ech+aj_cd）| **无写方**（dmod 线 dfm9.aj0 恒为 COMMON 初值；ECCD 算进 c_ech4.aj0_ech2、NBCD 算进 c_ener12.aj_cd 后没有汇总进 dfm9）|
| 通量/电流状态 | dfm2.dm0/dmn/psi8/pfi、dfm3.dfmax/dfmax0 | difmf_1 输入态 | m8_time_step.py 步末拷贝（dmn=dm0、dfmax0=dfmax）+ tpl_cal 自身 |
| 参考电导归一 | dfm1.sig0 | difmf_1（sig0_new=9/(4π·sig0)·1e4）| **dmod py 内无逐步写方**（COMMON 初值；M3 不写它，附录记录待查）|

**K4 — sawtooth 两个触发源，处理都在 tpl_cal n_dif=1 分支（m6_tpl_cal.py:273-303）**：
1. **计划式**：`li_d`（m10_equil2.py:209，步序 :1347）在 `ntay == halo2e.li_drop` 时
   置 n_dif=1；tpl_cal 执行：q[1:nmix+1]=q[nmix] 平台化 → dm0 用
   ψ=-pfi/q、dm0[1]=2π·psval1 重建 → 螺旋度守恒 q×√(heli/hel_0) 重标 → 再重建。
   **不混匀 Te/ne**（dmod 线行为；cde/sawtooth.py 的 Kadomtsev/flatten 只服务 cde 线）。
2. **物理式**：equil2 步序 :1460，ntay>10 且 q_min≤q_test（默认 0.97）→ `zyb`
   （磁岛模块，q<1 重连处理）。
两者都会改变 q/dm0 剖面 → tp1d 的 EqGeom 必须重建（§3.3/§4.6）。

**K5 — 一步滞后是 DINA 原时序**：两相中 tpl_cal 都先于输运块运行（free_step:128
在 en_01 块之前；equil2:1415 在 label 5555 输运之前），enit_kav 在输运块内
（free_step:160）写入的 dfm8.sigk/ajb 由**下一步** tpl_cal 消费。M3 沿用该时序
（§3.2），不引入新的同步点。

---

## 3. difmf3 耦合边界（stage 唯一写者）

### 3.1 CurrentHandoff → dmod 通道映射

CurrentHandoff（stage.py:56，签名不变）：

```
sigma: np.ndarray   # S/m（SI 电导）
j_bs:  np.ndarray   # A/m² 自举电流（Sauter）
j_ni:  np.ndarray   # A/m² 非感应驱动 = j_ec + j_nb（含回流修正）
j_total_kA: float   # ∫j_ni dA [kA]，账本用
```

`stage.write_handoff(S, h)` 换算与写入（全部换算集中在 stage，spec v1.5 §0.1）：

| tp1d 字段 | dmod 目标 | 换算规则 | 消费时点 |
|---|---|---|---|
| sigma（SI S/m）| dfm8.sigk | **不换算值，换公式来源**：tp1d 的 σ 由 coefficients.py 的 sigk（归一电导，eni_imp_H 移植，m7_enit.py:153 同式）直接给出——CurrentHandoff.sigma 在 tp1d 内部即存归一 sigk，保证与 legacy 位级同源（T1 parity 判据 <1e-9）。若 M4 换电阻率模型，换算在 stage 用 Sauter 归一化（dfm1.sig0 参考值）完成，M3 不引入 | 下一步 tpl_cal（difmf_1 内 |sigk|≤1e-3 → 1/zeff 兜底逻辑保留）|
| j_bs（SI A/m²）| dfm8.ajb | coefficients.py 的 ajb（Sauter，raw 透传，dmod 原单位）**是唯一来源**：j_bs 的 SI 值由 stage 从 CoeffSet.ajb 用 spec v1.5 电流换算（Σaj·spo·ha=kA）生成，写回时**原样写 raw ajb**（零舍入风险）。轴点规则照抄 m6_tpl_cal.py:169（ajb[2]=0.5·ajb[3]，difmf_1 内部自会处理）| ntay≥4 起进 fji（自举电流生效）|
| j_ni（SI A/m²）| dfm9.aj0 | 与 ip_ech_1（m7_inputs.py:248-254）/nbi_calc（m7_nbi.py:180）同法：aj0[i] ∝ j_ni[i]×V_i，整体按 Σ(aj0·spo·ha)=I_cd[kA] 归一（I_cd=∫j_ni dA，SI 积分）。精确公式由 Coder 与 c_ech4.aj0_ech2+c_ener12.aj_cd 对拍（T1 覆盖）| dmod 线 DIFMF_1 内 kuv=0 暂不使用（K3）；写入为 cde 线等价性与账本完整性，**M3 验收不含其 dmod 线效应**（T5 物理复核另议）|
| j_total_kA | 账本（write_diag）| ∫j_ni dA 直接入账本「电流通道」行 | 每步诊断 |

**写时序（唯一正确位置）**：equil2 步序 label 5555 内、TransportStage 求解之后
（即替换 energy() 的位置）。下一步平衡环 tpl_cal 读到——与 legacy 一步滞后完全一致（K5）。
free_step（0-D 相）不动。

### 3.2 write_handoff / read_geom 步内位置（equil2 接管后）

```
li_d(S,st)                          # 保留（计划式锯齿触发）
…平衡环 label 2000/2005…
    tpl_cal(S,st)                   # 保留：消费上一步 handoff 的 dfm8.sigk/ajb
    pp_calc / pff_calc
…label 5555…
    bta / gamma_z_reads             # 保留
    [删除 dens_prog_dt]             # 密度改由 tp1d 真实演化（§4.4）
    vic_t_edge                      # 保留
    ech_power_calc / pow_emo / nbi_calc   # 保留：0-D/诊断侧（tp1d 源项另行计算，见 §4.3 防双计）
    TransportStage.step(S, st, cfg)        # 新增：read_geom → read_view → assemble → advance → write_profiles → write_handoff
    q_min≤q_test → zyb              # 保留（物理式锯齿）
    vic_004/vic_006 L-H 开关、v_sec、q_calc、dopp、time_gen/time_step/time_out   # 保留
```

### 3.3 read_geom → EqGeom.from_raw（几何进 tp1d）

字段来源（dmod → EqGeom.from_raw，geometry.py 现有签名）：

| EqGeom 字段 | 来源 |
|---|---|
| rho | ge3.a[:n]（无量纲）|
| dV | 2π·mid2.vi·ge3.ha ×1e-6（m³，与 read_view 同权重）|
| R0 / a | cont13e.rmag ×1e-2 / ge7.eu ×1e-2（m）|
| gra2 | 平衡输出的 ⟨g²⟩ 剖面（m10_equil2/ptoke1 产出字段，**M2 冻结档里为占位值，M3 起必须给真值**——若保留件未产出则先以 1.0 常量+断言开关运行，gate 3 复核）|
| q | dfm4.q（tpl_cal 每步更新）|
| psi | dfm2.psi8 |
| bt0 | 平衡磁场（B0=bt0×0.1，T）|
| s_rho | ρ²（0..1）|
| time_stamp | tt（ms）|

**刷新策略**：每 TransportStage 步首调用一次 read_geom；输运子步/亚步内几何冻结
（架构 §3.1）。**锯齿事件检测**（§4.6）：比较 q 剖面与 time_stamp 相邻步的
|Δq0|、或 dm0 轴值跳变；检测到事件 → 用新几何重建 EqGeom 并对剖面做保守重映射。

### 3.4 耦合频率与子循环（分级推进）

默认 **one_shot 1:1**（dmod 原时序，每自由步一次 tpl_cal + 一次 TransportStage，
tay=2 ms 全放电不变）。两个可选档（scenario 新增 `coupling:` 节）：

```yaml
transport:            # 既有节（m2_solver_spec §9 补充）
  source_mode: live
  density:
    model: evolve            # M3 新增：programmed | evolve
    pellets: events          # M3 新增：off | events（§4.5）
coupling:
  mode: one_shot             # one_shot | subcycled | picard
  n_current_sub: 4           # subcycled：每输运步内 tpl_cal 子循环数（电流扩散 dt_cd = tay/n）
  picard_every: 0            # picard：>0 时每 N 输运步做一次 σ↔ψ 外迭代（架构 §5.2 可选）
sawtooth:
  mix: none                  # none（dmod 忠实）| flatten（cde/sawtooth.flatten 混匀 Te/ne，物理档开关）
```

- `subcycled`（CRONOS 风格）：电流扩散子循环仅在输运步内多调 tpl_cal；每次调用前
  用同一份 handoff。**默认关**——2 ms 步长下 difmf_1 隐式无条件稳定，先跑忠实档。
- `picard`：把 transport 与 tpl_cal 在同一 `n_current_sub` 窗口内迭代至
  ‖Δσ‖/‖σ‖<tol；**默认关**，M3 验收不覆盖，仅保证开关存在。

### 3.5 一步滞后一致性

滞后由 K5 的原时序天然保证：tpl_cal 在平衡环、transport 在 label 5555，
同一步内 tpl_cal 先于 handoff 写入。风险仅在于：锯齿事件步（n_dif=1）tpl_cal 重建了
dm0/q，transport 用**重建后**几何但 handoff 用的是**重建前**的 σ 剖面——与 legacy
行为一致（enit_kav 在 tpl_cal 之后），无需特判；事件步的剖面重映射（§4.6）在
transport 内完成，下一步 tpl_cal 自然消费。

---

## 4. 全放电编排（五阶段）

### 4.1 相位与接管表（configs/iter_15MA_full_discharge.yaml 五相位）

| 相 | 时间 | dmod 现状 | M3 接管 |
|---|---|---|---|
| A init | 0–3.5 s | 0-D 相：equil/free_step（en_01 1-D 块 + energy）| **不接管**（原样）|
| B ramp | 3.5–78.5 s | 1-D 相：equil2（0-D energy + 编程密度）| TransportStage 接管（§4.2）|
| C L-H | 78.5–108.5 s | 同上（NBI/EC 10 s 爬坡、ne 0.5→1.0e20）| 同上 |
| D flat-top | 108.5–403.5 s | 同上（NBI 33 MW + EC 20 MW + 弹丸）| 同上 |
| E exit | 403.5–520 s | 同上（NBI 降、H-L、Ip 斜坡、弹丸停、燃尽）| 同上 |

**切相初始化（3.5 s）**：equil2._init 中的 `energy()`/`dens_prog_dt` 首次调用处
同步切换：TransportStage 冷启动，初值 = read_view 读到的 en1/en2 剖面（en_01 0-D 相
的末态），solver θ=1 后退欧拉首步即可，无额外瞬态处理。密度初值 = 编程剖面值。

### 4.2 equil2 步序替换对照（1-D 相每步）

| # | 现状（m10_equil2.py:1325-1487）| M3 |
|---|---|---|
| 1 | li_d / tem_con2（锯齿触发/扰动）| 保留 |
| 2 | 平衡环：ptoke1/loopflux/probefield/index_calc/shape_pfres/gen/…/map_ps/transf_b_tor/**tpl_cal**/pp_calc/pff_calc | 保留（tpl_cal 消费上步 handoff）|
| 3 | bta / gamma_z_reads | 保留 |
| 4 | **dens_prog_dt**（编程密度缩放 en1.pd0/pt0）| **移除**（密度由 tp1d 演化；控制器 0-D 参考 c_imas2.pd0_p/pt0_p 保留给 vic_dens_dt，见 §4.4）|
| 5 | vic_t_edge | 保留 |
| 6 | ech_power_calc→pow_emo→nbi_calc | 保留（0-D/诊断侧；见 §4.3 防双计）|
| 7 | **energy(S,st)**（0-D 能量）| **替换为 TransportStage.step**（read_geom→read_view→assemble→advance→write_profiles→write_handoff→write_diag）|
| 8 | q_min≤q_test→zyb | 保留（事件钩子 §4.6）|
| 9 | L-H 开关/v_sec/q_calc/dopp/time_gen/time_step/time_out | 保留 |

free_step（0-D 相，A 相）步序原样不动。

### 4.3 源项波形应用（config → SourceSet）

每步 `t_s = tt×1e-3`，`SourceSet.assemble(load_source_configs(cfg), view, t_s, dt_s)`。
波形全部来自 configs/iter_15MA_full_discharge.yaml 的既有节（sources.py 的
load_source_configs 已覆盖节映射），M3 无需新配置键：

| 源 | yaml 节 | 波形 | tp1d provider | dmod 侧对照（防双计）|
|---|---|---|---|---|
| ECRH | heating.ech.params（power_t_s/power_MW：0→20 MW @88.5s、10 MW @413.5s）| np.interp 分段线性 | providers/ech.py（沉积剖面+功率）| pow_emo 继续跑（0-D 诊断/ECCD 电流），**其 sb_ech2 不再进 tp1d 能量方程**——tp1d 用自己的 ech provider；两者积分对拍入 T1 |
| ECCD | heating.ech.ec_cd（eff_cd/c_e2_A）| 随 P_EC(t) 缩放（η·P）| providers/eccd.py（j_cd）| pow_emo 的 aj0_ech2 继续算（T1 对拍对象）|
| NBI | heating.nbi（0→33 MW @88.5s、0 @413.5s）| np.interp | providers/nbi.py（BeamConfig/deposit，eee bug 检查 §7-①）| nbi_calc 继续跑（en16e.qbeam/c_ener12.aj_cd 为 T1 对拍对象）|
| 加料-气体 | fueling.gas（n_d_1e19 程序表）| 见 §4.4（密度程序→S_D）| n_dd_read（0-D 参考）保留 |
| 加料-弹丸 | fueling.pellet（t0=350/t1=400 s、8 Hz、33 mm³）| 事件源（§4.5）| pellet_calc 的 0-D memo 保留 |

**防双计铁律**：tp1d 的能量/密度方程只吃 tp1d 自己的 SourceSet；dmod 侧的
pow_emo/nbi_calc/pellet_calc 继续运行仅供 0-D 诊断、控制器与 T1 对拍。账本
（ledger.py）以 tp1d 侧为唯一物理账（M2 已定的同源原则）。

### 4.4 密度真实演化（W48 ④）

- **方程**：n_e、n_D、n_T 三行并入 5×5（或 5 变量框架扩为 n_e/n_D/n_T/T_e/T_i，
  求解器维度由 5 扩 7 或维持 5+密度子步，Coder 实现时按 §4.5 亚步结构定，
  规格只固定物理口径）：
  `dn_e/dt = S_e = S_D + S_T`（准中性 S_e 由 S_D、S_T 合成，sources.py F8 已定义
  particle_source_e()=S_D+S_T）。
- **S_D（加料）**：gas provider = 程序跟踪：对 fueling.gas 的 n_d(t) 程序做
  体积平均目标 n̄(t)，S_D_gas = dn̄/dt（>0 时）按 profile 形状（默认与 pd0 同形）
  沉积，保证积分平均严格跟随程序表；pellet provider = 事件沉积（§4.5）。
  反馈修正（实际 vs 程序偏差的 PID）**不在 M3**——M3 验证阶段先跑前馈，
  与 legacy 编程密度的对照即看两者轨迹差（T3 宽松带覆盖）。
- **S_T（消耗）**：alpha provider 的粒子消耗项（每步 dn_T/dt 汇项）与 pellet 的
  D/T 供给自洽；NBI 束离子沉积对 n_D 的贡献经 nij 回流进入（M3 按 0-D 均摊，
  剖面级回流 M4）。
- **准中性**：n_e = n_D + n_T（杂质冻结、zeff 由 COMMON 表给）；单位换算用
  read_view 既有 _DENS_SI（1e19），**禁用 1e20 混用**（单位事故史，diag_units.py
  回归项）。
- **控制器 0-D 参考**：c_imas2.pd0_p/pt0_p（vic_dens_dt 用）保持 dmod 程序值
  不变；tp1d 演化的是 1-D 剖面，两者在 dopp 0-D 积分处汇合（T3 检查点）。

### 4.5 弹丸亚步与事件切分（W48 ④ 的 F7 落地）

- 事件时刻 `t_ev = t0 + k/f_pel`（k=0,1,…，t_ev<t1）；控制器 dt（tay=2 ms）
  覆盖多弹丸时按弹丸数切分。
- TransportStage 内：`assemble(configs, view, t_s, dt_s=sub_dt)`——F7 的 dt_s
  亚步窗语义落地：弹丸 provider 在 `[t, t+sub_dt]` 内积分 N_ablated（NGS 模型
  已验收），沉积按 providers/pellet.py 形状（rho_dep=0.6869 锚点）入 S_D。
- 亚步推进：solver.advance 逐亚步，每亚步一次 assemble（波形源在亚步内取
  分段线性中值，与 M2 一致）；亚步数上限建议 8（8 Hz 弹丸 + 2 ms 步最多 1 发/步，
  上限为安全网）。
- 弹丸之外的事件（NBI/EC 波形折点）**不切亚步**——分段线性波形按步内中值
  处理即可，M2 已验证（T1 前 10 步 ≤0.31%/步 的折点行为在带内）。

### 4.6 sawtooth 事件钩子（W48 ⑦）

事件源两类（K4），tp1d 侧统一处理：
1. **计划式**（li_d：ntay==halo2e.li_drop 置 n_dif=1）→ tpl_cal n_dif=1 分支
   完成 q 平台化+螺旋度守恒重标+dm0 重建；
2. **物理式**（q_min≤0.97 → zyb，m10_equil2.py:1460）。

tp1d 钩子（TransportStage.step 内，read_geom 之后）：
- **检测**：`event = (n_dif_flag==1) or (|Δq0|>ε_q or |Δdm0_axis|>ε_ψ)`；ε 建议
  q0 相对 5%、dm0 轴 2%。n_dif 标志经 stage 读 dmod 状态（halo2e.n_dif 只在本步
  有效，读到即记 event）。
- **几何重建**：read_geom 已给新 q/psi/dm0 → EqGeom.from_raw 重建（§3.3）。
- **剖面重映射**：对 (n_e,n_D,n_T,T_e,T_i,zeff) 做保守重映射到新 rho 网格
  （分片线性插值 + 体积积分守恒修正）；`sawtooth.mix: none`（默认，dmod 忠实：
  不混匀）｜`flatten`（可选：ρ<ρ_mix 内按 cde/sawtooth.flatten 体积平均混匀
  Te/ne——物理档开关，M3 验收不跑）。
- **事件记录**：账本/诊断行「sawtooth event @t=…, mode=…, rho_mix=…」，
  T4 判据用（q0 事件后 ≥N 步不回落）。

### 4.7 500–1000 步 smoke 规程（W48 ⑥）

| 项 | 值 |
|---|---|
| 窗口 W1（C 相爬坡）| 88.5–90.5 s（1000 步 × 2 ms：NBI 33 MW 爬坡尾 + EC 20 MW 起点，极限环敏感区）|
| 窗口 W2（D 相弹丸）| 395.0–397.0 s（1000 步：8 Hz 弹丸窗口内，测亚步与密度响应）|
| 启动 | 全放电跑至窗口起点 checkpoint（run_full_discharge.py ckpt_ms 参数）→ resume_pkl 续跑；或直接短窗冷启动（Tester 定）|
| 判据 | ① 无 NaN/∞/负密度；② W_e/W_i 守恒残差 <1%（§13A 口径）；③ 慢漂移：W_e 线性拟合斜率 |dW_e/dt| < 0.5%/100 步；④ 极限环：Te_ax 相邻极值差 <2%（W32 旧线振荡 17 keV 的教训）；⑤ 若有锯齿事件：事件后 q0>0.95 且 ≥50 步不回落；⑥ dt 减半重试次数统计 <5%/步 |

---

## 5. nkuai 集成（T2 补执行 + 同步链路）

### 5.1 T2 numba parity 补执行（M3 必做，否则 gate 2 不签字）

| # | 项 | 命令/脚本 | 判据 |
|---|---|---|---|
| 1 | 系数 parity（tp1d numpy vs dmod numba _enit_nb）| scripts/_test_tp1d_coeff.py（nkuai，numba 可用）| 相对 <1e-9（T2 口径；enit 补 BGB 后与 numba k_bohm=1 同模型，§16.2）|
| 2 | 单步能量 parity（tp1d solver vs legacy_dmod/_energy_nb numba 原版）| scripts/_test_m2_solver.py（nkuai 复跑）| 相对 <1e-9（T2 口径）|
| 3 | M3 参考 dump：legacy 全放电三窗口逐步轨迹 | 新脚本 scripts/dump_m3_reference.py（模式仿 dump_m2_reference.py：每步 dump te0/tq0/pne/qe0/qq0/dxe/dxq/del/q/dm0/Ip/q95/锯齿事件）| 生成 runs/m3_ref/*.npz |
| 4 | tp1d 全放电（或窗口）跑 + 对照报告 | tools/run_full_discharge.py + 新 tools/m3_compare.py（读 ref dump vs tp1d 轨迹，出 §6 T3/T4 表）| 全列带 |

### 5.2 同步链路（docs/run_on_nkuai.md 既定流程，M3 沿用）

**关键事实：nkuai 无法访问 github（443/22 全断，已实测）→ 不走 git pull。**
链路 = 本地 git 版本备份 + tar/scp 同步 + 结果 scp 回传：

```
# 1. 本地（Windows，Coder）
git add -A && git commit && git push origin main      # 版本备份
tar --exclude=.git --exclude=__pycache__ --exclude=runs --exclude=.pydeps \
    -czf /tmp/cedes-sync.tar.gz -C cedes .
scp -P 30000 /tmp/cedes-sync.tar.gz nkuai@10.137.151.35:/tmp/
# 2. nkuai（Tester）
cd /home/nkuai/data/workarea/cedes-iter-ecrh-15s
tar xzf /tmp/cedes-sync.tar.gz                        # 保留 .pydeps 与 runs
export PY=/home/nkuai/data/workarea/cedes-iter-parity-f6d4/.venv/bin/python
export ROOT=/home/nkuai/data/workarea/cedes-iter-ecrh-15s
export PYTHONPATH="$ROOT:$ROOT/.pydeps"
$PY scripts/_test_tp1d_coeff.py                       # T2-1
$PY scripts/_test_m2_solver.py                        # T2-2
$PY scripts/dump_m3_reference.py …                    # T2-3
$PY tools/run_full_discharge.py runs/m3_w1 90500000 … # T2-4（窗口/全放电）
# 3. 结果回传（Tester）
scp -P 30000 -r nkuai@10.137.151.35:$ROOT/runs/m3_* C:\Users\mengwq\.dsh\bot\workspace\cedes\runs\
# 4. 本地复算/评审（Architect/Coder/Physicist 各自跑 numpy-only 离线复算与报告）
```

**同步纪律**：① 一次同步一个工作项（M3a/M3b/M3c 各自打包），避免半成品混入；
② 同步包不含 runs（67 MB 存点两边各持）；③ nkuai 侧每次同步前备份当次 runs；
④ 回传结果统一命名 runs/m3_{w1|w2|full}_{date}/，对照表随结果 commit。

### 5.3 nkuai 环境速查（run_on_nkuai.md 已核查 2026-12-18）

- SSH：`ssh -p 30000 nkuai@10.137.151.35`（免密 key）
- Python：3.12.3 @ `/home/nkuai/data/workarea/cedes-iter-parity-f6d4/.venv/bin/python`
- 工作树：`/home/nkuai/data/workarea/cedes-iter-ecrh-15s`（无 .git）
- 依赖：`$ROOT/.pydeps`（numba/jax 齐）；补装 `$PY -m pip install <pkg>`

---

## 6. 验收门槛（M3 T 系列 + 三关 gate）

### 6.1 T 系列

| 编号 | 判据 | 来源 |
|---|---|---|
| **M3-T1 耦合面 parity** | 每步 handoff 对拍 legacy：dfm8.sigk/dfm8.ajb 相对差 <1e-9（同式位级）；dfm9.aj0 vs (c_ech4.aj0_ech2+c_ener12.aj_cd 组合) 相对 <1e-6（归一法微差允许）；en9.qe0/qq0 写回 vs enit 同式 <1e-9 | T2 口径延伸 |
| **M3-T2 完成性** | 0–520 s 全放电跑通（或 ≥3 窗口拼段），无 NaN/负密度/奇异；守恒：W_e/W_i 残差 <1%、P 各通道 §13A 口径；能量残差 <1%（含 i=49 边界传导入账，W48 T6 修订）| m2_solver_spec §13/§13A |
| **M3-T3 全放电对照（宽松带）** | vs legacy_dmod 全放电（已知其 1-D 相为 0-D 能量+编程密度退化基线，W42 修复后状态）：① 芯部 Te_ax/Ti_ax 与 W_e/W_i 轨迹形状一致，带 ±30%；② Ip 轨迹在控制器带内（±5%）、q95 ±10%；③ C 相 L-H 过渡时间差 ≤±2 s；④ 弹丸窗口 ΔW_e 响应 ±10%；⑤ M2 窗口（75–75.2 s 冻结档回归）沿用 §13A 严格带（T1≤5%/T2≤10%/T3≤15-20%，σ 比豁免同 §13A）。**W61 口径（m2_solver_spec §16.5）**：enit 补 BGB 后与参考同模型 → §13A 单列 1（χ_i 结构差异）解除、Ti 通道升 T2 档；残留差异（对流项补齐前暂记、fe/fq、界面权重）按 §16.6 逐条归因后 gate | W48 gate 3 口径 + §13A + §16.5 |
| **M3-T4 长稳 smoke** | §4.7 六条判据全过（500–1000 步 ×2 窗口）| W48 ⑥ |
| **M3-T5 电流耦合物理合理性** | handoff 生效后（ntay≥4 自举通道开）：q/σ 反馈链无振荡（q0 轨迹相对 legacy 的差在 ±10% 且无高频分量）；锯齿事件后恢复判据（§4.7 ⑤）；Physicist 复核签字 | 物理口径（非数值 parity）|
| **M3-T6 numba parity** | §5.1 四项全过（T2 补执行，gate 2 前提）| W47 遗留 |

### 6.2 三关 gate

- **gate 1（Architect）**：本规格实现评审——接口符合性（§3 通道映射/时序/单位）、
  步序替换无遗漏（§4.2 对照表逐行）、防双计（§4.3）、事件钩子完整性（§4.6）。
- **gate 2（Tester，nkuai）**：T2/T6 四项 parity + T2 完成性 + T4 smoke 复跑签字。
- **gate 3（Physicist）**：T3 对照带 + T5 物理合理性 + W48 盯点 8 项复核（§7）。

---

## 7. Physicist W48 盯点 8 项落地（逐项决策）

| # | 盯点 | M3 决策 | 落地/验证 |
|---|---|---|---|
| ① | eee bug（m7_nbi.py:170）两线到位 | dmod 侧 W42 已修；tp1d 侧 providers/nbi.py:46 不碰 eee（已核）。**M3 加回归**：_test_nbi.py/_test_nbi_adapter.py 增断言「束能量按 eV 直用、无 1e-3 缩」+ 全放电 NBI 窗 P_nbi 守恒（legacy 参照 26.6 MW）| T1/T3 |
| ② | χ_i 档位定夺 | **拍板（W61 修订）：M3 唯一档 = enit 档 + k_bohm=1 BGB 分支补齐**——enit_nb 档只实现 k_bohm=0 路径（χ_i 低估 ~1280×），Physicist W61 裁定弃用（代码保留供排查）；enit 补 BGB 后与 dmod 参考（k_bohm=1）**同模型**，T3 对照成立且更优，qce 口径 1.0×。修复依据 docs/m2_solver_spec.md §16（16.1 根因 / 16.2 P0 修复 / 16.4 连带项 / 16.5 去留 / 16.6 验收）。物理档（新经典单列）以 providers 配置预留（chi_i_model: enit \| neo），**不进 M3 验收基线**，M4 物理标定时启用。生产默认不得为 2·χ_e（W36 ① 伪影候选；enit_nb 的 dxq=2·dxe 覆写随弃用退出）| gate 3 复核（§16.6 A–E 补验） |
| ③ | alpha 按 dmod sal 相对 [−2%,+10%] | 采纳：M3-T3 增「alpha 窗口积分（providers/alpha vs en17.sal 的 3.5e6×sal 积分）」带 [−2%,+10%]（W41 先例同带）| T3 列带 |
| ④ | 密度真实演化 S_e=S_D+S_T | §4.4/§4.5 全落地：准中性、gas 程序跟踪、pellet 事件亚步（F7 dt_s）、单位换算铁律 | T2/T3/T4 |
| ⑤ | 边界通量入账本制度化 | ledger 增「boundary_cond」行（i=49 传导 → P_cond），每步 write_diag 落账；T6 判据含边界通量（W48 已修订口径）；M4 壁辐射沿用同一行 | T2 守恒行 |
| ⑥ | 500+ 步 smoke | §4.7 双窗口 1000 步规程 | T4 |
| ⑦ | sawtooth 钩子 | §4.6：li_d+zyb 双触发检测、几何重建、保守重映射、mix 选项（默认 none）| T4/T5 |
| ⑧ | qce 口径、qpr/line 不入方程 | M3 唯一档 enit：qce 口径 **1.0×**（W61 随 enit_nb 弃用，§13A 单列 3 新口径）；qpr/line merge=False 账本-only；**M4 辐射统一接口预留**：radiation.py provider 已就位，M4 把 merge 改 true 即进方程，本次不动 | gate 3 复核 |

> **已知模型差异（W67，2026-12-18，§16.7）**：χ_BGB 标定放大 **F=20**（coefficients.py `CHI_BGB_SCALE`，hb/hg 同乘保留 √T/T^1.5 标度与 q² 结构）——DINA 参考常数 χ_BGB(15keV)≈5e-3 m²/s 弱 ~2 个量级（33MW NBI+α 平顶平衡需 ~0.5–1 m²/s），F 以 Ti*∈[12,25]keV 定标（实测 F=20 → Ti*=13.6keV、Te*=22.4keV @t=88.5s）。与 W41 alpha [−2%,+10%] 同性质，**不进 T3 参考对齐带**。fail-fast：k_bohm==1 且 dfmax None → raise。

---

## 8. 与架构 v2.0 的差异勘误（记录在案）

1. §5.2/§8 「M3 集成点 = free_step 输运块」→ **更正为 equil2 步序**（K1）；
   0-D 相 free_step 块不动。
2. §5.2 「difmf3 耦合」在 dmod 线实际为 **tpl_cal/DIFMF_1**（K2）；cde/difmf3.py
   不参与 dmod 线运行时序，仅作未来等价性参照。
3. §5.2 「aj0=aj0_ech+aj_cd（cde/difmf3.py:357）通道」在 dmod 线现状为
   **dfm9.aj0 无写方、DIFMF_1 内 kuv=0 不用**（K3）——M3 的 handoff 写入为
   契约完整性 + cde 线预留，dmod 线效应不进验收。
4. 架构 §8 「M3 后期可选 σ↔ψ Picard」→ 落地为 coupling.picard_every 开关（§3.4），
   默认 0。
5. 新增发现：1-D 相 sigk/ajb 冻结（K3）属 dmod 线缺陷，M3 的 write_handoff 每步
   写回即修复；此修复对 legacy 对照的 T3 宽松带是预期内差异源之一（记入对照报告）。

---

## 9. 交付物与分工

| 编号 | 交付 | 内容 | 责任 |
|---|---|---|---|
| M3a | stage 落地 | read_geom/write_handoff/write_profiles/write_diag/suggest_dt 实现 + 单位换算单测（diag_units.py 扩展）+ T1 对拍脚本 | Coder |
| M3b | equil2 接管 | §4.2 步序替换（dens_prog_dt/energy 移除、TransportStage 接入）、密度演化+弹丸亚步、sawtooth 钩子、coupling/sawtooth 配置键 | Coder |
| M3c | nkuai 验证 | dump_m3_reference.py + m3_compare.py + 双窗口 smoke + 全放电跑 + T2/T6 parity 执行 + 结果回传 | Tester |
| M3r | 评审 | gate 1（本规格实现符合性）→ gate 2（Tester 签字）→ gate 3（Physicist T3/T5 + 盯点 8 项） | Architect/Tester/Physicist |

**顺序**：M3a（本地，numpy-only 全测）→ M3b（本地 smoke 500 步）→ M3c（nkuai）。
每件工作完成即回传 gate 1 检查点。

## 10. 风险与缓解

| 风险 | 缓解 |
|---|---|
| gra2/q/psi 活平衡真值来源不明确（K3 遗留）| read_geom 实现时与 Coder/Tester 对拍 ptoke1 输出；缺省开关+断言先跑，gate 3 复核 |
| 锯齿事件后剖面重映射数值振荡 | 保守重映射 + 事件后 10 步固定 dt=1 ms（sub_dt）；T4 判据 ⑤ 兜底 |
| 密度演化与控制器 0-D 参考（vic_dens_dt）脱节 → 控制器发散 | 0-D 参考保持程序值不动；dopp 0-D 积分继续由 dmod 侧走；T3 检查 Ip 带 |
| 520 s 全放电时长/存点压力（nkuai）| 分窗口跑（W1/W2 + 端点检查点 resume）；全放电仅最终回归一次 |
| nkuai 同步半成品混入 | §5.2 同步纪律：单工作项打包、runs 不回传混装 |
| T3 对照受 legacy 1-D 相退化影响过大（0-D 能量 vs 1.5D）| 对照口径已在 §6.1 声明为「宽松带+形状一致」；严格数值对照锚在 M2 冻结档窗口（§13A）|

---

## 附录 A：关键数组/常数速查

- dfm8.sigk 归一电导（|sigk|≤1e-3 → 1/zeff 兜底在 difmf_1 内）；dfm8.ajb Sauter 自举
  （difmf_1 内 ajb[2]=0.5·ajb[3] 轴修正）；dfm9.aj0 归一约定 Σaj0·spo·ha=kA。
- dfm1.sig0：difmf_1 的参考电导归一（sig0_new=9/(4π·sig0)·1e4），dmod py 无逐步写方，
  M3 不写（待查来源，附录 K3）。
- halo2e.n_dif/nmix：锯齿触发/混合半径；li_drop 计划式触发步（ntay==li_drop）。
- 几何：bt0（kG，B0=bt0×0.1 T）；eu（cm，小半径）；rmag（cm，大半径）；
  tt（ms）；tay（ms）；tt_kavin_c=3500 ms 分相点；tay_c 切相步长。
- 电流：c_ech4.aj0_ech2（ECCD 剖面）、c_ener12.aj_cd（NBCD 剖面，kA 归一）、
  c_ech3.tpl_ech2（ECCD kA 积分）、c_ech1.tpl_ech1=eff_cd·c_e2·1e-3（kA）。
- 源项：c_ech8.p_e2[0]（EC MW，ech_power_calc 逐步刷新）；en16e.qbeam（W/cm³）；
  en9.qe0/qq0（dmod 单位源总和，M3 由 write_profiles 回写）。

---

## 11. 密度演化启用规格（W84 · 2026-12-18 · W82 裁定 (c) 落地）

> **背景**：75→100 s 是密度爬升段，但 config `transport.density.model: programmed`
> 使 evolve_density=False、密度冻结在 resume 值——这是探针伪影，不是真平顶。
> W82 裁定：(c) 单独不够（F=300 下 75–96.5 s 段会先失控到 ~100 keV），
> **必须与 χ_eff ∝ 1/n 刚度闭合（系数层，Coder 并行实现）同测**。本规格只出
> 密度演化接线 + 核读结论；χ_eff 实现口径以 m2_solver_spec §16.7c 为准。

### 11.1 核读结论 A：dmod 侧密度编程路径（任务 1）

1-D 相每步密度链（全在 m10_equil2.py 步序内）：

| 环节 | 代码 | 作用 |
|---|---|---|
| `n_dd_read` | m7_inputs.py:361-379（调用点 m10_equil2.py:1284/1396） | `c_nd_c3` 表（t 秒 ×1000→ms；值 = **D 密度 1e19**）→ `c_imas2.pd0_p`；`c_break1.n_d_s = pd0_p×0.1`（1e20） |
| `den_read_t` | m10_equil2.py:167-179（调用点 :1283/1395） | `c_dens_c8` 表（t 秒→ms）→ `c_imas2.pt0_p`（**T 密度 1e19**） |
| `dens_prog_dt` | m10_equil2.py:244-265（kcchp=1） | `al1_d=pd0_p/⟨pd0⟩`、`al1_t=pt0_p/⟨pt0⟩` 逐格缩放 pd0/pt0、pne=pd0+pt0 |
| `vic_dens_dt` | m10_equil2.py:294-346 | 仅 E 相 ramp-down（tt>tt_dw≈413 s）改写 pd0_p/pt0_p；75–100 s 无活动 |

**关键事实**：dmod 的密度演化 = `dens_prog_dt` **每步瞬时跟踪程序值（等效 τ=0）**。
M3b 已从步序移除 dens_prog_dt（本 spec §4.2 行 #4），n_dd_read/den_read_t 保留
（供控制器 0-D 参考 + 账本「编程密度跟踪」行 n_d_s vs pd0_p×0.1）。

**程序波形（1e19 m⁻³）**：
- D（config `fueling.gas.n_d_1e19`，apply_gas m7_pellet.py:108-128 写 c_nd_c3；
  run_15s_ecrh.py:320 resume 后重写）：2.395@75 s → 2.5@78.5–88.5 → 5.0@96.5 →
  平顶 5.0 至 403.5 s。
- T（`c_dens_c8`，dens.dat 原生，smoke 与全放电同表）：2.0@75.005–85.005 →
  4.5@95.005 → 5.0@105.005 → 5.05@115 s+。
- **程序 ne(t)=n_d+n_t**：≈4.40e19@75 s → ≈9.75e19@100 s → 1.00e20@105 s →
  1.005e20@115 s+ 平顶。**75→100 s 密度爬升 ×2.2，不是平顶**。

**resume 存点实测（state_t75000.pkl，source_ledger 离线读）**：pd0_p=pt0_p=2.0
（smoke 程序值）、体积平均 ne=**3.99e19**（50/50，d_D=0.501）、V_tot=6.777e8 m³、
轴值 pne[0]=4.34（M2 附录 A 的 4.34 是轴值非平均）。程序 75 s 处 4.40e19 →
resume 偏移 **−9%**（smoke 存点程序 2.0+2.0 vs 全放电程序 2.395+2.0）。

### 11.2 核读结论 B：tp1d 侧现状与缺口（任务 2）

**已就位的链路**（config 一改即可动）：
- `stage.step()`（stage.py:513-566）每亚步 `advance(evolve_density=self.evolve_density())`；
- accessor（stage.py:413-432）：`evolve_density()` 读 `transport.density.model=="evolve"`（默认 programmed）；
  `pellet_events()` 读 `transport.density.pellets=="events"`（默认 off）；
- `solver._density_substep`（solver.py:308-324）：显式 `nd+=dt·S_D`、`nt+=dt·S_T`、
  `ne=nd+nt`、地板 1e17；advance 能量收敛后 recompute(te2,ti2) 取 ss.S_D/S_T 做一次显式子步（solver.py:480）；
- 对流项（W62，solver.py:327-354）：evolve_density=True 时 (5/2)TΓ（源积分 lag）进 pe/pi。

**源侧缺口（必须补，否则单开 evolve_density 到不了 1e20）**：
- gas provider（providers/gas.py）现状：只跟**斜率**（`_program_slope`，dt_s>0 前向差分）
  且**只注入 D**：`S_D=V_total·dn̄_d/dt·shape`，仅 dn/dt>0 时非零；**无 T 源、无值跟踪**。
- 后果量化（斜率跟随保留 −9% 初始偏移、nt 冻结）：nd@96.5s ≈ 2.0+(5.0−2.395)=4.605、
  nt=2.0 → **ne@100s ≈ 6.6e19，差 34% 到不了 1e20**。dmod 参考则随程序精确爬坡
  （dens_prog_dt τ=0 跟踪）到 1.0e20@105 s。

### 11.3 规格：启用方案（任务 3）

**Config 改动（configs/iter_15MA_full_discharge.yaml）**：
1. `transport.density.model: evolve`（:100-101，唯一强制改动）；
2. `fueling.gas` 增 **`n_t_1e19`**（可选键，缺省 = 不注入 T、向后兼容）。全放电 yaml
   按 c_dens_c8（dens.dat）补 T 程序（1e19）：
   `[0.0,0.0,0.0,0.5669,2.0,2.0,4.5,5.0,5.05,5.05,5.05] @ [0,1.5,3.5,15,75.005,85.005,95.005,105.005,115,580,6100] s`；
3. 增 **`transport.density.track_tau_s: 1.0`**（新键；>0 启用程序值跟踪，0 = 纯斜率跟随）；
4. 建议同设 `transport.density.pellets: events`（350–400 s 窗口，75–100 s 无事件 → no-op，为后续窗口就位）。

**gas provider 改动（Coder）**：
- a) **S_T 通道**：n_t_1e19 存在时按同式 `S_T=V_total·dn̄_t/dt·shape_T`（shape_T=nt/N_T），
  斜率与跟踪逻辑与 D 完全对称；
- b) **值跟踪**：track_tau_s>0 时 `S_D += (n̄_d,prog − ⟨n_d⟩)·V_total·shape_D/τ_track`（S_T 同）。
  稳定性：τ=1 s、dt=2 ms → dt/τ=2e-3，显式子步余量充足；−9% 初始偏移约 5–10 s 闭合。
  跟踪项可为负 → 479–520 s 下坡段自然成为粒子汇，顺带修复 M3b 已知缺口「无汇」（E 相收益，非本窗口验收项）；
- c) **单位铁律**：程序值 1e19 → ×1e19 转 m⁻³（W79 1000× 教训；现有 S_D 路径已对，
  S_T/跟踪项同步）；单测 `unit_gas` 扩展：`∫(S_D+S_T)dV == V_total·d(n̄_d+n̄_t)/dt`。

**χ_eff ∝ 1/n 配合接口（本规格对 Coder 并行件的接线约束）**：
- n_e 取 **live 演化密度**：write_profiles 每步把 st 回写 `S.en1.pne`（1e19）→ 下步
  `build_coeff_input(S)` → `CoeffInput.pne` → coefficients.py 乘
  `(1e20/max(n_e,1e19))`（实现式 = `10/max(pne,1.0)`），钳 ≥1e19（§16.7c 公式）。
- 一步滞后（2 ms）按设计接受（显式密度子步在能量求解之后，下步系数才见新 n）。
- **禁止**用 config 程序值或 checkpoint 冻结值代入 1/n 因子。

**防双计前置（W82 ②，启用前必做）**：验证跑启用 config EC 20 MW 前，config 设
`electron_deposition_power_MW: 0.0`（m10_equil2.py:163-164 置 emoe=0，屏蔽
emo.dat 53 MW 的 EC 分量），否则 53+20=73 MW 重演失控；emoq 残余离子份额由 Coder
核对清零或按 config EC 功率重算。

**验证项（Coder/Tester）**：① 确认全放电场景 `burn_scheduled()=False`
（scenario_time.hold_density_flattop 只压 smoke 变体，不得干预全放电 pd0_p/pt0_p）；
② NBI 加料项（78.5–88.5 s）：`S_D=beam_rate·d_D/V_total`（providers/nbi.py），
Δn_D~1.5e18 量级，照常计入账本、无需额外处理。

### 11.4 验收判据（任务 4）

**密度**（gate 2 数值口径）：
- ne(100 s) ∈ [0.90, 1.10]e20（程序外推 9.75e19）；ne(105 s) ∈ [0.95, 1.05]e20；
- 96.5–403.5 s 账本「编程密度跟踪」行（n_d_s vs pd0_p×0.1）偏差 ≤ ±5%；
- d_D 保持 ∈ [0.47, 0.53]（成分不漂移）。

**温度（与 χ_eff ∝ 1/n 同测，W82 ①–⑧ 正式口径，m2_solver_spec §16.7c）**：
- 75→100 s 全程 Te∈[10,50]keV（**不得出现 80 keV 级冲高**）；Ti 单调有界、
  dTi/dt≤5 keV/s；100 s 处 Ti∈[12,20]keV；低密度段（75–96.5 s）Ti∈[5,12]、
  Te∈[10,35]（记录值）；P_alpha 有界；clamp WARN<1%；Ti 账本闭合<1e-3；nkuai 复跑同口径。

**单测**：gas S_T/跟踪单位 parity；跟踪收敛合成测试（τ=1 s 下 10 s 内偏移闭合 ≥90%）。

**运行方式**：nkuai；resume `runs/ecrh-75-80/state_t75000.pkl`；75→100 s
（12500 步 × 2 ms）；W81 探针（W81_PROBE_OUT）保留可开关。

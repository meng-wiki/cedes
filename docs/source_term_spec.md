# CEDES 源项规格单（dmod 移植线 · transport v1）

版本：v1.6 · 作者：Physicist_Cedes · 日期：2026-12-17（v1.6 修订于 2026-12-18，见修订记录）
适用对象：Coder_Cedes（直接照此实现）、Tester_Cedes（据此建验收基准）
上游契约：`cedes/docs/transport_module_roadmap.md`（Architect_Cedes v1.0）
参数来源：`cedes/docs/iter_15ma_case_params.md`（Scholar_Cedes）
公式来源：`C:\Users\mengwq\.dsh\bot\workspace\cronos_notes.txt`（以下称 **CN**，行号即该文件行号）、DINA 移植代码（`cedes/cedes/dmod/*.py`，行号为当前文件行号）

> **修订记录 v1.1（2026-12-18，W16 裁决）**：§1.1b 的 f_i 锚点原写 ≈0.5，属规格错误——按本单自身公式（Stix 1972，与 DINA enit_kav 移植一致），1 MeV 束在平顶 DT（Te(0)=14.8 keV、d_D=d_T=0.5）下 f_i(0)=0.41（单能）/ 0.45（含谱）。0.5 对应 ~500 keV 束或 Te≈21 keV，不在本算例参数区；文献"芯部各半"是 PENCIL/JINTRAC 全沉积代码结果。§1.5 原验收区间 [0.45,0.55] 相应撤销（见 §1.5 新表）。Coder 代码公式无误（自测 0.3484 是默认参数 d_D=1 的正确结果），需改的是燃料组分默认参数（§1.2 新增行）。

> **修订记录 v1.2（2026-12-18，W21 单位修正）**：§3.2 ECCD 效率单位笔误——η=25.5 是全局效率 **[kA/MW]**，不是 [A/W]（25.5 kA/MW × 20 MW = 510 kA = 0.51 MA）。连带修正 c_e2 写入值：c_e2 单位是 **A（每发射器总电流）**，config 写 **c_e2 = η·P_EC·1e3 = 5.1e5 A**，不是 η 本身（代码链 tpl_ech1 = eff_cd·c_e2·1e-3 = 510 kA = 0.51 MA，m7_inputs.py:273，账本 §3.5 不变且自洽）。另修正 §3.2:212 num_ech 说明：pow_emo 硬编码 num_ech=9（m7_inputs.py:271），单发射器用 p_e2[1..8]=0 实现，勿改 num_ech。同步修正 §0.3/§3.1/§3.3 相关字段。

> **修订记录 v1.3（2026-12-18，W24 密度单位勘误）**：§0.1 单位表——**剖面密度（en1.pne/pd0/pt0/ph0 等）实为 1e19 m⁻³**（代码四处佐证：difmf3.py:40、dina_energy.py:7、dina_picard.py:130、m7_enit.py:23；m7_nbi.py:47 已同步改为 ×1e19），原写 1e20 属规格错误；**en_01 的 0D 密度（c_break1.n_d_s/n0_s 等）保持 1e20 m⁻³**（m7_zerod.py:11），换算链：into_impu den = n_d·10（1e20→1e19）、to_0d n_e_s = den·0.1（1e19→1e20）。§0.3 c_nd_c3.pn_d_t_c3 表值单位 1e20→**1e19 m⁻³（D 密度，n_d.dat 原单位；n_dd_read 内 ×0.1 转 en_01 的 1e20）**；§4.2 表头/说明同步。§7.1 qtor 公式注释 pg 单位修正（pg=pne，1e19 存储）。g_v/s_pel 等粒子源速率 1e20 s⁻¹ 无误、不改。§7.2 的 −qce 修正标注为已落地。

> **修订记录 v1.4（2026-12-18，W25 账本裁决）**：§1.5 NBI 积分分流比验收区间**维持 [0.34, 0.42] 不变**（平顶 DT 正式档），**不放宽下限**——d_D=1 类燃料组分配置错误恰落 ≈0.33，放宽即失去检出能力。本机复跑 scripts/validate_nbi.py 裁决：① 基线存点（t=75s ECRH 爬升段：ne=4.34e19、Te 峰值剖面、穿透 20%）分流比实测 0.2696，由存点状态完全决定、无固定期望值 → **基线分流比降级为诊断项（不入 gate，0.20/0.60 警戒仅打印）**；② 原"平顶密度对照"只换密度、沿用爬升段 Te 剖面形状，实测 0.3305 仍误报 → **正式档必须在完整平顶条件下评估：ne=1e20 + 平顶 Te 剖面（canonical：Te(ρ)=14.8·(1−ρ²)^0.56 keV，体积平均 9.5 keV 与平顶目标自洽）**，此时 ≈0.40（与 Tester W18 同结论）→ PASS。scripts/validate_nbi.py 同步：基线分流比降级诊断、平顶对照改用平顶 Te 剖面并成为唯一分流比 gate。

> **修订记录 v1.5（2026-12-18，W29 全局密度单位审计）**：§0.3 `c_break7.g_v_s` 单位修正 1e20 s⁻¹ → **m³/s**（气阀流量；源项 g_v·pn_prog 才是 1e20 s⁻¹，m7_zerod.py:394-415）；新增 `c_imas2.pd0_p / pt0_p` 行——**1e19 m⁻³ 表原单位**（n_d.dat/dens.dat，×0.1 才是 1e20；source_ledger.py:302,328 用法佐证）；§0.1 0D 密度行补该例外。其余审计点与约定一致（详见 W29 交付清单）。

> **修订记录 v1.6（2026-12-18，W38/W41 温度单位勘误）**：§0.1 温度行——dmod **剖面温度 te0/tq0（en2 等）实为 eV**，原写 keV 属规格错误。三重佐证：_enit_nb.py:86 `te_k=te0·1e-3`（zrad 表用 keV）、alpha sech 拟合 `exp(−200/Tqi^⅓)` 仅 eV 下非零、M2 存点边值 te0[49]=tq0[49]=100.0 eV（轴 te0[0]=13061 eV）。连带修正：§1.1b 补 dmod 侧 eee 单位契约（eV、1e6；m7_nbi.py:170 现值 1e3 为 W41 已知 bug，修复=写 `cfg.energy_eV`）；§7.1 的 sech/qtor 输入单位标注由 keV 更正为 eV（m7_enit.py:227-228/:220 输入即存点剖面温度）。模块侧（nbi.py/eccd.py）内部 keV/SI 约定不变，接合层负责换算。

---

## 0. 共同约定（Coder 必读）

### 0.1 单位与归一

| 量 | dmod 内部单位 | 备注 |
|---|---|---|
| 剖面密度 ne/nd/nt/nh（en1.pne/pd0/pt0/ph0 等） | **1e19 m⁻³** | 例：n_e=1.0e20 m⁻³ 存 10.0；佐证：difmf3.py:40、dina_energy.py:7、dina_picard.py:130、m7_enit.py:23 |
| 0D 密度 n_d/n0/n_e（c_break1.n_d_s/n0_s 等，en_01 内部） | **1e20 m⁻³** | m7_zerod.py:11；换算：into_impu den=n_d·10（→1e19）、to_0d n_e_s=den·0.1（→1e20）。例外：c_imas2.pd0_p/pt0_p 是 1e19 表原单位（§0.3） |
| 剖面温度 te0/tq0（en2 等） | **eV** | W38/W41 确立：_enit_nb.py:86、sech 拟合、vic_t_edge 25 eV；M2 存点边值 te0[49]=100.0 eV。模块侧 nbi.py 自约定 keV（e=energy_eV/1e3），接合层换算 |
| 长度（a、R、ha、vi） | cm | vi = dV/dρ 相关 |
| 功率密度（qpe/qpq/qe0/qq0/qbeam/sb_ech1/qde0…） | **PNOR 归一：字段值 = W/cm³ ÷ 6.25e8** | PNOR = 6.25e8 W（enit_kav 常量） |
| 0D 功率（q_ech_s、p_oh） | W（q_ech_s）/ W·m⁻³（en_01 内 P_oh、P_ech） | en_01 中 P_ech = q_ech_s / V_p，V_p [m³] |
| 电流密度 aj0_ech / **aj_cd** | DINA 归一：Σ aj[i]·spo[i]·ha[i] = 总电流 **[kA]** | difmf3.py:22-24 注释明确 tokk 为 kA |
| 0D 粒子源速率（g_v·pn_prog、s_pel 等源项） | 1e20 s⁻¹ | 注意 g_v 字段本身是流量 m³/s（§0.3）；见 §4/§5 推导 |
| 时间 tt/tay | ms | |

新模块（nbi.py、pellet.py 等）内部一律 SI；接合层换算成上表单位（路线图决策 D4）。

### 0.2 ρ 网格与数组约定

- 1D 网格：`n = S.n_m.n`（DINA 磁面数，15MA 算例 41 节点，cde 扩散网格 s_rho 为磁面位置 ρ 数组）。
- 数组长度 n，Fortran 1-based 移植：**索引 1..n-1 为有效体元，n-1 为最外磁面，n 为边界点**（见 m7_enit.py 切片 `s = slice(1, n)`）。写入时同样只写 [1:n]。
- ρ = 归一化小半径（√(Φ/πB0) 约定，CN (1) 前后）。
- 接合层函数签名（路线图已定，照抄）：
  - `BeamConfig(power_W, energy_eV, R_tan, Z_tan, phi_tan, fractions E:E/2:E/3, species="D")`
  - `NBIDeposition(q_beam, q_b_e, q_b_i, j_b, shine_through_W)` → `deposit(cfg, psi_2d, R, Z, rho_1d, ne, te, ti, zeff) -> NBIDeposition`
  - `PelletConfig(r_p0_m, v_p_m_s, R_inj, Z_inj, phi, composition)` → `ablate(cfg, path_rho, ne, te, ti) -> Δn_e(ρ), Δn_i(ρ), Δp_e(ρ), Δp_i(ρ)`

### 0.3 状态字段速查（写入目标）

| COMMON 字段 | 语义 | 单位 | 写者 → 读者 |
|---|---|---|---|
| `en16e.qbeam` | 束功率密度剖面 | W/cm³÷6.25e8 | **NBI 模块（新增）** → enit_kav（m7_enit.py:250） |
| `en16.qpe / en16.qpq` | 束→电子 / 束→离子 功率密度 | 同上 | enit_kav → dopp_kav 账本 |
| `en27.nij` | 束项开关 | - | **config/驱动（新增写 1）** → enit_kav（:254） |
| `c_ener12.aj_cd` | 非感应电流密度（NBCD/ECCD 之外的预留通道） | Σaj·spo·ha = kA | **NBCD 模块（新增）** → difmf3.py:357 |
| `c_ech2.aj0_ech1/aj0_ech2` | ECCD 电流密度 | 同上 | ip_ech_1（m7_inputs.py:233） → difmf3.py:357 |
| `c_ech2.sb_ech1/sb_ech2` | ECH 功率密度 | W/cm³÷6.25e8 | pow_emo/_p_ech1 → enit_kav qde0 |
| `c_ech8.p_e2[k]` 等 | 9 发射器沉积参数表 | t[ms], p[W], z,r,dz,dr[cm] | **config 生成（替换 emo.dat）** → pow_emo |
| `c_ech14.c_e2[k]` | 每发射器 ECCD **总电流** | **A** | **config（写 η·P_EC·1e3）** → ip_ech_1（×eff_cd×1e-3 → tpl_ech1 [kA]） |
| `c_break5.q_ech_s` | ECH 0D 功率 | W | ech_calc 表读取 → en_01（m7_zerod.py:358-359） |
| `c_break1.n_d_s / n0_s` | 0D 等离子体密度 / 中性密度 | 1e20 m⁻³ | en_01 隐式解 → into_impu 铺剖面 |
| `c_break7.g_v_s` | 气阀流量 | **m³/s**（源项 = g_v·pn_prog → 1e20 s⁻¹） | en_01 密度反馈（m7_zerod.py:394-415） |
| `c_nd_c3.pn_d_t_c3` | 程序密度波形表（**D 密度**） | t[ms], **1e19 m⁻³**（n_d.dat 原单位） | **加料波形表（config 生成）** → n_dd_read（内 ×0.1 → en_01 的 1e20） |
| `c_imas2.pd0_p / pt0_p` | 编程密度标量（D / T） | **1e19 m⁻³**（n_d.dat/dens.dat 原单位，×0.1 才是 1e20） | n_dd_read/den_read_t → dens_prog_dt 标定 |
| `en14.qde0/qdq0` | ECH/aux → 电子 / 离子功率密度 | W/cm³÷6.25e8 | enit_kav 组装（:94-116） → dopp_kav 账本 |
| `en17.qae/qaq、en15.qnet` | α → 电子/离子、聚变功率密度 | 同上 | enit_kav（:227-232） |
| `en16.qtor、en21.qce` | 轫致、回旋辐射功率密度 | 同上 | enit_kav（:220, :222-223） |

### 0.4 代码插入点总图（dmod 线 free_step 顺序）

m9_driver.py:144-163 实际顺序（标签 63 之后）：

```
pre_energy (m7_inputs.py:423)          ← ECRH pow_emo / 时间表读取
3 × [en_01, en_01_min, into_impu, den_imp_bal, den_imp_0d, to_0d, en_loss]
                                       ← 0D 密度/温度隐式推进（m7_zerod.py）
into_imp_kav → dopp_00 → write_data_in_time_kav
【nbi_calc 插入点】  → enit_kav (:157)  ← 填 en16e.qbeam、写 aj_cd
dopp_kav (m7_dopp.py:248)              ← 能量平衡诊断/账本
time_step_00 → imp_time_step → neut_time_step
```

**【pellet_calc 插入点】** 在 3×en_01 循环**之前**（pre_energy 之后），保证弹丸源进入本步 en_01 的粒子平衡。NBI 的 0D 功率闭环用"上一步 enit_kav 的积分量"（见 §1.4），故 nbi_calc 的 0D 桥接量在 dopp_kav 之后存 memo、下一步 en_01 消费，无需插到循环前。

### 0.5 账本三规则（路线图 D5，Tester 的验收基准）

1. **功率账本**：对每个源项，Σ q·(2π·vi·ha)·dρ = 该通道注入功率（误差 < 1%，插值/网格不一致单独报告）。
2. **稳态残差**：平顶取 10s 窗口，dTe/dt、dTi/dt、dψ/dt 残差低于阈（P4 验收节给出数值）。
3. **对照**：与 CRONOS 公式手算对照（§8 表）、与 Eriksson 2024 文献值对照（iter_15ma_case_design.md §6）。

---

## 1. NBI 加热与慢化分流

### 1.1 物理模型与方程

**已拍板**：1MeV 单束线、参数化（不做双束 PENCIL）；NBCD 解析闭合（§2）。

**(a) 束线衰减（参数化单束线）**——CN (43) 的简化形式：

```
dI/dl = -n_e σ_eff I          （沿束线，I = 束功率密度）
σ_eff = 停堆截面（电离+电荷交换，1MeV D⁰ 在 ITER 等离子体中 ≈ 1.2e-20 m² 常数近似）
```

首版实现：几何衰减+密度积分解析（圆柱近似），输出归一化沉积分布 g(ρ)（∫g·dV = P_inj·(1 - f_st)）；**沉积包络**用高斯近似 g(ρ) ∝ exp(-((ρ-ρ_dep)/Δρ)²)，ρ_dep 由 R_tan/Z_tan 几何解析给出（ITER 1MeV R_tan=5.3m → ρ_dep≈0.0–0.2），Δρ 由 σ_eff·⟨n⟩·L 估出。这是"参数化"的物理含义：几何给 ρ_dep，截面给宽度，不做逐点 PENCIL 积分。

**(b) 慢化分流（Stix 1972）**——直接复用 enit_kav 已有实现（m7_enit.py:234-244），不新写：

```
u = 14.8·Te(ρ)·z1/eee，其中 z1 = (2d_D + 3d_T + d_H)/pot^(2/3)，eee = 束能（与 Te 同单位：模块侧 nbi.py 用 keV→eee=1000；dmod 侧 te0 存 eV→en19.eee 应为 1e6——m7_nbi.py:170 现值 1e3 是 W41 已知 bug，修复=写 cfg.energy_eV）
f_i(ρ) = u·(0.6 + 1/3·ln((1-√u+u)/(1+√u)²) + 1.1547·arctan((2-√u)/(√3·√u)))
```

与 CN (45)-(46) 同一物理（Qb,i = Pdep·fi，Qb,e = Pdep − Qb,i）。**验收锚点（v1.1 修正）**：1 MeV D⁰、平顶 DT（d_D=d_T=0.5、pot=2.5）、Te(0)=14.8 keV → z1 = 2.5/2.5^(2/3) = 1.357、u = 14.8·14.8·1.357/1000 = 0.297 → **f_i(0) = 0.41**；叠加 E:E/2:E/3 = 0.8:0.14:0.06 谱权重后 **⟨f_i(0)⟩ = 0.45**。文献"芯部 e/i 各半 / P_NB,i≈P_NB,e"（Singh PENCIL、Eriksson JINTRAC，Te≈14 keV）为全沉积代码结果，本解析公式芯部低约 0.05–0.10，属已记录模型偏差（§1.5 账本），**不回调公式凑文献**——公式必须与 DINA enit_kav 移植保持一致。

**(c) 分流后处理**：q_beam(ρ)（总沉积）→ qpe = (1−f_i)·q_beam、qpq = f_i·q_beam（enit_kav 已有消费端 m7_enit.py:250-252，不需要新写）。

### 1.2 输入参数（BeamConfig，数值来源见 iter_15ma_case_params.md）

| 参数 | 数值 | 单位 | 来源 |
|---|---|---|---|
| power_W（总） | 33e6（2×16.7e6 代表束线） | W | Singh 2017 / Eriksson 2024 基线 |
| energy_eV | 1.0e6（D⁰） | eV | 同左 |
| species | "D" | - | 同左 |
| d_D / d_T / d_H（等离子体燃料组分，Stix z1 输入） | 0.5 / 0.5 / 0.0（平顶 DT） | - | 平顶 50/50 DT；**config 必须显式给出——当前代码默认 d_D=1.0/d_T=0.0（纯 D 组分，会把 f_i 算低）** |
| R_tan | 5.3 | m | Singh 2017 |
| Z_tan | 0.4 | m | Singh 2017（HFS 上斜） |
| phi_tan | ±9e-3（用 +9mrad 单束线代表） | rad | Singh 2017 |
| fractions E:E/2:E/3 | 0.8 : 0.14 : 0.06（**首版分流按单能 1 MeV 实现，谱权重暂不生效**；启用后 ⟨f_i(0)⟩ 0.41 → 0.45） | - | ITER NBI 参考谱，可调 |
| σ_eff | 1.2e-20 | m² | 参数化常数（标定档） |
| shine_through 限值 | 平顶 < 3%（实测参考 0.05 MW/m²；硬限 0.3 MW/m²） | - | Singh/Eriksson |

### 1.3 输出量与写入字段

| 输出量 | 公式/定义 | 单位 | 写入字段 | 消费端 |
|---|---|---|---|---|
| q_beam(ρ) | g(ρ) = P_inj·(1−f_st)·G(ρ) 归一化 | W/cm³ ÷ 6.25e8 | `en16e.qbeam[1:n]` | enit_kav:250 |
| q_b_e / q_b_i | (1−f_i(ρ))·q_beam / f_i·q_beam | 同左 | 由 enit_kav 生成 en16.qpe/qpq，**不直写** | dopp_kav 账本 |
| j_b(ρ)（快离子电流密度） | 见 §2 NBCD | kA 归一 | `c_ener12.aj_cd[1:n]` | difmf3.py:357 |
| shine_through_W | P_inj·f_st | W | 模块返回值 → 日志/账本 | Tester |

### 1.4 实现要点与缺口（本规格单新发现，路线图未覆盖）

1. **开关**：enit_kav 中束项乘 `nij = int(S.en27.nij)`（m7_enit.py:254-257）。现状 nij=0。**必须**在 NBI 模块启用时（config 开关）于 m9_driver 循环前写 `S.en27.nij = 1`，否则 qpe/qpq 进不了 qe0/qq0。
2. **0D 能量闭环缺口（关键）**：当前 dmod 线的温度推进是 en_01 的 0D 隐式解（m7_zerod.py:439-447），其源项只有 `f1 = P_oh + P_ech + …`、`f2 = p_ch·T0 + …`——**NBI 功率未进入任何推进方程**（qpe/qpq 只被 dopp_kav 积分进账本与标度律，不反作用 Te/Ti）。必须新增 0D 桥接，与 ECH 的 q_ech_s 通道对称：
   - 在 dopp_kav 后取 `W_PE = wpe·PNOR`、`W_PQ = wpq·PNOR`（wpe/wpq 即 m7_dopp.py:352-353 的归一积分），存 `st.memo['nbi.wpe']/['nbi.wpq']`；
   - en_01 能量平衡处改为 `f1 = P_oh + P_ech + W_PE/V_p + …`、`f2 = p_ch·T0 + W_PQ/V_p + …`（V_p [m³]，m7_zerod.py:444-445 两行加两项）。滞后一步（上一步束功率驱动本步温度）与 DINA 0D 原结构一致，dt=2ms 下可接受。
3. **束→热功率自洽**：q_beam 依赖 ne(ρ)/Te(ρ)（衰减+分流），ne/Te 又由 0D 反馈——每步用当前剖面重算即可，无需内迭代（P1 验证后再决定是否 sub-cycle）。
4. 新模块文件 `cedes/heating/nbi.py`（模型）+ `cedes/dmod/m7_nbi.py`（接合层，m9_driver 注册 `nbi_calc`），接口签名照 §0.2。

### 1.5 账本

- ∫q_beam·dV = 33MW·(1−f_st)±1%；∫qpe·dV + ∫qpq·dV = 同值（f_i 只重分配）。
- **f_i 验收区间（v1.1 修正，撤销原 [0.45,0.55]；v1.4 终裁）**：局部锚点 f_i(ρ=0) ∈ [0.39, 0.42]，标称 0.41（单能 1 MeV、d_D=d_T=0.5、pot=2.5、Te(0)=14.8 keV）；积分分流比 ∫qpq·dV/∫qbeam·dV ∈ **[0.34, 0.42]（平顶正式档，不放宽）**，标称 ≈0.38（沉积权重平均，Te 随 ρ 下降故低于轴值）。**适用条件（v1.4 明确）**：必须在**完整平顶条件**下评估——ne=1e20 m⁻³ 且平顶 Te 剖面（canonical Te(ρ)=14.8·(1−ρ²)^0.56 keV，体积平均 9.5 keV）；只换密度不换 Te 剖面时实测 0.3305 会误报 FAIL。**基线存点分流比 = 诊断项、不入 gate**：爬升段存点（t=75s：ne=4.34e19、Te 峰值剖面、穿透 20%）实测 0.2696，由存点状态决定、无固定期望值；警戒 0.20/0.60 仅打印不判 FAIL。d_D=1 类组分配置错误（≈0.33）由平顶正式档抓取。若后续启用谱权重：锚点标称 0.45、积分 ∈ [0.39, 0.47]。对应 P_i,tot ≈ 12 MW（单能）/ ≈ 14 MW（含谱），P_e,tot ≈ 20 / ≈ 18 MW（f_st=3%）。
- 文献对照（偏差记录，不阻塞）：Singh/Eriksson 芯部 ≈1:1、总沉积电子 ≈2× 离子（f_i,tot ≈ 1/3）；本公式芯部低 0.05–0.10，总沉积量级一致。Tester 将此写入对照账本作已知模型偏差。
- 平顶加束 20s 后 dTi/dt>0 且 Ti(0) 趋向 14.8keV 标定（P1 验收）。

---

## 2. NBCD（解析闭合，首版）

### 2.1 模型与方程

**已拍板**：解析闭合，不追数值沉积精度。两层电流：

**(a) 裸快离子驱动电流**（写入 aj_cd 的量）：

```
I_NB = η_cd · P_abs        P_abs = 33MW·(1−f_st)
j_b(ρ) = I_NB · G_j(ρ)      G_j ∝ 高斯，中心 ρ_dep（=§1 的 ρ_dep），半宽 Δρ_j = max(Δρ, 0.15)
```

η_cd 为**裸驱动效率**，默认 **35 kA/MW**（Architect 推荐区间 30–40；ITER 1MeV 文献值域）。I_NB = 35·33 ≈ **1.16 MA**。

**(b) 总响应（回路放大）**：不显式建模。aj_cd 进入 difmf3 电流扩散后，自举与回路感应自然放大总非感应电流；**验收指标取总响应** I_NB,tot/Ip ≈ 20%（论文值，含放大），若 P2 验收达不到，调 η_cd 标定（保持物理接口不变）。

**(c) 回流修正（可选，首版关闭）**——CN (48)：j_NB = j_b,fast·(1 − (1−GZ)/Zeff)。GZ = 快离子有效电荷 ≈ 1，故修正因子 ≈ 1 − 1/Zeff。首版 η_cd 已隐含该效应，不重复扣除；在 spec 中留参 `f_back = 1.0`（Tester 敏感性可开 1−1/Zeff≈0.39 对比，不进入验收基线）。

### 2.2 输入参数

| 参数 | 数值 | 单位 | 来源 |
|---|---|---|---|
| η_cd | 35 | kA/MW | 路线图推荐 30–40 中值，标定档 |
| ρ_dep | 0.0–0.2（几何解出） | - | §1.2 |
| Δρ_j | max(Δρ, 0.15) | - | 参数化 |
| f_back | 1.0 | - | 首版关闭 CN (48) |

### 2.3 输出与写入

| 量 | 公式 | 单位 | 写入 | 消费端 |
|---|---|---|---|---|
| aj_cd(ρ) | j_b(ρ) 按 §0.1 归一：Σ aj_cd[i]·spo[i]·ha[i] = I_NB[kA] | kA 归一 | `c_ener12.aj_cd[1:n]` | difmf3.py:357（aj0 = aj0_ech + aj_cd） |

**写入方即 NBI 模块**（m7_nbi.py 的 nbi_calc 同一步完成，在 enit_kav 之前调用，见 §0.4）。注意 difmf3.py:825-838：aj_cd 若非 n 长则按 s_rho 插值——首版直接给 n 长数组，跳过插值路径。

### 2.4 账本

- Σ aj_cd·spo·ha = 1.16 MA（±0.5%）；difmf3 平顶收敛后 j_NI 总响应 ≈ 3 MA（≈20%Ip，验收带 ±1 MA，P2 放宽）。

---

## 3. ECRH 沉积 + ECCD

### 3.1 现状盘点（必须保留的已有通路）

| 通路 | 现状 | 处置 |
|---|---|---|
| 沉积剖面 | emo.dat 表（9 发射器）→ pow_emo1/`_p_ech1`（m7_inputs.py:181-230）→ sb_ech2 → enit_kav qde0（m7_enit.py:94-116） | **保留**，把表数据源换成 config 生成的 20MW/170GHz 参数 |
| 0D 功率 | c_ech_c2 表 → ech_calc → q_ech_s → en_01 P_ech（m7_zerod.py:358-359） | **保留**（这是 NBI 0D 桥接的模板） |
| ECCD | ip_ech_1（m7_inputs.py:233-254）已实现，但 `pow_emo.eff_cd` 恒 0 → tpl_ech1=0 → 提前返回 | **打通**：config 写 eff_cd=1 + c_e2=η·P_EC·1e3 [A] |

### 3.2 物理模型与方程

**(a) 沉积**——CN (55) 参数化单高斯（与 §1 同范式）：

```
P_k(ρ) = |P_launch,k| · G_k(ρ) / (aρ·∫G_k·V'dρ)，G_k = exp(-½·((ρ-ρ0k)/w_k)²)
```

20MW、170 GHz、O 模、2nd 谐波（B 窗 4.7–5.3 T，5.3T 在窗上沿）、赤道发射器、ρ_dep=0.1–0.3。首版 1 个等效发射器代替 9 个：**pow_emo 硬编码 num_ech=9（m7_inputs.py:271），勿改**，单发射器用 p_e2[1..8]=0 实现（Coder 已采用此方案），w = 0.05。P_inj = 20MW，反射/散射损失 3% 默认。

**(b) ECCD**——η 用 CN (56) 简化式（Lin-Liu 解析的 CRONOS 简化版）：

```
η_local(ρ) = 1/(2π·f_trap,corr) · (ne/1e20)·(5+Zeff)·(1+105/Te[keV])   [kA/MW]
j_EC(ρ) = P_k(ρ)·η_local(ρ)·f_ECCD,k（f_ECCD,k = ±1，共向）
```

平顶参考值：f_trap,corr=0.5、ne=1.0e20、Zeff=1.65、Te=9.5 → **η ≈ 25.5 kA/MW** → I_EC = 25.5 × 20 = **510 kA ≈ 0.51 MA**，与 ITER 基线一致。ip_ech_1 内部已按 tpl_ech1 归一（m7_inputs.py:248-254），**因此 c_e2 写入总电流 I_EC = η·P_EC·1e3 = 5.1e5 A（单位 A），不是 η 本身**（P_k 形状 × η_local 变化由归一吸收，误差 <10%，可接受）。

### 3.3 输入参数（config 生成，替换 emo.dat / c_ech_c2 表内容）

| 参数 | 数值 | 单位 | 写入 |
|---|---|---|---|
| P_launch | 20e6 | W | c_ech8.p_e2[0]（其余 8 发射器置 0 或删） |
| freq | 170 | GHz | 文档/账本（deposition 参数化不需要） |
| ρ_dep / w | 0.2 / 0.05 | - | 转 (r_e1,z_e1,dr_e1,dz_e1) 盒参数（c_ech8） |
| 波形 t | 按 iter_15ma_case_design.md §2 | ms | c_ech8/c_ech_c2 时间表 |
| eff_cd | 1 | - | `st.memo['pow_emo.eff_cd']`（config → m9_driver 注入，替代 m7_inputs.py:265 的默认 0） |
| c_e2[0]（= η·P_EC·1e3） | 5.1e5 | A | c_ech14.c_e2[0] |
| f_reflect | 0.03 | - | 账本 |

### 3.4 输出与写入

| 量 | 写入 | 消费端 |
|---|---|---|
| sb_ech1(ρ)（→sb_ech2） | `c_ech2.sb_ech1` | enit_kav → en14.qde0 |
| aj0_ech(ρ) | `c_ech2.aj0_ech1`（ip_ech_1 生成，不直写） | difmf3.py:357 |
| q_ech_s | `c_break5.q_ech_s`（ech_calc） | en_01 f1 |

### 3.5 账本

- ∫sb_ech2·dV = 19.4MW（20MW×97%）；∫aj0_ech·spo·ha = tpl_ech2 = I_EC = 0.51 MA（tpl_ech1 = eff_cd·c_e2·1e-3 = 1×5.1e5×1e-3 = 510 kA，与 c_e2=5.1e5 A 自洽，m7_inputs.py:273）。

---

## 4. 气喷加料（0D，已有通路）

### 4.1 现状与模型

密度推进 = en_01 0D 隐式（m7_zerod.py:266-447）：n_d、n0 二元隐式 + 中性电离耦合；程序参考密度 pn_prog ← n_dd_read 读 `c_nd_c3` 表（:233-246，注意 **n_d = 0.1×表值**）；密度反馈开启（k_dm0=1）时气阀 g_v 把 n_d 拉到 pn_prog（:408-412）。剖面由 into_impu 铺平（c_div7.den = n_d·10，:455-461）。

**即：现有架构中"气喷源项"的载体是程序密度波形本身**（pn_prog 表）+ g_v 阀反馈。规格：不新写方程，只换波形表。

### 4.2 输入波形（写入 c_nd_c3 表；**表值单位 1e19 m⁻³，D 密度**）

| 时段 | S_gas 等效加料率 | n_e 目标（1e20 m⁻³） | 来源 |
|---|---|---|---|
| 爬升 78.5–108.5s | 0.2 → 2.8e22 atoms/s 线性 | 0.5 → 1.0e20 线性（含 8s、5%/s 窗口） | Singh 2017 波形 |
| 平顶 108.5–403.5s | 1.3e22 atoms/s | 1.0e20（85% f_GW） | 同左 |
| 退出 403.5–480s | → 0.2e22 | 1.0 → 0.5e20 | 同左 |

（S_gas 列仅供账本对照：净加料 = V_p·dn/dt + 损失；g_v 反馈会自动平衡，无需显式 S_gas 字段。）

表值换算：写入值 = n_e·d_D·10（1e19 m⁻³，50/50 DT 时 d_D=0.5）——平顶 n_e=1.0e20 → 表值 5.0；n_dd_read 内 ×0.1 转 en_01 的 1e20（m7_zerod.py:245），链路与 §0.3 一致。

### 4.3 账本

- 平顶 ⟨n⟩ 稳定在 1.0e20 ± 2% 且 g_v ≤ 2.8e22 atoms/s 峰值（阀限检查）。

---

## 5. 弹丸加料

### 5.1 注入点定位结论（本规格单调研结果，回答路线图 P3 的开放项）

- **m7_dopp.py 无密度源**：dopp_kav（m7_dopp.py:248-604）是能量平衡诊断（wde/wdq/wen2/ten_e/…），不推进密度；DINA 1.5D DOPP 密度方程**未移植**。
- **实际密度推进在 en_01 的 0D 隐式解**（m7_zerod.py:266-447），其粒子平衡 RHS 为 f1/f2（:401-402）。
- 因此按拍板规则直接采用 **0D 加料降级**（定位已完成：注入点 = en_01 粒子平衡源）。

### 5.2 0D 注入规格

```
S_pel(t) = f_pel·N_pel   [atoms/s]，f_pel = 8 Hz，N_pel = 2e21（33 mm³ 弹丸）
en_01 的 n_d 方程 RHS：f1 += S_pel/1e20   （f1 单位 1e20 s⁻¹，m7_zerod.py:401）
```

实现：新增状态量 `st.memo['pellet.s_pel']`（1e20 s⁻¹），pellet_calc（m9_driver 插在 3×en_01 循环前，见 §0.4）写入；en_01 读取并加进 f1。**密度反馈交互**：k_dm0=1 时阀会反向补偿（g_v 自动降低），0D 净效应 = 密度仍跟 pn_prog——这正是 ITER 真实控制行为；弹丸的价值（芯部加料效率）在 0D 无法体现，标注为 1.5D 预留项。

### 5.3 消融物理（实现于 `cedes/fueling/pellet.py`，首版只算总量/寿命，用于账本与将来 1.5D）

CN (73)-(74)（Parks–Turnbull NGS）：

```
-dr_p/dt = C_NGS·r_p^(-2/3)·n_e^(1/3)·T_e^1.64·A_p^(-1/3)      [m/s]
-dN_p/dt = 4π·n_solid·r_p²·(-dr_p/dt)  ∝ r_p^(4/3)·n_e^(1/3)·T_e^1.64·A_p^(-1/3)
```

接口照路线图：`ablate(cfg, path_rho, ne, te, ti) -> Δn_e(ρ), Δn_i(ρ), Δp_e(ρ), Δp_i(ρ)`。首版输出剖面仅用于：① 沉积深度 ρ_dep,pel 校验（HFS 300m/s、33mm³ → 预期 ρ_dep≈0.5–0.7，作记录不反馈）；② 0D 总原子数 = ∫Δn dV 与 S_pel·Δt 对账。**不**把 Δn(ρ) 写回剖面（0D 线无 1.5D 密度方程可写）。

### 5.4 输入参数

| 参数 | 数值 | 来源 |
|---|---|---|
| r_p0 | 1.99 mm（33 mm³ 球） | iter_15ma_case_params.md |
| N_pel | 2e21 atoms（低密度弹丸 12 mm³ → 0.8e21） | 同左 |
| f_pel | 8 Hz | 同左 |
| v_p / 注入位置 | 300 m/s，HFS（R_inj=6.2m−a·0.3, Z_inj=0.4m，φ=π 侧） | 同左 |
| 注入窗口 | t=350–400 s（P3 验证场景）；10MA/445s 停弹丸 | 同左 |
| composition | D2（+D/T 混合按 45/55 档留参） | 同左 |
| C_NGS | 用文献标准值（实现时从 CN 笔记附录/HPI2 原文取，标注来源） | - |

### 5.5 账本

- ∫Δn_e·dV = S_pel·Δt·燃料利用率（η_fuel 记录）；0D 密度响应与 pn_prog 对照（弹丸场景应看到 g_v 下降）。

---

## 6. α 粒子加热（已有，核对即可）

### 6.1 现有实现

enit_kav 已实现（m7_enit.py:227-232）：

```
sal(ρ) = sech(ρ)·pd0·pt0       sech = D-T 反应率拟合（:227-228，输入 tq0 存值 = eV；teti = tq/93800）
qnet = 14.6e6·sal               qae = 3.5e6·(1−aal)·sal   qaq = 3.5e6·aal·sal
aal = 临界能公式（:234-244 的 u 公式，E_α=3.5MeV 分支）
```

消费端：qe0 += qae·1、qq0 += qaq·1（m7_enit.py:255-257 中 α 项开关恒 1）；qnet → dopp_kav 聚变功率账本（wf = wnet+wae+waq → gfus 累计）。

### 6.2 规格要求

1. **核对任务（Coder）**：把 m7_enit.py:227-228 的 `sech` 拟合与 `cedes/transport/sources.py::reactivity_bosch_hale`（Bosch–Hale 1992，Si 单位）在 5–30 keV 区对比，差异 >5% 处记录；首版以 dmod 线 sech 为准（保持 DINA 一致性），sources.py 供 EXL 线与对照。**不改数值**。
2. 单位确认：sal 量纲 → qnet 的 14.6e6 为 17.6MeV·(1.6e-19 J/eV)·1e3·… 的 DINA 常数组装（Pn units），保持现状。
3. 输入剖面 pd0/pt0 来自 into_impu 铺平（0D n_d·10）→ 0D 线的 α 功率 = sal·常数·∫pd0·pt0·dV，天然随 0D 密度/温度演化闭环（**α 是当前唯一随 0D 闭环的源**，NBI 桥接按 §1.4 对齐此模式）。

### 6.3 账本

- 平顶 ∫qnet·dV ≈ P_fus = 500 MW（Q=10 时 53MW 加热 → P_fus=530MW，±10%）；qae+qaq 合计 = P_fus·(3.5/17.6) = 99 MW（±10%）。

---

## 7. 轫致与回旋辐射

### 7.1 轫致（已有）

m7_enit.py:220：`qtor = 1e-3·pg²·√tge·zeff²`（DINA 组装，pg = pne 剖面密度 **1e19 存储**（m7_enit.py:123），tge=Te[eV]（存点剖面温度，v1.6 勘误），输出与 qpe/qce 同归一；前因子 1e-3 为 DINA 原式照搬，绝对量级对照留 P4 辐射统一复核）。
对照 CN (66)（CRONOS：Pbrem = 5.355e3·Z²·ne20²·√(Te_keV) [W/m³]）：DINA 系数 1e-3·6.25e8 = 6.25e5 W/m³ 基 ≠ 5.355e3·⟨Z²⟩ 通道分解——**规格**：保持 DINA 实现（一致性优先），账本对照 CRONOS 时按 Zeff 通道分解修正系数差异并记录（Tester 第 3 账本）。

### 7.2 回旋（已有 + 一处必须修正）

m7_enit.py:222-223 计算 `en21.qce`（Trubnikov 经验式，∝ B²·Te·fi/(1−rw)…）。**−qce 修正已落地**：qe0 组装（m7_enit.py:255）现含 `− en21.qce[s]`，与参照实现（_enit_nb.py:268、transport/dina_energy.py:431）一致（均为 `QE0 = ndh·QDH − QTOR + QpE·nij + QAE·nal + QDE0·ndop − qce`）。

**已拍板**：以 `−qce` 为准（辐射必须从电子能量方程扣除，否则平顶 Te 系统性偏高）。Coder 已在 m7_enit.py:255 落地 `− en21.qce[s]`，与 _enit_nb.py 对齐；Tester 以"回旋功率 ∫qce·dV ≈ 4–8 MW（平顶 15keV 量级，Eriksson 对照）且 P_cyc 进账本"验收。（另一处 _enit_nb key_t11==2 分支差异保持现状不动，P0 自检时对比记录。）

### 7.3 账本

- 平顶 ∫qtor·dV ≈ 30–40 MW（Zeff=1.65、n=1e20、Te=9.5keV 的纯轫致估）；∫qce·dV = 4–8 MW；两者之和与 en_loss 0D 辐射账本（m7_zerod.py:421-437 的 P_rad/qlos_imp 是另一套 0D 通道）**分开记录**，不强行对齐（0D 与 1D 两套辐射并存是现状，P4 时统一）。

---

## 8. 源项汇总总表与验证清单

### 8.1 P_e(ρ)/P_i(ρ)/j_cd(ρ)/S(ρ) 全景

| 源项 | → P_e | → P_i | → j_cd | → S(粒子) | 写入路径 |
|---|---|---|---|---|---|
| NBI | qpe（经 nij=1） | qpq | aj_cd (§2) | — | nbi_calc → en16e.qbeam + aj_cd + 0D 桥 |
| ECRH | qde0(sb_ech2) | — | aj0_ech（ip_ech_1） | — | pow_emo（config 表 + eff_cd=1） |
| α | qae | qaq | — | — | 已有（enit_kav:227-232） |
| 轫致 | −qtor | — | — | — | 已有 |
| 回旋 | **−qce（补）** | — | — | — | 修正 m7_enit.py:255 |
| 气喷 | — | — | — | pn_prog+g_v（0D） | 已有（换波形表） |
| 弹丸 | — | — | — | S_pel → en_01 f1（0D） | pellet_calc 新增 |

### 8.2 Coder 改动清单（汇总）

1. `cedes/heating/nbi.py`：BeamConfig/衰减高斯/Stix 分流/j_b。
2. `cedes/dmod/m7_nbi.py`：nbi_calc（m9_driver 注册，enit_kav 前）；写 en16e.qbeam、c_ener12.aj_cd、en27.nij=1；dopp_kav 后存 memo['nbi.wpe/wpq']。
3. `cedes/dmod/m7_zerod.py` en_01：f1 += W_PE/V_p、f2 += W_PQ/V_p（读 memo）；f1 += S_pel（读 memo['pellet.s_pel']）。
4. `cedes/fueling/pellet.py` + `cedes/dmod/m7_pellet.py`：pellet_calc（3×en_01 前）；NGS 消融（CN (73)-(74)）。
5. `cedes/dmod/m7_inputs.py` pow_emo：eff_cd 从 config 读（默认仍 0 保兼容）；config 生成 c_ech8/c_ech14/c_ech_c2/c_nd_c3 波形表。
6. `cedes/dmod/m7_enit.py:255`：补 `−en21.qce[s]`。
7. config：新增 `heating.nbi`、`fueling.pellet`、`heating.ech.params`、`heating.ech.ec_cd` 节（开关显式，路线图 D6）。

### 8.3 Tester 验收基准（优先级排序）

1. 每源项功率账本（§1.5/§2.4/§3.5/§6.3/§7.3 各节数字）。
2. P0 自检：无 NBI 时 qe0/qq0 与现版本差仅 −qce 修正项（逐点 diff 报告）。
3. P1：加束后 Ti(0) 趋向 14.8keV、W_tot 增长、dTi/dt 残差 < 5%/10s。
4. P2：j_NI 总响应 ≈ 20% Ip（含放大）；ECCD 0.5MA 档。
5. P3：弹丸窗口 g_v 下降 + 密度守恒。
6. P4：全放电账本与 iter_15ma_case_design.md §6 验收表逐项对照。

### 8.4 已知风险（显式记录）

- 0D 线两套辐射账本并存（§7.3）；平顶 Te 标定对回旋修正敏感（P0 先量化）。
- qbeam 参数化宽度 Δρ 未经验证（无 PENCIL 对照）——ρ_dep 几何准确、宽度作为标定参数，P1 验收含宽度敏感性表。
- en_01 与 enit_kav 的时间差（滞后一步）在加热爬升段产生 ~tay 量级相位差，波形验收按 ±50ms 容差。

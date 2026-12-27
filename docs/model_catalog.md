# CEDES 输运模块（tp1d）模型清单说明书

> 版本：v1.0 · 作者：Physicist_Cedes · 日期：2026-12-25
> 用途：向导师汇报 / 项目文档。覆盖 CEDES 输运求解器（tp1d）及全部加热/电流驱动源项的
> 物理模型。每个模型按五要素给出：**① 模型名称与公式；② 输入输出（变量+单位）；
> ③ 待调参数（物理意义+当前取值）；④ 同类模型；⑤ 为什么选此模型而不选同类**。
> 核验声明：全部公式与参数值逐行核对自当前代码（2026-12-25），出处标注为
> `文件:行号`，可追溯。
> 相关文档：`docs/m2_solver_spec.md`（求解器规格）、`docs/m3_coupling_spec.md`（耦合规格）、
> `docs/source_term_spec.md`（源项规格单 v1.6+）、`docs/transport_retrospective.md`（复盘）。

---

## 0. 总体架构（一句话读图）

```
configs/*.yaml（声明式源配置+波形）
        │
        ▼
tp1d/sources.py   —— SourceConfig / SourceSet / assemble：逐源 provider → 合并剖面（SI）
tp1d/coefficients.py —— 输运系数（新经典 + BGB + 交换 + 自举 + 电导），raw/dmod 双轨 + SI
tp1d/solver.py    —— 1.5D 隐式求解器：5 变量（n_e, n_D, n_T, T_e, T_i）、θ=1 后向欧拉、
                      5×5 块三对角、有限体积、Picard×2、dt 减半重试护栏
tp1d/stage.py     —— 与 dmod 保留件（平衡 ptoke1/equil2、电流扩散 difmf_1、控制器）的
                      唯一耦合层；单位换算集中于此
tp1d/providers/   —— 15 个源项 provider：nbi / ech / eccd / pellet / gas / alpha /
                      ohmic / brems / cyclotron / qpr / line / exchange / aux /
                      emo_e / emo_i
```

能量方程求解域：内单元 i=1..n−2；i=0 轴镜像（解后 T[0]=T[1]）；i=n−1 **Dirichlet 边界冻结**
（边值由 dmod `vic_t_edge` 给出）。单位：剖面 SI（m、m⁻³、eV、W/m³），J/eV 常数
k = 1.602177e-19。

---

## A. 输运系数模型（tp1d/coefficients.py）

### A1. 新经典输运（Sauter 形式，χ_neo ∝ n·T^(−1/2)）

**① 公式**（`coefficients.py:313-332, 387-398`，dmod 原单位）：

碰撞频率：
```
vii = 7.2e6 / sqrt(pot) / |T_gi|^1.5 · p_g · (qlog/15)          [1/s]   离子-离子
vei = vii · sqrt(1836) · (T_gi/T_ge)^1.5                               电子-离子
vee = vei / Zeff²                                                     电子-电子
vi0 = sqrt(2)·q·r_s·vii/(v_ti·ε^1.5)；  ve0 = sqrt(2)·q·r_s·vee/(v_te·ε^1.5)
v_ti = sqrt(1.9·T_gi/pot)·1e6 [cm/s]；   r_i = v_ti/ω_i；  ω_i = 9.57e3·B_t/pot·1e3
```
离子扩散/热导（Chang–Hinton/Sauter 拟合系数）：
```
d_i  = r_i² · q² / ε^1.5 · ν_ii                                      [cm²/s]
p_ki = 0.66·( pkis/0.66/(1+1.03·sqrt(vi0)+0.31·vi0)
             + 1.77·ε^1.5·vi0·fasp/(1+0.74·ε^1.5·vi0) )               pkis=(0.66+1.88√ε−1.54ε)·b_sq
χ_i,neo·⟨g²⟩ = dxq = 1.5 · Zeff · p_ki · d_i · 1e-3 · gra2            [1/s，raw]
χ_e,neo·⟨g²⟩ = dxe_neo = p_ke · d_e · 1e-3 · gra2                     p_ke 同形（ve0 版）
```
标度关系（推导）：d_i = ρ_i²·ν_ii ∝ n/(B²·T^(1/2)) ⇒ **χ_neo ∝ n·T^(−1/2)**——随密度线性增大、
随温度缓慢下降；正是 ITG 反常谱段受抑（低 n、高 T）时起作用的"底"。

**② 输入输出**：输入 `CoeffInput`（dmod 原单位）：剖面 pne/pd0/pt0/ph0（1e19 m⁻³）、
te0/tq0（eV）、zeff；几何 gra2（1/cm²）、q、f、bsq、fasp、a_m/r_m（cm）；标量 B_t（kG）、
r_s/eu（cm）。输出 dxe/dxq/x_e/x_i（"χ·gra2"[1/s]，SI 化 ×1e-4 才得 χ[m²/s]）。

**③ 参数**：`anom_e`/`anom_i`（新经典乘子，en33，当前均为 **1.0**）；qlog=16（库仑对数固定）。

**④ 同类**：NCLASS（完整 Sauter 1999，含几何展开全套）、Chang–Hinton、Kovrizhnykh 简化、
矩方程新经典。

**⑤ 为何选**：与冻结 dmod 参考线**位级同源**（enit_kav 移植，parity 机器精度背书）——
M2/M3 的验收框架建立在"同系数同源"对照之上，换实现会先毁掉对照锚；Sauter 形式本身是
ITER 输运代码（JETTO/CRONOS 系）的标准自举/新经典模块，物理权威性有保障。
**M4 方向**：替换为完整 NCLASS 实现（保留接口：只输出 χ⟨g²⟩ 数组）。

---

### A2. 反常输运：Bohm / gyro-Bohm 混合（χ_BGB）

**① 公式**（`coefficients.py:183-230`，k_bohm=1 分支；raw cm²/s）：
```
B_t[T]  = 0.1·B_t[kG]；   a0 = (r_out − r_in)/2；   ρ_B = sqrt(|Φ|/(π·B_t))（dfm3.dfmax 极向通量换算）
ylp = |∇p|/n_e = |p_ne·T_e 差|/(Δρ_B·n_e)     [eV/cm，n 消去 → ∝ T/L_p，密度无关]
ylt = |∇T_e|            [eV/cm]
hb = 2e-4 · (a0/B_t) · ylp · q²            Bohm
hg = 5e-6 · ylt · sqrt(T_e) / B_t²         gyro-Bohm
he = hb + hg + 1e-5；   xi = 2·hb + 0.5·hg + 1e-5
能量方程注入（enit 档）：
dxe = 10·he·gra2            （覆写电子 χ⟨g²⟩）
dxq = 10·xi·gra2 + dxq_neo  （离子：BGB 叠加到新经典底上）
```
标度：Bohm ∝ T（ylp∝T）、gyro-Bohm ∝ T^1.5（ylt·√T）；两者均含 q² 结构与梯度驱动，
均**与密度无关**（梯度尺度长度是 n 无关的）。

**② 输入输出**：输入 CoeffInput + dfm3.dfmax（极向通量剖面，1e5 Wb 存储）+ k_bohm 开关；
输出 he/xi（面间量，s=1..n−1）。fail-fast：k_bohm=1 而 dfmax=None 直接抛 ValueError
（§16.7 教训：BGB 静默未激活曾致 Ti 失控且难定位）。

**③ 参数**：`k_bohm`（c_bohm_gbohm_c12，当前 **1**＝开）；`CHI_BGB_SCALE`（F，见 A3）；
`STIFFNESS_NREF`/`STIFFNESS_NMIN`（见 A4）。

**④ 同类**：理论基模型 **TGLF、QualiKiz、GLF23、Weiland（ITG/TEM 回旋动力学准线性）**、
CGM、Mazzotta；经验类：纯 Bohm、纯 gyro-Bohm、IPB98(y,2)、Kaye-Goldston 等标定律。

**⑤ 为何选**：
1. **对照锚**：dmod 参考线的 k_bohm=1 分支正是此式（_enit_nb.py:119-147 同源），M2/M3
   "同源对照"验收要求先复刻它；
2. **成本**：理论基模型需要平衡量全套（ŝ、κ、β′、捕获参数）、求解回旋动力学本征值或
   查大表，且依赖外部代码/训练数据，塞进 2 ms×全放电（10⁵ 步）步进不现实；
3. **稳定性结构**：BGB 的损耗渐近 ∝ T^2.5，快于 alpha 源（⟨σv⟩ 65 keV 饱和）⇒ 存在
   有限 Ti 固定点（W61–W91 标定链的数学基础）。
**M4 方向（明确）**：χ⟨g²⟩ 数组是求解器唯一消费接口，把 BGB 替换/混合 TGLF/Weiland
不需动求解器；届时 BGB 降级为低分辨率预估值。

---

### A3. χ_BGB 标定放大因子 F（CHI_BGB_SCALE）

**① 公式**：χ_eff = **F** · χ_BGB，F 为 hb/hg 同乘常数（`coefficients.py:40, 475-476`，
保留 √T/T^1.5 标度与 q² 结构；env `CEDES_CHI_BGB_SCALE` 可覆盖）。

**② 物理意义与取值史**（这是 CEDES 当前最重要的单一标定参数）：
- DINA 参考常数给 χ_BGB(15 keV) ≈ 5e-3 m²/s（中半径）；
- 33 MW NBI + α 平顶离子热平衡需 ≈ 0.5–1 m²/s（ITER 级有效 χ_i）；
- W66 诊断 Ti 失控 → W67 F=20 在 ne≈4.3e19 标定（Ti\*=13.6 keV）→ W74/W76 发现
  F 常数在不同密度不够 → W82 引入 ∝1/n 刚度闭合（A4）→ W90/W91 nkuai live 全窗
  75→100 s 重扫：**F=500 → Ti@100s=14.5 keV**（锚 Eriksson 2024 的 Ti0=14.8 keV@Q=10.3）；
  F=300 在 live 1e20 密度下 alpha∝n² 点火（Ti=22.9 keV 失控）。
- **当前值：F = 500**（过渡带 300–600；600 为备用偏冷档）。

**③ 参数**：F（500）、可另传 `chi_bgb_scale`（测试用）。

**④ 同类做法**：IPB98 全局定标（H98）、剖面刚度模型（临界梯度 + 上阈值）、
Bohm/gB 混合比例 α_B 直接当自由参数调。

**⑤ 为何选**：M3 的目标是"与冻结 dmod 参考做受控对照"，因此**保留参考线模型族、只调
整体幅度**是信息量最大的最小改动（一处 F 同时改变幅度，不破坏剖面形状与标度结构）；
F 的物理合法性由「有效边沿 χ 落到 ITER 量级」和「Ti\* 锚定 Eriksson」双重把关。
已知限制如实记录（§16.7）：F 是经验标定，不同场景（功率/密度）需重验。

---

### A4. 刚度仿真闭合 χ_eff ∝ 1/n（stiffness surrogate）

**① 公式**（`coefficients.py:42-46, 225-229`）：
```
stiff = n_ref / max(n_e, n_min)          （n_ref=1e20 m⁻³，n_min=1e19 m⁻³；pne 单位：10.0 / 1.0）
χ_eff  = χ_BGB · stiff                   电子/离子双通道同式
```
物理动机（§16.7c W82 裁定）：临界梯度（刚度）输运下 χ_eff = q/(n·∇T) ∝ **1/n**——固定
输入功率、固定剖面形状时，有效热导随密度反比下降。这是「微观 χ 模型保持 n 无关
（W74 否决给 BGB 硬加 n 幂）、有效 χ 由刚度闭合给出」的代理。

**② 输入输出**：输入面密度 zne（pne 单位 1e19）；输出乘在 he/xi 上的 stiff 因子。
下钳 n_min 防除零/低密度放大失控。

**③ 参数**：`STIFFNESS_NREF` = **10.0**（1e20 m⁻³）、`STIFFNESS_NMIN` = **1.0**（1e19 m⁻³）。

**④ 同类**：剖面刚度模型全套（DIII-D 临界梯度 + 上阈值函数）、ITPA H-mode 标度。

**⑤ 为何选**：M3 阶段以最小代理闭合密度敏感性（W74–W82 的教训：无 ∝1/n 时 F 需随
密度硬调）；M4 换理论基模型后此替身**整体退役**（TGLF/Weiland 自带刚度物理）。

---

### A5. 电子-离子交换系数 del（隐式入 5×5 块）

**① 公式**（`coefficients.py:401`）：
```
del = 700 · p_g² · Zeff² / pot / |T_ge|^1.5          [raw；SI：×1600 → W/(m³·eV)]
P_ex = del · (T_e − T_i)                              （>0 时 e→i）
```
这是 Braginskii 交换 Q_ei = 3(m_e/m_i)n_e·ν_e·(T_e−T_i) 的 DINA 常数化形式
（ν_e ∝ n/T^1.5 ⇒ **del ∝ n²/T^1.5**）。

**② 输入输出**：输入 pg（面密度 1e19）、zeff、pot、tge（面温 eV）；输出 del。
**求解器用法**（`solver.py:159-166`）：隐式进 5×5 块对角——B[3,3] += dl、B[4,4] += dl、
B[3,4] = B[4,3] = −dl，无时间步长限制（显式滞后会在大 dt 发散，F2 裁定）。

**③ 参数**：无自由参数（qlog=16 固定；Zeff 由杂质冻结剖面给）。

**④ 同类**：Braginskii 全碰撞交换、Landau 极限形式、带非热修正的交换。

**⑤ 为何选**：dmod 同源逐位一致（parity 背书）；隐式入块是数值稳定性的刚需，
且 provider 只出账本行（merge=False）、求解器消费 CoeffSet.del——账本与方程单源不双计。

---

### A6. 碰撞频率与密度扩散 D

- nue/nui/vi0/ve0（A1 公式）的用途：Sauter 自举系数（`_bscoeff` 的 √ν 项）、新经典 χ。
  W71 修复：负/NaN 一律 floor 到 0（杜绝 sqrt 污染链）。
- **密度扩散 D：当前 tp1d 密度方程没有显式粒子扩散项**——v1 密度演化是"显式源子步"
  （`solver.py:324-340`：n_D += dt·S_D，n_T += dt·S_T，n_e = n_D+n_T 准中性）；
  粒子对流通量以 (5/2)TΓ 对流热源形式记入能量方程（§16.3，`_convection_source`）。
  粒子扩散/输运（D + V）列入 **M4**。

---

## B. 加热源项（tp1d/providers/）

### B1. NBI：1 MeV D⁰ 单束线参数化沉积 + Stix 1972 慢化分流 + NBCD 解析闭合

**① 公式**（`heating/nbi.py:106-169`；providers/nbi.py 再按真实体积归一）：
```
(a) 圆柱近似衰减：  d_axis = hypot(R_tan−R_axis, Z_tan)； chord = 2·sqrt(a²−d_axis²)
    τ = n_e0·σ_eff·chord；  穿透 f_st = e^(−τ)；  P_abs = P_NBI·(1−f_st)
(b) 高斯沉积包络：  λ_eff = 1/(n_e0·σ_eff)；  ρ_dep = clip((d_axis−λ_eff)/a, 0.02, 0.9)
    Δρ = clip(λ_eff/(2a), 0.05, 0.4)；  q_beam = P_abs·g(ρ)/∫g·(dV/dρ)dρ
(c) Stix 分流（spec §1.1b）： f_i(T_e) = u·(0.6 + ⅓·ln((1−√u+u)/(1+√u)²)
    + 1.1547·atan((2−√u)/(√3·√u)))， u = 14.8·T_e[keV]·z1/eee，
    z1 = (2d_D + 3d_T + d_H)/pot^(2/3)， eee = E_beam[keV]
    q_b_e = (1−f_i)·q_beam；  q_b_i = f_i·q_beam
(d) NBCD 解析闭合（spec §2）： i_nb = η_cd·P_abs·f_back [A]
    j_b = i_nb·g_j(ρ)/∫g_j·(dA/dρ)dρ，g_j 半宽 max(Δρ,0.15)
(e) 束粒子回流（M3b 密度源）： S_D = (P_abs/(E_beam·e))·d_D / V_total
```

**② 输入输出**：输入 BeamConfig + 剖面（ne、te、ti、pot、zeff，SI）与几何（R0、a、ρ）；
输出 q_beam/q_b_e/q_b_i（W/m³）、j_b（A/m²）、shine_through_W。
配置（`iter_15MA_full_discharge.yaml`）：功率波形 0@78.5 s → 33 MW@88.5 s 平顶；
**能量 1 MeV、单束线（+9 mrad）、R_tan=5.3 m、Z_tan=0.4 m、σ_eff=1.2e-20 m²**。

**③ 参数**：σ_eff（等效慢化截面，**1.2e-20**——唯一沉积标定钮）；η_cd（裸驱动效率
**0.035 A/W = 35 kA/MW**）；f_back（回流开关 **1.0**）；d_D/d_T/d_H（束燃料组分，
当前 config 为 d_D=**1.0**——15MA 配置暂定值；DT 束应为 0.5/0.5，届时 f_i(14.8keV)
从 0.35→0.41，此为已知待改项）；pot（背景平均质量数，2.5 或随剖面）。

**④ 同类**：Fokker–Planck/蒙特卡洛（**NUBEAM、ASCOT、FAFNER**）、PENCIL（Suzuki 1998
多束半影解析）、高斯解析（JETTO 默认 FRANTIC）。

**⑤ 为何选参数化**：
1. **成本**：全放电 0.2 s 级实时步进（10⁵ 步）挂 FP/蒙特卡洛代码每步成本高一个量级
   以上，且外部依赖破坏 numpy-only 契约；
2. **物理闭环**：衰减守恒（P_abs = P−shine）、Stix 分流能量分配、NBCD 解析闭合三者
   已把 spec §1 验收带锁死（f_i(0)∈[0.39,0.42]、积分分流比∈[0.34,0.42]、功率守恒
   <1e-6）——偏差来源被约束在 σ_eff/η_cd 两个物理参数上，可追溯；
3. **同源**：Stix 分流与 dmod enit_kav 同式（pot 逐点传入即逐位一致）。
**M4 升级**：PENCIL 多束/能量谱（fractions 已预留 0.8/0.14/0.06 但未启用）或
NUBEAM 离线查表。

---

### B2. ECRH：20 MW 170 GHz O 模，高斯沉积 + 参数化 ECCD

**① 公式**：
- 沉积（tp1d 双路径同源）：
  `q_ECRH(ρ) = P_EC · exp(−((ρ−ρ_dep)/w)²)/∫exp(−((ρ−ρ_dep)/w)²)dV`（`transport/eccd.py:22-38`；
  live 路径直接包裹 dmod 注入剖面 c_ech4.sb_ech2，W65 merge=True 并入 P_e——历史上
  merge=False 曾致 20 MW 静默缺失）。
- ECCD（参数化，`eccd.py:41-43` + providers/eccd.py:23-37）：
  `I_drive = η_cd · P_EC`，η = c_e2_A/P_full = **5.1e5 A / 20 MW = 0.0255 A/W**
  （即 25.5 kA/MW × 20 MW = 510 kA = 0.51 MA）；`j_cd = 高斯·I_drive/∫高斯·dA`，
  dA = dV/(2πR)（环向近似）。

**② 输入输出**：功率波形（78.5→88.5 s 爬升 0→20 MW，五相波形 ech_power_calc）；
沉积中心 **ρ_dep=0.2**、半宽 **w=0.05**（170 GHz O 模二次谐波在 5.3 T 的共振带窄，
Δρ≈0.1 量级）。输出 P_e（W/m³）、j_cd（A/m²）、账本 I_drive（kA）。

**③ 参数**：ρ_dep（0.2）、width_rho（0.05）、c_e2_A（**5.1e5**，满功率总驱动电流）、
功率波形。

**④ 同类**：射线追踪（TORAY-GA）、束追踪（**GRAY/TORBEAM**）、全波解；ECCD 解析
（**Lin-Liu 1997 局域 η**、Cohen、Fisch-Boozer 基础式）。

**⑤ 为何选参数化**：spec §3 裁决——O 模二次谐波沉积带窄，高斯+中心位置已捕获其
输运影响；全局 η·P 一步锁定 0.51 MA 目标电流（Lin-Liu 局域公式需局域俘获/密度/温度
参数且其积分数值敏感，M3 阶段收益低于成本）。**M4**：TORAY 离线查表（沉积剖面）
+ Lin-Liu 局域 η。

---

### B3. 欧姆加热 P_ohm

**① 公式**：`P_e = q_ohmic·ndh`，q_ohmic = en16.qdh = en9.qdg（`providers/ohmic.py`）。
qdh 由**电流扩散 difmf_1/tpl_cal 每步产出**（物理上 ∝ η_sp·j²，Spitzer 电阻率
η ∝ T_e^(−1.5)/sigk，sigk 为输运交接口径的电导系数）。

**② 输入输出**：输入 view.q_ohmic（SI W/m³，stage 已换算 ×1600）+ ndh 开关；输出 P_e。

**③ 参数**：ndh（欧姆加热开关，**1**）；电阻率由 cde Sauter 表（configs/resistivity_sauter.yaml）。

**④ 同类**：输运代码内独立计算 ηj²（CRONOS 常规做法）。

**⑤ 为何选**：**自洽性强制**——欧姆源必须与电流剖面用同一套电导/电流（sigk/ajb 交接口径）
算出来，独立 ηj² 会造成输运侧与电流扩散侧的双源不一致（能量账本对不平）；
dmod 参考线同源。

---

### B4. alpha 加热（3.5 MeV + Bosch–Hale ⟨σv⟩ + Stix 分流）

**① 公式**（`transport/sources.py:25-36, 57-72, 100-109`；providers/alpha.py）：
```
⟨σv⟩_DT = Bosch–Hale 1992 Padé 拟合（T 单位 keV，C1..C7 标准系数，T<0.2 keV 置零）
S   = n_D·n_T·⟨σv⟩(T_i)                                   [1/(m³·s)]
E_c = 14.8 · 4 · T_e · ratio^(2/3)，ratio = (n_D/2 + n_T/3)/n_e     [eV]
f_i,α = Stix(E_c / 3.5 MeV)      （u=E_c/3.5e6，同 B1 的 u·bracket(u)）
q_e = 3.5 MeV·e·(1−f_i,α)·S；  q_i = 3.5 MeV·e·f_i,α·S         [W/m³]
P_fus = 17.6 MeV·e·S   （账本/燃料消耗口径）；  S_D = S_T = −P_fus/(17.6 MeV·e)
```
**能量口径裁定（W66）**：等离子体得 3.5 MeV（α 粒子）；14.1 MeV 中子逃逸不加热。
误用 17.6 MeV 会 5× 过加热，直接给出 400 keV 级 Ti 失控。

**② 输入输出**：输入 n_D/n_T/T_i/T_e/ratio（SI）；输出 qe、qi（W/m³）、pfus（W/m³）、
S_D/S_T（聚变燃料消耗）。账本 meta input 对齐 dmod 的 ∫3.5e6·sal dV（两口径差约 4–6%，
W41 已记录：BH 比 sech 拟合高 6.19%@平顶，原因＝BH 是现代标准、sech 是 DINA 代数拟合）。

**③ 参数**：无自由参数（BH 系数固定）；A_fast=4（α 质量数）；E_fast=3.5e6 eV。

**④ 同类**：DINA sal/sech 代数拟合（本代码 reactivity_fit，10–50 keV 与 BH 差 ≤5.3%）、
Mikkelsen 1989、Hively 拟合。

**⑤ 为何选**：Bosch–Hale（Nucl. Fusion 32, 611 (1992)）是聚变界标准反应率，可检索、
有误差声明；它出现在能量方程与账本中（live 注入），sech 拟合只作 dmod 对照参考。

---

### B5. 辐射损失（轫致 + 回旋，负源）+ qpr/线辐射（仅账本）

**① 公式**（`coefficients.py:403-406`；SI ×1600）：
```
轫致（NRL 形式，DINA 常数化）：  q_tor = 1e-3 · p_g² · sqrt(T_ge) · Zeff²   [∝ n_e²·√T_e·Zeff]
回旋（Trubnikov）：q_ce = 0.265e-5 · B_t² · T_ge · fi
    fi = 2e-8 · T_ge^1.5 · sqrt(B_t/(eu·p_ne)) · sqrt(1+xt)，xt = 710·eu/(r_s·sqrt(T_ge))
```
provider 侧（`providers/radiation.py`）：P_e = −q_brems、−q_cyclo（真实符号负=能量流出）；
qpr（冻结剖面）**不入能量方程**（spec §9，merge=False 只报账本）；线辐射为 0-D 标量
w_imp（vic_013），只报账本行。

**② 输入输出**：输入 pne/te0/zeff/B_t/eu/r_s；输出 W/m³ 损耗密度。

**③ 参数**：墙反射 wall_refl（**0**，即 enit 档 1.0× 系数；enit_nb 档的 1.5× 已随其弃用）。

**④ 同类**：CYTRAN/完整回旋输运（含非热电子）、Bhatnagar–Trubnikov 系列。

**⑤ 为何选**：dmod 同源 + 量级足够（平顶轫致 ~10–20 MW 量级正确）。
**已知限制（M4 议题）**：qpr 不入方程、线辐射只报不扣、Trubnikov 1.5 墙反射取舍——
列入 M4「辐射统一复核」（与 §7.1 的 1e-3 前因子绝对标度复核同批）。

---

### B6. 弹丸加料（Parks–Turnbull NGS 消融）

**① 公式**（`fueling/pellet.py:1-31, 99-185`；spec §5.3）：
```
dr_p/dt = −(5/3)·C_NGS · A_eff^(−1/3) · n_e^(1/3) · T_e^1.64       [m/s，T_e 单位 keV]
C_NGS = 8.75e-10  m^(8/3)/(s·keV^1.64)   （= 4.06e-3/(1e20)^(1/3)，Kuteev 1995 NF 35, 431）
沿 HFS 注入路径（R_inj=5.6 m=R_axis−0.3a，ds = a·|dρ|）积分 r_p(t)，
每段消融原子 dN = (4π/3)·n_solid·(r_start³−r_end³) 分箱到 ρ 网格
沉积高斯（半宽 0.05，中心 ρ_dep）
事件亚步（M3b）：S_tot = N_ablated·n_ev/dt_s；连续模型：S_tot = N_ablated·f_pel
S_D = g·S_tot·d_D/dV；S_T = g·S_tot·d_T/dV
```

**② 输入输出**：输入 PelletConfig + 背景剖面（ne/te/ti，SI）；输出 S_D/S_T（1/(m³·s)）、
ρ_dep、N_ablated、t_life。

**③ 参数**：r_p0=**1.99 mm**（33 mm³ 球）、n_solid=**6e28 m⁻³**、A_eff=**2.55**（45/55 D/T
平均质量数）、v_p=**300 m/s**（HFS）、C_NGS（8.75e-10）、f_pel=**8 Hz**、窗口 **350–400 s**、
组分 d_D/d_T=0.45/0.55。

**④ 同类**：Parks–Turnbull 自洽 NGS（含屏蔽云内原子-分子过程与热化）、Kuteev 全模型、
HONOR 中性气云输运码。

**⑤ 为何选**：参数化 NGS 是 ITER 尺度加料消融的第一近似（spec §5 裁决：全自洽模型要
解气云微观输运，对"给出 ρ_dep 与总消融率"的目标收益为负）；常数取 Kuteev 1995 综述
（可检索）。**M4**：加气云拖拽/漂移修正。

---

## C. 电流驱动（汇总）

### C1. 自举电流（Sauter 参数化）

**① 公式**（`coefficients.py:142-180, 342-385`；eni_ae.f 移植）：
```
L31/L32/L34/α = f(ft, Zeff, ν*_e, ν*_i)   Sauter 1999 有理拟合（_bscoeff）
ajb = c_boot·(0.1·f·r_s·0.01)·(p_e+p_i)·[ L31·(d ln n_e/dψ) + r_pe·(L31+L32)·(d ln T_e/dψ)
      + (1−r_pe)·(1+L34/L31·α)·L31·(d ln T_i/dψ) ] / (B_t·0.1)      [raw，A/m² 口径]
ajbn（新经典修正项，pl310/pl320）；轴修正 ajb[1] = 0.5·ajb[2]；ajb ≤ 0 置零
```
**②③** 输入：剖面+几何（p_e/p_i 面压、梯度、f、r_s、bt）；参数：无（Sauter 系数固定；
Zeff 冻结剖面）。**④ 同类**：NCLASS 全套、Hirshman–Sigmar 矩法。**⑤ 为何**：同源 + 标准。

### C2. ECCD / C3. NBCD
见 B2 / B1。两者都以 `j_cd [A/m²]` 进 SourceSet，stage 归一为
Σ aj0·spo·ha = j_total_kA（kA）写回 difmf_1（dfm9.aj0），**一步滞后**（DINA 原时序）。
回流处理：j_cd 为"净驱动"（f_back=1 含回流修正，开关可关）。

---

## D. 密度演化（programmed vs evolve + 弹丸亚步）

**① 模型**（`solver.py:324-340` + providers/gas.py + providers/pellet.py）：
```
programmed（默认/1-D 相）：密度行恒等（n_e/n_D/n_T 冻结，1-D 相由 n_dd_read 编程剖面）
evolve（M3b）：显式密度子步   n_D += dt·S_D；n_T += dt·S_T；n_e = n_D + n_T（准中性，F8）
S_D/S_T 来源：
  gas：S = V_total·(dn̄/dt)·shape（仅上坡，前向差分与密度子步对齐）
       + (n̄_prog−⟨n⟩)·V_total·shape/τ_track（值跟踪，τ_track=1.0 s；下坡转负=粒子汇）
       shape = n_d/∫n_d dV（D 与 T 各自同形）
  pellet：事件亚步 350–400 s @8 Hz，亚步上限 8（TransportStage._substeps 切分）
  NBI 回流：+P_abs/(E·e)·d_D/V_total；聚变消耗：−P_fus/(17.6 MeV·e)（D、T 各一）
能量方程联动：对流热源 (5/2)TΓ（_convection_source：Γ 由源积分 lag，V'Γ = ΣS·dV 累积，
  q_conv = (5/2)kT·Γ 的散度）加进 P_e/P_i——DINA 的 ug/vg 等价物（§16.3）
```

**② 输入输出**：输入配置 `transport.density.model`（evolve）、`pellets`（events）、
`track_tau_s`（1.0）；输出 nd/nt/ne 推进后剖面。

**③ 参数**：model（**evolve**，当前 full-discharge 配置；programmed 为回退档）、
pellets（**events**）、track_tau_s（**1.0 s**）。

**④ 同类**：完整 1.5D 粒子输运方程（D∇n + V·n 对流 + 台基/ELM 边界）。

**⑤ 为何选**：源-only 密度是 M3 最小集——DINA 1-D 相本来就用编程密度（n_dd_read），
把密度方程留到 M4 再做粒子扩散/对流（届时与 (5/2)TΓ 对流热源天然对接）；
track_tau_s 值跟踪是 resume 初始偏移（−9%）的最小闭合方案（W85）。

---

## E. 锯齿模型（程序化 Kadomtsev 完全重联 + Porcelli 剪切判据 + refractory）

**① 模型**（`transport/dina_zyb.py` + `dmod/m10_equil2.py:100-116, 1562-1564`；
物理背景见 `docs/sawtooth_literature_notes.md`）：
```
触发：ntay > 10 且 min(q[1:]) ≤ q_thr = 0.97
门控（_sawtooth_gate，W144 fix2+3）：
  (a) refractory：距上次崩塌 < 150 ms 不触发（兜底：抬落点后 q0 需电阻扩散
      几十 ms 才从 1.05 拉回 0.97 的物理时间）
  (b) Porcelli 剪切判据：s1 = ρ·dq/dρ|(最外 q=1 交点) ≥ s_crit = 0.15 才触发
      （排除"刚崩完 q≈1 平直、s1≈0 立即再触发"；Porcelli, Boucher & Rosenbluth,
      PPCF 38, 2163 (1996)）
崩塌（mix_profiles）：Kadomtsev 完全磁重联——等螺旋通量面配对
  ρ_new² = ρ_out² − ρ_in²（ps = dm0 + ρ²·Φ_max 定位 q=1 面）、等面积重构 dm0/q、
  q[i] = −2·a_i·Φ_max/ψ'
落点抬升（raise_q_landing，W144 fix1）：核心 q < q_after 区抬到 q_after = 1.05
  （全重联自然落点 ≈1.0 与阈值 0.97 余量仅 3%，网格噪声即再触发——W143 诊断）
温度重分布：混合区内 T_e/T_i → 0.99 × 密度加权体积平均
```

**② 输入输出**：输入 q/dm0/dfmax/te/ti/pd/pt 剖面 + ntay + tt；输出混合后
te/ti/q/dm0（就地）。EXL 线另有独立实现 cde/sawtooth.py（kadomtsev/clamp/off +
q_thr/s_crit/r1_min，jax 核），供 EXL-50U 场景。

**③ 参数**：q_thr=**0.97**、q_after=**1.05**、s_crit=**0.15**、
refractory=**150 ms**（dina_zyb.py:114-116）。

**④ 同类**：自洽 MHD（**NIMROD、XTOR-2F**）、半自洽（Porcelli 1996 周期/幅度模型、
不完全重联变体）、事件驱动程序化（CRONOS/JINTRAC 同选）。

**⑤ 为何选**：程序化锯齿是 0.2 s 级全放电输运模拟的标准做法——自洽 MHD 无法挂
实时步进（成本/耦合复杂度），而 Kadomtsev 全重联+Porcelli 判据+refractory 已把
"周期"与"幅度"两个观测量锁到物理量级（W143→W144 的完整论证：周期从 1–3 步的
数值噪声级修复到电阻扩散时间量级）。
文献支撑（问题 1/2 汇报用）：von Goeler 1974 PRL 33 1201（首测）；Kadomtsev 1975
Sov. J. Plasma Phys. 1 389（机制）；Porcelli 1996 PPCF 38 2163（判据+ITER 应用）；
Hender 2007 NF 47 S128（ITER 基线预期有锯齿）；Yokoyama 2026 NF 66 056036（爬升段）；
Van Mulders 2024 PPCF 66 025007（下降段）——详见 sawtooth_literature_notes.md。

---

## 附录 1：当前全部可调参数总表（数值以代码为准）

| 参数 | 物理意义 | 当前值 | 位置 |
|---|---|---|---|
| F = CHI_BGB_SCALE | BGB 标定放大 | **500**（env 可覆盖；300–600 过渡带） | coefficients.py:40 |
| STIFFNESS_NREF / NMIN | 刚度仿真的参考/钳位密度 | 1e20 / 1e19 m⁻³（10.0/1.0 pne 单位） | coefficients.py:45-46 |
| k_bohm | BGB 开关 | 1 | c_bohm_gbohm_c12 |
| anom_e / anom_i | 新经典/CT 乘子 | 1.0 / 1.0 | en33 |
| key_t11 | χ 模型分支（1=Coppi-Tang） | 1 | en33 |
| CFL_CLAMP | CFL 上界开关（θ=1 下默认关） | 关（env "0"） | solver.py:40 |
| CFL_MAX | suggest_dt 的 CFL 上限 | 0.4 | solver.py:33 |
| RESIDUAL_TOL | 单步残差 >20% → dt 减半 | 0.20 | solver.py:34 |
| T/n 地板 | clamp_limits | 20 eV / 1e17 m⁻³ | solver.py:188 |
| σ_eff（NBI） | 等效慢化截面 | 1.2e-20 m² | config |
| η_cd（NBI） | NBCD 裸效率 | 0.035 A/W | config |
| f_back | NBCD 回流开关 | 1.0 | config |
| d_D/d_T/d_H（NBI） | 束燃料组分 | 1.0/0/0（**DT 束待改 0.5/0.5/0**） | config |
| ρ_dep / w（ECRH） | 沉积中心/半宽 | 0.2 / 0.05 | config |
| c_e2_A（ECCD） | 满功率总驱动电流 | 5.1e5 A（0.51 MA） | config |
| C_NGS（弹丸） | NGS 消融常数 | 8.75e-10 | fueling/pellet.py |
| 弹丸窗口/频率 | 350–400 s @ 8 Hz | 事件亚步 | config |
| track_tau_s | 密度值跟踪时间常数 | 1.0 s | config |
| density.model | 密度演化开关 | evolve | config |
| q_thr / q_after | 锯齿触发/落点 | 0.97 / 1.05 | dina_zyb.py:114 |
| s_crit | Porcelli 剪切阈值 | 0.15 | dina_zyb.py:115 |
| refractory | 最小锯齿间隔 | 150 ms | dina_zyb.py:116 |
| wall_refl | 回旋辐射墙反射（1.5× 开关） | 0 | sources.py 调用侧 |

## 附录 2：M4 路线一览（与本文各条"为何选"呼应）

1. 输运：BGB/刚度替身 → **TGLF 或 Weiland 理论基模型**（接口不变：χ⟨g²⟩ 数组），
   新经典 → NCLASS 全套；
2. NBI：PENCIL 多束/能量谱（fractions 启用）或 NUBEAM 离线查表；
3. ECRH/ECCD：TORAY 查表沉积 + Lin-Liu 局域 η；
4. 辐射：qpr 入方程、线辐射剖面化、Trubnikov 1.5/墙反射统一复核；
5. 密度：粒子扩散（D）+ 对流（V）全方程，台基/ELM 边界；
6. 锯齿：Porcelli 不完全重联选项 + α 粒子瞬态稳定（快粒子）效应；
7. 杂质：zeff 由冻结改演化（含 He 灰排灰）。

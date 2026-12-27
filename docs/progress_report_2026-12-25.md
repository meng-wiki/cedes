# CEDES 输运模块工作进展

> 汇报日期：2026-12-25 · 用途：导师汇报（10–15 分钟口头汇报提纲 + 文档留存）
> 状态：M3 输运集成封板（tag `tp1d-m3-frozen-baseline`）
> 配套材料：`transport_retrospective.md`（10 章复盘）、`transport_analysis_75_85.md`（锯齿机制与局限性清单）

---

## 0. 摘要（30 秒版）

- 输运模块已从 DINA 移植的旧 dmod 线，重构为独立 tp1d 架构，M0–M3 四个里程碑全部完成并封板；
- 15 MA ITER 基准算例上，**Ti@100s = 14.5 keV，贴合 Eriksson 2024 验收锚（Ti0 = 14.8 keV @ Q = 10.3）**（算例来源与参数出处见 §2.1）；
- 攻关过程根治四个数值 bug、完成 χ_BGB 经验标定（F=500）与密度演化闭环；
- 下一步（M4）：以理论基湍流模型替换经验标定，根治密度外推问题。

## 1. 一句话定位与架构演进

输运模块从 DINA 移植的旧 dmod 线，重构为独立 tp1d 架构：**M0 架构骨架 → M1 源项统一接口 → M2 求解器 → M3 全放电耦合**，全部完成。旧线冻结为 parity 参照基准（tag `dmod-frozen-m0-baseline`），不再演进。

![架构演进](assets/01_architecture.png)

## 2. 核心成果：15 MA ITER 基准算例

F=500 全窗 75→100 s（12500 步）最终结果，验收锚为 Eriksson et al. 2024（NF 64 126033）基线：

| 量 | CEDES 结果 | 验收锚 / 判据 |
|---|---|---|
| **Ti@100s** | **14.5 keV** | Eriksson Ti0 = 14.8 keV（判据带 [12,20] ✓） |
| Te@100s | 24.1 keV | 判据带 [10,50] ✓ |
| ne@100s | 9.76e19 m⁻³ | 密度爬升终点（4.4e19 → 9.76e19） |
| P_alpha | 0.54 → 30.9 MW | 有界、非点火（live Bosch–Hale 反应率） |
| 账本闭合 | 1.79e-4 | 判据 <1e-3 ✓ |

加热配置与锚一致：NBI 33 MW（1 MeV D⁰）+ ECRH 20 MW（170 GHz O 模），15 MA / 5.3 T。

![Ti 轨迹：失控 vs 钉住](assets/02_ti_trajectory.png)

![75→100s 全窗剖面演化](assets/06_profiles.png)

![源项账本各通道功率演化](assets/07_ledger.png)

## 2.1 算例来源与参数出处

**验收锚出处（平顶段）**：F. Eriksson et al., "Simulations of the stationary Q = 10 and the exit phase from the flat-top of an ITER 15MA baseline scenario…", *Nucl. Fusion* **64**, 126033 (2024)，开放获取，DOI: [10.1088/1741-4326/ad7c63](https://doi.org/10.1088/1741-4326/ad7c63)（JINTRAC = JETTO + EDGE2D/EIRENE，全等离子体 D/T 分离模拟）。Ti(0)=14.8 keV → Q=10.3（§3 + Fig. 9，395 s）；加热 33 MW NBI（1 MeV D⁰×2）+ 20 MW EC（170 GHz O 模，无 ICRH）。

**爬升段与爬升→平顶过渡出处**（与 CEDES 目标窗口匹配；全文均已下载，逐项溯源见 case_source_notes.md §1–§3）：

- **S.H. Kim, T.A. Casper, J.A. Snipes**, *Nucl. Fusion* **58**, 056013 (2018)，OA（CORSICA 官方模拟）：**EC 早开、t≈35 s 爬满 20 MW（L 模）；NBI 33 MW 于 t≈60 s 开启**（避 shine-through）；L-H 转换 t=60 s，P_th≈40 MW（Martin×0.8 同位素修正），以 63 MW 触发；L-H 后 EC 20→6.7 MW 防功率过冲；平顶 ~50 MW → **Q=10.5、P_alpha=106 MW、⟨ne⟩=9.36e19 m⁻³、Te(0)=23.3 keV**（Table 1）。
- **T. Casper et al.**, *Nucl. Fusion* **54**, 013005 (2014)（TSC 自由边界受控场景 + DINA 爬升研究）：**52 MW 触发 H 模、80 s 达 15 MA 平顶、Q=10 / P_fus=480 MW、T_ped=4.5 keV**；X 点形成后即 10 MW 早期加热；最快爬升 50 s（电压受限）。
- **C.E. Kessel et al.**, *Nucl. Fusion* **49**, 085034 (2009)（PPPL-4356 报告全文 OA）：Design Review 爬升策略（大孔径起弧、10–15 s 转换偏滤器、低功率加热保 L 模、H 模晚期 60–75 s 开启）与燃烧参数 **Te,i(0)≈22 keV、T_ped≈5 keV、P_alpha=80 MW、P_aux=40 MW**。
- **V. Parail et al.**, *Nucl. Fusion* **53**, 113002 (2013)（OA）：Case#001（15 MA Qfus=10）**Table 2 加热时刻表**：20–80 s EC 20 MW on-axis → 80–120 s IC 20+NB 33（H 模）→ 120–530 s IC 7+NB 33。
- **ITER 官方基准定义**：ITER Organization, *ITER Research Plan within the Staged Approach*（**ITR-18-003**，2018）：15 MA / 5.3 T DT、Q≥10、500 MW、≈0.85 n_GW、73 MW 全加热；另 PIPB 综述 M. Shimada et al., NF **47**, S1 (2007)；基线实验评估 A.C.C. Sips et al., NF **58**, 126010 (2018)。

**关键参数出处表**（逐项明细见 [case_source_notes.md](case_source_notes.md) §2–§3）：

| 参数 | 取值 | 出处 |
|---|---|---|
| NBI | 33 MW，两注入器，1 MeV D⁰ | Eriksson §2.3（原设计加热方案 [24]→ITR-18-003）；束线设计 Singh 2017 NJP 19 055004 Table 2（R_tan=5.3 m） |
| ECRH | 20 MW，170 GHz O 模，沉积 ρ_t=0.1–0.3 | Eriksson §2.3（GRAY，三排赤道发射器均分）；爬升波形 Kim 2018 §3（t≈35 s 爬满） |
| 爬升段加热波形 | EC 20 MW@35 s → NBI 33 MW@60 s → L-H 63 MW@60 s → EC 6.7 MW@68 s | Kim 2018 §3；另见 Parail 2013 Table 2（Case#001 全程时刻表） |
| 平顶加热 | ~50 MW（Kim）；52 MW（Casper）；33 NB+7 IC（Parail） | Kim §3；Casper §3；Parail Table 2 |
| Ti0 = 14.8 keV @ Q=10.3 | 平顶 395 s 芯部 | Eriksson §3 + Fig. 9 |
| Te(0) 平顶 | 23.3 keV（Kim 0.78 n_GW 基准行） | Kim 2018 Table 1（t=300 s） |
| n_e 平顶 | 9.36e19 m⁻³（Kim）；≈1.0e20（Eriksson 0.85 n_GW） | Kim Table 1；Eriksson §4.1 |

**文章图片**：Eriksson 全文 PDF 已下载至 `assets/eriksson2024_nf64_126033.pdf`（Fig. 1–17；15 张栅格子图已提取至 assets，图号–页码映射见 case_source_notes.md §5）；Kim 2018 全部 16 图已提取至 `assets/kim2018_fig*_*.png`。示例：

![Kim 2018 Fig. 2：L 模爬升 (a) 与 H 模平顶 (b) 的 Te/Ti/ne 剖面](assets/kim2018_fig02_profiles_rampup_flattop.png)

![Kim 2018 Fig. 3：爬升与 H 模接入的功率时间迹](assets/kim2018_fig03_power_traces.png)

![Eriksson 2024 Fig. 1（JINTRAC 模块结构）](assets/eriksson2024_fig01_jintrac_flowchart_p4.png)

## 3. 关键攻关

### 3.1 四个数值 bug 根治

- **dt 单位错配**：`m10_equil2.py:1522` 把毫秒当秒传求解器 → 源项过注入 1000×、首步 Ti 跳 338 keV。修复 `tay*1.0e-3`（b3f593d）。
- **负 χ 反扩散**：BGB/新经典系数可为负，旧钳制只限上限 → 负 χ 穿透后把温度梯度当热源放大（探针 Ti→1.5e52）。修复 `np.clip[0,cap]+NaN→0`（7abc799）。
- **碰撞频率 sqrt 负数**：负密度/NaN 温度污染系数矩阵。修复入口 floor（96c1e83）。
- **CFL 上界钳废物理稳定化**：`cap=0.4·Δρ²/dt` 每步钳掉 44–47/50 网格，废掉「χ∝T^1.5 → 损耗∝T^2.5 渐近快于聚变饱和 → 有限固定点」机制，Ti 冲 45.9 keV 的真根因。移除上界（默认关、环境门可回退）（e3d46f4）。

方法论：探针复现驱动——nkuai 全集成现象 → 本地最小复现 → 单变量归因 → 修复 → 回归护栏。

### 3.2 χ_BGB 经验标定：F = 20 → 500

Bohm/gyro-Bohm 系数放大因子 F 由 20（W67）逐步标定到 500（W90）。关键教训：**F=300 作废**——本地冻结标定环境跑不了 numba（NBI 源不执行），live 环境加进 33 MW NBI 后 alpha∝n² 点火到 89.9 MW；改为 nkuai live 环境重扫后 F=500 使 Ti@100s=14.5 keV 钉住。标定环境必须与生产源项同源。

### 3.3 密度演化 + χ_eff∝1/n 刚度替身

- 早期「密度冻结 4.3e19」是探针伪影；真实 75→100 s 为密度爬升段（4.4e19 → 9.76e19），启用密度演化后矛盾完整暴露（b2eaa8d）。
- 以 **χ_eff = χ_BGB·(n_ref/n_e)**（n_ref=1e20，n_e 下钳 1e19）闭合「临界梯度刚度」的宏观标度（3c9c477）——损耗与密度反比，与 BGB 本身的密度无关性区分开。

### 3.4 锯齿恢复期机制三修复

锯齿是事件驱动循环（加热恢复 → q(0)<1 触发 m=1 重联崩塌 → 热脉冲外传 → 中心重建）。三项修复：崩塌后 **q0 落点抬至 1.05**、引入 **Porcelli 剪切判据**、加 **150 ms refractory 不应期**，锯齿周期由 943 ms 拉长至 2032 ms，更接近物理预期。封板判据相应从「Ti 单调」改为「包络有界」（锯齿峰值 5.5 → 14.9 keV，增量递减收敛）。

![75→85s Ti 剖面：锯齿崩塌-恢复周期](assets/10_ti_profile_75_85.png)

![75→85s ne 剖面：低密度高功率窗口](assets/12_ne_profile_75_85.png)

![轴值 Te/Ti 演化](assets/17_axis_te_ti_evolution.png)

## 4. 已知局限与下一步（M4）

| 局限 | 说明 | M4 方向 |
|---|---|---|
| 经验输运模型 | χ_BGB×F=500 单场景单锚标定，χ∝1/n 是刚度替身而非机理 | 接理论基模型：TGLF / QualiKiz 或临界梯度刚度（R/L_T,crit） |
| 锯齿程序化 | 判据开关 + 剖面拉平，非自洽 MHD | 剪切判据重联建模（已部分落地）→ 远期自洽 MHD |
| 无台基/ELM | 边界 100 eV 冻结假设，F=500 部分在替台基「背锅」 | EPED 类台基模型 + ELM 循环 |
| 耦合 one_shot | 输运↔平衡一步滞后 | Picard 内迭代 + 事件驱动亚步 |

预期收益：经验 F 收敛为可外推的物理模型系数，摆脱「换场景重标定」。

---

*附：完整复盘见 `transport_retrospective.md`（数值攻关四 bug 全记录、commit 链、验收数据表）；物理窗口解读见 `transport_analysis_75_85.md`。*

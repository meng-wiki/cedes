# 15MA ITER 基准算例：来源与参数出处溯源（v2）

> 更新日期：2026-12-25（W151 重调研版）· 用途：供「输运模块工作进展」汇报与文档留存
> 配套全文：`assets/eriksson2024_nf64_126033.pdf`（OA）；workspace 根目录另有 `kim2018.pdf`、`parail2013.pdf`、`casper2014_j.pdf`（均完整全文）
> 提取全文文本：workspace 根 `kim2018.txt`、`parail2013.txt`、`casper2014_j.txt`、`casper2010_fec.txt`

## 0. 定位修正（W151 结论）

- Eriksson 2024 的重心是**平顶稳态 + 退出段（exit/ramp-down）**：加热波形（403.5 s 起 NBI 线性退出、EC 保留 10 MW）与 H–L 转换细节集中在退出期，与 CEDES 目标窗口（**爬升段 + 爬升→平顶过渡 + 平顶段**）匹配有限。
- 补调研结论：爬升段 + 平顶段参数最完整的公开文献是 **Kim 2018**（CORSICA，ITER Organization 官方）、**Casper 2014**（TSC 自由边界控制 + DINA 爬升研究）、**Parail 2013**（JINTRAC+CREATE-NL，含 Case#001 加热时刻表）；**Kessel 2009**（Design Review 基线，PPPL-4356 报告全文 OA）给出爬升策略与燃烧参数。
- Eriksson 2024 仍保留为 CEDES **平顶验收锚**出处（Ti0 = 14.8 keV @ Q = 10.3）。

## 1. 首选文献（爬升 + 平顶，均取得全文）

1. **S.H. Kim, T.A. Casper, J.A. Snipes**, "Investigation of key parameters for the development of reliable ITER baseline operation scenarios using CORSICA", *Nucl. Fusion* **58**, 056013 (2018)，OA。DOI: [10.1088/1741-4326/aab034](https://doi.org/10.1088/1741-4326/aab034)。自由边界 CORSICA 端到端模拟（爬升→进入燃烧→平顶→退出→H–L），73 MW 总加热 = 33 MW D-NB（1 MeV）+ 20 MW IC（53 MHz）+ 20 MW EC（170 GHz）；束沉积/CD（含一阶轨道损失）、TORIC5、TORAY-GA。作者声明该参考场景非最终 ITER 基线，但爬升段加热波形（§3）是最完整公开版本。**平顶结果（t=300 s）**：Q=10.5、P_alpha=106 MW、H98≈1.0、⟨ne⟩=9.36e19 m⁻³（0.85 n_GW 时芯部、peaking 1.04）、台基顶 4.7 keV / 132 kPa、Zeff≈1.4、非感应份额 33%（I_NB 1.8 MA + I_bs 3.0 MA）。
2. **T. Casper, Y. Gribov, A. Kavin, V. Lukash, R. Khayrutdinov, H. Fujieda, C. Kessel** (for ITER Org & DAs), "Development of the ITER baseline inductive scenario", *Nucl. Fusion* **54**, 013005 (2014)。DOI: [10.1088/0029-5515/54/1/013005](https://doi.org/10.1088/0029-5515/54/1/013005)。TSC 自由边界受控端到端场景：Coppi–Tang 输运（全截面 φ∈[0,1]，快而稳），NCLASS 自举，α 密度产率方程，Zeff≈1.8；**52 MW 加热触发 H 模**（不施加 L-H 功率定标律）、存储能反馈在 100→130 s 调节辅助加热平滑进入燃烧、80 s 达 15 MA 平顶；结果 **Q=10、P_fusion=480 MW、T_ped=4.5 keV（√φ≈0.95）**；X 点形成后立即施加 **10 MW 早期加热**降电阻性磁通损失；DINA 爬升研究：最快爬升 50 s（电压受限）、早期偏滤器转换@≈3.5 MA、爬升期 4 MW、52 MW 点火、66 s 降段；标称降段两阶段（H 模 15→10 MA 保持 q95≈3 → L 模偏滤器至 1.4 MA，60–300 s）。
3. **C.E. Kessel et al.**, "Development of ITER 15 MA ELMy H-mode Inductive Scenario"（IT/2-3，FEC 2008；PPPL-4356 报告全文 OA：<https://www.osti.gov/servlets/purl/939580>）；期刊版 *Nucl. Fusion* **49**, 085034 (2009)。DOI: [10.1088/0029-5515/49/8/085034](https://doi.org/10.1088/0029-5515/49/8/085034)。2007–08 Design Review 基线开发（TSC/DINA/CORSICA 自由边界演化）。**爬升策略**：大孔径起弧（小半径 1.7–2.0 m 很早建立）、80–100 s Ip 爬升中 **10–15 s 即转换偏滤器**、转换时即开低功率加热保 L 模、**H 模在爬升末段晚期开启（60–75 s）**；磁通需求 202–225 Vs（纯欧姆 250 Vs）。**燃烧期标称参数**：Ip 15 MA / BT 5.3 T / R 6.2 m / a 2.0 m / κ 1.85，**Te,i(0)≈22 keV、T_ped≈5 keV、T(0)/⟨T⟩v≈2.5、n20(0)=1.05、li(3)=0.8、βN=1.8、P_alpha=80 MW、P_aux=40 MW**。
4. **V. Parail et al.**, "Self-consistent simulation of plasma scenarios for ITER using a combination of 1.5D transport codes and free-boundary equilibrium codes", *Nucl. Fusion* **53**, 113002 (2013)。DOI: [10.1088/0029-5515/53/11/113002](https://doi.org/10.1088/0029-5515/53/11/113002)，arXiv:1310.8437（OA，UKAEA）。JINTRAC+CREATE-NL 链（Case#001 = 15 MA Qfus=10 参考基线）。**Table 2 加热时刻表**（见 §2 表）。优化爬升（Cases #008–010）：diverted@4 MA、0.3 MA/s、低加料 0.25 n_GW、宽沉积 on-axis ECRH + 过 shine-through 限后加 16.5 MW NB、P_aux 恰低于 P_LH、L-H 在爬升末。**Table 1**：R0 6.2 m / a 2.0 m / 5.3 T / 平顶 15 MA / f_GW 80–85% / αc 1.7–1.9 / ETB 6–8 cm。输运：L 模 Bohm/gyroBohm 无非局域乘子（与 CEDES χ_BGB 同源模型）。
5. **F. Eriksson et al.**, "Simulations of the stationary Q = 10 and the exit phase from the flat-top of an ITER 15MA baseline scenario…", *Nucl. Fusion* **64**, 126033 (2024)，OA。DOI: [10.1088/1741-4326/ad7c63](https://doi.org/10.1088/1741-4326/ad7c63)。**CEDES 平顶验收锚出处**：Ti(0)=14.8 keV → Q=10.3（§3 + Fig. 9，395 s）；33 MW NBI（1 MeV D⁰×2）+ 20 MW EC（170 GHz O 模）无 ICRH（§2.3）；平顶 0.85 n_GW≈1.0e20 m⁻³（§4.1）；退出期 403.5 s 起 NBI 10 s 线性归零、EC 留 10 MW 至 ~7 MA（§4.2）。JINTRAC = JETTO + EDGE2D/EIRENE，PENCIL/GRAY/NCLASS/EDWM/ESCO，全等离子体 D/T 分离处理（本文特色）。

## 2. 爬升段参数出处（逐项）

| 参数 | 取值 | 出处 |
|---|---|---|
| ECRH 爬升波形 | 早开、t≈35 s 爬满 20 MW（L 模） | Kim 2018 §3（摘要同步表述） |
| NBI 开启时刻 | t≈60 s（密度够高避 shine-through） | Kim 2018 §3 |
| ICRH | 仅平顶全尺寸时用 | Kim 2018 §3；Parail Table 2（80–120 s：20 MW IC） |
| L-H 转换 | t=60 s；P_th≈40 MW（Martin×0.8 同位素修正，P_th,DT=0.8×P_th,D）；以 63 MW（10 IC+33 NB+20 EC）触发 | Kim 2018 §3、Table 1 注 |
| 进入燃烧功率管理 | L-H 后 EC 20→6.7 MW（t=68 s）防输入功率过冲 | Kim 2018 §3 |
| 过渡段平滑 | 存储能反馈调辅助加热 100→130 s | Casper 2014 §3（Fig. 4a） |
| 早期加热 | X 点形成后即 10 MW（降电阻性磁通损失） | Casper 2014 §3；Kessel 2009（爬升策略） |
| 偏滤器转换 | ~10–15 s（Ip 爬升 80–100 s 内）；DINA 版 @≈3.5 MA | Kessel 2009；Casper 2014 §5 |
| H 模开启时机 | 爬升末段晚期（60–75 s） | Kessel 2009 §2 |
| 电流爬升率 | 0.3 MA/s（优化）；0.18 MA/s（混合）；最快 50 s（电压受限）；80 s 达 15 MA（Casper/Kessel） | Parail §4；Casper §5；Kessel §2 |
| 爬升期密度 | L 模 50% n_GW（抛物线，peaking 1.3）；优化爬升 0.25 n_GW | Kim 2018 §3；Parail §4 |
| 加热波形总表 | 1.3–20 s 无；20–80 s EC 20 on-axis；80–120 s IC 20+NB 33；120–530 s IC 7+NB 33（15 MA H 模） | Parail 2013 **Table 2**（Case#001） |

## 3. 平顶段参数出处（逐项）

| 量 | 取值 | 出处 |
|---|---|---|
| Ti(0) | **14.8 keV** | Eriksson 2024 §3 + Fig. 9（395 s） |
| Te(0) | **23.3 keV**（0.78 n_GW 基准行；密度扫描 23.6→22.4） | Kim 2018 **Table 1**（t=300 s） |
| Te,i(0)（Design Review 燃烧参数） | ≈22 keV，T_ped≈5 keV，T(0)/⟨T⟩v≈2.5 | Kessel 2009 §1 |
| Q | 10.3（Eriksson）；10.5（Kim）；Q=10 & P_fus=480 MW（Casper）；Qfus~10（Parail） | 各文见上 |
| P_alpha / P_fus | 106 MW（Kim）；P_fus 480–500 MW；Design Review P_alpha=80 MW | Kim §3；Casper §3；Kessel §1 |
| P_aux | ~50 MW（Kim）；52 MW（Casper）；40 MW（Kessel Design Review）；Parail 平顶 33 NB+7 IC=40 MW | Kim §3；Casper §3；Kessel §1；Parail Table 2 |
| ⟨n_e⟩ | 9.36e19 m⁻³（0.78 n_GW）；0.85 n_GW≈1.0e20（Eriksson）；n20(0)=1.05 | Kim Table 1；Eriksson §4.1；Kessel §1 |
| 台基 | 4.7 keV / 132 kPa @ρtor≈0.94（EPED1）；4.5 keV@√φ≈0.95（Casper） | Kim §3；Casper §3 |
| 其他 | Zeff≈1.4、li(3)=0.71、f_NI=33% | Kim §3（平顶） |

## 4. 官方与历史来源

| 文献 | 作用 |
|---|---|
| ITER Organization, *ITER Research Plan within the Staged Approach (Level III – Provisional Version)*, **ITR-18-003**（2018-09-17；2024-04 更新版 <https://www.iter.org/technical-reports>） | 官方基准定义：15 MA/5.3 T DT、Q≥10、500 MW、≈0.85 n_GW、73 MW 全加热；Eriksson [24]（33 MW NBI+20 MW EC 原设计加热方案）出处 |
| M. Shimada et al., *Nucl. Fusion* **47**, S1 (2007) PIPB 综述。DOI: [10.1088/0029-5515/47/6/S01](https://doi.org/10.1088/0029-5515/47/6/S01) | 设计参数总表 |
| ITER Physics Basis, *Nucl. Fusion* **39**, 2175 (1999) | 1999 版 IPB |
| A.C.C. Sips et al., "Assessment of the baseline scenario at q95 ~ 3 for ITER", *Nucl. Fusion* **58**, 126010 (2018)。DOI: [10.1088/1741-4326/aade57](https://doi.org/10.1088/1741-4326/aade57) | ITPA 基线实验库：Q=10、P_fus 500 MW、βN 1.8、H98(y,2)=1 |
| ITER-FEAT Director's Report（INIS s0spp-pzh27，2001）：PRETOR/ASTRA 1.5D，XPF→EOB，**平顶 33 MW NB + 7 MW RF → ~400 MW 聚变功率（Q=10）** | Parail Table 2 平顶加热组合（33 NB+7 IC）的历史前身，交叉佐证 |
| S.H. Kim et al., "Exploration of ITER operational space with as-built stiffness of central solenoid modules", *Nucl. Fusion* **64**, 016037 (2024)。DOI: [10.1088/1741-4326/ad0c81](https://doi.org/10.1088/1741-4326/ad0c81) | CS 实际刚度重开发的最新 15 MA 基线 |
| M.J. Singh et al., "Heating neutral beams for ITER…", *New J. Phys.* **19**, 055004 (2017)。DOI: [10.1088/1367-2630/aa639d](https://doi.org/10.1088/1367-2630/aa639d) | NBI 束线设计：16.7 MW/束线、1 MeV D、R_tan=5.3 m、−49.2 mrad（Table 2） |
| A.R. Polevoi et al., *Nucl. Fusion* **53**, 123026 (2013)。DOI: [10.1088/0029-5515/53/12/123026](https://doi.org/10.1088/0029-5515/53/12/123026) | 加热窗口：DT 5.3 T/15 MA 总辅助功率 40–73 MW（Table 1） |

## 5. 图件清单与获取状态

**Eriksson 2024**（`assets/eriksson2024_nf64_126033.pdf`，17 页）：Fig. 1–17 齐全；15 张栅格子图已提取至 `assets/eriksson2024_fig*_p*.{jpg,png}`；Fig. 9（Ti=14.8 keV 芯部剖面）等 1D 曲线为矢量，请查 PDF 第 11 页。

**Kim 2018**（`kim2018.pdf`，18 页）：全部 16 张图已提取为栅格图（`assets/kim2018_fig01…fig16_*.png`）。关键：
- `kim2018_fig02_profiles_rampup_flattop.png` — **Fig. 2 Te/Ti/ne 剖面：(a) L 模爬升 (b) H 模平顶**（爬升段剖面最佳出处）
- `kim2018_fig03_power_traces.png` — Fig. 3 P_sep / P_alpha / P_th 时间迹（爬升 + H 模 access）
- `kim2018_fig13_hcd_combos.png` — Fig. 13 六种加热组合对比（Paux 46.1–62.9 MW，Q 11.2→8.8）

**Parail 2013 / Casper 2014 / Kessel 2009**：图均为矢量（Parail 全 23 页无嵌入栅格图），请直接查 PDF（workspace 根 `parail2013.pdf`、`casper2014_j.pdf`；Kessel 全文见 OSTI purl/939580）。

## 6. CEDES 验收锚对照（F=500 封板值）

| 量 | CEDES（75→100 s，F=500） | 文献锚（平顶目标值） | 锚出处 |
|---|---|---|---|
| Ti | Ti@100s = 14.5 keV | Ti(0) = 14.8 keV | Eriksson §3 + Fig. 9 |
| Te | Te@100s = 24.1 keV | Te(0) = 23.3 keV（Kim 0.78 n_GW 行）；≈22 keV（Kessel 燃烧参数） | Kim Table 1；Kessel §1 |
| n_e | 9.76×10¹⁹ m⁻³（爬升终点） | 9.36e19（Kim）– 1.0e20（Eriksson 0.85 n_GW） | Kim Table 1；Eriksson §4.1 |
| 加热 | 33 MW NBI + 20 MW EC | 33 MW NBI + 20 MW EC（Eriksson）；平顶组合见 Kim/Parail | Eriksson §2.3 |
| 账本闭合 | 1.79×10⁻⁴ | —（内部判据 <1×10⁻³） | m2_solver_spec |

说明：CEDES 当前窗口 75–100 s 对应 Kim 2018 序列中 L-H 转换（t≈60 s）之后的 H 模早期段（其图 2a/3 即该窗口），故爬升→平顶过渡的参数参考 Kim 2018 最贴切；严格同窗口对比需待 CEDES 覆盖 300–500 s 平顶。

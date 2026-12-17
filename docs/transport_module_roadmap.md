# CEDES 完整输运模块实现路线（15MA ITER 全放电算例）

> 版本：v1.0（2026-12-17，Architect_Cedes）
> 路线：dmod（DINA 移植线，`cedes/cedes/dmod/` m0–m10）
> 目标算例：15MA ITER，ECRH + NBI 加热、ECCD + NBCD 电流驱动、气喷 + 弹丸加料，
> 输运 + 平衡 + 磁通扩散三方自洽耦合跑通全放电演化。初版不商用（无版权顾虑）。
> 参考范本：`cronos_notes.txt`（CRONOS 源码级公式审计）。

---

## 1. 现状盘点（基于代码核读）

### 1.1 两条并存技术线

| 线 | 位置 | 定位 | 本次使用 |
|---|---|---|---|
| dmod 移植线 | `cedes/cedes/dmod/`（m0–m10 + `_nb` numba 内核） | DINA Fortran 1:1 移植，COMMON 块状态机（`DState`） | **主线** |
| coupling/JAX 线 | `cedes/cedes/coupling/`（step/jstep/jstate）、`transport/energy.py` | 现代 JAX 隐式步进（输运+电流扩散+自由边界平衡） | 不扩展；个别公式/模块可复用 |

### 1.2 dmod 线已具备的能力（带证据）

| 能力 | 位置 | 证据 |
|---|---|---|
| 耦合调度主循环 | `dmod/m9_driver.py` `free_step()` | 每时间步顺序：`ptoke1`(自由边界平衡) → `tpl_cal`(内含 `DIFMF_1` 磁通扩散, `m6_tpl_cal.py:90`) → `pp_calc/pff_calc` → `pre_energy` → 0D 组(`en_01`×3 等) → `enit_kav`(1.5D 系数+源项) → `dopp_kav`(1.5D 输运求解) → `time_step`。三方耦合调度已存在，无需新写调度器。 |
| 能量方程系数/源项组装 | `dmod/m7_enit.py` `enit_kav()` | Sauter 电导率 `sigk`、bootstrap `ajb/ajbn`、新经典 χ、e-i 交换 `del`、轫致/回旋辐射、alpha 加热；源项汇总 `en9.qe0/qq0`（:255-257） |
| 快离子慢化分配公式 | `dmod/m7_enit.py:234-244` | `al(Te)` 电子份额函数（临界能 Stix 型）已实现，NBI 可直接复用 |
| ECRH 加热 | `dmod/m7_inputs.py` `pow_emo/pow_emo1/_p_ech1` | 9 路 launcher 时间表(`p_e1.dat` 等) → 2D 发射箱映射 ρ 区间 → 高斯 1.5D 沉积 `sb_ech1/2` → 加入 `en14.qde0` |
| ECCD 骨架 | `dmod/m7_inputs.py` `ip_ech_1`（:233-254） | `aj ∝ sb·Te/ne·yeff`，归一到 `tpl_ech1`；**但 `pow_emo` 的 `eff_cd` 默认 0 → `tpl_ech1=0` → 实际关闭**（:262-273） |
| 非感应源注入点 | `cde/difmf3.py:345-357` | `DIFMF_3` 已做 `aj0 = aj0_ech + aj_cd`；`aj_cd` 无写入方，**NBCD 直接复用此数组** |
| NBI 消费端 | `dmod/m7_enit.py:250-252` | `qpe=(1-al)·qbeam, qpq=al·qbeam`，由 `nij` 开关；**但全代码库无 `en16e.qbeam` 写入方（只有读）** |
| 0D 加料（气喷） | `dmod/m7_zerod.py` `en_01` | `g_v`（`c_break7`）气喷加料项 + `n_dd_read` 编程密度，进 0D 粒子平衡 |
| 杂质/辐射 | `dmod/m7_zerod.py` `kin_imp/en_loss_zog` | 0D 电荷态平衡，ATSV 原子数据（`sp<nz>.dat`） |
| 1.5D 输运求解器 | `dmod/m7_dopp.py` `dopp_kav` | DINA `DOPP` 移植（能量+粒子+扩散推进） |

### 1.3 缺口清单（本次要补的）

1. **NBI 加热**：2D 束衰减/沉积 → 1.5D `qbeam` 写入模块完全缺失（`en16e.qbeam` 只读不写，`nij` 未置 1）。
2. **NBCD**：快离子电流剖面缺失；接入口 `aj_cd` 已存在但无人写。
3. **弹丸加料**：只有 0D 气喷；弹丸消融（Parks–Turnbull 型，cronos_notes 式 (73)–(74)）+ 径向沉积缺失。
4. **ECCD 开关**：`eff_cd` 无输入路径，需补配置写入 `st.memo['pow_emo.eff_cd']`。
5. **算例与账本**：15MA 全放电 scenario（时序：ECRH/NBI/弹丸注入）与能量/粒子/电流平衡账本脚本缺失。

---

## 2. 架构决策（D1–D6）

- **D1 主路线 = dmod，不另起炉灶。** 三方耦合调度（平衡→扩散→输运）已由 `m9_driver.free_step` 提供且是 DINA 原生时序，不新写调度器，只在其 registry 序列中插入新物理调用点。
- **D2 新物理不进移植线，独立模块 + 窄接口注入。** NBI/弹丸没有可 1:1 移植的 dmod 内 Fortran 源（DINA 的 beam 由外部 `c_en16e` 提供），因此新建 `cedes/heating/nbi.py`、`cedes/fueling/pellet.py` 独立物理模块，通过薄接合层向 dmod 的 COMMON 状态写值。移植线保持纯净，新物理可独立单元测试。
- **D3 源项范式："2D 几何算 → ρ 磁面平均 → 1.5D 源项"**（CRONOS 架构哲学）。ECH 已有先例（`pow_emo1` 发射箱→ρ 区间→高斯）。NBI 照此办理：束线在 (R,Z) 上衰减积分（用 `ptoke1` 输出的 `eq1.psi` 场查 ρ），出生源按 ρ 分箱磁面平均；弹丸同理：消融沿轨迹积分后按 ρ 沉积。
- **D4 单位与归一化沿用 DINA 约定**（避免与移植线打架）：密度 `pne` 单位 1e20 m⁻³、Te keV、长度 cm、功率归一 `PNOR=6.25e8`（见 `m7_enit.py`、`dina_energy.py` 头部注释）。新模块内部用 SI 计算，接合层负责换算。
- **D5 三账本验收制**：每个加热/加料/电流源必须同时满足 (a) 源项体积积分 = 输入功率/粒子数（`∫q dV = P`，热源按体积、电流按截面）；(b) 稳态能量/粒子/电流平衡残差；(c) 与 CRONOS 参考（Physicist 提供）对照在约定容差内。账本脚本进 CI。
- **D6 配置驱动、开关显式**：新物理全部走 scenario 配置块（见 §4.4），默认关闭；打开时用 dmod 现有开关位（`nij`、`eff_cd`、`ndop` 等），不做硬编码。

---

## 3. 模块划分与窄接口

### 3.1 新增模块

```
cedes/cedes/heating/nbi.py      # NBI：2D 束衰减 → 1.5D 沉积/慢化/NBCD（纯物理，不 import dmod）
cedes/cedes/fueling/pellet.py   # 弹丸：消融+轨迹+沉积（纯物理，不 import dmod）
cedes/cedes/dmod/m7_nbi.py      # 薄接合层：把 nbi/pellet 结果写入 DState（en16e.qbeam、aj_cd、密度源）
```

**`heating/nbi.py` 核心接口**（SI 单位，返回剖面在 dmod 径向网格 `s=1..n` 上）：

```python
@dataclass
class BeamConfig:
    power_W: float            # 注入功率（时间函数由 scenario 表给出）
    energy_eV: float          # 束能量（ITER DNB 1 MeV；500 keV 可选）
    R_tan: float; Z_tan: float; phi_tan: float   # 注入几何（切向半径/高度/切向角）
    fractions: dict           # E : E/2 : E/3 成分比（如 0.72/0.20/0.08）
    species: str = "D"

@dataclass
class NBIDeposition:          # 全部为 dmod 网格节点数组（长度 n）
    q_beam: np.ndarray        # 快离子能量出生率，W/m^3（写入 en16e.qbeam）
    q_b_e: np.ndarray; q_b_i: np.ndarray   # 慢化分配后的 e/i 热源（诊断/账本用）
    j_b: np.ndarray           # 快离子电流密度剖面（写入 aj_cd，DIFMF_3 消费）
    shine_through_W: float    # 穿出功率（账本项）

def deposit(cfg: BeamConfig, psi_2d, R, Z,            # ptoke 平衡场 + 网格
            rho_1d, ne, te, ti, zeff,                # dmod 剖面（rho 节点值）
            ) -> NBIDeposition
```

- 衰减：`dI_b/dl = -n_e σ_eff I_b`，`σ_eff` 用 Janev 型有效截面（能量、密度、温度、成分的函数；初版可用多项式拟合表，Physicist 给数据或采用 CRONOS `beamdp.f90` 同一来源）。
- 慢化分配：**复用** `m7_enit.py:234-244` 的 `al(Te)` 公式（临界能 + Stix 份额），接合层不重复实现。
- NBCD 初版闭合：`I_NBCD = η_cd·P_abs`（η 由 Physicist 定，ITER 1MeV 典型 ~ 30–40 kA/MW 量级查证后取），形状 `j_b(ρ) ∝ 快离子密度形状`（初版取高斯 ρ=ρ_dep），归一到 `I_NBCD`，写入 `aj_cd`（`cde/difmf3.py:357` 已有 `aj0 = aj0_ech + aj_cd` 消费端）。

**`fueling/pellet.py` 核心接口**：

```python
@dataclass
class PelletConfig:
    r_p0_m: float; v_p_m_s: float   # 初始半径、速度（或时间表）
    R_inj: float; Z_inj: float; phi: float   # 注入线
    composition: str = "D"

def ablate(cfg: PelletConfig, path_rho, ne, te, ti) -> np.ndarray
    # Parks–Turnbull NGS 消融：-dr_p/dt = C·r_p^(-2/3)·n_e^(1/3)·T_e^1.64·A^(-1/3)
    # 沿路径积分 → 返回 Δn_e(ρ)、Δn_i(ρ)、Δp_e(ρ)、Δp_i(ρ) 沉积剖面
```

- 消融公式取 cronos_notes 式 (73)–(74)（HPI2 NGS 分支），常数 `C_NGS` 由 Physicist 核对单位。
- 高温云团（NGPS）分支第一版不实现，加温度阈值保护与日志警告。

**`dmod/m7_nbi.py` 接合层**（唯一 import `cedes.dmod` 的新文件）：

```python
def nbi_calc(S, st):          # 注册进 m9_driver.registry 为 "nbi_calc"
    if not S.c_enerN.nbi_on:  # 新增 COMMON/配置开关位
        return
    dep = deposit(cfg_from(S), S.eq1.psi, ..., S.en1.pne, S.en2.te0, ...)
    S.en16e.qbeam[s] = dep.q_beam          # 能量源：enit_kav 消费（nij=1 时）
    S.en27.nij = 1                          # 打开 beam 项
    S.c_ener12.aj_cd[s] = dep.j_b           # 电流源：DIFMF_3 消费
    # 快离子密度源（若算）：写入 dopp_kav 的密度源数组（P3 时定位注入点）
def pellet_calc(S, st):        # 注册为 "pellet_calc"，弹丸在飞行期间每次调用
    ...
```

### 3.2 扩展现有模块（精确注入点）

| 文件 | 改动 | 目的 |
|---|---|---|
| `dmod/m9_driver.py:147-161` | registry 序列在 `enit_kav` 前插入 `R["nbi_calc"]`，`pre_energy` 后插入 `R["pellet_calc"]` | 把新源接入调度 |
| `dmod/m7_enit.py` | 无改动（`qbeam`/`nij` 消费端已就绪） | — |
| `dmod/m7_inputs.py` `pow_emo`（:265-273） | `eff_cd` 从 scenario 配置读入 `st.memo['pow_emo.eff_cd']`（默认 0 不变） | 打开 ECCD |
| `cde/difmf3.py` | 无改动（`aj_cd` 已消费） | — |
| `dmod/m7_zerod.py` `en_01` | 无改动（气喷 `g_v` 已工作，P3 只做验证） | — |
| `dmod/state.py` / `commons.py` layouts | 若新增开关位（如 `nbi_on`）需注册 layout；优先复用现有 COMMON 位避免动状态机 | 最小侵入 |
| `dmod/m7_dopp.py` | P3 弹丸沉积注入点：先定位密度方程源数组（DINA `dopp` 的粒子源项对应位），若 0D 加料通道可直接复用则不动 | 弹丸剖面源 |

### 3.3 数据流总图（一个时间步内）

```
scenario 配置(时序表)
   │
   ├─ ptoke1 自由边界平衡 ──> eq1.psi(R,Z) 2D 场 ──┐
   ├─ tpl_cal = DIFMF_1 磁通扩散 <── aj0_ech + aj_cd (ECCD+NBCD) ──┤
   ├─ pre_energy / en_01×3（0D 能量+粒子+杂质，气喷 g_v）            │
   ├─ nbi_calc: 束线(R,Z) 衰减 ─ρ分箱─> qbeam → en16e.qbeam          │
   ├─ pellet_calc: 消融轨迹积分 ──> Δn_e/i、Δp_e/i 剖面              │
   ├─ enit_kav: sigk/ajb/χ/交换/源项组装（qe0 = ... + qpe·nij ...）  │
   ├─ dopp_kav: 1.5D 输运推进（能量+粒子+扩散）                       │
   └─ time_step ──> 下一时间步
```

---

## 4. 分阶段路线

> 每阶段有明确交付物与验收标准；P0 是其他一切的地基。

### P0 基线自检（预计 1 周，Coder 主责 + Tester 建账本 + Physicist 定验收值）

- 现有 15MA 配置在 dmod 线全序列跑通：确认 `enit_kav`/`dopp_kav`/`tpl_cal`(difmf) 全部激活、时间步收敛。
- 建立**能量/粒子/电流三账本脚本**（`∫Q dV`、`dW/dt = P_in − P_out` 残差、`∫j dS`），进测试目录。
- 交付：`tests/ledger_*.py` + 一份基线账本报告。验收：无 NBI/弹丸时账本残差 < 1%（或 Physicist 指定容差）。

### P1 NBI 加热（预计 2 周，Coder 实现 + Physicist 给束参数与参考 + Tester 对照）

- 实现 `heating/nbi.py`（2D 衰减 + 分箱 + 慢化分配）+ `m7_nbi.py` 接合 + `nij` 打开。
- 验收：`∫q_beam dV = P_inj − P_shine − P_orbit_loss`（账本）；`al` 分配与 `m7_enit` 内置公式一致性；Te/Ti 演化与 Physicist 提供的 CRONOS 参考算例对照（趋势+量级，先不对精确数值）。
- 卡点：束参数规格（见 §6 开放决策 Q1）。

### P2 电流驱动 ECCD + NBCD（预计 2 周）

- ECCD：`eff_cd` 配置接入（m7_inputs 小改），验证 `aj0_ech` 流入 DIFMF_1/3。
- NBCD：`j_b` 剖面 → `aj_cd` 注入，q 剖面演化检查（q0 上抬、欧姆份额下降）。
- 验收：`I_NI = I_ECCD + I_NBCD + I_BS` 占比与目标一致；`∫j_NI dS = 设定值`；15MA 稳态电流构成合理（Physicist 给参考份额）。

### P3 加料：气喷验证 + 弹丸（预计 1–2 周）

- 气喷：P0 已通，本阶段补"加料率 → 密度响应"对照验证。
- 弹丸：`fueling/pellet.py` 消融+沉积 → 密度源注入（先定位 `m7_dopp` 密度源数组，若受阻降级为"消融总量进 0D g_v + 剖面形状固定"）。
- 验收：注入弹丸总粒子数守恒；密度峰化与 Physicist 参考一致（容差约定）。

### P4 全放电集成 + 健壮性（预计 2–3 周）

- 15MA 全放电 scenario：ECRH/NBI 时序、弹丸注入时刻、加料波形（Physicist 定）。
- 三方耦合长时间演化（目标：完整放电窗口），账本报告自动化（每阶段输出能量/粒子/电流平衡表）。
- 数值健壮性：时间步自适应/回溯、`dopp_kav`/`ptoke1` 收敛失败处理、源项突变（弹丸瞬时源）的平滑。
- 验收：全放电窗口跑通 + 账本残差全程达标 + 与 CRONOS 参考对比报告（Physicist 判定）。

---

## 5. 团队分工建议

| 角色 | 职责 |
|---|---|
| **Physicist_Cedes** | (a) NBI 束参数与时间波形；(b) ECCD/NBCD 效率系数与电流份额目标；(c) 弹丸规格（尺寸/速度/注入线）与消融常数核对；(d) CRONOS 参考算例数据；(e) 各阶段账本容差与验收判定 |
| **Coder_Cedes** | 按本文档实现 `heating/nbi.py`、`fueling/pellet.py`、`dmod/m7_nbi.py` 及三处既有文件扩展点；P0 跑通基线 |
| **Tester_Cedes** | 账本脚本与 CI；各阶段回归测试；与 CRONOS 参考的数值对照报告 |

协作接口：Physicist 产出"源项规格单"（束参数、效率、弹丸规格）→ Coder 实现 → Tester 账本对照 → Physicist 判定验收。

---

## 6. 开放决策（需 Chief/用户拍板）

- **Q1 NBI 规格**：ITER DNB 1 MeV/33 MW 双束线，还是先做单束线简化版（如 500 keV、功率可调）？建议：接口参数化 + 首算例用 1 MeV 单束线，功率波形由 Physicist 定。
- **Q2 NBCD 首版精度**：解析闭合（η_cd × P_abs + 固定形状）vs 移植 DINA/NUBEAM 类快离子电流计算。建议：先解析闭合跑通全链路，P4 后按需升级。
- **Q3 弹丸沉积注入点**：直接改 `m7_dopp` 密度源数组（更物理、侵入移植线）vs 先降级为 0D 加料 + 固定剖面。建议：P3 先定位注入点，1 周内定位失败即降级，不阻塞 P4。

---

## 7. 风险与缓解

1. **dmod 移植线状态机脆弱**：新开关位若动 `state.py`/layouts 有风险 → 优先复用现有 COMMON 位（`nij`、`aj_cd`、`eff_cd` memo），只有确需新位才加。
2. **源项单位/归一化错误**（DINA 厘米制 + PNOR 归一）→ D4 铁律：新模块 SI、接合层换算、账本必查（任何源项上线先过账本）。
3. **弹丸瞬时源数值冲击** → P4 加源项时间平滑（消融率在亚步内分摊）。
4. **NBI 沉积对平衡场的依赖**（ρ 分箱用上一步 psi）→ 一步滞后可接受（与 ECH `pow_emo1` 现状一致），P4 视精度需要再迭代。
5. **CRONOS 参考数据可得性**：若无 15MA ITER 对照算例，退化为"账本闭合 + 量级合理性"验收（Physicist 判定）。

---

## 附录：关键文件索引

- 调度：`cedes/cedes/dmod/m9_driver.py`（`free_step` :43、registry :242）
- 能量系数/源项：`cedes/cedes/dmod/m7_enit.py`（`enit_kav` :63，beam 消费 :250-252，慢化分配 :234-244）
- ECH/ECCD：`cedes/cedes/dmod/m7_inputs.py`（`pow_emo1` :196、`ip_ech_1` :233、`pow_emo` :257）
- 磁通扩散：`cedes/cedes/dmod/m6_tpl_cal.py`（`difmf_1` :90）、`cedes/cedes/cde/difmf3.py`（`aj0 = aj0_ech + aj_cd` :357）
- 0D 能量/粒子/杂质/气喷：`cedes/cedes/dmod/m7_zerod.py`（`en_01` :266、`kin_imp` :487）
- 1.5D 输运求解：`cedes/cedes/dmod/m7_dopp.py`（`dopp_kav` :248）
- 参考公式：`cronos_notes.txt`（NBI §8、EC §9.2、弹丸 §13、电流扩散 §4.2、源项汇总 §16）

# CEDES 输运模块干净架构方案（tp1d）

> 版本：v2.0 · 作者：Architect_Cedes · 日期：2026-12-18
> 上位指令：用户 m00795「dmod 的输运模块是从 DINA 移植的，DINA 本身输运做得很差，输运模块架构可以按你的想法重新设计」
> 前身文档：`docs/transport_module_roadmap.md`（v1.0，dmod 补丁路线，本方案 v2.0 取代其输运部分）
> 公式参考：`C:\Users\mengwq\.dsh\bot\workspace\cronos_notes.txt`（CN，CRONOS 源码审计）
> 源项数值契约：`docs/source_term_spec.md` v1.5（逐源项公式+数值+单位，全部沿用）

---

## 1. 背景：为什么重写输运

### 1.1 用户指令

不绑死 dmod/DINA 移植架构，输运模块（方程求解 + 源项组装 + 诊断）按干净架构重做；平衡、电流扩散、控制器等 dmod 件保留复用。已写好的纯物理模块（`heating/nbi.py`、`fueling/pellet.py`、`transport/eccd.py`）、spec v1.5、账本框架全部不受影响，换新架构重新挂载。

### 1.2 dmod 输运的问题清单（P4 集成试跑 + 代码审计，每条对应新架构的解法）

| # | 问题（证据） | 根因 | 新架构解法 |
|---|---|---|---|
| 1 | 源项散落在 DINA COMMON 块（en14/en16/en17/en21/qbeam/sb_ech…），每加一个源要改 `m7_zerod`/`m7_enit`/`m9_driver` 三处 | 移植线结构，无源项抽象 | 单一 `SourceSet` 装配 + provider 注册表（§3.2）；新源 = 一个 provider 文件 + config 开关 |
| 2 | emo.dat 遗留 aux 与 NBI/EC 叠加双计风险；P_emo 只含 emo.dat+ECH 不含 NBI（work_log W32） | 多个 0D/1D 功率表并存 | 不读 emo.dat；每个源独立计算、单点合并；账本逐源比对「输入波形 vs 沉积积分」 |
| 3 | 诊断不完整：1-D 分支 `source_powers` 不设 P_ecrh/P_ioniz（恒 0），EC 功率疑似未进方程（Pemo=53 全程恒定，EC 波形 78.5–88.5s 应 0→20MW） | 诊断是后加的、与方程解耦 | 诊断 = `ledger(SourceSet)`，由构造完整；每步校验 ∫q_ech·dV == P_waveform(t)·(1−f_loss) |
| 4 | 数值不稳定：medium 试跑 Te 剧烈振荡 1.0e4↔2.5e4 eV（每 2–4 步） | DINA 0D 显隐混合 + 无保护 | 隐式 θ 格式 + 5×5 块三对角 + 温度/密度底限 + 事件亚步（§4.3） |
| 5 | 密度只有 0D（en_01），弹丸剖面沉积无处可写（spec §5.3 明示「1.5D 预留项」） | DINA DOPP 密度方程未移植 | 1.5D 密度方程（§4.1），弹丸/气喷剖面源落地 |
| 6 | 单位事故频发（W18 密度 ×10、W28 账本两处单位错）：cm/keV/PNOR/1e19/1e20 多套并存 | 移植线全局状态无单位边界 | SI 单一内边界，COMMON 换算只在 adapter 一处（§3.5） |
| 7 | 本地无法运行（numba 10 模块 + `__init__.py:29` 无条件 jax），只能 nkuai 跑 + 离线复算 | 运行链硬依赖 | 新求解器 numpy-only，本地可跑可测；对照靠 checkpoint 离线（§8） |
| 8 | 每个补丁都要动移植线状态机（en27.nij、eff_cd memo、en_01 f1/f2…），回归风险高 | 物理与状态机耦合 | 输运路径完全退出 COMMON；保留件只通过 adapter 读写 |

---

## 2. 总体架构

### 2.1 分层图

```
┌──────────────────────── dmod 保留件（不动物理内核）────────────────────────┐
│  ptoke1 / m10_equil2       tpl_cal → DIFMF_1/3       m8_time_step / scenario │
│  （自由边界平衡）           （磁通扩散，cde/sawtooth）  （控制器：dt/时序/判停） │
└──────┬─────────────────────────────▲──────────────────────────┬──────────┘
       │ EqGeom 提取                │ CurrentHandoff             │ dt 建议
       │ (ψ,q,V',g2,ρ,s_rho)        │ (σ, j_BS, j_NI)            │
       ▼                             │                           ▼
┌──────────────────────────────────────────────────────────────────────────┐
│  TransportStage（新，替换 free_step 的 [3×en_01 → into_imp_kav → dopp_00 →│
│  write_data → nbi_calc → enit_kav → dopp_kav] 整块，即 m9_driver.py:145-166）│
│                                                                          │
│   providers ──> SourceSet ──┬──> solver.advance(dt)  （1.5D 隐式）        │
│   (nbi/ech/eccd/            │        n_e/n_D/n_T/T_e/T_i 推进             │
│    pellet/gas/alpha/        └──> ledger(SourceSet)   （诊断+账本）        │
│    radiation/ohmic/...)                                                  │
│   coefficients: χ_e/χ_i/D/V_pinch（dmod enit_kav 公式 numpy 移植）        │
└──────┬───────────────────────────────────────────────────────────────────┘
       │ 写回：en1/en2 剖面、诊断表、CurrentHandoff → difmf3
┌──────▼───────────────────────────────────────────────────────────────────┐
│  m9_driver.free_step 调度壳（保留：顺序 平衡→扩散→输运，KMC/电路不动）       │
└──────────────────────────────────────────────────────────────────────────┘
```

### 2.2 新包布局（`cedes/cedes/tp1d/`，numpy-only，零 COMMON 依赖）

```
cedes/cedes/tp1d/
    state.py        # TransportState：rho 网格 + ne/nD/nT/Te/Ti 剖面（SI）
    geometry.py     # EqGeom：从平衡状态提取几何度量（adapter 读，纯数据类）
    sources.py      # SourceSpec / SourceSet / Provider 协议 / 注册表 / assemble()
    providers/      # 每个源一个文件：nbi.py ech.py eccd.py pellet.py gas.py
                    #   alpha.py radiation.py ohmic.py exchange.py ionization.py
                    #   bootstrap.py（Sauter j_BS）
    coefficients.py # χ_e/χ_i/D/V_pinch/σ：enit_kav 公式的纯 numpy 移植（带 parity 测试）
    solver.py       # advance()：1.5D 隐式推进（5×5 块三对角）
    limits.py       # 底限/限幅/事件亚步/χ 钳制
    stage.py        # TransportStage：DState ↔ TransportState 双向 adapter
                    #   + CurrentHandoff 写入 difmf3 + dt 建议 + 诊断表写入
    ledger.py       # SourceSet → 账本行（复用 scripts/source_ledger.py 公式）
```

原则：`tp1d/` 内**任何文件不得 import `cedes.dmod`**。唯一的双向转换在 `stage.py`。这样求解器、源项、账本全部可在本机 numpy 环境单测，与 dmod 的耦合只有 stage 一层。

---

## 3. 核心接口定义（窄接口契约，Coder 照此实现）

### 3.1 几何接口 `EqGeom`（平衡 → 输运）

```python
@dataclass(frozen=True)
class EqGeom:                        # 每个平衡刷新点由 stage 从 ptoke1/m10_equil2 提取
    rho: np.ndarray                  # 归一化小半径网格 [0,1]，长度 n（= S.n_m.n）
    s_rho: np.ndarray                # dmod cde 扩散网格（difmf3 用）
    Vp: np.ndarray                   # V'(ρ)，m^3（由 mid2.vi/ha 与 cont13e.rmag 换算）
    g2: np.ndarray                   # ⟨g²⟩ = ⟨(∇ρ)²/R²⟩ 几何因子（m^-2）
    R0: float; B0: float; a: float   # 大半径/真空场/小半径（m/T/m）
    q: np.ndarray; psi: np.ndarray   # q(ρ)、ψ(ρ)（由 difmf3 状态提供）
    time_stamp: float                # 平衡快照时刻（s），供亚步滞后判断
```

刷新策略：`free_step` 每步 ptoke1 都跑，EqGeom 每步重建（与 DINA 现状一致）；输运亚步内（弹丸亚步）几何冻结。**后续优化**（M4 可选）：β/形状变化低于阈值时多步复用。

### 3.2 源项接口 `SourceSpec` / `Provider` / `SourceSet`（方案核心）

```python
@dataclass
class SourceSpec:                    # 单个源在一个时刻的贡献（SI，ρ 网格长度 n）
    name: str                        # 注册名，与 spec 各节一一对应
    P_e: np.ndarray | None           # W/m^3 → 电子能量方程
    P_i: np.ndarray | None           # W/m^3 → 离子能量方程
    j_cd: np.ndarray | None          # A/m^2 驱动电流密度（归一约定 ∫j_cd dA = I_drive）
    S_e: np.ndarray | None           # 1/(m^3·s) 电子粒子源
    S_D: np.ndarray | None; S_T: np.ndarray | None   # D/T 粒子源
    meta: dict                       # {"input": 输入功率/粒子率, "provenance": ...}
                                     #   账本直接消费 meta 做「输入 vs 积分」比对

class Provider(Protocol):            # 所有源的统一签名
    def __call__(self, view: "TransportView", cfg: Mapping, t_s: float) -> SourceSpec: ...

@dataclass
class SourceSet:                     # assemble() 输出：求解器与账本的唯一来源
    sources: list[SourceSpec]
    P_e: np.ndarray; P_i: np.ndarray      # 合并剖面
    j_cd: np.ndarray                      # 合并驱动电流
    S_e: np.ndarray; S_D: np.ndarray; S_T: np.ndarray
```

规则（写死，防回归）：
1. **求解器只消费 `SourceSet` 的合并剖面**，不直接接触任何 provider。
2. **账本只读 `SourceSet.sources`**（逐源逐通道），因此「诊断 = 方程实际吃进去的源」由构造保证，双计/漏计在结构上不可能。
3. provider 是纯函数：输入 = `TransportView`（当前剖面只读视图）+ config + 时刻，输出 = SourceSpec。不允许 provider 写任何全局状态。
4. 单位铁律：SourceSpec 一律 SI；与 COMMON 的换算只在 stage.py（§3.5），沿用 spec v1.5 §0.1 换算表。

### 3.3 输运系数接口 `CoeffSet`

```python
@dataclass
class CoeffSet:                      # coefficients.py 组装（SI）
    chi_e: np.ndarray; chi_i: np.ndarray   # m^2/s
    D_e: np.ndarray; D_D: np.ndarray; D_T: np.ndarray   # m^2/s
    v_pinch: np.ndarray              # m/s（Ware pinch/异常 pinch）
    sigma: np.ndarray                # S/m（Spitzer/新经典，σ(Te, Zeff)）
    j_bs: np.ndarray                 # A/m^2 Sauter 自举电流
```

v1 数值来源：**enit_kav 的现有公式移植为纯 numpy**（sigk、pki/pke 新经典 χ、ajb/ajbn Sauter 自举），配 parity 测试（同一存点剖面 → 逐点与 enit_kav 输出一致）。χ 模型升级（湍流输运、pedestal、H98 标度）在 M4 换 provider 即可，不动求解器。

### 3.4 电流耦合接口 `CurrentHandoff`（输运 → difmf3）

```python
@dataclass
class CurrentHandoff:
    sigma: np.ndarray                # S/m（difmf3 电阻率输入，替代其内部 σ 或对齐 sigk）
    j_bs: np.ndarray                 # A/m^2 自举
    j_ni: np.ndarray                 # A/m^2 非感应总驱动 = j_ec + j_nb（含回流修正）
    j_total_kA: float                # ∫j_ni dA [kA]，账本用

# stage.py 唯一写者：把 j_ni 写入 difmf3 现有输入数组（aj_cd / aj0_ech2 通道，
# 归一到 Σaj·spo·ha = kA，spec §0.1 约定），不改 difmf3 内核。
```

difmf3 保留为 ψ 演化引擎（含 sawtooth 重连）；它输出 ψ/q/s_rho → 更新 EqGeom。输运每步给它 σ 与 j_NI，一步滞后（DINA 原时序）；M3 后期可选同时间步 Picard 迭代 1–2 次收敛 σ↔ψ。

### 3.5 状态 adapter（TransportStage 内部）

```python
# tp1d/stage.py（唯一 import cedes.dmod 的地方）
def read_view(S: DState) -> TransportView        # en1/en2/ge 字段 → SI 剖面（n, ne, Te, Ti…）
def write_profiles(S: DState, tp: TransportState) # 推进后剖面 → en1/en2 字段
def write_handoff(S: DState, h: CurrentHandoff)   # σ/j → difmf3 输入数组
def write_diag(S: DState, led: LedgerReport)      # 账本 → 诊断表/memo
```

换算表照 spec v1.5 §0.1（ne 剖面 1e19 m⁻³、Te keV、长度 cm、PNOR=6.25e8、电流 Σaj·spo·ha=kA）。**全部换算集中于此文件**——W18/W28 类单位事故在新架构里只会发生在这一处，且被 stage 的单测锁死。

---

## 4. 求解器设计（1.5D 磁面平均）

### 4.1 方程集（SI，ρ 网格，磁面平均，有限体积）

```
∂n_e/∂t + (1/V') ∂/∂ρ [V' Γ_e]  = S_e(ρ)                     Γ_e  = −D_e ∇n_e + v_pinch·n_e
∂n_D/∂t + (1/V') ∂/∂ρ [V' Γ_D]  = S_D(ρ)                      （n_T 同理）
(3/2) ∂p_e/∂t + (1/V') ∂/∂ρ [V' q_e] = Q_e − Q_ei − Q_rad + Q_ohm + Q_EC/α/NBI,e
(3/2) ∂p_i/∂t + (1/V') ∂/∂ρ [V' q_i] = Q_i + Q_ei + Q_NBI,i + Q_α,i
q_e = −n_e·χ_e·∇T_e + (5/2) T_e Γ_e （对流并入；q_i 同理）
```

- 5 个演化变量：n_e、n_D、n_T、T_e、T_i（组分随加料自然演化；ITER 50/50 由 gas 波形实现）。
- 源项 Q_* 全部来自 SourceSet（§3.2）；Q_ohm = η_sp j²、Q_ei 交换、Q_rad 辐射由 providers 给出（不内嵌在求解器里）。
- **ψ 不在求解器内推进**（difmf3 的职责）；ψ 以 EqGeom 形式作为系数与几何输入。

### 4.2 离散与时间格式

- 空间：ρ 网格有限体积，通量在网格面（V'、g2 指标在面），对流通量用迎风/中心混合（对流通量占比小时中心即可，v1 从中心+扩散主导开始）。
- 时间：θ 格式。**默认 θ=1（后向欧拉）起步**（绝对稳定、易调试），Jacobian 为 5×5 块三对角，块 Thomas 求解（纯 numpy，n=41 时每亚步 <1 ms）；θ=0.5（Crank–Nicolson）作为 config 选项留 M4 验证守恒。
- 非线性：对 χ(T)、S(T) 等做一步滞后 + 1–2 次 Picard 修正（v1 一步滞后即可，收敛失败时求解器自动退回 dt/2 重试，最多 3 次）。

### 4.3 稳定性保护（针对试跑 Te 振荡的直接回应）

1. **温度/密度底限**：T ≥ T_floor（默认 20 eV）、n ≥ n_floor（1e17 m⁻³），求解后钳制 + 重新守恒检验。
2. **χ/D 上限钳制**：χ_max = C_χ·Δρ²/Δt 类 CFL 保护（防 dt 与 χ 组合超刚），超限自动触发 dt 缩减。
3. **事件亚步**：弹丸沉积、NBI 启停沿在 [t, t+dt] 内按事件时刻切分亚步（弹丸按飞行时间分摊沉积，取代瞬时脉冲源）。
4. **dt 建议**：求解器向控制器输出 `dt_rec = min(dt_cfl, dt_convergence)`，m8_time_step 取 min 生效（控制器保留最终决定权）。
5. 残差监控：每步能量/粒子增量比残差 > 阈值 → 记警告 + 自动回退（自适应）。

### 4.4 边界条件

- ρ=1（外边界）：T_edge、n_edge 由保留件提供（m9_gaps/边界模型 + 0D 中性平衡），按 DINA 现状作为 Dirichlet/外通量条件；中性再循环经 gas provider 反馈（§5.4）。
- ρ=0（轴）：正则性条件（∂/∂ρ = 0）。
- sawtooth 事件后 ψ/ρ 重映射由 difmf3/cde 完成，stage 收到事件标志后重建 EqGeom 与剖面插值（输运不动重连逻辑）。

---

## 5. 与 dmod 保留件的耦合边界

### 5.1 平衡（保留：ptoke1 / m10_equil2）

边界 = EqGeom（§3.1）。输运只读几何，不回写平衡。β/p' 反馈走 DINA 现有路径（输运写回 en1/en2 剖面后，下一步 ptoke1 自然吃到），无需新耦合代码。

### 5.2 电流扩散（保留：tpl_cal/DIFMF_1/3 + cde/sawtooth）

边界 = CurrentHandoff（§3.4）。输运出 σ、j_BS、j_NI；difmf3 出 ψ、q、s_rho。difmf3 现有 `aj0 = aj0_ech + aj_cd`（cde/difmf3.py:357）通道全部复用，stage 为唯一写者（nbi_calc/ip_ech_1 的直写路径随旧输运一起退役）。

### 5.3 控制器（保留：m8_time_step、m9_driver 调度壳、scenario/config、KMC/电路）

- free_step 顺序不变：平衡 → 扩散 → **TransportStage**（替换 §2.1 所列整块）→ time_step。
- 0D/1D 相位切换（`dina2` 的 `tt > tt_kavin_c` 分相）v1 保留：0-D 相（击穿/早期爬升，t<3.5s）继续走 en_01（其原子物理正确且已验收），tp1d 在 1-D 相接管。M4 再评估是否把 0-D 相也并入 tp1d。
- scenario YAML 新增 `transport:` 节（θ、底限、χ 模型选择、dt 上限）；`heating.nbi/ech`、`fueling.pellet/gas` 节沿用现状结构。

### 5.4 0D 原子物理（保留：en_01 的中性 + 杂质电荷态部分，作为 atomic provider）

en_01 中密度/温度推进退役，但 **n0 中性平衡、kin_imp 电荷态平衡、ATSV 原子数据**是原子物理不是输运，v1 保留并封装为 `providers/atomic.py`：输运给它 T_e、n_e、几何，它回 S_ion、Z_eff、P_rad（经 SourceSet 进方程）。气喷 g_v 反馈（k_dm0）改为 stage 内的密度反馈控制器（P 控制器 + 阀模型，port DINA 反馈律），目标值仍取 pn_prog 波形。

---

## 6. 保留 / 重写 / 复用 三张清单

### 6.1 保留（dmod，不动内核）

| 件 | 文件 | 角色 |
|---|---|---|
| 自由边界平衡 | `dmod/m3_ptoke1.py`、`m10_equil2.py` | 几何源（EqGeom） |
| 磁通扩散 + 锯齿 | `dmod/m6_tpl_cal.py`、`cde/difmf3.py`、`cde/sawtooth.py` | ψ 演化引擎 |
| 控制器 | `dmod/m8_time_step.py`、`m9_driver.py` 调度壳、scenario/config | 时间轴/时序/判停 |
| 0D 原子物理 | `dmod/m7_zerod.py` 的 n0/杂质部分（密度温度推进除外）、`kin_imp` | atomic provider |
| 边界 | `dmod/m9_gaps.py` 等边界/刮削层件 | 边界条件 |
| 电路/KMC/诊断基座 | `dmod/m2_circuit.py`、`control/*`、`diagnostics/*` | 不动 |

### 6.2 重写（输运路径整体退出 COMMON）

| 旧件 | 处置 |
|---|---|
| `m7_zerod.en_01`（密度/温度 0D 隐式推进） | 退役；n0/杂质部分进 atomic provider |
| `m7_enit.enit_kav`（系数+源项组装） | 公式移植为 `tp1d/coefficients.py` + providers；本体退役 |
| `m7_dopp.dopp_kav`（能量诊断） | 由 `tp1d/ledger.py` 取代 |
| `m7_inputs` 的 pow_emo/ip_ech_1（emo.dat 路径） | 由 `providers/ech.py` + `providers/eccd.py` 取代（读 config 波形，不读 emo.dat） |
| `m7_nbi.py`/`m7_pellet.py`/`m7_ec_cd.py`（COMMON 直写接合层） | 由 providers + stage.py 取代 |
| en14/en16/en16e/en17/en21/sb_ech/qbeam/aj_cd 的输运侧读写 | 全部从输运路径消失（difmf3 的 aj 通道仅由 stage 写） |

### 6.3 复用（原样挂载，只加薄 provider 包装）

| 件 | 挂载为 |
|---|---|
| `heating/nbi.py`（SI 纯物理，已验收） | `providers/nbi.py`：q_beam/q_b_e/q_b_i/j_b → SourceSpec |
| `fueling/pellet.py`（NGS 消融，已验收） | `providers/pellet.py`：Δn/Δp 剖面 → SourceSpec（1.5D 沉积落地） |
| `transport/eccd.py`（束盒高斯 + η 电流） | `providers/eccd.py` |
| `transport/sources.py`（Bosch–Hale 聚变、辐射） | `providers/alpha.py`/`radiation.py` |
| `transport/bootstrap.py`、`chi_models.py` | `coefficients.py` 的模型备选 |
| `scripts/source_ledger.py`（账本公式） | `tp1d/ledger.py` 复用其积分权重与行模型 |
| `docs/source_term_spec.md` v1.5 | provider 数值契约（§9 对应表） |

---

## 7. 新架构相对 DINA 移植解决的问题（对照表）

| 维度 | DINA 移植（现状） | tp1d 新架构 |
|---|---|---|
| 诊断完整性 | 1-D 分支无 P_ecrh/P_ioniz，P_emo 不含 NBI；诊断与方程两套代码 | ledger 直接读 SourceSet，方程吃什么诊断就报什么，逐源逐通道（e/i/j/S）由构造完整 |
| 源项解耦 | 加一个源改 3 个文件 + 状态机开关位 | provider 文件 + 注册 + config 开关；求解器/驱动零改动 |
| 双计/漏计 | emo.dat 遗留 aux 与 NBI/EC 叠加；EC 疑似未进方程 | 单点合并 + 每步「输入波形 vs 沉积积分」自动比对，漂移即报错 |
| 数值稳定性 | 0D 显隐混合，试跑 Te 1e4↔2.5e4 振荡 | 隐式 θ + 块三对角 + 底限/限幅/χ 钳制/事件亚步/自适应回退 |
| 物理表达力 | 密度 0D，弹丸剖面不可写 | 1.5D 密度方程，弹丸/气喷剖面源落地 |
| 单位一致性 | cm/keV/PNOR/1e19/1e20 并存（W18/W28 两次事故） | SI 单一边界，换算只在 stage.py 一处并被单测锁死 |
| 可测试性 | numba+jax 硬依赖，本机不可跑 | 求解器/源项/账本 numpy-only 本机可跑；dmod 对照走 checkpoint 离线 |
| 扩展性 | 新物理绑死移植线状态机 | 新源/新 χ 模型 = 新 provider；M4 升级不动求解器与耦合 |

---

## 8. 迁移路径（M0–M4，双线并行，对照验收，不搞大爆炸切换）

> 原则：**dmod 线先冻结为参考实现**（含 P0–P3 补丁），新架构每阶段与它对同一存点/同一 scenario 对照；阶段 gate 由 Architect 接口评审 + Tester 账本对照 + Physicist 容差判定三关。

### M0 冻结 + 适配器（~1 周，Coder + Tester）

- git tag 冻结 dmod 线当前状态（参考实现）；P4 的 nkuai 试跑与 W32 排查作为 dmod 线收尾，**不阻塞新架构开工**。
- 实现 `tp1d/state.py`、`geometry.py`、`stage.py` 的 read_view 方向：checkpoint → TransportState。
- **验收**：对 `state_t75000.pkl` 提取的剖面/几何，与 `scripts/source_ledger.py` 的积分复算逐点一致（机器精度）；TransportView 只读性测试。

### M1 源项 providers + 统一装配（~1–2 周，Coder + Tester + Physicist 复核公式）

- 实现全部 providers（§6.3 挂载）+ `sources.py` 注册表/assemble + `ledger.py`。
- **parity 验收**：同一存点，新 ledger 逐通道 vs `source_ledger.py` 旧账本（14/14）对齐；已知偏差逐条记录（如 spec §7.1 qtor 系数差异），其余要求机器精度级一致。
- 本阶段即可回答 W32 疑案：ECH provider 的 ∫q_ech dV 与波形 P(t) 比对直接显示「EC 是否真进方程」。
- **验收**：spec §8.1 全景表的每一行都有 provider 通道，且 provider 单测覆盖 spec 各节验收数字（f_i 锚点 0.41、I_NB≈1.16MA、I_EC≈0.51MA、pellet rho_dep≈0.69、N_ablated≈1.98e21 等）。

### M2 求解器 + 对照（~2–3 周，Coder + Tester + Physicist 定容差）

- 实现 `solver.py`（θ=1、5×5 块三对角、底限/限幅）+ `coefficients.py`（enit_kav 公式 numpy 移植，parity 测试）。
- **冻结 ψ 对照**：EqGeom 固定（同一存点），只用 providers 源项，从存点剖面出发推 100 步，与 dmod 线同 scenario 对比 Te/Ti/ne 演化。
- **验收**：无 NBI/弹丸基线场景剖面偏差在 Physicist 定容差内；差异清单（0D vs 1.5D 密度等）逐条归因文档化。Te 振荡类不稳定在新求解器上不得复现（构造不稳定测试用例复现 DINA 振荡，证明解法免疫）。

### M3 耦合 + 全放电（~2 周，Coder + Tester + Chief 在 nkuai 跑）

- `stage.py` 写入方向 + CurrentHandoff：σ/j_NI → difmf3；TransportStage 接入 free_step（替换 §2.1 整块）；控制器 dt 建议；弹丸亚步；sawtooth 事件处理。
- 复用 `configs/iter_15MA_full_discharge.yaml`（五阶段时序不变），nkuai 全放电跑。
- **验收**：每阶段 ledger 报告（能量/粒子/电流三账本）+ iter_15ma_case_design.md §6 验收表对照；全放电窗口跑通。

### M4 模型升级与切换（持续）

- χ/D 模型升级、pedestal/hmode、杂质 1.5D 输运、NBI PENCIL 升级、θ=0.5 守恒验证、EqGeom 多步复用优化。
- **切换**：tp1d 成为 ITER 算例默认路径；dmod 线降级为回归参考（`--transport dmod|tp1d` 开关保留对照能力）。

---

## 9. spec v1.5 各节 → 新架构对应

| spec 节 | 新架构位置 | 变化 |
|---|---|---|
| §1 NBI 加热 | `providers/nbi.py`（挂 heating/nbi.py） | 不再写 en16e.qbeam/en27.nij；P_e/P_i 直进 SourceSet；0D 桥接（§1.4 的 wpe/wpq 滞后 hack）**消失** |
| §2 NBCD | nbi provider 的 j_cd 通道 | 不再写 c_ener12.aj_cd（stage 统一写 difmf3 通道） |
| §3 ECRH/ECCD | `providers/ech.py`、`providers/eccd.py` | 不读 emo.dat，读 config 波形；eff_cd 开关变成 provider config；c_e2 换算链消失 |
| §4 气喷 | `providers/gas.py` + stage 密度反馈控制器 | pn_prog 波形仍是目标；反馈律从 en_01 移植到 stage |
| §5 弹丸 | `providers/pellet.py` | **§5.3「1.5D 预留项」落地**：Δn(ρ) 写进 1.5D 密度方程，不再降级 0D |
| §6 α | `providers/alpha.py` | 公式不变（enit_kav:227-232 移植） |
| §7 轫致/回旋 | `providers/radiation.py` | −qce 修正保留；qtor 系数差异按 §7.1 记录，M4 统一 |
| §8.1 全景表 | SourceSet 通道矩阵（自动化生成） | 表不再手写 |
| §8.3 验收基准 | ledger CI gates + provider 单测 | 数值不变 |

**账本在新架构的位置**：`ledger(SourceSet)` 由构造闭合（§3.2 规则 2）；M1 parity 保证新旧账本等价，之后 CI 只跑新账本；三账本验收制（路线图 D5）原样延续。

---

## 10. 团队分工与阶段 gate

| 角色 | 职责 |
|---|---|
| **Architect_Cedes** | 本方案维护；每阶段接口评审（gate 1：SourceSpec/Provider/EqGeom 契约评审） |
| **Coder_Cedes** | M0–M3 实现（tp1d 全部 + stage adapter）；parity 测试 |
| **Tester_Cedes** | 新旧账本对照、求解器对照（M2）、CI 接入、nkuai 全放电回归 |
| **Physicist_Cedes** | provider 公式复核（vs spec/CN）、M2 对照容差、χ/D 模型选择、M4 验收判定 |

每阶段 gate = 三关：Architect 接口评审 → Tester 账本/对照报告 → Physicist 物理判定。

---

## 11. 开放决策（O1–O5，附推荐，需 Chief/用户拍板）

- **O1 求解变量集**：5 变量（n_e/n_D/n_T/T_e/T_i）vs 3 变量（n_e/T_e/T_i + 固定组分）。推荐 **5 变量**（加料自然演化组分，块矩阵成本几乎不变）。
- **O2 时间格式**：θ=1 后向欧拉起步 vs 直接 θ=0.5。推荐 **θ=1 起步**，二阶留 M4。
- **O3 0D 原子物理**：en_01 的 n0/杂质部分保留为 atomic provider vs 全重写。推荐 **保留封装**（已验收、非输运、重写收益低）。
- **O4 与 JAX coupling 线关系**：tp1d 为独立 numpy 实现（服务 ITER/dmod 场景）vs 合并进 JAX 线。推荐 **独立**，不合并（JAX 线服务 FNO/EXL；两线共享 spec 与账本契约）。
- **O5 difmf3 输入通道**：stage 写现有 aj_cd/aj0_ech/sigk 数组 vs 给 difmf3 加干净输入接口。推荐 **沿用现有数组**（不动内核，stage 唯一写者即可）。

---

## 12. 风险与缓解

1. **对照容差难定**（DINA 输运本身就差，M2 对照可能差异大）→ 对照目标是「同系数同源下公式等价性」，容差由 Physicist 按公式差异分解给（0D 密度、滞后项、离散格式各占多少）；不追求与 DINA 数值重合。
2. **tp1d 与保留件状态不同步** → stage.py 双向转换集中 + 快照测试（M0/M3 各一次全字段 diff）。
3. **锯齿事件与输运亚步交错** → 事件标志驱动：stage 收事件后重建几何/插值剖面，亚步不跨事件。
4. **旧线回归成本** → dmod 线 tag 冻结 + `--transport` 开关，CI 双线跑同一组账本。
5. **工作量大**（重写求解器）→ M0/M1 即可独立交付价值（provider+账本直接回答 W32 疑案），M2 起才进入求解器深水区；若进度紧张，M3 前均可退回 dmod 线（已冻结）。

---

## 附录：关键文件索引

- 本方案：`docs/transport_architecture.md`
- 前身：`docs/transport_module_roadmap.md`（v1.0）
- 源项契约：`docs/source_term_spec.md`（v1.5）
- 算例设计：`docs/iter_15ma_case_design.md`、`docs/iter_15ma_case_params.md`
- 账本：`scripts/source_ledger.py`、`docs/p0_ledger_report.md`
- 现状与试跑问题：`docs/work_log_2026-12-17.md`
- 公式审计：`C:\Users\mengwq\.dsh\bot\workspace\cronos_notes.txt`

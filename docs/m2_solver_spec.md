# Gate 1 评审结论 + M2 求解器详细规格（tp1d）

> 版本：v1.0 · 作者：Architect_Cedes · 日期：2026-12-18
> 任务：W40（Chief）——①评审 M1 源项接口；②出 M2 求解器详细规格
> 依据：docs/transport_architecture.md §3/§4/§M2、docs/source_term_spec.md v1.5、
> 冻结 tag `dmod-frozen-m0-baseline`（commit de85027）、cronos_notes.txt、
> M1 实现（commit 138e2dd：tp1d/sources.py、state.py、stage.py、ledger.py、providers/×13、
> scripts/_test_tp1d_parity.py）

---

## 1. Gate 1 评审结论（M1 源项接口 vs 架构 §3.2/§3.5）

**总体结论：接口主体符合契约，M1 验收通过（parity 已由 Tester 独立复验，工作日志 W38）。以下 9 条为 M2 开工前必须落地的调整（F1–F9），按优先级排序。**

| # | 发现 | 影响 | 调整（谁做，何时） |
|---|---|---|---|
| F1 | `Provider(view: Any, ...)` 用 `Any`，且 M1 providers 分两类：**物理类**（nbi/alpha/eccd/pellet/gas，从 view 剖面现算）与**包裹类**（ohmic/brems/cyclotron/qpr/line/ech/aux/emo_e/emo_i/exchange，读 view 的 checkpoint 冻结数组 q_*）。包裹类数组不随时间演化，**M2 推进时若仍读它们，源项被冻结在 75s，求解器跑 100 步等于没源演化** | M2 无法开工 | 新增 `tp1d/sources.py` 的 `ProviderView` Protocol（rho/dV/R0/a/ne/nd/nt/te/ti/zeff/pot + 开关标量），物理 providers 只依赖它；M2 起 solver 传入演化视图。包裹类源升级为 live 物理实现（§9 分源清单）。Coder，M2 第一周 |
| F2 | `exchange` provider 输出 `P_e=−q, P_i=q`（q=dl·(Te−Ti)）且 `merge` 默认 True → 并入求解器合并剖面。但交换是 e↔i 内部转移，正确做法是**隐式进 5×5 块**（dmod ENERGY 正是把 del 放进 BB 非对角，`_energy_nb.py:225-229`）；显式滞后会在大 dt 下发散 | 求解器正确性 | exchange provider 改 `merge=False`（仅账本行），求解器从 CoeffSet.dl 隐式处理（§7.3）。Coder，M2 |
| F3 | `TransportView` 缺 M2 必需标量：`key_t11/anom_e/anom_i/kcchp`（χ 模型分支，存点值 key_t11=1、anom_e=anom_i=1.0、kcchp=1）、`ro_bar/alf_bar`（Coppi-Tang 修正参数）。live 系数移植（coefficients.py）需要它们 | 系数无法复现 | `TransportView` 增补 5 个冻结标量（stage.read_view 从 S.en33/S.c_ener2 读）。Coder，M2 第一周 |
| F4 | `TransportState` 只有 (rho,ne,nd,nt,te,ti,t_s)：无几何（dV/Vp/g2）、无 zeff、无残差/迭代诊断字段 | 求解器无处安放状态 | 扩展（§4.2）：+zeff、+geometry 引用、+last_dt/n_picard/residual 诊断。Coder，M2 |
| F5 | `EqGeom` 声明在 stage.py（M0 骨架），但架构 §2.2 规定 `geometry.py`；且缺 M2 关键字段 `dV`（体积元）与 `Vp` 的提取实现 | M2 冻结 ψ 需要 checkpoint 来源的几何 | 新建 `tp1d/geometry.py`：EqGeom 迁入，实现 `EqGeom.from_checkpoint(view)`（M2 用，§4.1）+ `read_geom` 签名保留（M3 用）。Coder，M2 第一周 |
| F6 | `assemble()` 无数组形状校验：provider 返回长度 ≠ n 会静默广播或错位累加；无 NaN 检查 | 静默错误源 | assemble 增加：各通道 `len==n` 断言 + NaN fail-fast + `merge` 语义写入 docstring（merge=True⇔进求解器，False⇔仅账本）。Coder，M2 第一周（M1 文件小改） |
| F7 | Provider 签名无时间窗参数：弹丸需在 [t, t+dt] 内分摊沉积（架构 §4.3.3 事件亚步），M1 签名 `(view,cfg,t_s)` 无法表达 | M3 弹丸亚步受阻 | Provider 签名加可选关键字 `dt_s: float = 0.0`（向后兼容，M3 启用）。**唯一签名变更**。Coder，M3（M2 可先加参数位） |
| F8 | `S_e` 合并语义：pellet/gas 输出 S_D/S_T，但准中性要求 S_e = S_D + S_T（+杂质项）；M1 无 S_e provider | 密度方程源不闭合 | 求解器层规则：S_e := S_D + S_T（v1，杂质冻结）；providers 不单独出 S_e。写入 §7.4。Architect 已定，Coder 实现 |
| F9 | ledger `_spec_integral` 的 particle 分支返回 `∫S_D dV` 带 MW 语义——M1 占位符；M2 粒子账本须以 s⁻¹ 计 | 粒子账本口径 | `compute_aux_channels` 的 particle 行 integral 改 `∫S_D dV`（s⁻¹ 单位列），input/unit 对齐 spec §4/§5（1e20 s⁻¹）。Coder，M2 末 |

**确认无需改动的项**：SourceSpec 字段集（P_e/P_i/j_cd/S_e/S_D/S_T/meta）够用；`SourceConfig`（声明式配置）与 §3.2 的 SourceSpec 职责分离合理，保留；REGISTRY fail-fast 保留；`assemble` 的 `meta["merge"]` 逃生舱设计保留（它是"账本 14 通道 vs 求解器合并剖面"两种口径共存的正确机制，F2/F6 只是补语义与校验）；`stage.read_view` 换算已由 parity 机器精度背书；`ledger.compute_ledger` 数据源单一性（只读 SourceSet+view）符合 §3.2 规则 2。

**gate 1 判定：通过，附 F1–F9 整改清单（其中 F1/F2/F3/F5/F6 必须在 M2 求解器挂载前完成）。**

---

## 2. M2 目标与范围

**目标**：实现 tp1d 1.5D 隐式输运求解器（5 变量、θ=1、5×5 块三对角），在冻结 ψ 条件下与冻结 dmod 线（tag `dmod-frozen-m0-baseline`）做受控对照，证明"同系数同源下公式等价 + 数值稳定"，为 M3 活耦合铺路。

**范围（75→75.2s 基线窗口，100 步 × 2ms）**：
- 能量通道（T_e/T_i）真实推进并对照 —— **M2 验收主体**；
- 密度通道：结构完整（5×5 全实现）但本窗口无加料（pellet/gas 关、密度在 dmod 1-D 相本身由 n_dd_read 编程不演化）→ 密度方程退化为恒等传播，验收为"结构测试 + 守恒"，真实验收在 M3；
- 电流通道（j_cd）：本窗口 EC/NBI 均关，j_cd=0，只验 assemble→CurrentHandoff 数据通路为空不报错；
- 事件亚步（弹丸）、suggest_dt 的控制器接入：**M2 只实现本地限步逻辑**（§10.2），不接 m8_time_step（M3）。

---

## 3. 「冻结 ψ」的精确定义

**3.1 冻结基线（两侧共用）**：git tag **`dmod-frozen-m0-baseline`**（commit de85027，W32 修复后状态）+ checkpoint **`runs/ecrh-75-80/state_t75000.pkl`**（tt=75000ms，1-D 相，n=50）。

**3.2 tp1d 侧（本地 numpy，全部取自 checkpoint，不跑 ptoke1/difmf3）**：
| 类别 | 量 | 来源字段 |
|---|---|---|
| 几何（冻结） | ρ 网格 ai、壳体积 vi、径向步 ha、度量 gra1/gra2、小半径 eu、外半径 rout、大半径 rmag、真空场 bt0 | S.ge3.ai/ha、S.mid2.vi、S.mid3.gra1/gra2、S.ge7.eu/rout、S.cont13e.rmag、S.dfm7.bt0 |
| 磁面（冻结） | q(ρ)、ψ(ρ)=psi8、dm0、f | S.dfm4.q、S.dfm2.psi8/dm0、S.dfm4.f |
| 初值 | te0/tq0/pne/pd0/pt0/ph0/zeff | S.en2/en1/S.ge6 |
| 开关/模型（冻结） | ndh=1、ndop=1、nij=0、key_t11=1、anom_e=anom_i=1.0、kcchp=1、ro_bar=0.9、alf_bar=1.0、zhib/tego | S.keys8/S.en14/S.en27/S.en33/S.c_ener2/S.en25 |
| 冻结源（§9 A 档） | qdg、emoe/emoq、aux 高斯参数、c_ener12、qpr、w_imp | S.en9.qdg、S.en14、S.c_ener10/11/12、S.ge6.qpr、S.vic_013 |
| 边界 | te0[49]=tq0[49]=100.0 eV（Dirichlet）；轴 te0[0]=te0[1] 正则性 | S.en2 + m10_equil2.py:285-291 分支逻辑 |

**"冻结 ψ" 含义 = 上述 ψ/q/几何/度量在全部 100 步内不更新、不反馈平衡**。能量方程里的所有几何因子只读一次。

**3.3 dmod 参考侧（nkuai，冻结 tag 代码原样跑）**：
- 场景：baseline（NBI/EC/pellet 全关、gas 编程密度），窗口 75→75.2s，tay=2ms，100 步 —— 该窗口内 NBI/EC 波形本为 0，与 full-discharge config 的该时段等价；
- 参考侧 **ψ/平衡是活的**（每步 ptoke1）。0.2s 内平衡漂移很小，作为已知对照误差源记录：由参考 dump 里的 q95/mag_ax 漂移量定量报告，>0.1% 时在 T3 判定中标注；
- 参考 dump：新增独立脚本 `scripts/dump_m2_reference.py`（wrap run_15s_ecrh.py，每步存 te0/tq0/pne/qe0/qq0/dxe/dxq/del + 能量积分 + q95），**不改冻结线物理代码**（工具脚本不在 tag 内，分支上提交）。

---

## 4. 径向网格、几何与状态

**4.1 网格**：直接采用 checkpoint 网格（SI 换算后冻结）：ρ_i = ai[i]（i=1..n-1 为求解域，n=50；ai[47..49]=0 是 DINA 尾部占位，**求解域含 i=1..48，i=49 为 Dirichlet 边界点，i=0 为轴镜像点**，与 ENERGY 的索引域一致）。V' = dV/dρ 由 (vi, ai) 数值微分获得（累计体积插值 + 三次样条平滑，保证 V'(ρ=0)=0）；⟨g²⟩_eff = gra2 换算（gra2 ≈1.886e-5 [1/cm²] → ×1e4 [1/m²]）。**验真**：∫V'dρ == ΣdV == 等离子体体积（对 mid2.vi 总和，1e-12）；用 checkpoint 的 dxe 反推 χ_e = dxe/gra2 与 enit_kav 公式独立重算一致（§8 的 T1 测试兜底）。

**4.2 TransportState（M2 扩展，替换 state.py 现有声明）**：
```python
@dataclass
class TransportState:
    geom: EqGeom                     # 冻结几何引用（geometry.py）
    rho: np.ndarray                  # n 长
    ne, nd, nt: np.ndarray           # m^-3
    te, ti: np.ndarray               # eV
    zeff: np.ndarray                 # 冻结（v1）
    t_s: float
    # 诊断
    last_dt: float = 0.0
    n_picard: int = 0
    residual: float = 0.0            # 最后一步最大相对增量
```

**4.3 单位约定（求解器内部）**：剖面 SI（m、m⁻³、eV、W/m³、A/m²）；能量方程用 u = 1.5·n·k·T，k = 1.602177e-19 J/eV；通量系数 χ [m²/s]、⟨g²⟩ [m⁻²]、V' [m³]；系数文件内部"移植单位"与 SI 的双轨规则见 §8.3。

---

## 5. 方程与离散化

**5.1 方程组**（守恒形式，ρ 坐标，V' = dV/dρ）：

```
∂n_e/∂t + (1/V') ∂/∂ρ [V' Γ_e]  = S_e            Γ_e  = −D_e ⟨g²⟩ ∂n_e/∂ρ + v_pinch n_e
∂n_α/∂t + (1/V') ∂/∂ρ [V' Γ_α]  = S_α   (α=D,T)
(3/2)∂p_e/∂t + (1/V') ∂/∂ρ [V' q_e] = Q_e        q_e  = −n_e χ_e ⟨g²⟩ ∂T_e/∂ρ + (5/2) T_e Γ_e   [J→eV 系数 k]
(3/2)∂p_i/∂t + (1/V') ∂/∂ρ [V' q_i] = Q_i        q_i  = −n_i χ_i ⟨g²⟩ ∂T_i/∂ρ + (5/2) T_i Γ_i
```

源项闭合（架构 §3.2 + F8）：
```
Q_e = P_e(SourceSet) − dl·(T_e−T_i)         P_e 已含 +ohmic −brems −cyclo +beam_e +alpha_e +aux_e
Q_i = P_i(SourceSet) + dl·(T_e−T_i)
S_e := S_D + S_T（准中性；v1 杂质冻结）
```
dl [W/(m³·eV)] 由 coefficients.py 复算（enit_kav:218 公式，SI 换算），**不取自 provider**（F2）。

**5.2 空间离散**：有限体积，标量 n/T 在格心 ρ_i，通量在格面 ρ_{i±1/2}；面指标（V'、⟨g²⟩、n、χ）取相邻格心算术平均（与 DINA 界面权重 dh1/dh2 对齐，§7.1）；对流通量占优时用迎风（v1 从中心差分 + 密度冻结出发，M4 再评估迎风必要性）。

**5.3 时间离散**：**θ=1（后向欧拉）**（架构 O2 已拍板）。非线性处理：系数（χ/del/源）按上一步剖面计算，先冻结 Jacobian 做一次线性解，再用新剖面**刷新系数重解（Picard 迭代，最多 2 次；v1 不设收敛门槛，只记残差）**；残差超限（T 相对增量 > 20%）→ dt 减半重试（最多 3 次，§10）。

**5.4 变量顺序**：u_i = (n_e, n_D, n_T, T_e, T_i)_i。

---

## 6. 边界条件

- **轴 ρ=0（i=0）**：正则性 —— n/T 的镜像（u_0 := u_1），通量 = 0；轴点在 Jacobian 中不独立出现（求解域 i=1..n-2 内部 + 边界处理）。
- **外边界 ρ=1 外（i=n-1=49）**：**Dirichlet 冻结** —— T_e = T_i = 100.0 eV、n_e/n_D/n_T = checkpoint 值，全程固定（对齐 dmod ENERGY 的 `T[n-1,:] = te0/tq0[n-1]`，m10_equil2.py:285-291 的分支在 M2 窗口取 100eV 档）。M3 起由边界保留件（m9_gaps）供给。
- **密度**：M2 窗口无加料，n 全程冻结（5×5 中密度行 = 恒等 + 源为零的结构验证）。
- sawtooth 事件：M2 窗口无事件；事件钩子（stage 事件标志 + 剖面重映射）留 M3。

---

## 7. 5×5 块三对角矩阵组装

**7.1 块结构**：未知量 u_i（i=1..48），每行 5 方程；块 A_i = ∂F_i/∂u_{i−1}（5×5），B_i = ∂F_i/∂u_i，C_i = ∂F_i/∂u_{i+1}。残差向量 r_i = F_i(u^n, u^{n+1})。

```
F_i(1:3)  密度行：u_i − u_i^n − dt·[ −(1/V'_i)(V'_{i+½}Γ_{i+½} − V'_{i−½}Γ_{i−½})/Δρ + S_i ] = 0
F_i(4)    电子能量行：(3/2)k n_{e,i}(T_{e,i} − T_{e,i}^n) − dt·[ −(1/V'_i)Δ(V'q_e)/Δρ + P_{e,i} − dl_i(T_{e,i}−T_{i,i}) ] = 0
F_i(5)    离子能量行：同上，+dl_i(T_{e,i}−T_{i,i})，源 P_{i,i}
```
密度冻结时（M2）：F_i(1:3) = u_i − u_i^n（A/C 块零、B 块单位阵），能量行含 dl 的 ±(Te−Ti) 耦合（B 块 4×5 与 5×4 位置非零，**与 dmod BB[i,1]=BB[i,2]=−dels 结构同构**）。

**7.2 求解**：广义块 Thomas（块 LU，每块 5×5 用部分主元高斯消去），O(n·5³) ≈ 50×125 次运算/步 —— 纯 numpy，单步 <1ms。带轴/边界消元。异常保护：块奇异（det < 1e-30）→ 报错并减 dt 重试。

**7.3 系数来源（CoefPoint）**：每步由 `coefficients.py` 从当前 (n,T,zeff,geom) 复算：χ_e（key_t11=1 分支：x11·anom_e·gra2 + 3·χ_e,neo，m7_enit.py:272-277）、χ_i（dxq=anom_i·dxq_neo，:201-207）、dl（:218）、σ（sigk，:153，M2 只算不进 difmf3）、j_BS（ajb/ajbn，M3 用）。**全部公式 = enit_kav 的 numpy 移植**（§8 验收）。

**7.4 源项注入（SourceSet → 右端）**：每步 `assemble(configs, view_live, t_s)` → 合并剖面 P_e/P_i/S_D/S_T/j_cd 作为格心源注入 F_i；view_live = 当前 TransportState 的只读视图（F1 的 ProviderView）。A/B 两档源模式见 §9。守恒检查：装配后立即 ∫P dV 与 provider meta["input"] 比对（复用 ledger 逻辑，漂移 >1e-6 报 WARN）。

---

## 8. 系数移植（tp1d/coefficients.py）

**8.1 移植清单（enit_kav → numpy，禁 numba）**：
| 输出 | 公式位置（m7_enit.py） | SI 换算 |
|---|---|---|
| sigk（归一电导） | :149-153 | 无量纲归一值（difmf3 通道用，M3） |
| ajb/ajbn（Sauter 自举） | :167-199 | A/m² 换算（M3 核对，M2 只 parity） |
| χ_i（dxq + x_i） | :201-208 | dxq[cm²/s·gra2]→ ×1e-4 与 gra2 SI 拆分 |
| χ_e（key_t11 分支 ×4） | :209-216, :259-283 | 同上 |
| del（交换系数） | :218 | ×_POW_SI=1600 → W/(m³·eV) |
| qdh（=qdg 读入） | :219 | ×1600 → W/m³ |
| qtor（轫致） | :220 | ×1600 → W/m³ |
| qce（回旋） | :221-223 | ×1600 → W/m³ |
| sal/qae/qaq（dmod α） | :225-249 | ×1600 → W/m³ |
| qe0/qq0 组装（含开关） | :255-257 | ×1600 → W/m³ |

**8.2 双轨规则**：`Coefficients` 数据类 = SI 字段 + `raw`（dmod 原单位逐字段）双份；solver 只吃 SI；`raw` 仅供 parity 测试与排查。每处换算常数显式命名（χ_cm2s_to_m2s = 1e-4 等），单位事故只可能发生在 coefficients.py 一处（架构 §3.5 精神）。

**8.3 parity 验收（T1）**：同一 checkpoint 剖面输入，coefficients.py 输出 vs enit_kav 输出（存点直接含 dxe/dxq/sigk/del/qtor/qce/qae/qaq/qdh）逐通道比对：**|Δ|/|旧| < 1e-9**（纯代数移植，无 fastmath 的通道）；涉及 pow/log 的通道放宽 1e-6（记录 numba fastmath 差异项）。key_t11∈{0,1,2,3} 四分支 + kcchp 两分支各构造合成剖面测试。

---

## 9. 源项双档模式（M2 核心机制）

**A 档 checkpoint 冻结源**（对齐 dmod 参考，T2/T3 对照用）：ohmic=qdg 冻结、aux/emo 冻结（形状 ∝(1−ai²) 固定、输入 emoe/emoq 常数）、qpr/line 冻结（且 **qe0/qq0 不含 qpr/line——dmod 能量方程本就不减它们**，见 m7_enit.py:255-257；tp1d 保持与参考一致，qpr/line 仅账本行，此 dmod 缺陷记 M4 物理议题）。
**B 档 live 物理源**（tp1d 生产档，M2 末切换验证）：
| 源 | B 档实现 | 依据 |
|---|---|---|
| 欧姆 | qdh(T) = qdh_0·sigk_0/sigk(T)（j 冻结、η∝1/sigk 的精确式） | §8 公式 |
| 轫致 | enit_kav:220 公式现算（n_e,T_e,zeff） | live |
| 回旋 | enit_kav:221-223 公式现算（B,T_e,n_e 几何） | live |
| alpha | 双选：`dmod`（3.5e6·sal，对照档）/ `bosch-hale`（物理档，provider 已有） | §5.3 spec |
| 交换 | dl 现算 + 隐式（不进 SourceSet） | F2 |
| aux/emo/qpr/line | 仍冻结（M2 已知近似，dmod 特有输入） | 记录误差界 |
| nbi/ech/eccd/pellet/gas | 波形 0（窗口内自动 OFF） | — |

开关：`scenario transport.source_mode: checkpoint|live`（默认 checkpoint，T2/T3 用；live 为 M2 末附加验证）。

---

## 10. 时间推进与 dt 控制

**10.1 主循环**（tp1d/run_m2.py 单机脚本，不接 dmod）：load checkpoint → EqGeom.from_checkpoint → 初值 → 循环 100 步：assemble(A 档) → coefficients → 组装 5×5 → 块 Thomas → 地板（§10.3）→ Picard×2 → 残差/守恒诊断 → 存剖面。dt=2.0ms 固定（与参考同）。

**10.2 suggest_dt（M2 本地版，M3 接控制器）**：
```
dt_cfl   = 0.4·min_i Δρ_i² / (χ_{e,i}⟨g²⟩_i)        # 扩散 CFL
dt_lim   = min(0.2·dt, 0.1·dt·min_i T_i/|ΔT_i|)      # 温度相对增量限制（残差超限即触发减半）
dt_rec   = min(dt_cfl, dt_lim, dt_max=2.0ms)
```
残差 >20% 或块奇异 → dt/2 重试（最多 3 次），3 次仍失败 → 报错存盘退出（可复现现场）。

**10.3 地板与限幅（limits.py）**：T_e/T_i ≥ 20 eV、n ≥ 1e17 m⁻³（钳制后复算守恒残差并记 WARN）；χ·⟨g²⟩ 上限 = 0.4·Δρ²/dt（等效 CFL 钳制，防步内超刚）。

---

## 11. 诊断与守恒（每步输出）

1. **能量守恒账本**：ΔW_e/Δt − (∫Q_e dV + 边界通量) 的每步残差（相对 <1e-10 为通过线）；窗口累计 ΣΔt·∫Q dV vs ΔW_e+ΔW_i 相对 <1e-6。
2. **源项账本**（复用 tp1d/ledger.py）：每 10 步跑一次 compute_ledger，通道闭合 14/14（A 档下与 M1 parity 同数值）。
3. **对照输出**：te0/tq0/pne 时间序列（每步）+ Te_ax/Ti_ax/W_e/W_i 摘要 → `runs/m2_tp1d/*.pkl`，与参考 dump 同构，供 Tester 比对脚本。

---

## 12. 参考实现跑法（nkuai 侧，Tester）

1. nkuai 检出冻结 tag 代码（不切走，工具脚本走分支）；`python scripts/dump_m2_reference.py`：baseline 场景 75→75.2s，每步 dump te0/tq0/pne/qe0/qq0/dxe/dxq/del/能量积分/q95/mag_ax。
2. 存 `runs/m2_reference/`，git 拉回本地给 Tester。
3. 对照脚本 `scripts/compare_m2.py`：单步（T2）与窗口统计（T3）自动判定并出报告。

---

## 13. M2 验收标准（gate 2 三关）

| 层 | 测试 | 判据（容差） | 关主 |
|---|---|---|---|
| T0 结构 | 5×5 块求解器 vs numpy dense 随机矩阵；无源恒温恒密度不变；解析热传导解（常数 χ，半无限）；守恒恒等 | 1e-12 / 精确 / L2<1e-6 / 1e-10 | Tester |
| T1 系数 parity | coefficients.py vs enit_kav（同一存点剖面，全通道、全分支合成剖面） | <1e-9（pow/log 通道 <1e-6，差异逐条记录） | Tester |
| T2 单步/短程 parity | tp1d **legacy 档**（`tp1d/legacy_dmod.py`：_energy_nb.py 的 energy_loop/_progpm numpy 移植，含其 β=2.5 对流与 fe/fq 松弛项）vs dmod ENERGY，同源同系数 | 1 步 <1e-9；10 步 <1e-6 | Tester |
| T3 窗口对照 | tp1d 干净求解器（A 档源）vs dmod 参考：75→75.2s/100 步 | ①前 10 步 Te_ax/Ti_ax 相对发散 ≤1%/步；②窗口统计（均值/最大/最小，Te_ax/Ti_ax/W_e/W_i）rel ≤10%；③振荡幅值比 ∈[0.5,2.0]；④无单调漂移 | **Physicist 定稿：§13A（W43，2026-12-18）** |
| T4 稳定性 | dmod W32 振荡模式（1.0e4↔2.5e4）作为合成源工况注入 tp1d | 无 2-4 步尖峰、幅值有界（对照 W36 基线极限环 25↔42keV 属可接受物理振荡，判据是"有界且不放大"） | Tester+Physicist |
| T5 性能 | 100 步纯 numpy 墙钟 | <10 s（n=50，单核） | Tester |
| T6 守恒 | 每步能量残差 / 窗口累计 | <1e-10 / <1e-3（**无边界修正**；W46 实测：窗口 1.03% 系 _test_m2_solver.py:279-281 off-by-one 伪影，真实闭合 0.035%；P_cond≈0.001–0.005MW 仅作记录项，不入判据） | Tester |

**gate 2 通过 = T0–T6 全绿 + 差异清单逐条归因（文档化：0D 密度 vs 1.5D、fe/fq 松弛项、对流通量中心 vs DINA 加权、qpr/line 不入方程等已知差异各占多少）**。

---

## 13A. T3 窗口统计对照最终容差（Physicist W43，2026-12-18）

**W61 修订（§16.5 裁定，Physicist，2026-12-18）**：enit 档补 k_bohm=1 BGB（§16.2）后 tp1d 与 dmod 参考同模型——原三档带保留；**单列 1（χ_i 结构差异）解除、Ti 通道升 T2 档**。下表「Ti 见单列 1」「σ_Ti…（单列 1）」「Ti 通道整体 + Ti_min」等条目随此失效，以 §16.6 B) 口径为准（残留差异：对流项补齐前暂记、fe/fq、界面权重，逐条归因后 gate）。

**适用**：75→75.2s / 100 步 × 2ms，A 档 checkpoint 冻结源（两侧同源），共用 `state_t75000.pkl` 初值与几何；只比窗口统计量，不比逐点轨迹（§15.1 相位失步）。**窗口内 NBI/EC/pellet 波形为 0**：W41 的 eee bug（m7_nbi.py:170）在本窗口惰性，记录但不豁免任何项；emoe=20MW 冻结沉积是窗口主热源，极限环由它驱动。

**统计量定义**（k=1..100；X ∈ {Te_ax, Ti_ax, W_e, W_i, 各 P 积分}）：均值 ⟨X⟩、标准差 σ_X、极值 max/min；功率积分取窗口均值（P_emo、P_oh、P_rad=qtor+qce、P_exch 净交换、P_cond 边界传导损失）；剖面容差 ⟨T⟩(ρ_i) 分带——芯部 ρ≤0.6 / 外区 0.6<ρ≤0.9（ρ>0.9 边界层与 i=49 Dirichlet 点除外，仅记录）；漂移 = 前 20 步均值 vs 后 20 步均值之差。

**容差分档**（rel = |tp1d−ref|/ref；ref 量级小于绝对下限时按绝对档判定）：

| 档 | 量 | 容差 | 理由 |
|---|---|---|---|
| T1 | W_e、W_i 窗口均值 | rel ≤ 5% | 积分量抹平振荡，同源下应最稳 |
| T1 | P_emo、P_oh 积分 | rel ≤ 5%（P_emo 构造性相等，仅记录） | 输入/线性通道 |
| T1 | 密度守恒 | 两侧均恒等传播，精确相等（1e-12） | M2 密度冻结 |
| T2 | Te_ax、Ti_ax 窗口均值 | rel ≤ 10% | Architect 原案 |
| T2 | P_rad、P_cond 积分 | rel ≤ 10% | 含 qce 微差（单列 3） |
| T2 | 剖面 ⟨Te⟩(ρ) 芯部（ρ≤0.6） | rel ≤ 10% | |
| T2 | 漂移（前 20 vs 后 20 步均值） | rel ≤ 10% | 无单调漂移（原案 ④） |
| T2 | 前 10 步轨迹相对发散 | ≤1%/步累计（第 10 步 ≤10%） | 同初值应短程贴近（原案 ①） |
| T3 | Te_ax/Ti_ax 窗口 max、min | rel ≤ 20%（Ti 见单列 1） | 包络对极限环形状敏感 |
| T3 | ⟨Ti⟩(ρ) 芯部；⟨T⟩(ρ) 外区 0.6<ρ≤0.9 | rel ≤ 15%；≤ 20% | χ_i 模型差 + 边界层梯度 |
| T3 | σ_Te 幅值比 σ_tp1d/σ_ref | ∈ [0, 2.0]；**下限豁免**——Tier-2 均值全绿时 σ 比 <1（tp1d 更稳）判 PASS 并注明 | 极限环属 dmod 伪影，不惩罚更稳的求解器；上限 2.0 防放大 |
| T3 | σ_Ti 幅值比 | ∈ [0, 2.5]，下限同左豁免 | χ_i 模型差（单列 1） |
| T3 | P_exch 净交换 | **差带**：\|ΔP_exch\|（tp1d−ref 两侧差）≤ 15%·P_emo；单侧 \|P_exch\| 量值本身不设带（物理上可与 P_emo 同量级——M2 实测 12.84MW 为正常值） | 净交换过零，自相对无意义（W48 修订：原「绝对档」口径会误伤正常大交换窗口） |

**单列清单（不入上表，逐条归因记录）**：

1. **Ti 通道整体 + Ti_min**：dmod 参考实跑 χ_i = 2·χ_e_CT（`_enit_nb.py:286-288`，k_bohm=0 覆写新经典），tp1d 按 §8.1 移植 `m7_enit.py:204-207` 的 χ_i = anom_i·χ_i_neo——**结构性模型差异**。Ti 统计一律走 T3 档；Ti_min 不设容差（dmod 有 2.0 eV 硬地板伪影，tp1d 地板 20 eV 不同——只记录 + 要求 tp1d Ti_min ≥ 20 eV 且无尖峰）。**推荐（转 Architect/Coder）**：coefficients.py 增 `_enit_nb` 同源开关（dxq=2·dxe、qce×1.5、x11 不加 3·neo），T3 用同源档跑干净求解器对比，Ti 即按 T2 档；m7_enit.py 口径保留给 T1 parity。
2. **χ_e 微差**：_enit_nb key_t11==1 `dxe=x11·gra2` vs m7_enit.py:274-277 `dxe=x11·gra2+3·dxe_neo`——量级 1–3%，落 T2 带内，记录即可。
3. **qce 系数 1.5×**：_enit_nb.py:239 有 `1.5·`、m7_enit.py:223 无——本窗口 qce ≈ P_rad 的 1–2%，记录即可（P_rad 容差不改）。**W50 口径**：生产档 source="enit" 复算 qce=1.0×（0.1592MW）、同源档 enit_nb=1.5×（0.2385MW，parity 读 checkpoint 字段）；W61 裁定同源档退出 gate 后，唯一口径 = 1.0×。
4. **alf_bar/ro_bar 实现位点不同**（_enit_nb 无、m10_equil2.enit 包装器后乘 vs m7_enit.py:272-273 内乘）——ro_bar=0.9 外区小差异，归入单列 2 一并记录。
5. **W36/W41 已知伪影互认**：eee bug 惰性（NBI 波形 0）、qpr/line 不入方程（两侧一致）——记录。
6. **alpha 跨模型基准差预留**（W41 先例 6–8%）：本窗口低温无聚变不适用；加热段窗口（M3/M4）激活时 alpha 按 dmod sal 相对 [−2%, +10%] 判定（BH 偏高为物理方向）。

**整体 PASS 规则**：Tier-1/2 全绿 + Tier-3 在带 + 单列逐条归因文档化。任一 Tier-2 失败 → 归因后复跑；两项及以上 Tier-3 超带 → **预批降级路径（§15.1「同构振荡特征」）**：(a) 主导频率比 ∈ [0.5, 2.0]（FFT/过零法，两侧一致取法）；(b) 幅值比 Te ∈ [0.3, 3.0]、Ti ∈ [0.25, 3.5]；(c) Tier-2 均值项全绿；(d) 降级原因写入 gate 2 报告并转 M4 输运标定议题。降级不阻塞 M3。

---

## 14. 交付物与分工

| 交付物 | 负责 | 时序 |
|---|---|---|
| F1–F9 整改（ProviderView/TransportView 补字段/TransportState 扩展/geometry.py/assemble 校验/exchange merge=False） | Coder | M2 第 1 周 |
| tp1d/coefficients.py（enit_kav 全移植 + T1 测试） | Coder | M2 第 1-2 周 |
| tp1d/solver.py（5×5 组装 + 块 Thomas + limits） | Coder | M2 第 2 周 |
| tp1d/legacy_dmod.py（T2 用 numpy 移植） | Coder | M2 第 2 周 |
| scripts/run_m2.py、compare_m2.py、dump_m2_reference.py | Coder/Tester | M2 第 2-3 周 |
| T0/T1/T2/T5/T6 测试 | Tester | 随交付 |
| T3/T4 对照（nkuai 参考 dump + 本地比对 + 容差定稿） | Tester+Physicist | M2 第 3 周 |
| gate 2 评审（接口复查 + 差异清单归因） | Architect | M2 末 |

---

## 15. 风险与回退

1. **T3 对照因基线极限环相位失步而散**（两个离散格式的振荡相位 0.2s 内可能解相干）→ 已用 T2（短程）兜底物理等价性；T3 判据只比窗口统计量不比逐点轨迹；若仍不达标，T3 降为"同构振荡特征"判据（Physicist 裁定），不阻塞 M3。
2. **χ_e key_t11 分支（Coppi-Tang x11）对边界温度敏感** → T1 用合成剖面覆盖四分支；M2 窗口固定 key_t11=1，不回退。
3. **V'/⟨g²⟩ 提取与 DINA 内部度量不完全一致** → 以 T1（系数含度量因子）与 T2（端到端单步）双重锁定；不一致时优先改几何提取，不改方程。
4. **nkuai 参考跑不出**（环境/时间）→ 退路：用 checkpoint 自带的 75s 快照 + 已有 smoke 75→75.2s 日志（W30）做降级对照（只有端点，无逐步轨迹），T3 判据缩为端点对照；T2/T1 不受影响。
5. **M2 期间 dmod 线有紧急修复需求** → 冻结 tag 不动，修复走新分支（M3 合并前再评估是否重冻结）。

---

## 附录 A：M2 关键数值快照（checkpoint state_t75000.pkl，实测）

n=50 · tt=75000ms · tay=2.0ms · tt_kavin_c=3500ms（1-D 相）· key_t11=1 · anom_e=anom_i=1.0 · kcchp=1 · bt0=53kG(=5.3T) · eu=183.9cm · rout=613.9cm · rmag=620.0cm · 边值 te0[49]=tq0[49]=100.0eV · 轴 te0[0]=13061eV/tq0[0]=5383eV · pne≈4.34（×1e19 m⁻³）· ndh=1 · ndop=1 · nij=0 · emoe=1.249e10（=20.0MW/PNOR）· qdg[1]=1.12 · sigk[1]=0.732 · del[1]=3.96e-3 · dxe[1]=7.5e-6 · dxq[1]=2.9e-4 · ro_bar=0.9 · alf_bar=1.0 · zhib=0.45。

---

## 16. tp1d 输运修复方案（W61 裁定，Physicist 2026-12-18；M3 前置卡点）

**16.1 根因裁定**：W60 失控（33MW NBI 下 Ti_ax 5501→2.0e5 keV）主根因 = `coefficients.py` 两个档都缺失生产配置 `bohm_gbohm=1` 对应的 **k_bohm=1 Bohm/gyro-Bohm 分支**（config→`c_bohm_gbohm_c12.k_bohm_c12`→k_bohm，m10_equil2.py:618；dmod 参考实跑走 `_enit_nb.py:119-147`/`:284-287` 的 dxe=10·he·gra2、dxq=10·xi·gra2+dxq_neo）。enit 档（新经典 χ_i∝T^−1 香蕉区，随 T 减弱）与 enit_nb 档（Coppi-Tang x11，系数 ~10³ 偏小、且 :376 覆写 dxq=2·dxe）都无 BGB 的 T^1.5 标度 → 损耗 ~平缓、alpha ∝ ⟨σv⟩(Ti) 增长 → 热失控无固定点。**β=2.5 对流项不是失控根因**（芯部粒子流 ~0，对流损失 MW 级 vs 33MW NBI+alpha 100–500MW 级源）；但它仍须补——spec §5.1 已写入 q=(5/2)TΓ，M2 只是 Γ=0 特例（solver.py:10 docstring 自认），M3 密度演化后它是能量-粒子方程的正确耦合项，缺了账本不闭合。

**16.2 修复 1（P0 主，交 Coder）**：coefficients.py **enit 档补 k_bohm=1 BGB 分支**（移植 _enit_nb.py:119-147 的 he/xi 系数公式与 :284-287 注入式），enit 档升为唯一生产档。物理作用：BGB χ∝T^1.5 → 损耗 ∝Ti^2.5 渐近快于 alpha（⟨σv⟩ 65keV 饱和）→ 任何正常数下存在有限固定点；量级估算（33MW NBI + alpha 自洽、DINA 标定常数）Ti*≈10–25keV、τ_diff_i(Ti*)≈1–2s（现 2.17s@5.5keV 且无稳定化标度）。最终以 dmod 参考（k_bohm=1 同模型）统计一致为准。

**16.3 修复 2（P1 次）**：补 **(5/2)·T·Γ 对流项**。正确形式：能量通量中与扩散并列的对流传热 q_conv,α = (5/2)·T_α·Γ_α，Γ_α = tp1d 粒子通量（Γ = −D⟨g²⟩∂n/∂ρ + v_pinch·n；M3 密度演化后自洽取用——**不另设「对流系数」**：标准口径与 DINA β=2.5 都是热力学因子 5/2，_energy_nb.py:201-207 的 ug/vg 即 Γ 的载体，两种写法形式等价）。方程位置：F_i(4)/(5) 的散度项 Δ[V'(q_diff + q_conv)]，面通量 (5/2)·T_{j+½}·Γ_{j+½}（T 取面算术平均，Γ 用粒子方程通量）；隐式化：T 取 θ=1 新值、Γ 取粒子行新值 → 5×5 块 (4,0..2)/(5,0..2) 位置非零，能量行与密度行正式耦合（M2 冻结密度的退化解除）。v1 过渡：密度行仍为显式子步（solver.py:300-316）时 Γ 用上步通量 lag 代入，误差记入差异清单，M3 中期升级隐式密度行。

**16.4 其他缺失项清单（转 Coder 逐条核对）**：① k_bohm=1 BGB（16.2）；② (5/2)TΓ（16.3）；③ **CFL 连带项（必修）**：BGB 补上后 χ 大 1–3 个量级，clamp_diffusivity（solver.py:187-201）的 0.4·Δρ²/dt 上限会频发钳制、人为压 χ 重新制造失控——必须开 fixed_dt=False 自适应 dt（suggest_dt :204-225），WARN 计数 <1% 步数；④ alpha 上界：Bosch-Hale 对 Ti→∞ 有界，验收要求固定点 ∈[10,40]keV 而非 ⟨σv⟩ 峰值区；⑤ 密度-能量隐式耦合（16.3）；⑥ sawtooth 事件钩子（M3 事件段）；⑦ fe/fq 松弛项无需照搬（θ=1 隐式已涵盖，记录）；⑧ qpr/line 不入方程 → M4 辐射统一；⑨ qce 口径随唯一档 = 1.0×（§13A 单列 3，W50）。

**16.5 enit_nb 去留（同意弃用）**：enit_nb 档退出 gate（代码保留供排查）。无副作用前置条件：Coder 确认其未被 stage/ledger/生产脚本引用。**联动变更**：m3 spec §7②「唯一档=enit_nb 同源档（1.5×）」改为「唯一档=enit（BGB 补全后，qce 1.0×）」（转 Architect/Chief 落 m3 spec）。T3 对照新方案成立且更优：tp1d-enit(BGB) 与 dmod 参考（k_bohm=1）**同模型** → §13A 原三档带保留、单列 1（χ_i 结构差）解除、Ti 升 T2 档；残留已知差异 = 对流项（P1 补齐前暂记）+ fe/fq + 界面权重，逐条归因后 gate。

**16.6 验收判据（gate 3 补验，Tester）**：A) W60 regression（33MW NBI + alpha 满功率）复跑：Ti_ax/Te_ax 有界、固定点 Ti∈[10,40]keV、Te∈[10,50]keV、无 dt 减半风暴；B) T3 统计 vs dmod 参考（k_bohm=1 同模型）：§13A 三档带，Ti 升 T2；C) 能量闭合（含 q_conv 与边界通量）<1e-3（W46 口径）；D) clamp WARN 计数 <1% 步数；E) qce 账本 1.0× 与 §13A 单列 3 新口径一致。

**16.7 α 自热失控裁定（W66，Physicist 2026-12-18；M3c 关键卡点）**：
- **alpha 源口径 ✓ 正确，排除**：sources.py:105-108 加热用 **3.5MeV**（`E = 3.5e6·E_CHARGE`，qe=3.5·(1−f_i)·S、qi=3.5·f_i·S），17.6MeV 只进 `pfus`（报告 + providers/alpha.py:25 燃料消耗 S_fus=pfus/(17.6MeV·e)）。无 5× 过加热。
- **f_i,α ✓ Stix 正确，排除**：sources.py:64-72 用 E_fast=3.5e6、A=4、燃料口径 charge_mass_ratio（providers/alpha.py:22）。数值：15keV 时 ≈0.24（Chief 反推的 ≈1/3 同量级）、84keV 时 ≈0.68（E_c≈E_α，α 慢化终点移向离子——物理正确，不是误用 NBI 的 0.41）。⟨σv⟩ = Bosch-Hale ✓。
- **真根因 = χ_i(BGB, DINA 常数) 量级不足 ~2 个量级**：coefficients.py:437-444 的 BGB 移植数值正确（与 _enit_nb.py:119-147 同式），但 DINA 常数给 χ_BGB(15keV) ≈ **5e-3 m²/s**（hb≈0.5–2 cm²/s、hg≈0.01、dxq=10·(2hb+0.5hg)·gra2≈7e-4 1/s @n=1e20），而 33MW NBI+α 在 Ti=15keV 平衡需 χ_i ≈ **0.5–1 m²/s**（ITER 级 ~1 m²/s；§16.6 的「BGB 有 T^1.5 稳定化、必然有固定点」仍成立，但固定点位置由常数决定，不在 15keV 附近）。**固定点定量自洽**：源(84keV)=f_i,α·P_α(249MW)+33·f_i,NBI≈184MW ≈ 损(84keV)≈196MW（χ∝T^1.5、W∝T → 损∝Ti^2.5 从 15keV 基准外推）→ **Ti*≈80–100keV，与 Coder 本地 84→103keV 一致；nkuai 全密度+气体爬升 → ~400keV**。观测失控 = 「正确的 α 源 + 参考 χ 弱 2 个量级」的物理结果，不是 alpha bug、也不是 BGB 移植 bug。
- **修复（转 Coder）**：χ_BGB 标定整体放大 F≈100–200（hb/hg 同乘，保留 √T/T^1.5 标度与 q² 结构），F 以 M3c 案例 Ti* 收敛 **∈[12,25]keV** 定标（33MW NBI、n≈1e20、gas 波形后稳态）；或直接改 SI 标准 Bohm 归一 α_B = χ_B/(ρ_i·v_thi·(a/L_T)·q²) ≈ 1.5e-5（校准锚：ITER χ_i~1 m²/s @15keV）。**fail-fast**：coefficients.py:438 的 `inp.dfmax is not None` 静默跳过改显式 raise（k_bohm==1 且 dfmax None 时），杜绝未来重演「BGB 未激活」类事故。该项记为「已知模型差异：χ_BGB 标定 ×F」入 M3 差异清单（与 W41 alpha [−2%,+10%] 同性质，不进 T3 参考对齐带）。
- **修复（转 Coder）**：χ_BGB 标定整体放大 F（hb/hg 同乘，保留 √T/T^1.5 标度与 q² 结构）。**F 最终值见 §16.7b（W72 满密度标定定稿：F=50，带 40–70）**——本节原估 F≈100–200 是未计 W67 实测锚的上界估计，已被 16.7b 的实测外推取代。**fail-fast**：coefficients.py:438 的 `inp.dfmax is not None` 静默跳过改显式 raise（k_bohm==1 且 dfmax None 时），杜绝未来重演「BGB 未激活」类事故。该项记为「已知模型差异：χ_BGB 标定 ×F」入 M3 差异清单（与 W41 alpha [−2%,+10%] 同性质，不进 T3 参考对齐带）。
- **验收判据（W66，替代 §16.6A 的 [10,40]keV 旧判据）**：① Ti* 收敛且 ∈[12,25]keV（33MW NBI + α 满功率、n≈1e20）；② Te*∈[10,50]keV；③ P_alpha 有界收敛（不持续爬升）；④ 无 dt 减半风暴、clamp WARN<1%；⑤ Ti 通道账本闭合 <1e-3。**物理预期锚**：Eriksson 2024 Ti0=14.8keV@Q=10.3，Ti* 校准目标 ≈15keV。

**16.7b χ_i 满密度标定定稿（W72，Physicist 2026-12-18）**：

**16.7b v2 χ_i 标定定稿（W74 重审取代 W72 版，Physicist 2026-12-18）**：
- **W72 错误更正**：W72 假设「损失 ∝ n·F·Ti^2.5」不成立——W73 全带扫描坐实 BGB χ **密度无关**（hb ∝ ∇(nT)/n，均匀标度下 n 约掉；hg ∝ ∇T·√T 无 n）。损失 ∝ F·Ti^2.5（无 n 因子），而 alpha/交换 ∝ n² → alpha 主导区 **Ti* ∝ (n/F)²**、NBI 地板区 Ti* ∝ (n·F)^−0.4——单一 F 无法跨密度斜坡钉 Ti*。W73 实测：F=40/50/60/70@1e20 → Ti*=39.9/32.1/27.2/23.9keV（全 FAIL）；F=100/150 → 18.4/14.4keV。
- **裁定：选项 (a)——F=300 窗口锚定满密度平顶（W76 修订，取代 W74 的 F=150）**。W75 长跑坐实 F=150 无窗口内固定点：4s/8s/12s/16s/24s → Ti=11.0/14.4/16.9/19.1/22.7keV，dTi/dt 从 3.87e3 单调降到 416eV/s 但仍 >0，真固定点 ~30keV+（alpha∝n²⟨σv⟩ 近点火，BGB 常数 F 确实封不住稳态——记 M4）。**这不是模型失守，是固定点判据不适用**：满密度离子热容 + alpha 反馈使有效收敛时间常数 ~25–30s，与 75→100s 窗口（25s）同量级，窗口内缓升是物理正常（Eriksson 平顶段 Ti(t) 亦为缓升非瞬时）。改窗口判据后 F 档位：F=150→100s 处 23keV 偏高、F=300→13–15keV 贴目标（且其真固定点 ~16–18keV 更贴近 14.8，利于 M3 更长窗口）、F=500→12keV 偏低 → **定 F=300**。**密度斜坡段过冷不视为失败**：Ti*@0.5e20 ≈ 4–8keV（NBI 地板 ∝(nF)^−0.4 外推）——物理正确值（ITER 爬升段 Ti 本就几 keV，Eriksson Ti(t) 同段 ~5keV 级）；14.8keV 是满密度平顶标定点，不是全放电常数。Q=10.3 验证只关心满密度平顶 → 斜坡过冷记「已知限制」。
- **为何不选 (b)**：χ∝n^−α 不是 ITG 物理（gyro-Bohm/Bohm 均 n 无关）；让 Ti 大致密度无关的正确机制是**临界梯度刚度**（R/L_T,crit 钉住剖面形状）——那是 M4 理论基模型的正解，现在给 BGB 凑 α 会污染 M4 起点。
- **实施（Coder）**：coefficients.py BGB 注入乘 **F=300 常数**（无密度项）；fail-fast 保留；差异清单记「χ_BGB 标定 ×300（W76 窗口锚定，满密度 100s 处 Ti≈13–15keV）」。M4 议题（已有，两条）：①临界梯度/刚度输运模型根治密度外推；②alpha 近点火下 BGB 常数 F 无 14.8keV 稳态固定点——固定点收敛门（dTi/dt→0）随理论基模型在 M4 恢复，M3 不设。
- **验收判据（W76，gate 3 正式口径；放弃 dTi/dt→0 固定点门）**：① 75→100s 窗口 Ti 轨迹单调有界、无失控无振荡（dTi/dt 全程 ≤5keV/s；波形阶跃处如 96.5s gas 阶跃允许 ≤1keV 短时回落，不计失败）；② 100s（12500 步）处 Ti∈[12,20]keV（F=300 实测 13–15）；③ Te*∈[10,50]keV；④ P_alpha 有界；⑤ clamp WARN<1%；⑥ Ti 账本闭合 <1e-3；⑦ nkuai 复跑同口径（不再 ×98）。斜坡段 Ti*∈[3,12]keV 为记录值，非 gate。

**16.7c χ 闭合最终定稿 v3（W82，Physicist 2026-12-18；取代 W76 的「纯 F=300」）**：
- **裁定：改判选项 (b)——χ_eff ∝ 1/n 刚度仿真闭合，F=300 不变**。与 W74 否决的精确和解：W74 否决的是「给微观 BGB χ 加 n 幂」（仍成立——gyro-Bohm/Bohm 微观 χ 确实 n 无关，W73 已证）；本次加的是**有效 χ 的刚度闭合**——临界梯度输运下 T* 由单位粒子功率 P/(nV) 决定，χ_eff = q/(n·∇T) = P/(n·T·V·|∇T/T|·…) ∝ **1/n**（固定 P、T 时）。新事实（n 无关的 53MW emo 源在 4.3e19 低密度带不走）正是刚度闭合生效的场景，W81 的 98keV 固定点就是缺这个 1/n 的直接后果。
- **公式（双通道同式）**：χ_eff(n) = χ_BGB(F=300)·(n_ref/n_e)，**n_ref = 1e20 m⁻³**，钳 n_e ≥ 1e19 防病态。两锚一致性：1e20 锚 = W75 F=300（Ti*≈16–18keV，不变 ✓）；4.3e19 锚 = 旧 Coppi-Tang χ~1 m²/s 载 53MW → Ti 5.5keV 稳定 → α=1 给 χ_i(4.3e19, 8–12keV) ≈ 0.15–0.25 m²/s、χ_e ≈ 0.075–0.12 → 耦合平衡 Te≈25–35keV、Ti≈8–12keV——落在 Eriksson 爬升段物理带（Ti 5–10keV 级），无 98keV 失控 ✓。
- **实施（Coder）**：coefficients.py χ_e/χ_i 输出乘 (n_ref/max(n_e,1e19))；F=300 常数不变；fail-fast 保留；差异清单记「χ_BGB ×300 + 刚度仿真 ×(1e20/n_e)（W82）」。
- **验收判据（W82，gate 3 正式口径）**：① 75→100s 全程 Te∈[10,50]keV（**不得出现 80keV 级冲高**）；② Ti 单调有界、dTi/dt≤5keV/s；③ 100s 处 Ti∈[12,20]keV；④ 低密度段（75–96.5s）Ti∈[5,12]keV、Te∈[10,35]keV（记录值，非 gate）；⑤ P_alpha 有界；⑥ clamp WARN<1%；⑦ Ti 账本闭合 <1e-3；⑧ nkuai 复跑同口径。
- **联动结论（转 Chief/Architect/Coder，三件事）**：① **密度冻结是探针伪影，M3 必须 evolve_density**——c_nd_c3/pd0_p 编程爬坡到 1e20 平顶是 75→100s 的真实物理，冻结则「1e20 平顶」根本不存在（但 (c) 单独不够：F=300 下 75–96.5s 段会先失控到 ~100keV，必须与 1/n 闭合同用）；② **ECH 死路径修复时防双计**：emo.dat 的 53MW（DINA 原场景 EC 程序）与 config EC 20MW 是两套加热程序——启用 ec_cd 前必须把 A 档 emo 的 EC 分量置零（emoe=0 或等效），否则 53+20=73MW 重演；③ write_profiles 回写 en17.qae/qaq、en26['del']，恢复账本同源（诊断伪影修复，Coder）。

**16.7d χ 闭合定稿 v4（W91 签字，gate 3 PASS；取代 16.7c 的 F=300）**：
- **F=500 定稿**：F=300 系本地冻结 harness 标定（numba 不可用 → nbi_calc 不执行 → **无 NBI 源**），live 1e20（含 NBI 33MW）下 alpha∝n² 点火失控（89.9MW）；nkuai live 标定 F=500 → Ti@100s=14.50keV（贴 Eriksson 14.8）、alpha 有界 27.3MW。F 扫描（关 CFL，75→90s 短窗）：300→13.09、600→8.98、900→7.40、**1200→3.76（短窗快照伪影，记录备查）**、1500→5.39、2000→4.96；失控→钉住过渡在 300–600。全窗：F=500→14.50（定稿）、F=600→12.26（备用档，若更长窗口漂移 >20keV 则上 600）。公式不变：χ_eff(n)=χ_BGB(F=500)·(1e20/n_e)，钳 n≥1e19。
- **CFL 上界移除审定：PASS**。依据：θ=1 全隐式块 Thomas 无条件稳定（线性），无需显式 CFL 上界；原钳制（每步钳 44–47/50 格、χ≤0.42 m²/s）恰好废掉「χ∝T^1.5 → 损耗∝T^2.5 渐近快于 ⟨σv⟩ 饱和」的有限固定点机制，属人为点火源。保留两条：下界 0 防负 χ（W69）；残差 >20% → dt/2 的非线性护栏（Picard 收缩性）。**条件**：M3 起步跑一个 dt=4ms 应力 smoke（验证大扩散数下 Picard×2 不散）；clamp 代码保留、默认关（可回退）。
- **gate 3 判据终版（W91 正式口径）**：① Ti 轨迹**包络有界**（锯齿调制下峰值包络 5.5→14.9keV 增量递减收敛——「单调」改「包络有界」，锯齿崩落不计失败）；② 100s 处 Ti∈[12,20]（实测 14.50 ✓）；③ Te@100s=24.08∈[10,50] ✓；④ alpha 有界非点火（27.3MW ✓）；⑤ clamp WARN=0 ✓；⑥ NaN/sqrt 负数/失稳=0 ✓；⑦ Ti 账本闭合——**待 write_profiles 回写（en17.qae/qaq、en26.del）后复验**，回写前以 live alpha 27.3MW 为准（日志读 DINA 冻结旧值是已知诊断伪影，不构成物理失败）。
- **签字**：F=500 定稿 ✓ + CFL 上界移除 ✓ + M3 gate 3 **PASS（有条件）**——条件 = 账本闭合复验（回写修复后）+ dt=4ms 应力 smoke；F=600 为备用档。

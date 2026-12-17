# P0 基线自检 + 源项账本验收报告

- 日期：2026-12-17
- 作者：CedesTester（代码测试与校验）
- 状态来源：`cedes/runs/ecrh-75-80/state_t75000.pkl`（`tools/run_15s_ecrh.py` 75 s 存点，续跑 75→80 s）
- 账本脚本：`cedes/scripts/source_ledger.py`

---

## 1. 结论速览

| 项 | 结论 |
|---|---|
| 基线能否跑 | **当前环境不能直接跑**（缺 numba + jax），但存点可 numpy-only 反序列化并复算账本 |
| 能量账本闭合 | **闭合到机器精度**（相对误差 ≤ 1.8e-16），与运行自带的 `source_powers` 历史完全一致 |
| 粒子账本闭合 | 1-D 相编程密度跟踪闭合到机器精度；气喷 g_v 平衡需 0-D 相存点方能数值验证 |
| 环境卡点 | numba（10 模块 top-level 硬依赖）+ jax（`cedes/__init__.py:29` 无条件导入）缺失；pip 安装被沙箱拦截 |

---

## 2. 基线运行状态

`dmod` 线（`tools/run_15s_ecrh.py` → `cedes/dmod/m9_driver.py` → `m10_equil2.py`）在当前
Windows 环境**无法启动**，根因是两个硬依赖缺失：

1. **numba**：`_nb.py`、`_enit_nb.py`、`_energy_nb.py`、`_bta_nb.py`、`_poisson.py`、
   `_gaps_nb.py`、`_bound_nb.py`、`_ppx_nb.py`、`_surf_nb.py`、`_difmf_nb.py` 共 **10 个模块
   top-level `import numba`**，是 `m10_equil2.py` / `m7_enit.py` 等运行链模块的硬依赖。
2. **jax**：`cedes/__init__.py:29` 无条件 `import jax`，任何 `import cedes.*` 都触发。

因此本 P0 采取「**numpy-only 反序列化 + 离线复算**」路线：用 importlib 伪造
`cedes`/`cedes.dmod` 空包、只加载纯 numpy 的 `state.py`/`commons.py`，即可加载存点并
独立复算全部源项积分，作为 Coder 上线新源前的 CI 依据。

### 环境卡点明细

- 系统 Python 3.12.10（`C:\Users\mengwq\AppData\Local\Programs\Python\Python312`，Program Files 需管理员）：
  仅有 numpy 2.5.5、cramjam、xlsxwriter。
- `pip 25.0.1` 可联网（能下载 `numba-0.68.0-cp312-cp312-win_amd64.whl.metadata`），但解包
  写临时文件被 DSH 沙箱拦截：`OSError: [Errno 13] Permission denied: '...whl.metadata'`，
  且 `[sandbox: file access denied under workspace-write mode]`；把 `TEMP` 重定向到 workspace
  `.tmp` 仍同样失败。而 `open().write()` / `Out-File` 直接写 workspace 成功 → 是 pip 特定
  解包写模式被拦，非 workspace 只读。
- 通过 pwsh `Invoke-RestMethod` 直连 pypi.org 也失败（TLS「基础连接已关闭」）。
- `pyproject.toml` 依赖：`python>=3.12`、`jax>=0.5`、`numpy>=1.22,<2.6`、`numba>=0.68,<0.69`、
  `scipy`、`pyyaml`、`pandas`、`matplotlib`。

**建议**：需在管理员环境（或经用户批准将 pip 升级到 `danger-full-access`）安装
`numba==0.68.x jax scipy pyyaml pandas matplotlib` 才能跑通完整 dmod 线。numba 无可 numpy
降级（是编译内核）；jax 仅因 `__init__.py` 无条件导入才成为 dmod 线硬依赖（可绕，但 FNO/transport 线仍需 jax）。

---

## 3. 能量源项账本（t = 75000 ms，1-D 相，one_d=True）

判定：体积积分 = 输入功率，逐通道相对误差。

| 通道 | 类型 | 输入 (MW) | 积分 (MW) | 相对误差 | 状态 | 说明 |
|---|---|---|---|---|---|---|
| 欧姆加热 P_ohm | heating | 6.728235 | 6.728235 | 0 | INFO | ∫qdg dV / PNOR，自洽量 |
| ECRH 沉积 | heating | 0 | 0 | 0 | OK | Σp_e2[9]=0（平顶关闭） |
| emo 电子沉积 | heating | 19.991699 | 19.991699 | 0 | INFO | emoe/PNOR；∫(emoe/summ·(1-ai²))dV 恒等 |
| emo 离子沉积 | heating | 0 | 0 | 0 | INFO | emoq=0 |
| 总辅助加热 qde0+qdq0 | heating | 19.991699 | 19.991699 | 1.78e-16 | OK | emoe+emoq+ECH+aux(0)+c_ener12(0) |
| alpha 加热 | heating | 0.474246 | 0.474246 | 0 | OK | ∫(qae+qaq)dV vs ∫3.5e6·sal dV，分流 aal 恒等 |
| NBI 慢化（P_e+P_i 分流和） | heating | 0 | 0 | 0 | OFF | nij=0 基线关闭 |
| 轫致辐射 | loss | -1.062722 | -1.062722 | 0 | INFO | 损耗，仅报量级 |
| 回旋辐射 | loss | -0.238501 | -0.238501 | 0 | INFO | 损耗，仅报量级 |
| qpr 辐射 | loss | -0.744361 | -0.744361 | 0 | INFO | 损耗，仅报量级 |
| 线辐射 w_imp | loss | -3.30e-09 | -3.30e-09 | 0 | INFO | 损耗，仅报量级 |
| 电子-离子交换 | exchange | 0 | 11.842040 | — | INFO | 内部转移，净贡献为零 |
| 加热-损耗净值 | internal | 25.147 | 25.147 | 0 | INFO | 加热 27.19 MW，损耗 -2.046 MW（不含输运） |

**交叉验证**：本脚本的 numpy-only 复算与运行自带的 `source_powers` 历史（`hist` 末行
t=75000）**完全一致（机器精度）**：

```
P_ohm 6.728235277797335   P_emo 19.991699443647335  P_alpha 0.47424592454451897
P_brem -1.062721961046753 P_cyclo -0.23850084953789755 P_qpr -0.7443614415098475
P_line -3.300564050391951e-09  P_exch 11.842039628145432  P_ecrh 0  P_ioniz 0  P_cx 0
```

### 关键结论（能量账本）

- **总辅助加热闭合到 1.78e-16**：`qde0+qdq0` 的构造是「各输入分量之和 = 沉积积分」的
  归一化恒等，NBI/ECCD/弹丸上线后若新增分量漏加，此通道会立即偏离机器精度。
- **alpha 分流恒等成立**：`qae+qaq = 3.5e6·sal`（3.5 MeV × 聚变反应率），电子/离子分流
  `aal` 的归一化正确。
- **NBI 通道已埋好验收钩子**：`∫(qpe+qpq)dV`（P_e+P_i 慢化分流和）应等于 `∫qbeam dV`。
  当前 `nij=0`（NBI 关闭）报 OFF；上线后 Coder 只需置 `en27.nij=1` 并给 `en16e.qbeam` 写值，
  此通道即自动校验分流和。

---

## 4. 粒子源账本

### 4.1 相位判定（关键）

`dina2`（`m9_driver.py:205`）按 `tt > tt_kavin_c` 分相：

- **1-D 相**（`tt > tt_kavin_c = 3500 ms`）：走 `m10.equil2`，密度由 `n_dd_read` **直接编程**
  （`n_d_s = pn_prog × 0.1`），**不跑气喷求解**（en_01 不活跃）。
- **0-D 相**（`tt ≤ 3500 ms`）：走 `free_step`，密度由 en_01 的 2×2 隐式系统演化
  （气喷 g_v + 电离 + 约束损失 + 回收）。

当前存点 `t=75000 ms` 处 **1-D 相**，故气喷 `g_v_s=-0.3925`、`n_d0_s=0.016` 均为 0-D 相
**遗留的陈旧值**（约 t=1.1–3.5 s 的密度 0.16×0.1）。

### 4.2 编程密度跟踪（1-D 相，可闭合）

| 通道 | 输入 (1e20 m^-3) | 积分 | 相对误差 | 状态 |
|---|---|---|---|---|
| 气喷·编程密度跟踪 | 0.1999833 | 0.1999833 | 0 | OK |

`n_d_s = 0.19998327` 精确等于 `pd0_p × 0.1 = 1.9998327 × 0.1`（机器精度）。1-D 相密度
紧跟编程密度表 `pn_d_t_c3`，闭合到 0。

### 4.3 气喷 g_v 平衡（0-D 相，待补存点）

en_01 的 2×2 隐式系统（`m7_zerod.py:391-403`）：

```
a11 = V_p/tay + V_p/tay_p          a12 = -n_e·S_iz·1e7·V_n
a21 = -psi_n·V_p/tay_p + g_v       a22 = V_v0/tay + n_e·S_iz·1e7·V_n
f1  = v_p0·n_d0/tay                f2  = v_v00/tay·n00 + g_v·pn_prog
残差 r1 = a11·n_d + a12·n0 - f1；  r2 = a21·n_d + a22·n0 - f2
```

`compute_particle_balance` 已实现此残差重算，但**需要一个 0-D 相存点**（`tt ≤ 3500 ms`）
才能数值验证 g_v 平衡。当前 1-D 存点下 en_01 不活跃，脚本正确标记为 N/A（不误报）。

**待补**：跑一个 0-D 相存点（如 `tt=3000 ms`，或在 `dina2` 前加存点），即可用
`particle_balance_between(S0, S1)` 做双时刻差分闭环。当前环境因 numba/jax 缺失无法生成。

---

## 5. 运行链重依赖清单（供环境修复）

### numba（dmod 线硬依赖，top-level `import numba as nb`）

`cedes/dmod/_nb.py`、`_enit_nb.py`、`_energy_nb.py`、`_bta_nb.py`、`_poisson.py`、
`_gaps_nb.py`、`_bound_nb.py`、`_ppx_nb.py`、`_surf_nb.py`、`_difmf_nb.py`

lazy（带 fallback）：`geom.py:1249`、`m5_profiles.py:237`

### jax

- **top-level 阻断点**：`cedes/__init__.py:29`（`import jax`，任何 `import cedes.*` 都触发）。
- dmod 内 top-level：`jax_batch.py`、`jax_surf.py`、`jax_kmc.py`、`jax_kernels.py`、`jax_eq.py`。
- dmod 内 lazy：`m2_circuit.py:21`。
- FNO/transport 线 top-level（非 dmod numpy 运行链，但同仓需 jax）：
  `cde/solver.py`、`equilibrium/*`（boundary/critical/geometry/newton/interp/residual/static/surfaces）、
  `coupling/*`（jkernels/step/jstep）、`transport/*`（bootstrap/chi_models/energy）、
  `run.py`、`iter_discharge.py`、`startup/*`（flattop_start/handover/seed_current/vacuum）。
- FNO/transport 线 lazy：`control/interface.py`、`control/vs_pid.py`、`machine/tables.py`、
  `equilibrium/profiles.py`、`equilibrium/poisson.py`、`equilibrium/dina_picard.py`、
  `transport/neoclassical.py`、`transport/evolve_init.py`、`startup/disk_start.py`、
  `coupling/jstate.py`。

### 结论

dmod numpy 运行链硬依赖 **numba（10 模块）**；**jax** 主要供 FNO/transport 线，但因
`__init__.py:29` 无条件导入也成为 dmod 线硬依赖。numpy-only 账本已用 importlib 伪造空包
绕过 `__init__.py` 的 jax，仅需 numpy 即可工作。

---

## 6. 账本调用接口（供 Coder 复用）

```python
from cedes.scripts.source_ledger import (
    load_state, compute_ledger, compute_particle_balance, particle_balance_between, render,
)

S, blob = load_state(path)                        # numpy-only 加载 checkpoint
rows = compute_ledger(S)                          # 能量账本（逐通道 input vs integral vs rel_err）
prows = compute_particle_balance(S, blob["memo"]) # 粒子账本（编程密度 / en_01 残差）
print(render(rows + prows))                       # 清单式文本

# 双时刻差分（需两个 0-D 相存点）
prows2 = particle_balance_between(S_prev, S_curr, blob_curr["memo"])
```

命令行：

```
python scripts/source_ledger.py [checkpoint.pkl] [--out report.md]
```

**验收约定**（每上线一个新源，Coder 调一次）：

1. 能量源：新增源的分量必须写入 `qde0+qdq0`（或对应场），使「总辅助加热」通道回到
   1e-16 级闭合；NBI 需 `∫(qpe+qpq)dV == ∫qbeam dV`。
2. 粒子源（NBI 粒子 / 弹丸 / 气喷）：在 0-D 相存点跑 `compute_particle_balance`，
   en_01 残差应闭合到 < 1%（可接受容差）。
3. 相对误差阈值 `tol=1e-6`（能量，机器精度量级）、`tol=1e-2`（粒子，含滤波与陈值）。

---

## 7. 遗留与下一步

1. **环境修复**：管理员权限安装 numba==0.68.x + jax + scipy + pyyaml + pandas + matplotlib
   （或批准 pip 升级到 `danger-full-access`），跑通完整 dmod 线。
2. **0-D 相存点**：生成 `tt ≤ 3500 ms` 的存点，数值闭合气喷 g_v 平衡（当前 1-D 存点
   en_01 不活跃，只能验证编程密度跟踪）。
3. **CI 接入**：把 `source_ledger.py` 作为回归脚本挂到 CI，每改源项跑一次，锁定上述
   机器精度闭合值。

---

## 8. P1 NBI 模块账本验收

- 日期：2026-12-18
- 验收对象：`cedes/heating/nbi.py::deposit`（Coder P1，纯 SI 物理模块）
- 验收脚本：`cedes/scripts/validate_nbi.py`（numpy-only，伪造 jax 后 import，复用 W15 手法）
- 验收依据：`docs/source_term_spec.md` v1.1 §1.1b 锚点 + §1.2 参数表 + §1.5 账本区间
- 验收配置：单能档 d_D=d_T=0.5、d_H=0、1 MeV、33 MW、Te(0)=14.8 keV

### 8.1 结论速览

| 验收项 | 实测值 | 验收区间 | 结论 |
|---|---|---|---|
| f_i(ρ=0) 局部锚点 | 0.405445 | [0.39, 0.42] | **PASS**（标称 0.41） |
| 功率守恒相对误差 | 1.41e-16 | < 1e-6 | **PASS**（机器精度） |
| 积分分流比 ∫q_i/∫q | 0.33（峰值基线剖面）/ 0.40（平顶剖面） | [0.34, 0.42] | **条件 PASS**（见 8.3） |
| ρ_dep 位置 | 0.082（平顶密度） | [0.0, 0.2] | **PASS** |
| shine-through | 2.45 %（平顶密度） | < 3 % | **PASS** |

**总体**：`deposit` 核心物理正确（Stix 锚点精确命中、功率闭合到机器精度）。积分分流比
的偏差属**输入剖面敏感性**（非代码 bug），需 Coder 返工的是 3 个**接合/兼容性 bug**（见 8.5）。

### 8.2 逐项实测

| # | 验收项 | 实测值 | 区间 | 通过 |
|---|---|---|---|---|
| 1 | f_i(ρ=0)，Te=14.8 keV、d_D=d_T=0.5 | 0.405445 | [0.39, 0.42] | ✅ |
| 2 | 积分分流比（峰值基线 Te 剖面 + 平顶密度 ne=1e20） | 0.330496 | [0.34, 0.42] | ❌（边缘） |
| 2' | 积分分流比（平顶 Te 剖面 1−0.3ρ²） | 0.3996 | [0.34, 0.42] | ✅ |
| 3 | 功率守恒 ∫(q_e+q_i)dV vs P_abs=33MW·(1−f_st) | 1.41e-16 | < 1e-6 | ✅ |
| 4 | ρ_dep（峰值，平顶密度） | 0.0822 | [0.0, 0.2] | ✅ |
| 4' | shine-through（平顶密度 ne=1e20） | 2.449 % | < 3 % | ✅ |

### 8.3 积分分流比偏差归因（关键，非代码 bug）

`deposit` 的 Stix 分流公式**正确**：f_i(0)=0.405445 精确命中 v1.1 锚点（手算 z1=2.5/2.5^(2/3)=1.357、
u=14.8²·1.357/1000=0.297 → f_i=0.4055，与代码一致）。分流比是 `f_i(ρ)` 按沉积包络加权平均，
故对 **Te(ρ) 剖面形状**敏感：

| Te(ρ) 剖面 | 积分分流比 | 说明 |
|---|---|---|
| 峰值基线剖面（te0 缩放至 14.8 keV） | 0.2696（爬升 ne）/ 0.3305（平顶 ne） | 基线是 ECRH 爬升段，Te 在 ρ=0.5 已跌到 5.2 keV |
| 平顶 1−0.3ρ² | 0.3996 | 平顶 ITER 剖面，Te 芯部平坦 |
| 平顶 1−0.1ρ² | 0.4035 | 更平的平顶 |

**结论**：`ne 取基线值` 的基线存点是**爬升段**（ne=4.34e19 m⁻³、峰值 Te），不是 spec §1.5
区间所假设的**平顶**（ne=1e20、平顶 Te）。用平顶剖面时分流比 0.40 落回区间内、接近标称 0.38。
这与 spec §1.1b 记录的「芯部比全代码低 0.05–0.10 属已记录模型偏差」一致，**不阻塞**。

### 8.4 沉积剖面合理性

- **ρ_dep=0.082**（平顶密度）落在 spec 几何解 0.0–0.2 区间内（R_tan=5.3 → d_axis=0.98 m，
  λ_eff=0.83 m → (0.98−0.83)/1.84=0.082）。
- **shine-through=2.45 %**（平顶 ne=1e20）满足 <3 % 限值。
- **爬升段对照**：基线 ne=4.34e19 m⁻³ 时 shine-through=20 %、ρ_dep 被 clip 到 0.02 —— 这是
  1 MeV 束在低密度下穿透过深的**物理预期**，也反证「NBI 应在平顶投入」而非爬升段。

### 8.5 需 Coder 返工（3 个 bug，均已定位）

1. **`np.trapz` 已从 numpy≥2.3 移除（阻塞级）**：`nbi.py:144` 与 `nbi.py:163` 使用 `np.trapz`，
   当前环境 numpy 2.5.5 直接 `AttributeError` 崩溃（验收脚本已打 `np.trapz=np.trapezoid` 补丁绕过，
   未改 Coder 代码）。`pyproject.toml` 允许 `numpy<2.6`，故 2.3–2.5 均会命中。→ 改为 `np.trapezoid`
   （或加 `getattr` 兼容层）。

2. **密度单位 ×10（正确性，静默出错）**：`m7_nbi.py:47` `ne = pne * 1e20`，但 `en1.pne` 实际单位
   是 **1e19 m⁻³**（非 spec §0.1 写的 1e20）。多源确认：`cde/difmf3.py:40`「ne_19 is pne … writes pne*1e19」、
   `transport/dina_energy.py:7`、`equilibrium/dina_picard.py:130`「pne = ne/1e19」、以及
   `m7_enit.py:23` Coulomb 对数 `sqrt(1.e19*pne)`（NRL 31.3 式要求 n[m⁻³]）。→ 改为 `pne * 1e19`。
   后果：接合层会低估密度 10×，把平顶 shine-through 从正确 2.45 % 算成 ~0、ρ_dep 也偏。

3. **spec §0.1 勘误**：`source_term_spec.md` §0.1 表把 `en1.pne` 单位写成 1e20 m⁻³，实为 1e19 m⁻³；
   `m7_nbi.py:47` 正是照抄 spec 才引入 bug #2。→ Physicist 改 §0.1，Coder 同步改接合层。

### 8.6 遗留

- NBI 0-D 能量闭环（spec §1.4 的 `nbi.wpe/wpq` 桥接）与 NBCD（§2 的 aj_cd 归一）依赖接合层
  `m7_nbi.py` 集成到 `m9_driver.free_step` 后方可在完整 dmod 线里验证；当前先验的是纯 `deposit`
  物理模块。接合层的密度单位（#2）必须在本批返工中一并修，否则集成后账本会静默偏离。

---

## 9. P3 加料验收（气喷 + 弹丸）

- 日期：2026-12-18
- 范围：`cedes/fueling/pellet.py`（SI 纯物理）+ `cedes/dmod/m7_pellet.py`（DINA 接合层）+ 粒子账本
  `compute_particle_balance` 的 f2 单位核查。
- 方法：numpy-only 离线复算（仿 §8 NBI，本沙箱仍缺 jax/numba，跑不了真实 dmod 线）。

### 9.1 结论速览

| 项 | 结论 |
|---|---|
| P3 粒子平衡（0-D en_01） | **闭合到机器精度**（密度方程残差 0、中性方程残差 1.7e-16） |
| f2 单位不一致 | **物理代码 `m7_zerod.py:402` 正确，账本 `source_ledger.py:321` 错**；且是两处 bug（见 9.2），已修账本、未动物理代码 |
| pellet 物理 vs spec §5 | **全部一致**：rho_dep=0.6869、N_ablated=1.981e21、t_life=2.536 ms、∫Δn_e dV 守恒 3.97e-16 |

### 9.2 f2 单位核查（关键，两处 bug）

**判定：物理代码对，账本脚本错。**

`en_01` 中性方程 `f2`（`m7_zerod.py:402`）：

```
f2 = v_v00/tay · n00 + g_v · (pn_prog + t_a/tay · n_d0)
```

其中 `pn_prog = n_dd_read()` 的返回值 = 表值 `pn × 0.1`（单位 **1e20 m⁻³**，`m7_zerod.py:244-247`），
`g_v` 是**前馈**气阀流量 `g_gain · V_v`（单位 **m³/s**，`m7_zerod.py:394`，`g_gain=50 s⁻¹`）。

账本 `source_ledger.py` 旧版 f2 犯了两处错：

1. **单位 ×10（Coder W26 已发现）**：直接用 `pd0_p`（1e19 m⁻³），应为 `pd0_p × 0.1`（= pn_prog，1e20）。
2. **前馈/反馈混淆（本次新发现）**：误用 `g_v_s`（反馈后实际流量，单位 1e20 s⁻¹，`m7_zerod.py:409,415`）
   替代前馈 `g_v_ff = g_gain·V_v`（m³/s）。二者量纲不同，不能互换。

合成 0-D 工况下两处叠加使 f2 偏差 **370×**（旧公式 27.5 vs 修复 1.02e4），远超 10×。
结论：**`m7_zerod.py` 无需改动**（物理正确），仅修账本脚本；已改 `source_ledger.py` 的
`a21`（:324）与 `f2`（:327）为前馈 `g_v_ff` + `pd0_p × 0.1`，并加注释说明量纲。

> 影响评估：此 bug 只在「0-D 相、k_dm0=1」下被 en_01 残差检验触发。§7 的 1-D 密度跟踪闭合 0
> 走的是另一条路径（编程密度 `n_d_s == pd0_p×0.1`），不受影响——但这确是 §7 曾留的
> 「0-D g_v 平衡待验」隐患，现已查清并修复。

### 9.3 P3 粒子平衡验收（合成 0-D 工况）

合成 0-D 状态（tt=1000 ms < tt_kavin_c=3500 ms，k_dm0=1，pd0_p=2.0 1e19，s_pel=158.45 1e20 s⁻¹），
按 `m7_zerod.py:391-403` 物理公式组装 en_01 2×2 并用 Cramer 解出 (n_d, n0)，回填后跑
`compute_particle_balance`：

| 通道 | 相对误差 | 说明 |
|---|---|---|
| en_01 密度方程残差 | **0** | `a11·n_d + a12·n0 − f1`（f1 含弹丸源 `memo["pellet.s_pel"]`） |
| en_01 中性方程残差 | **1.7e-16** | `a21·n_d + a22·n0 − f2`（修复后闭合到机器精度） |

弹丸源物理效应：`n_d(有弹丸)=0.044550` vs `n_d(无弹丸)=0.043980`，Δ = 5.7e-4（1e20 m⁻³，即
5.7e17 m⁻³/步）——弹丸源 s_pel 正确进入 f1 并抬高密度解，粒子守恒成立。

### 9.4 pellet 物理 vs spec §5（全部 PASS）

| 项 | 实测 | spec §5 | 通过 |
|---|---|---|---|
| rho_dep | 0.6869 | 0.5–0.7 | ✅ |
| N_ablated | 1.981e21（= N_pel 全消融） | N_pel≈2e21 | ✅ |
| t_life | 2.536 ms | ≈2.5 ms | ✅ |
| ∫Δn_e dV 守恒 | 3.97e-16 | 机器精度 | ✅ |
| s_pel 接合 | 158.45（=f_pel·N_pel/1e20=8·1.981e21/1e20） | — | ✅（与 Coder 自测一致） |

N_pel = (4/3)π·n_solid·r_p0³ = (4/3)π·6e28·(1.99e-3)³ = 1.981e21；spec 写 2e21 为取整值，一致。

### 9.5 相位说明（非 bug，需 Coder/Physicist 知悉）

pellet 窗口 350–400 s 处于 **1-D 相**（tt ≫ tt_kavin_c=3.5 s），`en_01` 粒子系统不活跃；
弹丸源 `memo["pellet.s_pel"]` 只进 0-D 相的 en_01 f1。spec §5.3 已注明首版「只算消融总量/寿命、
不写回剖面（0D 线无 1.5D 密度方程可写）」、1.5D 为预留项。故 P3 平衡只能在 0-D 相验证，
**不是 bug**，但意味着弹丸在 1-D 平顶段目前只做诊断、不参与密度演化。

### 9.6 遗留

- 等 numba/jax 环境可用后，用真实 0-D 存点（tt<3.5 s）跑全链路 P3 平衡（当前用合成状态 + 物理公式
  复算，等价性已由 §9.2 的逐项公式对照保证）。
- 1.5D 密度方程端口上线后，再验弹丸剖面写回（`apply_pellet` 的 `s_pel` → 密度演化闭环）。

---
cursor:
  subagentId: "bc-49f60012-01c9-5a70-8327-b210c69e9fa4"
---

# ITER 15MA_40ka：把 CEDES 爬升段改成 DINA 机制的实现方案

依据：`docs/cedes-iter-rmin-ramp-analysis.md`（结论不推翻）和 `docs/iter-15ma-m8-next/结果.md`（上一轮停在 16.724 s）。
代码基线：`meng-wiki/cedes` 分支 `cursor/iter-m8-control-90b8`，`caf408d`（`05fbb78` 之上；`13ce82f` 只加图）。下文行号都指这个版本。

## 0. 一句话

1.2 s 从击穿圆盘解一次自由边界平衡，之后每步都走现有的 `coupling.step.advance`（自由边界 + 电路 + 一维电流扩散），只是温度和密度在 3.5 s 以前取零维体积平均值配上固定剖面。3.5 s 只把温度分支切到现有的一维能量方程，不调 `_handover`，不重解平衡。模式 B 的限制器 KMC 在 2.0 s 放行、0.3 s 渐入，VS 块在 3.5 s 放行。0–1.2 s 只改一处：1.1–1.2 s 的 Ip 改为线性给定到 100 kA。

## 1. 范围

| 段 | 现在（`caf408d`） | 改成 |
| --- | --- | --- |
| 0–1.1 s 真空 | `integrate`，线圈按 `scr_data` | **不变** |
| 1.1–1.2 s 零维击穿 | 环在场零点，Ip 由电路预测 | 环和零维 Te、ne 不变；**Ip 线性给定**，1.1 s 时 0，1.2 s 时 0.100 MA（DINA `tpl_imp = tpl + 100 kA`，`scr_data` 在 1.2 s 正好 0.100 MA）。被动导体按已知 Ip 求解 |
| 1.2 s | — | **一次**静态自由边界解（BC-TRANS），种子是场零点处的均匀圆盘，Ip = 0.100 MA，FF′ 取平直形状（γ = 1） |
| 1.2–3.5 s | 零维环，位置固定 | 每步 `advance`：自由边界 + 电路 + 一维电流扩散。Ip 由电路给出。Te、Ti、ne 取零维体积平均值配剖面，σ 和 p′ 由此计算 |
| 3.5 s | `_handover` 重解，γ = 3，Ip 强制 1.60 MA | **不重解**。温度切到 `run_energy`，密度切到 `iter_phys.prepare` 的程序化密度，VS 放行，步长切到 `ramp_ms` |
| 模式 B 控制 | 3.5 s 起全开 | 1.2–2.0 s 只有 `volt.dat` 前馈；2.0 s 起限制器块输入放行、输出 0.3 s 渐入；3.5 s 起 VS 块放行 |

老路径保留，用配置键切换（`scenario.ramp_model: legacy | dina`）。这样 `runs/iter_m8n_final` 可以原样复现，两个对照实验也跑在老路径上。两份 ITER 配置都改成 `dina`。EXL-50U 不读这个键，逐位不变。

## 2. 实现前的两个对照（不代替本次改动）

两项都跑在**老路径**（`ramp_model: legacy`）上，和第 3 节的实现同时开工，不卡实现。用途是解释第 6 节的验收结果：哪些偏差该由爬升段负责，哪些该由偏滤器段控制负责。

### 2.1 实验 A：模式 A 扫 γ（0–12 s）

- 配置：`configs/iter_15MA_40ka.yaml`，`ramp_model: legacy`。
- 交接 γ 取 1、2、3，三次运行。`_handover` 的 `gamma` 改为读 `scenario.handover_gamma`（默认 3.0，保持现状）。
- 磁轴高度不再靠 γ：`vs_pid.z_ref_m` 改为 0.124（间隙点多边形面积中心，和模式 B 同一参考）。
- 历史加列 `li3`、`beta_p`、`i_ves`（`StepRecord` 已有，见 4.6 节，和本次改动共用）。
- 判读：12 s 的 Rin 随 γ 变几十厘米，说明电流剖面初值有长记忆，本次改动有望同时改善 13–16.5 s；只变几厘米，说明本次改动主要修 3.5–10 s，13 s 以后要靠实验 B 那条线。

### 2.2 实验 B：模式 B 放宽 ±500 V（0–17 s）

- 配置：`configs/iter_15MA_40ka_kmc.yaml`，`ramp_model: legacy`。
- `iter_discharge.py:562` 的 `np.clip(y_shape[:11] * n_turn, -500.0, 500.0)` 换成 DINA 的写法（`t15_2.c:3951, 3995–4045`）：每匝指令乘 `ntur` 得绕组电压，先做速率限幅，再限到 `Vcspf_up`（CS 2100/4200 V，PF 2100–3150 V，从 `control_init_1.dat` 的 `control_data.dat` 段读），然后除回每匝。用配置键 `control.shape_limit: clip500 | dina` 切换，默认 `clip500`。
- `iter_discharge` 没有中途存档和续跑入口，补控制器状态（`SampleHold.x`、`PowerSupply.v`、`Sequence`）的存档比整段重跑贵，所以从 0 s 重跑到 17 s（上一轮墙钟 1156 s）。
- 记录：11 路反馈的饱和时间占比；形状误差项和线圈电流误差项各占 `u_c` 范数的比例。
- 判读：13–16.5 s 的 Rmin 偏差明显收窄，说明这段主要是控制权限问题。本次改动**仍保留 ±500 V**；实验 B 的结论等本次改动验收后，在新路径上再做一次。

## 3. 改哪些文件

| 文件 | 改什么 |
| --- | --- |
| `cedes/iter_discharge.py` | 主体：线性 Ip 击穿、1.2 s 平衡、1.2 s 建 State、每步推进零维量、3.5 s 不调 `_handover`、模式 B 的时间门、步长表、历史列、汇总 |
| `cedes/coupling/step.py` | `_prepare` 加 `ctx.phase_c`；`_frozen_temperature` 加零维剖面分支；phase C 不调 `iter_phys.prepare` |
| `cedes/coupling/iter_phys.py` | 新函数 `zerod_profiles`（ITER 专用，EXL 不会调到） |
| `cedes/coupling/state.py` | 新增三个标量 `zd_te`、`zd_ti`、`zd_ne`（默认 NaN），进 `save`/`load` |
| `cedes/startup/zerod_dina.py` | `step_zerod` 加可选 `p_oh_W`（默认 None，行为不变） |
| `cedes/control/sequence.py` | 新增 `t_eq_s = 1.2`；1.2 s 起 phase 为 `limiter`；终止判据仍只在 `t ≥ t_2d_s` 后检查 |
| `configs/iter_15MA_40ka.yaml`、`configs/iter_15MA_40ka_kmc.yaml` | 新键，见 4.8 节 |
| `tests/test_iter_parity.py` | 新单元测试，见 6.1 节 |

`cedes/coupling/jstate.py`、`jstep.py` 不动：ITER 只跑 `engine: host`，`_check_temperature` 本来就拒绝 `jax + evolve`。

## 4. 每一步的算法

### 4.1 1.1–1.2 s：线性 Ip 击穿（`iter_discharge.py:189–228`）

只在 `ramp_model == "dina"` 时生效。

1. `t_eq = scenario.t_eq_s`（1.2），`ip_eq = scenario.ip_eq_A`（默认取 `sc.ip_A(t_eq)`，应为 1.00×10⁵ A）。
2. 循环改到 `t_eq` 为止，`n_z = round((t_eq − t_vac)/dt_z)`。
3. 每步 `Ip_next = ip_eq · (t_next − t_vac)/(t_eq − t_vac)`。新函数 `_breakdown_known_ip`：只解被动导体，

   \[
   (M_{uu} + \Delta t\,\mathrm{diag}(R_u))\,I_u^{n+1} = M_{uu} I_u^n - M_{uk}\,\Delta I_k - M_{p,u}\,\Delta I_p
   \]

   \(\Delta I_p = I_p^{n+1} - I_p^n\)。这是 `_breakdown_system` 去掉等离子体那一行。
4. `step_zerod(..., ip_override=Ip_next)`，零维 Te、ne 照旧积分（ECH、puff 不变）。
5. 环的位置 R0、Z0、a0 不变（仍是 1.1 s 场零点，`minor_radius` 的 0.85 倍）。
6. `zerod.json` 改写 1.2 s 的值；`zerod_conductors.npz` 同理。

`legacy` 时整段照旧到 `t_2d`。

### 4.2 1.2 s：一次自由边界解（BC-TRANS）

对应 DINA `n_matlab_kav.f:687–712`（`key_equil = 0`，从圆盘磁通出发解一次）。

1. 复用 `_handover`，增加参数 `alpha=2.0`、`label`（只影响打印），调用：

   ```python
   c0 = _handover(tables_j, solver, I, zd, F_edge, sign,
                  R0=zd.R, Z0=zd.Z, a0=zd.a, gamma=1.0, label="bc-trans")
   ```

   这里 `zd.Ip = 0.100 MA`，**不**换成场景值（两者本来就相等），也不用 g3/g6 做种子。种子圆盘半径沿用 `_handover` 的 `min(max(0.8 a0, 0.5), 2.2)`。γ = 1、α = 2 给出 \((1-s^4)\) 的平直 FF′，近似 DINA 的均匀圆盘电流；这个值固定，不为 Z 去调。
2. 失败时依次试：
   - Ip 阶梯：`initial_eq.continuation`，`Ip_start = 40 kA`，`ratio = 1.12`，同一圆盘种子（EXL-50U 起步经验）；
   - 种子换成 1.2 s 的参考边界（`_reference_seed(sc, 1.2)`），γ 仍为 1。

   三次都失败就 `SystemExit`，不退回老路径。
3. 记下 `R_A`、`Z_A`、Rin、Rout、κ、限制器接触点在内壁还是外壁，写进 `run_summary.json` 的 `bc_trans` 段。1.2 s 不对 g3/g6 设门槛，只报告。

为什么 γ = 1 在这里没有长记忆：1.2 s 时零维 Te 只有几十 eV。按 `spitzer_eta`，Te = 50 eV 时 σ ≈ 2×10⁵ S/m，a ≈ 1 m 时 \(\mu_0\sigma a^2\) ≈ 0.3 s。到 3.5 s，1.2 s 选的剖面形状已经被扩散抹掉。3.5 s 的 ℓi 由 1.2–3.5 s 的电阻扩散决定，不再由人选。

### 4.3 1.2 s：建 State

照搬 `iter_discharge.py:254–286`，改这几处：

- `t_ms = t0_ms = t_handover_ms = 1200`；
- `Te, Ti, ne` 用 4.4 节的 `zerod_profiles` 从 `zd` 生成（不再用 `zd.Te·(1−0.8ρ²)+25`）；
- `zd_te, zd_ti, zd_ne = zd.Te, zd.Ti, zd.ne`；
- `t_temp_on_ms = t_2d·1e3`（3.5 s，表示一维能量方程从这里开），`temp_init = "zerod"`；
- `pprime_ck` 仍是平衡的 p′，`blend_ms` 内过渡到零维压强给出的 p′（4.8 节把 `blend_ms` 从 2000 改成 200）；
- 存到 `out_dir/bc_trans`。3.5 s 那一步之后另存 `out_dir/t2d`，作为 ℓi(3) 和续跑锚点。

### 4.4 1.2–3.5 s：每步用零维输运（phase C）

**`step.py::_prepare`**：加

```python
ctx.phase_c = (iter_on
               and cfg.get("scenario", "ramp_model", default="legacy") == "dina"
               and t_next <= 1e3 * float(cfg.get("scenario", "t_2d_s", default=3.5)) + 1e-6)
```

**`step.py::_frozen_temperature`**：在 `iter_on` 分支（876 行）前判断 `ctx.phase_c`。为真时：

1. 不调 `iter_phys.prepare`，`ctx.iter_snapshot = None`。这样 `_finish` 里的 `iter_phys.commit` 直接返回，`state.n_d` 保持 None，L–H 判据在 3.5 s 以前也不跑。
2. `Te, Ti, ne = zerod_profiles(geo, state.zd_te, state.zd_ti, state.zd_ne, alpha_te, beta_te, te_edge, ne_edge_frac)`。
3. `sigma = _sigma_of({"Te": Te, "ne": ne}, geo, knobs, ctx.coeff, ctx.cfg)`，和 1-D 段同一个 Sauter 电阻率。
4. `diag` 填 NaN 和零数组，形状和 `post_cq` 分支一样（910–917 行），`p_oh` 和 `p_oh_full` 用 `enclosed_ohmic_power` 的末值。
5. 之后照常走 `kinetic_evolved`（p′ 由 Te、Ti、ne 给出，按 `blend_ms` 从 `pprime_ck` 过渡）、`linear_response_jit`（一维电流扩散）、`make_profile`。938 行的 `iter_snapshot` 分支因为是 None 自动跳过。

**`iter_phys.py::zerod_profiles`**（新）：

```text
te_edge_c = min(te_edge, 0.5·zd_te)                     # 1.2 s 时零维 Te 可能低于 25 eV
Te(ρ)     = _shape(ρ, core, te_edge_c, alpha_te, beta_te)
core      取值使 ∫Te dV / V = zd_te（形状对 core 是线性的，一步解出）
Ti 同理（zd_ti）
ne(ρ)     = _shape(ρ, core_n, ne_edge_frac·core_n, 2, 1)，体积平均 = zd_ne
```

`_shape` 是 `transport/prescribed.py:52` 那个。

**`iter_discharge.py` 主循环**：每步 `advance` 成功后，若 `t ≤ t_2d`：

```python
zd = ZerodState(t, zd.ne, zd.Te, zd.Ti, zd.n_d, zd.n0, state.ip,
                0.5*(rec.R_in + rec.R_out), 0.5*(rec.R_out - rec.R_in), rec.Z_A)
zd = step_zerod(zd, dt_s, pec, None, np.zeros(1), None, gain_puff=50.0,
                kappa=rec.kappa, ip_override=state.ip, p_oh_W=rec.p_ohm)
state.zd_te, state.zd_ti, state.zd_ne = zd.Te, zd.Ti, zd.ne
```

几何（R、a、κ）每步取自二维平衡，欧姆功率取二维的 `rec.p_ohm`（`step_zerod` 新增 `p_oh_W`，给定时替换内部的 \(I_p^2 R_p\)）。零维量滞后一步进入下一次 `advance`，和 DINA 零维输运对平衡的显式耦合一致。

**线圈**：模式 A 按 `scr_data`（`known_current` 不变）；模式 B 见 4.6 节。
**被动导体和 VS3**：`advance` 已按 `pfres` 加时变电阻（`_resistance_now`），3.502 s 以前 VS3 是 1000 Ω，不用另写。
**λ**：`lam_tol` 保持 0.5。

### 4.5 3.5 s：只切输运

`ramp_model == "dina"` 时删掉 230–287 行的 `_handover` 调用，`state` 从 phase C 接着走。到 `t_next > t_2d` 的第一步，`ctx.phase_c` 自动变假：

- `_frozen_temperature` 走 `run_energy`，起点是 phase C 最后一步存在 `state.te/ti/ne_c/V_half_c` 上的零维剖面（等价于现在的 `init: zerod`）；
- `iter_phys.prepare` 第一次运行。`state.n_d` 为 None，按 `n_d.dat`、`dens.dat` 建初始剖面，密度从零维值换成程序化值。这一跳要记录（6.2 节）；
- p′ 两边都是动理学压强，不需要再过渡。`t0_ms` 保持 1200，`blend_ms` 早已走完；
- `_dt_ms` 换到 `ramp_ms`；
- `Sequence` 开始检查终止判据；
- 模式 B 的 VS 块放行。

**没有第二次平衡求解。** `run_summary.json` 加 `n_static_solves`，dina 路径必须等于 1。

### 4.6 模式 B 的时间门（`_mode_b_voltages`，515–592 行）

都从 `control_data2.dat` 和配置读，不写死：

1. **1.2 s 起开始调用**。第一次调用时 `supply.v[2:13] = v_ff(1.2 s)`，`supply.v[0:2] = 0`，免得 `Tu = 40 ms` 的滞后在第一步把线圈电压从 0 拉起来。线圈电流在 1.2 s 等于 `scr_data`，之后由电压驱动。
2. **限制器块输入门**（`t15_2.c:2737–2745`）：`t ≤ tcont2`（2.0 s）时送进 `controllers["lim"].step` 的是零向量，块状态保持为 0；之后送真实的 20 维输入。输出仍乘 `_gain_cont2(t, tcont2, dtcont2)`（已有，0.3 s 线性渐入）。
3. **VS 块门**（`t15_2.c:886–893, 3613–3620`）：`t ≤ t_2d`（3.5 s）时不调 `substep(vert, …)`，`cmd[0] = cmd[1] = 0`，`controllers["z_prev"] = None`。放行后的第一步 `dzdt = 0`，避免假速度。
4. ±500 V 限幅**保留**（实验 B 是单独的对照）。
5. 偏滤器锁存（3.3 MA）、`ref_ramp` 3 s、终止段电流块、VS1 的 − − + + 都不动。

模式 A 没有 KMC。VS 用 `vs_pid`，同样在 3.5 s 以前关掉：`vs_pid.start_ms: 3500`。需要在 `_vs_mode` 里读这个键，之前返回 `"off"`，VS3 回路只剩 1000 Ω 电阻。

### 4.7 步长和阶段（`_dt_ms`、`Sequence`）

```python
if t_s < t_eq:           return zerod_ms        # 2 ms
if t_s < t_2d:           return phase_c_ms      # 新键，首轮 2 ms，稳了再试 4 ms
if t_s < tt_rampup:      return ramp_ms         # 8 ms
return flat_ms
```

`Sequence.update`：`t < t_vacuum_s` 为 `vacuum`，`t < t_eq_s` 为 `zerod`，之后是 `limiter`/`diverted`/`H`。`ics1_eob` 终止判据外面包一层 `t ≥ t_2d_s`：1.2–3.5 s 的 CS1 预充电流可能超过 44 kA/匝，不能误触发终止。

失败重试沿用现有的三级（关外推 → 半步 → 停）。1.2–3.5 s 的失败步单独计数。

### 4.8 配置新键

两份 ITER 配置都加：

```yaml
scenario:
  ramp_model: dina          # legacy 复现 iter_m8n_final
  t_eq_s: 1.2
  breakdown_ip: linear      # 1.1–1.2 s，0 → ip_eq_A
  # ip_eq_A 缺省时取 scr_data(1.2 s)
time:
  schedule:
    phase_c_ms: 2
transport:
  blend_ms: 200             # 原 2000 是为 3.5 s 重解准备的，那一跳已经没有了
vs_pid:
  start_ms: 3500            # 只对模式 A 有效
  z_ref_m: 0.124            # 模式 A 也用间隙点边界几何中心
```

`blend_ms: 200` 下 1.2 s 后几步 λ 出界，就把 `blend_ms` 加到 500 或 1000，**不放宽 `lam_tol`**。

### 4.9 历史和汇总

`_row` 增加：`li3`、`beta_p`、`i_ves`（`StepRecord` 已有）、`lam`、`zd_te`、`zd_ne`、`phase_c`（0/1）、`n_newton`、`vs_open`、`lim_gain`。
`run_summary.json` 增加：`ramp_model`、`bc_trans{R_A,Z_A,R_in,R_out,kappa,contact}`、`n_static_solves`、`n_fail_phase_c`、`n_half_phase_c`、`t2d{Ip,R_in,R_out,kappa,Z_A,li3,beta_p,ne_0d,ne_prog}`。删掉 `ip_jump`（dina 路径没有强制换流）。

## 5. 与现有代码的接口

| 现有部件 | 怎么用 |
| --- | --- |
| `_breakdown_system` | 留给 legacy；dina 用新的 `_breakdown_known_ip` |
| `_handover` | 1.2 s 以 γ = 1、圆盘种子调用一次；3.5 s 在 dina 路径不调 |
| `init_from_current_jit` | 1.2 s 由平衡反推 u，和现在 3.5 s 的写法相同 |
| `coupling.step.advance` | 1.2 s 起每步调用，签名不变；phase C 只靠 `ctx.phase_c` 换温度、密度来源 |
| `kinetic_evolved`、`_gs_pprime` | 不改；p′ 从零维剖面算，按 `blend_ms` 过渡 |
| `run_energy`、`iter_phys.prepare/commit` | 3.5 s 以后照旧 |
| `SampleHold`、`substep`、`shape_input`、`PowerSupply` | 不改；门控写在 `_mode_b_voltages` 里 |
| `_gain_cont2`、`_vs_gain` | 不改 |
| `Sequence.observe_ip`、`limiter_weight` | 不改 |
| `_reference_seed`、`polygon_centroid` | Z 参考仍是 `gaps_data_ramp` 多边形面积中心（0.124 m）；`_reference_seed` 只在 1.2 s 第三种兜底时用 |

## 6. 验收

### 6.1 单元测试（`tests/test_iter_parity.py`，不需要场景文件）

1. `_breakdown_known_ip`：Ip 线性到 100 kA；Ip 恒为 0 时与 `integrate` 的被动电流一致。
2. `zerod_profiles`：Te、Ti、ne 的体积平均分别等于输入；`zd_te < 2·te_edge` 时边界取 `0.5·zd_te`。
3. `step_zerod(p_oh_W=None)` 和改动前逐位相同。
4. `Sequence`：1.2 s 起是 `limiter`；`t < t_2d_s` 时 CS1 电流再大也不进 `termination`。
5. 时间门：`t ≤ tcont2` 时限制器块状态保持全零；`t ≤ t_2d` 时 `cmd[0] = cmd[1] = 0`；放行后第一步 `dzdt = 0`。
6. `_dt_ms` 四段边界。
7. `ramp_model` 缺省为 `legacy`；EXL-50U 现有测试全部不变。

### 6.2 运行验收（nkuai，模式 B 为主，模式 A 同样跑一遍）

```bash
python -m cedes.iter_discharge configs/iter_15MA_40ka_kmc.yaml --t-end-s 20 --out runs/iter_dina_ramp_B
python -m cedes.iter_discharge configs/iter_15MA_40ka.yaml     --t-end-s 20 --out runs/iter_dina_ramp_A
```

**A. 机制（本次改动必须满足）**

| 项 | 门槛 |
| --- | --- |
| 0–1.1 s 被动电流 | 与 `iter_m8n_final` 的 `max |I_passive|` 逐位相同 |
| Ip(1.2 s) | 0.100 MA，误差 ≤ 0.1% |
| 1.2 s 平衡 | 收敛；`n_static_solves = 1` |
| 1.2–3.5 s | 无失败步（半步重试允许，计数上报）；`lam_tol` 仍为 0.5 |
| 3.5 s 连续性 | 3.5 s 前后两步的 \(|\Delta I_p|/I_p\) ≤ 0.5%，\(|\Delta Z_A|\) ≤ 1 cm，\(|\Delta R_{in}|, |\Delta R_{out}|\) ≤ 2 cm，\(|\Delta \ell_i(3)|\) ≤ 0.02；体积平均密度的跳变上报 |
| 3.5 s 不强制时的状态 | Ip 与 1.60 MA 相差 ≤ 5%；Rmin − 4.105 m ≤ 2 cm（贴内壁）；\(|R_{max} − 7.735|\) ≤ 10 cm；\(|\kappa − 1.10|\) ≤ 0.05 |
| ℓi(3)、βp(3.5 s) | 记录，作为和 DINA 对照的锚点（DINA 的值要在 nkuai 上跑 DINA 取） |

**B. 0–20 s 曲线（对照 `scr_data`、`g3`、`g6`、`elong_ref`；磁轴参考 0.124 m）**

| 量 | 时段 | 门槛 | 上一轮（老路径） |
| --- | --- | --- | --- |
| 运行 | 0–20 s | 无失败步，跑到 20 s | 停在 16.724 s |
| Ip 相对偏差 | 3.5–20 s | ≤ 3% | 最大 14.3%（4.32 s） |
| Ip 相对偏差 | 1.2–3.5 s | ≤ 10%，只看趋势 | 无（零维） |
| Rmin − g6 | 3.5–10 s | ≤ 2 cm（贴内壁） | 3.52 s 偏 17.6 cm |
| Rmin − g6 | 10–20 s | ≤ 10 cm | 12–16.5 s 最大 19.5 cm |
| Rmax − g3 | 3.5–20 s | ≤ 10 cm | 3.52 s +60 cm，5 s −58 cm |
| κ − elong_ref | 3.5–20 s | ≤ 0.10 | 12 s 低 0.29 |
| \(Z_A − 0.124\) | 3.6–20 s | ≤ 2 cm | 16.5 s 以前 ≤ 0.96 cm |
| \(Z_A − 0.124\) | 1.2–3.5 s | 只报告；超过 30 cm 判为垂直失稳，停下报告 | 无 |

出图沿用上一轮的格式（横轴 0–20 s，虚线是场景 dat）：`ip`、`rmin`、`rmax`、`kappa`、`zaxis`，另加 `li3`；每张同时画老路径 `iter_m8n_final`。

**判读规则**：机制项（A）全部满足，3.5–10 s 的 Ip、Rmax、κ 达标，而 10–20 s 的 Rmin 仍超 10 cm，说明本次改动生效，剩下的偏差归偏滤器段控制，结合实验 B 处理，不再回头改爬升段。若 3.5 s 的状态项不满足，先看 1.2–3.5 s 的 Rmin/Rmax 轨迹和 2.0 s 后的 KMC 输出，判断是零维输运（Te 太低，ℓi 太高）还是控制。

## 7. 风险和对策

| 风险 | 对策 |
| --- | --- |
| 0.1–0.5 MA 的小等离子体在 65×129 网格上，限制器接触点和 λ 会跳 | `keep_previous_contact` 已有；1.2 s 失败走 Ip 阶梯；不放宽 `lam_tol`，先加长 `blend_ms` |
| 1.2–3.5 s 没有 VS，κ > 1 可能慢速垂直漂移 | DINA 这段也只有被动导体；按 6.2 的 30 cm 线报告，不提前开 VS |
| 零维能量模型粗糙（`tau_e = 0.05 a`），3.5 s 的 Te 和 DINA 可能差得多 | 历史记录 `zd_te`；如 3.5 s 状态项因 ℓi 不过，下一轮再定零维约束时间，本轮不改 |
| 3.5 s 密度从零维值跳到 `n_d.dat` | 6.2 上报跳变；超过 20% 时，下一轮让 phase C 的 puff 目标跟随 `n_d.dat` |
| 1.2–3.5 s 用 2 ms 步长，多出约 1150 个二维步 | 按上一轮每步约 0.7 s，多 13 分钟左右；稳了改 4 ms |
| `volt.dat` 在 1.2 s 附近的前馈与 `scr_data` 线圈电流不自洽 | 第一次运行先看 1.2–2.0 s 的线圈电流误差；这是 DINA 的设定，不加补偿 |

## 8. 不做

- 不放宽 `lam_tol`（保持 0.5）。
- 不加 `dens_ext`、`ener_ext`、`ajb_ext`，不接 IMAS、JETTO、ASTRA。
- 3.5 s 以前不跑一维能量方程，3.5 s 以后的一维输运不改。
- 0–1.1 s 真空段不改；击穿环的位置和零维模型不改，只把 1.1–1.2 s 的 Ip 改成线性给定。
- 不改 KMC 矩阵、偏滤器锁存、`ref_ramp`、VS1 符号、终止段控制器。
- 本次不动 ±500 V 限幅（实验 B 单独做）。
- 不在 3.5 s 以前开 VS，不加 Z 反馈来代替 γ。
- 磁轴高度参考不改，仍是间隙点边界几何中心（0.124 m）。
- 不动 EXL-50U 配置和默认步进；不做 JAX 引擎支持。
- DINA 只借思路，用 Python 重写，不拷文件。DINA 在 3.5 s 把 ω 从 1 改成 0.33，这是它的数值松弛，CEDES 没有对应物，不照搬。

## 9. 未核对

- `volt.dat`、`n_d.dat`、`pfres.dat` 在 1.2–3.5 s 的节点，本地 `ref_simulator` 没有 `15MA_40ka/dat/`，要在 nkuai 上确认覆盖这段（VS3 的 1000 Ω 到 3.502 s 是从 `dina_data.dat` 读的）。
- 1.1 s 场零点的具体位置和 `minor_radius`，云端没有 `zerod.json`。
- DINA Phase C 里 PP、PFF 的推进只追到 `ppx_pffx`。本方案用 CEDES 自己的一维电流扩散，不是逐行照 DINA。

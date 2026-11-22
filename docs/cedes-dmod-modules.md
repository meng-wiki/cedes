# CEDES dmod 模块介绍（ITER 15 MA 算例）

依据分支 `cursor/cedes-iter-dina-align-21c9` 上 2caaef5 的 `cedes/dmod/*.py` 与 `tools/dmod_run.py`。单位沿用 DINA：长度 cm，电流 kA（线圈 `pf` 为 kA·匝），时间 ms；极向磁通 `psi` 为 DINA 内部单位，乘 `2π·1e-5` 为 Wb（见 `v_sec`、`loopflux` 的因子）；电子密度 `pne` 为 1e19 m⁻³，温度 `te0/tq0` 为 eV（0-D 量 `t_e_s` 为 keV，`n_e_s` 为 1e20 m⁻³）。`S` 是 COMMON 块集合（`S.块.变量`），`st.memo` 存 DINA 的 `save` 局部量，`R` 是"Fortran 例程名 → Python 函数"注册表。

## 闭环顺序

`tools/dmod_run.py` 反复调用 `m9_driver.dina2`，每次推进一个时间步 `tay`。前两次调用（`c_ien_dina2.i_en ≤ 2`）是不加电压的空跑；从第三次起，先把上一步 `put_dina_signals` 的输出交给控制器 `KMCController`，算出 12 路线圈电压，再由 `get_contr_signals` 写入 `pf2.vchopper = tpl_dir·v/pf_turns`，然后调 `dina2`。`dina2` 内部在 `tt ≤ tt_kavin_c`（3.5 s）时走 `equil`：约 1.098 s（`tt_end = t_end − tt_br`）前是真空段，1.098–1.2 s 由 `ptoke0` 做固定圆盘的电流爬升，1.2 s（`ge2e.t_end`）进入自由边界（`crossing_step`），之后每步是 `free_step`（`ptoke1` 迭代、电流扩散、0-D 能量）；`tt > 3.5 s` 后改走 `equil2`（1-D 电子/离子能量方程）。`tt > t_end + tay` 后每步追加分离面点与间隙计算。控制器在 11.268 s 判定下 X 点进入真空室，从限制器形状控制切到偏滤器控制。

---

## M0 机器与网格（`m0_init.py`）

**做什么、何时调用。** 第一次 `dina2` 调 `dina2_first_call`；`equil` 每次先调 `equil_head`（`c_eq_state.i_en2 += 1`，首次置 `key_equil = 3`）；`i_en2 == 1` 时执行 `init_block`，按序调用 `phase_times, anglep_kav, angl_p, one2, cur_prof, pl_bound, volume_init, tok_new, cam_t, shape_pfres, inv_gen, loopflux, probefield, gen, dopp_in, time_gen, time_step, v_sec`。每步末尾 `apply_pf_turns` 和 `put_dina_signals` 也在这里。

**输入。** 机器数据 `pf1.npf`、`ves2.ncam`、限制器 `eq2.xu/yu/ke`、网格 `eq1.x/y/dx/dy`（cm）、初始参数 `ge7.rout/zout/eu/elong`（cm）、`ge1e.tpl`（kA）、`scr_data` 的线圈电流、电阻 `rcam`、互感 `pmj`。

**输出与方程。**
- `phase_times`：`ge1.pi`，`efit4.coef_efit = 10/(4π)`；缺省 `t_end = 1.2e3`、`tt_br = 101.99`、`time_end = 2.5e5` ms；`c_eq_block1.tt_end = tt + (t_end − tt_br)`，`ge2e.t_end = tt + t_end`，`tpl_imp = tpl + 100` kA。
- `anglep_kav/angl_p`：极向角网格 `eq7.tetq/htq/tet`，均匀步长 `h2 = 2π/(m−2)`，`eq6.sinus/cosin`。
- `one2`：径向网格 `ge3.a(i) = (i−1.5)/(n−1.5)`，外半区 `ha` 逐格乘 0.95 后再归一到 `a(n)=1`；`ai` 为格心，`pol1.ro = a`。
- `cur_prof`：初始剖面 `pol6.ppx/pffx`（`kefit = 0` 时 `ppx = −alfa0·beta·(1−a^pw_1)`，`pffx = −2·alfa0·(1−beta)·(1−a^pw_1)^pw_2`），`en1.pd0`、`en2.te0/tq0`，`ge6.zeff = zeff_a + (zeff_b − zeff_a)·a`，`dfm4.p = (te+tq)(pd0+pt0)·200e-6`。
- `pl_bound`：椭圆边界 `pol4.uk = rout + eu·cosθ`，`vk = zout + elong·eu·sinθ`。
- `volume_init`：`vol = a·rmag·π·eu²·elong`，`mid2.vi = Δvol/ha`，`en6.vn = vi/1e5`。
- `tok_new`：`pf1.pf(1:11)` 取自 `scr_data`。
- `cam_t`：真空室导体响应矩阵 `b = (pmj + tay·1e5·diag(rcam))⁻¹`。
- `dopp_in`：真空段输出量。
- `put_dina_signals`：返回 SI 量给控制器：`z_cur`、`elong`、`tpl·1e3`（A）、`xleft/xright/rsep`（m）、`zsep`、`gaps`（m）、`pf`（A/匝）、`tcam`。

**走不到的分支。** `k_cd = 1` 线圈电流驱动抛 NotImplementedError；旧的 `m0.dina2/vacuum_step` 里的 "equil2 phase"、"post-crossing separ_coor/get_gaps"、"free-boundary phase"、"ptoke0 ramp phase" 和真空段内 "BC transition" 也抛错，但 m9 路径改用 `init_block` 和 M3a，不会进入这些分支。

---

## M1 控制器与磁诊断（`m1_kmc.py`、`kmc_t15_2.py`、`m1_diag.py`）

**做什么、何时调用。** `KMCController.get_voltages` 在每次 `dina2` 之前（`i_en > 2`）由 `dmod_run.py` 调用；`m1_diag` 的 `v_sec/loopflux/probefield` 在每步的平衡迭代与步末调用。

**控制器输入。** `In1`（15 个）：`z_cur`（m）、`zmag`（m）、`elong`、`TPL_DIR·Ip`（A）、`klim`、`xleft/xright/rsep`（m）、`time`（ms）、`zsep`、`NPF_KMC = 15`、6、1、`ncam`、`In1[14]` = X 点进入真空室的锁存（边界点低于 `z_cur`、离限制器 > 0.005 m，连续 5 次调用成立即置 1，并记下 `xpt_switch_time_ms`）。`In2`：6 个间隙（前 2 个乘 `GAP_SIGN`），然后 15 路线圈电流。

**控制器输出。** `KavContr` 运行 `t15_2`（由 `tools/kmc_c2py.py` 从 v8 C 源自动生成，去掉参考运行之后的两处"40 s"改动），17 个 S-function 读 `data/kmc/control_init_1.dat`、`scr_data.dat`、`volt.dat`；取前 12 路电压，NaN/inf 置零，限幅 ±100 V，即 `vchopper`（V）。

**控制律要点。** 偏滤器锁存 `LogicalOperator_f = (In1[14] > 0.5) 或 上一拍锁存值`；锁存前走限制器形状控制（κ 增益 `kmc_lim_kappa_gain = 5`），之后走偏滤器间隙控制，并开 `kmc_ipint` 积分（`kmc_ipint += e·dt/ti`，CS1 电压饱和时冻结），作为 `kmc_ipint_gdc` 加到各线圈。限制器形状控制的增益在 `Times > tcont2` 后按 `(Times − tcont2)/dtcont2` 线性升到饱和值。`Ip_div` 虽然读进 `DataStoreRead1_f`，但不参与偏滤器锁存的判断。

**磁诊断方程。**
- `v_sec`：`volt_sec(k) = boxd(fluxarr_k，轴上)·pf(k)·1e-5`，`vs_pf = Σ`；`vs_pl = boxd(2π·pspl)·1e-5`；`vs_tot = 2π·boxd(psi)·1e-5`（V·s）。
- `loopflux`：`loop6.psloop = (psloopp + vesgreen·tcam + pfgreen·pf)·1e-5/2π`；`loop3.vloop = 2π(psf1a − psf1a0)/(tay·1e-3)`（V）。
- `probefield`：`bprobe = 0.1·(bprobep + pfprobe·pf + vesprobe·tcam)`（T）。
- `kpl_out` 为空操作。

**走不到的分支。** 本模块没有 NotImplementedError。

---

## M2 线圈与真空室电路（`m2_circuit.py`）

**做什么、何时调用。** `gen` 在每次平衡内迭代（`ptoke1` 之后）以及步末调用，推进一步线圈电流 `pf` 和真空室电流 `tcam`；`shape_pfres` 在每次 `gen` 前调用；`inv_gen` 在初始化和 `tay` 改变时调用；`time_gen` 在步末调用。

**输入。** `pf2.vchopper`（V）、上一步电流 `ves1.tcam0`、`pf1.pf0`（kA）；等离子体对导体的磁链 `ves1.psp`、`pf7.plasma` 及其上一步值；电阻 `rcam`、`pfres`（随 `c_pfres` 时间表变化）；电感矩阵 `pmj`、`pfc`、`pfind`。

**输出。** `ves1.tcam`、`pf1.pf`（kA），`ves9.tokc = Σ tcam`。

**方程。** 隐式电路方程 \((L + \tau R)\,I^{n+1} = L\,I^{n} - (\Psi_{pl}^{n+1} - \Psi_{pl}^{n}) + \tau V\)。具体为：
- `a_gen = [[pmj, pfc], [pfcᵀ, pfind]]`；
- `a1_gen = (a_gen + tay·1e5·diag(rcam, pfres))⁻¹`；
- `fu = a_gen·t_gen0 − (psp_gen − psp_gen0) + [0, vchopper·100·tay]`；
- `t_gen = a1_gen·fu`，拆成 `tcam = t[:ncam]`、`pf = t[ncam:]`。

第一次调用只复制。

**走不到的分支。** `k_cd = 1` 的电流驱动分支抛 NotImplementedError；`dina2` 在 `i_en > 2` 时把 `k_cd` 清零。

---

## M3a ptoke0（`m3a_ptoke0.py`）

**做什么、何时调用。** `equil` 在 `key_equil ∈ {2,3}`、`i_en2 > 1` 时调 `ptoke0_step`：
- `tt ≤ tt_end`：真空段 `dopp_in`；
- 首次 `tt > tt_end`：`d_tpl = (tpl_imp − tpl_init)/nsteps`（`nsteps = tt_br/tay`），调 `ptoke0` 和 0-D 块；
- 此后每隔一步，`tpl` 增加 `d_tpl` 并重解 `ptoke0`；
- 每步最后：`shape_pfres, gen, loopflux, probefield, time_gen, time_step, v_sec`。

当 `tt > t_end − tay/2` 时置 `key_equil = 0`、`i_en2 = 1`、`kzref = krref = 1`，并在同一次调用里执行 `crossing_step`（1.2 s 的首个自由边界步）。

**输入。** `ge1e.tpl`（kA）、`ge7.eu`、`point1.r0/z0`（cm）、`pf1.pf`、`ves1.tcam`、格林函数 `eq3.fluxarr`、`eq10.vesarr`。

**输出与方程。**
- `ptoke0`：均匀电流圆盘 \(j = I_p/(\pi\,eu^2)\)，半径 `eu`，圆心 `(r0,z0)`。网格边界上 `pspl = tpl·G(r0,z0;R,Z)/2π`，内部解 \(\Delta^*\psi_{pl} = -c\,R\,j\)（五点格式，`_buneto`）。`eq1e.psext = (fluxarr·pf + vesarr·tcam)/2π`，`eq1.psi = pspl + psext`；同时写 `pf7.plasma`、`ves1.psp`、`loop6.psloopp`、`probe5.bprobep`（经 `pl_out`）。
- `crossing_step`：依次 `lim_mesh, ves_pind`，置 `con2.rref = rmag`、`con1.zref = zmag`；两轮 `ptoke1` 迭代（上限分别 200 和 100 次），中间穿插 `map_tor`（把 `psval` 重分到等环向磁通步长，`eq_res` 求 `f, p, q, dfmaxc`）、`pp_calc/pff_calc/ppx_pffx/ppx_pffx_corr2`；之后 `trian, q_calc, v_sec, loopflux, probefield, gen, time_step, separ_coor, index_calc`，并保存 `eps20, rmag_in, zmag_in`。

**走不到的分支。**
- `tt > time_end`（label 3323）抛错，本算例 `time_end = 250 s`；
- `i_en2 > 1` 时进入 `crossing_step` 抛错，实际由 m9 改走 `free_step`；
- `kzref = 1, krref = −1` 的 `stab/avr/movem` 抛错，跳转前两者都被置 1；
- 单独调用 `equil_c_step` 时 `i_en2 = 1` 抛错，m9 改用 `init_block`。

---

## M3 ptoke1（`m3_ptoke1.py`）

**做什么、何时调用。** 一次自由边界 Grad–Shafranov 的 Picard 迭代。在 `crossing_step`、`free_step` 的 label 2005 内循环、`equil2` 的 label 2005 内循环里反复调用，直到 `efit5.it1 = 0`。

**输入。** `eq1.pspl`（上一轮等离子体磁通）、`pf1.pf`、`ves1.tcam`、`pol6.ppx/pffx`（剖面，`a` 网格）、`ge1e.tpl`（kA）、`eq12.omega`（`equil` 时为 1，`equil2` 时为 0.33）、`con2.rref/con1.zref`、`cont9.brad/con2.bvert`、`halo15.e_sep`、`ge4.eps2`。

**调用顺序与方程。**
1. `psi_tot`：`psext = (fluxarr·pf + vesarr·tcam)/2π`；`psi = ω(pspl + psext) + (1−ω)psi_g`；用 `spoint` 牛顿法求轴（\(\nabla\psi = 0\)），得 `cont13e.rmag`、`cont13.zmag`、`fluxc6.pmag`。若 `kzref = krref = 1`，则执行 `br_bz_rus_kav`：加均匀场 `brad·(Z−zref) + bvert·R²/(2 rref)`，修正 4 次，把轴钉在 `(rref, zref)`。
2. `pom_lim`：沿射线求到限制器的距离 `fluxc2.pom`。
3. `psi_b`：`separatrix1` 搜分离面/限制器点。若该点落在限制器上，`c_ge5.ksepa = 0`（限制器位形）；否则 `ksepa = 1`，由鞍点得 `fluxc6.psep`、`eq15.rsep/zsep`。
4. `second_sep`：上 X 点，经磁轴镜像下 X 点得到。
5. `pbound = psep + e_sep·(pmag − psep)`；`bound_coor`：`pbound` 等值线为边界 `eq8.xbound/ybound`、`pol4.uk/vk`。
6. `pl_integ`：见 M4。
7. `psi_plb`：边界电流自磁通 `c_dave1.ps_plb`。
8. `psval(i) = pmag + a(i)²(pbound − pmag)`。
9. `cur_dens`：边界几何 `ge7.eu/rout/zout/elong`、`graf1.tri*`、`eq23.xleft/xright`；边界内 `ψ_N = (ψ−pmag)/(pbound−pmag)`，\(j_\varphi = -\big(p'(\sqrt{\psi_N})\,R/R_0 + \tfrac12 FF'(\sqrt{\psi_N})\,R_0/R\big)\)；归一系数 `al1 = tpl/Σj` 保证总电流等于 `tpl`；同时得电流中心 `vic_rz_cur.r_cur/z_cur`。
10. `pl_out`：等离子体对线圈、真空室、磁环、探针的磁链 `pf7.plasma`、`ves1.psp`、`loop6.psloopp`、`probe5.bprobep`。
11. `g_calc`、`bndmat`、`bound_pet`、`b_temp`：von Hagenow 自由边界。先以零边界解 \(\Delta^* g = -c R j\)，再把边界法向导数 \(\partial g/\partial n\) 与边界格林矩阵 `green_b` 相乘，得网格边界上的 `psi_bound`。
12. `psi_pl`：以 `psi_bound` 为 Dirichlet 条件再解一次 \(\Delta^*\psi_{pl} = -cRj\)（SuperLU 解同一五点方程组，替代 `buneto`）；`psi = pspl + psext`。收敛判据 \(\max|u - \psi_{pl}|/(|\psi_{pl}|+10^{-3}) \le eps2\)，满足时 `it1 = 0`。
13. 退出时 `ppx, pffx, pptab, fptab, alfa0` 乘以 `al1`，`pspl = ½(pspl_old + pspl_new)`。

**输出。** `eq1.pspl/psi`、`eq1e.psext`、`fluxc6.pmag/psep/pbound`、`cont13.zmag`、`cont13e.rmag`、`eq15.rsep/zsep/zsepup/zsepdw`、`c_ge5.ksepa`、`eq8.xbound/ybound`、`pol4.uk/vk/um/vm`、`ge7.*`、`v_jp.f_jp`、`eq11.psval`、`efit5.it1`。

**走不到的分支。**
- 轴一步跳动超过 `eu` 时抛错（"mag_ax"）；
- `psi_tot` 中 `(kzref, krref)` 不是 (1,1) 时抛错。本算例在 crossing 时两者都置 1，之后不变：`free_step` 的清零条件要求 `key_equil ∈ {2,3}`，而 crossing 后 `key_equil = 0`；
- `pom_lim` 中 `i_c = 1` 抛错；
- `bint` 场点靠近线段中点时抛错，边界节点之间不会出现；
- `key_b = 1`（`pspl_b1`）抛错。

---

## M4 pl_integ（`m3_ptoke1.pl_integ`）

**做什么、何时调用。** 在每次 `ptoke1` 里、`bound_coor` 之后调用，给电流扩散的边界条件提供等离子体电感和外磁通。

**输入。** `eq8.xbound/ybound/jbound`（cm）、`eq1.pspl`、`eq1.psi`、`eq1e.psext`、`ge1e.tpl`（kA）。

**输出与方程。**
- `eq15.pll = 2π·⟨ψ_pl⟩_边界 / tpl`：等离子体自感，满足 \(L_{pl} I_p = 2\pi\langle\psi_{pl}\rangle_b\)；
- `fluxc9.fdd = 2π·⟨ψ_ext⟩_边界`：外部（线圈 + 真空室）穿过边界的磁通；
- `fluxc6.dr_h = ⟨|∇ψ|⟩_b`；
- `eq13.bpbound = ∮B_p dl / ∮dl`，其中 \(B_p = |\nabla\psi|/R\)；
- `dfm5.pt01 = coef·∮B_p dl`（Ampère 定律给出的电流校核，kA）。

`tpl_cal` 用 `pll`、`pll0`、`fdd − fdd0` 构成边界电路方程（见 M6）。

**走不到的分支。** 无 NotImplementedError。

---

## M5 剖面与磁面几何（`m5_profiles.py`）

**做什么、何时调用。** 在 `free_step` 和 `equil2` 的外循环（label 2000）里调用：
- 循环入口：`ppx_pffx` 和 `ppx_pffx_corr2`；
- 内循环之后：`map_ps`、`transf_b_tor`，然后是 M6 的 `tpl_cal`，再 `pp_calc`、`pff_calc`；
- label 63 和步末：`trian`、`dfmax_calc`、`index_calc`、`bta`、`q_calc`。

**输入。** `eq1.psi`、`eq11.psval`、`pol4.um/vm/uk/vk`、`dfm2.dm0`（电流扩散给出的 `2π·ψ(a)`）、`en2.te0/tq0`（eV）、`en1.pne`、`dfm7.bt0`、`ge1e.rs0`。

**输出与方程。**
- `map_kav/map_ps`：沿 `m` 条射线求 `psval` 各值的交点，得 `c_map1.x_map/y_map` 和 `pol1.ro`。
- `midc`：在 `eq4.xpl/ypl` 四边形单元上求磁面平均量：
  - `mid1.c1/c2/c3`，其中 `c2 ~ ⟨|∇V|²/R²⟩`、`c3 ~ ⟨1/R²⟩` 一类的度规；
  - `mid2.vi/spo`（体积、截面微分）、`mid3.gra1/gra2`；
  - `mid6.a_m/r_m/bp_0`、`mid7.bsq/bsqi/fasp`、`maksim_04.s_surf`。
- `transf_b_tor`：最多迭代 10 次，把 `ro` 重分到环向磁通半径。每次求环向磁通 \(\Phi_i = \sum 2\pi R_0 c_3 f\,h_a\)（`dfm3e.dfmaxc`），要求 \(\sqrt{\Phi/\Phi_n} = a\)，直到两个相对变化都 ≤ 1e-5。然后 `dfm3.dfmax = dfmaxc`，`q = −pfi/psi8`。
- `dfmax_calc`：同上，但不重分网格；`psi8 = Δdm0/ha`，并求 `q`。
- `pp_calc`：`p = (te0+tq0)·pne·200e-6`，\(p' = -\Delta p/(h_a\,\psi_8)\cdot 2\pi R_0\)（写入 `dfm4.p/pp`）。
- `pff_calc`（含 `tokk`）：由电流扩散得到的 `psi8` 和 `c2` 求环向电流密度 `dfm11.tok1` 与总电流 `dfm5.pt02`，再由 GS 面平均关系反解 `dfm4.pff`；从 `f(n) = bt0` 向内积分 \(F^2\)，得 `dfm4.f`；同时得 `en9.qdg`。
- `ppx_pffx`：把格心 `pp/pff`（`dm0` 网格）插值到 `a` 网格，得 `pol6.ppx/pffx`（下一轮 `ptoke1` 的源）。`ppx_pffx_corr2`：外 20% 区域先压平到均值，再线性降到边界处的 0。
- `trian`：`graf1.el_up/el_dw/tri_up/tri_dw/tri`。
- `index_calc`：外场衰减指数 `fluxc17.f_index = −R/B_z·∂B_z/∂R`，以及 `c_smal_1.bz_pl`。
- `bta`：`dfm12.bet2/betpc/bett/betj/dlint/tk*`，`dfm15.uli`（\(l_i\)），`v_surface.volume/surface`，`v_epol.epol`，`eq13.bpbound`。
- `q_calc`：在 95% 和 99% 磁面上计算 \(q = R_0 F \oint dl/(2\pi R|\nabla\psi|)\)，得 `halo5.q_95`、`graf2.q_99`。

**走不到的分支。** 无 NotImplementedError。`psval` 非单调时按 DINA 停机，抛 FloatingPointError。

---

## M6 tpl_cal：极向磁通扩散与等离子体电流（`m6_tpl_cal.py`）

**做什么、何时调用。** 每个外循环迭代在 `transf_b_tor` 之后调用一次，推进一步 `dm0`；`ntay > next` 后由边缘磁通梯度更新 `tpl`。

**输入。** `dfm2.dm0/dmn`、`dfm3.dfmax/dfmax0`、`dfm4.f/q`、`mid1.c2/c3`、`mid2.spo`、`en2.te0`（eV）、`ge6.zeff`、`dfm8.sigk/ajb`（新经典电导修正和自举电流，由 `enit_kav` 或 `enit` 给出）、`eq15.pll`、`eq15e.pll0/tpl0`、`fluxc9.fdd/fdd0`、`ge2.tay`（ms）。

**方程。**
- 电导率：\(\sigma \propto T_e^{3/2}\,\mathrm{sigk}/(1 + \mathrm{coef\_sigk}\cdot a)\)；`coef_sigk` 平时为 0，`equil2` 首步置 `key_sig_coef = 1` 后为 0.38。
- `DIFMF_1`：一维隐式扩散 \(\sigma\,\partial\psi/\partial t = \nabla\cdot(\ldots\nabla\psi) + j_{bs}\)，用 `PROGP` 追赶法求 `dm0`。其中 `dfma` 项是环向磁通变化 `−(dfmax − dfmax0)/tay` 引起的对流（`ntay > next` 时开启）；源项含自举电流 `ajb`（`ntay ≥ 4`）。
- 边界条件（`n_dif = 0`）：
  - 先取 `l3 = 3`、`zdm = tpl·4π/(10 f_n)`，相当于固定总电流；
  - `ntay > next` 后改为电路条件：`udm = 4π/(10·pll·f_n)`，`zdm = udm·(−dmn(n) + pll0·tpl0 + udd·tay·100)`，`udd = −(fdd − fdd0)/(tay·100)`。它对应 \(L_{pl} I_p + \psi_b = L_{pl,0} I_{p,0} + \psi_{b,0} - \Delta\psi_{ext}\)，即外部磁通变化（线圈电压驱动）通过边界驱动等离子体电流。
- 输出 `ge1e.tpl = −coef_efit·c2(n)·psi8(n)`（`ntay > next` 时），以及 `dfm2.psi8/pfi/dm0/dmn`、`dfm4.q`、`pol2.qx`、`en9e.volt`（环电压剖面）、`dfm10.aje/ajf`、`dfm11.c20/tok2`、`dfm13.tokbut/tokel/tokfi`、`c_mit_r1.heli`、`c_new_halo10.dpsi_ax`。
- `n_dif = 1`：在 `nmix` 内压平 `q`，按螺旋度守恒缩放 `q`，并重建 `dm0` 和 `tpl`。

**走不到的分支。** `k_sauter_resistivity = 1` 的 Sauter 电阻率分支抛 NotImplementedError，本算例该开关为 0。

---

## M7 en_01 与 0-D/输运系数组（`m7_zerod.py`、`m7_enit.py`、`m7_dopp.py`、`m7_inputs.py`）

**做什么、何时调用。** 只在 `equil` 阶段（3.5 s 前）使用：
- ptoke0 段的 0-D 块；
- `free_step` 的能量块：`pre_energy` 返回真时，先把 `en_01, en_01_min, into_impu, den_imp_bal, den_imp_0d, to_0d, en_loss` 跑 3 遍，再执行 `into_imp_kav, dopp_00, enit_kav, dopp_kav, time_step_00, imp_time_step, neut_time_step, time_out`；
- 否则只执行 `enit_kav`。

**输入。** `cont13e.rmag`、`ge7.eu`（cm，经滤波换成 m）、`ge1e.tpl`（kA）、`dfm4.q(n)`、`en33.anom_e`、`con_keys1.k_dm0`、`n_dd_read` 的程序密度 `pn_prog`、ECH 功率 `c_break5.q_ech_s`、上一步 0-D 量（`*_0_s`，由 `time_step_00` 写入）。

**方程（`en_01`，时间步换算为 s）。**
- 几何：\(V_p = 2\pi R\cdot\pi a^2\kappa\)；\(L_p = 4\pi R(\ln(8R/a) - 1.5)/10\)。
- 电阻：\(\sigma^{-1} = 1.65\times10^{-3}\,Z_{eff}\ln\Lambda/T_e^{3/2}\times1.25\)，\(R_{pl} = \sigma^{-1}\cdot 2R/a^2\)。
- 环电压：\(U = (I_pL_p - L_{p0}I_{p0})/\tau + I_pR_{pl}\)，写入 `loop3.vloop`、`vic_1.uact`。
- 欧姆功率：\(P_{oh} = I_p^2R_{pl}/V_p\)，写入 `c_br4.p_oh`。
- 约束时间：`tay_ee` 在 \(q_b\) 介于 2–4 时，于 \(\tau_1 = 3\times10^{-3}a^2B_t/T_e\) 和 ITER 型标度 \(\tau_2\) 之间插值，再乘以 `anom_e`。
- 粒子平衡（2×2 隐式）：求 `n_d_s`、`n0_s`（等离子体离子与真空室中性粒子）；`k_dm0 = 1` 时加入充气反馈 `g_v_s`。
- 能量平衡（2×2 隐式）：求 `t_e_s`、`t_i_s`（keV），包括电子–离子交换、电离/辐射/杂质损失、电荷交换和 \(P_{oh} + P_{ech}\)。

**其余例程。**
- `into_imp_kav`：剖面 \(T(a) = T_b + (1-a^2)(T_a - T_b)\)，迭代调整 \(T_a\) 使体平均等于 0-D 的 `t_e_s/t_i_s`；写 `en2.te0/tq0`（eV）、`en1.pne/pd0 = 10·n_d_s`、`ge6.zeff`、`dfm4.p`。
- `enit_kav`：新经典电导 `dfm8.sigk`、Sauter 自举电流 `dfm8.ajb/ajbn`（`BSCOEFF`）、热导 `en10.dxe/dxq`、交换项 `del`、源项 `en9.qe0/qq0`。`sigk` 和 `ajb` 供 M6 使用。
- `dopp_kav`：能量积分与约束时间诊断，包括 `en28.wen2`、`c_ener5.tene/ptot_dop`、`ge8.pcch`、`c_ktm_2.vs_res` 等时间迹量，不改剖面。

**走不到的分支。**
- `k_dens_ext`、`k_ajb_ext` 或 `k_ener_ext` 为 1（外部密度/电流/能量校正）时抛 NotImplementedError；
- `en_01` 的 `i_min = 1/−10` 分支未移植（`i_min = 0`）；
- `zyb` 锯齿混合在 `equil` 阶段因 `q_test = 0` 不会触发。

---

## M8 time_step（`m8_time_step.py`）

**做什么、何时调用。** 每步末调用一次（`init_block`、`ptoke0_step`、`crossing_step`、`free_step`、`equil2` 都会调），把"本步值"复制成下一步用的"上一步值"。这些复制只在这里做。

**输入 → 输出。**
- 剖面：`dfm2.dm0 → dmn`、`dfm3.dfmax → dfmax0`、`en2.te0/tq0 → ten/tqn`、`en1.pd0/pt0 → pdn/ptn`、`eq11.psval → psval0`、`mid2.vi → mid2_0.vi0`、`dfm2.pfi → pfi0`；
- 电路量：`eq15.pll → eq15e.pll0`、`ge1e.tpl → eq15e.tpl0`、`fluxc9.fdd → fdd0`、`ves1.tcam/psp → tcam0/psp0`、`pf1.pf → pf0`、`pf7.plasma → plasma0`；
- 位置量：`cont13.zmag → cont13e.zmag0`、`rmag → rmag0`、`vic_rz_cur.z_cur → z_cur0`；
- 其他：`loop3.psf1a → psf1a0`，控制滤波器状态；`ntay ≤ 2` 时 `cont20.gaps → abcdx.gaps0`。

**方程。** 无，纯赋值。

**走不到的分支。** 无。

---

## M9 equil 驱动与间隙（`m9_driver.py`、`m9_gaps.py`）

**做什么、何时调用。** `dina2` 是每步的总入口（顺序见开头）。`equil` 按 `key_equil`、`i_en2` 分派到 `init_block`、`ptoke0_step`/`crossing_step` 或 `free_step`。

**`free_step` 流程（1.2–3.5 s 每步）。**
1. `ntay > 5` 时置 `k_dm0 = 1`；`ntay > next2+1` 且 `key_equil ∈ {2,3}` 时清零 `kzref/krref`（本算例 crossing 后 `key_equil = 0`，不清零）；`ntay ≥ next2+1` 后 `brad/bvert` 每步乘 0.95。
2. 外循环（label 2000）：`ppx_pffx, ppx_pffx_corr2`。
3. 内循环（label 2005）：`ptoke1, shape_pfres, gen, loopflux, probefield`，直到 `it1 = 0`；第 5 次以后每次 `eps2 ×2`。之后 `zvel = (zmag − zmag0)/tay`，`rvel` 同理（cm/ms）。
4. 若 \(|\Delta zvel| > 0.05\) 且外循环次数 < 15，重复外循环。
5. `map_ps, transf_b_tor, tpl_cal, pp_calc, pff_calc`；若 `tpl` 相对变化 > 1e-3 且次数 < 10，重复外循环。
6. label 63：`trian, dfmax_calc, index_calc, bta`，然后 M7 能量块。
7. 收尾：`q_calc, v_sec, ppx_pffx_save0, time_gen, time_step, separ_coor`。
8. `|delzmag| ≥ 300 cm` 时按 DINA `i_exit = 1` 抛 RuntimeError。

**间隙（`tt > t_end + tay` 后每步）。**
- `separ_coor`：取 `psep` 等值线上 `zsepup + 0.99dy` 以下的点，写入 `sep_points.x_sep/y_sep/n_sep`（cm）。
- `separ_coor2`：第二分离面，写入 `sep_points2`。
- `get_gaps`：对每个间隙参考点 `cont20.x_gaps/y_gaps`，求其到点集的最小距离（含到线段的垂足）。间隙 1–2 用分离面点并带符号 `znak`，3..n_ga 用边界 `pol4.uk/vk`，4–5 再用分离面点比较一次，`n_ga+1` 是第二分离面间隙（`ksepa ≠ 1` 时为 0）。输出 `cont20.gaps`（cm）。

**走不到的分支。**
- `free_step` 中 `i_c = 1`（avr/movem）、`i_con = 3`（形状控制）、`key_equil = 1`、外部密度/电流/能量校正都抛 NotImplementedError，本算例这些开关均不满足；
- `equil` 中 `tt > time_end` 抛错（250 s 远超 50 s）；
- 间隙部分在点数超过 `mu1 = 1500`、曲线超过 50 条、`m > 300`、第二分离面找不到 `x_sep > rmag` 的点、或首次 `fluxcont` 前出现 `k = 0` 时抛错，这些都对应 DINA 的停机或未定义行为。

---

## M10 equil2（`m10_equil2.py`）

**做什么、何时调用。** `tt > tt_kavin_c`（3.5 s）后，`dina2` 在 `tay = tay_c`、`omega = 0.33` 下每步调用一次。
- 首次调用 `_init`：`eps2 = 1e-5`，`key_sig_coef = 1`；读入加热/密度/杂质时间表；`dens_prof`、`dens_prog_dt`、`pp_calc`、`energy`、`dopp`、`vic_tay`；置 `tt_h = 1e8`。
- 每步主体 `_main`：
  1. CS1 烧尽判据：`cs1_help = pf(3)/pf_turns(3)`，当 `pf_turns(3) ≤ 1` 时改为 `pf(3)/cs1_nturn`，`cs1_nturn` 取自 `control_init_1.dat` 的 CS1 匝数。低于 `cs1_eob` 时锁存 `vic_005.tt_dw = tt − 1e-3`；本算例在 47.192 s 锁存。
  2. `tay` 每步乘 1.2，直到 `tay_simul`，其间重算 `cam_t/shape_pfres/inv_gen`。
  3. `shape_emo`、`den_read_t`、`n_dd_read`、`vic_dens_dt`。
  4. 外循环（label 2000）：`omg_ppx` 每次乘 0.99（下限 0.5），然后 `ppx_pffx, ppx_pffx_corr2`。
  5. 内循环（label 2005）：`ptoke1, loopflux, probefield, index_calc, shape_pfres, gen`，直到 `it1 = 0`；第 10 次以后 `eps2 ×1.5`，最多 50 次。
  6. `map_ps, transf_b_tor, tpl_cal, pp_calc, pff_calc, z_cur_calc, bta`；若 `it1 ≠ 0` 且次数 < 10，重复外循环。
  7. 收尾：`gamma_z_reads, dens_prog_dt, vic_t_edge, energy`；`ntay > 10` 且 `q_min ≤ q_test (0.97)` 时执行 `zyb`；然后 `v_sec, q_calc, dopp, time_gen, time_step, time_st_ppx_pffx`。

**输入。** 时间表 `c_emo_c7`（辅助加热 `en14.emoe/emoq`）、`c_dens_c8`（`c_imas2.pt0_p`）、`c_gamma_z*`（杂质）、`en2e`（密度剖面参数）、`c_tt_kavin2_c1`（`tt_rampup`、`cs1_eob`、`cip_end`）、`pf1.pf`、`v_turn.pf_turns`，以及 M3–M6 的全部平衡量。

**方程。**
- `dens_prof`：\(pt_0 = pt_{0b} + (1-a^{pw_p})(pt_{0a} - pt_{0b})\)，`pne = pd0 + pt0`。
- `dens_prog_dt`：按体平均缩放 `pd0/pt0`，使其等于程序值 `pd0_p/pt0_p`。
- `vic_dens_dt`：`tt > tt_dw` 后，总密度 `pcchp` 在 `dt_1 = 4 s` 内线性降到 `pcchp_end`，之后保持 Greenwald 分数 \(\propto n/(I_p/\pi a^2)\) 不变。
- `vic_t_edge`：边缘温度 `te0(n) = tq0(n)` 取 25 eV；`ksepa = 1` 时取 100 eV；`key_lh = 1` 时取 190 eV。
- `enit`（`ENIT_c`）：一维热导 `en10.dxe/dxq`（Bohm/gyro-Bohm `_bohm_gb`，外区 `ro_bar = 0.9` 以外乘 `alf_bar`）、交换项 `en26.del`、源项 `en9.qe0/qq0`（欧姆、辐射 `zrad`、杂质 `p_loss`、α、辅助加热）、`dfm8.sigk/ajb`。
- `energy`（`ENERGY`）：耦合的电子/离子能量方程 \(\tfrac32\,\partial(nT)/\partial t\cdot V'^{5/3}\ldots = \nabla\cdot(n\chi\nabla T) + Q\)，含环向磁通变化引起的对流项 `df`。用 `PROGPM`（2×2 块追赶法）求 `en2.te0/tq0`（eV，下限 2 eV），迭代到相对变化 ≤ `eps1`（最多 200 次），并写 `en2.we0/wq0`、`en10.gge`。
- `z_cur_calc`：\(z_{cur} = \sum j_\varphi Z\,dS / \sum j_\varphi\,dS\)，其中 \(j_\varphi = -(p'R/R_0 + \tfrac12FF'R_0/R)\)。
- `dopp`（`DOPP_c`）：能量与约束时间（`en28.wen2`、`c_ener5.tene`、标度 `tepr` 等）、时间迹 `igr.ygr`；`min_dist`、`min_dist_pfw` 计算边界到限制器/第一壁 24 个点的最小距离，以及偏滤器腿打击点（`c_grib2.rp1/zp1/dist1, rp2/zp2/dist2`）。

**输出。** `en2.te0/tq0`、`en1.pne/pd0/pt0`、`en14.emoe/emoq`、`ge8e.pcch`、`vic_005.tt_dw`、`vic_rz_cur.z_cur`，以及经 M3–M6 更新的平衡量与 `ge1e.tpl`。

**走不到的分支。** 以下各条抛 NotImplementedError，本算例都不满足触发条件：
- `k_ener ≠ 1` 或 `kcchp ≠ 1`，或首步 `dens_corr`；
- `new_lim`（`tt` 在 20e6–200e6 ms）；
- 破裂（`tt > time_disr`）；
- ramp-down 时间步：`tt ≥ tt_dw` 且 `tay > tay_dw`，本算例 `tay` 不超过 `tay_dw`；
- `i_c = 1` 的 avr/movem；
- `vic_feed_aux`（`key_lh = 1`）；
- `tpl < −1000`；
- `krref = −3`；
- `zv_max` 垂直速度钳制：30 s 前阈值为 1e10，之后为 1000 cm/ms，本算例 `|zvel|` 都低于阈值；
- `time_eq` 时刻的 `write_equil`；
- H 模剖面变化 `vic_prof_chg`（`tt_h = 1e8`）；
- `ENIT_c` 的 H 模 coppi 输运（`key_lh = 1`）；
- `PROGPM LL = 3`；
- `DOPP_c key_t11 = 2/3`；
- `tem_con2` 的温度骤降（`t_beta = 7e8` ms）；
- `li_d` 的电流骤降（`t_li = 6e9` ms）；
- 电流下降结束段 label 3323（`ntay ≥ 5000` 且 `tpl ≤ cip_end`）。

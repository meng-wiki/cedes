# 剩余对齐方案

写给 Meng。任务 CD-158。分支 `cursor/cedes-iter-dina-align-21c9`，方案落笔时 HEAD 是 `b3ea51a7e7acc6a2c65f410696b9f9e92029c7a3`。对照的是 `docs/cedes-iter-vs-dina-after-align.md` 里「仍然不同」的全部，再加上控制器。

不做这三件：燃尽后的爬降（CS1 闩锁、`tt_dw`、`k_CS1`）；外部剖面覆盖 `ENERGY_corr`、`dens_corr`、`ajb_corr`；EXL-50U 的默认路径。不改 DINA 源码，不另推一套 SI。式子按这一版克隆的源码原样。一项一提交，不合并，不开 PR。

DINA 一侧是 `DINA-IMAS-standalone-workflow`。15MA 在 `tt ≤ 3500` ms 走 `equil`（`n_matlab_kav.f`），之后走 `equil2`（`n_matlab_kav2.f`）。

## 提交顺序

1. `bsq` / `fasp` 的面积分。
2. `p_loss`：第一次进入后用 `get_data_in_time` 的结果，不再停在 3.2708。
3. `q_imp`：`zrad` 不在这棵树里，不编辐射表，`res` 保持 0。
4. `OITER` / `FITER`：15MA 上 `kcchp = 1`，`TP` 不调用。dina 路径不接这套粒子扩散。
5. 计算盒子：源码已经是 R 3–9 m、Z −6–6 m、65×129。只锁测试，不改网格。
6. 控制器：把这一版 `t15_2.c` 里点名的量乘到线圈电压上。`u_e` 不再写成常数 1。
7. 更新 `docs/cedes-iter-vs-dina-after-align.md`，把做完的从「仍然不同」挪走，并抄到云端同一路径。

## 1. bsq / fasp

DINA 在 `diter_1.f` 的面积循环里累加，不是用一个 `bp0` 代替。

- `M1 = M - 1`，极向只走 `J = 2 .. M1`。
- `b0 = f(2) * rs0 / um`。`um` 是磁轴大半径（厘米）。
- `GG = UC * DS`，`G22 = 0.25 * (UT*UT + VT*VT)`。
- `BP_j = -sqrt(G22) / (2π GG) * psi(i) * ha(i)`。
- `bsq += b0**2 / (BP_j**2 + (f(i)*rs0/UC)**2) * DS * UC`。
- `bsqi += (BP_j**2 + (f(i)*rs0/UC)**2) / b0**2 * DS * UC`。
- 圈外：`bsq = bsq / VI`，`bsqi = 1 / (bsqi / VI)`。
- `epi = a_m / r_m`，`fasp = 0.5 / sqrt(epi) * (bsq - bsqi)`。

`eni_imp_H.f` 里离子新经典仍是已经写过的那几行，只是把现在的一点比值换成上面的 `bsq`、`fasp`：

- `PKIS = (0.66 + 1.88*sqrt(epi) - 1.54*epi) * bsq`
- `PKI = 0.66 * (PKIS/0.66 / (1 + 1.03*sqrt(VI0) + 0.31*VI0) + 1.77*epi**1.5*VI0*fasp / (1 + 0.74*epi**1.5*VI0))`
- `DXQ = anom_i * 1.5 * zeff * PKI * DI * 1e-3 * GRA2`，`anom_i = 1`。

CEDES 改 `cedes/transport/dina_energy.py`。`midc_geometry` 继续算 `GRA1`、`GRA2`。另写面积分，索引按 `J = 2 .. M-1`，不要用现在 `neo_ion_dxq` 里那个 `b0**2 / (bp0**2 + b0**2)`。`neo_ion_dxq` 改为吃这份 `bsq` 和 `fasp`。测试加在 `tests/test_dina_zyb_volt.py`：均匀场时 `bsq` 接近 1，`fasp` 接近 0；`BP_j` 不为 0 时 `fasp` 不为 0。

## 2. p_loss

`eni_imp_H.f` 的 `p_loss_c` 在 `i_sh == 1` 时先写下表：时间 0、1.5、3.5、100、9.1e8 秒，乘 1000 后是毫秒；功率 3.2708、3.2708、3.2708、0、0。紧接着调用 `get_data_in_time`，并把前三个表点改成它返回的 `p_loss`。

`add.f` 的 `get_data_in_time` 写的是 `p_loss_xx = qlos_imp`。不是再读一张 15MA 数据表。

`break_new.f` 里正在执行的 `en_01_c`（约第 855–857 行）是 `n_imp_tot = 2`，`qlos_imp = sel(1)*0.1 + sel(2)*0.1`。上面那行 `qlos_imp = sel(1)*1e-4*16` 和末尾 `qlos_imp = 0` 都标了 `!!!`，不执行。

然后 `qpr(i) = te0(i)`，`PNOR = 6.25e8`，`al1 = power_ech / summ_e`，`qpr = qpr * al1`。`summ_e` 是 `qpr` 乘 `2π vi ha` 再除以 `PNOR`。

CEDES 现在的 `_power_ech`（`cedes/transport/dina_energy.py`）停在覆盖之前的 3.2708。这一项改成：第一次之后，前三个表点用 `qlos_imp`。`qlos_imp` 用上面两行 `sel*0.1`。这一版 `en_01` 没有给 `sel` 赋值，CEDES 里 `sel` 仍是 0，所以覆盖之后 `p_loss` 是 0，不再用 3.2708。不另造 `sel`。EXL 的能量方程不改。

## 3. q_imp

`eni_imp_H.f` 约第 330–352 行，五种杂质各调用一次：

`call zrad(nz_imp, 1, 1, te_zrad, RES)`

`q_imp = q_imp + res(1) * pne**2 * coef_imp * 1e6 * 6.25e-4`

注释写的是 `[W/m3] * 6.25/1e4` 换成 DINA 单位。`QE0` 再减去 `q_imp`。

这棵树里没有 `subroutine zrad`，也没有它的表。`res` 不能从源码得到。这一项不编冠状辐射，不猜 `res`。`q_imp_of` 继续返回 0，测试锁住。对照里写明缺的是 `zrad`，不是漏了预因子。

## 4. OITER / FITER

粒子扩散在 `zu0_w.f`。`TP_c` 只在 `ntay ≠ 0` 时 `CALL OITER(N)` 然后 `CALL FITER(N)`。`TP` 本身只在 `kcchp == 0` 时被调用（同文件约第 344 行）。

`equil` 把 `kcchp` 写成 1（`n_matlab_kav.f` 约第 2597 行）。这一版 `imas/eq_test/for002_kav` 里三处 `kcchp` 也是 1。`equil2` 在 `kcchp == 1` 时走 `dens_prog_dt`，不走 `TP`。

所以 15MA 执行路径不进 `OITER` / `FITER`。式子记在这里，不接进 dina 步进：

- `OITER`：`DIF(I) = xii(i)`，`sd0`、`st0` 减去 `sal`。前面几行 `DIF = 4*gra2`、`40*gra2`、`0.2*xi_av` 都是注释。
- `FITER`：`VP = ALP1 * DIF(i) / (GRA2(I) * EU) * AI(I)`，`VD(I) = -VP * GRA1(I) * KPIN`，`I` 从 3 到 N。`VD(2) = 0`。

CEDES 的 dina 路径不增加这套扩散，也不改 EXL 的密度方程。测试只断言 `kcchp = 1` 时步进不调用粒子扩散。`for002_kav` 若读到 `kcchp = 0`，停下来再写，不在这一项里把 `TP` 接上。

## 5. 计算盒子

`n_dina_imas33.f` 用 `gridrange`：`z` 从 `gridrange(1)` 到 `(2)`，`R` 从 `(3)` 到 `(4)`，单位米，再乘 100 成厘米。`dr = (rk - r0) / (nre - 1)`，`dz` 同样。`parf2e` 写 `nre = nr`、`nze = nz`。`parf2` 是 `NR = 65`、`NZ = 129`。

`python/data/iter/green/gridrange.flat` 和 `imas/eq_test/gridrange.flat` 都是 Z −6 到 6、R 3 到 9。`machines/iter/tokamak_config.dat` 的 `area` 段是 `3.0 9.0` 和 `-6.0 6.0`。CEDES 的 `parse` 已经读这个 `area`，`nR = 65`、`nZ = 129`。

这一项不改网格，不改 EXL 的盒子。测试对照这四个数和 65×129。求解器不动。

## 6. 控制器

按这一版 `src/controllers/kmc/t15_2.c` 里当前的写法，不抄整文件。爬降支路不做。`ramp_model: dina` 仍由电压驱动，不用 prescribed 线圈电流。EXL 的控制不改。

已经在 `bfcda56` 里、这一项要核对并接到电压上的量：

- 限制器 `u_c[0] = kmc_lim_kappa_gain * Add2`，缺省增益 1。偏滤器那一支不乘这个增益。
- X 点切换之后，VS 增益用 `kmc_div_vs_gain = 0.25`，不再用 `clamp(Ip/3, 0, 1)`。切换前仍用限制器那支的增益。
- 切换时把 `z_sw` 锁成当时的 `z_cur`（`In1[0]`），只锁一次。之后 VS3 加上 `kmc_vs3_z_gain * (z_cur - z_sw)`，增益 1300。
- Ip 积分只在切换之后。`kmc_ipint += ip_err_MA * dt / 5`。CS1 上一拍电压贴在 `Vcspf_up[2]` 两侧时冻结。11 个线圈加上 `kmc_ipint_gdc[i] * kmc_ipint`。切换前状态保持 0。
- 40 s 以前，并且 `u_e` 低于 `<S19>` 的阈值：Ip 参考是锁存值乘 `u_e`。否则 Ip 参考是 `scr_data` 第 2 列，下标 `13*i+1`。40 s 及以后不再锁存、不再乘 `u_e`，直接用这一列。
- `t ≥ 40` s 且 `u_e` 低于阈值时，`c_eob_e2 = 1`。否则保留 `<S15>` 饱和器的输出。
- 偏滤器电压是 `c_eob_e2 * Divcontr(i) * Subtract3`（约第 2242 行）。现在 `c_eob_e2` 只写进 `controllers` 字典，没有乘到 11 个线圈上。这一项把它乘上去。

还没按源码做的一处：`iter_discharge.py` 调用 `ip_reference_MA` 和 `c_eob_e2` 时把 `u_e` 写成 1。这样 40 s 以前的锁存支路不会发生，40 s 以后的 `c_eob_e2 = 1` 也不会发生。`u_e` 改为 `<S18>` 饱和器的输出，上下限用这一版源码里的 `u_LowerSat`、`u_UpperSat`，不另设一个数。

电压斜率和饱和仍用这一版电源已有的限幅，不把爬降轨接进来。间隙仍用现有的六间隙；`t15_2` 里第 3、第 6 通道是 `Rmax`、`Rmin`，这一点保持，不改成壁间隙长度。

改 `cedes/control/dina_kmc_v8.py` 和 `cedes/iter_discharge.py`。测试在 `tests/test_dina_kmc_v8.py`：`u_e < 1` 且 `t < 40` 时参考是锁存值乘 `u_e`；`t ≥ 40` 时参考是 `scr_data` 第 2 列；`t ≥ 40` 且 `u_e < 1` 时 `c_eob_e2` 为 1，并且这个 1 乘进偏滤器的 11 路电压。

## 7. 对照

六项都提交之后，改 `docs/cedes-iter-vs-dina-after-align.md`。做完的从「仍然不同」挪到「已经相同」。`zrad` 缺失、`kcchp = 1` 所以不跑 `TP`、盒子本来就相同，都写明，不写成已经换了公式。故意不做的两段保持不动。同一份抄到云端 `docs/cedes-iter-dina-align-rest-plan.md` 的同级目录，文件名仍是 `cedes-iter-vs-dina-after-align.md`。

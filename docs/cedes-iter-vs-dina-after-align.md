# CEDES for ITER 和这一版 DINA：算法还差什么

写给 Meng。任务 CD-158。对照的是 `cursor/cedes-iter-dina-align-21c9`。DINA 一侧是 `DINA-IMAS-standalone-workflow` 里 15MA 这条路径：`a_dina.f` 在 `tt ≤ 3500` ms 调用 `equil`（`n_matlab_kav.f`），`tt > 3500` ms 调用 `equil2`（`n_matlab_kav2.f`）。CEDES 一侧只看 `ramp_model: dina`。EXL-50U 的求解器没有改。式子按源码原样，没有另推一套 SI。

## 一个时间步怎么走

DINA 每个 `tay = 2` ms 做一次。`next` 保持 1，所以 `tay` 乘 1.2 升到 `tay_simul` 的那段不会发生。

3.5 s 以前是 `equil`：

1. 平衡。1.2 s 前 `ptoke0` 圆盘，1.2 s 后自由边界。`omega = 1`。
2. `ENERGY` 两处都被注释掉。温度来自每个时间步三次 `en_01`。
3. 锯齿：这个文件没有给 `q_test` 赋值，正的 `q` 进不了 `zyb`。

3.5 s 以后是 `equil2`。`CALL ENERGY(N)` 在第 319 行和第 2135 行执行。第 918 行夹在无条件 `goto` 后面，走不到。`dens_prog_dt` 在 `ENERGY` 之前。电流扩散用 `DIFMF_3`。`ntay > 10` 且 `q_min ≤ q_test` 时 `call zyb`；`q_test ≤ 0.1` 时写成 0.97。

CEDES 的 dina 路径现在是：

1. 真空段仍是 0–1.1 s，只解导体。1.1 s 起进入二维步进。1.2 s 之前每个时间步用当时的 `tpl` 走 `ptoke0`。1.2 s 的交接是这个圆盘，不再调用原来的静态平衡。
2. 1.2–3.5 s 不跑一维 `ENERGY`。温度来自 `step_zerod_dina`：每个时间步三次 `en_01`，中间带粒子矩阵和 `n0`。平衡吃的是这组温度铺开的剖面。
3. 3.5 s 以后先平衡，再 `ENERGY`，再 `DIFMF_3`。新剖面进下一拍。`omega` 从这里起是 0.33。
4. 线圈电压来自控制器。`scr_data` 的线圈电流不再作为这条路径的已知电流。

## 已经相同的

步长。dina 路径全程 `tay = 2` ms。

1.2 s 前的圆盘。`6edc487`。中心 `r0 = 588` cm，`z0 = 0`，`eu = 160` cm。交接不再用静态求解。`tpl` 仍是原来从 1.1 s 到 1.2 s 的那条电流斜线，没有另写一条。

3.5 s 以后的滞后。平衡不用本步刚算出来的 Te 和 FF'。能量和电流扩散在平衡之后。

网格。`parf2` 是 `NZ = 129`、`NR = 65`。`gridrange.flat` 是 Z −6 到 6、R 3 到 9（米）。`machines/iter/tokamak_config.dat` 的 `area` 是 `3.0 9.0`、`-6.0 6.0`。CEDES 读的是这个 `area`，`nR = 65`、`nZ = 129`。边界和网格数相同，没有改求解器，也没有改 EXL 的盒子。

自由边界的差分、`pp` 的 `200e-6`、`TOKK` 的 `pff`、Picard 和 `omega` 分段、从 1.2 s 起的虚场。和上一版对照里写过的相同，没有再改。

1.2–3.5 s 的零维。`b1f7a72`。功率项是 `en_01_c` 里正在执行的式子：欧姆用 `I_p**2 * R_pl / V_p`，不吃二维 `p_oh`；电荷交换、电离、辐射、ECH 和 2×2 温度方程按该子程序。每个时间步调用三次，并解粒子矩阵。`n0` 低于 `1e-9`（1e20 单位）时抬到这个地板。`en_01_min` 在源码里立刻返回，这里也不做它后面的工作。`step_zerod`（EXL）没改。

电流扩散的主体。`sig_coef = 1.2 * 2/9 * 1e-7`，`qlog = 16`，`kbu = 0`。三条 ITER 配置的 `cde.bootstrap` 是 `false`。

`pll`。`a763e64`。边界上从第二个点起对 `pspl` 取平均，`pll = fpl * 2π / tpl`。`ndop1` 在扩散步开始把 `pll0 = pll`、`tpl0 = tpl`。`ntay > next` 且给出了 `pll` 时走 `pll` 支，不再停在 `tpl`。`next = 1`。

一维能量里原来已经照抄的式子仍在，而且只在 3.5 s 以后调用：`QDH = QDG`、`QTOR`、`DEL`、`PROGPM`、`k_Bohm = 1`。密度仍是 `dens_prog_dt`。

3.5 s 以后的 `zyb`。`2d7d447`。`q_test` 空着或 `≤ 0.1` 时用 0.97。`ntay > 10` 且 `q_min ≤ q_test` 才混合。螺旋磁通、混合区里的 `dm0` / `q`，以及 Te、Ti 收到 `0.99` 倍体平均，按 `zyb0_0.f`。3.5 s 以前不跑。dina 路径也不跑 CEDES 的 Kadomtsev。EXL 的锯齿设置没动。源码里把密度拉平的那几行是注释，这里同样不拉平密度。

`volt` 在 `ajf` 不为 0 时。同一笔提交。`ajf = -fi_dot * alfa1 * (dh1*alfa3_next*Δdm/ha_next + dh2*alfa3*Δdm/ha)`，`fi_dot = (dfmax - dfmax0) / tay_s`，`alfa3 = 1/(f**2*rs0)`，`alfa1 = sig0`。`volt = -(aje + ajf) / 100 / weight`。`dfmax` 没动时 `ajf = 0`，式子回到 `-(dm0 - dmn) / (100 * tay)`。`DIFMF_3` 写进数组的那一行 `volt` 是邻点平均加环向项，发生在计算 `ajf` 之前；这里用的是 Meng 点名的、把 `ajf` 加进去的那条。

离子新经典导热。`2d7d447` 写了 `PKI`、`DI`、`VI0`，`anom_i = 1`，加进 `DXQ` 再加 Bohm。`bp0 = -psi / (2π rs) * GRA1`，这一项仍用于 `Q_I`。`bsq` 和 `fasp` 在 `39e5fc9` 改成 `diter_1.f` 的面积分：`M1 = M-1`，极向 `J = 2 .. M1`，`b0 = f(2)*rs0/um`，对 `DS*UC` 累加后除以 `VI`。`fasp = 0.5/sqrt(epi)*(bsq-bsqi)`。

`q_imp`。`a49420c`。`eni_imp_H.f` 第 330 行 `call zrad(nz_imp, 1, 1, te_zrad, RES)`。`ZRAD` 在 `atsv_kav.f` 第 252 行，`k = 1` 时 `Xz = 0.16*Rad`。`Rad` 由同文件的 `AReffm` 做日冕平衡，速率读 `imp/sp{Z}.dat`。15MA 的 `imp` 指向 `machines/imp`。温度按第 235 行 `te0*1e-3`。然后 `q_imp = res(1)*pne**2*coef*1e6*6.25e-4`。3.5 s 前 `equil` 只调用 `gamma_z_read` 和 `gamma_z2_read`，所以只有 `gamma_z2`（Z = 74）这一项；`nz_imp1` 在这条路径上没有赋值，不编一个电荷。3.5 s 后 `equil2` 调用 `gamma_z1` 到 `gamma_z4`。第一种的 `coef_imp = pnal/pne`，这一步没有演化 `pnal`，所以该项是 0。表文件不在时那一种保持 0。

`p_loss`。`a2b4842`。`p_loss_c` 先写下 3.2708，`get_data_in_time`（`add.f` 第 816 行）把它换成 `qlos_imp`。`_qpr` 用的是 `qlos_imp`。`qlos_imp = sel(1)*0.1 + sel(2)*0.1`，`sel` 由 `en_loss_zog` 填写。这一步没有那段，`sel` 不另编，所以这个功率是 0。

粒子扩散。`zu0_w.f` 只有 `kcchp == 0` 才调用 `TP`，里面才有 `OITER` / `FITER`。`equil` 把 `kcchp` 写成 1。这棵树里的 `for002_kav` 三处 `kcchp` 都是 1。15MA 不执行这两段。CEDES 也不调用。正在执行的式子留在这里：`OITER` 是 `DIF(I) = xii(i)`；`FITER` 是 `VD(I) = -ALP1*DIF(i)/(GRA2(I)*EU)*AI(I)*GRA1(I)*KPIN`，`I` 从 3 到 N。没有为它们改代码。

控制器。`bfcda56`。`ramp_model: dina` 时不再把 `scr_data` 线圈电流当成已知电流，电压走原来的 Mode B 电源，并接上这一版 `t15_2.c` 里点名的 v8：限制器 `u_c[0]` 乘 `kmc_lim_kappa_gain`（缺省 1）；X 点切换之后 VS 增益用 `kmc_div_vs_gain = 0.25`，VS3 加上 `1300 * (z_cur - z_sw)`，`z_sw` 在切换时锁存一次；Ip 积分只在切换之后做，时间常数 5 s，CS1 电压贴在轨上时冻结，再按 `kmc_ipint_gdc` 加到 11 个线圈；40 s 以前且 `u_e < 1` 时 Ip 参考是锁存值乘 `u_e`，否则用 `scr_data` 第 2 列；`t ≥ 40` s 且 `u_e < 1` 时 `c_eob_e2 = 1`。电压斜率和饱和仍是电源里已有的 `2*Vmax/Tu` 和 `±Vmax`。间隙仍是原来测得的六间隙。没有把 `t15_2.c` 整文件抄过来。爬降支路没有做。

`nij` 在 `n_matlab_kav.f` 里没有赋值，束功率是 0。两边都是 0。

## 仍然不同的

这一轮点名的五项里，源码能定下来的都已经按上面的结论处理。没有新的、源码里找得到却还没对齐的项写在这里。

## 故意不做的

外部剖面覆盖：`ENERGY_corr`、`dens_corr`、`ajb_corr`。数据文件里开关是 1。文档原先把它们标成故意不做，这次仍不做。

燃尽之后的爬降：CS1 闩锁、`tt_dw`、`k_CS1` 之后的爬降支路。

EXL-50U 的平衡、能量、电流扩散和 `step_zerod`。

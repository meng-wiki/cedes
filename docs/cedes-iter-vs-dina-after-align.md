# CEDES for ITER 和这一版 DINA：算法还差什么

写给 Meng。任务 CD-158。对照的是 `cursor/cedes-iter-dina-align-21c9` 的 `a4ba8eae8188da1ebf0e4c9e0e9b7cb025d29281`。平衡、电流扩散、一维能量和密度在 `ca2858f` 已经推送。锯齿和零维功率项是后面两笔提交，写在本文末两节，不提前算进前面的「已经相同」。

只比算法，不含控制器。DINA 一侧是 `DINA-IMAS-standalone-workflow` 里 15MA 这条路径：`a_dina.f` 在 `tt ≤ 3500` ms 调用 `equil`（`n_matlab_kav.f`），`tt > 3500` ms 调用 `equil2`（`n_matlab_kav2.f`）。CEDES 一侧只看 `ramp_model: dina`。EXL-50U 的求解器没有改。

## 一个时间步怎么走

DINA 每个 `tay = 2` ms 做一次。`n_matlab_kav.f` 把 `k_ener` 写成 1（约第 2609 行）。`next` 保持 1，所以 `tay` 乘 1.2 升到 `tay_simul` 的那段不会发生。

3.5 s 以前是 `equil`：

1. 平衡。1.2 s 前 `ptoke0` 圆盘，1.2 s 后 `ptoke1` 自由边界。`omega = 1`。
2. `ENERGY` 两处都被注释掉：初始化附近第 1102 行是 `c`，时间步第 2079 行是 `!!!`。
3. 接着走杂质、`ech_calc`、`n_dd_read`，然后三次 `en_01` / `en_01_min`（约第 2114–2128 行），再 `enit_kav`、`DOPP_kav`。温度靠这套零维，不靠一维 `ENERGY`。
4. 锯齿：`q(2) <= q_test` 且 `ntay >= 5` 才 `call zyb`（约第 2032 行）。这个文件没有给 `q_test` 赋值。

3.5 s 以后是 `equil2`。文件头写明 `time > tt_kavin` 才走一维能量和粒子。`k_ener = 1` 时 `CALL ENERGY(N)` 仍在执行：

- 第一次进入，第 319 行。后面第 418 行无条件 `goto 2323`。
- 第 918 行也有一次 `CALL ENERGY(N)`，但它夹在第 418 行的 `goto` 和第 1047 行的标号 `2323` 之间，走不到。
- 每个时间步从标号 `2323` 下来，第 2135 行再调用一次。`kcchp = 1`，所以第 2130 行的 `srs_feed` / `solpszb` 不进。

`equil2` 里密度是 `dens_prog_dt`（第 2109 行），在 `ENERGY` 之前。电流扩散在平衡收敛之后的 `DOPP` 一类调用里，用的是 `DIFMF_3`。`pll` 仍是那套边界互感。

CEDES 已推送的 dina 路径，`advance` 里是：

1. 平衡用状态上已有的 Te、ne、`pp`、`pff`。dina 这一步只做一次 Picard，`mix = 1`，不再套 Anderson。
2. 平衡之后才跑一维 `ENERGY`，再跑 `DIFMF_3`。新的 Te、Ti、极向磁通留给下一步。
3. 1.2 s 以前的主循环不进这个二维步进，只跑 `step_zerod_dina`。1.2 s 有一次静态平衡交接，用的是原来的 CEDES 求解，不是 `ptoke0`。
4. 1.2 s 到 3.5 s，二维步进已经在跑，平衡吃的温度却是 `step_zerod_dina` 铺成的剖面（`phase_c`）。同一步后面仍会解一维 `ENERGY`，但下一步平衡在 3.5 s 之前不会拿这组 Te。3.5 s 之后平衡才改用上一拍 `ENERGY` 写下的 Te。
5. 3.5 s 以前，二维步进结束之后还会再跑一次 `step_zerod_dina`，结果记在 `zd_te` 这一类量上，供下一拍 `phase_c` 使用。这一步的功率项已经改成 `en_01_c` 里正在执行的式子，见文末。粒子矩阵和每个时间步三次调用仍没搬。

所以调用顺序在 3.5 s 以后和 DINA 的「先平衡，再用上一拍剖面做能量和扩散」一致。3.5 s 以前 DINA 的温度来自 `en_01`。CEDES 的平衡吃的是 `step_zerod_dina` 铺开的剖面；功率项按 `en_01_c`，整段零维还不是那个子程序。

## 已经相同的

步长。dina 路径全程 `tay = 2` ms。

3.5 s 以后的滞后。平衡不用本步刚算出来的 Te 和 FF'。能量和电流扩散在平衡之后。新剖面进下一拍。

网格整数。`parf2` 是 `NZ = 129`、`NR = 65`。dina 步进如果不是这一对就报错。盒子的 R、Z 范围仍是 CEDES 的 ITER 表，没有按 DINA 的网格坐标再核过一遍。不知道两边的盒子边界是不是同一组数。

自由边界的差分。内部是 `sib = 0.5 * work * dz**2`，`work = -f * al1 * R`，径向权重 `1 - dr/(2R)`。不走 Lackner，不在这个方程里写 `μ0`。电流 `f = -pp * R / rs0 - 0.5 * pff * rs0 / R`，`al1 = tpl / TOK`，`COEF = 10/(4π)`。

`pp`、`pff`。`pp` 用 `pp_calc` 的 `200e-6`。`pff` 用 `TOKK` 那一行。右端是上一拍的 `pp, pff`。Picard 里的 `al1` 只缩放这一拍的工作副本。

时间分段。1.2 s 前圆盘且 `omega = 1`。1.2 s 到 3.5 s 自由边界 Picard 且 `omega = 1`。3.5 s 之后仍是这套 Picard，`omega = 0.33`。`t_end = 1200` ms 只是圆盘换成自由边界，不是 `equil` / `equil2` 的分界。虚场从 1.2 s 起加在 `ψ` 上，公式是 `brad * (y - zref) + bvert * x * x / (2 * rref)`，再按 `br_bz_rus_kav` 做 4 次，`ntay >= 3` 时 `brad`、`bvert` 先乘 0.95。不用限制器 mask pin。圆盘中心 `r0 = 588` cm，`z0 = 0`，`eu = 160` cm，边界是 `tpl * fp / (2π)`。

电流扩散的主体。`sig_coef = 1.2 * 2/9 * 1e-7`，`sigk` 用 `eni_imp_H.f` 且 `qlog = 16`，`kbu` 写成 0，三对角用 `progb`。三条 ITER 配置的 `cde.bootstrap` 是 `false`。

一维能量里已经照抄的式子。`QDH = QDG`（除以 `T**1.5/sigk` 的那行是注释）。`QTOR`、交换 `DEL`、`PROGPM`、`k_Bohm = 1` 时的 `DXE = 10 * he_bgb * GRA2` 和 `DXQ = 10 * xi_bgb * GRA2 + DXQ`。`ll = 1`，边缘温度不动。`T < 2` 抬到 2。这套在 CEDES 里 1.2 s 之后的每个二维步都会算；DINA 只在 `equil2`（3.5 s 以后，以及 `equil2` 的第一次进入）真正调用它。

密度。`kcchp = 1` 时 `dens_prog_dt` 把氘、氚的体平均拉到 `n_d.dat` 和 `dens.dat`。`pne = pd0 + pt0`。`pp_t <= 1e-8` 时氚的因子是 0。

## 仍然不同的

3.5 s 前的零维，功率项已经按 `en_01_c` 改过，整段子程序没有换上。见文末。改之前 CEDES 用的是 Bohm 时间加杂质线辐射，欧姆功率还可以直接用二维步进的 `p_ohm`。

1.2 s 以前没有二维圆盘。DINA 从一开始就在 `equil` 里解 `ptoke0`。CEDES 在 1.2 s 以前只有零维；1.2 s 那一次静态平衡是原来的交接求解，不是 `ptoke0`。1.2 s 之后的时间步才进 Picard。圆盘分支写在 `equilibrium_si` 里，但主循环要到 1.2 s 才开始二维步进，所以那一支在这条放电上基本走不到。

一维能量多跑了一段，也少了几项。1.2–3.5 s CEDES 会解 `ENERGY`，DINA 的 `equil` 不会。`q_imp` 来自 `zrad`，没有杂质表，这一项是 0。`nij` 在 `n_matlab_kav.f` 里没有赋值，束功率是 0。离子新经典导热加在 `DXQ` 上的那一项，这一步是 0。`volt` 用了 `ajf = 0` 时权重消去后的式子 `volt = -(dm0 - dmn) / (100 * tay)`，不是 `DIFMF_3` 里完整的 `aje + ajf`。`p_loss` 用的是 `p_loss_c` 里写下的 3.2708 那张表；15MA 数据文件没有另给一张，`get_data_in_time` 会不会再改这个数，不知道。

`pll`。边缘条件的公式还在 `difmf3.py` 里，但 `pll_new` / `flux_pl` 的互感没有搬。没有 `pll` 时走 `ntay ≤ next` 那一支，边缘电流等于 `tpl`。15MA 上 `next = 1`，平顶在源码里走的是 `pll` 那一支。这一点没有对齐。

锯齿。`equil` 里正的 `q` 进不了 `zyb`，因为 `q_test` 没有赋值。dina 路径现在不再跑 CEDES 的 Kadomtsev。`equil2` 仍会在 3.5 s 以后调用 `zyb`，那一段没有搬。见文末。

自举在扩散方程里是对齐的（`kbu = 0`）。`ENIT` 里仍会算 `ajb`，`ajb_corr` 没有搬。不知道平顶上这套修正开不开；`k_ajb_ext` 在数据文件里是 1，但 `ajb_corr` 属于外部剖面覆盖，这次故意不做。

粒子扩散 `OITER` / `FITER`、锯齿之后的剖面重整、`ENERGY_corr`、`dens_corr`，都没有搬。

线圈电流。dina 路径不再用 Newton 解未知线圈。已知线圈保持给定电流，垂直稳定性线圈的电流沿用状态里已有的值。

## 故意不做的

控制器：`t15_2.c`、KMC、电压饱和、垂直稳定性、间隙反馈。

外部剖面覆盖：`ENERGY_corr`、`dens_corr`、`ajb_corr`。数据文件里这三项的开关是 1，代码没有跟。

燃尽之后的爬降，包括 CS1 的闩锁。

EXL-50U 的平衡、能量和电流扩散。

## 锯齿（`8689cbd`）

`n_matlab_kav.f` 没有给 `q_test` 赋值，正的 q 进不了 `zyb`。三条 15MA 配置里的 `sawtooth` 块已去掉，缺省是 `off`。`ramp_model: dina` 的步进也不再进 CEDES 的 Kadomtsev。EXL 的设置没动。

`equil2` 在 `q_test <= 0.1` 时写成 0.97，`ntay > 10` 且 `q_min <= q_test` 时仍 `call zyb`。这段没有搬。3.5 s 以后两边的锯齿仍不相同。

## 零维功率项（`a4ba8ea`）

`step_zerod_dina` 的功率项改成 `en_01_c` 里正在执行的式子。温度是 keV，`n` 用 1e20 m^-3，`alfa = 1.5*1.6e-2`，功率是 MW/m^3。

- 欧姆：`P_oh = I_p**2 * R_pl / V_p`，`I_r = 0`，`sig` 先按 `1.65e-3*Zeff*qlog/Te**1.5` 再乘 1.25。二维的 `p_oh` 不再进这个方程。
- 电荷交换：`S_cx = Ti**0.327`，`P_cx = 2.4e5*n0*n_d*(V_n/V_p)*(Ti-T0)*S_cx`，`T0 = 2.59e-5`。
- 电离：`S_iz = S_iT`，`P_ioniz = 1.6e5*(V_n/V_p)*n0*n_e*S_iz*W_d`，`W_d = 0.03`。
- 辐射：`P_rad_z = 0`，`P_rad = 5.3e-3*n_e*n_d*sqrt(Te)`。`qlos_imp` 用 `sel`，这里没有，所以是 0。
- ECH：`P_ech = q_ech / V_p`，`q_ech` 是 `ech.dat` 的 MW。
- 环电压：源码写 `vloop = u`，电子方程用的是 `P_oh`，不是 `vloop`。
- 温度用 `i_temp = 1` 的那组 2×2。约束时间仍是 `i_min = 0` 的 Bohm / ITER-98L。

没有搬的：每个时间步三次 `en_01` 以及中间的杂质调用，粒子矩阵，`n0` 的演化。密度仍是 `n_d.dat` 的程序值。`step_zerod` 没改。

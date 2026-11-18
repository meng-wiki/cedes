# 零维：3.5 s 前的功率项按 en_01 原式

写给 Meng。任务 CD-158。对照文件 `docs/cedes-iter-vs-dina-after-align.md` 写在这一提交之前，那里说的「零维还没对」指的是当时已经推送的代码。这一提交改的是 `step_zerod_dina`。`step_zerod` 没动，EXL 仍走原来的粒子循环。

`en_01` 只在 3.5 s 以前的 `equil` 里调用，每个时间步三次，中间还有杂质。这次只对了功率项，没有把那三次循环和中间的杂质调用搬过来。粒子矩阵也没搬，密度仍用 `n_d.dat` 的程序值，`n0` 留在状态上。

和原来的 `step_zerod_dina` 比，式子不一样，所以改了代码。

## 对上的式子

都在 `break_new.f` 的 `en_01_c` 里，温度用 keV。`den_e = n_e*10`，再按 1e19 的密度约定，`n_e` 是 1e20 m^-3 的倍数。`alfa = 1.5*1.6e-2`，功率是 MW/m^3。

- 欧姆：`I_r = 0`，`I_p = Ip / 1e6`，`sig = 1.65e-3*Zeff*qlog/Te**1.5` 再乘 1.25，`R_pl = sig*2*R/a**2`，`P_oh = I_p**2*R_pl/V_p`。二维步进交来的 `p_oh_W` 不再进这个方程。
- 电荷交换：`S_cx = Ti**0.327`，`T0 = 2.59e-5`，`P_cx = 2.4e5*n0*n_d*(V_n/V_p)*(Ti-T0)*S_cx`。
- 电离：`S_iz = S_iT`，`S_ip` 加进去之后又被盖掉。`W_d = 0.03`，`P_ioniz = 1.6e5*(V_n/V_p)*n0*n_e*S_iz*W_d`。
- 辐射：`P_rad_z = 0`，`P_rad = 5.3e-3*n_e*n_d*sqrt(Te)`。
- ECH：`ech_calc` 把 `ech.dat` 插值交给 `q_ech`，后面的注释写明单位是 MW。`P_ech = q_ech/V_p`。
- 环电压：`vloop = u`。电子方程用的是 `P_oh`，不是 `vloop`。
- 温度：`i_temp = 1` 时解那组 2×2。`qlos_imp` 用 `sel`，这里没有，所以是 0。约束时间仍是 `i_min = 0` 那套 Bohm / ITER-98L，再乘 `anom_e`。

## 还没对齐的

`pll` 仍没搬。`equil2` 里 3.5 s 以后的 `zyb` 没搬。1.2 s 那次静态平衡仍是原来的交接求解，不是 `ptoke0`。1.2 s 到 3.5 s，CEDES 仍会在平衡之后解一维 `ENERGY`，DINA 的 `equil` 不会。`q_imp`、离子新经典导热、`ENERGY_corr`、`dens_corr`、`ajb_corr`、控制器、燃尽爬降，都没做。

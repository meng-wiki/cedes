# DINA ITER 15MA_40ka (KMC) 0–30 s 对比图

- 运行目录: `DINA-IMAS-standalone-workflow/python/runs/d15ma_30s_t11_ipdiv100_kg4zero_cs1fix`
- 与 `d15ma_50s_t11_ipdiv100_kg4zero` 同源同参数, 只修了 `n_matlab_kav2.f` 里 CS1 燃烧结束判据的单位 (CS1 电流按 `control_init_1.dat` 的 554 匝换算为每匝 kA 再与 `Ics1_eob=-44` 比较). 30 s 内未触发燃烧结束 (tt_dw 未置), 未进入密度下降段, 外加热未被关.
- 停止时刻: 30.0 s (驱动脚本 STOP_AT_TIME, 正常结束)
- 蓝线为模拟, 橙虚线为参考; 参考全部取自本次运行目录里的场景文件副本.

| 图 | 30 s 模拟 | 30 s 参考 | 参考来源 |
| --- | --- | --- | --- |
| ip.png, Ip [MA] | 6.665 | 6.859 | scr_data.dat 第 2 列 |
| rmin.png, Rmin [m] | 4.637 | 4.214 | control_init_1.dat g6.dat |
| rmax.png, Rmax [m] | 7.715 | 8.200 | control_init_1.dat g3.dat |
| kappa.png | 1.399 | 1.770 | control_init_1.dat elong_ref.dat |
| zmag.png, Z [m] | 0.040 | 无 | 场景无 Zmag 时间曲线. 蓝线为电流中心 `z_cur_m`; 输出列 `zmag_m` 恒约 0 (同时 `rmag_m` 恒 6.2 m, 不是实际磁轴), 以灰线画出 |
| te.png, Te0 [keV] | 12.61 | 无 | 场景只有 dina_data.dat `init.dat` 的 T_e 初值, 无时间曲线; 只画模拟 (`te0_eV`, 轴上) |
| density.png, ne [1e19 m^-3] | 1.953 | 1.848 | dina_data.dat `n_d.dat` + `dens.dat` (D + T, dens.dat 在 DINA 里写入氚目标 pt0_p) |

密度参考没有画进铍: 模拟 ne 含杂质 (主要是 Be) 电子. 按 Zeff 反推的 Be 电子因子 3/(4-Zeff) 修正后, 3.6–30 s 模拟与参考之比为 0.989–0.998.

作图脚本: 存于 agent store `plot_30s.py` (只读运行输出, 未改模拟代码).

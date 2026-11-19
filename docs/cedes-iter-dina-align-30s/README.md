# dina 对齐放电诊断图

图用 `runs/dina-align-30s/history.csv` 里已经落盘的行。没有重跑，也没有为这张图改代码。画图时放电进程还在写这份文件，图只含当时已经写完的 5760 行，末端 12.62 s。

横轴从 0 到这一末端。图题和横轴右端标的就是这个时间。history 从 1.102 s 才有等离子体行。

- Ip：实线是模拟（history 的 `Ip`，单位 A，图上换成 MA），虚线是 `scr_data.dat` 第 2 列（MA）。
- Rmin / Rmax：实线是 `R_in`、`R_out`（m）。虚线是 g6、g3，场景文件里是厘米，图上除以 100。
- 拉长比：实线是 `kappa`，虚线是 `elong_ref.dat`。
- Z：只有 `z_cur`（m），没有参考。

11.268 s 画了一条浅灰竖线。参考取自 `machines/iter/15MA_40ka/dat/`。

末行：t = 12.62 s，Ip = 0.100 MA（100000 A），Rmin = 3.498 m，Rmax = 6.986 m，kappa = 1.398，z_cur = 0.111 m。

# 15MA 对齐，从 t = 0 积到停住

图是 `dina-align-3s.png`。实线是 `runs/dina-align-3s/history.csv`，虚线是同一份 15MA 场景。横轴从 0 到实际末端 1.206 s。history 从 1.102 s 才有等离子体行。11.268 s 的浅灰竖线画在各幅上，它在末端之后，所以落在坐标框外面。

- Ip：实线是 history 的 `Ip`（A，图上换成 MA），虚线是 `scr_data` 第 2 列。
- Rmin / Rmax：实线是 `R_in`、`R_out`（m）。虚线是 g6、g3，文件里是厘米，图上除以 100。
- 拉长比：实线是 `kappa`，虚线是 `elong_ref.dat`。
- z_cur：只有实线，没有参考。

积分在 1.206 s 停住。这一行的 Ip 是 −0 A，`scr_data` 第 2 列是 106545.46 A，相对误差 `|Ip−Ip_ref|/max(|Ip_ref|, 1 A)` 是 1.000，超过 0.5。垂直漂移没有触发，这一步也没有 `StepError`。

末行：t = 1.206 s，Ip = −0 A，参考 106545.46 A，Rmin = 3.003 m，Rmax = 8.997 m，kappa = 1.672，z_cur = −0.199 m。

# 15MA 对齐，从 t = 0 积到停住

图是 `dina-align-3s-b.png`。实线是 `runs/dina-align-3s-b/history.csv`，虚线是同一份 15MA 场景。横轴从 0 到实际末端 1.294 s。history 从 1.102 s 才有等离子体行。11.268 s 的浅灰竖线画在各幅上，它在末端之后，所以落在坐标框外面。

- Ip：实线是 history 的 `Ip`（A，图上换成 MA），虚线是 `scr_data` 第 2 列。
- Rmin / Rmax：实线是 `R_in`、`R_out`（m）。虚线是 g6、g3，文件里是厘米，图上除以 100。
- 拉长比：实线是 `kappa`，虚线是 `elong_ref.dat`。
- z_cur：只有实线，没有参考。

圆盘第一步起，`|Ip − scr 第 2 列| / max(|Ip_ref|, 1 A)` 在 1.294 s 为 0.501，超过 0.5，积分停住。这一步 Ip = 101000 A，参考 202545 A。Rmin = 3.003 m，Rmax = 8.997 m，kappa = 2.000，z_cur = 0.178 m。

history 上四个有参考的量，时间平均相对误差：Ip 0.155，Rmin 0.154，Rmax 0.097，kappa 0.402。四者平均 0.202。z_cur 没有 Z 参考，末端 0.178 m。

代码是 `0a7b95be2e0ebab832946fb6433c51efb282672c`。1.202 s 起 Ip 停在击穿斜坡的 101 kA，报出的边界是 R = 3.003–8.997 m 的网格盒子。

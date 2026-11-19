# 15MA 对齐，从 t = 0 积到停住

图是 `dina-align-5s.png`。实线是 `runs/dina-align-5s/history.csv`，虚线是同一份 15MA 场景。横轴从 0 到实际末端 1.208 s。history 从 1.102 s 才有等离子体行。11.268 s 的浅灰竖线画在各幅上，它在末端之后，所以落在坐标框外面。

- Ip：实线是 history 的 `Ip`（A，图上换成 MA），虚线是 `scr_data` 第 2 列。
- Rmin / Rmax：实线是 `R_in`、`R_out`（m）。虚线是 g6、g3，文件里是厘米，图上除以 100。
- 拉长比：实线是 `kappa`，虚线是 `elong_ref.dat`。
- z_cur：只有实线，没有参考。

积分在 1.208 s 的下一步停住。DIFMF 给出的 u 不是有限数，这一步按 `StepError` 退出，没有换成上一拍。Ip 相对误差这时是 0.078，还没有过 0.5。

末行：t = 1.208 s，Ip = 100227.46 A，参考 108727.28 A，Rmin = 3.451 m，Rmax = 8.339 m，kappa = 1.203，z_cur = 0.186 m。

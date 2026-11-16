# DINA 15MA_40ka：切换后 VS3 垂直位置保持，30 s

运行 `python/runs/d15ma_xpt_30s_vsg025_zhold`，EXIT 0。overlay `libs/v6`。与 `d15ma_xpt_30s_vsg025` 只差一处：偏滤器切换后，在 VS3 电压钳位前加上 1300 V/m × (z_cur − z_sw)。z_sw 取切换后第一次调用的 z_cur，本轮为 −0.0323 m。切换后 VS 增益仍是 0.25，gap sign 为 +1。

- 切到偏滤器控制器：11.268 s。切换前 Ip、κ、Rmin、Rmax 与 `vsg025` 逐点一致。
- 15 s：z_cur +0.001 m，超出 z_sw±0.02 m。rsep 4.49 m、zsep −2.87 m，下 X 点在 14.48 s 已离开。VS3 从 14.63 s 起贴在 +100 V/turn，I_VS3 134 kA。Ip 误差 −0.286 MA，κ 1.695。
- 30 s：zsep 从 15.60 s 起为正。κ 1.112，Ip 6.011 MA（参考 6.859），误差 25–30 s 仍在扩大。Rmin 偏差 0.059 m，Rmax 偏差 0.066 m。CS2L 在 15 s 之后 83% 的时间超过 0.98·Imax。VS3 贴限 78% 的时间。

图 `d15ma_xpt_30s_vsg025_zhold.png`：蓝色实线为仿真，橙色虚线为参考。Z 画 z_cur_m，没有参考表。

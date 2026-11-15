# DINA 15MA_40ka：g1/g2 取反号，30 s

运行 `python/runs/d15ma_xpt_30s_vsg025_gapneg`，EXIT 0。与 `d15ma_xpt_30s_vsg025` 只差启动参数 `--gap-sign -1 -1`（只乘到 gaps[0]、gaps[1]）。仍用 overlay libs/v5，切换后 VS 增益固定 0.25，限幅器 κ 增益 5，c_a_tpl2_lim=1。

- 下 X 点进入真空室、切到偏滤器控制器：11.268 s，与上一轮相同。切换前 Ip、κ、Rmin、Rmax 与 `vsg025` 逐点一致。
- 15 s：zsep 仍为负（−2.78 m），但 rsep 已到 6.60 m，不在 4.9–5.1 m。g1 从切换时 +0.49 m 涨到 +1.04 m（控制器看到的是反号，往另一边长）。g2 从 +0.087 m 收到 +0.014 m。6 个线圈贴电压限。Ip 误差 −1.25 MA，κ 1.70，z_cur +0.004 m。VS3 不在 +100 V/turn。
- 30 s：zsep 在 15.18 s 转正，不是全程为负。κ 1.139，Ip 3.783 MA（参考 6.859），误差仍在扩大。Rmin 偏差 0.009 m，Rmax 偏差 0.479 m。PF2 在 15 s 之后约三分之二的时间贴电流限。

图 `d15ma_xpt_30s_vsg025_gapneg.png`：蓝色实线为仿真，橙色虚线为参考。Ip 参考 scr_data，Rmin/Rmax 参考 g6.dat/g3.dat，κ 参考 elong_ref.dat。Z 画控制器用的 z_cur_m，没有参考表。

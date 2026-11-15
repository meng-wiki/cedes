# DINA 15MA_40ka：X 点切换后 VS 增益固定 0.25，30 s

运行 `python/runs/d15ma_xpt_30s_vsg025`（standalone-workflow 链，overlay `libs/v5`），EXIT 0。

与 `d15ma_xpt_30s_limk5_g4` 只差一处：偏滤器切换后 VS 增益 u_i 恒为 0.25，不再取 clamp(Ip/3, 0, 1)。限幅器段的 VS 钳位（≤0.25）、X 点切换判据、限幅器 κ 增益 5、c_a_tpl2_lim=1、CS1 匝数修复和杂质 backspace 都不变。

- 下 X 点进入真空室、切到偏滤器控制器：11.268 s（图中灰色点线）
- 切换后 VS3 电压在 −31.6 到 +37.2 V/turn 之间，没有碰到 +100 V/turn
- 30 s 时（仿真 / 参考）：

  | 量 | 仿真 | 参考 |
  | --- | --- | --- |
  | Ip | 2.889 MA | 6.859 MA |
  | Rmin | 4.132 m | 4.214 m |
  | Rmax | 7.907 m | 8.200 m |
  | κ | 0.891 | 1.770 |

- Ip 在 23.4 s 达到峰值 4.60 MA 后下降；κ 从约 14 s 起下降，22.9 s 跌破 1

图 `d15ma_xpt_30s_vsg025.png`：蓝色实线为仿真，橙色虚线为参考。
- Ip 参考：scr_data 第 2 列
- Rmin / Rmax 参考：control_init `g6.dat` / `g3.dat`
- κ 参考：`elong_ref.dat`
- Z 画的是控制器实际使用的 `z_cur_m`，没有参考表

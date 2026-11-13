# DINA ITER 15MA_40ka (KMC) 0–50 s 对比图

- 运行目录: `DINA-IMAS-standalone-workflow/python/runs/d15ma_50s_t11_ipdiv100_kg4zero`
- 停止时刻: 50.0 s (驱动脚本 STOP_AT_TIME, 正常结束)
- 0–50 s Ip 平均相对误差 (对 scr_data.dat, 10 ms 均匀网格): 7.09%

| 50 s 时 | 模拟 | 参考 | 参考来源 |
| --- | --- | --- | --- |
| Ip [MA] | 7.236 | 10.479 | scr_data.dat 第 2 列 |
| Rmin [m] | 4.853 | 4.214 | control_init_1.dat g6.dat |
| Rmax [m] | 7.491 | 8.200 | control_init_1.dat g3.dat |
| kappa | 1.435 | 1.770 | control_init_1.dat elong_ref.dat |

约 43 s 起 CS1 到电流上限 (-44.8 kA), PF1/PF2/PF5/PF6/CS3U 也在电流上限, Ip 从 8.27 MA 开始下降.
该版本 KMC 全程处于限幅器控制 (Ip_div=100), 限幅器段 gap4 权重 c_a_tpl2_lim=0.

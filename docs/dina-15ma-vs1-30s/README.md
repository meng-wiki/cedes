# DINA 15MA_40ka：切换后 VS1 用 SatDiv，30 s

运行 `python/runs/d15ma_xpt_30s_vsg025_zhold_vs1`，EXIT 0。overlay `libs/v7`。与 `d15ma_xpt_30s_vsg025_zhold` 只差一处：偏滤器切换后，`Divide8[0]`（VS1）用已经算好的 SatDiv = clamp(Ip·c_a_tpl1/15, 0, 1)，`Divide8[1]`（VS3）仍乘 `kmc_div_vs_gain = 0.25`。z 保持项和 Kz=1300 V/m 保留。gap sign 为 +1。

- 切到偏滤器控制器：11.268 s。切换前诊断与 `vsg025` 逐点一致。z_sw = −0.0323 m，与 zhold 在 11.268 s 的 z_cur 相同。
- 反对称电流 PF2+PF3−PF4−PF5：13.8 s 为 0.91 MA·turn，15 s 为 0.60 MA·turn。没有达到 ≥2.4 和 ≥4.0，也没有达到 `limk5_g4` 的 5.28 和 5.80。
- 15 s：z_cur −0.016 m，落在 −0.052 到 −0.012 m。下 X 点仍在（zsep −3.71 m，rsep 4.89 m）。VS3 切换后没有贴上 +100 V/turn，|I_VS3| 峰值 89 kA。Ip 误差 −0.441 MA，未过 ≥ −0.25 MA。κ 1.653，过了 ≥ 1.6。
- 30 s：切换后 zsep 全程为负（最浅 −3.71 m）。κ 1.774。Ip 6.383 MA。25–30 s 的 Ip 误差从 −0.505 收到 −0.476，没有继续变大。|Rmin−参考| 0.054 m，|Rmax−参考| 0.216 m。15 s 之后没有线圈超过 0.98·Imax。VS3 没有贴限。z_cur 切换后最高到 −0.012 m（29.57 s），没有到约 −0.005 m，下 X 点没有在那里丢掉。

图 `d15ma_xpt_30s_vsg025_zhold_vs1.png`：蓝色实线为仿真，橙色虚线为参考，灰色点线为切换时刻。Z 画 z_cur_m，没有参考表。

## 阶段开关没有误触发

同一类检查也看了 `vsg025`、`gapneg`、`zhold`。四次运行都在 30.00 s 结束，下面几处都没有动作。

- `k_CS1`、`tt_eob`、`tt_dw`：`n_matlab_kav2.f` 1143–1148 行。条件是 CS1 每匝电流 < `CS1_eob`（−44 kA/匝），并且 `k_CS1==0`。四次运行的最低每匝电流是 vs1 −11.79 kA（29.90 s）、zhold −2.95 kA（23.80 s）、vsg025 +4.16 kA（19.30 s）、gapneg +18.46 kA（12.00 s）。没有跨过 −44。`tt_eob` 没有被写入，`tt_dw` 停在 `dina_standalone_init.f` 650 行设的 1e10。
- 控制器里的 CS1 每匝比较：`t15_2.c` 331–337 行，阈值是 −0.044 MA × 554 匝 = −24.4 MA·turn。vs1 最负的 CS1 是 −6.53 MA·turn。比较没有成立。
- `u_e`：`t15_2.c` 369–379 行。上面的锁存没有置位，`u_e` 保持 1。
- 爬降锁存（`Ip_rd` / `Div_rd`）：`t15_2.c` 1755–1781 行和 2228–2237 行。还要求 `u_e < 1`。`u_e` 一直是 1，所以没有锁存。Ip 在 2.97–19.45 s 确实落在 1.5–4.4 MA 之间，另外两个条件为真，但被 `u_e` 挡住了。
- `volt.dat` 结尾锁存：`t15_2.c` 2648–2665 行。要求 Ip < 1.5 MA 且 `u_e < 1`。Ip 只在 2.97 s 之前低于 1.5 MA，当时 `u_e` 仍是 1。没有锁存。`volt.dat` 本身写到 9e8 ms，表没有用完。
- L–H：`n_matlab_kav2.f` 1060–1063 行只在 `tt > tt_rampup+1100` 时改 `tt_h`。`tt_rampup` 是 75000 ms（`dina_data.dat` 153–154 行），门槛是 76.1 s，不是 31.1 s。`key_lh` 在 2227 行，运行停在 30 s，没有置 1。`dop_imp_new.f` 630 行的 `k_r_lh_new` 锁存在 `key_t11` 为 2 或 3 时才进；本场景 `key_t11=1`（`dina_data.dat` 第 6 行），这段没有跑。`key_h_to_l` 在 `dop_imp_new.f` 907–909 行，要求 `tt > tt_dw`，没有发生。
- 密度：`victor_imp_new1_H.f` 2756 行 `pcchp = pd0_p + pt0_p`，也就是 `n_d.dat + dens.dat`。把它换成爬降公式要等 `tt > tt_dw`（2795 行），没有发生。四次运行的体平均密度都比 `n_d+dens` 平滑地高约 0.09–0.21，11 s 前后没有台阶。
- 加热：`n_matlab_kav2.f` 1344 行把 `emoe` 置 0 也要等 `tt_dw`。没有执行。vs1 的中心 Te 从 15 s 的 4.18 keV 升到 30 s 的 8.42 keV。

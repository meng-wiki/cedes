# DINA 15MA_40ka：按 X 点切换偏滤器控制 + 限幅器 κ 调整，0–30 s

运行：`DINA-IMAS-standalone-workflow/python/runs/d15ma_xpt_30s_limk5_g4`（standalone-workflow，HEAD ce65c848 + 未提交改动，库 `libs/v4` 覆盖层）。
保留 CS1 匝数修复、杂质 backspace 修复和此前的控制器改动（TPL_DIR=+1、tt_dw、tay）。

## 改动

1. **切换条件**（`src/controllers/kmc/t15_2.c`、`python/core/controller.py`）：KMC 不再用 `Ip > Ip_div`，改用 In1[14] 上的“下 X 点进入真空室”标志。
   该标志的判据是：DINA 的边界点 (rsep, zsep) 离开限幅器轮廓 xu/yu 超过 0.5 cm，并且位于电流中心以下，连续 5 次控制调用成立；置位后锁存，不再切回。
2. **限幅器支路**（只影响限幅器控制器）：κ 误差增益 1 → 5（`kmc_lim_kappa_gain`），g4 权重 `c_a_tpl2_lim` 0 → 1（场景原值）。

## 关键数

- 边界点在 10.24 s 跳到下外侧壁接触点，11.11 s 跳到偏滤器区壁面；**11.27 s 下 X 点离壁进入真空室，同时切到偏滤器控制器**（旧运行为 9.20 s 和 9.80 s）。
- κ − elong_ref：5 s −0.024，8 s +0.008，10 s +0.049，12 s −0.003，30 s −0.214。
- 30 s（模拟 / 参考）：Ip 4.712 / 6.859 MA，Rmin 4.500 / 4.214 m，Rmax 7.669 / 8.200 m，κ 1.556 / 1.770。
- 偏滤器支路没改。切换后约 0.3 s，VS3 就贴到 +100 V/匝限幅，此后 97% 的时间都贴着限幅。κ 在 15 s 掉到 1.47，Ip 在 15 s 掉到 2.75 MA，之后回升，但一直低于参考。

## 图与参考来源

蓝实线为模拟，橙虚线为参考，灰点线为切换时刻。

| 图 | 参考 |
| --- | --- |
| `ip.png` | `scr_data.dat` 第 2 列 |
| `rmin.png` | `control_init_1.dat` g6.dat |
| `rmax.png` | `control_init_1.dat` g3.dat |
| `kappa.png` | `control_init_1.dat` elong_ref.dat |
| `zmag.png` | 无时间参考，只画模拟（z_cur_m） |
| `te.png` | 无时间参考，只画模拟（轴上 Te0） |
| `density.png` | `dina_data.dat` n_d.dat + dens.dat（不含铍） |

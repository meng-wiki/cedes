# 15MA 对齐，从 t = 0 积到停住

图是 `dina-align-3s.png`。实线是 `runs/dina-align-3s/history.csv`，虚线是同一份 15MA 场景。横轴从 0 到实际末端 1.206 s。history 从 1.102 s 才有等离子体行。11.268 s 的浅灰竖线画在各幅上，它在末端之后，所以落在坐标框外面。

- Ip：实线是 history 的 `Ip`（A，图上换成 MA），虚线是 `scr_data` 第 2 列。
- Rmin / Rmax：实线是 `R_in`、`R_out`（m）。虚线是 g6、g3，文件里是厘米，图上除以 100。
- 拉长比：实线是 `kappa`，虚线是 `elong_ref.dat`。
- z_cur：只有实线，没有参考。

积分在 1.206 s 停住。这一行的 Ip 是 −0 A，`scr_data` 第 2 列是 106545.46 A，相对误差 `|Ip−Ip_ref|/max(|Ip_ref|, 1 A)` 是 1.000，超过 0.5。垂直漂移没有触发，这一步也没有 `StepError`。

末行：t = 1.206 s，Ip = −0 A，参考 106545.46 A，Rmin = 3.003 m，Rmax = 8.997 m，kappa = 1.672，z_cur = −0.199 m。

## 循环这一档

图是 `dina-align-3s-loop.png`，history 是 `runs/dina-align-3s-loop/history.csv`。上一张 `dina-align-3s.png` 仍是 1.206 s 那次。横轴到实际末端 1.294 s。

代码 `3712cac`。圆盘第一步起的 Ip 相对误差在 1.294 s 为 0.503，超过 0.5，积分停住。末行 Ip = 100649 A，参考 202545 A，Rmin = 4.105 m，Rmax = 6.416 m，kappa = 1.658，z_cur = 1.069 m。垂直漂移没有触发。

history 上四个有参考的量，时间平均相对误差：Ip 0.156，Rmin 0.024，Rmax 0.053，kappa 0.198。四者平均 0.108。z_cur 没有 Z 参考，末端 1.069 m，全程平均 0.575 m。1.200 s 之后 Rmin 的平均相对误差是 0.004。Ip 停在 101 kA 附近，参考已经升到 203 kA。

## pll0 用上一步之后

图是 `dina-align-3s-loop-b.png`，history 是重跑的 `runs/dina-align-3s-loop/history.csv`。代码 `bdc50e9`。1.206 s 的 Ip 相对误差是 0.669，超过 0.5，积分停住。末行 Ip = 35298 A，参考 106545 A，Rmin = 4.105 m，Rmax = 8.349 m，kappa = 1.024，z_cur = 0.104 m。

四个有参考量的时间平均相对误差：Ip 0.023，Rmin 0.039，Rmax 0.036，kappa 0.091。四者平均 0.047。这个平均被 1.2 s 以前的击穿段拉低。停住那一步的 Ip 相对误差是 0.669，电流从 101 kA 掉到 35 kA，参考在往上走。

## udd 和电路基线之后

图是 `dina-align-3s-loop-c.png`，history 在 `runs/dina-align-3s-loop-1214/history.csv`。代码 `e4ed323`。1.214 s 的 Ip 相对误差是 0.537，超过 0.5，积分停住。末行 Ip = 53338 A，参考 115273 A，Rmin = 4.105 m，Rmax = 8.199 m，kappa = 1.081，z_cur = 0.031 m。

四个有参考量的时间平均相对误差：Ip 0.045，Rmin 0.037，Rmax 0.037，kappa 0.081。四者平均 0.050。停住那一步的 Ip 相对误差是 0.537。1.204 s 起 tpl_tor 从 101 kA 往下降，参考在往上升。z_cur 没有 Z 参考，末端 0.031 m。

## pspl 存 Picard 的数组之后

图是 `dina-align-3s-pspl.png`，history 在 `runs/dina-align-3s-pspl/history.csv`。代码 `1c0531b`。1.206 s 的 Ip 相对误差是 32.9，超过 0.5，积分停住。末行 Ip = −3.398e6 A，参考 106545 A，Rmin = 4.107 m，Rmax = 8.019 m，kappa = 1.117，z_cur = 0.213 m。

四个有参考量的时间平均相对误差：Ip 0.631，Rmin 0.039，Rmax 0.039，kappa 0.106。四者平均 0.204。pll 回到 L·I 的量级之后，1.204 s 少掉的约 4.5 Wb 外磁通把 tpl_tor 打到 −3.4 MA。

## 线圈电感不再除以匝数之后

图是 `dina-align-3s-coil.png`，history 在 `runs/dina-align-3s-coil/history.csv`。代码 `1180535`。1.222 s 的 Ip 相对误差是 0.514，超过 0.5，积分停住。末行 Ip = 60209 A，参考 124000 A，Rmin = 4.108 m，Rmax = 6.705 m，kappa = 1.096，z_cur = 0.756 m。

四个有参考量的时间平均相对误差：Ip 0.041，Rmin 0.034，Rmax 0.053，kappa 0.074。四者平均 0.050。CS1 停在 59.77 MA，不再从 24 MA 跳到 46 MA。Ip 从 1.208 s 的 110 kA 降到 1.222 s 的 60 kA，参考在往上走。z_cur 没有 Z 参考，末端 0.756 m。

## 真空段电感也不再除以匝数之后

图是 `dina-align-3s-vac.png`，history 在 `runs/dina-align-3s-vac/history.csv`。代码 `411e144`。1.218 s 的 Ip 相对误差是 0.517，超过 0.5，积分停住。末行 Ip = 57754 A，参考 119636 A，Rmin = 4.105 m，Rmax = 8.392 m，kappa = 1.823，z_cur = 0.481 m。

四个有参考量的时间平均相对误差：Ip 0.055，Rmin 0.036，Rmax 0.042，kappa 0.181。四者平均 0.079。CS1 在 1.102 s 是 22.67 MA，1.218 s 是 22.81 MA，`scr_data` 在 1.2 s 是 20.4 MA，不再翻倍。1.204 s 起边界贴上限制器，z_cur 一度到 3.19 m，Ip 从 101 kA 降到 58 kA。z_cur 没有 Z 参考。

## 开着的等值线链仍用来读 pom 之后

图是 `dina-align-3s-pomin.png`，history 在 `runs/dina-align-3s-pomin/history.csv`。代码 `963a171`。1.234 s 的 Ip 相对误差是 0.502，超过 0.5，积分停住。末行 Ip = 68308 A，参考 137091 A，Rmin = 3.728 m，Rmax = 8.802 m，kappa = 0.972，z_cur = −1.781 m。

四个有参考量的时间平均相对误差：Ip 0.080，Rmin 0.059，Rmax 0.060，kappa 0.101。四者平均 0.075。1.200 s 起边界伸到限制器外面，R = 3.647–8.746 m，限制器是 3.942–8.394 m。Ip 从 101 kA 降到 68 kA，参考在往上走。z_cur 没有 Z 参考。

## 壁外交点不进链之后

图是 `dina-align-3s-wall.png`，history 在 `runs/dina-align-3s-wall/history.csv`。代码 `14365b5`。1.208 s 的 Ip 相对误差是 0.553，超过 0.5，积分停住。末行 Ip = 48612 A，参考 108727 A，Rmin = 4.296 m，Rmax = 7.826 m，kappa = 1.324，z_cur = −0.750 m。

四个有参考量的时间平均相对误差：Ip 0.023，Rmin 0.046，Rmax 0.034，kappa 0.096。四者平均 0.050。1.200 s 的 Rmin 是 3.491 m，仍在内限制器 3.942 m 以内。1.202 s 的 R 是 4.122–7.547 m，接着边界来回跳，Ip 在 1.208 s 掉到 49 kA。z_cur 没有 Z 参考。

## 缺口用两侧半径插值之后

图是 `dina-align-3s-gap.png`，history 在 `runs/dina-align-3s-gap/history.csv`。代码 `d79071e`。1.206 s 的 Ip 相对误差是 0.863，超过 0.5，积分停住。末行 Ip = 14637 A，参考 106545 A，Rmin = 3.964 m，Rmax = 5.280 m，kappa = 2.520，z_cur = −8.335 m。

四个有参考量的时间平均相对误差：Ip 0.029，Rmin 0.043，Rmax 0.045，kappa 0.113。四者平均 0.058。1.200 s 的 R 是 4.185–7.326 m，参考 4.105–7.735 m。随后柱子收到 Rmax 5.28 m，Ip 从 101 kA 掉到 15 kA。z_cur 没有 Z 参考；−8.335 m 是带符号电流的质心，落在网格外面。没有进 10 s。

## 开链只用已有的点之后

图是 `dina-align-3s-pts.png`，history 在 `runs/dina-align-3s-pts/history.csv`。代码 `4edb032`。1.204 s 的 Ip 相对误差是 17.457，超过 0.5，积分停住。末行 Ip = −1.717e6 A，参考 104364 A，Rmin = 4.180 m，Rmax = 7.969 m，kappa = 1.288，z_cur = 0.562 m。

四个有参考量的时间平均相对误差：Ip 0.345，Rmin 0.045，Rmax 0.045，kappa 0.225。四者平均 0.165。1.200 s 的等值线只留下 R = 5.087–5.870 m 的一段，1.202 s 收成 R = 4.115–4.172 m、kappa 8.637。缺口没有接到壁上。Ip 在 1.204 s 打到 −1.72 MA。z_cur 没有 Z 参考。没有进 10 s。

## 134 个角度都插上半径之后

图是 `dina-align-3s-ntet.png`，history 在 `runs/dina-align-3s-ntet/history.csv`。代码 `f533c5a`。1.208 s 的 Ip 相对误差是 0.744，超过 0.5，积分停住。末行 Ip = 27820 A，参考 108727 A，Rmin = 4.101 m，Rmax = 7.669 m，kappa = 0.985，z_cur = −0.028 m。

四个有参考量的时间平均相对误差：Ip 0.030，Rmin 0.053，Rmax 0.038，kappa 0.093。四者平均 0.054。1.200 s 的边界是闭合的 R = 4.578–6.336 m、kappa 0.997，不再是一段。1.202 s 的 Rmin 到 2.645 m，半径是链上插出来的，不是限制器。Ip 从 101 kA 降到 28 kA。z_cur 没有 Z 参考。没有进 10 s。

## 半径只取链段上的交点之后

图是 `dina-align-3s-feeti.png`，history 在 `runs/dina-align-3s-feeti/history.csv`。代码 `8a11df3`。1.206 s 的 Ip 相对误差是 0.995，超过 0.5，积分停住。末行 Ip = 583.45 A，参考 106545 A，Rmin = 4.146 m，Rmax = 4.300 m，kappa = 17.345，z_cur = 2.536 m。

四个有参考量的时间平均相对误差：Ip 0.031，Rmin 0.063，Rmax 0.053，kappa 0.798。四者平均 0.236。1.200 s 的 R 是 5.089–5.870 m，在限制器 3.942–8.394 m 里面，不再插到 2.645 m。角度不落在相邻链点之间就没有半径，边界回到链上的那一段。1.202 s 收到 R = 4.125–4.337 m、kappa 4.710，1.204 s 的 R 是 8.086–8.208 m、kappa 22.618。Ip 从 101 kA 掉到 583 A。z_cur 没有 Z 参考。没有进 10 s。

## 134 个角度都有半径、交点落在链段上之后

图是 `dina-align-3s-ring.png`，history 在 `runs/dina-align-3s-ring/history.csv`。代码 `94b90e6`。1.214 s 的 Ip 相对误差是 0.610，超过 0.5，积分停住。末行 Ip = 44931 A，参考 115273 A，Rmin = 4.138 m，Rmax = 7.733 m，kappa = 2.092，z_cur = 0.084 m。

四个有参考量的时间平均相对误差：Ip 0.039，Rmin 0.043，Rmax 0.042，kappa 0.309。四者平均 0.108。1.200 s 的 R 是 4.108–6.301 m、kappa 2.302，不再是 5.089–5.870 m 的一段，也没有插到 2.645 m。全程 R 在 4.108–7.733 m，限制器是 3.942–8.394 m。Ip 从 101 kA 降到 45 kA，参考在往上走。z_cur 没有 Z 参考，1.200 s 是 3.277 m，1.208 s 是 3.489 m。没有进 10 s。

## psep 改到射线极小之后

图是 `dina-align-3s-disk.png`，history 在 `runs/dina-align-3s-disk/history.csv`。代码 `98bdbd5`。1.218 s 的 Ip 相对误差是 0.532，超过 0.5，积分停住。末行 Ip = 56045 A，参考 119636 A，Rmin = 5.566 m，Rmax = 6.048 m，kappa = 0.766，z_cur = 0 m。

四个有参考量的时间平均相对误差：Ip 0.047，Rmin 0.082，Rmax 0.062，kappa 0.134。四者平均 0.081。1.200 s 的 R 是 5.029–6.190 m，kappa 0.714，z_cur 是 0。不再是 kappa 2.30、z_cur 3.28 m。面比圆盘小，圆盘是 R = 4.280–7.480 m、kappa 1。Ip 从 101 kA 收到 56 kA，参考在往上走。z_cur 没有 Z 参考，交接后是 0。没有进 10 s。

## 盘内回升不再拦住外侧射线之后

图是 `dina-align-3s-outward.png`，history 在 `runs/dina-align-3s-outward/history.csv`。代码 `d6955f2`。1.208 s 的 Ip 相对误差是 0.504，超过 0.5，积分停住。末行 Ip = 53907 A，参考 108727 A，Rmin = 4.129 m，Rmax = 6.298 m，kappa = 3.010，z_cur = −3.188 m。

四个有参考量的时间平均相对误差：Ip 0.026，Rmin 0.046，Rmax 0.040，kappa 0.252。四者平均 0.091。1.200 s 的 R 是 4.125–8.044 m，kappa 1.918，z_cur 是 4.042 m。圆盘是 R = 4.280–7.480 m、kappa 1。面不再收在 5.029–6.190 m 里面，拉成高柱，电流中心到 4.04 m。Ip 从 101 kA 收到 54 kA。z_cur 没有 Z 参考。没有进 10 s。

## psep 取候选里最小的 ψ 之后

图是 `dina-align-3s-cand.png`，history 在 `runs/dina-align-3s-cand/history.csv`。代码 `58dba0e`。1.208 s 的 Ip 相对误差是 0.544，超过 0.5，积分停住。末行 Ip = 49607 A，参考 108727 A，Rmin = 4.114 m，Rmax = 6.442 m，kappa = 3.682，z_cur = 0.606 m。

四个有参考量的时间平均相对误差：Ip 0.029，Rmin 0.040，Rmax 0.043，kappa 0.245。四者平均 0.089。1.200 s 的 R 是 4.161–6.407 m，kappa 2.845，z_cur 是 1.532 m。圆盘是 R = 4.280–7.480 m、kappa 1、z = 0。面没有靠近圆盘，拉得更高。Ip 从 101 kA 收到 50 kA。z_cur 没有 Z 参考。没有进 10 s。

## 第一次 tpl_cal 用这一步磁面的 dm0 之后

图是 `dina-align-3s-tpl.png`，history 在 `runs/dina-align-3s-tpl/history.csv`。代码 `393f603`。1.236 s 的 Ip 相对误差是 0.540，超过 0.5，积分停住。末行 Ip = 64035 A，参考 139273 A，Rmin = 5.482 m，Rmax = 6.067 m，kappa = 0.747，z_cur = 0 m。

四个有参考量的时间平均相对误差：Ip 0.063，Rmin 0.091，Rmax 0.079，kappa 0.162。四者平均 0.099。1.200 s 的 R 是 5.029–6.190 m，kappa 0.714，z_cur 是 0，和 98bdbd5 的面一样。psep 没有再改。Ip 先升过参考，再收到 64 kA，参考在往上走。z_cur 没有 Z 参考，交接后是 0。没有进 10 s。

## psep 取回升前极小里最小的 ψ 之后

图是 `dina-align-3s-pmin.png`，history 在 `runs/dina-align-3s-pmin/history.csv`。代码 `70c84a7`。积分跑到 3.000 s。Ip 相对误差最大是 0.012，在 1.202 s，没有超过 0.5，没有早停。末行 Ip = 1350000 A，参考 1350000 A，Rmin = 5.578 m，Rmax = 8.242 m，kappa = 2.417，z_cur = −1.500 m。

四个有参考量的时间平均相对误差：Ip 0.0005，Rmin 0.201，Rmax 0.054，kappa 1.266。四者平均 0.380。1.200 s 的 R 是 4.161–6.407 m，kappa 2.845，z_cur 是 1.532 m，Ip = 101000 A，参考 100000 A。圆盘是 R = 4.280–7.480 m、kappa 1、z = 0。Ip 跟着 scr 从 101 kA 升到 1.350 MA。z_cur 没有 Z 参考，末端是 −1.500 m。四者平均是 0.380，没有进 10 s。

## separatrix1 的最高极小、同一柱的 z_cur 之后

图是 `dina-align-3s-col.png`，history 在 `runs/dina-align-3s-col/history.csv`。代码 `d79df29`。积分跑到 3.000 s。Ip 相对误差最大是 0.012，在 1.202 s，没有超过 0.5，没有早停。末行 Ip = 1350000 A，参考 1350000 A，Rmin = 4.152 m，Rmax = 7.755 m，kappa = 1.033，z_cur = 0。

四个有参考量的时间平均相对误差：Ip 0.0005，Rmin 0.0138，Rmax 0.0046，kappa 0.0484。四者平均 0.0168。1.200 s 的 R 是 4.113–7.259 m，kappa 1.209，z_cur 是 −4.2×10⁻⁵ m，Ip = 101000 A，参考 100000 A。圆盘是 R = 4.280–7.480 m、kappa 1、z = 0。Te0 最高 1441 eV。z_cur 没有 Z 参考。四者平均低于 0.05，这一轮没有进 10 s。

## 线圈电压只用 CEDES 自己的控制器之后

图是 `dina-align-3s-own.png`，history 在 `runs/dina-align-3s-own/history.csv`。方案 `dc7ab76`，代码 `4ae6db0`。积分跑到 3.000 s。Ip 相对误差最大是 0.012，在 1.202 s，没有超过 0.5，没有早停。末行 Ip = 1350000 A，参考 1350000 A，Rmin = 4.150 m，Rmax = 7.713 m，kappa = 1.152，z_cur = 0。

1.500 s：CEDES 的 Ip = 427273 A，Rmin = 4.154 m，Rmax = 7.699 m，kappa = 1.069，z_cur = 0。同一时刻 DINA 的 xleft = 4.111 m，xright = 8.092 m，elong = 1.089，z_cur = −0.00809 m。3.000 s：CEDES 与末行相同。DINA 的 xleft = 4.111 m，xright = 8.090 m，elong = 1.078，z_cur = −0.0154 m。

四个有参考量的时间平均相对误差：Ip 0.000523，Rmin 0.0142，Rmax 0.00633，kappa 0.0286。四者平均 0.0124。墙钟 2895 s。1.500 s 的限制器增益是 0，3.000 s 是 1，偏滤器权重全程是 0。z_cur 没有 Z 参考。没有进 10 s。

## tpl_cal 的边界电流写成 Ip 之后

图是 `dina-align-1p5-tpl.png`，history 在 `runs/dina-align-1p5-tpl/history.csv`。代码 `0323a2f`。目标是 1.5 s。1.202 s 的 Ip 相对误差是 0.842，超过 0.5，积分停住。末行 Ip = 188201 A，参考 102182 A，Rmin = 4.346 m，Rmax = 7.509 m，kappa = 1.254，z_cur ≈ 0。同一时刻 DINA 的 Ip = 101000 A，xleft = 4.125 m，xright = 7.650 m，elong = 1.053，z_cur = −6.9×10⁻⁵ m。墙钟 46.4 s。没有进更长的模拟。

## 击穿圆盘改成 evolution 的 6.20 m 之后

图是 `dina-align-1p5-disk.png`，history 在 `runs/dina-align-1p5-disk/history.csv`。代码 `7b21b17`。初猜圆心 R = 6.200 m、Z = 0，小半径 a = 0.560 m，拉长比 1。1.198 s 及以前写出的 R 是 5.640–6.760 m，kappa = 1。目标是 1.5 s。1.214 s 的 Ip 相对误差是 0.576，超过 0.5，积分停住。末行 Ip = 48825 A，参考 115273 A，Rmin = 4.834 m，Rmax = 7.735 m，kappa = 1.214，z_cur ≈ 0。墙钟 102 s。没有进更长的模拟。

## 平衡和最外闭合磁面按 ptoke1 重写之后

图是 `dina-align-1p5-lcfs.png`，history 在 `runs/dina-align-1p5-lcfs/history.csv`。代码 `41351fb`。目标是 1.5 s。1.200 s 仍是圆盘：Ip = 101000 A，R = 5.640–6.760 m，kappa = 1，z_cur = 0。同一时刻 DINA 的 Ip = 99000 A，R 相同，elong = 1，z_cur = 0。1.294 s 的 Ip 相对误差是 0.501，超过 0.5，积分停住。末行 Ip = 101000 A，参考 202545 A，Rmin = 4.675 m，Rmax = 7.455 m，kappa = 3.025，z_cur = 0.350 m。墙钟 175 s。没有进更长的模拟。

`dina-align-1p5-lcfs.png` 的 R 参考取的是 history 的 `g6`、`g3` 列，那是测到的壁间隙 `gaps_m`，1.200 s 分别是 2.174 m 和 1.580 m。改正后的图是 `dina-align-1p5-lcfs-g3g6.png`：Rmin 对 `g6.dat`（410.5 cm，4.105 m），Rmax 对 `g3.dat`（773.5 cm，7.735 m），时间用文件里的秒。CEDES 和 DINA 的曲线没有改。

`dina-align-1p5-lcfs-g3g6.png` 的 Ip 纵轴是整条 DINA 曲线自动定的。evolution 在 47.644 s 的 Ip 是 10.076 MA，横轴只画到 1.294 s，这个点在画面右边外面，仍把纵轴撑到约 10 MA。`dina-align-1p5-lcfs-ip.png` 的 Ip 纵轴只用 0–1.294 s 里三条电流，范围是 0.001–0.252 MA，轴是 0–0.272 MA。

## tpl 交给下一步之后

图是 `dina-align-1p5-stages.png`，history 在 `runs/dina-align-1p5-stages/history.csv`。代码 `c064c87`。目标是 1.5 s。1.208 s 的 Ip 相对误差是 0.798，超过 0.5，积分停住。末行 Ip = 21924 A，参考 108727 A，Rmin = 5.856 m，Rmax = 7.270 m，kappa = 0.861，z_cur = 0.0006 m。1.200 s CEDES 仍是圆盘：Ip = 101000 A，R = 5.640–6.760 m，kappa = 1，z_cur = 0。同一时刻 DINA 的 Ip = 99000 A，R 相同，elong = 1，z_cur = 0。1.204 s 的柱电流升到 140945 A，随后掉到 1.208 s 的 21924 A。没有进更长的模拟。

## 早停改成对 DINA 的 Ip 之后

图是 `dina-align-1p5-ctrl.png`，history 在 `runs/dina-align-1p5-ctrl/history.csv`。代码 `f7aaaae`。目标是 1.5 s。1.102 s 的 Ip 相对 DINA 是 2.0，超过 0.5，积分停住。末行 Ip = 3000 A，DINA = 1000 A，Rmin = 5.640 m，Rmax = 6.760 m，kappa = 1，z_cur = 0。四项时间平均相对误差：Ip 2.0，Rmin 0，Rmax 0，kappa 0。没有进 3 s。

## 击穿电流按步首对齐之后

图是 `dina-align-1p5-ramp.png`，history 在 `runs/dina-align-1p5-ramp/history.csv`。代码 `0f8ad7c`。目标是 1.5 s。1.200 s 及以前的 Ip 和圆盘与 DINA 逐拍相同。1.206 s 的 Ip 相对 DINA 是 0.813，超过 0.5，积分停住。末行 Ip = 192732 A，DINA = 106283 A，Rmin = 4.404 m，Rmax = 6.731 m，kappa = 0.781，z_cur = −1.155 m。DINA 同一时刻是 R = 4.125–7.711 m，elong = 1.043，z_cur = −0.00075 m。四项时间平均相对误差：Ip 0.0241，Rmin 0.0184，Rmax 0.0070，kappa 0.0151。早停，没有跑满 1.5 s，没有进 3 s。

## 空的 pp 改成 1e-10 之后

图是 `dina-align-1p5-pp.png`，history 在 `runs/dina-align-1p5-pp/history.csv`。代码 `743d764`。1.206 s 的 Ip 相对 DINA 仍是 0.813，早停。末行与 `dina-align-1p5-ramp` 逐位相同：Ip = 192732 A，DINA = 106283 A，Rmin = 4.404 m，Rmax = 6.731 m，kappa = 0.781，z_cur = −1.155 m。四项时间平均相对误差仍是 Ip 0.0241，Rmin 0.0184，Rmax 0.0070，kappa 0.0151。图的 md5 与上一张相同。没有跑满 1.5 s。

## 圆盘不再把 pp 交给第一次自由边界之后

图是 `dina-align-1p5-pp0.png`，history 在 `runs/dina-align-1p5-pp0/history.csv`。代码 `42bddb8`。目标是 1.5 s。1.208 s 的 Ip 相对 DINA 是 0.522，超过 0.5，积分停住。末行 Ip = 53016 A，DINA = 110945 A，Rmin = 5.238 m，Rmax = 7.376 m，kappa = 2.895，z_cur = 0.563 m。DINA 同一时刻是 R = 4.125–7.734 m，elong = 1.046，z_cur = −0.00186 m。1.202 s CEDES 是 R = 4.669–7.457 m，kappa = 1.613，Ip = 101000 A；DINA 是 4.125–7.650 m，elong = 1.053，Ip = 101000 A。四项时间平均相对误差：Ip 0.0155，Rmin 0.0161，Rmax 0.0054，kappa 0.0500。早停，没有跑满 1.5 s，没有进 3 s。

# CEDES ITER 15 MA：已落地的 dina 路径、DINA 实际设置、下一步迭代流程

写给 Meng。分支 `cursor/cedes-iter-dina-align-21c9`，写这份文档时 HEAD 是 `65d4360`。DINA 一侧是只读的 `DINA-IMAS-standalone-workflow`：源码在 `src/scenario/`、`src/controllers/kmc/t15_2.c`、`python/core/`；对照运行是 `python/runs/d15ma_flattop660_vsg025_zhold_vs1_ipint/output/`，里面有 `evolution_summary.csv` 和 `evolution_history.json`，带打印的 DINA 日志在 `/tmp/dina-bvert-1204.log`。这份方案没有跑新的模拟，也没有改代码。

现状：从 t = 0 跑 1.5 s，在 1.222 s 早停，`|Ip−DINA Ip|/max(|DINA Ip|,1) = 0.503`。全窗口时间平均相对误差：Ip 0.0452，Rmin 3.0e-4，Rmax 3.42e-3，κ 4.69e-3。这些数字低，是因为 1.1–1.2 s 击穿段两边逐拍相同，把平均拉低了，所以不算通过。只看 1.202 s 之后：Ip 0.271，Rmin 0.0016，Rmax 0.0193，κ 0.0273。

---

## 一、dina 路径上已经落地的算法改动

只写 HEAD 仍在生效的改动。已撤回或被替换的试验单独列在第 4 节。

### 1. 击穿前真空（0–1.1 s）

| 改动 | 提交 | DINA 依据 | 还差在哪里 |
| --- | --- | --- | --- |
| 步长全程 `tay = 2` ms。 | `fe39f81` | `n_matlab_kav.f` 的 `tay = 2`；`next = 1`，不会触发 `tay×1.2`。 | 无 |
| 网格与盒子用 `tokamak_config.dat` 的 `area`：R 3–9 m，Z −6–6 m，65×129。 | `ba1f1db` | `parf2` 的 `NR = 65`、`NZ = 129`；`gridrange.flat`。 | 无 |
| 线圈方程走单匝：`M_ee`、`M_ey` 不再除以匝数，电阻和电压按 N 处理。 | `4f9cbdb`、`1180535`、`411e144` | `gen` 把 `pmj` 当 `a_gen`，不除 `turn.dat`；之前 CS1 会翻倍。 | 无 |
| 加入 `pfres.dat`，接在单匝电路上。 | `0be9a1f` | `gen` 在电感已经是安匝之后再加这个电阻；之前 PF1 是 10.00 MA·匝，正确值是 9.68。 | 无 |
| tcont2 之前线圈电压用 `Currcontr/ntur`，再加上 `volt.dat`。 | `341ef9d` | `t15_2.c` 开关 S77 在 2 s 前送 `Currcontr/ntur`；`Sum3` 在这块之外加上 `volt.dat`。 | 无 |
| 电源按 `2·Vcspf_up/Tu` 限速，从 0 起步。 | `6fb7343` | `t15_2.c` 的电压斜率限制。之前的指数滞后在跨 1.2 s 那一步把 CS1 电压累积得过大。 | 无 |
| 真空段与后面的二维步共用同一个电源对象；`gen` 第一次调用只记下电流就返回。 | `c22f6cc` 一组 | `gen.f` 里 `i_en.eq.1` 时 `t_gen = tcam/pf` 后直接 `return`。 | 无 |

### 2. 1.2 s 前的击穿圆盘（1.1–1.2 s）

| 改动 | 提交 | DINA 依据 | 还差在哪里 |
| --- | --- | --- | --- |
| 1.2 s 前每拍走 `ptoke0` 圆盘，交接不再调用静态平衡。 | `6edc487` | `n_matlab_kav.f` 在 `tt ≤ t_end = 1200` 时调用 `ptoke0`。 | 无 |
| 圆盘几何对上 evolution：中心 6.20 m，a = 0.56 m，κ = 1，写出的 R 是 5.64–6.76 m。 | `7b21b17` | `evolution_summary.csv` 中 1.200 s 的 `xleft = 5.64`、`xright = 6.76`、`elong = 1`。 | 无 |
| 击穿电流在步首查表：1.100 s 是 1 kA，每 2 ms 加 2 kA，1.202 s 写 101 kA。 | `c17120d`、`0f8ad7c` | evolution 逐拍；1.102 s 早停的原因就是查表时刻偏了一拍。 | 1.200 s 那一行 CEDES 是 101 kA，DINA csv 是 99 kA，差一拍记账。不影响早停。 |
| 圆盘不把 pp 交给第一次自由边界；新鲜启动的 pp、pff 是 `1e-10`。 | `743d764`、`42bddb8` | `ptoke0` 不用 `ppx`；`pp_calc` 写出的是下一拍的剖面。 | 无 |
| 3.5 s 前 Te 来自每拍三次 `en_01`，不跑一维 ENERGY；dina 路径不跑 Kadomtsev。 | `b1f7a72`、`a4ba8ea`、`8689cbd` | `equil` 里两处 `ENERGY` 被注释掉；`q_test` 未赋值，进不了 `zyb`。 | 无 |
| 1.1–1.2 s 的 Ip、Rmin、Rmax、κ 与 DINA 逐拍相同。 | — | — | 无。这段是全窗口平均误差偏低的来源。 |

### 3. 1.2 s 之后的自由边界（1.202 s 起）

按一拍内的调用顺序排列。

**交接那一拍（越过 t_end，写 1.202 s）**

| 改动 | 提交 | DINA 依据 | 还差在哪里 |
| --- | --- | --- | --- |
| 第一次 `ptoke1` 从 `ptoke0` 的总磁通起步：`psi = pspl + psext`，`psi_g = psi`，`omega = 1`。 | `21c2aa0` 一组 | `neq0_sep_lim_32.f` 中 ptoke0/ptoke1 交接。 | 无 |
| 越过 t_end 的这次调用做两次 `gen`。xright 取两次 gen 之间那次 `ptoke1` 的边界。 | `e49a0af`、`3162932` | `n_matlab_kav.f` 在跨 t_end 时依次做 `gen`、`time_gen`、`gen`。 | 1.204 s 的 hold 路径仍跨着 1.202 s 的两次 gen：CEDES 线圈 ΔI 合计 10465 A，udd 31.09，DINA 是 28.7。 |
| 第一次自由边界步（`i_en2 == 1`）不调用 `tpl_cal`，只留下 pll、fdd 给下一拍。 | `0097359`、`6aa9964` | `equil` 在 label 2000 之前返回。`map_ps` 还没跑，`DMN` 是 0。 | 无 |
| 第一次 tpl_cal 用的 fdd0 存的是 gen 之前的导体电流。 | `621e69e`、`5599de1` | `pl_integ` 在 gen 之前写下 fdd，`time_step` 把它拷成 fdd0。 | 无 |
| 1.202 s 这一拍末次贴在限制器上，Rmax = 7.834 m（`w_lim = 1`，`diverted = 0`）。 | — | — | DINA 这一拍 Rmax 是 7.650 m，CEDES 大 0.18 m。之前的冻结要求是 7.834 m 保持，所以这一项不在本轮对照范围里。 |

**平衡（ptoke1、Picard）**

| 改动 | 提交 | DINA 依据 | 还差在哪里 |
| --- | --- | --- | --- |
| label 2000 循环：`int_tok ≤ 3` 时强制再解，`errm > eps2` 时继续，最多 20 次；zvel 重试 `int_2000 < 15`；`brad`、`bvert` 每拍只乘一次 0.95。 | `c22f6cc`、`a050149` | `n_matlab_kav.f`。 | `|tpl−tpl_in|/tpl > 1e-3` 那一路重试没有保留，原因见第 4 节。 |
| Picard 用 `omega = 1` 整步替换 `pspl`（混合系数 1）。 | `028019e` | `psi_pl` 写入 `pspl(kk) = u(kk)`。 | 无 |
| 虚场在 `(rref, zref)` 用 boxd 做四次双三次导数；`separatrix1` 跳过首末两条射线，限制器接触点取 boxd 的值。 | `c9751a7` | `br_bz_rus_kav`、`separatrix1`。 | 无 |
| 磁轴由 spoint 从上一轴出发找，不出 eu = 160 cm。 | `d1f2967`、`29d099a`、`7219545` | `spoint`。 | 无 |
| 边界：从轴沿射线打到限制器取最短接触，`pbound = psep + e_sep·(pmag − psep)`，`e_sep = 5e-3`。积电流和报形状用同一条等磁通折线。 | `41351fb`、`bd2913c`、`da92e40` | `pom_lim`、`psi_b`、`bound_coor`、`fluxcont`、`pomin`。 | 1.206 s 起 CEDES 的 Rmax 比 DINA 小 0.1–0.3 m，κ 一路下降（1.222 s：0.994 对 1.070）。 |
| 电流放在 psi_tot（含虚场）上；j 在 psi_tot 上积分。 | `5e34296` | `cur_dens` 读的是加了虚场之后的 psi。 | 无 |
| `pspl` 存 Picard 数组，供下一拍和 `pl_integ` 使用，不用 total − ext。 | `1c0531b`、`c7c188f` | `pl_integ` 平均的是 `pspl`。 | 无 |

**剖面（cur_prof、pp_calc、TOKK）**

| 改动 | 提交 | DINA 依据 | 还差在哪里 |
| --- | --- | --- | --- |
| 第一次自由边界解和 1.202 s 交接用 `cur_prof`（kefit = 2）。 | `277d760` | 第一次求解时 DINA 仍是 kefit = 2 的剖面；pspl 峰在 6.47 m。 | 无 |
| `pp_calc` 在第一个自由边界循环返回之后装入；下一次 `ptoke1` 读 `pp_calc` 和 TOKK 写出的这一对剖面。 | `3b66333`、`7d56365` | `equil` 返回后才调用 pp_calc。 | 无 |
| `ppx_pffx`：边缘写 0，`corr2` 把外 1/5 斜坡拉到 0。`feet_p` 在 `sqrt(dm0)` 的中点上取原始 pp。 | `198dfb3`、`62614ca` | `ppx_pffx`、`ppx_pffx_corr2`、`feet_p`。 | 无 |
| pp 在 en_01 的 `(1−a²)` 剖面和均匀半径上查表。 | `ac905f2`、`e94f6eb` | `pp_calc` 按均匀径向索引除以 ψ；`en_01` 写 `te(a) = 1 + (1−a²)(te_a − 1)`，密度平坦。 | 无 |
| `pp_calc` 的壳从和磁轴连通的分界面按比例缩放：`xpl = um + a·(uk − um)`。 | `632d484` | `MIDC`。 | 无 |
| TOKK 网格改为 ONE2 的 50 个壳：`ha(2) = 0.0137012134`，`ai(2) = 0.00685061`。轴上 tok1 用活代码的二次导数 `dkof·(2·aak·ai + bbk)/s`，向外用 c20 增量。 | `2240b7c`、`7d1dae9`、`c909975` | `TOKK`、`ONE2`。 | 无 |
| al1 乘进本圈 pp、pff，再解一次。退出时 al1 ≈ 1，TOK = tpl；下一圈的 pp_calc 不再乘这个因子。 | `b39c61b` | 每次 `ptoke1` 都执行 `ppx *= al1`、`pffx *= al1`。1.204 s 那一拍最后一次乘的是 al1 = 1.000091，tpl = 106.180 kA，TOK = 106.170 kA（日志）。 | 磁通没有因此改变：第二次求解的右端已经是缩放过的剖面。 |

**0D（en_01、体积、密度、qlos）**

| 改动 | 提交 | DINA 依据 | 还差在哪里 |
| --- | --- | --- | --- |
| `en_01` 每拍三次；`into_imp_kav` 抬高轴值，直到启动体积上 `(1−a²)` 的平均等于 0D 温度。 | `ef34bee` | `into_imp_kav`。 | 无 |
| 粒子步按打印出的 `k_dm0 = 0`：`g_v = 0`，从 `n0 = 4.8·p` 起步。 | `1521464` | `en_01_c` 打印的参数。 | 无 |
| 等磁通折线离开 eu 的那一拍不调用 en_01，`V_p = V_p0`；下一拍对 a 滤波，并把 n_d 按 `V_p0/V_p` 稀释。 | `ee7cb5b` | `en_01` 的调用条件。 | 无 |
| `qlos_imp = sel(1)·0.1 + sel(2)·0.1`。`sel` 取 `en_loss_zog` 对 kin_imp 各电荷态的辐射，按 `gamma_z·den_e` 缩放。 | `84bfcf4` | `en_01_c`、`get_data_in_time`（`add.f`）。 | 无 |

**电路、磁通差与 tpl**

| 改动 | 提交 | DINA 依据 | 还差在哪里 |
| --- | --- | --- | --- |
| pll、fdd 都用 boxda 取样，从第二个边界点起平均：`pll = 2π·mean(pspl)/tpl`，`fdd = 2π·mean(psext)`。 | `97bf902`、`a763e64` | `pl_integ`。 | **见第三部分。CEDES 的 pll 在 1.204→1.220 s 从 1024 升到 1118，DINA 同一段从 1084 降到 993。** |
| `udd = −(fdd − fdd0)/(tay·100)`，fdd 与 fdd0 在本拍同一条边界上相减。fdd 用 gen 之后的电流，fdd0 用 gen 之前的电流。 | `20e4ec3`，`8fb6dd4` 撤回后保留 | `tpl_cal`；与上一拍平均的那一行被注释掉。 | 65d4360 之后 udd 在 15–29，DINA 在 22–28，量级已经接近。 |
| `tpl_tor` 取 DIFMF_1 的 WDM/GK 边缘值：`tpl_tor = −coef·c2(n)·psi(n)`。dm0 和 WDM 一起保存。 | `8e66867`、`d8714a1` | `tpl_cal` 调用 DIFMF_1；`PROGP` 同时返回 DM 和 WDM。 | 1.206 s 起 tpl_tor 一路下降（91 → 70.5 kA），DINA 一路上升（106 → 142 kA）。 |
| 容器电流由净等离子体电流驱动：dIy 是新电流乘以上一拍的分布。 | `63ac773` | `gen` 里的 `psp − psp0`。DINA 每步容器变化只有几 kA。 | 无 |
| 1.202 s 之后，容器电流更新里的等离子体项反号，线圈电流保持原解。 | `65d4360` | 1.206 s 在 DINA 边界上把 DINA 两个快照的电流相减：容器磁通差 −3249，线圈 −1844。 | 1.206 s CEDES 容器磁通差是 −1916，DINA 是 −3249。DINA 的 fdd 一侧 Ip 是 106283 A，fdd0 一侧是 101000 A；CEDES 两侧都是 97884 A。这一项是否按符号翻转处理，还没有在 gen 的方程层面讲清楚，见第 4 节。 |

### 4. 撤回或被替换的试验（不要重做）

| 试验 | 提交 | 撤回原因 |
| --- | --- | --- |
| 1.202 s 之后的分界面改发布在“导体 + 等离子体”磁通上（不含虚场）；参考椭圆放在虚场等值线上。 | `a04a8be`、`f73bae3`，由 `257b686`、`aaf3e8c` 撤回 | 发布的线和下一拍 psep 读的线不是同一条，1.220 s 柱子离开限制器。 |
| pp_calc 的电流放在裸磁通上。 | `0b51417`，由 `5e34296` 恢复 | DINA 的 `cur_dens` 读的是加虚场之后的 psi。 |
| qlos_imp 写成 0。 | `985615f`，被 `84bfcf4` 替换 | `en_01_c` 里 `sel` 由 `en_loss_zog` 填写，不是空的。 |
| tok1 在中点半径上微分；轴上一格用 `dkof·c20/(0.5·s·ha)`。 | `ccb2d58`、`71948a2`，被 `7d1dae9` 替换 | `0.5·s·ha = s·ai`，用它除只得到导数的一半。 |
| udd 由新磁通在上一拍折线上重采样得到。 | `d9a8d8e` 之前的做法 | 1.208 s 的 udd 掉到 1.6，DINA 约 23。 |
| fdd0 用上一拍存下的 fdd（不同边界）。 | `8fb6dd4`，由 `7c61b72` 撤回 | 1.206 s udd = 10.3，1.214 s udd = −36.7，DINA 是 +22.3。边界一移动就写进 udd。 |
| al1 只乘本圈公布的电流；报告里的 TOK 写成 `tok_raw·al1`。 | `7c61b72`，被 `b39c61b` 替换 | 只改了公布值，曲线和 `2240b7c` 完全相同；内部剖面仍积到约 165 kA。 |
| err_tpl 重试（`|tpl−tpl_in|/tpl > 1e-3` 回到 label 2000）。 | `46a3996`，在 `97bf902` 中去掉 | 拍内 fdd0 不变，边界移动全部写进 udd，1.204 s udd 到 69，DINA 是 28.7。 |
| 容器电流增量在整个运行里反号（未提交）。 | — | 1.202 s 的 Rmax 变成 6.623 m，1.206 s Ip = −20.8 kA。 |
| 容器方程里等离子体耦合在整个运行里反号（未提交）。 | — | 1.202 s 离开限制器，Rmax 7.746 m；1.224 s 早停。 |
| 3 s 的 `col` 和 `own` 两次运行四项平均 < 0.05。 | `d79df29`、`4ae6db0` | 当时 Ip 被 `scr_data` 约束，跟着参考走（最大相对误差 0.012），不是 tpl_cal 算出来的。从 `0323a2f` 起 Ip 才由 tpl_cal 给出。**Ip 被外部约束时，四项平均通过不说明任何问题。** |
| 1.2 s 前分界面链条的十几轮补丁（壁外交点、缺口插值、开链补点、134 个角度、psep 取射线极小或候选最小等）。 | `14365b5` … `70c84a7` | 每一轮都只修一个形状症状，早停时刻在 1.204 s 到 1.236 s 之间来回。后来由 `41351fb` 把 ptoke1 平衡和 LCFS 整体按 DINA 重写，才结束这一串。**这是“改一行、测一次”最明显的反例。** |

---

## 二、DINA 跑 ITER 15 MA 时实际起作用的设置

只写源码或这次运行日志里能对上的项。

**网格与步长。** `parf2`：NR = 65，NZ = 129；R 3–9 m，Z −6–6 m，dx = dy = 9.375 cm。`tay = 2` ms，`next = 1`。`tt ≤ 3500` ms 走 `equil`（`n_matlab_kav.f`），之后走 `equil2`（`n_matlab_kav2.f`）。

**阶段边界。**
- 0–1.1 s 是真空：只有 `gen`，电压来自控制器 `vchopper`。`gen` 第一次调用只记下电流就返回。
- 1.1–1.2 s 是击穿圆盘 `ptoke0`：tpl 从 1 kA 起每 2 ms 加 2 kA，几何 R = 5.64–6.76 m，κ = 1。
- 越过 `t_end = 1200` 那次调用：`gen`、`ptoke1`、`gen`。这一拍 `i_en2 == 1`，在 label 2000 前返回，不调用 tpl_cal。
- 1.204 s 起：完整的 label 2000 循环加 tpl_cal。
- csv 里的 Ip：1.202 s 101.0 kA，1.204 s 101.0，1.206 s 106.3，1.208 s 110.9，1.210 s 115.5，1.222 s 141.9 kA。

**Picard。** 3.5 s 前 `omega = 1`，之后 0.33。label 2000 内 `ptoke1` 加 `gen` 至少 4 次（`int_tok ≤ 3`），`errm > eps2` 时继续，最多 20 次。`|Δż|/(|ż|+0.1) > 0.05` 且 `int_2000 < 15` 时重试；`|tpl − tpl_in|/tpl > 1e-3` 且 `int_2000 < 10` 时也重试。`brad`、`bvert` 每拍乘 0.95。虚场在 `(rref, zref)`，spoint 不出 eu = 160 cm，`e_sep = 5e-3`。

**cur_prof 与 pp_calc 的切换。** 第一次自由边界解（含 1.202 s 交接）用 kefit = 2 的 `cur_prof`，pspl 峰在 6.47 m。第一个循环返回后才调用 `pp_calc`，下一次 `ptoke1` 起读 pp_calc 和 TOKK 的这对剖面，再经过 `ppx_pffx`、`ppx_pffx_corr2`。每次 `ptoke1`：`cur_dens`，`psi_pl(al1, f)`，`ppx *= al1`，`pffx *= al1`；`al1 = tpl/TOK`，`TOK = Σf·COEF·dx·dy`，`COEF = 10/(4π)`。TOKK 用 ONE2 的 50 个壳。

**en_01。** 3.5 s 前每拍三次，ENERGY 两处被注释掉。`into_imp_kav` 把轴温抬到体平均等于 0D 温度。剖面 `te(a) = 1 + (1−a²)(te_a − 1)`，密度平坦。

**体积与密度。** 不调用 en_01 的那一拍 `V_p = V_p0`；下一拍对 a 滤波，并把 n_d 按 `V_p0/V_p` 稀释。`k_dm0 = 0`，`g_v = 0`，从 `n0 = 4.8·p` 起步。`n_dd_read` 里 `n_d = n_d·0.1`（10^20 单位）。`kcchp = 1`，所以 `TP`、`OITER`、`FITER` 不执行。

**qlos。** `qlos_imp = sel(1)·0.1 + sel(2)·0.1`，`sel` 来自 `en_loss_zog`。`p_loss_c` 先写 3.2708，再由 `get_data_in_time`（`add.f` 第 816 行）换成 `qlos_imp`。3.5 s 前只有 `gamma_z2`（Z = 74）这一种杂质。

**容器电流。** `gen.f`：
- 矩阵：`a_gen = [pmj, pfc; pfcᵀ, pfind]`。
- 右端：`fu = a_gen·t_gen0 − beta·(psp_gen − psp_gen0)`，`beta = 1`；PF 行再加 `vchopper·100·tay`。
- 求解：`t_gen = a1_gen·fu`；`tcam = t_gen(1:ncam)`，`pf = t_gen(ncam+1:)`；ncam = 102。
- 1.204 → 1.206 两个快照：`tokc` 从 1,460,022 A 变为 1,454,242 A（Δ = −5781 A）；Ip 从 101000 A 变为 106283 A。

**tpl 与 udd。**
- `pl_integ`：`pll = 2π·mean(pspl)/tpl`，`fdd = 2π·mean(psext)`，`psext = PF·FLUXARR + tcam·vesarr`，用 boxda 从第二个边界点起取样。
- `tpl_cal`：`udd = −(fdd − fdd0)/(tay·100)`，与上一拍平均的那一行被注释掉。`tpl_tor` 来自 DIFMF_1 的 WDM/GK 边缘值。
- `time_step`：`pll0 = pll`，`tpl0 = tpl`，`fdd0 = fdd`。
- csv udd：1.204 s 28.705，1.206 s 27.862，1.208 s 23.30，之后缓慢降到 1.222 s 的 21.75。
- 日志里每拍末次 pll：1.202 s 1084.2，1.204 s 1067.1，1.206 s 1055.3，1.208 s 1044.5，1.212 s 1023.6，1.222 s 986.0。日志里还打印了 `udd_pf`、`udd_pl`、`udd_dif`、`udd_ps`、`u_ax`、`tpl tpl_tor`，可以直接拿来逐项对照。

**控制器电压。** `t15_2.c` 的 v8：
- tcont2 = 2 s 之前形状输入为 0，S77 送 `Currcontr/ntur`，`Sum3` 加 `volt.dat`。
- 垂直通道在 3.5 s 前关闭。
- Ip 积分器只在 X 点切换之后工作。
- 电压按 `2·Vcspf_up/Tu` 限速，并夹在 `±Vcspf_up` 之内。

所以在 1.1–1.25 s 这一段，起作用的只有 Currcontr、`volt.dat` 和限速。

---

## 三、下一步工作流程

### 3.1 目标与通过条件（不放宽）

- 从 t = 0 跑满 1.5 s，没有一步满足 `|Ip − DINA Ip|/max(|DINA Ip|, 1) > 0.5`。
- Ip、Rmin、Rmax、κ 相对 DINA 的时间平均相对误差都小于 0.05。DINA 插到 CEDES 的时间点上，用梯形积分；Ip 的下限是 1 A，几何量的下限是 1e-6。
- **另加一条：只在 1.202 s 之后的窗口里，同样四项也都小于 0.05。** 这样击穿段就不能把平均拉低。
- 1.5 s 通过之后，同一提交原样重跑一次，history 逐位相同，然后才跑 3 s。3 s 用同样的四条标准。

### 3.2 为什么要换做法

1.20 s 之后已经来回改了二十多轮，早停时刻一直停在 1.206–1.236 s。每一轮只看一行，但一拍里的四类量是耦合在一起的：
- 电路决定 fdd；
- fdd 与 pll 一起决定 tpl_tor；
- tpl_tor 决定下一拍的 al1 和剖面；
- 剖面决定边界和 pll。

只对齐其中一项，误差就转移到下一项。65d4360 就是例子：udd 已经和 DINA 同量级，Ip 照样下降，因为 pll 的趋势是反的。

### 3.3 每一轮的固定流程

**第 0 步：逐拍预算表（只做一次，以后每轮复用）。**

写一个只读脚本，对 1.202–1.240 s 的每一拍输出一张两侧并排的表。所有量都取自已有输出：
- DINA：`/tmp/dina-bvert-1204.log` 里 tpl_cal 和 pl_integ 的打印、`evolution_summary.csv`、`evolution_history.json` 的线圈和容器电流。
- CEDES：tpl-terms 打印、history、`zerod.json`。

这一步不跑 DINA，也不改 DINA。表分四组，每组的列固定：

| 组 | 每拍要并排的量 |
| --- | --- |
| A 电路 | 11 路线圈 ΔI；容器 Δtokc；gen 用的 Ip 和 ΔIp；CS1 电压 |
| B 磁通差 | fdd、fdd0；线圈与容器分开的磁通差；pll、pll0；`pll·tpl` 与 `pll0·tpl0`；udd；`udd_pl`、`udd_dif`、`udd_ps`；tpl_tor |
| C 平衡形状 | Rmin、Rmax、κ；轴 R、Z；psep、pbound；接触点；al1、TOK |
| D 0D 剖面 | te0、te_a、ne、V_p、a；pp 轴值；qlos_imp；`n_d·V_p0/V_p` |

**第 1 步：一轮只动一组，但四组每轮都要对照。**

顺序固定为 B → A → D → C。在 B 组里，tpl_tor 由 pll、pll0、udd 和电阻项共同给出。不先把 B 组的 tpl_tor 预算对齐，改其他组没有可比的基准。

**第 2 步：从“差在哪个量”定位到“该看哪个子程序”。**

从差异最早出现的那一拍、最上游的那个量开始，按下表找到 DINA 里给这个变量赋值的那一行，再对照 CEDES 中对应的那一处：

| 最先出现差异的量 | 对应的 DINA 子程序 | 对应的 CEDES 位置 |
| --- | --- | --- |
| 线圈 ΔI | `gen` 的 PF 行、`t15_2` S77/Sum3、`pfres` | `_voltage_currents` 的线圈行、电源 |
| 容器 Δtokc | `gen` 的 `pfc`、`pmj` 块和 `psp − psp0` | `_voltage_currents` 的被动行、`dIy` |
| fdd 或 fdd0 | `pl_integ` 的 psext 和 boxda | `fdd_of_boundary` 以及所用电流的时序 |
| pll 或 pll0 | `pl_integ` 的 pspl，`psi_pl`，`ptoke1` 的边界 | `pll_of_boundary`、Picard 的 pspl、折线 |
| tpl_tor | `tpl_cal` 和 `DIFMF_1`（WDM/GK、c2） | `evolve_dina` 的 DIFMF_1 部分 |
| al1、TOK | `cur_dens`、`TOKK`、`ppx_pffx` | `picard`、`equilibrium_si` |
| Rmax、κ | `pom_lim`、`separatrix1`、`spoint`、`br_bz_rus_kav` | `plasma_boundary`、`hold_axis` |
| te0、V_p、n_d | `en_01_c`、`into_imp_kav`、`pp_calc` | `step_zerod_dina`、`_en01_pressure_profiles` |

**判定规则：**
- 一处改动必须能引用 DINA 的文件和行号，以及被赋值的变量名。
- 改的必须是 CEDES 里与之对应的算式或调用时序，不是系数。
- 如果 DINA 那一行与 CEDES 已经一致，就沿数据流往上游退一个量，不在这一行上调数值。
- 两侧算式一致而数值不同时，先查输入（时序、单位、取样的边界），不改算式。

**第 3 步：防止只改公布值。** 每处改动提交之前先检查：
- 下一拍读入的状态量（`state.dina_*`、`state.I_e`、`state.psi_pl`、`state.ip`）至少有一个变了。只影响 history、日志或报告字段的改动不收。
- 同一拍里被改动的量，必须在本拍的物理链上被下游读到。例如 al1 必须改变剖面并重新求解，不能只乘到公布的 j 上（`7c61b72` 就是反例）。
- 预算表里目标那一列和下游列都要动。只有目标列动、下游完全不动，说明改的只是出口，按无效处理。

**第 4 步：什么时候撤回。** 满足任一条，就当天撤回，并写进第一部分第 4 节的撤回表：
- 目标量向 DINA 移动的距离不到原差距的一半；
- 已经对齐的量（第一部分里“还差在哪里”写“无”的那些，加上 1.202 s Rmax 7.834 m、1.1–1.2 s 逐拍相同）退化超过各自的门限；
- 早停时刻提前；
- 改动需要只在某一个时间点生效的开关，又说不出 DINA 里对应的阶段条件。

### 3.4 第一轮：B 组的 tpl 预算

**现有测量（65d4360，不需要重跑就能看到）：**

| t (s) | CEDES pll | DINA pll | CEDES tpl_tor (kA) | DINA Ip (kA) | CEDES udd | DINA udd |
| --- | --- | --- | --- | --- | --- | --- |
| 1.204 | 1024.0 | 1067.1 | 97.9 | 101.0 | 31.1 | 28.7 |
| 1.206 | 1052.0 | 1055.3 | 91.1 | 106.3 | 18.8 | 27.9 |
| 1.208 | 1059.1 | 1044.5 | 88.2 | 110.9 | 29.2 | 23.3 |
| 1.212 | 1081.0 | 1023.6 | 80.8 | 120.1 | 22.5 | 22.7 |
| 1.220 | 1118.0 | 992.7 | 70.5 | 137.7 | 16.2 | 21.9 |

CEDES 的 `pll·tpl` 在 1.204→1.206 s 一拍里下降约 4400（100230 → 95806）。DINA 日志在 1.204 s 那一拍的重试中，这个乘积几乎不变（109504 → 109326）。udd 已经接近，差异集中在等离子体一侧：pll 的趋势相反，`pll·tpl` 不守恒。

**第一轮要对照的量。** 1.204–1.214 s 每拍：
1. pll、pll0、`pll·tpl`；
2. pspl 在边界上的平均值本身（`fpl`，日志里有）；
3. 边界点数和首点位置；
4. tpl_cal 各项：udd、`udd_pl`、`udd_dif`、`udd_ps`、`u_ax`，以及 DIFMF_1 的 c2(n)、psi(n)；
5. tpl_tor。

A、C、D 三组同时列出，只看不改。

**第一轮怎样定位：**
- `fpl` 先分开，就是 pspl 的问题。去查 `psi_pl`、Picard 存的数组和 `pl_integ` 的取样，不去动 tpl_cal。
- `fpl` 一致而 tpl_tor 分开，就查 `DIFMF_1` 的 c2 和 WDM/GK，以及 DMN 和 dm0 的来源。
- 两者都一致，tpl_tor 仍然不同，就回到 udd 和电阻项。

**第一轮通过标准（1.204–1.214 s 每拍都要满足）：**
- pll 相对 DINA 不超过 3%，而且逐拍变化同号（DINA 是下降）；
- `pll·tpl` 一拍内的变化与 DINA 相差不超过 1%；
- tpl_tor 相对 DINA 下一拍的 Ip 不超过 5%；
- udd 相对 DINA 不超过 25%；
- 1.202 s Rmax = 7.834 m，`w_lim = 1`；1.1–1.2 s 逐拍不变。

满足之后才进入 A 组：把容器 Δtokc 的大小（−1916 对 −3249）和 gen 用的 ΔIp 放进同一张表。在 A 组，按 `gen.f` 的 `fu` 与 `a_gen` 逐项核对，不再沿用 65d4360 那种按符号翻转的处理。

### 3.5 运行纪律

- 每次运行都从 t = 0 起，跑到早停或 1.5 s。单次约 1–2 分钟。
- 每一轮先离线填好预算表，确定只改哪一处，然后跑一次、填表、按第 4 步决定保留还是撤回。同一轮里不连续叠加改动。
- 每次提交写清：改了哪个状态量、对应 DINA 的文件、行号和变量，预算表里哪几列移动了多少。
- 不改 DINA Fortran，不把 DINA 推到 codeup，不改 EXL yaml，不改 3.5 s 之后的 ENERGY。

### 3.6 进入 3 s 的条件

以下全部满足才跑 3 s：
1. 1.5 s 跑满，任何一拍的 Ip 相对误差都不超过 0.5；
2. 全窗口和 1.202 s 之后窗口的四项时间平均相对误差都小于 0.05；
3. 1.202–1.5 s 的预算表里，pll 与 DINA 同向，tpl_tor 与 DINA 的 Ip 相差不超过 5%；
4. 同一提交重跑一次，history 逐位相同。

3 s 用同样的四项标准，外加一项：1.5–3 s 窗口单独计算的平均也要小于 0.05。

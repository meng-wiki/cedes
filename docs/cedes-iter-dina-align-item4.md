# 第 4 项：平衡按 ptoke 原式

写给 Meng。任务 CD-158。只改了 ITER 的 `ramp_model: dina` 路径。EXL 的 Newton 没有动。没有改 DINA，没有开 PR，没有改控制器。`pll` 仍按第 3 项标明未搬，这里没有猜互感。

## 网格

`src/include/parf2` 写着 `PARAMETER (NZ=129, NR=65)`。15MA 的 `neq0_sep_lim_32.f` 和 `n_matlab_kav.f` 都包含这份头文件。`imas/test_flat/parf2.inc` 的 90×90 是另一套，没有用。这次算例的数据文件里没有另一组 `nr, nz`。

配置里原来的 `nR: 65`、`nZ: 129` 就是这两个整数。对齐改的是求解器：dina 步进如果网格不是 65×129，直接报错，不再拿别的网格假装已经对齐。盒子的 R、Z 范围仍用 ITER 表上已有的范围。

## 差分

`psi_pl` 把内部右端写成 `sib = 0.5 * work * dz**2`，`work = -f * al1 * R`，边界是 Dirichlet。`bunema.f` 的径向系数是 `1 - dr/(2R)`。Python 解的是这个五点方程，不走 CEDES 的 Lackner 分解，也不把 `μ0` 写进这个方程。

`f` 来自 `cur_den_p`（`i_old = 0`）：`f = -pp * R / rs0 - 0.5 * pff * rs0 / R`。`al1 = tpl / TOK`，`TOK = sum(f) * COEF * dx * dy`，`COEF = 10/(4π)`。

## 系数

`pp` 用 `pp_calc` 的原式：`p = (te0 + tq0) * pne * 200e-6`，再除以 `ha * psi` 并乘 `2π rs0`。`200e-6` 没有另换一套 SI。`te0`、`tq0` 就是这条路径已经送进 `DIFMF_3` 的温度。`pne = ne / 1e19`，因为 `eni_imp_H.f` 里写了 `pne * 1e19`。一维 `psi` 用 `write_eqdsk_scen_tok.f` 的 `2π (psval(i) - psval(i-1)) / ha(i)`。

`pff` 用 `diter_1.f` 里 `TOKK` 的那一行：`DKOF = 10/(4π)`，`c20(1) = 0`，`c20 = -c2 * psi`，二次插值得到 `tok1`，然后

`PFF = -2 s / (c3 * 2π rs0) * (tok1/DKOF + PP * VI / (rs0 * s))`。

和 CEDES 交接时只用源码自己写过的因子：`write_eqdsk_scen_tok.f` 的 `psi_g * 1e-5` 和 `r * 1e-2`，电流用 kA（`tpl = Ip / 1e3`）。

右端用上一拍存下来的 `pp, pff`。Picard 内部的 `al1` 只缩放这一拍的工作副本，下一拍仍由压力和 `TOKK` 重算。

## 时间分段

修正：`t_end = 1200` ms 不是 `equil` / `equil2` 的分界。它只在 `equil` 内部把 `ptoke0` 换成 `ptoke1`。`a_dina.f` 在 `tt ≤ tt_kavin`（这次是 3500 ms）调用 `equil`，`omega = 1`；`tt > 3500` ms 才调用 `equil2`，`omega = 0.33`。

1.2 s 前：`ptoke0` 圆盘，`omega = 1`。`n_matlab_kav.f` 里 `r0 = 588` cm，`z0 = 0`，`eu = 160` cm。边界是 `pspl = tpl * fp(r0, x, z0, y) / (2π)`，`fp` 是 `green_imas.f` 里的那个函数。

1.2 s 到 3.5 s：自由边界 Picard，`omega` 仍是 1。虚场从 1.2 s 钉上。

3.5 s 之后：同一套自由边界 Picard，`omega = 0.33`。混合写在总场上：`psi = omega * (pspl + psext) + (1 - omega) * psi_g`。解完后 `pspl = 0.5 * (旧 + 新)`，这是 `ptoke1` 末尾那一行。收敛判据是 `errm`，`eps2 = 1e-5`。

1.2 s 以后 `kzref = krref = 1`。虚场加在 `ψ` 上：

`psi += brad * (y - zref) + bvert * x * x / (2 * rref)`。

过边界时 `rref = rmag`，`zref = zmag`。接着 `br_bz_rus_kav` 做 4 次：`brad_p = -dψ/dz`，`bvert_p = -dψ/dr`，累加后再加同一形式的增量。`next_in = 2`，所以 `ntay >= 3` 时 `brad`、`bvert` 先乘 0.95。这不是限制器 mask pin，pin 没有拿来当这条边界。

线圈的外部磁通仍用现有格林函数，加在 `psext` 上。未知线圈电流沿用状态里已有的值，没有另写一套控制。

## 文件

`cedes/equilibrium/dina_picard.py`，`cedes/coupling/step.py` 只在 dina 路径调用它。dina 这一步只做一次 Picard，整场提交；`omega` 已经是欠松弛。测试在 `tests/test_dina_picard.py`。

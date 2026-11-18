# 第 3 项：电流扩散按 DIFMF_3 原式

写给 Meng。任务 CD-158。电导率没有换成 SI，也没有改用 `eni_ae` 的 Sauter/Spitzer。

`sig_coef = 1.2 * 2/9 * 1e-7` 写在 `cedes/cde/difmf3.py`。`tay_s = tay * 1e-3`、`dh1`、`dh2`、三对角、轴条件、`fi_dot`、`kbu = 0` 都按 `ddunew0.f` 的 `DIFMF_3_c` 和 `progonu.f` 的 `progb`。长度、磁通、时间用这段 Fortran 自己的量：`dm0 = 2π psval` 来自 `map.f`，`tpl` 用 kA（`diter_1.f` 把这条电流印成 kA）。函数注释里写明这些单位来自 DIFMF_3，不是新推的 SI。

`sigk` 用 `eni_imp_H.f` 里的新经典因子，`qlog = 16` 是该处把库仑对数盖掉的那一行。`|sigk| ≤ 1e-3` 时改成 `1/Zeff`，这是 `DIFMF_3` 自己的回退。

`aj0 = aj0_ech + aj_cd` 留在右端。`aj0_ech` 只在 `dina_add.f` 的 `ip_ech_c` 里赋值，15MA 的 `equil` 不调用 `ip_ech`。`aj_cd` 在 `src` 里没有赋值。扩散函数不把它们写成 0。状态上还没有这两条数组时，步进送进去的是未写入的 common 对应的空数组；一旦状态上有值，原样转发。`ntay > 1` 时 `kuv = 1`，这两项进 `aj0_help`；`ntay ≤ 1` 时 `kuv = 0`，数组仍先相加再被这个系数挡住。

自举：`kbu` 在源码里先置 1 再写成 0。三条 ITER 配置的 `cde.bootstrap` 改为 `false`。dina 路径上 CEDES 的 bootstrap 也不再加。

`pll` 的电路边界公式在函数里。`pll` 来自 `pll_new` / `flux_pl`，这一项没有把那套互感积分搬进来。调用时如果没有 `pll`，边缘用 `ntay ≤ next` 那一支，也就是边缘电流等于 `tpl`。`next` 在 15MA 上保持 1，所以源码平顶走的是 `pll` 那一支；这一点还没有对齐。

EXL 的 `linear_response` 没有改。

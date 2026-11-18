# 对齐：密度

只改 `ramp_model: dina`。`kcchp = 1` 时 `dens_prog_dt` 把氘、氚剖面的体平均拉到程序值，然后 `pne = pd0 + pt0`。

`pd0_p` 来自 `n_d.dat`（`n_dd_read`，乘 0.1 之前的那个值）。`pt0_p` 来自 `dens.dat`（`den_read_t`）。两张表都在 `machines/iter/15MA_40ka/dina_data.dat`，时间乘 1000 后按毫秒插值。`pp_t <= 1e-8` 时氚的因子是 0。

这一步的能量方程先用缩放后的密度。

## 还没改的两处

`en_01` 是 `break_new.f` 里的零维击穿。15MA 的 `n_matlab_kav.f` 把 `ENERGY` 注释掉之后调用它。这个子程序还没读完，所以没有接到路径上，也没有用它替换上一提交的一维 `ENERGY`。

`zyb` 是 Kadomtsev 混合。`n_matlab_kav.f` 在 `q(2) <= q_test` 且 `ntay >= 5` 时调用，但这个文件没有给 `q_test` 赋值。正的 q 不会进 `zyb`。yaml 里的 `sawtooth.mode: kadomtsev` 这次没有改。

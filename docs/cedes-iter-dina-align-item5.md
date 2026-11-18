# 对齐：一维能量

只改 `ramp_model: dina`。平衡仍用上一步的温度。这一步在平衡之后解 `ENERGY`（`zu0_w.f`），再做 `DIFMF_3`。新的 Te、Ti 留给下一步。EXL-50U 的能量方程不动。

## 右端

`QDH(I) = QDG(I)`。`eni_imp_H.f` 里除以 `T**1.5/sigk` 的那一行是注释。`QDG` 用 `diter_1.f` 的 `TOKK`：

`QDG = (1e-6 * PNOR) * (tok1 * 1e3) * |volt| * s / (2π vi)`，`PNOR = 6.25e8`，然后再取绝对值。

`QTOR = 1e-3 * PG**2 * sqrt(|TGE|) * ZEFF**2`。

交换项 `DEL = 700 * PG**2 * ZEFF**2 / POT / |TGE|**1.5`，`DEL(1) = 0`。它加在 `PROGPM` 的对角块上，反对角是 `-DEL`。

`QE0 = ndh*QDH - QTOR + QpE*nij + QAE*nal + QDE0*ndop - qce`，然后减去 `q_imp` 和 `p_loss` 的 `qpr`。这次 `ndh = nal = ndop = 1`。`n_matlab_kav.f` 没有给 `nij` 赋值，束项乘上的是 0。`q_imp` 来自 `zrad`，这一步没有杂质辐射表，所以这一项是 0。

`QQ0 = QpQ*nij + QAQ*nal + QDQ0*ndop`。

`qce`、`QAE`/`QAQ`、`QDE0` 按 `ENIT` 里的式子。`emoe = 0.2 * PNOR`，`emoq = 0`。`tt_h` 在这个驱动里没有赋值，比较用 0，所以加热形状是 `(1 - ai**1.5)**2`。`p_loss` 用 `p_loss_c` 里写下的那张表（3.2708，到 3.5 s），15MA 的数据文件没有另给一张。

## 导热和求解

`key_t11 = 1`，`k_Bohm = 1`（`dina_data.dat` 里 Bohm/gyroBohm 那一行）。T-11 的 `DXE` 会被 Bohm 覆盖：`DXE = 10 * he_bgb * GRA2`，`DXQ = 10 * xi_bgb * GRA2 + DXQ`。`he`、`xi` 按 `Bohm_gyroBohm_L.f`，包括 `flux = dfmax * 1e-5`、`btor = 0.1 * bt`、边界从厘米换成米，以及 `+ 1e-5`。`bt0 = 53`。粒子的新经典离子导热留在 `DXQ` 的被加项里；这一步密度还没重写，那一项先是 0。

`kcchp = 1`，不调用 `TP`。

`PROGPM` 按 `progonu.f`。`ll = 1`，所以不改边缘温度。`T < 2` 的地方抬到 2。相对变化小于 `eps1 = 1e-3` 就停，超过 200 次也停。

`GGEN`、`TEN`、`TQN` 用上一步结束时的值。`volt` 用 `DIFMF_3` 在 `ajf = 0` 时化简后的式子：`volt = -(dm0 - dmn) / (100 * tay)`。`dm0 = 2π * ψ_SI / 1e-5`。长度进 `MIDC` 时用厘米。

控制器、`ENERGY_corr`、`pll` 都不在这里。

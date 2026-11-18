# 剩余对齐方案

写给 Meng。任务 CD-158。分支 `cursor/cedes-iter-dina-align-21c9`。只排对照文档里还没对齐、并且这棵树的源码里找得到的项。

不做：燃尽后的爬降，`ENERGY_corr` / `dens_corr` / `ajb_corr`，EXL 默认路径，DINA 源码。不另推 SI。一项一提交，不开 PR。

DINA 树是 `DINA-IMAS-standalone-workflow`。15MA 在 3.5 s 前走 `equil`（`n_matlab_kav.f`），之后走 `equil2`（`n_matlab_kav2.f`）。

## 1. bsq / fasp

`diter_1.f` 第 232–330 行。`M1 = M-1`，极向 `J = 2 .. M1`。`b0 = f(2)*rs0/um`。`BP_j = -sqrt(G22)/(2π GG) * psi(i) * ha(i)`，`GG = UC*DS`。`bsq` 和 `bsqi` 对 `DS*UC` 累加后除以 `VI`，`bsqi` 再取倒数。`fasp = 0.5/sqrt(epi)*(bsq-bsqi)`。

不用 `GRA1` 的一点比值。

CEDES：`cedes/transport/dina_energy.py` 的 `bsq_fasp`，`neo_ion_dxq` 改为吃这两个数组。测试 `tests/test_dina_zyb_volt.py`。

这一项的工作区改动先按 Meng 的要求提交，不丢掉。式子就是上面这几行。

## 2. OITER / FITER

`zu0_w.f` 第 86–87 行在 `TP_c` 里调用。第 344 行只有 `kcchp == 0` 才 `CALL TP`。

`n_matlab_kav.f` 第 2597 行把 `kcchp` 写成 1。这一版 `imas/eq_test/for002_kav` 三处 `kcchp` 都是 1（第 34、116、198 行）。`equil2` 在 `kcchp == 1` 时走 `dens_prog_dt`，不走 `TP`。

15MA 实际不调用 `OITER` / `FITER`。式子留在这里，不改代码：

- `OITER`：`DIF(I) = xii(i)`。`DIF = 4*gra2` 那几行是注释。
- `FITER`：`VD(I) = -ALP1*DIF(i)/(GRA2(I)*EU)*AI(I)*GRA1(I)*KPIN`，`I` 从 3 到 N。

不改代码。

## 3. p_loss

`eni_imp_H.f` 的 `p_loss_c` 第 1321–1323 行先写下 3.2708。第 1343–1348 行调用 `get_data_in_time`，把前三个表点改成返回的 `p_loss`。`p_loss.dat` 的读入是注释（第 1328、1333 行）。15MA 场景目录没有另一张损失表。

`add.f` 第 816 行：`p_loss_xx = qlos_imp`。所以 3.2708 在第一次进入之后不会留下来。

`qlos_imp` 在 `break_new.f` 第 855–857 行是 `sel(1)*0.1 + sel(2)*0.1`。`sel(j) = qlos_e * c_coef` 在第 3139–3141 行，`qlos_e` 来自 `en_loss_zog`。CEDES 没有这段，`sel` 不另编，`qlos_imp` 保持现在的 0。

要改。`cedes/transport/dina_energy.py` 的 `_qpr` 不再用 3.2708，改用 `qlos_imp`。现在这个值是 0。

## 4. 网格盒子

`n_dina_imas33.f` 第 1113–1126 行：`gridrange(1:2)` 是 Z，`(3:4)` 是 R，单位米，再乘 100。`parf2e` 写 `nre = nr`、`nze = nz`。`parf2` 是 `NR = 65`、`NZ = 129`。

`python/data/iter/green/gridrange.flat` 和 `imas/eq_test/gridrange.flat` 都是 Z −6 到 6、R 3 到 9。`machines/iter/tokamak_config.dat` 的 `area` 段是 `3.0 9.0`、`-6.0 6.0`。CEDES 读的是这个 `area`，`nR = 65`、`nZ = 129`。

四条边界和网格数相同。不改代码，不动 EXL 的盒子。

## 5. q_imp

`ZRAD` 在这棵树里。`src/scenario/atsv_kav.f` 第 252 行。`eni_imp_H.f` 第 330 行 `call zrad(nz_imp, 1, 1, te_zrad, RES)`，`k = 1`，`i1 = 1`，只写 `res(1)`。

第 293 行：`k = 1` 时 `Xz = 0.16 * Rad(1)`。`Rad` 由同文件第 299 行 `AReffm` 做日冕平衡，速率来自 `imp/sp{Z}.dat`（`SPREAD` 第 122–124 行）。15MA 工作目录的 `imp` 指向 `machines/imp`（`python/core/workflow.py` 第 138–142 行）。温度用同循环第 235 行的 `te0*1e-3` keV；第 329 行再赋值是注释。

然后 `q_imp = res(1) * pne**2 * coef * 1e6 * 6.25e-4`，五种杂质相加（第 333–352 行）。第一种的 `coef_imp = pnal/pne`（第 277 行）。后四种是 `gamma` 里的份额。

要改。不编 `res`。表没有就让那一种保持 0。CEDES 用 `cedes/transport/atomic.py` 里已有的 ATSV 日冕平衡，再乘 0.16，接到 `q_imp_of`。`machines/imp` 由场景的 impurity 目录给出。

## 提交

1. `bsq` / `fasp`。已按第 1 节的式子写入工作区并提交。
2. 第 2 节不改代码。
3. `p_loss` 改用 `qlos_imp`。
4. 第 4 节不改代码。
5. `q_imp` 单独一笔，按第 5 节。
6. 更新 `docs/cedes-iter-vs-dina-after-align.md`，把做完的从「仍然不同」挪走。同一份抄到云端 `docs/`。

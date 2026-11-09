---
cursor:
  subagentId: "bc-2553c86c-c57e-55a2-9b6f-aec2ccf168a8"
---

# CEDES ITER 纯 Python：7.5MA_30ka_ohmic 第十八份方案（S1n：对照上游切换循环里的几何与接触点更新，只读，停）

对象：`meng-wiki/cedes` 分支 `cursor/iter-dina-py-338e`，基于 `4ce5242`（`4ce52426ace019119c412eccc03eb89993905f67`）。代码就是这个提交。数字以 `docs/iter-dina-py-75ma-ohmic-s1/说明.md` 末尾「1.200 s 切换位置记录（S1m）」一节为准。上游是公开 DINA-IMAS `release/3.4` 的 `91f28d3`，只读；行号按 `91f28d3` 的 `src/scenario/neq0_sep_lim_32.f`（md5 `0e221e70fce2df2090c578f72dd88761`）和 `src/scenario/n_matlab_kav.f`（md5 `e7589740e877572911a33560025f0d3d`）。`ref_simulator` 里那份 `neq0_sep_lim_32.f` 在 `ptoke1_c` 中多了一段 phase0 转储，行号往后错了约 30 行，不用它。

本文只是计划。本轮不改仿真代码、不跑放电、不开 PR。

## 约束

只写 Python。不写 C++/Fortran，不改 Fortran，不调用 libdina。不钉线圈，不改 Picard 混合（`ptoke.py:465-466`），不放回 ×1.5，不在第 200 次收下，不放宽任何门槛。15MA 0–11.5 s 各列逐位相同。不进 4–10 s。只在 `cursor/iter-dina-py-338e` 上提交 markdown，不开 PR，不合并。

## 0. 结论：不改（no），只写对照，停

S1m §4.3 P 给本片的条件是：在 `neq0_sep_lim_32.f:96-165` 里找到一行 CEDES 不一致，**并且**说得出它怎样在不钉线圈、不加大混合的前提下压住 |λ|≈1 的模。逐行对照后，这一段只有一行 CEDES 不一致，就是 `:127/129` 的 `pbound=psep+e_sep*delaval`。它满足第一条，第二条被 S1m 的记录直接否掉（§0.2），而且照上游改法会动 15MA。其余各行 CEDES 实质上一致，或者已在前几片排除。**所以本片只把对照写进说明，不改代码，停。**

### 0.1 逐行对照（上游 `ptoke1_c` 每次被调用 = CEDES `_one_equil` 每次 `k`）

| 上游 | 做什么 | CEDES | 判定 |
|---|---|---|---|
| `:96` `call psi_tot()`；`psi_tot` `:2736` `psi=omega*psi0+(1.-omega)*psi_g` | 用当前线圈和 `pspl` 重算总 ψ，并做欠松弛 | `picard_update` `ptoke.py:466` 的 0.33 欠松弛；`_paint` 用的就是上次返回的 `psi_next` | 一致到 `dI` 量级（S1l §0.1 已核）。混合系数不许动 |
| `:98-102` `psi_g=psi` | 保存本次的总 ψ，`:231-235` 结束时把 ψ 恢复成它 | `psi_next` 原样返回 | 一致 |
| `psi_tot` `:2749-2768`；`:104-105` `um=rmag; vm=zmag` | 磁轴：`spoint` 从上一次磁轴出发做 Newton，偏离超过 `eu` 才退回 `mag_ax` 全局搜索 | `magnetic_axis` `ptoke.py:153-193`：全局 argmax，再做 3×3 二次拟合和一步受限 Newton | 极大值唯一时两者落在同一点。方法不同，不算 CEDES 漏掉的一行；S1m 没有记磁轴，记录里没有证据说它不同 |
| `:110` `pom_lim`；`:114` `psi_b`（`:3108-3146` 沿射线判是否贴限制器，`:3174-3242` 在最近顶点两侧两段上各取 500 个点用 `boxd` 求最大） | 接触点和 `psep` | `boundary_geometry` `ptoke.py:277, 295-304`：限制器 240 个等弧长采样点，双线性插值后取最大；`psi_wall`、`lim_R/lim_Z` | 采样精度不同（CEDES 的采样间距是限制器周长除以 240，上游近似连续）。接触点固定时，两边的 ψ_b 都只是 ψ 在一点的线性函数（取最大时导数就是最大点处的值），线性化结构相同，差别只在接触点位置偏移不超过半个采样间距。这不是能压住平滑模的机制 |
| `:117` `second_sep` | 第二个 X 点 | 无 | `second_sep_c` 在 `ksepa=0`（贴限制器）时直接置零返回。1.200 s 是 `diverted=False` 的限制位形，这行什么也不做 |
| `:121-123` `r0=um; z0=vm; delaval=pmag-psep` | 排序原点、磁轴与边界的通量差 | `span = psi_a - psi_b`（`ptoke.py:379`） | 一致 |
| **`:126-131` `pbound=psep+e_sep*delaval`**；`e_sep` 由 `n_matlab_kav.f:2616` 写死为 `5.d-3` | 等离子体边界往里收 0.5% 的通量 | `ptoke.py:322` `psi_b = psi_wall`，没有 `e_sep`（`grep -rn e_sep cedes` 无输出） | **不一致**，见 §0.2 |
| `:136` `bound_coor`（`:3281` `aval=pbound`，`:3307` `fluxcont`） | 在 `pbound` 上追边界，得到 xleft/xright/zmin/zmax | `_contour_points(em, psi, psi_b, region)`（`ptoke.py:329`） | 结构一致，只是边界值差了上面那个 `e_sep` |
| `:139-150` `pl_integ`、`psi_plb`、`bunem_coef` | 积分量和自由边界条件 | `plasma_boundary_psi`、`solve_gs` | 不属于几何和接触点，不在本片范围 |
| `:152-161` `psval(i)=pmag+poa(i)**2*(pbound-pmag)` | 剖面网格从 `pmag` 铺到 `pbound` | `rho_g = sqrt((psi_a-psi)/span)`（`ptoke.py:380`） | 结构一致，边界值差 `e_sep` |
| `:165` `cur_dens`（`:4264-4270`：ψ 在 `[pbound, pmag]` 之间、并且在边界外框加半格以内才给电流） | 涂电流 | `_paint` + `core_mask`（取含磁轴的连通区，`ptoke.py:247-264, 378-386`） | 单一区域时选出的单元集合相同（外框和连通区的差别属 S1m §4.3 的 F 支，本片不展开）。边界值同样差 `e_sep` |

### 0.2 `e_sep` 为什么不改

1. **量级远小于一格。** `pbound` 对应归一化通量 0.995，也就是 ρ ≈ 0.9975。按边缘 `dψ/dr ≈ 2Δψ·ρ/a`、a = 1.696 m 估算，边界往里收约 4 mm，而网格是 0.125 m。效果只有两样：通量落在 0.5% 带内的少数几个边缘单元从掩码里出去；剩下的单元 ρ 整体放大约 0.25%，而电流随后被重新归一到 Ip，这一项几乎成了常数倍。
2. **S1m 的记录说明这个模不在边缘单元上。** 第 11–200 次：`frac_in` = 0.000（`dpsi` 最大点从不落在掩码里），`frac_near_given_flip` = 0.000（有单元进出时，最大点也从不在进出单元的 3×3 邻域内）。两个点名的迭代也一样：第 113 次，`dpsi` 3.550，在 R = 7.625 m、Z = −1.750 m，`in=0`、`near=0`；第 192 次，0.2945，在 R = 5.125 m、Z = 1.125 m，`in=0`、`near=0`，这一次没有单元进出（`nin=0 nout=0`）。第 85–200 次接触点一直是 (8.3628, 0.2642)。`e_sep` 只改边缘单元归谁，记录显示 `dpsi` 的峰与边缘单元的进出无关，所以它说不出怎样压住这个模。
3. **按上游改会动 15MA。** `boundary_geometry` 和 `_paint` 15MA 也在走。照上游那样处处加 `e_sep`，15MA 各列就不会逐位相同；只在 `switch` 时加，又不是上游的做法。两条路都违反约束。

### 0.3 本片之后还开着什么（只记下，不在本片做）

- 记录里能看到的平滑漂移：第 85 次接触点跳到外侧 (8.3628, 0.2642) 之后，`ncell` 从 483 几乎单调地降到 107，几乎全是 `nout`（第 85–200 次 `nin` 大多为 0，最多 3）。也就是说，限制器接触点固定时掩码一直在收缩。CEDES 在 `:96-165` 里能对得上的行已经都对齐了，这个模的来源不在这一段里。
- 剩下没对齐的都在约束之外：线圈在循环里不动（钉线圈）、混合 0.5、圆盘电流形状均匀、`dpsi` 的量法。要往下走，必须由用户放开其中一条。本方案不替用户选。

## 1. 第 0 步：只读核对

在 nkuai 上，本方案提交的工作区。上游从 `/tmp/dina-91f28d3` 读（不在就照 S1h §1 重新检出 `91f28d3`）。

```bash
U=/tmp/dina-91f28d3
git -C $U rev-parse HEAD
git rev-parse HEAD HEAD~1
git diff --stat 4ce5242 HEAD -- cedes tests tools
md5sum $U/src/scenario/neq0_sep_lim_32.f $U/src/scenario/n_matlab_kav.f
sed -n '96p;104,105p;110p;114p;117p;126,131p;136p;152,156p;165p' $U/src/scenario/neq0_sep_lim_32.f
sed -n '2736p;2749,2768p;3281p;3307p;4264,4270p' $U/src/scenario/neq0_sep_lim_32.f
sed -n '2616p' $U/src/scenario/n_matlab_kav.f
sed -n '277p;302,304p;320,323p;379,383p;465,467p' cedes/dina/ptoke.py
grep -rn 'e_sep' cedes; echo "grep_exit $?"
grep -E '^swloc k=(85|113|192|200) ' runs/s1m_switch.log | head -n 4
md5sum runs/s0_15_seed/history.csv runs/s0_15_swloc/history.csv
```

预测（逐条写「对」或「不对」，打印原样贴进说明新一节）：

- **N0a**：上游 `rev-parse` 是 `91f28d3a7a62abd267f8bd87d2c892b2962ac338`。`HEAD~1` 是 `4ce52426ace019119c412eccc03eb89993905f67`。`git diff --stat` 没有输出。两个 md5 依次是 `0e221e70fce2df2090c578f72dd88761`、`e7589740e877572911a33560025f0d3d`。
- **N0b**：上游各行依次是 `call psi_tot()`、`um=rmag`/`vm=zmag`、`call pom_lim()`、`call psi_b(psep,rsep,zsep,ksepa)`、`call second_sep()`、两处 `pbound=psep+e_sep*delaval`、`call bound_coor()`、`psval(i)=pmag+poa(i)**2*(pbound-pmag)`、`call cur_dens(n,al1,f)`；`:2736` 是 `psi(i,j)=omega*psi0+(1.-omega)*psi_g(i,j)`，`:3281` 是 `aval=pbound`，`:4270` 是 `IF( (PSIX-pbound)*(PSIX-pmag).LE.0.)THEN`；`n_matlab_kav.f:2616` 是 `e_sep=5.d-3`。
- **N0c**：`ptoke.py:277` 是 `rw, zw, pw = _limiter_samples(em, psi)`，`:303-304` 是 `psi_wall`/`lim_r, lim_z`，`:322` 是 `psi_b = psi_wall`，`:381` 是 `inside = core_mask(...)`，`:465-466` 是两行混合。`grep -rn e_sep cedes` 无输出，`grep_exit 1`。
- **N0d**：四行 `swloc` 与说明 S1m 节 `L 85`、`L 113`、`L 192`、`L 200` 的 R、Z、`in`、`near`、`ncell`、`nin`、`nout`、`limR`、`limZ` 一致（第 113 次 R=7.6250 Z=-1.7500 in=0 near=0；第 192 次 R=5.1250 Z=1.1250 in=0 near=0；第 85 次起 limR=8.3628 limZ=0.2642）。`runs/s1m_switch.log` 不在就跳过这一条并写明，不重跑。
- **N0e**：两份 15MA `history.csv` 的 md5 都是 `8cc7c2482366783476a9fc72c319ff50`。

任何一条不对就停，写出对不上的行，不往下写结论。

## 2. 说明新一节

`docs/iter-dina-py-75ma-ohmic-s1/说明.md` 末尾追加「1.200 s 切换循环几何与接触点对照（S1n，只读）」。原有各节不删不改。依次是：

1. 结论一句：「完成：只读对照，不改代码。`neq0_sep_lim_32.f:96-165` 里 CEDES 只缺 `:127/129` 的 `e_sep` 内收；它只作用于边缘单元，S1m 的 `frac_in`、`frac_near_given_flip` 都是 0.000，说明它压不住这个模，而且照上游改会动 15MA，所以不改。」
2. §1 的全部打印和 N0a–N0e 的判定。
3. §0.1 的对照表，原样。
4. §0.2 的三条，原样。
5. §0.3 的两条，原样，不加新推断。
6. 一句：「没有改代码，没有跑放电，history 仍止于 1.1980000000000002 s，15MA md5 不变。」

## 3. 完成的定义

- N0a–N0e 都对，或在第一条不对处停下并写明。
- 说明末尾加了 §2 那一节。`git diff 4ce5242 HEAD -- cedes tests tools` 没有输出。
- 只提交 `docs/iter-dina-py-75ma-ohmic-s1/说明.md`，到 `cursor/iter-dina-py-338e`，作者 `cursor-agent <cursor-agent@local>`。不提交 `runs/`，不开 PR，不合并。

## 4. 不在这一片做

- 加 `e_sep`（不管是处处加还是只在 `switch` 时加）：见 §0.2。
- 换磁轴算法（`spoint` 式的 Newton 追踪）、把限制器采样加密到 500 点或做线段细化：§0.1 已判为结构一致，记录里没有证据支持。
- 外框和连通区的差别（S1m §4.3 的 F 支）：S1m 的判定是 P，不走 F。
- 钉线圈、混合改成 0.5、圆盘电流改均匀、`dpsi` 改成上游量法、放回 ×1.5、改 `eps`、第 200 次收下、再加次数或 attempt、换初值。
- 再加记录项，给 history 加列，`--paint-frac`，1.202 s 以后，4–10 s，C++/Fortran，libdina。

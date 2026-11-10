---
cursor:
  subagentId: "bc-3772dd80-9bf6-58fd-ad9f-090543db697d"
---

# CEDES ITER 纯 Python：7.5MA_30ka_ohmic 第二十份方案（S1p：1.200 s 切换外迭代里加上游的虚拟均匀场 `brad`/`bvert`）

对象：`meng-wiki/cedes` 分支 `cursor/iter-dina-py-338e`，基于 `da224fe`（`da224fe94462e20bd49e0102848c3f1407786bd0`，S1o：切换那次外迭代从第 2 次起冻结整个导体电流向量 `I`）。`cedes/dina/a_dina.py` md5 `90487ae786651ce88b6ebf6d4c63caf8`，`ptoke.py` `f52754c66ef24bf96a092da7f4f21c21`，`circuit.py` `107cf2d3d859c3f87752ed342433fd96`。数字以 `docs/iter-dina-py-75ma-ohmic-s1/说明.md` 的 S1o 一节为准。上游是公开 DINA-IMAS `release/3.4` 的 `91f28d3`（`91f28d3a7a62abd267f8bd87d2c892b2962ac338`），只读，克隆在 `/tmp/dina-91f28d3`；`src/scenario/n_matlab_kav.f` md5 `e7589740e877572911a33560025f0d3d`，`src/scenario/neq0_sep_lim_32.f` md5 `0e221e70fce2df2090c578f72dd88761`。下面的上游行号都在这个提交上用 `sed`/`grep` 逐行看过。`ref_simulator` 里的 fork 不是这个提交，不用它的行号。

本文只是计划。写本文时没有改仿真代码、没有跑放电、没有开 PR。§1–§4 是实施者下一步要做的。

## 约束

S1o 的结果（说明 S1o 一节）：两次 attempt 都停在 `switch k=200 dpsi=2.591e-02 dI=0.000e+00`，`dpsi` 最小 `2.573e-02`（第 197 次），第 100–200 次在 `2.573e-02` 到 `1.436e+00` 之间；history 停在 `1.1980000000000002` s，这一步没有收下；15MA md5 仍是 `8cc7c2482366783476a9fc72c319ff50`。S1m 同一窗口是 `0.2945`–`3.550`。冻结导体压低了平台，没有压到 1e-5 以下。

Meng 只放开了约束 1（这一次切换里冻结导体），本片保留它。仍然关着、本文不把它们写成要做的改动：Picard 混合 0.5、圆盘均匀电流、混合前的 `dpsi`、`e_sep`、在第 200 次收下、放回 eps ×1.5。

本片的题目是 S1o §0.6 记下、没碰的两条差别。§0 的调用链表明：**上游切换循环入口 `kzref=1, krref=1`，`psi_tot` 的 `brad`/`bvert` 那一支在这一步确实执行。** 所以本文写实施步骤：只在切换那一步加这个场，只写 Python，挂在现有的 `switch` 下（`a_dina.py:856` `switch = ip_given is not None and seed_prev is not None`），15MA 路径不动，`dpsi` 的定义不动，冻结保留，不在第 200 次收下。第二个 `ptoke1` 循环（§0.4）只记下，不加。

不做：§7 那些。只在 `cursor/iter-dina-py-338e` 上提交，不开 PR，不合并。

## 0. 依据

### 0.1 调用链：从入口到切换循环

| 上游 | 做什么 |
|---|---|
| `imas/iwrap/dina_imas/dina_imas.f90:852` `call dina_0()`；`src/scenario/n_dina_imas33.f:21` `call dina2(` | `make all` 构建的 IMAS actor 每步走 `dina_0 → dina2` |
| `a_dina.f:56` `if(i_en.eq.1)then` … `:125` `call read_data()` | `dina2` 第一次调用时调 `read_data`，以后不再调 |
| `n_matlab_kav.f:2320` `call read_data_c(`；`:2555-2557` `r0=588.d0`、`z0=0.d0`、`zref=0.d0`；`:2561-2562` `kzref=1`、`krref=1`；`:2689-2692` `um=r0`、`vm=z0`、`rmag=um`、`zmag=vm` | `read_data_c` 里这几行都是写死的（`:2326-2562` 之间没有 `go to`/`return`，`if` 只有 `:2418`、`:2424` 两句 `if(kpr.eq.1)print`） |
| `a_dina.f:416-418` `if(tt.le.tt_kavin)then`、`omega=1.d0`、`call equil()` | ohmic 的 `tt_kavin` 是 1.3 s（S1g 方案 §0，`codeparam_dina.xml:4`），1.1–1.3 s 每步都调 `equil`，不调 `equil2`/`equil3` |
| `n_matlab_kav.f:10` `call equil_c(` | `equil` 只是外壳 |
| `:225-226` `if(i_en2.eq.1)then`、`key_equil=3`；`:386` `return` | `equil_c` 第一次调用：置 `key_equil=3` 后返回 |
| `:391` `if((key_equil.eq.2.or.key_equil.eq.3).and.i_en2.ge.1)then` … `:658` `return` | 此后每次调用走 ptoke0 段，在 `:658` 返回 |
| `:642-645` `if(tt.gt.t_end-0.5d0*tay)then`、`i_imp=0`、`key_equil=0`、`i_en2=1`；`:655` `go to 1001` | 切换那一次跳到 `1001` |
| `:687` `if(i_en2.gt.1) go to 2323` | 切换那一次 `i_en2=1`，不跳 |
| `:798-799` `rref=rmag`、`zref=zmag` | 循环前取参考点 |
| `:838` `1 continue`；`:849` `call ptoke1()`；`:872` `if(it1.ne.0.and.niter.lt.200)go to 1` | 第一个循环 |

`key_equil`、`i_en2` 在整个 `src` 里只在 `:222`、`:226`、`:644`、`:645` 和 `n_dina_imas33.f:1106`（`i_en2=0`，在写 Green 函数的 `dina_v96_in` 里）被写。所以切换之前每一步都在 `:386` 或 `:658` 返回，`1001` 以后的代码只在切换那一次第一次执行。

### 0.2 循环入口 `kzref=1, krref=1`

整个 `src` 里给 `kzref`/`krref` 赋值的非注释行一共 39 行：`n_matlab_kav.f` 18 行、`n_matlab_kav2.f` 19 行、`n_matlab_kav3.f` 2 行，别的文件没有。`/con1/gain,ta,zref,kzref`、`/con2/rref,krref,bvert` 在所有声明处名字相同，没有别名。

- `n_matlab_kav.f` 的 18 行是 `:1005-1006, 1178-1179, 1208-1209, 1369-1370, 1847-1848, 1872-1873, 1886-1887, 1911-1912, 2561-2562`。除 `read_data_c` 的 `:2561-2562` 外，都在 `:872` 之后。其中 `:1005-1006` 在 `:977` `if(kzref.eq.1.and.krref.eq.-1)then` 里面，`:1178` 以后都在 `:1161` `2323 continue` 之后，切换之前和切换循环里都走不到。
- `n_matlab_kav2.f` 的 19 行在 `equil2_c`（`:25` 起）里，`n_matlab_kav3.f:363-364` 在 `equil3_c` 里。两者只在 `tt > tt_kavin` 时被调（`a_dina.f:419-430`），1.3 s 之前不调。`n_matlab_kav2.f:2574` 的 `read (2,*)kzref,krref,key_b,i_pf` 在 `read_data2_c` 里，`read_data2` 唯一的调用 `:260` 已注释。

所以 1.200 s 切换循环入口 `kzref=1, krref=1`。S1o §0.6 写的「`n_matlab_kav3.f:363-364` 等处也会清零，调用链没追完」现在追完了：那两行在 `equil3_c` 里，这一步走不到；`:1005-1006` 在 `krref=-1` 分支里，也走不到。

### 0.3 `psi_tot` 的这一支在这一步做什么

每次 `ptoke1` 都先调 `psi_tot`（`neq0_sep_lim_32.f:96`）。`kzref=1, krref=1` 时：

| 上游 | 做什么 |
|---|---|
| `:2736` `psi(i,j)=omega*psi0+(1.-omega)*psi_g(i,j)` | `psi0=pspl+psext`；`omega=1`（`a_dina.f:417`），所以就是等离子体通量加导体通量 |
| `:2775` `if(kzref.eq.1.and.krref.eq.1)then`；`:2784-2785` `psi(i,j)=psi(i,j)+brad*(y(j)-zref)+bvert*x(i)*x(i)/(2.*rref)` | 加上累计的虚拟场 |
| `:2791` `call br_bz_rus_kav()`；`:2797` `return` | 修正后直接返回，后面 `br_bz`（`:2831`）、`brad_test`（`:2845`）、`brad_pf`（`:2868`）、`brad_vert_it`（`:2890`）各支都不走 |
| `br_bz_rus_kav`（`:6436`）`:6531` `call boxd(urr,vrr,pdd,ier)`；`:6534-6535` `psi_r=pdd(2)`、`psi_z=pdd(3)` | 在 `(urr,vrr)=(rref,zref)` 处取总 ψ 的 `∂ψ/∂R`、`∂ψ/∂Z`（`bispl.f:1` `boxd` 读 `/eq1/psi`；`:146` `pdd(2)=pdd(2)/dr`，`:162` `pdd(3)=pdd(3)/dz`） |
| `:6538-6539` `brad_p=-psi_z`、`bvert_p=-psi_r`；`:6543-6544` `brad=brad+brad_p`、`bvert=bvert+bvert_p` | 增量正好抵消该点的梯度，并累计进 `brad`、`bvert` |
| `:6570-6571` `psi(i,j)=psi(i,j)+brad_p*(y(j)-zref)+bvert_p*x(i)*x(i)/(2.*rref)` | 把增量加到 ψ 上 |
| `:6583-6584` `rmag=urr`、`zmag=vrr`；`:6589` `if(k.lt.4)go to 1` | 共 4 遍 |

`brad*(Z−zref)` 的 Z 导数是 `brad`；`bvert·R²/(2 rref)` 在 `R=rref` 处的 R 导数是 `bvert`；两项的 Δ* 都是 0（真空场）。所以这一支的作用是：每次 `ptoke1` 都给总 ψ 加一个均匀径向场和一个 `R²` 型垂直场，使 `(rref, zref)` 处 `∇ψ = 0`，也就是把磁轴钉在那一点。它只改 ψ，不改 `pf`、`tcam`、`psext`、`pspl`。判据 `errm`（`:3058`）只量 `pspl`，不含这个场。

`brad`（`/cont9/brad,kefit`，`:2641`）和 `bvert`（`/con2/`）在第一次进 `psi_tot` 之前没有被写过：`n_matlab_kav.f` 里写它们的只有 `:1386-1387`、`:1881-1882`，都在循环之后；`neq0_sep_lim_32.f` 里写它们的子程序只从 `psi_tot` 的另外几支或 `stab` 进入（调用点就是上面 `:2831, 2845, 2868, 2890`）。所以第一次进入时按 0 算（未赋值的 common，Fortran 标准不保证是 0，这里按 0 写）。

参考点：`rref`、`zref` 在 `:798-799` 取 `rmag`、`zmag`。`n_matlab_kav.f` 里写 `rmag`/`zmag`/`rref`/`zref` 的行是 `:798-799, 1182-1183, 1844-1845, 1889-1890, 2557, 2691-2692, 2869-2870`，切换之前只有 `read_data_c` 的 `:2557`、`:2691-2692` 执行。别的文件里写 `rmag` 的子程序（`spoint`、`mag_ax`、`br_bz*`、`brad_*`、`psi_tot`、`equil2_c`、`equil3_c`、`trian_c`、`edf`、`shape_*`、`dina_input2`）在 ptoke0 段都不被调；`dop_pet.f` 的 `DOPP_in_c`（`:129, 133, 174`）先存 `rmag_xx=rmag`、置 0、输出完再 `rmag=rmag_xx`，净效果不变。所以 **`rref = 588 cm`、`zref = 0`**，就是击穿圆心 `r0`、`z0`，CEDES 里同一对数是 `a_dina.py:613` `R0, Z0, a0 = 5.88, 0.0, ...`。

结论：**上游 1.200 s 切换循环的每一次 `ptoke1` 都加这个场，把磁轴钉在 (5.88 m, 0)。** CEDES 里没有它。

### 0.4 第二个 `ptoke1` 循环

`:872` 之后不论第一个循环是 `it1=0` 退出还是到了 200 次，都顺序往下走：`ppx_pffx_save(1)`、`write_surf`、`write_prof0`、`map_tor`、`eq_res_ps`、`BTA`，然后 `pp_calc`、`pff_calc`、`ppx_pffx`、`ppx_pffx_corr2`、`ppx_pffx_tab`（由刚得到的平衡重算 p′、FF′ 表），`niter=0`、`it1=1`，进 `:938` `2 continue`、`:942` `call ptoke1()`、`:957` `if(it1.ne.0.and.niter.lt.100)go to 2`。中间没有跳过它的 `go to`（`:909` 的 `66` 只有一句注释掉的 `goto 66`）。`:872-957` 之间不写 `kzref`/`krref`/`rref`/`zref`/`brad`/`bvert`，所以第二个循环也在 `kzref=1, krref=1` 下，虚拟场继续累计。之后 `:977` 那一支不成立，不清零。

所以**第二个循环在同一步、同一次 `equil_c` 调用里总会跑**，最多再 100 次 `ptoke1`，用的是重算过的剖面表。上游在第一个循环到了 200 次也照样往下走，这等于在第 200 次收下，是关着的那一条，本片不采用。CEDES 没有第二个循环的对应物，本片也不加。

### 0.5 切换之后

1.202 s 起 `i_en2>1`，`:687` 跳到 `2323`。`:1367` `if(ntay.gt.next2+1.and.i_con.ne.3)then` 里 `:1369-1370` 清零 `kzref`/`krref`；`:1382` `if(ntay.ge.next2+1)then` 里 `:1386-1387` 把 `brad`、`bvert` 乘 0.95。1.202 s 时 `ntay`、`next2` 是多少本文没读，所以上游在切换之后还留不留这个场，静态说不清。按派工只在切换这一步加，1.202 s 起不加。

### 0.6 CEDES 里放在哪

CEDES 每次外迭代是 `picard_update`（`ptoke.py:455-472`）：用传进来的 ψ 和 `geo` 铺电流，`_solve_painted` 以导体通量为边界解出新 ψ，混合后给出 `psi_next`，返回 `psi_next - psi_ext` 作为 `psi_pl`。`dpsi` 量的是 `psi_pl`。

- 虚拟场 V 当作外部通量的一部分：总 ψ = 等离子体 + 导体 + V，和上游 `psi = pspl + psext + V` 一样。`_solve_painted` 仍只用导体通量做边界（上游 `pspl` 也不含 V），所以 V 不进 GS 求解。
- 返回的 `psi_pl = psi_next − (导体 + V)`，只含等离子体通量，`dpsi`（`a_dina.py:162-163`）的定义和它量的东西都不变。
- 每次 `picard_update` 末尾，在 `psi_next` 上做上游 `br_bz_rus_kav` 那 4 遍：取 `(5.88, 0)` 处的梯度，加抵消它的增量，累计 `brad`、`bvert` 和 V 的网格值，再算 `boundary_geometry`。下一次外迭代铺电流用的就是钉过的 ψ。上游是在同一次 `ptoke1` 里先钉再铺电流，CEDES 是这一次末尾钉、下一次铺，顺序一样，只是第 1 次（`k=0`）铺电流时还没有钉过。
- V 是 `_one_equil` 的局部量，每次 attempt 从 0 开始，和 `I_hold` 一样。
- 只在切换这一步加：外迭代收下以后，把 V 从返回的 ψ 里减掉，按减掉后的 ψ 重算 `geo`（保留收敛时的 `j`、`r_cur`、`z_cur`）。CEDES 下一步从上一步的总 ψ 起步（`0.67·psi` 那一项），不减掉的话 V 会带进 1.202 s 并混进那一步的 `psi_pl`。减掉以后 `equil_step` 的拓扑复核（`a_dina.py:231`）、1.202 s 的电路和平衡看到的都是等离子体加导体，和现在一样。
- `k=0` 时 V 是 0，加 0 和不加逐位相同，`psi_pl` 那一行也按原来的式子算，所以第一行 `switch k=1 dpsi=1.046e+01 dI=3.653e-04 eps=1.0e-05` 应当不变。

### 0.7 本片对结果不作预测

S1o 冻结了导体，`dpsi` 停在 `2.6e-02` 附近。磁轴钉住以后，铺电流的区域每次绕同一个中心变，可能压住 S1m/S1o 的平滑模，也可能不起作用，或者使边界离开容器。本片只跑短程，看 `dpsi` 能不能落到 1e-5 以下，**不提前写结论**。

### 0.8 还没读的和本片不碰的

- 本文是静态追踪，没有跑上游，没有在上游运行里看到 `kzref`、`brad`、`bvert` 的实际值。`brad`、`bvert` 的初值按未赋值 common 为 0 处理。
- 1.202 s 时上游的 `ntay`、`next2`（§0.5），即上游在切换后是否保留、衰减还是清掉这个场。
- `ref_simulator` 那份 fork 的档案（`docs/archive/bc_transition_resolution_summary.md`）说它的驱动要在 B→C 分支里强行补 `kzref=1, krref=1`。那是另一棵树、另一个驱动，本文没读它的调用链，不作为 `91f28d3` 的证据。
- 上游 `br_bz_rus_kav` 每遍还把 `rmag`、`zmag` 重置为参考点并用 `spoint` 重新找轴（`:6583-6584`）。CEDES 的 `magnetic_axis` 是全局搜索，不需要对应物，不加。
- 第二个 `ptoke1` 循环（§0.4）。
- `omega=1` 时上游 `psi_tot` 不保留上一次的总 ψ，CEDES 有 `0.33` 欠松弛和 0.5 混合；后者是关着的那一条，本片不动。

## 1. 第 0 步：只读核对

在 nkuai 上，本方案提交的工作区。上游从 `/tmp/dina-91f28d3` 读（不在就照 S1h §1 重新检出 `91f28d3`）。

```bash
U=/tmp/dina-91f28d3
git -C $U rev-parse HEAD
git rev-parse HEAD~1
git diff --stat da224fe HEAD -- cedes tests tools
md5sum $U/src/scenario/n_matlab_kav.f $U/src/scenario/neq0_sep_lim_32.f cedes/dina/a_dina.py cedes/dina/ptoke.py
sed -n '852p' $U/imas/iwrap/dina_imas/dina_imas.f90
sed -n '21p' $U/src/scenario/n_dina_imas33.f
sed -n '56p;125p;416,418p' $U/src/scenario/a_dina.f
sed -n '10p;225,226p;386p;391p;642,645p;655p;658p;687p;798,799p;849p;872p;938p;942p;957p;977p;1005,1006p;1161p;1367p;1369,1370p;1382p;1386,1387p;2320p;2555,2557p;2561,2562p;2689,2692p' $U/src/scenario/n_matlab_kav.f
grep -rInEi '(^|[^a-z0-9_])(kzref|krref)[[:space:]]*=[^=]' $U/src | grep -vE ':[0-9]+:[cC!*]' | grep -vi print | cut -d: -f1 | sed "s#$U/##" | sort | uniq -c
grep -nEi '(^|[^a-z0-9_])(kzref|krref)[[:space:]]*=[^=]' $U/src/scenario/n_matlab_kav.f | grep -vE '^[0-9]+:[cC!*]' | cut -d: -f1 | tr '\n' ' '; echo
grep -nEi '(^|[^a-z0-9_])(brad|bvert|rmag|zmag|rref|zref)[[:space:]]*=[^=]' $U/src/scenario/n_matlab_kav.f | grep -vE '^[0-9]+:[cC!*]' | grep -vi 'apr=' | cut -d: -f1 | tr '\n' ' '; echo
grep -rIn 'call read_data2' $U/src | sed "s#$U/##"
grep -rInEi '^[^cC!*]' $U/src | grep -Ei 'call[[:space:]]+(br_bz|brad_test|brad_pf|brad_vert_it|br_bz_new|br_bz_rus|brad_vert|brad_hor_it|brad_vert_vic|brad_c|brad_calc)[[:space:]]*\(' | grep -vE ':[0-9]+:[[:space:]]*!' | sed "s#$U/##" | cut -d: -f1,2
sed -n '96p;2641p;2653,2654p;2736p;2775p;2784,2785p;2791p;2797p;6531p;6534,6535p;6538,6539p;6543,6544p;6570,6571p;6583,6584p;6589p' $U/src/scenario/neq0_sep_lim_32.f
sed -n '1p;146p;162p' $U/src/scenario/bispl.f
sed -n '4p' $DINA_ROOT/machines/iter/7.5MA_30ka_ohmic/codeparam_dina.xml
sed -n '33p;124p;159,161p;187p;189,192p;613p' cedes/dina/a_dina.py
sed -n '459p;464,466p;472p' cedes/dina/ptoke.py
grep -c '^switch' runs/s1o_hold.log
grep -m1 '^switch' runs/s1o_hold.log
grep -m1 '^switch k=200 ' runs/s1o_hold.log
md5sum runs/s0_15_seed/history.csv runs/s0_15_hold/history.csv
pytest tests/dina -q 2>&1 | tail -n 1
```

预测（逐条写「对」或「不对」，打印原样贴进说明新一节；`sed` 打出的行尾空格不算）：

- **P0a**：上游 `rev-parse` 是 `91f28d3a7a62abd267f8bd87d2c892b2962ac338`。`HEAD~1` 是 `da224fe94462e20bd49e0102848c3f1407786bd0`。`git diff --stat` 没有输出。四个 md5 依次是 `e7589740e877572911a33560025f0d3d`、`0e221e70fce2df2090c578f72dd88761`、`90487ae786651ce88b6ebf6d4c63caf8`、`f52754c66ef24bf96a092da7f4f21c21`。
- **P0b（调用链）**：依次是 `call dina_0()`；`call dina2(`；`if(i_en.eq.1)then`、`call read_data()`、`if(tt.le.tt_kavin)then`、`omega=1.d0`、`call equil()`；然后 `n_matlab_kav.f` 依次是 `call equil_c(`、`if(i_en2.eq.1)then`、`key_equil=3`、`return`、`if((key_equil.eq.2.or.key_equil.eq.3).and.i_en2.ge.1)then`、`if(tt.gt.t_end-0.5d0*tay)then`、`i_imp=0`、`key_equil=0`、`i_en2=1`、`go to 1001`、`return`、`if(i_en2.gt.1) go to 2323`、`rref=rmag`、`zref=zmag`、`call ptoke1()`、`if(it1.ne.0.and.niter.lt.200)go to 1`、`2 continue`、`call ptoke1()`、`if(it1.ne.0.and.niter.lt.100)go to 2`、`if(kzref.eq.1.and.krref.eq.-1)then`、`kzref=0`、`krref=0`、`2323 continue`、`if(ntay.gt.next2+1.and.i_con.ne.3)then`、`kzref=0`、`krref=0`、`if(ntay.ge.next2+1)then`、`brad=brad*0.95d0`、`bvert=bvert*0.95d0`、`call read_data_c(`、`r0=588.d0`、`z0=0.d0`、`zref=0.d0`、`kzref=1`、`krref=1`、`um=r0`、`vm=z0`、`rmag=um`、`zmag=vm`。
- **P0c（谁写这些量）**：`uniq -c` 恰好三行（先后顺序随 locale），是 `18 src/scenario/n_matlab_kav.f`、`19 src/scenario/n_matlab_kav2.f`、`2 src/scenario/n_matlab_kav3.f`。`kzref`/`krref` 行号是 `1005 1006 1178 1179 1208 1209 1369 1370 1847 1848 1872 1873 1886 1887 1911 1912 2561 2562`。`brad`…`zref` 行号是 `798 799 1182 1183 1386 1387 1844 1845 1881 1882 1889 1890 2557 2691 2692 2869 2870`。`call read_data2` 两行：`src/scenario/n_matlab_kav2.f:260:!	call read_data2()`（注释）和 `:2433` 的 `call read_data2_c(`（在 `read_data2` 自己里面）。`br_bz`/`brad_*` 的调用点是 `neq0_sep_lim_32.f` 的 `2831`、`2845`、`2868`、`2890` 四行。
- **P0d（`psi_tot` 这一支）**：依次是 `call psi_tot()`、`*	/cont9/brad,kefit`、`*	/con1/gain,ta,zref,kzref`、`*  /con2/rref,krref,bvert`、`psi(i,j)=omega*psi0+(1.-omega)*psi_g(i,j)`、`if(kzref.eq.1.and.krref.eq.1)then`、`psi(i,j)=psi(i,j)+brad*(y(j)-zref)+`、`*  bvert*x(i)*x(i)/(2.*rref)`、`call br_bz_rus_kav()`、`return`、`call boxd(urr,vrr,pdd,ier)`、`psi_r=pdd(2)`、`psi_z=pdd(3)`、`brad_p=-psi_z`、`bvert_p=-psi_r`、`brad=brad+brad_p`、`bvert=bvert+bvert_p`、`psi(i,j)=psi(i,j)+brad_p*(y(j)-zref)+`、`*  bvert_p*x(i)*x(i)/(2.*rref)`、`rmag=urr`、`zmag=vrr`、`if(k.lt.4)go to 1`；`bispl.f` 依次是 `subroutine boxd(xx,zz,pdd,ier)`、`pdd(2)=pdd(2)/dr`、`pdd(3)=pdd(3)/dz`。`codeparam_dina.xml:4` 含 `tt_kavin`，值是 1.3（s）。
- **P0e（CEDES 和 S1o 记录）**：`a_dina.py` 依次是 `from cedes.dina.ptoke import core_mask, field_null, gaps, operator_check, picard_update, ptoke1, signed_div_pair`、`I_hold = None`、`psi, psi_pl, geo, _j = picard_update(`、`em, I_new, j_of_rho, rho, Ip_new, psi, psi_pl, geo, freeze, frac,`、`)`、`print(f"switch k={n_outer} dpsi={dpsi:.3e} dI={dI:.3e} eps={eps:.1e}", flush=True)`、`if k >= 1 and dpsi < eps and dI < eps:`、`break`、`else:`、`raise RuntimeError(...)`、`R0, Z0, a0 = 5.88, 0.0, float(ptoke0_eu_m)`；`ptoke.py` 依次是 `psi_ext = psi_conductors(em, I_cond)`、`psi_raw = _solve_painted(em, psi_ext, j)`、`psi_pl_mix = 0.5 * (psi_raw - psi_ext) + 0.5 * psi_pl`、`psi_next = (1.0 - 0.33) * psi + 0.33 * (psi_ext + psi_pl_mix)`、`return psi_next, psi_next - psi_ext, geo_next, j`。`^switch` 是 400 行；第一行 `switch k=1 dpsi=1.046e+01 dI=3.653e-04 eps=1.0e-05`；第一个 `k=200` 行 `switch k=200 dpsi=2.591e-02 dI=0.000e+00 eps=1.0e-05`。两份 15MA md5 都是 `8cc7c2482366783476a9fc72c319ff50`。`pytest` 是 `53 passed`。`runs/s1o_hold.log` 不在就跳过那三条并写明，不重跑。

任何一条不对就停，写出对不上的行，不改代码。

## 2. 改动（`cedes/dina/ptoke.py` 加一个类、`picard_update` 加一个可选参数；`cedes/dina/a_dina.py` 只改 `_one_equil` 和一行 import；测试）

### 2.1 `ptoke.py`

1. 在 `picard_update` 前面加 `VirtualField`：

   ```python
   class VirtualField:
       """ψ term brad·(Z − z_ref) + bvert·R²/(2 r_ref); each update cancels ∇ψ at (r_ref, z_ref), four passes."""

       def __init__(self, em: EMModel, r_ref: float, z_ref: float):
           self.r_ref = float(r_ref)
           self.z_ref = float(z_ref)
           self.brad = 0.0
           self.bvert = 0.0
           self.psi = np.zeros_like(em.RR, dtype=np.float64)
           self.g0 = 0.0
           self.g4 = 0.0

       def _grad(self, em: EMModel, psi: np.ndarray) -> tuple[float, float]:
           from scipy.interpolate import RectBivariateSpline
           spl = RectBivariateSpline(em.R, em.Z, psi, kx=3, ky=3)
           d_r = float(spl(self.r_ref, self.z_ref, dx=1)[0, 0])
           d_z = float(spl(self.r_ref, self.z_ref, dy=1)[0, 0])
           return d_r, d_z

       def null_at_ref(self, em: EMModel, psi: np.ndarray) -> np.ndarray:
           dv = np.zeros_like(psi)
           for n in range(4):
               d_r, d_z = self._grad(em, psi + dv)
               if n == 0:
                   self.g0 = float(np.hypot(d_r, d_z))
               self.brad -= d_z
               self.bvert -= d_r
               dv = dv - d_z * (em.ZZ - self.z_ref) - d_r * em.RR ** 2 / (2.0 * self.r_ref)
           self.g4 = float(np.hypot(*self._grad(em, psi + dv)))
           self.psi = self.psi + dv
           return dv
   ```

   `RectBivariateSpline(em.R, em.Z, ψ, kx=3, ky=3)` 和 `track_saddle`（`ptoke.py:88-91`）用的是同一种样条；`psi[i, j]` 对应 `(R[i], Z[j])`，`em.RR`/`em.ZZ` 是 `indexing="ij"`（`machine.py:170`）。`g0`、`g4` 只用于打印。

2. `picard_update` 签名末尾加 `vfield: VirtualField | None = None`，函数体改成：

   ```python
       psi_cond = psi_conductors(em, I_cond)
       psi_ext = psi_cond if vfield is None else psi_cond + vfield.psi
       painted, total = _paint(em, psi, geo, j_of_rho, rho, frac=frac)
       if total <= 0.0:
           raise RuntimeError("no plasma current on the previous surfaces")
       j = painted * (abs(float(Ip)) / total)
       psi_raw = _solve_painted(em, psi_cond, j)
       psi_pl_mix = 0.5 * (psi_raw - psi_cond) + 0.5 * psi_pl
       psi_next = (1.0 - 0.33) * psi + 0.33 * (psi_ext + psi_pl_mix)
       psi_pl_next = psi_next - psi_ext
       if vfield is not None:
           psi_next = psi_next + vfield.null_at_ref(em, psi_next)
       geo_next = boundary_geometry(em, psi_next, prev=geo, freeze=freeze)
       if geo_next is None or not geo_next.confined:
           raise RuntimeError("free-boundary equilibrium left the vessel")
       geo_next.j = j
       geo_next.r_cur, geo_next.z_cur = current_center(em, j)
       return psi_next, psi_pl_next, geo_next, j
   ```

   `vfield is None` 时 `psi_cond` 和 `psi_ext` 是同一个数组，每一行的运算和运算顺序都和原来相同，返回值逐位相同。docstring 不改。

### 2.2 `a_dina.py`

1. `:33` 的 import 加上 `VirtualField` 和 `boundary_geometry`（`equil_step` 里那句局部 import 不动）。
2. `I_hold = None`（`:124`）后面加：

   ```python
       # 上游切换循环入口 kzref=1、krref=1，参考点是 read_data_c 的 r0、z0（n_matlab_kav.f:798-799, 2555-2556, 2561-2562, 2689-2692）。
       vfield = VirtualField(em, 5.88, 0.0) if switch else None
   ```

3. `picard_update(...)`（`:159-161`）末尾加 `vfield=vfield`。
4. `switch` 那两行打印（`:187-188`）后面加一行，仍在 `if switch:` 里：

   ```python
            print(
                f"swvf k={n_outer} brad={vfield.brad:.6e} bvert={vfield.bvert:.6e} "
                f"g0={vfield.g0:.3e} g4={vfield.g4:.3e} Raxis={float(geo.R_axis):.4f} Zaxis={float(geo.Z_axis):.4f}",
                flush=True,
            )
   ```

   `switch k=...` 和 `swloc k=...` 两行的格式不动。
5. `for…else`（`:191-192`）之后、`return` 之前加：

   ```python
       if vfield is not None:
           # 只在切换这一步加；交给下一步的 ψ 只含等离子体和导体。
           geo_v = geo
           psi = psi - vfield.psi
           geo = boundary_geometry(em, psi, prev=geo_v, freeze=freeze)
           if geo is None or not geo.confined:
               raise RuntimeError("free-boundary equilibrium left the vessel without the virtual field")
           geo.j = geo_v.j
           geo.r_cur, geo.z_cur = geo_v.r_cur, geo_v.z_cur
           print(
               f"swvf end Raxis={float(geo_v.R_axis):.4f}->{float(geo.R_axis):.4f} "
               f"Zaxis={float(geo_v.Z_axis):.4f}->{float(geo.Z_axis):.4f} a={float(geo_v.a):.3f}->{float(geo.a):.3f}",
               flush=True,
           )
   ```

   `psi_pl` 不动（本来就不含 V）。这段只在外迭代以 `break` 收下时执行。它抛的 `RuntimeError` 和 `picard_update` 的「left the vessel」一样交给 `equil_step` 现有的第二次 attempt，不加别的处理。
6. 其余不动：冻结（`I_hold`）、`span`、`dpsi`、`dI`、判据、`eps`、`range(200 if switch else 50)`、`raise RuntimeError(...)`、`equil_step` 的两次 attempt 和 `:231-244`。新代码和注释里不要出现含 `integ` 的字，不要出现 `I[:11] =`（`tests/dina/test_no_forcing.py`）。

### 2.3 测试（`tests/dina/test_ip_schedule.py`）

1. 改 `test_switch_holds_conductor_currents`：桩 `picard_update` 的签名末尾加 `vfield=None`，把每次收到的 `vfield` 记下；再用 `monkeypatch` 把 `a_dina.VirtualField` 换成一个桩类（`__init__(self, em, r, z)` 记下 `r`、`z`，属性 `psi=0.0`、`brad=bvert=g0=g4=0.0`），把 `a_dina.boundary_geometry` 换成返回 `types.SimpleNamespace(confined=True, R_axis=6.2, Z_axis=0.0, a=1.0)` 的桩；测试里的 `geo` 补上 `r_cur=6.2`、`z_cur=0.0`（§2.2 第 5 项要读）。原有断言全部保留，另加：`switch=True` 时每次收到的 `vfield` 是同一个桩对象，`r, z == (5.88, 0.0)`；`switch=False` 时每次都是 `None`。
2. 新加 `test_virtual_field_nulls_gradient`：`em = SimpleNamespace(R=np.linspace(4.0, 8.0, 41), Z=np.linspace(-2.0, 2.0, 41))`，`RR, ZZ = np.meshgrid(R, Z, indexing="ij")`；`psi = -((RR - 5.5) ** 2 + 0.3 * (ZZ - 0.2) ** 2)`。`vf = VirtualField(em, 5.88, 0.0)`，`dv = vf.null_at_ref(em, psi)`。断言：`vf.g0 > 0`；`vf.g4 <= 1e-8 * vf.g0`；`np.allclose(vf.psi, dv, rtol=0, atol=1e-12)`；`np.allclose(vf.brad * (ZZ - 0.0) + vf.bvert * RR ** 2 / (2 * 5.88), dv, rtol=0, atol=1e-10)`。
3. 新加 `test_picard_update_vfield_keeps_plasma_flux`：在 `cedes.dina.ptoke` 命名空间里把 `psi_conductors` 换成返回固定数组 `C`，`_paint` 返回 `(np.ones_like(psi), 1.0)`，`_solve_painted` 返回 `C + P_raw`（固定数组），`boundary_geometry` 返回 `SimpleNamespace(confined=True)`，`current_center` 返回 `(0.0, 0.0)`。(a) `vfield=None`：在测试里照改动前 `ptoke.py:464-466, 472` 的式子逐项算一遍（`psi_raw = C + P_raw`，`mix = 0.5 * (psi_raw - C) + 0.5 * psi_pl`，`psi_next = (1.0 - 0.33) * psi + 0.33 * (C + mix)`，`psi_pl = psi_next - C`），返回值与之 `np.array_equal`。(b) 用第 2 项的 `em` 和一个非零 `vf.psi`（先对任意 ψ 调一次 `null_at_ref`），传入 `psi = P_prev + C + vf.psi`：返回的 `psi_pl` 与 `0.67·P_prev + 0.33·mix` 在 `atol=1e-12·max|psi|` 内相等，返回的 `psi_next − psi_pl − C` 等于调用后的 `vf.psi`（同样容差）。

改后 `pytest tests/dina -q` 是 `55 passed`。有不过的就停，不跑放电。

## 3. 回归和短跑

OpenBLAS、MKL、NUMEXPR、VECLIB、OMP 照前几片限制为 1 个线程。

### 3.1 15MA

```bash
python -m cedes.dina --scenario $DINA_ROOT/machines/iter/15MA_40ka --end 11.5 --out runs/s0_15_vf --checkpoint 4.0 10.40 11.20 | tee runs/s0_15_vf.log
python tools/csv_diff.py runs/s0_15_seed/history.csv runs/s0_15_vf/history.csv --key t_s --exact --strict-columns
md5sum runs/s0_15_seed/history.csv runs/s0_15_vf/history.csv
grep -c '^switch\|^swloc\|^swvf\|^seed' runs/s0_15_vf.log
```

- **H1**：`csv_diff` 退出码 0，2551 行，135 列，每列最大绝对差 0；两份 md5 都是 `8cc7c2482366783476a9fc72c319ff50`；`summary.json` 的 `zhib_final` 0.45、`stopped` 是 `completed`、`flux_resid_max` 与 `runs/s0_15_seed/summary.json` 相同；`grep -c` 是 0。不传 `--ip-schedule`、`--ptoke0-eu`。不成立就停，把 §2 整段退回，写出第一处有差的行和列，不跑 ohmic。

### 3.2 ohmic：只跑过切换那一步

```bash
python -m cedes.dina --end 1.21 --ptoke0-eu 1.60 --ip-schedule upstream --out runs/s1p_vf | tee runs/s1p_vf.log
diff <(grep -m1 '^switch' runs/s1o_hold.log) <(grep -m1 '^switch' runs/s1p_vf.log); echo "first_switch_diff $?"
diff <(head -n 601 runs/s1o_hold/history.csv) <(head -n 601 runs/s1p_vf/history.csv); echo "pre_switch_diff $?"
grep -c '^switch' runs/s1p_vf.log
grep -c '^swvf k=' runs/s1p_vf.log
grep '^switch' runs/s1p_vf.log | awk '{split($3,a,"="); split($4,b,"="); if (b[2]+0 != 0) nz++; if (min=="" || a[2]+0 < min) {min=a[2]+0; at=$2}} END {print "dI_nonzero", nz+0, "dpsi_min", min, at}'
grep '^swvf k=' runs/s1p_vf.log | awk '{split($5,a,"="); split($6,b,"="); if (a[2]+0 > 0 && b[2]/a[2] > r) r=b[2]/a[2]; if (a[2]+0 > 0) n++} END {print "g_ratio_max", r+0, "g0_pos", n+0}'
grep '^switch' runs/s1p_vf.log | tail -n 5
grep '^swvf' runs/s1p_vf.log | tail -n 3
grep -n '^seed\|^stopped' runs/s1p_vf.log
tail -n 3 runs/s1p_vf/history.csv | cut -d, -f1
```

`--end 1.21` 只是为了在这一步收下时多看几步，不改别的参数。不加 attempt、不加次数、不捕获异常。

- **H2（两边一样的部分）**：`first_switch_diff 0`，第一行仍是 `switch k=1 dpsi=1.046e+01 dI=3.653e-04 eps=1.0e-05`（§0.6 最后一条）。`pre_switch_diff 0`：表头和 1.1980000000000002 s 以前 600 行逐字节相同。第一行 `swloc` 的 `limR`/`limZ` 可以不同（`geo` 由钉过的 ψ 算），不比。不成立就停，退回 §2。
- **H3（冻结还在）**：`dI_nonzero` 等于 attempt 数（1 或 2）。
- **H4（场确实加上了）**：`swvf k=` 的行数等于 `^switch` 的行数；`g0_pos` 等于这个行数；`g_ratio_max ≤ 1e-8`（三次样条对线性和 `R²` 项是精确的，第一遍以后梯度只剩舍入）。`brad`、`bvert` 都是有限数。不成立就停，退回 §2，写出那几行。
- **H5（主判据）**：1.200 s 这一步收下，当且仅当某一次 attempt 的最后一行 `switch` 的 `dpsi < 1e-5` 并且 `k ≤ 200`。每次以 `break` 收下的 attempt 各有一行 `swvf end`，history 里有 1.2000000000000002 s 那一行，`eq_mode` 是 `free`。
- **H6（不收未收敛的步）**：如果两次 attempt 都在第 200 次时 `dpsi ≥ 1e-5`，必须恰好一行 `stopped: RuntimeError: equilibrium outer iteration did not converge (last eps 1.000e-05)`，`swvf end` 的行数等于以 `break` 收下的 attempt 数（可以是 0），history 最后一行 `t_s` 是 `1.1980000000000002`。收下了一个 `dpsi ≥ 1e-5` 的步算 H6 不对：停，退回 §2。
- 停的原因如果是别的 `RuntimeError`（`free-boundary equilibrium left the vessel`、`... without the virtual field`、`no plasma current on the previous surfaces`），原样记下，按 §4 的 C 写，不处理。

## 4. 结局

只有三种，按哪一种写，就照哪一种写进说明。

- **A：H5 对，这一步收下了。** 记：在哪次 attempt、第几次收下；收下那一行 `switch` 和对应的 `swvf` 原样；`swvf end` 一行原样；那一步的 `resid` 和 `summary.json` 的 `flux_resid_max`（导体冻结带来的，不是门槛）；`seed`、`stopped` 两行；1.202–1.21 s 各行的 `t_s`、`Ip_A`、`a_m`、`Rmin_m`、`Rmax_m`、`n_outer` 原样抄，**不判** G2/F3/F4，不往 4.0 s 跑。1.202 s 以后哪一步停了，原样记下停的原因，不处理。
- **B：H6 那一支，这一步仍没收下。** 记：两次 attempt 的 `dpsi` 最小值和它在第几次；最后五行 `switch`、最后三行 `swvf` 原样；第 100–200 次的 `dpsi` 最小、最大，和 S1o（`2.573e-02`–`1.436e+00`）、S1m（`0.2945`–`3.550`）并排写；`swvf` 的 `Raxis`、`Zaxis` 在第 100–200 次的范围。写一句「冻结导体并加上游虚拟场后 `dpsi` 仍未落到 1e-5 以下」。§2 的改动留在分支上（`switch` 为假时不起作用，H1 已证明），不再加第三处改动，不重画图。
- **C：停在别的 `RuntimeError`。** 记：那一行原样，停在第几次 attempt、第几次外迭代，它之前的最后五行 `switch` 和最后三行 `swvf`。改动留在分支上，不处理。

## 5. 说明新一节

`docs/iter-dina-py-75ma-ohmic-s1/说明.md` 末尾追加「1.200 s 切换外迭代加上游虚拟均匀场（S1p）」。原有各节不删不改。依次是：

1. 结论一句，按 §4 的 A、B 或 C。
2. §1 的全部打印和 P0a–P0e 的判定。
3. §0.1–§0.3 的两张表和「上游 1.200 s 切换循环的每一次 `ptoke1` 都加这个场，把磁轴钉在 (5.88 m, 0)」那句，原样；§0.2 对 S1o §0.6 的那句补充，原样。
4. §2 的 diff（`git diff da224fe HEAD -- cedes tests`），`pytest` 改前改后两行。
5. §3.1、§3.2 的全部打印，H1–H6 逐条判定。
6. §4 那一支的记录项。
7. §0.4、§0.5、§0.8，原样，不加新推断。

## 6. 完成的定义

- P0a–P0e 都对，或在第一条不对处停下并写明。
- `cedes/dina/ptoke.py` 只加了 `VirtualField` 和 `picard_update` 的那几行，`cedes/dina/a_dina.py` 只改了 §2.2 那几处，`tests/dina/test_ip_schedule.py` 只改了 §2.3 那三项；`cedes/` 其它文件、`tools/` 没有改动。`pytest tests/dina -q` 是 `55 passed`。
- H1–H4 都对；H5、H6 和 C 恰好一个成立。
- 提交 `cedes/dina/ptoke.py`、`cedes/dina/a_dina.py`、`tests/dina/test_ip_schedule.py`、`docs/iter-dina-py-75ma-ohmic-s1/说明.md` 到 `cursor/iter-dina-py-338e`，作者 `cursor-agent <cursor-agent@local>`。不提交 `runs/`，不开 PR，不合并。

## 7. 不在这一片做

- 在第 200 次收下，放回 ×1.5，改 `eps`，加次数或 attempt，换初值。
- 改 Picard 混合或 `0.33` 欠松弛，圆盘改均匀电流，把 `dpsi` 改成混合前的残差（上游 `:3058` 那种量法），加 `e_sep`。
- 加上游第二个 `ptoke1` 循环和它前面的 p′、FF′ 重算（§0.4）。
- 在 1.200 s 以后保留、衰减或清零虚拟场（§0.5），在切换以外的任何一步加它；在 `k=0` 铺电流之前先钉一次。
- 换参考点（只用 `read_data_c` 的 5.88 m、0），按 `spoint` 重置磁轴初值。
- 去掉或放宽冻结，在这一次外迭代以外冻结或钉导体，动 VS3/VS4、KMC 增益。
- 为了 `resid`/`flux_resid_max` 改任何东西，放宽任何门槛，重调任何参数。
- 1.21 s 以后，4–10 s，判 G2/F3/F4，重画图，给 history 加列，C++/Fortran，libdina。

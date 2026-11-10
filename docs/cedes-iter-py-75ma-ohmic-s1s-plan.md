---
cursor:
  subagentId: "bc-72be4a42-4966-582a-bf98-e34dfed03b2e"
---

# CEDES ITER 纯 Python：7.5MA_30ka_ohmic 第二十三份方案（S1s：读 `tpl_cal`、`ppx_pffx` 和 2005 循环里的 `gen`；负结果，不写实施）

对象：`meng-wiki/cedes` 分支 `cursor/iter-dina-py-338e`，基于 `011368a`（`011368a3768b70fb1129b5a492f35ed4a95686da`，S1r 记下负结果并退回代码）。仿真代码就是 `958f767`：1.200 s 切换那一步冻结导体、加虚拟场，收下时把场减掉。`cedes/dina/a_dina.py` md5 `548c8c108177e1808dc2591ec8409e51`，`cedes/dina/ptoke.py` `2ac88153e063288f17965fa0f8304e4b`，`tests/dina/test_ip_schedule.py` `6add7a0d7142e95e6b65a5462d378be1`；15MA md5 `8cc7c2482366783476a9fc72c319ff50`。S1r 的数字以 `docs/iter-dina-py-75ma-ohmic-s1/说明.md` 的「1.200 s 切换以后保留虚拟均匀场，按上游 ntay 钉三步再衰减（S1r）」一节为准；那次试验的输出 `runs/s1r_vf130` 不在分支上。上游是公开的 DINA-IMAS `release/3.4` @ `91f28d3a7a62abd267f8bd87d2c892b2962ac338`（`https://github.com/iterorganization/DINA-IMAS.git`，克隆在 `/tmp/dina`，`git rev-parse HEAD` 就是这个提交）。本文的上游行号都在这棵树上用 `sed -n` 逐行核过，没有用 `ref_simulator` 那份 fork 的行号。

本文只是计划。写本文时没有改仿真代码、没有跑放电、没有开 PR。**结论是负结果：找不出一处能单独解释外跑的 CEDES 不一致，所以没有实施一节。**

## 约束

S1r 的结果：虚拟场留在 ψ 里，1.202、1.204、1.206 s 在参考点钉住，之后每步乘 0.95、不再钉。钉住的三步里 `a` 停在 1.595 m，`Rmin` 4.105 m，`Rmax` 约 7.30 m，`Ip` 101–106 kA，`free`。1.208 s 停止钉。之后 `Rmax` 外跑：1.216 s `a=2.107`、`Rmin=4.105`、`Rmax=8.320`、`Ip=151 kA`、`free`；1.224 s `a=0.422`、`Rmin=7.520`、`Rmax=8.364`、`free`；1.226 s 进入椭圆支。1.30 s 的日志行是 `break 1.30s  Ip=0.086 MA  Rmin=7.765 Rmax=8.366 Te0=7129 eV  z_cur=0.244 a=0.300 n=1`。S1r 的判据 H7（1.200–1.300 s 每一行 `free` 且 `a>0.55`）不成立，改动已退回。

S1r 的退回不等于证明上游的衰减不对。S1r 打出的钉与 0.95 衰减和 S1r 引的上游行（`n_matlab_kav.f:1367-1370, 1382-1387`；`neq0_sep_lim_32.f:2895-2902`）一致（说明 S1r 一节 H4、H5 的比值）。本片只回答一件事：**停止钉以后，等离子体为什么约 8 ms 就跑到外限制器。** S1r 点名的下两处是 `tpl_cal` 和 `ppx_pffx`，本片读这两处，另外核对 2005 循环里的 `gen()` 在 1.208–1.224 s 是否更新线圈电流，以及 CEDES 有没有这一步更新。

冻结只留在切换那一步，不往后延；不收未收敛的步；不放回 eps ×1.5；不加第二个 `ptoke1` 循环；Picard 混合 0.5、圆盘均匀电流、混合前的 `dpsi`、`e_sep` 仍然关着。椭圆支只是 `a ≤ 0.55` 以后的后果，不作为改动对象。只写 Python。15MA 的列逐字节不变。

不做：§4 那些。不开 PR，不合并。

## 0. 依据

### 0.1 现象（说明 S1r 一节，`runs/s1r_vf130`）

| `t_s` | `Ip_A` | `a_m` | `Rmin_m` | `Rmax_m` | `Z_m` | `eq_mode` |
|---|---|---|---|---|---|---|
| 1.206 | 105991.6 | 1.595 | 4.105 | 7.295 | -0.00003 | free |
| 1.208 | 108754.8 | 1.603 | 4.105 | 7.311 | 0.0071 | free |
| 1.210 | 112321.1 | 1.627 | 4.105 | 7.359 | 0.0212 | free |
| 1.212 | 117762.0 | 1.688 | 4.105 | 7.481 | 0.0366 | free |
| 1.214 | 128381.2 | 1.836 | 4.105 | 7.777 | 0.0609 | free |
| 1.216 | 151382.5 | 2.107 | 4.105 | 8.320 | 0.0997 | free |
| 1.218 | 123294.3 | 1.735 | 4.885 | 8.355 | 0.1430 | free |
| 1.220 | 96390.1 | 1.233 | 5.891 | 8.357 | 0.1848 | free |
| 1.224 | 61549.3 | 0.422 | 7.520 | 8.364 | 0.2314 | free |
| 1.226 | 62412.8 | 0.386 | 7.594 | 8.365 | 0.2346 | ellipse |

1.208–1.216 s 里 `Rmin` 一直贴在内限制器，最外闭合面向外长到外限制器；1.218 s 起接触点换到外侧，等离子体靠外侧缩小。外跑和 `Ip` 上升同时发生，而且两者都在加速：`Ip` 每 2 ms 的增量依次是 2.8、3.6、5.4、10.6、23.0 kA。上游参考 Ip 在 1.30 s 是 0.209 MA，即 1.2–1.3 s 平均每 2 ms 约 2.2 kA。1.204–1.208 s 的 CEDES 增量（2.5、2.5、2.8 kA）和这个量级相当。

`Ip` 从 1.204 s 起由 `step_with_plasma` 解出（`a_dina.py:442-449` 的 `_upstream_tpl_A` 只给到 `k=52`，即 1.202 s）。等离子体那一行是 `circuit.py:41-45`：`(L_p + dt·R_p)·Ip + M_p·I = ψ_p,old + dt·R_p·I_bs`，`L_p` 是 `a_dina.py:105-106` 的 `μ0·R·(ln(8R/a) − 2 + li/2)`，`R = R_geo = 0.5·(Rmin + Rmax)`（`ptoke.py:345`）。用上表 1.208 s 和 1.216 s 两行：

| `t_s` | `R_geo` | `ln(8R/a)` | `R·(ln(8R/a) − 2)` |
|---|---|---|---|
| 1.208 | 5.7080 | 3.3496 | 7.7032 |
| 1.216 | 6.2124 | 3.1605 | 7.2098 |

不含 `li` 项时 `L_p` 降了 6.4%；含 `li/2` 项时，`li` 在 0.5–1.0 之间降幅是 2.3–4.0%。`Ip` 同期涨了 39.2%（`151382.5/108754.8 = 1.392`），所以 `L_p·Ip` 涨了 30% 以上。按 `circuit.py:45` 的守恒，这一部分只能由 `M_p·I` 变小（以及 `V·dt`、`R_p` 项）来补。也就是说，在 CEDES 里，`Ip` 的上升主要不是 `ln(8R/a)` 变小带出来的。说明 S1r 一节没有逐步打 `lp`、`M_p·I`、`ψ_p`、`V`、`rp`，已有的记录分解不了剩下那一部分。

### 0.2 2005 循环里的 `gen()`：上游每次 `ptoke1` 之后都更新导体电流，CEDES 有对应

上游 1.202–1.300 s 每步走 `equil`（S1r §0.2），`i_en2 ≥ 2` 时跳到 `2323`，进 2000/2005 两层循环：

- `n_matlab_kav.f:1479-1480`：`call ppx_pffx()`、`call ppx_pffx_corr2`；`:1512` `tpl_help=tpl`；`:1519` `2005 continue`；`:1541` `call ptoke1()`；`:1572-1573` `call shape_pfres()`、`if(i_gen.eq.0)call gen()`；`:1629` `if(it1.ne.0) go to 2005`；`:1631` `tpl=tpl_help`。
- `gen.f:573` `subroutine gen()`：`:653` `fu(i)=fu(i)-beta*(psp_gen(i)-psp_gen0(i))`，`:659` `fu(i+ncam)=fu(i+ncam)+vchopper(i)*100.*tay`，`:667` `t_gen(i)=t_gen(i)+a1_gen(i,k)*fu(k)`，`:673` `tcam(i)=t_gen(i)`，`:683` `pf(i)=t_gen(i+ncam)`。`a1_gen` 是 `inv_gen` 里 `a_gen(i,j)=pmj(i,j)`（`:1248`）加 `tay*rcam(i)*1.e5`（`:1250`）、`tay*pfres(i)*1.e5`（`:1274`）以后的逆。所以 `gen` 就是 `(M + dt·R)·I = M·I0 − Δψ_pl + V·dt` 的隐式 Euler。
- `psp_gen` 来自 `psp`、`plasma`，它们在 `pl_out`（`neq0_sep_lim_32.f:3641`、`:3652`）由这次 `ptoke1` 的电流密度 `F` 乘格林函数算出；`ptoke1_c` 在 `:165` 调 `cur_dens`、`:170` 调 `pl_out`。上一步的值由 `time_gen` 在步末写进 `psp_gen0`、`t_gen0`（`n_matlab_kav.f:2165`）。
- `i_gen` 是 `equil_c` 的实参，在 `equil` 里不在任何 common 里，`src/` 里只有 `n_matlab_kav.f`、`n_matlab_kav3.f` 出现它，没有一处赋值（`i_gen *=` 只命中 `:1577` 的注释）。和 S1o 读 `:611` 时一样，本文按 `i_gen=0` 读；这是和 `next2` 同一类的假定。

所以 1.208–1.224 s（`ntay` 4–12）的每一次 `ptoke1` 之后，上游都按最新的等离子体磁通隐式更新真空室和 PF 电流。

CEDES 在非切换步的每一次外迭代 `k` 都调 `step_with_plasma`（`a_dina.py:133`），`M_p = mutual_plasma(em, geo.j, ...)`（`:131`；`machine.py:261-269`，由电流分布乘格林函数，对应 `pl_out`）。导体行是 `A = M + dt·diag(R)`、`rhs = ψ_c,old + dt·V`（`circuit.py:44`），对应 `gen.f:653/659/667`。`I_hold` 只在 `switch` 时设（`a_dina.py:154`、`:147`）。**所以 CEDES 有这一步更新，这一项没有不一致**，也不需要把 1.200 s 的冻结延到后面。

两者只有顺序上的差别：上游在 2005 循环里固定 `tpl`（`:1512`、`:1631`），等循环收敛以后才由 `tpl_cal` 更新 `Ip`；CEDES 每个 `k` 联立解 `I` 和 `Ip`。方程相同时，两者收敛到同一个不动点。

PF 电压 `vchopper` 的来源不同：IMAS 版由 `pf_active` 的输入电压加 `get_contr_signals` 给出（`dina_imas.f90:848`、`n_dina_imas33.f:593`），CEDES 用 `drive(...)`（`a_dina.py:841`）。本片没有比较 1.2–1.3 s 两边的电压（§3 第 3 条）。

### 0.3 `tpl_cal`：上游的 Ip 方程和 CEDES 不是同一个表述

`n_matlab_kav.f:1796` `call map_ps()`，`:1811-1812` `tpl_in=tpl`、`call tpl_cal()`，`:1825` `err_tpl=dabs(tpl-tpl_in)/tpl`，`:1830` `if(err_tpl.gt.1.d-3.and.int_2000.lt.10)it1=1`，`:1832` `if(it1.ne.0)go to 2000`，`:1834` `goto 63`。

`ndop1_new2_400.f:298` `subroutine tpl_cal()`，`n_dif=0`（`n_matlab_kav.f:2591`），`next=1`（`:2427`）：

- `:372` `if(n_dif.eq.0)then`，`:375` `ZDM=tpl*4.*PI/( 10.*F(n) )`（UDM=0，给定电流）。
- `:379` `udd_ex=-(fdd-fdd0)/(tay*100.)`，`:381` `udd=udd_ex`。
- `:415` `if(ntay.gt.next)then`，`:418` `UDM=4.*PI/( 10.*PLL*f(n) )`，`:419` `ZDM=UDM*(-DMN(n)+pll0*tpl0+udd*tay*100. )`。
- `:424` `CALL DIFMF_1()`，`:433` `tpl_tor=-coef*c2(n)*psi(n)`，`:434` `if(ntay.gt.next)tpl=tpl_tor`。
- 步末 `ndop1_new2_400.f:1839-1840`、`:1842` 写 `pll0=pll`、`tpl0=tpl`、`fdd0=fdd`。

`ntay=2`（1.204 s）起，`Ip` 是一维磁通扩散 `DIFMF_1` 在混合边界条件下解出的边界电流。边界条件把 `pll·Ip`、外部磁通 `fdd` 和边界上的扩散磁通 `DM(n)` 连起来。`pll` 和 `fdd` 都由 `pl_integ`（`neq0_sep_lim_32.f:3831`）在每次 `ptoke1` 里重算（`:139` `call pl_integ()`）：

- `:3865` `work(kk1)=pspl(kk)`，沿边界点取平均，`:3917` `pll=fpl*2.*pi/tpl`。也就是等离子体自身磁通在真实边界上的平均除以 `Ip`。
- `:3927` `work(kk1)=psext(kk)`，同样沿边界取平均，`:3949` `fdd=2.*pi*fpl`。也就是外部磁通在边界上的平均。

虚拟场只加进 `psi`（`:2733` `psi0=pspl(kk)+psext(kk)`，`:2736`、`:2784-2785`、`:2901-2902` 都写 `psi(i,j)`）。`src/scenario/*.f` 里没有一行把 `brad`、`bvert` 加进 `psext` 或 `pspl`。所以 `fdd`、`pll` 不含场。CEDES 的 `M_p·I` 也只含导体（场只进 `picard_update` 的 `psi_ext`，`ptoke.py:496`）。这一点两边一致。

不一致在于：上游用**真实边界上**的自身磁通（`pll`）和外部磁通（`fdd`）作边界条件，内部磁通由 `DIFMF_1` 扩散；CEDES 用解析的 `L_p(R_geo, a, li)` 和**按电流加权**的外部磁通 `M_p·I`（`machine.py:268`），内部磁通只在 `li/2` 里。1.208–1.216 s 的边界从 4.1 m 一直伸到 8.3 m，边界平均和电流加权会有明显差别，而且差别随外跑变化。

这一处**不能定为唯一的不一致**，理由有三：

1. §0.1 只说明 CEDES 里 `Ip` 的上升主要来自 `M_p·I`（或 `V`、`R_p`），没有说明上游的 `fdd`、`pll` 在同样的位移下会怎样变。没有边界上 `psext`、`pspl` 的数值，就定不了方向。
2. `DIFMF_1_c`（`ddunew0.f:14` 起）本片只读了公共块和开头，`UDM`、`ZDM` 怎样进入三对角方程，`ptor` 在 `ntay.gt.next` 时的作用，都还没读。说不清上游的 `Ip` 对边界长大有多敏感。
3. 要换成上游的表述，至少要同时动三处：沿边界求平均的 `pll`/`fdd`、`DIFMF_1` 的边界条件、扩散磁通剖面。这不是一处改动；而且一旦有一处做得不一样，比较就没有意义。

### 0.4 `ppx_pffx`、`ppx_pffx_corr2`、`cur_dens`：电流形状也不是同一个表述

- 每次进 2000 循环，`n_matlab_kav.f:1479-1480` 都调这两个子程序。`ndop1_new2_400.f:1929` `dpoa= (dm0(i)-dm0(1))/(dm0(n)-dm0(1))`，`:1975-1976` 用 `feet_p` 把 `pp`、`pff` 按 `sqrt(dpoa)` 插值到平衡网格 `a(i)`，`:1994-1995` 在边界置 `ppx(n)=0.d0`、`pffx(n)=0.d0`。`ppx_pffx_corr2_c` 的 `:4489` `c_pol=0.8`：外 20% 先线性拉到平均值，再线性降到 0。
- `cur_dens`（`neq0_sep_lim_32.f:4082`）在 `i_old=0` 时走 `:4292` `call cur_den_p(...)`，`:5682` `f_pp=-PPRIME*r/rS0`，`:5684` `f_pff=-0.5d0*FPRIME*rS0/r`。上游的电流密度是 `R·p′(ψ_N) + FF′(ψ_N)/R`，每次 `ptoke1` 都在新的 ψ 上取值。
- CEDES 的 `_paint`：`ptoke.py:380` 由 ψ 算 `rho_g`，`:384` `j_prof = np.interp(rho_g, rho, j_of_rho)`，再整体缩放到 `Ip`（`:500`）。这是纯磁面函数，没有 R 因子。

差别是真实存在的，但方向定不了。少了 `R·p′` 会少一份往外的权重；少了 `FF′/R` 的 `1/R` 会多一份往外的权重。哪一份占主导，取决于这一窗的 βp，也就是 p′ 和 FF′ 的比例。S1r 1.30 s 的 `Te0` 是 7129 eV，`Ip` 只有 86 kA，βp 可能很大，但说明里没有打 p′、FF′ 的拆分。上游的 `pp`、`pff` 本身又来自输运压力和扩散电流（`pff_corr`，`ndop1_new2_400.f:652`、`:747`），这两条本片没读。所以这一处也不能定为唯一原因。

### 0.5 为什么写成负结果

本片读完以后，结论是：

- `gen()` 这一项没有不一致（§0.2）。
- `tpl_cal`（§0.3）和 `ppx_pffx`/`cur_dens`（§0.4）各有一处真实的表述差别，但都没有能定方向的数，也都不是单独一处的改动。
- 两边的 PF 电压来源不同，没有比较（§0.2 末）。

按约束，说不出唯一的那一处，就不写实施，也不去挑已经关着的约束（Picard 混合 0.5、圆盘均匀电流、混合前的 `dpsi`、`e_sep`、eps ×1.5、第二个 `ptoke1` 循环、把冻结往后延、椭圆支）来顶替。

## 1. 只读核对

不重跑放电，不改代码。下面的命令只用来复核本文引用的行。

```bash
git rev-parse HEAD
git diff --stat 958f767 HEAD -- cedes tests tools
md5sum cedes/dina/a_dina.py cedes/dina/ptoke.py tests/dina/test_ip_schedule.py
sed -n '105,106p;126p;131p;133p;147p;154p;204p;442p;448p;841p;844p' cedes/dina/a_dina.py
sed -n '345p;380p;384p;496p;500p' cedes/dina/ptoke.py
sed -n '261p;268,269p' cedes/dina/machine.py
sed -n '41,45p' cedes/dina/circuit.py

D=/tmp/dina; S=$D/src/scenario
git -C $D rev-parse HEAD
sed -n '1479,1480p;1512p;1519p;1541p;1572,1573p;1629p;1631p;1796p;1811,1812p;1825p;1830p;1832p;1834p;2165p;2427p;2591p' $S/n_matlab_kav.f
sed -n '573p;653p;659p;667p;673p;683p;1248p;1250p;1274p' $S/gen.f
sed -n '298p;372p;375p;379p;381p;415p;418,419p;424p;433,434p;1839,1840p;1842p;1929p;1975,1976p;1994,1995p;4489p' $S/ndop1_new2_400.f
sed -n '96p;139p;165p;170p;2733p;2736p;3641p;3652p;3865p;3917p;3927p;3949p;4292p;5682p;5684p' $S/neq0_sep_lim_32.f
sed -n '848p' $D/imas/iwrap/dina_imas/dina_imas.f90
sed -n '593p' $S/n_dina_imas33.f
grep -rln 'i_gen' $D/src | sort
grep -n 'i_gen *=' $S/*.f
grep -c 'psext.*brad\|psext.*bvert' $S/*.f | grep -vc ':0$'
```

预测（逐条写「对」或「不对」）：

- **P0a**：`HEAD` 是 `011368a3768b70fb1129b5a492f35ed4a95686da`（加上本文这次提交以后看 `HEAD~1`）。`git diff --stat` 没有输出。三个 md5 依次是 `548c8c108177e1808dc2591ec8409e51`、`2ac88153e063288f17965fa0f8304e4b`、`6add7a0d7142e95e6b65a5462d378be1`。`a_dina.py` 依次打出 `def _lp(R, a, li) -> float:` 和 `return float(MU0 * float(R) * (np.log(8.0 * float(R) / max(float(a), 1.0e-3)) - 2.0 + 0.5 * float(li)))`、`vfield = VirtualField(em, 5.88, 0.0) if switch else None`、`Mp = mutual_plasma(em, geo.j, max(abs(float(Ip)), 1.0))`、`I_new, Ip_new, _pc, _pp = step_with_plasma(`、`I_new, Ip_new = I_hold, float(ip_fixed)`、`if switch and I_hold is None:`、`psi = psi - vfield.psi`、`def _upstream_tpl_A(t_new: float) -> float | None:`、`if k == 51 or k == 52:`、`V = drive(t, dt, Ip, kappa, geo.Rmin, geo.Rmax, gap4, float(geo.z_cur))`、`if t + dt < 1.2 or not geo.diverted and geo.a <= 0.55 and t < 1.5:`。`ptoke.py` 依次打出含 `R_geo=0.5 * (rmin + rmax)` 的行、`rho_g = np.sqrt(np.clip((geo.psi_a - psi) / span, 0.0, 1.0))`、`j_prof = np.interp(rho_g, rho, j_of_rho)`、`psi_ext = psi_cond if vfield is None else psi_cond + vfield.psi`、`j = painted * (abs(float(Ip)) / total)`。`machine.py` 打出 `def mutual_plasma(...)`、`coupled = np.tensordot(em.G, weight, axes=([1, 2], [0, 1]))`、`return TWOPI * coupled / float(Ip)`。`circuit.py` 打出 `A[n, :n] = mutual` 到 `rhs[n] = float(psi_p_old) + ...` 五行。
- **P0b（上游）**：`HEAD` 是 `91f28d3a7a62abd267f8bd87d2c892b2962ac338`。`n_matlab_kav.f` 依次打出 `call ppx_pffx()`、`call ppx_pffx_corr2`、`tpl_help=tpl`、`2005	continue`、`call ptoke1()`、`call shape_pfres()`、`if(i_gen.eq.0)call gen()`、`if(it1.ne.0) go to 2005`、`tpl=tpl_help`、`call map_ps()`、`tpl_in=tpl`、`call tpl_cal()`、`err_tpl=dabs(tpl-tpl_in)/tpl`、`if(err_tpl.gt.1.d-3.and.int_2000.lt.10)it1=1`、`if(it1.ne.0)go to 2000`、`goto 63`、`call time_gen()`、`next=1`、`n_dif=0`。`gen.f` 依次打出 `subroutine gen()`、`fu(i)=fu(i)-beta*(psp_gen(i)-psp_gen0(i))`、`fu(i+ncam)=fu(i+ncam)+vchopper(i)*100.*tay`、`t_gen(i)=t_gen(i)+a1_gen(i,k)*fu(k)`、`tcam(i)=t_gen(i)`、`pf(i)=t_gen(i+ncam)`、`a_gen(i,j)=pmj(i,j)`、`a(i,i)=a(i,i)+tay*rcam(i)*1.e5`、`a(i+ncam,i+ncam)=a(i+ncam,i+ncam)+tay*pfres(i)*1.e5`。`ndop1_new2_400.f` 依次打出 `subroutine tpl_cal()`、`if(n_dif.eq.0)then`、`ZDM=tpl*4.*PI/( 10.*F(n) )`、`udd_ex=-(fdd-fdd0)/(tay*100.)`、`udd=udd_ex`、`if(ntay.gt.next)then`、`UDM=4.*PI/( 10.*PLL*f(n) )`、`ZDM=UDM*(-DMN(n)+pll0*tpl0+udd*tay*100. )`、`CALL DIFMF_1()`、`tpl_tor=-coef*c2(n)*psi(n)`、`if(ntay.gt.next)tpl=tpl_tor`、`pll0=pll`、`tpl0=tpl`、`fdd0=fdd`、`dpoa= (dm0(i)-dm0(1))/(dm0(n)-dm0(1))`、两行 `call feet_p(...)`、`ppx(n)=0.d0`、`pffx(n)=0.d0`、`c_pol=0.8`。`neq0_sep_lim_32.f` 依次打出 `call psi_tot()`、`call pl_integ()`、`call cur_dens(n,al1,f)`、`call pl_out(f)`、`psi0=pspl(kk)+psext(kk)`、`psi(i,j)=omega*psi0+(1.-omega)*psi_g(i,j)`、`plasma(k)=fpl*coef1`、`psp(k)=fpl*coef1`、`work(kk1)=pspl(kk)`、`pll=fpl*2.*pi/tpl`、`work(kk1)=psext(kk)`、`fdd=2.*pi*fpl`、`call cur_den_p(f00,f_pp,f_pff,i,j,psix)`、`f_pp=-PPRIME*r/rS0`、`f_pff=-0.5d0*FPRIME*rS0/r`。IMAS 两行是 `call get_contr_signals(vchopper)` 和 `vchopper(i) = tpl_dir*vchopper_xx(i)/pf_turns(i)`。`i_gen` 只出现在 `n_matlab_kav3.f`、`n_matlab_kav.f`；`i_gen *=` 只命中 `n_matlab_kav.f:1577` 的注释 `c	print *,' i_gen===',i_gen`，没有赋值。最后一条 `grep` 是 0。

P0a、P0b 有一条不对，就把对不上的行原样记下；本文 §0 里引用那一行的结论随之作废，不改代码。

## 2. 结论

负结果。停止钉以后约 8 ms 外跑到外限制器，本片说不出一处能单独解释它的 CEDES 不一致：

- 2005 循环里的 `gen()` 在 1.208–1.224 s 每次 `ptoke1` 之后都更新线圈和真空室电流，CEDES 每次外迭代的 `step_with_plasma` 有同样的更新。这一项不是原因。冻结不延。
- 上游 1.204 s 以后的 `Ip` 由 `tpl_cal`/`DIFMF_1` 按真实边界上的 `pll`、`fdd` 解出；CEDES 用解析的 `L_p` 和按电流加权的 `M_p·I`。CEDES 里 `Ip` 涨 39% 中，`ln(8R/a)` 只占很小一部分（§0.1），但上游在同样位移下的方向没有数。
- 上游电流密度是 `R·p′ + FF′/R`，边界置零并平滑；CEDES 是不带 R 的磁面函数。方向取决于 p′/FF′ 比例，没有数。

本片没有实施一节，不改 `cedes/`、`tests/`、`tools/`，不跑放电。

## 3. 还没读的

1. `DIFMF_1_c`（`ddunew0.f:14` 起）的方程主体：`UDM`、`ZDM` 怎样进入边界行，`ntay.gt.next` 时 `ptor` 的作用，`psi(n)`、`c2(n)` 怎样得到。不读这一段，就判断不了上游 `Ip` 对边界长大的响应。
2. `pl_integ` 用的边界点：`ptoke1_c` 里的 `bound_coor`、`xbound`/`ybound` 怎样取，限制器位形下是否覆盖整条最外闭合面；以及 `boxda` 的插值。
3. 7.5MA_30ka_ohmic 1.2–1.3 s 上游的 PF 电压：`dina_imas.f90:840-848` 从 `pf_active` 读什么，由哪份输入给出；和 CEDES `drive`/KMC 在同一窗里给出的电压对照。
4. `pp`、`pff` 在两步之间怎样更新：`pff_corr`（`ndop1_new2_400.f:652`、`:747`）、`pp_calc`、`DOPP_kav`；1.2–1.3 s 的 p′/FF′ 比例。
5. CEDES 这一侧缺记录：S1r 没有逐步打 `lp`、`M_p·I`、`ψ_p`、`V·dt`、`rp·dt`，§0.1 里 `Ip` 上升的那一部分分解不了。要不要先加只打印的诊断，留给下一片决定，本文不写。

## 4. 不在这一片做

- 改仿真代码、跑放电、开 PR、合并。
- 把 1.200 s 的冻结延到后面的步；在第 200 次收下或收未收敛的步；放回 eps ×1.5；加第二个 `ptoke1` 循环。
- 打开 Picard 混合 0.5、圆盘均匀电流、混合前的 `dpsi`、`e_sep`。
- 改椭圆支的 `t + dt < 1.2`、`0.55`、`1.5`、`found.a > 0.3`。
- 只放回 S1r 的场衰减而不配上一处已经能说清的不一致。
- 换 `_lp`、`M_p`、`step_with_plasma` 或 `_paint` 的表述（§0.3、§0.4 只记下差别，不选其中一处）。
- C++/Fortran，1.30 s 以后，15MA 的任何列。

## 5. 完成的定义

- 本文以一次提交加到 `cursor/iter-dina-py-338e`，作者 `cursor-agent <cursor-agent@local>`，只含 `docs/cedes-iter-py-75ma-ohmic-s1s-plan.md`；同一份文件写到 Project store 的 `docs/cedes-iter-py-75ma-ohmic-s1s-plan.md`。
- `git diff --stat 958f767 HEAD -- cedes tests tools` 没有输出。
- 不开 PR。

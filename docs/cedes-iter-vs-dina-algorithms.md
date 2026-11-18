# CEDES for ITER 与这一版 DINA：除控制器以外的算法

写给 Meng。任务 CD-157。只对照平衡、输运、电流扩散和每一步的调用顺序。控制器（`t15_2.c`、KMC、电压饱和、垂直稳定、间隙）整段不写。工作流里只标出电压在哪一步交出去。

方程只写这次对着源码读到的式子。没逐行核对的代数，文中标成「未逐行核对」，不当成已经相同。

## 对照的是哪一版

主对照是 Scenario_1a 这一棵 CEDES，因为它的放电走的是自由边界平衡、一维能量和电流扩散，而且是三棵工作树里最新的。

| | 分支 | commit |
|---|---|---|
| 主对照 | `cursor/iter-scenario-1a-4000ms-8f51` | `91a2b7f6a9cf22115f45f3141f2be368069c6298` |
| 欧姆线 | `cursor/iter-dina-py-338e` | `49816fff2b8b1235a0872c91c465a2fc2cd65449` |
| 中间一棵 | `cursor/iter-scenario-1a-committed-read-343e` | `1c71c78480046470e4a6b94cf4db94d591ec42c6` |

工作树分别在 `/home/nkuai/data/workarea/cedes-iter-1a-4000ms-8f51`、`cedes-iter-dina-py-338e`、`cedes-iter-scenario-1a-343e`。配置以 `configs/iter_15MA_40ka.yaml` 为准：`scenario.ramp_model: dina`，`scenario.control: prescribed`。

三棵树的 `cedes/equilibrium/`、`cedes/cde/`、`cedes/transport/energy.py`、`cedes/transport/density.py`、`cedes/coupling/step.py`、`cedes/iter_discharge.py` 源文件相同。欧姆线和 Scenario_1a 的差别只在并行的 DINA 移植包 `cedes/dina/`（`a_dina.py`、`ptoke.py`、`transport.py`、`circuit.py`、`bdiag.py`）。Scenario_1a 的放电不调用 `cedes/dina/a_dina.py` 里的 Picard 步，而走 `iter_discharge.run` 加 `coupling.step.advance`。343e 相对 8f51 只差 `a_dina.py`、`ptoke.py`、`transport.py`。移植包改了什么，放在文末，不拿来代替主方程。

DINA 以 `/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow` 为准，含未提交改动。HEAD 是 `ce65c8485f13950c39109fe85b46673c328c2808`，分支 `cursor/cs1-eob-turns-fix-21c9`。算例数据是这棵树里的 `machines/iter/15MA_40ka/dina_data.dat`：`tay = 2.0` ms，`tt_kavin = 3500` ms，`rs0 = 620` cm，`bt0 = 53`。时间 `tt` 的单位是毫秒。

## 本地改动里，哪些改了求解

这三处是工作区里还没提交的 Fortran，而且改的是分支或读入，不是控制器：

1. **燃尽闩锁关掉。** `n_matlab_kav2.f` 里，CS1 每匝电流 `cs1_help` 低于 `CS1_eob` 且 `tt > dt_contr_hl` 时，原来会置 `k_CS1`、`tt_eob`、`tt_dw`，`equil2` 随后按爬降走（加热项 `emoe`、H 到 L 的标志跟着变）。现在只调用 `cs1_eob_skipped`，不改这三个量。`pf_turns(3) ≤ 1` 时，每匝电流改用 `control_init_1.dat` 里 CS1 的匝数来除。求解顺序没变，越过阈值之后走的输运分支变了：留在燃烧支路，不进爬降。
2. **磁轴参考钉住。** `n_matlab_kav.f` 在 `tt > t_end − 0.5·tay` 的自由边界交接处强制 `kzref = 1`、`krref = 1`。后面原来会在 `ntay > next2+1` 且 `i_con ≠ 3` 时把这两个标志清零；现在还要求 `key_equil` 为 2 或 3。交接时 `key_equil` 被写成 0，所以这条 ITER 路径上清不掉。`kzref`/`krref` 是平衡迭代里把柱位置拉向参考的虚场开关，清不掉就改变 Grad–Shafranov 的迭代，不是只改输出。
3. **杂质段读数退回，以及爬降起点。** `dina_standalone_init.f` 在读 `R_ves, a_ves, e_ves, psi_n` 失败时 `backspace(49)` 并把这四项置 0。ITER 的 `dina_data.dat` 在这里接着是加热表的标题；不退回就会把标题吃掉，后面的表错位。这不改方程形式，改的是实际读进能量方程的表。同一文件末尾把 `tt_dw` 置成 `1e10`，避免 `equil2` 一开始就落在爬降。

`python/core/controller.py`、`src/controllers/kmc/t15_2.c`、`libdina.so` 也有未提交改动，按控制器排除，下面不写。

`dina_data.dat` 里 `k_ener_ext k_dens_ext k_ajb_ext` 是 `1 1 1`。standalone 初始化把这三个数读进哑变量后丢掉，`k_ener_ext_c16` 保持 0，`a_dina.f` 再把 `k_ener_ext` 设成这个 0。因此 `ENERGY_corr`、`dens_corr`、`ajb_corr`（把 Te、Ti、密度、自举和电导率整段换成外部数组）在这一版不执行。下面写的是内部的 `ENERGY` 和 `DIFMF_3`。

## 1. 从真空到自由边界的时间顺序

两边都没有一个函数同时叫 `equil` 和 `equil2`。DINA 用这两个子程序分段；CEDES 用真空积分、零维、一次静态平衡、再进入二维步。

### DINA

`a_dina.f` 的 `dina2` 每个时间步做一次选择，然后 `ntay` 加 1、`tt` 加 `tay`（15MA 算例是 2 ms）：

- `tt ≤ 3500` ms：`omega = 1`，调用 `equil`（`n_matlab_kav.f` 的 `equil_c`）。这一段是零维能量和粒子，平衡先用圆截面，临近交接再改自由边界。
- `tt > 3500` ms：`omega = 0.33`，调用 `equil2`（`n_matlab_kav2.f`）。这一段是一维能量和粒子，再做自由边界。`ih_imas = 4` 时，切换后的第一步会先以 `omega = 0.5` 调一次 `equil3`；这一版 standalone 是否把 `ih_imas` 设成 4，这次没核对，不把 `equil3` 写成一定会走。
- `k_jetto = 1` 会把 `k_ener` 置 0。standalone 这条路径上 `k_ener` 在 `equil` 的初始化里被写成 1（`n_matlab_kav.f` 约 2609 行），所以 `equil2` 走 `ENERGY`，不走 `prof_astra`。
- `tt > t_end + tay` 之后才调用 `separ_coor` / `get_gaps`。间隙本身属于控制器一侧，这里只说明它在物理步之后。

`equil` 里圆截面和自由边界的交接：

- 早期调用 `ptoke0`（`neqm.f`）。它在 `(r0, z0)` 上放一个半径 `eu` 的圆盘，盘内电流密度取 `tpl / (π eu²)`，盘外为 0，再乘 `al1 = tpl / TOK` 使离散电流等于 `tpl`。`COEF = 10/(4π)`。边界上的等离子体极向磁通由这个电流经过格林函数得到。这是固定形状的电流盘，不是自由边界的 Grad–Shafranov。
- 当 `tt > t_end − 0.5·tay`，`equil` 置 `key_equil = 0`、`i_en2 = 1`，并按上一节钉住 `kzref`、`krref`，跳到标号 1001。1001 之后继续在 `equil` 内部做 `ptoke1` 自由边界，此时仍是零维输运，还没进入 `equil2`。`t_end` 的具体毫秒数这次没有从算例文件里单独摘出来。

`equil2` 从 3500 ms 起一直用 `ptoke1`。外层标号 2000 最多 10 次；每次里面标号 2005 调 `ptoke1`，`it1 ≠ 0` 就再来，内层次数超过 50 则离开并放大收敛阈 `eps2`。`it1 = 0` 才离开内层。离开后做密度、`ENERGY`、`DOPP`（里面是电流扩散）、电路。顺序见第 5 节。

### CEDES 对应的是哪一段

入口是 `cedes/iter_discharge.py` 的 `run`。没有名为 `equil` / `equil2` 的函数。按 `iter_15MA_40ka.yaml`：

| 时段 | 步长 | 在做什么 | 对应 DINA |
|---|---|---|---|
| 0 到 `t_vacuum_s = 1.1` s | `vacuum_ms = 2` | 已知线圈电流驱动，被动电流由 `startup/vacuum.py` 的 `integrate(M_ee, R_e, I_known)` 积分。无等离子体 | DINA 的击穿前真空，这次没有逐行对上 DINA 的真空电路 |
| 1.1 s 到 `t_eq_s = 1.2` s | 同样 2 ms | 零维。`Ip` 从 0 线性到 `sc.ip_A(t_eq)`。能量和粒子走 `step_zerod_dina` | 对应 `equil` 里的零维，时间窗口不同：DINA 零维一直到 3.5 s |
| 正好 1.2 s | 一次，不推进时间 | `_solve_bc_trans`：16 步 Picard（混合 0.25，λ 把 `Ip` 缩到目标），再 `startup/initial_eq.evaluate` 做 Newton（`max_newton = 10`，`accept_rms = 3e-2`） | 对应 `equil` 在 `t_end` 附近切到 `ptoke1` 的那一下。DINA 的圆盘 `ptoke0` 在 CEDES 里没有同名函数；零维只用场零点处的小半径，不在网格上解那个均匀电流盘 |
| 1.2 s 到 `t_2d_s = 3.5` s | `phase_c_ms = 2` | 已经是自由边界二维步，但温度保持零维平均值铺成的固定形状（`_frozen_temperature` 的 `phase_c` 分支不推进 Te、Ti） | 最接近 `equil` 后半段：自由边界加上仍是零维的能量。DINA 这段仍在 `equil` 里，到 3.5 s 才换函数 |
| 3.5 s 到 `tt_rampup_s = 75` s | `ramp_ms = 8` | `advance`，温度从这里开始演化（`t_temp_on_ms = t_2d·1000`） | 对应 `equil2` |
| 75 s 之后 | `flat_ms = 50` | 同一个 `advance`，只是步长改为 50 ms | `equil2` 继续，DINA 步长仍是 `tay`（2 ms），另有 `tay_simul = 10` ms，它在哪一步替换 `tay` 这次没核对 |

网格：CEDES 这一份配置是 `nR = 65`、`nZ = 129`，电流扩散 41 个均匀 `ρ` 节点。DINA 的极向磁通数组是 `psi(nr, nz)`，编译期常数在这次打开的 `parf0` 里只看到径向输运 `npo = 310`、极向 `ntet = 134`；`nr`、`nz` 的具体数在网格文件里，这次没有写成一个整数。

电压交给控制器的位置，只记这一句：DINA 的 `python/core/workflow.py` 在 `dina.step` 之前调用控制器，把 `pf_voltages` 传进去。CEDES 这份 `iter_15MA_40ka.yaml` 的 `scenario.control` 是 `prescribed`，十一个线圈电流直接取 `scr_data.dat`，这一步不把电压交给控制器。`control: voltage` 的配置才会在 `advance` 之前形成电压；那条路径的控制器本身不展开。

## 2. 平衡方程

两边解的都是固定 `(R, Z)` 网格上的 Grad–Shafranov 方程。未知量都是极向磁通。差别在迭代、右端从哪来、以及磁轴是否被参考点拉住。

### DINA，`ptoke1`

`neq0_sep_lim_32.f` 的 `ptoke1`：

- 未知量是网格上的 `ψ(i,j)`。等离子体电流由 `ppx`、`pffx` 给出，二者是极向磁通坐标上的 `p'` 和 `FF'` 表，用 `feeti` 插值。表由 `ppx_pffx` 从输运网格上的 `pp`、`pff` 重采样得到。
- 外部磁通是线圈格林函数 `FLUXARR` 乘线圈电流，加上容器 `vesarr` 乘被动电流。
- 混合：`ψ = omega · ψ_new + (1 − omega) · ψ_old`，其中 `ψ_new` 是等离子体贡献加外部贡献。`equil` 里 `omega = 1`（新值全收），`equil2` 里 `omega = 0.33`。
- 离散因子 `COEF = 10/(4π)`，长度按厘米这一套 cgs 习惯。右端和边界值的完整差分格式这次没有从 `ptoke1` 整段抄出。
- 自由边界：电流只铺在最后闭合磁面以内，磁面由这次求解的 `ψ` 决定，再和限制器比较。内层以 `it1 = 0` 为收敛；收敛判据 `eps2` 初值在 `equil` 初始化里是 `1e-5`，内层超过 10 次后 `eps2` 乘 1.5。外层 `int_2000 < 10`。
- 磁轴：`kzref`、`krref` 非零时，迭代用径向/垂直虚场把柱拉到 `rref`、`zref`。本地改动让这个钉在自由边界交接之后保持打开。这不是 KMC。

`pp`、`pff` 在 `pp_calc` / `pff_calc` 里由压强和电流剖面组成。这两个子程序的逐行公式这次没读，所以不写 `p'`、`FF'` 的具体组合式。

### CEDES，`equilibrium/residual.py` 和 `poisson.py`

一个映射求值里：

- 未知量仍是 `ψ`。`ψ = ψ_pl + ψ_ext`。`ψ_ext` 由主动线圈和被动导体的格林函数乘电流。`ψ_pl` 的边界来自边界格林函数乘等离子体电流，内部用 `PoissonSolver.solve_dirichlet`。
- 离散算子是固定网格上的 Lackner DST-I。内部右端是

```text
−ΔR² μ0 R j_φ
```

- 掩模内

```text
j_φ = R p' + FF' / (μ0 R)
```

掩模外为 0。`scale = "ff"` 时 λ 只乘 `FF'`，`p'` 由动力剖面定死；`scale = "both"` 时 λ 乘整份电流。放电约束用的是前者。
- 剖面按 `s = √ψ_N` 制表。轴附近用 `S_AXIS = 0.06` 把 `s` 改成在轴上平坦的 `s_eff`，避免 `dj/dψ` 在轴上发散。
- 自由边界：`find_critical` 找轴和 X 点，`lcfs_and_mask` 给出最后闭合磁面和掩模。Newton 内部掩模是冻住的（`apply_map_frozen`），因为对洪水填充求导会让电路雅可比不能用。轴取离冻结轴最近的网格点。
- 内层是 `equilibrium/newton.py` 的 Newton–Krylov（GMRES，带回溯）。这一份配置 `newton_max_iter = 12`，`tol = 1e-6`。
- 外层 `solver.outer: anderson`：先 Anderson（实现里的历史长度和阻尼在 `step.py` 的外层循环，这次引用的是函数说明：对整个映射做不动点），再阻尼 Picard。配置 `outer_max_iter = 12`，`outer_accept = 0.08`，相位 C 把接受阈收到 `min(该值, 0.02)`。收敛后整份提交，混合系数是 1。`legacy` 外层才是一次几何、`FF'` 滞后、`commit_mix` 默认 0.25；这份 ITER 配置不走 `legacy`。
- 1.2 s 那一次静态平衡是另一套：16 次 Picard、混合 0.25，然后最多 10 次 Newton。那一次不在每个时间步里重复。

符号：文件里 `Bt < 0`、等离子体电流为正。CEDES 把 `sign_ip` 取 `+1`，`F_edge = |R0 Bt|`，`p'` 和 `FF'` 为正，使轴是 `ψ` 的极大。

### 这一节对不齐的地方

- DINA 的内层是欠松弛 Picard，`omega` 在零维段为 1、在一维段为 0.33，靠 `it1` 停。CEDES 的内层是冻住掩模上的 Newton–Krylov，外层才是 Anderson 加阻尼 Picard，提交时不混合。
- DINA 用 `kzref`/`krref` 把磁轴拉向参考点，而且这一版交接之后不松开。CEDES 的轴由 `ψ` 的临界点决定。`step.py` 里另有限制器接触掩模的钉住，那是接触补救，不是同一套虚场。
- DINA 的 `p'`、`FF'` 在进 `ptoke1` 之前已经制成表。CEDES 的 `p'` 来自这一步冻住的动力压强，`FF'` 在 Anderson 外层里是未知量，由电流扩散的围道电流反算（第 4 节）。
- DINA 的 `ptoke0` 均匀电流盘，CEDES 没有对应的一次求解。
- 单位：DINA 的 `COEF = 10/(4π)` 和厘米；CEDES 用 SI 和 `μ0`。

## 3. 输运

### 粒子

DINA，`tt ≤ 3500` ms：`equil` 走零维。`en_01` 把径向点数收成 `n = 1`（源码注释 “Only one dimension remains”）。调用名单里有 `den_imp_0d`、`in_neut_0d`、`in_imp_0d`、`to_0d`。`to_0d` 由主离子和杂质电荷算出 `Zeff` 和电子密度。零维粒子方程的源项（充气、电离、电荷交换）在 `en_01_c` 里，这次没有把差分抄出来。

DINA，`tt > 3500` ms 且 `k_ener = 1`：每个 `equil2` 步调用 `dens_prog_dt`，并读 `gamma_z1` 到 `gamma_z4`。`dens_prog_dt` 的更新式这次没读，只知道它是随时间给定的密度，不是在这里新写的扩散方程。`k_dens_ext` 在这一版是 0，所以不会再用 `dens_corr` 把密度换成外部数组。

CEDES，1.1–1.2 s：`step_zerod_dina` 不演化粒子扩散。燃料密度直接取 `n_d.dat` 的目标值，铍和钨加上电子、`Zeff` 和线辐射。

CEDES，1.2–3.5 s：密度是零维平均值铺成的固定形状，`zerod_profiles` 用 `(α, β) = (2, 1)`，边缘是芯部的一个分数，再乘一个系数使体平均等于零维的 `ne`。

CEDES，3.5 s 之后：`transport.density.model` 是 `programmed`。`coupling/iter_phys.py` 的 `prepare` 把氘、氚的体平均收到波形 `n_d`、`dens`（单位 `1e19 m⁻³`），几何变化时先守恒再缩放（`conserve_then_scale`）。氦灰用 `ash_step` 按约束时间衰减。电子密度由 `compose` 从氘、氚、氦灰和杂质分数得到。这里没有一条与能量方程并列的一维粒子扩散方程。

### 能量

DINA 零维：`en_01_c` 的变元里有欧姆功率、电荷交换、电离、辐射、ECH、环电压。具体哪一项在哪个毫秒打开，要看 `dina_data.dat` 的加热表和 `en_01_c` 内部的时间判断，这次没有逐项对表，不写死开启时刻。

DINA 一维：`zu0_w.f` 的 `ENERGY`，注释是电子和离子的能量平衡。读到的结构是：径向网格上对体积做 `5/3` 和 `2/3` 次幂，环向磁通变化

```text
df = −(√dfmax − √dfmax0) / (√dfmax · tay)
```

进压缩项（`ntay > 2` 才非零）。三对角系数在同一子程序后半段，这次没有整段抄出，所以不写 χ 和每个源的离散式。算例文件把 “Bohm/gyroBohm L-mode” 设为 1；这一位乘进哪一个 χ，没在 `ENERGY` 开头看到。`kcchp = 0` 时 `equil2` 在 `ENERGY` 之前还调用 `srs_feed` 和 `solpszb`；`kcchp` 在 `equil` 初始化里被写成 1，所以这条调用在这一版是关掉的。

CEDES 零维，`step_zerod_dina`，从 1.1 s 到 1.2 s 每步都开：

- 欧姆：`Ip²` 乘等离子体电阻，上限 `5×10⁸` W；调用方也可以直接传入 `p_oh_W`。
- 辅助：参数 `pec_W`。`iter_discharge` 把场景波形里的 ECH 送进这个参数；波形何时非零由场景文件决定，代码本身不设第二个开关。
- 电子–离子交换、韧致辐射、线辐射（铍、钨）每步都在。
- 损失用约束时间，Bohm 与 ITER-98L 混合后再乘 `anom`。密度不扩散，温度按这个净功率和约束时间更新。

CEDES 1.2–3.5 s：二维平衡每步都做，温度仍是零维标量铺成的形状，能量方程不推进。

CEDES 3.5 s 之后：`transport.temperature.model: evolve`，电子和离子都演化。`transport/energy.py` 的 `energy_step` 在冻住的几何上做隐式热传导（Thomas），边缘温度由配置给定（这份 yaml 是 25 eV，H 模时 `iter_phys` 会按分流与否改边缘）。源在 `with_sources` 时打开：

- 欧姆只来自感应电流和 Sauter 电导率；
- 电子–离子交换；
- 韧致辐射；这份 yaml 的 `radiation: brems`，线辐射另外从 `iter_phys` 的 `auxiliary_and_radiation` 放进 `q_e_src`；
- 辅助加热来自场景的 `p_e_mw`、`p_i_mw`，`allow_auxiliary: true`，所以演化温度时不把辅助功率清零。`ec_heating.enabled` 是 false，那条单独的 ECRH 开关不打开；功率走的是场景波形，不是这个开关。
- 聚变 α 加热在 `sources.py` 里用 Bosch–Hale DT 反应率，3.5 MeV，离子份额用 Stix 慢化。温度低于 200 eV 时反应率为 0。
- χ：L 模 Bohm/gyro-Bohm，H 模 Coppi–Tang，系数在 `configs/temperature_iter.yaml`。H/L 由分界面功率和阈值比较，爬升结束时间用 `tt_rampup_s = 75`。

锯齿：CEDES 配置 `sawtooth.mode: kadomtsev`，`q` 低于 0.97 时在密度不变下拉平 `nT`。DINA 侧 `equil2` 里有 `zyb` 调用，但是包在 `q` 和时间条件里，而且有的行被注释；这一版 15MA 是否真的进入 `zyb`，这次没追，不写成与 Kadomtsev 相同。

### 0D 和 1D 的切换

DINA 以 `tt_kavin = 3500` ms 为界，换的是整个函数：`equil` 换成 `equil2`，同时 `omega` 从 1 改成 0.33。

CEDES 有两道坎。1.2 s 从零维电路换成自由边界，温度仍是零维形状。3.5 s 才开始一维能量演化，步长也从 2 ms 改成 8 ms。密度从 1.2 s 起就是形状或程序剖面，没有一条粒子扩散方程在 3.5 s 打开。

## 4. 电流扩散

### DINA：`DIFMF_3`

`equil2` 末尾调用 `DOPP`（`dop_imp_new.f`）。`DOPP` 这个名字的注释写的是能量约束时间；电流扩散本身在它调用链上的 `ndop1_new2_400.f` 里，子程序是 `ddunew0.f` 的 `DIFMF_3`。未知量是极向磁通 `dm0`。读到的离散是三对角，隐式，`ntay > 1` 时带环向磁通变化 `fi_dot`：

```text
sig_coef = 1.2 · 2/9 · 1e−7
sig0(i)  = sig_coef · Te(i)^1.5 · (dh1·sigk(i+1) + dh2·sigk(i))
```

`|sigk| ≤ 1e−3` 时把 `sigk` 改成 `1/Zeff`。外部电导率 `sigma_ext` 覆盖 `sig0` 的那段被注释掉了。

非感应电流 `aj0 = aj0_ech + aj_cd`。自举 `ajb` 乘的系数 `kbu` 在设成 1 之后又被写成 0，所以这一段右端里没有自举。`kuv` 在 `ntay > 1` 时为 1，ECH 和电流驱动留在右端。轴上的边界写成 `x1·dm0(1) + x2·dm0(2) = x3`，`x3` 里保留了轴附近的辅助电流。

扩散得到的 `dm0` 不在同一步里再送回 `ptoke1`。`ppx_pffx` 在下一步的 `ptoke1` 之前，把新的 `pp`、`pff` 重采样成 `ppx`、`pffx`。耦合顺序是：这一步用上一步的剖面做平衡，这一步末尾再扩散，结果供下一步的平衡使用。

`DIFMF_3` 的三对角系数 `a, b, c, fm` 在源码 1060–1096 行。这次没有把它收成一条连续的偏微分方程，上面只写代码里实际在做的事。

### CEDES：`cde/solver.py`

未知量是 `u = −σ ψ`，均匀 `ρ_tor` 节点，边缘 `u_N = u_b` 为 Dirichlet。质量是分段线性 `C` 的两点高斯积分。扩散隐式，压缩显式。

```text
C = 2 σ ρ Φ_b / F²
```

`σ` 是 Sauter 电导率（`transport/energy.py` 的 `sauter_sigma`，系数文件 `configs/resistivity_sauter.yaml`）。压缩系数

```text
β = (Φ_b − Φ_b,old) / Δt  /  (2 Φ_b,old)
```

非感应源 `s_source` 含拟合的非感应电流、ECCD 和自举。这份配置 `cde.bootstrap: sauter`，`bootstrap_scale: 1`。只有感应电流进入欧姆加热。

`Ip = a0 + a1 u_b` 是精确的线性关系，所以平衡只需要两次基解。边缘 `u_b` 和导体电流、`ψ` 在同一次 Newton 里一起解。`FF'` 由围道电流还原：

```text
j/R = 2π ΔI / ΔV
FF' = μ0 (j/R − p') / ⟨1/R²⟩
```

`s < 0.15` 时对 `FF'` 再做一次三点平滑。另有一个给定边缘 `Q` 的 Neumann 求解；放电步用的是 Dirichlet 加两次基解，不是这个 Neumann。

耦合顺序和 DINA 相反的一点：CEDES 在一次映射里先冻住几何、动力剖面和 `σ`，算出 `a0, a1`，再由 Newton 同时满足 Grad–Shafranov、电路和这条电流扩散。`FF'` 在外层 Anderson 里更新。DINA 是平衡循环结束之后才做 `DIFMF_3`，新剖面下一拍才进 `ptoke1`。

## 5. 一个时间步里的调用顺序

### DINA，`tt ≤ 3500` ms，`equil`

1. 零维粒子和能量：杂质、中性、`en_01`、`to_0d`、`den_imp_0d`，然后 `dopp_00` / `DOPP_kav`。`DOPP_kav` 的注释同样是能量约束时间；它是不是也在改零维电流，这次没往下读。
2. 平衡：早期 `ptoke0`（圆盘）；`tt` 越过 `t_end − 0.5·tay` 之后改 `ptoke1`，并钉住轴参考。`ptoke1` 循环到 `it1 = 0` 或 200 次。
3. 电路 `gen`、`time_step` 在这个函数的后部。电压已经由工作流在 `dina.step` 之前交给控制器，这里使用的是传入的 `pf_voltages`。

### DINA，`tt > 3500` ms，`equil2` 主路径

标号 2323 之后，活着的顺序是：

1. 读密度波形 `den_read_t`、`n_dd_read`、`vic_dens_dt`。
2. 标号 2000/2005：周期性的 `ppx_pffx`，然后 `ptoke1`，直到 `it1 = 0` 或内层 50 次、外层 10 次。`omega = 0.33`。本地改动下轴参考仍可能开着。
3. `BTA`，读四种杂质，`dens_prog_dt`。
4. `ENERGY`：电子和离子能量。外部修正三个函数不调用。
5. `pp_calc`、`pff_calc`，`DOPP` → `DIFMF_3` 扩散极向磁通。自举系数被置 0。
6. `time_gen`、`time_step`、`time_st_ppx_pffx`。新的 `pp'`、`FF'` 留到下一步的 `ptoke1`。

燃尽闩锁关掉之后，第 3–5 步不会因为 CS1 过阈值而改去爬降支路。

### CEDES，`iter_15MA_40ka.yaml`，3.5 s 之后的一步

`coupling/step.py` 的 `advance`，`solver.outer = anderson`：

1. 线圈电流由场景给定（这份配置是 prescribed）。不经过控制器。
2. 外层对 `(ψ_pl, 未知导体电流, FF')` 做 Anderson，再阻尼 Picard。每一次映射求值是 `_frozen_map`：
   - 用试探的导体电流做 `ψ_ext`，找轴或限制器接触；
   - 几何冻结；密度按 `prepare` 收到波形，氦灰走 `ash_step`；
   - `energy_step` 推进 Te、Ti（3.5 s 之前这一支被跳过，温度保持零维形状）；
   - Sauter `σ`，可选的非感应与自举；
   - `linear_response` 给出 `Ip = a0 + a1 u_b`。
3. `_solve_frozen`：Newton–Krylov 在冻住的掩模上解 `ψ`、导体电流和 `u_b`。
4. 外层收敛后整份提交。`FF'` 用围道电流重算。锯齿条件满足时拉平温度。
5. 失败时从已提交状态再试一次，不从外推初值再试。

1.2–3.5 s 的步长仍是 2 ms，第 2 步里的能量推进被 `phase_c` 关掉，其余相同。1.2 s 那一次静态平衡不在这个循环里，它只有 Picard 加一次 Newton，没有电流扩散时间步。

### 对不齐的地方

- DINA 先平衡、后能量、再扩散，扩散结果下一拍才进平衡。CEDES 把扩散的线性响应和平衡放进同一次 Newton，能量在这次 Newton 之前、几何已经冻住时推进。
- DINA 一维段每步 2 ms，欠松弛 0.33。CEDES 在 3.5 s 之后是 8 ms，75 s 之后是 50 ms，外层收敛后不混合。
- DINA 零维一直到 3.5 s，而且 3.5 s 之前已经有一段自由边界。CEDES 在 1.2 s 就进入自由边界，但一维能量要到 3.5 s。
- DINA 的粒子在一维段是 `dens_prog_dt`。CEDES 是体平均约束加氦灰，没有对应的粒子扩散步。
- DINA 这一版的电流扩散右端不含自举。CEDES 的配置把 Sauter 自举放进 `s_source`。

## 6. 控制器除外，还没有对上的差异

- 平衡内层：Picard 欠松弛对 Newton–Krylov；混合系数 1 或 0.33 对 Anderson 后整份提交。
- 磁轴：DINA 用 `kzref`/`krref`，而且交接后钉住。CEDES 用 `ψ` 的临界点。
- 右端的时序：DINA 的 `p'`、`FF'` 来自上一拍的扩散和 `pp_calc`。CEDES 的 `p'` 来自这一步的动力剖面，`FF'` 由这一步的围道电流反算，并和 `ψ` 一起收敛。
- 电流扩散的未知量：DINA 是极向磁通 `dm0`，电导率是 `sig_coef·Te^1.5·sigk`，自举被关掉。CEDES 是 `u = −σψ`，`σ` 为 Sauter，自举打开，而且 `Ip` 对边缘 `u_b` 是线性的。
- 能量：DINA 零维到 3.5 s，然后 `ENERGY` 的径向平衡（χ 的具体式子未逐行核对）。CEDES 零维只到 1.2 s，1.2–3.5 s 温度是形状，3.5 s 后才是一维热传导，χ 按 L/H 在 Bohm/gyro-Bohm 和 Coppi–Tang 之间换，并有 Kadomtsev 锯齿和 Bosch–Hale 聚变源。
- 粒子：DINA 一维段是 `dens_prog_dt`（式子未读）。CEDES 没有并列的一维粒子扩散，密度由波形的体平均和氦灰决定。
- 步长：3500 ms 之后 DINA 仍是 2 ms；CEDES 变成 8 ms，平顶 50 ms。
- 燃尽：这一版 DINA 越过 CS1 阈值后仍留在燃烧支路。CEDES 的 H/L 由分界面功率决定，不读这道 CS1 闩锁。
- 单位和网格尺寸不同，见第 2 节。
- 欧姆线移植包 `cedes/dina/` 里还有一套 Picard 平衡和圆柱趋肤扩散，Scenario_1a 的放电不走它。见下一节。

## 已经相同的部分

- 自由边界平衡都是固定 `(R, Z)` 网格上的 Grad–Shafranov，未知量是 `ψ`，外部磁通由线圈和被动导体的格林函数给出，电流只在最后闭合磁面内。
- 电流都写成压强梯度项加 `FF'` 项。DINA 用 `ppx`、`pffx` 两张表；CEDES 写成 `R p' + FF'/(μ0 R)`。组合方式相同，离散系数和谁来提供这两项不同。
- 一维段的能量都是电子、离子两条，都有欧姆、交换和辐射。开启时间和 χ 模型不同，见上。
- 电流扩散都是径向上的隐式三对角，都带环向磁通变化带来的压缩，边缘由总电流（或等价的边缘 `u_b`）约束。未知量和自举是否进入右端不同。
- 真空阶段都是线圈电流驱动被动结构，等离子体还没进 Grad–Shafranov。CEDES 这段是 0–1.1 s；DINA 的对应子程序这次没有单独对上。
- 15MA 这份 CEDES 配置和 DINA standalone 都不把外部输运数组盖掉内部剖面：DINA 因为 `k_ener_ext` 被初始化成 0，CEDES 因为密度和温度由自己的 `programmed` / `evolve` 产生。

## 欧姆线相对 Scenario_1a 改了什么

主方程文件相同，所以欧姆线没有另一套 Grad–Shafranov 或另一套 `u` 方程。差别在 `cedes/dina/`，那是一条并行移植，`iter_discharge.run` 不调用它：

- `transport.py`：8f51 和 343e 比 338e 多了 `skin_diffuse`。它在等效半径 `a√κ` 的圆柱上对围道电流做后向欧拉，`I(0) = 0`，`I(1) = Ip_new`，电阻率取 Sauter。338e 没有这个函数。
- `ptoke.py`：8f51 的铺电流可以传入 `p_of_rho`，把 `j_φ` 拆成 `R p'` 和一项在磁轴上等于给定 `j` 的 `FF'`。338e 只铺给定的 `j(ρ)`。
- `a_dina.py`：8f51 在原有的等离子体电路 Picard 之外，允许十一个线圈电流改成 `scr_data` 的下一步数值，VS 和容器保持被动。338e 没有这条分支。
- `circuit.py`、`bdiag.py` 在 338e 和 8f51 之间也不同；343e 的这两个文件与 8f51 相同。电路和诊断的逐行差别没有再拆。

## 这次没读完、所以不写成结论的部分

- `pp_calc`、`pff_calc`、`dens_prog_dt` 的更新式。
- `ENERGY` 后半段里 χ、欧姆、辐射、交换的具体离散。
- `en_01_c` 里零维功率各项的开启时刻，以及它们和 `dina_data.dat` 加热表的逐项对应。
- `DOPP` / `DOPP_kav` 在调用 `DIFMF_3` 之外还算了哪些约束时间。
- `ptoke1` 内部完整的差分模板和 `it1` 的每一个分量。
- DINA 网格 `nr`、`nz` 的具体整数，以及 `tay_simul = 10` ms 是否在某一步替换 `tay`。
- `equil3` 是否在这一版 standalone 里被调用。
- DINA 的 `zyb` 锯齿在 15MA 运行中是否真的进入。
- CEDES `step.py` 外层 Anderson 的历史长度和阻尼的数值，只读了 `advance` 的说明，没有把常数再抄一遍。

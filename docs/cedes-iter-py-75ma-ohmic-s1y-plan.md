---
cursor:
  subagentId: "bc-77482382-0f3f-5974-a61e-207cffb20418"
---

# CEDES ITER 纯 Python：7.5MA_30ka_ohmic 第二十九份方案（S1y：用记下的边界运动和 `Te0`、`Ip`、`a`、`κ` 单独驱动上游 `DIFMF_1_c` 那一个扩散方程，在 1.226–1.248 s 上给 li 对 0.917 定号；在写明的有界假设下 li 整段低于 0.917，实施是一份只读脚本）

对象：`meng-wiki/cedes` 分支 `cursor/iter-dina-py-338e`，基于 `fb8a147`（`fb8a147659eecf3898784b169ce8c8661d3c3cd4`，S1x 方案，只有文档）。仿真代码仍是 `958f767`：`git diff 958f767 -- cedes tests tools` 为空。`cedes/dina/a_dina.py` md5 `548c8c108177e1808dc2591ec8409e51`，`cedes/dina/ptoke.py` `2ac88153e063288f17965fa0f8304e4b`，`cedes/dina/circuit.py` `107cf2d3d859c3f87752ed342433fd96`，`cedes/dina/machine.py` `8c52c302caf4e101488f0475a0ed8a4d`，`cedes/dina/transport.py` `ceb85ddd65926297bccdbd11c2af58a8`，`cedes/io/adapters/dina_scenario.py` `81906e23134d05819c38577400d78cde`，`tests/dina/test_ip_schedule.py` `6add7a0d7142e95e6b65a5462d378be1`；15MA md5 `8cc7c2482366783476a9fc72c319ff50`。上游是公开的 DINA-IMAS `release/3.4` @ `91f28d3a7a62abd267f8bd87d2c892b2962ac338`（`https://github.com/iterorganization/DINA-IMAS.git`，克隆在 `/tmp/up/dina`，`git rev-parse HEAD` 就是这个提交）。本文引用的上游行号都在这棵树上用 `sed -n` 逐行核过（§1 P0b），没有用 `ref_simulator` 那份 fork 的行号。

本文只是计划。写本文时没有改仿真代码、没有跑放电、没有开 PR。本片只问一件事：把 S1x 说的那一个扩散方程（上游 `DIFMF_1_c`）单独拿出来，用 S1u 已经记下的边界运动（说明里 23 行 `bm` 的 `phi_old`、`phi`、`Ip`）和 `c71dba3` 那一节记下的 `Te0`、`a`、`κ` 驱动，能不能在 1.226–1.248 s 上给 li 对 0.917 定号。不放回 R 方向权重、D2、电压通路、电阻项这些候选。**结论：能。把上游方程缩成圆柱上的「按 `Φ_b` 比例冻结搬移 + 电阻扩散」，边界上给记下的 `Ip`，在下面写明的有界假设里（电阻率因子 `f` 1–30，边界 `Te` 1–25 eV，`coef_sigk` −0.9 到 5.0，bootstrap 占 `Ip` 0–0.6，1.204 s 起点剖面 `(1−ρ²)^ν`，`ν` 0.5–1），1.226–1.248 s 每一步的 li 都低于 0.917：§0.4 表里范围内的七个算例，窗内最大值都在 1.226 s，是 0.629–0.861，1.248 s 是 0.019–0.851；范围边上（`coef_sigk=5.0`、`f=8`、`Te_b=1`）最高到 0.905。原因很直接：1.226–1.248 s `Φ_b` 掉了 92%，冻结在中心那 8% 环向通量里的电流只有原来的一小部分，其余的 `Ip` 只能从边界进来；中心的电阻时间是 0.7–42.9 s，远长于 22 ms，进来的电流留在外层，li 就低。唯一找到的反例在假设范围之外：起点取 `ν=2`（1.204 s li=1.217），同时边界 1 eV、`f≥11.6`（或 `f=8` 时 `coef_sigk≥0.2`），这时只有 1.226 s 一点到 0.923，1.228–1.248 s 仍低于 0.917。按 S1x §0.6，在固定通量下 li 小往外推，所以上游扩散会比 CEDES 固定的 0.917 往外推得更多：冻结的 li 不是把边界推上外侧限制器的原因，号和失败相反。另外更正 S1x §0.2 的一句：`coef_sigk` 在源码里是没赋值的局部量，但上游 CI 构建脚本给 gfortran 加 `-fno-automatic`、给 ifort 加 `-save -init=zero`，按那条路构建时它在这一窗取 0；只有按 `src/scenario/Makefile` 的默认 `FCFLAGS` 构建时才没有定值。0 在上面的范围里。实施一节只有一份独立的 Python 脚本，放在一次性路径 `docs/iter-dina-py-75ma-ohmic-s1/s1y_li_diffusion.py`，读记录，把 li(t) 写进说明。不改时间循环，不跑放电，不跑 15MA。**

## 约束

S1u 试验（说明 `docs/iter-dina-py-75ma-ohmic-s1/说明.md` 的「等离子体行加上游 `ptor` 边界项，并放回虚拟场衰减（S1u）」一节）在 1.226 s 起 `Φ_b` 下降，1.248 s `a=0.5462` m 贴在外侧限制器上，1.250 s 进椭圆支，改动已经退回。S1x 的结论不变：上游 `Ip` 方程是 `DIFMF_1` 的边界条件，电阻损耗和内电感变化合在 `dm0(n)−dmn(n)` 里；电阻那一部分是 12.5–99.6 mWb，占 `Δ(L_p I_p)=+2.18 Wb` 的 0.6–4.6%，折合 0.4–3.2 kA；li 每变 0.1 是 55–65 mWb；在固定通量下 li 小往外推，所以 `c71dba3` 那张 β_p 表定不了这一处的号。S1x 留下的缺口是上游 `DIFMF_1` 在 1.206–1.248 s 的 `psi(i)`（等价 `dm0(i)`）。本片不去取上游的 `psi(i)`，而是用记下的输入自己解同一个方程。

本文不改求解器，不在求解器里放回 S1r 的场衰减或 S1u 的 `ptor` 项，不改 `cedes/dina` 下任何文件，不加打印诊断。R 方向权重（S1w）、D2（S1v）、电压通路、电阻项（S1x）都不作为候选改动重开。已经关上的仍然关着：冻结只留在切换那一步；不收未收敛的步；不放回 eps ×1.5；不加第二个 `ptoke1` 循环；Picard 混合 0.5、圆盘均匀电流、混合前的 `dpsi`、`e_sep` 关着；椭圆支不动；不换 `_lp`、`M_p`、`_paint`。只写 Python。15MA 的列逐字节不变。不过 1.30 s。`pulse_schedule` `test/177/1` 照旧列着（§4）。`runs/s1u_bm130` 在 nkuai 的工作区里，本文只写出它的路径，不去跑它。

不做：§5 那些。不开 PR，不合并。

## 0. 依据

### 0.1 上游 `DIFMF_1_c` 这一窗解的是什么

S1x §0.1 已经读过：1.2–1.3 s 走 `equil`（`a_dina.f:416` `if(tt.le.tt_kavin)then`、`:418` `call equil()`），`tpl_cal_c` 每步 `CALL DIFMF_1()`。下面只列本片要搬进脚本的各项。

- 网格。`ndop1_new2_400.f:3750` `A(N)=1.`，`:3761` `AI(I)=0.5*(A(I)+A(I-1))`：`a(i)` 从 0 到 1，`ai` 是格心。`:1441` `dfmax(i)=a(i)**2*fmax`：格点上的环向通量是 `a(i)²` 乘边界通量，所以 `a(i)` 就是归一化的 `ρ=√(Φ/Φ_b)`，`ai ≤ 1`。`:1816` `dfmax0(i)=dfmax(i)` 在收下以后存旧值。
- 平流项。`ddunew0.f:109` `i_old=1`，`:111` `ptor=0.`，`:113` `if(ntay.gt.next.and.i_old.eq.1)ptor=1`；`:117` 那一支（`i_old.eq.0`，按 `dfmax` 插值重排 `dmn`）不走。`:352` `dfma(i)=-ptor*(dfmax(i)-dfmax0(I))/tay`，进 `:367`–`:369` 的 `a(i)`、`c(i)`、`b(i)`。因为 `dfmax−dfmax0 = a(i)²·ΔΦ_b`，这一项把旧的极向通量按环向通量冻结搬移：边界长大时外面多出来的磁面不带电流，边界收缩时外层被削掉。
- 旧值和时间项。`:386`–`:388` `FDM(I)=ALFA*(...)/TAY*dmn(I)+...`：右端是上一步的 `dmn`，隐式一步。
- 电阻。`:174` `if(abs(sigk(i)).le.1.e-3)sigk(i)=1./zeff(i)`，`:310` `tsig(i)=txx**1.5*sigk(i)/(1.+coef_sigk*ai(i))`，`:337` `SIG(I)=SIG0/tsig(i)/C3(I)*f(i)`：电阻率正比于 `Zeff·(1+coef_sigk·ai)/Te^1.5`。`:310` 那一句不在 `k_ener` 的 `if` 里，所以不管 `k_ener` 取什么都执行。
- 源项。`:246` `kbu=1`，`:250` `if(ntay.lt.4)kbu=0`，`:255` `kuv=0`，`:256` `kae=0`；`:344`–`:345` `fji(i)=(kuv*aj0(i)+kbu*ajb(i)+kae*ajae(i))*9.e3/` `*(sig0_new*tsig(i)*pfi(i))`：这一窗只有 bootstrap 源，大小 `ajb(i)` 没有记录。
- 边界。`:394` `DM(N)=dm0(n)`，`:397`–`:398` `CALL PROGP(...,ZDM,UDM,EPS0,L3)`，`L3=3` 给边界梯度（S1x §0.1）。`:412` `psi(i)=WDM0(I)/GK(I)`，`:416`–`:420` `aje`、`ajf` 是这一步电感和平流两部分的电流增量，`:481` `tok=-tokel-ptor*tokfi+kbu*tokbut+kuv*tokuv+kae*tokae`。

所以 1.2–1.3 s 每步解的是：在 `ρ=√(Φ/Φ_b)` 上，`ψ` 随 `Φ_b` 冻结搬移，加上电阻率 `∝ Zeff·(1+coef_sigk·ρ)/Te^1.5` 的扩散，加 bootstrap 源，边界梯度由 `Ip` 方程给。

### 0.2 `coef_sigk`：S1x §0.2 的更正

S1x §0.2 说 `src/scenario/Makefile:6` 只有 `FCFLAGS?=-fPIC -w`，所以 `coef_sigk` 是没有赋过值的局部量。源码那一半仍然对：`coef_sigk` 只出现在 `ddunew0.f`（`:89`–`:99` 和 `:310`），不在任何 `common` 里（`:58` 的 `/c_con9/` 只有 `key_sig_coef`），`ddunew0.f` 里没有 `save`，`../include/double.inc:1` 是 `implicit real *8 (a-h,o-z)`。可是 `Makefile:6` 用的是 `?=`，外面 export 的 `FCFLAGS` 会盖过它。上游的构建脚本 `imas/ci_scripts/st01_build_dina.sh:21` `source "${SCRIPT_DIR}/st00_header.sh"`、`:31` `make dina`；`st00_header.sh:103`（gfortran）加 `-fno-automatic`，`:97`（ifort）加 `-save -init=zero`，`:138` `export FCFLAGS`；`ci_header.sh:150`、`:144`、`:185` 相同。`-fno-automatic` 把每个局部量当作 `SAVE`，没有初值的静态量放在零初始化的区里；ifort 那一支明写 `-init=zero`。所以：

- 按 `st00_header.sh` 或 `ci_header.sh` 构建：`key_sig_coef` 在 `tt>tt_kavin` 以前没有置 1，`coef_sigk` 在 1.2–1.3 s 取 0。
- 只按 `src/scenario/Makefile` 的默认 `FCFLAGS` 构建：`coef_sigk` 没有定值。

本片不知道 nkuai 那份上游是哪样构建的，所以两种都留着：§0.4 把 `coef_sigk` 当作一个范围，0 在里面。下界取 −0.9：`1+coef_sigk·ai` 到 0 以下电导率就变负，扩散方程不适定，上游那一窗就算不下去；上界 5.0 是写明的假设，不是从源码推出来的。

### 0.3 记下的输入和没记下的输入

记下的：说明 S1u 一节的 23 行 `bm`（1.204–1.248 s 每步的 `phi_old`、`phi`、`Ip`），`c71dba3` 那一节表里 1.224–1.248 s 的 `Te0`、`a`、`κ`、`Ip`。1.204–1.222 s 的 `Te0`、`a`、`κ` 不在说明里，只在 nkuai 的 `runs/s1u_bm130/history.csv`（列 `t_s`、`Te0_eV`、`a_m`、`kappa`）。

没记下的，各自怎么处理：

1. 上游 1.204 s 的剖面。CEDES 在切换时交出的是 `1−ρ²`（li=0.917），1.200 s 和 1.202 s 两行 history 与 S1r 每一列相同。本片比的是「同一个起点，冻结」对「同一个起点，按上游方程扩散」，所以主假设是 `ν=1`；敏感性取 `j∝(1−ρ²)^ν`，`ν=0.5`（li=0.727）到 `ν=2`（li=1.217）。
2. 电阻率的绝对值。`Zeff`（1–4）、新经典修正（1–2）、Spitzer 系数和 `lnΛ=17` 合成一个因子 `f`，S1x 取 1–8。本片放宽到 30：`η ∝ f/Te^1.5`，`f=30` 等于 `f=1` 时把 `Te` 降到 1/9.7，即上游这一窗的 `Te0` 低到 58 eV 也包在里面。圆柱几何对上游 `c2`、`c3`、`f(i)` 的度规差 `O(a/R)≤0.34`，也算进 `f`。
3. 温度剖面。CEDES `a_dina.py:728` 是 `25+(Te0−25)(1−ρ²)`；上游边界 `te_b=1`（`break_new.f:2140`）。脚本用 `Te_b+(Te0−Te_b)(1−ρ²)`，`Te_b` 取 25 和 1。
4. `coef_sigk`：§0.2。
5. bootstrap。`ajb(i)` 没有记录。脚本取 `j_bs ∝ ρ(1−ρ²)`（`(1−ρ²)²` 压强的梯度形状），总量占 `Ip` 的 0、0.6（另外试过 1.0）。
6. 边界条件。上游用 `pll` 的回路式；本片直接给记下的 `Ip`（即 `n_dif=0` 那一支的 `UDM=0`、`ZDM=tpl·4π/(10F)`，S1x §0.1）。问的是在记下的 `Ip` 下 li 多大，不问 `Ip` 本身。

### 0.4 缩成的方程和结果

圆柱、等效半径 `r_e=a√κ`、`ρ=r/r_e`，状态量是包住的电流 `I(ρ)`。从 `∂ψ/∂t=(η/μ₀)(1/r)∂_r(r∂_rψ)` 和 `I=(2πr/(μ₀R))∂_rψ` 得

`∂I/∂t = (1/(μ₀ a²κ))·ρ ∂_ρ[ (η/ρ)(∂_ρ I − ∂_ρ I_bs) ]`，`I(0)=0`，`I(1)=Ip(t)`，

`η = 5.2×10⁻⁵·17·f·(1+coef_sigk·ρ)/Te^1.5`。每一行 `bm` 先做冻结搬移 `I(ρ) ← I_old(min(ρ·√(phi/phi_old), 1))`（`dfma` 那一项；长大时 `ρ√(…)>1` 的外层取 `I_old(1)`，不带电流），再用 2 ms 隐式走一步（`FDM` 用 `dmn` 那一项）。li 用 CEDES 自己的定义（`transport.py:146`–`:153`）：`li = 2∫(I/Ip)²/ρ dρ`，`1−ρ²` 给 0.917。`ρ` 取 401 个等距点。`phi/phi_old` 用每一行自己的两个数（有几行 `phi_old` 和上一行的 `phi` 不同，S1u 的 `s` 也是这样取的）。1.204–1.222 s 缺的 `Te0`、`a`、`κ` 用 1.224 s 的值；把这几步的 `a` 换成 1.6 m，八个算例在 1.224–1.248 s 的各数最多变 0.029（G），没有一格跨过 0.917。

在本机用 §2 那份脚本的同一份代码算过（只读，不 import `cedes`），结果（§2 P1 要逐字复现）：

| 算例 | 假设 | 1.224 | 1.226 | 1.236 | 1.248 | 1.226–1.248 最大 |
|---|---|---|---|---|---|---|
| E | 无扩散（只冻结搬移） | 0.772 | 0.629 | 0.084 | 0.019 | 0.629 |
| A | `f=1`，`Te_b=25` | 0.814 | 0.673 | 0.190 | 0.188 | 0.673 |
| B | `f=8`，`Te_b=25` | 0.869 | 0.732 | 0.329 | 0.438 | 0.732 |
| C | `f=8`，`Te_b=1`，`coef_sigk=0.38` | 0.911 | 0.775 | 0.403 | 0.539 | 0.775 |
| D | `f=30`，`Te_b=1`，`coef_sigk=0.38` | 0.984 | 0.861 | 0.601 | 0.851 | 0.861 |
| F | C 加 bootstrap 0.6 | 0.855 | 0.719 | 0.368 | 0.463 | 0.719 |
| G | C，`ν=0.5` | 0.830 | 0.689 | 0.378 | 0.531 | 0.689 |
| H | C，`ν=2`（范围外） | 1.048 | 0.923 | 0.452 | 0.556 | 0.923 |

同一份代码另外扫过的边（不进脚本输出，只记下）：`coef_sigk=0`、`ν=1` 时，要 li 在窗内碰到 0.917，均匀的 `f` 要到 79（`Te_b=25`）或 58（`Te_b=1`），都在 1.248 s 碰到；`f=8`、`Te_b=1`、`ν=1` 时 `coef_sigk` 要到 5.3；`coef_sigk=5.0` 时 `f=8` 的窗内最大是 0.905（`Te_b=1`）和 0.873（`Te_b=25`）；`coef_sigk=−0.9` 时 `f=8`、`Te_b=1` 是 0.680；bootstrap 1.0 只让 li 更低（C 加 1.0 是 0.683）。`ν=2` 时，`Te_b=25` 下 `f` 的门槛仍是 79（落在 1.248 s），`Te_b=1` 下降到 11.6（落在 1.226 s）。网格加倍、每 2 ms 分 10 小步，B 的窗内最大从 0.732 变成 0.737。

**写明的范围：`f∈[1,30]`，`Te_b∈[1,25]` eV，`coef_sigk∈[−0.9,5.0]`（`f≤8` 时），bootstrap 占 `Ip` 0–0.6，1.204 s 起点 `ν∈[0.5,1]`。在这个范围里 1.226–1.248 s 每一步 li < 0.917。** 起点 `ν` 是唯一能让 1.226 s 翻号的未知量，而且要和 `Te_b=1`、较大的 `f` 一起；1.228–1.248 s 在 `f≤30` 的所有试过的组合里（包括 `ν=2`）都低于 0.917。

### 0.5 两对效应在这一窗谁大

S1x §0.6 留下两对方向相反的效应。按上表：

1. 1.204–1.224 s 边界长大（`phi` 从 16.05 到 23.73 Wb），新磁面不带电流（li 变大）对新增电流趋肤（li 变小）。到 1.224 s，E 是 0.772，A–D 是 0.814–0.984：这一对在 1.224 s 可以落在 0.917 两边，要看 `f`。
2. 1.226–1.248 s `Φ_b` 掉 92%，外层被削掉（li 变小）对边缘弛豫到 `σ∝Te^1.5` 的尖剖面（li 变大）。冻结搬移让 li 从 0.772 掉到 0.019（E）；扩散最快的 D 也只拉回到 0.575–0.861。中心电阻时间比 22 ms 长 30–2000 倍，弛豫只到外层。**这一对里削掉那一边大得多，所以 1.226 s 以后第一对留下的号被盖过去。**

### 0.6 号的意义

S1x §0.6：在固定 `ψ_p=L_pI_p` 下，`B_v ∝ (X+1/2+β_p+li/2)/(X+li/2)`，对 li 的导数对任何 β_p≥0 都是负的，li 小所需 `B_v` 大，往外推。上游方程给出的 li 低于 0.917，所以按上游扩散，等离子体在这一窗会被往外推得比 CEDES 更多。CEDES 固定 0.917 让它往外推得**少**。**冻结的 li 不是 S1u 把边界推上外侧限制器的原因；在这一处，号和失败相反。** 量级：1.248 s 每 `Δli=1` 是 0.654 Wb（S1x P0c），li 0.019–0.851 对 0.917 差 0.066–0.898，折合 43–587 mWb。

## 1. 只读核对

不重跑放电，不改代码。

```bash
git rev-parse HEAD HEAD~1
git diff --stat 958f767 HEAD -- cedes tests tools
md5sum cedes/dina/a_dina.py cedes/dina/ptoke.py cedes/dina/circuit.py cedes/dina/machine.py cedes/dina/transport.py cedes/io/adapters/dina_scenario.py tests/dina/test_ip_schedule.py
sed -n '105,106p;702p;728p;774p;801,802p;846p;896p' cedes/dina/a_dina.py
sed -n '146p;150p;152,153p' cedes/dina/transport.py
grep -c '^bm t=' docs/iter-dina-py-75ma-ohmic-s1/说明.md
git ls-files runs | wc -l

D=/tmp/up/dina; S=$D/src/scenario
git -C $D rev-parse HEAD
sed -n '6p' $S/Makefile
sed -n '1p' $D/src/include/double.inc
grep -rn -i 'coef_sigk' $D/src | cut -d: -f1,2
grep -n -i '^ *save' $S/ddunew0.f | wc -l
sed -n '21p;31p' $D/imas/ci_scripts/st01_build_dina.sh
sed -n '97p;103p;138p' $D/imas/ci_scripts/st00_header.sh
sed -n '144p;150p;185p' $D/imas/ci_scripts/ci_header.sh
sed -n '416p;418p' $S/a_dina.f
sed -n '1441p;1816p;3750p;3761p' $S/ndop1_new2_400.f
sed -n '1p;14p;58p;93p;96p;109p;111p;113p;117p;174p;246p;250p;255,256p;310p;337p;344,345p;352p;367,369p;387,388p;394p;397,398p;412p;416,417p;419,420p;481p' $S/ddunew0.f
sed -n '2140p' $S/break_new.f
```

预测（逐条写「对」或「不对」）：

- **P0a**：`HEAD` 是 `fb8a147659eecf3898784b169ce8c8661d3c3cd4`（本文提交以前），或本文提交本身、其 `HEAD~1` 是 `fb8a147…`。`git diff --stat` 没有输出。七个 md5 依次是 `548c8c108177e1808dc2591ec8409e51`、`2ac88153e063288f17965fa0f8304e4b`、`107cf2d3d859c3f87752ed342433fd96`、`8c52c302caf4e101488f0475a0ed8a4d`、`ceb85ddd65926297bccdbd11c2af58a8`、`81906e23134d05819c38577400d78cde`、`6add7a0d7142e95e6b65a5462d378be1`。`a_dina.py`（去掉行首空白）依次打出 `def _lp(R, a, li) -> float:`、`return float(MU0 * float(R) * (np.log(8.0 * float(R) / max(float(a), 1.0e-3)) - 2.0 + 0.5 * float(li)))`、`phase = "break"`、`te = 25.0 + (te0 - 25.0) * (1.0 - rho ** 2)`、`enc = diffuse_current(rho, enc, te, charge.ne, charge.zeff, q, R0, a0, kappa, Ip, dt)`、`li = internal_inductance(rho, enc, Ip)`、`_lp0, rp, ibs = lp_rp(R0, a0, kappa, li, enc, te, charge.ne, charge.zeff, q, rho)`、`lp = _lp(geo.R_geo, geo.a, li)`、`enc *= Ip / enc[-1]`。`transport.py` 打出 `def internal_inductance(rho, enc, Ip) -> float:`、`b[1:] = enc[1:] / np.maximum(rho[1:], 1e-8) / max(abs(float(Ip)), 1.0)`、`integ = float(_trapz(b ** 2 * rho, rho))`、`return float(np.clip(2.0 * integ, 0.3, 3.0))`。`grep -c '^bm t='` 是 `23`。`git ls-files runs | wc -l` 是 `0`。
- **P0b（上游）**：`HEAD` 是 `91f28d3a7a62abd267f8bd87d2c892b2962ac338`。`Makefile` 第 6 行是 `FCFLAGS?=-fPIC -w`。`double.inc` 第 1 行是 `implicit real *8 (a-h,o-z)`。`coef_sigk` 的 `grep` 只有七行，都在 `src/scenario/ddunew0.f`，行号是 89、90、95、96、98、99、310。`save` 计数是 `0`。`st01_build_dina.sh` 打出 `source "${SCRIPT_DIR}/st00_header.sh" || exit 1`、`make dina`。`st00_header.sh` 打出 `FCFLAGS+=" -extend-source -nod-lines -save -init=zero -real-size 64"`、`FCFLAGS+=" -ffixed-line-length-none -fd-lines-as-comments -fno-automatic -freal-4-real-8"`、`export FCFLAGS`；`ci_header.sh` 打出同样三行。`a_dina.f` 打出 `if(tt.le.tt_kavin)then`、`call equil()`。`ndop1_new2_400.f` 打出 `dfmax(i)=a(i)**2*fmax`、`dfmax0(i)=dfmax(i)`、`A(N)=1.`、`AI(I)=0.5*(A(I)+A(I-1))`。`ddunew0.f`（去掉行首空白）依次打出 `SUBROUTINE DIFMF_1()`、`SUBROUTINE DIFMF_1_c(n,`、`*  /c_con9/key_sig_coef`、`if(key_sig_coef.eq.1)then`、`coef_sigk=0.38`、`i_old=1`、`ptor=0.`、`if(ntay.gt.next.and.i_old.eq.1)ptor=1`、`if(ntay.gt.next.and.i_old.eq.0)then`、`if(abs(sigk(i)).le.1.e-3)sigk(i)=1./zeff(i)`、`kbu=1`、`if(ntay.lt.4)kbu=0`、`kuv=0`、`kae=0`、`tsig(i)=txx**1.5*sigk(i)/(1.+coef_sigk*ai(i))`、`SIG(I)=SIG0/tsig(i)/C3(I)*f(i)`、`fji(i)=(kuv*aj0(i)+kbu*ajb(i)+kae*ajae(i))*9.e3/`、`*(sig0_new*tsig(i)*pfi(i))`、`dfma(i)=-ptor*(dfmax(i)-dfmax0(I))/tay`、`a(i)=a(i)-hg(i-1)/ha(i)*vg(i)*dh2(i)*dfma(i)`、`c(i)=c(i)+hg(i+1)/ha(i+1)*vg(i+1)*dh1(i)*dfma(i)`、`b(i)=b(i)+hg(i)/ha(i)*vg(i)*dh2(i)*dfma(i)-hg(i)/`、`FDM(I)=ALFA*(fz(I)*GG(I)*dh2(i)+fz(I+1)*`、`*GG(I+1)*dh1(i))/TAY*dmn(I)+`、`DM(N)=dm0(n)`、`CALL PROGP(N,A,B,C,TETA,AGK,U,B0,DM,Z,WDM,FDM,`、`*ZDM,UDM,EPS0,L3)`、`psi(i)=WDM0(I)/GK(I)`、`aje(i)=+ALFA*(fz(I)*GG(I)*dh2(i)+fz(I+1)*`、`*GG(I+1)*dh1(i))/TAY*( dm0(i)-dmn(I) )`、`ajf(i)=	( dm0(i+1)-dm0(i) )/ha(i+1)*vg(i+1)*dh1(i)*dfma(i)+`、`*	( dm0(i)-dm0(i-1) )/ha(i)*vg(i)*dh2(i)*dfma(i)`、`tok=-tokel-ptor*tokfi+kbu*tokbut+kuv*tokuv+kae*tokae`。`break_new.f` 打出 `te_b=1.d0`。

P0a、P0b 有一条不对，就把对不上的行原样记下；本文 §0 里引用那一行的结论随之作废。

## 2. 实施：一份只读脚本

只有一个新文件：`docs/iter-dina-py-75ma-ohmic-s1/s1y_li_diffusion.py`。放在说明旁边、不放 `tools/`，这样 `git diff 958f767 -- cedes tests tools` 仍然为空。不 import `cedes`，只用标准库和 `numpy`。不改时间循环，不改 `cedes/dina`，不跑放电，不跑 15MA。

### 2.1 脚本

```python
#!/usr/bin/env python3
"""S1y: drive one cylindrical poloidal-flux diffusion equation with the recorded S1u
boundary motion (bm phi_old/phi, Ip) and Te0, a, kappa, and print li(t) against 0.917.

Read-only on the record; does not import cedes.
"""
import argparse
import csv
import math
import re

import numpy as np

MU0 = 4.0e-7 * math.pi
DOC = "docs/iter-dina-py-75ma-ohmic-s1/说明.md"
LI_FROZEN = 0.917
CASES = [
    ("E", "无扩散", dict(diffuse=False)),
    ("A", "f=1 Te_b=25", dict()),
    ("B", "f=8 Te_b=25", dict(f=8.0)),
    ("C", "f=8 Te_b=1 c=0.38", dict(f=8.0, te_b=1.0, csig=0.38)),
    ("D", "f=30 Te_b=1 c=0.38", dict(f=30.0, te_b=1.0, csig=0.38)),
    ("F", "C + bs 0.6", dict(f=8.0, te_b=1.0, csig=0.38, fbs=0.6)),
    ("G", "C, nu=0.5", dict(f=8.0, te_b=1.0, csig=0.38, nu=0.5)),
    ("H", "C, nu=2", dict(f=8.0, te_b=1.0, csig=0.38, nu=2.0)),
]


def read_doc(path):
    text = open(path, encoding="utf-8").read()
    bm = {}
    pat = r"^bm t=(\S+) n=\d+ phi_old=(\S+) phi=(\S+) q_b=\S+ s=\S+ Ip=(\S+)"
    for m in re.finditer(pat, text, re.M):
        t, po, p, ip = (float(x) for x in m.groups())
        bm.setdefault(round(t, 3), (po, p, ip))
    tab = {}
    for line in text.splitlines():
        c = [x.strip() for x in line.strip().strip("|").split("|")]
        if len(c) == 9 and c[3] == "无此列":
            tab[round(float(c[0]), 3)] = (float(c[1]), float(c[5]), float(c[6]))
    return bm, tab


def read_history(path, bm, tab):
    with open(path, newline="") as fh:
        for row in csv.DictReader(fh):
            t = round(float(row["t_s"]), 3)
            if t in bm and t not in tab:
                tab[t] = (float(row["Te0_eV"]), float(row["a_m"]), float(row["kappa"]))


def run(bm, tab, f=1.0, te_b=25.0, nu=1.0, csig=0.0, fbs=0.0, diffuse=True, N=400):
    times = sorted(bm)
    r = np.linspace(0.0, 1.0, N + 1)
    h = r[1]
    rm = 0.5 * (r[1:] + r[:-1])
    enc = bm[times[0]][2] * (1.0 - (1.0 - r ** 2) ** (nu + 1.0))
    jb = r * (1.0 - r ** 2)
    ibs = np.r_[0.0, np.cumsum(0.5 * (jb[1:] * r[1:] + jb[:-1] * r[:-1]) * h)]
    ibs /= ibs[-1]
    li = {}
    for t in times:
        po, p, ip = bm[t]
        te0, a, kappa = tab.get(t, tab[1.224])
        enc = np.interp(np.minimum(r * math.sqrt(p / po), 1.0), r, enc)
        if diffuse:
            te = te_b + (te0 - te_b) * (1.0 - r ** 2)
            eta = 5.2e-5 * 17.0 * f * (1.0 + csig * r) / te ** 1.5
            em = 0.5 * (eta[1:] + eta[:-1]) / rm
            c = 0.002 / (MU0 * a * a * kappa)
            lo = -c * r[1:N] * em[: N - 1] / h ** 2
            up = -c * r[1:N] * em[1:] / h ** 2
            A = np.diag(np.r_[1.0, 1.0 - lo - up, 1.0]) + np.diag(np.r_[lo, 0.0], -1) + np.diag(np.r_[0.0, up], 1)
            dib = fbs * ip * np.diff(ibs) / h
            rhs = enc.copy()
            rhs[1:N] -= c * r[1:N] * (em[1:] * dib[1:] - em[: N - 1] * dib[: N - 1]) / h
            rhs[0], rhs[N] = 0.0, ip
            enc = np.linalg.solve(A, rhs)
        else:
            enc[0], enc[N] = 0.0, ip
        li[t] = 2.0 * np.trapz(np.r_[0.0, (enc[1:] / ip) ** 2 / r[1:]], r)
    return li


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--doc", default=DOC)
    ap.add_argument("--history", default=None)
    ap.add_argument("--append", action="store_true")
    args = ap.parse_args()
    bm, tab = read_doc(args.doc)
    src = "说明"
    if args.history:
        read_history(args.history, bm, tab)
        src = args.history
    shown = [t for t in sorted(bm) if t >= 1.224]
    window = [t for t in shown if t >= 1.226]
    out = [
        "",
        "## 记下的边界运动驱动单方程扩散，li(t) 对 0.917（S1y）",
        "",
        f"`bm` 行 {len(bm)} 行（{min(bm):.3f}–{max(bm):.3f} s），`Te0`/`a`/`κ` 来自 {src}；"
        f"缺的行用 1.224 s 的值。脚本 `docs/iter-dina-py-75ma-ohmic-s1/s1y_li_diffusion.py`，不 import `cedes`。",
        "",
        "| 算例 | 假设 | " + " | ".join(f"{t:.3f}" for t in shown) + " | 窗内最大 |",
        "|---|---|" + "---|" * (len(shown) + 1),
    ]
    above = {}
    for key, label, kw in CASES:
        li = run(bm, tab, **kw)
        w = max(li[t] for t in window)
        above[key] = [f"{t:.3f}" for t in window if li[t] >= LI_FROZEN]
        out.append(f"| {key} | {label} | " + " | ".join(f"{li[t]:.3f}" for t in shown) + f" | {w:.3f} |")
    main_hits = sum(len(v) for k, v in above.items() if k != "H")
    out += [
        "",
        f"1.226–1.248 s 上 li ≥ {LI_FROZEN}：A–G 共 {main_hits} 格；H 是 {', '.join(above['H']) or '无'}。",
        "",
    ]
    text = "\n".join(out)
    print(text)
    if args.append:
        with open(args.doc, "a", encoding="utf-8") as fh:
            fh.write(text)


if __name__ == "__main__":
    main()
```

### 2.2 怎么跑

OpenBLAS、MKL、NUMEXPR、VECLIB、OMP 都限制为 1 个线程。先只打印，不写：

```bash
python3 docs/iter-dina-py-75ma-ohmic-s1/s1y_li_diffusion.py
```

在 nkuai 的工作区，`runs/s1u_bm130/history.csv` 在时，再用它补 1.204–1.222 s 的 `Te0`、`a`、`κ`，打印对照：

```bash
python3 docs/iter-dina-py-75ma-ohmic-s1/s1y_li_diffusion.py --history runs/s1u_bm130/history.csv
```

P1、P2 判过以后，用有 `history.csv` 的那一种加 `--append` 写进说明（没有 `history.csv` 就用第一种）。只追加这一节，不改说明里已有的行。

### 2.3 预测

- **P1**（只读说明）：第一条命令打出的表里，`bm` 是 23 行（1.204–1.248 s）；八行依次是：
  - E `0.772 0.629 0.460 0.302 0.197 0.123 0.084 0.060 0.043 0.034 0.026 0.024 0.019`，最大 `0.629`；
  - A `0.814 0.673 0.502 0.361 0.274 0.215 0.190 0.177 0.170 0.174 0.171 0.194 0.188`，最大 `0.673`；
  - B `0.869 0.732 0.565 0.439 0.373 0.334 0.329 0.335 0.345 0.371 0.382 0.430 0.438`，最大 `0.732`；
  - C `0.911 0.775 0.611 0.492 0.434 0.401 0.403 0.414 0.428 0.460 0.475 0.528 0.539`，最大 `0.775`；
  - D `0.984 0.861 0.717 0.620 0.586 0.575 0.601 0.635 0.671 0.724 0.756 0.828 0.851`，最大 `0.861`；
  - F `0.855 0.719 0.565 0.456 0.401 0.369 0.368 0.375 0.385 0.409 0.418 0.459 0.463`，最大 `0.719`；
  - G `0.830 0.689 0.532 0.429 0.387 0.368 0.378 0.395 0.413 0.447 0.464 0.518 0.531`，最大 `0.689`；
  - H `1.048 0.923 0.752 0.608 0.523 0.465 0.452 0.452 0.459 0.485 0.496 0.547 0.556`，最大 `0.923`；

  （列是 1.224、1.226、…、1.248 s。）最后一行是 `1.226–1.248 s 上 li ≥ 0.917：A–G 共 0 格；H 是 1.226。`
- **P2**（加 `--history`）：A–G 仍是 0 格，H 仍只有 1.226 s；1.224–1.248 s 各数与 P1 差不超过 0.05（§0.4 把 1.204–1.222 s 的 `a` 换成 1.6 m 时最多差 0.029）。

### 2.4 怎样判

- **A–G 在 1.226–1.248 s 共 0 格**（P1 的预测）：li 在写明的范围里整段低于 0.917，走 §3 第一条。
- **A–G 里有格 ≥ 0.917，但不是整段**：这一窗 li 的号在范围里不一侧，按负结果记下是哪一格、哪个算例，不走 §3 任何一条。
- **A–G 在 1.226–1.248 s 全部 ≥ 0.917**：走 §3 第二条。
- H 只记，不判。

P1 不对而 P2 对，或者反过来，都把两张表原样写进说明，按有 `history.csv` 的那张判。

## 3. 两种号之后的求解器改动（本片不写，只说会是什么）

1. **li 低于 0.917（预测）。** 按 §0.6，上游方程给的剖面在这一窗会比 CEDES 固定的 0.917 往外推得更多。冻结的 li 不是边界被推上外侧限制器的原因。由此而来的求解器改动是**没有**：`break` 相不打开 `diffuse_current`（`a_dina.py:774` 仍只在 `equil2`），`_lp`（`:846`）里的 li 仍是 0.917，`enc *= Ip / enc[-1]`（`:896`）不动。剖面形状这一处和 S1x 的电阻项一起关上。下一片从 §4 还没读的几条里挑，不回到已经关上的候选。
2. **li 高于 0.917。** 那时 CEDES 固定的 0.917 偏小，在固定通量下 `Ip` 偏大、所需 `B_v` 偏大，号和失败一致。会跟着来的改动（另写一份方案，不在本片）：只在 `--ip-schedule upstream` 下，切换以后的 `break` 相每步按本脚本的方式先按 `Φ_b` 比例冻结搬移 `enc`、再用已有的 `diffuse_current` 扩散，用 `internal_inductance(rho, enc, Ip)`（`:801`）的值代替 0.917 传给 `_lp`（`:846`）。`_lp` 本身、`M_p`、`_paint` 不换；不放回 S1u 等离子体行右端的 `ptor` 项（`s`），不放回 S1r 的场衰减；15MA 的列逐字节不变。

## 4. 还没读的

1. `pulse_schedule` `test/177/1` 在 1.2–1.3 s 的 `pf_active%supply(k)%voltage%reference`、`coil(k)%current%reference`，和 `dat/volt.dat`、`dat/scr_data.dat` 是否相同。公开树里没有这份 IDS；本片不去取，不编它的数。
2. 上游 `DIFMF_1` 在 1.204 s 的 `psi(i)`（定 §0.3 第 1 条的 `ν`；只有它能让 1.226 s 一点翻号），nkuai 那份上游是按 `st00_header.sh` 还是按默认 `Makefile` 构建的（定 `coef_sigk` 是 0 还是没有定值），`ajb(i)` 和 `Zeff` 在这一窗多大。这些只会收窄 §0.4 的范围，P1 的号在范围里已经定了。
3. S1v §2 第 4 条（真空室电流、导体在磁轴处的场、边界点）仍然没有。只列着，不作为候选重开。

## 5. 不在这一片做

- 改仿真代码、跑放电、跑 15MA、开 PR、合并。
- 在求解器里放回 S1r 的场衰减或 S1u 的 `ptor` 项；在 `break` 相打开电流扩散；改 `_lp` 的 li；§3 第二条的改动。
- 重开 R 方向权重（S1w）、D2（S1v）、电压通路、电阻项（S1x）作为候选。
- 把 1.200 s 的冻结延到后面的步；收未收敛的步；放回 eps ×1.5；加第二个 `ptoke1` 循环。
- 打开 Picard 混合 0.5、圆盘均匀电流、混合前的 `dpsi`、`e_sep`；改椭圆支；换 `_lp`、`M_p`、`_paint`；加打印诊断。
- 把脚本放进 `tools/`；在脚本里 import `cedes`；编 `test/177/1` 的数。
- C++/Fortran，1.30 s 以后，15MA 的任何列。

## 6. 完成的定义

本文这一片：

- 本文以一次提交加到 `cursor/iter-dina-py-338e`，作者 `cursor-agent <cursor-agent@local>`，只含 `docs/cedes-iter-py-75ma-ohmic-s1y-plan.md`；同一份文件写到 Project store 的 `docs/cedes-iter-py-75ma-ohmic-s1y-plan.md`。
- `git diff --stat 958f767 HEAD -- cedes tests tools` 没有输出。
- 不开 PR。

照本文实施的那一片：

- 一次提交只含 `docs/iter-dina-py-75ma-ohmic-s1/s1y_li_diffusion.py`（§2.1 原样）和说明末尾追加的那一节（脚本 `--append` 写的，加 P0a、P0b、P1、P2 的「对」或「不对」）。
- `git diff --stat 958f767 HEAD -- cedes tests tools` 仍没有输出；七个 md5 不变；没有新的 `runs/`。
- 按 §2.4 写明走 §3 哪一条，或者是负结果。不写 §3 的改动。不开 PR。

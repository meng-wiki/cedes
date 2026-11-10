---
cursor:
  subagentId: "bc-d29199c4-76af-5e62-864d-6ab63a77c560"
---

# CEDES ITER 纯 Python：7.5MA_30ka_ohmic 第二十八份方案（S1x：读上游 `Ip` 方程里的电阻项有多大，以及冻结的 `j(ρ)=1−ρ²`（li 固定 0.917）对上游扩散剖面，在 S1u 试验 1.226–1.248 s 上有没有把边界推上外侧限制器的号；负结果，不写实施）

对象：`meng-wiki/cedes` 分支 `cursor/iter-dina-py-338e`，基于 `c71dba3`（`c71dba32948f28e2a492a9773f12b7d1f4258dfc`，在说明里记下 S1u 的 `Te0`、几何和线圈 `ΔI`，只有文档）。仿真代码仍是 `958f767`：`git diff 958f767 -- cedes tests tools` 为空。`cedes/dina/a_dina.py` md5 `548c8c108177e1808dc2591ec8409e51`，`cedes/dina/ptoke.py` `2ac88153e063288f17965fa0f8304e4b`，`cedes/dina/circuit.py` `107cf2d3d859c3f87752ed342433fd96`，`cedes/dina/machine.py` `8c52c302caf4e101488f0475a0ed8a4d`，`cedes/dina/transport.py` `ceb85ddd65926297bccdbd11c2af58a8`，`cedes/io/adapters/dina_scenario.py` `81906e23134d05819c38577400d78cde`，`tests/dina/test_ip_schedule.py` `6add7a0d7142e95e6b65a5462d378be1`；15MA md5 `8cc7c2482366783476a9fc72c319ff50`。上游是公开的 DINA-IMAS `release/3.4` @ `91f28d3a7a62abd267f8bd87d2c892b2962ac338`（`https://github.com/iterorganization/DINA-IMAS.git`，克隆在 `/tmp/dina`，`git rev-parse HEAD` 就是这个提交）。本文的上游行号都在这棵树上用 `sed -n` 逐行核过，没有用 `ref_simulator` 那份 fork 的行号。

本文只是计划。写本文时没有改仿真代码、没有跑放电、没有开 PR。本片只读 S1w §2 第 2 条留下的电阻项：它在上游 `Ip` 方程里有多大，以及 CEDES 冻结的 `j(ρ)=1−ρ²`（li 固定在 0.917）对上游每步扩散的剖面，在 1.226–1.248 s 上有没有号。温度、`a`、`κ`、`Ip` 用 `c71dba3` 在说明里新加的那一节（「留下的 S1u 记录里，S1w §0.6 和 S1v §0.5 没打印的量」）。**结论：上游 `Ip` 方程（`tpl_cal_c`，`n_dif=0`、`ntay>next` 那一支）不是 `R_p·I_p` 的形式。它是 `DIFMF_1` 扩散方程在边界上的第三类边界条件：`pll` 只是外电感，电阻损耗和内电感的变化合在边界通量的变化 `dm0(n)−dmn(n)`（`udd_dif`）里，由扩散解给出，分不开。按 CEDES 自己的 `R_p` 公式和记下的 `Te0`、`a`、`κ`、`Ip` 估，1.226–1.248 s 的电阻通量损耗是 12.5–99.6 mWb，只占同一段 `Δ(L_p I_p)=+2.18 Wb` 的 0.6–4.6%，折合 `Ip` 0.4–3.2 kA；而 li 每变 0.1 就是 55–65 mWb。所以剖面形状那一处比电阻那一处大。两处的号都定不了。电阻那一处，上游的边界回路电压要看边界附近的 `psi(i)`，而且在这一窗上游的电导率因子 `1+coef_sigk·ai` 本身没有定值（`key_sig_coef` 在 `equil` 这条路上没有赋值，`coef_sigk` 是未初始化的局部量）。形状那一处，在固定通量下 li 小反而往外推（S1w §0.7「li 大往外推」是固定 `Ip` 时的说法，CEDES 的等离子体行是守通量的，这里改正）；可是上游 li 比 0.917 大还是小，要看两对方向相反的效应谁大，只有上游每步的 `psi(i)` 能定。所以这是负结果：缺的量是上游 `DIFMF_1` 在 1.206–1.248 s 每步输出的 `psi(i)`（等价地 `dm0(i)`）。没有实施一节，不挑已经关着的约束。**

## 约束

S1u 试验（说明 `docs/iter-dina-py-75ma-ohmic-s1/说明.md` 的「等离子体行加上游 `ptor` 边界项，并放回虚拟场衰减（S1u）」一节）保留了虚拟场衰减，并从等离子体行右端减去 `ptor` 项。1.226 s 起 `Φ_b` 下降、`s<0`，1.248 s `a=0.5462` m 贴在外侧限制器上，1.250 s 进椭圆支。改动已经退回。`c71dba3` 那一节按 S1w §0.6 的公式和方案的 `ne`、`Ti` 界限算出：β_p 在 1.226 s（0.690–2.069）和 1.228 s（0.546–1.638）整段高于 1/2，1.230–1.236 s 跨过 1/2，1.238 s（0.163–0.490）到 1.248 s（0.088–0.263）整段低于 1/2。`Ti` 和体平均 `ne` 不在文件里，所以这些仍是界限。S1w 已经说明 β_p>1/2 时 R 方向权重那一处对收缩是反号；本文不实施那一处权重。S1v 的 D2 不重做：文件里有各线圈的 `ΔI` 和虚拟场，没有真空室电流和磁轴处的导体场，`fdd − M_p·I` 的两部分都仍然没有号。

本文不为对照而放回 S1r 的场衰减或 S1u 的 `ptor` 项，不加打印诊断。已经关上的仍然关着：冻结只留在切换那一步；不收未收敛的步；不放回 eps ×1.5；不加第二个 `ptoke1` 循环；Picard 混合 0.5、圆盘均匀电流、混合前的 `dpsi`、`e_sep` 关着；椭圆支不动；不换 `_lp`、`M_p`、`_paint`。只写 Python。15MA 的列逐字节不变。不过 1.30 s。`pulse_schedule` `test/177/1` 照旧列着（§2）。

不做：§3 那些。不开 PR，不合并。

## 0. 依据

### 0.1 上游 1.2–1.3 s 每步的 `Ip` 方程

S1w §0.1 已经读过：1.2–1.3 s 走 `equil`（`a_dina.f:416`、`:418`），切换后每步在 `n_matlab_kav.f:1812` `call tpl_cal()`。`n_matlab_kav.f:1295` 那一句 `c	call li_d()` 是注释，所以这一窗没有地方改 `n_dif`（它只在 `disr.f` 的 `li_d_c` 里置），按 0 读。

- `ndop1_new2_400.f:298` `subroutine tpl_cal()`，`:310` `subroutine tpl_cal_c(`。`:372` `if(n_dif.eq.0)then`，先给 `:374` `UDM=0.`、`:375` `ZDM=tpl*4.*PI/( 10.*F(n) )`、`:376` `L3=3`（`Ip` 给定的边界条件）。`:379` `udd_ex=-(fdd-fdd0)/(tay*100.)`、`:381` `udd=udd_ex`：外导体在边界上的通量变化，就是 S1v 读的 `fdd`。
- `:415` `if(ntay.gt.next)then` 里改成 `:418` `UDM=4.*PI/( 10.*PLL*f(n) )`、`:419` `ZDM=UDM*(-DMN(n)+pll0*tpl0+udd*tay*100. )`。`:424` `CALL DIFMF_1()`。之后 `:433` `tpl_tor=-coef*c2(n)*psi(n)`、`:434` `if(ntay.gt.next)tpl=tpl_tor`：新的 `Ip` 是扩散解在边界上的梯度。
- `DIFMF_1_c` 把 `ZDM`、`UDM`、`L3` 交给 `ddunew0.f:397-398` `CALL PROGP(N,A,B,C,TETA,AGK,U,B0,DM,Z,WDM,FDM,` / `*ZDM,UDM,EPS0,L3)`，`:394` `DM(N)=dm0(n)`。`progonu.f:49` `SUBROUTINE PROGP`，`:79-80` `IF(LL.NE.3)GO TO 9`、`T(N)=(ZN-Z(N))/(U(N)-UN)`，`:82` `W(N)=U(N)*T(N)+Z(N)`。消去 `Z(N)`、`U(N)` 就是 `W(N) = UN·T(N) + ZN`，即边界梯度 `W(n)`（正比于 `tpl·pll` 那一项）等于 `UDM·( dm0(n) − dmn(n) + pll0·tpl0 + udd·τ )`。`ddunew0.f:412` `psi(i)=WDM0(I)/GK(I)` 再把 `W` 换回 `psi`。
- `pll` 是 `pl_integ` 给的（`neq0_sep_lim_32.f:3831` `subroutine pl_integ()`，`:3917` `pll=fpl*2.*pi/tpl`），即等离子体电流在边界上的自通量除以 `tpl`，只是外电感。`ndop1_new2_400.f:1839-1842` `pll0=pll`、`tpl0=tpl`、`ves_fdd0=ves_fdd`、`fdd0=fdd` 在收下以后存成下一步的旧值。

所以上游每步的 `Ip` 方程是 `pll·tpl − pll0·tpl0 = udd·τ + (dm0(n) − dmn(n))`（单位和号按 `UDM` 的定义），右端第二项就是 `:441` `udd_dif=-(dm0(n)-dmn(n))/(tay*100.)` 乘 `−tay·100`。**这一项是边界上的极向通量在这一步里的变化，由扩散方程整体解出来，里面合着电阻损耗和内电感（剖面形状）的变化，上游没有把它们拆成两项。** `:443` 只在 `kpr.eq.1` 时打印它。

### 0.2 电阻在上游扩散方程里怎样进来

- `ddunew0.f:310` `tsig(i)=txx**1.5*sigk(i)/(1.+coef_sigk*ai(i))`，`:337` `SIG(I)=SIG0/tsig(i)/C3(I)*f(i)`：电导率正比于 `Te^1.5·sigk`，再除以 `1+coef_sigk·ai`。`te0` 是 `into_imp_kav` 的 `1−a²` 形，边界 `break_new.f:2140` `te_b=1.d0`（S1w §0.2）。
- `ddunew0.f:93` `if(key_sig_coef.eq.1)then`、`:96` `coef_sigk=0.38`。整棵树里 `key_sig_coef` 只在 `n_matlab_kav2.f:212` 和 `n_matlab_kav3.f:205` 赋值（`ddunew0.f:83` 那一句是注释），两处都只在 `tt>tt_kavin` 以后执行（`a_dina.f:416`、`:424`、`:429`）。`src/scenario/Makefile:6` 只有 `FCFLAGS?=-fPIC -w`，没有 `-fno-automatic` 或 `-finit-local-zero`。所以在 1.2–1.3 s，`coef_sigk` 是没有赋过值的局部量，**上游这一窗的电导率因子从源码定不出来**。
- `:113` `if(ntay.gt.next.and.i_old.eq.1)ptor=1`，`:352` `dfma(i)=-ptor*(dfmax(i)-dfmax0(I))/tay`：环向通量随边界变化的那一项（S1u 搬进 CEDES 等离子体行的就是它的电流部分，`:481` `tok=-tokel-ptor*tokfi+kbu*tokbut+kuv*tokuv+kae*tokae`）。在上游它是扩散方程里的平流项，决定边界长大或收缩时剖面怎样变。
- `:246` `kbu=1`、`:250` `if(ntay.lt.4)kbu=0`：bootstrap 源在这一窗开着。它的大小要 `ajb(i)`，本片不估。

### 0.3 CEDES 这一窗的等离子体行

- `circuit.py:7` `d/dt (L_p I_p + M_p · I) + R_p (I_p - I_bs) = 0.`，`:42` `A[n, n] = float(inductance) + float(dt) * float(resistance_p)`，`:45` `rhs[n] = float(psi_p_old) + float(dt) * float(resistance_p) * float(I_bootstrap)`。
- `a_dina.py:846` `lp = _lp(geo.R_geo, geo.a, li)`，`:105-106` `_lp` 是 `μ₀R(ln(8R/a) − 2 + li/2)`：外电感和内电感合在一起，内电感用固定的 li。
- `a_dina.py:801` `li = internal_inductance(rho, enc, Ip)`、`:802` `_lp0, rp, ibs = lp_rp(...)`；`transport.py:500` `sigma = sauter_sigma(...)`、`:509` `rp = float(np.clip(p_oh / ip ** 2, 1.0e-12, 1.0e-2))`，`p_oh` 是 `η·j²` 按冻结的 `1−ρ²` 电流积分。`a_dina.py:728` 温度是 `25+(Te0−25)(1−ρ²)`，边界 25 eV。`:702` `phase = "break"`，`:774` 的扩散只在 `equil2` 那一支，`:896` `enc *= Ip / enc[-1]` 只归一，li 恒为 0.917（S1w §0.5）。
- `rp` 只写进 checkpoint（`a_dina.py:933`），不在 history 里；说明新一节也没有 `Zeff` 列。

所以 CEDES 把上游合在 `dm0(n)−dmn(n)` 里的东西拆成两项：电阻项 `R_p·I_p`（冻结剖面上的欧姆功率除以 `I_p²`），和 `L_p` 里固定的 `li/2`（内电感不随剖面变）。比较「电阻项」就是比较这两项各自和上游的差。

### 0.4 电阻项有多大

上游那一项要扩散解，没有记录。只能用 CEDES 自己的形式，代入说明新一节记下的 `Te0`、`a`、`κ`、`(Rmin+Rmax)/2`、`Ip` 估量级（只是估计，不是判据）：`η = 5.2×10⁻⁵·lnΛ·f / Te^1.5`（Ω·m，`Te` 用 eV，`lnΛ=17`，Spitzer 平行电阻率，Z=1），`Te(ρ)=25+(Te0−25)(1−ρ²)`；`R_p = 8R/(a²κ)·∫η(1−ρ²)²·2ρdρ`（`j∝1−ρ²` 在椭圆截面上）；`V_res = R_p·I_p`；`L_p` 用 `_lp`，li=0.917。`f` 把 Zeff（1–4）和新经典修正（1–2）合成一个界限 1–8，因为两者都没有记录。结果（§1 P0c）：

| 量 | f=1 | f=8 |
|---|---|---|
| `V_res` 1.226 s | 0.13 V | 1.01 V |
| `V_res` 1.248 s | 1.11 V | 8.87 V |
| `∫V_res dt`，1.226–1.248 s | 12.5 mWb | 99.6 mWb |
| 折合 `ΔIp = ∫V_res dt / L_p(1.248)` | 0.4 kA | 3.2 kA |
| 中心电阻时间 `μ₀a²κ/η(0)`，1.226 s / 1.248 s | 42.9 s / 5.8 s | 5.4 s / 0.7 s |
| 25 eV 处 22 ms 的扩散深度 | 0.35 m | 1.00 m |

同一段 `L_p I_p` 从 2.005 Wb 涨到 4.187 Wb，`Δ(L_p I_p)=+2.183 Wb`。电阻通量损耗只占 0.6–4.6%，折合的 `Ip` 也远小于这一段记下的 `Ip` 起伏（1.224→1.232 s 降 14.1 kA，再回升 6.4 kA）。另一方面，内电感那一项 `μ₀R·I_p·Δli/2` 每 `Δli=0.1` 在 1.226 s 是 55 mWb、1.248 s 是 65 mWb：li 只要差 0.02–0.15，就和整个电阻项一样大。**在这一窗，剖面形状那一处在量级上压过电阻那一处。**

### 0.5 电阻那一处的号

固定导体电流，`R_p` 偏小时 CEDES 的 `Ip` 偏大。外场不变而 `Ip` 偏大，所需垂直场 `μ₀I_pΛ/(4πR)` 超过外场，等离子体往外走，号和「推上外侧限制器」一致。所以要知道的是上游这一窗的电阻损耗比 CEDES 的 `R_p·I_p` 大还是小。

定不了。(i) 上游没有 `R_p`，损耗在 `dm0(n)−dmn(n)` 里，要分出来就要边界附近的 `psi(i)` 和 `j(i)`（`ddunew0.f:412` 之后才有）。(ii) 上游的边界温度 `te_b=1`，CEDES 是 25 eV，边缘 `η` 上游大得多；但上游在边界上 `ppx(n)=pffx(n)=0`（S1w §0.4），边缘电流多大也要扩散解。(iii) 上游这一窗的 `1+coef_sigk·ai` 没有定值（§0.2）。(iv) Sauter 和 `Te^1.5·sigk` 两种电导率之比要 Zeff 和 q，说明新一节没有记录。再加上量级只是 `Ip` 的 0.3–2.4%，即使有号，也说明不了 `a` 从 1.815 m 缩到 0.546 m。这一处不写成候选。

### 0.6 剖面形状那一处的号：在固定通量下 li 小往外推

S1w §0.7 写的是「li 大，往外的力就大」。那是 `Ip` 固定时的说法。CEDES 的等离子体行守的是通量（§0.3），所以要在固定 `ψ_p = L_p I_p`（`M_p·I` 不变）下看。`I_p = ψ_p / (μ₀R(X + li/2))`，`X = ln(8R/a) − 2`；所需垂直场 `B_v = μ₀I_p/(4πR)·(X + 1/2 + β_p + li/2) = ψ_p/(4πR²)·(X + 1/2 + β_p + li/2)/(X + li/2)`。对 li 求导，分子是 `−(1/2 + β_p)/2`，对任何 β_p ≥ 0 都是负的。**所以在固定通量下 li 小，`I_p` 涨得比 Shafranov 因子降得多，所需 `B_v` 变大，往外推。** 这和 `c71dba3` 那张 β_p 表跨不跨 1/2 无关。按这一条，若上游这一窗的 li 低于 0.917，CEDES 固定的 0.917 就让它往外推得**少**，号和收缩相反；若上游 li 高于 0.917，号和收缩一致。

上游 li 在 1.226–1.248 s 比 0.917 大还是小，要看两对方向相反的效应：

1. 1.206–1.226 s 边界长大。`dfma` 平流项让新加的外层磁面带着边界上的 `dmn`，几乎不载电流，剖面变尖，li 变大；同一段 `Ip` 从 1.204 s 103 kA 涨到 1.224 s 141 kA，新增电流先进外层（趋肤），li 变小。
2. 1.226–1.248 s `Φ_b` 掉了 92%。中心的电阻时间是 0.7–42.9 s，比 22 ms 长得多，中心那部分电流冻着；按 `1−ρ²` 算，内 8% 环向通量只载 15% 电流，其余要由边界条件补成 `tpl`，又是趋肤，li 变小。可是 25 eV 处 22 ms 的扩散深度是 0.35–1.00 m，已经和 1.248 s 的 `a=0.546` m 相当（上游边界 1 eV，更快），边缘那层会往 `σ∝Te^1.5` 的稳态弛豫；`(1−ρ²)^1.5` 比 `1−ρ²` 更尖，li 变大。

两对里哪一边大，只有上游扩散解给得出。还有一点：li 变了，铺出来的电流分布跟着变，`M_p·I` 也变；这是 S1v D2 里「边界与电流分布的移动」那一部分，要磁轴附近的导体场，仍然没有记录。**所以剖面形状那一处的号也定不了。**要在 CEDES 里复现上游的剖面，还得在 `break` 相打开扩散并带上 `dfma` 平流项（即 S1u 的 `ptor`），这是 §3 不做的事；本片没有实施，这一点只记下。

### 0.7 结论

上游 `Ip` 方程是扩散方程的边界条件，外电感 `pll` 单列，电阻损耗和内电感变化合在 `dm0(n)−dmn(n)` 里。按记下的 `Te0`、`a`、`κ`、`Ip` 估，电阻那一部分是 12.5–99.6 mWb，`Δ(L_p I_p)` 的 0.6–4.6%，折合 `Ip` 0.4–3.2 kA，号要上游边界附近的 `psi(i)`，而上游这一窗的电导率因子本身也没定值。剖面形状那一部分每 `Δli=0.1` 是 55–65 mWb，比电阻那部分大；在固定通量下 li 小往外推，这改正了 S1w §0.7 的说法；但上游 li 在 0.917 哪一边要看两对相反效应，只有上游每步的 `psi(i)` 能定。**没有一处电阻项或剖面形状的不一致能确定地把边界推上外侧限制器。缺的量是上游 `DIFMF_1` 在 1.206–1.248 s 每步的 `psi(i)`（等价 `dm0(i)`，由它得到 `udd_dif` 和 li）。** 按题目，这是负结果：**本文没有实施一节**，不挑已经关着的约束，不放回 S1r 的衰减或 S1u 的 `ptor` 项，不在 `break` 相打开扩散，不改 `R_p`。

## 1. 只读核对

不重跑放电，不改代码。下面的命令只用来复核本文引用的行。

```bash
git rev-parse HEAD HEAD~1
git diff --stat 958f767 HEAD -- cedes tests tools
md5sum cedes/dina/a_dina.py cedes/dina/ptoke.py cedes/dina/circuit.py cedes/dina/machine.py cedes/dina/transport.py cedes/io/adapters/dina_scenario.py tests/dina/test_ip_schedule.py
sed -n '105,106p;702p;728p;774p;801,802p;846p;896p' cedes/dina/a_dina.py
sed -n '7p;42p;45p' cedes/dina/circuit.py
sed -n '498p;500p;509p' cedes/dina/transport.py
git ls-files runs | wc -l

D=/tmp/dina; S=$D/src/scenario
git -C $D rev-parse HEAD
sed -n '6p' $S/Makefile
grep -rn 'key_sig_coef *=' $S
sed -n '1295p;1812p' $S/n_matlab_kav.f
sed -n '298p;310p;372p;374,376p;379p;381p;415p;418,419p;424p;433,434p;441p;443p;1839,1842p' $S/ndop1_new2_400.f
sed -n '1p;14p;81p;93p;96p;113p;172p;246p;250p;310p;337p;352p;394p;397,398p;412p;481p' $S/ddunew0.f
sed -n '49p;79,80p;82p' $S/progonu.f
sed -n '3831p;3917p' $S/neq0_sep_lim_32.f
sed -n '2140p' $S/break_new.f
```

预测（逐条写「对」或「不对」）：

- **P0a**：`HEAD` 是 `c71dba32948f28e2a492a9773f12b7d1f4258dfc`（本文提交以前），或本文提交本身、其 `HEAD~1` 是 `c71dba3…`。`git diff --stat` 没有输出。七个 md5 依次是 `548c8c108177e1808dc2591ec8409e51`、`2ac88153e063288f17965fa0f8304e4b`、`107cf2d3d859c3f87752ed342433fd96`、`8c52c302caf4e101488f0475a0ed8a4d`、`ceb85ddd65926297bccdbd11c2af58a8`、`81906e23134d05819c38577400d78cde`、`6add7a0d7142e95e6b65a5462d378be1`。`a_dina.py`（去掉行首空白）依次打出 `def _lp(R, a, li) -> float:`、`return float(MU0 * float(R) * (np.log(8.0 * float(R) / max(float(a), 1.0e-3)) - 2.0 + 0.5 * float(li)))`、`phase = "break"`、`te = 25.0 + (te0 - 25.0) * (1.0 - rho ** 2)`、`enc = diffuse_current(rho, enc, te, charge.ne, charge.zeff, q, R0, a0, kappa, Ip, dt)`、`li = internal_inductance(rho, enc, Ip)`、`_lp0, rp, ibs = lp_rp(R0, a0, kappa, li, enc, te, charge.ne, charge.zeff, q, rho)`、`lp = _lp(geo.R_geo, geo.a, li)`、`enc *= Ip / enc[-1]`。`circuit.py` 打出 `d/dt (L_p I_p + M_p · I) + R_p (I_p - I_bs) = 0.`、`A[n, n] = float(inductance) + float(dt) * float(resistance_p)`、`rhs[n] = float(psi_p_old) + float(dt) * float(resistance_p) * float(I_bootstrap)`。`transport.py` 打出 `lp = MU0 * float(R) * (np.log(8.0 * float(R) / max(float(a), 1e-3)) - 2.0 + 0.5 * float(li))`、`sigma = sauter_sigma(te, ne, q, R, np.clip(rho * a / max(R, 0.05), 1e-4, 0.9), zeff)`、`rp = float(np.clip(p_oh / ip ** 2, 1.0e-12, 1.0e-2))`。`git ls-files runs | wc -l` 是 `0`。
- **P0b（上游）**：`HEAD` 是 `91f28d3a7a62abd267f8bd87d2c892b2962ac338`。`Makefile` 第 6 行是 `FCFLAGS?=-fPIC -w`。`grep` 打出 `n_matlab_kav2.f:212`、`n_matlab_kav3.f:205` 两行 `key_sig_coef=1.d0`，以及 `ddunew0.f:83` 的注释行 `! key_sig_coef=1.d0`，没有别的。`n_matlab_kav.f`（去掉行首空白）打出 `c	call li_d()`、`call tpl_cal()`。`ndop1_new2_400.f` 依次打出 `subroutine tpl_cal()`、`subroutine tpl_cal_c(`、`if(n_dif.eq.0)then`、`UDM=0.`、`ZDM=tpl*4.*PI/( 10.*F(n) )`、`L3=3`、`udd_ex=-(fdd-fdd0)/(tay*100.)`、`udd=udd_ex`、`if(ntay.gt.next)then`、`UDM=4.*PI/( 10.*PLL*f(n) )`、`ZDM=UDM*(-DMN(n)+pll0*tpl0+udd*tay*100. )`、`CALL DIFMF_1()`、`tpl_tor=-coef*c2(n)*psi(n)`、`if(ntay.gt.next)tpl=tpl_tor`、`udd_dif=-(dm0(n)-dmn(n))/(tay*100.)`、`if(kpr.eq.1)print *,' udd_dif udd_ps',udd_dif,udd_ps`、`pll0=pll`、`tpl0=tpl`、`ves_fdd0=ves_fdd`、`fdd0=fdd`。`ddunew0.f` 依次打出 `SUBROUTINE DIFMF_1()`、`SUBROUTINE DIFMF_1_c(n,`、`sig0_new=9./(4.*pi*sig0)*1.e4`、`if(key_sig_coef.eq.1)then`、`coef_sigk=0.38`、`if(ntay.gt.next.and.i_old.eq.1)ptor=1`、`psi(i)=(dm0(i)-dm0(i-1))/ha(i)`、`kbu=1`、`if(ntay.lt.4)kbu=0`、`tsig(i)=txx**1.5*sigk(i)/(1.+coef_sigk*ai(i))`、`SIG(I)=SIG0/tsig(i)/C3(I)*f(i)`、`dfma(i)=-ptor*(dfmax(i)-dfmax0(I))/tay`、`DM(N)=dm0(n)`、`CALL PROGP(N,A,B,C,TETA,AGK,U,B0,DM,Z,WDM,FDM,`、`*ZDM,UDM,EPS0,L3)`、`psi(i)=WDM0(I)/GK(I)`、`tok=-tokel-ptor*tokfi+kbu*tokbut+kuv*tokuv+kae*tokae`。`progonu.f` 打出 `SUBROUTINE PROGP(N,A,B,C,TT1,ALF,U,B0,T,`、`IF(LL.NE.3)GO TO 9`、`T(N)=(ZN-Z(N))/(U(N)-UN)`、`W(N)=U(N)*T(N)+Z(N)`。`neq0_sep_lim_32.f` 打出 `subroutine pl_integ()`、`pll=fpl*2.*pi/tpl`。`break_new.f` 打出 `te_b=1.d0`。

P0a、P0b 有一条不对，就把对不上的行原样记下；本文 §0 里引用那一行的结论随之作废。

§0.4 的量级可以用下面这段从说明新一节的表复算（只读，不 import `cedes`）：

```bash
python3 - <<'EOF'
import math
mu0 = 4e-7 * math.pi
rows = []
for l in open('docs/iter-dina-py-75ma-ohmic-s1/说明.md', encoding='utf-8'):
    c = [x.strip() for x in l.strip().strip('|').split('|')]
    if len(c) == 9 and c[3] == '无此列' and 1.226 <= float(c[0]) <= 1.248:
        rows.append((float(c[0]), float(c[1]), float(c[5]), float(c[6]), float(c[7]), float(c[8])))
print(len(rows), rows[0][0], rows[-1][0])
eta = lambda te, f: 5.2e-5 * 17.0 * f / te ** 1.5
def rp(te0, a, k, R, f, n=2000):
    s = sum(eta(25 + (te0 - 25) * (1 - r * r), f) * (1 - r * r) ** 2 * 2 * r / n
            for r in ((i + 0.5) / n for i in range(n)))
    return 8 * R / (a * a * k) * s
lp = lambda R, a: mu0 * R * (math.log(8 * R / a) - 2 + 0.917 / 2)
t0, t1 = rows[0], rows[-1]
L1 = lp(t1[4], t1[2])
for f in (1.0, 8.0):
    V = [rp(te0, a, k, R, f) * Ip for (t, te0, a, k, R, Ip) in rows]
    W = sum(0.5 * (V[i] + V[i + 1]) * 0.002 for i in range(len(V) - 1))
    print(f"f={f:.0f} V 1.226 {V[0]:.2f} V 1.248 {V[-1]:.2f} V int {W*1e3:.1f} mWb dIp {W/L1/1e3:.1f} kA")
d = lp(t1[4], t1[2]) * t1[5] - lp(t0[4], t0[2]) * t0[5]
print(f"LpIp 1.226 {lp(t0[4], t0[2])*t0[5]:.3f} 1.248 {L1*t1[5]:.3f} d {d:.3f} Wb")
for t in (t0, t1):
    print(f"{t[0]:.3f} dli=1 {mu0*t[4]*t[5]/2:.3f} Wb")
for f in (1.0, 8.0):
    print(f"f={f:.0f} tauR 1.226 {mu0*t0[2]**2*t0[3]/eta(t0[1],f):.1f} s 1.248 {mu0*t1[2]**2*t1[3]/eta(t1[1],f):.1f} s d25 {math.sqrt(eta(25,f)*0.022/mu0):.2f} m")
EOF
```

预测 **P0c**：依次打出 `12 1.226 1.248`、`f=1 V 1.226 0.13 V 1.248 1.11 V int 12.5 mWb dIp 0.4 kA`、`f=8 V 1.226 1.01 V 1.248 8.87 V int 99.6 mWb dIp 3.2 kA`、`LpIp 1.226 2.005 1.248 4.187 d 2.183 Wb`、`1.226 dli=1 0.551 Wb`、`1.248 dli=1 0.654 Wb`、`f=1 tauR 1.226 42.9 s 1.248 5.8 s d25 0.35 m`、`f=8 tauR 1.226 5.4 s 1.248 0.7 s d25 1.00 m`。

这些数只给量级；`f`、`lnΛ`、Spitzer 系数都不是 S1u 在这一段记下的值，不能拿来定号。

## 2. 还没读的

S1w §2 第 2 条的电阻项在本片读过结构，号定不了。下面几条仍然没读：

1. `pulse_schedule` `test/177/1` 在 1.2–1.3 s 的 `pf_active%supply(k)%voltage%reference`、`coil(k)%current%reference`，和 `dat/volt.dat`、`dat/scr_data.dat` 是否相同。公开树里没有这份 IDS；本片不去取，不编它的数。
2. 定本片两处号要用、但没有记录的量：上游 `DIFMF_1` 在 1.206–1.248 s 每步的 `psi(i)`（等价 `dm0(i)`），由它得到 `udd_dif`、边界附近的 `j(i)` 和 li。上游这一窗 `coef_sigk` 实际取什么值（§0.2）。CEDES 这一段每步的 `rp`、`Zeff`（只在 checkpoint 里）。`kbu=1` 的 bootstrap 源 `ajb(i)` 在这一窗有多大。
3. S1v §2 第 4 条（D2 要用的真空室电流、导体在磁轴处的场、边界点）仍然没有；§0.6 里 li 变化引起的 `M_p·I` 变化也要它。本文不写怎样取得这些量。

## 3. 不在这一片做

- 改仿真代码、跑放电、开 PR、合并。
- 把 1.200 s 的冻结延到后面的步；收未收敛的步；放回 eps ×1.5；加第二个 `ptoke1` 循环。
- 打开 Picard 混合 0.5、圆盘均匀电流、混合前的 `dpsi`、`e_sep`。
- 改椭圆支；换 `_lp`、`M_p`、`_paint`；在 `_paint` 里加 R 方向权重（S1w §0.6）；在 `break` 相打开电流扩散或改 `R_p` 的电导率（§0.5、§0.6，号定不了）。
- 单独放回 S1u 的 `ptor` 项，或者单独放回 S1r 的场衰减；重做 D2；加打印诊断。
- 重做 PF 电压对照；编 `test/177/1` 的数。
- C++/Fortran，1.30 s 以后，15MA 的任何列。

## 4. 完成的定义

- 本文以一次提交加到 `cursor/iter-dina-py-338e`，作者 `cursor-agent <cursor-agent@local>`，只含 `docs/cedes-iter-py-75ma-ohmic-s1x-plan.md`；同一份文件写到 Project store 的 `docs/cedes-iter-py-75ma-ohmic-s1x-plan.md`。
- `git diff --stat 958f767 HEAD -- cedes tests tools` 没有输出。
- 不开 PR。

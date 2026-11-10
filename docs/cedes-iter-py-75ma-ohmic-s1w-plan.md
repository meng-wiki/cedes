---
cursor:
  subagentId: "bc-4947befb-0bde-50e8-8710-ff6976e4e32e"
---

# CEDES ITER 纯 Python：7.5MA_30ka_ohmic 第二十七份方案（S1w：读两步之间 `pp`/`pff` 的更新；`pff_corr`、`pp_calc`、`DOPP_kav` 和 1.2–1.3 s 的 p′/FF′ 比例在 S1u 试验 1.226–1.248 s 上有没有把边界推上外侧限制器的号；负结果，不写实施）

对象：`meng-wiki/cedes` 分支 `cursor/iter-dina-py-338e`，基于 `2238c39`（`2238c39d0d2d639fb7e6da598b733afb793e33d5`，S1v 方案，只有文档），其下是 `16f8586`（`16f8586db2dea7ad7375f9facdca3e58dd0eb89a`，S1u 记下负结果并退回代码）。仿真代码仍是 `958f767`：1.200 s 切换那一步冻结导体、加虚拟场，收下时把场减掉。`cedes/dina/a_dina.py` md5 `548c8c108177e1808dc2591ec8409e51`，`cedes/dina/ptoke.py` `2ac88153e063288f17965fa0f8304e4b`，`cedes/dina/circuit.py` `107cf2d3d859c3f87752ed342433fd96`，`cedes/dina/machine.py` `8c52c302caf4e101488f0475a0ed8a4d`，`cedes/dina/transport.py` `ceb85ddd65926297bccdbd11c2af58a8`，`cedes/io/adapters/dina_scenario.py` `81906e23134d05819c38577400d78cde`，`tests/dina/test_ip_schedule.py` `6add7a0d7142e95e6b65a5462d378be1`；15MA md5 `8cc7c2482366783476a9fc72c319ff50`。上游是公开的 DINA-IMAS `release/3.4` @ `91f28d3a7a62abd267f8bd87d2c892b2962ac338`（`https://github.com/iterorganization/DINA-IMAS.git`，克隆在 `/tmp/dina`，`git rev-parse HEAD` 就是这个提交）。本文的上游行号都在这棵树上用 `sed -n` 逐行核过，没有用 `ref_simulator` 那份 fork 的行号。

本文只是计划。写本文时没有改仿真代码、没有跑放电、没有开 PR。本片只读 S1v §2 第 2 条：`pp`、`pff` 在两步之间怎样更新（`pff_corr`、`pp_calc`、`DOPP_kav`），以及 1.2–1.3 s 的 p′/FF′ 比例。要回答的是：S1u 试验 1.226 s 起 `Φ_b` 下降、`s` 变号，到 1.248 s `a=0.546` m 贴在外侧限制器上（`Rmin=7.271` m，`Rmax=8.364` m），这段时间里剖面更新有没有一处不一致，它的号会让这一收缩继续下去。**结论：更新的路径读清楚了。`pff_corr` 在整棵树里没有调用者。`DOPP_kav` 只改零维能量和 `zhib`，不改剖面。p′ 由 `pp_calc` 从 `te0`、`tq0`、`pne` 算出；FF′ 不是独立给的，`pff_calc` 先调 `TOKK`，用扩散后的电流密度减去 p′ 那部分，剩下的就是 FF′；`ptoke1` 铺的是 `R·p′ + FF′/R`，再整体缩放到 `tpl`。CEDES 在 1.2–1.3 s 走 `break` 相：`enc` 不扩散，铺的 `j(ρ)` 和 R 无关，压强不进平衡。有两处不一致。第一处是 R 方向的权重：CEDES 的铺法相当于 β_p≈1/2，上游的权重随真实 β_p 变。用说明里能找到的数估出来，1.226 s 的 β_p 约 0.54–1.97，1.248 s 约 0.08–1.47，跨过 1/2，号定不了；而且在收缩开头，这一处更可能是反号，即上游往外推得更多。第二处是 `j(ρ)` 的形状，CEDES 冻结，上游扩散。它的号要看 `DIFMF_1` 每步的输出和电阻项的大小，后者按题目照旧列着。所以这是负结果：没有实施一节，不挑已经关着的约束。**

## 约束

S1u 试验（说明 `docs/iter-dina-py-75ma-ohmic-s1/说明.md` 的「等离子体行加上游 `ptor` 边界项，并放回虚拟场衰减（S1u）」一节）保留了虚拟场衰减，并从等离子体行右端减去 `ptor` 项。1.216 s `Ip` 117.9 kA、`a` 1.701 m，S1r 只有衰减时是 151.4 kA、2.107 m。1.226 s 起 `Φ_b` 从 23.6 Wb 降到 1.248 s 的 1.91 Wb，`s` 变负。1.248 s 是第一行 `a ≤ 0.55`，仍是 `free`；1.250 s 进椭圆支（`swvf drop t=1.250 n=24`）。改动已经退回。本文不为重新打印而放回衰减或 `ptor` 项。S1v 的 D2（`fdd` 对 `M_p·I`）不重做，不加打印诊断，不实施 D2。

已经关上的仍然关着：冻结只留在切换那一步；不收未收敛的步；不放回 eps ×1.5；不加第二个 `ptoke1` 循环；Picard 混合 0.5、圆盘均匀电流、混合前的 `dpsi`、`e_sep` 关着；椭圆支不动；不换 `_lp`、`M_p`、`_paint`。只写 Python。15MA 的列逐字节不变。不过 1.30 s。`pulse_schedule` `test/177/1`、电阻项的大小照旧列着（§2）。

不做：§3 那些。不开 PR，不合并。

## 0. 依据

### 0.1 1.2–1.3 s 上游每步走哪条路

`a_dina.f:416` `if(tt.le.tt_kavin)then`，`:418` `call equil()`，否则 `:429` `call equil2()`。本场景 `tt_kavin` 是 1.3 s，所以 1.2–1.3 s 全走 `equil`（`n_matlab_kav.f`，`src/scenario/Makefile` 里编进去了）。`n_matlab_kav.f:222` 每次进来 `i_en2=i_en2+1`；`:644-645` 切换时置 `key_equil=0`、`i_en2=1`；`:687` `if(i_en2.gt.1) go to 2323`。所以 1.200 s 那一步走 `:918-957`，其后每一步走 `:1161` `2323` 之后。`:1164` `i_kavin=0`，所以 `:1192` 那次 `ppx_pffx` 不走。

切换后的每一步（`2323` 之后）：

1. `:1382`、`:1386`：`ntay ≥ next2+1` 起 `brad=brad*0.95d0`（虚拟场衰减）。
2. `:1456` `2000 continue`；`:1479` `call ppx_pffx()`、`:1480` `call ppx_pffx_corr2`：把 `pp`、`pff`（通量坐标）换到 `ptoke1` 的网格上，并压平边缘。
3. `:1519` `2005`，`:1541` `call ptoke1()` 迭代到收敛；`:1601` `if(int_tok.gt.5)eps2=eps2*2.d0`（这就是上游放宽 eps 的地方，CEDES 这一处关着）。
4. `:1796` `call map_ps()`、`:1801` `call transf_b_tor()`，`:1811` `tpl_in=tpl`，`:1812` `call tpl_cal()`（里面 `ndop1_new2_400.f:424` `CALL DIFMF_1()`，即扩散电流和 S1u 的 `ptor` 项；`:433-434` 由扩散结果给 `tpl`）。
5. `:1819` `call pp_calc()`、`:1820` `call pff_calc()`：用这一步的 `psi(i)` 和上一步末的 `te0`、`tq0`、`pne` 重算 `pp`、`pff`。
6. `:1825` `err_tpl=dabs(tpl-tpl_in)/tpl`，`:1830` `if(err_tpl.gt.1.d-3.and.int_2000.lt.10)it1=1`，`:1832` `if(it1.ne.0)go to 2000`：电流变化超过 1e-3 就带着新剖面回到第 2 步，最多 10 次。
7. 收下以后，`:2015` `if(k_ener.eq.1) then`（`:2547` `k_ener=1` 写死）里 `:2068` `call into_imp_kav()`、`:2078` `call enit_kav(n)`、`:2080` `call DOPP_kav()`：更新下一步要用的温度、密度、电导和 `zhib`。

所以两步之间传下去的是：第 5 步的 `pp`、`pff`（这一步的电流剖面），加上第 7 步的 `te0`、`tq0`、`pne`。第 6 步在同一步里把剖面和 `tpl` 一起迭代，CEDES 没有这一层（§0.5）。本文只记下，不加。

### 0.2 `pp_calc`：p′ 来自零维温度和平的密度

- `ndop1_new2_400.f:2005` `subroutine pp_calc()`；`:2040`、`:2042` `p(i)=( te0(i)+tq0(I) )*pne(i)*200.*1.e-6`；`:2043` `pp(i)=-(p(i)-p(i-1))/(ha(i)*psi(i))*2.*pi*rs0`。
- `te0`、`tq0`、`pne` 由 `into_imp_kav` 给出（`break_new.f:2094`）：`:2190` `den(i)=n_d*10.d0`、`:2192` `pne(i)=den(i)`，密度是平的；`:2140` `te_b=1.d0`、`:2161` `pw_e=2.d0`、`:2201` `psix=a(i)`、`:2202-2203` `te0(i)=te_b+(1.-psix**pw_e)*(te_a-te_b)`，`tq0` 同形；`:2241` `al1=t_e*1.d3/tec` 起把 `te_a` 调到体平均等于零维 `T_e`。所以 p 在 `a`（√ψ_N）上是 `1−a²` 抛物形，幅值由零维温度和 `n_d.dat` 给。
- `DOPP_kav`（`dop_pet.f:186`）在这里只做零维能量的记账和 `zhib`：`:1086` `zhib=zhib*(0.5+0.5*tene_e/tepr)`、`:1091` `zhib=0.5*(zhib0+zhib)`、`:1076` `if(zhib.gt.100.)zhib=100.`。它不写 `te0`、`tq0`、`pne`、`pp`、`pff`；对剖面的作用只是通过下一步的输运改变 `T_e`，再经 `into_imp_kav` 进 `pp_calc`。

### 0.3 `pff_calc`：FF′ 是电流减去 p′ 后剩下的部分；`pff_corr` 不用

- `ndop1_new2_400.f:2070` `subroutine pff_calc()`，`:2097` 第一句 `CALL TOKK(N,RS0)`，之后只由 `pff` 积出 `F`（`:2112` `f(n)=bt0`），不再改 `pff`。
- `TOKK`（`diter_1.f:387`）：`:420` `c20(i+1)=-c2(i+1)*psi(i+1)`，`:424` `tok1(i)=dkof*( 2.*aak(i)*ai(i)+bbk(i) )/s(i)`，即由 `DIFMF_1` 给的 `psi(i)` 求出面平均的环向电流密度；`:442-443` `PFF(I)=-2.*s(i)/(c3(i)*2.*pi*rs0)*(TOK1(I)/dkof+PP(I)*VI(I)/(RS0*S(I)))`。所以 FF′ = −(电流密度 + p′ 项)。p′ 变大，FF′ 就等量往反方向变，面平均电流不变。
- `pff_corr`（`ndop1_new2_400.f:652`）在整棵树里只有定义：`grep -rn pff_corr` 只打出这一行。它按 `uli` 迭代一个多项式电流形状，在这棵树上不会被执行。

### 0.4 `ppx_pffx`、`ppx_pffx_corr2` 和 `ptoke1` 怎样铺电流

- `ppx_pffx`（`ndop1_new2_400.f:1901`）：`:1929-1930` `dpoa=(dm0(i)-dm0(1))/(dm0(n)-dm0(1))`、`poa(i)=sqrt(dpoa)`，`:1935` `aiz(i)=0.5*(poa(i)+poa(i-1))`，`:1975-1976` `call feet_p(n+1,pp,ppx(i),aiz,a(i))` 及 `pff` 同样，`:1994-1995` `ppx(n)=0.d0`、`pffx(n)=0.d0`。即从扩散网格换到 √ψ_N 网格，边界处置零。
- `ppx_pffx_corr2`（`:4461`）：`:4489` `c_pol=0.8`；`:4511` `ip_max=0.5*(n_pol+n)`；`:4515` 起在 `0.8n` 到 `0.9n` 之间从 `ppx(n_pol)` 线性过渡到外 20% 的平均值，`:4530` 起再线性降到边界零；`pffx` 同样（`:4534`）。p′ 和 FF′ 用同一套系数，外 20% 里两者的比例被拉成平均值，不只按其中一个缩放。
- `ptoke1`：`neq0_sep_lim_32.f:165` `call cur_dens(n,al1,f)`；`cur_dens`（`:4082`）`:4240` `i_old=0`、`:4244` `call pp_pff_mat()`（`:5614` 起 `:5641` `call linear(nrad,ppx,pprime,poa,psix)` 列表），`:4272` `PSIX=(PSI(i,j)-PMAG)/(pbound-PMAG)`、`:4276` `psix=sqrt(psix)`、`:4292` `call cur_den_p(f00,f_pp,f_pff,i,j,psix)`；`:5682` `f_pp=-PPRIME*r/rS0`、`:5684` `f_pff=-0.5d0*FPRIME*rS0/r`。`:4328` `al1=tpl/(tok+tok_g)` 把总电流缩放到 `tpl`，`:205-206` `ppx(i)=ppx(i)*al1`、`pffx(i)=pffx(i)*al1`。所以**幅值不起作用，起作用的是形状和 p′/FF′ 的比例**：p′ 那部分正比于 R，FF′ 那部分正比于 1/R。

### 0.5 CEDES 这一窗的剖面

- `a_dina.py:492` `t_2d = float(sc.tt_kavin_s)`，`:700` `if t < t_2d - 1e-12:`、`:702` `phase = "break"`：1.2–1.3 s 是 `break` 相。`:774` `enc = diffuse_current(...)` 只在 `equil2` 那一支，所以 `enc` 在这一窗**不扩散**。初值是 `parabolic_ienc`（`transport.py:138` `j ∝ (1-ρ²)`，`:141` `shape = x * (1.0 - 0.5 * x)`），每步只在 `:896` `enc *= Ip / enc[-1]` 按 `Ip` 归一，形状不变。`:801` `li = internal_inductance(rho, enc, Ip)` 因此是常数（连续极限 `2∫(2ρ−ρ³)²ρdρ = 0.917`）。
- `:803` `jprof = j_of_ienc(rho, enc, a0, kappa)`，`:892` 作为 `j_of_rho` 传进 `equil_step`。`ptoke.py:380` `rho_g = np.sqrt(np.clip((geo.psi_a - psi) / span, 0.0, 1.0))`，`:384` `j_prof = np.interp(rho_g, rho, j_of_rho)`，`:386` `j = np.where(inside, np.maximum(j_prof, 0.0), 0.0)`，`:500` `j = painted * (abs(float(Ip)) / total)`。**铺的电流只是 √ψ_N 的函数，和 R 无关**；温度（`a_dina.py:728`，`25+(te0−25)(1−ρ²)`）和密度不进平衡。
- 与上游同样的地方：电流都缩放到总电流；坐标都是 √ψ_N。不同的地方：(i) R 方向的权重；(ii) `j(ρ)` 的形状（上游每步扩散，CEDES 冻结）；(iii) 上游 `ppx_pffx_corr2` 的边缘压平，CEDES 的 `1−ρ²` 在边界本来就是零；(iv) 上游第 6 步在同一步里迭代剖面。

### 0.6 第 (i) 处的号：R 方向的权重

在一个磁面上，环向电流 `j = j_p·R/R₀ + j_F·R₀/R`，`j_p` 是 p′ 部分，`j_F` 是 FF′ 部分。在 `R = R₀(1+x)` 附近展开，`j ≈ (j_p + j_F) + x·(j_p − j_F)`。CEDES 的铺法对应 `j_p = j_F`，即 p′ 电流占一半。大环径比、均匀电流、抛物压强时 `j_p/j = β_p`，所以 CEDES 相当于把 β_p 固定在 1/2；上游的 β_p 是零维温度、`n_d` 和 `Ip` 给出的真实值。Shafranov 的径向力里 β_p 和 li/2 同号：β_p 大，电流往外侧偏，需要的垂直场更大；外场不变时等离子体往外走。在外侧限制器上，往外推就是内侧往外收、`a` 变小。所以：

- 上游 β_p > 1/2：上游往外推得比 CEDES 多。这一处不一致让 CEDES **少**往外推，号和「推上外侧限制器」相反。
- 上游 β_p < 1/2：CEDES 往外推得多，号和收缩一致。

要知道的是 1.226–1.248 s 上 β_p 在 1/2 的哪一边。S1u 没有记录这一段的 `Te`、`Ti`、`ne`。只能用说明里有的数估量级（只是估计，不是判据）：`β_p = 2⟨p⟩L²/(μ₀Ip²)`，`L = 2πa√((1+κ²)/2)`；`⟨n_e⟩` 取 `n_d.dat` 的体平均（1.1 s 0.16、1.3 s 0.18，单位 1e19 m⁻³，ohmic 方案 §1.2，线性插值），乘 1.0–1.5 计入杂质电子；`⟨T_e⟩ = 25 + (Te0 − 25)/2`；`T_i/T_e` 取 0–1；`Te0` 用说明里 1.100–1.206 s `Te0` 表新列的 1.206 s 值 522.4 eV（那一轮的放电，不是 S1u 本身）和 S1u 1.30 s 的 1007 eV。1.226 s 的截面积用 `bm` 行的 `Φ_b ≈ F0·A/R`（`F0 = 2.65 T × 6.20 m`），`R` 取 5.8–6.6 m，`κ` 取 0.7–1.0；1.248 s 用 history 行的 `a=0.5462`、`κ=0.976`、`R_geo=7.818`。结果（§1 P0c）：

| 时刻 | 假设 | β_p |
|---|---|---|
| 1.226 s | `Te0=522` | 0.54–1.97 |
| 1.248 s | `Te0=522` | 0.08–0.24 |
| 1.248 s | `Te0=1007` | 0.15–0.45 |
| 1.248 s | 储能不变、体积从 1.226 s 缩小（`Te0` ×6.7） | 0.49–1.47 |

1.226 s 那一行在 1/2 以上，但下限只高出 0.04；1.206→1.226 s 体积是长大的，`T` 更可能下降，下限会掉到 1/2 以下。1.248 s 三行合起来是 0.08–1.47，跨过 1/2，取哪一行要看这一段的 `Te` 和 `Ti`，而它们没有记录。再加上 1.226 s 时 `a/R ≈ 0.3`，大环径比估计本身有 O(ε) 的误差，`j_p/j = β_p` 对 CEDES 的 `1−ρ²` 电流也只是量级。所以**第 (i) 处在 1.226–1.248 s 上的号定不了**；能说的只是在收缩开头它更可能是反号（上游往外推得更多），不支持「它把边界推上外侧限制器」。

### 0.7 第 (ii) 处：`j(ρ)` 的形状

上游每步 `DIFMF_1` 扩散，`TOKK` 用扩散结果；CEDES 冻结 `1−ρ²`，`li` 固定在 0.917。li 大，往外的力就大，所以要知道上游 li 在 1.226–1.248 s 比 0.917 大还是小。这一段 `Ip` 先升（1.204 s 103 kA → 1.224 s 141 kA），再降（1.232 s 127 kA），然后回升（1.248 s 133 kA）；`Φ_b` 先涨后跌掉 92%。电流变化从边界扩散进去的深浅，和被限制器刮掉的外层带走多少电流，都要看 `DIFMF_1` 每步的 `psi(i)` 和电阻项的大小。后者按题目照旧列着（§2 第 2 条），本文不估。所以第 (ii) 处的号也定不了，不写成候选。第 (iii) 处只改外 20% 的形状，两者同系数，不是 R 方向的号；第 (iv) 处是同一步里的迭代结构，和题目关着的第二个 `ptoke1` 循环同类，不动。

### 0.8 结论

两步之间的剖面更新：`pp` 由零维温度（`into_imp_kav`，`1−a²` 形）和平的 `n_d` 密度给出；`pff` 是扩散电流减去 p′ 之后剩下的部分（`TOKK`）；`pff_corr` 没有调用者；`DOPP_kav` 只更新零维能量和 `zhib`。`ptoke1` 铺 `R·p′ + FF′/R`，缩放到 `tpl`。CEDES 在这一窗铺和 R 无关的 `1−ρ²`，相当于 β_p = 1/2、li = 0.917，并且不扩散。

R 方向权重那一处的号由 β_p − 1/2 决定。按说明里能找到的数，β_p 在 1.226 s 约 0.54–1.97，在 1.248 s 约 0.08–1.47，跨过 1/2；收缩开头更可能是反号。`j(ρ)` 形状那一处的号要看扩散结果和电阻项，而电阻项照旧列着。没有一处剖面更新的不一致能确定地把边界推上外侧限制器。按题目，这是负结果：**本文没有实施一节**，不挑已经关着的约束，不放回 S1r 的衰减或 S1u 的 `ptor` 项，不在 CEDES 的平衡里加压强。

## 1. 只读核对

不重跑放电，不改代码。下面的命令只用来复核本文引用的行。

```bash
git rev-parse HEAD HEAD~1
git diff --stat 958f767 HEAD -- cedes tests tools
md5sum cedes/dina/a_dina.py cedes/dina/ptoke.py cedes/dina/circuit.py cedes/dina/machine.py cedes/dina/transport.py cedes/io/adapters/dina_scenario.py tests/dina/test_ip_schedule.py
sed -n '492p;700p;702p;728p;774p;801p;803p;892p;896p' cedes/dina/a_dina.py
sed -n '380p;384p;386p;500p' cedes/dina/ptoke.py
sed -n '138p;141p' cedes/dina/transport.py
git ls-files runs | wc -l

D=/tmp/dina; S=$D/src/scenario
git -C $D rev-parse HEAD
grep -rn pff_corr $D/src
sed -n '416p;418p;429p' $S/a_dina.f
sed -n '222p;644,645p;687p;1161p;1164p;1382p;1386p;1456p;1479,1480p;1519p;1541p;1601p;1796p;1801p;1811,1812p;1819,1820p;1825p;1830p;1832p;2015p;2068p;2078p;2080p;2547p' $S/n_matlab_kav.f
sed -n '424p;433,434p;652p;1901p;1929,1930p;1935p;1975,1976p;1994,1995p;2005p;2040p;2042,2043p;2070p;2097p;2112p;4461p;4489p;4511p;4515p;4530p;4534p' $S/ndop1_new2_400.f
sed -n '387p;420p;424p;442,443p' $S/diter_1.f
sed -n '165p;205,206p;4082p;4240p;4244p;4272p;4276p;4292p;4328p;5614p;5641p;5682p;5684p' $S/neq0_sep_lim_32.f
sed -n '2094p;2140p;2161p;2190p;2192p;2201,2203p;2241p' $S/break_new.f
sed -n '186p;1076p;1086p;1091p' $S/dop_pet.f
```

预测（逐条写「对」或「不对」）：

- **P0a**：`HEAD` 是 `2238c39d0d2d639fb7e6da598b733afb793e33d5`（本文提交以前），或本文提交本身、其 `HEAD~1` 是 `2238c39…`。`git diff --stat` 没有输出。七个 md5 依次是 `548c8c108177e1808dc2591ec8409e51`、`2ac88153e063288f17965fa0f8304e4b`、`107cf2d3d859c3f87752ed342433fd96`、`8c52c302caf4e101488f0475a0ed8a4d`、`ceb85ddd65926297bccdbd11c2af58a8`、`81906e23134d05819c38577400d78cde`、`6add7a0d7142e95e6b65a5462d378be1`。`a_dina.py`（去掉行首空白）依次打出 `t_2d = float(sc.tt_kavin_s)`、`if t < t_2d - 1e-12:`、`phase = "break"`、`te = 25.0 + (te0 - 25.0) * (1.0 - rho ** 2)`、`enc = diffuse_current(rho, enc, te, charge.ne, charge.zeff, q, R0, a0, kappa, Ip, dt)`、`li = internal_inductance(rho, enc, Ip)`、`jprof = j_of_ienc(rho, enc, a0, kappa)`、`jprof, rho, psi_c, psi_p, li, rp, ibs, paint_frac, ip_given,`、`enc *= Ip / enc[-1]`。`ptoke.py` 打出 `rho_g = np.sqrt(np.clip((geo.psi_a - psi) / span, 0.0, 1.0))`、`j_prof = np.interp(rho_g, rho, j_of_rho)`、`j = np.where(inside, np.maximum(j_prof, 0.0), 0.0)`、`j = painted * (abs(float(Ip)) / total)`。`transport.py` 打出 `"""j ∝ (1-ρ²) on an elliptical annulus, I_enc(1) = Ip."""`、`shape = x * (1.0 - 0.5 * x)`。`git ls-files runs | wc -l` 是 `0`。
- **P0b（上游）**：`HEAD` 是 `91f28d3a7a62abd267f8bd87d2c892b2962ac338`。`grep` 只打出 `/tmp/dina/src/scenario/ndop1_new2_400.f:652:	subroutine pff_corr()` 一行。`a_dina.f` 打出 `if(tt.le.tt_kavin)then`、`call equil()`、`call equil2()`。`n_matlab_kav.f`（去掉行首空白）依次打出 `i_en2=i_en2+1`、`key_equil=0`、`i_en2=1`、`if(i_en2.gt.1) go to 2323`、`2323	continue`、`i_kavin=0`、`if(ntay.ge.next2+1)then`、`brad=brad*0.95d0`、`2000	continue`、`call ppx_pffx()`、`call ppx_pffx_corr2`、`2005	continue`、`call ptoke1()`、`if(int_tok.gt.5)eps2=eps2*2.d0`、`call map_ps()`、`call transf_b_tor()`、`tpl_in=tpl`、`call tpl_cal()`、`call pp_calc()`、`call pff_calc()`、`err_tpl=dabs(tpl-tpl_in)/tpl`、`if(err_tpl.gt.1.d-3.and.int_2000.lt.10)it1=1`、`if(it1.ne.0)go to 2000`、`if(k_ener.eq.1)	then`、`call into_imp_kav()`、`call enit_kav(n)`、`call DOPP_kav()`、`k_ener=1`。`ndop1_new2_400.f` 依次打出 `CALL DIFMF_1()`、`tpl_tor=-coef*c2(n)*psi(n)`、`if(ntay.gt.next)tpl=tpl_tor`、`subroutine pff_corr()`、`subroutine ppx_pffx()`、`dpoa= (dm0(i)-dm0(1))/(dm0(n)-dm0(1))`、`poa(i)=sqrt(dpoa)`、`aiz(i)=0.5*(poa(i)+poa(i-1))`、`call feet_p(n+1,pp,ppx(i),aiz,a(i))`、`call feet_p(n+1,pff,pffx(i),aiz,a(i))`、`ppx(n)=0.d0`、`pffx(n)=0.d0`、`subroutine pp_calc()`、`p(i)=( te0(i)+tq0(I) )*pne(i)*200.*1.e-6` 两次、`pp(i)=-(p(i)-p(i-1))/(ha(i)*psi(i))*2.*pi*rs0`、`subroutine pff_calc()`、`CALL TOKK(N,RS0)`、`f(n)=bt0`、`subroutine ppx_pffx_corr2()`、`c_pol=0.8`、`ip_max=0.5*(n_pol+n)`、`ppx(i)=ppx_1+(ppx_av-ppx_1)*`、`ppx(i)=ppx(ip_max)*(1.d0-dfloat(i-ip_max)/dfloat(n-ip_max))`、`pffx(i)=pffx(if_max)*(1.d0-dfloat(i-if_max)/dfloat(n-if_max))`。`diter_1.f` 打出 `SUBROUTINE TOKK(N,RS0)`、`c20(i+1)=-c2(i+1)*psi(i+1)`、`tok1(i)=dkof*( 2.*aak(i)*ai(i)+bbk(i) )/s(i)`、`PFF(I)=-2.*s(i)/(c3(i)*2.*pi*rs0)*`、`*  (TOK1(I)/dkof+PP(I)*VI(I)/(RS0*S(I)))`。`neq0_sep_lim_32.f` 打出 `call cur_dens(n,al1,f)`、`ppx(i)=ppx(i)*al1`、`pffx(i)=pffx(i)*al1`、`subroutine cur_dens(nrad,al1,f)`、`i_old=0`、`call pp_pff_mat()`、`PSIX=(PSI(i,j)-PMAG)/(pbound-PMAG)`、`psix=sqrt(psix)`、`call cur_den_p(f00,f_pp,f_pff,i,j,psix)`、`al1=tpl/(tok+tok_g)`、`subroutine pp_ff_mat_c(poa,ppx,pffx,nrad)`、`call linear(nrad,ppx,pprime,poa,psix)`、`f_pp=-PPRIME*r/rS0`、`f_pff=-0.5d0*FPRIME*rS0/r`。`break_new.f` 打出 `subroutine into_imp_kav()`、`te_b=1.d0`、`pw_e=2.d0`、`den(i)=n_d*10.d0`、`pne(i)=den(i)`、`psix=a(i)`、`te0(i)=te_b+(1.-psix**pw_e)*(te_a-te_b)`、`tq0(i)=ti_b+(1.-psix**pw_e)*(ti_a-ti_b)`、`al1=t_e*1.d3/tec`。`dop_pet.f` 打出 `SUBROUTINE DOPP_kav()`、`if(zhib.gt.100.)zhib=100.`、`zhib=zhib*(0.5+0.5*tene_e/tepr)`、`zhib=0.5*(zhib0+zhib)`。

P0a、P0b 有一条不对，就把对不上的行原样记下；本文 §0 里引用那一行的结论随之作废。

§0.6 的量级可以用下面这段从说明的 `bm` 行复算（只读，不 import `cedes`）：

```bash
python3 - <<'EOF'
import math, re
mu0 = 4e-7 * math.pi; e = 1.602e-19; F0 = 2.65 * 6.20
bm = {}
for l in open('docs/iter-dina-py-75ma-ohmic-s1/说明.md', encoding='utf-8'):
    if l.startswith('bm t='):
        g = dict(re.findall(r'(\w+)=([-\d.e+]+)', l))
        bm[round(float(g['t']), 3)] = (float(g['phi']), float(g['Ip']))
nd = lambda t: (0.16 + (0.18 - 0.16) * (t - 1.1) / 0.2) * 1e19
def bp(p, Ip, a, k):
    L = 2 * math.pi * a * math.sqrt((1 + k * k) / 2)
    return 2 * p * L * L / (mu0 * Ip * Ip)
def pav(t, te0, f_ne, f_ti):
    return e * f_ne * nd(t) * (25 + 0.5 * (te0 - 25)) * (1 + f_ti)
phi, Ip = bm[1.226]
out = []
for R in (5.8, 6.6):
    A = phi * R / F0
    for k in (0.7, 1.0):
        a = math.sqrt(A / (math.pi * k))
        for f_ne, f_ti in ((1.0, 0.0), (1.5, 1.0)):
            out.append(bp(pav(1.226, 522.4, f_ne, f_ti), Ip, a, k))
print(f"1.226 beta_p {min(out):.2f}..{max(out):.2f}")
phi2, Ip2 = bm[1.248]
V1 = [2 * math.pi * R * phi * R / F0 for R in (5.8, 6.6)]
V2 = 2 * math.pi * 7.818 * math.pi * 0.5462 ** 2 * 0.976
for te0 in (522.4, 1007.0):
    lo = bp(pav(1.248, te0, 1.0, 0.0), Ip2, 0.5462, 0.976)
    hi = bp(pav(1.248, te0, 1.5, 1.0), Ip2, 0.5462, 0.976)
    print(f"1.248 Te0={te0:.0f} beta_p {lo:.2f}..{hi:.2f}")
c = max(V1) / V2
print(f"1.248 W-held Te0x{c:.1f} beta_p {bp(pav(1.248, 25 + c * (522.4 - 25), 1.0, 0.0), Ip2, 0.5462, 0.976):.2f}..{bp(pav(1.248, 25 + c * (522.4 - 25), 1.5, 1.0), Ip2, 0.5462, 0.976):.2f}")
EOF
```

预测 **P0c**：四行依次是 `1.226 beta_p 0.54..1.97`、`1.248 Te0=522 beta_p 0.08..0.24`、`1.248 Te0=1007 beta_p 0.15..0.45`、`1.248 W-held Te0x6.7 beta_p 0.49..1.47`。

这些数只说明 β_p 在这一段跨过 1/2；输入里的 `Te`、`Ti`、`ne`、1.226 s 的 `R`、`κ` 都不是 S1u 在这一段记下的值，不能拿来定号。

## 2. 还没读的

S1v §2 第 2 条在本片读过结构，号定不了。下面几条仍然没读：

1. `pulse_schedule` `test/177/1` 在 1.2–1.3 s 的 `pf_active%supply(k)%voltage%reference`、`coil(k)%current%reference`，和 `dat/volt.dat`、`dat/scr_data.dat` 是否相同。公开树里没有这份 IDS；本片不去取，不编它的数。
2. `DIFMF_1_c` 里扩散项和电阻损耗的大小（D3），以及 `kbu=1` 的 bootstrap 源在这一窗有多大。§0.7 的 li 号要用它。
3. 定第 (i) 处的号要用、但 S1u 没有记录的量：1.226–1.248 s 每步的 `Te`、`Ti`、`ne` 剖面或体平均，1.224–1.246 s 的 `a`、`κ`、`R_geo`（§0.6）。定第 (ii) 处的号还要上游 1.2–1.25 s 每步的 `psi(i)` 或 li（§0.7）。S1v §2 第 4 条（D2 要用的导体电流、导体在磁轴处的场、边界点）也仍然没有。本文不写怎样取得它们。

## 3. 不在这一片做

- 改仿真代码、跑放电、开 PR、合并。
- 把 1.200 s 的冻结延到后面的步；收未收敛的步；放回 eps ×1.5；加第二个 `ptoke1` 循环（包括 §0.1 第 6 步那种同一步里的剖面迭代）。
- 打开 Picard 混合 0.5、圆盘均匀电流、混合前的 `dpsi`、`e_sep`。
- 改椭圆支；换 `_lp`、`M_p`、`_paint`；在 `_paint` 里加 `R·p′ + FF′/R` 的 R 依赖或压强（§0.6，号定不了）；在 `break` 相打开电流扩散（§0.7，号定不了）。
- 单独放回 S1u 的 `ptor` 项，或者单独放回 S1r 的场衰减；重做 D2；加打印诊断。
- 重做 PF 电压对照；编 `test/177/1` 的数。
- C++/Fortran，1.30 s 以后，15MA 的任何列。

## 4. 完成的定义

- 本文以一次提交加到 `cursor/iter-dina-py-338e`，作者 `cursor-agent <cursor-agent@local>`，只含 `docs/cedes-iter-py-75ma-ohmic-s1w-plan.md`；同一份文件写到 Project store 的 `docs/cedes-iter-py-75ma-ohmic-s1w-plan.md`。
- `git diff --stat 958f767 HEAD -- cedes tests tools` 没有输出。
- 不开 PR。

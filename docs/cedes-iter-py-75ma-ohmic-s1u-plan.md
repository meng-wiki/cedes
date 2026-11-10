---
cursor:
  subagentId: "bc-8c2548c9-45b6-5bc4-b7d0-500e50941f16"
---

# CEDES ITER 纯 Python：7.5MA_30ka_ohmic 第二十五份方案（S1u：读 `DIFMF_1_c` 的方程主体；上游边界长大时 `Ip` 怎样响应；找到一处方向确定的不一致，写实施）

对象：`meng-wiki/cedes` 分支 `cursor/iter-dina-py-338e`，基于 `ebbcbe5`（`ebbcbe53c51b236cd85c4b52da429ae64d866b2d`，S1t 方案，只有文档），其下是 `7b79fe1`、`011368a`。仿真代码仍是 `958f767`：1.200 s 切换那一步冻结导体、加虚拟场，收下时把场减掉。`cedes/dina/a_dina.py` md5 `548c8c108177e1808dc2591ec8409e51`，`cedes/dina/ptoke.py` `2ac88153e063288f17965fa0f8304e4b`，`cedes/dina/circuit.py` `107cf2d3d859c3f87752ed342433fd96`，`cedes/dina/machine.py` `8c52c302caf4e101488f0475a0ed8a4d`，`cedes/dina/transport.py` `ceb85ddd65926297bccdbd11c2af58a8`，`cedes/io/adapters/dina_scenario.py` `81906e23134d05819c38577400d78cde`，`tests/dina/test_ip_schedule.py` `6add7a0d7142e95e6b65a5462d378be1`；15MA md5 `8cc7c2482366783476a9fc72c319ff50`。上游是公开的 DINA-IMAS `release/3.4` @ `91f28d3a7a62abd267f8bd87d2c892b2962ac338`（`https://github.com/iterorganization/DINA-IMAS.git`，克隆在 `/tmp/dina`，`git rev-parse HEAD` 就是这个提交）。本文的上游行号都在这棵树上用 `sed -n` 逐行核过，没有用 `ref_simulator` 那份 fork 的行号。

本文只是计划。写本文时没有改仿真代码、没有跑放电、没有开 PR。本片只读 S1s §3 的第 1 条：`DIFMF_1_c`（`ddunew0.f:14` 起）的方程主体，回答边界长大时上游 `Ip` 怎样响应，再和 CEDES `_lp`、`step_with_plasma` 在 1.208–1.216 s 对照。**结论：上游 `Ip` 方程里有一项 CEDES 没有，即 `ptor=1` 时随环向磁通网格伸缩的对流项。边界长大时这一项让上游 `Ip` 往下走；CEDES 缺了它，`Ip` 偏高，方向是把边界往外推。这是一处改动，§2 写实施。**

## 约束

外跑只出现在已退回的 S1r 试验里（`docs/iter-dina-py-75ma-ohmic-s1/说明.md` 的「1.200 s 切换以后保留虚拟均匀场，按上游 ntay 钉三步再衰减（S1r）」一节）。1.208 s 停止钉，到 1.216 s `a` 从 1.60 m 长到 2.11 m，`Rmax` 从 7.31 m 长到 8.32 m，`Ip` 从 108.8 kA 涨到 151.4 kA（从 1.206 s 的 106 kA 算起），`Lp` 只降 2–6%。那一节没有逐步打 `lp`、`M_p·I`、`ψ_p`；`runs/s1r_vf130` 不在分支上。下面的数都取自那一节的 history 行，不为重打数字放回场的衰减。

S1s、S1t 已经关上的仍然关着：`gen()` 没有不一致；1.2–1.3 s 的 PF 电压两边结构相同（前馈加线圈电流反馈；`Lim`、`Div`、VS 在 `tcont2=1.9` s 以前都是关的），不重做电压对照。`pulse_schedule` `test/177/1` 不在公开树里，这个缺口照旧列着，不编它的数，也不把取得它当成实施。冻结只留在切换那一步；不收未收敛的步；不放回 eps ×1.5；不加第二个 `ptoke1` 循环；Picard 混合 0.5、圆盘均匀电流、混合前的 `dpsi`、`e_sep` 关着；椭圆支的条件不动。不换 `_lp`、`M_p`、`_paint`。只写 Python。15MA 的列逐字节不变。不过 1.30 s。

不做：§4 那些。不开 PR，不合并。

## 0. 依据

### 0.1 边界行：`UDM`、`ZDM` 怎样进入方程

`tpl_cal` 在 `n_dif=0`（`n_matlab_kav.f:2591`）时置 `L3=3`（`ndop1_new2_400.f:376`）。`DIFMF_1_c` 在 `ddunew0.f:394` 置 `DM(N)=dm0(n)`，`:397-398` 调 `CALL PROGP(N,A,B,C,TETA,AGK,U,B0,DM,Z,WDM,FDM,ZDM,UDM,EPS0,L3)`。`progonu.f:49` 的形参是 `PROGP(N,A,B,C,TT1,ALF,U,B0,T,Z,W,F,ZN,UN,EPS0,LL)`，于是 `T=DM`、`W=WDM`、`ALF=AGK`、`ZN=ZDM`、`UN=UDM`。

- 前向扫描给出 `W(N)=U(N)·T(N)+Z(N)`（`progonu.f:82`）。`:79-80` 在 `LL=3` 时取 `T(N)=(ZN-Z(N))/(U(N)-UN)`。两式合起来，边界行就是 Robin 条件 **`WDM(N) = UDM·DM(N) + ZDM`**。
- 回代 `:85` `T(I-1)=T(I)-W(I)/alf(i)`，`alf=AGK=GK/HA`（`ddunew0.f:384`），所以 `W(i)/GK(i) = (DM(i)−DM(i−1))/ha(i)`。

### 0.2 `psi(n)`、`c2(n)` 和 `Ip`

`ddunew0.f:412` `psi(i)=WDM0(I)/GK(I)`，也就是边界上 `DM` 的后向差分 `∂DM/∂a`；`:338` `GK(I)=-C2(I)/f(i)`。代进 `ndop1_new2_400.f:433` `tpl_tor=-coef*c2(n)*psi(n)`，得到 `tpl_tor = coef·f(n)·WDM0(n)`，`c2(n)` 约掉了。`coef` 在 `/efit4/` 里，由 `equil_c` 声明（`n_matlab_kav.f:125`）、置为 `10/(4π)`（`:254`）。`:414` `Q(I)=-PFI(I)/PSI(I)`，所以 `psi(n)/pfi(n) = −1/q(n)`。

把 `:418-419` 的 `UDM=4π/(10·PLL·f(n))`、`ZDM=UDM·(−DMN(n)+pll0·tpl0+udd·tay·100)` 和 `:379`、`:381` 的 `udd=−(fdd−fdd0)/(tay·100)` 代进边界行，`ntay>next`（1.204 s 起，`next=1`，`n_matlab_kav.f:2427`）时：

    tpl = [ DM(N) − DMN(N) + pll0·tpl0 − (fdd − fdd0) ] / pll
    即  pll·Ip + fdd = pll0·Ip0 + fdd0 + [DM(N) − DMN(N)]

`pll` 是边界上等离子体自身磁通的平均除以 `Ip`（`neq0_sep_lim_32.f:3865`、`:3917`），`fdd` 是边界上外部磁通的平均（`:3927`、`:3949`），S1s §0.3 已读。左边就是新边界上的总磁通；右边是上一步末边界上的总磁通加上 `DM(N)−DMN(N)`。`ntay≤next` 时 `UDM=0`，`ZDM=tpl·4π/(10F(n))`（`:375`），`W(N)` 给定，`Ip` 就是给定值。

### 0.3 `DM(N)−DMN(N)` 由什么决定：`ptor` 项

- 时间项：`ddunew0.f:364-365` 给 `B(I)` 加 `ALFA·(dh2·fz_i·GG_i + dh1·fz_{i+1}·GG_{i+1})/TAY`，`:387-389` 的 `FDM` 有同一个系数乘 `dmn(I)/TAY`。`fz=1/SIG`（`:342`）。
- `ptor`：`:109` `i_old=1`，`:111` `ptor=0.`，`:113` `if(ntay.gt.next.and.i_old.eq.1)ptor=1`。所以 1.204 s 起 `ptor=1`，和 `tpl=tpl_tor`（`ndop1_new2_400.f:434`）同时生效。`:117` 的 `i_old.eq.0` 分支走不到。
- `:352` `dfma(i)=-ptor*(dfmax(i)-dfmax0(I))/tay`；`:367-370`、`:380-381` 把它加进 `a`、`b`、`c`。三项合起来是 `dfma·[dh2·vg(i)·(DM(i)−DM(i−1))/ha(i) + dh1·vg(i+1)·(DM(i+1)−DM(i))/ha(i+1)]`，`vg=fz/pfi`（`:356`）。和时间项一起除以 `fz`，每一行是

      (DM − DMN)/τ = (∂DM/∂a)/pfi · (Φ − Φ0)/τ + 扩散 + 源

  `pfi` 就是 `∂Φ/∂a`（`ndop1_new2_400.f:4217` `dfmaxc(i)=dfmaxc(i-1)+pfi(i)*ha(i)`），所以系数是 `psi/pfi = −1/q`。
- `dfmax` 在 2000 循环里每次由 `transf_b_tor`（`n_matlab_kav.f:1801`，在 `:1812` `call tpl_cal()` 之前）按这次的平衡重算（`ndop1_new2_400.f:4296` `dfmax(i)=dfmaxc(i)`）；`dfmax0` 是上一步末的值（`:1816`，在 `time_step_c` 里）。

所以这是 `a` 网格固定、`Φ` 跟着平衡伸缩时 `ψ` 的对流项。在边界（`a(n)=1`）上，理想极限（扩散和源都略去）给出 **`DM(N) − DMN(N) ≈ −ΔΦ_b / q_b`**：边界多包进 `ΔΦ_b` 的环向磁通，边界上的总磁通就跟着变一个「新包进来那一层的极向磁通」。合上 §0.2：

    pll·Ip + fdd ≈ pll0·Ip0 + fdd0 − ΔΦ_b/q_b      （1.204 s 起，略去电阻和源）

读法：`pll·Ip + fdd` 是新边界上的总磁通，它等于旧边界的磁通减去新包进来那一层的磁通。新包进来的那一层不带电流时，`Ip` 一阶上不变。`fdd` 随边界外移怎样变，这一项都会把它抵掉。

其余：`kbu=1`（`ddunew0.f:246`），`ntay<4` 时为 0（`:250`），bootstrap 经 `fji`（`:344`）进源项；`kuv=0`、`kae=0`（`:255-256`）。`:481` 的 `tok` 含 `−ptor·tokfi`，只用来打印，`Ip` 取 `tpl_tor`。扩散项和电阻损耗的大小本片没有估。

### 0.4 和 CEDES 对照（1.208–1.216 s）

CEDES 的等离子体那一行是 `circuit.py:41-45`：`(L_p + dt·R_p)·Ip + M_p·I = ψ_p,old + dt·R_p·I_bs`。`ψ_p,old` 是上一步末的 `lp·Ip + M_p·I`（`a_dina.py:261-264`）；`L_p` 是 `_lp`（`:105-106`），`M_p` 由这次外迭代的电流分布算（`:131`；`machine.py:268-269`）。逐项对应：

| 上游（§0.2、§0.3） | CEDES | 差别 | 方向 |
|---|---|---|---|
| `pll`：边界上自身磁通 / `Ip`，约为 `μ0R(ln(8R/a)−2)` | `_lp`：再加 `μ0R·li/2` | D1 | 定得了，见下 |
| `fdd`：边界平均的外部磁通 | `M_p·I`：按电流加权 | D2 | 定不了 |
| `DM(N)−DMN(N)` 的电阻部分 | `−dt·R_p·(Ip − I_bs)` | D3 | 同号，大小没比 |
| `DM(N)−DMN(N)` 的 `ptor` 部分 `−ΔΦ_b/q_b` | **没有** | D4 | 定得了，见下 |

- **D1**：同样一份驱动磁通 `X`，`ΔIp ≈ X/L`。CEDES 的 `L` 多了 `li/2` 一项，比上游的 `pll` 大，所以 CEDES 的 `Ip` 响应**更小**。方向是稳定的，解释不了外跑。不动。
- **D2**：边界平均和电流加权在 4.1–8.3 m 的边界上会有差别，但要有外部磁通图和 `pl_integ` 的边界点（S1s §3 第 2 条，未读）才能定方向。不动。
- **D4**：`ΔΦ_b > 0`（边界长大）时，上游这一项让 `pll·Ip` 少 `ΔΦ_b/q_b`，`Ip` 往下走；`q_b > 0`、`pll > 0` 是正常放电的取向。CEDES 的行里没有任何东西对应「包进新的一层环向磁通」：`enc` 只按 `Ip` 整体缩放（`a_dina.py:896`），`_paint` 把电流涂满新的边界，`ψ_p,old` 不因此改变。所以边界长大时 **CEDES 的 `Ip` 比上游高**。

为什么偏高的 `Ip` 把边界往外推：S1t §0.2、§0.3 已经读到这一窗两边的控制器都不读 `Ip` 和边界，线圈电流只由前馈和线圈电流反馈给出。垂直场不随 `Ip` 增大，`Ip` 多出来的部分使大环张力超过垂直场的约束，合力向外。S1r 的 history 行里 `Ip` 和 `Rmax` 一起涨、一起加速，与这个方向一致。

钉住的三步（1.202–1.206 s）`a` 停在 1.595 m，`ΔΦ_b ≈ 0`，D4 自然是 0；1.208 s 停钉以后 `ΔΦ_b` 才变大。D4 正好在「停钉以后」起作用。

量级（只是估计，不是判据）。用说明 S1r 一节的 history 行，`Φ_b ≈ F0·πa²κ/R_geo`，`F0 = bt0·rs0 = 2.65 T × 6.20 m`（`for002_kav`：`rs0=620.0`、`bt0=26.5` kG），`q_b` 用 CEDES `q_profile` 的边界式（`transport.py:107-108`），取步首值：

| 步末 `t_s` | `ΔΦ_b` (Wb) | `q_b` | `s = ΔΦ_b/q_b` (Wb) | `s/L_p` (kA, li 1.0–0.5) | S1r 的 `ΔIp` (kA) |
|---|---|---|---|---|---|
| 1.208 | 0.228 | 41.63 | 0.0055 | 0.4–0.5 | 2.76 |
| 1.210 | 0.485 | 41.07 | 0.0118 | 0.9–1.0 | 3.57 |
| 1.212 | 0.993 | 40.89 | 0.0243 | 1.8–2.1 | 5.44 |
| 1.214 | 2.322 | 41.38 | 0.0561 | 4.3–5.0 | 10.62 |
| 1.216 | 4.608 | 43.20 | 0.1067 | 8.2–9.7 | 23.00 |

1.208–1.216 s 的 `s` 合计 0.199 Wb；同期 `L_p·Ip` 涨了 0.419–0.520 Wb（li 0.5–1.0）。按开环估计，D4 每一步抵掉 S1r `ΔIp` 的约 40%。剩下的部分属于 D2，方向定不了。这些数是在没有 D4 的轨迹上算的，D4 一进去轨迹就变，所以只说明量级相当，不预言放电结果。

### 0.5 为什么要连同 S1r 的场衰减一起放回

`958f767` 的轨迹（S1q）上没有钉，也没有「停钉」：场在切换那一步收下时就减掉，1.202 s 起等离子体往里缩（1.206 s `a=1.31`，1.216 s `a=0.45`），`ΔΦ_b` 一直是负的。本片要检验的是「停钉以后外跑」，这件事只在保留场的轨迹上出现。在 S1q 轨迹上，D4 只会朝收缩方向起作用；收缩时被刮掉的是带电流的面，§0.3 的「新包进来的一层不带电流」不成立，本片也没有读出 CEDES 在那一侧比上游偏高还是偏低。所以在减场的轨迹上跑，既证实不了也否定不了 D4，那样的对照没有意义。实施时把 S1r 的场处理（钉三步、之后每步乘 0.95）放回来，和 D4 挂在**同一个开关**下；开关关着时仍是 `958f767`。

## 1. 只读核对

不重跑放电，不改代码。下面的命令只用来复核本文引用的行。

```bash
git rev-parse HEAD~1
git diff --stat 958f767 HEAD -- cedes tests tools
md5sum cedes/dina/a_dina.py cedes/dina/ptoke.py cedes/dina/circuit.py cedes/dina/machine.py cedes/dina/transport.py cedes/io/adapters/dina_scenario.py tests/dina/test_ip_schedule.py
sed -n '105,106p;126p;131p;133p;140p;200p;204p;261,264p;470p;800,802p;849p;890p;896p;1014p' cedes/dina/a_dina.py
sed -n '41,45p;78,81p' cedes/dina/circuit.py
sed -n '268,269p' cedes/dina/machine.py
sed -n '381p' cedes/dina/ptoke.py
sed -n '107,108p' cedes/dina/transport.py
sed -n '243p;265p' cedes/io/adapters/dina_scenario.py

D=/tmp/dina; S=$D/src/scenario
git -C $D rev-parse HEAD
sed -n '14p;26,27p;109p;111p;113p;117p;172,173p;246p;250p;255,256p;338p;342p;344p;352p;356p;364,365p;367,370p;380,381p;384p;387,389p;394p;397,398p;412p;414p;481p' $S/ddunew0.f
sed -n '49p;79,80p;82p;85p' $S/progonu.f
sed -n '125p;254p;1801p;1812p;2427p;2591p' $S/n_matlab_kav.f
sed -n '375,376p;379p;381p;418,419p;433,434p;1816p;4217p;4296p' $S/ndop1_new2_400.f
sed -n '3865p;3917p;3927p;3949p' $S/neq0_sep_lim_32.f
sed -n '1,2p' $D/machines/iter/7.5MA_30ka_ohmic/dat/for002_kav
```

预测（逐条写「对」或「不对」）：

- **P0a**：`HEAD~1` 是 `ebbcbe53c51b236cd85c4b52da429ae64d866b2d`。`git diff --stat` 没有输出。七个 md5 依次是 `548c8c108177e1808dc2591ec8409e51`、`2ac88153e063288f17965fa0f8304e4b`、`107cf2d3d859c3f87752ed342433fd96`、`8c52c302caf4e101488f0475a0ed8a4d`、`ceb85ddd65926297bccdbd11c2af58a8`、`81906e23134d05819c38577400d78cde`、`6add7a0d7142e95e6b65a5462d378be1`。`a_dina.py` 依次打出 `def _lp(R, a, li) -> float:`、`return float(MU0 * float(R) * (np.log(8.0 * float(R) / max(float(a), 1.0e-3)) - 2.0 + 0.5 * float(li)))`、`vfield = VirtualField(em, 5.88, 0.0) if switch else None`、`Mp = mutual_plasma(em, geo.j, max(abs(float(Ip)), 1.0))`、`I_new, Ip_new, _pc, _pp = step_with_plasma(`、`resid = max(float(np.max(np.abs(rc))) / scale, abs(r_p) / scale)`、`raise RuntimeError(f"equilibrium outer iteration did not converge (last eps {eps:.3e})")`、`psi = psi - vfield.psi`、`lp = _lp(geo.R_geo, geo.a, li)`、`Mp = mutual_plasma(em, geo.j, max(abs(Ip), 1.0))`、`psi_c = em.M @ I + Mp * float(Ip)`、`psi_p = lp * float(Ip) + float(Mp @ I)`、`ptoke0_eu_m: float = 0.50, ip_schedule: str = "circuit") -> dict:`、`q = q_profile(rho, enc, Ip, R0, a0, kappa, bt)`、`li = internal_inductance(rho, enc, Ip)`、`_lp0, rp, ibs = lp_rp(R0, a0, kappa, li, enc, te, charge.ne, charge.zeff, q, rho)`、`I, Ip, psi_c, psi_p = step_with_plasma(`、`I, Ip, psi, psi_pl, geo, psi_c, psi_p, n_outer, resid = equil_step(`、`enc *= Ip / enc[-1]`、`p.add_argument("--ip-schedule", choices=("circuit", "upstream"), default="circuit")`。`circuit.py` 打出 `A[n, :n] = mutual` 到 `rhs[n] = float(psi_p_old) + float(dt) * float(resistance_p) * float(I_bootstrap)` 五行，和 `psi_p = float(inductance) * float(Ip) + float(mutual @ I)` 起的四行 `resid_p`。`machine.py` 打出 `coupled = np.tensordot(em.G, weight, axes=([1, 2], [0, 1]))`、`return TWOPI * coupled / float(Ip)`。`ptoke.py` 打出 `inside = core_mask(em, psi, geo.psi_b, geo.R_axis, geo.Z_axis, geo.z_lo, geo.z_hi)`。`transport.py` 打出 `q_a = 5.0 * max(float(a), 1e-3) ** 2 * abs(float(Bt)) / (max(float(R), 0.05) * ip_MA)`、`q_a *= (1.0 + max(float(kappa), 0.2) ** 2) / 2.0`。`dina_scenario.py` 打出 `_tay, _rs0, key_t11, bt0_kG = _read_for002_kav(dat / "for002_kav")`、`"bt0_T": abs(float(bt0_kG)) / 10.0,`。
- **P0b（上游）**：`HEAD` 是 `91f28d3a7a62abd267f8bd87d2c892b2962ac338`。`ddunew0.f`（去掉行首空白）依次打出 `SUBROUTINE DIFMF_1_c(n,`、`*  /DFM1/UDM,ZDM,L3,SIG0`、`*  /DFM2/PSI(npo),PFI(npo),DM0(npo),DMN(npo)`、`i_old=1`、`ptor=0.`、`if(ntay.gt.next.and.i_old.eq.1)ptor=1`、`if(ntay.gt.next.and.i_old.eq.0)then`、`psi(i)=(dm0(i)-dm0(i-1))/ha(i)`、`Q(I)=-PFI(I)/PSI(I)`、`kbu=1`、`if(ntay.lt.4)kbu=0`、`kuv=0`、`kae=0`、`GK(I)=-C2(I)/f(i)`、`fz(I)=1./SIG(I)`、`fji(i)=(kuv*aj0(i)+kbu*ajb(i)+kae*ajae(i))*9.e3/`、`dfma(i)=-ptor*(dfmax(i)-dfmax0(I))/tay`、`VG(I)=1./pfi(i)*fz(I)`、`B(I)=B(I)+ ALFA*(dh2(i)*fz(I)*GG(I)+dh1(i)*` 和续行、`a(i)=a(i)-hg(i-1)/ha(i)*vg(i)*dh2(i)*dfma(i)` 起四行、`c(i)=c(i)+hg(i+1)/ha(i+1)*vg(i+1)*dh1(i)*dfma(i)` 和 `b(i)=b(i)-hg(i)/ha(i+1)*vg(i+1)*dh1(i)*dfma(i)`、`AGK(I)=GK(I)/HA(I)`、`FDM(I)=ALFA*(fz(I)*GG(I)*dh2(i)+fz(I+1)*` 起三行、`DM(N)=dm0(n)`、`CALL PROGP(N,A,B,C,TETA,AGK,U,B0,DM,Z,WDM,FDM,` 和续行 `*ZDM,UDM,EPS0,L3)`、`psi(i)=WDM0(I)/GK(I)`、`88 Q(I)=-PFI(I)/PSI(I)`、`tok=-tokel-ptor*tokfi+kbu*tokbut+kuv*tokuv+kae*tokae`。`progonu.f` 打出 `SUBROUTINE PROGP(N,A,B,C,TT1,ALF,U,B0,T,`、`IF(LL.NE.3)GO TO 9`、`T(N)=(ZN-Z(N))/(U(N)-UN)`、`W(N)=U(N)*T(N)+Z(N)`、`T(I-1)=T(I)-W(I)/alf(i)`。`n_matlab_kav.f` 打出 `*	/efit4/coef`、`coef=10.d0/(4.d0*pi)`、`call transf_b_tor()`、`call tpl_cal()`、`next=1`、`n_dif=0`。`ndop1_new2_400.f` 打出 `ZDM=tpl*4.*PI/( 10.*F(n) )`、`L3=3`、`udd_ex=-(fdd-fdd0)/(tay*100.)`、`udd=udd_ex`、`UDM=4.*PI/( 10.*PLL*f(n) )`、`ZDM=UDM*(-DMN(n)+pll0*tpl0+udd*tay*100. )`、`tpl_tor=-coef*c2(n)*psi(n)`、`if(ntay.gt.next)tpl=tpl_tor`、`dfmax0(i)=dfmax(i)`、`dfmaxc(i)=dfmaxc(i-1)+pfi(i)*ha(i)`、`dfmax(i)=dfmaxc(i)`。`neq0_sep_lim_32.f` 打出 `work(kk1)=pspl(kk)`、`pll=fpl*2.*pi/tpl`、`work(kk1)=psext(kk)`、`fdd=2.*pi*fpl`。`for002_kav` 两行是 `tay      rs0   key_t11   bt0   !for002_kav` 和 `2.0   620.0   0   26.5`。

P0a、P0b 有一条不对，就把对不上的行原样记下；本文 §0 里引用那一行的结论随之作废，§2 不做。

§0.4 那张表可以用下面这段复算（只读）：

```bash
python3 - <<'EOF'
import math
mu0 = 4e-7 * math.pi; F0 = 2.65 * 6.20; bt = 2.65
rows = [  # t, Ip_A, a_m, Rmin_m, Rmax_m, kappa（说明 S1r 一节 history）
    (1.206, 105991.58560669665, 1.5950824813631135, 4.1052267347523355, 7.295391697478562, 0.7015863009684868),
    (1.208, 108754.79317560108, 1.6028077581927032, 4.105183890021714, 7.310799406407121, 0.7055941501170023),
    (1.210, 112321.12420703309, 1.6267839578899133, 4.105135011439756, 7.358702927219582, 0.7081904207488403),
    (1.212, 117762.00102410454, 1.6879680147229394, 4.105093863027636, 7.481029892473515, 0.7039147048861718),
    (1.214, 128381.21836911113, 1.8360920551371378, 4.105062500083593, 7.777246610357869, 0.6894241214701787),
    (1.216, 151382.53345105343, 2.107397519779775, 4.105042186227929, 8.319837225787479, 0.6721070212400503),
]
phi = lambda a, k, R: F0 * math.pi * a * a * k / R
qa = lambda a, k, R, ip: 5 * a * a * bt / (R * ip / 1e6) * (1 + k * k) / 2
lp = lambda R, a, li: mu0 * R * (math.log(8 * R / a) - 2 + li / 2)
tot = 0.0
for (t0, i0, a0, l0, r0, k0), (t1, i1, a1, l1, r1, k1) in zip(rows, rows[1:]):
    g0, g1 = 0.5 * (l0 + r0), 0.5 * (l1 + r1)
    s = (phi(a1, k1, g1) - phi(a0, k0, g0)) / qa(a0, k0, g0, i0)
    tot += s if t0 >= 1.208 else 0.0
    print(f"{t1:.3f} dPhi={phi(a1,k1,g1)-phi(a0,k0,g0):.3f} q={qa(a0,k0,g0,i0):.2f} s={s:.4f} s/Lp={s/lp(g1,a1,1.0)/1e3:.1f}-{s/lp(g1,a1,0.5)/1e3:.1f}kA dIp={(i1-i0)/1e3:.2f}kA")
g8, g6 = 0.5 * (rows[1][3] + rows[1][4]), 0.5 * (rows[5][3] + rows[5][4])
for li in (0.5, 1.0):
    print(f"li={li} d(LpIp)={lp(g6, rows[5][2], li) * rows[5][1] - lp(g8, rows[1][2], li) * rows[1][1]:.3f} Wb")
print(f"sum s 1.208-1.216 = {tot:.3f} Wb")
EOF
```

预测 **P0c**：五行依次以 `1.208 dPhi=0.228 q=41.63 s=0.0055`、`1.210 dPhi=0.485 q=41.07 s=0.0118`、`1.212 dPhi=0.993 q=40.89 s=0.0243`、`1.214 dPhi=2.322 q=41.38 s=0.0561`、`1.216 dPhi=4.608 q=43.20 s=0.1067` 开头；之后是 `li=0.5 d(LpIp)=0.419 Wb`、`li=1.0 d(LpIp)=0.520 Wb`、`sum s 1.208-1.216 = 0.199 Wb`。

## 2. 实施（一处改动：等离子体那一行加上上游 `ptor` 的边界对流项）

只写 Python。OpenBLAS、MKL、NUMEXPR、VECLIB、OMP 都限制为 1 个线程。

### 2.1 开关

- `run(...)` 加 `bnd_motion: bool = False`；`main()` 加 `p.add_argument("--bnd-motion", action="store_true")`，传进 `run`。
- `bnd_motion` 为真而 `ip_schedule != "upstream"` 时在 `run` 开头 `raise ValueError`。15MA 不传这个参数，走的代码和 `958f767` 逐行相同。

### 2.2 场：放回 S1r 的处理，只在开关下

按说明 S1r 一节「改动」里那份 `git diff 958f767 -- cedes tests` 重做（`_vfield_after_switch`、`_one_equil`/`equil_step` 的 `vfield_in` 和返回的 `vfield`、`run` 里的 `vf_carry`、`n_after`、`swvf t=` 打印、进入椭圆支时的 `swvf drop`），每一处都加 `bnd_motion` 判断：

- `bnd_motion` 为假：切换那一步收下时照旧 `psi = psi - vfield.psi`（`a_dina.py:204`），打 `swvf end`，不带场到下一步。
- `bnd_motion` 为真：和 S1r 相同。`ntay ≤ 3` 时钉（1.202–1.206 s），之后每步乘 0.95、不再钉；进入椭圆支时减掉带着的场。椭圆支的 `t + dt < 1.2`、`0.55`、`1.5`、`found.a > 0.3` 不改。

S1r 的三条测试一起放回，用 `bnd_motion=True` 调用。

### 2.3 边界环向磁通

- `dina_scenario.py`：把已经读到的 `_rs0`（`:243`，厘米）作为 `rs0_m = rs0_cm / 100` 放进场景数据类，旁边就是 `bt0_T`。只增加字段，不改已有字段。
- `ptoke.py` 加 `boundary_tor_flux(em, psi, geo, F0) -> float`：掩模取 `core_mask(em, psi, geo.psi_b, geo.R_axis, geo.Z_axis, geo.z_lo, geo.z_hi)`，为 `None` 时退回 `(psi >= geo.psi_b) & em.inside`（同 `a_dina.py:158-160`）；返回 `abs(F0) * sum(mask * dR * dZ / R)`。`F0 = sc.bt0_T * sc.rs0_m`（7.5MA 是 16.43 T·m）。这和上游 `dfmaxc = Σ pfi·ha`（`pfi=2π·rs0·c3·fx`）同样是 `F·∫dA/R`。上游的 `fx` 带抗磁修正，这里用真空 `F0`；欧姆段 βp 下两者的差小于网格误差，只在下文记下，不另作改动。

### 2.4 等离子体那一行

- `circuit.py`：`step_with_plasma` 和 `flux_residual` 各加关键字参数 `psi_shift: float = 0.0`。`psi_shift != 0.0` 时 `rhs[n] -= psi_shift`；`resid_p` 里同样减掉。`psi_shift == 0.0` 时不进这一支，算式和现在逐字相同。
- `_one_equil` / `equil_step` 加 `phi_old: float | None = None`、`q_b: float | None = None`。两者都不是 `None` 时，只在 `ip_fixed is None` 那一支（`a_dina.py:132-140`）里，每个外迭代 `k` 先算 `phi_k = boundary_tor_flux(em, psi, geo, F0)`（`geo`、`psi` 是这次迭代开始时的值，和上游 2000 循环里 `transf_b_tor` 在 `tpl_cal` 之前重算 `dfmax` 一致），再取

      s = sign(Ip) · (phi_k − phi_old) / |q_b|

  传给 `step_with_plasma(..., psi_shift=s)` 和 `flux_residual(..., psi_shift=s)`。`ΔΦ_b > 0` 时 `s > 0`，`Ip` 往下走，与 §0.3 同号。切换那一步、`ip_fixed` 给定的步（到 1.202 s）、`I_hold`、`eps`、收敛判据、`raise RuntimeError` 都不动。1.204 s 起才有这一项，和上游 `ptor=1` 的起点相同。
- `run` 里：`bnd_motion` 为真时，`q_b = float(q[-1])` 取 `a_dina.py:800` 那一行的步首值，作为上游 `−psi(n)/pfi(n)` 的对应；上游取的是隐式值，差一个 `dt` 量级。每个收下的步末（自由边界支和椭圆支都算）用最终的 `psi`、`geo` 算 `phi_b`，留给下一步作 `phi_old`。保留场时 `psi` 含场，边界就是这次平衡的边界，这和上游 `dfmax` 来自含场的 `psi` 一致。椭圆支的 `step_with_plasma`（`a_dina.py:849`）不传 `psi_shift`。
- 每个自由边界步收下后打一行 `bm t={t+dt:.3f} n={n_outer} phi_old={phi_old:.6f} phi={phi_k:.6f} q_b={q_b:.4f} s={s:.6e} Ip={Ip:.1f} lp={lp:.6e} MpI={Mp@I:.6e}`（`phi`、`s` 取最后一次外迭代的值）。`q[-1]` 到了 `q_profile` 的上限 200 时，行尾加 ` qclip=1`。
- 不换 `_lp`、`M_p`、`_paint`，也不改 `step_with_plasma` 的已有各项；只是在它的右端加一个源项。

### 2.5 测试（`tests/dina`，不跑放电）

1. `psi_shift=0.0` 时 `step_with_plasma` 的四个返回值和不传参数时 `np.array_equal`。
2. `mutual` 为零的解耦系统：`Ip(shift) − Ip(0) = −shift / (L + dt·R_p)`，相对误差 ≤ 1e-12。
3. 用同一个 `psi_shift` 解出的状态，`flux_residual(..., psi_shift)` 的 `resid_p` 绝对值 ≤ 1e-12。
4. `boundary_tor_flux`：合成的圆形 `psi`（中心 6 m、半径 1 m）返回 `F0·Σ_mask dA/R`，和解析值 `F0·2π(R0 − sqrt(R0² − r²))` 的相对差小于网格误差（给出阈值 2e-2）；`psi_b` 往外移时值变大。
5. `run(..., bnd_motion=True, ip_schedule="circuit")` 抛 `ValueError`。

S1r 改前是 `55 passed`；放回 S1r 的三条加上这五条，预期是 `63 passed`。有失败就停，不跑放电。

### 2.6 跑

```bash
python -m cedes.dina --scenario $DINA_ROOT/machines/iter/15MA_40ka --end 11.5 --out runs/s0_15_bm --checkpoint 4.0 10.40 11.20
md5sum runs/s0_15_bm/history.csv
python -m cedes.dina --end 1.30 --ptoke0-eu 1.60 --ip-schedule upstream --bnd-motion --out runs/s1u_bm130 --checkpoint 1.21 1.30
```

第二条从 t = 0 起跑，不用 `--restart`，不用任何检查点续跑，不往 1.30 s 以后跑。`runs/s0_15_seed`、`runs/s1r_vf130`、`runs/s1q_vf130` 在就做逐列对照，不在就跳过并写明。

### 2.7 判据

- **H1（15MA）**：`runs/s0_15_bm/history.csv` 的 md5 是 `8cc7c2482366783476a9fc72c319ff50`；有 `runs/s0_15_seed` 时 `csv_diff` 每列 `n_diff` 为 0。日志里 `^bm `、`^swvf` 计数为 0。
- **H2（切换以前和切换那一步不变）**：`t < 1.200` 的 history 行和 S1q/S1r 逐字节相同；`^switch`、`^swloc`、`^swvf k=`、`^seed` 和 S1q 相同，收下行仍是 `switch k=85 dpsi=9.394e-06 dI=0.000e+00 eps=1.0e-05`。`swvf t=1.200` 和 `swvf t=1.202` 两行与 S1r 逐字节相同（这两步 `Ip` 给定，没有 D4）。
- **H3（钉住的两步）**：`bm t=1.204`、`bm t=1.206` 两行 `|s| ≤ 1e-3` Wb；这两步的 `Ip_A` 和 S1r 的 103499.6、105991.6 差不到 1 kA；`swvf` 的 `n=2`、`n=3` 仍是 `renull=1`。
- **H4（符号）**：每一行 `bm` 的 `s` 和 `phi − phi_old` 同号（`Ip > 0`）；没有 `qclip=1`。
- **H5（判据，与 S1r 的 H7 相同）**：1.200–1.300 s 每一行 history `eq_mode` 是 `free`，`a_m > 0.55`；`^swvf drop` 计数为 0。
- **H6**：没有 `^stopped` 行；倒数第二行以 `break 1.30s` 开头，最后一行是 `wrote runs/s1u_bm130  t=1.30s  rows=651`。
- **H7（只记，不判）**：1.206、1.210、1.216 s 与 S1r 并排打 `Ip_A`、`a_m`、`Rmin_m`、`Rmax_m`、`Z_m`；1.208–1.216 s 每步打 `s`、`lp·Ip`、`MpI` 的增量；1.30 s 的 `Ip_A` 和参考 0.209 MA 并排。

H1 或 H2 不成立：退回，记下对不上的行，不判 D4。

### 2.8 结局

- **（A）H1–H6 都成立**：保留改动，在说明里加 S1u 一节，记下全部输出。下一片再看 1.30 s 的 `Ip` 和参考之间的差，那属于 D2、D3。
- **（B）H5 不成立**：记下第一行 `a_m ≤ 0.55`、`bm` 各行和 H7 的并排表，**退回**。D4 的方向仍然成立；它不够，剩下的是 D2（定不了方向）和 §3 里没读的几条，下一片不挑已经关着的约束。

## 3. 还没读的

S1s §3 的第 1 条在本片读过。下面几条仍然没读：

1. `pl_integ` 用的边界点：`ptoke1_c` 里的 `bound_coor`、`xbound`/`ybound` 怎样取，限制器位形下是否覆盖整条最外闭合面；`boxda` 的插值。D2 的方向要靠这一条，再加上 1.208–1.216 s 的外部磁通图。
2. `pulse_schedule` `test/177/1` 在 1.2–1.3 s 的 `pf_active%supply(k)%voltage%reference`、`coil(k)%current%reference`，和 `dat/volt.dat`、`dat/scr_data.dat` 是否相同。公开树里没有这份 IDS，要有人提供；本片不去取。
3. `pp`、`pff` 在两步之间怎样更新：`pff_corr`（`ndop1_new2_400.f:652`、`:747`）、`pp_calc`、`DOPP_kav`；1.2–1.3 s 的 p′/FF′ 比例。
4. `DIFMF_1_c` 里扩散项和电阻损耗的大小（D3），以及 `kbu=1` 的 bootstrap 源在这一窗有多大。本片只用到理想极限。
5. CEDES 这一侧的记录：§2.4 的 `bm` 行只打 `s`、`lp`、`MpI`，不打 `V·dt`、`rp·dt`。

## 4. 不在这一片做

- 改仿真代码、跑放电、开 PR、合并（本文只是计划；§2 留给实施那一片）。
- 把 1.200 s 的冻结延到后面的步；收未收敛的步；放回 eps ×1.5；加第二个 `ptoke1` 循环。
- 打开 Picard 混合 0.5、圆盘均匀电流、混合前的 `dpsi`、`e_sep`。
- 改椭圆支的 `t + dt < 1.2`、`0.55`、`1.5`、`found.a > 0.3`；给椭圆支的 `step_with_plasma` 加 D4。
- 不配 D4、只放回 S1r 的场衰减；或者在减场的轨迹上单独试 D4（§0.5）。
- 换 `_lp`（D1，方向相反）、`M_p` 或 `pll`/`fdd` 的表述（D2，方向定不了）、`_paint`。
- 重做 PF 电压对照；改 `kmc.step(t + dt, ...)`、`Currcontr`、`_current_limit`、`_slew`；编 `test/177/1` 的数。
- C++/Fortran，1.30 s 以后，15MA 的任何列。

## 5. 完成的定义

- 本文以一次提交加到 `cursor/iter-dina-py-338e`，作者 `cursor-agent <cursor-agent@local>`，只含 `docs/cedes-iter-py-75ma-ohmic-s1u-plan.md`；同一份文件写到 Project store 的 `docs/cedes-iter-py-75ma-ohmic-s1u-plan.md`。
- `git diff --stat 958f767 HEAD -- cedes tests tools` 没有输出。
- 不开 PR。

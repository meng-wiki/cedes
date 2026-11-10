---
cursor:
  subagentId: "bc-c2342594-a4df-5cef-9d13-6ea93b9f9e5f"
---

# CEDES ITER 纯 Python：7.5MA_30ka_ohmic 第二十六份方案（S1v：读 `pl_integ` 的边界点；上游边界平均的外部磁通和 CEDES 按电流加权的 `M_p·I` 在 S1u 试验 1.208–1.248 s 上有没有确定的号；负结果，不写实施）

对象：`meng-wiki/cedes` 分支 `cursor/iter-dina-py-338e`，基于 `16f8586`（`16f8586db2dea7ad7375f9facdca3e58dd0eb89a`，S1u 记下负结果并退回代码），其下是 `a2d3d43`（S1u 方案）、`ebbcbe5`。仿真代码仍是 `958f767`：1.200 s 切换那一步冻结导体、加虚拟场，收下时把场减掉。`cedes/dina/a_dina.py` md5 `548c8c108177e1808dc2591ec8409e51`，`cedes/dina/ptoke.py` `2ac88153e063288f17965fa0f8304e4b`，`cedes/dina/circuit.py` `107cf2d3d859c3f87752ed342433fd96`，`cedes/dina/machine.py` `8c52c302caf4e101488f0475a0ed8a4d`，`cedes/dina/transport.py` `ceb85ddd65926297bccdbd11c2af58a8`，`cedes/io/adapters/dina_scenario.py` `81906e23134d05819c38577400d78cde`，`tests/dina/test_ip_schedule.py` `6add7a0d7142e95e6b65a5462d378be1`；15MA md5 `8cc7c2482366783476a9fc72c319ff50`。上游是公开的 DINA-IMAS `release/3.4` @ `91f28d3a7a62abd267f8bd87d2c892b2962ac338`（`https://github.com/iterorganization/DINA-IMAS.git`，克隆在 `/tmp/dina`，`git rev-parse HEAD` 就是这个提交）。本文的上游行号都在这棵树上用 `sed -n` 逐行核过，没有用 `ref_simulator` 那份 fork 的行号。

本文只是计划。写本文时没有改仿真代码、没有跑放电、没有开 PR。本片只读 S1u 列为 D2 的那一条，也就是 S1s §3 的第 2 条：`pl_integ` 的边界点（`bound_coor`、`xbound`/`ybound`，限制器位形下是否覆盖整条最外闭合面，`boxda`），以及上游边界平均的外部磁通 `fdd` 和 CEDES 按电流加权的 `M_p·I` 之差在 S1u 试验 1.208–1.248 s 上有没有确定的号。**结论：边界点读清楚了：上游取的是整条闭合面，在绕磁轴的均匀极角上等权平均。但这一差的号定不了。它分成两部分：一部分来自导体电流的变化，要用每个导体的 `ΔI` 和边界点的位置；另一部分来自边界和电流分布的移动，主项正比于导体自身在磁轴处的场，而这一场在本试验里没有记录。后一部分的几何因子在长大段（1.208–1.224 s）和收缩段（1.226–1.248 s）反号。S1u 的输出不在分支上，本片也不能跑放电，所以这是负结果：没有实施一节，不挑已经关着的约束。**

## 约束

S1u 试验（说明 `docs/iter-dina-py-75ma-ohmic-s1/说明.md` 的「等离子体行加上游 `ptor` 边界项，并放回虚拟场衰减（S1u）」一节）保留了虚拟场的衰减，并从等离子体行右端减去 `s = sign(Ip)·(Φ_b,k − Φ_b,old)/|q_b|`。方向对了：1.216 s `Ip` 117.9 kA、`a` 1.701 m，S1r 只有衰减时是 151.4 kA、2.107 m。判据仍然没过：第一行 `a ≤ 0.55` 是 1.248 s，`a=0.546` m，仍是 `free`，`Rmin=7.271` m，`Rmax=8.364` m；1.250 s 进椭圆支（`swvf drop`）。1.30 s 那一行是 `break 1.30s Ip=0.139 MA Rmin=7.461 Rmax=8.364 Te0=1007 eV z_cur=0.287 a=0.451 n=1`。1.226 s 起 `Φ_b` 下降、`s` 变号，等离子体随后缩到外侧限制器上。磁轴还钉着的时候（1.204 s、1.206 s），`|s|` 是 2.0e-3 Wb 和 3.0e-3 Wb，`Ip` 和 S1r 差 271 A 和 676 A。退回不说明 `ptor` 项是错的；本文也不单独重做这一项。

已经关上的仍然关着：冻结只留在切换那一步；不收未收敛的步；不放回 eps ×1.5；不加第二个 `ptoke1` 循环；Picard 混合 0.5、圆盘均匀电流、混合前的 `dpsi`、`e_sep` 关着；椭圆支不动；不换 `_lp`、`_paint`。只写 Python。15MA 的列逐字节不变。不过 1.30 s。`pulse_schedule` `test/177/1`、`pp`/`pff` 的更新、电阻项的大小照旧列着，本片不读（§2）。

不做：§3 那些。不开 PR，不合并。

## 0. 依据

### 0.1 边界点：`bound_coor`

`ptoke1` 在 `neq0_sep_lim_32.f:104-105` 置 `um=rmag`、`vm=zmag`，`:114` 调 `psi_b(psep,rsep,zsep,ksepa)`，`:123` `delaval=pmag-psep`，`:127` `pbound=psep+e_sep*delaval`，`:136` `call bound_coor()`，`:139` `call pl_integ()`。`e_sep=5.d-3`（`n_matlab_kav.f:2616`）。

- **边界磁通值**：`psi_b` 先找限制器上 `psi` 最大的点（`:3126-3127` `separatrix1`）。这一点落在 `pom` 上（`:3133`）时，置 `ksepa=0`（`:3137`），即贴着限制器；`:3161` `if(psepa.gt.psep.and.ksepa.eq.0)then` 时取限制器点的值作 `psep`。`pbound` 比 `psep` 往磁轴方向挪了 `delaval` 的 0.5%。
- **等值线**：`bound_coor` 置 `aval=pbound`（`:3281`），`:3307` `call fluxcont(nn,mm,PSI,aval,...)` 在**总** `psi` 上取等值线；`ndop_4.f` 的 `sort` 从离 `/point1/r0,z0`（就是 `um`、`vm`，`neq0_sep_lim_32.f:121-122`）最近的点起，把相邻的点串成第 1 条曲线（`ndop_4.f:354`、`:361`），`neq0_sep_lim_32.f:3310` 取 `mcurve=ind1(i)`，`i=1`。`:3317` 量首尾距离，`:3319-3320` 不闭合时 `aval=aval+1.e-2*delaval`，往磁轴方向再挪，回到 `1111` 重取，最多 10 次（`:3286`）。所以**限制器位形下取的是整条闭合面**，不是只取限制器附近的一段；它比贴限制器的那条面往里约 0.5% `delaval`（不闭合时更多）。
- **取点**：`:3328` `call pomin_pet_r(pom,tetq,m,um,vm,x11,y11,mcurve,pi)`，把这条曲线按绕 `(um,vm)` 的极角插值成 `pom(θ_j)`（`:6310` `tetp=atan(dzx/drx)`，`:6378` `call feeti(...)`）。`:3334-3335` `xbound(j)=um+cosin(j)*pom(j)`、`ybound(j)=vm+sinus(j)*pom(j)`，`j=2..m-1`；`:3340` `jbound=m-1`。
- **极角网格**：`n_matlab_kav.f:296` `call anglep_kav()`。`ndop1_new2_400.f:3576-3579` `TETM=2.*PI`、`H2=TETM/(M-2)`、`TET(J)=(J-2)*H2`；`:3607` `alftet=1.d0`、`:3608` `alftet1=1.d0/alftet`，于是 `:3610-3626` 的伸缩是恒等的，网格均匀。`j=2..m-1` 是 `m-2` 个点，均匀铺满 `[0, 2π)`。

### 0.2 `pl_integ`：怎样平均

- `:3861-3865` 把 `pspl` 换成 R 快变的排列放进 `work`；`:3872` `do j=2,jbound`，`:3877-3879` `call boxda(work,urr,vrr,pdd,ier)`、`fint=pdd(1)`、`fpl=fpl+fint`；`:3881` `fpl=fpl/k`；`:3917` `pll=fpl*2.*pi/tpl`。
- `:3927` `work(kk1)=psext(kk)`，`:3935`、`:3942` 同一组点，`:3946` `fpl=fpl/k`，`:3949` `fdd=2.*pi*fpl`。
- 两者都是**等权**平均，权重是绕磁轴的 `dθ`，不是弧长，也不按电流。`:3905` 起的弧长 `dl` 只用于 `tok_p`、`bpbound`，不进 `pll`、`fdd`。
- `boxda`（`bispla.f:1`）：`:20-22` 找到点所在的格子，`:54-58` 用中心差分给出四个角上的值和导数，`:71` 起拼成局部双三次 Hermite 插值。点出了网格就 `stop`（`:24`、`:35-36`）。没有平滑。
- 步末 `ndop1_new2_400.f:1842` `fdd0=fdd`（`:1839-1840` 是 `pll0=pll`、`tpl0=tpl`），所以 `fdd0` 是上一步末在上一步边界上的值。CEDES 的 `ψ_p,old = lp·Ip + M_p·I`（`a_dina.py:261-264`）是上一步末用上一步电流分布算的值。两边的「旧值」记法相同，D2 只剩权重这一处不同。

### 0.3 `psext` 和上游的电流加权量

`psi_tot` 在每个格点 `:2686` `psext(kk)=0.`，`:2691` `psext0=psext0+PF(K)*FLUXARR(kk,K)`，`:2697` `pscam=pscam+tcam(K)*vesarr(kk,K)`，`:2701` `PSEXT(kk)=psext(kk)+PSEXT0*api`：PF/CS 线圈加真空室电流。CEDES 的 `psi_conductors(em, I)`（`machine.py:233-234`）是同一组导体。虚拟场两边都不在里面（S1s §0.3；CEDES 只在 `ptoke.py:496` 把它加进 `psi_ext`）。

上游自己也算了按电流加权的外部磁通：`:2706` `psiext_av=psiext_av+psext(kk)*f_jp(kk)/api`。它只写进 `shape_out(32)`（`a_dina.f:742`）作输出，不进 `tpl_cal`。CEDES `M_p·I` 对应的正是这个量：`machine.py:264-269` `weight = j * dA`，`return TWOPI * coupled / float(Ip)`，`M_p·I = ∫ j·ψ_c dA / Ip`。

### 0.4 `pll` 和 `fdd` 合起来是边界磁通

`:2733` `psi0=pspl(kk)+psext(kk)`，`:2736` `psi(i,j)=omega*psi0+(1.-omega)*psi_g(i,j)`。收敛后 `psi ≈ psi0`。边界点在 `psi = aval` 的等值线上，`boxda` 对 `pspl`、`psext` 是线性的，所以

    pll·tpl + fdd = 2π·mean_j(pspl + psext) ≈ 2π·aval

S1u §0.2 的上游边界行 `pll·Ip + fdd = pll0·Ip0 + fdd0 + [DM(N) − DMN(N)]` 讲的就是**边界上的磁通**怎样变。CEDES 那一行 `L_p·Ip + M_p·I` 是按电流加权的总磁通，`L_p` 里的 `li/2` 是内部磁通。所以 D1（`pll` 对 `_lp`）和 D2（`fdd` 对 `M_p·I`）是同一个换法的两半：上游跟踪边界磁通，CEDES 跟踪电流加权的总磁通，两者之差是内部磁通。只把 `M_p·I` 换成边界平均、`_lp` 不动，这一行就两种表述都不是（S1s §0.3 第 3 条已经说过至少要动三处）。下面仍按题目只看 D2 的号。

### 0.5 D2 的号：拆成两部分

记 `ψ_c` 是导体的极向磁通，`f_θ = mean_j ψ_c(xbound_j, ybound_j)`（上游 `fdd`），`f_J = ∫ j ψ_c dA / Ip`（CEDES `M_p·I`）。在同一条轨迹上每步的不一致是

    δ_k = Δ_k f_θ − Δ_k f_J

开环看，上游表述的 `Ip` 比 CEDES 低 `Σδ/L_p`。`Σδ > 0` 时 `Ip` 偏低；按 S1u §0.4 的读法（这一窗控制器不读 `Ip` 和边界），这是把等离子体往里拉的方向。要问的是 1.208–1.248 s 上 `Σδ` 有没有确定的号。拆成

    δ_k = A_k + B_k
    A_k = Σ_c ΔI_c,k · ( ⟨G_c⟩_θ − ⟨G_c⟩_J )       （导体电流变化，用新的权重）
    B_k = ⟨ψ_c,old⟩ 在 Δ(w_θ − w_J) 下的变化        （边界和电流分布的移动）

**A 定不了。** 要每个导体的 `ΔI_c`（CS、PF、真空室）和每个 `G_c` 在两种权重下的差。CEDES 只记了合计：S1u 的 `bm` 行打了 `MpI`，1.208–1.224 s 合计变 −0.586 Wb，1.226–1.248 s 合计变 −1.293 Wb（§1 P0c）。这个合计里导体变化和权重移动混在一起，也看不出空间分布。分开看各导体：

- CS 在等离子体区的磁通沿 `R` 往外下降、往外变平。长大段边界内侧贴在 4.105 m，比电流中心离 CS 近，`⟨G_CS⟩_θ − ⟨G_CS⟩_J` 很可能为正；`ΔI_CS` 让 `ψ_c` 往下走，这一项就是负的，`Ip` 偏高，是往外推的方向。这只是估计，不是判据。收缩段边界离开内侧，这一项变成二阶。
- 真空室涡流和外侧 PF 在外侧边界点（长大段 `Rmax` 7.3–8.0 m，收缩段 8.364 m，紧贴外侧真空室）上的权重比在电流中心大。涡流的号由 `Ip` 和位移的变化决定，S1u 没有记录真空室电流。PF 电流由前馈加线圈电流反馈给出（S1t），`ΔI_PF` 的号也没有记录。
- 各部分的号不同或者不知道，相对大小也不知道。

**B 定不了。** 在磁轴 `(R_m, Z_m)` 附近展开 `ψ_c` 到二阶。等离子体区没有导体，`Δ*ψ_c = 0`，即 `ψ_RR + ψ_ZZ = ψ_R/R = 2π·B_z,c`（`ψ_R = 2πR·B_z,c`，`ψ_Z = −2πR·B_R,c`）。于是对任何归一化的权重 `w`：

    ⟨ψ_c⟩_w ≈ ψ_c(m) + 2πR_m·[ B_z,c·⟨ΔR⟩_w − B_R,c·⟨ΔZ⟩_w ] + (π/2)·B_z,c·⟨ρ²⟩_w + 各向异性二阶项

`B_k` 是这些量在 `w_θ − w_J` 下逐步的变化。主项都正比于**导体自己**在等离子体处的 `B_z,c`、`B_R,c`：

- 本试验里一部分垂直场是虚拟场（`swvf t=1.200` `bvert=1.035963e-03`、`brad=-5.953897e-03`，之后每步乘 0.95）。虚拟场不在 `ψ_c`、`psext`、`M_p·I` 里（§0.3），所以平衡条件定不了 `B_z,c` 的号；导体场在磁轴处的值，S1u 没有记录（`swvf` 行只打虚拟场）。
- 几何因子在两段反号：长大段（1.208–1.224 s）`a` 从 1.60 m 长到约 2 m，内侧固定在 4.105 m、外侧往外走，`⟨ρ²⟩_θ − ⟨ρ²⟩_J` 变大；收缩段（1.226–1.248 s）内侧从 4.1 m 走到 7.271 m、外侧贴在 8.364 m，`a` 降到 0.546 m，它变小。`⟨ΔR⟩_θ − ⟨ΔR⟩_J` 怎样变，要看磁轴、电流中心、边界点各自怎样走。S1u 只并排记了 1.206、1.210、1.216 s 的 `Rmin`、`Rmax`、`a`、`Z`，没有磁轴、电流中心和边界点。
- 各向异性项的号要看 `ψ_c` 的曲率（衰减指数）和 `κ`（本试验 0.70–0.98），两样都没有记录。

**数据。** history 有 `I_c0`–`I_c10`（`a_dina.py:351-354`），但 `runs/s1u_bm130` 不在分支上（`git ls-files runs` 是 0），也不在本机。history 没有真空室电流、边界点、电流分布；检查点只在 1.21 s、1.30 s，各是一个时刻，不是 1.208–1.248 s 这一段。本片不跑放电，所以拿不到这些量。

### 0.6 结论

`pl_integ` 用的边界点读清楚了：整条闭合面（比贴限制器的面往里 `e_sep=5e-3` 的 `delaval`），绕磁轴的均匀极角，等权，`boxda` 双三次插值；外部磁通由 PF/CS 加真空室给出，不含虚拟场。上游也算了按电流加权的外部磁通，只用作输出。

D2 在 1.208–1.248 s 上的号**定不了**。A 部分里唯一估得出号的 CS 那一块，在长大段指向 `Ip` 偏高，也就是往外推的方向；其余各块的号和大小都没有记录。B 部分的主项正比于本试验没有记录的导体场，几何因子在 1.224/1.226 s 前后反号。所以说不出这一处不一致能否让边界在 1.248 s 前不掉过 0.55 m。按题目，这是负结果：**本文没有实施一节**，不挑已经关着的约束，也不放回 S1r 的衰减或 S1u 的 `ptor` 项。

## 1. 只读核对

不重跑放电，不改代码。下面的命令只用来复核本文引用的行。

```bash
git rev-parse HEAD HEAD~1
git diff --stat 958f767 HEAD~1 -- cedes tests tools
md5sum cedes/dina/a_dina.py cedes/dina/ptoke.py cedes/dina/circuit.py cedes/dina/machine.py cedes/dina/transport.py cedes/io/adapters/dina_scenario.py tests/dina/test_ip_schedule.py
sed -n '261,264p;346p;351p;353,354p' cedes/dina/a_dina.py
sed -n '233,234p;264,269p' cedes/dina/machine.py
sed -n '496p' cedes/dina/ptoke.py
git ls-files runs | wc -l

D=/tmp/dina; S=$D/src/scenario
git -C $D rev-parse HEAD
sed -n '104,105p;114p;121,123p;127p;136p;139p;2686p;2691p;2697p;2701p;2706p;2733p;2736p;3126,3127p;3133p;3137p;3161p;3281p;3286p;3307p;3310p;3317p;3319,3320p;3328p;3334,3335p;3340p;3865p;3872p;3877,3879p;3881p;3905p;3917p;3927p;3935p;3942p;3946p;3949p;6310p;6378p' $S/neq0_sep_lim_32.f
sed -n '94p;338p;348p;354p;361p' $S/ndop_4.f
sed -n '1839,1840p;1842p;3576,3579p;3607,3608p' $S/ndop1_new2_400.f
sed -n '296p;2616p' $S/n_matlab_kav.f
sed -n '742p' $S/a_dina.f
sed -n '1p;20,22p;24p;35,36p;54,58p;71p' $S/bispla.f
```

预测（逐条写「对」或「不对」）：

- **P0a**：`HEAD` 是 `16f8586db2dea7ad7375f9facdca3e58dd0eb89a`（本文提交以前），或本文提交本身、其 `HEAD~1` 是 `16f8586…`。`git diff --stat` 没有输出。七个 md5 依次是 `548c8c108177e1808dc2591ec8409e51`、`2ac88153e063288f17965fa0f8304e4b`、`107cf2d3d859c3f87752ed342433fd96`、`8c52c302caf4e101488f0475a0ed8a4d`、`ceb85ddd65926297bccdbd11c2af58a8`、`81906e23134d05819c38577400d78cde`、`6add7a0d7142e95e6b65a5462d378be1`。`a_dina.py` 依次打出 `lp = _lp(geo.R_geo, geo.a, li)`、`Mp = mutual_plasma(em, geo.j, max(abs(Ip), 1.0))`、`psi_c = em.M @ I + Mp * float(Ip)`、`psi_p = lp * float(Ip) + float(Mp @ I)`、`# 55 columns after E_loop. Old names and order stay as they are.`、`ic = np.asarray(d.get("I_c", np.zeros(11)), dtype=np.float64)`、`for k in range(11):`、`row[f"I_c{k}"] = float(ic[k]) if k < ic.size else 0.0`。`machine.py` 打出 `def psi_conductors(em: EMModel, I: np.ndarray) -> np.ndarray:`、`return np.tensordot(np.asarray(I, dtype=np.float64), em.G, axes=(0, 0))`，和 `return np.zeros(em.n_cond, dtype=np.float64)`、`dA = em.dR * em.dZ`、`weight = j * dA`、`# sum_c G[c] * j * dA * 2π / Ip`、`coupled = np.tensordot(em.G, weight, axes=([1, 2], [0, 1]))`、`return TWOPI * coupled / float(Ip)`。`ptoke.py` 打出 `psi_ext = psi_cond if vfield is None else psi_cond + vfield.psi`。`git ls-files runs | wc -l` 是 `0`。
- **P0b（上游）**：`HEAD` 是 `91f28d3a7a62abd267f8bd87d2c892b2962ac338`。`neq0_sep_lim_32.f`（去掉行首空白）依次打出 `um=rmag`、`vm=zmag`、`call psi_b(psep,rsep,zsep,ksepa)`、`r0=um`、`z0=vm`、`delaval=pmag-psep`、`pbound=psep+e_sep*delaval`、`call bound_coor()`、`call pl_integ()`、`psext(kk)=0.`、`psext0=psext0+PF(K)*FLUXARR(kk,K)`、`pscam=pscam+tcam(K)*vesarr(kk,K)`、`PSEXT(kk)=psext(kk)+PSEXT0*api`、`psiext_av=psiext_av+psext(kk)*f_jp(kk)/api`、`psi0=pspl(kk)+psext(kk)`、`psi(i,j)=omega*psi0+(1.-omega)*psi_g(i,j)`、`call separatrix1 (i1,i2,i3,m,ukref,vkref,um,vm,pom,` 和续行、`if(abs(posepa-pom(i)).lt.1.e-4)then`、`ksepa=0`、`if(psepa.gt.psep.and.ksepa.eq.0)then`、`aval=pbound`、`if(inte.gt.10)then`、`call fluxcont(nn,mm,PSI,aval,x,y,xp1,yp1,num,ind1,delta0,dcur)`、`mcurve=ind1(i)`、`dist=sqrt( (x11(1)-x11(mcurve))**2+(y11(1)-y11(mcurve))**2 )`、`if(dist.gt.delta0)then`、`aval=aval+1.e-2*delaval`、`call pomin_pet_r(pom,tetq,m,um,vm,x11,y11,mcurve,pi)`、`xbound(j)=um+cosin(j)*pom(j)`、`ybound(j)=vm+sinus(j)*pom(j)`、`jbound=m-1`、`work(kk1)=pspl(kk)`、`do j=2,jbound`、`call boxda(work,urr,vrr,pdd,ier)`、`fint=pdd(1)`、`fpl=fpl+fint`、`fpl=fpl/k`、`dl=sqrt((xbound(j)-xbound(j-1))**2+`、`pll=fpl*2.*pi/tpl`、`work(kk1)=psext(kk)`、`do j=2,jbound`、`call boxda(work,urr,vrr,pdd,ier)`、`fpl=fpl/k`、`fdd=2.*pi*fpl`、`tetp=atan(dzx/drx)`、`call feeti(nxb,roxb,cwk,tetxb,tetp)`。`ndop_4.f` 打出 `subroutine fluxcont(n,m,PSI,aval,x,y,`、`subroutine sort(k,xp,yp,xp1,yp1,ind,num,ind1,delta0)`、`*  /point1/r0,z0`、`delta=sqrt( (xp(i)-r0)**2+(yp(i)-z0)**2 )`、`num=1`。`ndop1_new2_400.f` 打出 `pll0=pll`、`tpl0=tpl`、`fdd0=fdd`、`TETM=2.*PI`、`H2=TETM/(M-2)`、`DO 15 J=2,M`、`15 TET(J)=(J-2)*H2`、`alftet=1.d0`、`alftet1=1.d0/alftet`。`n_matlab_kav.f` 打出 `call anglep_kav()`、`e_sep=5.d-3`。`a_dina.f` 打出 `shape_out(32)=psiext_av`。`bispla.f` 打出 `subroutine boxda(psi,xx,zz,pdd,ier)`、`jval=(1.0+errt)*(1.0+(zz-z(1))/dz)`、`ival=(1.0+errt)*(1.0+(xx-r(1))/dr)`、`nval=(jval-1)*jm+ival`、`if(ival.lt.1.or.ival.ge.jm.or.jval.lt.1.or.jval.ge.km)then`、`print *, "STOP boxda"`、`stop`、`vat(1,ii)=psi(n)-psi(nval)` 起四行加续行、`fmat(1,1)=0.0`。

P0a、P0b 有一条不对，就把对不上的行原样记下；本文 §0 里引用那一行的结论随之作废。

§0.5 引用的 `MpI` 合计可以用下面这段从说明的 `bm` 行复算（只读）：

```bash
python3 - <<'EOF'
import re
d = []
for l in open('docs/iter-dina-py-75ma-ohmic-s1/说明.md', encoding='utf-8'):
    if l.startswith('bm t='):
        g = dict(re.findall(r'(\w+)=([-\d.e+]+)', l))
        d.append((float(g['t']), float(g['Ip']), float(g['lp']), float(g['MpI']), float(g['s'])))
pairs = list(zip(d[1:], d[2:]))
grow = [p for p in pairs if p[1][0] <= 1.224]
shr = [p for p in pairs if p[1][0] >= 1.226]
f = lambda P, i: sum(b[i] - a[i] for a, b in P)
print(len(d))
print(f"grow 1.208-1.224 sum dMpI={f(grow,3):+.4f} sum s={sum(b[4] for a,b in grow):+.4f}")
print(f"shrink 1.226-1.248 sum dMpI={f(shr,3):+.4f} sum s={sum(b[4] for a,b in shr):+.4f}")
print(f"total dMpI={d[-1][3]-d[1][3]:+.4f} dLpIp={d[-1][2]*d[-1][1]-d[1][2]*d[1][1]:+.4f}")
EOF
```

预测 **P0c**：四行依次是 `23`、`grow 1.208-1.224 sum dMpI=-0.5862 sum s=+0.1501`、`shrink 1.226-1.248 sum dMpI=-1.2927 sum s=-1.0593`、`total dMpI=-1.8788 dLpIp=+2.8207`。

这些数只说明 `M_p·I` 合计在整段都往下走、收缩段走得更多；D2 是同一个 `ψ_c` 在两种权重下的差，这里看不出它的号。

## 2. 还没读的

S1s §3 的第 2 条（即 S1u 的 D2）在本片读过结构，号定不了。下面几条仍然没读：

1. `pulse_schedule` `test/177/1` 在 1.2–1.3 s 的 `pf_active%supply(k)%voltage%reference`、`coil(k)%current%reference`，和 `dat/volt.dat`、`dat/scr_data.dat` 是否相同。公开树里没有这份 IDS；本片不去取，不编它的数。
2. `pp`、`pff` 在两步之间怎样更新：`pff_corr`、`pp_calc`、`DOPP_kav`；1.2–1.3 s 的 p′/FF′ 比例。
3. `DIFMF_1_c` 里扩散项和电阻损耗的大小（D3），以及 `kbu=1` 的 bootstrap 源在这一窗有多大。
4. D2 定号要用、但 S1u 没有记录的量：1.208–1.248 s 每步各导体（含真空室）的电流、导体在磁轴处的 `B_z,c`、`B_R,c`、边界点和电流分布（§0.5）。本文不写怎样取得它们。

## 3. 不在这一片做

- 改仿真代码、跑放电、开 PR、合并。
- 把 1.200 s 的冻结延到后面的步；收未收敛的步；放回 eps ×1.5；加第二个 `ptoke1` 循环。
- 打开 Picard 混合 0.5、圆盘均匀电流、混合前的 `dpsi`、`e_sep`。
- 改椭圆支；换 `_lp`、`_paint`；把 `M_p·I` 换成边界平均（§0.4，单换不成表述；§0.6，号定不了）。
- 单独放回 S1u 的 `ptor` 项，或者单独放回 S1r 的场衰减。
- 重做 PF 电压对照；编 `test/177/1` 的数。
- C++/Fortran，1.30 s 以后，15MA 的任何列。

## 4. 完成的定义

- 本文以一次提交加到 `cursor/iter-dina-py-338e`，作者 `cursor-agent <cursor-agent@local>`，只含 `docs/cedes-iter-py-75ma-ohmic-s1v-plan.md`；同一份文件写到 Project store 的 `docs/cedes-iter-py-75ma-ohmic-s1v-plan.md`。
- `git diff --stat 958f767 HEAD -- cedes tests tools` 没有输出。
- 不开 PR。

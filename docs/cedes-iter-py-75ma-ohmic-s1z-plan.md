---
cursor:
  subagentId: "bc-25f7d48b-5d11-57b7-aee4-8af02201a44a"
---

# CEDES ITER 纯 Python：7.5MA_30ka_ohmic 第三十份方案（S1z：在衰减加 `ptor` 的轨迹上只加打印，读真空室电流、(5.88 m, 0) 处三路场、闭合面上导体磁通的等极角平均对 `M_p·I`；给 S1v 的 D2 在 1.208–1.224 s 和 1.226–1.248 s 定号；跑完退回，只留开关下不起作用的打印）

对象：`meng-wiki/cedes` 分支 `cursor/iter-dina-py-338e`，基于 `2284c43`（`2284c438b5b8116b2a566c872cf21effab753289`，S1y 只读脚本和说明里的 S1y 一节），其下是 `bac0a1c`（S1y 方案）、`fb8a147`。仿真代码仍是 `958f767`：`git diff 958f767 -- cedes tests tools` 为空。`cedes/dina/a_dina.py` md5 `548c8c108177e1808dc2591ec8409e51`，`cedes/dina/ptoke.py` `2ac88153e063288f17965fa0f8304e4b`，`cedes/dina/circuit.py` `107cf2d3d859c3f87752ed342433fd96`，`cedes/dina/machine.py` `8c52c302caf4e101488f0475a0ed8a4d`，`cedes/dina/transport.py` `ceb85ddd65926297bccdbd11c2af58a8`，`cedes/io/adapters/dina_scenario.py` `81906e23134d05819c38577400d78cde`，`tests/dina/test_ip_schedule.py` `6add7a0d7142e95e6b65a5462d378be1`；15MA md5 `8cc7c2482366783476a9fc72c319ff50`。上游定义全部沿用 S1v §0.1–§0.3（DINA-IMAS `release/3.4` @ `91f28d3a7a62abd267f8bd87d2c892b2962ac338`），本片不再引新的上游行。

本文只是计划。写本文时没有改仿真代码、没有跑放电、没有开 PR。S1y §3 已经把剖面形状和电阻项关上：写明的范围里 1.226–1.248 s 每一步 li 都低于 0.917（窗内最大 0.629–0.880），范围外的 H 只在 1.226 s 到 0.925。本片不写扩散后的 `j(ρ)`，不重开 β_p、电压通路、`gen()`、`_lp` 的 `li/2`。剩下的是 S1v 的 D2：上游边界平均的外部磁通 `fdd` 对 CEDES 按电流加权的 `M_p·I`。S1u 的 history 有 `I_c0`–`I_c10`、`I_VS3`，日志有虚拟场 `brad`/`bvert`，但没有真空室电流、边界点、导体在等离子体处的场，所以 D2 一直没有号。**本片就是 S1v 留下的那个只打印的诊断：按 S1u 原样放回衰减和 `ptor` 项（同一个 `--bnd-motion` 开关），每步 1.200–1.300 s 打一行 `bd`，跑一次 7.5MA 到 1.30 s，然后退回求解器，只留开关下不起作用的打印。三项打印里，第三项（闭合面上导体磁通的等极角平均对 `M_p·I`）每步直接给出 `D = f_θ − f_J`，两段的 `Σδ` 按步相消，只剩段首、段尾两个 `D` 之差，所以它本身就够定号；前两项（真空室电流、三路场）只用来分解，不进判号。定号还要两样误差量，本文在跑之前列出来并加进同一行：256 个角点的 `f_θ`（角分辨率误差），和上游内缩 `e_sep` 那条面上的 `f_θ`（面定义误差）。分解成 S1v 的 A、B 两部分还缺磁轴处的导体场和各导体的权重差，本文写明缺，不打印，它们不影响判号。§3 写四种号各自引出的求解器改动，本片不写进代码。**

## 约束

本片只加打印。衰减（S1r 的 `_vfield_after_switch` 那一套）和 `ptor` 项（S1u 的 `psi_shift`、`boundary_tor_flux`、`rs0_m`、`bm` 行）按 S1u 原样放回，挂在 `--bnd-motion` 下，跑完连同它们一起退回。退回以后留下的只有：一个新模块 `cedes/dina/bdiag.py`（纯函数，不改任何状态），`a_dina.py` 里 `--bnd-motion` 开关、开关检查和一处 `bd` 打印，一个新测试文件，说明里的一节。开关不传时代码路径与 `958f767` 逐行相同；15MA 不传 `--bnd-motion`，history md5 仍是 `8cc7c2482366783476a9fc72c319ff50`。

已经关上的仍然关着：冻结只留在切换那一步；不收未收敛的步；不放回 eps ×1.5；不加第二个 `ptoke1` 循环；Picard 混合 0.5、圆盘均匀电流、混合前的 `dpsi`、`e_sep` 在求解器里都关着（§0.4 第 3 项的内缩面只用于打印，求解器的 `psi_b`、`core_mask`、`_paint` 不动）；椭圆支不动；不换 `_lp`、`M_p`、`_paint`。不写扩散 `j(ρ)`，不重开 β_p、电压通路、`gen()`、`_lp` 的 `li/2`。只写 Python。不过 1.30 s。`pulse_schedule` `test/177/1` 照旧列着（§4）。

不做：§5 那些。不开 PR，不合并。

## 0. 依据

### 0.1 D2 是什么，为什么还没号

S1v §0.5：记 `ψ_c` 是导体（PF/CS 加真空室，不含虚拟场）的极向磁通，

    f_θ = 2π · mean_j ψ_c(xbound_j, ybound_j)        （上游 fdd，等极角等权）
    f_J = 2π · ∫ j ψ_c dA / Ip = M_p·I               （CEDES，a_dina.py:262-264）

每步的不一致是 `δ_k = Δ_k f_θ − Δ_k f_J`。开环看，上游表述的 `Ip` 比 CEDES 低 `Σδ/L_p`。S1v 只读了结构：边界点是整条闭合面、绕磁轴等极角；`psext` 不含虚拟场；号要靠没记录的量。说明「留下的 S1u 记录里……没打印的量」一节核过：history 只有十一路 `I_c` 和 `I_VS3`，日志只有 `swvf` 行的虚拟场，没有真空室电流、边界点、导体在等离子体处的场。

### 0.2 为什么要在衰减加 `ptor` 的轨迹上打

外跑（1.208–1.224 s，`a` 1.60 → 2.10 m，`Rmax` 7.31 → 8.36 m）和随后的收缩（1.226–1.248 s，`Rmin` 4.11 → 7.27 m，`Rmax` 贴在 8.364 m，1.248 s `a=0.546`）都是在 S1u 的轨迹上量到的。`958f767` 的轨迹（S1q）在切换那一步就减掉场，1.202 s 起往里缩，没有外跑那一段（S1u §0.5）。D2 要在同一条轨迹上量，所以先按 S1u 原样放回那两处，再加打印。打印不改任何状态，所以这次的 history 和 `bm`、`swvf` 行应当和 S1u 逐字节相同（§2.6 H2）；不相同，打印就不在量过的那条轨迹上，本片不判号。

### 0.3 按步相消：第三项打印本身就够定号

`D_k = f_θ,k − f_J,k` 取在第 `k` 步收下时的边界、电流分布和导体电流上。上游 `fdd0` 是上一步末在上一步边界上的值（`ndop1_new2_400.f:1842`），CEDES 的 `ψ_p,old` 里的 `M_p·I` 也是上一步末的值（S1v §0.2 末条），两边「旧值」记法相同，所以

    δ_k = (f_θ,k − f_θ,k−1) − (f_J,k − f_J,k−1) = D_k − D_{k−1}
    Σ_{k∈段} δ_k = D(段尾) − D(段首前一步)

两段按 S1v P0c 的分法取：长大段是收下时刻 1.208–1.224 s 的九步，`Σδ_grow = D(1.224) − D(1.206)`；收缩段是 1.226–1.248 s 的十二步，`Σδ_shr = D(1.248) − D(1.224)`。每步打出 `D`，两段的和就只取三个时刻的值。S1v 的 A（导体电流变化）和 B（边界与电流分布移动）两部分不必分开，判号只要总和。

误差只来自两个端点的 `D`。`f_J` 和求解器用的是同一个 `Mp`（`mutual_plasma(em, geo.j, …)`，与 `a_dina.py:262` 同一调用），没有离散差。`f_θ` 有两种误差，本文在跑之前加进同一行（§0.4 第 3 项）：

1. **角分辨率。** 上游运行时的 `M` 本片没有读（S1v §0.1 只核了 `H2=TETM/(M-2)` 的均匀网格）。主值取 128 个角点，另打 256 个角点的值；端点误差取两者之差的绝对值。
2. **面定义。** 上游 `pbound = psep + e_sep·delaval`，比贴限制器的面往磁轴挪 `delaval` 的 0.5%（S1v §0.1），不闭合时更多。CEDES 的闭合面是 `ψ = psi_b`。主值取 CEDES 的面（求解器自己的边界）；另打 `psi_b + 5e-3·(psi_a − psi_b)` 那条面上的值，号要两者一致。这只是打印里的一个取值，求解器里的 `e_sep` 仍然关着。

### 0.4 三项打印（每步 1.200–1.300 s 一行 `bd`）

单位：`ψ = R A_φ`（Wb/rad，`machine.py:1-7`、`:233-234`），场 T，磁通 Wb。导体下标 `0..n_active−1`（`n_active=12`，`machine.py:227`：十一路 PF/CS 加 VS3）是有源线圈，`n_active` 起是真空室（`R_pass`，`machine.py:226`）。

1. **真空室电流。** `Ives = Σ_{c≥12} I_c`（A），`dIves = Ives(步末) − Ives(步首)`，步首取进这一步之前的 `I`。
2. **(5.88 m, 0) 处的三路场。** 有源线圈 `ψ_act = psi_conductors(em, I_act)`（`I_act` 只留 `c<12`），真空室 `ψ_ves`（只留 `c≥12`），虚拟场 `vfield.psi`（场不在时打 0，`vf=0`）。各自用 `RectBivariateSpline(kx=3, ky=3)` 在 (5.88, 0) 求导（与 `VirtualField._grad`，`ptoke.py:468-473` 同一办法），`B_Z = (1/R)∂ψ/∂R`、`B_R = −(1/R)∂ψ/∂Z`（`machine.py:237-242` 的定义）。虚拟场 `ψ = brad·Z + bvert·R²/(2·5.88)`（`ptoke.py:455-456`），解析值是 `B_Z = bvert/5.88`、`B_R = −brad/5.88`，作为自检（H4）。
3. **闭合面上导体磁通的等极角平均对 `M_p·I`。** 边界点：从磁轴 `(geo.R_axis, geo.Z_axis)` 出发，在 `θ_j = 2πj/N`（`j=0..N−1`，从 +R 方向逆时针，同上游 `xbound=um+cos·pom`、`ybound=vm+sin·pom`）上沿射线走，步长 `dR/8`，直到总 `ψ`（含虚拟场，同上游 `fluxcont` 在总 `PSI` 上取等值线）的样条值低于 `psi_b`，或出了限制器多边形，再对分 40 次。平均：`f_θ = 2π·mean_j ψ_c`，`ψ_c = psi_conductors(em, I)`（不含虚拟场，同上游 `psext`），双三次样条插值（上游 `boxda` 是局部双三次 Hermite）。打 `fth`（N=128，`psi_b`）、`fth256`（N=256，`psi_b`）、`fthin`（N=128，内缩面）、`fJ = Mp@I`、`D = fth − fJ`；另打射线停在限制器上的条数 `nwall` 和边界点的 `Rlo`、`Rhi`（对 `geo.Rmin`、`geo.Rmax` 自检）。椭圆支（1.250 s 起）没有自由边界的闭合面，这五个数打 `nan`，第 1、2 项照打。

`fth`、`fthin`、`fJ`、`D` 用 `.9e`：`f` 在 75–77 Wb（S1u `bm` 行的 `MpI`），`.6e` 只到 1e-5 Wb。

### 0.5 定号的规则（跑之前定下）

对每一段 S：

- `Σδ_S = D(段尾) − D(段首前一步)`，用 `fth`；`Σδ_S,256`、`Σδ_S,in` 分别把 `fth` 换成 `fth256`、`fthin`。
- `e_S = |fth256 − fth|(段首前一步) + |fth256 − fth|(段尾)`。
- **定号**当且仅当 `|Σδ_S| > 2·e_S`，且 `Σδ_S`、`Σδ_S,256`、`Σδ_S,in` 三者同号。否则这一段**定不了**。

并排记下（不判）：`Σδ_S / L_p(段尾)` 折成 kA，`L_p` 取 `bm` 行（1.224 s `1.279215e-05` H，1 mWb ≈ 78.2 A；1.248 s `3.142541e-05` H，1 mWb ≈ 31.8 A）；同段的 `Σs`（S1v P0c：长大段 +0.1501 Wb，收缩段 −1.0593 Wb）和 `ΣΔ(MpI)`（−0.5862、−1.2927 Wb）。

### 0.6 号的读法和还缺的打印

`Σδ_S > 0`：上游表述在这一段末的 `Ip` 比 CEDES 低 `Σδ_S/L_p`。这一窗控制器不读 `Ip` 和边界（S1t），`Ip` 偏高就是大环张力偏大、往外推。S1u 的两段失败都是往外推：长大段外侧往外走，收缩段内侧往外走、外侧贴在限制器上（S1y §0.6 用的也是这个方向）。所以 `Σδ_S > 0` 表示 D2 在这一段和失败同向；`Σδ_S < 0` 表示反向。

判号不缺打印：按 §0.3，`D` 在三个时刻的值加两种误差列就够。下面这些只在把 `Σδ` 分成 S1v 的 A、B 两部分时才要，本片**不打**，在这里写明缺：

- 各导体在两种权重下的 `⟨G_c⟩_θ − ⟨G_c⟩_J`（A 部分的逐导体分解；第 1 项只给真空室合计）。
- 导体在**磁轴处**的 `B_z,c`、`B_R,c` 和磁轴位置。第 2 项给的是 (5.88 m, 0) 处的场；磁轴在长大段和收缩段都离开那一点（收缩段 `(Rmin+Rmax)/2` 从 6.25 m 走到 7.82 m），所以第 2 项只能看出各路场的大小和号，不能直接代进 S1v §0.5 的 B 展开。

## 1. 只读核对

改代码之前做，只读。

```bash
git rev-parse HEAD HEAD~1
git diff --stat 958f767 HEAD -- cedes tests tools
md5sum cedes/dina/a_dina.py cedes/dina/ptoke.py cedes/dina/circuit.py cedes/dina/machine.py cedes/dina/transport.py cedes/io/adapters/dina_scenario.py tests/dina/test_ip_schedule.py
sed -n '262,264p;470p;844p;877p;895p;1014,1015p' cedes/dina/a_dina.py
sed -n '226,227p;233,234p;237p;241,242p;261p;268,269p' cedes/dina/machine.py
sed -n '31p;455p;470,473p;496p' cedes/dina/ptoke.py
grep -c '^bm t=' docs/iter-dina-py-75ma-ohmic-s1/说明.md
git ls-files runs | wc -l
```

预测 **P0a**（逐条写「对」或「不对」）：`HEAD` 是 `2284c438b5b8116b2a566c872cf21effab753289`（本文提交以前），或本文提交本身、其 `HEAD~1` 是 `2284c43…`。`git diff --stat` 没有输出。七个 md5 依次是 `548c8c108177e1808dc2591ec8409e51`、`2ac88153e063288f17965fa0f8304e4b`、`107cf2d3d859c3f87752ed342433fd96`、`8c52c302caf4e101488f0475a0ed8a4d`、`ceb85ddd65926297bccdbd11c2af58a8`、`81906e23134d05819c38577400d78cde`、`6add7a0d7142e95e6b65a5462d378be1`。`a_dina.py`（去掉行首空白）依次打出 `Mp = mutual_plasma(em, geo.j, max(abs(Ip), 1.0))`、`psi_c = em.M @ I + Mp * float(Ip)`、`psi_p = lp * float(Ip) + float(Mp @ I)`、`ptoke0_eu_m: float = 0.50, ip_schedule: str = "circuit") -> dict:`、`if t + dt < 1.2 or not geo.diverted and geo.a <= 0.55 and t < 1.5:`、`eq_mode = "free"`、`if enc[-1] > 0.0:`、`p.add_argument("--ip-schedule", choices=("circuit", "upstream"), default="circuit")`、`args = p.parse_args(argv)`。`machine.py` 打出 `M=M, R_pass=np.asarray(res[12:], dtype=np.float64), G=G,`、`n_active=12, turns=np.asarray(turns, dtype=np.float64),`、`def psi_conductors(em: EMModel, I: np.ndarray) -> np.ndarray:`、`return np.tensordot(np.asarray(I, dtype=np.float64), em.G, axes=(0, 0))`、`def br_bz(em: EMModel, psi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:`、`invR = 1.0 / np.maximum(em.RR, 1e-6)`、`return -invR * d_dZ, invR * d_dR`、`def mutual_plasma(em: EMModel, j: np.ndarray, Ip: float) -> np.ndarray:`、`coupled = np.tensordot(em.G, weight, axes=([1, 2], [0, 1]))`、`return TWOPI * coupled / float(Ip)`。`ptoke.py` 打出 `psi_a: float`、`class VirtualField:`、`spl = RectBivariateSpline(em.R, em.Z, psi, kx=3, ky=3)`、`d_r = float(spl(self.r_ref, self.z_ref, dx=1)[0, 0])`、`d_z = float(spl(self.r_ref, self.z_ref, dy=1)[0, 0])`、`return d_r, d_z`、`psi_ext = psi_cond if vfield is None else psi_cond + vfield.psi`。`^bm t=` 是 `23`。`git ls-files runs | wc -l` 是 `0`。

P0a 有一条不对，就把对不上的行原样记下，停在这里，不改代码。

## 2. 实施

只写 Python。OpenBLAS、MKL、NUMEXPR、VECLIB、OMP 都限制为 1 个线程。

### 2.1 放回衰减和 `ptor` 项（按 S1u 原样）

- **衰减**：按说明 S1r 一节「改动」里那份 `git diff 958f767 -- cedes tests` 逐行重做（`_vfield_after_switch`、`_one_equil`/`equil_step` 的 `vfield_in` 和返回的 `vfield`、`run` 里的 `vf_carry`、`n_after`、`swvf t=` 打印、椭圆支的 `swvf drop`、`VirtualField.renull`/`scale`/`copy`、`picard_update` 的 `vfield.renull` 条件、S1r 的三条测试），每一处按 S1u 方案 §2.2 加 `bnd_motion` 判断；`bnd_motion` 为假时切换那一步照旧减场、打 `swvf end`。
- **`ptor` 项**：按 S1u 方案 §2.1、§2.3、§2.4 重做：`run(..., bnd_motion=False)`、`--bnd-motion`、`ip_schedule != "upstream"` 时抛 `ValueError`；`dina_scenario.py` 加 `rs0_m`；`ptoke.py` 加 `boundary_tor_flux`；`circuit.py` 的 `step_with_plasma`、`flux_residual` 加 `psi_shift`；`_one_equil`/`equil_step` 加 `phi_old`、`q_b`，每个外迭代算 `s`；`bm t=` 行原样。S1u 方案 §2.5 的测试 1–4 放回 `tests/dina/test_ip_schedule.py`（第 5 条 `ValueError` 放进 §2.3 的新文件，退回后留下）。
- 不改 S1u 的任何式子、常数、打印格式。S1u 的结果（说明 S1u 一节）就是这一步的验收（§2.6 H2）。

### 2.2 新模块 `cedes/dina/bdiag.py`

```python
"""Print-only diagnostics on the --bnd-motion trajectory.

Nothing here feeds back into the solve. The boundary average follows upstream
pl_integ: equal weight in the poloidal angle about the magnetic axis, conductor
flux only (PF/CS plus vessel), the virtual field left out.
"""

from __future__ import annotations

import numpy as np
from matplotlib.path import Path as MplPath
from scipy.interpolate import RectBivariateSpline

from cedes.constants import TWOPI
from cedes.dina.machine import EMModel, mutual_plasma, psi_conductors

R_REF = 5.88
Z_REF = 0.0
E_SEP = 5.0e-3
N_THETA = 128


def field_at(em: EMModel, psi: np.ndarray, r: float = R_REF, z: float = Z_REF) -> tuple[float, float]:
    """(B_Z, B_R) in tesla from ψ = R A_φ."""
    spl = RectBivariateSpline(em.R, em.Z, psi, kx=3, ky=3)
    d_r = float(spl(r, z, dx=1)[0, 0])
    d_z = float(spl(r, z, dy=1)[0, 0])
    return d_r / r, -d_z / r


def surface_points(em: EMModel, psi: np.ndarray, level: float, Ra: float, Za: float,
                   n_theta: int = N_THETA) -> tuple[np.ndarray, int]:
    """First crossing of ψ = level on rays from (Ra, Za) at θ_j = 2πj/n, and how many rays stopped on the limiter."""
    spl = RectBivariateSpline(em.R, em.Z, psi, kx=3, ky=3)
    wall = MplPath(np.column_stack([em.limiter_R, em.limiter_Z]))
    step = em.dR / 8.0
    r_far = float(np.hypot(em.R[-1] - em.R[0], em.Z[-1] - em.Z[0]))
    pts = np.empty((n_theta, 2), dtype=np.float64)
    n_wall = 0
    for k in range(n_theta):
        th = TWOPI * k / n_theta
        c, s = float(np.cos(th)), float(np.sin(th))

        def keep(rr: float) -> bool:
            R, Z = Ra + rr * c, Za + rr * s
            if not (em.R[0] <= R <= em.R[-1] and em.Z[0] <= Z <= em.Z[-1]):
                return False
            return bool(wall.contains_point((R, Z))) and float(spl(R, Z, grid=False)) >= level

        lo, hi = 0.0, step
        while hi < r_far and keep(hi):
            lo, hi = hi, hi + step
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            if keep(mid):
                lo = mid
            else:
                hi = mid
        pts[k] = (Ra + lo * c, Za + lo * s)
        Rh, Zh = Ra + hi * c, Za + hi * s
        if em.R[0] <= Rh <= em.R[-1] and em.Z[0] <= Zh <= em.Z[-1] and float(spl(Rh, Zh, grid=False)) >= level:
            n_wall += 1
    return pts, n_wall


def theta_mean(em: EMModel, field: np.ndarray, pts: np.ndarray) -> float:
    spl = RectBivariateSpline(em.R, em.Z, field, kx=3, ky=3)
    return float(np.mean(spl(pts[:, 0], pts[:, 1], grid=False)))


def bd_line(em: EMModel, t: float, I: np.ndarray, I_start: np.ndarray, Ip: float,
            psi: np.ndarray, geo, vfield, eq_mode: str) -> str:
    I = np.asarray(I, dtype=np.float64)
    na = int(em.n_active)
    ves = float(np.sum(I[na:]))
    d_ves = ves - float(np.sum(np.asarray(I_start, dtype=np.float64)[na:]))
    I_act = np.zeros_like(I)
    I_act[:na] = I[:na]
    I_ves = np.zeros_like(I)
    I_ves[na:] = I[na:]
    bz_a, br_a = field_at(em, psi_conductors(em, I_act))
    bz_v, br_v = field_at(em, psi_conductors(em, I_ves))
    bz_f, br_f = (0.0, 0.0) if vfield is None else field_at(em, vfield.psi)
    f_J = float(mutual_plasma(em, geo.j, max(abs(float(Ip)), 1.0)) @ I)
    nan = float("nan")
    f_th = f_256 = f_in = r_lo = r_hi = nan
    n_wall = -1
    if eq_mode == "free":
        psi_c = psi_conductors(em, I)
        Ra, Za = float(geo.R_axis), float(geo.Z_axis)
        pts, n_wall = surface_points(em, psi, float(geo.psi_b), Ra, Za)
        f_th = TWOPI * theta_mean(em, psi_c, pts)
        f_256 = TWOPI * theta_mean(em, psi_c, surface_points(em, psi, float(geo.psi_b), Ra, Za, 2 * N_THETA)[0])
        level_in = float(geo.psi_b) + E_SEP * (float(geo.psi_a) - float(geo.psi_b))
        f_in = TWOPI * theta_mean(em, psi_c, surface_points(em, psi, level_in, Ra, Za)[0])
        r_lo, r_hi = float(pts[:, 0].min()), float(pts[:, 0].max())
    return (
        f"bd t={t:.3f} mode={eq_mode} Ives={ves:.6e} dIves={d_ves:.6e} "
        f"Bz_act={bz_a:.6e} BR_act={br_a:.6e} Bz_ves={bz_v:.6e} BR_ves={br_v:.6e} "
        f"Bz_vf={bz_f:.6e} BR_vf={br_f:.6e} vf={int(vfield is not None)} "
        f"fth={f_th:.9e} fth256={f_256:.9e} fthin={f_in:.9e} fJ={f_J:.9e} D={f_th - f_J:.9e} "
        f"nwall={n_wall} Rlo={r_lo:.4f} Rhi={r_hi:.4f}"
    )
```

`bd_line` 只读传进来的数组，返回字符串；不改 `I`、`psi`、`geo`、`vfield`。

### 2.3 `run` 里的一处打印

- `run` 开头已有的 `bnd_motion` 检查（§2.1）之后，`a_dina.py` 加 `from cedes.dina.bdiag import bd_line`。
- `if t + dt < 1.2 or not geo.diverted and geo.a <= 0.55 and t < 1.5:`（`:844`）之前一行：`I_step0 = np.array(I, copy=True) if bnd_motion else None`。
- 两支（椭圆支、自由边界支）合流之后、`if enc[-1] > 0.0:`（`:895`）之前，也就是 `swvf t=` 打印之后：

```python
            if bnd_motion and 1.2 - 1e-9 <= t + dt <= 1.3 + 1e-9:
                print(bd_line(em, t + dt, I, I_step0, Ip, psi, geo, vf_carry, eq_mode), flush=True)
```

  放回衰减时 `vf_carry` 是这一步收下的场（`swvf t=` 打的就是它），进椭圆支时已被置为 `None`。退回以后 `run` 里没有 `vf_carry`，这一处改成传 `None`（§2.7）。

### 2.4 测试

新文件 `tests/dina/test_bdiag.py`，四条，不跑放电：

1. 圆：网格同 `build_em`（`R` 3–9 m 49 点，`Z` −6–6 m 97 点），限制器取 `[3.5, 8.5]×[−5, 5]` 的矩形，`ψ = −((R−6)² + Z²)`，`level=−1`，磁轴 (6, 0)。`surface_points` 的每个点到 (6, 0) 的距离与 1 差不到 1e-9；`theta_mean(R²)` 与 `36.5` 的相对差不到 1e-9；`nwall` 是 0。
2. 等极角，不是弧长：`ψ = −((R−6)² + (Z/2)²)`，`level=−1`（半轴 1、2）。`theta_mean(Z²)` 与同一组 `θ_j` 上的解析值 `mean_j (r_j sinθ_j)²`、`r_j = (cos²θ_j + sin²θ_j/4)^(−1/2)` 相对差不到 1e-9；与弧长加权的 `Z²` 平均差大于 1e-2。
3. `field_at`：`ψ = 0.3·Z + 0.7·R²/(2·5.88)`，返回 `(0.7/5.88, −0.3/5.88)`，绝对差不到 1e-12。
4. `run(..., bnd_motion=True, ip_schedule="circuit")` 抛 `ValueError`（S1u 方案 §2.5 第 5 条，移到这里）。

`958f767` 是 `55 passed`。放回以后：S1r 的三条、S1u 的四条、本文四条，预期 `66 passed`。退回以后：本文四条，预期 `59 passed`。有失败就停，不跑放电。

### 2.5 跑（放回状态下）

```bash
python -m cedes.dina --scenario $DINA_ROOT/machines/iter/15MA_40ka --end 11.5 --out runs/s0_15_bd --checkpoint 4.0 10.40 11.20
md5sum runs/s0_15_bd/history.csv
python -m cedes.dina --end 1.30 --ptoke0-eu 1.60 --ip-schedule upstream --bnd-motion --out runs/s1z_bd130 --checkpoint 1.21 1.30 | tee runs/s1z_bd130.log
```

第二条与 S1u 同一组参数，从 t = 0 起跑，不用 `--restart`，不用检查点续跑，不往 1.30 s 以后跑。`runs/s0_15_seed`、`runs/s1u_bm130`、`runs/s1q_vf130` 在就逐列对照，不在就跳过并写明。

### 2.6 判据

- **H1（15MA）**：`runs/s0_15_bd/history.csv` 的 md5 是 `8cc7c2482366783476a9fc72c319ff50`；有 `runs/s0_15_seed` 时 `csv_diff` 每列 `n_diff` 为 0。日志里 `^bd `、`^bm `、`^swvf` 计数为 0。
- **H2（在 S1u 那条轨迹上）**：23 行 `^bm t=` 与说明 S1u 一节逐字节相同；`swvf t=1.200`、`swvf t=1.202` 两行与说明逐字节相同，1.208–1.248 s 各 `swvf t=` 行的 `brad`、`bvert` 与说明「导体 `ΔI` 和打印出来的场」一节的表相同；有 `swvf drop t=1.250 n=24`；倒数第二行是 `break 1.30s  Ip=0.139 MA  Rmin=7.461 Rmax=8.364 Te0=1007 eV  z_cur=0.287 a=0.451 n=1 Vvs=0`，最后一行是 `wrote runs/s1z_bd130  t=1.30s  rows=651`。有 `runs/s1u_bm130/history.csv` 时每一列与本次相同。H2 不成立：打印不在量过的轨迹上，记下对不上的行，退回，不判号。
- **H3（行数）**：`^bd t=` 是 51 行（1.200–1.300 s）；`mode=free` 25 行（1.200–1.248 s），`mode=ellipse` 26 行，后者 `fth`、`fth256`、`fthin`、`D` 是 `nan`。
- **H4（自检）**：1.204–1.248 s 每一行 `bd` 的 `fJ` 按 `.6e` 写出与同一时刻 `bm` 行的 `MpI` 相同；`vf=1` 的行 `Bz_vf`、`BR_vf` 与同一时刻 `swvf` 行的 `bvert/5.88`、`−brad/5.88` 相对差不到 1e-8；`mode=free` 的行 `Rlo`、`Rhi` 与 history 的 `Rmin_m`、`Rmax_m` 差不到 `dR=0.125` m。H4 不成立：记下，不判号。
- **H5（判据，已知不过）**：1.200–1.300 s 每一行 history `eq_mode` 是 `free` 且 `a_m > 0.55`。按 S1u，第一行 `a_m ≤ 0.55` 是 1.248 s、`a_m=0.5461825899532826`，H5 不成立；只记，不据此改代码。
- **H6（定号）**：H1–H4 都成立时，按 §0.5 给两段各写「`Σδ>0`」「`Σδ<0`」或「定不了」，并排记下 §0.5 末的那几个数。

### 2.7 退回和保留

跑完不论结果都退回：

- 去掉 §2.1 的全部改动：S1r 的场处理、S1u 的 `psi_shift`、`boundary_tor_flux`、`rs0_m`、`phi_old`/`q_b`、`bm` 行，以及 S1r 的三条、S1u 的四条测试。`ptoke.py`、`circuit.py`、`machine.py`、`transport.py`、`dina_scenario.py`、`tests/dina/test_ip_schedule.py` 的 md5 回到 §1 的值。
- 留下：`cedes/dina/bdiag.py`（§2.2 原样）；`a_dina.py` 里 `bnd_motion: bool = False`、`--bnd-motion`、`ip_schedule != "upstream"` 时的 `ValueError`、`I_step0` 那一行、`bd` 打印（`vf_carry` 换成 `None`）、`main()` 把 `bnd_motion=args.bnd_motion` 传进 `run`；`tests/dina/test_bdiag.py`。退回后 `--bnd-motion` 只打 `bd` 行，不改轨迹，走的是 `958f767` 的轨迹（切换那一步减场），不是本文量的那条。

退回后再跑三条，确认留下的改动不起作用：

```bash
python -m cedes.dina --scenario $DINA_ROOT/machines/iter/15MA_40ka --end 11.5 --out runs/s0_15_bd2 --checkpoint 4.0 10.40 11.20
python -m cedes.dina --end 1.30 --ptoke0-eu 1.60 --ip-schedule upstream --out runs/s1z_off130 --checkpoint 1.21 1.30
python -m cedes.dina --end 1.30 --ptoke0-eu 1.60 --ip-schedule upstream --bnd-motion --out runs/s1z_on130 --checkpoint 1.21 1.30
```

- **R1**：`runs/s0_15_bd2/history.csv` md5 是 `8cc7c2482366783476a9fc72c319ff50`，日志 `^bd ` 计数 0。
- **R2**：`runs/s1z_off130/history.csv` 与 `runs/s1q_vf130/history.csv`（在时）每一列相同；日志 `^bd ` 计数 0。
- **R3**：`runs/s1z_on130/history.csv` 与 `runs/s1z_off130/history.csv` 每一列相同；日志 `^bd t=` 有行，`vf=0`。
- `git diff --stat 958f767 HEAD -- cedes tests tools` 只列 `cedes/dina/a_dina.py`、`cedes/dina/bdiag.py`、`tests/dina/test_bdiag.py`。

R1–R3 有一条不成立：再退掉 `a_dina.py` 和两个新文件，只把说明那一节提交。

### 2.8 说明里的一节

在说明末尾追加「## 衰减加 `ptor` 轨迹上的真空室电流、(5.88 m, 0) 处三路场和边界平均导体磁通（S1z）」：P0a 的「对」或「不对」；H1–H6、R1–R3 各自「对」或「不对」；51 行 `bd` 原样；一张表（`t`、`Ives`、`dIves`、六个场分量、`fth`、`fth256`、`fthin`、`fJ`、`D`、`δ_k = D_k − D_{k−1}`）；两段的 `Σδ`、`Σδ_256`、`Σδ_in`、`e_S`、判定，和 §0.5 末并排的数；按 §3 写明走哪一条。只追加，不改说明里已有的行。

## 3. 号之后的求解器改动（本片不写，只说会是什么）

两段的号各有三种结果（`>0`、`<0`、定不了）。改动只有一种形式，所以按组合写：

1. **两段都 `Σδ>0`。** D2 在两段都和失败同向。会跟着来的改动（另写一份方案）：只在 `--bnd-motion` 下（衰减加 `ptor` 的轨迹），等离子体那一行的外部磁通改用边界等极角平均：`circuit.py` 里 `A[n, :n]` 由 `M_p` 换成 `g_θ = 2π·mean_j G_c(xbound_j, ybound_j)`（每个外迭代按这次的边界重算，`bdiag.surface_points` 那一套），右端的 `ψ_p,old` 里 `M_p·I_old` 换成上一步末的 `g_θ,old·I_old`。导体那几行仍用 `M_p`。`_lp`（含 `li/2`）不换，`_paint` 不换，`ptor` 项照留。这是 S1v §0.4 说的「两半里的一半」：上游跟踪边界磁通，CEDES 跟踪电流加权的总磁通，只换外部这一半，这一行两种表述都不是。在题目不让重开 `_lp` 的前提下，号允许的只有这一半。判据仍是 1.200–1.300 s 每行 `free` 且 `a > 0.55`，15MA md5 不变。
2. **两段都 `Σδ<0`。** D2 在两段都和失败反向，改了只会往外推得更多。D2 关上，**没有**求解器改动。剖面形状、电阻项（S1y）和 D2 都关上以后，S1u 那条轨迹上没有读过的只剩 §4 第 1 条。下一片不回到已经关上的候选。
3. **一段 `>0`、一段 `<0`。** 第 1 条那个改动是一个表述，不能只在一段里用（按时间开关不是表述）。号只说明它在一段里帮忙、在另一段里添乱，说不出能不能留住 `a > 0.55`。会跟着来的仍是第 1 条那个改动，但它的结果号预言不了，要靠跑来判；做不做由下一片的方案定，本片只记下哪一段是哪个号，以及两段 `Σδ/L_p` 的大小。
4. **任何一段定不了。** 这一段按负结果记下：误差（`e_S`、两种面、两种角分辨率）盖过了 `Σδ`。49×97 网格上这已经是打印能给的最好结果，再加打印也定不了。定不了的那一段不引出改动；另一段若定了号，按第 1、2 条里对应那一段的读法记下，不单独改代码。

不论哪种结果：不在本片写第 1 条的改动；不放回衰减或 `ptor` 项；不换 `_lp`、`M_p`、`_paint`；不写扩散 `j(ρ)`。

## 4. 还没读的

1. `pulse_schedule` `test/177/1` 在 1.2–1.3 s 的 `pf_active%supply(k)%voltage%reference`、`coil(k)%current%reference`，和 `dat/volt.dat`、`dat/scr_data.dat` 是否相同。公开树里没有这份 IDS；本片不去取，不编它的数。
2. 把 `Σδ` 分成 S1v 的 A、B 两部分要用的量（§0.6）：各导体的 `⟨G_c⟩_θ − ⟨G_c⟩_J`，导体在磁轴处的场和磁轴位置。判号不需要，本片不打。
3. 上游运行时的极角点数 `M`（§0.3 第 1 条）。本片用 128、256 两种代替，差作为误差。

## 5. 不在这一片做

- 开 PR、合并；1.30 s 以后；15MA 传 `--bnd-motion`；15MA 的任何列。
- 留下衰减或 `ptor` 项；写 §3 第 1 条的改动；把 `M_p·I` 换成边界平均。
- 写扩散 `j(ρ)`；重开 β_p、电压通路、`gen()`、`_lp` 的 `li/2`、R 方向权重（S1w）、电阻项（S1x）。
- 把 1.200 s 的冻结延到后面的步；收未收敛的步；放回 eps ×1.5；加第二个 `ptoke1` 循环。
- 在求解器里打开 Picard 混合 0.5、圆盘均匀电流、混合前的 `dpsi`、`e_sep`；改椭圆支；换 `_lp`、`M_p`、`_paint`。
- 打 §4 第 2 条那些量；编 `test/177/1` 的数；C++/Fortran。

## 6. 完成的定义

本文这一片：

- 本文以一次提交加到 `cursor/iter-dina-py-338e`，作者 `cursor-agent <cursor-agent@local>`，只含 `docs/cedes-iter-py-75ma-ohmic-s1z-plan.md`；同一份文件写到 Project store 的 `docs/cedes-iter-py-75ma-ohmic-s1z-plan.md`。
- `git diff --stat 958f767 HEAD -- cedes tests tools` 没有输出。
- 不开 PR。

照本文实施的那一片：

- 一次提交只含 `cedes/dina/bdiag.py`、`cedes/dina/a_dina.py` 里 §2.7 留下的那几处、`tests/dina/test_bdiag.py`、说明末尾那一节（R1–R3 不成立时只含说明那一节）。
- `pytest tests/dina -q` 是 `59 passed`；`ptoke.py`、`circuit.py`、`machine.py`、`transport.py`、`dina_scenario.py`、`test_ip_schedule.py` 的 md5 与 §1 相同；15MA md5 `8cc7c2482366783476a9fc72c319ff50`；没有新的 `runs/` 进 git。
- 按 §2.6 H6 写明两段的号，按 §3 写明走哪一条。不写 §3 的改动。不开 PR。

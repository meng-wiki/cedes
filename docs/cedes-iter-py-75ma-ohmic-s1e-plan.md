---
cursor:
  subagentId: "bc-8d802a7c-391e-5b45-a0ec-d2ea0b95d4a5"
---

# CEDES ITER 纯 Python：7.5MA_30ka_ohmic 第九份方案（S1e：第四种杂质的电荷数）

对象：`meng-wiki/cedes` 分支 `cursor/iter-dina-py-338e`，基于 `1e6c201`。下文 CEDES 行号对 `1e6c201` 成立。上游只读：`iterorganization/DINA-IMAS` `release/3.4`（`91f28d3`），上游行号对这个提交成立。数字以 `docs/iter-dina-py-75ma-ohmic-s1/说明.md` 的「χ 用欧姆时间」一节为准（`runs/s1d_tauoh`），B、R 的定义用 `docs/cedes-iter-py-75ma-ohmic-plan.md` §4.4。

本文只是计划。本轮不改仿真代码、不跑放电、不开 PR。

## 约束（不变）

只写 Python。不写 C++/Fortran，不改 Fortran，不调用 libdina。不拟合电导，不加 ECCD，不改 `ech.dat`，不重调增益，不把线圈电流钉到 `scr_data`，VS3 不除以 4，不加无条件锁存，不给 zhib 加上下限，不放宽门槛，不改 R12 的定义（`tau_e` 仍是 W/P_oh）。`update_zhib`、`tau_conductive`、`edge_conduction_power`、χ 的分母不改。15MA 0–11.5 s 原有各列保持逐位相同。不进 4–10 s。不合并，不开 PR。

## 0. 结论

1. **半径跳变不是本片的改动对象。** a 从 1.90 s 的 0.306 m 到 2.00 s 的 2.126 m，起点是 KMC 时间第一次超过 `tcont2` = 1.9 s 的那一步。上游在这一刻把线圈反馈从电流控制换成形状控制。这时等离子体已经在外侧限制器上贴了 0.7 s，形状环一接入就看到 Rmax − g3 ≈ +0.66 m。它的反应是上游控制器该做的事（§0.1）。`tau_oh` 的 37 倍是 `teoh` 公式对 a、Ip、R、κ 这一跳的忠实响应（§0.2）。真正不对的是 1.21–1.90 s 等离子体贴在外壁、a ≈ 0.30 m 这个前置状态。它的起点在 1.202–1.212 s，我指不出 CEDES 在这里和哪一行上游不符（§0.3），本片不碰。
2. **按要求改选下一个失败、且 CEDES 和上游不符的门槛：R12。** 上游第四种杂质的电荷数从 `gamma_z4.dat` 第二行读入（`nz_imp4`），ohmic 文件写的是 **2**（氦）。CEDES 把它写死成 **10**（氖）。这一处同时进 Zeff、n_e 和线辐射，正是 R12 比值卡在 0.17 的原因（§0.4）。15MA 的文件写的是 10，所以 15MA 走同一行代码时逐位不变。
3. **实现片只改一处：`quasineutral` 第四种杂质的电荷数改成从场景读，ohmic 是 2，15MA 是 10。** 然后做 15MA 回归，ohmic 重跑到 4.0 s，B、R 全部重填。

### 0.1 半径跳变的时刻就是形状控制接入的时刻

- 上游：`control_data2.dat`（ohmic）写 `tcont2` = 1.9 s、`dtcont2` = 0.3 s（CEDES 从 `codeparam_kmc.xml` 读同一对值，见 `cedes-iter-py-75ma-ohmic-plan.md` §1.1）。`src/controllers/kmc/t15_2.c:3250` 是 `Times > tcont2`；成立时 `:3282` 输出 `Limcontr × sat((Times − tcont2)/dtcont2)`，不成立时 `:3290` 输出 `Currcontr / ntur`。接入之后电流控制的输出整个被换掉，没有混合。
- CEDES：`cedes/dina/kmc.py:159` `u_lim = u if t > self.tcont2_s`，`:163-171` 在 `t ≤ tcont2` 时 `fb = y_curr`，之后 `fb = w_lim·y_lim`，`w_lim = clip((t − tcont2)/dtcont2)`。和上游一致。`a_dina.py:744` 调用 `drive(t, dt, …)`，`kmc.step` 拿到的是 `t + dt`。
- 说明 G7 那 11 行：1.90 s 的 a = 0.306 m、Rmin = 7.750 m、Rmax = 8.363 m（外侧限制器在 R ≈ 8.363 m）。记在 1.90 s 的那一步，KMC 时间是 1.9000000000000006 s，判据已经成立，但 `w_lim` 只有 2×10⁻¹⁵，电流反馈却已经整个换掉。记在 1.91 s 的那一步，KMC 时间 1.91 s，`w_lim` = 0.033，Rmin 第一次动（7.750 → 7.465 m）。之后每步 Rmin 往里走：1.92 s 6.952、1.93 s 6.025、1.94 s 4.706、1.95 s 4.263 m，Rmax 一直在 8.36 m。g3 = 7.705 m、g6 = 4.105 m（`dat/g3.dat`、`dat/g6.dat` 0–3 s 不变）。1.90 s 的 Rmax − g3 = 8.363 − 7.705 = 0.658 m。
- Ip 的跳变（R3 的 0.2462 MA，1.930 → 1.940 s）是同一跳的磁通守恒：a 从 0.3 m 长到 2.1 m，Lp 掉到约三分之一，Ip 从 0.27 MA 升到 0.88 MA。R1、R4（1.93 s 的 |z_cur| 0.3385 m）、R5 的大部分也集中在这十步。

上游的接入时刻、接入方式都照上游做了，接入后控制器把等离子体从外壁拉向 g3/g6 是它该做的事。所以本片不对这一跳下手。

### 0.2 `tau_oh` 的 37 倍：读法要错开一行

`history.csv` 的 `tau_oh` 是这一步开头用进入这一步的状态算的（`a_dina.py:609` 取 `R0, a0, kappa = geo.R_geo, geo.a, geo.kappa`，`:657` 算 `tau_oh_step`），而同一行的 a、Ip 是这一步结束后的值。所以第 k 行的 `tau_oh` 对应第 k−1 行的几何。

说明里的数字都对，但「记在 1.93 s 的那一步 2.81 倍，a 从 0.706 m 到 1.170 m」这一句把同一行的 a 变化配给了它，差了一行。驱动 1.93 s 这 2.81 倍的，是 1.91 → 1.92 s 的变化：a 从 0.449 m 到 0.706 m，Ip 从 0.266 MA 到 0.338 MA。

用说明 G7 的数字核对。非饱和时 `teoh` ∝ κ·R·a³·n̄/Ip（`dop_imp_new.f:581-582`，γ = n̄πa²/Ip）。取 R = (Rmin+Rmax)/2，不含 n̄ 和饱和项，几何因子 F = (κRa³/Ip) 的比值：

| 行 | 实际 `tau_oh` 比 | F，错开一行 | F，同一行 |
| --- | --- | --- | --- |
| 1.92 | 2.545 | 2.575 | 2.942 |
| 1.93 | 2.814 | 2.942 | 3.029 |
| 1.94 | 2.595 | 3.029 | 2.391 |
| 1.95 | 1.763 | 2.391 | 1.254 |
| 1.96 | 1.101 | 1.254 | 1.051 |

错开一行时，实际比值每一行都小于 F（0.99、0.96、0.86、0.74、0.88）。饱和项 1/(1 + 0.64·Bt·κ²·γ²) 随 a 增大只会往下压，方向对。同一行配对在 1.94 s 给出 2.391 < 2.595，要解释它就得让 n̄ 在这一步升 9%，没有依据。1.91 → 2.00 s 的连乘是 37.02。结论：37 倍就是 `teoh` 跟着 a 从 0.31 m 到 2.1 m 走的，公式和上游同一行，不改。§1 的 P3 在 nkuai 上用 `R_geo` 再打一次这张表。

### 0.3 前置状态的来源（交给下一份方案）

说明里已有的读数：1.200 s 椭圆支接受的 `found` 是 Rmin = 4.098 m、Rmax = 6.907 m、a = 1.405 m，贴内壁，和 g6 = 4.105 m 一致。1.202 s 自由边界 a = 2.115 m、Rmin = 4.103 m。1.204–1.210 s 四步内 a 缩到 0.446 m，贴到外侧限制器（`lim_R` 8.3628 m），Ip 从 0.170 MA 掉到 0.069 MA。1.214–1.50 s 椭圆支把几何冻在 a = 0.30 m（`a_dina.py:746` 的 `a <= 0.55 and t < 1.5`，上游没有对应：`n_matlab_kav.f:642-645` 置 `key_equil = 0` 之后不回 `ptoke0`）。1.51–1.90 s 自由边界只有电流控制，保持原样。

1.204–1.210 s 往外跑这一段，我在上游找不到 CEDES 不一致的那一行。上游在 1.9 s 以前不控制 g3/g6，也没有公开的 Rmin/Rmax 轨迹可以对照。回到椭圆支那一处有上游行号，但修它就是锁存，本片不做。本片的改动会改变 1.1–1.9 s 的 Zeff、电阻和辐射，等离子体是否仍然在 1.21 s 贴外壁照实记（§4 的 G7），不作预测。

### 0.4 R12：上游第四种杂质是氦，CEDES 当成了氖

上游：

- `src/scenario/params_dat.f:348` `read (49,*)n_t_c11,nz_imp4_c11`：`gamma_z4.dat` 第二行是「点数、电荷数」。`eni_imp_H.f:1747` `nz_imp4=nz_imp4_c11`，经 `common /vic_imp4/coef_imp4,nz_imp4`（`eni_imp_H.f:86`）共享。
- `eni_imp_H.f:269, 271`：`zrad(nz_imp4,2,…)`、`zrad(nz_imp4,3,…)` 给 ⟨Z⟩、⟨Z²⟩；`:284` `p_imp4=pne1*coef_imp4`；`:286-290` 用它们算 `pne` 和 `zeff`；`:350-351` `zrad(nz_imp4,1,…)` 给线辐射 `q_imp5`。`dop_imp_new.f:808` 的 `nz_imp4=10` 是注释掉的，`:823` 用的是读进来的 `nz_imp4`。
- 同一机制读另外三种：`params_dat.f:295`（`gamma_z2`，`nz_imp2`）、`:331`（`gamma_z1`，`nz_imp1`）、`:340`（`gamma_z3`，`nz_imp3`）。
- 文件第二行（`91f28d3`）：

| 文件 | 15MA_40ka | 7.5MA_30ka_ohmic |
| --- | --- | --- |
| `gamma_z1.dat` | 9 4 | 7 4 |
| `gamma_z2.dat` | 8 74 | 7 74 |
| `gamma_z3.dat` | 6 18 | 6 18 |
| `gamma_z4.dat` | 8 **10** | 8 **2** |

ohmic 的 `gamma_z4.dat` 表头文字仍写 `Z_Ne`，但上游读的是数，不是表头文字。`7.5MA_30ka_heat` 也是 2，`7.5MA_30kA_He10p` 写的是 `Z_He` 和 2。份额 0.1 全程不变（相对 n_D + n_T）。

CEDES：`cedes/dina/transport.py:73` 写死 `("Ne", 10, fractions.get("Ne", 0.0), False)`，读 `sp10.dat`。`a_dina.py:69` 把 `gamma_z4` 映射到 `"Ne"`。`dina_scenario.py:314-321` 只读时间和份额，不读电荷数。其余三种写死的 4、74、18 和两个场景的文件都一致。

静态估算（本机，只用 `cedes/transport/atomic.py` 和上游 `machines/imp/sp*.dat`，不改代码、不跑放电）：T_e = 25 + (T_e0 − 25)(1 − ρ²)，燃料形状 1 − 0.5ρ²，n_D = 2×10¹⁸ m⁻³，份额照文件，公式同 `quasineutral` 和 `line_power_density`：

| t | Be | 第四种 Z | 体平均 Zeff | 线辐射体平均（W/m³） | 其中第四种 |
| --- | --- | --- | --- | --- | --- |
| 2.0 s（T_e0 3225） | 0.1 | 10 | 5.12 | 1.13×10³ | 1.1×10³ |
| 2.0 s | 0.1 | 2 | 1.88 | 24.4 | 3 |
| 3.0 s（T_e0 1908） | 0.1 | 10 | 5.01 | 1.63×10³ | 1.6×10³ |
| 3.0 s | 0.1 | 2 | 1.88 | 25.7 | 2.5 |
| 4.0 s（T_e0 1827） | 0.4 | 10 | 4.67 | 4.08×10³ | 3.7×10³ |
| 4.0 s | 0.4 | 2 | 2.79 | 231 | 7.5 |

Z = 10 那三行的 Zeff 和说明报告项里的 5.08、5.03、4.63 对得上，说明静态模型抓住了 CEDES 的 Zeff。4.0 s 的线辐射里氖占 91%。换成氦，同一剖面上线辐射降到 0.057 倍，Zeff 从 4.67 降到 2.79。

为什么这一处能把 R12 的比值推进 0.7–1.3：按定义 `tau_cond` = W/(P_cond + 0.01)，所以

τ_E/τ_oh = (W/P_oh)/τ_oh = (`tau_cond`/`tau_oh`) × (P_cond/P_oh)。

4.0 s 的数：0.987 × 0.1722 = 0.170，等于 G6。zhib 递推已经把 `tau_cond/tau_oh` 收在 0.99 附近（G5：2.0、3.0、4.0 s 是 1.060、0.988、0.987），所以比值由 P_cond/P_oh 决定。它小，是因为 P_rad/P_oh = 0.884。P_cond/P_oh ≈ 1 − P_rad/P_oh − (dW/dt)/P_oh。4.0 s 的 dW/dt ≈ P_oh − P_cond − P_rad = −0.18 MW（−0.057 P_oh）。

换成氦：P_rad 约 0.057 × 2.753 MW ≈ 0.16 MW。P_oh 随 Zeff 降，约 3.113 × 2.79/4.67 ≈ 1.86 MW（还没算 T_e 升高，实际会更低）。P_rad/P_oh ≈ 0.08–0.10。dW/dt 项取 ±0.1，比值约 0.99 × (0.80–1.02) = **0.79–1.01**，在 0.7–1.3 内。这是静态估算，不是保证。§1 的 P1 先在真实的 4.0 s 剖面上复算一次，不过就停。

这一处不是 χ 的改动，也不碰 `update_zhib`、`tau_conductive`、χ 的分母。

## 1. 第 0 步：只读核对，不改代码、不跑放电

在 nkuai 上，`1e6c201` 的工作区里，读已有的 `runs/s1d_tauoh`。

```bash
python - <<'EOF'
import pickle, numpy as np
from cedes.dina import a_dina
from cedes.dina.transport import shell_dV, quasineutral
from cedes.io.adapters.dina_scenario import load_scenario
b = pickle.load(open("runs/s1d_tauoh/checkpoint_4.00.pkl", "rb"))
sc = load_scenario(a_dina.SCENARIO)
g, rho, te = b["geo"], b["rho"], b["te"]
R, a, k = g.R_geo, max(g.a, 0.05), max(g.kappa, 0.8)
dV = shell_dV(R, k, a, rho)
frac = a_dina._fractions(sc, b["t"], b["Ip"])
def prad(ch):
    q_brem = 5.35e-37*ch.zeff*ch.ne**2*np.sqrt(np.maximum(te, 1.0)/1.0e3)
    q = q_brem + ch.q_line
    return float(np.sum(0.5*(q[:-1]+q[1:])*dV)), float(np.sum(0.5*(ch.zeff[:-1]+ch.zeff[1:])*dV)/np.sum(dV))
ch10 = quasineutral(b["nD"], b["nT"], b["nHe"], te, frac, a_dina.IMPURITY)
f4 = frac["Ne"]
ch2 = quasineutral(b["nD"], b["nT"], b["nHe"] + f4*np.maximum(b["nD"]+b["nT"], 0.0), te,
                   {**frac, "Ne": 0.0}, a_dina.IMPURITY)
p10, z10 = prad(ch10); p2, z2 = prad(ch2)
import csv
P_oh = float([r for r in csv.DictReader(open("runs/s1d_tauoh/history.csv")) if abs(float(r["t_s"]) - b["t"]) < 1e-9][0]["P_oh"])
print("P1 t", b["t"], "f4", f4, "P_rad_z10", p10, "zeff_z10", z10)
print("P1 P_rad_z2", p2, "zeff_z2", z2, "ratio", p2/p10)
print("P1 static P_rad/P_oh", p2/(P_oh*z2/z10))
EOF
python - <<'EOF'
import csv, math
rows = [r for r in csv.DictReader(open("runs/s1d_tauoh/history.csv")) if 1.885 < float(r["t_s"]) < 2.005]
def F(r):
    R = float(r["R_geo"]) if "R_geo" in r else 0.5*(float(r["Rmin_m"])+float(r["Rmax_m"]))
    return float(r["kappa"])*R*float(r["a_m"])**3/float(r["Ip_A"])
for i in range(2, len(rows)):
    act = float(rows[i]["tau_oh"])/float(rows[i-1]["tau_oh"])
    print("P3", rows[i]["t_s"], "actual", act, "lag", F(rows[i-1])/F(rows[i-2]), "same", F(rows[i])/F(rows[i-1]))
a = [(float(r["t_s"]), float(r["a_m"])) for r in csv.DictReader(open("runs/s1d_tauoh/history.csv")) if 1.515 < float(r["t_s"]) < 1.925]
first = next((t for (t0, a0), (t, a1) in zip(a, a[1:]) if abs(a1 - a0) > 0.02), None)
print("P2 a_range_1.52_1.90", min(x for t, x in a if t < 1.905), max(x for t, x in a if t < 1.905), "first_jump", first)
EOF
```

`quasineutral` 里 He 那一行（`is_he`）的 n_k 是 `n_he`，读 `sp2.dat`，ne、Zeff、n_i、`q_line` 的加法和非 He 行相同，只差 `n_i` 不重复计数的写法（两条路都加一次），所以把 0.1·(n_D+n_T) 加进 `nHe`、把 `frac["Ne"]` 置 0，就是「第四种杂质 Z = 2」，只差加法顺序带来的几个 ulp。`P_oh` 取 history 里和检查点同一 `t_s`（3.999999999999958）那一行。`static P_rad/P_oh` 把 P_oh 按 Zeff 比例缩小，不算 T_e 升高，偏保守。测试和脚本都要 `DINA_ROOT` 下的 `machines/imp/sp2.dat`、`sp10.dat`。

预测（逐条写「对」或「不对」，原样贴进说明新一节）：

- **P1**：`P_rad_z10` 等于说明「χ 用欧姆时间」里 4.0 s 检查点打出的 2753445.572749839 W（相对误差 ≤ 1e-12），`zeff_z10` 在 4.5–4.8。`ratio` ≤ 0.15，`zeff_z2` 在 2.5–3.1。`static P_rad/P_oh` ≤ 0.25。
- **P2**（报告，不阻断）：1.52–1.90 s 的 a 都在 0.29–0.32 m，`first_jump` 是 1.91 s（KMC 时间第一次 > `tcont2` 的那一步）。
- **P3**（报告，不阻断）：1.92–1.96 s 每一行 `actual` ≤ `lag`，且 1.94 s 的 `actual` > `same`。用 `R_geo` 列时数值会和 §0.2 那张表差百分之几，以打印为准。

判定：

- P1 的 `P_rad_z10` 对不上：停，不改代码。写出两个数，查脚本和说明那一段的差别。
- P1 的 `static P_rad/P_oh` > 0.25：停，不改代码。这一处推不进 0.7–1.3，§0.4 的前提不成立，写出打印，R12 留下。
- P2、P3 不阻断。和 §0.1、§0.2 对不上的，照实写进说明，§0 的解释以打印为准。

## 2. 改动：第四种杂质的电荷数从场景读

### 2.1 `cedes/io/adapters/dina_scenario.py`

- `DinaScenario` 加字段 `z_imp4: int = 10`。
- `load_scenario` 读 `gamma_z4.dat` 时，另取第二行的第二个数作 `z_imp4 = int(round(...))`，和 `params_dat.f:348` 同一位置。文件不在时保持 10（这时份额本来就是 0）。
- 同一处读 `gamma_z1.dat`、`gamma_z2.dat`、`gamma_z3.dat` 第二行的第二个数，和写死的 4、74、18 比，不等就抛 `ValueError`。只做检查，不改行为。`gamma_z.dat` 的第二行只有点数和 4，同样检查 4。

### 2.2 `cedes/dina/transport.py`

`quasineutral(n_d, n_t, n_he, te, fractions, imp_dir, z4: int = 10)`。只改 `:73` 那一行：

```python
        ("Ne" if z4 == 10 else f"Z{z4}", int(z4), fractions.get("Ne", 0.0), False),
```

文件名仍是 `f"{imp_dir}/sp{znum}.dat"`，`znum` 必须是 `int`，不能让 `10.0` 变成 `sp10.0.dat`。`fractions` 的键仍是 `"Ne"`（来自 `a_dina._fractions`，`:69`），不改键名。`n_imp`、`z_mean` 的键没有读者。其它行、加法顺序、He 那一行都不动。15MA 的 `z4` = 10，行的内容和顺序与原来逐字节相同。

### 2.3 `cedes/dina/a_dina.py`

`:616`、`:645`、`:702` 三处 `quasineutral(...)` 加 `z4=sc.z_imp4`。别的不动：`_fractions`、热导、χ 的分母、`update_zhib`、`tau_conductive`、`energy_step`、击穿支、椭圆支和 z_cur 补算、VS、电路、增益、`ech`、电导都不改。history 和检查点不加列、不加键。不加命令行开关。`cedes/transport/composition.py`、`sources.py` 不在 DINA 路径上，不改。

### 2.4 测试

- `tests/dina/test_scenario_params.py` 已有的两个场景读取里各加一条断言：ohmic `z_imp4 == 2`，15MA `z_imp4 == 10`。
- 新文件 `tests/dina/test_imp4_charge.py`，三项：
  - (a) T_e = 10 keV 平剖面，只有燃料和第四种 0.1，`z4=2`：Zeff = (1 + 0.1·4)/(1 + 0.1·2) = 1.16667，相对误差 ≤ 1e-3（氦在 10 keV 全电离）。
  - (b) 同一输入，`z4=10` 的 `ne`、`zeff`、`q_line` 和不传 `z4` 时逐位相同。
  - (c) 传 `z4=10.0`（浮点）时读的是 `sp10.dat`，和 (b) 逐位相同。
- `DINA_ROOT` 指向只读场景树，`pytest tests/dina -q` 44 项全绿（41 + 3）。有不过的就停，不跑放电。

## 3. 15MA 回归

```bash
python -m cedes.dina --scenario $DINA_ROOT/machines/iter/15MA_40ka --end 11.5 --out runs/s0_15_z4 --checkpoint 4.0 10.40 11.20
python tools/csv_diff.py runs/s0_15_tauoh/history.csv runs/s0_15_z4/history.csv --key t_s --exact --strict-columns
```

必须：退出码 0，2551 行，表头相同，每一列最大绝对差 0（nan 对 nan 算相等）。`summary.json` 的 `zhib_final` 仍是 0.45。15MA 的 `gamma_z4.dat` 写 10，这一处在 15MA 里走的是同一行、同一个文件。任何一条不成立就停，写出第一处有差的行和列。墙钟约 165 s。

## 4. 重跑 ohmic 到 4.0 s

```bash
python -m cedes.dina --end 4.0 --out runs/s1e_z4 --checkpoint 1.30 2.20 4.0
python tools/csv_diff.py runs/s1d_tauoh/history.csv runs/s1e_z4/history.csv --key t_s --exact --strict-columns --tmax 1.099
python tools/ramp_compare.py runs/s1e_z4/history.csv --xmax 4 --svg docs/iter-dina-py-75ma-ohmic-s1/75ma-ohmic-s1.svg
python tools/vacuum_rail_audit.py runs/s1e_z4/history.csv --t1 1.1
```

4.0 s 检查点用 §1 第一段脚本的 `ch10` 那一支（`quasineutral` 已经读 `sc.z_imp4`，传 `z4=sc.z_imp4`），换成 `runs/s1e_z4/checkpoint_4.00.pkl`，另打 W、`chi_e_max`、P_cond_e、P_cond_i、Te_edge（脚本同 S1d 方案 §4.2）。

### 4.1 预测（逐条写「对」或「不对」）

- **G1**：t ≤ 1.098 s（真空段）每一行每一列和 `runs/s1d_tauoh` 相同。等离子体从 1.098 s 放进来，之后 `quasineutral` 每步都用 Z = 2，所以只比到真空段。
- **G2**：`zeff_mean` 在 2.0、3.0 s 落在 1.6–2.2，4.0 s 落在 2.4–3.2（§0.4 静态估算 1.88、1.88、2.79，剖面会变，给 ±0.3 余量）。另报 1.2、1.3 s 的值。
- **G3**：4.0 s 检查点的 P_rad/P_oh ≤ 0.25（原来 0.884）。
- **G4**（R12 的比值）：4.0 s `tau_e/tau_oh` 在 0.7–1.3。这是预测，不由构造保证。不对就写出 `tau_cond/tau_oh`、P_cond/P_oh、P_rad/P_oh、dW/dt/P_oh 四个数，按 §0.4 的恒等式拆开。
- **G5**（R12 的 zhib 一项）：1.31–4.0 s 每一行 zhib 在 0.02–50。不对就写出越界的第一行、最大值和最小值及时刻、回到界内的时刻。
- **G6**（报告）：2.0、3.0、4.0 s 的 `tau_cond/tau_oh`、P_cond/P_oh、P_oh，和 `runs/s1d_tauoh` 的 1.060/1.025/5.33×10⁵ W、0.988/0.209/2.09×10⁶ W、0.987/0.172/3.11×10⁶ W 并列。
- **G7**（报告）：1.20–1.22 s 每一步、1.25–1.90 s 每 0.05 s、1.88–2.00 s 每一步的 `t_s,eq_mode,Ip_A,a_m,Rmin_m,Rmax_m,lim_R,lim_Z,tau_oh,zeff_mean`。写出等离子体是否仍在 1.21 s 前后贴到外侧限制器，`tcont2` 之后 a 的跳变是否还在、最大单步 `tau_oh` 因子多少、落在哪一行（按 §0.2 错开一行读）。
- **G8**（报告）：B1、B2、B3 的数和 `runs/s1d_tauoh` 并列。击穿段 Zeff 和电阻都会降，1.2 s、1.3 s 的 Ip 预期升高，不作判定以外的预测。

### 4.2 停止条件

- `pytest` 有不过：停，不跑放电。
- §3 任何一条不成立：停。
- G1 不对：停，改动碰到了真空段，查改动。
- 任何一步抛异常（`left the vessel`、外迭代不收敛、`non-finite circuit state`）：停。写出 t、异常文字、最后三行的 `t_s,eq_mode,Ip_A,Te0_eV,zeff_mean,zhib,tau_e,tau_oh,tau_cond,P_cond,P_oh,a_m,Rmin_m,Rmax_m,z_cur,dzdt`。不改电荷数以外的任何东西，不换回 10，不给 zhib 加上下限，不改递推。本片记「完成：停在 t = …」。
- 跑到 4.0 s：B1–B4、R1–R14 的数字和时段照 `cedes-iter-py-75ma-ohmic-plan.md` §4.4 全部重填，一个都不改。G4 不对也照样填表。有不过的就记「完成，未通过」，不进 4–10 s。

### 4.3 报告项（不作门槛）

- 1.30–1.45 s 每一行，以及 2.0、2.16、3.0、4.0 s 的 `t_s,zhib,tau_e,tau_oh,tau_cond,P_cond,P_oh,Te0_eV,Ip_A,zeff_mean`，和 `runs/s1d_tauoh` 同一时刻的 zhib、`zeff_mean` 并列。
- 说明原有的报告项（场零点、E_loop、Te、Zeff、P_oh、P_ech、g1/g2 偏差、十一路线圈偏差、raw/ff/excess），能算的照算。0–1.1 s 的 V1、V2a–V2e 照抄（G1 保证真空段相同）。
- §1 的 P1、P2、P3 打印原样贴上。
- 交接一句，原样写进说明：「上游 `equil`（t ≤ `tt_kavin`）里 `gamma_z_read`、`gamma_z2_read`、`gamma_z3_read`、`gamma_z4_read` 是注释掉的（`n_matlab_kav.f:331-334`），击穿段的杂质份额是否和 CEDES 一样按文件走没有核对；本片只改电荷数。」

## 5. 完成的定义

- `pytest tests/dina -q` 44 项全绿；15MA 0–11.5 s 每一列 0 差；ohmic G1 成立。
- `runs/s1e_z4` 跑到 4.0 s，或按 §4.2 停下并写出原因。
- `docs/iter-dina-py-75ma-ohmic-s1/说明.md` 末尾追加一节「第四种杂质用文件的电荷数」：§0.1 的跳变时刻和上游行号，§0.2 的错开一行读法（更正「记在 1.93 s 的那一步」那一句的配对，原文不删，在新一节里写明），§0.4 的上游行号和静态估算表，§1 的 P1–P3，§3 的回归，G1–G8，§4.2 的结局，§4.3 的报告项和 B/R 表。原有各节不删不改。跑到 4.0 s 才重画图。
- 只提交 `cedes/io/adapters/dina_scenario.py`、`cedes/dina/transport.py`、`cedes/dina/a_dina.py`、两个测试文件、说明和图，到 `cursor/iter-dina-py-338e`。不开 PR，不合并。

## 6. 不在这一片做，留给下一份方案

- **1.204–1.210 s 等离子体从内壁跑到外侧限制器**（§0.3）。先看 G7：电荷数改对之后这一段是否还在。还在的话，下一份方案从 1.200 s 椭圆支接受 `found` 时 `geo.j` 仍是 R = 5.88 m、a = 0.5 m 的旧圆（`a_dina.py:753-764`），以及 1.202 s 第一次自由边界的初值查起。
- **1.214–1.50 s 回到椭圆支**（B4）。上游 `n_matlab_kav.f:642-645` 之后不回 `ptoke0`。修它要锁存，必须先说明 15MA 是否同样受影响并加门控。
- **击穿段的杂质份额**（§4.3 的交接）。
- **`tau_ohmic_neo` 的密度**：上游 `gamma` 用 `pcch`（`dop_imp_new.f:170` 的 `/ge8/`），CEDES 用体平均 `ne_bar_go`。电荷数改了以后 n_e 会降，这一处的影响会变，仍不和本片放在一起改。
- **`wen2` 的离子密度**：上游 `PNE`（`dop_imp_new.f:335-336`），CEDES `ni`。
- B2、R1、R3、R4、R5、R11：看 G7、G8 之后再定。
- 4–10 s 不开始。

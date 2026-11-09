---
cursor:
  subagentId: "bc-3bd19f50-873f-5a35-a143-b5be619519a2"
---

# CEDES ITER 纯 Python：7.5MA_30ka_ohmic 第十四份方案（S1j：1.200–1.210 s 只读表）

对象：`meng-wiki/cedes` 分支 `cursor/iter-dina-py-338e`，基于 `f40da50`（`f40da507e6a6a328a631551c8fdc75e3760349db`）。下文 CEDES 行号对 `f40da50` 成立。数字以 `docs/iter-dina-py-75ma-ohmic-s1/说明.md` 的「1.200 s 第一次自由边界从 `ptoke0` 的 ψ 起步（S1i）」一节为准（`runs/s1i_seed`），对照轮是同文件 S1h 一节的 `runs/s1h_ip`。S1i 方案原文不删不改。

本文只是计划。本轮不改仿真代码、不跑放电、不开 PR。

## 约束

实现这一片也只读：不改 `cedes/`、`tests/`、`tools/`，不跑放电（包括不从检查点续跑），不重画图。只读三个已有文件：`runs/s1i_seed/history.csv`、`runs/s1h_ip/history.csv`、`runs/s1i_seed/checkpoint_1.30.pkl`。不找上游行，不调 libdina，不改 Fortran。不选代码改动，不进 4–10 s。不合并，不开 PR。

## 0. 结论

### 0.1 核对说明

S1i 一节和交接一致：G2 是 +0.334 m（7.677076 → 8.010616 m），`runs/s1h_ip` 是 +0.186 m；Ip 是 101000 → 88379.035 → 58575.007 A（1.202、1.204、1.206 s）；1.25 s a = 0.300156 m、Rmin = 7.771745 m，1.50 s a = 0.300475 m、Rmin = 7.761888 m；15MA 逐位相同；跑到 4.0 s。交接一句：这段运动是自由边界步本身在宽松容差下的行为，下一片只做只读表。

S1i 方案 §5 列了两处已知不同、都没碰：

1. 圆盘电流形状：上游 `ptoke0` 在半径 `eu` 的圆盘里铺均匀电流（`neqm.f:53, 72-73`），CEDES 铺抛物型（`a_dina.py:581, 800`）。
2. 外迭代容差：k ≥ 10 后每次 eps × 1.5（`a_dina.py:123-124`），收敛判据是 `dpsi < eps and dI < eps`（`:150-151, 156`）。

这一片把这两处能从已有文件里读出来的东西排成表，并写清楚读不出来的是什么。

### 0.2 三个文件里有什么、没有什么

- **history 没有外迭代的列。** `_row`（`a_dina.py:230` 起）写出的列里没有 `n_outer`、`dpsi`、`dI`、`li`、`eps`。`n_outer` 和 `resid` 只进 `z_state["n"]`、`z_state["resid"]`（`:842-843`），不进行。
- **`resid` 不是收敛判据。** `resid` 是电路方程的通量残差（`flux_residual`，`:131-136`、`:140-145`），说明里「通量残差最大 1.042×10⁻¹⁵」就是它。外迭代停在 `dpsi < eps and dI < eps`（`:156`），`dpsi` 是相邻两次 Picard 的 `psi_pl` 逐点相对变化（`:149-150`），`dI` 是相邻两次线圈电流的相对变化（`:151`）。这两个数在任何文件里都没有。
- **检查点只在 1.30、2.20、4.0 s。** `checkpoint_1.30.pkl` 的 `z_state` 是 1.298→1.300 s 那一步的，椭圆支，`n` 记 1、`resid` 记 0（`:813-817`）。1.200–1.210 s 前后没有检查点。
- **log 只在整 0.5 s（击穿段）、整 1 s 和 `t_2d` 打 `n=`**（`:891-898`）。1.200–1.210 s 不在这些时刻。
- **`runs/s1h_ip` 有三步的 n。** 说明 S1h 一节（`说明.md:2033`）记了 1.200、1.202、1.204 s 外迭代 43、38、40 次。`runs/s1i_seed` 在 1.200 s 以后的步与它不同（F0 只保证 t ≤ 1.199 s 相同），这三个数不能搬过来。`runs/s1i_seed` 只有全程的 `n_outer_max` = 43、`n_outer_median` = 18.0。

所以「容差对实际达到的残差」这件事，`runs/s1h_ip` 能比三步，`runs/s1i_seed` 只能给上界。表里照这样写，不编数。

### 0.3 圆盘形状在 CEDES 里进了哪三处

`t < t_2d`（`tt_kavin` = 1.3 s，`a_dina.py:436, 644-646`）是击穿段。这一段 `enc` 只按 Ip 缩放（`:837-840`），`diffuse_current` 只在 equil2 支（`:718`）。所以 1.098–1.300 s 的 `enc` 一直是 `parabolic_ienc` 的形状（`:215`），`jprof = j_of_ienc(...)`（`:747`）就是 j ∝ (1 − ρ²)，`li = internal_inductance(...)`（`:745`）是常数。圆盘形状于是进了三处：

1. 1.098 s 放入和 1.100–1.198 s 椭圆支铺的 `jg`（`:581, 800`），S1i 起它解出的 `trial` 是 1.200 s 的初值（`:804-807`）。
2. 1.200–1.210 s `equil_step` 的 `j_of_rho`（`:835` 传入的 `jprof`），`picard_update` 在通量面上铺它（`ptoke.py:378-397, 460`）。
3. 电路里的 `lp = _lp(geo.R_geo, geo.a, li)`（`:125, 790`），用的是这个 li，不是 0.5。说明里的 `Lp_li05` 是离线按 li = 0.5 算的，不是电路用的值。

§5 点名的只是第 1 处。三处用的是同一个 `jprof`，history 分不开，表里写明。两轮的 j 形状和 li 相同，两轮之差只来自 1.200 s 的起步 ψ。

在 31 点 ρ 网格上（`transport.py:24, 27-28`），按 `internal_inductance` 的式子，抛物型 li = 0.916482，均匀 li = 0.500556（解析值 0.5）。j(0)/⟨j⟩ 抛物型是 1.99777，均匀是 1。表里上游一侧取 li = 0.5。

## 1. 第 0 步：只读核对

在 nkuai 上，本方案提交的工作区（父提交 `f40da50`），读已有的 `runs/`。

```bash
git rev-parse HEAD HEAD~1
git diff --stat f40da50 HEAD -- cedes tests tools
ls -l runs/s1h_ip/history.csv runs/s1i_seed/history.csv runs/s1i_seed/checkpoint_1.30.pkl
```

预测（逐条写「对」或「不对」，打印原样贴进说明新一节）：

- **P0a**：`HEAD~1` 是 `f40da507e6a6a328a631551c8fdc75e3760349db`。`git diff --stat` 没有输出。
- **P0b**：三个文件都在。

任何一条不对就停，写出对不上的地方。检查点不在就只做 §2 的 A、T 表，li 用本文 §0.3 的 0.916482，并在说明里写「li 取自方案，未从检查点核对」。

## 2. 表

一段 Python，只读，打印到终端，原样贴进说明。不写文件。

```bash
python - <<'EOF'
import csv, math, pickle
import numpy as np

MU0 = 4.0e-7 * math.pi
DT = 2.0e-3
EPS0 = 1.0e-5
RUNS = {"h": "runs/s1h_ip/history.csv", "i": "runs/s1i_seed/history.csv"}
N_S1H = {1.200: 43, 1.202: 38, 1.204: 40}
N_MAX = 43
EARLY = [1.198, 1.200, 1.202, 1.204, 1.206, 1.208, 1.210, 1.212]
LATE = [1.216, 1.25, 1.30, 1.50, 1.51]
BAD = {"n_outer", "resid", "flux_resid", "dpsi", "dI", "li", "eps"}
COLS = ["eq_mode", "Ip_A", "a_m", "Rmin_m", "Rmax_m", "kappa", "Z_m", "z_cur",
        "lim_R", "lim_Z", "topo_redo", "diverted", "confined", "E_loop"]

def g(x):
    return x if isinstance(x, str) else f"{x:.6g}"

def eps_acc(n):
    return EPS0 * 1.5 ** max(0, n - 10)

def n_star(x):
    if not x > EPS0:
        return 10
    return 10 + math.ceil(math.log(x / EPS0) / math.log(1.5))

def at(rows, t):
    hit = [r for r in rows if abs(float(r["t_s"]) - t) < 1e-6]
    assert len(hit) == 1, (t, len(hit))
    return hit[0]

data = {}
for k, p in RUNS.items():
    rows = list(csv.DictReader(open(p)))
    head = list(rows[0].keys())
    print("P", k, "ncol", len(head), "bad", sorted(BAD & set(head)))
    data[k] = rows

ck = pickle.load(open("runs/s1i_seed/checkpoint_1.30.pkl", "rb"))
rho = np.asarray(ck["rho"], dtype=float)
enc = np.asarray(ck["enc"], dtype=float)
jp = np.asarray(ck["jprof"], dtype=float)
x = rho ** 2
par = x * (1.0 - 0.5 * x)
par = par / par[-1]

def trap(y):
    return float(np.sum(0.5 * (y[1:] + y[:-1]) * np.diff(rho)))

def li_of(e):
    b = np.zeros_like(rho)
    b[1:] = e[1:] / rho[1:] / e[-1]
    return 2.0 * trap(b ** 2 * rho)

LI_P = float(ck["li"])
LI_U = 0.5
print("K t", ck["t"], "n_rho", rho.size, "shape_err", float(np.max(np.abs(enc / enc[-1] - par))))
print("K li", LI_P, "li_par_recalc", li_of(par), "li_uni_grid", li_of(x))
print("K peak", float(jp[0] / trap(jp * 2.0 * rho)))
geo = ck["geo"]
print("K geo", geo.a, geo.Rmin, geo.Rmax, "z_state", ck["z_state"]["n"], ck["z_state"]["resid"])

def derived(r):
    f = lambda c: float(r[c])
    R = 0.5 * (f("Rmin_m") + f("Rmax_m"))
    a = f("a_m")
    Ip = f("Ip_A")
    L0 = math.log(8.0 * R / a) - 1.5
    lam_u = L0 + 0.5 * LI_U
    lam_p = L0 + 0.5 * LI_P
    bv = lambda lam: MU0 * Ip / (4.0 * math.pi * R) * lam * 1.0e3
    lp = lambda li: MU0 * R * (L0 - 0.5 + 0.5 * li)
    return {"R": R, "lam_u": lam_u, "lam_p": lam_p, "f_li": (lam_p - lam_u) / lam_u,
            "bv_u": bv(lam_u), "bv_p": bv(lam_p), "lp_u": lp(LI_U), "lp_p": lp(LI_P),
            "flux_p": lp(LI_P) * Ip}

print("S", *[f"{n}:{eps_acc(n):.3e}" for n in (10, 18, 20, 25, 30, 35, 38, 40, 43)])
print("A run t_s", *COLS, "R_geo lam_u lam_p f_li Bv_u_mT Bv_p_mT Lp_u Lp_p LpIp_p",
      "dRmax da dIp da_rel dIc_rel dIc_coil dIp_rel dlam_u dpsi_probe")
step = {}
for k in ("h", "i"):
    prev = dprev = None
    for t in EARLY:
        r = at(data[k], t)
        d = derived(r)
        if prev is None:
            dd = ["nan"] * 9
        else:
            fr = lambda c: float(r[c])
            fp = lambda c: float(prev[c])
            ic = np.array([fr(f"I_c{j}") for j in range(11)])
            icp = np.array([fp(f"I_c{j}") for j in range(11)])
            dic = float(np.max(np.abs(ic - icp)) / max(float(np.max(np.abs(ic))), 1.0))
            da_rel = abs(fr("a_m") - fp("a_m")) / fr("a_m")
            dip_rel = abs(fr("Ip_A") - fp("Ip_A")) / max(abs(fr("Ip_A")), 1.0)
            dpsi = "synthetic" if abs(t - 1.200) < 1e-6 else abs(fr("E_loop")) * 6.2 * DT
            dd = [fr("Rmax_m") - fp("Rmax_m"), fr("a_m") - fp("a_m"), fr("Ip_A") - fp("Ip_A"),
                  da_rel, dic, int(np.argmax(np.abs(ic - icp))), dip_rel,
                  d["lam_u"] - dprev["lam_u"], dpsi]
            step[(k, t)] = (r["eq_mode"], dic, da_rel, dip_rel, dpsi)
        print("A", k, r["t_s"], *[r[c] for c in COLS],
              *[g(d[c]) for c in ("R", "lam_u", "lam_p", "f_li", "bv_u", "bv_p", "lp_u", "lp_p", "flux_p")],
              *[g(v) for v in dd])
        prev, dprev = r, d

print("T run t_s eq_mode n eps_acc dIc_rel n*_dIc da_rel n*_da dIp_rel n*_dIp dpsi_probe")
for t in EARLY[1:7]:
    for k in ("h", "i"):
        mode, dic, dar, dipr, dpsi = step[(k, t)]
        if mode != "free":
            n, e = "1(ellipse)", "none"
        elif k == "h" and any(abs(t - s) < 1e-6 for s in N_S1H):
            nn = [v for s, v in N_S1H.items() if abs(t - s) < 1e-6][0]
            n, e = str(nn), g(eps_acc(nn))
        else:
            n, e = f"<={N_MAX}", f"<={eps_acc(N_MAX):.3g}"
        print("T", k, f"{t:.3f}", mode, n, e, g(dic), n_star(dic), g(dar), n_star(dar),
              g(dipr), n_star(dipr), g(dpsi))

print("B run t_s eq_mode Ip_A a_m Rmin_m Rmax_m lim_R z_cur f_li Bv_u_mT Bv_p_mT")
for k in ("h", "i"):
    for t in LATE:
        r = at(data[k], t)
        d = derived(r)
        print("B", k, r["t_s"], *[r[c] for c in ("eq_mode", "Ip_A", "a_m", "Rmin_m", "Rmax_m", "lim_R", "z_cur")],
              *[g(d[c]) for c in ("f_li", "bv_u", "bv_p")])
EOF
```

### 2.1 列的定义

都由同一行的 history 列算，不读别的。

| 列 | 定义 |
| --- | --- |
| `R_geo` | (Rmin_m + Rmax_m) / 2 |
| `lam_u`、`lam_p` | ln(8 R_geo / a_m) − 1.5 + li/2，li 分别取 0.5（上游均匀圆盘）和检查点的 `li`（CEDES 抛物型）。βp 不在 history 里，两列都不加；差值 `lam_p − lam_u` = (li_p − 0.5)/2 与 βp 无关 |
| `f_li` | (lam_p − lam_u) / lam_u：同样的 R、a、Ip，抛物型比均匀多要的竖直场比例 |
| `Bv_u_mT`、`Bv_p_mT` | μ0 Ip / (4π R_geo) × lam，单位 mT。这是 Shafranov 式子要的竖直场（与 `ptoke.py:819-821` 同式，βp 取 0），不是线圈加真空室实际给的场；实际场要真空室电流，history 里没有 |
| `Lp_u`、`Lp_p` | μ0 R_geo (ln(8R/a) − 2 + li/2)，即 `_lp`（`a_dina.py:105-106`）。`Lp_u` 应等于说明 T 表的 `Lp_li05`；`Lp_p` 是电路实际用的 |
| `LpIp_p` | Lp_p × Ip_A，等离子体自感磁链（Wb） |
| `dRmax`、`da`、`dIp` | 本行减上一行 |
| `da_rel`、`dIp_rel` | \|da\| / a_m，\|dIp\| / \|Ip_A\| |
| `dIc_rel`、`dIc_coil` | max_k \|ΔI_ck\| / max_k \|I_ck\|，k = 0–10，和 `dI`（`:151`）同一种归一，但是相邻两步之差，只有线圈，没有真空室；`dIc_coil` 是取到最大的那一路 |
| `dlam_u` | 本行 lam_u 减上一行：一步的几何变化让要的竖直场系数变了多少，和 li 差 (li_p − 0.5)/2 同单位 |
| `dpsi_probe` | \|E_loop\| × 6.2 × 0.002：R = 6.2 m、Z = 0 处一步的 ψ 变化（`:319-324` 的反算）。1.200 s 那一步是从 1.198 s 合成 ψ 差分的，记 `synthetic`，不用 |
| `n`、`eps_acc` | `runs/s1h_ip` 1.200、1.202、1.204 s 取说明 S1h 一节的 43、38、40，eps_acc = 1e-5 × 1.5^max(0, n − 10)。其他自由边界步写 `<=43`、`<=6.47`（全程最大）。椭圆步写 `1(ellipse)`，不进外迭代 |
| `n*_dIc`、`n*_da`、`n*_dIp` | 使 eps_acc(n) 第一次 ≥ 该相对变化的 n。n ≥ n* 时，接受时的容差已经比这一步本身的变化还大 |

### 2.2 时刻

- **A 表**：两轮各 8 行，1.198、1.200、1.202、1.204、1.206、1.208、1.210、1.212 s（每一步都有一行，步长 2 ms）。
- **T 表**：1.200–1.210 s 六步，每步两轮各一行，共 12 行。
- **B 表**：两轮各 5 行，1.216、1.25、1.30、1.50、1.51 s。1.216 s 是 `runs/s1i_seed` 椭圆支接受 a = 0.300 m 那一步，1.30 s 是检查点那一行，1.51 s 是重新进自由边界的第一行。

### 2.3 预测（逐条写「对」或「不对」）

- **P1**：两轮 `ncol` 都是 135，`bad` 都是 `[]`。
- **P2**：A、B 表的原始列与说明 S1i 一节 F2 表、T 表和 S1h 一节相同：`i` 1.200 s a = 1.787291、Rmin = 4.102493、Rmax = 7.677076；1.202 s Rmax = 8.010616；1.204 s Ip = 88379.035；1.206 s Ip = 58575.007；1.25 s a = 0.300156、Rmin = 7.771745；1.50 s a = 0.300475、Rmin = 7.761888。`h` 1.200 s Rmax = 7.561506，1.202 s 7.747953，1.25 s a = 0.279866、Rmin = 7.812360。`Lp_u` 与说明 T 表的 `Lp_li05` 相对差 ≤ 1e-6。
- **K1**：检查点 |t − 1.30| < 1e-9，`n_rho` 31，`shape_err` ≤ 1e-12（击穿段 `enc` 一直是抛物型）。
- **K2**：`li` = 0.916482（差 ≤ 1e-6），`li_par_recalc` 与它差 ≤ 1e-12，`li_uni_grid` = 0.500556。
- **K3**：`peak` = 1.99777（差 ≤ 1e-4）。
- **K4**：检查点 `geo` 的 a、Rmin、Rmax 等于 history 1.3 s 那一行（0.300156、7.771745、8.372057）；`z_state` 是 1 和 0.0。
- **D1**（报告）：`i` 的 `f_li` 在 1.200、1.202、1.204 s 约 0.103、0.106、0.096（各 ±0.002）；`h` 约 0.102、0.104、0.108。`lam_p − lam_u` 每一行都是 0.20824。
- **D2**（报告）：`i` 的 `dlam_u` 在 1.202 s 约 −0.062，1.204 s 约 +0.208，1.206 s 约 +0.860；`h` 在 1.202 s 约 −0.038，1.204 s 约 −0.090。
- **D3**（报告）：S 行是 10:1.000e-05、18:2.563e-04、20:5.767e-04、25:4.379e-03、30:3.325e-02、35:2.525e-01、38:8.522e-01、40:1.918e+00、43:6.472e+00。

P1、P2、K1–K4 有不对就停，写出对不上的行和列，不往下读表。K1 不对说明击穿段 `enc` 不是一直抛物型，§0.3 的「三处同一个 li」不成立；把 K 行原样贴，写这一句，停。D1–D3 是报告项，偏了照写，不停。

## 3. 怎么读（只写，不选改动）

说明里每条写一句，用表里的数，不加推断以外的话。

### 3.1 容差对实际残差

- `runs/s1h_ip` 1.200、1.202、1.204 s：逐步写 n 和 `n*_dIc`、`n*_da`、`n*_dIp`。n ≥ n* 就写「接受时的 eps（数）大于这一步 <线圈电流/小半径/Ip> 本身的相对变化（数）」；n < n* 就写「小于」。
- `runs/s1i_seed` 1.200–1.208 s（自由边界）：写「n 无记录，只知 n ≤ 43、eps ≤ 6.47」，再写三个 n*。1.210 s 是椭圆步，写「不进外迭代」。
- 然后照写这一句：「1.200–1.210 s 每一步的外迭代次数和接受时的 `dpsi`、`dI` 不在 history、检查点、log、summary 里。`flux_resid_max` 是电路残差，不是收敛判据。本表不能判断 `runs/s1i_seed` 这几步实际收敛到多少。」
- `dpsi_probe` 只作量级参考，和 `psi_b` = 12.2936（`seed` 行）放在一起写比值，不当作 `dpsi`（`dpsi` 是全场逐点相对变化，一个探针点给不出来）。

### 3.2 抛物型圆盘对均匀圆盘

- 逐行写 `f_li`、`Bv_u_mT`、`Bv_p_mT`。
- 1.200→1.202、1.202→1.204 s 两步：比较 \|`dlam_u`\| 和 0.20824，写哪个大。这是「li 差带来的竖直场系数」对「一步几何变化带来的竖直场系数」，同单位。
- 照写：「圆盘形状在 CEDES 里进了初值 ψ、自由边界铺的 `j_of_rho`、电路 Lp 三处，三处用同一个 `jprof`（K1），history 分不开。两轮的 li 相同，两轮之差只来自 1.200 s 的起步 ψ。`Bv` 是要的场，不是给的场。」
- B 表 1.25、1.50 s 的 `f_li` 照写（a ≈ 0.30 m 时约 0.05），不作判断。

### 3.3 结局

两节写完就结束这一片。不写「下一步改哪里」，只列出表回答不了的两件事：(1) `runs/s1i_seed` 1.200–1.210 s 的 n 和 `dpsi`、`dI`；(2) 1.200–1.210 s 线圈加真空室实际给的竖直场。两件都要新的跑，不在这一片。

## 4. 完成的定义

- §1 P0a、P0b 对；§2.3 P1、P2、K1–K4 对，或按 §2.3 停下并写出原因。
- `docs/iter-dina-py-75ma-ohmic-s1/说明.md` 末尾追加一节「1.200–1.210 s 只读表（S1j）」。内容：§1 的打印，§2 脚本的全部输出（P、K、S、A、T、B 行原样），§2.3 逐条判定，§3 的句子。原有各节不删不改，图不重画。
- 只提交说明，到 `cursor/iter-dina-py-338e`。`git diff --stat f40da50 HEAD -- cedes tests tools` 仍然为空。不开 PR，不合并。

## 5. 不在这一片做

- 任何代码改动，包括给 history 加 `n_outer`、`dpsi`、`dI`、`li` 列或加 log 行。
- 新跑放电、从 `checkpoint_1.30.pkl` 续跑、加检查点时刻。
- 均匀圆盘、改容差、改 `picard_update` 混合系数、改 `:788` 分支或 `:808` 的 `found.a > 0.3`。
- 再找上游行，读上游 `ptoke1` 的电流形状。
- 延长给定电流、改时间表、1.60 m 击穿圆回退。
- 把线圈电流钉到 `scr_data`，VS3/VS4，重调增益，拟合电导，ECCD，C++/Fortran，libdina，R12，放宽门槛。
- 4–10 s 不开始。

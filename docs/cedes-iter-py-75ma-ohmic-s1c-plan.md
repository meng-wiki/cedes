---
cursor:
  subagentId: "bc-2ac02a9f-8f72-55f6-84fd-cba7b8f56c3e"
---

# CEDES ITER 纯 Python：7.5MA_30ka_ohmic 第七份方案（S1c：zhib 峰值 1228 的来源）

对象：`meng-wiki/cedes` 分支 `cursor/iter-dina-py-338e`，基于 `1a2d128`。下文 CEDES 行号对 `1a2d128` 成立。上游只读：`iterorganization/DINA-IMAS` `release/3.4`（`91f28d3`），上游行号对这个提交成立。数字以 `docs/iter-dina-py-75ma-ohmic-s1/说明.md` 末节「zhib 用导热损失」为准，B、R 的定义用 `docs/cedes-iter-py-75ma-ohmic-plan.md` §4.4。

本文只是计划。本轮不改仿真代码、不跑放电、不开 PR。

## 约束（不变）

只写 Python。不写 C++/Fortran，不改 Fortran，不调用 libdina。不拟合电导，不加 ECCD，不改 `ech.dat`，不重调增益，不把线圈电流钉到 `scr_data`，VS3 不除以 4。不给 zhib 加上游没有的上下限。不改 R12，也不改它读的列（`tau_e` 仍是 W/P_oh）。15MA 原有各列保持逐位相同。不合并，不开 PR。

## 0. 结论

**判定：峰值 1228 是这个递推本身在 10 ms 步长下的行为，不是 zhib 更新和上游还有出入。本片不改 `update_zhib`，也不改喂给它的 `tau_cond`。实现片只做一张只读表，然后停。**

### 0.1 说明里的数已核对

任务描述里的数和说明「zhib 用导热损失」一致：G4（1.34 s 59.45 第一处越界，1.910 s 最大 1228.47，2.060 s 42.95 回到范围内，4.0 s 8.681，最小 0.45，没有一行 < 0.02）；G5（`tau_cond/tau_oh` 0.0387、1.039、1.032）；4.0 s `tau_e/tau_oh` = 0.155（0.229/1.477），P_rad/P_oh = 0.905，P_cond/P_oh = 0.150，`chi_e_max` = 11.09 m²/s；1.32 s 的 zhib 从 2.089 变成 9.743；门槛表 R1 0.2142 MA、R2 0.016%/2.47%/2.98%、R3 0.1897 MA、R4 0.3727 m、R5 32/251、R6 0.0204、R7 0.0543 m、R8 +0.00030/−0.00111 m、R9 0%（最大 139.3 V）、R10 0.0309、R11 CS1 770 ms、R13、R14。

### 0.2 逐项对上游：zhib 更新已经没有出入

文件和函数：CEDES `cedes/dina/transport.py` 的 `update_zhib`（`:302-308`），输入来自 `tau_conductive`（`:336-345`）和 `edge_conduction_power`（`:311-333`），调用点在 `cedes/dina/a_dina.py` 的 `run()`（`:689-697`）。上游 `src/scenario/dop_imp_new.f` 的 `DOPP_c`。

| 怀疑项 | 上游 | CEDES | 结论 |
| --- | --- | --- | --- |
| zhib 截断 | `DOPP_c` 里 zhib 只在 `:247`（初值 0.45）和 `:694-704`（递推）被赋值，没有上下限。`if(zhib.gt.100.)zhib=100.` 在 `dop_pet.f:1076` 的 `DOPP_kav` 里，只有 `equil` 调用它（`n_matlab_kav.f:480, 590`）；`a_dina.f:416-429` 在 `tt ≤ tt_kavin`（1.3 s）时走 `equil`，之后走 `equil2`，而 `equil2` 调用 `DOPP`（`n_matlab_kav2.f:322, 924, 2250`） | 没有上下限 | 相同。1.3 s 以后上游没有截断，不能加 |
| 平均 | `:704` `zhib=0.5*(zhib0+zhib)` | `:308` `0.5*(z0+updated)` | 相同 |
| 因子 | `:700` `zhib*(0.5+0.5*tene/tepr)` | `:307` | 相同 |
| tene 单位 | `wen2` 是 kJ（`:377` 除以 `PNOR`），`welt`、`wiot` 是 MW（`:411-412`），tene 是 ms；`tepr = teoh` 是 ms（`:581-582` 乘 1000）；截断 `10.e3` ms（`:471-474`）；`1.e-8` MW（`:459`） | J/W 得到 s，`tau_oh` 是 s，截断 10 s，0.01 W | 比值无量纲，截断和小量相同 |
| tene ≤ 0 | `:688-691` 用 `tepr` | `tau_conductive` 返回 `tau_oh` | 相同 |
| 第一步 | `DOPP_c` 第一次调用把 zhib 置 0.45（`:240-247`）；更新要求 `ntay>1`（`:696`），`ntay` 在 `equil2` 入口清零（`n_matlab_kav2.f:248, 607`），每次平衡求解加 1（`gr_psi_d_pc.f:29`） | 1.31 s 不更新（`W_prev = 0`），1.32 s 第一次更新 | 最多差一步。1.31 s 的 `tau_cond` 是 23.59 s，1.32 s 是 26.02 s，都超过 10 s，被截到 10 s。第一次更新的因子是 ¾ + ¼·10/τ_oh，上游提前或推后一步，这个因子都一样大：1.32 s 是 ¾ + ¼·10/0.1196 = 21.65，0.45 × 21.65 = 9.743 |
| 步长 | `equil2` 的 `tay` 来自 `tay_simul.dat` = 10.0 ms（`machines/iter/7.5MA_30ka_ohmic/dat/tay_simul.dat`，`victor_imp_new1_H.f:1158` 的 `vic_tay_c`） | `dt_2d` = 0.01 s（`a_dina.py:375`） | 相同 |

还有一处输入没对上：`tene` 的分子。上游 `wen2` 的离子项乘的是 `PNE`（`dop_imp_new.f:335-336`），CEDES 的 `thermal` 乘的是 `ni`。准中性下 ne ≥ ni，所以上游的 W、上游的 tene 只会大于等于 CEDES 的。增长段 r = τ_cond/τ_oh 会更大，zhib 涨得更快；衰减段 r 也更大，zhib 降得更慢。这一处改过来，峰值只会更高，不会更低，所以本片不改它。

### 0.3 为什么峰值是递推本身的结果

递推是 zhib_{k+1} = zhib_k·f_k，f_k = ¾ + ¼·min(τ_cond, 10)/τ_oh。f 的取值没有对称性：

- **一步最多降到 ¾。** r = 0 时 f = 0.75。zhib 从 1228 降到 50，至少要 ln(1228/50)/ln(4/3) = 11.1 步，也就是 12 步、120 ms。实际是 1.910 → 2.060 s，15 步，几何平均每步 0.800。2.0 s 的 r = 0.0387，f = 0.760，几乎已经是最快的降法。
- **一步最多涨到 ¾ + ¼·10/τ_oh。** 1.3 s 附近 τ_oh 是 0.08–0.12 s，一步最多能涨 21–32 倍。第一步就是 ×21.65。

再看增长段。说明里的表能逐行复算出来，比如 1.33 s：r = 1.337/0.1149 = 11.64，f = 3.659，9.743 × 3.659 = 35.65；1.45 s：r = 1.383，f = 1.096，392.50 × 1.096 = 430.1。1.40 → 1.45 s 之间 zhib 涨了 76%，P_cond 只涨了 18%（2.759×10⁵ → 3.248×10⁵ W），P_cond 已经大于 P_oh。说明这时 P_cond 不再和 χ 成正比：导热受限于能量还剩多少。r 只能跟着 W 慢慢往下走，滞后大约 W/P ≈ 0.1 s，也就是 10 步。在这 10 步里，递推每步都乘一个大于 1 的数。1.31 → 1.910 s 共 60 次更新，累计 ×2730，每步平均 1.141（平均 r ≈ 1.56）。等 r 终于掉到 1 以下，χ 已经过冲：2.0 s 的 P_cond = 3.457 MW，是 P_oh 的 2.19 倍。这时每步最多只能降 ¾，又得用 15 步才降回来。3.0–4.0 s r = 1.03–1.04，已经收敛。

所以这是一个"每步积分、只有一个方向的速率受限、对象滞后约 10 步"的离散回路，步长又和上游相同。1228 是它在这条轨迹上的过冲，不是某一行公式抄错了。不改 `update_zhib`，不加截断，不改 R12。

### 0.4 另一处和上游不符的地方（不在本片改，交给下一份方案）

这一处不在 zhib 更新里，而在 zhib 乘的那个 χ 里：

- 上游 `ENERGY`（`zu0_w.f:340`）调用 `ENIT`，`eni_imp_H.f:740` 写的是 `higo=zhib/tego*(0.3+ai(i)**pow)*eu*eu`，`:753` `x_e(i)=0.1*xig`，`:804` `dxq=2*dxe`。`ENIT_c` 里的 `tego` 来自 `common /en25/zhib,tego`（`eni_imp_H.f:70`）。
- `DOPP_c` 里同一个公共块写成 `/en25/zhib,teoh`（`dop_imp_new.f:149`），每步无条件给 `teoh` 赋值（`:581-582`）。两边都是 `real*8`（`src/include/double.inc`）。按 Fortran 公共块的存储关联，`ENIT` 读到的 `tego` 就是 `DOPP` 上一步算的 `teoh`。`DOPP_c` 的 `tego=alfa4**2/wen2`（`:515`）是局部变量，不在任何公共块里，`ENIT` 看不到它。
- CEDES `a_dina.py:655-662` 把 `tau_goldston(...)` 传给 `chi_ohmic_scaled`。`tau_goldston` 的文档注释引用的正是 `dop_imp_new.f:511-515` 那个局部量。

这一处会改变 zhib 的含义：同一个 χ，按上游定义的 zhib = CEDES 的 zhib × τ_oh/τ_Go。但它解释不了峰值。粗估 2.0 s（a ≈ 1.9 m、κ ≈ 1.05，W = 0.1738 × 1.576×10⁶ J）时 τ_Go ≈ 2.2 s，τ_oh = 2.047 s，两者接近，所以峰值附近按上游含义换算还是 10³ 量级。2.0 s 的 P_cond/P_oh = 2.19 说明 χ 本身就过冲了，和怎么归一无关。用户这一轮划定的问题是 zhib 更新是否和上游不符，答案是没有。所以这一处只记录、只在 §1 的表里给出一列近似的换算值，改不改由下一份方案决定。

## 1. 实现片：一张只读表，然后停

在 nkuai 上，`1a2d128` 的工作区里，不改代码、不跑放电：

```bash
python - <<'EOF'
import csv, math
rows = [r for r in csv.DictReader(open("runs/s1b_zhib/history.csv")) if r["phase"] == "equil2"]
f = lambda r, k: float(r[k])
fac = lambda r: 0.75 + 0.25 * min(f(r, "tau_cond"), 10.0) / f(r, "tau_oh")

err, n, bad = 0.0, 0, None
for p, r in zip(rows, rows[1:]):
    z0, z1 = f(p, "zhib"), f(r, "zhib")
    if z0 == z1:
        continue
    pred = 0.5 * (z0 + z0 * (0.5 + 0.5 * min(f(r, "tau_cond"), 10.0) / f(r, "tau_oh")))
    e = abs(pred - z1) / abs(z1)
    n += 1
    err = max(err, e)
    if e > 1e-12 and bad is None:
        bad = r["t_s"]
print("Q1 rows", n, "max_rel_err", err, "first_bad", bad)

i0 = next(i for i, r in enumerate(rows) if abs(f(r, "t_s") - 1.31) < 1e-6)
ip = max(range(len(rows)), key=lambda i: f(rows[i], "zhib"))
seg = rows[i0 + 1: ip + 1]
prod = math.prod(fac(r) for r in seg)
print("Q2 peak", rows[ip]["t_s"], f(rows[ip], "zhib"), "updates", len(seg),
      "r>1", sum(f(r, "tau_cond") / f(r, "tau_oh") > 1 for r in seg),
      "prod", prod, "ratio", f(rows[ip], "zhib") / f(rows[i0], "zhib"))
j = next(i for i in range(ip, len(rows)) if f(rows[i], "zhib") <= 50.0)
k = j - ip
print("Q3 back_to_50", rows[j]["t_s"], "steps", k,
      "bound", math.ceil(math.log(f(rows[ip], "zhib") / 50.0) / math.log(4 / 3)),
      "geo_mean", (f(rows[j], "zhib") / f(rows[ip], "zhib")) ** (1 / k))
upd = rows[i0 + 1:]
print("Q4 f_max", max(fac(r) for r in upd), "at", max(upd, key=fac)["t_s"],
      "f_min", min(fac(r) for r in upd), "at", min(upd, key=fac)["t_s"])

def tau_go(r):
    ip_ma = abs(f(r, "Ip_A")) / 1e6
    a, k = max(f(r, "a_m"), 0.05), max(f(r, "kappa"), 0.8)
    R = 0.5 * (f(r, "Rmin_m") + f(r, "Rmax_m"))
    w = f(r, "tau_e") * f(r, "P_oh") / 1e6
    al = 0.037 * ip_ma * R ** 1.75 * a ** -0.37 * k ** 0.5 * (2.5 / 1.5) ** 0.5
    return al * al / w

print("t_s zhib tau_cond P_cond tau_oh r f P_oh tau_go~ zhib*tau_oh/tau_go~")
for t in (1.31, 1.32, 1.33, 1.34, 1.35, 1.40, 1.45, 1.50, 1.60, 1.70, 1.80, 1.90, 1.91, 1.92,
          2.00, 2.06, 2.16, 2.39, 3.00, 4.00):
    r = min(rows, key=lambda x: abs(f(x, "t_s") - t))
    tg = tau_go(r)
    print(r["t_s"], r["zhib"], r["tau_cond"], r["P_cond"], r["tau_oh"],
          f(r, "tau_cond") / f(r, "tau_oh"), fac(r), r["P_oh"], tg, f(r, "zhib") * f(r, "tau_oh") / tg)
EOF
```

`tau_go~` 是近似值：R 用 (Rmin+Rmax)/2，W 用步后的 `tau_e·P_oh`，几何用步后的。只作量级参考，不作判定。

预测（逐条写"对"或"不对"）：

- **Q1**：equil2 里每一处 zhib 变化，用同一行的 `tau_cond`、`tau_oh` 代进递推，最大相对误差 ≤ 1e-12。
- **Q2**：峰值在 1.910 s，1228.47。1.32 s 到峰值的每一步因子连乘，等于 zhib(峰值)/zhib(1.31 s) = 2730，相对差 ≤ 1e-9。这一段大多数行 r > 1。
- **Q3**：第一次回到 ≤ 50 是 2.060 s，15 步。下限是 12 步。几何平均每步约 0.80。
- **Q4**：最大因子 21.65，在 1.32 s；最小因子 ≥ 0.75（由构造保证）。

判定：

- Q1 不对：停。说明 zhib 除了 `update_zhib(tau_cond)` 以外还有别的变化来源，§0 的判定不成立。写出第一处不符的行。不改代码，交给下一份方案。
- Q1 对：把打印原样贴进说明，停。Q2–Q4 不对也照实写，不改代码。

## 2. 完成的定义

- `docs/iter-dina-py-75ma-ohmic-s1/说明.md` 末尾追加一节「zhib 峰值核对」，内容是：§1 的打印；Q1–Q4 逐条"对/不对"；一句结论（峰值是递推在 10 ms 步长下的过冲，`update_zhib`、`tau_conductive` 不改）；§0.2 那张逐项对照表；§0.4 那一处不符的上游行号。原有各节不删不改。不重画图，门槛表不重填（没有新跑）。
- 只提交这一个 markdown 文件，到 `cursor/iter-dina-py-338e`。不开 PR，不合并。
- 仿真代码、测试、15MA 都不碰，所以 15MA 自然逐位相同，不需要回归。

## 3. 留给下一份方案

- **χ 的分母（§0.4）。** 唯一的候选改动：`a_dina.py:661` 把 `chi_ohmic_scaled(rho, a0, zhib, tau_go)` 换成 `tau_oh_step`。依据是 `eni_imp_H.f:70, 740` 加上 `dop_imp_new.f:149, 581-582`。这一改会动到 1.31 s 那一行（χ 在 1.31 s 就用新分母），所以 G1 的范围要收到 t ≤ 1.30 s。15MA 走的是 `bohm_gbohm = 1` 那一支，不受影响。上游在 equil2 第一步用的是 `equil` 阶段 `DOPP_kav` 留在公共块里的 `teoh`（`dop_pet.f:951-953`，另一个式子），zhib 也没有在 `ENIT` 之前重置；CEDES 没有 `equil` 阶段，这一步的交接差别要另外写清楚。改之前，先用 §1 的 `zhib*tau_oh/tau_go~` 一列判断，按上游含义换算后 3–4 s 的 zhib 落在哪里。
- **`wen2` 的离子密度（§0.2 末）。** `PNE` 对 `ni`。只会让 tene 变大，不会压低峰值。
- **R12 的比值。** W/P_oh 被辐射卡住（4.0 s P_rad/P_oh = 0.905）。要查的是杂质份额、`q_line`、`cool_cap`，不是 χ。
- B2、B4、R1、R3、R4、R5、R11 的理由同 S1b 方案 §0 第 7 条和 §5，不变。

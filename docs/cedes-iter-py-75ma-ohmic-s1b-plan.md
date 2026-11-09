---
cursor:
  subagentId: "bc-c5c3ad6c-95ca-588f-ba72-f3eeed88a054"
---

# CEDES ITER 纯 Python：7.5MA_30ka_ohmic 第六份方案（S1b：zhib 递推的 τ_E 分母改成导热损失）

对象：`meng-wiki/cedes` 分支 `cursor/iter-dina-py-338e`，基于 `b217b17`。下文 CEDES 行号都对 `b217b17` 成立。上游只读：`iterorganization/DINA-IMAS` `release/3.4`（`91f28d3`），`machines/iter/7.5MA_30ka_ohmic`。数字以 `docs/iter-dina-py-75ma-ohmic-s1/说明.md` 末节「椭圆支补算 z_cur」为准，B、R 的定义用 `docs/cedes-iter-py-75ma-ohmic-plan.md` §4.4。

本文只是计划。本轮不改仿真代码、不跑放电、不开 PR。

## 约束（不变）

只写 Python。不写 C++/Fortran，不改 Fortran，不调用 libdina，不开粒子方程。不拟合电导，不加 ECCD，不改 `ech.dat` 的含义。不重调增益，不把线圈电流钉到 `scr_data`，VS3 不除以 4，不加无条件的自由边界锁存。B、R 的数字和时段都不放宽，也不改某个门槛所读的那一列的含义。不合并，不开 PR。单次测试墙钟 ≤ 20 分钟。本片不碰 4–10 s，也不碰平顶。

## 0. 结论

1. **说明里的数已核对，和任务描述一致。** `b217b17` 是 `cursor/iter-dina-py-338e` 的 HEAD。说明「椭圆支补算 z_cur」的门槛表：B1 0.061054 MA，B3 416.54 eV，R2 1.35%、3.94%、4.85%，R6 0.0177，R7 0.00243 m，R9 0%，R10 0.0245 MA·匝，R13 0，R14 到 4.0 s、0 失败、27 s，这些过。B2 0.092520 MA（参考 0.209），B4（1.5000000000000002 s 仍是 ellipse），R1 0.1263 MA，R3 0.1337 MA，R4 0.3735 m（1.72 s），R5 26/251 = 10.4%，R8 0.1845 m（2.20 s），R11 CS3L 480 ms，CS1 410，CS2L 400，PF4 460，PF3 390（2.2–4.0 s 的 ff 列都是 0，所以 excess = raw），R12 0.295（0.437/1.481）以及 zhib 135 → 1686 → 0.0185 → 1.11×10⁻¹⁹，这些不过。说明是唯一依据。`runs/` 不在这台机器上，§1 的只读核对在 nkuai 上做。

2. **本片只改一处，针对 R12。** 改动是 `cedes/dina/a_dina.py` `run()` 里欧姆归一那一支调用 `update_zhib` 时传入的 τ_E（`:681-685`），对的是上游 `src/scenario/dop_imp_new.f` 的 `DOPP_c`：

   ```
   WELT=2.*PI*WE0(N)/VN(N)*VI(N)          (:271)
   WIOT=2.*PI*WQ0(N)/VN(N)*VI(N)          (:272)
   tene=wen2/(welt+wiot+1.e-8)            (:459, k_ener = 1)
   if(tene.gt.10.e3) tene=10.e3           (:471-474)
   if(tene.le.0) tene=tepr                (:688-691)
   zhib0=zhib                             (:694)
   zhib=zhib*(0.5+0.5*tene/tepr)          (:696-704, ntay > 1, k_ener = 1, key_t11 = 0)
   zhib=0.5*(zhib0+zhib)
   ```

   `WE0`、`WQ0` 是 `ENERGY`（`src/scenario/zu0_w.f:230`）的扫描解出来的电子、离子导热通量（`ALF(I+1,1)=-DXE(I+1)/HA(I+1)*PG`，`:416`；`WE0(I)=WW(I,1)`，`:467-468`），取的是最外一个节点 N。所以上游 `tene` 是 **储能除以穿过边界的导热功率**，单位 kJ/MW = ms，`1.e-8` MW 就是 0.01 W，上限 10⁴ ms = 10 s。`tepr = teoh/anom_e`（`:599, 677`），`anom_e` 在 `anom_e_read_c` 里写死成 1（`eni_imp_H.f:1428-1429`，紧接着 `return`），`k_ener` 在 `read_data` 里写死成 1（`n_matlab_kav.f:2547`）。

   CEDES 现在传的是 `tau_e = thermal / p_oh`（`a_dina.py:679-680`），分母是欧姆输入功率，不是导热损失。`update_zhib`（`transport.py:302-308`）本身和上游的式子逐项相同，错的只是喂给它的 τ_E。

3. **为什么这会让 zhib 发散。** 递推是 zhib ← zhib·(¾ + ¼·τ_E/τ_oh)，只有 τ_E 随 zhib 反向变化时才有不动点。上游的分母是导热功率，zhib 大 → χ 大 → 导热功率大 → tene 小 → zhib 降；zhib 小时反过来。CEDES 的分母 P_oh 几乎不随 zhib 变：
   - 1.3 s 刚进 equil2 时 P_oh = 2.07×10⁴ W（说明报告项），W/P_oh 很大（`update_zhib` 里截到 10 s），τ_E/τ_oh 远大于 1，zhib 每步乘一个大于 1 的因子，于是 1.35 s 135、1.40 s 1686。
   - P_oh 涨到 MW 量级后，W/P_oh 由辐射平衡决定（说明报告项 Zeff 4.7–5.1），τ_E/τ_oh 一直小于 1，zhib 每步乘一个小于 1 的因子，没有下限，于是 2.16 s 0.0185、4.0 s 1.11×10⁻¹⁹。这时 χ_e = zhib·a²(0.3+ρ²)/τ_Go 远小于 `_conduction_step` 的下限 1e-5 m²/s（`transport.py:375`），导热实际被下限卡住。
   
   所以 1.3–4.0 s 的 Te、电阻、Ip 都是在一个不受控的 χ 上算出来的。先把这个反馈修对，后面别的门槛才有可信的输运底子。

4. **改动只走欧姆归一那一支，15MA 由构造保证不动。** 新代码全部在 `int(sc.bohm_gbohm) == 0 and int(sc.key_t11) == 0 and not hmode` 的分支里（`:681`）。15MA 是 `bohm_gbohm = 1`，这一支和 `chi_ohmic_scaled` 那一支（`:647-654`）在 15MA 里一次都不执行。`bohm_gyrobohm`、`energy_step`、`_conduction_step`、`update_zhib` 一个字节都不改。15MA 唯一的变化是 history 末尾多两列 `P_cond`、`tau_cond`，全是 nan；原有各列的浮点序列和 `runs/s0_15_zfill` 相同。15MA 的 Bohm/gyro-Bohm 没有 zhib 递推，同一个 bug 在 15MA 里不存在。

5. **History 的 `tau_e` 列不改含义。** R12 的 τ_E 在 `cedes-iter-py-75ma-ohmic-plan.md` §4.2 第 3 条定义为 W/P_heat、P_heat = 欧姆功率，就是 `tau_e` 列。本片 `tau_e` 仍是 `thermal / p_oh`，R12 照旧读它。新的导热 τ 记在新列 `tau_cond`，只喂给 `update_zhib`。

6. **R12 的比值一项预计仍不过，本片只指望 zhib 那一项。** 说明给的 4.0 s：W/P_oh = 0.437 s，τ_oh = 1.481 s，而这时 χ 已经在下限上，导热几乎为零。χ 不能再小，W/P_oh 已是 χ 能给的上限，0.437 < 0.7 × 1.481 = 1.037。修对以后 zhib 停在 W/P_cond ≈ τ_oh 附近，导热变大，W 只会更低，所以 τ_E/τ_oh 预计 ≤ 0.3。这一项卡在辐射、Zeff，不在 χ。§1 的 P2 先只读确认 χ 在下限、P_cond/P_oh 很小，这个判断不对就不改代码。

7. **明确留下的不过项和理由。**
   - **B2**（1.3 s Ip 0.092520 MA）、**B4**（1.5000000000000002 s 仍是 ellipse）：都在 equil2 打开以前或者由椭圆支的结束条件 `t < 1.5` 决定（`a_dina.py:737`），不经过 zhib。B2 的原因还没有只读证据（1.200→1.202 s 交接处的 ψ_p 跳变没有核实），B4 要动分支条件，会牵涉 15MA 1.5000000000000004 s 那一行。都留给后面的方案。本片 G1 保证 1.31 s 以前每一列不变，所以 B1–B4 原样保持。
   - **R3**：1.200→1.202 s 的 0.108955 MA 已经超过 0.02，它在击穿段，本片不碰，R3 不可能过。1.750→1.760 s 的 0.1337 MA 也不是本片的目标。
   - **R4、R5、R8**：1.5–2.2 s 自由边界刚接手时的垂直位置和内侧间隙，属于平衡、VS 和形状控制，本片不改。zhib 会经 li、βp 间接改它们，结果照实写，不作预测。
   - **R11**：2.2–4.0 s 的顶限幅来自线圈电流离开 `scr_data`（4.0 s CS2L +1.94 MA·匝，CS3U +1.31 MA·匝），文件 ff 列为 0。zhib 修对后 Te 会降、电阻会升，伏秒消耗可能更大，R11 可能更差。本片不处理。
   - **R1**：Ip 跟随依赖电路和控制，本片不改，照实写。
   - **R12 比值**：见第 6 条。

8. **已过的门槛重判，不保护。** R2、R6、R7、R9、R10、R13、R14 在新跑里重新填数。原来过、现在不过的，照实写“不过”，不为它调任何东西，本片仍记“完成，未通过”。

## 1. 第 0 步：只读核对，不跑放电

在 nkuai 上，`b217b17` 的工作区里：

```bash
python - <<'EOF'
import csv
rows = [r for r in csv.DictReader(open("runs/s1_zfill/history.csv")) if r["phase"] == "equil2"]
err, n = 0.0, 0
for p, r in zip(rows, rows[1:]):
    z0, z1 = float(p["zhib"]), float(r["zhib"])
    te, toh = float(r["tau_e"]), float(r["tau_oh"])
    if z0 == z1:
        continue
    pred = 0.5 * (z0 + z0 * (0.5 + 0.5 * min(te, 10.0) / toh))
    err = max(err, abs(pred - z1) / abs(z1)); n += 1
print("P1 rows", n, "max_rel_err", err)
for r in rows:
    t = float(r["t_s"])
    if t < 1.405 or abs(t - 2.16) < 1e-6 or abs(t - 4.0) < 1e-6:
        print(r["t_s"], r["zhib"], r["tau_e"], r["tau_oh"], r["P_oh"])
EOF
python - <<'EOF'
import pickle, numpy as np
from cedes.dina import a_dina
from cedes.dina.transport import (E_CHARGE, shell_dV, quasineutral, tau_goldston, chi_ohmic_scaled)
from cedes.io.adapters.dina_scenario import load_scenario
b = pickle.load(open("runs/s1_zfill/checkpoint_4.00.pkl", "rb"))
sc = load_scenario(a_dina.SCENARIO)
g, rho, te, ti = b["geo"], b["rho"], b["te"], b["ti"]
R, a, k = g.R_geo, max(g.a, 0.05), max(g.kappa, 0.8)
ch = quasineutral(b["nD"], b["nT"], b["nHe"], te, a_dina._fractions(sc, b["t"], b["Ip"]), a_dina.IMPURITY)
dV = shell_dV(R, k, a, rho)
vol = np.zeros_like(rho); vol[0] = 0.5*dV[0]; vol[-1] = 0.5*dV[-1]; vol[1:-1] = 0.5*(dV[:-1]+dV[1:])
pair = ch.ne*te + ch.ni*ti
W = 1.5*E_CHARGE*float(np.sum(0.5*(pair[:-1]+pair[1:])*dV))
chi_e, chi_i = chi_ohmic_scaled(rho, a, b["zhib"], tau_goldston(b["Ip"], R, a, k, W))
def edge(T, n, chi):
    i = rho.size - 2
    surf = vol[i] / max(a*(rho[1]-rho[0]), 1e-8)
    G = max(0.5*(n[i]+n[i+1]), 1.0)*E_CHARGE*max(0.5*(chi[i]+chi[i+1]), 1e-5)*surf/max(a, 1e-3)
    return G*(T[i]-T[-1])
q_brem = 5.35e-37*ch.zeff*ch.ne**2*np.sqrt(np.maximum(te, 1.0)/1.0e3)
prad = float(np.sum(0.5*((q_brem+ch.q_line)[:-1]+(q_brem+ch.q_line)[1:])*dV))
pce, pci = edge(te, ch.ne, chi_e), edge(ti, ch.ni, chi_i)
print("P2 t", b["t"], "zhib", b["zhib"], "chi_e_max", float(chi_e.max()), "W", W)
print("P2 P_cond_e", pce, "P_cond_i", pci, "P_rad", prad, "Te_edge", te[-1])
EOF
```

`P_oh` 用 history 里 3.999999999999958 s 那一行（说明：2.37×10⁶ W）。

预测（逐条写“对”或“不对”，原样贴进说明新一节）：

- **P1**：equil2 里每一处 zhib 变化都满足 zhib₁ = ½[zhib₀ + zhib₀(½ + ½·min(τ_E,10)/τ_oh)]，用同一行的 `tau_e`、`tau_oh`，最大相对误差 ≤ 1e-12。1.31 s 那一行 zhib = 0.45（第一步 `W_prev = 0`，不更新）。1.32–1.40 s 每一行的 `tau_e/tau_oh` > 1，2.16 s 和 4.0 s 两行 < 1。
- **P2**：4.0 s 检查点 `chi_e_max` < 1e-5（χ 在下限上）。(P_cond_e + P_cond_i)/P_oh ≤ 0.05。P_rad/P_oh 照实写，不作判定。

判定：

- P1 不对：停，不改代码。递推和说明的 zhib 轨迹对不上，说明 zhib 的变化另有来源，写出第一处不符的行。
- P2 的 `chi_e_max` ≥ 1e-5，或导热占比 > 0.05：停，不改代码。§0 第 3、6 条的前提不成立，写出打印，交给下一份方案。
- 都对：进 §2。

## 2. 第一片：一处改动

### 2.1 `cedes/dina/transport.py`

在 `update_zhib` 后面加两个纯函数，别的函数一个字节都不动：

```python
def edge_conduction_power(rho, T, n, chi, R, a, kappa, t_edge) -> float:
    """Conductive power in W through the last face of ``_conduction_step``.

    Same face conductance as ``_conduction_step`` on the nodal volumes of
    ``energy_step``. Evaluated on the post-step ``T``, which is the flux of the
    last implicit substep.
    """


def tau_conductive(W, p_cond_e, p_cond_i, tau_oh) -> float:
    """``tene = wen2 / (welt + wiot + 1e-8)``, ``tene <= 0 -> tepr``.

    ``dop_imp_new.f:459, 688-691``. ``1e-8`` MW is 0.01 W. The 10 s cap stays
    in ``update_zhib``.
    """
```

- `edge_conduction_power`：`dV = shell_dV(R, kappa, a, rho)`，节点体积照 `energy_step`（`:413-416`），`i = rho.size − 2`，`surf = vol[i] / max(a·dρ, 1e-8)`，`G = max(½(n[i]+n[i+1]), 1)·E_CHARGE·max(½(chi[i]+chi[i+1]), 1e-5)·surf / max(a, 1e-3)`，返回 `G·(T[i] − t_edge)`。式子逐项抄 `_conduction_step`（`:364-375`），不调用、不改它。
- `tau_conductive`：`tene = W / (p_cond_e + p_cond_i + 0.01)`；`tene <= 0` 时返回 `tau_oh`。

### 2.2 `cedes/dina/a_dina.py`

- 导入加 `edge_conduction_power`、`tau_conductive`（`:36-56` 从 `cedes.dina.transport` 导入的那一组）。
- `:434-436` 后面加 `p_cond = float("nan")`、`tau_cond = float("nan")`。
- `:681-685` 那一支改成：

  ```python
                  if int(sc.bohm_gbohm) == 0 and int(sc.key_t11) == 0 and not hmode and np.isfinite(tau_oh_step):
                      tau_oh = float(tau_oh_step)
                      p_ce = edge_conduction_power(rho, te, charge.ne, chi_e, R0, a0, kappa, t_edge)
                      p_ci = edge_conduction_power(rho, ti, charge.ni, chi_i, R0, a0, kappa, t_edge)
                      p_cond = p_ce + p_ci
                      tau_cond = tau_conductive(thermal, p_ce, p_ci, tau_oh)
                      # Upstream updates zhib only for ntay > 1. W_prev stays 0 through break_new.
                      if W_prev > 0.0 and p_oh > 0.0 and tau_oh > 0.0:
                          zhib = update_zhib(zhib, tau_cond, tau_oh)
  ```

  `te`、`ti` 是 `energy_step` 返回的新剖面，`charge`、`chi_e`、`chi_i`、`t_edge`、`R0`、`a0`、`kappa` 就是传进 `energy_step`（`:659-661`）的那几个，这时 `charge` 还没有在 `:693` 重算。`tau_e = thermal / p_oh`（`:679-680`）不动，进门的条件 `W_prev > 0.0 and p_oh > 0.0 and tau_oh > 0.0` 不动。
- `record` 里 `z_state["P_cond"] = float(p_cond)`、`z_state["tau_cond"] = float(tau_cond)`（`:456` 后面）。
- `_row` 在最后一个 `for k in range(11)` 循环之后（`:290` 后、`return row` 前）加 `row["P_cond"]`、`row["tau_cond"]`，从 `d.get(..., nan)` 读。原有列的名字和顺序不变。
- 检查点不加键：`P_cond`、`tau_cond` 是每一步重算的量，续跑时第一步就有。`zhib` 已在 blob 里。
- `chi_ohmic_scaled`、`tau_goldston`、`tau_ohmic_neo`、`update_zhib`、`energy_step`、`_conduction_step`、`bohm_gyrobohm`、`:737-762` 的椭圆支和 z_cur 补算、VS、电路、增益、`ech`、电导都不改。不加 CLI 开关。

### 2.3 测试

`tests/dina/test_ohmic_tene.py`（新建，不需要 `DINA_ROOT`）：

- (a) **边界通量等于求解器实际放掉的能量。** 造一组 ρ（`rho_grid()`）、R = 6.2、a = 1.0、κ = 1.1、抛物线 T（边界 25 eV）、平的 n、平的 χ = 0.5，取 `energy_step` 的节点体积，`q_src = 0`，调一次 `_conduction_step(…, dt = 1e-3, t_edge = 25)`。内部面的通量两两抵消，所以 Σ_{i<m} 1.5·e·n_i·vol_i·(Tn_i − T_i)/dt = −`edge_conduction_power(rho, Tn, n, chi, R, a, κ, 25)`，相对误差 ≤ 1e-10。
- (b) χ 在下限以下（χ = 1e-12）时结果和 χ = 1e-5 时相同。
- (c) `tau_conductive`：W = 1e6 J、P_e = 3e5、P_i = 2e5 W → (1e6 / (5e5 + 0.01))；P_e = P_i = 0 → 1e8 s（再经 `update_zhib` 截到 10 s，用 `update_zhib(1.0, 1e8, 1.0)` = 1.0·(¾ + ¼·10) 验证）；P_e + P_i < −0.01 → 返回 `tau_oh`。
- (d) 不动点：`update_zhib(z, τ, τ) == z`。

`pytest tests/dina -q` 全绿（原有 37 项加新的这些）。`test_ohmic_chi.py` 不改，必须仍然通过。

## 3. 回归：15MA 0–11.5 s

```bash
python -m cedes.dina --scenario $DINA_ROOT/machines/iter/15MA_40ka --end 11.5 --out runs/s0_15_zhib --checkpoint 4.0 10.40 11.20
python tools/csv_diff.py runs/s0_15_zfill/history.csv runs/s0_15_zhib/history.csv --key t_s --exact
python - <<'EOF'
import csv, math
old = next(csv.reader(open("runs/s0_15_zfill/history.csv")))
rows = list(csv.DictReader(open("runs/s0_15_zhib/history.csv")))
new = list(rows[0].keys())
print("header_ok", new == old + ["P_cond", "tau_cond"])
print("all_nan", all(math.isnan(float(r[c])) for r in rows for c in ("P_cond", "tau_cond")))
EOF
```

必须：`csv_diff` 退出码 0，2551 行，原有每一列最大绝对差 0（nan 对 nan 算相等）；唯一的 “only in” 是 `P_cond`、`tau_cond`；`header_ok True`，`all_nan True`。`summary.json` 的 `zhib_final` 和原来相同（0.45，15MA 从不更新）。任何一条不成立就停：这和 §0 第 4 条矛盾，查是哪一行哪一列先变的。墙钟约 161 s。

## 4. 重跑 ohmic 到 4.0 s

```bash
python -m cedes.dina --end 4.0 --out runs/s1b_zhib --checkpoint 1.30 2.20 4.0
python tools/csv_diff.py runs/s1_zfill/history.csv runs/s1b_zhib/history.csv --key t_s --exact --tmax 1.315
python tools/csv_diff.py runs/s1_zfill/history.csv runs/s1b_zhib/history.csv --key t_s --exact --tmin 1.315 --tmax 1.325 --ignore zhib
python tools/ramp_compare.py runs/s1b_zhib/history.csv --xmax 4 --svg docs/iter-dina-py-75ma-ohmic-s1/75ma-ohmic-s1.svg
python tools/vacuum_rail_audit.py runs/s1b_zhib/history.csv --t1 1.1
```

预测（逐条写“对”或“不对”）：

- **G1**：t ≤ 1.31 s 每一行原有的每一列和 `runs/s1_zfill` 相同。1.31 s 是 equil2 第一步，`W_prev = 0`，zhib 不更新。
- **G2**：1.32 s 这一行除 `zhib` 外原有各列相同（这一步的 χ 仍用 0.45，更新发生在 `energy_step` 之后）。`zhib` 不同。
- **G3**：1.32 s 起 equil2 每一行 `P_cond` 有限、`tau_cond` 有限且 > 0。
- **G4**（R12 的 zhib 一项）：1.31–4.0 s 每一行 zhib 在 0.02–50。这一条是预测，不是由构造保证的：不动点 W/P_cond = τ_oh 的 zhib 值事先算不出来。不对就写出越界的第一行和 zhib 的最大、最小值及时刻。
- **G5**（报告）：2.0、3.0、4.0 s 的 `tau_cond/tau_oh`，以及 `P_cond/P_oh`。预期 `tau_cond/tau_oh` 在 1 附近振荡收敛。
- **G6**（报告）：4.0 s `tau_e/tau_oh`。按 §0 第 6 条预期 ≤ 0.30，R12 的比值一项仍不过。

### 4.1 停止条件

- §1 判定为停：不进 §2。
- §2.3 有测试不过：停，不跑放电。
- §3 回归任何一条不成立：停。
- G1 或 G2 不对：停，改动碰到了 1.32 s 以前的状态，查改动。
- 任何一步抛异常（`left the vessel`、外迭代不收敛、`non-finite circuit state`）：停。写出 t、异常文字、最后三行的 `t_s,eq_mode,Ip_A,Te0_eV,zhib,tau_e,tau_oh,tau_cond,P_cond,P_oh,z_cur,dzdt`。不改 χ 下限，不给 zhib 加上下限，不改递推里的 ½，不改 10 s 截断。本片记“完成：停在 t = …”。
- 跑到 4.0 s：B1–B4、R1–R14 的数字和时段照 `cedes-iter-py-75ma-ohmic-plan.md` §4.4 填，一个都不改。G4 不对也照样填表。有不过的就记“完成，未通过”，不进 S3。

### 4.2 报告项（不作门槛）

- 1.30–1.45 s 每一行的 `t_s,zhib,tau_e,tau_oh,tau_cond,P_cond,P_oh,Te0_eV,Ip_A`，以及 2.0、2.16、3.0、4.0 s 这几行。和 `runs/s1_zfill` 同一时刻的 zhib 并列。
- 4.0 s 检查点用 §1 第二段脚本（换成 `runs/s1b_zhib/checkpoint_4.00.pkl`）打出的 `chi_e_max`、P_cond、P_rad。
- 说明原有的报告项（场零点、E_loop、Te、Zeff、P_oh、P_ech、g1/g2 偏差、十一路线圈偏差、raw/ff/excess），能算的照算。0–1.1 s 的 V1、V2a–V2e 照抄（G1 保证相同）。
- 写一句：上游 `wen2` 的离子项用 `pne`（`dop_imp_new.f:335-336`），CEDES 的 `thermal` 用 `ni`；本片 τ_E 的分子沿用 `thermal`，这一处差别没有改。

### 4.3 完成的定义

- `pytest tests/dina -q` 全绿；15MA 0–11.5 s 原有各列 0 差、两列新列全 nan；ohmic G1、G2 成立。
- `runs/s1b_zhib` 跑到 4.0 s，或者按 §4.1 停下并写出原因。
- `docs/iter-dina-py-75ma-ohmic-s1/说明.md` 末尾追加一节「zhib 用导热损失」：§1 的打印和 P1、P2，改动和上游式子（§0 第 2、3 条），§3 的回归结果，G1–G6，§4.1 的结局，§4.2 的报告项和 B/R 表。原有各节不删不改。跑到 4.0 s 才重画图。
- 提交到 `cursor/iter-dina-py-338e`。不开 PR，不合并。

## 5. 不在这一片做，留给下一份方案

- **R12 的比值：W/P_oh 被辐射卡住。** 4.0 s Zeff 4.73，击穿段 Zeff 5.14。要查的是杂质份额（`_fractions` 的 1.5 MA 切换、3.3 s Be 0.1 → 0.4）和 `q_line`、`cool_cap` 的用法，不是 χ。
- **B2**：1.3 s Ip 只有参考的 44%。先只读核对 1.200→1.202 s 交接处 ψ_p 和 L_p 的不一致（`a_dina.py:739-743` 的 `step_with_plasma`、`:196` 的 `psi_p = lp·Ip + Mp·I`）以及 1.098–1.2 s 的 `tpl` 斜坡。
- **B4**：椭圆支结束条件 `t < 1.5` 在浮点累加下多走一行，要连同 15MA 的 1.5000000000000004 s 一起定。
- **R3** 的 1.200→1.202 s 跳变，**R4、R5、R8** 的自由边界接手段，**R11** 的线圈偏离 `scr_data`，**R1**。
- 1.200–1.278 s 椭圆行的 z_cur 仍是 nan；自由边界之后回到椭圆支。

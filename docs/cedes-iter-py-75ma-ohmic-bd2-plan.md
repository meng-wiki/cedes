---
cursor:
  subagentId: "bc-513680f6-7d8c-5a52-8ef8-6e5798b3f7e9"
---

# CEDES ITER 纯 Python：7.5MA_30ka_ohmic 第四份方案（击穿段：自由边界之后又回到椭圆支）

对象：`meng-wiki/cedes` 分支 `cursor/iter-dina-py-338e`，基于 `5ec0fa7`。`5ec0fa7` 和 `eade75e` 的代码相同，只多了两份文档，所以下文 CEDES 行号对两者都成立。上游只读：`iterorganization/DINA-IMAS` `release/3.4@91f28d3`，场景 `machines/iter/7.5MA_30ka_ohmic`。数字以 `docs/iter-dina-py-75ma-ohmic-s1/说明.md` 末节「1.50 s 停止的读数」为准。

本文只是计划。本轮不改仿真代码、不跑放电、不开 PR。

## 约束（不变）

只写 Python。不写 C++/Fortran，不改 Fortran，不调用 libdina，不开粒子方程。不拟合电导，不加 ECCD，不改 `ech.dat`。不重调增益，不钉线圈电流，不用线圈电流去凑闭合面，VS3 不除以 4。B、R 两类门槛的数字和时段都不放宽。不合并，不开 PR。单次测试墙钟 ≤ 20 分钟。

上一份方案的 `--ellipse-hold 1.199` 不做。它的理由是 P1：从第一次接受 `found` 起椭圆支一直在走，z_cur 一直是 nan。读数表明 P1 不对，这个理由不存在了。

## 0. 结论

1. **1.200 s 那一行的 z_cur 是 nan，因为椭圆支接受 `found` 时不算电流中心。** 记在 1.200 s 的是从 t = 1.198 s 起步的那一步（`record` 在 `t += dt` 之后，`a_dina.py:776, 809-813`）。这一步 t + dt = 1.2000000000000002 ≥ 1.2，`a_dina.py:731` 选椭圆支。`a_dina.py:744` 的接受条件成立（a = 1.404748 m > 0.3），于是 `geo = found`（`:745`）。`found` 来自 `ptoke.boundary_geometry`，它返回的 `EqResult` 写死 `r_cur = z_cur = nan`（`ptoke.py:346`）。椭圆支随后只补 `geo.j = jg`（`:746`），不调用 `current_center`。另外两处都会调用：放入等离子体时（`a_dina.py:543`），自由边界的 `ptoke.picard_update`（`ptoke.py:471`）。所以这一行的 z_cur 是 nan。同一行 dzdt = 0，因为这一步的 `drive`（`a_dina.py:729`）在平衡更新之前调用，拿到的是上一步的 z_cur = 0。
2. **1.202–1.210 s 走自由边界，因为 `a_dina.py:731` 的第二个子句要求 a ≤ 0.55。** 从 t = 1.200 s 起步时 `geo.a` = 1.404748 m，第一个子句 `t + dt < 1.2` 不成立，第二个子句也不成立，于是走 `else`，进入 `equil_step`（`:754-759`）。z_cur 由 `picard_update` 写成有限值。接下来四步起步时 a = 2.115、1.635、1.131、0.715 m，都大于 0.55，所以都走自由边界。从 t = 1.210 s 起步时 a = 0.446394 m ≤ 0.55，`diverted` = 0，t = 1.21 < 1.5，三个条件都成立，又回到椭圆支，记在 1.212 s。
3. **z_cur 从 1.212 s 起又是 nan，是因为回到了椭圆支，原因和第 1 条相同。** 1.212 s 那一步 `found.a` = 0.4109 m > 0.3，被接受，z_cur 又被设成 nan。之后每一步都走椭圆支，没有路径再写 z_cur。几何从 1.222 s 起不变。按代码，椭圆支只在接受 `found` 时改 `geo`，所以 1.222 s 以后每一步的 `found` 不是 None 就是 a ≤ 0.3（history 里没有 `found` 本身，这一条是从代码推出的）。
4. **dzdt 的 nan 来自单位延迟。** `VSControl.step`（`kmc.py:266-298`）的 dz/dt 是 `(z_cur − z_ud)/dt_ud`，然后把 `z_ud` 改成这一步的 z_cur（`kmc.py:276-277`）。一次 nan 输入会连续污染两步。实际数也是这样：1.202 s 的步拿到 z = nan，1.204 s 的步拿到的 `z_ud` 是 nan，这两行都是 nan；1.206–1.212 s 的 dzdt 有限（35.975、16.535、7.170、1.465 s⁻¹）；1.212 s 起 z_cur 每步都是 nan，所以 dzdt 从 1.214 s 起一直是 nan。说明里的数和这一条一致。任务里写的“1.202 s nan，然后 35.98…”漏了 1.204 s 也是 nan，这里按说明写。
5. **Ip 从 1.310 s 起是 nan，因为 nan 进了 VS 的状态。** t_s ≤ t_2d = 1.3 s 时 `kmc.py:282-284` 让 u = 0，`kmc.py:291-294` 让增益为 0，所以 V_VS1、V_VS3 是 0（P2）。记在 1.310 s 的那一步，`drive(t=1.30, dt=0.01)` 用 t_s = 1.31 调 `kmc.step`（`a_dina.py:469`）。这时 `u[0] = last_dzdt = nan`，`y = C x + D u` 和 `x = A x + B u` 都变成 nan（`kmc.py:285-286`），`np.clip` 保留 nan，所以 V_VS1、V_VS3 和每匝电压都是 nan。`step_with_plasma` 解出的 I、Ip 也就是 nan。VS 的状态 x 被永久污染，之后即使 z_cur 变回有限也恢复不了。
6. **几何没有变成非有限值，而是停住了。** 1.310–1.500 s 的 Rmin、Rmax、a 一直是 7.7706、8.3721、0.3008 m（P3）。Ip 变成 nan 以后，`jg *= abs(Ip)/tot` 和 `trial` 都是 nan，`found` 是 None，或者 `found.a > 0.3` 不成立（和 nan 比较结果是 False），所以走 `:749-751`，`geo` 保持不变。从 1.222 s 起几何就已经不变（第 3 条）。只有 Lp_Ip 这一列因为 Ip 是 nan 而变成 nan。
7. **P4 不成立：1.200→1.202 s 的 |ΔIp| = 0.109 MA 不是“边界外移、电感变大、Ip 下降”。** 这一步 Ip 是从 61054 A 涨到 170009 A。按读数，Lp_li05 只从 1.1719×10⁻⁵ 降到 1.1001×10⁻⁵ H，降得很少，解释不了 Ip 涨 2.8 倍。代码给出的原因在交接处：记在 1.200 s 的那一步，`step_with_plasma`（`circuit.py:25-51`）用接受前的几何算 L_p，也就是 `_lp(5.88, 0.50, li)`（`a_dina.py:733`，li = 0.5 时是 2.0646×10⁻⁵ H），并按这个 L_p 返回 `psi_p`（`circuit.py:50`）。然后 `geo` 换成 `found`，R_geo = 5.50 m，a = 1.40 m，`psi_c`、`psi_p` 不重算。下一步 `_one_equil` 第一次外迭代用 `_lp(5.50, 1.40, li)`（`a_dina.py:118`，li = 0.5 时是 1.1719×10⁻⁵ H），左边的 L_p 少了 43%，右边还是旧的 ψ_p，所以 Ip 跳上去。只算 L_p 这一项，li = 0.5 时是 61054 × 2.0646/1.1001 ≈ 1.15×10⁵ A。剩下的部分要看 M_p·I 和真实的 li，history 没有记这两列，**这一段的大小没有核实**。只有 1.202–1.210 s 符合“边界外移、Lp 变大、Ip 下降”：Rmin 从 4.10 m 走到 7.48 m，Lp_li05 从 1.10×10⁻⁵ 升到 3.19×10⁻⁵ H，Ip 从 170 kA 降到 68.6 kA。1.212–1.300 s 几何不变，Ip 从 69 kA 升到 92.5 kA。B2 偏低的原因 (b) 不成立，说明里已经这样写。本文不改交接处的 ψ_p，理由见 §4。
8. **下一片只改一处：自由边界一旦开始，就不再回椭圆支。** 第二段 nan（第 3–6 条）是因为 `a_dina.py:731` 允许自由边界之后又回到椭圆支。上游 `n_matlab_kav.f` 的切换是单向的：`:642-645` 在 `tt > t_end − tay/2` 时置 `key_equil = 0`、`i_en2 = 1`；`key_equil = 3` 只在 `:222` 自增后 `i_en2 == 1` 的那一次赋值（`:225-226`），也就是首次调用，之后不会再置回（`release/3.4@91f28d3`，只读核对）。这一改不引入新常数。它只影响“旧代码在自由边界之后又选椭圆支”的步。如果 15MA 0–11.5 s 的 history 里从来没有出现这样的步，15MA 的每一列就由构造不变（§1 先只读核对，§3 再跑回归确认）。

## 1. 第 0 步：只读核对，不跑

在 nkuai 上读已有的 `runs/s1_ohmic/history.csv` 和 15MA 的 `runs/s0_15_v2/history.csv`。`history_dt = 0`（`a_dina.py:368`），每一步都有一行，所以 `eq_mode` 序列就是每一步走的分支。

```bash
python - <<'EOF'
import csv, math
def seq(path):
    rows = list(csv.DictReader(open(path)))
    first_free = next((i for i, r in enumerate(rows) if r["eq_mode"] == "free"), None)
    back = [] if first_free is None else [r for r in rows[first_free:] if r["eq_mode"] == "ellipse"]
    zn = [r for r in rows if r["eq_mode"] == "ellipse" and float(r["t_s"]) >= 1.2 and not math.isfinite(float(r["z_cur"]))]
    print(path)
    print("  rows", len(rows), "first_free_t", None if first_free is None else rows[first_free]["t_s"])
    print("  ellipse_after_free", len(back), "first", back[0]["t_s"] if back else None,
          "last", back[-1]["t_s"] if back else None)
    print("  ellipse_rows_t>=1.2_with_nan_z", len(zn), "first", zn[0]["t_s"] if zn else None)
    for r in rows:
        t = float(r["t_s"])
        if 1.196 - 1e-6 <= t <= 1.216 + 1e-6:
            print("  ", ",".join(r[c] for c in ["t_s", "eq_mode", "Ip_A", "Rmin_m", "Rmax_m", "a_m",
                                               "diverted", "z_cur", "dzdt", "V_VS3", "V_VS1"]))
seq("runs/s1_ohmic/history.csv")
seq("runs/s0_15_v2/history.csv")
EOF
```

预测（逐条写“对”或“不对”，原样贴进说明的新一节「自由边界之后回到椭圆支」）：

- **Q1**（ohmic）：`first_free_t` = 1.202；`ellipse_after_free` = 65（1.212–1.300 s 每 2 ms 一行共 45 行，加 1.310–1.500 s 每 10 ms 一行共 20 行），first = 1.212，last = 1.500。行数不同就写实数，不作判定依据。判定依据只是 `ellipse_after_free > 0` 且 first = 1.212。
- **Q2**（ohmic）：1.196–1.216 s 的打印和说明末节一致（1.200 ellipse、1.202–1.210 free、1.212 起 ellipse）。
- **Q3**（15MA）：`ellipse_after_free` = 0。
- **Q4**（15MA）：只报告 `first_free_t` 和 `ellipse_rows_t>=1.2_with_nan_z`，不作判定。如果后者大于 0，说明 15MA 在 1.2–1.5 s 也接受过 `found`，z_cur 是 nan；它的 t_2d = 3.5 s，那时 VS 输入还是 0，所以不在本片处理。

判定：

- Q1、Q2、Q3 都对：进入 §2。
- Q1 或 Q2 不对：停，不改代码，把打印写进说明，交给下一份方案。
- Q3 不对（15MA 也有自由边界之后的椭圆步）：停，不改代码。同一个回退在 15MA 也起作用，改动会动 15MA 的列。写出这些行的 t_s 和 §1 的列，交给下一份方案。

## 2. 第一片：一处改动

### 2.1 改动：`cedes/dina/a_dina.py`

- 新增模块级纯函数，放在 `_lp` 后面，条件和现在第 731 行逐字相同，只多一个锁存：

  ```python
  def _ellipse_step(t: float, dt: float, diverted: bool, a: float, free_started: bool) -> bool:
      if free_started:
          return False
      return t + dt < 1.2 or not diverted and a <= 0.55 and t < 1.5
  ```

- `run` 里在 `hmode = False`（`:550`）前加 `free_started = False`。restart 分支（`:558-586`）里加 `free_started = bool(restart_blob.get("free_started", False))`。旧检查点没有这个键时取 False，和现在的行为相同。
- 第 731 行改成 `if _ellipse_step(t, dt, geo.diverted, geo.a, free_started):`。第 730 行的注释后面加一句：上游 `key_equil` 置 0 后不再回到 `ptoke0`（`n_matlab_kav.f:642-645`）。
- `else` 支里 `eq_mode = "free"` 之后加 `free_started = True`。
- 检查点字典（`:787-802`）加 `"free_started": bool(free_started)`。
- 不加 CLI 开关，不加 run 参数，`summary.json` 不加键，history 不加列。z_cur 的补算、交接处的 ψ_p、`found.a > 0.3`、0.55、1.5、VS、电路、热导、`ech`、增益都不改。别的文件只新建一个测试。

### 2.2 测试

`tests/dina/test_free_latch.py`（新建，不需要 `DINA_ROOT`），只测 `_ellipse_step`：

| t | dt | diverted | a | free_started | 期望 |
| --- | --- | --- | --- | --- | --- |
| 1.1980000000000002 | 0.002 | False | 0.5 | False | True |
| 1.1 | 0.002 | False | 1.4 | False | True（`t + dt < 1.2`） |
| 1.2000000000000002 | 0.002 | False | 1.404748 | False | False |
| 1.2100000000000002 | 0.002 | False | 0.446394 | False | True（现在的回退） |
| 1.2100000000000002 | 0.002 | False | 0.446394 | True | False（锁存） |
| 1.2100000000000002 | 0.002 | True | 0.4 | False | False |
| 1.5000000000000002 | 0.01 | False | 0.3 | False | False |

`pytest tests/dina -q` 全绿（原有 36 项加新的这一项）。

### 2.3 回归

```bash
python -m cedes.dina --scenario $DINA_ROOT/machines/iter/15MA_40ka --end 11.5 --out runs/s0_15_latch --checkpoint 4.0 10.40 11.20
python tools/csv_diff.py runs/s0_15_v2/history.csv runs/s0_15_latch/history.csv --key t_s --exact
```

每一列的最大绝对差都必须是 0（nan 对 nan 算相等）。不是 0 就停：这和 §1 的 Q3 矛盾，查是哪一行先变的。

## 3. 重跑 ohmic 到 4.0 s

```bash
python -m cedes.dina --end 4.0 --out runs/s1_latch --checkpoint 1.30 2.20 4.0
python tools/csv_diff.py runs/s1_ohmic/history.csv runs/s1_latch/history.csv --key t_s --exact --tmax 1.2105
python tools/ramp_compare.py runs/s1_latch/history.csv --xmax 4 --svg docs/iter-dina-py-75ma-ohmic-s1/75ma-ohmic-s1.svg
python tools/vacuum_rail_audit.py runs/s1_latch/history.csv --t1 1.1
```

预测（逐条写“对”或“不对”）：

- **P5**：t ≤ 1.210 s 的每一行每一列和 `runs/s1_ohmic` 相同。锁存只改变从 t = 1.210 s 起步的那一步及以后。
- **P6**：1.202 s 起没有 `eq_mode = ellipse` 的行；1.212 s 那一行是 `free`。
- **P7**：1.202 s 到最后一行，z_cur 每行有限。dzdt 在 1.202、1.204 s 仍是 nan（1.200 s 的 found 行没变，见 §0 第 4 条），1.206 s 起每行有限。
- **P8**：如果跑过了 1.31 s，1.310 s 那一行的 V_VS1、V_VS3、Ip 都有限。

V1、V2a–V2e 的数照抄，不重新判（0–1.1 s 由 P5 保证相同）。

### 3.1 停止条件

- §1 判定为停：不进 §2。
- §2.3 回归不是 0 差：停。
- P5 不对：停，锁存碰到了 1.210 s 以前的状态，查改动。
- P6 或 P7 不对：停。写出第一行不符合的 t_s 和 §1 的列。
- 1.210 s 以后任何一步抛异常（`left the vessel`、外迭代不收敛、`non-finite circuit state`）：停。写出 t、异常文字、最后三行的 §1 列以及 `lim_R`、`lim_Z`、`kappa`、`Z_m`。不改求解器，不改 0.55 或 0.3，不用线圈电流凑闭合面，不加回退。这个结果是可能的：1.202–1.210 s 的自由边界已经从 Rmin = 4.10 m 走到 7.48 m，a 从 2.11 m 降到 0.446 m，z_cur 从 0.222 m 升到 0.344 m。锁存只让这条轨迹继续用自由边界算下去，不会让它停住。这时本片记为“完成：nan 链断开，停在 t = …”，交给下一份方案。
- 跑到 4.0 s：B1–B4、R1–R14 的数字和时段照 `205b068` §4.4 填，一个都不改。B、R 不过就记“完成，未通过”，不进 S3。

### 3.2 报告项（不作门槛）

- 1.196–1.230 s 每行的 §1 列，以及 `Rmin_m`、`Rmax_m`、`a_m`、`kappa`、`lim_R`、`lim_Z`。
- 1.200→1.202 s 的 |ΔIp|。P5 成立时它仍是 0.108955 MA，因为这一步没有变。写一句：这个跳变来自交接处 ψ_p 和 L_p 不一致（§0 第 7 条），本片不改。
- 1.3 s 的 Ip，与 scr_data 的 0.209 MA 对比。
- 说明原有的报告项（场零点、E_loop、Te、Zeff、P_oh、g1/g2 偏差、线圈偏差、raw/ff/excess），能算的照算。

### 3.3 完成的定义

- `pytest tests/dina -q` 全绿；15MA 0–11.5 s 回归 0 差；ohmic `t ≤ 1.210` s 0 差。
- `runs/s1_latch` 跑到 4.0 s，或者按 §3.1 停下并写出原因。
- `docs/iter-dina-py-75ma-ohmic-s1/说明.md` 末尾追加两节：「自由边界之后回到椭圆支」（§1 的打印和 Q1–Q4）和「自由边界锁存」（改动、`n_matlab_kav.f:222-226, 642-645` 的出处、P5–P8、§3.1 的结局、§3.2 的报告项和 B/R 表）。原有各节不删不改。跑过 1.50 s 才重画图，否则写“图未重画”。
- 提交到 `cursor/iter-dina-py-338e`。不开 PR，不合并。

## 4. 不在这一片做，留给下一份方案

- **交接处的 ψ_p。** 椭圆支在接受 `found` 的那一步用旧几何的 L_p、M_p 返回 `psi_c`、`psi_p`（`a_dina.py:733-736`），换几何后不重算（`:745-748`），下一步自由边界用新几何的 L_p 解电路（`a_dina.py:118-121`）。这是 1.200→1.202 s Ip 跳 0.109 MA 的代码原因（§0 第 7 条），但大小没有核实，而且改它就是改电流的处理方式。下一份方案先加只写记录列（每步实际用的 `lp`、`Mp @ I`、`li`），再决定。
- **`found` 的 z_cur 是 nan**（`ptoke.py:346`，`a_dina.py:745-746`）。锁存以后，ohmic 只在 1.200 s 那一行出现，在 t_2d 之前，VS 输入是 0，所以没有后果。直接在 `:745` 后补 `current_center` 会让 15MA 1.2–1.5 s 的 z_cur、dzdt 两列从 nan 变成有限值（如果 §1 的 Q4 大于 0），所以不放在这一片。
- **1.200 s 的 `found` 本身。** a = 1.40 m，Rmin = 4.10 m 贴着内壁（`lim_R` = 4.105 m），是 61 kA 的椭圆电流加外场解出的最外闭合面，不像等离子体边界。它为什么被当成平衡边界、自由边界为什么在 5 步里把 Rmin 推到 7.48 m，本文都没有解释。
- 1.098–1.2 s 上游按固定斜坡给 `tpl`、CEDES 解电路（上一份方案 §0 第 3 条 (a)）；击穿段 Te0、Zeff 偏高；`P_ech` 恒为 1 MW。都不在本片。

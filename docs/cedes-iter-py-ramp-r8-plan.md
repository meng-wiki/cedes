---
cursor:
  subagentId: "bc-38646b30-b3b4-5bd6-8c00-0b5c44e63297"
---

# CEDES ITER 纯 Python 爬升：第八轮实现方案（15MA_40ka）

对象：`meng-wiki/cedes` 分支 `cursor/iter-dina-py-338e`，基于 `ea32eca`（r7 之后的意见，叠在 `e28176e` 上）。`cedes/dina/` 的代码和 r6 `7748e23` 相同。下文 CEDES 行号都指 `ea32eca`。上游只读：`iterorganization/DINA-IMAS` 提交 `d68cd639a023`，上游行号都指这个提交。`ref_simulator` 的 DINA-IMAS 是 mengwq 分支，不作依据。

依据：同目录 `cedes-iter-py-ramp-next-advice.md`（下称“意见”）、`iter-dina-py-ramp-r7/说明.md`、`cedes-iter-py-ramp-r6-plan.md` §2（G20、G43/G75 原表）。

约束：只写 Python，不写 C++/Fortran，不调用、编译或链接 DINA/libdina。不拟合电导，不加 ECCD。不把线圈电流设成 `scr_data`（P1.4 那一次平衡只作诊断，不进运行）。VS3 不再除以 4。不靠饱和电压钉线圈电流。不给 Lim、Div、VS 矩阵或任何通道乘系数，不给间隙反号，不给间隙加限速或滤波，锁存切换不加无扰切换。不改 `e2_Gain`、3.3 MA 锁存阈值、`ref_ramp`、`max_VS_lim`。单次测试墙钟 ≤ 20 分钟。验收数一律不放宽。

## 0. 本轮目标和停止规则

目标：0–20 s 过 G20（§4），然后跑到 75 s 过 G43/G75。

路线就是意见的优先级，一轮内按下面的顺序做完：

1. **P1.1** 从 3.5 s 起每步记录带符号 g1、g2，不送进控制器。同一次运行里把不截壁的上游版本（P1.2）也记下来。0–11.5 s 一次运行。
2. **P1.2** 锁存后控制改用不截壁的上游分界面。从 11.20 s 检查点续跑到 20 s。
3. **P1.3** 只在 11.20 s 不截壁的 |g2| > 0.13 m 时做：锁存前 g5 按分界面量。会改变 0–11.2 s，需要一次 0–20 s 全程运行。
4. **P2.1** 电流中心在边界格上按面积分数加权。会改变 0–11.2 s，需要一次 0–20 s 全程运行。
5. **G20**：用最后选定的开关组合跑一次 0–20 s 全程。过了才跑 0–75 s。

停止规则：

- **R8a 的回归不过**（§1 验收第 1 条）就停下来查 bug，后面的都不做。
- **任何一项改动让 0–11.2 s 的门槛不过**（§2 P1.3 验收第 1 条），就把这一项的开关关掉，写进说明，接着做下一项。不靠调参硬过。
- **G20 不过就停在诊断。** 不跑 0–43 s，也不跑 0–75 s。把 §4 的表逐项照实填上，加上 §3 的诊断数字，就算本轮结束。不为了画到 75 s 放宽任何容差。

## 1. 实现者第一步：P1.1，从 3.5 s 起记带符号 g1、g2，不进控制

**先改代码，再马上后台启动 R8a，边跑边写 P1.2 到 P2.1 的代码和测试。**

### 1.1 `cedes/dina/ptoke.py`

1. `EqResult` 增加字段 `z_top: float = nan`。`boundary_geometry` 第 336 行已经算了 `zmax`，在第 342–350 行的构造里加 `z_top=zmax`。这只是多存一个已有的数，不改任何计算。
2. 把 `gaps` 第 579–595 行的带符号部分拆成纯函数 `signed_div_pair(em, eq, points, mode) -> (g1, g2, info)`，**不写 `eq.sep_n`**。`mode` 取 `"clip"`（现有的 `separatrix_polylines`）或 `"upstream"`（§2 P1.2 的新函数）。`info` 是一个 dict：`n_pts`，以及外腿、内腿的出壁点 `sp_out=(R,Z)`、`sp_in=(R,Z)`。
   - 出壁点只在 `"clip"` 下算：在 `separatrix_polylines` 返回的各段中，取每段两个端点里 Z < x_z − 0.05 m 的那些。R 最大的那个是外腿 `sp_out`，R 最小的那个是内腿 `sp_in`。找不到就是 NaN。
3. `gaps(em, eq, points=None, signed=True, mode="clip")` 改成调用 `signed_div_pair`，然后照旧写 `eq.sep_n`。`signed=False` 的路径一字不改。默认参数下，返回值和 `eq.sep_n` 都和现在逐位相同。

### 1.2 `cedes/dina/a_dina.py::run`（第 523–541 行）

控制量那条路一字不动：`use_signed`、`raw = gaps(em, geo, signed=use_signed)`、`held_g12`、`gap4` 都照旧。这样 0–11.20 s 的 `g1`、`g2` 列也和 r6 逐位相同，可以连这两列一起做回归。

在第 539 行 `z_state["gap_hold"]` 之前加纯记录：

```python
nan2 = (float("nan"), float("nan"))
if t >= t_2d - 1e-12:
    s1, s2, sinfo = signed_div_pair(em, geo, None, "clip")
    u1, u2, _ = signed_div_pair(em, geo, None, "upstream")
else:
    s1 = s2 = u1 = u2 = float("nan")
    sinfo = {"sp_out": nan2, "sp_in": nan2}
z_state["g_sep"] = (s1, s2)
z_state["g_up"] = (u1, u2)
z_state["x_r"], z_state["x_z"] = float(geo.x_r), float(geo.x_z)
z_state["dpsi_sep"] = float(geo.psi_sep - geo.psi_b)
z_state["sp_out"], z_state["sp_in"] = sinfo["sp_out"], sinfo["sp_in"]
```

这两次调用只读 `geo`，不改 `geo`，不改 `held_g12`，也不进 `gap4`。

### 1.3 `a_dina.py::_row`（第 207–241 行）

在第 228 行 `sep_n` 之后加新列：`g1_sep`、`g2_sep`（截壁，带符号）、`g1_up`、`g2_up`（不截壁，带符号）、`x_r`、`x_z`、`dpsi_sep`、`sp_out_R`、`sp_out_Z`、`sp_in_R`、`sp_in_Z`。`z_state` 里没有的写 NaN。老列一个都不改名、不改顺序。

### 1.4 运行入口和检查点

- `a_dina.py::main`（第 654–671 行）加开关：`--checkpoint`（可以给多个浮点数）、`--restart`，以及后面三项用的 `--div-gap {clip,upstream}`、`--g5-sep`、`--paint-frac`。三个物理开关的默认值都是 r6 行为（`clip`、关、关），一直到本轮最后才按 §4 改默认值。
- `run()` 增加同名关键字参数并往下传：`div_gap="clip"`、`g5_sep=False`、`paint_frac=False`。
- 检查点 blob（第 591–603 行）加 `"held_g12": list(held_g12)`。续跑时（第 422–444 行）把它读回来，读不到就用 `[0.0, 0.0]`。现在续跑时 `held_g12` 会从 0 重新开始，第一步要是没量到 g1、g2，就会和全程运行不一样。

### 1.5 `tools/csv_diff.py`

现在是按 `t_ms` 对齐，读不了 `history.csv`。加两个开关：`--key`（默认 `t_ms`，可以设成 `t_s`，按 `round(t, 6)` 对齐），`--tmax`（只比 key ≤ tmax 的行）。不加开关时行为不变。

### 1.6 测试（`pytest tests/dina -q` 全绿）

- `tests/dina/test_kmc_vs.py::test_prelatch_ignores_g12`：用真实 KMC 矩阵（照 `test_vs3_upstream_chain` 的取法），`tdiv` 为 None、Ip = 3.0 MA，`gap4[0:2]` 分别取 (0, 0) 和 (0.7, −0.9)，其余输入相同。连调 20 次，两组输出逐位相同。这一条就是“记录不进控制”的保证（`kmc.py:124-128`）。
- `tests/dina/test_gaps_signed.py::test_signed_pair_no_side_effect`：`signed_div_pair` 调用前后 `eq.sep_n` 不变；`gaps(..., signed=True)` 的结果和 `signed_div_pair(..., "clip")` 相同。

### 1.7 R8a：0–11.5 s（约 3 分钟）

```bash
python -m cedes.dina --end 11.5 --out runs/r8a --checkpoint 10.40 11.20 11.43
```

**验收：**

1. 0–11.20 s，r6 的每一列（包括 `g1`、`g2`、`sep_n`）和 `runs/r6_p11/history.csv` 的最大绝对差都是 0：
   `python tools/csv_diff.py runs/r6_p11/history.csv runs/r8a/history.csv --key t_s --tmax 11.20 --exact`
   新列只出现在一边，不算差。
2. 11.23 s 起，凡是 `g1_sep`、`g2_sep` 有值的步，`g1_sep == g1`、`g2_sep == g2` 逐位相同（锁存后控制用的就是截壁版本）。
3. 11.22 → 11.23 s：|Δg1_sep| ≤ 0.03 m，|Δg2_sep| ≤ 0.06 m。r6 用的定义在这一步换了，所以跳了 0.441 m、0.381 m。本轮的记录列在锁存前后定义不变，应该是连续的。
4. 说明里给一张表：3.5、5、7、9、10、11、11.20、11.22 s 的 `g1_sep`、`g2_sep`、`g1_up`、`g2_up`、`x_r`、`x_z`、`dpsi_sep`、`sp_out_R/Z`。另给 |g2_sep|、|g2_up| 第一次超过 0.05 m 和 0.13 m 的时刻。这两个数分别是意见 §0 表里 Div 块、Lim 块的线性区。

**R8a 跑的时候并行做：**

- P2.0（§3），只读已有 history。
- 写 §2 P1.2、P1.3 和 §3 P2.1 的代码和单元测试，三个开关都先默认关。

## 2. P1：锁存时 g1、g2 的误差

### P1.2 分界面折线照 `separ_coor` 来：不截壁，不按 X 点筛

上游怎么做：`neq0_sep_lim_32.f:6068-6145`。在整张网格上取 ψ = psep 的等值线（`fluxcont`），凡是超过 2 个点的曲线都要。只去掉 Z > zsepup + 0.99·dy 的点，然后把所有曲线首尾接成一个数组 `x_sep`。zsepup = max(zsep, zmax)（`:4213-4216`），也就是 X 点的 Z 和边界最高点的 Z 取大的那个。`get_gaps_s_c`（`g_gaps_rus.f:87-143`）找最近顶点时从第 2 个点起，相邻两点距离超过 2·delta0 的段跳过，所以不同曲线接头处那一段自然被跳过。上游每步都这样算，锁存前后不换定义（`a_dina.f:438-442`）。

**文件和函数：** `cedes/dina/ptoke.py`

- 新增 `separatrix_points_upstream(em, psi, level, z_up) -> np.ndarray`：
  - contourpy 在整张网格上取 `level` 的线，`line_type="Separate"`，和第 474–480 行的取法相同。
  - 每条超过 2 个点的线都要。
  - 每条线里去掉 Z > z_up + 0.99·dZ 的点，然后按顺序首尾拼成一个 (N, 2) 数组。
  - 不做限制器截断，不要求离 X 点 2 格以内。
  - 原来的 `separatrix_polylines` 保留，作 `"clip"` 用。
- `signed_div_pair(..., mode="upstream")` 的取值：
  - 有下鞍点时，`level = eq.psi_sep`，`z_up = max(eq.x_z, eq.z_top)`。
  - 没有下鞍点时，上游的 psep 取限制器值，这里取 `level = eq.psi_b`，`z_up = eq.z_top`。所以 3.5 s 起 `g_up` 每步都有定义。
  - 调用 `_signed_div_gap([arr], ..., first=1)`。`_signed_div_gap` 加一个关键字参数 `first=0`：最近顶点的循环从 `arr[first:]` 开始，对应上游 `do j=2,n_sep`。默认 0，`"clip"` 的结果不变。
- `a_dina.py::run`：`div_gap == "upstream"` 时，第 527 行在 `use_signed` 为真的那些步用 `gaps(em, geo, signed=True, mode="upstream")`。锁存前仍走无符号（反正不进控制），这样 0–11.20 s 和 R8a 逐位相同，可以直接从 11.20 s 检查点续跑。

**测试（`tests/dina/test_gaps_signed.py`）：**

1. `test_upstream_no_clip_continuous`：用 `_field_gaps` 那套合成鞍点场，让外腿以 15° 斜穿一段直壁，X 点每次移 1 cm，共移 20 次。断言两件事：不截壁时相邻 |Δg2| ≤ 3 cm；截壁版本至少有一步 |Δg2| > 3 cm。后一条用来说明为什么要换。
2. `test_sep_cut_above_zup`：Z > z_up + 0.99·dZ 的点都被去掉，限制器外的点保留。
3. `test_upstream_first_vertex_skipped`：最近点正好是数组第 0 个点时，`first=1` 的结果取第 1 个点或垂足，和 `first=0` 不同。

**R8b：从 R8a 的 11.20 s 检查点续跑到 20 s，加 `--div-gap upstream`（约 3 分钟）**

```bash
python -m cedes.dina --end 20 --out runs/r8b --restart runs/r8a/checkpoint_11.20.pkl \
  --div-gap upstream --checkpoint 11.43
```

先做一次续跑自检：用同一个检查点、`--div-gap clip` 跑到 11.5 s，和 R8a 的 11.20–11.5 s 逐位相同。不相同就先修续跑，不往下走。

**R8b 验收（锁存相关的门槛，§4 前四行）：**

1. 锁存那一步 |g1_up| ≤ 0.13 m，|g2_up| ≤ 0.13 m。目标 ≤ 0.05 m。
2. 锁存后 0.5 s 内，每路主电源连续顶限幅 ≤ 50 ms，也就是 `rail_i` 连续为 1 的步数 ≤ 5。
3. 11.20–20 s 内 g1、g2（控制量）相邻步 |Δ| ≤ 0.3 m。
4. 照 G20 全表填数。

**分支判断，看 R8a 在 11.20 s 的 `g2_up`：**

- **A：|g1_up(11.20)|、|g2_up(11.20)| 都 ≤ 0.13 m。** 偏差主要来自截壁这种测量方式。保留 `--div-gap upstream`，跳过 P1.3、P1.4，直接做 §3。
- **B：仍然 > 0.13 m。** 偏差是真实存在的。`--div-gap upstream` 照样保留，因为这是对齐上游。接着做 P1.3，并在 P1.3 的运行期间做 P1.4 诊断。

### P1.3 锁存前 g5 按分界面量（只在 B 时做；会改变 0–11.2 s）

上游怎么做：`get_gaps_b` 先按边界算一遍，`get_gaps_45` 把 gaps(4) 重置成 1e5（`g_gaps_rus.f:551-553`），再按 `x_sep` 量一遍。最近顶点从 j = 2 起，只算朝磁轴一侧（`scal ≥ 0`，`:556-569`），然后在 `:609-708` 求垂足。g4 仍量到边界。

**文件和函数：** `ptoke.py::gaps`

- `g5_sep=True` 时，第 4 个测点（`_GAP_R[3], _GAP_Z[3]`，也就是 KMC 的 g5）改用 `separatrix_points_upstream` 的数组。逐行照搬 `:556-569` 的最近顶点和 `:609-708` 的垂足，`scal < 0` 的顶点和垂足都不要。
- g4 不动。没有下鞍点时，`level = psi_b`，结果和 LCFS 相同。
- `gaps` 新增关键字参数 `g5_sep=False`，`a_dina.py::run` 第 527 行把开关传进去。锁存前、锁存后都用这个定义。

**测试：**

- `test_g5_on_separatrix`：限制位形的合成场，g5 等于到 ψ_sep 那条线朝磁轴一侧的距离，并且比到 LCFS 的小。
- `test_g5_diverted_same`：偏滤位形（ψ_x = ψ_b）时，和旧算法相差 ≤ 1e-9 m。

**R8c：0–20 s 全程，`--div-gap upstream --g5-sep`，checkpoint 10.40 11.20 11.43（约 5 分钟）**

**验收：**

1. 0–11.2 s 的门槛：3.5–11.2 s Ip 均方根 ≤ 0.10 MA（r5 是 0.089）；11 s 时 Ip ≥ 3.20 MA；4–11.2 s |z_cur| ≤ 0.40 m；11 s 时 Rmin − g6 ≤ 0.02 m。
2. 锁存时 |g1_up|、|g2_up| 比 R8b 小。目标 ≤ 0.13 m。
3. 第 1 条不过，就关掉 `--g5-sep`，回到 R8b 的配置，并在说明里写出来。

### P1.4 仍偏时把偏差分摊到各路线圈（只在 B 时做，只作诊断，不跑仿真，≤ 20 分钟）

- **文件：** 新建 `tools/gap_audit.py`，提供 `--coil-jacobian CHECKPOINT`。
- **做法：**
  - 读 11.20 s 检查点，固定 `geo.j`。
  - 11 路线圈各加 +10 kA·匝，每路调一次 `_solve_painted` 再调 `boundary_geometry`，用差分算 ∂g1_up/∂I_k、∂g2_up/∂I_k。
  - 用 ΔI_k = I_k − `scr_data`(11.2 s) 加权，得到每路对 g2 偏差的贡献，列成表。
  - 另把 11 路电流整体换成 `scr_data`(11.2 s)，算一次 g1_up、g2_up。只解这一次平衡，不进运行。
- **判读：**
  - 换成 `scr_data` 以后 |g2_up| ≤ 0.13 m：偏差来自线圈电流的分配。按贡献最大的两路，逐项核对 `volt.dat` 前馈、`pfres`、KMC 电流通道的单位和符号，只修和上游不一致的地方。修了就重跑一次 R8c 那样的 0–20 s。
  - 换了以后仍然大：偏差来自等离子体自身的电流分布。把 11.2 s 的 li、βp、x_r、x_z 写进说明，作为下一轮的问题。本轮不拟合。

## 3. P2：dZ/dt 的尖峰

### P2.0 先统计（R8a 跑的时候做，只读 history）

- 输入：`runs/iter_dina_py_r5/history.csv`、`runs/r6_p11/history.csv`。
- 分 4–11.2 s 和锁存后两段，统计 |dzdt| > 1 m/s 的步占比。
- 统计尖峰那一步是否同时出现以下情况：`topo_redo = 1`、`lim_R/lim_Z` 变化、`diverted` 翻转、`sep_n` 突变。
- 结果写进说明。只作判读，不作闸门。

### P2.1 电流中心在边界格上按面积分数加权（会改变 0–11.2 s）

**文件和函数：** `ptoke.py::_paint`（第 353–362 行）。`current_center` 不用改，它本来就按 j 加权。

**改法（`paint_frac=True` 时）：**

1. `inside` 仍按 `core_mask` 求。把 `inside` 向外膨胀 1 格，和原来的掩模做差，得到边界环带。再加上 `inside` 里挨着环带的那一圈格。
2. 对这些格，每格取 8×8 个子点，用 `_bilinear`（第 51 行）插值 ψ。子点满足 ψ ≥ ψ_b、在 `em.inside` 里、`z_lo < Z < z_hi`，就算在等离子体内。面积分数 f = 在内的子点数 / 64。
3. 核心区 f = 1，其余格 f = 0。`j = f · max(j_prof, 0)`。总电流按 Ip 归一化，照旧。
4. `_paint` 增加关键字参数 `frac=False`。开关的传递链：`run` → `equil_step`（`a_dina.py:140`）→ `_one_equil`（`:103`）→ `picard_update`（`:123` 调用，`ptoke.py:425` 调 `_paint`）。`ptoke1`（`ptoke.py:385`）也加同名参数，默认关。

这不是乘系数，也不是滤波，而是让 `current_centre%z` 随 ψ 连续变化，不再随格子一格一格地跳。

**测试（`tests/dina/test_ptoke_topology.py::test_zcur_continuous`）：** 用解析的 Solov'ev 型场，整体上移 1 mm，共移 50 次。新算法下，z_cur 每步增量与 1 mm 的误差 ≤ 0.2 mm；旧算法至少有一步跳变超过 1 cm。两条都断言。

**R8d：0–20 s 全程，开关取到目前为止最好的组合，再加 `--paint-frac`，checkpoint 10.40 11.20 11.43（约 5–6 分钟）**

**验收：**

1. 锁存后 |dzdt| > 1 m/s 的步占比 ≤ 0.5%（r5 是 29.8%，r6 是 74%）。4–11.2 s 这一段的占比也写出来。
2. 0–11.2 s 的门槛同 P1.3 验收第 1 条。
3. 锁存后 0.5 s 内，VS3 连续顶限幅（|V_VS3| ≥ 574.5 V）≤ 50 ms。
4. 第 2 条不过，就关掉 `--paint-frac`，在说明里写出来。

### P3 只在 R8b/R8c/R8d 里有一次满足 §4 前四行时做

1. 在那次运行的 11.43 s 检查点上跑 `tools/vs_branch_check.py --shape-steps --checkpoint <路径>`，6 + 1 个算例，每个约 1 分钟，可以并行。验收沿用 r6 方案：每路测量变化和参考变化同号，幅度 ≥ 0.5 cm；主电源连续顶限幅都不超过 50 ms；不加阶跃的对照 0.5 s 内 |Δz| ≤ 2 cm。`_measure`（第 129 行）的间隙改用和那次运行相同的 `mode`、`g5_sep`。
2. 锁存后 2 s 内回到 |I_VS3| ≤ 0.24 MA·匝。没有回到，就核对 VS1 → PF2–PF5 的分配（`kmc.py:18` 的 `_WZ1`，`:266`），只修和上游不一致的地方。
3. 网格加密只作诊断，可以不做：在 97×193 网格上用 11.20 s 的状态重算一次平衡，比较 g1_up、g2_up、x_r、x_z。相差超过 3 cm 就写进说明。

## 4. G20 → 0–75 s

**选组合：** 在 R8b、R8c、R8d 里，只看 0–11.2 s 门槛过了的那些。先比跑到的时刻，再比下表前四行过了几项，再比 3.5–min(停止, 20) s 的 Ip 均方根。选出来的开关组合就是 `main()` 和 `run()` 的新默认值。如果选中的那次本来就是 0–20 s 全程运行（R8c、R8d），它就是 G20 的运行；如果选中的是 R8b，就用新默认值再跑一次 0–20 s 全程，记作 R8e。

### G20（0–20 s，默认 2 ms / 10 ms，墙钟 ≤ 6 分钟）

| 指标 | r5 | r6 | 要求 |
| --- | --- | --- | --- |
| 锁存时 \|g1\|、\|g2\|（带符号，不截壁） | 未量 | 0.563 m、0.842 m（截壁） | ≤ 0.13 m，目标 ≤ 0.05 m |
| 锁存后 0.5 s 内主电源连续顶限幅 | 顶 | 全部连续 0.5 s | 每路 ≤ 50 ms |
| 11.22 → 11.23 s 的 \|Δg1\|、\|Δg2\|（控制量） | — | 0.441 m、0.381 m | ≤ 0.03 m、≤ 0.06 m |
| 锁存后 \|dzdt\| > 1 m/s 的占比 | 29.8% | 74% | ≤ 0.5% |
| 跑到 20 s，外迭代失败步数 | 18.94 s 停 | 14.12 s 停 | 跑到，失败 0 步 |
| 20 s 时 \|z_cur\| | 未到 | 未到 | ≤ 0.15 m |
| 20 s 时 Ip | 未到 | 未到 | ≥ 4.0 MA，并且 10–20 s 每秒采样都高于 r1 |
| 20 s 时 Rmin | 未到 | 未到 | 离内限制器（g6）≤ 0.15 m，离外限制器 ≥ 2 m |
| 3.5–20 s VS3 顶 575 V 的占比 | 4.08% | 16.4% | ≤ 5% |
| 4–20 s \|I_VS3\| 最大值 | 0.664 | 0.762 | ≤ 0.24 MA·匝 |

第三行在开了 `--div-gap upstream` 以后指控制量 g1、g2，这时锁存前后用的都是同一个分界面定义。

哪一项不过就单独照实写。如果 20 s 时 z_cur 在 0.15–0.35 m 之间，而 g1–g6、κ 都在参考附近，就写“G20 的 z_cur 一项未过”，同时报告 20 s 时 g1–g6、κ 相对参考的误差。不写“基本通过”。

**G20 不过：本轮停在这里。** 说明里写 §1–§3 的诊断数字和 G20 表，不跑 0–43 s，也不跑 0–75 s。

### G43 / G75（G20 过了才跑）

先估墙钟：用 G20 运行 3.5–20 s 的平均每步墙钟乘以 5500 步（20–75 s，10 ms 一步），再加上 0–20 s 的墙钟。

- 估计 ≤ 18 分钟：一次跑 0–75 s，`--checkpoint 43`。
- 估计 > 18 分钟：拆成两次测试，每次 ≤ 20 分钟。第一次跑 0–43 s，带 `--checkpoint 43`；第二次用 `--restart …/checkpoint_43.00.pkl` 跑 43–75 s。两段 history 按 t 拼接。续跑的正确性已经在 R8b 自检里验证过。

数值和 r5 方案 §2 相同，不改：

| 指标 | 要求 |
| --- | --- |
| 43 s 时 Ip | ≥ 6.0 MA |
| 75 s 时 Ip | ≥ 6.0 MA |
| 5–75 s 任意 1 s 内 Ip 的下降 | ≤ 0.2 MA |
| 4–75 s \|z_cur\| | ≤ 0.40 m |
| 3.5–75 s VS3 顶限幅占比 | ≤ 5% |
| 3.5–75 s \|I_VS3\| | ≤ 0.24 MA·匝 |

已知风险：`KMC.step` 在 CS1 低于 −44 kA 时会抛出 `NotImplementedError`（EOB 路径，`kmc.py:108-109`）。真碰到了，就照实写出停止的时刻和原因。本轮不实现 EOB 块。

## 5. 交付

`docs/iter-dina-py-ramp-r8/`：

- `说明.md`，写六节：
  1. R8a 的回归结果和 g1、g2 时刻表（§1.7 第 4 条）；
  2. A/B 判断和 R8b 的结果；
  3. P1.3、P1.4（做了才写）；
  4. P2.0 的统计和 R8d 的结果；
  5. 选了哪个组合、为什么，加上 G20 表；
  6. G43/G75 表（跑了才写），没跑就写“G20 未过，未跑”。
- `g1g2-sep-vs-up.svg/png`：3.5–14 s 的 `g1_sep`、`g2_sep`、`g1_up`、`g2_up`，取自 R8a 和最终运行。±0.05 m、±0.13 m 画点线，锁存时刻画竖线。由 `tools/gap_audit.py --plot` 出图，SVG，字号要足够大。
- `15ma-40ka-r8.svg/png`：`tools/ramp_compare.py --main r8 --xmax 20 --overlay r5=… r6=… r8=…`。跑到 75 s 时再加一张 `--xmax 75`。
- 运行目录 `runs/r8a`、`r8b`、`r8c`、`r8d`（`r8e`、`r8_75`）。按惯例不提交。

**本轮完成的条件：**

- `pytest tests/dina -q` 全绿。
- R8a 回归是 0 差。
- 三个开关的最终默认值写进说明。
- G20 表逐项照实填。

## 6. 不做的事

- 锁存切换不加无扰切换、滤波或限速。上游是一步切过去的（`t15_2.c:1466-1467,1508-1513`），本轮要做的是让切换时的误差本身变小。
- 不改 `e2_Gain`、3.3 MA 锁存阈值、`ref_ramp`、`max_VS_lim`，不给 Lim、Div、VS 矩阵乘系数，不给通道反号。
- VS3 不再除以 4，不靠饱和电压钉电流，不把线圈电流设成 `scr_data`。
- 不拟合电导，不加 ECCD。
- 不写 C++/Fortran，不编译、不链接 DINA/libdina。
- G20 不过就不跑 0–43 s 或 0–75 s，不放宽任何容差。

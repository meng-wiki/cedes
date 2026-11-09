---
cursor:
  subagentId: "bc-574c4d32-00a0-5c8c-b486-fd3a1f5de419"
---

# CEDES ITER 纯 Python：7.5MA_30ka_ohmic 第十七份方案（S1m：只给 1.200 s 切换循环加位置记录）

对象：`meng-wiki/cedes` 分支 `cursor/iter-dina-py-338e`，基于 `954348a`（`954348af046b926922049435b38b721203acf130`）。求解器代码是 `a311f86`，`954348a` 只加了说明。数字以 `docs/iter-dina-py-75ma-ohmic-s1/说明.md` 末尾「1.200 s 外迭代序列（S1l，只读）」一节为准。上游是公开 DINA-IMAS `release/3.4` 的 `91f28d3`，只读。

本文只是计划。本轮不改仿真代码、不跑放电、不开 PR。

## 约束

只写 Python。不写 C++/Fortran，不改 Fortran，不调用 libdina。混合系数（`ptoke.py:465-466` 的 0.5 和 0.33）、`eps`（1e-5）、`dpsi` 的定义（`a_dina.py:150-151`）、`dI`、判据、圆盘电流形状（`_paint_ellipse`、`jprof`）、线圈更新（`step_prescribed_ip`）都不动。不把线圈钉住，不在第 200 次收下这一步，不放回 ×1.5，不放宽任何门槛。不进 4–10 s。15MA 0–11.5 s 各列逐位相同。只在 `cursor/iter-dina-py-338e` 上提交，不开 PR，不合并。

## 0. 结论：做（yes）

**做 S1l §5 留下的那一项记录，且只做这一项。** 每个 `switch` 迭代多打一行：`dpsi` 最大点在哪、本次涂电流用的 `inside` 掩码比上一次进了几个单元、出了几个单元、限制器接触点在哪。新代码只在 `switch` 为真时走，而 `switch` 只在 ohmic 1.200 s 那一步、`--ip-schedule upstream` 时为真（`a_dina.py:827`）。

### 0.1 为什么不是「改一处上游不一致」

S1l §0.4 已经逐行核过三处候选：

- 混合系数（上游 `neq0_sep_lim_32.f:226` 走 0.5，CEDES `ptoke.py:465-466` 实际走 0.165）：λ > 1 时任何 w 都不收敛；λ < −1 时 w 越大越糟；离散跳动时幅度正比于 w。三种情形都不在 w = 0.5 时变好。任务也明确不提 0.5。
- `dpsi` 的量法（上游 `:3022, 3055-3058` 量混合前残差）：改成上游只会更严；反方向是放宽。任务不让重定义。
- 被迭代的 ψ：只差 `dI` 量级（≤ 3.979×10⁻⁶）的项；剩下的差别是上游循环里线圈不动（`n_matlab_kav.f:838-872` 不调 `gen()`），那是钉线圈，不做。

还剩的已知不一致是圆盘电流形状（上游 `ptoke0` 均匀，CEDES 抛物型），任务不让改。所以**没有一处能对应到上游某一行、又被振荡序列支持、又允许改的不一致**。再盲改一处就是猜。

### 0.2 序列本身要求先看位置

S1l 的 200 行（说明「序列」代码块）不是平稳噪声，也不是指数增长：

- `dpsi` 分段中位数（21–40 起每 20 次）：0.610、0.663、0.818、1.549、2.115、1.722、1.201、0.799、0.432。先涨后落，峰在 101–120 段，最大 3.550（第 113 次），最小 0.2945（第 192 次）。`factor_per100` = 0.988。
- `dI` 跟着走：中位数 7.77×10⁻⁷ → 8.60×10⁻⁷ → 1.13×10⁻⁶ → 2.46×10⁻⁶ → 2.98×10⁻⁶ → 3.38×10⁻⁶ → 3.54×10⁻⁶ → 3.34×10⁻⁶ → 2.96×10⁻⁶，峰比 `dpsi` 晚约 40 次。`dI` 是线圈经 `Mp` 对 j 分布的回响，它跟着 `dpsi` 起落，说明 j 的分布在约 200 次的尺度上**整体地**挪，不只是逐次乱跳。
- 冻结拓扑和自由拓扑两次 attempt 逐字相同，拓扑判定不是原因。

两种读法都还说得通：

- **位置不稳定（平滑模）**：固定 Ip、线圈只经 `Mp` 回响时，Picard 映射有一个 |λ| 接近 1 的模，等离子体整体往一边慢慢挪、再被限制器接触点的移动折回来。这时掩码进出的单元成片、单侧，`dpsi` 最大点不一定落在进出的单元上，接触点沿限制器移动。
- **离散跳动**：`_paint`（`ptoke.py:381-386`）按 `core_mask` 整格涂电流，边界上的单元每次进出，`psi_pl` 跟着跳。这时几乎每次都有单元进出，`dpsi` 最大点落在进出的单元或其紧邻，接触点在少数几个限制器采样点之间来回。

`dpsi`、`dI` 两列分不开这两种情形。S1l §5 已写明能分开的只有这一项记录。所以做。

## 1. 第 0 步：只读核对

在 nkuai 上，本方案提交的工作区。上游从 `/tmp/dina-91f28d3` 读（不在就照 S1h §1 重新检出 `91f28d3`）。

```bash
U=/tmp/dina-91f28d3
git -C $U rev-parse HEAD
git rev-parse HEAD HEAD~1 HEAD~2
git diff --stat a311f86 HEAD~1 -- cedes tests tools
sed -n '33p;115,123p;147,163p' cedes/dina/a_dina.py
sed -n '247,264p;378,386p;302,304p;455,472p' cedes/dina/ptoke.py
sed -n '826,828p;839,843p' cedes/dina/a_dina.py
grep -c '^switch' runs/s1k_switch.log
grep -c '^swloc' runs/s1k_switch.log
md5sum runs/s0_15_seed/history.csv runs/s1k_switch/history.csv
pytest tests/dina -q 2>&1 | tail -n 1
```

预测（逐条写「对」或「不对」，打印原样贴进说明新一节）：

- **Q0a**：上游 `rev-parse` 是 `91f28d3a7a62abd267f8bd87d2c892b2962ac338`。`HEAD~1` 是 `954348af046b926922049435b38b721203acf130`，`HEAD~2` 是 `6b9650444cb1d671e773902773c68fa88c041e8c`。`git diff --stat` 没有输出。
- **Q0b**：`a_dina.py:33` 是 `from cedes.dina.ptoke import field_null, gaps, operator_check, picard_update, ptoke1, signed_div_pair`。`:150-153` 依次是 `span = …`、`dpsi = …`、`dI = …`、`psi_pl_prev = np.array(psi_pl, copy=True)`；`:157-159` 是 `if switch:`、一行注释、`print(f"switch k=…")`。`:827` 是 `switch = ip_given is not None and seed_prev is not None`；`:841` 把 `paint_frac` 传给 `equil_step`。
- **Q0c**：`ptoke.py:247` 是 `def core_mask(`；`:381-383` 是 `_paint` 里 `inside = core_mask(em, psi, geo.psi_b, geo.R_axis, geo.Z_axis, geo.z_lo, geo.z_hi)` 加 `None` 时退回 `(psi >= geo.psi_b) & em.inside`；`:303-304` 是 `psi_wall = float(pw[kmax])` 和 `lim_r, lim_z = float(rw[kmax]), float(zw[kmax])`；`:460` 是 `painted, total = _paint(em, psi, geo, j_of_rho, rho, frac=frac)`。
- **Q0d**：`runs/s1k_switch.log` 的 `^switch` 400 行，`^swloc` 0 行。15MA md5 是 `8cc7c2482366783476a9fc72c319ff50`；`runs/s1k_switch/history.csv` 的 md5 照抄（作 §3.2 的对照）。
- **Q0e**：`pytest tests/dina -q` 全绿，项数照抄（S1k 记的是 52）。

任何一条不对就停，写出对不上的行。

## 2. 改代码（只改 `cedes/dina/a_dina.py`）

### 2.1 改什么

1. `:33` 的导入加上 `core_mask`（按字母放在 `field_null` 前）。
2. `_one_equil` 里，`for k` 之前加 `mask_prev = None`。
3. `for k` 循环里，`picard_update(` 那一行（`:147`）**之前**加：

   ```python
   if switch:
       mask = core_mask(em, psi, geo.psi_b, geo.R_axis, geo.Z_axis, geo.z_lo, geo.z_hi)
       if mask is None:
           mask = (psi >= geo.psi_b) & em.inside
   ```

   这里的 `psi`、`geo` 正是随后 `picard_update` 交给 `_paint` 的那两个，参数和退路与 `ptoke.py:381-383` 逐字一致，所以 `mask` 就是本次涂电流的掩码。ohmic 命令不传 `--paint-frac`，`frac` 为假，`mask` 就是 j > 0 的单元集合。

4. `dI = …`（`:152`）之后、`psi_pl_prev = …`（`:153`）**之前**加（必须在 `psi_pl_prev` 被覆盖之前）：

   ```python
   if switch:
       from scipy.ndimage import binary_dilation
       i_m, j_m = np.unravel_index(int(np.argmax(np.abs(psi_pl - psi_pl_prev) / span)), psi_pl.shape)
       if mask_prev is None:
           n_in = n_out = near = -1
       else:
           flip = mask ^ mask_prev
           n_in = int(np.count_nonzero(mask & ~mask_prev))
           n_out = int(np.count_nonzero(mask_prev & ~mask))
           near = int(binary_dilation(flip, structure=np.ones((3, 3), dtype=bool))[i_m, j_m])
       loc = (
           f"swloc k={k + 1} R={float(em.R[i_m]):.4f} Z={float(em.Z[j_m]):.4f} i={i_m} j={j_m} "
           f"in={int(mask[i_m, j_m])} near={near} ncell={int(np.count_nonzero(mask))} "
           f"nin={n_in} nout={n_out} limR={float(geo.lim_R):.4f} limZ={float(geo.lim_Z):.4f}"
       )
       mask_prev = mask
   ```

   `geo` 此时已是 `picard_update` 返回的新几何，`lim_R`、`lim_Z` 是 `boundary_geometry` 在限制器 240 个采样点里取的接触点（`ptoke.py:302-304`）。`i_m, j_m` 的下标顺序与 `em.R[i]`、`em.Z[j]` 一致（`ptoke.py:273-274`）。

5. 原 `print(f"switch k=…")`（`:159`）一字不动，紧接着加 `print(loc, flush=True)`。

### 2.2 不动什么

`span`、`dpsi`、`dI`、`psi_pl_prev` 四行不改写（`argmax` 另算一份，不复用、不替换 `dpsi` 那一行）；判据、`eps`、`range(200 if switch else 50)`、`for…else` 的 `RuntimeError`、`equil_step` 的两次 attempt、`picard_update`、`_paint`、`core_mask`、`boundary_geometry` 都不动。新代码只读数组、只打印，不写回任何状态。`tests/dina/test_no_forcing.py` 扫 `a_dina.py` 文本：新代码里不要出现含 `integ` 的字，不要出现 `I[:11] = …coils_Aturns`。

### 2.3 测试

不加新测试项。改后跑 `pytest tests/dina -q`，项数与 Q0e 相同、全绿。有不过的就停，不跑放电。

## 3. 回归和重跑

### 3.1 15MA

```bash
python -m cedes.dina --scenario $DINA_ROOT/machines/iter/15MA_40ka --end 11.5 --out runs/s0_15_swloc --checkpoint 4.0 10.40 11.20 | tee runs/s0_15_swloc.log
python tools/csv_diff.py runs/s0_15_seed/history.csv runs/s0_15_swloc/history.csv --key t_s --exact --strict-columns
md5sum runs/s0_15_seed/history.csv runs/s0_15_swloc/history.csv
grep -c '^switch\|^swloc\|^seed' runs/s0_15_swloc.log
```

- **R1**：`csv_diff` 退出码 0，2551 行，135 列，每列最大绝对差 0；两份 md5 都是 `8cc7c2482366783476a9fc72c319ff50`；`summary.json` 的 `zhib_final` 0.45、`stopped` 是 `completed`；`grep -c` 是 0。不传 `--ip-schedule`、`--ptoke0-eu`。不成立就停，写出第一处有差的行和列，不跑 ohmic。

### 3.2 ohmic：跑到 1.200 s 那一步第二次 attempt 的第 200 次自行停下

```bash
python -m cedes.dina --end 4.0 --ptoke0-eu 1.60 --ip-schedule upstream --out runs/s1m_switch --checkpoint 1.30 2.20 4.0 | tee runs/s1m_switch.log
diff <(grep '^switch' runs/s1k_switch.log) <(grep '^switch' runs/s1m_switch.log); echo "diff_exit $?"
python tools/csv_diff.py runs/s1k_switch/history.csv runs/s1m_switch/history.csv --key t_s --exact --strict-columns
md5sum runs/s1k_switch/history.csv runs/s1m_switch/history.csv
grep -n '^seed\|^stopped' runs/s1m_switch.log
grep -c '^swloc' runs/s1m_switch.log
```

参数与 S1k 逐字相同，只换 `--out`。不加 attempt、不加次数、不捕获异常：`_one_equil` 第 200 次照旧抛 `RuntimeError`，`equil_step` 第二次 attempt 照旧再抛，`run` 记 `stopped` 后写出。**这一步不收下。**

- **R2**：`diff_exit 0`（400 行 `switch` 与 S1k 逐字节相同）；`csv_diff` 退出码 0、每列最大差 0、两份 md5 相同；最后一行 `t_s` 是 `1.1980000000000002`；恰好一行 `seed 1.200s  a=1.696 Rmin=4.104 Rmax=7.496 psi_b=12.2936 diverted=False`、一行 `stopped: RuntimeError: equilibrium outer iteration did not converge (last eps 1.000e-05)`；`^swloc` 400 行。
- R2 任何一条不成立，说明记录改动了数值：停，把 §2 的改动整段退回，不读 §4，写出第一处有差的行。
- 若这一步居然收下了（`stopped` 不是上面那句），同样按 R2 不成立处理。不往 4.0 s 读任何东西。

## 4. 读记录

### 4.1 脚本

只读 `runs/s1m_switch.log`。不写文件，不提交脚本，输出原样贴进说明。

```bash
python - <<'EOF'
import re, statistics as st
from collections import Counter
import numpy as np
from scipy.stats import spearmanr
SW = re.compile(r"switch k=(\d+) dpsi=(\S+) dI=(\S+) eps=(\S+)$")
LO = re.compile(r"swloc k=(\d+) R=(\S+) Z=(\S+) i=(\d+) j=(\d+) in=(-?\d+) near=(-?\d+) "
                r"ncell=(\d+) nin=(-?\d+) nout=(-?\d+) limR=(\S+) limZ=(\S+)$")
L = [l.rstrip("\n") for l in open("runs/s1m_switch.log") if l.startswith(("switch ", "swloc "))]
ok = len(L) == 800 and all(
    L[2 * n].startswith("switch ") and L[2 * n + 1].startswith("swloc ")
    and SW.match(L[2 * n]).group(1) == LO.match(L[2 * n + 1]).group(1) for n in range(400))
lo = [LO.match(l).groups() for l in L if l.startswith("swloc ")]
sw = [SW.match(l).groups() for l in L if l.startswith("switch ")]
a, b = lo[:200], lo[200:]
print("N", len(sw), len(lo), "PAIR", ok, "SAME", a == b, [int(r[0]) for r in a] == list(range(1, 201)))
k = np.array([int(r[0]) for r in a])
d = np.array([float(r[1]) for r in sw[:200]])
R = np.array([float(r[1]) for r in a]); Z = np.array([float(r[2]) for r in a])
ij = [(int(r[3]), int(r[4])) for r in a]
inn = np.array([int(r[5]) for r in a]); near = np.array([int(r[6]) for r in a])
nc = np.array([int(r[7]) for r in a]); nin = np.array([int(r[8]) for r in a]); nout = np.array([int(r[9]) for r in a])
lim = [(r[10], r[11]) for r in a]
for n in range(200):
    print("L", k[n], "%.3e" % d[n], *a[n][1:])
s = slice(10, 200)
nf = nin[s] + nout[s]
has = nf > 0
print("K0", a[0][5:10])
print("C k11-200 frac_flip %.3f frac_near_given_flip %s frac_in %.3f"
      % (has.mean(), "%.3f" % near[s][has].mean() if has.any() else "nan", inn[s].mean()))
print("C med_dpsi_flip0 %s med_dpsi_flip %s"
      % ("%.3e" % np.median(d[s][~has]) if (~has).any() else "nan",
         "%.3e" % np.median(d[s][has]) if has.any() else "nan"))
rho = spearmanr(d[s], nf).correlation if nf.std() > 0 else float("nan")
print("C spearman_dpsi_nflip %.3f nin_sum %d nout_sum %d ncell %d %d %d"
      % (rho, nin[s].sum(), nout[s].sum(), nc[s].min(), int(np.median(nc[s])), nc[s].max()))
ca = Counter(ij[10:]); cl = Counter(lim[10:])
print("A distinct", len(ca), "top", ca.most_common(5), "R %.4f %.4f Z %.4f %.4f" % (R[s].min(), R[s].max(), Z[s].min(), Z[s].max()))
ch = sum(lim[n] != lim[n - 1] for n in range(11, 200))
print("P distinct", len(cl), "changes", ch, "top", cl.most_common(5))
for b0 in range(0, 200, 20):
    q = slice(b0, b0 + 20)
    f = (nin[q] + nout[q]) > 0
    print("B %d-%d dpsi_med %.3e flip_frac %.2f nflip_med %d near_frac %.2f argmax_n %d lim_n %d limR %s limZ %s"
          % (b0 + 1, b0 + 20, np.median(d[q]), f.mean(), int(np.median(np.maximum(nin[q] + nout[q], 0))),
             (near[q] == 1).mean(), len(set(ij[q])), len(set(lim[q])),
             lim[b0][0], lim[b0][1]))
EOF
```

### 4.2 判据（先写定再读数）

全部只看第一次 attempt 的第 11–200 次。

- **M1**：`N 400 400 PAIR True SAME True True`。不对就停，照写。
- **M2**：`K0` 那一行（第 1 次）`near`、`nin`、`nout` 都是 `-1`。
- **判定 F（离散跳动）**：`frac_flip` ≥ 0.8，**并且** `frac_near_given_flip` ≥ 0.8，**并且**（`med_dpsi_flip0` 是 `nan`，或 `med_dpsi_flip` ≥ 3 × `med_dpsi_flip0`）。
- **判定 P（平滑模，位置不稳定一类）**：`frac_flip` ≤ 0.2，**或** `frac_near_given_flip` ≤ 0.2。另外照写 `P` 行的接触点个数和变换次数、`B` 行里 `limR/limZ` 随段的走向，不加判据。
- **都不满足**：记「混合，这项记录不足以分开」，不加推断。

不预测走哪一支。三支都只记录、不改代码、停。

### 4.3 三支各指向哪里（只写进说明，不在本片做）

- **F**：问题在 `_paint`（`ptoke.py:381-386`）整格涂电流和上游 `ptoke1` 涂电流方式（`neq0_sep_lim_32.f:110-165`）之间。下一份方案逐行对照这一段，决定是否有一处上游不一致可改。`--paint-frac` 不在本片打开。
- **P**：问题在固定 Ip、线圈经 `Mp` 回响下 Picard 映射本身有一个 |λ| ≈ 1 的模。下一份方案对照上游这一循环里几何与接触点怎么更新（`neq0_sep_lim_32.f:96-165`）。钉线圈、改混合仍不做。
- **混合**：下一份方案再决定，不在本片追加记录项。

## 5. 说明新一节

`docs/iter-dina-py-75ma-ohmic-s1/说明.md` 末尾追加「1.200 s 切换位置记录（S1m）」。原有各节不删不改。依次是：

1. 结论一句：「完成：只加记录，数值未变。」接 §4.2 的判定（F、P 或混合）。
2. §1 的全部打印和 Q0a–Q0e 的判定。
3. `git diff 954348a HEAD -- cedes` 全文，和改后 `pytest tests/dina -q` 最后一行。
4. §3.1 的全部打印和 R1 的判定；§3.2 的全部打印和 R2 的判定。
5. §4.1 的全部输出（`N`、200 行 `L`、`K0`、`C`、`A`、`P`、10 行 `B`），原样贴在一个代码块里；M1、M2 和判定。
6. §4.3 里对应那一支的一句话，原样，不加新推断。
7. 一句：「没有收下 1.200 s，history 仍止于 1.1980000000000002 s，没有到 4.0 s，不重画图，B/R 表与 S1k 相同，不重抄。」

## 6. 完成的定义

- Q0a–Q0e 都对，或在第一条不对处停下并写明。
- `a_dina.py` 只多了 §2.1 那几行；`pytest tests/dina -q` 全绿，项数不变。
- R1 成立（15MA 逐位相同），R2 成立（400 行 `switch` 与 S1k 逐字节相同、history 逐位相同、400 行 `swloc`），或在第一条不成立处停下、退回改动并写明。
- §4.2 写了 M1、M2 和判定。
- 说明末尾加了 §5 那一节。
- 提交 `cedes/dina/a_dina.py` 和 `docs/iter-dina-py-75ma-ohmic-s1/说明.md`，到 `cursor/iter-dina-py-338e`，作者 `cursor-agent <cursor-agent@local>`。不提交 `runs/`，不开 PR，不合并。

## 7. 不在这一片做

- 混合改成 0.5、`dpsi` 改成上游量法、切换循环里线圈不动、圆盘电流改均匀：见 §0.1。
- 再加次数、再加 attempt、换初值、第 200 次收下、放回 ×1.5、改 `eps`。
- 记录 §2.1 以外的量（磁轴位置、电流中心、ψ_b、进出单元的下标列表、绝对 `|Δψ|` 最大点）：本片只记 S1l §5 点名的三项。
- `--paint-frac`，1.202 s 以后的容差，`t > tt_kavin` 的容差，`:788` 的分支，`:808` 的 `found.a > 0.3`。
- 给 history 加列，15MA 传 `--ip-schedule upstream`，改 χ、zhib，VS3/VS4，重调增益，拟合电导，ECCD，C++/Fortran，libdina，R12，4–10 s。

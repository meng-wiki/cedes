---
cursor:
  subagentId: "bc-6b4a8216-d292-535a-8d64-e8509c8dffbc"
---

# CEDES ITER 纯 Python：7.5MA_30ka_ohmic 第十六份方案（S1l：只记录 1.200 s 的外迭代序列，不改代码）

对象：`meng-wiki/cedes` 分支 `cursor/iter-dina-py-338e`，基于 `a311f86`（`a311f86fe8d5918ad1492d4d75855a564021872c`）。求解器代码就是 `a311f86`。数字以 `docs/iter-dina-py-75ma-ohmic-s1/说明.md` 末尾「1.200 s 切换那一步不放宽容差（S1k）」一节为准。上游是公开 DINA-IMAS `release/3.4` 的 `91f28d3`，只读。

本文只是计划。本轮不改仿真代码、不跑放电、不开 PR。

## 约束

只写 Python，这一片连 Python 也不改。不写 C++/Fortran，不改 Fortran，不调用 libdina。不跑新的放电。不放回 ×1.5，不改成第 200 次就收下，不放宽任何门槛。不拟合电导，不加 ECCD，不把线圈电流钉住，不进 4–10 s。15MA 0–11.5 s 各列逐位相同（本片不改代码，自然成立）。只提交说明，不开 PR，不合并。

## 0. 结论

**不改代码。** 三处候选（混合系数、`dpsi` 对什么量、被迭代的 ψ）里，混合系数和 `dpsi` 的量度确实和上游不一样，但按说明里的序列，两处都不能让这一步收敛（§0.4）。被迭代的 ψ 与上游只差一个 `dI` 量级的项。按任务，这一片只把已有的 400 行 `switch` 序列完整记进说明，然后停。

### 0.1 说明里已经核对的事

- **G0 不对。** 两次 attempt 都在第 200 次停下，最后一行 `switch k=200 dpsi=3.302e-01 dI=2.909e-06 eps=1.0e-05`。异常文字 `equilibrium outer iteration did not converge (last eps 1.000e-05)`。history 最后一行是 1.1980000000000002 s，`eq_mode` 是 `ellipse`，1.200 s 没有收下。没有跑到 4.0 s，图没有重画。
- **15MA 逐位相同成立。** 说明「15MA 回归」：`runs/s0_15_switch` 对 `runs/s0_15_seed`，`csv_diff --key t_s --exact --strict-columns` 退出码 0，2551 行，135 列，每一列 `n_diff` 是 0、最大绝对差是 0；两份 `history.csv` 的 md5 都是 `8cc7c2482366783476a9fc72c319ff50`；`summary.json` 逐键相同，`zhib_final` 0.45，`stopped` 是 `completed`；log 里 `^switch` 0 行，没有 `seed` 行。
- **门控对。** 400 行 `switch` 全在 `seed 1.200s` 之后、`stopped` 之前，eps 全是 `1.0e-05`。两次 attempt 各 200 行，逐字相同。

### 0.2 为什么 `dI` 已经 3e-6 而 `dpsi` 还是 0.33

`_one_equil`（`a_dina.py:115-165`）每次外迭代先解电路，再做一次 Picard：

- 切换那一步 `ip_fixed` 不是 None，走 `step_prescribed_ip`（`a_dina.py:138`，`circuit.py:54-66`）。Ip 是给定的 101 kA，线圈电流只通过 `Mp`（等离子体电流分布对各线圈的互感，`mutual_plasma(em, geo.j, …)`）感受这次 Picard 改了什么。`Mp` 是 j 的加权积分，j 在等离子体里怎么挪，`Mp` 只变一点。
- `dI = max|I_new − I| / max|I_new|`（`a_dina.py:152`）量的是这个回响，不是平衡本身。说明的序列里 `dI` 第 1 次是 3.653×10⁻⁴（这一步线圈本身的变化），第 3 次起到第 200 次一直在 10⁻⁶ 量级：第 3 次 2.244×10⁻⁶，第 20 次 7.356×10⁻⁷，第 140 次 3.606×10⁻⁶，第 200 次 2.909×10⁻⁶。它也没有收缩，只是本来就小于 1e-5。所以「`dI` < eps」不说明电流增量收敛了，只说明线圈对等离子体内部重新分布不敏感。上游这个循环里连线圈都不动（`n_matlab_kav.f:838-872` 只调 `ptoke1()`，不调 `gen()`），判据里根本没有 `dI`（`neq0_sep_lim_32.f:194-196`）。
- `dpsi = max |psi_pl − psi_pl_prev| / (|psi_pl| + 1e-3·max|psi_pl|)`（`a_dina.py:150-151`），逐点取最大。真正卡住的是它。

### 0.3 序列：`dpsi` 从第 8 次起不再收缩

说明里贴了第一次 attempt 的 38 行（第 1–10 次、每第 10 次、第 191–200 次）。从这 38 行读：

- 第 1–3 次：10.46 → 6.865 → 1.492，降了一个量级。
- 第 4–200 次：所有贴出来的值都落在 0.2945（第 192 次）到 2.927（第 110 次）之间。第 20、50 次是 0.699、0.527，第 100、110 次涨到 2.246、2.927，第 180 次回到 0.3644，第 200 次 0.3302。没有一次小于 1e-5，也看不出向下的趋势。
- 第二次 attempt（自由拓扑）和第一次逐字相同。冻结拓扑和自由拓扑给出同一条序列，说明卡住的原因不在拓扑判定。

这是在一个数量级里来回走，不是慢收敛。再照同一种方式迭代（加次数、加 attempt）没有意义，这一片不做。§2 把全部 200 行和分段统计打出来，用事先写定的判据（§2.2 的 L5）判断「平」还是「有收缩」。

### 0.4 三处候选和上游逐行对照

上游这一步是 `n_matlab_kav.f:838-872` 的 `1 continue … call ptoke1() … if(it1.ne.0.and.niter.lt.200)go to 1`。`ptoke1` 是 `neq0_sep_lim_32.f:1-243`。

**(a) 混合系数。** 上游：

- `:92-94` 先存 `pspl_temp(i)=pspl(i)`；`:96` `call psi_tot()` 用当前 `pspl` 加 `psext` 得到总 ψ，几何、限制器接触、电流密度都从它算（`:110-165`）。
- `psi_pl` 解出新的等离子体通量 `U`，写回 `pspl(kk)=u(kk)`（`:3060`）。
- `:225-227` `pspl(i)=0.5d0*(pspl_temp(i)+pspl(i))`：等离子体通量新旧各一半。
- `:231-236` `psi(i,j)=psi_g(i,j)`：总 ψ 退回本次开头那份，不再另做松弛。

CEDES（`ptoke.py:465-466`）：

```
psi_pl_mix = 0.5 * (psi_raw - psi_ext) + 0.5 * psi_pl
psi_next = (1.0 - 0.33) * psi + 0.33 * (psi_ext + psi_pl_mix)
```

返回的 `psi_pl = psi_next − psi_ext`（`:472`）。代入 `psi = psi_ext_prev + psi_pl_prev` 得
`psi_pl_new = 0.835·psi_pl_prev + 0.165·psi_pl_raw + 0.67·(psi_ext_prev − psi_ext_new)`。
上游每次往新解走 0.5，CEDES 走 0.165。**这是一处不一致。**

但它不能让这一步收敛。把一次 Picard 写成 x → G(x)，松弛后是 x → (1−w)x + wG(x)，某个模式在 G 下的放大因子是 λ，松弛后是 1 − w + wλ：

- λ > 1（固定线圈下等离子体位置不稳定的那种模式）：对任何 w > 0，1 − w + wλ > 1，改 w 都不收敛。
- λ < −1（来回振荡）：要 w < 2/(1 − λ)，w 越小越好。把 w 从 0.165 提到 0.5 只会更糟。
- 若卡住的是涂电流时网格单元进出 `inside` 掩码这种离散跳动，每次 `psi_pl` 跳动的幅度正比于 w，w 提到 0.5，`dpsi` 的幅度约大 3 倍。

w = 0.165 时第 4–200 次没有收缩。三种情形里没有一种在 w = 0.5 时变好。所以这处不一致不作为本片的改动。

**(b) `dpsi` 对什么量。** 上游 `psi_pl`（`neq0_sep_lim_32.f:2988-3069`）：`:3022` `U(kk)=PSPL(kk)` 记下进来时的 `pspl`（上一轮混合后的那份）；求解后 `:3055-3058` 只在内点 `I=2..N1, J=2..M1` 上取 `err=abs(U(kk)-PSPL(kk))/(abs(PSPL(kk))+1.e-3)`，`U` 是**混合前**的新解。

CEDES（`a_dina.py:150-153`）：拿**松弛后**的 `psi_pl` 和上一次松弛后的 `psi_pl_prev` 比，全网格，分母下限是 `1e-3·max|psi_pl|`。由 (a) 的式子，松弛后的变化约是混合前残差的 0.165 倍。按上游的量法，第 200 次大约是 0.3302 / 0.165 ≈ 2.0（推断，混合前的残差没有记录）。

**这也是一处不一致，但换成上游的量法只会更严，不会让 G0 成立。** 反方向（量得更松）就是放宽门槛，不做。

**(c) 被迭代的 ψ。** 上游涂电流用的总 ψ 是 `psext + pspl`（`:96`，`psi_tot`），本循环里线圈不动，`psext` 不变。CEDES 在 `picard_update` 里对 `psi` 涂电流（`ptoke.py:460`），这个 `psi` 是上一次的 `psi_next = psi_ext(I_prev) + psi_pl`。两者只差 `psi_ext(I_prev) − psi_ext(I_new)`，也就是 `dI` 量级（贴出的行里第 3 次起最大 3.606×10⁻⁶ 的线圈相对变化）的项。剩下的差别是上游循环里线圈不动；改成那样就是把线圈电流钉住，不做，而且这一项本来只有 `dI` 那么大。**这一处没有能对应到上游某一行、又值得改的不一致。**

所以三处里，(a) 和 (b) 能对应到上游的行，但按序列和上面的推理，都不能让这一步收敛；(c) 没有实质差别。**不改代码。**

## 1. 第 0 步：只读核对

在 nkuai 上，本方案提交的工作区。上游从 `/tmp/dina-91f28d3` 读（不在就照 S1h §1 重新检出 `91f28d3`）。

```bash
U=/tmp/dina-91f28d3
git -C $U rev-parse HEAD
for l in 849 872; do printf "kav:%s|" $l; sed -n "${l}p" $U/src/scenario/n_matlab_kav.f | tr -d '\r' | sed 's/^[ \t]*//;s/[ \t]*$//'; done
for l in 93 96 196 226 234 3022 3058 3060; do printf "neq0:%s|" $l; sed -n "${l}p" $U/src/scenario/neq0_sep_lim_32.f | tr -d '\r' | sed 's/^[ \t]*//;s/[ \t]*$//'; done
git rev-parse HEAD HEAD~1
git diff --stat a311f86 HEAD -- cedes tests tools
sed -n '138p;147p;150,152p;159,160p' cedes/dina/a_dina.py
sed -n '465,466p' cedes/dina/ptoke.py
ls -l runs/s1k_switch.log runs/s1k_switch/history.csv runs/s0_15_switch/history.csv runs/s0_15_seed/history.csv
grep -c '^switch' runs/s1k_switch.log
grep -n '^seed\|^stopped' runs/s1k_switch.log
grep -c '^switch' runs/s0_15_switch.log
md5sum runs/s0_15_switch/history.csv runs/s0_15_seed/history.csv
tail -n 1 runs/s1k_switch/history.csv | cut -d, -f1
```

预测（逐条写「对」或「不对」，打印原样贴进说明新一节）：

- **P0a**：上游 `rev-parse` 是 `91f28d3a7a62abd267f8bd87d2c892b2962ac338`。`HEAD~1` 是 `a311f86fe8d5918ad1492d4d75855a564021872c`。`git diff --stat` 没有输出。
- **P0b**：上游十行去掉首尾空白后依次是 `call ptoke1()`、`if(it1.ne.0.and.niter.lt.200)go to 1`、`pspl_temp(i)=pspl(i)`、`call psi_tot()`、`if(errm.gt.eps2)it1=1`、`pspl(i)=0.5d0*(pspl_temp(i)+pspl(i))`、`psi(i,j)=psi_g(i,j)`、`U(kk)=PSPL(kk)`、`err=abs(U(kk)-PSPL(kk))/(abs(PSPL(kk))+1.e-3)`、`pspl(kk)=u(kk)`。
- **P0c**：CEDES 打印里能看到 `step_prescribed_ip(`、`picard_update(`、`span = np.abs(psi_pl) + 1.0e-3 * float(np.max(np.abs(psi_pl))) + 1.0e-12`、`dpsi = float(np.max(np.abs(psi_pl - psi_pl_prev) / span))`、`dI = float(np.max(np.abs(I_new - I)) / max(float(np.max(np.abs(I_new))), 1.0))`、`print(f"switch k=`、`if k >= 1 and dpsi < eps and dI < eps:`、`psi_pl_mix = 0.5 * (psi_raw - psi_ext) + 0.5 * psi_pl`、`psi_next = (1.0 - 0.33) * psi + 0.33 * (psi_ext + psi_pl_mix)`。
- **P0d**：四个文件都在。`runs/s1k_switch.log` 的 `^switch` 是 400 行；恰好一行 `seed 1.200s  a=1.696 Rmin=4.104 Rmax=7.496 psi_b=12.2936 diverted=False`，一行 `stopped: RuntimeError: equilibrium outer iteration did not converge (last eps 1.000e-05)`。
- **P0e**：`runs/s0_15_switch.log` 的 `^switch` 是 0 行。两份 15MA `history.csv` 的 md5 都是 `8cc7c2482366783476a9fc72c319ff50`。
- **P0f**：`runs/s1k_switch/history.csv` 最后一行 `t_s` 是 `1.1980000000000002`。

任何一条不对就停，写出对不上的行。

## 2. 记录序列

### 2.1 脚本

只读 `runs/s1k_switch.log` 和说明。不写文件，不提交脚本，输出原样贴进说明。

```bash
python - <<'EOF'
import re, statistics as st
import numpy as np
L = [l.strip() for l in open("runs/s1k_switch.log") if l.startswith("switch ")]
pat = re.compile(r"switch k=(\d+) dpsi=(\S+) dI=(\S+) eps=(\S+)$")
rows = [pat.match(l).groups() for l in L]
a, b = rows[:200], rows[200:]
print("N", len(rows), len(a), len(b))
print("SAME", a == b,
      [int(r[0]) for r in a] == list(range(1, 201)),
      [int(r[0]) for r in b] == list(range(1, 201)),
      sorted({r[3] for r in rows}))
D = [l.strip() for l in open("docs/iter-dina-py-75ma-ohmic-s1/说明.md", encoding="utf-8")
     if l.startswith("switch k=")]
print("DOC", len(D), all(x in L[:200] for x in D))
k = [int(r[0]) for r in a]
d = [float(r[1]) for r in a]
I = [float(r[2]) for r in a]
for r in a:
    print("S", r[0], r[1], r[2])
for s in range(0, 200, 20):
    dd, ii = d[s:s + 20], I[s:s + 20]
    print("B %d-%d dpsi %.3e %.3e %.3e dI %.3e %.3e %.3e"
          % (s + 1, s + 20, min(dd), st.median(dd), max(dd), min(ii), st.median(ii), max(ii)))
j = min(range(200), key=lambda n: d[n])
print("M dpsi_min_k", k[j], "dpsi_min %.3e" % d[j],
      "n_dpsi_lt_eps", sum(x < 1e-5 for x in d),
      "n_dI_lt_eps", sum(x < 1e-5 for x in I),
      "k_dI_ge_eps", [k[n] for n in range(200) if I[n] >= 1e-5])
x = np.array(k[10:], dtype=float)
p = np.polyfit(x, np.log10(np.array(d[10:])), 1)
print("F k11-200 slope_log10_per100 %.3e factor_per100 %.3e" % (100 * p[0], 10 ** (100 * p[0])))
EOF
```

### 2.2 预测（逐条写「对」或「不对」）

- **L1**：`N 400 200 200`。`SAME True True True ['1.0e-05']`。两次 attempt 逐字相同，`k` 各是 1 到 200。不对就停，照写。
- **L2**：`DOC 38 True`。说明里已贴的 38 行都在第一次 attempt 的 200 行里。不对就停，写出不在里面的那一行。
- **L3**：`n_dpsi_lt_eps` 是 0。`dpsi_min` ≤ 0.2945；若全量里有比第 192 次更小的值，照写它的 `k` 和值。
- **L4**：`k_dI_ge_eps` 是 `[1, 2]`（第 1 次 3.653×10⁻⁴，第 2 次 3.153×10⁻⁵），`n_dI_lt_eps` 是 198。
- **L5**（「平」的判据，先写定再读数）：21–40 到 181–200 这九段，`dpsi` 中位数都在 [0.1, 10] 里，**并且** `factor_per100` 在 [0.1, 10] 里，就记「`dpsi` 在第 11–200 次没有收缩」。预测成立，`factor_per100` 在 [0.3, 3] 里。
  - 不成立（某段中位数 < 0.1，或 `factor_per100` < 0.1）：记「`dpsi` 有收缩，200 次不够」，并写出按 `factor_per100` 外推到 1e-5 要的 k（标「推断」）。照样不改代码，停。

## 3. 说明新一节

`docs/iter-dina-py-75ma-ohmic-s1/说明.md` 末尾追加一节「1.200 s 外迭代序列（S1l，只读）」。原有各节不删不改。内容依次是：

1. 结论一句：「完成：只记录，不改代码。」后面接 L5 的判定。
2. §1 的全部打印和 P0a–P0f 的判定。
3. §2.1 的全部输出：`N`、`SAME`、`DOC`、200 行 `S`、10 行 `B`、`M`、`F`，原样贴在一个代码块里。
4. L1–L5 的判定。
5. 一段读法，内容只取本方案 §0.2–§0.4，不加新推断：`dI` 小是因为 Ip 给定、线圈只经 `Mp` 感受 j 的重新分布；`dpsi` 在第 4 次以后不收缩；混合系数（上游 `neq0_sep_lim_32.f:226` 走 0.5，CEDES `ptoke.py:465-466` 实际走 0.165）和 `dpsi` 的量法（上游 `:3022, 3058` 量混合前的残差，CEDES `a_dina.py:150-151` 量松弛后的变化）和上游不同，但按序列都不能让这一步收敛；被迭代的 ψ 只差 `dI` 量级的项。
6. 一句：「15MA 不受影响：本片没有改 `cedes/`、`tests/`、`tools/`，P0e 的 md5 与 S1k 相同。」
7. 一句：「没有跑放电，history 仍止于 1.1980000000000002 s，没有到 4.0 s，不重画图，B/R 表与 S1k 相同，不重抄。」

## 4. 完成的定义

- §1 P0a–P0f 都对，或在第一条不对处停下并写明。
- §2.2 L1–L5 都写了判定。
- 说明末尾加了 §3 那一节。
- 只提交 `docs/iter-dina-py-75ma-ohmic-s1/说明.md`，到 `cursor/iter-dina-py-338e`，作者 `cursor-agent <cursor-agent@local>`。不改 `cedes/`、`tests/`、`tools/`，不提交 `runs/`，不开 PR，不合并。

## 5. 不在这一片做

- 把混合改成上游的 0.5（`neq0_sep_lim_32.f:225-227`，CEDES `ptoke.py:465-466`）：见 §0.4 (a)。
- 把 `dpsi` 改成上游的量法（`:3022, 3055-3058`）：只会更严，见 §0.4 (b)；反方向是放宽门槛。
- 切换循环里线圈不动（`n_matlab_kav.f:838-872` 不调 `gen()`）：那是把线圈电流钉住。
- 再加次数、再加 attempt、换初值再迭代：序列不收缩，同一种迭代不再走。
- 第 200 次就收下（上游 `:872` 落空后照样往下走）：放宽门槛。放回 ×1.5：不做。
- 给 `switch` 行加 `dpsi` 最大点的位置、`inside` 掩码进出的单元数、限制器接触点：要改代码，本片不做。这是区分 §0.4 里 λ > 1 和离散跳动两种情形的唯一办法，留给后面的方案决定要不要做。
- 圆盘电流形状（上游 `ptoke0` 均匀，CEDES 抛物型），1.202 s 以后的容差，`t > tt_kavin` 的容差，`:788` 的分支，`:808` 的 `found.a > 0.3`。
- 给 history 加列，15MA 传 `--ip-schedule upstream`，改 χ、zhib，VS3/VS4，重调增益，拟合电导，ECCD，C++/Fortran，libdina，R12，4–10 s。

---
cursor:
  subagentId: "bc-b2d29d2f-d869-5d59-b8c7-d941a1c87584"
---

# CEDES ITER 纯 Python：7.5MA_30ka_ohmic 第十三份方案（S1i：第一次自由边界从上游 `ptoke0` 的 ψ 起步）

对象：`meng-wiki/cedes` 分支 `cursor/iter-dina-py-338e`，基于 `1481139`（`14811398013566c3d78cd676befd45fccd1b5ddb`）。下文 CEDES 行号对 `1481139` 成立。上游只读：`iterorganization/DINA-IMAS` `release/3.4`（`91f28d3a7a62abd267f8bd87d2c892b2962ac338`），上游行号对这个提交成立。数字以 `docs/iter-dina-py-75ma-ohmic-s1/说明.md` 的「1.100–1.202 s 按上游给定电流（S1h，行号更正后）」一节为准（`runs/s1h_ip`、`runs/s0_15_ip`）。B、R 的定义仍用 `docs/cedes-iter-py-75ma-ohmic-plan.md` §4.4。S1h 方案原文不删不改。

本文只是计划。本轮不改仿真代码、不跑放电、不开 PR。

## 约束（不变，另加三条）

只写 Python。不写 C++/Fortran，不改 Fortran，不调用 libdina。不拟合电导，不加 ECCD，不改 `ech.dat`，不重调增益，不把线圈电流钉到 `scr_data`，VS3/VS4 不动，不放宽门槛，R12 不动。15MA 0–11.5 s 原有各列保持逐位相同。不进 4–10 s。不合并，不开 PR。

另加：给定电流不延长（仍只到 1.202 s），时间表不改，1.60 m 击穿圆不回退。

## 0. 结论

### 0.1 核对说明

说明的 S1h 一节和实现者报的数逐一相同：1.198 s 99000 A，1.200、1.202 s 101000 A，1.204 s 117665 A，1.206 s 79336 A；F3 两步 0.016665、0.038329 MA；F4 两行 a = 0.279866 m、Rmin = 7.812360 m；B1 给定，B2 0.081434 MA，B3 397.10 eV，B4 1.50 s 仍是椭圆；R1–R14 的数和判定也相同。15MA 是逐位相同：2551 行，表头 135 列相同，每一列 `n_diff` 0、最大绝对差 0，`zhib_final` 0.45，`stopped` 为 `completed`。

### 0.2 history 表怎么读

| t_s | 模式 | Ip (kA) | a (m) | Rmin (m) | Rmax (m) | lim_R (m) | 出处 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1.100–1.198 | ellipse | 1→99 给定 | 1.6 | 4.280 | 7.48 | nan | 50 行都一样 |
| 1.200 | free | 101 给定 | 1.729 | 4.104 | 7.562 | 4.1053（内侧） | |
| 1.202 | free | 101 给定 | 1.823 | 4.102 | 7.748 | 4.1053（内侧） | |
| 1.204 | free | 117.7 电路解 | 2.106 | 4.151 | 8.364 | 8.3628（外侧） | |
| 1.206 | free | 79.3 | 1.352 | 5.661 | 8.366 | 8.3628 | |
| 1.208 | free | 55.4 | 0.598 | 7.173 | 8.369 | 8.3628 | |
| 1.210 | free | 43.0 | 0.2799 | 7.812 | 8.372 | 8.3711 | |
| 1.212–1.500 | ellipse | 43.8→149 | 0.2799 | 7.812 | 8.372 | 8.3711 | 几何冻结 |

由此得到四点：

1. **1.100–1.198 s 的 50 行就是 1.098 s 的回退圆，原封不动。** a = 1.6、Rmin = 5.88 − 1.6、Rmax = 5.88 + 1.6，`lim_R` 是 nan（`EqResult` 回退对象没有 `lim_R`）。说明里 1.1 s 的 E_loop 是 0，也是同一件事：E_loop 是 R = 6.2 m 处 ψ 的差分（`a_dina.py:319-324`），ψ 在这一段没有变。1.200 s 的 −921 V/m 对应 ψ(6.2, 0) 在 2 ms 里跳了 921 × 6.2 × 0.002 ≈ 11.4，即从合成圆换成了物理通量。
2. **外移不是在给定结束后才开始的。** 自由边界从 1.200 s 开始，比给定结束早两步。1.200 → 1.202 s Ip 都钉在 101 kA，Rmax 已从 7.56 走到 7.75 m（+0.186 m），a 从 1.73 涨到 1.82 m，靠在内侧限制器上。1.204 s 是第一次电路解，Rmax 一步到 8.364 m，贴上外侧限制器，a = 2.11 m，几乎占满真空室。所以不能说「给定结束后自由边界步自己这样走」。
3. **101 → 118 → 79 kA 是形状的结果，不是原因。** 用 `Lp_li05`（li 取 0.5，只作量级参考）乘 Ip：1.202 s 1.134，1.204 s 1.312，1.206 s 1.381，1.208 s 1.566，1.210 s 1.614。1.204 s 这一步 L 只降了 0.7%，Ip 却涨了 16.5%，多出来的来自互感项：电流中心已经移到外侧限制器边上。1.204 → 1.210 s 内缘从 4.15 m 退到 7.81 m，L 涨到 3.37 倍，Ip 降到 0.365 倍，大体是磁链守恒下随 L 掉下来的。这是推断，下面由 F3 判。
4. **1.25 s 和 1.50 s 逐位相同，是因为几何被冻结了。** 1.212 s 起 `not geo.diverted and geo.a <= 0.55 and t < 1.5` 成立（`a_dina.py:776`），回到椭圆支；那里只在 `found.a > 0.3` 时才接受新几何（`:794`），而 a = 0.27987 m < 0.3，所以 1.212–1.50 s 的 a、Rmin、Rmax 一位不变，直到 1.51 s 再进自由边界。这个分支本片不动（S1h §5 已列）。F4 不对的根子在 1.200–1.210 s。

### 0.3 能点名的不一致：1.200 s 第一次自由边界从哪个 ψ 起步

**上游**（只读，`91f28d3`）：

| 位置 | 内容 | 作用 |
| --- | --- | --- |
| `n_matlab_kav.f:423, 535` | `call ptoke0()` | 给定段每一步都调（1.100 s 走 423，1.102–1.198 s 走 535） |
| `neqm.f:53, 72-73` | `curd=tpl/(pi*eu**2)`；`if(dist.gt.eu )go to 9`；`work(kk)=curd` | 在半径 `eu` 的圆盘里铺均匀电流 |
| `neqm.f:227` | `psi(i,j)=pspl(kk)+psext(kk)` | 圆盘解出的等离子体通量加这一刻的外场 |
| `neqm.f:230` | `psi_g(i,j)=psi(i,j)` | 存成下一次 `psi_tot` 的松弛基准 |
| `n_matlab_kav.f:849, 872` | `call ptoke1()`；`if(it1.ne.0.and.niter.lt.200)go to 1` | tt = 1200 切换那次的自由边界迭代 |
| `neq0_sep_lim_32.f:93` | `pspl_temp(i)=pspl(i)` | 存进来的 `pspl`（第一次就是 1.198 s 圆盘的） |
| `neq0_sep_lim_32.f:96` | `call psi_tot()` | 重算总通量 |
| `neq0_sep_lim_32.f:2733, 2736` | `psi0=pspl(kk)+psext(kk)`；`psi(i,j)=omega*psi0+(1.-omega)*psi_g(i,j)` | 往 `psi_g` 松弛，第一次的 `psi_g` 是 `neqm.f:230` 留下的 |
| `neq0_sep_lim_32.f:100` | `psi_g(i,j)=psi(i,j)` | 之后的基准 |
| `neq0_sep_lim_32.f:226` | `pspl(i)=0.5d0*(pspl_temp(i)+pspl(i))` | 等离子体通量半步混合，第一次混的是圆盘的 `pspl` |

`ptoke1` 在 `psi_tot` 之后由当前 ψ 重算 `pom_lim`、`psi_b`、`bound_coor`，再铺电流。也就是说，上游 1.200 s 第一次自由边界的初值是 **1.198 s 的圆盘解 `pspl` 加当前外场**，边界也是从这个 ψ 算出来的。

**CEDES**（`1481139`）：

- 1.098 s 放入时，铺出的 ψ 找不到 a ≥ 0.2 的边界，换成合成圆 `psi = np.where(rho2 <= 1.0, 1.0 - rho2, -0.05)`，`geo` 是 `psi_b = 0`、`psi_a = 1` 的 `EqResult`（`a_dina.py:576-582`）。`psi_pl = psi - psi_ext`（`:586`），`psi_ext` 是 1.098 s 的外场。这个合成 ψ 没有外场成分，单位也不是通量。
- 1.100–1.198 s 椭圆支每步都算了 `trial = _solve_painted(em, psi_conductors(em, I), jg)`（`:792`），这就是 `ptoke0` 那件事（铺电流、加当前外场、解 ψ）。但 `t + dt < 1.2` 时 `:794` 不成立，走 `:799-800`，`trial` 被丢掉，`psi`、`psi_pl`、`geo` 一直是 1.098 s 的合成圆。
- 1.200 s `equil_step` 拿到的就是这个合成 ψ、`psi_ext(1.098 s)` 算出的 `psi_pl` 和 `psi_b = 0`、`psi_a = 1` 的 `geo`（`:808-811`）。`picard_update` 第一次按这个 `geo` 的通量标签在合成 ψ 上铺电流（`ptoke.py:379-383`），之后每次只把 ψ 往新解拉 0.33、把 `psi_pl` 混 0.5（`ptoke.py:465-466`）。
- 外迭代在 k ≥ 10 后每次把 eps 乘 1.5（`a_dina.py:122-124`）。说明记的 1.200、1.202、1.204 s 外迭代是 43、38、40 次，接受时的 eps 是 1e-5 × 1.5^(n−10)：6.47、0.852、1.92。中位数 18 次对应 2.6×10⁻⁴。这三步是在相对变化 O(1) 的容差下收下的，初值的影子没有被迭代消掉。容差本片不动，只用来说明初值为什么要紧。

所以不一致就是一处：**上游第一次自由边界从 `ptoke0` 的 `pspl + psext` 起步（`neqm.f:227, 230`；`neq0_sep_lim_32.f:93, 96, 2733, 2736`），CEDES 从 1.098 s 的合成圆起步（`a_dina.py:576-582, 586`），并且丢掉了每步已算出的 `trial`（`:792-800`）。** 这正是 S1h 交接写的那一处，行号已按 `1481139` 更正（S1h 写的 `:550-551` 现在是 `:577-578`，所在块是 `:576-582`）。

推断（不是保证，由 F3、F4、G2 判）：1.200–1.202 s 给定电流下 Rmax 往外走，是这个合成初值在宽松容差下被一步步带出来的；从圆盘解起步后，1.202 s 不应再外移那么多，1.204 s 也不应一步贴到外侧限制器。

### 0.4 只换初值，不换别的

- 只换 1.200 s 那一次 `equil_step` 的三个输入：`psi`、`psi_pl`、`geo`。换成 1.198 s 椭圆支已经算出来的 `trial`、`trial − psi_conductors(em, I)`、`boundary_geometry(em, trial)`。这里的 `I` 就是 1.198 s 这步之后的线圈电流，也是 1.200 s 这步开始时的线圈电流，等于上游 `psi_tot` 用的当前 `psext`。
- `geo` 必须一起换。`_paint` 用的是传入 `geo` 的 `psi_a`、`psi_b`、`R_axis`、`Z_axis`（`ptoke.py:379-383`），只换 ψ 而保留 `psi_b = 0`、`psi_a = 1` 的回退 `geo`，物理量级的 ψ 会被整块铺满。上游也是由当前 ψ 重算边界（`ptoke1` 里的 `psi_b`、`bound_coor`）。
- 1.100–1.198 s 的每一行不动：不改那一段的 `psi`、`geo`、gaps、`drive`。1.200 s 这一步的 `drive` 仍用回退 `geo`（它在 `equil_step` 之前算）。
- 已知不同、本片不改：上游圆盘是均匀电流（`neqm.f:53, 72-73`），CEDES 的 `jg` 是抛物型 `jprof` 铺在椭圆里（`a_dina.py:788`）。写进 §5。

## 1. 第 0 步：只读核对，不改代码、不跑放电

在 nkuai 上。`DINA_ROOT` 不动；上游从 `/tmp/dina-91f28d3` 读（不在就照 S1h §1 重新检出）。CEDES 用 `1481139` 的工作区和已有的 `runs/s1h_ip`。

```bash
U=/tmp/dina-91f28d3
git -C $U rev-parse HEAD
for l in 423 535 849 872; do printf "kav:%s|" $l; sed -n "${l}p" $U/src/scenario/n_matlab_kav.f | tr -d '\r' | sed 's/^[ \t]*//;s/[ \t]*$//'; done
for l in 53 72 73 227 230; do printf "neqm:%s|" $l; sed -n "${l}p" $U/src/scenario/neqm.f | tr -d '\r' | sed 's/^[ \t]*//;s/[ \t]*$//'; done
for l in 93 96 100 226 2733 2736; do printf "neq0:%s|" $l; sed -n "${l}p" $U/src/scenario/neq0_sep_lim_32.f | tr -d '\r' | sed 's/^[ \t]*//;s/[ \t]*$//'; done
git rev-parse HEAD
sed -n '122,124p;576,582p;586p;774,776p;792,800p;806,811p' cedes/dina/a_dina.py
sed -n '379,383p;465,466p' cedes/dina/ptoke.py
python - <<'EOF'
import csv, json, math
rows = list(csv.DictReader(open("runs/s1h_ip/history.csv")))
sel = [r for r in rows if 1.0975 < float(r["t_s"]) < 1.2125]
print("H n", len(sel))
cols = ["t_s", "eq_mode", "Ip_A", "a_m", "Rmin_m", "Rmax_m", "lim_R", "z_cur", "Lp_li05", "E_loop"]
for r in sel:
    print("H", *[r[c] for c in cols])
for r in sel:
    t = float(r["t_s"])
    if any(abs(t - x) < 1e-6 for x in (1.198, 1.202, 1.204, 1.206)):
        print("C", r["t_s"], *[r[f"I_c{k}"] for k in range(11)])
ell = [r for r in sel if 1.0995 < float(r["t_s"]) < 1.1985]
print("E n", len(ell),
      "a", sorted({r["a_m"] for r in ell}),
      "Rmin", sorted({r["Rmin_m"] for r in ell}),
      "Rmax", sorted({r["Rmax_m"] for r in ell}),
      "lim_R", sorted({r["lim_R"] for r in ell}),
      "E_loop", sorted({r["E_loop"] for r in ell}))
s = json.load(open("runs/s1h_ip/summary.json"))
print("S", s.get("n_outer_max"), s.get("n_outer_median"))
EOF
```

预测（逐条写「对」或「不对」，打印原样贴进说明新一节）：

- **P0a**：上游 `rev-parse` 是 `91f28d3a7a62abd267f8bd87d2c892b2962ac338`，CEDES `rev-parse` 是本方案提交（父提交 `1481139`），`cedes/` 下的文件与 `1481139` 相同。
- **P0b**：上游十五行去掉首尾空白后依次是 `call ptoke0()`、`call ptoke0()`、`call ptoke1()`、`if(it1.ne.0.and.niter.lt.200)go to 1`、`curd=tpl/(pi*eu**2)`、`if(dist.gt.eu )go to 9`、`work(kk)=curd`、`psi(i,j)=pspl(kk)+psext(kk)`、`psi_g(i,j)=psi(i,j)`、`pspl_temp(i)=pspl(i)`、`call psi_tot()`、`psi_g(i,j)=psi(i,j)`、`pspl(i)=0.5d0*(pspl_temp(i)+pspl(i))`、`psi0=pspl(kk)+psext(kk)`、`psi(i,j)=omega*psi0+(1.-omega)*psi_g(i,j)`。
- **P0c**：CEDES 打印里能看到：`if k >= 10:` 和 `eps *= 1.5`；`if geo is None or geo.a < 0.2:`、`psi = np.where(rho2 <= 1.0, 1.0 - rho2, -0.05)`、`geo = EqResult(`；`psi_pl = psi - psi_ext`；`ip_given = _upstream_tpl_A(t + dt) if ip_schedule == "upstream" else None`；`if t + dt < 1.2 or not geo.diverted and geo.a <= 0.55 and t < 1.5:`；`trial = _solve_painted(em, psi_conductors(em, I), jg)`、`found = boundary_geometry(em, trial)`、`if found is not None and found.a > 0.3 and t + dt >= 1.2:`；`eq_mode = "free"` 和 `equil_step(` 的调用；`ptoke.py` 的 `span = max(geo.psi_a - geo.psi_b, 1e-8)`、`psi_pl_mix = 0.5 * (psi_raw - psi_ext) + 0.5 * psi_pl`、`psi_next = (1.0 - 0.33) * psi + 0.33 * (psi_ext + psi_pl_mix)`。
- **P0d**：`H n` 是 58（1.098–1.212 s）。`E n` 是 50；集合 `a` 只有 `1.6`，`Rmin` 只有 `4.279999999999999`，`Rmax` 只有 `7.48`，`lim_R` 只有 `nan`，`E_loop` 只有 0（`0.0`）。1.200 s 的 `E_loop` 在 −950 到 −900 V/m 之间。H 行的 a、Rmin、Rmax、lim_R、Ip 与本文 §0.2 表相同。
- **P0e**：`S` 是 `43` 和 `18.0`。
- **P0f**（报告）：`C` 四行（1.198、1.202、1.204、1.206 s 的 `I_c0`–`I_c10`），连同 H 表原样贴进说明。

判定：任何一条 P0a–P0e 不对就停，写出对不上的行，不改代码。P0d 不对说明 1.100–1.198 s 不是回退圆，§0.3 的前提不成立，这一片改成只读：把 H 表、C 表贴进说明，写「1.100–1.198 s 不是回退圆」，停。

## 2. 改动：1.200 s 第一次自由边界从 1.198 s 的 `trial` 起步

只这一件事，只在 `ip_schedule == "upstream"` 时生效。默认 `circuit` 路径一行不走新代码，15MA 逐位不变。行号是 `1481139` 的。

### 2.1 `cedes/dina/a_dina.py`

- 模块级函数 `_upstream_seed(em, I, trial, found, jg)`，返回 `(psi, psi_pl, geo)` 或 `None`：
  - `current_center` 在函数里从 `cedes.dina.ptoke` 导入（`run` 里也是局部导入，`:564`）。
  - `found is None` 时返回 `None`。
  - 否则 `found.j = jg`，`found.confined = True`，`found.r_cur, found.z_cur = current_center(em, jg)`，返回 `(trial, trial - psi_conductors(em, I), found)`。
  - 上面一行注释写出处：上游给定段每步 `ptoke0` 留下 `psi = pspl + psext`、`psi_g = psi`（`neqm.f:227, 230`），切换那次 `ptoke1` 从它起步（`neq0_sep_lim_32.f:93, 96, 2733, 2736`）。
- `run` 里，进主循环前加 `seed_prev = None`。
- 椭圆支（`:776` 起）：在 `found = boundary_geometry(em, trial)`（`:793`）之后加：`ip_given is not None and t + dt < 1.2` 时 `seed_prev = (trial, found, jg)`。只存，不改 `psi`、`psi_pl`、`geo`。`:794-805` 不动。
- 自由边界支（`:806`）：调 `equil_step` 之前，`ip_given is not None and seed_prev is not None` 时：
  - `got = _upstream_seed(em, I, *seed_prev)`，然后 `seed_prev = None`。
  - `got` 不是 `None`：`psi, psi_pl, geo = got`，打一行 `print(f"seed {t + dt:.3f}s  a={geo.a:.3f} Rmin={geo.Rmin:.3f} Rmax={geo.Rmax:.3f} psi_b={geo.psi_b:.4f} diverted={geo.diverted}", flush=True)`。
  - `got` 是 `None`：打 `print(f"seed {t + dt:.3f}s  none", flush=True)`，输入照旧。
  - `equil_step(...)` 的调用本身不改。
- 其余都不动：放入（`:566-591`）、回退合成 ψ 本身（`:576-582`，1.100–1.198 s 仍用它记 E_loop 等列）、`:776` 的分支条件、`:794` 的 `found.a > 0.3`、`_paint_ellipse` 和 `jprof`、`equil_step`、`_one_equil`、`picard_update`、eps 的放宽、`_upstream_tpl_A`、`step_prescribed_ip`、`drive`、KMC、VS、杂质、热导、`update_zhib`。history、检查点不加列不加键，`summary.json` 不加键。

`tests/dina/test_no_forcing.py` 会扫 `a_dina.py` 的文本：不要写出含 `integ` 的字，不要出现 `I[:11] = ...coils_Aturns`。

### 2.2 测试

`tests/dina/test_ip_schedule.py` 加一项：

- (e) `_upstream_seed(em, I, trial, None, jg)` 返回 `None`。`em` 用文件里已有的取法或最小桩；拿不到 `em` 时只测 `found is None` 这一支（函数第一行就返回）。

改前在 `1481139` 上跑 `pytest tests/dina -q`，应是 50 项全绿；改后 51 项全绿。有不过的就停，不跑放电。

## 3. 回归和重跑

### 3.1 15MA

```bash
python -m cedes.dina --scenario $DINA_ROOT/machines/iter/15MA_40ka --end 11.5 --out runs/s0_15_seed --checkpoint 4.0 10.40 11.20
python tools/csv_diff.py runs/s0_15_eu/history.csv runs/s0_15_seed/history.csv --key t_s --exact --strict-columns
```

必须：退出码 0，2551 行，表头相同（135 列），每一列最大绝对差 0。`zhib_final` 仍是 0.45。不传 `--ip-schedule`，不传 `--ptoke0-eu`。log 里没有 `seed` 行。任何一条不成立就停，写出第一处有差的行和列。

### 3.2 ohmic 到 4.0 s

```bash
python -m cedes.dina --end 4.0 --ptoke0-eu 1.60 --ip-schedule upstream --out runs/s1i_seed --checkpoint 1.30 2.20 4.0 | tee runs/s1i_seed.log
grep '^seed' runs/s1i_seed.log
python tools/csv_diff.py runs/s1h_ip/history.csv runs/s1i_seed/history.csv --key t_s --exact --strict-columns --tmax 1.199
python tools/ramp_compare.py runs/s1i_seed/history.csv --xmax 4 --svg docs/iter-dina-py-75ma-ohmic-s1/75ma-ohmic-s1.svg
python tools/vacuum_rail_audit.py runs/s1i_seed/history.csv --t1 1.1
```

然后用 S1f 方案 §1 的 T 表脚本（`docs/cedes-iter-py-75ma-ohmic-s1f-plan.md:52-70`），文件换成 `runs/s1i_seed/history.csv` 再打一次，和说明里 `runs/s1h_ip` 的 T 表并列。再用 §1 的 Python 段把文件换成 `runs/s1i_seed/history.csv` 打一次 H 表和 C 表。

### 3.3 预测（逐条写「对」或「不对」）

- **F0**：t ≤ 1.199 s 每一行每一列和 `runs/s1h_ip` 相同（真空段加整段给定椭圆，包括 E_loop）。不对就停，是改动漏到了 1.200 s 以前。
- **F1**：1.100–1.198 s 的 `Ip_A` 是 1000 + 2000(k − 1)，1.200、1.202 s 是 101000，绝对差 ≤ 1e-6 A。不对就停。
- **G1**：log 里恰好一行 `seed 1.200s`，而且不是 `none`。是 `none` 就记「1.198 s 的 `trial` 找不到边界，改动没有生效」，1.200 s 以后应与 `runs/s1h_ip` 相同；照填 §3.5，不再加改动，停。
- **F2**（报告）：1.198–1.212 s 每一行的 `eq_mode`、`a_m`、`Rmin_m`、`Rmax_m`、`lim_R`、`lim_Z`、`z_cur`、`Lp_li05`，与 `runs/s1h_ip` 并列。1.200、1.202、1.204 s 三步的外迭代次数和通量残差，并算出接受时的 eps = 1e-5 × 1.5^max(0, n − 10)。`seed` 那一行原样贴。
- **G2**（判，不停）：1.200 → 1.202 s 的 Rmax 增量 ≤ 0.05 m（`runs/s1h_ip` 是 +0.186 m）。依据是 §0.3 的推断：给定电流下的外移来自合成初值。
- **F3**（主判据之一）：1.202 → 1.204 s 和 1.204 → 1.206 s 两步的 |ΔIp| 都 ≤ 0.02 MA。`runs/s1h_ip` 是 0.016665、0.038329 MA。
- **F4**（主判据之二）：1.25 s 和 1.50 s 两行都满足 a ≥ 0.8 m 且 Rmin ≤ 6.5 m。`runs/s1h_ip` 两行都是 a = 0.279866 m、Rmin = 7.812360 m。
- **F5**（报告）：B1、B2、B3 和 `runs/s1h_ip` 并列。B1 写「过（给定，101 kA，不作证据）」。
- **F6**（报告）：B4。1.5000000000000002 s 的 `eq_mode`。`:776` 没动。
- **F7**（报告）：1.3 s 十一路线圈相对 `scr_data` 的偏差，和 `runs/s1h_ip` 并列。
- **F8**（报告）：4.0 s 的 τ_E/τ_oh 和四个拆分数（`tau_cond/tau_oh`、P_cond/P_oh、P_rad/P_oh、dW/dt/P_oh），zhib 最小、最大及时刻，`zeff_mean` 在 2.0、3.0、4.0 s。R12 不作预测，照实填。

### 3.4 停止条件

- §1 有不对：停，不改代码。
- `pytest` 有不过：停，不跑放电。
- §3.1 任何一条不成立：停。
- F0 或 F1 不对：停，查改动。
- 任何一步抛异常（`left the vessel`、外迭代不收敛、`non-finite circuit state`、`no plasma current on the previous surfaces`）：停。写出 t、异常文字、`seed` 行、最后三行的 `t_s,eq_mode,Ip_A,Te0_eV,a_m,Rmin_m,Rmax_m,lim_R,z_cur,dzdt`。不改第二处，不换回合成初值再跑别的。本片记「完成：停在 t = …」。
- 跑到 4.0 s：B1–B4、R1–R14 按 `cedes-iter-py-75ma-ohmic-plan.md` §4.4 全部重填，一个都不改。
- F3 或 F4 不对：照写，这一片不再加改动。交接里写 G2 的结果，并写一句：初值换成圆盘解后 1.200–1.210 s 还是这样走，就说明这段运动是 CEDES 自由边界步本身在宽松容差下的行为，下一片只做只读表，不再找上游行。

### 3.5 报告项（不作门槛）

- §1 的 P0a–P0f 打印、§0.2 表、§0.3 两张对照，原样贴进说明。
- `runs/s1h_ip` 和 `runs/s1i_seed` 的 T 表、H 表、C 表并列。
- 说明原有的报告项（场零点、E_loop、Te、Zeff、P_oh、P_ech、g1/g2 偏差、十一路线圈偏差、raw/ff/excess），能算的照算。0–1.1 s 的 V1、V2a–V2e 照抄（F0 保证相同）。E_loop 在 1.2 s 单独写出（`runs/s1h_ip` 是 −921 V/m；1.200 s 的 E_loop 仍是从合成 ψ 差分来的，照写，不作判断）。
- 1.30–1.45 s 每一行，以及 2.0、2.16、3.0、4.0 s 的 `t_s,zhib,tau_e,tau_oh,tau_cond,P_cond,P_oh,Te0_eV,Ip_A,zeff_mean`，和 `runs/s1h_ip` 同一时刻并列。

## 4. 完成的定义

- 第 0 步 P0a–P0e 都对。
- `pytest tests/dina -q` 51 项全绿；15MA 0–11.5 s 每一列 0 差；ohmic F0、F1 成立。
- `runs/s1i_seed` 跑到 4.0 s，或按 §3.4 停下并写出原因。
- `docs/iter-dina-py-75ma-ohmic-s1/说明.md` 末尾追加一节「1.200 s 第一次自由边界从 `ptoke0` 的 ψ 起步（S1i）」。内容：§0.2、§0.3、§1 的打印，§3.1 回归，F0–F8、G1、G2，§3.4 的结局，§3.5 的报告项和 B/R 表。原有各节不删不改。跑到 4.0 s 才重画图。
- 只提交 `cedes/dina/a_dina.py`、`tests/dina/test_ip_schedule.py`、说明和图，到 `cursor/iter-dina-py-338e`。不开 PR，不合并。

## 5. 不在这一片做

- 把给定电流延长到 1.202 s 以后，或改时间表。
- 1.60 m 击穿圆回退，或几何上的第二处改动。
- 圆盘电流的形状：上游均匀（`neqm.f:53, 72-73`），CEDES 抛物型（`a_dina.py:570, 788`）。
- 外迭代容差放宽（`a_dina.py:122-124`）、`picard_update` 的混合系数（`ptoke.py:465-466`）。
- 1.212–1.50 s 回到椭圆支（`a_dina.py:776`）和 `found.a > 0.3`（`:794`）。
- 1.200 s 的 `drive` 用回退 `geo`，1.100–1.198 s 的 E_loop 用合成 ψ。
- 15MA 传 `--ip-schedule upstream`。
- 把线圈电流钉到 `scr_data`，VS3/VS4，重调增益，拟合电导，ECCD，C++/Fortran，R12，放宽门槛。
- 4–10 s 不开始。

---
cursor:
  subagentId: "bc-7f0e8b61-7ebd-5823-848f-96ccad318f51"
---

# Scenario_1a 电流驱动：跑到 4.000 s（equil2）

## 结论

到了。一次纯 Python 运行跑完 t = 4.000 s，3.5 s 之后全部是 `equil2`，等离子体一直受约束，1.098 s 之后 A4 零违例，`|z_cur|` 最大 0.244 m，没有一行贴外侧限制器（`lim_R ≥ 8.30` 且 `|Rmax − lim_R| ≤ 0.02`）。15MA `history.csv` md5 仍是 `8cc7c2482366783476a9fc72c319ff50`。

有两件事要 Meng 定：

1. **`--ff-current` 与 DINA 不一致。** 能跑通靠的是自由边界电流取 `j_φ = FF'/(μ0 R)`，平衡里不带压力项。已提交 DINA 每步 `pp_calc`（`n_matlab_kav.f:976, 1877`；`ndop1_new2_400.f:2005`）按 `te0、tq0、pne` 算 p'，是带压力的。按 DINA 写的 `--pff-split`（真实压力）在 1.200 s 就贴外侧限制器，1.64 s 停（见第 3 节）。
2. **A3 不过。** 1.20 s 相对差 0.262（按构造，73 800 A 对 100 kA）；1.30 s 0.517；1.200→1.202 s 不单调。门槛没有放宽。

## 位置

- 仓库 `meng-wiki/cedes`，分支 `cursor/iter-scenario-1a-4000ms-8f51`，HEAD `250da8e`，起点 `622eaf6`。没有开 PR。
- worktree：`/home/nkuai/data/workarea/cedes-iter-1a-4000ms-8f51`
- 运行目录：`/home/nkuai/data/workarea/cedes-iter-1a-4000ms-8f51/runs/c4_zc`（`history.csv` md5 `a5511034935dbffdefc9f6777260b93c`，1801 行）
- 场景目录 `runs/scen1a_root` 从 343e worktree 原样拷来（`tt_kavin = 3.5`）。Python 用 `/home/nkuai/data/workarea/cedes-iter-parity-f6d4/.venv/bin/python`。

```
python -m cedes.dina --scenario runs/scen1a_root --coil-drive scr --ptoke0-eu 1.60 \
  --scr-breakdown-ip --scr-breakdown-ip-end-A 73800 \
  --skin-current --ff-current --ellipse-zcur --end 4.0 --out runs/c4_zc
```

线圈仍是 `scr_data.dat` 11 路（A1 最大差 0），没有 volt.dat、KMC、`--scr-vfield`。击穿段 1.098–1.200 s 线性升到 73 800 A，1.202 s 起 `Ip` 由回路解。

## 1. 1.200 s、3.500 s、4.000 s

| t (s) | 阶段 | Ip (A) | Ip_ref (A) | Rmin (m) | Rmax (m) | z_cur (m) | a (m) | lim_R (m) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1.200 | break / free | 73 800 | 100 000 | 4.1051 | 6.9122 | 0.1492 | 1.404 | 4.105 |
| 3.500 | break / free | 1 732 412 | 1 600 000 | 4.1040 | 7.9969 | 0.1726 | 1.946 | 4.105 |
| 4.000 | equil2 / free | 1 891 378 | 1 719 048 | 4.1042 | 7.9660 | 0.1435 | 1.931 | 4.105 |

内壁限位（`lim_R = 4.105`）。3.5 s 的 `Ip` 比表高 8.3%，4.0 s 高 10.0%。

## 2. A0–A4

| 门槛 | 结果 |
|---|---|
| A0 | 过。`completed`，t = 4.000 s，1801 行，`Ip_A` 无 NaN。 |
| A1 | 过。11 路最大差 0。 |
| A2 | 过。`Vff/Vfb/Vterm` 全 0，`V_VS3` 全 NaN。 |
| A3 | 不过。1.20 s 0.2620；1.30 s 0.5169（101 019 A 对 209 091 A）；1.200 s 73 800 A → 1.202 s 63 271 A。 |
| A4 | 过。0 违例。a ∈ [0.30002, 1.977] m，Rmin ≥ 4.084 m，`|z_cur|` ≤ 0.244 m。 |

1.208–1.404 s 等离子体被挤在内壁上，走椭圆支，a 在 0.30–0.57 m。a 保持在 0.3 以上，是椭圆支只在 `found.a > 0.3` 时才收下新几何（原有代码）。去掉椭圆支的探针里，自由边界在 1.22–1.46 s 的 a 是 0.25–0.27 m。1.406 s 起回到自由边界，a 一步涨到 1.4 m。

## 3. 每处改动和前后对比（都到 4.0 s，同一条 1a 命令）

新开关默认都关，关着时 15MA 逐位不变。

| 提交 | 改动 | 之前 | 之后 |
|---|---|---|---|
| `b66a324` | `--skin-current`：break 段 1.200 s 后，I_enc 按电阻扩散，边界 I_enc(1) = 回路 Ip（趋肤）。原代码只按 Ip 等比缩放，li 冻结在约 0.92；DINA 15MA 示例 li 从 0.98 降到 0.56 | 基线 1.71 s 停（外限制器） | 1.70 s 停；1.202 s 不变 |
| `058ae08` | `--pff-split`：自由边界 `j_φ = R p' + FF'/(μ0R)`，p = e(ne Te + ni Ti)，FF' 使 R_axis 处等于 j(ρ)。DINA 的 pp_calc 做法 | 1.70 s（带 skin） | 1.200 s a = 0.42 m 贴外限制器，1.64 s 停 |
| `4bdae20` | `--ff-current`：同一公式，p' = 0 | 1.70 s（带 skin） | 到 4.000 s；A4 违例 99 行（1.208–1.404 s 椭圆支 z_cur 为 NaN） |
| `80344e3` | p_of_rho 只在设了时才传，修 `test_ip_schedule.py` 的 monkeypatch | — | pytest 81 passed / 12 skipped；带 DINA_ROOT 93 passed |
| `250da8e` | `--ellipse-zcur`：1.200 s 后椭圆支记录所画电流的中心为 z_cur | A4 违例 99 | A4 违例 0；与上一行只差 `z_cur` 一列 99 行 |

## 4. 为什么是这条路（未提交的探针，数据在同一 worktree 的 `runs/x_*`）

- 原代码把 j(ρ) 当磁面函数平铺，等效 β_p ≈ 0.5、li ≈ 0.92 不随时间变。按 R 加权 `(R_axis/R)^k` 扫：k = 0、0.3 外限制器；k = 0.5 撑到 1.21 s 后 z 漂到 0.3 翻到外侧，1.87 s 停；k = 0.7、1 内壁挤压。k = 1 跑到 4.0 s。
- 用 scr 线圈加 scr 的 Ip(t) 细丝放在 (6.2, 0)，CEDES 真空室响应下的外场：取 DINA 15MA 示例的 β_p + li/2（1.3 s 0.47，2.0 s 0.31）和 a = 2 m，外场比所需高 3–20%（2.0 s 29.4 mT 对 27.2 mT）；取 CEDES 原来的 0.7、a = 1.6 m，1.5 s 后外场不够（2.0 s 29.4 对 35.4 mT）。线圈和真空室（`res_coef = 1`，总电阻 7.43 µΩ，最长 L/R 0.59 s）撑得住内壁限位的大等离子体。差在等离子体一侧的 Λ。
- 带 skin 和 `--pff-split` 把压力乘系数扫：0、0.05 内壁挤压后恢复、到 4.0 s；0.065–0.2 都在 1.204 s 前后 z 越 0.3、翻到外侧、1.60 s 停。没有一个有限压力能在 1.200 s 留住大等离子体。
- DINA 15MA 示例（`dina-flattop-handoff/runs/example/scheme_c`，补过 B→C 的库）1.20–1.21 s β_p 1.0–2.0，rmag 恒为 6.200 m、zmag ~1e-14 m，是虚拟场钉住的；1.25 s 后 β_p 0.28，2 s 0.05。DINA 在高 β_p 那一段靠虚拟场。本轮没有加虚拟场。
- 击穿末端取表值 100 kA（只作证据）：p = 0 也在 1.20 s a = 1.97 m 后贴外侧，1.6 s 失败。73 800 A 是好的一侧，不需要动。

## 5. 回归

- 15MA，命令不带任何新开关：`python -m cedes.dina --scenario $DINA_ROOT/machines/iter/15MA_40ka --end 11.5 --out runs/r15_head --checkpoint 4.0 10.40 11.20`，HEAD `250da8e`，`history.csv` md5 `8cc7c2482366783476a9fc72c319ff50`。起点 `622eaf6` 上同一命令也是这个值。
- 1a 旧命令（不带新开关，到 1.30 s）md5 `7cd92bab081d5897d657acf3bddd0091`，与 `runs/s1a_scr130_center` 相同。
- `DINA_ROOT` HEAD `d68cd639`，对照树 `ce65c848` 没有动。

## 6. 要 Meng 选

- 接受 `--ff-current`（平衡不带压力，等效 β_p = 0）作为 tt ≤ tt_kavin 这一段的做法；或者要求带真实压力，那 1.200–约 1.25 s 需要位置控制（DINA 用的是虚拟场，现在是关着的）。
- A3 在 1.20 s 按构造不过；1.30 s 的 0.517 来自 1.21–1.40 s 内壁挤压期间 Ip 增长慢（约 0.6 MA/s）。

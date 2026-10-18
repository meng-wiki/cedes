# DINA 参考输出：EXL-50U 14793 / 14794 / 14795 启动与爬升段（t_dina 0–800 ms）

供 CEDES 启动/爬升段对比用。这里只有 DINA 的输出数据，不含 DINA 源码、tokamak 配置源文件和炮配置 YAML。

## DINA 版本与运行环境

| 项 | 值 |
| --- | --- |
| DINA 仓库 | `meng-wiki/DINA`（本机 `~/data/workarea/DINA`），`main` @ `245737241b8c31595ca001b2f18e966bfbb91562`，工作区无改动 |
| `libdina.so` | 使用仓库内已编译版本，未重编；sha256 `5afc0196f38aaafb97c93fa9b171c12e64cbea08c5cd6eae5104bf51074cf89a` |
| 炮配置 | `python/exl-50U/config/<shot>.yaml`（即 CEDES 所称的 `<shot>_v01`），sha256：14793 `9d16585e…f9151`，14794 `fc44aeca…c339d`，14795 `2f783a0d…822805` |
| Python | FusionControl `.venv`，Python 3.12.3；gfortran 13.3.0 |
| 主机 | `0a84f00b1962`（Linux 6.8，64 核），2026-10-09 运行 |

为避免改动原仓库，先把 DINA 复制到独立目录 `~/data/workarea/dina-14795-rampup/DINA_work/` 再跑；复制时排除了 `.git/`、`python/runs/`、`fromFGE_sources/`。

## 运行命令

```bash
cd ~/data/workarea/dina-14795-rampup
./run_rampup.sh 14795 802     # 另开两个会话分别跑 14793、14794，三炮并行
```

`run_rampup.sh` 会 source DINA 自带的 `python/exl-50U/_run_common.sh`，步骤与 `run_full.sh <shot> 802` 相同，只是不重编 libdina，日志也按炮号分开：

```bash
python invert_voltage.py   --config config/<shot>.yaml
python gen_full_inputs.py  --config config/<shot>.yaml
python run_exl50u_full.py  --config config/<shot>.yaml \
       --no-gif --no-plot --no-snapshots --eqdsk-interval 99999 --steps 802
python plot_ip_compare.py / plot_te_ne_evolution.py / plot_full_compare.py / plot_enit_power_terms.py --config config/<shot>.yaml
```

802 步 = 2 步 warm-up + 800 步，每步 1 ms，覆盖 t_dina = 1…800 ms。

| 炮 | 主循环耗时 | 总墙钟（含反演、生成输入、出图） |
| --- | --- | --- |
| 14795 | 279 s（348 ms/步） | 295 s |
| 14793 | 326 s（407 ms/步） | 342 s |
| 14794 | 300 s（374 ms/步） | 315 s |

## 时间轴与相位

时间换算：`t_exp[s] = t_dina[ms]/1000 − 0.5`，所以 t_dina 0–800 ms 对应 t_exp −0.5 … +0.3 s。

| 相位 | t_dina [ms] | 含义 |
| --- | --- | --- |
| A | 1–500 | 纯电路，即线圈和真空室通电。无等离子体，Ip 为 1 A 占位值，Rmin/Rmax 为占位值 0.65/0.95 |
| B | 501–520 | 击穿：配置中 `tt_br=20`，击穿时刻固定在 t_dina=500 ms（t_exp=0）。Ip 按 0D 斜坡给定，目标 ΔIp 为 60 kA |
| C | 521–541 | 平衡迭代（`equil`） |
| D | 542–800 | 自由边界演化（`equil2`，`tt_kavin=540`），即爬升段 |

注意，击穿时刻由配置指定，不是 DINA 自洽算出来的。

## 文件说明（每个 `<shot>_rampup/` 目录）

| 文件 | 内容 |
| --- | --- |
| `key_quantities_<shot>.csv` | 每 1 ms 一行：Ip（模拟/实测，单位 kA）、Rmin/Rmax（模拟/EFIT）、Rmag、Zmag、κ、Vloop、相位。由 `results/evolution_summary.csv` 和 `results/run_log.txt` 整理得到 |
| `results/evolution_summary.csv` | DINA 每步标量，共约 75 列：Ip、rmag/zmag、xleft/xright（=Rmin/Rmax）、κ、βp、li、q、Te/ne、功率项、VS PID 等 |
| `results/evolution_history.json` | 完整 history |
| `results/pf_currents_sim.csv` / `exp_currents.csv` | 13 路 PF 电流的模拟值和实测重采样值 |
| `results/run_log.txt` | 主循环逐步打印，含 Ip/Ip_EXP、Rmin/EFIT、Rmax/EFIT、κ/EFIT、q0、Te0 |
| `results/full_summary.txt` | 各阶段里程碑总结 |
| `results/bc_*` | B→C 转换诊断。`bc_phase_log.txt.gz` 是 step≥515 的 Fortran stdout，原文件 115 MB，已 gzip |
| `results/*.png, *.pdf` | Ip 对比、PF 电流对比、Te/ne 演化、ENIT 功率项诊断图 |
| `results/enit_power_terms.csv` | ENIT 功率项 |
| `run_dir_outputs/plasma.dat`, `for042` | DINA Fortran 原生时间序列输出 |
| `run_dir_outputs/fixed_{te,ne}_trace.dat` | 固定 Te/ne 轨迹 |
| `run_stdout.log` | 整次运行的终端日志 |

全程运行不生成 `equil.txt`（DINA 只在 Phase D 存点时写这个文件），也没开 EQDSK 输出（`run_full` 默认关闭，而且 EQDSK 只在 Phase C 有效）。平衡几何的时间序列请用 `evolution_summary.csv` 中的 `rmag_m, zmag_m, xleft_m, xright_m, elong`。

## 关键量概况（模拟 / 实测或 EFIT）

| t_dina [ms] | 14795 Ip [kA] | 14795 Rmin / Rmax [m] | 14793 Ip [kA] | 14794 Ip [kA] |
| --- | --- | --- | --- | --- |
| 520（B 末） | 55.0 / 81.5 | 占位 | 55.0 / 72.4 | 55.0 / 74.9 |
| 540（C 末） | 63.9 / 102.3 | 1.047 / 1.350 | 64.6 / 90.2 | 64.6 / 91.5 |
| 560 | 125.0 / 168.4 | 0.378 / 1.349 | 136.2 / 165.1 | 144.5 / 167.3 |
| 600 | 223.0 / 221.4 | 0.274 / 1.193（EFIT 0.270 / 1.256） | 218.0 / 220.5 | 225.3 / 215.5 |
| 700 | 350.3 / 370.4 | 0.274 / 1.299（EFIT 0.270 / 1.303） | 355.0 / 371.9 | 383.8 / 380.1 |
| 800 | 483.4 / 498.9 | 0.274 / 1.284（EFIT 0.270 / 1.296） | 500.7 / 503.4 | 516.9 / 499.7 |

- Phase A 中的 Ip_EXP 是实测 Ip 信号（有 −13…+22 kA 的感应偏移），模拟 Ip 在这一段只是 1 A 占位值。
- Phase D 中 Rmin 很快贴到内限制器（约 0.273 m，EFIT 约 0.270 m）。Rmax 在 600 ms 前偏小约 6 cm，650 ms 以后与 EFIT 相差在 1–5 cm 以内。
- EFIT 参考只覆盖 t_dina ≥ 600 ms（t_exp ≥ 0.1 s）。

## 一致性检查

三炮新结果与 2026-10-07 备份运行（`_backup_runs_exl50U_20261008/run_<shot>`，跑到 t_dina 745 ms）的重叠段 Ip 逐步相同，最大差值 0 A，说明结果可复现。

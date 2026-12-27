# 生成 FNO 的 Te(ρ) 样本：给本科生的一页指南

这份指南教你从一份 75 s 的存点接着往前算 0.8 s，只改三个电子沉积参数，
得到每一步的电子温度剖面 `te_rho.csv`。不用懂物理，照着抄命令就行。

> 详细机制见 [docs/fno-te-samples.md](docs/fno-te-samples.md)。本页只讲怎么跑。

## 0. 前置：拿到代码、配好 python

### 场景 A：自己电脑（Linux，Python ≥ 3.12）

```bash
git clone https://github.com/meng-wiki/cedes.git
cd cedes
git checkout ecrh-fno-samples
python -m venv .venv
.venv/bin/pip install -e .
PY="$PWD/.venv/bin/python"
```

依赖（jax、numba、numpy、scipy、pyyaml、pandas）由 `pip install -e .` 一次装齐，
numba 会自动选兼容的 numpy 版本，你不用单独装任何东西。全程不依赖 nkuai 的目录。

### 场景 B：在 nkuai 服务器上（环境已现成）

```bash
ROOT=/home/nkuai/data/workarea/cedes-iter-ecrh-15s
PY=/home/nkuai/data/workarea/cedes-iter-parity-f6d4/.venv/bin/python
cd "$ROOT"
export PYTHONPATH="$ROOT:/home/nkuai/data/workarea/cedes-iter-ecrh-15s/.pydeps"
```

- `$ROOT` 是检出的仓库根目录，里面要有 `run_fno_te.py`、`fno_te_config.yaml` 和 `tools/`。
- `$PY` 是 python 解释器路径（场景 A 里就是 `.venv` 里那个）。
- 线程数、`CEDES_CS1_BURN_START_S=300` 这些**脚本会自动设好**，你不用管。
- 不要编辑或提交 `.venv`、`.pydeps`（它们没进 git）。

## 1. 三步跑出第一组

**第 ① 步：改时间表。** 打开仓库根目录的 `fno_te_config.yaml`，文件最顶部就是
`electron_deposition` 时间表（阶跃保持），只改这个表，其余一律不动：

```yaml
electron_deposition:
  time_s: [75.0, 75.4, 75.8]      # 秒，严格递增
  center: [0.0, 0.4, 0.4]         # 带中心，[0, 1]
  radius: [0.33333, 0.2, 0.2]     # 带半宽，>= 0
  power_MW: [null, 8.0, 8.0]      # null=用 emo.dat 电子表；数字=常数 MW
```

阶跃保持：`t < time_s[0]` 用第 0 段；`time_s[i] <= t < time_s[i+1]` 用第 i 段；
`t >= time_s[-1]` 用最后一段。`power_MW` 填 `null` 时**不要加引号**。

> 要「全程常数」，也可以写三个标量键 `electron_deposition_center/radius/power_MW`
> （存在 `electron_deposition` 表时会被表覆盖），或用 `run_fno_te.py` 的
> `--center/--radius/--power` 命令行覆盖。详见
> [docs/fno-te-samples.md](docs/fno-te-samples.md) 的「时间序列表」一节。

**第 ② 步：跑一条命令。** 输出目录写一个你想要的路径：

```bash
"$PY" -u run_fno_te.py runs/fno-te/s0001_c0.40_r0.20_p8
```

这一条命令会：读 `fno_te_config.yaml` → 从 `runs/ecrh-75-80/state_t75000.pkl`
续跑 400 步（75.000 → 75.800 s）→ 把结果写进你给的目录。启动时先重放存点里的
控制器输入（约一分钟），这是正常的，不要开第二个进程。

**第 ③ 步：看输出。** 跑完看：

```text
runs/fno-te/s0001_c0.40_r0.20_p8/te_rho.csv
```

第一列 `time_s`，后面 100 列是 rho（`0, 0.010101…, 0.020202…, …, 1`），
单元格是电子温度 Te，单位 eV。

## 2. 怎么核对跑对了

日志里**必须**出现这两行（值对不上就停，不要改步长硬凑）：

```text
CS1_BURN_START_S=300.0 scheduled=1
RESUME pickle=.../runs/ecrh-75-80/state_t75000.pkl tt_ms=75000.0 tay_ms=2.0 steps_to_t_end=400 Ip_A=14872335.508126965 Te_rho0_eV=13061.381534629718 Te_rho1_eV=100.0
```

`Te_rho0_eV` 约 13061.38 eV，`Te_rho1_eV` 是 100 eV。

`te_rho.csv` 核对：

- 第 1 行是表头（`time_s,0,0.010101…,…,1`）。
- 数据一共 **400 行**。
- 第一列 `time_s` 从 **75.002** 开始，到 **75.800** 结束，步长 0.002 s。
- 后面 100 列是 rho，第 `i` 列（从 0 数）的 rho 是 `i/99`。

## 3. 批量生成 N 组（串行，一次只跑一组）

用一个文本文件列出每组参数，每行：`目录名 center radius power`。`power` 写
`null` 或数字，目录名里 `pemo` 表示留空、`p8` 表示 8 MW：

```bash
cat > fno-cases.txt << 'EOF'
s0001_c0.00_r0.33333_pemo 0.0 0.33333 null
s0002_c0.40_r0.20_p8 0.4 0.2 8
s0003_c0.80_r0.10_p5 0.8 0.1 5
EOF

while read -r name center radius power; do
  "$PY" -u run_fno_te.py "runs/fno-te/$name" \
    --center "$center" --radius "$radius" --power "$power"
done < fno-cases.txt
```

要点：

- **串行**：上一组的 python 退出，`while` 才读下一行。**不要加 `&`，不要并行**。
- 目录名带序号（补满 4 位）和三个参数，避免覆盖。
- 每组目录里会有 `deposition.yaml`（脚本生成的这组 yaml）和 `te_rho.csv`。
- 把 `fno-cases.txt` 换成 N 行就是 N 组的摆法，仍然一次只跑一组。

## 4. 不要做的事（简版）

- 不要改步长、不要改时间（就是 2 ms、400 步、75.000→75.800 s）。
- 不要开 GPU，不要跑 `tools/run_dmod_jax_*.py` 那类 jax 批处理。
- 不要开第二个计算进程，一组没结束不要启动下一组。
- 不要改线圈电压、不要改 VS3，不要改成电压前馈。
- 不要现在训练 FNO，这一步只产生 `te_rho.csv`。
- 不要把输出、`.venv`、`.pydeps` 提交进 git。

完整版见 [docs/fno-te-samples.md](docs/fno-te-samples.md) 的「不要做的事」一节。

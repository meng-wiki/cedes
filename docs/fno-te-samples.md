# 给学生：从 75 s 存点扫描电子沉积，生成 Te(ρ) 样本

这份说明对应分支 `ecrh-fno-samples`。任务是用**同一份 75 s 闭环存点**接着往前算，只改 3.5 s 之后的电子沉积，记下每一步的电子温度剖面。样本以后可以给 FNO 用。现在不要训练 FNO，也不要把 75–80 s 的线圈电压改成前馈。

一次只跑一个 Python 进程。下面的两组示例命令写在这里供抄，**不要为了读这份说明就把它跑起来**。3000 组也不要在读完说明的当下启动。

## 这版代码在做什么

3.5 s 是分界，时间存在 `S.ge2.tt`，单位是毫秒，分界值是 `tt_kavin_c = 3500`。

- **3.5 s 以前**走 0 维能量。ECRH 来自 ech.dat，由 `ech_calc` 插值成一个标量 `q_ech`（MW），没有径向沉积位置。这一版**没有改 ech.dat**，也不要为了这批样本去改它。
- **3.5 s 以后**走 `equil2` 里的 1 维能量。电子辅助加热不再只有 emo.dat 里原来的固定带宽，而是可以由 yaml 的三个键改沉积。离子通道**仍走 emo.dat** 的 `emoq`，离子带宽仍是原来的 `[0, 0.33333]`，没有新的离子旋钮。

电子功率的几何在 `cedes/dmod/m10_equil2.py` 的 `electron_band` / `set_electron_deposition` / `shape_emo`，以及 `cedes/dmod/_enit_nb.py` 的 `enit_numeric`。

归一化半径上的带是

```text
[center - radius, center + radius]
```

再截断到 `[0, 1]`：下界小于 0 就改成 0，上界大于 1 就改成 1。带内功率密度是常数，带外是 0。比较用的是网格上的 `ai`，边界是闭区间（`elo <= ai <= ehi` 才有功率）。总功率先除以带内各层体积之和，所以带内密度恒定，体积积分等于所给的电子功率。离子用另一套和，带宽是存点里已经冻结的 `w_heat1 = 0`、`w_heat2 = 0.33333`。

`power_MW` 为空时，3.5 s 之后电子功率仍是 emo.dat 的电子表（`c_emo_c7` 的 `emoe`，随时间插值）。填一个数字时，`shape_emo` 插值之后把电子功率换成这个常数 MW；离子表不动。这个替换发生在燃尽削功率之前。本存点的燃尽起点是 300 s，`tt_dw` 仍是 `1e10` ms，所以 75–75.8 s 这段**还不会**因为燃尽把 `emoe` 削成 0。环境变量如果没设成 300，就会走 47.192 s 的参考燃尽，加热和控制器都不是这一份存点的设定。

H 模那支 `(1 - ai^1.5)^2` 的沉积形状在这 0.8 s 里不会用到。存点里 `tt_h = 1e8` ms。`CEDES_CS1_BURN_START_S=300` 时，`equil2` 不会在 76.1 s 把 `tt_h` 改掉。这 400 步停在 75.8 s，本身也还没到 76.1 s。

主机 yaml 里的 `ec_heating.enabled` 保持 `false`。不要打开它。那是另一条宿主能量路径，不是这次的 dmod 闭环。

电压仍由 KMC 闭环 `get_voltages` 按当前状态计算。续跑**不会**写出线圈电压表，也不要改成读取 75–80 s 电压 csv 做前馈。

## 三个标量键（全程常数的可选写法）

实际被 `tools/run_15s_ecrh.py` 读取的文件是

```text
configs/iter_15MA_40ka_kmc.yaml
```

不是 `configs/iter_15MA_40ka.yaml`。不设环境变量时，驱动只读这一份。**默认的
`fno_te_config.yaml` 已经改成 `electron_deposition` 时间表（见下一节）；下面三个
标量键是「全程常数」的可选写法，存在时间表时会被时间表覆盖。**

| 键 | 含义 | 默认 | 单位 |
|---|---|---|---|
| `electron_deposition_center` | 带的中心 | `0.0` | 归一化小半径，无量纲 |
| `electron_deposition_radius` | 带的半宽 | `0.33333` | 归一化小半径，无量纲 |
| `electron_deposition_power_MW` | 3.5 s 后的电子辅助功率 | `null` | MW |

默认 `center = 0`、`radius = 0.33333` 时，截断后的带仍是 `[0, 0.33333]`，和改代码之前的 `w_heat1` / `w_heat2` 一样。

代码里的规则：

- `center`、`radius` 会转成浮点数。代码不另做范围报错。物理上 `center` 用 `[0, 1]`，`radius` 用大于等于 0 的数。带按上一节截断到 `[0, 1]`。
- `radius` 为负时，下界会大于上界，带是空的。
- 截断后的带里如果一个网格点都没有，体积和为 0，这一步的功率密度没有定义（除以 0）。默认半宽盖得住网格，不要把半径收到 0，除非你确认有节点正好落在中心上。
- `electron_deposition_power_MW: null`（不要加引号）或空字符串：3.5 s 后仍用 emo.dat 电子表。
- 填数字，包括 `0`：3.5 s 后电子功率改成这个常数 MW。`0` 是真的零功率，不是“空”。负值代码会当成负的 MW，样本里不要用。

这三个键**不在** 75 s 的 pickle 里。每次新进程启动时从 yaml 再读一次，所以换 yaml 再续跑，才会换沉积。存点本身不变。

想让每一组用自己的 yaml，而不是轮流改仓库里那份默认文件，设置

```text
CEDES_DEPOSITION_YAML
```

为该组 yaml 的路径。不设则仍是 `configs/iter_15MA_40ka_kmc.yaml`。

## 时间序列表（electron_deposition，默认）

`fno_te_config.yaml` 默认就是用 `electron_deposition` 表把 `center` / `radius` /
`power_MW` 做成随时间**阶跃保持**（previous/floor）的时间序列。四列等长，
`time_s` 单位是秒、严格递增：

```yaml
electron_deposition:
  time_s: [75.0, 75.4, 75.8]      # 秒，严格递增
  center: [0.0, 0.4, 0.4]         # 带中心，[0, 1]
  radius: [0.33333, 0.2, 0.2]     # 带半宽，>= 0
  power_MW: [null, 8.0, 8.0]      # null=该段用 emo.dat 电子表；数字=该段常数 MW
```

阶跃保持语义（`t` 是模拟时间，秒）：

- `t < 75.0`：第 0 段（`center=0.0, radius=0.33333, power=null`）；
- `75.0 <= t < 75.4`：第 0 段；
- `75.4 <= t < 75.8`：第 1 段（`center=0.4, radius=0.2, power=8.0`）；
- `t >= 75.8`：最后一段（第 2 段）。

存在 `electron_deposition` 表时（默认即如此），`tools/run_15s_ecrh.py` 优先读它，
忽略三个标量键。表里 `power_MW` 填 `null`（不要加引号）表示该段仍用 emo.dat 电子表，
和标量键的 `null` 语义一致，不引入 NaN。`run_fno_te.py` 的
`--center/--radius/--power` 命令行覆盖始终是「全程常数」，会把 yaml 里已有的
时间序列表降级成三个标量键（默认值取表第一段）。

## 机器上的解释器和路径

在 nkuai 这台机器上：

- 工作目录：检出的仓库根目录（里面要有 `tools/run_15s_ecrh.py` 和 `configs/`）。下面用 `$ROOT` 表示。
- Python：`/home/nkuai/data/workarea/cedes-iter-parity-f6d4/.venv/bin/python`
- `PYTHONPATH`：`$ROOT` 再加上 `/home/nkuai/data/workarea/cedes-iter-ecrh-15s/.pydeps`
- `.pydeps`（numpy、numba）**没有**放进 git。不要把 `.venv` 或 `.pydeps` 提交上去。

75 s 存点在仓库里的路径：

```text
runs/ecrh-75-80/state_t75000.pkl
```

大小 70479313 字节（约 67.2 MiB）。nkuai 上同一份文件的绝对路径是

```text
/home/nkuai/data/workarea/cedes-iter-ecrh-15s/runs/ecrh-75-80/state_t75000.pkl
```

`runs/` 里其他输出被 `.gitignore` 丢掉了，只跟踪这一份 pickle。

## 从 75 s 存点续跑 400 步

存点里 `S.ge2.tt = 75000` ms，`S.ge2.tay = 2` ms。不要改 `tay`。向后 400 步就是 0.8 s，结束时刻 75800 ms，也就是 75.8 s。

驱动的参数是

```text
python tools/run_15s_ecrh.py 输出目录 结束时间ms ip_stop 检查点ms 存点pickle
```

续跑时第 5 个参数是 pickle。第 4 个请写 `0`。一旦给了 pickle，程序会自己关掉“再存一个检查点”和“写线圈电压表”，避免把 75 s 存点覆盖掉，也避免做出前馈电压文件。

启动时程序会重放 pickle 里已有的控制器输入（这份存点里有 37498 条），大约一分钟。这不是把等离子体从 0 再积分一遍，也不要因此再开一个进程。重放结束后才走 400 个物理步。

精确命令（默认沉积，输出到一个新目录）：

```bash
ROOT=/path/to/your/checkout
cd "$ROOT"

export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMBA_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export CEDES_CS1_BURN_START_S=300
export PYTHONPATH="$ROOT:/home/nkuai/data/workarea/cedes-iter-ecrh-15s/.pydeps"
unset CEDES_DEPOSITION_YAML

/home/nkuai/data/workarea/cedes-iter-parity-f6d4/.venv/bin/python -u tools/run_15s_ecrh.py \
  runs/fno-te/s0000_c0.0_r0.33333_pemo \
  75800 \
  0.5 \
  0 \
  runs/ecrh-75-80/state_t75000.pkl
```

`CEDES_CS1_BURN_START_S` 必须在 Python 进程启动之前导出。`scenario_time` 在 import 时读它，进了进程再改没有用。

日志里先核对这几行，对不上就停，不要改步长硬凑：

```text
CS1_BURN_START_S=300.0 scheduled=1
RESUME pickle=.../runs/ecrh-75-80/state_t75000.pkl tt_ms=75000.0 tay_ms=2.0 steps_to_t_end=400 Ip_A=14872335.508126965 Te_rho0_eV=13061.381534629718 Te_rho1_eV=100.0
```

`ip_stop=0.5` 只在 50 s 以前、并且相对 DINA 参考的 Ip 误差超过 50% 时才会停。75 s 已经过了参考表的末尾，这 400 步不会因为这个阈值停掉。不要为了样本把阈值改成很大或改成 0 去绕开别的问题。

没有第 5 个参数时，驱动从 t = 2 ms 重新开始。扫沉积参数**不要**用那条路径，否则每一组都会重算 0–75 s，而且 75 s 状态不再是同一份存点。

## 每一步的 Te 剖面

每个物理步结束写一行，不抽稀。400 步就是 400 行数据，另加 1 行表头。

文件：

```text
<输出目录>/te_rho.csv
```

上面那条命令就是

```text
runs/fno-te/s0000_c0.0_r0.33333_pemo/te_rho.csv
```

表头：

```text
time_s,0,0.0101010101010101,...,1
```

- 第 1 列名 `time_s`，单位是秒，三位小数。这是**该步结束**的时刻，不是步初。
- 后面 100 列的列名就是 rho，从 0 到 1 均匀 100 点，含两端。第 `i` 列（从 0 数）的 rho 是 `i/99`。
- 单元格是 Te，单位 eV，约 8 位有效数字。
- 第一行数据是 `75.002`，最后一行是 `75.800`。步长 0.002 s。没有 `75.000` 这一行；75.000 s 的剖面就是存点本身，用上一节日志里的 `Te_rho0_eV` 和 `Te_rho1_eV` 核对。
- rho 用的是 `ge3.a`（轴上为 0，边界为 1）上的 `en2.te0`，再插值到这 100 个 rho。rho = 0 是磁轴 Te，rho = 1 是边界节点的 Te。

同一目录下还会有一个只有这 400 步的 `history.json`（标量诊断，不是 0–75 s 那份大文件）。FNO 样本以 `te_rho.csv` 为准。

## 改三个参数，以及 3000 组怎么放

不要 3000 个进程一起开，也不要在一个进程还没结束时再开第二个。一组结束（进程退出）再开下一组。

每一组一个目录，目录名里带序号和三个参数，避免覆盖：

```text
runs/fno-te/s0001_c0.00_r0.33333_pemo/
runs/fno-te/s0002_c0.40_r0.20_p8/
...
runs/fno-te/s3000_.../
```

序号补满 4 位，从 `s0001` 到 `s3000`。`pemo` 表示功率留空（用 emo.dat 电子表）；填了数字就写成 `p8` 这种。每个目录里放：

- `deposition.yaml`：从默认 yaml 复制后再改三行
- `te_rho.csv`：这一组的 400 行剖面

不要把输出写到 `runs/ecrh-75-80/`。那个目录只留存点，写进去会和别人的组混在一起，也有盖掉 pickle 的风险。

改参数时只动这三行，别改 `ec_heating`，别改 `tay`，别改线圈电压上限，别改 VS3。

下面是**两组**的示例。它是给以后照着改的，读说明时不要执行。

```bash
ROOT=/path/to/your/checkout
cd "$ROOT"
PY=/home/nkuai/data/workarea/cedes-iter-parity-f6d4/.venv/bin/python
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMBA_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export CEDES_CS1_BURN_START_S=300
export PYTHONPATH="$ROOT:/home/nkuai/data/workarea/cedes-iter-ecrh-15s/.pydeps"

# 名字  center  radius  power
# power 写 null 表示留空；写数字表示常数 MW。不要加引号。
cat > /tmp/fno-two-cases.txt << 'EOF'
s0001_c0.00_r0.33333_pemo 0.0 0.33333 null
s0002_c0.40_r0.20_p8 0.4 0.2 8.0
EOF

while read -r name center radius power; do
  out="$ROOT/runs/fno-te/$name"
  mkdir -p "$out"
  "$PY" - << PY
from pathlib import Path
src = Path("$ROOT/configs/iter_15MA_40ka_kmc.yaml")
dst = Path("$out/deposition.yaml")
lines = []
for line in src.read_text().splitlines(True):
    if line.startswith("electron_deposition_center:"):
        line = "electron_deposition_center: $center\n"
    elif line.startswith("electron_deposition_radius:"):
        line = "electron_deposition_radius: $radius\n"
    elif line.startswith("electron_deposition_power_MW:"):
        line = "electron_deposition_power_MW: $power\n"
    lines.append(line)
dst.write_text("".join(lines))
PY
  export CEDES_DEPOSITION_YAML="$out/deposition.yaml"
  "$PY" -u "$ROOT/tools/run_15s_ecrh.py" \
    "$out" 75800 0.5 0 \
    "$ROOT/runs/ecrh-75-80/state_t75000.pkl"
  unset CEDES_DEPOSITION_YAML
done < /tmp/fno-two-cases.txt
```

循环是串行的：上一组的 Python 退出，`while` 才读下一行。不要在命令后面加 `&`。把 `fno-two-cases.txt` 换成 3000 行、目录名按同样规则编号，就是 3000 组的摆法。仍然一次只跑一组。

## 75 s 存点上应对上的数

读对存点时，日志里的续跑行应是：

- 时间 `tt_ms=75000.0`，步长 `tay_ms=2.0`，`steps_to_t_end=400`
- Ip = 14872335.508126965 A = 14.872336 MA
- Te(ρ=0) = 13061.381534629718 eV（写成 13061.38 eV 是同一值）
- Te(ρ=1) = 100 eV

这是 75.000 s 存点上的值，不是 75.002 s 那一行。

## 不要做的事

- 不要改 `ge2.tay` 或别的步长去凑 400 步。存点已经是 2 ms。若 `te_rho.csv` 的时间不是 75.002、75.004、…、75.800，停下来查环境变量和存点，不要改步长。
- 不要开 GPU，不要跑 `tools/run_dmod_jax_*.py` 那类 jax 批处理。这批样本是 CPU、线程为 1 的 `run_15s_ecrh.py`。
- 不要开第二个计算进程。一组没结束就不要再启动一组。
- 不要放宽线圈电压限。不要改 `scenario_time.py` 里的 `V_MAX_FLAT`、线圈表或 `shape_voltage_trim` 的限幅。
- 不要把 VS3 再除以 4。代码里已有的 `pf[11] / 4` 是原来的匝数换算，不要再除一次，也不要把它删掉。
- 不要把这 400 步改成电压前馈，不要读 75–80 s 的电压 csv 去驱动线圈。那份 csv 不在这个分支里。
- 不要现在训练 FNO。这一步只产生 `te_rho.csv`。
- 不要改 DINA Fortran，不要把 `.venv`、`.pydeps`、密钥、`run.log`、整份 `history.json` 或 `te_rho.csv` 提交进 git。

---
cursor:
  subagentId: "bc-948e1892-1df7-5e8e-9b36-c2746a13ae09"
---

# 先把 DINA 自带的 15MA_40ka 示例跑通（不做 CEDES 平顶）

本轮目标只有一个：用 DINA 独立程序（Python + ctypes 调 `libdina.so`，KMC 控制器）从 0 s 起，稳定走过 3.5 s 的二维交接。CEDES 交接和平顶都放到后面。不改代码，不开 PR。

## 一、结论

1. **1.200 s 停算**：上游 B→C 转换（0D 输运交给 Grad–Shafranov 求解）分支里没有把 `kzref/krref` 置 1，后面按 `ntay` 清零那一段也没加 `key_equil` 守卫。仓库自己的档案把这两处列为“B→C 必须有”，但一直没提交。拷贝里补的 kzref/krref 正是这一处，可以保留。`sp0.dat` 那处补丁和当前上游 `dina_standalone_init.f` 的杂质 Z 同步是同一件事，也可以保留。
2. **2.1 s 起 Ip 掉落**：头号嫌疑是 KMC 在 `tcont2 = 2 s`、`dtcont2 = 0.3 s` 把限制器段等离子体反馈接进来以后，看到的 Ip 符号是反的。2 s 之前这条反馈支路被乘了 0，所以 0–2 s 跟得上场景，不能证明符号对。
3. **3.968 s 段错误**：头号嫌疑是独立程序把 `tt_dw`（下降段起点）默认置 0。这是为 EXL-50U 改的；ITER 原版是 `1e10`。于是 3.5 s 一进 Phase D（一维输运），DINA 就按“已在下降段”走：H→L 转换、密度按 Greenwald 比例往下拉、到时把辅助加热清零。再加上此时 Ip 只有 0.38 MA（场景 1.60 MA），能量方程失稳，磁轴 Te 在 14 ms 内蹿到 4.4×10⁴ eV，随后段错误。
4. **要改的开关只有两个**，都在 Python 调用层，不碰 Fortran：每步把 `tt_dw = 1e10` 传进 `DinaCore.step`；让 KMC 看到的 Ip 为正。另外把 `vv_100.dat` 放进工作目录（30 s 前用不到，先放好）。
5. **跑通的标准**：从 0 s 一次跑到 5.0 s（交接后 1.5 s），进程正常退出；Ip 在 2.1–5.0 s 各点和场景差不超过 10%；Te、ne、位置都在物理范围内；同一设置重跑结果逐位相同。
6. **下一关**：不直接冲 15 MA，先到约 12 s（Ip 3.5 MA，跨过 KMC 的偏滤器转换 `Ip_div = 3.3 MA`）。最终终点是平顶起点 74.978 s；场景 Ip 恰好在这一刻到 15 MA，所以“爬到 15 MA”和“到平顶起点”是同一个时刻。本阶段不进平顶。

## 二、依据和没读到的文件

这台云 VM 上没有 `/home/nkuai/data/workarea/DINA-IMAS-iter`（`d68cd63`）。以下判断用的是 `/agent/repos/ref_simulator/DINA-IMAS`（快照提交 `d6e96e4`）。这是 EXL-50U 改过的独立程序那一支，也就是上一轮 `dina_data.dat`、`control_init_1.dat` 和 Green 函数的来源布局。它的 `machines/iter/15MA_40ka/` 是平铺布局，没有 `dat/` 子目录。

没读到、需要在 nkuai 上核对的文件：

| 文件 | 用途 |
| --- | --- |
| `DINA-IMAS-iter@d68cd63` 全部 | 官方场景文件；上一轮说 `volt.dat`、`scr_data.dat` 与独立布局逐字节相同 |
| `dina-flattop-handoff/dina-build/python/core/` 的源码和 `libdina.so` | 上一轮实际用的库，补丁打在这里；不知道它基于哪个提交 |
| `DINA-IMAS-exl-50u-main` 检出 | 上面那个库的源码来源 |
| `dina-flattop-handoff/runs/{to_2100,to_3500b,15MA_40ka/output}/` 下的 `history.csv`、`kmc_voltages.dat`、`status.json` 和日志 | 第 0 步离线核对要用 |

官方 IMAS 工作流（GUI 生成 `test/170/1`，再跑 `dina_wf.py` 或 `dina_wf.exe`）要 IMAS Access Layer 和 `ITER_MD` 库。手头没有，本方案不走这条路。

## 三、三处失败的原因

### 1. 1.200 s：B→C 转换 `point out of grid`

- 当前源码 B→C 分支只打印 “original, no override”，没有置 `kzref/krref`：`src/scenario/n_matlab_kav.f` 第 686–704 行。紧接着第 1432–1436 行在 `ntay > next2+1` 时又把两者清零，没有 `key_equil` 守卫。
- `dina_standalone_init.f` 第 921–922 行初始化时把两者置 0。
- `docs/archive/bc_transition_resolution_summary.md` 写明：B→C 能过需要“KMC + B→C 分支里 `kzref=1, krref=1` + 清零分支加 `key_equil.eq.2.or.key_equil.eq.3` 守卫”三样都在，而且这两处 Fortran 改动“曾是未提交修改”。
- 处理：用已经补过的拷贝。要确认拷贝里两处都在：B→C 分支置 1，清零分支有守卫。只补了前一处的话，清零那一步还会把它清回 0。

### 2. 2.1–3.5 s：Ip 从 0.882 MA 掉到 0.384 MA

证据链：

- KMC 在 `t > tcont2` 才把限制器段控制器（`Lim. contr.`）的输出接进来，并在 `dtcont2` 内线性加权。`src/controllers/kmc/t15_2.c` 第 2737–2745 行是 `Divide12 = u_c * (Times > tcont2)`，第 3247–3285 行是 `Saturation1 = (Times − tcont2)/dtcont2`。本例 `control_init_1.dat` 里 `tcont2 = 2`、`dtcont2 = 0.3`，正好对上 2.1 s 开始掉。
- IMAS 版 KMC 外壳（`imas/iwrap/kmc/dina_contr.f90` 第 90、106 行）用 `tpl_dir = −1` 两次相乘，交给 KMC 的 Ip 一定是正的。
- 独立程序的 `dina_standalone_init.f` 第 183 行为 EXL-50U 把 `tpl_dir` 改成了 +1（2026-05-08），输出 `ip_A = tpl_dir·tpl·1e3`。`python/core/controller.py` 第 554 行的 `KMCController.TPL_DIR` 仍是 −1，第 655 行送进 KMC 的是 `TPL_DIR · ip_A`。两者不一致时，KMC 看到的是负 Ip，Ip 反馈把电流往下推。
- 线圈电流的符号另由 `a_scr` 约定补偿过（同一次 EXL-50U 修订）。0–2 s 线圈电流跟踪正常，说明线圈这一路的符号是对的，只有 Ip 这一路可疑。所以修 Ip 这一路，不整体翻转 `TPL_DIR`。
- 旁证：仓库档案 `docs/archive/long_resume_3500ms_analysis.md` 记录过 2026-03 时同一独立程序、同一 KMC，0→3.5 s 平稳爬到约 1.7 MA。那是 `tpl_dir` 改 +1 之前。

备选原因（第 0 步用数据排除）：Phase C 的 0D 能量模型太冷，电阻大，CS 电压顶到限幅也拉不住 Ip。区分办法是看 2.0–3.5 s 的 CS 电压和 Te0，见第五节第 0 步。

### 3. 3.968 s：段错误（139）

- `python/core/a_dina_standalone.f` 第 102 行首步把 `tt_dw = 0`，注释写明是为 EXL-50U 平顶稳定。ITER 原版 `src/scenario/a_dina.f` 第 79 行是 `tt_dw = 1e10`。
- `tt_dw = 0` 在 Phase D 里触发的下降段逻辑：
  - `src/scenario/victor_imp_new1_H.f` 第 2813–2860 行：`tt > tt_dw` 时启用 `key_gamma`，按 Greenwald 比例改写密度 `pcchp`；`key_h_to_l` 后比例降到 0.05，密度随之下压。
  - `src/scenario/dop_imp_new.f` 第 936–940 行：`tt > tt_dw + dt_term_h` 时置 `key_h_to_l = 1`。
  - `src/scenario/n_matlab_kav2.f` 第 1358 行：`tt > tt_dw + dt_term_h + 20` 时 `emoe = 0`，电子辅助加热关掉。
- 3.5 s 进 Phase D 时 Ip 只有场景的四分之一，密度又被下压，Te 在 7 步内 140 → 6776 → 2 → 4.4×10⁴ eV，然后段错误。这和“能量方程失稳后 GS/边界数组越界”的形态一致。仓库档案里 2980 ms 那次 SIGSEGV 也是物理失稳后才越界。
- 开关现成：`DinaCore.step(tt_dw=...)` 写进 `c_input1(2)`（`python/core/dina_core.py` 第 248、280 行）。`get_contr_signals` 在 `tt_dw_xx > 0` 时每步覆盖 `tt_dw`（`a_dina_standalone.f` 第 444 行）。上一轮驱动和 `workflow.py`（第 265–268 行）都传的是 0，等于没开。
- 代价：每步传 `1e10` 会盖掉 DINA 自己在 CS1 电流低于 `Ics1_eob = −44 kA` 时设定的下降段起点（`n_matlab_kav2.f` 第 1157–1162 行）。这只在燃烧末期起作用，到 74.978 s 之前没有影响。

### 不是原因、不要去追的东西

- `codeparam_dina.xml` 里的 `ener_ext = dens_ext = ajb_ext = 1`：生效条件是 `tt > tt_dina = 11 520 000 ms`。官方示例本身在这之前也是 DINA 内部输运。独立程序还会强制置 0（`dina_standalone_init.f` 第 304–308 行）。不需要接 IMAS 外部输运。
- `Time_stop = 75`：只给 Simulink `ert_main` 用；Python 路径按 `--until-ms` 停。
- `vv_100.dat`：只有垂直速度超限时才会读（`kzref=1, krref=2`，`brz.f` 第 346 行）。这个门限在 `tt ≤ 30 s` 时是 `1e10`（`n_matlab_kav2.f` 第 283–296、1191 行），本轮碰不到。但工作目录里没有它，30 s 后一触发就会读到空文件，所以现在就放进去。

## 四、开关和输入清单

| 项 | 设成什么 | 位置 | 说明 |
| --- | --- | --- | --- |
| B→C `kzref/krref` | 两处补丁都在 | 已打补丁的 `libdina.so` 拷贝 | 不再动 Fortran；记下库的 sha1 |
| `sp0.dat` 补丁 | 保留 | 同上 | 等同上游杂质 Z 同步 |
| `tt_dw` | 每个控制步传 `1e10` | `DinaCore.step(tt_dw=1e10)` | 预热两步不读，传不传都一样 |
| KMC 看到的 Ip | 必须为正 | 只改送进 `KMCController.get_voltages` 的 `state["ip_A"]` | 返回给驱动的 `state` 保持原样，不影响熄灭检测 |
| `KMCController.TPL_DIR` | 不动（−1） | — | 只有方案 B 失败时才试整体翻转（方案 C） |
| `v_max` | 0（只用 KMC 自带电压限幅） | 驱动参数 | 和上一轮相同，不放宽 |
| `vv_100.dat` | 从 `imas/astra_transp/vv_100.dat` 拷进工作目录 | 工作目录 | 100 行真空室场数据 |
| `dina_data.dat`、`scr_data.dat`、`volt.dat`、`control_init_1.dat` | 原样 | 工作目录 | 不改任何物理参数 |

不做的事（避免掩盖段错误）：不加 Te/ne 夹紧，不调高 KMC 或 Python 电压限幅，不放宽 GS 收敛容差 `eps2`，不改驱动里“单步 Ip 掉 30% 判熄灭”的规则，不拦截 SIGSEGV 后继续跑，不从中途检查点续算来绕过崩溃点。

## 五、怎么跑

### 准备（nkuai 上，只读原检出）

```bash
W=/home/nkuai/data/workarea/dina-flattop-handoff
CORE=$W/dina-build/python/core          # 已补 kzref/krref 和 sp0 的拷贝
CEDES=$W/cedes-7623                      # cedes 分支 cursor/iter-flattop-7623 的只读 worktree
sha1sum $CORE/libdina.so | tee $W/runs/example/libdina.sha1
```

驱动用 CEDES 分支里现成的 `tools/dina_flattop_dump.py`，外面套一个放在运行目录的小脚本，不改仓库文件。`$W/runs/example/run_example.py`：

```python
import importlib.util, os, sys

CORE = os.environ["DINA_CORE"]
sys.path.insert(0, CORE)
import controller
import dina_core

TT_DW = float(os.environ.get("DINA_TT_DW", "0"))
KMC_IP_SIGN = float(os.environ.get("KMC_IP_SIGN", "1"))

_step = dina_core.DinaCore.step
def step(self, *a, **k):
    if TT_DW > 0 and "pf_voltages" in k:
        k.setdefault("tt_dw", TT_DW)
    return _step(self, *a, **k)
dina_core.DinaCore.step = step

_gv = controller.KMCController.get_voltages
def get_voltages(self, state, target):
    if KMC_IP_SIGN != 1.0:
        state = dict(state)
        state["ip_A"] = KMC_IP_SIGN * state["ip_A"]
    return _gv(self, state, target)
controller.KMCController.get_voltages = get_voltages

spec = importlib.util.spec_from_file_location(
    "dina_flattop_dump", os.environ["CEDES_ROOT"] + "/tools/dina_flattop_dump.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
sys.exit(mod.main(sys.argv[1:]))
```

每个方案单独一个工作目录。Fortran 会在当前目录写 `equil.txt` 等文件，两个进程不能共用目录。驱动的 `prepare_workdir` 不会拷 `vv_100.dat`，要在 `--work` 目录里先放好。如果目录里已有 `equil.txt`，必须删掉，否则会被当成初值读进去。

```bash
run () {  # $1=方案名 $2=until_ms；DINA_TT_DW、KMC_IP_SIGN 从环境传入
  d=$W/runs/example/$1; mkdir -p $d/work; rm -f $d/work/equil.txt
  cp /path/to/vv_100.dat $d/work/
  ( cd $d && OMP_NUM_THREADS=1 DINA_CORE=$CORE CEDES_ROOT=$CEDES \
    timeout --signal=INT 1200 python $W/runs/example/run_example.py \
      --until-ms $2 --mark-ms --work $d/work --out $d/out \
      --python-core $CORE --v-max 0 --print-every 250 \
      > $d/run.log 2>&1; echo "exit=$?" >> $d/run.log )
}
```

`--official`、`--standalone-scenario`、`--green` 用驱动默认值，和上一轮相同。退出码 124 表示超时，139 是段错误，1 表示驱动判了失败（见 `status.json`）。

### 第 0 步：离线看上一轮数据（不用跑，约 10 分钟）

在 `runs/to_3500b/` 和 `runs/15MA_40ka/output/` 里看：

1. `history.csv` 里 `ip_A` 的符号。为正，说明库里 `tpl_dir = +1`，KMC 看到的 Ip 是负的，Ip 掉落的头号嫌疑基本坐实，第 2 步用 `KMC_IP_SIGN=-1`。为负，则 Ip 这一路符号没问题，跳到下面第 3 条。
2. `kmc_voltages.dat` 的第 2–6 列（CS3U、CS2U、CS1、CS2L、CS3L 的 V/匝）。对比 1.5–2.0 s 的平均值和 2.0–2.6 s 的变化。2.0 s 后 CS 电压转向、往压 Ip 的方向走，就是控制器问题。
3. `history.csv` 里 2.0–3.5 s 的 `te0_eV`。Ip 掉的时候 Te0 还有几百 eV 以上，CS 电压也没贴限幅，就是控制问题。Te0 已经很低、CS 电压贴着 `control_data` 的限幅（例如 CS1 4200 V ÷ 554 匝 ≈ 7.6 V/匝）还拉不住，就是备选原因（Phase C 太冷）。那就停在这一步，把数据报回来，不往下试开关。
4. 3.5 s 之后 `ne_1e19`（有这一列的话）是不是在掉。在掉，就印证 `tt_dw = 0` 那条。

### 第 1 步：计时（约 5 分钟）

基线设置（`DINA_TT_DW=0 KMC_IP_SIGN=1`）跑 `--until-ms 600`，读日志里的 `ms/step`。Phase A/B 和 C/D 每步耗时不同，再用第 2 步前 250 步的读数校正。由此算出 20 分钟能走多少步（步长 2 ms），见第七节。

### 第 2 步：Ip 符号 A/B（两进程并行，每个不超过 20 分钟）

| 方案 | `KMC_IP_SIGN` | `DINA_TT_DW` | `until_ms` |
| --- | --- | --- | --- |
| A（基线复现） | 1 | 0 | 3400 |
| B | 按第 0 步，使 `TPL_DIR · KMC_IP_SIGN · ip_A > 0` | 0 | 3400 |

停在 3.4 s，还没进 Phase D，只看 Ip 这一件事。A 应复现 2.1 s 后的下降，复现不出来就先查库和输入是否和上一轮一致。判 B 通过：2.1、2.5、3.0、3.4 s 的 Ip 和 `scr_data.dat` 插值（0.887、1.100、1.350、1.550 MA）相差都不超过 10%。

B 不通过时再试方案 C：整体 `KMCController.TPL_DIR = +1`，`KMC_IP_SIGN = 1`，在包装脚本里加一行即可。C 要另外核对 1.0–2.0 s 的线圈电流仍跟得上 `scr_data`。B、C 都不过，就停下报告，下一步要逐项比对 KMC 的 15 个标量输入和 IMAS 外壳 `dina_contr.f90` 第 102–131 行的约定（Ip、`klim` 对应 `boundary%type`、xleft/xright、gaps 的单位和符号），不再盲试。

### 第 3 步：过 3.5 s 交接（不超过 20 分钟）

用第 2 步胜出的 Ip 设置，加 `DINA_TT_DW=1e10`，跑 `--until-ms 5000`。同时跑一个对照：同样的 Ip 设置、`DINA_TT_DW=0`，`--until-ms 4200`，用来确认段错误是 `tt_dw` 引起的，而不是单纯因为 Ip 太低。

如果开了 `tt_dw` 还在 3.5–5 s 段错误，就用 gdb 抓一次栈，不改编译选项：

```bash
gdb -batch -ex run -ex bt --args python $W/runs/example/run_example.py ...同上参数...
```

`libdina.so` 的导出符号足以给出函数级栈。拿到栈先停，把崩溃函数和前 20 步的 Te0、ne、Ip、Z 报回来，不在这一轮改 Fortran。需要行号时再用 `DEBUG=1 bash build_libdina.sh` 在另一份拷贝里编译（`-g -O0 -fbacktrace` 会慢几倍，届时要单独核时间）。

### 第 4 步：复现（不超过 20 分钟）

第 3 步通过的设置原样重跑一遍，`history.csv` 逐行 `cmp`。

## 六、“示例跑通”的验收

全部满足才算跑通，任何一条不满足都不放宽：

1. 从 0 s 全新启动（目录里没有 `equil.txt`），一个进程跑到 5.0 s，退出码 0，`status.json` 里 `failed` 为空，日志里没有 Fortran `STOP`。
2. 确实进了 Phase D：`tt > tt_kavin = 3500 ms` 之后至少 750 步；3.502 s 起 VS3 电路接入（`pfres` 表从 1000 Ω 降到 0.00075 Ω）。
3. Ip 和 `scr_data.dat` 线性插值相比，2.1、2.5、3.0、3.5、4.0、5.0 s 各点误差不超过 10%（参考值 0.887、1.100、1.350、1.600、1.713、1.938 MA）；3.5 s 之后没有单步下降超过 30%。
4. 3.4–5.0 s 磁轴 Te 在 0.1–10 keV 之间，相邻两步之比不超过 2；`ne_1e19` 为正，3.5 s 之后不比 3.4 s 低一半以上。
5. 磁轴 R 在 5.5–6.6 m，|Z| 小于 0.3 m 且没有单调漂移；`xleft`、`xright` 在第一壁以内。
6. KMC 的 CS 各路电压没有连续 0.5 s 以上贴着 `control_init_1.dat` 里的限幅。
7. 同一库（sha1 相同）、同一设置重跑，`history.csv` 逐位相同。

跑通后留档：库 sha1、四个 dat 的 md5（驱动的 `meta_run.json` 已经记录）、包装脚本、两个开关的取值、`history.csv`、`kmc_voltages.dat`。

## 七、单次测试控制在 20 分钟内

- 每次都从 0 s 起跑，不用中途检查点。仓库档案实测，KMC 闭环下续算超过约 1.5 s 会漂移到失稳，会混进新的失败原因。
- 用 `timeout --signal=INT 1200` 硬卡 20 分钟；驱动收到中断会写 `status.json`。
- 设 `T_A` 为第 1 步测得的 0–1.2 s 每步秒数，`T_C` 为第 2 步测得的 1.2 s 之后每步秒数，需满足 `600·T_A + (until_ms − 1200)/2 · T_C + 初始化时间 ≤ 1100 s`。
  - 5.0 s 放不下时，第 3 步降到 4.5 s（交接后 1 s，750 步）。仍是“走过 3.5 s”，但第六节第 2 条按 500 步计，第 3 条去掉 5.0 s 那一点。
  - 4.5 s 也放不下，就只能在更快的机器上跑，或者分两次各自从 0 s 起跑到不同终点，不能续算。
- 不写 eqdsk、不存检查点（`--mark-ms` 不带值）、不开 `--debug`。`dina_data.dat` 里 `kpr = 1`，但驱动默认把 Fortran 标准输出丢到 `/dev/null`，不耗 I/O。只有要看 `key_gamma`/`pcchp` 打印时，才在短窗口里开 `--debug`。
- 两个方案并行时各用独立工作目录，设 `OMP_NUM_THREADS=1`，确认机器空闲核数够。

## 八、下一关：先到 12 s，终点是平顶起点 74.978 s

- 3.5 s 之后的下一个结构性切换：KMC 参数 `Ip_div = 3.3 MA`，按场景插值约在 11 s 进入偏滤器位形；`elong_ref` 在 7.5 s、12 s 有拐点（1.31、1.67）。所以下一关定在 12 s（Ip 3.5 MA），中间在 7.5 s（2.5 MA）看一次。再往后的节点是 21.9 s（5.4 MA）。
- 终点是 74.978 s：场景 Ip 在这一刻正好到 15.0 MA，平顶从这里开始。“爬到 15 MA”和“到平顶起点”是同一个点，本阶段只到这里，不进平顶。
- 这条路已经超出 20 分钟单测的范围。独立程序在 Phase D 每步把时间步重置成 `tay_c = 2 ms`（`a_dina_standalone.f` 第 190 行），原版会放大到 `tay_simul = 10 ms`。74.978 s 约 3.7 万步，要作为后台长跑（tmux），20 分钟一测只用来验各中间关口。要不要动这处步长钳制是 Fortran 层面的决定，留到 12 s 关过了再议。
- 30 s 之后垂直速度保护生效，会读 `vv_100.dat`，本轮已放好。
- 每步传 `tt_dw = 1e10` 会关掉 DINA 自带的 CS1 下降段触发，到 74.978 s 前无影响。将来跑过平顶末期时要改成只在需要时传。

## 九、未决

- 上一轮的库基于哪个上游提交、`tpl_dir` 实际是几，只能靠第 0 步的 `ip_A` 符号间接判断。
- B→C 补丁要确认两处都在（置 1，加守卫）。
- 如果第 0 步指向“Phase C 太冷”，这两个开关就不够，需要单独排查 EXL-50U 改动对 ITER 0D 能量模型的影响（例如 `break_new.f`、`n_matlab_kav.f` 里的改动）。那会是改 Fortran 的一轮，不在本方案内。

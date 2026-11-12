---
cursor:
  subagentId: "bc-880dac5e-306a-5cd2-b1ab-fb4737667376"
---

# Scenario_1a_2MA 电流驱动：下一轮方案

本方案不改求解器，不跑放电，不开 PR。电流驱动的定义不变：11 路线圈电流每步取 `scr_data.dat` 在 `t+dt` 的值，`Ip` 由 CEDES 的等离子体回路解出。不给定 `Ip`，不开 `--ip-schedule upstream`，不放宽 1.30 s 的 A0–A4，不把已经失败的改动捆在一起再试。15MA（md5 `8cc7c2482366783476a9fc72c319ff50`）和欧姆路径不动。

依据：`docs/cedes-iter-scenario-1a-lessons.md`（`cursor/iter-scenario-1a-lessons-6449`，`7e8604c`）和 `docs/cedes-iter-scenario-1a-disk-record.md`（`10e76b10`）。

## 0. 结论

**66 s 的循环到这里停。本方案不点名任何代码改动，也不写 0–1.30 s 命令和门槛。** 下一步要由 Meng 做第 4 节的决定。

经验总结说「`pulse_schedule` `test/177/1` 动不了这次运行，没有剩下的单处改动」。我对照代码和记录核了一遍，这个判断成立（第 1 节）。另外读了一处之前没读的差别：场景目录里的杂质和密度波形取自 7.5MA，而 1a 自己的 `dina_data.dat` 带着另一套。这一处有方向，但方向不对，量也不够（第 2 节），不能当下一处。

## 1. `pulse_schedule` 那一条：核过，成立

代码在 `7e8604c` 上的 `cedes/dina/a_dina.py`、`cedes/dina/circuit.py`：

- `drive()` 在 `coil_drive == "scr"` 时返回全零电压向量，`last_ff`、`last_fb`、`last_terminal` 置零，不构造 KMC（a_dina.py 第 625–636、557–558 行）。`volt.dat` 只在 `_unit_check` 里当诊断读（第 444–459 行），不进电路。所以 IDS 里的 `voltage%reference` 进不了这次运行。
- 真空段用 `step_conductors_prescribed`，有等离子体后用 `step_prescribed_coils`，两者都把前 11 路写成 `I_act = sc.coils_Aturns(t + dt)`。只有被动导体和等离子体那一行参与求解（circuit.py 第 95–123、126 行起）。1.60 m 记录的 A1 是 11 路最大差 0，与代码一致。
- 电流驱动按定义用的就是 `scr_data.dat`。拿 IDS 的 `coil%current%reference` 去替换它，等于改定义，不能算一处物理改动。S1t 也写明控制器初始化时会把 IDS 重写成 `volt.dat` 和 `scr_data.dat`。

## 2. 新读的一处：1a 自带的场景波形

`tools/scenario_overlay.py` 的 `_FROM_BASE` 从 7.5MA 取 `n_d.dat`、`gamma_z*.dat`、`ech.dat`、`pfres.dat`、`for002_kav`、`transp_ext.dat` 等文件，并且不用 1a 根目录的 `dina_data.dat`。1a 方案第 76 行写的是「上游 1a 目录没有这些」。作为单独的文件，确实没有；但同样的表都写在 1a 的 `dina_data.dat` 尾部（第 612–754 行）。下表在 `ref_simulator` 的快照 `DINA-IMAS` `d6e96e4` 上读出。nkuai 上的 `DINA_ROOT` 是 `d68cd639`，本机没有，两者是否相同没有核过。

| 量 | 7.5MA（实际用的） | 1a 自带 | 1.20 s 的值（7.5MA / 1a） |
|---|---|---|---|
| Be，`gamma_z`（Ip < 1.5 MA） | 1.1 s 1e-8 → 1.3 s 0.1 | 1.1 s 1e-8 → 1.6 s 0.03 | 0.050 / 0.006 |
| 第 4 种杂质，`gamma_z4` | Z = 2，含量 0.1 | Z = 10，含量 1e-15 | 0.1 / 0 |
| `n_d`（10¹⁹ m⁻³） | 1.1 s 0.16 → 1.202 s 0.16448 | 1.1 s 0.16 → 3.5 s 0.42 | 0.1644 / 0.1708（+3.9%） |
| W、Ar、`ech`、`for002_kav`（`bt0 = 26.5`、`rs0 = 620`、`key_t11 = 0`） | — | — | 相同 |
| `pfres` 的 VS3（3.502 s 前 1000 Ω）、`TRI_SUPP`、`INB_RAIL` | — | — | 相同；PF 线圈电阻不同，但 `scr` 下线圈被钉住，不进方程 |
| `transp_ext`（`k_dens_ext` 0 / 1）、`gaps_data_ramp`、`pcchp_end` | — | — | 不同，但 `a_dina.py` 不读 `transp_ext`；`scr` 下间隙不进驱动 |

机器文件也比过了。1a `dina_data.dat` 的 100 块真空室、限制器与 `tokamak_config.dat` 逐行相同。`TRI_SUPP`、`INB_RAIL` 两边都有，电阻也相同（6.42411e-4、4.01657e-4 Ω）。多出来的只有 `COPP_CLAD`，它在 1a 的 `pfres` 里是 1000 Ω，等于断开。

**判断：方向不对，量不够，不作为下一处。**

- 方向：换成 1a 的值，Be 少约 8 倍，Z = 2 的 10% 也没了，`Zeff`（1.20 s 记录 1.5638）和辐射都会降，`Te` 会升，电阻会降。电感为主的回路里，`Ip` 会更高。1.198 s 的 `Ip` 已经是 121.9 kA，比表高约 22%；同样的线圈竖直场下，`Ip` 更高是往外推，与 1.202 s 贴外侧限制器同向。
- 量：欧姆系列给出的电阻通量损耗是 12.5–99.6 mWb，占同一段 Δ(Lp Ip) = 2.18 Wb 的 0.6–4.6%，折合 0.4–3.2 kA。电阻就算降到 0，`Ip` 的变化也到不了 s1u 那个 12 kA（0.155 Wb）。而 12 kA 的扰动已经证明留不住 `a`。
- 反号也不够：s1h 把 1.200 s 的 `Ip` 钉在 101 kA，1.25 s 仍是外侧限制器上的 `a = 0.280` m。

这一处到了 66 s 的保真度阶段（Be 在 3.5 s 后、`gamma_z1`、密度到 0.42）才有意义。在 1.30 s 门槛前，它不是贴壁的原因。

## 3. 排除后还剩什么

经验总结第 3、4 节的单处改动都已经试过或关上。第 5 节的 `pulse_schedule` 在 `scr` 上不进方程（第 1 节）。第 2 节新读的这一处方向不对、量也不够。现有记录和代码里，没有一处同时满足：还没读、方向对、大到单独解释 1.200 s `Rmax = lim_R = 8.363` m 和 1.202 s `Rmin = 6.860` m、不给定 `Ip`。

因此不写 0–1.30 s 命令，不写门槛，不跑。

## 4. 要 Meng 做的决定

在现有规则下，电流驱动停在 1.202 s（A4），1.30 s 的 A3 是 0.5783。继续需要 Meng 在下面几项里选一项。每一项都会改动本轮的约束，只有 Meng 能定。

1. **接受停在这里。** 结论是：CEDES 在 1.200 s 的圆→自由边界切换上，用 `scr_data.dat` 的线圈和自算的 `Ip`，与电压驱动的 s1f 贴在同一个 `lim_R = 8.363` m 上，66 s 电流驱动目前做不到。
2. **允许 1.100–1.202 s 给定 `Ip`。** 这一窗里，`scr_data.dat` 的 `Ip` 列（1.15 s 50.5 kA，1.20 s 100 kA）就是上游 `tpl` 的给定斜坡（`_upstream_tpl_A`：1 kA 起，每 2 ms 加 2 kA），上游自己在这一窗也不解 `Ip`。代价：违反「不给定 `Ip`」，并且 1.20 s 的 A3 按构造会过，不再是证据。已有证据不看好：s1h（KMC 线圈）只加这一处，1.25 s 仍是 `a = 0.280` m；s1q 的虚拟场又和给定 `Ip` 绑在一起，结果往内缩。`scr` 加给定 `Ip` 没有跑过，代码目前拒绝这个组合。
3. **改门槛或改起点。** 例如把 A3、A4 的起点挪到切换之后，或允许一段贴限制器。这是放宽门槛，本轮明令不做。
4. **提供上游数据。** 拿到 `pulse_schedule` `test/177/1`，或上游 DINA 跑 Scenario_1a 时 1.20–1.30 s 的边界几何（`Rmin`、`Rmax`、`a`、`z`、接触点）。这样才知道上游自己在这一窗是否贴外侧限制器，A4 的门槛是否与上游一致，也才能写出「一处改动加一条判据」。这一项不改代码，但要 Meng 去取数。

选 2、3、4 之后，下一份方案再写命令和门槛。不选，循环就停在这里。

## 5. 出处

- 经验总结：`cursor/iter-scenario-1a-lessons-6449` `7e8604c`，`docs/cedes-iter-scenario-1a-lessons.md`。
- 1.60 m 记录：`cursor/iter-scenario-1a-disk-343e` `10e76b10`，`docs/cedes-iter-scenario-1a-disk-record.md`。
- 代码：`7e8604c` 上的 `cedes/dina/a_dina.py`（`drive` 第 625–659 行，`_unit_check` 第 444–459 行，电流驱动分支第 911–975 行，`_upstream_tpl_A` 第 463–471 行），`cedes/dina/circuit.py`（第 95–170 行），`tools/scenario_overlay.py`（`_FROM_BASE`，注记 “dina_data.dat was not used”），`cedes/io/adapters/dina_scenario.py`（`transp_ext` 读入，`a_dina.py` 不用）。
- 上游文件：`https://github.com/meng-wiki/ref_simulator` `d6e96e4` 的 `DINA-IMAS/machines/iter/Scenario_1a_2MA/dina_data.dat`（第 45–53 行线圈与被动结构，第 612–754 行场景波形），`.../7.5MA_30ka_ohmic/dina_data.dat`，`.../tokamak_config.dat`（第 59–604 行）。
- 1a 方案的文件来源表：`docs/cedes-iter-scenario-1a-plan.md` 第 76–79 行。

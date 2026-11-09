---
cursor:
  subagentId: "bc-17299619-486e-5820-bc8b-c217bf8427f1"
---

# CEDES ITER 纯 Python：7.5MA_30ka_ohmic 第八份方案（S1d：χ 的分母）

对象：`meng-wiki/cedes` 分支 `cursor/iter-dina-py-338e`，基于 `c8aef1f`。公式代码是 `1a2d128` 的，`c8aef1f` 只在说明末尾加了「zhib 峰值核对」一节，下文 CEDES 行号对两者都成立。上游只读：`iterorganization/DINA-IMAS` `release/3.4`（`91f28d3`），上游行号对这个提交成立。数字以 `docs/iter-dina-py-75ma-ohmic-s1/说明.md` 的「zhib 用导热损失」「zhib 峰值核对」两节为准，B、R 的定义用 `docs/cedes-iter-py-75ma-ohmic-plan.md` §4.4。

本文只是计划。本轮不改仿真代码、不跑放电、不开 PR。

## 约束（不变）

只写 Python。不写 C++/Fortran，不改 Fortran，不调用 libdina。不拟合电导，不加 ECCD，不改 `ech.dat`，不重调增益，不把线圈电流钉到 `scr_data`，VS3 不除以 4。不给 zhib 加上下限。不改 R12，也不改它读的列（`tau_e` 仍是 W/P_oh）。`update_zhib`、`tau_conductive`、`edge_conduction_power` 不改。15MA 走 Bohm/gyro-Bohm，原有各列保持逐位相同。不进 4–10 s。不合并，不开 PR。

## 0. 结论

**实现片只改一处：欧姆支里 χ 的分母从 `tau_goldston` 换成同一步的 `tau_ohmic_neo`（`tau_oh_step`）。** 上游 `ENIT` 用的是公共块里的 `teoh`，CEDES 没有照这一行做。这是 S1c 留下的唯一候选。这一处改的是 zhib 乘的 χ，**解释不了 zhib 峰值 1228**。`update_zhib` 和 `tau_conductive` 已经逐行对上游（S1c 的 Q1 最大相对误差 0，269 次更新），本片不碰。

### 0.1 行号已核对

CEDES（`c8aef1f`）：

- `cedes/dina/a_dina.py:655-662`，欧姆支（`bohm_gbohm == 0 and key_t11 == 0`）：`:656-657` 算 `dV_go`、`ne_bar_go`；`:658-659` 算 `pair`、`w_go`；`:660` `tau_go = tau_goldston(Ip, R0, a0, kappa, w_go)`；**`:661` `chi_e, chi_i = chi_ohmic_scaled(rho, a0, zhib, tau_go)`**；`:662` `tau_oh_step = tau_ohmic_neo(ne_bar_go / 1.0e20, Ip, R0, a0, kappa, bt)`。
- `:690` `tau_oh = float(tau_oh_step)`，`:697` `zhib = update_zhib(zhib, tau_cond, tau_oh)`。`:636` 击穿支每步把 `tau_oh` 置 nan，`:440` 初值也是 nan。
- `tau_goldston` 只在 `:660` 用到，导入在 `:54`。`cedes/dina/transport.py:241` 的文档注释引的是 `dop_imp_new.f:511-515`。`chi_ohmic_scaled`（`transport.py:291-299`）只是 `zhib·a²·(0.3+ρ²)/τ`，`χ_i = 2χ_e`。

上游（`91f28d3`）：

- `src/scenario/eni_imp_H.f:70` `/en25/zhib,tego`；`:740` `higo=zhib/tego*(0.3+ai(i)**pow)*eu*eu`。
- `src/scenario/dop_imp_new.f:149` `/en25/zhib,teoh`；`:581-582` `teoh=0.14*eksk*(eu*rs*1.e-4)*(bt*0.1)**1.1*gamma/(1.+0.64*(bt*0.1)*eksk**2*gamma**2)*1000.`，前面 `:576` 的 Lackner–Gottardi `teoh` 被它覆盖，`:583` 以后到函数结束没有别的赋值。`:515` `tego=alfa4**2/wen2` 是 `DOPP_c` 的局部量，不在任何公共块里。
- 同一公共块的另外几处：`eni_ae.f:72`、`n_matlab_kav2.f:2483`、`n_matlab_kav.f:2370` 写 `tego`；`dop_pet.f:299`、`victor_imp_new1_H.f:2652` 写 `teoh`。按存储关联都是同一个 `real*8`。
- `src/scenario/dop_pet.f:951-953`（`DOPP_kav_c`，`:201` 起）：`teoh=70.*(pcch*0.1)*(rs*1.e-2)**2*(eu*1.e-2)*q(n)`，再 `teoh=teoh/anom_e`。`:1076` `if(zhib.gt.100.)zhib=100.`。

### 0.2 上游的时序，以及为什么用同一步的 `tau_oh_step`

`equil2`（`n_matlab_kav2.f`）每一步先 `CALL ENERGY(N)`（`:310`、`:909`、`:2120`，`ENERGY` 在 `zu0_w.f:340` 调 `ENIT`），再 `call enit(n)`（`:316`、`:916`、`:2129`），最后才 `call DOPP()`（`:322`、`:924`、`:2250`）。所以第 k 步 `ENIT` 的 χ 用的是第 k−1 步 `DOPP_c` 写进 `/en25/` 的 `teoh`，而那个 `teoh` 是在第 k−1 步 `ENERGY` 之后、用第 k−1 步末的 `pcch`、`eu`、`rs`、`tpl`、`eksk`、`bt` 算的。

CEDES 的 `tau_oh_step`（`:662`）在第 k 步开头、用进入这一步时的 `ne_bar_go`、`Ip`、`R0`、`a0`、`kappa`、`bt` 算。进入第 k 步的状态就是第 k−1 步末的状态，和上游 `teoh` 是同一个时间层。所以改成同一步的 `tau_oh_step`，不改成上一步留下的 `tau_oh` 变量：后者是第 k−1 步开头的状态，比上游还早一层，而且 1.31 s 是 nan。

`tau_ohmic_neo` 的输入在 `:656-662` 之间都没有被改动，把 `:662` 挪到 χ 之前，算出的值和原来逐位相同。`history.csv` 的 `tau_oh` 列定义不变。

### 0.3 交接：equil2 第一步（交给实现者，写进说明）

- 上游：`a_dina.f:416-429` 在 `tt ≤ tt_kavin`（1.3 s）走 `equil`，`equil` 调 `DOPP_kav`（`n_matlab_kav.f:480, 590`）。进 `equil2` 后第一次 `ENIT`（`n_matlab_kav2.f:310` 的 `ENERGY` 里）在第一次 `DOPP` 之前。这时 `/en25/` 里的 `tego` 是 `DOPP_kav` 留下的 `teoh`，也就是 `dop_pet.f:951-953` 那个带 `q(n)`、除以 `anom_e` 的式子，不是 `dop_imp_new.f:581-582`。zhib 也没有在这次 `ENIT` 之前重置：`DOPP_c` 第一次调用才置 0.45（`dop_imp_new.f:240-247`），而那发生在这次 `ENIT` 之后，所以这次 `ENIT` 用的是 `DOPP_kav` 留下的 zhib（`dop_pet.f:1076` 截在 ≤ 100）。
- CEDES：没有 `equil` 阶段。1.098–1.30 s 走击穿支 `break_new_energy`（`a_dina.py:620-636`），不算 χ，也没有 `DOPP_kav` 的 `teoh` 和 zhib。1.31 s 是第一次走欧姆支，χ 用 zhib = 0.45 和本步的 `tau_ohmic_neo`。
- 差别只在 1.31 s 这一步的 χ。CEDES 没有 `q(n)`、`anom_e` 在这一刻的对应量，也没有 `DOPP_kav` 的 zhib 递推，本片不补，不为这一步加特例。说明里写一句：「equil2 第一步上游用 `DOPP_kav` 的 `teoh`（`dop_pet.f:951-953`）和 `DOPP_kav` 的 zhib，CEDES 用 `tau_ohmic_neo` 和 0.45；只差 1.31 s 这一步的 χ，未补。」

### 0.4 先看说明里已经打出的换算列

说明「zhib 峰值核对」的打印里已有 `zhib*tau_oh/tau_go~` 一列。同一个 χ，按上游含义的 zhib 等于 CEDES 的 zhib × τ_oh/τ_Go，这一列就是它的近似：

| t_s | zhib | tau_oh | tau_go~ | 换算后 zhib |
| --- | --- | --- | --- | --- |
| 1.31 | 0.45 | 0.1256 | 1.425 | 0.0397 |
| 1.40 | 243.8 | 0.0910 | 3.510 | 6.32 |
| 1.91 | 1228.5 | 0.0554 | 13.51 | 5.04 |
| 2.00 | 203.3 | 2.047 | 2.258 | 184.2 |
| 2.06 | 42.95 | 2.076 | 2.912 | 30.6 |
| 2.39 | 2.603 | 1.799 | 3.032 | 1.54 |
| **3.00** | 4.409 | 1.597 | 3.700 | **1.903** |
| **4.00** | 8.681 | 1.477 | 3.354 | **3.823** |

**3 s 换算后是 1.90，4 s 是 3.82，都在 0.02–50 里面。** 下边离 0.02 有 95 倍和 190 倍，上边离 50 有 26 倍和 13 倍。

这一列够用，不重算。`tau_go~` 的近似是 R 取 (Rmin+Rmax)/2、W 取步后的 `tau_e·P_oh`、a 和 κ 取步后的值，代码里用的是步前的 `R0`、`a0`、`kappa` 和步前剖面的 W。3–4 s 每步 W 和几何只差百分之几，就算差到 2 倍也越不过任何一边。所以实现片不先重算 `runs/s1b_zhib/history.csv`，第一步直接做 §1 的改动。

同一列也说明两件事，写进说明：

- 峰值附近换算后不是 10³ 量级：1.91 s 只有 5.04，越界的是 2.00 s 的 184 和 2.06 s 的 30.6（后者在界内）。S1c §0.4 按 2.0 s 粗估的「10³ 量级」应读作 10²。2.00 s 越界，是因为 χ 本身过冲（这一步 P_cond/P_oh = 2.19），和怎么归一无关。
- `tau_oh` 在 1.92 s 是 0.0547 s，2.00 s 是 2.047 s，八步里涨了 37 倍。改成 `/tau_oh` 以后，χ 会跟着这一跳在几步内降到约 1/37（同一个 zhib 下）。上游也是 `zhib/teoh`，这一跳是忠实的，但要在报告里看清楚（§4 的 G7）。

### 0.5 这一处解释不了 1228

`update_zhib` 只看 `tau_cond/tau_oh`，不看 χ 的分母。改分母只改变「每单位 zhib 给多大 χ」：1.31–1.92 s 放大 11–244 倍（τ_Go~/τ_oh），2.0 s 约 1.1 倍，3–4 s 约 2.2–2.3 倍。放电轨迹会从 1.31 s 起变，zhib 的数值会整条变，但递推的不对称（每步最多降到 ¾）和对象滞后约 10 步都还在。新的峰值多大事先算不出来，作为 G4 的预测照实写。

## 1. 改动：`cedes/dina/a_dina.py` 一处

在 `c8aef1f` 的工作区里。

- `:656-662` 改成：

  ```python
                  elif int(sc.bohm_gbohm) == 0 and int(sc.key_t11) == 0:
                      dV_go = shell_dV(R0, kappa, a0, rho)
                      ne_bar_go = volume_average(charge.ne, dV_go)
                      tau_oh_step = tau_ohmic_neo(ne_bar_go / 1.0e20, Ip, R0, a0, kappa, bt)
                      # ENIT reads tego from /en25/, which DOPP_c fills with teoh (dop_imp_new.f:149, 581-582).
                      chi_e, chi_i = chi_ohmic_scaled(rho, a0, zhib, tau_oh_step)
  ```

  `pair`、`w_go`、`tau_go` 三行删掉，它们没有别的读者。`:54` 的 `tau_goldston` 导入删掉。`transport.py` 一个字节都不动，`tau_goldston` 函数留着。
- `:690-697`、`energy_step`、`edge_conduction_power`、`tau_conductive`、`update_zhib`、`bohm_gyrobohm`、`coppi_tang`、击穿支、椭圆支和 z_cur 补算、VS、电路、增益、`ech`、电导都不改。history 和检查点不加列、不加键。不加 CLI 开关。

不加新测试：`chi_ohmic_scaled`、`tau_ohmic_neo` 的单元测试已在 `tests/dina/test_ohmic_chi.py`，改的是调用点，由 §3、§4 的逐位比较检查。`DINA_ROOT` 指向只读场景树，`pytest tests/dina -q` 41 项全绿（不多不少）。有不过的就停，不跑放电。

## 2. 15MA 回归

```bash
python -m cedes.dina --scenario $DINA_ROOT/machines/iter/15MA_40ka --end 11.5 --out runs/s0_15_tauoh --checkpoint 4.0 10.40 11.20
python tools/csv_diff.py runs/s0_15_zhib/history.csv runs/s0_15_tauoh/history.csv --key t_s --exact --strict-columns
```

必须：退出码 0，2551 行，表头相同，每一列最大绝对差 0（nan 对 nan 算相等，`P_cond`、`tau_cond` 仍全是 nan）。`summary.json` 的 `zhib_final` 仍是 0.45。15MA 是 `bohm_gbohm = 1`，改动那一支不执行。任何一条不成立就停，写出第一处有差的行和列。墙钟约 165 s。

## 3. 重跑 ohmic 到 4.0 s

```bash
python -m cedes.dina --end 4.0 --out runs/s1d_tauoh --checkpoint 1.30 2.20 4.0
python tools/csv_diff.py runs/s1b_zhib/history.csv runs/s1d_tauoh/history.csv --key t_s --exact --strict-columns --tmax 1.305
python tools/ramp_compare.py runs/s1d_tauoh/history.csv --xmax 4 --svg docs/iter-dina-py-75ma-ohmic-s1/75ma-ohmic-s1.svg
python tools/vacuum_rail_audit.py runs/s1d_tauoh/history.csv --t1 1.1
```

## 4. 预测（逐条写“对”或“不对”）

- **G1**：t ≤ 1.30 s 每一行每一列和 `runs/s1b_zhib` 相同。逐位比较只能到 1.30 s：1.31 s 是第一次走欧姆支，χ 在这一步就用新分母。
- **G2**：1.31 s 这一行 `zhib` = 0.45，`tau_oh` = 0.12564378881528301（和 `runs/s1b_zhib` 逐位相同，它只依赖步前状态）。`Te0_eV`、`P_cond`、`tau_cond`、`tau_e` 和 `runs/s1b_zhib` 不同。按 τ_Go~/τ_oh，这一步 χ 约放大 11 倍，所以 `P_cond` 应明显大于原来的 2314 W。
- **G3**：1.31 s 起 equil2 每一行 `P_cond` 有限、`tau_cond` 有限且 > 0。
- **G4**（R12 的 zhib 一项）：1.31–4.0 s 每一行 zhib 在 0.02–50。这是预测，不由构造保证。§0.4 的静态换算 3–4 s 在 1.9–3.8，2.0 s 附近是 184，所以最可能在 2.0 s 附近不对。不对就写出越界的第一行、zhib 最大值和最小值及时刻、回到界内的时刻。另写 3.0、4.0 s 的 zhib，和 §0.4 的 1.903、3.823 并列。
- **G5**（报告）：2.0、3.0、4.0 s 的 `tau_cond/tau_oh` 和 `P_cond/P_oh`，和 `runs/s1b_zhib` 的 0.0387/2.19、1.039/0.088、1.032/0.150 并列。
- **G6**（报告）：4.0 s `tau_e/tau_oh`。4.0 s P_rad/P_oh 原来是 0.905，比值被辐射卡住，预期仍 ≤ 0.30，R12 的比值一项仍不过。
- **G7**（报告）：1.90–2.00 s 每一行的 `t_s,eq_mode,zhib,tau_oh,a_m,kappa,Rmin_m,Rmax_m,Ip_A,P_cond,P_oh`。写出 `tau_oh` 的跳变落在哪一步、那一步 a 和 Ip 各变了多少。

### 4.1 停止条件

- `pytest` 有不过：停，不跑放电。
- §2 任何一条不成立：停。
- G1 不对：停，改动碰到了 1.31 s 以前的状态，查改动。
- 任何一步抛异常（`left the vessel`、外迭代不收敛、`non-finite circuit state`）：停。写出 t、异常文字、最后三行的 `t_s,eq_mode,Ip_A,Te0_eV,zhib,tau_e,tau_oh,tau_cond,P_cond,P_oh,z_cur,dzdt`。不改 χ 下限，不给 zhib 加上下限，不改递推，不改 10 s 截断，不换回 `tau_goldston`。本片记「完成：停在 t = …」。
- 跑到 4.0 s：B1–B4、R1–R14 的数字和时段照 `cedes-iter-py-75ma-ohmic-plan.md` §4.4 全部重填，一个都不改。G4 不对也照样填表。有不过的就记「完成，未通过」，不进 4–10 s。

### 4.2 报告项（不作门槛）

- 1.30–1.45 s 每一行，以及 2.0、2.16、3.0、4.0 s 的 `t_s,zhib,tau_e,tau_oh,tau_cond,P_cond,P_oh,Te0_eV,Ip_A`，和 `runs/s1b_zhib` 同一时刻的 zhib 并列。
- 4.0 s 检查点打出的 `chi_e_max`、P_cond_e、P_cond_i、P_rad、Te_edge（脚本同 S1b 方案 §1 第二段，换成 `runs/s1d_tauoh/checkpoint_4.00.pkl`）。
- 说明原有的报告项（场零点、E_loop、Te、Zeff、P_oh、P_ech、g1/g2 偏差、十一路线圈偏差、raw/ff/excess），能算的照算。0–1.1 s 的 V1、V2a–V2e 照抄（G1 保证相同）。
- §0.3 那一句交接，原样写进说明。

## 5. 完成的定义

- `pytest tests/dina -q` 41 项全绿；15MA 0–11.5 s 每一列 0 差；ohmic G1 成立。
- `runs/s1d_tauoh` 跑到 4.0 s，或按 §4.1 停下并写出原因。
- `docs/iter-dina-py-75ma-ohmic-s1/说明.md` 末尾追加一节「χ 用欧姆时间」：改动和上游行号（§0.1、§0.2），§0.3 的交接，§0.4 的换算表，§2 的回归结果，G1–G7，§4.1 的结局，§4.2 的报告项和 B/R 表。原有各节不删不改。跑到 4.0 s 才重画图。
- 只提交 `cedes/dina/a_dina.py`、说明和图，到 `cursor/iter-dina-py-338e`。不开 PR，不合并。

## 6. 不在这一片做，留给下一份方案

- **R12 的比值。** W/P_oh 被辐射卡住（4.0 s P_rad/P_oh = 0.905）。要查杂质份额（`_fractions` 的 1.5 MA 切换、3.3 s Be 0.1 → 0.4）、`q_line`、`cool_cap`，不是 χ。
- **`tau_ohmic_neo` 的密度。** 上游 `gamma` 用 `pcch`（`dop_imp_new.f:170` 的 `/ge8/`），CEDES 用体平均 `ne_bar_go`。`pcch` 是不是弦平均没有核对。这会同时动 χ 和 zhib 递推，不和本片的分母放在一起改。
- **`wen2` 的离子密度。** 上游 `PNE`（`dop_imp_new.f:335-336`），CEDES `ni`。只会让 tene 变大，不会压低峰值。
- **equil2 第一步的交接**（§0.3）。
- B2、B4、R1、R3、R4、R5、R11 的理由同 S1b 方案 §5，不变。
- 4–10 s 不开始。

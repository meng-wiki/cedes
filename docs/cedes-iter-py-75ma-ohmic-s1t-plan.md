---
cursor:
  subagentId: "bc-7403e16d-ec72-5c09-891b-5447ec054cf4"
---

# CEDES ITER 纯 Python：7.5MA_30ka_ohmic 第二十四份方案（S1t：读 1.2–1.3 s PF 电压从哪里来；负结果，不写实施）

对象：`meng-wiki/cedes` 分支 `cursor/iter-dina-py-338e`，基于 `7b79fe1`（`7b79fe12f1e793a1ac87ebe22f0df8f59af16314`，S1s 方案，只有文档），其下是 `011368a`。仿真代码仍是 `958f767`：1.200 s 切换那一步冻结导体、加虚拟场，收下时把场减掉。`cedes/dina/a_dina.py` md5 `548c8c108177e1808dc2591ec8409e51`，`cedes/dina/ptoke.py` `2ac88153e063288f17965fa0f8304e4b`，`cedes/dina/kmc.py` `49d924eec4d9575b31f93b48bf2381bc`，`cedes/io/adapters/dina_scenario.py` `81906e23134d05819c38577400d78cde`，`tests/dina/test_ip_schedule.py` `6add7a0d7142e95e6b65a5462d378be1`；15MA md5 `8cc7c2482366783476a9fc72c319ff50`。上游是公开的 DINA-IMAS `release/3.4` @ `91f28d3a7a62abd267f8bd87d2c892b2962ac338`（`https://github.com/iterorganization/DINA-IMAS.git`，克隆在 `/tmp/dina`，`git rev-parse HEAD` 就是这个提交）。本文的上游行号都在这棵树上用 `sed -n` 逐行核过，没有用 `ref_simulator` 那份 fork 的行号。场景文件在 `machines/iter/7.5MA_30ka_ohmic`；`dat/volt.dat`、`dat/scr_data.dat` 的 sha256 前 16 位是 `42925b09ebf0b963`、`7bbdceb660b7d038`，和 `cedes-iter-py-75ma-ohmic-next-plan.md` 记的一致。

本文只是计划。写本文时没有改仿真代码、没有跑放电、没有加诊断、没有开 PR。本片只读 S1s §3 的第 3 条：7.5MA_30ka_ohmic 1.2–1.3 s 上游 PF 电压的来源，和 CEDES `drive()`、KMC 反馈在同一窗里对照。**结论是负结果：两条电压通路在这一窗结构相同，找到的两处差别都说不出把 `Ip` 往上推、把边界往外推的方向，所以没有实施一节。**

## 约束

外跑只出现在已退回的 S1r 试验里（`docs/iter-dina-py-75ma-ohmic-s1/说明.md` 的「1.200 s 切换以后保留虚拟均匀场，按上游 ntay 钉三步再衰减（S1r）」一节）：1.208 s 停止钉，到 1.216 s `Lp` 降 2–6%，`Ip` 涨 39%（108.8 kA → 151.4 kA；从 1.206 s 的 106 kA 算起是 43%），`Rmax` 7.31 m → 8.32 m。那一节只打了 `swvf` 行、1.199 s 以后的 history 几何列和 `break 1.30s` 行，**没有打任何一路 PF 电压**；`runs/s1r_vf130` 不在分支上，本机也没有。所以本片的对照只能在源码和输入文件这一层做。

S1s 已经关上的仍然关着：`gen()` 没有不一致；`tpl_cal` 和电流密度形状的差别没有能定方向的数。不换 `_lp`、`M_p`、`step_with_plasma`、`_paint`。冻结只留在切换那一步；不收未收敛的步；不放回 eps ×1.5；不加第二个 `ptoke1` 循环；Picard 混合 0.5、圆盘均匀电流、混合前的 `dpsi`、`e_sep` 关着；椭圆支不动。只写 Python。15MA 的列逐字节不变。不过 1.30 s。

不做：§4 那些。不开 PR，不合并。

## 0. 依据

### 0.1 上游每一步的 PF 电压从哪里来

IMAS 工作流（`imas/iwrap/wf_iter/dina_wf.py`）每圈先 `:147` `self.DINA()`，再 `:151` `self.KMC()`；`KMC` 在 `:69` 调 `self.kmc_actor(idslist['pulse_schedule'], ...)`，把 DINA 刚写出的 `equilibrium`、`pf_active` 交给控制器，输出的 `pf_active` 留给下一圈的 DINA。场景的 `wfconfig.xml:61` 是 `<controller>kmc</controller>`，`:3` 起的 `<pulse_schedule>` 指向 `test` 库 177/1。

1. **控制器输入**（`imas/iwrap/kmc/dina_contr.f90`）：`:116` `input_1(4)` 是 `tpl_dir·ip`，`:118-119` `input_1(6)`、`(7)` 是 `R_geo ∓ a`，`:121` `input_1(9)=1.d3*equilibrium0%time_slice(1)%time`，`:140` 线圈电流 `pf(ncirc(i))` 取自 `pf_active0`。`equilibrium` 的时间由 `dina_outp_eq` 写成 `tt_xx=tt/1000.d0`（`src/scenario/n_dina_imas33.f:362`），而 `tt` 在这一步末尾已经加过 `tay`（`a_dina.f:465-466`）。所以上游控制器给 `[t, t+dt]` 这一步的电压，是用**步首** `t` 的时间和步首的线圈电流算的。
2. **控制器输出**：`:182` `call kav_contr`（即 `t15_2_output`），`:201` `pf_active%coil(i)%voltage%data(1) = tpl_dir*vmult(i)*output_2(ncirc(i))*pf_turn(ncirc(i))`；`:82`、`:84` 的 `ncirc`、`vmult` 把 CS1U/CS1L 各乘 0.5 并到第 3 路。
3. **DINA 读入**（`imas/iwrap/dina_imas/dina_imas.f90`）：`:840` 清零，`:842-843` `vchopper(ncirc(i)) += dircirc(i)*pf_active0%coil(i)%voltage%data(1)`，`:848` `call get_contr_signals(vchopper)`，`:852` `call dina_0()`。`get_contr_signals`（`n_dina_imas33.f:584`）在 `:593` 写 `vchopper(i) = tpl_dir*vchopper_xx(i)/pf_turns(i)`，这里的 `pf_turns` 是 `new_com.inc:331` 的 `/v_turn/`，不是 `dina_imas.f90:365` 那个置 1 的模块变量。于是 `vchopper` 是每匝电压，一步之内不变，`gen.f:659` `fu(i+ncam)=fu(i+ncam)+vchopper(i)*100.*tay` 把它乘 `dt` 加进隐式 Euler 的右端。
4. **前馈表从哪里来**：`imas/iwrap/kmc/contr_params_imas.f90:3` `contr_data_read_imas(psch, ...)` 在第一次调用时（`dina_contr.f90:104`）把 `pulse_schedule` IDS **重写**成运行目录里的 `scr_data.dat`（`:251`，`:256` Ip 参考，`:257` 起线圈电流参考）和 `volt.dat`（`:273`，`:277` 时间乘 `1.d3`，`:278` 起每路 `supply(k)%voltage%reference/pf_turn`，`:280` CS1 是 `supply(3)+supply(4)`）。`README.md:421-422` 也把 `pulse_schedule%pf_active%supply(1:11)%voltage%reference` 列为控制器初始化必需的字段。`test/177/1` 不在公开树里；`tools/IDSInit/AddPulseSchedule.m` 里 `pf_active` 出现 0 次，只写 EC 功率和送气。所以**上游这一次 IMAS 运行在 1.2–1.3 s 的前馈数值，在公开树里查不到**，只能假定它和 `machines/.../dat/volt.dat` 相同。`volt.dat` 本身是 DINA 上一次运行写出的实际电压（`green_br_N.f:140` `pf_volts(i)=vchopper(i)`、`:226` `wr_volt`，见 `cedes-iter-py-75ma-ohmic-next-plan.md` §1.1）。

### 0.2 上游 KMC 在 1.2–1.3 s 走哪条路（`src/controllers/kmc/t15_2.c`）

`:248` `Times = Times_Gain·In1[8]`，即秒（next-plan §1.3 已核 `Times_Gain = 1e-3`）。`codeparam_kmc.xml:5` `tcont2=1.9`，`:21` `t_tran2D=1.3`；`contr_params_imas.f90:60` 读 `tcont2` 不换单位，`:86-87` 把 `t_tran2D` 乘 `1.d3`。每路指令是 `:3551-3552`：

`Sum3 = Divide4_i + Divide5_k + Divide14 + Divide7`

- `Divide7`（`:3538`）= 前馈 `volt1 × Subtract4`，`:3535` `Subtract4 = 1 − LogicalOperator_l`，终止段没触发时是 1。前馈是对 `volt.dat` 的 `Linear_Endpoint` 查表（`:3314` 时间乘 0.001，`:3420` 用 `Times` 查）。
- `Divide14`（`:3306`）= `Saturation1 × u_o`。`tdiv` 在 Ip 未过 `Ip_div` 时每步写成 `Times + Constant4`（`:435`、`:438`），`Times > tdiv` 不成立，`:1622` `switch1_i = Times`，`Saturation1 = 1`。`u_o` 在 `Times ≤ tcont2` 时走 `:3250` 的另一支，`:3290` `Divide2_n0 = Currcontr / ntur`：**只有线圈电流反馈**。`Lim. contr.` 的输入在 `:2740`、`:2744` 乘 `(Times > tcont2)`，是 0。
- `Divide4_i`（`:2721`）= `u_f × Saturation_k`：`u_f` 由 `u_h = c_eob_e2·Divcontr·(1 − Saturation1)`（`:2199`）和乘 ramp-down 标志的 `Div_rdcontr` 组成，这一窗都是 0。
- `Divide5_k`（`:2724`）= `Currtermcontr × (1 − Saturation_k)`，是 0。
- VS 通道的输入在 `:3616` 乘 `(Times > t_tran2D)`。不管 `t_tran2D` 在这里是 1.3 还是 1300，1.2–1.3 s 都是 0。

所以上游在 1.2–1.3 s 每路电压是 `volt.dat(t) + Currcontr(I − I_ref(t))/N`，经 `_current_limit`、电源限幅/斜率后给出。**控制器在这一窗不读 `Ip`、`Rmin`、`Rmax`、`κ`、gap、`z_cur`**；它们只进 `Lim`、`Div`、VS，而这三路都乘了 0。

### 0.3 CEDES `drive()` 和 KMC 在同一窗

- `a_dina.py:841` `V = drive(t, dt, Ip, kappa, geo.Rmin, geo.Rmax, gap4, float(geo.z_cur))`，`:575-577` `drive` 调 `kmc.step(t + dt, dt, Ip_now, I, ...)`，`I` 是步首电流。
- `kmc.py:127` `step(self, t, ...)` 里的 `t` 就是 `t + dt`：`:131` `ref = self._refs(t)`（`:120-121` Ip 和线圈电流参考），`:182` `volt = self.sc.voltage_per_turn(t)[:11]`，`:183` `cmd = fb + volt`。
- `:158` `y_curr = self.curr.step(...)`，`:163-164` `t ≤ tcont2_s` 时 `fb = y_curr`；`:159` `u_lim` 在 `t ≤ tcont2_s` 时是 0；`u_div` 在 `tdiv is None` 时是 0。`:155` 的 `u[7] = ip_ma − ref["ip"]` 和 shape 误差只进 `lim`、`div`，这一窗乘 0。
- VS：`:282` `t_s > self.t_2d` 才有输入，`:291-292` 否则 `gain_out = 0.0`。
- 前馈：`dina_scenario.py:129-131` `voltage_per_turn` 用 `t_s·1e3` 对毫秒断点线性插值，读的是 `machines/.../dat/volt.dat`（`:305`）。

结构和 §0.2 逐项对得上：前馈加线圈电流反馈，`Ip`、边界不进电压。`Currcontr` 的矩阵、`_current_limit`、`_slew` 在 next-plan 和说明里已经和 `t15_2.c` 对过，本片不重开。

### 0.4 两处差别

1. **前馈表的来源。** CEDES 读公开的 `dat/volt.dat`；上游这一次运行用的是 `pulse_schedule` 177/1 重写出来的 `volt.dat`（§0.1 第 4 条）。两者是否逐点相同，公开树里没有办法核。`dat/volt.dat` 在 1.2–1.3 s 落在 `:10` 的 1149.455 ms 和 `:11` 的 1313.091 ms 两个节点之间。线性插值（每匝 V，括号里是乘匝数后的端电压）：

| 路 | 1.208 s | 1.216 s | 每 2 ms 变化 | 变化 / Vmax |
|---|---|---|---|---|
| CS3U | 3.6379 (2015) | 3.6353 | −0.0007 | −0.0002 |
| CS2U | −0.7840 (−434) | −0.6474 | +0.0342 | +0.0090 |
| CS1 | 4.4407 (2460) | 4.1856 | −0.0638 | −0.0084 |
| CS2L | −1.4337 (−794) | −1.1117 | +0.0805 | +0.0212 |
| CS3L | −1.3091 (−725) | −1.1547 | +0.0386 | +0.0102 |
| PF1 | −1.2605 (−313) | −1.0256 | +0.0587 | +0.0070 |
| PF2 | −14.9248 (−1719) | −13.2278 | +0.4243 | +0.0155 |
| PF3 | −15.8235 (−2942) | −15.6703 | +0.0383 | +0.0023 |
| PF4 | −18.5178 (−3146) | −18.5147 | +0.0008 | +0.0000 |
| PF5 | −12.4858 (−2707) | −12.2065 | +0.0698 | +0.0048 |
| PF6 | −3.0419 (−1397) | −2.8330 | +0.0522 | +0.0114 |

PF4 的前馈本身就贴着 3150 V 的限幅，这一点两边相同。这张表是 CEDES 这一窗实际用到的前馈；上游用的数没有出处可查。没有那份数，就谈不上不一致，也定不了方向。

2. **取值时刻差一步。** 上游 `[t, t+dt]` 用 `volt.dat(t)`、`I_ref(t)`（§0.1 第 1 条）；CEDES 用 `volt.dat(t+dt)`、`I_ref(t+dt)`（§0.3）。这是真实的不一致，但：
   - 它从 t=0 起每一步都在，15MA 也一样，不是停止钉以后才出现的。
   - 量级是上表「每 2 ms 变化」一列：各路都不到 Vmax 的 2.2%。整段放电累积下来，按开环估计（不算反馈和限幅）等于每匝磁通差 `dt·(V(t) − V(0))`，在 1.21 s 最大的是 PF4，约 `2 ms × 18.5 V ≈ 0.037 Wb`/匝，其次是 PF3 0.032、PF2 0.029。电流参考提前 2 ms 的效果要经过 `Currcontr` 的状态才进电压，量级更小。
   - 它对 `Ip`、`Rmax` 的符号要靠 11 路的 `M_p,k` 和各路的耦合一起定，本片没有这些数，S1r 也没有打电压。所以说不出它把 `Ip` 往上推还是往下推。

### 0.5 为什么写成负结果

- 1.2–1.3 s 两边的控制器都不读 `Ip` 和边界（§0.2、§0.3）。电压只经过线圈电流误差和等离子体耦合，而这一项两边用的是同一个 `Currcontr`。所以电压通路放大不了外跑。
- 同一份前馈、同一个控制器，在 S1q（场减掉）里等离子体往里、往上缩，在 S1r（场留着）里往外长。两次试验的差别是场怎样处理，不是电压程序。电压程序里哪怕有一处差别，也不会只在 S1r 的 1.208 s 以后才起作用。
- 找到的两处差别（§0.4）：第一处查不到上游的数；第二处从 t=0 起一直在，量级在 Vmax 的 2% 以内，方向定不了。

按约束，说不出唯一的那一处，就不写实施，也不去挑已经关着的约束顶替。已有的输入文件和源码可以对照（§0.2–§0.4 就是对照的结果），所以本片也不加只打印电压的诊断。场的衰减没有放回去。

## 1. 只读核对

不重跑放电，不改代码。下面的命令只用来复核本文引用的行。

```bash
git rev-parse HEAD~1
git diff --stat 958f767 HEAD -- cedes tests tools
md5sum cedes/dina/a_dina.py cedes/dina/ptoke.py cedes/dina/kmc.py cedes/io/adapters/dina_scenario.py tests/dina/test_ip_schedule.py
sed -n '575p;577p;841p' cedes/dina/a_dina.py
sed -n '120,121p;127p;131p;155p;158,159p;163,164p;182,183p;282p;291,292p' cedes/dina/kmc.py
sed -n '129,131p;305p' cedes/io/adapters/dina_scenario.py

D=/tmp/dina; S=$D/src/scenario; M=$D/machines/iter/7.5MA_30ka_ohmic; K=$D/imas/iwrap/kmc; T=$D/src/controllers/kmc/t15_2.c
git -C $D rev-parse HEAD
sha256sum $M/dat/volt.dat $M/dat/scr_data.dat | cut -c1-16
sed -n '3p;61p' $M/wfconfig.xml
sed -n '5p;21p' $M/codeparam_kmc.xml
sed -n '69p;147p;151p' $D/imas/iwrap/wf_iter/dina_wf.py
sed -n '3p;60p;86,87p;251p;256,257p;273p;277,278p;280p' $K/contr_params_imas.f90
sed -n '82p;84p;104p;116p;118,119p;121p;140p;182p;201p' $K/dina_contr.f90
sed -n '840p;842,843p;848p;852p;857p' $D/imas/iwrap/dina_imas/dina_imas.f90
sed -n '362p;584p;593p' $S/n_dina_imas33.f
sed -n '465,466p' $S/a_dina.f
sed -n '659p' $S/gen.f
sed -n '140p;226p' $S/green_br_N.f
sed -n '331p' $D/src/include/new_com.inc
sed -n '248p;435p;438p;1622p;2199p;2721p;2724p;2740p;2744p;3250p;3290p;3306p;3314p;3420p;3535p;3538p;3551,3552p;3616p' $T
sed -n '10,11p' $M/dat/volt.dat | cut -c1-60
sed -n '421,422p' $D/README.md
grep -c 'pf_active' $D/tools/IDSInit/AddPulseSchedule.m
```

预测（逐条写「对」或「不对」）：

- **P0a**：`HEAD~1` 是 `7b79fe12f1e793a1ac87ebe22f0df8f59af16314`。`git diff --stat` 没有输出。五个 md5 依次是 `548c8c108177e1808dc2591ec8409e51`、`2ac88153e063288f17965fa0f8304e4b`、`49d924eec4d9575b31f93b48bf2381bc`、`81906e23134d05819c38577400d78cde`、`6add7a0d7142e95e6b65a5462d378be1`。`a_dina.py` 打出 `def drive(t, dt, Ip_now, kappa, Rmin, Rmax, gap4, z_cur):`、`cmd = kmc.step(t + dt, dt, Ip_now, I, kappa, Rmin, Rmax, gap4, z_cur)`、`V = drive(t, dt, Ip, kappa, geo.Rmin, geo.Rmax, gap4, float(geo.z_cur))`。`kmc.py` 依次打出 `"ip": self.sc.ip_A(t) / 1.0e6,`、`"coils": self.sc.coils_Aturns(t) / 1.0e6,`、`def step(self, t, dt, Ip, I, kappa, Rmin, Rmax, gap4, z_cur) -> np.ndarray:`、`ref = self._refs(t)`、`u[7] = ip_ma - ref["ip"]`、`y_curr = self.curr.step(...) / self.turns`、`u_lim = u if t > self.tcont2_s else np.zeros(20)`、`if t <= self.tcont2_s:`、`fb = y_curr`、`volt = self.sc.voltage_per_turn(t)[:11]`、`cmd = fb + volt`、`if enabled and t_s > self.t_2d:`、`if not enabled or float(t_s) <= self.t_2d:`、`gain_out = 0.0`。`dina_scenario.py` 打出 `def voltage_per_turn(self, t_s: float) -> np.ndarray:`、`t_ms = float(t_s) * 1.0e3`、`return np.array([_interp(self.t_volt_ms, ...`、`volt_rows = [r[:12] for r in read_numeric_rows(dat / "volt.dat") if len(r) >= 12]`。
- **P0b（上游）**：`HEAD` 是 `91f28d3a7a62abd267f8bd87d2c892b2962ac338`。sha256 前 16 位是 `42925b09ebf0b963`、`7bbdceb660b7d038`。`wfconfig.xml` 打出 `<pulse_schedule>`、`<controller>kmc</controller>`；`codeparam_kmc.xml` 打出 `<tcont2>1.9</tcont2>`、`<t_tran2D>1.3</t_tran2D>`。`dina_wf.py` 打出 `output = self.kmc_actor(idslist['pulse_schedule'],`、`self.DINA()`、`self.KMC()`。`contr_params_imas.f90` 依次打出 `subroutine contr_data_read_imas(psch, psch_dw, codeparam)`、`call xml2eg_get(doc, 'tcont2', tcont2)`、`call xml2eg_get(doc, 't_tran2D', t_tran2D)`、`t_tran2D = t_tran2D * 1.d3`、`open(unit=49,file='scr_data.dat', form='formatted')`、`& psch%flux_control%i_plasma%reference(i)*(tpl_dir*1.d-6), &`、`& psch%pf_active%coil(1)%current%reference(i)*...`、`open(unit=49,file='volt.dat', form='formatted')`、`write(49,*) psch%pf_active%time(i)*1.d3, &`、`& psch%pf_active%supply(1)%voltage%reference(i)*(tpl_dir/pf_turn(1)), &`、`& (psch%pf_active%supply(3)%voltage%reference(i) + psch%pf_active%supply(4)%voltage%reference(i))*(tpl_dir/pf_turn(3)), &`。`dina_contr.f90` 依次打出 `data ncirc(1:14) /1, 2, 3, 3, 4, ...`、`data vmult(1:14) /1, 1, 0.5d0, 0.5d0, ...`、`call contr_data_read_imas(pulse_schedule, pulse_schedule_term, codeparam)`、`input_1(4)=tpl_dir*...%ip`、`input_1(6)=...geometric_axis%r - ...minor_radius ! xleft`、`input_1(7)=...geometric_axis%r + ...minor_radius ! xright`、`input_1(9)=1.d3*equilibrium0%time_slice(1)%time`、`pf(ncirc(i)) = tpl_dir*dircirc(i)*pf_active0%coil(i)%current%data(1)*pf_turn(ncirc(i))`、`call kav_contr(input_1,input_2, &`、`pf_active%coil(i)%voltage%data(1) = tpl_dir*vmult(i)*output_2(ncirc(i))*pf_turn(ncirc(i))`。`dina_imas.f90` 依次打出 `vchopper(1:nact) = 0.d0`、`if (associated(pf_active0%coil(i)%voltage%data)) then`、`vchopper(ncirc(i)) = vchopper(ncirc(i)) + dircirc(i)*pf_active0%coil(i)%voltage%data(1)`、`call get_contr_signals(vchopper)`、`call dina_0()`、`call dina_outp_eq(n, tpl, tt, &`。`n_dina_imas33.f` 打出 `tt_xx=tt/1000.d0`、`subroutine get_contr_signals(vchopper_xx)`、`vchopper(i) = tpl_dir*vchopper_xx(i)/pf_turns(i)`。`a_dina.f` 打出 `ntay=ntay+1`、`tt=tt+tay`。`gen.f` 打出 `fu(i+ncam)=fu(i+ncam)+vchopper(i)*100.*tay`。`green_br_N.f` 打出 `pf_volts(i)=vchopper(i)`、`subroutine wr_volt()`。`new_com.inc` 打出含 `/v_turn/pf_turns(kf)` 的行。`t15_2.c` 依次打出 `t15_2_B.Times = t15_2_P.Times_Gain * t15_2_U.In1[8];`、`t15_2_B.Add2_jd = t15_2_B.Times + t15_2_P.Constant4_Value_f;`、`t15_2_DWork.tdiv = t15_2_B.Add2_jd;`、`t15_2_B.switch1_i = t15_2_B.Times;`、`t15_2_B.Divide_o[i] = t15_2_B.c_eob_e2 * t15_2_B.Divcontr[i] *`、`t15_2_B.Divide4_i[i] = t15_2_B.u_f[i] * t15_2_B.Saturation_k;`、`t15_2_B.Divide5_k[i] = t15_2_B.Currtermcontr[i] * t15_2_B.Subtract1_m;`、`t15_2_B.RelationalOperator_p = (t15_2_B.Times > t15_2_B.DataStoreRead_a);`、`t15_2_B.Divide12_g[i] = t15_2_B.u_c[i] * t15_2_B.RelationalOperator_p;`、`t15_2_B.RelationalOperator_et = (t15_2_B.Times > t15_2_B.DataStoreRead_lj);`、`t15_2_B.Divide2_n0[i] = t15_2_B.Currcontr[i] /`、`t15_2_B.Divide14[i] = t15_2_B.Saturation1 * t15_2_B.u_o[i];`、`t15_2_B.u01[i] = t15_2_P.u01_Gain * t15_2_B.DataStoreRead_lx[i];`、`t15_2_B.Times, &t15_2_B.u01[0], 499U);`、`t15_2_B.Subtract4 = t15_2_P._Value_if - t15_2_B.LogicalOperator_l;`、`t15_2_B.Divide7[0] = t15_2_B.volt1 * t15_2_B.Subtract4;`、`t15_2_B.Sum3[i] = ((t15_2_B.Divide4_i[i] + t15_2_B.Divide5_k[i]) +` 和 `t15_2_B.Divide14[i]) + t15_2_B.Divide7[i];`、`t15_2_B.RelationalOperator1_a = (t15_2_B.Times > t15_2_B.DataStoreRead_ea);`。`volt.dat` 两行以 `1.149455e+03     3.656943e+00    -1.784226e+00     6.3075` 和 `1.313091e+03     3.603685e+00     1.011360e+00     1.0894` 开头。`README.md` 打出 `- pulse_schedule%pf_active%supply(1:11)%voltage%reference%data(:)` 和 `...%supply(1)%voltage%reference%time(:)`。最后一条 `grep -c` 是 0。

P0a、P0b 有一条不对，就把对不上的行原样记下；本文 §0 里引用那一行的结论随之作废，不改代码。

§0.4 那张表可以用下面这段复算（只读，不碰 `cedes/`）：

```bash
python3 - <<'EOF'
import numpy as np
p = "/tmp/dina/machines/iter/7.5MA_30ka_ohmic/dat/volt.dat"
a = np.array([list(map(float, l.split()))[:12] for l in open(p) if l.strip() and not l.lstrip().startswith("!")])
f = lambda t: np.array([np.interp(t * 1e3, a[:, 0], a[:, k + 1]) for k in range(11)])
for t in (1.208, 1.216):
    print(t, " ".join(f"{x:.4f}" for x in f(t)))
print("d2ms", " ".join(f"{x:+.4f}" for x in f(1.210) - f(1.208)))
EOF
```

预测 **P0c**：`1.208` 行是 `3.6379 -0.7840 4.4407 -1.4337 -1.3091 -1.2605 -14.9248 -15.8235 -18.5178 -12.4858 -3.0419`，`1.216` 行是 `3.6353 -0.6474 4.1856 -1.1117 -1.1547 -1.0256 -13.2278 -15.6703 -18.5147 -12.2065 -2.8330`，`d2ms` 行是 `-0.0007 +0.0342 -0.0638 +0.0805 +0.0386 +0.0587 +0.4243 +0.0383 +0.0008 +0.0698 +0.0522`。

## 2. 结论

负结果。7.5MA_30ka_ohmic 1.2–1.3 s 的上游 PF 电压来自 KMC actor：前馈是 `pulse_schedule` 177/1 重写出的 `volt.dat` 线性查表，加上 `Currcontr(I − I_ref)/N`；`Lim`、`Div`、VS 都乘 0，控制器不读 `Ip` 和边界。CEDES 的 `drive()` 结构相同。两处差别：

- 上游这一次运行的前馈数值在公开树里没有（`test/177/1`），比不了。
- CEDES 按 `t+dt` 取前馈和电流参考，上游按 `t`。从 t=0 起一直在，量级在 Vmax 的 2.2% 以内，方向定不了。

两处都不是停止钉以后才起作用的，也都说不出把 `Ip` 往上、把边界往外推的方向。本片没有实施一节，不改 `cedes/`、`tests/`、`tools/`，不加诊断，不跑放电，不放回场的衰减。

## 3. 还没读的

S1s §3 的第 3 条在本片读过。下面四条仍然没读，第 3 条留下一个查不到的尾巴：

1. `DIFMF_1_c`（`ddunew0.f:14` 起）的方程主体：`UDM`、`ZDM` 怎样进入边界行，`ntay.gt.next` 时 `ptor` 的作用，`psi(n)`、`c2(n)` 怎样得到。
2. `pl_integ` 用的边界点：`ptoke1_c` 里的 `bound_coor`、`xbound`/`ybound` 怎样取，限制器位形下是否覆盖整条最外闭合面；以及 `boxda` 的插值。
3. （本片的尾巴）`pulse_schedule` `test/177/1` 的 `pf_active%supply(k)%voltage%reference` 和 `coil(k)%current%reference` 在 1.2–1.3 s 的数值，和 `dat/volt.dat`、`dat/scr_data.dat` 是否相同。公开树里没有这份 IDS，要有人提供。
4. `pp`、`pff` 在两步之间怎样更新：`pff_corr`（`ndop1_new2_400.f:652`、`:747`）、`pp_calc`、`DOPP_kav`；1.2–1.3 s 的 p′/FF′ 比例。
5. CEDES 这一侧缺记录：S1r 没有逐步打 `lp`、`M_p·I`、`ψ_p`、`V·dt`、`rp·dt`，也没有打 `Vff`、`Vfb`、`Vterm`。要不要先加只打印的诊断，留给下一片决定，本文不写。

## 4. 不在这一片做

- 改仿真代码、跑放电、加诊断、开 PR、合并。
- 把 `kmc.step(t + dt, ...)` 改成 `kmc.step(t, ...)`：说不出方向，而且 15MA 也走这条路。
- 只放回 S1r 的场衰减而不配上一处已经能说清的不一致。
- 把 1.200 s 的冻结延到后面的步；收未收敛的步；放回 eps ×1.5；加第二个 `ptoke1` 循环。
- 打开 Picard 混合 0.5、圆盘均匀电流、混合前的 `dpsi`、`e_sep`。
- 改椭圆支的 `t + dt < 1.2`、`0.55`、`1.5`、`found.a > 0.3`。
- 换 `_lp`、`M_p`、`step_with_plasma` 或 `_paint` 的表述。
- 改 `Currcontr`、`_current_limit`、`_slew`、限幅或增益。
- C++/Fortran，1.30 s 以后，15MA 的任何列。

## 5. 完成的定义

- 本文以一次提交加到 `cursor/iter-dina-py-338e`，作者 `cursor-agent <cursor-agent@local>`，只含 `docs/cedes-iter-py-75ma-ohmic-s1t-plan.md`；同一份文件写到 Project store 的 `docs/cedes-iter-py-75ma-ohmic-s1t-plan.md`。
- `git diff --stat 958f767 HEAD -- cedes tests tools` 没有输出。
- 不开 PR。

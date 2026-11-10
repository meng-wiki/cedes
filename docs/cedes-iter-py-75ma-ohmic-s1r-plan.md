---
cursor:
  subagentId: "bc-c258cd3f-23bf-5e3f-8798-c135cf5353a0"
---

# CEDES ITER 纯 Python：7.5MA_30ka_ohmic 第二十二份方案（S1r：1.200 s 切换以后不减掉虚拟均匀场，按上游 `ntay` 继续钉、再按 0.95 衰减）

对象：`meng-wiki/cedes` 分支 `cursor/iter-dina-py-338e`，基于 `958f767`（`958f767a524c967a8338395b53a291c06561dc24`，S1q：放回 1.200 s 的虚拟均匀场，H4 用裸梯度作分母）。`cedes/dina/a_dina.py` md5 `548c8c108177e1808dc2591ec8409e51`，`cedes/dina/ptoke.py` `2ac88153e063288f17965fa0f8304e4b`，`tests/dina/test_ip_schedule.py` `6add7a0d7142e95e6b65a5462d378be1`。数字以 `docs/iter-dina-py-75ma-ohmic-s1/说明.md` 的「1.200 s 切换外迭代放回虚拟均匀场，H4 用裸梯度作分母（S1q）」一节为准。上游是公开的 DINA-IMAS `release/3.4` @ `91f28d3a7a62abd267f8bd87d2c892b2962ac338`（`https://github.com/iterorganization/DINA-IMAS.git`，克隆在 `/tmp/dina-91f28d3`，`git rev-parse origin/release/3.4` 就是这个提交）。本文的上游行号都在这棵树上用 `sed -n` 逐行核过，没有用 `ref_simulator` 那份 fork 的行号。

本文只是计划。写本文时没有改仿真代码、没有跑放电、没有开 PR。§1–§5 是实施者下一步要做的。

## 约束

S1q 的结果：1.200 s 这一步在第 1 次 attempt、第 85 次收下，`switch k=85 dpsi=9.394e-06 dI=0.000e+00 eps=1.0e-05`；收下以后 `swvf end Raxis=5.8777->5.8714 Zaxis=-0.0000->0.0293 a=1.596->1.583`；15MA md5 `8cc7c2482366783476a9fc72c319ff50`。§3.3 的 H7 不对只因为同一时刻在 `--end 1.21` 时写成 `1.21`、继续跑时写成 `1.2100000000000002`，那一行只差舍入；H8 没判。本文不以打印格式为题，§3 的比较都和同样 `--end 1.30` 的 `runs/s1q_vf130` 比，末行时间戳的写法不进判据。

本片只回答一件事：1.200 s 收下以后，等离子体为什么贴着内限制器缩小（`Rmin` 停在约 4.10 m，`a` 从 1.200 s 的 1.58 m 降到 1.30 s 的 0.30 m），并在 1.218 s 因为 `a ≤ 0.55`、`t < 1.5` 回到椭圆支。§0 的结论是能指出一处 CEDES 与上游不一致、并且方向和这次收缩对得上：**CEDES 在 1.200 s 收下后把虚拟场整份减掉，1.202 s 以后再也不加；上游的 `brad`/`bvert` 留在 common 里，1.202–1.206 s 每次 `ptoke1` 继续在参考点钉住，1.208 s 起不再钉，但每步乘 0.95 照样加进 ψ。** 所以本文写这一处的实施步骤。

保留冻结和虚拟场，`dpsi` 的定义不动，不收未收敛的步，不放回 eps ×1.5，不加第二个 `ptoke1` 循环。Picard 混合 0.5、圆盘均匀电流、混合前的 `dpsi`、`e_sep` 仍然关着。只写 Python。新代码只在切换那一步造出了场以后才走到，15MA 不会造出场，路径逐字节不变（§2.5）。

不做：§7 那些。只在 `cursor/iter-dina-py-338e` 上提交，不开 PR，不合并。

## 0. 依据

### 0.1 现象（说明 S1q 一节 §3.3，`runs/s1q_vf130`）

| `t_s` | `Ip_A` | `a_m` | `Rmin_m` | `Rmax_m` | `eq_mode` |
|---|---|---|---|---|---|
| 1.200 | 101000 | 1.583 | 4.105 | 7.271 | free |
| 1.206 | 97355 | 1.308 | 4.103 | 6.718 | free |
| 1.210 | 86760 | 0.918 | 4.103 | 5.938 | free |
| 1.216 | 72126 | 0.454 | 4.099 | 5.006 | free |
| 1.218 | 73549 | 0.425 | 4.099 | 4.948 | ellipse |
| 1.220 | 73311 | 0.401 | 4.099 | 4.902 | ellipse |

1.30 s 的日志行是 `break 1.30s  Ip=0.111 MA  Rmin=4.096 Rmax=4.700 Te0=1437 eV  z_cur=0.145 a=0.302 n=1`，参考 Ip 是 0.209 MA。1.21 s 那一行（说明 S1q 一节 `607c607` 下面）的 `Z_m` 是 `0.19689688555296317`，`kappa` 是 `0.8464562942247453`，`z_cur` 是 `0.19352606301647682`：五步里磁轴升了约 0.20 m。1.234–1.290 s 的 `a_m`、`Rmin_m`、`Rmax_m` 一直是 `0.300292833793006`、`4.095320648624975`、`4.695906316210987`，是椭圆支在 `found.a > 0.3` 不成立时保留旧 `geo`（`a_dina.py:864-871`）。收缩是在 1.202–1.216 s 的自由边界步里完成的，椭圆支只是收缩到 `a ≤ 0.55` 以后的后果。

### 0.2 上游 1.202–1.300 s 每一步走哪条路

- `a_dina.f:416-418`：`if(tt.le.tt_kavin)then` / `omega=1.d0` / `call equil()`。`tt_kavin` 在 `codeparam_dina.xml:4` 是 `<tt_kavin>1.3</tt_kavin>`，`dina_params_imas.f90:163` 乘 `1.d3` 换成 ms，所以 1.202–1.300 s 全是 `equil`，不是 `equil2`。
- `a_dina.f:465-466`：每步 `equil` 返回后 `ntay=ntay+1`、`tt=tt+tay`。
- `n_matlab_kav.f:222` 每次进 `equil_c` 先 `i_en2=i_en2+1`。切换那一步在 `:642-645` 置 `key_equil=0`、`i_en2=1`，`:655` 跳 1001；`:687` `if(i_en2.gt.1) go to 2323` 不成立，走切换的 `ptoke1` 循环（`:849`、`:872`），`:798-799` 写 `rref=rmag`、`zref=zmag`，`:806` 写 `next2=next_in`，`:1019` 写 `ntay=0`。返回后 `ntay` 变成 1。
- 下一步起 `i_en2 ≥ 2`，`:687` 直接跳到 `:1161` `2323 continue`。`:1164` `i_kavin=0`，那一段不进。
- `:1367-1370`：`if(ntay.gt.next2+1.and.i_con.ne.3)then` / `kzref=0` / `krref=0`。`:1382-1387`：`if(ntay.ge.next2+1)then` / `brad=brad*0.95d0` / `bvert=bvert*0.95d0`。`brad=0.d0`、`bvert=0.d0` 那几行（`:1372-1373`、`:1389`）是注释。
- `:1456` `2000 continue`，`:1479-1480` `ppx_pffx`、`ppx_pffx_corr2`；`:1519` `2005 continue`，`:1541` `call ptoke1()`，`:1573` `if(i_gen.eq.0)call gen()`，`:1601` `if(int_tok.gt.5)eps2=eps2*2.d0`，`:1629` `if(it1.ne.0) go to 2005`；`:1796` `map_ps`，`:1812` `tpl_cal`，`:1830` `if(err_tpl.gt.1.d-3.and.int_2000.lt.10)it1=1`，`:1832` `go to 2000`，`:1834` `goto 63`，跳过 `:1836-1913`，落到 `:1914` `63 continue`。

常数：`next_in` 在 `:272` 写 1、`:275` 改成 2，所以 `next2=2`。`i_con` 在 `read_data_c` 的 `:2607` 是 0；`n_matlab_kav2.f:2592` 读 `i_con` 的是 `read_data2_c`，它唯一的调用 `n_matlab_kav2.f:260` 是注释。`kzref=1`、`krref=1` 在 `:2561-2562`。在这棵树里 `key_equil` 只在 `:226`（`=3`）、`:644`（`=0`）赋值。

### 0.3 上游的场在 1.202 s 以后

`ptoke1_c` 在 `neq0_sep_lim_32.f:96` 调 `psi_tot`。`psi_tot` 先在 `:2736` 写 `psi(i,j)=omega*psi0+(1.-omega)*psi_g(i,j)`（`omega=1`），然后：

- `kzref=1`、`krref=1`（`:2775`）：`:2784-2785` 把整份 `brad*(y(j)-zref)+bvert*x(i)*x(i)/(2.*rref)` 加进 ψ，`:2791` 调 `br_bz_rus_kav`，`:2797` 返回。`br_bz_rus_kav`（`:6436`）在 `(rref, zref)` 用 `boxd` 取梯度（`:6531`），`:6543-6544` 写 `brad=brad+brad_p`、`bvert=bvert+bvert_p`，`:6570` 只把增量加进 ψ，`:6589` `if(k.lt.4)go to 1`，共 4 遍。它在已有的 `brad`/`bvert` 上累加，不清零。
- `kzref=0`、`krref=0`：`:2842`、`:2866`、`:2889` 三个分支都不进，`:2895` `if(krref.eq.0.and.krref.eq.0)then` 成立，`:2901-2902` 照样把整份 `brad*(y(j)-zref)+bvert*x(i)*x(i)/(2.*rref)` 加进 ψ，只是不再钉。

在 `src/` 里对 `brad`、`bvert` 赋值的非注释行，除了 `n_matlab_kav.f:1386-1387`（乘 0.95）、`:1881-1882`（在 `i_en2.eq.-22` 的调试段里，并且在 `:1834` `goto 63` 跳过的范围里），其余都在 `neq0_sep_lim_32.f` 的 `br_bz`、`brad_test`、`brad_vert` 这类子程序里，只在 `krref` 等于 2、3、4，或 `kzref=1` 而 `krref` 不是 1 时才调，这一窗里不进。

按 `next2=2`：

| 步 | `ntay` | 进 `ptoke1` 之前 | `ptoke1` 里 |
|---|---|---|---|
| 1.202 s | 1 | 不变 | 整份场加上，在参考点再钉 4 遍 |
| 1.204 s | 2 | 不变 | 同上 |
| 1.206 s | 3 | `brad`、`bvert` 乘 0.95 | 同上（钉过以后 0.95 被补回去） |
| 1.208 s 起 | n ≥ 4 | 乘 0.95；`kzref=krref=0` | 整份场加上，不再钉 |

1.208 s 以后场是 `0.95^(n−3)` 乘 1.206 s 钉完的场；1.30 s 是 `n=50`，`0.95^47 ≈ 0.090`。上游在 1.202–1.300 s 没有一步不带这份场。

`next2`、`eps20` 是 `equil_c` 的局部变量，没有 `SAVE`；`src/scenario/Makefile:6` 是 `FCFLAGS?=-fPIC -w`，没有 `-fno-automatic`。1.1–1.2 s 的给定电流同样靠局部变量跨调用（`tpl_init`、`nsteps`、`d_tpl`、`ksteps`：`:279`、`:414`、`:416`、`:512`、`:514`），CEDES 的 `_upstream_tpl_A` 已经按它们保持来复现；本文按同一假定取 `next2=2`。这个假定只影响衰减从哪一步开始，不影响「1.202 s 以后上游一直带着场、从不减掉」这一条：`brad`、`bvert`、`kzref`、`krref`、`ntay` 都在 common 里（`/cont9/`、`/con1/`、`/con2/`、`/ge2/`）。

### 0.4 CEDES 做什么

- `a_dina.py:201-214`：切换那一步收下以后 `psi = psi - vfield.psi`，重算 `boundary_geometry`，打 `swvf end`。注释写「只在切换这一步加；交给下一步的 ψ 只含等离子体和导体」。
- `a_dina.py:126`：`vfield = VirtualField(em, 5.88, 0.0) if switch else None`。1.202 s 以后 `switch` 是 False（`seed_prev` 在 `:880-881` 用过就置 None），不再有场。
- `a_dina.py:844`：`if t + dt < 1.2 or not geo.diverted and geo.a <= 0.55 and t < 1.5:` 走椭圆支。上游 `equil` 在切换以后不再调 `ptoke0`：`ptoke0` 只在 `:423`、`:535`（`key_equil` 为 2 或 3 的那一段，`:644` 置 0 以后不进）和 `:1884`（`:1834` 跳过的调试段）。这一子句由 `7e613fd` 为 15MA 加入，S1 的 bd、bd3 两份方案已经记过它没有上游对应，改它会动 15MA 1.214–1.500 s 的 144 行（`docs/cedes-iter-py-75ma-ohmic-bd3-plan.md` 第 3 条）。

### 0.5 为什么这一处能产生这次收缩

S1q 第 85 次 `swvf` 是 `brad=-5.953897e-03 bvert=1.035963e-03 gb=6.043352e-03`。场把参考点 (5.88 m, 0) 的梯度钉到 0，所以不含场的 ψ 在那里的梯度是 `∂ψ/∂R = −bvert = −1.036e-3`、`∂ψ/∂Z = −brad = +5.954e-3`。等离子体内 ψ ≥ ψ_b，磁轴是 ψ 的极大点，这份梯度把极大点往小 R、往 +Z 推。

- 减掉场的那一下，不再解平衡，只重新找边界，就已经是 `Raxis 5.8777→5.8714`（向内 6.3 mm）、`Zaxis -0.0000→0.0293`（向上 29 mm）、`a 1.596→1.583`。
- 1.202–1.21 s 五步里 `Z_m` 升到 0.197 m，`z_cur` 到 0.194 m，`kappa` 降到 0.846；`Rmin_m` 一直在 4.10 m 的内限制器上，`Rmax_m` 从 7.271 m 退到 5.938 m。向上、向内，和上面的方向一致。
- `Ip_A` 从 1.204 s 起由电路解出（`_upstream_tpl_A` 只给到 `k=52`，即 1.202 s）。`a` 变小，`_lp` 里的 `ln(8R/a)` 变大，`step_with_plasma` 守恒 `ψ_p = L_p·Ip + M_p·I`，`Ip` 随之下降。所以 `Ip` 从 101 kA 降到 72 kA 是收缩带出来的，不是另一处原因。

上游在同样几步里用这份场把轴钉在参考点，再给线圈（`gen` 在 `:2005` 的循环里每次都调）和 KMC 时间去接手。CEDES 在 1.200 s 收下的那一刻把它一次拿掉，而且是在线圈电流冻结、没有对它作出反应的平衡上拿掉的。

### 0.6 其余差别，为什么不是这一处

- 椭圆支的 `a ≤ 0.55 and t < 1.5`、`found.a > 0.3`：没有上游对应，但只在 `a` 已经降到 0.55 以下以后才起作用，产生不了 1.202–1.216 s 的收缩；改它还会动 15MA 的列。本片不动。
- `omega`：上游 `equil` 里 `omega=1`，CEDES `picard_update` 是 0.67/0.33 欠松弛。收敛到同一个不动点，只改收敛快慢。不动。
- 上游 `int_tok > 5` 时 `eps2` 翻倍（`:1601`），CEDES 非切换步 `k ≥ 10` 时 ×1.5（`a_dina.py:128-129`）。只改收敛门槛。不动。
- 电流分布：上游每步 `ppx_pffx`、`ppx_pffx_corr2` 重算 p′、FF′，CEDES 用一维 `enc` 涂到上一步的面上。本片没有读 `ppx_pffx`。
- 电流：上游在 `:1812` 调 `tpl_cal`（`ndop1_new2_400.f:298`），再用 `err_tpl` 做最多 10 次的外循环；CEDES 用 `step_with_plasma`。本片没有读 `tpl_cal`。

这两项没读，所以「这一处是唯一原因」不由本文断定，由 §3.2 的 H7 判。H7 不对就按 §4 的 D 写成负结果。

### 0.7 为什么不从 1.21 s 或 1.30 s 的检查点起跑

这一处在 1.200 s 那一步收下的那一刻就起作用，1.202 s、1.204 s、1.206 s 是上游继续钉的三步。1.21 s 和 1.30 s 都在这之后，那时候等离子体已经缩到 `a = 0.918` 和 `0.302`，ψ 里没有场，检查点里也没有 `brad`、`bvert` 和步数。从那里起跑测不到这一处。S1q 的 ohmic 两次运行都没有传 `--checkpoint`；说明里记过的 `checkpoint_1.30.pkl` 来自 bd 那几片之前的代码。所以 §3.2 从 t = 0 起跑，`--end 1.30`，和 S1q §3.3 同样长，不往 1.30 s 以后跑；顺手写出 `1.21`、`1.30` 两个检查点，给以后用。

## 1. 第 0 步：只读核对

在 nkuai 上，本方案提交的工作区。不重跑任何放电。

```bash
git rev-parse HEAD~1
git diff --stat 958f767 HEAD -- cedes tests tools
md5sum cedes/dina/a_dina.py cedes/dina/ptoke.py tests/dina/test_ip_schedule.py
sed -n '126p;201,205p;844p;864p' cedes/dina/a_dina.py
grep -c 'renull\|vfield_in\|_vfield_after_switch' cedes/dina/a_dina.py cedes/dina/ptoke.py
md5sum runs/s0_15_seed/history.csv
pytest tests/dina -q 2>&1 | tail -n 1
grep '^swvf k=85\|^swvf end' runs/s1q_vf130.log
wc -l < runs/s1q_vf130/history.csv
ls runs/s1q_vf*/checkpoint_*.pkl 2>/dev/null | wc -l

D=/tmp/dina-91f28d3
git -C $D rev-parse HEAD
sed -n '416,418p;465,466p' $D/src/scenario/a_dina.f
sed -n '163p' $D/imas/iwrap/dina_imas/dina_params_imas.f90
sed -n '4p' $D/machines/iter/7.5MA_30ka_ohmic/codeparam_dina.xml
sed -n '275p;687p;806p;1019p;1161p;1367,1370p;1382,1387p;1541p;1573p;1834p;2561,2562p;2607p' $D/src/scenario/n_matlab_kav.f
sed -n '96p;2775p;2784,2785p;2791p;2895p;2901,2902p;6543,6544p;6589p' $D/src/scenario/neq0_sep_lim_32.f
sed -n '6p' $D/src/scenario/Makefile
```

预测（逐条写「对」或「不对」，打印原样贴进说明新一节）：

- **P0a**：`HEAD~1` 是 `958f767a524c967a8338395b53a291c06561dc24`。`git diff --stat` 没有输出。三个 md5 依次是 `548c8c108177e1808dc2591ec8409e51`、`2ac88153e063288f17965fa0f8304e4b`、`6add7a0d7142e95e6b65a5462d378be1`。`sed` 打出 `vfield = VirtualField(em, 5.88, 0.0) if switch else None`、`if vfield is not None:` 起的减场五行（含 `psi = psi - vfield.psi`）、`if t + dt < 1.2 or not geo.diverted and geo.a <= 0.55 and t < 1.5:`、`if found is not None and found.a > 0.3 and t + dt >= 1.2:`。`grep -c` 都是 0。15MA md5 `8cc7c2482366783476a9fc72c319ff50`。`pytest` 是 `55 passed`。
- **P0b**：`swvf k=85 brad=-5.953897e-03 bvert=1.035963e-03 g0=7.417e-10 g4=1.789e-14 Raxis=5.8777 Zaxis=-0.0000 gb=6.043352e-03` 和 `swvf end Raxis=5.8777->5.8714 Zaxis=-0.0000->0.0293 a=1.596->1.583`。`history.csv` 是 652 行（表头加 651 行，日志 `rows=651`）。检查点个数只抄下，按 §0.7 不用。
- **P0c（上游）**：`HEAD` 是 `91f28d3a7a62abd267f8bd87d2c892b2962ac338`。各行依次是 `if(tt.le.tt_kavin)then`、`omega=1.d0`、`call equil()`、`ntay=ntay+1`、`tt=tt+tay`；`tt_kavin_c = tt_kavin_c * 1.d3`；`<tt_kavin>1.3</tt_kavin>`；`next_in=2`、`if(i_en2.gt.1) go to 2323`、`next2=next_in`、`ntay=0`、`2323	continue`、`if(ntay.gt.next2+1.and.i_con.ne.3)then` 到 `krref=0`、`if(ntay.ge.next2+1)then` 到 `bvert=bvert*0.95d0`、`call ptoke1()`、`if(i_gen.eq.0)call gen()`、`goto 63`、`kzref=1`、`krref=1`、`i_con=0`；`call psi_tot()`、`if(kzref.eq.1.and.krref.eq.1)then`、两行 `psi(i,j)=psi(i,j)+brad*(y(j)-zref)+` / `bvert*x(i)*x(i)/(2.*rref)`、`call br_bz_rus_kav()`、`if(krref.eq.0.and.krref.eq.0)then`、同样两行、`brad=brad+brad_p`、`bvert=bvert+bvert_p`、`if(k.lt.4)go to 1`；`FCFLAGS?=-fPIC -w`。

P0a、P0b、P0c 任何一条不对就停，写出对不上的行，不改代码。

## 2. 改动

### 2.1 `cedes/dina/ptoke.py`

1. `VirtualField.__init__` 末尾加 `self.renull = True`。类 docstring 不改。
2. 加两个方法：

   ```python
       def scale(self, f: float) -> None:
           self.brad *= f
           self.bvert *= f
           self.psi = self.psi * f

       def copy(self) -> "VirtualField":
           out = VirtualField.__new__(VirtualField)
           out.__dict__ = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in self.__dict__.items()}
           return out
   ```

   `self.psi` 就是 `brad·(Z − z_ref) + bvert·R²/(2 r_ref)`（S1q 的 `test_virtual_field_nulls_gradient` 末尾已断言），所以三者一起乘 `f` 保持这个关系。
3. `picard_update` 里 `if vfield is not None:` 改成 `if vfield is not None and vfield.renull:`。`psi_ext = psi_cond if vfield is None else psi_cond + vfield.psi`、`psi_pl_next = psi_next - psi_ext` 不动：不钉时场仍然在 `psi_ext` 里，等于上游 `:2895-2902`。

`null_at_ref`、`_grad`、4 遍、`g0`、`g4`、`gb` 都不动。

### 2.2 `cedes/dina/a_dina.py` 的 `_one_equil` 和 `equil_step`

1. `_one_equil` 加关键字参数 `vfield_in=None`，放在 `switch=False` 后面。`:126` 改成：

   ```python
       if switch:
           vfield = VirtualField(em, 5.88, 0.0)
       elif vfield_in is not None:
           vfield = vfield_in.copy()
       else:
           vfield = None
   ```

   每次 attempt 都从传进来的那份复制，失败的 attempt 不污染下一次。`switch` 时的那一行注释（`:125`）保留。
2. 删掉 `:201-214` 整段（`psi = psi - vfield.psi`、重算 `boundary_geometry`、`... without the virtual field`、`swvf end`）。
3. `_one_equil` 末尾 `return I, float(Ip), psi, psi_pl, geo, n_outer, resid, vfield`。
4. `equil_step` 加 `vfield_in=None`，原样传给 `_one_equil`；接住第 8 个返回值，记作 `vfield`；`return I, float(Ip), psi, psi_pl, geo, psi_c, psi_p, n_outer, resid, vfield`。

`switch k=`、`swloc`、`swvf k=` 三种打印仍只在 `switch` 时打，格式不动。冻结（`I_hold`）、`span`、`dpsi`、`dI`、判据、`eps`、`if k >= 10 and not switch: eps *= 1.5`、`range(200 if switch else 50)`、`raise RuntimeError(...)`、两次 attempt 都不动。

### 2.3 `cedes/dina/a_dina.py` 的时间循环

1. 模块级加：

   ```python
   def _vfield_after_switch(n: int) -> tuple[float, bool]:
       # 上游 next_in=2（n_matlab_kav.f:275, 806）。ntay ≥ next2+1 时 brad、bvert 乘 0.95（:1382-1387）；
       # ntay > next2+1 时 kzref=krref=0（:1367-1370），psi_tot 仍把场加进 ψ，只是不再钉（neq0_sep_lim_32.f:2895-2902）。
       next2 = 2
       return (0.95 if n >= next2 + 1 else 1.0), n <= next2 + 1
   ```

2. `:698` `seed_prev = None` 后面加 `vf_carry = None if restart_blob is None else restart_blob.get("vfield")` 和 `n_after = 0 if restart_blob is None else int(restart_blob.get("n_after", 0))`。
3. 椭圆支（`:844` 成立）开头加：`vf_carry` 不是 None 时，`psi = psi - vf_carry.psi`，打 `swvf drop t={t + dt:.3f} n={n_after}`，`vf_carry = None`。只有 H7 不对时才会走到；上游没有对应，这里只是不让一份场跟着椭圆支的 ψ 走。
4. 自由边界支在调 `equil_step` 之前：

   ```python
                   vf_in = None
                   if vf_carry is not None and not switch:
                       n_after += 1
                       f, renull = _vfield_after_switch(n_after)
                       psi = psi - (1.0 - f) * vf_carry.psi
                       vf_carry.scale(f)
                       vf_carry.renull = renull
                       vf_in = vf_carry
   ```

   `psi` 里带着上一步的整份场，先减掉 `(1 − f)` 那一份，使进来的 ψ 和缩过的场一致（上游 `omega=1` 时 `psi_tot` 每次从 `pspl + psext + 场` 重算，CEDES 的 0.33 欠松弛和涂电流要读进来的 ψ）。
5. `equil_step(..., switch=switch, vfield_in=vf_in)` 接住第 10 个返回值 `vf_out`。`switch` 为真时 `vf_carry = vf_out`、`n_after = 0`；`vf_in` 不是 None 时 `vf_carry = vf_out`。两种情况都打一行：

   ```python
                       print(
                           f"swvf t={t + dt:.3f} n={n_after} renull={int(vf_carry.renull)} "
                           f"brad={vf_carry.brad:.6e} bvert={vf_carry.bvert:.6e} g4={vf_carry.g4:.3e} gb={vf_carry.gb:.6e}",
                           flush=True,
                       )
   ```

   不钉的步 `g4`、`gb` 是最后一次钉时的值，只抄，不判。
6. 检查点 `blob` 加 `"vfield": vf_carry`、`"n_after": int(n_after)`。

### 2.4 测试（`tests/dina/test_ip_schedule.py`）

1. `test_vfield_after_switch_schedule`：`[a_dina._vfield_after_switch(n) for n in range(1, 7)]` 等于 `[(1.0, True), (1.0, True), (0.95, True), (0.95, False), (0.95, False), (0.95, False)]`。
2. `test_virtual_field_scale_copy`：沿用 `test_virtual_field_nulls_gradient` 的网格和 ψ，`null_at_ref` 一次；`c = vf.copy()`；`vf.scale(0.95)`；断言 `vf.psi` 与 `vf.brad * ZZ + vf.bvert * RR ** 2 / (2 * 5.88)` 在 `atol=1e-10` 内相等，`c.brad` 等于缩之前的值，`c.psi is not vf.psi`，`c.renull is True`。
3. `test_picard_update_vfield_hold`：照 `test_picard_update_vfield_keeps_plasma_flux` 的 monkeypatch，`vf.renull = False`，记下 `brad`、`bvert`、`vf.psi` 的副本；调 `picard_update(..., vfield=vf)`；断言 `brad`、`bvert` 不变，`vf.psi` 逐元素不变，`out_psi - out_pl - C` 与 `vf.psi` 在同样的 `atol` 内相等。
4. `test_switch_holds_conductor_currents` 的桩：`VirtualField` 加 `renull = True` 和 `copy(self)`（返回新对象并记进 `constructed`）。加一段 `call(False)` 但传 `vfield_in=held`：断言 `picard_update` 收到的 `vfield` 都是同一个对象、不是 `held`，`held.brad` 不变。原有断言不动；`boundary_geometry` 的桩留着不用。

改后 `pytest tests/dina -q` 是 `59 passed`。有不过的就停，不跑放电。新代码和注释里不要出现含 `integ` 的字，不要出现 `I[:11] =`。

### 2.5 15MA 不受影响的理由

`vf_carry` 只有在 `switch` 为真的那一步才会变成非 None。`switch = ip_given is not None and seed_prev is not None`（`:878`），`ip_given` 只在 `ip_schedule == "upstream"` 时不是 None（`:842`）。15MA 不传 `--ip-schedule`，默认 `circuit`，所以 `vf_in` 一直是 None，`_one_equil` 里 `vfield` 一直是 None；`picard_update` 的改动在 `vfield is not None` 之下；删掉的 `:201-214` 也在 `if vfield is not None:` 之下。检查点多两个键（`None`、`0`），不进 history。§3.1 用 md5 核。

## 3. 回归和短跑

OpenBLAS、MKL、NUMEXPR、VECLIB、OMP 照前几片限制为 1 个线程。

### 3.1 15MA

```bash
python -m cedes.dina --scenario $DINA_ROOT/machines/iter/15MA_40ka --end 11.5 --out runs/s0_15_vfr --checkpoint 4.0 10.40 11.20 | tee runs/s0_15_vfr.log
python tools/csv_diff.py runs/s0_15_seed/history.csv runs/s0_15_vfr/history.csv --key t_s --exact --strict-columns
md5sum runs/s0_15_seed/history.csv runs/s0_15_vfr/history.csv
grep -c '^switch\|^swloc\|^swvf\|^seed' runs/s0_15_vfr.log
```

- **H1**：同 S1q H1。`csv_diff` 退出码 0，2551 行，135 列，每列最大绝对差 0；两份 md5 都是 `8cc7c2482366783476a9fc72c319ff50`；`summary.json` 的 `zhib_final` 0.45、`stopped` 是 `completed`、`flux_resid_max` 与 `runs/s0_15_seed/summary.json` 相同；`grep -c` 是 0。不成立就停，把 §2 整段退回，写出第一处有差的行和列，不跑 ohmic。

### 3.2 ohmic：从 0 跑到 1.30 s

```bash
python -m cedes.dina --end 1.30 --ptoke0-eu 1.60 --ip-schedule upstream --out runs/s1r_vf130 --checkpoint 1.21 1.30 | tee runs/s1r_vf130.log
diff <(head -n 601 runs/s1q_vf130/history.csv) <(head -n 601 runs/s1r_vf130/history.csv); echo "pre_switch_diff $?"
diff <(grep '^switch\|^swloc\|^swvf k=\|^seed' runs/s1q_vf130.log) <(grep '^switch\|^swloc\|^swvf k=\|^seed' runs/s1r_vf130.log); echo "switch_log_diff $?"
grep -c '^swvf end' runs/s1r_vf130.log
grep -c '^swvf drop' runs/s1r_vf130.log
grep '^swvf t=' runs/s1r_vf130.log
grep '^swvf t=' runs/s1r_vf130.log | awk '{for(i=2;i<=NF;i++){split($i,a,"="); v[a[1]]=a[2]} n=v["n"]+0; b=v["brad"]+0; z=v["bvert"]+0; if (v["renull"]=="1" && n>0) {r=v["g4"]/v["gb"]; if(r>rm)rm=r; if(gm==""||v["gb"]+0<gm)gm=v["gb"]+0; nn++} if (v["renull"]=="0") {d1=b/pb-0.95; d2=z/pz-0.95; if(d1<0)d1=-d1; if(d2<0)d2=-d2; if(d1>dm)dm=d1; if(d2>dm)dm=d2; nh++} pb=b; pz=z; rows++} END {print "rows", rows, "renull_rows", nn+0, "g4_over_gb_max", rm+0, "gb_min", gm, "hold_rows", nh+0, "decay_err_max", dm+0}'
grep -n '^stopped' runs/s1r_vf130.log
tail -n 2 runs/s1r_vf130.log
python - <<'EOF'
import csv
rows = list(csv.DictReader(open("runs/s1r_vf130/history.csv")))
for r in rows:
    if float(r["t_s"]) > 1.199:
        print(r["t_s"], r["Ip_A"], r["a_m"], r["Rmin_m"], r["Rmax_m"], r["Z_m"], r["z_cur"], r["kappa"], r["eq_mode"], r["confined"])
EOF
```

不加 attempt、不加次数、不捕获异常。`runs/s1q_vf130*` 不在就跳过带它的两条 `diff` 并写明。

- **H2（切换以前和切换那一步不变）**：`pre_switch_diff 0`，`switch_log_diff 0`（`^switch`、`^swloc`、`^swvf k=`、`^seed` 逐字节和 S1q 相同，收下行仍是 `switch k=85 dpsi=9.394e-06 dI=0.000e+00 eps=1.0e-05`）。`swvf end` 计数是 0。不成立就停，退回 §2。
- **H3（1.200 s 那一行带着场）**：`1.2000000000000002` 那一行 `eq_mode` 是 `free`，`a_m` 在 `[1.5955, 1.5965)`（`swvf end` 箭头左边的 `a=1.596`），`|Z_m| < 5e-5`（箭头左边的 `Zaxis=-0.0000`）。不成立就停，写出那一行，退回 §2。
- **H4（钉的那几步）**：第一行是 `swvf t=1.200 n=0 renull=1`，数值和 `swvf k=85` 的 `brad`、`bvert`、`g4`、`gb` 相同。`n=1`、`2`、`3` 三行 `renull=1`，`t` 依次是 1.202、1.204、1.206。awk 只取这 3 行：`renull_rows 3`，`g4_over_gb_max ≤ 1e-8`，`gb_min ≥ 1e-6`。
- **H5（不钉的那几步）**：`n ≥ 4` 每行 `renull=0`，`hold_rows` 是 47（1.208–1.300 s），`decay_err_max ≤ 2e-6`（逐行比值是 0.95；两个数各打 7 位有效数字，比值的舍入最多约 1e-6）。`swvf t=` 共 51 行（`rows 51`）。
- **H6（不收未收敛的步）**：没有 `stopped:` 行，日志倒数第二行以 `break 1.30s` 开头，最后一行以 `wrote runs/s1r_vf130  t=1.30s` 开头。停在 `equilibrium outer iteration did not converge`、`free-boundary equilibrium left the vessel`、`no plasma current on the previous surfaces`、`non-finite circuit state` 之一，原样记下，按 §4 的 C 写，不处理。
- **H7（主判据：收缩停了）**：1.200–1.300 s 每一行 `eq_mode` 都是 `free`，`a_m > 0.55`；`swvf drop` 计数是 0。只要有一行 `a_m ≤ 0.55` 或 `ellipse`，H7 不对。
- **H8（只记，不判）**：上面 python 打出的每一行原样抄；1.30 s 的 `Ip_A` 和参考 0.209 MA 并排写，不判。`Z_m`、`z_cur` 在 1.21 s 的值和 S1q 的 0.197 m、0.194 m 并排写，不判。不判 G2/F3/F4，不往 1.30 s 以后跑。

## 4. 结局

按哪一种写，就照哪一种写进说明。

- **A：H1–H7 都对。** 1.200 s 以后保留并按上游衰减虚拟场，收缩停了，没有回椭圆支。记：§3.2 的全部打印，H8 那几列，两个检查点的路径。改动留在分支上。
- **B：H1–H6 对，H7 不对。** 这一处不是收缩的全部原因。记：第一行 `a_m ≤ 0.55` 的 `t_s` 和那一行，1.206 s、1.210 s、1.216 s 三行和 S1q 的同一时刻并排（`a_m`、`Rmin_m`、`Rmax_m`、`Z_m`、`Ip_A`）。改动退回。下一片要读的是 §0.6 里没读的 `tpl_cal`（`ndop1_new2_400.f:298`）和 `ppx_pffx`、`ppx_pffx_corr2`，不挑已经关着的约束。
- **C：停在 `RuntimeError`。** 记：那一行原样，停在哪一步、第几次 attempt，之前最后三行 `swvf t=` 和 history 最后一行。改动退回，不重跑。
- **D：H2–H5 有一条不对。** 实现和 §2 不符。§2 整段退回，写出不过的那几行原样，不再加改动。

## 5. 说明新一节

`docs/iter-dina-py-75ma-ohmic-s1/说明.md` 末尾追加「1.200 s 切换以后保留虚拟均匀场，按上游 ntay 钉三步再衰减（S1r）」。原有各节不删不改。依次是：

1. 结论一句，按 §4 的 A、B、C 或 D。
2. §0.2、§0.3 的上游行号和那张 `ntay` 表，§0.5 的方向论证，原样写。
3. §1 的全部打印和 P0a、P0b、P0c 的判定。
4. §2 的 diff（`git diff 958f767 -- cedes tests`），`pytest` 改前改后两行。
5. §3.1、§3.2 的全部打印，H1–H8 逐条判定。
6. §4 那一支的记录项。
7. §0.6 原样，不加新推断。

## 6. 完成的定义

- P0a、P0b、P0c 都对，或在第一条不对处停下并写明。
- `cedes/dina/ptoke.py`、`cedes/dina/a_dina.py`、`tests/dina/test_ip_schedule.py` 相对 `958f767` 的改动就是 §2 那几处；`cedes/` 其它文件、`tools/` 没有改动。`pytest tests/dina -q` 是 `59 passed`。
- H1 对；A、B、C、D 恰好一个成立。
- A 时提交 `cedes/dina/ptoke.py`、`cedes/dina/a_dina.py`、`tests/dina/test_ip_schedule.py`、`docs/iter-dina-py-75ma-ohmic-s1/说明.md` 到 `cursor/iter-dina-py-338e`；B、C、D 时只提交说明。作者 `cursor-agent <cursor-agent@local>`。不提交 `runs/`，不开 PR，不合并。

## 7. 不在这一片做

- 去掉或放宽冻结，在切换以外的步里冻结导体；换参考点（仍是 5.88 m、0），按 `Raxis` 调参考点或网格；在 `k=0` 铺电流之前先钉。
- 在第 200 次收下，放回 ×1.5，改 `eps`、`eps2` 的翻倍规则，加次数或 attempt，换初值。
- 改 Picard 混合 0.5 或 0.33 欠松弛（含改成上游的 `omega=1`），圆盘改均匀电流，把 `dpsi` 改成混合前的残差，加 `e_sep`。
- 加上游第二个 `ptoke1` 循环和它前面的 p′、FF′ 重算。
- 改椭圆支的 `t + dt < 1.2`、`0.55`、`1.5`、`found.a > 0.3`，加锁存。
- 改 `_upstream_tpl_A`、`step_with_plasma`、`tpl_cal` 的对应物，改电流分布的涂法。
- 修 `t_s` 的打印格式。
- 为了 `resid`/`flux_resid_max` 改任何东西，放宽任何别的门槛，重调任何参数。
- 1.30 s 以后，`equil2`/`equil3`，4–10 s，判 G2/F3/F4，重画图，给 history 加列，C++/Fortran，libdina。

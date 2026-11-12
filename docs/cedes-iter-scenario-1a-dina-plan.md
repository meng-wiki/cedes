---
cursor:
  subagentId: "bc-6ed2fbbb-725c-58b2-afaf-aa794a050311"
---

# Scenario_1a：1.200 s 第一次自由边界那一步按 DINA 加虚拟场 `brad`/`bvert`（scr 路径，0–1.30 s）

依据：`docs/cedes-iter-scenario-1a-sread-plan.md` 第 6 节读法表；`docs/cedes-iter-scenario-1a-sread-record.md`（`meng-wiki/cedes` 分支 `cursor/iter-scenario-1a-sread-343e`，提交 `622eaf60db0c8b829330e96bc32adf66975952ef`）。上游对照树：nkuai 上新克隆的只读树 `/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow`，分支 `standalone-workflow`，HEAD `ce65c8485f13950c39109fe85b46673c328c2808`。算法对照只以这棵树为准；本文不用公开 `91f28d3` 的行号，也不用别的 fork 或 nkuai 上另外两个已有检出的行号。写本文的云端读不到 nkuai，所以下文只给文件名和要找的语句原文，**行号由实施者在这棵树上只读查出、写进记录**（第 2 节 P0u）。同一棵树里的 `docs/archive/development_progress.md` 和 `docs/archive/long_resume_3500ms_analysis.md` 是这棵树自己记的开发进度和 3500 ms 续跑分析，实施前先读这两份，P0u 里逐条对照（第 2 节）。

本文只是方案：不改求解器，不跑放电，不开 PR。Meng 的规则：失败若来自算法与 DINA 不同，就把 CEDES 改成 DINA 的做法。目标仍是 Scenario_1a 电流驱动跑到 66 s；这一份是其中一片，只到 1.30 s。

## 0. 结论

- 上一轮：1.200 s 沿 `z = z_c`，限制器内（4.11–8.35 m）没有 `|B_Z,tot| = B_v,req` 的点。5.88 m 比值 0.536652182，`r_c = 6.155402655 m` 处 0.537439198（`B_Z,tot = −3.622099700e-03 T`），最大 0.539363875 在 6.82 m。轨迹 md5 仍是 `7cd92bab081d5897d657acf3bddd0091`。
- 落在读法表这一行：**`chord` 全段 `ratio_max < 0.95`（无 `R_eq`）**。读法：限制器内没有可用的径向平衡，在 `z = z_c` 上任何位置外场都不够拉。
- 这一行指的那一步，是 **1.200 s 第一次自由边界求解时，径向平衡只靠导体外场**。对照 DINA 的同一步：**DINA 在这一步不要求外场够拉。它加一份虚拟场 `brad·(Z − zref) + bvert·R²/(2·rref)`，在 `(rref, zref) = (5.88 m, 0)` 把 ∇ψ 钉到 0，把等离子体托在那里；场留在 ψ 里，之后再钉三步，从第三步起每步 ×0.95。** CEDES 的 scr 路径在这一步没有这份场（`switch` 恒为 False），所以这是算法差别，不是打印能解决的问题。
- **这一片唯一的改动：scr 路径在 1.200 s 采用 DINA 的虚拟场，并按 DINA 的 `ntay` 规则保留、再钉、衰减。** 新开关 `--scr-vfield`，默认关。只改 Python。只跑 0–1.30 s。
- 关掉开关时：15MA `history.csv` md5 必须仍是 `8cc7c2482366783476a9fc72c319ff50`；1a 上一轮命令 md5 必须仍是 `7cd92bab081d5897d657acf3bddd0091`。
- 不降 `Ip`（击穿末端仍 73 800 A）；线圈仍取 `scr_data.dat`；`--ptoke0-eu 1.60`；不改 Fortran。

## 1. 为什么是这一处，不是表里那两个打印

那一行的“下一份方向”给了两个条件，上一轮两个都成立（`|BZves/BZact| = 0.880 > 0.8`；方括号里 `β_p` 占 0.562）。按 Meng 的规则，先把这一步对照 DINA，再决定是打印还是改算法。三处逐一对照：

### 1.1 这一步本身（第一次自由边界）：算法不同 → 本片改

**DINA（对照树 `ce65c84`；语句原文如下，行号实施时在对照树上查）：**

- `src/scenario/n_matlab_kav.f` 切换入口写 `rref=rmag`、`zref=zmag`；`rmag` 来自 `read_data_c` 里的 `r0=588.d0`、`z0=0.d0`，经 `um=r0`、`rmag=um`，所以参考点是 (5.88 m, 0)。同一处 `kzref=1`、`krref=1`，`eu=160.d0`（与 1a 的 `--ptoke0-eu 1.60` 相同）。`t_end=1.2d3`、`next_in=2`、`next2=next_in` 写死在代码里，与场景无关。
- 切换循环 `call ptoke1()` / `if(it1.ne.0.and.niter.lt.200)go to 1`，循环里不调 `gen`；切换结束 `ntay=0`；`src/scenario/a_dina.f` 每步 `equil` 返回后 `ntay=ntay+1`。
- `src/scenario/neq0_sep_lim_32.f` 的 `psi_tot`：`if(kzref.eq.1.and.krref.eq.1)then` 分支把 `brad*(y(j)-zref)+bvert*x(i)*x(i)/(2.*rref)` 加进 ψ，再 `call br_bz_rus_kav()`；`br_bz_rus_kav` 里 `brad=brad+brad_p`、`bvert=bvert+bvert_p`、`if(k.lt.4)go to 1`，四遍，在已有值上累加。`if(krref.eq.0.and.krref.eq.0)then` 分支仍把整份场加进 ψ，只是不再钉。
- 切换以后每步（`2323 continue` 之后）：`if(ntay.gt.next2+1.and.i_con.ne.3)then` 置 `kzref=0`、`krref=0`；`if(ntay.ge.next2+1)then` 里 `brad=brad*0.95d0`、`bvert=bvert*0.95d0`；`brad=0.d0`、`bvert=0.d0` 那几行是注释。

以上内容写本文时在公开 `release/3.4` 上读过，只作检索线索；以对照树为准。对照树里有任何一条不同（语句不在、分支条件不同、`next_in` 不是 2、系数不是 0.95、参考点不是 588/0），就停，把对照树的原文写进记录，按对照树重写第 3 节，不按本文实施。

按 `next2 = 2`，1a 的时刻表：

| 时刻 | `ntay` | 进 `ptoke1` 前 | `ptoke1` 里 |
|---|---|---|---|
| 1.200 s（切换） | — | 场从 0 起 | 加场，钉 4 遍，循环到收敛 |
| 1.202 s | 1 | 不变 | 加场，再钉 |
| 1.204 s | 2 | 不变 | 加场，再钉 |
| 1.206 s | 3 | ×0.95 | 加场，再钉 |
| 1.208 s 起 | ≥ 4 | ×0.95，`kzref=krref=0` | 加整份场，不钉 |

1.30 s 是 `ntay = 50`，场是 1.206 s 钉完那份乘 `0.95^47 ≈ 0.090`。

**CEDES（`622eaf6`）：**

- `cedes/dina/a_dina.py:1013` `switch = ip_given is not None and seed_prev is not None`；`seed_prev` 只在 `:993-994` `ip_schedule == "upstream"` 时写。scr 路径要求 `ip_schedule == "circuit"`（`:515-516`），所以 `switch` 恒为 False。
- 于是 `:139` `vfield = VirtualField(em, 5.88, 0.0) if switch else None` 恒为 None。1.200 s 那一步只靠 `psi_conductors(em, I)` 和等离子体自己的场求平衡。上一轮的数说明这份外场在限制器内任何 R 都只有所需的 0.49–0.54。
- upstream 路径虽有 `switch`，但 `:232-245` 在切换那一步收下后整份减掉场（`psi = psi - vfield.psi`），1.202 s 以后不再有。这也和 DINA 不同（ohmic 的 S1r 方案已记过）。本片**不动** upstream 路径，只在新开关下按 DINA 保留。

这就是 sread 那一行“外场不够拉”在 DINA 里不会成为失败的原因：DINA 在这一步用虚拟场补上缺的那部分，再分几步交给线圈。

### 1.2 第一个条件（真空室电流来源）：算法相同 → 不需要打印

- DINA `src/scenario/gen.f`：矩阵组装 `a(i,i)=a(i,i)+tay*rcam(i)*1.e5`（真空室）、`a(k+ncam,k+ncam)=...+tay*pfres(i)*1.e5`（线圈）、`call obrm_8(a,a_1,d,mu,n_gen)` 求逆；`subroutine gen()` 里 `fu(i)=fu(i)+a_gen(i,j)*t_gen0(j)`、`fu(i)=fu(i)-beta*(psp_gen(i)-psp_gen0(i))`、`t_gen(i)=t_gen(i)+a1_gen(i,k)*fu(k)`。这是隐式 Euler 的磁通守恒式。行号在对照树上查。
- CEDES `cedes/dina/circuit.py` `step_conductors_prescribed`（`:97-125`）、`step_prescribed_coils_ip`（`:182-216`）：被动行 `(M_pp + dt·R_p)·I_new = 上一步磁通 − M_pa·I_act − M_p·Ip`，同一个式子。
- 两边差在线圈电流从哪里来：DINA 由电压加 KMC 驱动，CEDES scr 取 `scr_data.dat`。这是 Meng 定死的，不在本片改。所以真空室这一支没有可改的算法差别；只打印它的来源，不会改变 1.200 s 的判读。

### 1.3 第二个条件（`p_avg` 来源）：有差别，但不是这一步失败的原因 → 记下，不并入本片

- DINA 的电流密度里有压强项：`neq0_sep_lim_32.f` 的 `f_pp=-PPRIME*r/rS0`、`f_pff=-0.5d0*FPRIME*rS0/r`。CEDES 的 `picard_update` 只按 `j(ρ)` 涂到磁面上（`cedes/dina/ptoke.py:378-397` `_paint`），`β_p` 不进 CEDES 的平衡。所以 `B_v,req` 公式里的 `β_p = 3.217` 只是公式里的数，打印 `ne`、`Te`、`ni`、`Ti` 的体平均解释不了 CEDES 自己的径向力。
- 加上压强项会把电流往外侧挪，向外的力更大，不会让限制器内出现 `R_eq`。DINA 能过这一步靠的是 1.1 的虚拟场，不是压强项。所以压强项留给后面的片，本片不碰（见第 8 节）。

## 2. 起点与只读核对（P0）

- 方案分支：`cursor/iter-scenario-1a-dina-0311`，从 `622eaf60db0c8b829330e96bc32adf66975952ef` 拉出，只多这一份文档。实现分支从本方案提交拉出；`git merge-base --is-ancestor 622eaf6 HEAD` 退出码 0；`git diff --stat 622eaf6 HEAD -- cedes tests tools` 为空。
- 改前 md5：`cedes/dina/a_dina.py` `19bcf9746bfa3b83bce44244bb8eeab6`，`cedes/dina/ptoke.py` `2ac88153e063288f17965fa0f8304e4b`，`cedes/dina/bdiag.py` `5c1ec64782332ff4a02c92c148897a60`，`cedes/dina/circuit.py` `2980083556813e3609b5862b998c9e90`，`cedes/dina/transport.py` `ceb85ddd65926297bccdbd11c2af58a8`，`cedes/dina/machine.py` `8c52c302caf4e101488f0475a0ed8a4d`，`tests/dina/test_ip_schedule.py` `6add7a0d7142e95e6b65a5462d378be1`，`tests/dina/test_coil_drive_scr.py` `b3d641bc53a1a66e0da9d1cf1096fc62`，`tests/dina/test_bdiag.py` `b3ea2cd09ad7a3746fb8e715ded19f71`。对不上就停。
- `runs/scen1a_root/manifest.json` md5 `7a15e484203ea24d15ac3a68ebb60231`；`runs/s1a_scr130_sread/history.csv` md5 `7cd92bab081d5897d657acf3bddd0091`；`runs/s1a_scr130_bp/history.csv` md5 `7183e0ee72ecb35e7423d22a3c7e9fef`。`runs/s1a_scr130_sread.log` 必须在；上一份记录没有它的 md5，**改代码之前**先算出来写进记录。不在就停，不重新生成。
- **P0u 上游核对（在 nkuai 上只读，不 checkout、不 fetch、不改任何文件）：**

```bash
D=/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow
git -C $D rev-parse --abbrev-ref HEAD   # standalone-workflow
git -C $D rev-parse HEAD                # ce65c8485f13950c39109fe85b46673c328c2808
git -C $D status --porcelain            # 照实记下；有输出就把它写进记录，按工作区内容读
S=$D/src/scenario
grep -n 'rref=rmag\|zref=zmag\|r0=588\|z0=0.d0\|kzref=1\|krref=1\|eu=160\|t_end=1.2d3\|next_in=\|next2=next_in\|niter.lt.200\|ntay.gt.next2+1\|ntay.ge.next2+1\|brad=brad\*0.95\|bvert=bvert\*0.95\|um=r0\|rmag=um\|2323' $S/n_matlab_kav.f
grep -n 'ntay=ntay+1\|tt.le.tt_kavin' $S/a_dina.f
grep -n 'kzref.eq.1.and.krref.eq.1\|krref.eq.0.and.krref.eq.0\|bvert\*x(i)\*x(i)\|call br_bz_rus_kav\|subroutine br_bz_rus_kav\|brad=brad+brad_p\|bvert=bvert+bvert_p\|k.lt.4)go to 1\|f_pp=-PPRIME\|f_pff=-0.5d0' $S/neq0_sep_lim_32.f
grep -n 'tay\*rcam\|tay\*pfres\|obrm_8\|a1_gen(i,k)\*fu(k)\|psp_gen(i)-psp_gen0(i)' $S/gen.f
grep -n -i 'virtual\|brad\|bvert\|kzref\|krref\|1200\|1\.2 s\|switch\|ptoke1\|scr_data\|Scenario_1a' $D/docs/archive/development_progress.md $D/docs/archive/long_resume_3500ms_analysis.md
```

  判定：分支和 HEAD 必须如上，不对就停。`grep` 打出的每一条语句都要与第 1 节引的原文一致（行首空白不计），把行号抄进记录，此后记录和代码注释里的上游行号一律用这棵树的。有一条找不到或不同，就停，按第 1.1 节末尾的规则处理。两份 `docs/archive/*.md` 原样摘出命中的段落；若其中写明 standalone-workflow 分支改过切换、虚拟场、`next2` 或 0.95 衰减，或写明 1a/`scr_data` 下的交接做法与上面不同，以那份文档和对照树源码为准，停下改写第 3 节，不按本文实施。
- nkuai 上另外两个已有检出（例如 `DINA_ROOT` 指的 `/home/nkuai/data/workarea/DINA-IMAS-iter`）不 checkout、不切分支、不拉取；`DINA_ROOT` 只按原样读 15MA 场景文件做回归。
- `DINA_ROOT` 不动，HEAD 照实记录（上一轮是 `d68cd639a023b72ace304207c086747aa0fe6711`）。

## 3. 代码改动（只改 Python）

### 3.1 `cedes/dina/ptoke.py`

1. `VirtualField.__init__` 末尾加 `self.renull = True`。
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

3. `picard_update`（`:506`）`if vfield is not None:` 改成 `if vfield is not None and vfield.renull:`。`psi_ext = psi_cond + vfield.psi` 不动：不钉的步场仍在 `psi_ext` 里，对应 `neq0_sep_lim_32.f` 的 `if(krref.eq.0.and.krref.eq.0)then` 分支。`renull` 默认 True，upstream 路径行为不变。

### 3.2 `cedes/dina/a_dina.py`：`_one_equil`、`equil_step`

1. `_one_equil` 加关键字参数 `keep_vf=False, vfield_in=None`（放在 `I_act=None` 后面）。`:139` 改成：

```python
    if switch:
        vfield = VirtualField(em, 5.88, 0.0)
    elif vfield_in is not None:
        vfield = vfield_in.copy()
    else:
        vfield = None
```

   每次 attempt 从传进来的那份复制，失败的 attempt 不污染下一次。`:138` 的注释保留。
2. `:232` `if vfield is not None:` 改成 `if vfield is not None and not keep_vf:`。块内一行不动，所以 upstream 路径（`keep_vf=False`）仍然减场、仍打 `swvf end`。
3. `_one_equil` 返回值末尾加 `vfield`（8 个）。`equil_step` 加 `keep_vf=False, vfield_in=None`，原样传下去，`:273` 接住第 8 个值，返回值末尾加 `vfield`（10 个）。
4. `range(200 if switch else 50)`、`I_hold`、`eps`、`if k >= 10 and not switch: eps *= 1.5`、`switch k=`/`swloc`/`swvf k=` 三种打印、两次 attempt，都不动。它们是已按 DINA 切换循环（`n_matlab_kav.f` 里 `call ptoke1()` / `niter.lt.200` 那一段，循环里不调 `gen`、最多 200 次、`eps2 = 1e-5`）写好的同一段代码，scr 路径在开关下走进来，不是另外的改动。

### 3.3 `cedes/dina/a_dina.py`：时间循环与开关

1. 模块级加：

```python
def _vfield_after_switch(n: int) -> tuple[float, bool]:
    # 上游 next_in=2、next2=next_in（n_matlab_kav.f:<P0u 查出的行号>）。ntay ≥ next2+1 时 brad、bvert 乘 0.95（:<P0u 查出的行号>）；
    # ntay > next2+1 时 kzref=krref=0（:<P0u 查出的行号>），psi_tot 仍把场加进 ψ，只是不再钉（neq0_sep_lim_32.f:<P0u 查出的行号>）。
    next2 = 2
    return (0.95 if n >= next2 + 1 else 1.0), n <= next2 + 1
```

2. `run(...)` 加参数 `scr_vfield: bool = False`。参数检查（与 `:523-531` 同处）：`scr_vfield` 而 `coil_drive != "scr"` → `ValueError("--scr-vfield requires --coil-drive scr")`；`scr_vfield` 而 `not scr_breakdown_ip` → `ValueError("--scr-vfield requires --scr-breakdown-ip")`（切换要 1.198 s 和 1.200 s 都有给定 `Ip`）。
3. `:993` 的条件 `ip_given is not None and t + dt < 1.2 and ip_schedule == "upstream"` 改成 `... and (ip_schedule == "upstream" or scr_vfield)`。`seed_prev`、`_upstream_seed`、`seed` 打印都不改；开关下 1.200 s 那一步 `switch` 自然为 True。
4. `:810` `seed_prev = None` 后加 `vf_carry = None`、`n_after = 0`（scr 不许 `--restart`、`--checkpoint`，不进检查点）。
5. 椭圆支（`:963` 成立）开头：`vf_carry` 不是 None 时，`psi = psi - vf_carry.psi`，打 `swvf drop t={t + dt:.3f} n={n_after}`，`vf_carry = None`。上游切换后不再回 `ptoke0`，这一句没有上游对应，只在 CEDES 自己的椭圆回退被触发时才走到，作为判读量记下。
6. 自由边界支，在 `equil_step` 之前：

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

   进来的 ψ 带着上一步的整份场，先减掉 `(1 − f)` 那一份，使它与缩过的场一致（CEDES 的 0.33 欠松弛和涂电流要读进来的 ψ）。
7. `equil_step(..., switch=switch, I_act=I_act, keep_vf=scr_vfield, vfield_in=vf_in)`，接住第 10 个值 `vf_out`。`scr_vfield and switch` 时 `vf_carry = vf_out`、`n_after = 0`；`vf_in is not None` 时 `vf_carry = vf_out`。两种情况都打：

```python
                    print(
                        f"swvf t={t + dt:.3f} n={n_after} renull={int(vf_carry.renull)} "
                        f"brad={vf_carry.brad:.6e} bvert={vf_carry.bvert:.6e} g4={vf_carry.g4:.3e} gb={vf_carry.gb:.6e}",
                        flush=True,
                    )
```

8. `:1031` `bd_line(..., None, eq_mode)` 改成 `bd_line(..., vf_carry if scr_vfield else None, eq_mode)`。开关关时参数仍是 None，`bd` 行逐字节不变；开关开时 `Bz_vf`、`BR_vf` 是虚拟场在 (5.88, 0) 的值。
9. `main`：`p.add_argument("--scr-vfield", action="store_true")`，传 `scr_vfield=args.scr_vfield`。
10. 不加 `history` 列，不改 `summary.json` 的键。`ext_lines`、`sread_lines`、`bp_line` 照旧（只用导体电流，不含虚拟场）。

开关关时：`seed_prev` 在 scr 下仍不写，`vf_carry` 恒为 None，`keep_vf=False`，`bd_line` 参数仍是 None，所以 15MA、ohmic、1a 旧命令的每一步都走原来的代码。

### 3.4 测试（新文件 `tests/dina/test_scr_vfield.py`，不需要 `DINA_ROOT`）

1. `test_vfield_after_switch_schedule`：`[_vfield_after_switch(n) for n in range(1, 7)]` 等于 `[(1.0, True), (1.0, True), (0.95, True), (0.95, False), (0.95, False), (0.95, False)]`。
2. `test_virtual_field_scale_copy`：用 `test_virtual_field_nulls_gradient` 的网格和 ψ，`null_at_ref` 一次，`c = vf.copy()`，`vf.scale(0.95)`；`vf.psi` 与 `vf.brad*ZZ + vf.bvert*RR**2/(2*5.88)` 在 `atol=1e-10` 内相等；`c.brad` 是缩之前的值；`c.psi is not vf.psi`；`c.renull is True`。
3. `test_picard_update_vfield_hold`：照 `test_picard_update_vfield_keeps_plasma_flux` 的 monkeypatch，`vf.renull = False`；调 `picard_update(..., vfield=vf)` 后 `brad`、`bvert`、`vf.psi` 逐元素不变，`psi_next_out − psi_pl_out − C` 与 `vf.psi` 在 `atol=1e-10` 内相等。
4. `test_one_equil_keep_vf`：照 `test_switch_holds_conductor_currents` 的桩（桩 `VirtualField` 加 `renull = True`、`copy()`），`switch=True, keep_vf=True`：返回第 8 个值就是构造出的那个对象，没有走减场块（桩 `boundary_geometry` 计数为 0）；`switch=False, vfield_in=held`：`picard_update` 收到的 `vfield` 都是同一个对象且不是 `held`，`held.brad` 不变。
5. `test_scr_vfield_requires_scr_and_breakdown_ip`：`run(coil_drive="kmc", scr_vfield=True, ...)` 和 `run(coil_drive="scr", scr_breakdown_ip=False, scr_vfield=True, ...)` 都抛 `ValueError`（写法同 `test_scr_rejects_each_forbidden_flag`）。
6. `test_main_parses_scr_vfield`：monkeypatch `run`，`main([... "--scr-vfield"])` 传进 `scr_vfield=True`；不带时是 False。

`pytest tests/dina -q` 跑两次（不设 `DINA_ROOT`、设上）。上一轮是 81 passed 12 skipped 和 93 passed；这次应各多 6 个 passed。数目不同照实写，前提是旧测试全过、没有新的失败。

## 4. 回归与运行（只到 1.30 s）

线程环境照上一轮，所有运行在同一个 shell。

- **R1 15MA（开关关）：** `python -m cedes.dina --scenario $DINA_ROOT/machines/iter/15MA_40ka --end 11.5 --out runs/s0_15_dina --checkpoint 4.0 10.40 11.20`。`history.csv` md5 必须是 `8cc7c2482366783476a9fc72c319ff50`；日志没有 `swvf`、`seed` 行。
- **R2（开关关，上上轮路径）：** 不带 `--scr-breakdown-ip-end-A`，其余同下面 R3，输出 `runs/s1a_scr130_bp_r5`。`history.csv` md5 必须是 `7183e0ee72ecb35e7423d22a3c7e9fef`。
- **R3（开关关，上一轮命令）：** 与上一轮逐字相同，输出 `runs/s1a_scr130_sread_r2`。`history.csv` md5 必须是 `7cd92bab081d5897d657acf3bddd0091`；日志去掉最后一行 `wrote` 后与 `runs/s1a_scr130_sread.log` 逐字节相同。
- **运行（开关开）：**

```
python -m cedes.dina --scenario runs/scen1a_root --coil-drive scr --ptoke0-eu 1.60 \
  --scr-breakdown-ip --scr-breakdown-ip-end-A 73800 --bnd-motion --scr-vfield --end 1.30 \
  --out runs/s1a_scr130_vf 2>&1 | tee runs/s1a_scr130_vf.log
```

R1–R3 有一项不过：实现出错，`git revert`，记下第一个不同的列和时刻，不跑开关开的运行。

### 实现核对（I，只对开关开的运行）

- **I0 切换之前不变：** `diff <(head -n 601 runs/s1a_scr130_sread/history.csv) <(head -n 601 runs/s1a_scr130_vf/history.csv)` 退出码 0（表头加 0–1.198 s 的 600 行）。
- **I1 切换：** 恰好一行 `^seed 1.200s`，不是 `seed 1.200s  none`；`^switch k=` 至少一行，最后一行 `k < 200` 且 `dpsi`、`dI` 都 `< 1e-5`；`swvf end` 为 0 行（开关下不减场）。
- **I2 钉与衰减：** `^swvf t=` 的 `n` 从 0 起逐行加 1，`t` 每行加 0.002 s。`n = 0…3` 每行 `renull=1`，`g4/gb ≤ 1e-8`，`gb ≥ 1e-6`；`n ≥ 4` 每行 `renull=0`，`brad`、`bvert` 与上一行之比和 0.95 的差 ≤ 2e-6。跑到 1.30 s 且没有回椭圆支时共 51 行。
- **I3 椭圆回退：** 有 `swvf drop` 时恰好 1 行，之后没有 `swvf t=` 行；没有时为 0 行。
- **I4 bd 行：** 1.200–1.300 s 的 `^bd t=` 行，`vf_carry` 存在的步 `vf=1`；`Bz_act`、`Bz_ves` 在 1.200 s 与上一轮 `bd t=1.200` 的同名值相同（切换之前导体电流不变）。
- 不加 attempt，不加次数，不捕获异常。停在 `RuntimeError` 时原样记下，不算实现出错（见第 6 节）。

I0–I4 有一项不过：实现与第 3 节不符，`git revert`，不判物理。

A0–A4 照 `docs/cedes-iter-scenario-1a-plan.md` 的定义原样判。A3 在 1.20 s 按构造不过（73 800 A 对参考 1.0e5 A，相对差 0.262），照实写，不放宽，不因此改 `Ip`。

## 5. 要记的量

- `seed`、全部 `switch k=`/`swloc`/`swvf k=`、全部 `swvf t=`、`swvf drop` 行原样。
- 1.200 s `swvf t=` 的 `brad`、`bvert`；`bd t=1.200` 的 `Bz_vf`、`BR_vf`，与上一轮 `r_c` 处缺的 `B_v,req − |B_Z,tot| = 3.117e-03 T` 并列（只并列，不判，因为虚拟场钉的是梯度，不是力平衡）。
- 1.198–1.300 s 每一行：`t_s, eq_mode, Ip_A, a_m, Rmin_m, Rmax_m, Z_m, z_cur, kappa, lim_R, confined`。
- 第一次 `a_m ≤ 0.55`、第一次 `Rmax_m ≥ lim_R − 0.01`、第一次 `|z_cur| ≥ 0.3` 的时刻（没有就写没有），以及那一刻的 `n`、`renull`。
- 1.30 s 的 `Ip_A` 与参考 `2.090909e5` A 并列，不判。

## 6. 下一份方案怎么用这些数（现在写定）

本片的改动是 DINA 的做法，结果怎样都不因结果退回（I0–I4 不过除外）。几行可同时成立，全部照实写。

| 结果 | 读法 | 下一份方案的方向 |
|---|---|---|
| R1–R3 或 I0–I4 不过 | 实现出错 | 退回，查实现，不判物理 |
| 停在 `RuntimeError`（如 `equilibrium outer iteration did not converge`） | 加了场以后该步的外迭代收不住 | 只打印那一步各次外迭代的 `dpsi`、`dI`、`Raxis`、`Zaxis`，与 DINA 同一循环的判据（`niter.lt.200`）对照，不加次数 |
| 1.200–1.300 s 全是 `free`、`a_m > 0.55`，A4 过 | DINA 的虚拟场加上 `scr_data` 线圈能托到 1.30 s | A3 的构造性不过交 Meng 决定，不自行放宽；Meng 同意后，下一片照 1a 方案的 B 跑 0–3.60 s，不再加改动 |
| 1.200–1.206 s（`renull=1`）里已贴限制器或 `|z_cur| ≥ 0.3` | 钉住时仍然失败，场没有把轴托住 | 只打印这几步 `g4/gb` 和磁轴与 (5.88, 0) 的距离，查钉的实现，不改参考点 |
| 钉住的几步正常，`n ≥ 4` 以后贴外侧限制器、回椭圆支或 `|z_cur| ≥ 0.3` | 与 ohmic S1r 同型：场一衰减，外场就接不住 | 对照 DINA 在 `ntay ≥ 4` 之后的下一处算法差别。第一个候选是第 1.3 节的压强项 `f_pp`（`neq0_sep_lim_32.f`，对照树行号）。先对照，是算法差别才改，一片一处 |
| 1.200 s `Bz_vf ≥ 0`（虚拟场往外推） | 在参考点上外场不是不够拉，sread 那一行的单点读法不适用 | 只打印 1.200 s 电流加权的合力 `∫ j·B_Z,ext·2πR dA`，不再改算法 |

不得写“`Ip` 还要再降”。

## 7. 记录

新写 `docs/cedes-iter-scenario-1a-dina-record.md`，不改之前的记录。内容：P0 的 md5（含先算出的 `runs/s1a_scr130_sread.log` md5）、祖先关系、P0u 的原样输出（对照树分支、HEAD、`status`、`grep` 行号、两份 `docs/archive/*.md` 的摘段）；两次 pytest；R1–R3；运行命令；I0–I4；A0–A4；第 5 节的量；落在第 6 节哪几行，原样用那几行的读法；`git diff 622eaf6 -- cedes tests`。

## 8. 不做的事

- 只做这一处：scr 路径在开关下采用 DINA 的虚拟场并按 `ntay` 保留、再钉、衰减。不改 upstream 路径的减场（那是 ohmic 的事），不把开关设成默认。
- 不加压强项 `f_pp`、不改 `_paint` 的涂法、不加 DINA 第二个 `ptoke1` 循环、不改 `tpl_cal` 的对应物。
- 不改参考点（仍是 5.88 m、0），不改钉的遍数（4）、衰减系数（0.95）、`next2`（2），不改 `eps`、次数、attempt、Picard 混合 0.5 和 0.33 欠松弛。
- 不改椭圆支的 `t + dt < 1.2`、`0.55`、`1.5`、`found.a > 0.3`。
- 不改 `Ip`（击穿末端仍 73 800 A，1.200 s 之后由回路算），线圈不离开 `scr_data.dat`，不改 `--ptoke0-eu 1.60`，不去掉 `--bnd-motion`，不加 VS 反馈，不改 VS3 电阻，不放宽 A0–A4。
- 不加 `history` 列，不扩 `bd`、`bp`、`exc`、`ex`、`sv` 行的内容（`bd` 行只是把已有的 `vfield` 参数传进去）。
- 不改 15MA、ohmic 路径，不改 Fortran。不跑过 1.30 s，也不说这一片已经到了 66 s。

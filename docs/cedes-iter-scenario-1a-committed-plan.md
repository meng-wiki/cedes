---
cursor:
  subagentId: "bc-8fd2da89-0274-5d5b-a832-dd4065b8bbe7"
---

# Scenario_1a：按已提交 DINA 源码对照 1.200 s 那一步（本片只读，不改代码）

依据：`docs/cedes-iter-scenario-1a-dina-record.md`（`meng-wiki/cedes` 分支 `cursor/iter-scenario-1a-dina-343e`，提交 `359d74cd8c1f05480682b3305a0250088d60f9a8`，没有求解器改动）。对照树：nkuai 上只读的 `/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow`，分支 `standalone-workflow`，HEAD `ce65c8485f13950c39109fe85b46673c328c2808`，`status --porcelain` 为空。

Meng 的规则：按 DINA 做。这里的 DINA 指**已提交源码**。`docs/archive/development_progress.md` 和 `bc_transition_resolution_summary.md` 写的是一份没提交的 diff（触发时强制 `kzref=1, krref=1`、清零加 `key_equil` 守卫、`tay=0.1*tay`）。本文不按那份 diff 做，也不加 `--scr-vfield`。

## 0. 结论

- **本片不改代码。** 只在对照树上做一次只读（第 2 节），把结果写进记录。不跑放电，不开 PR。
- **要对照的那处差别：进入 1.200 s 第一次自由边界求解（`n_matlab_kav.f` 907 行 `call ptoke1()`）时，ψ 里有没有 `brad·(Z − zref) + bvert·R²/(2·rref)` 这一项，钉不钉。**
  - CEDES scr（`359d74c`）：`cedes/dina/a_dina.py:1013` `switch = ip_given is not None and seed_prev is not None`；`seed_prev` 只在 `:993` `ip_schedule == "upstream"` 时写，所以 scr 下 `switch` 恒为 False。`:139` 的 `vfield` 恒为 None，`cedes/dina/ptoke.py:496` 的 `psi_ext` 只有导体项。**没有这一项，也不钉。**
  - 已提交 DINA：`neq0_sep_lim_32.f` 的 `psi_tot` 在两个分支里都加这一项：`kzref=krref=1` 时走 2776 行的分支，加场并 `call br_bz_rus_kav()`（2792）钉住；`krref=0` 时走 2896 行的分支，只加场，不钉。走哪一支、项有多大，取决于触发时带进来的 `kzref`、`krref`、`brad`、`bvert`。680–698 行的触发不改这几个量（打印 `(original, no override)`）。1425–1428 行清零只看 `ntay.gt.next2+1.and.i_con.ne.3`，不看 `key_equil`。
- **记录里的事实不够定这处改法。** 记录没给出以下几件事：
  1. 触发之前 `ntay` 的全部赋值，以及 `a_dina.f` 465 行 `ntay=ntay+1` 在 1.2 s 之前是否每步都执行（它在 416 行 `if(tt.le.tt_kavin)then` 之后，块的范围和 `tt_kavin` 的值不知道）；
  2. 1425 行（清零）、1440 行（×0.95）在触发之前是否走得到；
  3. 标号 `1001` 在哪一行，触发 `go to 1001` 之后是否进 851–1077 行的切换段；
  4. `brad`、`bvert` 的初值和其它赋值；其它文件里有没有改 `kzref`、`krref` 的语句（1035 行的条件 `krref.eq.-1` 说明某处可能写 `krref=-1`）。

  这四件事决定 907 行进 `ptoke1` 时 DINA 是“钉住、项从 0 起”，还是“不钉、项约等于 0”。前一种和 CEDES scr 不同，后一种相同。所以这一片就是第 2 节那一次读，按第 3 节的表定下一片的改法，或者定为不改。
- 下一片若有改动，约束不变：只改 Python；不降 `Ip`，击穿末端仍 73 800 A；线圈仍取 `scr_data.dat`；`--ptoke0-eu 1.60`；新路径关着时 15MA `history.csv` md5 仍是 `8cc7c2482366783476a9fc72c319ff50`；只跑到 1.30 s；不加 `--scr-vfield`。

## 1. 起点（P0）

- 记录分支：从 `359d74cd8c1f05480682b3305a0250088d60f9a8` 拉出，只多一份记录 `docs/cedes-iter-scenario-1a-committed-read-record.md`。`git diff --stat 359d74c HEAD -- cedes tests tools` 必须为空。
- CEDES 侧不跑任何东西，不动 `runs/`，不动 `DINA_ROOT`（HEAD 照记录为 `d68cd639a023b72ace304207c086747aa0fe6711`）。

## 2. 唯一一次只读（nkuai，对照树）

不 checkout、不 fetch、不改文件，也不编译或运行 DINA。整段原样执行一次，输出全文贴进记录：

```bash
D=/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow
S=$D/src/scenario
git -C $D rev-parse --abbrev-ref HEAD
git -C $D rev-parse HEAD
git -C $D status --porcelain
grep -n -i -E '(kzref|krref|ntay|next2|tt_kavin|key_equil|i_con)[[:space:]]*=[^=]|(^|[^_a-z0-9])(brad|bvert)[[:space:]]*=[^=]|data[[:space:]].*(kzref|krref|ntay|brad|bvert|tt_kavin)|go[[:space:]]*to[[:space:]]*(1|2|1001|2323)([^0-9]|$)|^[[:space:]]{0,5}(1001|2323)[[:space:]]|(call|subroutine)[[:space:]]+(n_matlab_kav|ptoke1|equil)([^_a-z0-9]|$)' $S/*.f
grep -n -i -A54 'if(tt.le.tt_kavin)then' $S/a_dina.f
```

判定前提：分支、HEAD 必须与上面一致，`status` 必须为空，否则停。行首是 `!` 或第 1 列是 `c`/`C`/`*` 的行是注释，记录里逐条标出，不算语句。

## 3. 按读出的结果定下一片（现在写定）

先由输出确定 907 行进 `ptoke1` 时这几个量的值：`kzref`、`krref`、`brad`、`bvert`。依据是触发之前能走到的所有赋值，按执行顺序排。

| 读出的结果 | 已提交 DINA 在 1.200 s 做什么 | 与 CEDES scr 的差别 | 下一片唯一的 Python 改动 |
|---|---|---|---|
| **Z**：到 907 时 `kzref`、`krref` 不全是 1（1425 在触发前走得到且 `ntay > 3`，或别处写了 0/−1）；同时 `brad`、`bvert` 要么只有 0 初值和 6544–6545、1444–1445 这两处赋值且触发前从没进过钉的分支，要么触发前已按 1440 行每步 ×0.95 衰减 ≥ 449 步（0.95⁴⁴⁹ < 1e-10） | 走 2896 分支，加的项按零算，不钉 | **没有差别。** 虚拟场不是 1.200 s 失败的原因 | **不改代码。** 下一份方案对照同一段的下一处：1000–1015 行第二个 `ptoke1` 循环（`niter.lt.100`），CEDES 没有这一段。先读，再定 |
| **P**：到 907 时 `kzref=krref=1`（2619–2620 行的值保留到触发：触发前没有能走到的清零），并且 `brad`、`bvert` 从 0 起 | 走 2776 分支，在 (`rmag`, `zmag`) = (5.88 m, 0) 钉住。之后 `ntay` 从 0 计，1425 行 `ntay > 3` 清标志，1440 行 `ntay ≥ 3` 起每步 ×0.95 | CEDES scr 没有这一项，也不钉 | scr 路径（`coil_drive == "scr"` 且 `scr_breakdown_ip`）在 1.200 s 进切换段，带上 `VirtualField(em, 5.88, 0.0)`，场留在 ψ 里，按 1425/1440 的规则再钉、清标志、×0.95。**不加 CLI 开关**，开没开由“是不是 scr 路径”决定，所以 15MA（不走 scr）md5 不变。1a 旧命令的轨迹会从 1.200 s 起变；前 601 行（表头和 0–1.198 s）必须逐字节不变。如果 Meng 要求 1a 旧 md5 `7cd92bab081d5897d657acf3bddd0091` 也不变，就得加开关，而开关是不让加的：停，交 Meng 定 |
| **Y**：到 907 时标志不是 1、1，但 `brad`、`bvert` 在触发前钉过，衰减不足 449 步，或衰减规则读不出来 | 不钉，但 ψ 里有一份冻结的残余场，大小只有运行 DINA 才知道 | 静态读不出大小 | 不改代码。记下原文，交 Meng：要不要在 DINA 的那份运行里打印触发时的 `brad`、`bvert`、`kzref`、`krref`。CEDES 侧不猜这个值 |
| **X**：`go to 1001` 不进 851–1077 行的切换段；或者 465 行的执行范围、1425 是否可达，从输出定不下来；或者别的文件也改这几个量，执行顺序读不出 | 读不出 | 读不出 | 不改代码。输出原样记下，指明是哪一条定不下来。本片不做第二次读，下一份方案只针对那一条 |

不得写“`Ip` 还要再降”。不按归档里那份未提交的 diff 选 P（它强制 1、1，并且永不清零，这不是已提交源码）。

## 4. 记录

新写 `docs/cedes-iter-scenario-1a-committed-read-record.md`，不改之前的记录。内容包括：

- P0：起点提交、`git diff --stat` 为空。
- 第 2 节整段输出原样贴入，注释行已标出。
- 907 行进 `ptoke1` 时 `kzref`、`krref`、`brad`、`bvert` 的推定值，每一个都写出它依据哪几行。
- 落在第 3 节哪一行，原样抄那一行的下一片改动。

## 5. 不做的事

- 不改 `cedes/`、`tests/`、`tools/`，不跑 15MA 或 1a，不碰 `runs/`。
- 对照树、`DINA_ROOT` 和 nkuai 上其它检出都不 checkout、不 fetch、不改，也不编译、运行 DINA。
- 不加 `--scr-vfield`，不把归档里的未提交 diff 当成 DINA。
- 不改参考点、钉的遍数、0.95、`next2`、`Ip`、`scr_data.dat`、`--ptoke0-eu 1.60`。

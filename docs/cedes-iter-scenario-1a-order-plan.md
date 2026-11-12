---
cursor:
  subagentId: "bc-238b2640-c703-53b8-97fd-350180a71d77"
---

# Scenario_1a：1.200 s 切换时 907 行之前的执行顺序（本片只读，不改代码）

依据：`docs/cedes-iter-scenario-1a-committed-read-record.md`（`meng-wiki/cedes` 分支 `cursor/iter-scenario-1a-committed-read-343e`，提交 `1c71c78480046470e4a6b94cf4db94d591ec42c6`），判定 **X**。对照树：nkuai 上只读的 `/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow`，分支 `standalone-workflow`，HEAD `ce65c8485f13950c39109fe85b46673c328c2808`。写方案的人读不到 nkuai，只按记录写。

## 0. 结论

- **本片只做一组只读命令（第 2 节），不改 CEDES，不跑放电，不开 PR，不加 `--scr-vfield`，不降 `Ip`。**
- 要回答的只有一件事：1.200 s 切换那一步**第一次**到 `n_matlab_kav.f` 907 行 `call ptoke1()` 时，`kzref`、`krref` 是不是 1，`brad`、`bvert` 是不是非零。
- 记录里已有的事实：698 行 `go to 1001`，705 行 `1001 continue`，730 行 `if(i_en2.gt.1) go to 2323`，907 行 `call ptoke1()`，1219 行 `2323 continue`，1427–1428 行 `kzref=0`、`krref=0`。`a_dina.f` 465 行 `ntay=ntay+1` 在 `if(tt.le.tt_kavin)` 块（416–430）之后。
- 记录里缺的事实，第 2 节逐条去补：
  1. `i_en2` 的声明、`common`/`save`/`data` 和全部赋值，以及编译选项有没有 `-fno-automatic`/`-finit-local-zero`。这决定切换那一步到 730 行时 907 走不走得到。
  2. `n_matlab_kav2.f`、`n_matlab_kav3.f`、`brz.f`、`neq0_sep_lim_32.f` 里那些赋值各在哪个子程序里，这些子程序（连同间接调用它们的子程序）在 `n_matlab_kav.f` 和 `a_dina.f` 里的调用点在哪一行，以及这几个文件是否真的参与编译链接。
  3. `n_matlab_kav.f` 从 `equil` 入口到 907 行、以及 2323 之后的控制骨架，加上 660–910 行全文。
  4. 这几个量所在的 `common` 块在别的文件里是否换了名字（别名写入 grep 搜不到）。
- 读完以后按第 3 节的顺序判。第一个判不下来的问题就是“剩下的那一个事实”，记下后停，不做第二次读。

## 1. 起点（P0）

- 记录分支从 `1c71c78480046470e4a6b94cf4db94d591ec42c6` 拉出，只多一份记录 `docs/cedes-iter-scenario-1a-order-read-record.md`。`git diff --stat 1c71c78 HEAD -- cedes tests tools` 必须为空。
- CEDES 侧不跑任何东西，不动 `runs/`，不动 `DINA_ROOT`。

## 2. 唯一一组只读命令（nkuai，对照树）

不 checkout、不 fetch、不改文件、不写临时文件，也不编译、运行 DINA。整段在一个 bash 里原样执行一次，输出全文贴进记录：

```bash
D=/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow
S=$D/src/scenario
K=$S/n_matlab_kav.f
INC=(--include='*.[fF]' --include='*.[fF]90' --include='*.inc' --include='*.h' --include='*.cmn')

where() {   # 非注释行里匹配 $1 的行，输出 文件:行:所在子程序:原文
  awk -v re="$1" '
    FNR==1 {u="(top)"}
    /^[cC*]/ || /^[[:space:]]*!/ {next}
    { l=tolower($0)
      if (l !~ /^[[:space:]]*end/ && match(l,/(^|[^a-z0-9_])(program|subroutine|function|entry)[[:space:]]+[a-z0-9_]+/)) {
        s=substr(l,RSTART,RLENGTH); sub(/.*[[:space:]]/,"",s); u=s }
      if (l ~ re) print FILENAME":"FNR":"u":"$0 }' $S/*.f
}
A='^[[:space:]]*[0-9]*[[:space:]]*(if[[:space:]]*\(.*\)[[:space:]]*)?'

echo '===== R0 起点 ====='
git -C $D rev-parse --abbrev-ref HEAD
git -C $D rev-parse HEAD
git -C $D status --porcelain

echo '===== R1 i_en2 全部出现（含注释） ====='
grep -rn -i -w "${INC[@]}" i_en2 $D/src

echo '===== R2 kzref/krref/brad/bvert/i_en2 的赋值语句及所在子程序 ====='
where "${A}(kzref|krref|brad|bvert|i_en2)[[:space:]]*=[^=]"

echo '===== R3 common/equivalence/data/实参 中出现这几个量 ====='
grep -rn -i -E -A6 "${INC[@]}" '^[^cC*!][^!]*(common|equivalence|data)[^!]*(kzref|krref|brad|bvert|i_en2)' $D/src
grep -rn -i -E "${INC[@]}" '^[^cC*!][^!]*call[^!]*\([^!]*(^|[^a-z0-9_])(kzref|krref|brad|bvert|i_en2)([^a-z0-9_]|$)' $D/src
for b in $(grep -rhoi -E "${INC[@]}" 'common[[:space:]]*/[a-z0-9_]+/' $D/src \
            | sed -E 's#^[^/]*/([^/]+)/#\1#' | tr 'A-Z' 'a-z' | sort -u); do
  if grep -rqi -E -A6 "${INC[@]}" "common[[:space:]]*/$b/" $D/src 2>/dev/null \
     && grep -rhi -E -A6 "${INC[@]}" "common[[:space:]]*/$b/" $D/src | grep -qi -E 'kzref|krref|brad|bvert|i_en2'; then
    echo "== /$b/ 的全部声明"
    grep -rn -i -E -A6 "${INC[@]}" "common[[:space:]]*/$b/" $D/src
  fi
done

echo '===== R4 能写这四个量的子程序闭包，及其在 n_matlab_kav.f / a_dina.f 的调用点 ====='
T=$(where "${A}(kzref|krref|brad|bvert)[[:space:]]*=[^=]" | cut -d: -f3 | sort -u)
P=
while [ "$T" != "$P" ]; do
  P=$T; re=$(echo $T | tr ' ' '|')
  T=$( { echo "$T"; where "${A}call[[:space:]]+($re)([^a-z0-9_]|\$)" | cut -d: -f3; } | sort -u)
done
echo "闭包: $T"
re=$(echo $T | tr ' ' '|')
where "${A}call[[:space:]]+($re)([^a-z0-9_]|\$)" | grep -E '/(n_matlab_kav|a_dina)\.f:'

echo '===== R5 a_dina.f 主循环骨架 ====='
awk '/^[cC*]/ || /^[[:space:]]*!/ {next} {l=tolower($0)}
  l ~ /^[[:space:]]*[0-9]+[[:space:]]|go[[:space:]]*to|^[[:space:]]*[0-9]*[[:space:]]*do[[:space:]]|end[[:space:]]*do|call[[:space:]]|if[[:space:]]*\(|^[[:space:]]*else|end[[:space:]]*if/ {print FNR":"$0}' $S/a_dina.f

echo '===== R6 n_matlab_kav.f 全文件控制骨架 ====='
awk '/^[cC*]/ || /^[[:space:]]*!/ {next} {l=tolower($0)}
  l ~ /^[[:space:]]*[0-9]+[[:space:]]|go[[:space:]]*to|if[[:space:]]*\(|^[[:space:]]*else|end[[:space:]]*if|^[[:space:]]*return|^[[:space:]]*end[[:space:]]*$|^[[:space:]]*save([[:space:]]|$)|(subroutine|entry)[[:space:]]+[a-z]|call[[:space:]]|(kzref|krref|brad|bvert|i_en2|ntay|next2|i_con|key_equil)[[:space:]]*=[^=]/ {print FNR":"$0}' $K

echo '===== R7 n_matlab_kav.f 660-910 全文 ====='
sed -n '660,910p' $K

echo '===== R8 构建：参与链接的文件与本地变量初始化选项 ====='
grep -rn -i -E 'n_matlab_kav2|n_matlab_kav3|brz\.|neq0_sep_lim_32|fno-automatic|finit-local-zero|finit-integer|fdefault-|FFLAGS|Fortran_FLAGS' $D \
  --include='Makefile*' --include='makefile*' --include='*.mk' --include='CMakeLists.txt' --include='*.cmake'
```

判定前提：分支、HEAD 与上面一致，`status` 为空，否则停。`R1`、`R3` 用的是 grep，注释行（行首 `!`，或第 1 列 `c`/`C`/`*`）在记录里逐条标出，不算语句。`where` 与 `R5`/`R6` 已跳过注释行。

## 3. 按读出的结果判（现在写定，按顺序，第一处判不下就停）

**Q1：切换那一步 907 走不走得到。** 只看 R1、R6、R7、R8。

| 读出的结果 | 结论 |
|---|---|
| 680–730 行之间（含 698→705 这条路）有把 `i_en2` 置成 ≤1 的赋值，或 `i_en2` 只在初始化里置 1、以后从不增加 | **进 907**，转 Q2 |
| `i_en2` 在 `common`/`save`/`data` 里，或编译带 `-fno-automatic`，并且每次进 `equil` 都累加、切换路径上不重置 | **切换那一步不进 907**，第一次 `ptoke1` 在 2323 之后（1259、1599、1913、1932 或 1954 行，按 R6 的分支定）。907 这个问题在 1.200 s 不成立，记下“907 不进”和实际第一个 `ptoke1` 的行号，停 |
| `i_en2` 是 `equil` 的局部量，没有 `save`/`data`/`common`，R8 也没有 `-fno-automatic`/`-finit-*` | **判不下**。剩下的事实：**切换那一步到 730 行时 `i_en2` 的运行值**（未定义局部量，静态读不出）。停 |

**Q2：进 907 时 `kzref`、`krref` 的值。** 只看 R2、R3、R4、R5、R6。

按执行顺序列出 907 之前能走到的全部写入：上一步 `equil` 在 2323 之后的写入（1427–1428、1905–1906、1930–1931、1944–1945、1969–1970，以及 2619–2620 所在子程序若被调用）→ 上一步与这一步之间 `a_dina.f` 主循环里调用到闭包 `T` 的那些点 → 这一步从 `equil` 入口到 907 的写入和对 `T` 的调用。R8 显示没参与链接的文件，其写入不算。

| 读出的结果 | 结论 |
|---|---|
| 最后一次写入是 `kzref=1`、`krref=1`，并且它之后到 907 的每条写入所在的分支条件都能从源码定成“不走” | **是 1、1** |
| 最后一次写入是 0（例如 1427–1428），其条件 `ntay.gt.next2+1.and.i_con.ne.3` 能从源码定成“走” | **不是 1、1** |
| R3 显示某个 `common` 块在别的文件里给同一位置换了名字，且那个名字有写入 | 把那个名字并进 R2/R4 的结果后重判；本片不再读，若因此判不下就停，剩下的事实：**别名写入是否在 907 之前执行** |
| 最后一处写入的分支条件依赖运行值（`ntay` 与 `next2`、`i_con`、`tt` 与 `tt_kavin_c` 等） | **判不下**。剩下的事实：**上一步执行 1425 行（或那处写入）时那个条件的运行值**，写出是哪一行、哪个条件。停 |

**Q3：进 907 时 `brad`、`bvert` 是否非零。** 同样按执行顺序，只看 R2、R4、R6、R8。

| 读出的结果 | 结论 |
|---|---|
| 907 之前最后一次写入是 `brad=0.`/`0.d0`（如 `n_matlab_kav.f` 1939–1940，或已链接且被调用的 `n_matlab_kav2.f` 1661–1662、`n_matlab_kav3.f` 637–638），之后没有能走到的 `-psi_z` 写入 | **为零** |
| 最后一次写入是 `brad=-psi_z`/`bvert=-psi_r`（`neq0_sep_lim_32.f` 或 `brz.f`）或 `brad=brad+brad_p`，或其后只有 1444–1445 的 ×0.95 | **非零**（取值由运行时 ψ 梯度定，本片只签“非零”，不签大小） |
| 最后一处写入取决于 `ptoke1` 走哪条分支，而分支取决于 Q2 判不下的标志 | **判不下**，剩下的事实与 Q2 相同，停 |

签出三个结论之后，下一份方案再对照 `docs/cedes-iter-scenario-1a-committed-plan.md` 第 3 节的 Z/P/Y 三行选改法。本片不选。

## 4. 记录

新写 `docs/cedes-iter-scenario-1a-order-read-record.md`，不改之前的记录。内容：

- P0：起点提交，`git diff --stat` 为空。
- 第 2 节输出全文原样贴入，R1、R3 的注释行标出。
- Q1、Q2、Q3 各自的结论，每个都写出依据的行号；第一处判不下的，写出那一个剩下的事实，后面的问题不判。

## 5. 不做的事

- 不改 `cedes/`、`tests/`、`tools/`，不跑 15MA 或 1a，不碰 `runs/`。
- 对照树、`DINA_ROOT` 和 nkuai 上其它检出都不 checkout、不 fetch、不改，不编译、不运行 DINA，不加打印。
- 不加 `--scr-vfield`，不降 `Ip`，不把归档里那份未提交的 diff 当成 DINA。
- 不做第二组读。

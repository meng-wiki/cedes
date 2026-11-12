# Scenario_1a：虚拟场这一片停在 P0u

按 `docs/cedes-iter-scenario-1a-dina-plan.md` 第 2 节 P0u。对照树与 `docs/archive` 不一致，**没有改求解器**，没有加 `--scr-vfield`，没有跑 1.30 s。

## P0

- 实现分支从 `eb126f95a8215fdbd48d124e0908774f98fc38a0` 拉出。`622eaf60db0c8b829330e96bc32adf66975952ef` 是祖先。`git diff --stat 622eaf6 HEAD -- cedes tests tools` 在改记录之前为空。
- 改前 md5 与方案一致：`cedes/dina/a_dina.py` `19bcf9746bfa3b83bce44244bb8eeab6`，`cedes/dina/ptoke.py` `2ac88153e063288f17965fa0f8304e4b`，`cedes/dina/bdiag.py` `5c1ec64782332ff4a02c92c148897a60`，`cedes/dina/circuit.py` `2980083556813e3609b5862b998c9e90`，`cedes/dina/transport.py` `ceb85ddd65926297bccdbd11c2af58a8`，`cedes/dina/machine.py` `8c52c302caf4e101488f0475a0ed8a4d`，`tests/dina/test_ip_schedule.py` `6add7a0d7142e95e6b65a5462d378be1`，`tests/dina/test_coil_drive_scr.py` `b3d641bc53a1a66e0da9d1cf1096fc62`，`tests/dina/test_bdiag.py` `b3ea2cd09ad7a3746fb8e715ded19f71`。
- `runs/scen1a_root/manifest.json` md5 `7a15e484203ea24d15ac3a68ebb60231`。`runs/s1a_scr130_sread/history.csv` md5 `7cd92bab081d5897d657acf3bddd0091`。`runs/s1a_scr130_bp/history.csv` md5 `7183e0ee72ecb35e7423d22a3c7e9fef`。
- 改代码之前算出的 `runs/s1a_scr130_sread.log` md5 是 `5003f41b418f0b00a7089e024ac64f9e`，524 行，末行是 `wrote runs/s1a_scr130_sread  t=1.30s  rows=651`。
- `DINA_ROOT` 的 HEAD 仍是 `d68cd639a023b72ace304207c086747aa0fe6711`。没有 checkout、没有拉取 `DINA-IMAS-iter` 或 `DINA-IMAS-exl-50u-main`。

## P0u

对照树 `/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow`：

- 分支 `standalone-workflow`
- HEAD `ce65c8485f13950c39109fe85b46673c328c2808`
- `git status --porcelain` 为空

方案第 1.1 节引用的这些语句在已提交源码里都在，行号如下。

`src/scenario/n_matlab_kav.f`：

- `t_end=1.2d3` 在 280。紧接着 290–297 行：`k_phase_times_user.eq.1` 时用 `t_end_user` 覆盖。不是完全与场景无关。
- `next_in=1` 在 299，下一句 `next_in=2` 在 302。后一句覆盖前一句，有效值是 2。
- `rref=rmag`、`zref=zmag` 在 851–852。`next2=next_in` 在 859。
- `call ptoke1()` 在 907。`if(it1.ne.0.and.niter.lt.200)go to 1` 在 930。
- 同一段切换后面还有第二个循环：1000 行再 `call ptoke1()`，1015 行 `if(it1.ne.0.and.niter.lt.100)go to 2`。
- `ntay=0` 在 1077，无条件。它前面的 `kzref=0`、`krref=0`（1063–1064）包在 `if(kzref.eq.1.and.krref.eq.-1)`（1035）里，`krref=1` 的路径不进这个块。
- `2323 continue` 在 1219。
- `if(ntay.gt.next2+1.and.i_con.ne.3)then` 在 1425，里面是 `kzref=0`、`krref=0`（1427–1428）。这里**没有** `key_equil` 条件。
- `if(ntay.ge.next2+1)then` 在 1440。`brad=brad*0.95d0`、`bvert=bvert*0.95d0` 在 1444–1445。`brad=0.d0`、`bvert=0.d0` 在 1430–1431，是注释。
- `read_data_c`：`r0=588.d0`、`z0=0.d0` 在 2613–2614；`kzref=1`、`krref=1` 在 2619–2620；`eu=160.d0` 在 2671；`um=r0`、`rmag=um` 在 2748、2750。

`src/scenario/a_dina.f`：`if(tt.le.tt_kavin)then` 在 416。活语句 `ntay=ntay+1` 在 465。468 行的 `ntay=ntay+1` 是注释。

`src/scenario/neq0_sep_lim_32.f`：`if(kzref.eq.1.and.krref.eq.1)then` 在 2776；加场 `bvert*x(i)*x(i)/(2.*rref)` 在 2786；`call br_bz_rus_kav()` 在 2792。`if(krref.eq.0.and.krref.eq.0)then` 在 2896，原文就是两个 `krref`，加场在 2902–2903，不再钉。`subroutine br_bz_rus_kav()` 在 6437；`brad=brad+brad_p`、`bvert=bvert+bvert_p` 在 6544–6545；`if(k.lt.4)go to 1` 在 6590。`f_pp=-PPRIME*r/rS0` 在 5683，`f_pff=-0.5d0*FPRIME*rS0/r` 在 5685。

`src/scenario/gen.f`：`fu(i)=fu(i)+a_gen(i,j)*t_gen0(j)` 在 664 和 1119；`fu(i)=fu(i)-beta*(psp_gen(i)-psp_gen0(i))` 在 667 和 1122；`t_gen(i)=t_gen(i)+a1_gen(i,k)*fu(k)` 在 727 和 1141；`tay*rcam(i)*1.e5` 在 1240、1368、1482；`tay*pfres` 在 1280、1392、1603；`call obrm_8` 在 1290、1398、1512。

## 和方案不一致的地方

停在这里。方案第 1.1 节的生命周期（1.202–1.206 s 继续钉，`ntay > next2+1` 才把 `kzref`、`krref` 清零）写的是已提交源码里 1425–1445 行的形状。归档写的是另一套切换，而且这套切换不在 `ce65c848` 的已提交文件里。

`docs/archive/development_progress.md` 第 29–34 行写 Phase B→C 已经通过，根因是 B→C 触发时强制 `kzref=1, krref=1`，并用 `key_equil` 守卫防止被清零。第 146 行的改动表写 `n_matlab_kav.f` 已把 `tay=0.1*tay` 取消注释，并加了 kzref/krref 守卫。

同一棵树的 `docs/archive/bc_transition_resolution_summary.md`（上面那份进度说明指向它）写得更具体：

- 第 29 行：能通过时，要在 `tt > t_end-0.5*tay` 分支末尾、`go to 1001` 之前强制 `kzref=1, krref=1`。`f50daa6` 的 B→C 分支里没有这句。
- 第 30 行：把 `kzref/krref` 置零的 `ntay` 分支要加上 `key_equil.eq.2.or.key_equil.eq.3`，避免 B→C 之后 `key_equil=0` 时被清零。
- 第 38–39 行：这些修改曾经只在相对 HEAD 的未提交 diff 里。只克隆已提交版本，行为可能和“本机能通过”的版本不一致。
- 第 79 行：建议把这些 Fortran 修改提交进去。当前工作区 `status --porcelain` 为空，所以它们没有进 `ce65c848`。

对照已提交源码：

- B→C 触发在 `n_matlab_kav.f` 680–698 行。它把 `key_equil` 设成 0、`i_en2` 设成 1，然后 `go to 1001`。695–696 行打印的是 `(original, no override)`。这里**没有** `kzref=1` 或 `krref=1`。
- `tay=0.1*tay` 在 445 行，仍是注释 `!!!	tay=0.1*tay`。
- 1425–1428 行清 `kzref`、`krref` 的条件只有 `ntay.gt.next2+1.and.i_con.ne.3`，没有 `key_equil`。

`docs/archive/long_resume_3500ms_analysis.md` 对方案那条 `grep` 没有命中。它不写虚拟场、`next2` 或 0.95。

因此不能按方案第 3 节改 CEDES。第 3 节的 `renull` 时间表假定切换入口沿用 `read_data_c` 的 `kzref=1, krref=1`，并在 `ntay > 3` 时无条件清掉。归档说能通过 B→C 的做法是触发时再强制这两个标志，并且清零要加 `key_equil` 守卫；已提交源码两处都没有。按方案第 1.1 节末尾和第 2 节 P0u：停下，不实施第 3 节。

没有 pytest，没有 R1–R3，没有 `--scr-vfield` 运行。1.200–1.212 s 的 `Ip`、`a`、`Rmin`、`Rmax`、`eq_mode` 没有新数。

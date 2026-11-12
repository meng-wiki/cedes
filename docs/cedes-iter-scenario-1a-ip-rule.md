---
cursor:
  subagentId: "bc-8be5b777-b99b-55ff-971d-b1f1a8e7697e"
---

# Scenario_1a_2MA 电流驱动：击穿段内给定 Ip

Meng 改了 Ip 规则。本注只记这一条。不改求解器，不跑放电，不开 PR，不把别的改动捆进来。

依据是同一提交上的两份记录：`docs/cedes-iter-scenario-1a-lessons.md` 与 `docs/cedes-iter-scenario-1a-round-plan.md`，仓库 `https://github.com/meng-wiki/cedes` 分支 `cursor/iter-scenario-1a-round-plan-7376` 提交 `efb36bf`。store 副本与该提交相同。

## 规则

击穿段内，Ip 是给定的。给定的是一条直线斜坡，终点值是击穿结束时的 Ip。击穿之后、爬升段内，Ip 由 CEDES 计算。电流驱动仍然是：11 路线圈电流来自 `scr_data.dat`。不要从别处给定线圈电流。击穿之后不要给定 Ip。

这些场景里，记录已经定下的击穿段是 1.098–1.200 s（`docs/cedes-iter-scenario-1a-plan.md`：0–1.098 s 真空，1.098–1.200 s 击穿，1.200 s 交给自由边界）。`scr_data.dat` 在 1.200 s 的 Ip 是 0.10 MA。直线斜坡由这个终点值固定，不由表里的中间 Ip 点固定。

Meng 这句话没有固定这条直线的起点。起点未定。方案必须在两个读数里选一个：1.098 s 的零，或表上 1.10 s 的 0.001 MA。本注不选。

## 重新打开的一项

原先关上的是「给定 Ip」。经验总结第 4 节写明：给定 Ip 对电流驱动是关着的，1.100–1.202 s 的上游 `tpl`（`--ip-schedule upstream`）电流驱动不走。下一轮方案把「不给定 Ip」写成约束，第 4 节第 2 项停着等 Meng，没有打开。

这次重新打开的只有：击穿段结束为止的给定 Ip。击穿之后的爬升段仍由 CEDES 计算 Ip。

## 仍然成立的结果

下面三件仍然成立。它们没过，不是拒绝这条新规则的理由。

- 1.60 m 圆盘仍贴上外侧限制器。`runs/s1a_scr130_eu160`：1.200 s `Rmax = lim_R = 8.363` m，1.202 s `Rmin = 6.860` m。
- s1h 把 Ip 钉在 101 kA，1.25 s 仍贴上外侧限制器（`a = 0.280` m，`Rmin = 7.812` m）。
- 线圈已经与表一致。1.60 m 记录的 A1：11 路最大差是 0。

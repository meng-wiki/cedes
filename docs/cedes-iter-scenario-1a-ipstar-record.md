# Scenario_1a：1.200 s 的 `β_p` 和 `l_i`（0–1.30 s）

按 `docs/cedes-iter-scenario-1a-ipstar-plan.md`。只在 1.200 s 打一行 `bp`。`Ip` 没有改。轨迹和 `runs/s1a_scr130_bd` 逐列相同。停在 1.30 s。

## P0

- 分支从 `705cdf90c907cfe12a45a52fd7d775c3bd67d7a2` 拉出。`8a3a6945555fc7fa547ef2e7bd488e3914f9ac46` 是 HEAD 的祖先。改前 `git diff --stat 8a3a694 HEAD -- cedes tests tools` 为空。改前 md5：`cedes/dina/a_dina.py` `771529160c0f32b49fc479d313fbc995`，`cedes/dina/bdiag.py` `b9030c28d82ee84c787c33f2a2a886e2`，`cedes/dina/circuit.py` `2980083556813e3609b5862b998c9e90`，`cedes/dina/transport.py` `ceb85ddd65926297bccdbd11c2af58a8`。
- `runs/scen1a_root/manifest.json` md5 `7a15e484203ea24d15ac3a68ebb60231`。`runs/s1a_scr130_bd/history.csv` md5 `7183e0ee72ecb35e7423d22a3c7e9fef`，651 行、135 列。`runs/s1a_scr130_bd.log` 还在。
- `DINA_ROOT` 的 HEAD 是 `d68cd639a023b72ace304207c086747aa0fe6711`，没有改它。

## pytest

- 未设 `DINA_ROOT`：68 passed，12 skipped。
- 设了 `DINA_ROOT`：80 passed。没有新的失败。

## R1

`python -m cedes.dina --scenario $DINA_ROOT/machines/iter/15MA_40ka --end 11.5 --out runs/s0_15_bp --checkpoint 4.0 10.40 11.20`。`history.csv` md5 `8cc7c2482366783476a9fc72c319ff50`。

## 运行

```
python -m cedes.dina --scenario runs/scen1a_root --coil-drive scr --ptoke0-eu 1.60 \
  --scr-breakdown-ip --bnd-motion --end 1.30 --out runs/s1a_scr130_bp
```

目录：`runs/s1a_scr130_bp`。

| 门槛 | 结果 |
|---|---|
| P0 | 过。`history.csv` md5 与 `runs/s1a_scr130_bd` 相同，都是 `7183e0ee72ecb35e7423d22a3c7e9fef`。`csv_diff --key t_s --exact --strict-columns` 退出码 0，每列 `n_diff = 0`。`summary.json` 逐键相同。 |
| P1 | 过。R1 md5 是 `8cc7c2482366783476a9fc72c319ff50`。 |
| P2 | 过。`^bp t=` 只有 1 行，以 `bp t=1.200` 开头，`beta_p` 有限且大于 0。51 行 `^bd t=` 与 `runs/s1a_scr130_bd.log` 逐行相同。 |
| P3 | 过。日志没有 Python 报错。 |
| A0–A2 | 过。 |
| A3 | 不过。1.200 s 的 `100000.0` A 到 1.202 s 的 `62620.58` A。1.30 s 相对差 0.6035。 |
| A4 | 不过。第一次越界仍是 `t = 1.2020000000000002`，`z_cur = 0.3302824843851131`。 |

## `bp` 行

```
bp t=1.200 Ip=1.000000000e+05 li=9.164815846e-01 a=1.657246811e+00 kappa=6.368375233e-01 p_avg=1.646094975e+02 L=8.729252803e+00 Bp=1.439570018e-02 beta_p=1.996315426e+00 pe_avg=1.094216030e+02 pi_avg=5.518789451e+01
```

- `β_p = 1.996315426`
- `l_i = 0.9164815846`

advice 里写的 `l_i = 0.917` 和这次打印不一致。`Ip*` 用打印值：R = 5.88 m，a = `1.6572468111612122` m，`|B_z,ext| = 5.399320e-03` T，`ln(8R/a) = 3.345841`，`|B_z,ext|·R/1e-7 = 3.174800e5`。

`Λ = 3.345841 + 1.996315426 + 0.9164815846/2 − 1.5 = 4.300397218`

`Ip* = 3.174800e5 / 4.300397218 = 73825.7` A，小于 100 kA。这一轮没有把击穿末端改成这个数。

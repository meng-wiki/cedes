# Scenario_1a `--bnd-motion` 与 `scr` 同用：0–1.30 s 记录

按 `docs/cedes-iter-scenario-1a-bd-plan.md`。只放开 `--bnd-motion` 和 `--coil-drive scr` 同用，打印 `bd` 行，不改轨迹。`Ip`、线圈电流、1.60 m 圆盘都没动，没有打开 `--ip-schedule upstream`。B0–B3 都过。A3、A4 仍是上一轮的已知失败。停在 1.30 s。

## P0

- 分支从 `bd6e3a9b19472aa0d0b2b3f8bb9b810039b302e2` 拉出。`5bc32874edcb7f28f4fbd91f47d1a6c14aedf722` 是 HEAD 的祖先。改前 `git diff --stat 5bc3287 HEAD -- cedes tests tools` 为空。改前 md5：`cedes/dina/a_dina.py` `13d72a8fb7f43130ea9487ca2bf61b9b`，`cedes/dina/bdiag.py` `b9030c28d82ee84c787c33f2a2a886e2`，`cedes/dina/circuit.py` `2980083556813e3609b5862b998c9e90`。`bdiag.py` 没有改。
- `bnd_motion` 在 `a_dina.py` 里只在参数、两道检查、`I_step0`、`bd` 打印和 `main()`。`bd_line` 只读 `em` 和传入数组，返回一串文字。
- `DINA_ROOT` 的 HEAD 是 `d68cd639a023b72ace304207c086747aa0fe6711`，没有改它。
- `runs/scen1a_root/manifest.json` md5 `7a15e484203ea24d15ac3a68ebb60231`，41 个文件，没有重新生成。
- `runs/s1a_scr130_ipbd/history.csv` 仍在，651 行、135 列，md5 `7183e0ee72ecb35e7423d22a3c7e9fef`。

## pytest

- 未设 `DINA_ROOT`：67 passed，12 skipped（上一轮 65 passed，12 skipped）。
- 设了 `DINA_ROOT`：79 passed（上一轮 77 passed）。没有新的失败。

## R1、R2

线程都是 1。

- R1：`python -m cedes.dina --scenario $DINA_ROOT/machines/iter/15MA_40ka --end 11.5 --out runs/s0_15_bd --checkpoint 4.0 10.40 11.20`。`history.csv` md5 `8cc7c2482366783476a9fc72c319ff50`，2551 行、135 列。`summary.json` 与 `/home/nkuai/data/workarea/cedes-iter-dina-py-338e/runs/s0_15_seed/summary.json` 逐键相同。
- R2：`python -m cedes.dina --scenario runs/scen1a_root --coil-drive scr --ptoke0-eu 1.60 --scr-breakdown-ip --end 1.30 --out runs/s1a_scr130_nobd`。`history.csv` md5 与 `runs/s1a_scr130_ipbd/history.csv` 相同，`csv_diff --key t_s --exact --strict-columns` 退出码 0，651 行，每列 `n_diff = 0`。日志里 `^bd t=` 是 0 行。

## 第 4 节

```
python -m cedes.dina --scenario runs/scen1a_root --coil-drive scr --ptoke0-eu 1.60 \
  --scr-breakdown-ip --bnd-motion --end 1.30 --out runs/s1a_scr130_bd
```

目录：`runs/s1a_scr130_bd`。

| 门槛 | 结果 |
|---|---|
| B0 | 过。两份 `history.csv` md5 都是 `7183e0ee72ecb35e7423d22a3c7e9fef`，651 行、135 列，每列 `n_diff = 0`。`summary.json` 逐键相同，含 `ip_breakdown`，`stopped = completed`，`t_reached_s = 1.3`。 |
| B1 | 过。R1 的 md5 是 `8cc7c2482366783476a9fc72c319ff50`。 |
| B2 | 过。`^bd t=` 51 行。每一行 `vf=0`，`Bz_vf=0.000000e+00`，`BR_vf=0.000000e+00`。第一行以 `bd t=1.200 mode=free` 开头。 |
| B3 | 过。日志没有 Python 报错。 |

`scr_compare` 的 A0–A2 仍过。A3、A4 仍不过：1.200 s 的 `100000.0` A 到 1.202 s 的 `62620.58` A，1.30 s 相对差 0.6035；第一次几何越界仍是 `t = 1.2020000000000002`，`z_cur = 0.3302824843851131`。这是上一轮的已知结果。

history 里 1.200 s 那一行与上一轮记录相同：`Ip_A = 100000.0`，`a_m = 1.6572468111612122`，`Rmin_m = 5.053073649727973`，`Rmax_m = 8.367567272050398`，`z_cur = 0.22302393432694603`。

## 1.200 s 的 `bd` 行

```
bd t=1.200 mode=free Ives=1.341360e+06 dIves=-3.394038e+03 Bz_act=-3.000506e-02 BR_act=-5.534958e-04 Bz_ves=2.460574e-02 BR_ves=9.675912e-04 Bz_vf=0.000000e+00 BR_vf=0.000000e+00 vf=0 fth=4.938382909e+01 fth256=4.938382665e+01 fthin=4.938409429e+01 fJ=4.939895508e+01 D=-1.512599454e-02 nwall=1 Rlo=5.0538 Rhi=8.3662
```

- `Bz_act = -3.000506e-02`
- `Bz_ves = 2.460574e-02`
- `BR_act = -5.534958e-04`
- `BR_ves = 9.675912e-04`
- `B_z,ext = Bz_act + Bz_ves = -5.399320e-03`
- `B_R,ext = BR_act + BR_ves = 4.140954e-04`
- `Ives = 1.341360e+06`

## 1.202 s 的 `bd` 行

```
bd t=1.202 mode=free Ives=1.377111e+06 dIves=3.575132e+04 Bz_act=-3.003257e-02 BR_act=-5.769809e-04 Bz_ves=2.434906e-02 BR_ves=1.140881e-03 Bz_vf=0.000000e+00 BR_vf=0.000000e+00 vf=0 fth=4.926960120e+01 fth256=4.926960199e+01 fthin=4.926969184e+01 fJ=4.927602892e+01 D=-6.427725627e-03 nwall=2 Rlo=6.9685 Rhi=8.3708
```

- `Bz_act = -3.003257e-02`，`Bz_ves = 2.434906e-02`，`B_z,ext = -5.683510e-03`
- `BR_act = -5.769809e-04`，`BR_ves = 1.140881e-03`，`B_R,ext = 5.639001e-04`
- `Ives = 1.377111e+06`

## 附表：51 行的 `Bz_act+Bz_ves`、`BR_act+BR_ves`

| t | mode | Bz_act+Bz_ves | BR_act+BR_ves | Ives |
|---|---|---:|---:|---:|
| 1.200 | free | -5.399320e-03 | 4.140954e-04 | 1.341360e+06 |
| 1.202 | free | -5.683510e-03 | 5.639001e-04 | 1.377111e+06 |
| 1.204 | free | -5.135420e-03 | 6.014326e-04 | 1.392834e+06 |
| 1.206 | ellipse | -5.197840e-03 | 6.023420e-04 | 1.390454e+06 |
| 1.208 | ellipse | -5.302080e-03 | 6.061449e-04 | 1.387743e+06 |
| 1.210 | ellipse | -5.368390e-03 | 6.073068e-04 | 1.385312e+06 |
| 1.212 | ellipse | -5.436170e-03 | 6.085677e-04 | 1.382866e+06 |
| 1.214 | ellipse | -5.505170e-03 | 6.098986e-04 | 1.380409e+06 |
| 1.216 | ellipse | -5.575250e-03 | 6.112745e-04 | 1.377943e+06 |
| 1.218 | ellipse | -5.646230e-03 | 6.126764e-04 | 1.375472e+06 |
| 1.220 | ellipse | -5.718020e-03 | 6.140833e-04 | 1.372996e+06 |
| 1.222 | ellipse | -5.790520e-03 | 6.154812e-04 | 1.370519e+06 |
| 1.224 | ellipse | -5.863610e-03 | 6.168551e-04 | 1.368042e+06 |
| 1.226 | ellipse | -5.937260e-03 | 6.181910e-04 | 1.365566e+06 |
| 1.228 | ellipse | -6.011360e-03 | 6.194788e-04 | 1.363091e+06 |
| 1.230 | ellipse | -6.085900e-03 | 6.207087e-04 | 1.360620e+06 |
| 1.232 | ellipse | -6.160800e-03 | 6.218696e-04 | 1.358153e+06 |
| 1.234 | ellipse | -6.236040e-03 | 6.229555e-04 | 1.355690e+06 |
| 1.236 | ellipse | -6.311580e-03 | 6.239574e-04 | 1.353232e+06 |
| 1.238 | ellipse | -6.387410e-03 | 6.248693e-04 | 1.350780e+06 |
| 1.240 | ellipse | -6.463480e-03 | 6.256850e-04 | 1.348333e+06 |
| 1.242 | ellipse | -6.539800e-03 | 6.264000e-04 | 1.345893e+06 |
| 1.244 | ellipse | -6.616330e-03 | 6.270090e-04 | 1.343459e+06 |
| 1.246 | ellipse | -6.693090e-03 | 6.275090e-04 | 1.341031e+06 |
| 1.248 | ellipse | -6.770050e-03 | 6.278950e-04 | 1.338610e+06 |
| 1.250 | ellipse | -6.847230e-03 | 6.281650e-04 | 1.336195e+06 |
| 1.252 | ellipse | -6.924600e-03 | 6.283160e-04 | 1.334193e+06 |
| 1.254 | ellipse | -7.002160e-03 | 6.283540e-04 | 1.332195e+06 |
| 1.256 | ellipse | -7.079920e-03 | 6.282860e-04 | 1.330201e+06 |
| 1.258 | ellipse | -7.157860e-03 | 6.281160e-04 | 1.328210e+06 |
| 1.260 | ellipse | -7.235960e-03 | 6.278510e-04 | 1.326222e+06 |
| 1.262 | ellipse | -7.314090e-03 | 6.274900e-04 | 1.324240e+06 |
| 1.264 | ellipse | -7.392190e-03 | 6.270350e-04 | 1.322265e+06 |
| 1.266 | ellipse | -7.470200e-03 | 6.264880e-04 | 1.320296e+06 |
| 1.268 | ellipse | -7.548060e-03 | 6.258490e-04 | 1.318335e+06 |
| 1.270 | ellipse | -7.625770e-03 | 6.251230e-04 | 1.316382e+06 |
| 1.272 | ellipse | -7.703300e-03 | 6.243110e-04 | 1.314438e+06 |
| 1.274 | ellipse | -7.780620e-03 | 6.234130e-04 | 1.312501e+06 |
| 1.276 | ellipse | -7.857730e-03 | 6.224340e-04 | 1.310574e+06 |
| 1.278 | ellipse | -7.934620e-03 | 6.213720e-04 | 1.308655e+06 |
| 1.280 | ellipse | -8.011280e-03 | 6.202320e-04 | 1.306745e+06 |
| 1.282 | ellipse | -8.087710e-03 | 6.190130e-04 | 1.304844e+06 |
| 1.284 | ellipse | -8.163890e-03 | 6.177180e-04 | 1.302951e+06 |
| 1.286 | ellipse | -8.239840e-03 | 6.163470e-04 | 1.301068e+06 |
| 1.288 | ellipse | -8.315550e-03 | 6.149030e-04 | 1.299194e+06 |
| 1.290 | ellipse | -8.391000e-03 | 6.133850e-04 | 1.297329e+06 |
| 1.292 | ellipse | -8.466210e-03 | 6.117960e-04 | 1.295473e+06 |
| 1.294 | ellipse | -8.541180e-03 | 6.101350e-04 | 1.293625e+06 |
| 1.296 | ellipse | -8.615900e-03 | 6.084050e-04 | 1.291787e+06 |
| 1.298 | ellipse | -8.690370e-03 | 6.066070e-04 | 1.289958e+06 |
| 1.300 | ellipse | -8.764600e-03 | 6.047390e-04 | 1.288137e+06 |

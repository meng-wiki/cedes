# 锯齿：dina 路径不跑 Kadomtsev

写给 Meng。任务 CD-158。只改 `ramp_model: dina`。EXL 的 yaml 和默认锯齿没有动。

`n_matlab_kav.f`（`equil`，3.5 s 以前）在 `q(2) <= q_test` 且 `ntay >= 5` 时调用 `zyb`。这个文件没有给 `q_test` 赋值。正的 q 进不了 `zyb`。

三条 15MA 配置原来写着 `sawtooth.mode: kadomtsev`。这三份只给 dina 路径用，锯齿块已经拿掉，缺省是 `off`。步进里只要 `ramp_model: dina`，也不再进 CEDES 的 Kadomtsev 或 clamp。

`equil2`（3.5 s 以后）不是同一件事。`n_matlab_kav2.f` 在 `q_test <= 0.1` 时把它写成 0.97，`ntay > 10` 且 `q_min <= q_test` 时仍会 `call zyb`。这次没有把 `zyb` 搬过来。3.5 s 以后 DINA 可以混合，CEDES 的 dina 路径不混合。

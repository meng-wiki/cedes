# tp1d — CEDES 干净 1.5D 输运包

> 架构方案：`docs/transport_architecture.md`（v2.0，Architect_Cedes）
> 迁移阶段：M0（当前，纯脚手架）→ M1 源项 providers → M2 求解器 → M3 耦合接入 free_step → M4 模型升级

## 边界（写死，防回归）

1. **numpy-only**：本包内任何文件只依赖 numpy（+ 标准库），不得 `import numba` / `import jax`。
2. **禁 import dmod**：`tp1d/` 内任何文件不得 `import cedes.dmod`；**唯一例外是 `stage.py`**（双向转换 adapter，见方案 §3.5）。
3. **SI 单一内边界**：`SourceSpec` / `TransportState` / `EqGeom` 一律 SI；与 DINA COMMON 的换算（cm / keV / PNOR / 1e19 / 1e20）只发生在 `stage.py` 一处，并被 stage 单测锁死。
4. **求解器 / 账本同源**：求解器只消费 `SourceSet` 合并剖面，账本只读 `SourceSet.sources`，双计 / 漏计在结构上不可能（§3.2）。
5. **本包服务 ITER / dmod 场景**，与 JAX 线（FNO / EXL）独立、不合并（开放决策 O4）。

## 模块布局（方案 §2.2）

```
tp1d/
    stage.py        # 唯一耦合层：DState ↔ TransportState 双向 adapter + CurrentHandoff + dt 建议 + 诊断写回（M0 骨架）
    state.py        # TransportState：rho 网格 + ne/nD/nT/Te/Ti 剖面（SI）        （M0/M2）
    geometry.py     # EqGeom：平衡几何度量提取（纯数据类）                       （M0/M1）
    sources.py      # SourceSpec / SourceSet / Provider 协议 / 注册表 / assemble （M1）
    providers/      # 每源一个文件：nbi/ech/eccd/pellet/gas/alpha/radiation/
                    #   ohmic/exchange/ionization/bootstrap                        （M1）
    coefficients.py # χ_e/χ_i/D/V_pinch/σ：enit_kav 公式 numpy 移植（带 parity） （M2）
    solver.py       # advance()：1.5D 隐式推进（5×5 块三对角）                   （M2）
    limits.py       # 底限/限幅/事件亚步/χ 钳制                                    （M2）
    ledger.py       # SourceSet → 账本行（复用 scripts/source_ledger.py 公式）     （M1）
```

## 当前状态（M0）

- 纯脚手架 + dmod 线冻结（tag `dmod-frozen-m0-baseline`）。
- 除 `stage.py` 的接口签名 + 注释外，无任何实现、零物理改动。
- 当前未 import dmod（`stage.py` 也在 M3 落地时才接入）。

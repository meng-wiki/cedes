# 在 nkuai 上运行 CEDES 集成

本沙箱（Windows）装不了 numba/jax，集成在 nkuai 机器上跑。本地负责写码 + 版本管理，nkuai 负责跑模拟。

## nkuai 环境（已核查 2026-12-18）

| 项 | 值 |
|---|---|
| SSH | `ssh -p 30000 nkuai@10.137.151.35`（免密 key，端口 30000）|
| Python | `python 3.12.3` @ `/home/nkuai/data/workarea/cedes-iter-parity-f6d4/.venv/bin/python` |
| 工作树 | `/home/nkuai/data/workarea/cedes-iter-ecrh-15s`（**无 .git**，是代码工作树）|
| .pydeps | `/home/nkuai/data/workarea/cedes-iter-ecrh-15s/.pydeps` |
| pip | 26.3（可正常补装）|

依赖清单（有 / 缺）：

| 包 | 版本 | 位置 |
|---|---|---|
| numpy | 2.5.4（venv）/ 2.5.5（.pydeps）| 有 |
| scipy | 1.18.1 | 有（venv）|
| pyyaml | 6.0.3 | 有（venv）|
| pandas | 3.1.1 | 有（venv）|
| matplotlib | 3.11.2 | 有（venv）|
| jax | 0.12.0.1 | 有（venv）|
| numba | 0.68.1 | **只在 .pydeps**，venv 无，须 PYTHONPATH 带上 |
| llvmlite | 0.50.0 | **只在 .pydeps**，venv 无 |

结论：依赖齐全，**无缺失**。numba/llvmlite 在 `.pydeps` 而非 venv 标准 site-packages，跑之前必须把 `.pydeps` 加进 `PYTHONPATH`（见下）。若要挪进 venv：`$PY -m pip install "numba==0.68.1"` 即可，但当前 .pydeps 方案已可用，不必动。

## 同步流程（本地 → nkuai）

nkuai **无法访问 github.com**（HTTPS 443 与 SSH 22 均 timeout，已实测）。因此**不走**「本地 push → nkuai pull」，而是：本地 push GitHub 做版本备份，代码同步用 **scp 打包**。

### 1. 本地 push（版本备份，可选但建议）

本地走代理 `127.0.0.1:7897`（W2 已验证）：

```powershell
cd C:\Users\mengwq\.dsh\bot\workspace\cedes
git add -A
git commit -m "描述改动"
# 走代理 + openssl + token 推送到 ecrh-fno-samples 分支
```

### 2. 本地打包（排除大文件与版本）

```powershell
cd C:\Users\mengwq\.dsh\bot\workspace
tar -czf cedes-sync.tar.gz `
  --exclude=cedes/.git `
  --exclude=cedes/__pycache__ `
  --exclude=cedes/runs `
  --exclude=cedes/.pydeps `
  cedes
```

排除说明：`.git`（版本在 GitHub）、`__pycache__`（缓存）、`runs`（67 MB 存点，nkuai 已有）、`.pydeps`（nkuai 有自己的）。

### 3. scp 上传

```powershell
scp -P 30000 cedes-sync.tar.gz nkuai@10.137.151.35:/tmp/
```

### 4. nkuai 解压覆盖（保留 .pydeps 与 runs）

```bash
ssh -p 30000 nkuai@10.137.151.35
cd /home/nkuai/data/workarea/cedes-iter-ecrh-15s
tar -xzf /tmp/cedes-sync.tar.gz --strip-components=1
```

`--strip-components=1` 去掉打包里的 `cedes/` 前缀，直接覆盖工作树；`.pydeps` 和 `runs` 不在包里，原样保留。

## 跑集成

```bash
export PY=/home/nkuai/data/workarea/cedes-iter-parity-f6d4/.venv/bin/python
export ROOT=/home/nkuai/data/workarea/cedes-iter-ecrh-15s
export PYTHONPATH="$ROOT:$ROOT/.pydeps"     # 关键：numba 在 .pydeps
export CEDES_CS1_BURN_START_S=300

# 方式 A：FNO 样本一键脚本（改 fno_te_config.yaml 顶部三键后跑）
$PY run_fno_te.py runs/fno-te/s0001_c0.40_r0.20_p8

# 方式 B：直接跑 15s ECRH 主程序
#   <out_dir> <t_end_ms> <ip_stop> <ckpt_ms> <resume_pkl>
$PY tools/run_15s_ecrh.py runs/test_75_80 75800 0.5 0 runs/ecrh-75-80/state_t75000.pkl

# 方式 C：全放电入口（NBI 33MW + EC 20MW + 加料全开，0-520s 五阶段）
#   源码项时程在 configs/iter_15MA_full_discharge.yaml（case_design §3 五阶段）
#   冷启动（t=2ms 起跑 520s，慢）：用 ckpt_ms=400000 在 400s 存点一次
$PY tools/run_full_discharge.py runs/full_discharge 520000 0.5 400000
#   或从 75s 存点续跑（省掉 0-75s 爬升，推荐）：
$PY tools/run_full_discharge.py runs/full_discharge 520000 0.5 0 runs/ecrh-75-80/state_t75000.pkl
```

跑通标志：日志含 `CS1_BURN_START_S=300.0 scheduled=1` 与 `RESUME ... steps_to_t_end=400 ...`；产出 `te_rho.csv`（400 行 × 100 列，75.002→75.800 s）。

## 收结果

```powershell
scp -P 30000 -r nkuai@10.137.151.35:/home/nkuai/data/workarea/cedes-iter-ecrh-15s/runs/<run_dir> C:\Users\mengwq\.dsh\bot\workspace\cedes\runs\
```

## 注意事项

- nkuai 到 github 全断（443/22），同步只能 scp；本地 git push 仅是版本备份，不参与 nkuai 同步。
- numba 在 `.pydeps`，漏设 `PYTHONPATH` 会在 `import numba` 失败。
- `runs/`（67 MB）与 `.pydeps` 不随代码打包，避免重传与覆盖。
- 补依赖：`$PY -m pip install <pkg>`（nkuai pip 正常，可访问 PyPI）。

#!/usr/bin/env python
"""从 75 s 存点续跑 400 步，生成一组 FNO 的 Te(ρ) 样本。

这是 ``tools/run_15s_ecrh.py`` 的根目录入口。它把「仓库根」和
「仓库根/tools」都放进 ``sys.path``、设好环境变量，再复用原脚本的
``main()``，避免把 436 行逻辑复制一份。存点和运行参数都写死在这里，
本科生只要一条命令：

    python run_fno_te.py runs/fno-te/s0001_c0.40_r0.20_p8

默认读仓库根的 ``fno_te_config.yaml``（可用环境变量
``CEDES_DEPOSITION_YAML`` 覆盖成别处的一份完整 yaml）。想不编辑 yaml、
直接用命令行改三个沉积键：

    python run_fno_te.py runs/fno-te/s0002_c0.40_r0.20_p8 \\
        --center 0.4 --radius 0.2 --power 8

其中 ``--power null`` 表示用 emo.dat 电子表，``--power 8`` 表示常数 8 MW。

三个沉积旋钮既可以是「全程常数」（三个标量键，或上面的命令行覆盖），也可以
通过 yaml 的 ``electron_deposition`` 表做成阶跃保持的时间序列。命令行覆盖
始终是「全程常数」；时间序列表请写在 yaml 里传入（见 docs/fno-te-samples.md）。
"""
from __future__ import annotations

import argparse
import os
import sys

# 1. 定位仓库根，把「仓库根」和「仓库根/tools」都放进 sys.path。
#    tools/ 里有 dmod_run.py 和 run_15s_ecrh.py，缺了它 import 会失败。
ROOT = os.path.dirname(os.path.abspath(__file__))
TOOLS = os.path.join(ROOT, "tools")
for _p in (ROOT, TOOLS):
    if _p not in sys.path:
        sys.path.insert(0, _p)

# 2. 环境变量必须在 import 之前设好，否则不生效。
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMBA_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
# scenario_time 在 import 时读这个值；续跑 75–80 s 必须用 300 s，
# 否则会走 47.192 s 的参考燃尽，加热和控制器都不是这份存点的设定。
os.environ["CEDES_CS1_BURN_START_S"] = "300"

import run_15s_ecrh as R  # noqa: E402  复用其 main() 和全部逻辑

# 续跑 400 步的固定参数，不要改。
T_END_MS = 75800.0    # 结束时刻 75.800 s
IP_STOP = 0.5         # 只在 50 s 前、且 Ip 相对 DINA 参考超 50% 才停
CKPT_MS = 0.0         # 不写新检查点
RESUME_PKL = os.path.join(ROOT, "runs", "ecrh-75-80", "state_t75000.pkl")
DEFAULT_YAML = os.path.join(ROOT, "fno_te_config.yaml")

_DEPOSITION_KEYS = (
    "electron_deposition_center",
    "electron_deposition_radius",
    "electron_deposition_power_MW",
)


def _read_deposition(path):
    """从一份 yaml 里读出三个沉积键的原始字符串值（按行找，不解析 YAML）。"""
    values = {}
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            for key in _DEPOSITION_KEYS:
                if line.startswith(key + ":"):
                    values[key] = line.split(":", 1)[1].strip()
    return values


def _write_per_run_yaml(src, dst, center, radius, power):
    """复制一份完整 yaml，只改三个沉积键，写到 dst。

    未在命令行给出的键，沿用 src（默认 fno_te_config.yaml 或用户覆盖的
    那份 yaml）里当前的值。命令行覆盖是「全程常数」，所以这里同时剥掉
    src 里可能存在的 ``electron_deposition`` 时间序列表，避免表优先于标量。
    """
    cur = _read_deposition(src)
    with open(src, "r", encoding="utf-8") as fh:
        lines = fh.readlines()
    out = []
    skip_table = False
    for line in lines:
        if skip_table:
            # ``electron_deposition:`` 表块内：缩进行继续跳过，顶格非空行结束块。
            if line.strip() != "" and not line[0].isspace():
                skip_table = False
            else:
                continue
        if line.startswith("electron_deposition:") and not line.startswith("electron_deposition_"):
            skip_table = True
            continue
        if line.startswith("electron_deposition_center:"):
            val = center if center is not None else cur["electron_deposition_center"]
            line = f"electron_deposition_center: {val}\n"
        elif line.startswith("electron_deposition_radius:"):
            val = radius if radius is not None else cur["electron_deposition_radius"]
            line = f"electron_deposition_radius: {val}\n"
        elif line.startswith("electron_deposition_power_MW:"):
            val = power if power is not None else cur["electron_deposition_power_MW"]
            line = f"electron_deposition_power_MW: {val}\n"
        out.append(line)
    with open(dst, "w", encoding="utf-8") as fh:
        fh.writelines(out)
    return dst


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="从 75 s 存点续跑 400 步，生成一组 FNO 的 Te(ρ) 样本。",
        epilog="命令行覆盖（--center/--radius/--power）始终是全程常数；"
               "要时间序列表请写在 yaml 的 electron_deposition 表里传入。",
    )
    ap.add_argument("out_dir", help="输出目录，例如 runs/fno-te/s0001_c0.40_r0.20_p8")
    ap.add_argument("--center", default=None,
                    help="电子加热带中心 [0,1]，给了就用它覆盖 yaml 里的值。")
    ap.add_argument("--radius", default=None,
                    help="电子加热带半宽（>=0），给了就用它覆盖 yaml 里的值。")
    ap.add_argument("--power", default=None,
                    help="3.5 s 后电子功率 MW：null 表示用 emo.dat 电子表，数字表示常数 MW。")
    args = ap.parse_args(argv)

    out_dir = os.path.abspath(args.out_dir)
    os.makedirs(out_dir, exist_ok=True)

    # 3. 默认配置指向仓库根的 fno_te_config.yaml；用户已设
    #    CEDES_DEPOSITION_YAML 时不覆盖（与原脚本 deposition_yaml() 一致）。
    src = os.environ.get("CEDES_DEPOSITION_YAML", "").strip() or DEFAULT_YAML
    if args.center is not None or args.radius is not None or args.power is not None:
        # 命令行覆盖：生成 per-run yaml，路径按 docs/fno-te-samples.md 的约定。
        src = _write_per_run_yaml(src, os.path.join(out_dir, "deposition.yaml"),
                                  args.center, args.radius, args.power)
    os.environ["CEDES_DEPOSITION_YAML"] = src

    # 4. 把固定参数交给原脚本的 main()（它从 sys.argv[1:] 读参数）。
    sys.argv = ["run_fno_te.py", out_dir, str(T_END_MS), str(IP_STOP),
                str(CKPT_MS), RESUME_PKL]
    R.main()


if __name__ == "__main__":
    main()

# CEDES

CEDES 是 EXL-50U 平顶段的自由边界、电流驱动放电模拟器，用 Python 和 JAX 在 CPU 上运行。每个 1 ms 物理步同时求解自由边界平衡、未知导体电路和一维电流扩散。温度和密度不求解输运方程，而由一个汤姆孙散射点锚定的解析剖面给出。

当前炮是 14795，从 800 ms 的平衡存点往后演化。

## 运行

依赖：Python ≥ 3.12、JAX、NumPy、SciPy、PyYAML、pandas、matplotlib。开发时再装 pytest。

```bash
python -m venv .venv
.venv/bin/pip install -e ".[dev]"
```

一条命令完成演化和诊断图。三个参数是炮号、起始时刻（ms）、演化长度（ms）：

```bash
export CEDES_PYTHON=/path/to/python   # 省略时使用本机 cedes_gs 虚拟环境
./run.sh 14795 800 100
```

这会读取 `configs/14795.yaml`，从其中的存点推进到 900 ms，并把图写到 `runs/14795_800_900/compare.png`。`runs/` 是本地输出，不进入版本库。

等价的分步命令：

```bash
export JAX_PLATFORMS=cpu
python -m cedes.run configs/14795.yaml --t-end 900 --out runs/14795_800_900
python -m cedes.compare runs/14795_800_900 --config configs/14795.yaml
```

`--t-end` 是绝对结束时刻。`--duration-ms` 是从读入状态起算的长度，两者只给一个。`--resume-from` 可以换成别的存点目录或 `equil.txt`。`--set transport.beta_te=1.2` 在不改文件的情况下覆盖配置；写成 `[[t_ms, 值], ...]` 的量按时间线性插值，区间外保持端点。

```bash
python -m pytest -q
```

## 每一步做什么

1. 用上一步磁轴高度算垂直稳定场电压。
2. 由当前极向磁通确定磁轴和最外闭合磁面，并做一次磁面几何。几何放在 Newton 外面，每毫秒算一次。
3. 由汤姆孙散射得到 \(T_e\)、\(n_e\)、压强梯度 \(p'\) 和平行电导。
4. 把电流扩散对边界磁通的响应冻成两个数 \(a_0\)、\(a_1\)。
5. 用 Newton–Krylov 同时求解等离子体磁通、电流乘子 \(\lambda\) 和未知导体电流。\(FF'\) 用上一个时间步的值。
6. 用收敛的边界磁通完成扩散步，得到新的 \(FF'\)。提交时等离子体磁通、等离子体电流元、未知导体电流和 \(FF'\) 都只混入新值的 25%。

未知量是网格内点上的等离子体磁通（\(63\times127\)）、\(\lambda\)，以及未知导体电流。残差是三块：磁通与泊松解之差、二维等离子体电流与一维扩散电流之差、导体电流与电路右端之差。线性求解用雅可比向量积上的 GMRES，每个 Newton 步一个 40 维循环。线搜索和 Picard 回退都拒绝、状态没有更新时，本次 Newton 停止。整步仍不满足残差阈值时，先关掉时间外推再试一次，然后把这一毫秒拆成两个 0.5 ms。

## 平衡

工作变量是 \(\psi=R A_\varphi\)，单位 Wb/rad。\(I_p>0\) 时磁轴上 \(\psi\) 最大。网格 \(65\times129\)，\(R\in[0.05,2.5]\,\mathrm{m}\)，\(Z\in[-2,2]\,\mathrm{m}\)。

力平衡写成

\[
\Delta^*\psi=-\mu_0 R J_\varphi,\qquad
J_\varphi=R p'+\frac{FF'}{\mu_0 R}.
\]

电流只分布在最后闭合磁面内。演化时 \(p'\) 由输运固定，\(\lambda\) 只乘 \(FF'\)。用存点做静态复现时，\(\lambda\) 乘整份电流。

总磁通是等离子体贡献加外场。外场由 13 个回路电流和被动导体电流经格林函数表给出。等离子体磁通在固定边值下用五点差分求解。

边界磁通 \(\psi_B\) 取限制器采样和等离子体一侧 X 点磁通的光滑最大值（对数求和指数，温度 \(10^{-4}\,\mathrm{Wb/rad}\)）。Newton 内部冻结等离子体区域；磁轴固定在本步开始时所在的网格节点上，只用该节点的局部二次拟合。剖面按 \(s=\sqrt{\psi_N}\) 制表，轴附近改读

\[
s_{\mathrm{eff}}=\sqrt{\psi_N+s_c^2\mathrm{e}^{-\psi_N/s_c^2}},\qquad s_c=0.06,
\]

以免 \(dj/d\psi\) 在轴上发散。最外闭合磁面沿磁轴发出的射线追踪，只取 \(\psi_N\) 第一次到达边界的交点。

## 电路

导体电流满足

\[
M_{ee}\dot I_e+R_e I_e=V_e-M_{ey}\dot I_y,
\]

时间离散用隐式欧拉。电感和电阻都按单匝归一，\(R_{1\mathrm{turn}}=R_{\mathrm{phys}}/N^2\)，送进回路的电压同样除以匝数。

回路 1–11 的电流由实验给定，只通过 \(\Delta I/\Delta t\) 出现在右端。回路 12 是垂直稳定场，电压由 PID 给出。回路 13 短接。被动导体电压为 0。这些未知电流与 \(\psi\)、\(\lambda\) 在同一次 Newton 里求解。等离子体电流元是 \(J_\varphi\Delta R\Delta Z\)。

垂直稳定的误差是 \(z_{\mathrm{ref}}-Z_A\)，死区 1 mm。比例、积分、微分都作用在这个误差上；微分先按毫秒差分，再经 6 ms 低通。物理电压限在 \(\pm150\,\mathrm{V}\)，并限制每毫秒的变化。电压在本步 Newton 之前算完。系数在 `configs/14795.yaml` 的 `vs_pid` 段。

## 电流扩散

未知量是均匀环向磁通坐标 \(\rho\) 上的 \(u=-\sigma\psi\)，\(\sigma=\mathrm{sign}(I_p)\)，共 65 个节点。边缘是 Dirichlet 条件 \(u_b=-\sigma\psi_B\)。非感应电流和自举电流目前为 0。

控制体离散为

\[
m_j\frac{u_j^{n+1}-u_j^n}{\Delta t}-(Q_{j+1/2}-Q_{j-1/2})=a_j.
\]

\(m_j\) 是系数 \(C\) 的控制体积分。扩散通量 \(Q=K\partial u/\partial\rho\) 用新时刻，隐式。压缩项 \(a_j\) 用旧时刻，显式。系数由本步几何冻结：

\[
C=\frac{2\sigma_\parallel\rho\Phi_b}{F^2},\qquad
K=\frac{\pi q D}{\mu_0|F|\rho\Phi_b},\qquad
D=\oint\frac{|\nabla\psi|}{R}\,\mathrm{d}l.
\]

\(F=RB_\varphi\)，\(\Phi_b\) 是边界环向磁通。平行电导 \(\sigma_\parallel\) 不要和电流方向 \(\sigma\) 混用。

边界值到总电流是精确的仿射关系 \(I_p=\sigma(a_0+a_1 u_b)\)，由同一几何下的两次三对角求解得到。收敛后再由环向电流的控制体差分恢复

\[
FF'=\mu_0\frac{\langle j/R\rangle-p'}{\langle R^{-2}\rangle}.
\]

这条新的 \(FF'\) 不进入本步平衡。

## 输运

不求解能量方程或粒子方程。唯一的汤姆孙散射点在 \((R,Z)=(0.80,-0.02)\,\mathrm{m}\)。测量先用宽度 12 ms 的高斯权重做局部直线拟合，再把这个固定的空间点映到当前平衡的 \(\rho\) 上。剖面是

\[
X(\rho)=X_e+(X_0-X_e)(1-\rho^\alpha)^\beta.
\]

中心值由散射点反解，使剖面上这一点等于平滑后的测量。电子温度的 \(\alpha\)、\(\beta\) 在炮配置里，可以是常数或时间表，要求 \(\alpha\ge2\)、\(\beta\ge1\)，否则 \(p'\) 在磁轴或边界发散。密度用 \(\alpha=2\)、\(\beta=1\)，边界是中心的 0.4。电子温度边界是 20 eV。

离子温度取 \(0.6\,T_e\)。有效电荷固定为 2.5，杂质电荷数取 5。压强是

\[
p=e f_p n_e T_e,\qquad
f_p=1+\frac{T_i}{T_e}\left(\frac{n_i}{n_e}+\frac{n_Z}{n_e}\right)=1.42,
\]

其中 \(e\) 是元电荷，\(T_e\) 用 eV，\(n_e\) 用 \(\mathrm{m}^{-3}\)，因此 \(p\) 的单位是 Pa。再换成对极向磁通的导数 \(p'=\mathrm{d}p/\mathrm{d}\psi\)。存点里的 \(p'\) 在前 5 ms 过渡到这个动理学值。\(\lambda\) 不乘 \(p'\)。

平行电导用 Sauter、Angioni 和 Lin-Liu（1999）：

\[
\sigma_\parallel=\sigma_{\mathrm{scale}}\,\sigma_{\mathrm{Sp}}\,f_{\mathrm{corr}}.
\]

捕获份额用低环径比圆截面公式，系数和 \(Z_{\mathrm{eff}}=2.5\) 在 `configs/resistivity_sauter.yaml`。\(\sigma_{\mathrm{scale}}\) 在炮配置的 `transport.sigma_scale`，按时间线性插值。它只乘电导，不改散射锚点和压强。

## 目录

| 路径 | 内容 |
| --- | --- |
| `cedes/equilibrium/` | 自由边界、临界点、Newton–Krylov、磁面几何 |
| `cedes/cde/` | 电流扩散 |
| `cedes/transport/` | 规定剖面和 Sauter 电导 |
| `cedes/coupling/` | 时间步和放电状态 |
| `cedes/control/` | 垂直稳定 PID |
| `configs/14795.yaml` | 炮配置：时间窗、线圈、PID、剖面和电导乘子 |
| `data/exl50u/` | 装置、实验、存点、参考演化和格林函数缓存 |

诊断图是 2×3：\(I_p\)、\(R_{\mathrm{in}}/R_{\mathrm{out}}\)、\(Z_A\)、拉长比、\(T_{e0}\)、\(\sigma_{\mathrm{scale}}\)。\(I_p\) 和 \(Z_A\) 对照实验，\(R\) 和拉长比对照 EFIT，\(T_{e0}\) 旁边的点是散射测量。

# CEDES

> **本分支 `ecrh-fno-samples`**：生成 ITER 15 MA 平顶段（75→75.8 s）的 FNO Te(ρ) 训练样本。
> 本科生快速开始请看 **[RUN_FNO_TE.md](RUN_FNO_TE.md)**，一条命令跑通。
> 下方的 EXL-50U 14795 说明是其他分支/历史内容，与本分支无关。

## 沉积旋钮（时间序列表）

电子加热沉积有三个旋钮——带中心 `center`、半宽 `radius`、电子功率 `power_MW`——写在
[`fno_te_config.yaml`](fno_te_config.yaml) 顶部。默认是 `electron_deposition` 时间表
（**阶跃保持**，`time_s` 单位秒、严格递增）：

```yaml
electron_deposition:
  time_s: [75.0, 75.4, 75.8]
  center: [0.0, 0.4, 0.4]
  radius: [0.33333, 0.2, 0.2]
  power_MW: [null, 8.0, 8.0]         # null=该段用 emo.dat 表；数字=该段常数 MW
```

要「全程常数」，也可以用三个标量键：

```yaml
electron_deposition_center: 0.0
electron_deposition_radius: 0.33333
electron_deposition_power_MW: null   # null = 用 emo.dat 电子表
```

完整说明见 **[docs/fno-te-samples.md](docs/fno-te-samples.md)** 的「时间序列表」一节。

---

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

JAX 编译结果默认缓存在 `~/.cache/cedes/jax_cache`，第二次启动时首步的编译时间约减半；`CEDES_JAX_CACHE=0` 关闭。

## 每一步做什么

1. 用上一步磁轴高度算垂直稳定场电压。
2. 由当前极向磁通确定磁轴和最外闭合磁面，并做一次磁面几何。几何放在 Newton 外面，每毫秒算一次。
3. 由汤姆孙散射得到 \(T_e\)、\(n_e\)、压强梯度 \(p'\) 和平行电导。
4. 把电流扩散对边界磁通的响应冻成两个数 \(a_0\)、\(a_1\)。
5. 用 Newton–Krylov 同时求解等离子体磁通、电流乘子 \(\lambda\) 和未知导体电流。
6. 用收敛的边界磁通完成扩散步，得到新的 \(FF'\)。
7. `solver.outer: anderson`（14795 的默认）：把第 2–6 步看成映射 \(x\mapsto G(x)\)，\(x=(\psi_{\mathrm{pl}},\ \text{未知导体电流},\ FF')\)，用 Anderson 加速（Walker 和 Ni 2011，\(m=4\)，阻尼 0.5）迭代到不动点，\(FF'\) 在迭代内更新。初值由前两步线性外推，其中 \(FF'\) 取上一步不动点（锯齿钳制之前）的值：钳制只作用在提交的 \(u\) 上，外迭代反正会回到未钳制的不动点，从钳制后的值出发要多走一两轮。被接受的一轮若只差 Newton 精度，补解时沿用这一轮的 mask、几何、剖面和扩散响应，只重跑 Newton。收敛判据是各块相对残差小于 `outer_tol`，并且相邻两次求值的 \(I_p\) 变化和磁轴位移在门限内。中间轮次的 Newton 最多 `outer_newton_iter` 次，被接受的一轮解到 `tol`。收敛后完整提交。未收敛但残差不超过 `outer_accept` 时照常提交，并在 `outer_conv` 列记为停滞；超过时先改用阻尼 Picard，仍不行就把这一毫秒拆成两半。每步输出 `n_outer`、`outer_conv`、`outer_res`、`picard` 和 `n_newton_tot`。
   `solver.outer: legacy` 保留旧行为：只走一遍，\(FF'\) 用上一个时间步的值，提交时等离子体磁通、电流元、未知导体电流和 \(FF'\) 都只混入新值的 `commit_mix`（25%）。这相当于给电路加了约 4 ms 的人为时间常数。
8. 锯齿（`sawtooth.mode: clamp`）：扩散解的 \(q=\rho\Phi_b/(\pi|\partial u/\partial\rho|)\) 在最内半节点低于 `q_thr`（0.97）时，把 \(q<1\) 区内的梯度按 \(q/q_{\mathrm{after}}\) 缩放，再从混合半径向内重建 \(u\)。混合半径外的梯度不变，所以那里的包络电流和 \(I_p\) 不变，区内 \(q=1\)。`te_shape: ohmic` 时，混合半径内的 \(\chi_e\) 乘以 `chi_mix`，把 \(T_e\) 拉平。`off` 关闭。
   `kadomtsev`（14795 的默认）：同样在 \(q_0<q_{\mathrm{thr}}\) 时触发；可选地还要求 \(q=1\) 面上的剪切 \(s_1=\rho\,\mathrm{d}q/\mathrm{d}\rho\ge s_{\mathrm{crit}}\)（Porcelli 型判据的最简形式），否则 \(q=1\) 半径很小，电流几乎每毫秒就重新峰化一次。崩塌时对 \(m=n=1\) 的螺旋通量 \(\chi=\psi-\Phi/2\pi\)（在 \(q=1\) 面取极大）做完全重联（Kadomtsev 1975）：\(q=1\) 面两侧 \(\chi\) 相等的两个磁面 \(\rho_a<\rho_1<\rho_b\) 合成一个磁面，保留它们的 \(\chi\)，并包住两者之间的环向通量，\(\rho_{\mathrm{new}}^2=\rho_b^2-\rho_a^2\)。混合半径是 \(\chi\) 回到轴上值的位置。混合半径外 \(u\) 不变，所以那里的包络电流、\(I_p\) 和边界值守恒；区内 \(\chi\) 单调，因而 \(q\ge1\)。\(T_e\)（`te_shape: ohmic`）和 \(n_e\) 的归一化形状在混合半径内拉平到体积平均（\(\int f\,\mathrm{d}V\) 守恒，边缘用 tanh 平滑），幅值仍由散射点锚定。之后 \(T_e\) 形状按 `te_shape_tau_ms` 回到欧姆形状，\(n_e\) 形状按 `ne_relax_ms` 回到 \((\alpha,\beta)\) 形状，形成锯齿的升温段。

未知量是网格内点上的等离子体磁通（\(63\times127\)）、\(\lambda\)，以及未知导体电流。残差是三块：磁通与泊松解之差、二维等离子体电流与一维扩散电流之差、导体电流与电路右端之差。线性求解用雅可比向量积上的 GMRES，每个 Newton 步一个 40 维循环；每个 Newton 步只用 `jax.linearize` 线性化一次，GMRES 的每次乘积只算切映射，不再重算整份残差。线搜索和 Picard 回退都拒绝、状态没有更新时，本次 Newton 停止。整步仍不满足残差阈值时，先关掉时间外推再试一次，然后把这一毫秒拆成两个 0.5 ms。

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

以免 \(dj/d\psi\) 在轴上发散。最外闭合磁面沿磁轴发出的射线追踪，只取 \(\psi_N\) 第一次到达边界的交点。每条射线先按 256 点步进定出第一个交点所在的区间，各内层磁面的半径再从步进样本的割线初值出发，用双三次插值的解析梯度做 Newton 求根；步子越出区间时退回二分，到步长小于 \(10^{-13}\) m 为止（一般 4–6 次，旧做法是 40 次二分）。

## 电路

导体电流满足

\[
M_{ee}\dot I_e+R_e I_e=V_e-M_{ey}\dot I_y,
\]

时间离散用隐式欧拉。电感和电阻都按单匝归一，\(R_{1\mathrm{turn}}=R_{\mathrm{phys}}/N^2\)，送进回路的电压同样除以匝数。

回路 1–11 的电流由实验给定，只通过 \(\Delta I/\Delta t\) 出现在右端。回路 12 是垂直稳定场，电压由 PID 给出。回路 13 短接。被动导体电压为 0。这些未知电流与 \(\psi\)、\(\lambda\) 在同一次 Newton 里求解。等离子体电流元是 \(J_\varphi\Delta R\Delta Z\)。

垂直稳定的误差是 \(z_{\mathrm{ref}}-Z_A\)，可设死区 `deadband_m`（14795 为 0）。比例、积分、微分都作用在这个误差上；微分先按毫秒差分，再经 `deriv_tau_s` 低通（14795 为 1 ms）。物理电压限在 \(\pm150\,\mathrm{V}\)，并限制每毫秒的变化。默认情况下，电压在本步 Newton 之前由上一步的 \(Z_A\) 算完，相当于 1 ms 的测量延迟。`vs_pid.implicit: true`（只在 `solver.outer: anderson` 时生效）把线圈电压放进外迭代的不动点，用当前迭代的 \(Z_A\) 求值，从而去掉这个延迟；`implicit: newton`（14795 的设置）改为把控制律放进耦合 Newton 的残差，每轮电路和控制一起解到收敛，但要求控制律连续（死区边缘的电压跳变会让停在边缘的步无解）；真实控制器的延迟远小于 1 ms。去掉 25% 提交混合后，垂直模的增长时间只有几 ms，显式 PID 在 14795 的约 1090 ms 之后失稳，所以 14795 打开了隐式形式。`vs_pid.kick_v` 是叠加在 PID 输出上的开环电压时间表，用来做阶跃响应测试。系数在 `configs/14795.yaml` 的 `vs_pid` 段。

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

`legacy` 模式下这条新的 \(FF'\) 不进入本步平衡；`anderson` 模式下它是外迭代的一个分量。

## 输运

不求解能量方程或粒子方程。唯一的汤姆孙散射点在 \((R,Z)=(0.80,-0.02)\,\mathrm{m}\)。测量先用宽度 12 ms 的高斯权重做局部直线拟合，再把这个固定的空间点映到当前平衡的 \(\rho\) 上。剖面是

\[
X(\rho)=X_e+(X_0-X_e)(1-\rho^\alpha)^\beta.
\]

中心值由散射点反解，使剖面上这一点等于平滑后的测量。

电子温度形状由 `transport.te_shape` 选择。`ohmic`（14795 的默认）求准稳态电子热平衡

\[
-\frac{1}{V'}\frac{\mathrm{d}}{\mathrm{d}\rho}\left(V'\langle|\nabla\rho|^2\rangle\,e n_e\chi_e\frac{\mathrm{d}T_e}{\mathrm{d}\rho}\right)=(1-f_{\mathrm{rad}})Q_{\mathrm{OH}},\qquad
Q_{\mathrm{OH}}=\frac{\langle j_\varphi/R\rangle^2}{\sigma_\parallel\langle R^{-2}\rangle},
\]

其中 \(\chi_e=C\,(1+c\rho^2)\)，\(V'\langle|\nabla\rho|^2\rangle=2\pi^2 q\oint R|\nabla\psi|\mathrm{d}l/(\rho\Phi_b)\)。轴上零通量、边界 \(T_e=20\) eV 时方程是对封闭功率的一次积分，\(T_e-T_e(1)=\Theta(\rho)/C\)。\(\Theta\) 给出形状，散射点唯一定出 \(C\)，所以不需要外部源项；均匀的 \(f_{\mathrm{rad}}\) 只改变 \(C\)。形状按 `te_shape_tau_ms` 做一阶松弛。每步输出 \(c\)、\(C\)（`chi0`，m²/s）、峰化度 \(T_{e0}/\langle T_e\rangle_V\)（`te_peak`）和 \(\tau_E=W/P_{\mathrm{OH}}\)（`tau_e_ms`）。

`analytic` 保留原来的解析族，电子温度的 \(\alpha\)、\(\beta\) 在炮配置里，可以是常数或时间表，要求 \(\alpha\ge2\)、\(\beta\ge1\)，否则 \(p'\) 在磁轴或边界发散。密度用 \(\alpha=2\)、\(\beta=1\)，边界是中心的 0.4。电子温度边界是 20 eV。

`transport.profiles: ts_fit` 不用上面的形状和单点反解。15 道汤姆逊散射（R = 0.8 m，Z 从 +0.10 到 −0.46 m）先由一次 CEDES 运行的平衡映到 ρ_tor（`transport.ts.channels`，√ψ_N 记在 `profiles.npz` 的 `s_ch`），再按

\[
X(\rho)=X_e+(X_0-X_e)(1-\rho^\alpha)^\beta
\]

对 Te、ne 各自做误差加权拟合（`python -m cedes.transport.ts_fit`）。表在 `transport.ts_profile.table`，时间上对剖面线性插值，端点之外保持端点值。空心的拟合（X(0) 低于 X(1)，或低于 ρ<0.4 保留点中位数的 80%）换成保留点中值的平坦剖面。`point` 是原来的单点归一。

`transport.profiles: ts_interp` 不做拟合。同一条弦的保留点按 ρ 分段线性插值，最内一个结点以内保持该结点的值且斜率为 0，ρ = 1 处取 `ts_profile.edge_te_eV` / `edge_ne`（默认 0）。测量时刻之间各道线性插值。开关 1 之后，每一步用上一步已经接受的自由边界磁面把 15 道的 (R, Z) 换成 ρ_tor，再插值。同一步的外迭代不重算这 15 个 ρ。平顶上外半径变了，下一步跟着上一步的磁面走，不用 `runs/base_<shot>` 存下来的单点剖面。开关 1 交接得到的平衡是爬升第一步的上一步。还没有上一步自由边界磁面时（阶段 A/B 和 C0 不用这 15 道；未传入 ρ 的调用，包括单元测试）沿用 `ts_profile.rho`（`rho_<shot>.npz`）。坏点规则在 `cedes/transport/ts_interp.py`：非有限或非正、相对不确定度 > 0.5、Te > 3 keV、√ψ_N > 1、Δρ ≤ 0.22 内偏离邻域中位数超过 max(4 σ_邻, 50 %)（最多三点，用邻点的不确定度）、Δρ ≤ 0.02 的同磁面道按逆方差合并。Te 的空心弦（ρ < 0.35 与 ρ > 0.45 各至少三点且内侧中位数低于外侧的 80%，或最低 ρ 的三分之一低于其余点中位数的 80%）整时刻改成保留点的中位数，仍在 ρ = 1 落到边界值。已有 ρ ≤ 0.92 的点时，更靠边界的点不作结点，避免温度在一个网格里掉到 0；弦全部落在 ρ > 0.92 时剖面取这些点的中位数并且不再加边界梯度。求解器再把 Te 托在 `te_edge_eV`、ne 托在 10¹⁷ m⁻³，托住的地方导数为 0。五炮配置目前用这个模式；`ts_fit` 仍可通过 `profiles: ts_fit` 选用。

离子温度取 \(0.6\,T_e\)。有效电荷固定为 2.5，杂质电荷数取 5。压强是

\[
p=e f_p n_e T_e,\qquad
f_p=1+\frac{T_i}{T_e}\left(\frac{n_i}{n_e}+\frac{n_Z}{n_e}\right)=1.42,
\]

其中 \(e\) 是元电荷，\(T_e\) 用 eV，\(n_e\) 用 \(\mathrm{m}^{-3}\)，因此 \(p\) 的单位是 Pa。再换成对极向磁通的导数 \(p'=\mathrm{d}p/\mathrm{d}\psi\)。存点里的 \(p'\) 在前 5 ms 过渡到这个动理学值。\(\lambda\) 不乘 \(p'\)。

自举电流（`cde.bootstrap: sauter | redl`，默认 false）作为非感应源进入电流扩散：\(\langle j_{bs}\cdot B\rangle=-Fp_e[L_{31}(p/p_e)\,\mathrm{d}\ln p/\mathrm{d}\psi+L_{32}\,\mathrm{d}\ln T_e/\mathrm{d}\psi+L_{34}\alpha(1-R_{pe})/R_{pe}\,\mathrm{d}\ln T_i/\mathrm{d}\psi]\)，系数取 Sauter 等（1999，α 按 2002 勘误）或 Redl 等（2021），捕获份额用平衡的精确磁面平均 \(f_t\)。环向电流 \(I_{bs}=(1/2\pi)\int\langle j_{bs}\cdot B\rangle F\langle R^{-2}\rangle/\langle B^2\rangle\,\mathrm{d}V\)，按控制体写成 \(s_j=\Delta I_j/F_j\)；欧姆加热只计感应电流。每步输出 `i_bs`、`f_bs`。

平行电导用 Sauter、Angioni 和 Lin-Liu（1999）：

\[
\sigma_\parallel=\sigma_{\mathrm{scale}}\,\sigma_{\mathrm{Sp}}\,f_{\mathrm{corr}}.
\]

捕获份额用低环径比圆截面公式，系数和 \(Z_{\mathrm{eff}}=2.5\) 在 `configs/resistivity_sauter.yaml`。\(\sigma_{\mathrm{scale}}\) 在炮配置的 `transport.sigma_scale`，按时间线性插值，只在 `ip_fit: off` 时使用。它只乘电导，不改散射锚点和压强。

### 解释模式与预测模式

顶层 `mode` 选择两种用法：

- `interpretive`（默认）：`ip_fit` 用实验 \(I_p\) 慢拟合一个标量（见下一节），用于离线标定和诊断。
- `predictive`：完全不读实验 \(I_p\)。实验数据经 `NoIpExperiment` 包装后才进入时间步，任何读取 `Ip` 的代码都会抛出 `IpAccessError`（`tests/test_predictive.py` 检查这一点，并验证把实验 Ip 换成 NaN 后结果逐位不变）。标量由闭合模型 `closure.params` 给出，\(I_p\) 由电路和电流扩散自由演化。新炮预测和 RL 训练用这个模式。

闭合模型（`cedes/closure.py`）是 \(k_\sigma=c_0+c_{\mathrm{ecrh}}P_{EC}(t)+c_{\mathrm{cd}}P_{CD}(t)+c_{n}(n_{e,ts}/10^{19}-n_{\mathrm{ref}})+c_T(T_{e,ts}/\mathrm{keV}-T_{\mathrm{ref}})\)，并限在上下限内。ECRH 输入是 \(P_{EC}(t)=\sum_{ch}P_{ch}\,\mathrm{on}_{ch}(t)\)：只有 ECRH0（额定 160 kW，发射角 10°）和 ECRH3（240 kW，30°）进入等离子体，开关由炮文件的 \(|U_K|>10\) kV 且 \(|U_A|>5\) kV 判定，再经因果一阶滞后。可选的 `eccd` 特征把各通道按 \(\sin\theta\) 加权，作为电流驱动效率随发射角变化的最简标度。ECRH 系数默认不加符号约束：散射点在磁轴附近，中心加热会抬高锚定的 \(T_e\)，等效电导修正可以是任一符号（`--nonneg-ecrh` 可打开约束）。可选的 `ec_heating` 把 \(P_{EC}\) 以高斯沉积计入欧姆形状的功率平衡。标定：

```bash
python -m cedes.run configs/14795.yaml --t-end 1200 --set ip_fit.scalar=sigma_corr --out runs/interp
python -m cedes.calibrate runs/interp --window 800 1200 --features ecrh ne --out configs/closure_14795.yaml
python -m cedes.run configs/14795.yaml --t-end 1200 --set mode=predictive --out runs/pred
```

`cedes.calibrate` 用岭回归（截距不惩罚，特征标准化），ECRH 系数约束为非负。可以给多个解释模式运行（多炮）合并标定；这时滞后时间和正则权重由留一炮交叉验证选出，单个运行时按四个连续时间块交叉验证。跨炮预测时，应当用留一炮交叉验证来决定保留哪些特征：14793、14795 上 ne 项会使留一炮误差变差（两炮的系数符号相反），ECRH 项与常数基本持平。特征按预测步完全相同的方式重建。`run` 会写出 `config_effective.json`，`compare` 和 `calibrate` 都读它。

### Ip 拟合

`ip_fit` 打开时，一个随时间变化的标量慢拟合实验 \(I_p\)，替代手调的 \(\sigma_{\mathrm{scale}}\) 表（\(Z_{\mathrm{eff}}\) 仍固定为 2.5）。可选标量（`ip_fit.scalar`）：

- `chi_shape`（默认）：拟合 \(\chi_e\propto1+c\rho^2\) 中的 \(c(t)\)，需要 `te_shape: ohmic`。单点测量约束不了峰化度，由 \(I_p\) 来约束。
- `sigma_corr`：电导修正因子 \(k_\sigma(t)\)，相当于自动调节的 \(\sigma_{\mathrm{scale}}\)。
- `i_ni`：非感应电流 \(I_{\mathrm{NI}}(t)/|I_p^{\mathrm{exp}}|\)，沉积按 \(\rho\) 的高斯分布（`ni_rho0`、`ni_width`），写进电流扩散源项；欧姆加热只计感应部分。

\(I_p\) 通过电阻性电路响应这些标量，近似一个积分环节。控制器用速度型 PI：先对相对误差做 5 ms 低通，增益为 \(1/(S\tau_{\mathrm{fit}})\)，积分时间 \(4\tau_{\mathrm{fit}}\)，并带上下限和限速。它不把 \(I_p\) 硬钉在实验值上。拟合值写进 `fit` 列，作为“缺失物理”的诊断量。

诊断图是 2×3：\(I_p\)、\(R_{\mathrm{in}}/R_{\mathrm{out}}\)、\(Z_A\)、拉长比、\(T_{e0}\)、\(\sigma_{\mathrm{scale}}\)。\(I_p\) 和 \(Z_A\) 对照实验，\(R\) 和拉长比对照 EFIT，\(T_{e0}\) 旁边的点是散射测量。

## 启动段：相 A（线圈充磁）

CEDES 时间 = 实验时间 \(t_{exp}\) + 500 ms。相 A 从 CEDES 0 ms 算起，那时没有等离子体，被动电流取 0。

```bash
python -m cedes.startup configs/14795.yaml --out runs/startup_14795 --svg runs/startup_14795/svg
```

- **电路**：线圈 1–11 和 VS（回路 12，`VS_IEXP`×4 匝）用测量电流；回路 13（PF13/14，短接）和 180 个被动导体解 \(M_{uu}\dot I_u+R_uI_u=-M_{uk}\dot I_k\)。隐式欧拉，dt=1 ms，\(M_{uu}+\Delta tR_u\) 只分解一次，`lax.scan` 推进；520 步约 0.2 s。`startup.r_scale` 是被动电阻倍率。
- **合成 Ip**：CEDES 的 \(I_p\) 只指等离子体电流。IP_EXP 很可能是真空室内 Rogowski 的读数，含被它包围的导体中的涡流，所以比较时用 \(I_p^{synth}=I_p+\sum_jw_jI_{pass,j}\)。路径已知时 \(w\) 是 0/1 包围掩码（被路径切开的导体取包围的丝比例），由 `startup.sensor.mask` 给出（`indices`、`names`、`groups` 或 `contour`）；不给时退回全局 \(k\)，只在击穿前窗口（\(t_{exp}\) −500 → −192 ms，\(I_p=0\)）拟合。PF11/12、PF13/14 反向串联，净电流为零，不进传感器。`summary.json` 同时列出按几何分组（内柱、内角、上下板、外角、外壁）的掩码在单位权重下的 R²，供判断路径。解释模式的驱动量 `ip_plasma` = IP_EXP − 拾取，预测模式下读不到。
- **数据清洗**：`experiment.ip_cleaning` 取 `none`（默认）、`zero_pre`（\(t_{exp}<0\) 置零）、`subtract`（全程减去击穿前均值）或 `auto`（看放电结束后 Ip 回到偏置还是回到 0）。只用于 \(t_{exp}<0\) 有装置启动偏置的炮；清洗过的炮不能用来标定拾取。
- **真空场诊断**：\(|B_p|\) 最小值和位置、限制器内中位数，中平面 \(B_z\) 和衰减指数，探测点的环电压、\(E_\phi\)、\(E B_\phi/B_p\)，以及沿磁力线到限制器的连接长度 \(L_c\)（RK4 追踪）。EC 共振层按 \(B=F/R\) 计算，ECRH0 取 28 GHz、ECRH3 取 50 GHz（`startup.ecrh.freq_ghz`）。
- **0D 击穿判据**：ECR（有 EC 功率，且已开通道的一次或二次共振层落在限制器内）；欧姆（某个预充气压下 Townsend \(\alpha L_c\ge1\)，并且 Lloyd 条件 \(E B_\phi/B_p\ge1\) kV/m）。CS 爬升段的环电压在 3 mPa 下能满足 Townsend，但 \(E B_\phi/B_p\) 只有 50–100 V/m，所以只看 Townsend 会误判。数据事件：ECRH 打开（相 A→B1），以及 CS 平台最大值之后电流下降快于 100 kA/s（B1→B2）。

### 真空室与传感器标定（S2）

```bash
python -m cedes.startup.vessel configs/14795.yaml --out runs/s2_vessel --svg runs/s2_vessel
```

180 个被动导体按表中电阻反算的电阻率分成 Inconel（中心柱，74 个，1.29 μΩ·m）和 316L（106 个，0.79 μΩ·m）。每种材料一个电阻倍率 \(s_{Inc}\)、\(s_{SS}\)（0.5–1.5），传感器每种材料一个权重：\(I_p^{synth}=I_p+k_{in}\sum_{Inc}I_j+k_{out}\sum_{SS}I_j\)。给定倍率时权重由非负最小二乘求出；倍率在 14793/4/5 的击穿前窗口上对拾取残差做网格搜索加 L-BFGS-B 细化，并对 CS 上升段 \(\Sigma I_{ves}\) 峰值加 120±25 kA 的软约束。结果 \(s_{Inc}=0.809\)、\(s_{SS}=0.822\)、\(k_{in}=0.0717\)、\(k_{out}=0.1542\)，写在各炮配置的 `startup.vessel` 和 `startup.sensor.material` 中；开发炮拾取 R² 0.975–0.978，留出炮（14488、14636、14642、15723）0.915–0.981，单炮各自标定的离散度 <10%。来源与数值见 `data/exl50u/machine/SOURCES.md`。

### 相 B：种子电流与 0D（S3，解释模式）

配置里有 `startup.phase_b` 时，`python -m cedes.startup` 在相 A 之后接着算相 B，写 `phase_b.csv`。

- **击穿时刻**：取 ECRH 打开（ECR 击穿）。ECRH 单独维持的 200 ms 内 IP_EXP − 拾取已有 5–13 kA（开放场电流），所以等离子体从这时起进入电路，不等 CS 下摆。
- **种子电流**（`seed_current.py`）：限制器内的高斯环电流，\(\sigma\)=0.12 m，中心在 RP/Z_EXP 有效（0.45<RP<0.9 m、\(|Z|\)<0.15 m，连续 3 ms）后取测量值，此前取 (0.6, 0) m。与导体的互感 \(M_{ep}=M_{ey}w\)，电路右端加 \(-\Delta(M_{ep}I_p)\)。
- **电流**：\(I_p\) = IP_EXP − 拾取；拾取用本次运行（含等离子体感应）的被动电流，与电路迭代到不动点（3–5 次，变化 <1 A）。等离子体使 520 ms 的被动电流和减小 5–11 kA。
- **0D**（`zerod.py`）：\(n_e\)、\(T_e\)、中性原子 \(n_0\) 三个量，Voronov 电离率、NRL Spitzer 电阻、IPB98(y,2) \(\tau_E\)、固定 \(\tau_p\) 和再循环系数，BDF 积分对数变量。解释模式下不反馈到 \(I_p\)，只给 \(n_e\)、\(T_e\) 的量级。预充气压没有测量，取 0.3、1、3 mPa 三档；520 ms 时 3 mPa 一档的 \(n_e\) 在三炮上为 TS 的 1.05–1.69 倍，\(T_e\) 偏高 2.1–2.4 倍（0D 是体平均，没有补气）。

### 初始平衡与开关 1（S4）

```bash
python -m cedes.startup.rampup configs/14795.yaml --out runs/rampup_14795 --t-end 530
```

驱动依次做相 A/B（Δt 0.5 ms，`rampup.ab_dt_ms`）、开关 1 探测、C0 交接，然后用平顶段的 `coupling.step.advance` 往后推进；爬升段只在配置上不同：`rampup.step` 合并进本炮配置后作为步配置（λ 容差 0.5、Ip 范围 5–800 kA、558 ms 前 VS 用测量电流），步长按 2% Ip 变化自适应（0.25–1 ms，不收敛减半）。

- **C0**（`initial_eq.py`）：\(p'=c_p(1-s^2)\)、\(FF'\propto(1-\psi_N^2)^\gamma\)。从种子电流的磁通出发，在 40 kA（或临界电流）处求静态自由边界解，再按 1.12 倍的电流阶梯延拓到目标；\(c_p\) 每次最多放大 3 倍，直到轴上压强等于 TS 的 \(n_eT_e(1+T_i/T_e)\)（14795 上约 29 Pa）；\(\gamma\) 用割线法调到电流质心等于 RP。
- **开关 1 判据**（`switching.py`，在 14795 上定后冻结）：\(I_p\ge\max(I_{crit},30\,\mathrm{kA})\)，闭合面积 ≥0.3 m²，磁轴离限制器 ≥10 cm，Newton ≤15 次，\(0.2\le\lambda\le5\)，±5% \(I_p\) 扰动仍有解且磁轴移动 <10 cm，RP 有效且电流质心与 RP 相差 <10 cm。静态解只在约 2 ms 宽的电流窗口内存在（EXL-50U 外加垂直场弱，\(I_{crit}\approx\)28–40 kA；约 50 kA 以上解支向外长满真空室、Newton 停滞），所以方案里的 \(3I_{crit}\)、5 cm、±10% 和连续两次都无法触发；这里改为 ±5% 扰动代替连续两次（探测间隔 0.5 ms）。最迟 IP_EXP 起 20 ms 或 120 kA 强制切换；切换后 5 ms 内失败则把电流和面积门限乘 1.25 倍并后退 2 ms 重试，最多 3 次。
- **交接**：被动导体电流原样接过（逐位相同），平衡 Ip 与种子 Ip 相对差 <1e-12，`rampup_summary.json` 写守恒表与每次探测。三炮都由判据触发：14795 在 513.0 ms（43 kA，电流质心 0.626 m，RP 0.553 m），14793 在 510.0 ms（37 kA），14794 在 511.0 ms（42 kA）；之后到 530 ms 每步收敛。
- 改动对平顶段没有影响：`solver.lam_tol`、`solver.ip_range_kA`、`vs_pid.measured_before_start` 默认值与原来相同，800 ms 续跑 20 步结果逐位相同。

### 非感应电流 I_NI（S5）

`cedes/transport/ni_current.py`，在配置的 `rampup.step.ni_current` 中打开（只用于爬升段）。爬升驱动每步按上一步的记录算出各分量，以 `ni_source`（总电流加剖面：高斯或 \(j\propto1-\rho^2\)）交给 `coupling.step`。step 把它和自举电流一样加进电流扩散的源项，并从焦耳加热里扣掉；没有 `ni_source` 时平顶段结果逐位不变。

- **ECCD**：\(I=\zeta_{ch}T_{e,keV}\eta_{abs}P_{ch}/(32.7\,n_{20}R)\)，\(\zeta\)=0.2（文献值，不拟合），按入射角缩放为 \(\zeta\sin\theta/\sin30^\circ\)（ECRH0 28 GHz、160 kW、10°，一次谐波；ECRH3 50 GHz、240 kW、30°，二次谐波），\(\eta_{abs}\)=0.5。沉积在共振层 \(B=F/R\) 的 \(\rho\) 处（中平面映射），宽 0.25；共振层不在等离子体内时该通道为零。
- **高能电子**：\(dW/dt=f_{conf}\eta_{abs}P_{EC}-W/\tau_{sd}\)，\(\tau_{sd}=2\pi\varepsilon_0^2m_e^2v^3/(n_ee^4\ln\Lambda)\)（50 keV、2×10¹⁸ m⁻³ 时 41 ms），\(f_{conf}=1-\rho_p/a\)（极向回旋半径），\(I_{EE}=k_{EE}(W/\bar E)ev/(2\pi R)\)，剖面 \(1-\rho^2\)。\(k_{EE}\) 是唯一的标定量（S6）。开关 1 时 W 取源与慢化平衡值；C0 平衡里没有这些剖面，所以开关 1 后 5 ms 内线性引入。
- **自举**：PR #11 的 Sauter/Redl（`cde.bootstrap`），本栈中 cherry-pick 进来，默认关闭。
- 自由运行（不拟合 Ip）到 560 ms：\(k_{EE}\)=0.005 时 14795、14794 的合成 Ip 在 545 ms 前与实验相差 <10%，14793 在 520 ms 前后等离子体离开内限制器而失败；\(k_{EE}\)=0 时 14794 到 560 ms，14795、14793 失败。自由模式对 I_NI 剖面很敏感，所以 S6 的主方案用合成 Ip 拟合。

### 爬升整合、开关 2 与 800 ms 验收（S6）

```bash
python -m cedes.startup.rampup configs/14795.yaml --out runs/rampup_14795      # 0 → 860 ms，约 4–7 min
python -m cedes.startup.report --run 14795=runs/rampup_14795 --ref data/dina_reference --ref-label DINA \
    --json runs/report.json --figure runs/figures
```

- **解释模式**（主方案）：`rampup.step.ip_fit` 用 σ 修正（τ 5 ms、限速 0.3/ms、上限 10）跟踪合成 Ip。目标是 IP_EXP − 拾取（`PlasmaIpTarget`，拾取取每步开始时的被动电流），所以合成 Ip = 等离子体 Ip + 拾取直接对 IP_EXP。拟合值是缺失物理的诊断量。
- **冻结设置**（在 14795 上定，原样用于 14793/14794）：\(k_{EE}\)=0.03，`ee_frac_max` 0.5（I_EE 平滑限制在 0.5 Ip；不限时开关 1 后 I_EE > Ip、步失败）；爬升段 Te 用解析形状 α=2、β=2（β=1 时 li 约 0.82，800 ms 的 R_out 偏小 4 cm）；dt 0.25–1 ms，在 0.25 ms 仍失败的步继续减半到 0.0625 ms，最后一次把外迭代接受门限放宽到 0.1（`rampup.dt.rescue_*`，三炮共 1 步）。
- **开关 2**（`switching.switch2_conditions`，方案 5.7 节的门限不变）：三炮都是平台后 50 ms 强制（约 844 ms）。Ip、爬升率、q95 和 GS 健康都已满足，只有 li 在 20 ms 内仍变化 0.02–0.03（电流扩散未完成）。之后 20 ms 内把 `rampup.step` 线性过渡到 `rampup.flattop`（`blend_config`），步长固定 1 ms。`rampup.switch2.force_ms` 只用于不敏感性测试。
- **800 ms 验收**（`rampup.acceptance`，EFIT 用 `compare.efit_for` 的 10 ms 对齐表）：

| 炮 | 合成 Ip（20 ms 平均）/ 实验 | R_in − EFIT | R_out − EFIT | κ / EFIT | 结果 |
| --- | --- | --- | --- | --- | --- |
| 14795 | 498.3 / 494.7 kA（+0.74%） | +0.003 m | +0.001 m | 1.66 / 1.60 | 通过 |
| 14793 | 509.3 / 497.6 kA（+2.37%） | +0.002 m | −0.054 m | 1.62 / 1.56 | R_out 超 4 mm |
| 14794 | 508.8 / 498.3 kA（+2.10%） | +0.002 m | −0.039 m | 1.63 / 1.58 | 通过 |

  DINA 同一时刻：Ip −2.8%、+0.4%、+3.4%，R_out −0.011、−0.049、−0.006 m。
- 自由模式（`--set rampup.step.ip_fit=off`，σ 固定为 14795 的平均修正 3.5）在 14795 上能跑到 860 ms，但 800 ms Ip +7%、R_out 贴外壁（+0.054 m），不能作验收方案。
- `surfaces._inner_fix`：爬升初期近轴磁面会塌缩（q≈1e-11），这些面改用近轴标度（q、⟨1/R²⟩ 不变，V ∝ s²，L ∝ s）；平顶段结果逐位不变。

### ECCD 形式的 Ip 拟合与全程放电

```bash
python -m cedes.startup.rampup configs/14795.yaml --out runs/full_14795        # 0 → 1220 ms，约 7 min
python -m cedes.startup.discharge_figures configs/14795.yaml runs/full_14795 --out media/full-discharge-14795 \
    --ref data/dina_reference --ref-label DINA --ref-eccd data/exl50u/reference/eccd_14795.csv --json errors.json
```

- **取消 σ 修正**：`rampup.step.ip_fit.scalar: eccd`，`sigma_base` 1（Sauter 电导不乘因子）。
- **模型形式**取 DINA-IMAS 的 EXL-50U 设置：ECCD 是电流扩散方程里的非感应源，环向电流密度在等离子体截面上均匀，\(j_{ECCD}=I_{ECCD}/S_{pol}\)，\(S(\rho)=V(\rho)/(2\pi R_c(\rho))\)（Pappus），幅值是时间函数。DINA 的幅值是手给的时间表，这里改为 PI 拟合 \(x=I_{ECCD}/|I_{p,exp}|\in[0,1]\)（τ 5 ms、限速 0.05/ms），只能同向（x ≥ 0）。`ecrh_channels: [0, 3]` 时两路回旋管都关的时刻 x 置 0。实现见 `coupling/ip_fit.py` 的 `uniform_enclosed`、`uniform_source`。
- S5 的物理估计（ζ 模型 ECCD 与高能电子）改为只诊断（`ni_current.apply: false`），写进 `rampup.csv` 的 `I_eccd`、`I_ee`，不进电流扩散。
- Te 形状回到默认 α=2、β=1（S6 的 β=2 是配 σ 修正为 R_out 选的）。14795 的 TS 在 540、560 ms 为 110、140 eV，580 ms 跳到 740 eV（Ip 不变），`transport.ts.te_drop_ms: [530, 570]` 让这两点不用，在两侧之间线性过渡（只对爬升驱动生效）。
- 开关 2 后 20 ms 过渡到 `rampup.flattop` 的求解器设置，一直跑到 1220 ms（IP_REF 平顶结束）。`rampup.csv` 新增 `s_pol`、`j_ni`，`profiles.npz` 每 10 ms 存一组 ρ、S(ρ)、I_enc(ρ)。
- 三炮 0 → 1220 ms 都一次跑通（无救援步，开关 1 在 510–513 ms，开关 2 在约 844 ms），墙钟 403–427 s。800 ms Ip（20 ms 平均）误差 +0.01%、+0.11%、+0.06%；R_out − EFIT 为 −0.080（14795）、−0.165（14793）、−0.156 m（14794），不满足 0.05 m 门限。
- 拟合的 ECCD（14795）：560–600 ms 约 60 kA（DINA 表 50 kA），600–850 ms 90–120 kA（约 30% Ip，DINA 28–40 kA），900–1100 ms 约 0，1100–1200 ms 44 kA（DINA 65 kA）。600–850 ms 的量是 ζ 模型 ECCD 的约 10 倍，说明这一段缺的主要是欧姆电导，不是 ECCD。均匀 j 的 ECCD 把电流剖面拉平（800 ms li 0.75，S6 为 0.93），这是 R_out 偏小的主要原因。

五炮的 `rampup.step` 现已改回电导修正：`ip_fit.scalar: sigma_corr`（τ 5 ms、限速 0.3/ms、k_σ ∈ [0.3, 10]，与 S6 相同；14795 的上限改为 4，见下节），`transport.profiles: ts_interp`。开关 1 之后每一步的 ρ 取上一步的磁面，`rho_<shot>.npz` 只在还没有上一步自由边界磁面时使用。`scalar: eccd` 和 `profiles: ts_fit` 仍可选用；回旋管关闭时把标量置 0 只作用于 `eccd`。

### 手动分段与均匀圆盘初猜

`rampup.phases.mode: manual`（14795 的设置）不再用开关 1、开关 2 的判据，阶段时刻写在配置里：0–`breakdown_ms`（500）只有电路；`breakdown_ms`–`rampup_ms`（500–520）是相 B，等离子体是 `startup.phase_b.shape: disk` 的均匀电流圆盘，Ip = IP_EXP − 拾取，与电路自洽；`rampup_ms`（520）解第一个自由边界平衡并开始爬升步；`flattop_ms`（800）起 `rampup.flattop` 在 `flattop_blend_ms` 内过渡进来；`rampdown_ms`（1200）起是下降段，到 `end_ms` 结束。下降段的线圈电流仍取实验值，等离子体电流由电路和电流扩散自己下降，不把 Ip 写成实验曲线；解释模式下 k_σ 仍贴合成 Ip。步子改回按 Ip 变化自适应，并正好落在 `rampdown_ms` 上。到达该时刻时把整份状态写到输出目录的 `checkpoint_flattop/`（磁通、导体电流、剖面、垂直控制和 k_σ）。之后可以用 `--resume-from` 只跑下降段，不必从 0 ms 重来：

```bash
python -m cedes.startup.rampup configs/14795.yaml --out runs/rampdown_14795 \
    --resume-from runs/manual_14795/checkpoint_flattop
```

不写 `rampdown_ms` 时它等于 `end_ms`，没有单独的下降段。`mode: auto` 回到判据切换，判据代码不变。

### 电压驱动与控制器

电流驱动（线圈电流取实验波形）仍是 14795 的默认。另外一条是电压驱动：控制器给出下一步的 6 个电源电压，模拟器用这些电压推进电路，不再用这 11 个线圈的实验电流。6 路是 CS，以及 PF1+PF2、PF3+PF4、PF5+PF6、PF7+PF8、PF9+PF10；一对里的两个线圈用同一个电压。垂直场线圈仍走自己的电压律。

`cedes.control.interface.Session` 有三步。`init` 读配置，不积分。`restart` 从检查点接着跑，不从 0 ms 重来。`step` 读当前观测（Ip 相对目标的误差、R_min、R_max、κ、上一步的 6 路电压和线圈电流），控制器返回下一步 6 路电压，模拟器前进一步。

```bash
python -m cedes.control.ip_pid configs/14795.yaml \
    --checkpoint runs/flattop_14795_800/checkpoint_800ms --t-end 1200 \
    --out runs/ip_control_14795
```

这个示例只跑 14795 的 800–1200 ms，把等离子体 Ip 控在 500 kA。六路都是电压 PI，跟踪每匝电流：PF 的目标是实验电流，先做 20 ms 平滑（PF3+PF4 断开，目标为 0，第一步电压也是 0），CS 的目标是实验 CS 电流再加一个由 Ip 误差慢慢积分出来的偏移。Ip 低于 500 kA 时把 CS 电流目标往下拉。R_min 或 R_max 顶到限制器附近时，PF9+PF10 的电流目标再往下拉，电压跟着走。第一步用检查点时刻的电源电压作初值，之后不重放电源电压波形。这一段把 k_σ 停在检查点的值上，否则解释模式会把 Ip 贴回实验曲线，电压就不起作用。k_σ 冻住以后，电流乘子 λ 要自己带走剖面偏差，六路线圈电流也成了未知量，所以这一段会话里用 `solver.lam_tol` 0.5、外迭代 16 次（爬升段的预算）。炮文件里的 0.2、8 次外迭代、圆盘半径和 k_σ 上限都没有改。

520 ms 的初猜（`cedes/startup/disk_start.py`）：半径 `rampup.disk.radius_m`（0.25 m）的圆内 j 均匀、圆外为 0，中心是相 B 在该时刻的中心（RP/Z 有效后跟测量），电流是该时刻的 Ip。圆盘的自由空间磁通加导体磁通已经有闭合磁面，15 道汤姆逊据此得到 √ψ_N 和 ρ_tor，按 `ts_interp` 插值的 Te、ne 给出 p′(s) 的形状和 p(0)。静态自由边界解从圆盘磁通起步：p′ = c_p × 这个形状，FF′ ∝ (1 − s⁴)^γ，λ 对准 Ip，c_p 对准 p(0)，γ 让电流质心对准 RP（RP 有效时）。`n_refine`（1）次在解出的磁面上重映 15 道 ρ 再解。第一步的 ρ 取这个平衡，之后每步取上一步的磁面。圆盘在目标电流下直接收敛时不走电流阶梯，否则从 40 kA 按 1.12 爬上去。

`transport.ts_profile.hollow: keep` 关掉空心 Te 弦的中位数改写（默认 `flatten`）。`rampup.dt.rescue_lam_tol` 让最后一次救援同时放宽 `solver.lam_tol`。`python -m cedes.startup.manual_figures` 画 Ip、R_min、R_max、κ、Z、k_σ 和圆盘初猜图，并按阶段给误差表。

## 文件

`runs/`、`__pycache__/`、`.pytest_cache/` 和 `*.egg-info/` 由 `.gitignore` 排除。各包的 `__init__.py` 只标明包的职责，或把求解函数转发出来。

### 仓库根

| 文件 | 作用 |
| --- | --- |
| `README.md` | 算法说明、运行方法和本文件清单 |
| `.gitignore` | 不提交本地运行结果和缓存 |
| `pyproject.toml` | 包名、依赖、`cedes-run` / `cedes-compare` 入口和 pytest 配置 |
| `run.sh` | FNO Te(ρ) 样本一键脚本（转发参数给 `run_fno_te.py`） |
| `fno_te_config.yaml` | FNO Te(ρ) 样本的电子沉积配置：从 `configs/iter_15MA_40ka_kmc.yaml` 复制，三个沉积键放在文件顶部 |
| `run_fno_te.py` | 从 75 s 存点续跑 400 步生成一组 Te(ρ) 样本的根目录入口 |
| `RUN_FNO_TE.md` | 生成 FNO 样本的本科生简明指南 |

### `cedes/`

| 文件 | 作用 |
| --- | --- |
| `cedes/__init__.py` | 设定 JAX 使用 CPU 和 float64，并限制线程数 |
| `cedes/run.py` | 从存点建立初值，按毫秒推进，写出摘要和检查点 |
| `cedes/compare.py` | 把演化表与实验、EFIT 对照，计算指标并画诊断图 |
| `cedes/closure.py` | 预测模式的闭合模型：ECRH 代理量、ne/Te 线性项、岭回归，参数存 YAML |
| `cedes/calibrate.py` | 由解释模式的拟合标量标定闭合模型，写参数文件 |
| `cedes/config.py` | 读取 YAML，对时间表做线性插值，并检查 α、β 的下限 |
| `cedes/constants.py` | μ₀、元电荷和圆周率 |
| `cedes/circuits.py` | 把物理电阻、电压按匝数换成单匝量 |

### `cedes/equilibrium/`

| 文件 | 作用 |
| --- | --- |
| `boundary.py` | 由限制器和 X 点确定最外闭合磁面及等离子体区域 |
| `critical.py` | 在网格上找磁轴和 X 点；Newton 内改用固定节点上的二次拟合 |
| `geometry.py` | 把磁面积分整理成扩散方程使用的 ρ 网格量 |
| `globals.py` | 由最外闭合磁面计算拉长比、极向比压和内感 |
| `grid.py` | 生成 (R, Z) 网格及内部节点编号 |
| `interp.py` | 在网格上插值极向磁通及其导数 |
| `newton.py` | 不精确 Newton–Krylov、GMRES、线搜索和停滞时提前退出 |
| `poisson.py` | 固定边值下的五点差分 Grad–Shafranov 算子 |
| `profiles.py` | p′ 和 FF′ 对 s=√ψ_N 的分段三次插值 |
| `residual.py` | 耦合残差：磁通、等离子体电流和未知导体电流 |
| `static.py` | 静态平衡，以及平衡与电路的一步隐式求解 |
| `surfaces.py` | 沿射线追踪闭合磁面，并计算 q、体积和扩散系数 |

### `cedes/cde/`、`transport/`、`coupling/`、`control/`

| 文件 | 作用 |
| --- | --- |
| `cde/solver.py` | 集总质量电流扩散、a₀/a₁ 响应，以及由电流恢复 FF′ |
| `transport/prescribed.py` | 解析 Te、ne 剖面，散射点反解中心值，并给出 p′ |
| `transport/ohmic_shape.py` | 由欧姆功率平衡求 Te 形状 Θ(ρ)，散射点定 χ 幅值，并给出 τ_E 诊断 |
| `transport/ni_current.py` | S5：ECCD、高能电子 0D 储能、`ni_source` 剖面（高斯、抛物） |
| `transport/bootstrap.py` | 自举电流（Sauter 1999 / Redl 2021，精确 f_t）及其在电流扩散中的控制体源项 |
| `transport/neoclassical.py` | Sauter 平行电导；Z_eff 只从电阻率配置读取 |
| `transport/ts.py` | 读取汤姆孙散射时间序列（可去掉一段 Te 点），并做 12 ms 核回归 |
| `transport/ts_profile.py` | 15 道剖面的三种参数族（幂次、ρ² 偶次多项式、mtanh 台基）和 CEDES 读的拟合表 |
| `transport/ts_fit.py` | 用 `profiles.npz` 的 ρ 拟合 Te、ne，比较 χ²_red、AIC、BIC 和留一通道，写出拟合表 |
| `transport/ts_interp.py` | 15 道按 ρ 和时间分段线性插值，ρ = 1 处为边界值；开关 1 后 ρ 取上一步磁面，此前用 `rho_<shot>.npz` |
| `coupling/state.py` | 一个时间步的全部数组，以及 npz 检查点的读写 |
| `coupling/ip_fit.py` | Ip 拟合器：PI 控制一个标量（chi_shape / sigma_corr / i_ni / eccd），高斯非感应源和截面上均匀的 ECCD 源 |
| `coupling/step.py` | 把几何、输运、扩散和 Newton 接成一个毫秒：Anderson 外迭代（或 legacy 的单遍加 25% 混合），再做锯齿钳制 |
| `cde/sawtooth.py` | 锯齿：q₀ 钳制，以及螺旋通量守恒的 Kadomtsev 完全重联和 Te、ne 形状的体积平均混合 |
| `numerics/anderson.py` | Anderson 加速（Walker 和 Ni 2011），带重启和条件数保护 |
| `control/vs_pid.py` | 由磁轴高度计算垂直稳定场电压 |
| `control/drive.py` | 把 6 路电源电压写成线圈电压；未点名的线圈仍用实验电流 |
| `control/interface.py` | 控制器的 `init` / `restart` / `step` |
| `control/ip_pid.py` | 14795 平顶段把 Ip 控在 500 kA 的 6 路 PI 示例 |
| `control/ip_figures.py` | 上述示例的 Ip、六路电压、R_min、R_max、κ 图 |

### `cedes/startup/`

| 文件 | 作用 |
| --- | --- |
| `startup/vacuum.py` | 相 A 电路（隐式欧拉、`lax.scan`）、真空极向场、连接长度、EC 共振层和真空场诊断 |
| `startup/sensors.py` | 合成 Ip：被动导体包围掩码（索引、名称、几何分组、路径轮廓）、全局 k 后备、击穿前窗口标定 |
| `startup/breakdown.py` | Townsend、Lloyd 和 ECR 判据，ECRH 打开与 CS 下摆两个数据事件 |
| `startup/__main__.py` | `python -m cedes.startup`：跑相 A，写 `phase_a.csv`、`summary.json` 和图 |
| `startup/seed_current.py` | 固定形状的种子电流（高斯或均匀圆盘）：网格电流、与导体的互感、自由边界下的磁通、自感；RP/Z 有效性与种子中心 |
| `startup/disk_start.py` | 手动阶段时刻；均匀圆盘初猜、15 道 ρ 与 p′ 形状、C0 静态解 |
| `startup/manual_figures.py` | `python -m cedes.startup.manual_figures`：手动分段运行的 Ip、R_min、R_max、κ、Z、k_σ、圆盘初猜图和分段误差 |
| `startup/zerod.py` | 相 B：种子电流进电路（Ip 与拾取自洽迭代），0D 的 ne、Te、n0（Voronov、Spitzer、IPB98） |
| `startup/vessel.py` | S2：真空室材料分组、两组电阻倍率与两组传感器权重的多炮标定、留出炮检验 |
| `startup/initial_eq.py` | S4：C0 初始平衡（种子磁通起步、电流延拓、压强与位置调整、临界电流） |
| `startup/switching.py` | 开关 1 探测与判据、保持计数；开关 2 判据 |
| `startup/handover.py` | 静态平衡 → `State`（电流剖面、压强、TS 的 Te/ne） |
| `startup/rampup.py` | `python -m cedes.startup.rampup`：相 A/B → 开关 1（含回退）或手动分段的圆盘 C0 → 爬升推进（合成 Ip 目标、步救援）→ 开关 2 或手动平顶时刻与设置过渡 → 下降段（实验线圈电流驱动，平顶末检查点，`--resume-from` 续跑），写 `rampup.csv`、`rampup_summary.json`、`disk_start.npz` 和 800 ms 验收 |
| `startup/report.py` | `python -m cedes.startup.report`：由运行目录算 800 ms 验收表、参考模拟对照，并画爬升图 |
| `startup/discharge_figures.py` | `python -m cedes.startup.discharge_figures`：全程放电的 Ip、R_min、R_max、κ、Z、ECCD 图（各一个 SVG）和误差表 |
| `startup/compare_runs.py` | 同一炮两次运行的 Ip、R_max、ECCD、li 对比图 |
| `startup/figures.py` | 拾取对比图、真空场图、真空室标定图、相 B 图、开关 1 图、爬升图、σ 修正与 I_NI 图（SVG，字号 ≥13 pt） |

### `cedes/io/`、`machine/`

| 文件 | 作用 |
| --- | --- |
| `io/experiment.py` | 读取实验线圈电流、VS 电流、电源电压、Ip、IP_REF、Z 和 EFIT 的 R、拉长比；Ip 启动偏置清洗 |
| `io/writer.py` | 把每步记录写成 `evolution_summary.csv` |
| `io/adapters/equil_txt.py` | 平衡存点读取入口 |
| `io/adapters/dina_equil.py` | 解析 equil 文本，并用 `units.json` 换成 SI |
| `io/adapters/efit_axis.py` | 把 EFIT 样本按 600–1400 ms 的时钟对齐，跳过 700 ms |
| `io/adapters/tokamak_config.py` | 解析装置几何、线圈和限制器 |
| `machine/schema.py` | 装置、线圈、导体和网格的数据结构 |
| `machine/greens.py` | 椭圆积分格林函数和线圈自感 |
| `machine/tables.py` | 预计算电感与格林函数表，并按哈希缓存 |

### 配置与数据

| 文件 | 作用 |
| --- | --- |
| `configs/14795.yaml` | 14795 炮：时间窗、存点、线圈分工、PID、剖面和电导乘子 |
| `configs/resistivity_sauter.yaml` | Sauter 电导系数；本炮 Z_eff 固定为 2.5 |
| `data/exl50u/calibration/units.json` | equil 文本换到 SI 的比例 |
| `data/exl50u/checkpoints/14795_v01_800ms/equil.txt` | 800 ms 平衡存点，演化起点 |
| `data/exl50u/exp/14795.csv` | 该炮的线圈电流、Ip、Z 和 EFIT 形状 |
| `data/exl50u/exp/{14079,14379,14385,14386,14488,14636,14642,15723}.csv` | 另 8 炮（S2 留出检验；前 4 炮有启动偏置） |
| `data/exl50u/machine/SOURCES.md` | 装置数据来源、真空室电阻率与 S2 标定结果 |
| `data/exl50u/exp/TSTE_times_te_ne.csv` | 汤姆孙散射的 Te、ne 时间序列 |
| `data/exl50u/machine/tokamak_config.dat` | 线圈、真空室和限制器几何 |
| `data/exl50u/machine/gridrange.flat` | 计算网格的 R、Z 范围和点数 |
| `data/exl50u/machine/pf_turns.dat` | 各回路匝数 |
| `data/exl50u/reference/14795_v01_800_900/evolution_summary.csv` | 800–900 ms 的参考演化，供指标对比 |
| `data/exl50u/reference/eccd_14795.csv` | 参考模拟 14795 的 ECCD 幅值表（截面上均匀的 j，A/m²），供 ECCD 图叠加 |
| `data/exl50u/tables_cache/tables_dc7ed3d485defa3e.npz` | 已算好的电感与格林函数表 |

### 测试

| 文件 | 作用 |
| --- | --- |
| `tests/test_cde.py` | 扩散质量、仿射响应和圆柱模态 |
| `tests/test_checkpoint.py` | 放电状态的保存与读回 |
| `tests/test_greens.py` | 格林函数的互易性和自感 |
| `tests/test_machine.py` | 电感对称性、外场以及 EFIT 时钟 |
| `tests/test_newton_scalar.py` | 标量问题上的 Newton 线搜索 |
| `tests/test_poisson.py` | Grad–Shafranov 差分算子的制造解 |
| `tests/test_provenance.py` | 求解器源码不出现被替换程序的名字 |
| `tests/test_surfaces.py` | 圆截面磁面积分的解析对照 |
| `tests/test_transport.py` | 散射平滑、中心反解和电导时间表 |
| `tests/test_vs_pid.py` | 垂直稳定电压的限幅与斜率 |
| `tests/test_phase_b.py` | Spitzer、Voronov、IPB98 指数；无源时 0D 粒子与能量守恒；种子自感与中心；电路退化为相 A 且对 Ip 线性；三炮相 B 回归（Ip、拾取自洽、ne 对 TS） |
| `tests/test_ni_current.py` | ECCD 手算值、慢化时间与密度标度、约束份额、共振层映射与谐波选择、剖面守恒、W 的平衡与衰减、通道与符号、I_EE 平滑上限、800 ms 存点上 `ni_source` 开关对比 |
| `tests/test_rampup_s4.py` | 延拓阶梯与剖面归一、保持计数、开关 1 参数与回退、开关 2 判据、自适应步长、步配置合并；14795 开关 1 由判据触发、交接守恒与第一步 |
| `tests/test_rampup_s6.py` | 设置过渡的插值与切换、合成 Ip 目标、800 ms 验收表（20 ms 平均、EFIT 对齐与缺测）、步减半与救援、参考模拟的窗口平均、近轴磁面修补 |
| `tests/test_eccd_fit.py` | 均匀 ECCD 源的面积分数与电流守恒、`eccd` 拟合默认值、ECRH 开关门控、TS 去点后的线性过渡、NI 诊断开关 |
| `tests/test_vessel.py` | 材料分组、权重与倍率的合成数据还原、冻结标定在开发炮和留出炮上的 R² 与峰值、材料传感器配置 |
| `tests/test_startup.py` | 相 A 的 RL 解析解与线性；14793/4/5 拾取回归（k、R²、涡流峰值）；传感器掩码与全局 k；偏置清洗；Townsend、共振层、击穿判据和数据事件 |

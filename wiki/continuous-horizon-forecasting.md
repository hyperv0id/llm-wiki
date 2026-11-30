---
title: "Continuous Horizon Forecasting"
type: technique
tags:
  - time-series-forecasting
  - multi-step-forecast
  - continuous-horizon
  - neural-operator
  - bias-variance
  - deeponet
created: 2026-11-30
last_updated: 2026-11-30
source_count: 1
confidence: medium
status: active
---

# Continuous Horizon Forecasting

Continuous Horizon Forecasting（CH，连续步长预测）是一种把多步时间序列预测重写为连续算子学习的解码与训练范式。传统方法将预测步长视为离散下标——要么单步滚动累积误差，要么为各步长独立拟合导致高方差，要么把输出锁死在固定长度向量上；CH 将预测步长改写为连续实数查询变量，通过「历史编码系数」与「仅依赖步长的连续基函数」的可分离内积输出预测，从而以常数时间单点查询开销实现低方差估计、跨步长参数共享以及未见步长的内插与外推[^src-continuous-horizon-forecasting]。

## 问题定位

多步预测长期围绕三种离散策略权衡：递归策略（Recursive，REC）只预测下一步并串行回喂，易受误差累积且无法跨步并行；逐步长直接策略（Direct，DIR）为每个整数步长独立训练模型，割裂步长间统计关联并放大估计方差；多步向量策略（Multi-Step / MIMO，MS）一次前向输出整段未来向量，但在输出层锁死了固定离散网格，既无法按需单独查询某个步长（也无法计算小数步长或训练跨度之外的步长），解码器参数还随预测长度线性增长[^src-continuous-horizon-forecasting]。

> [!note] 术语口径对齐
> 长时预测（LTSF）文献中常称的 Direct Forecast（DF）对应此处的**多步向量策略（MS / MIMO）**——单次前向联合输出全步长向量；而传统多步策略文献与本文中的 **DIR** 特指为每个整数步长分别训练一个独立模型[^src-continuous-horizon-forecasting]。

论文指出，这三种离散策略并非彼此割裂的启发式技巧，而是同一连续算子学习问题在步长轴上选取不同离散测度时的退化特例[^src-continuous-horizon-forecasting]。

## 策略统一与理论基础

设历史窗口为 $y_{:t}\in\mathbb{R}^L$，模型 $g(h\mid y_{:t}, w)$ 接收实数步长 $h\in[0,H]$ 并输出对应预测。论文给出统一学习目标[^src-continuous-horizon-forecasting]：

$$\hat{w} = \arg\min_{w} \frac{1}{T}\sum_{t=1}^{T}\int_{0}^{H}\mathcal{L}\!\left(y_{t+h},\, g(h\mid y_{:t}, w)\right)\,d\rho(h)$$

不同步长测度 $\rho(h)$ 直接导出四类预测策略[^src-continuous-horizon-forecasting]：

| 策略 | 步长测度 $\rho(h)$ | 输出形态与单点查询复杂度 | 核心权衡 |
|---|---|---|---|
| **REC（递归 / AR）** | $\delta_1$（串行自回归迭代） | 逐点滚动，查第 $h$ 步需 $O(h)$ | 可自然外推任意长步长，但误差逐级累积且无法并行 |
| **DIR（逐步长直接）** | 每个整数 $h$ 独立取 $\delta_h$ | $H$ 个独立模型，单点 $O(1)$ | 无误差传播、各步独立最优，但跨步不共享信息、估计方差最高 |
| **MS（多步向量 / DF）** | $\frac{1}{H}\sum_{j=1}^{H}\delta_{h_j}$ | 固定网格 $\mathbb{R}^H$，全量输出 $O(H)$ | 并行无误差传播，但网格锁死、解码参数随 $H$ 膨胀 |
| **CH（连续步长算子）** | 理论取连续均匀测度 $\frac{1}{H}\,dh$ | 可分离算子 $\theta(y_{:t})^\top\phi(h)$，单点 $O(1)$ | 解码参数与 $H$ 解耦、支持内插与周期外推，理论估计方差最低 |

围绕这一表述，论文建立了两条核心理论结论[^src-continuous-horizon-forecasting]：

1. **通用算子逼近（Universal Operator Approximation）**：对于紧致历史域 $\mathcal{Y}\subset\mathbb{R}^L$ 到连续函数空间 $C([0,H])$ 的任意连续算子 $F$，有限阶可分离双线性网络 $\sum_{k=0}^{K}\theta_k(y_{:t})\phi_k(h)$ 可以任意精度 $\epsilon>0$ 在 $L^2([0,H])$ 意义下逼近真实条件映射 $f(\cdot\mid y_{:t})$，从而将预测偏差中的函数逼近误差压至任意小。若目标过程具有已知周期 $J<H$ 且采用周期化基 $\phi_k(h\bmod J)$，该逼近保证进一步扩展至全部外推步长 $h\ge 0$[^src-continuous-horizon-forecasting]。
2. **连续步长方差占优（Continuous Horizon Variance Dominance）**：在连续步长偏差–方差分解下，预测均方误差拆分为不可约噪声 $N_h$、平方偏差 $B_h$ 与估计方差 $V_h$。记 $s(h)$ 为步长 $h$ 处的损失得分过程（单步损失对参数的梯度得分），$G\succeq 0$ 为不依赖步长的半正定参数空间协方差矩阵；在**可分离得分协方差** $\operatorname{Cov}(s(h), s(h')) = G\,K(h, h')$ 及平稳、非增、严格凸的相关核 $K(|h-h'|)\in[0,1]$ 假设下，衡量跨步长共享所折算等效独立样本量的有效步长信息 $I_{\mathrm{eff}}$（满足 $I_{\mathrm{eff}}^{\mathrm{MS}}=H^2/\sum_{h,h'=1}^H K(h,h')$ 与 $I_{\mathrm{eff}}^{\mathrm{CH}}=H^2/\iint_0^H K(h,h')\,dh\,dh'$）严格递增：$1 = I_{\mathrm{eff}}^{\mathrm{DIR}} < I_{\mathrm{eff}}^{\mathrm{MS}} < I_{\mathrm{eff}}^{\mathrm{CH}}$；因而在匹配共享参数量 $P$ 时，估计方差在全区间严格排序[^src-continuous-horizon-forecasting]：

$$V_{\mathrm{CH}}(h) < V_{\mathrm{MS}}(h) < V_{\mathrm{DIR}}(h), \qquad \forall h\in[0,H]$$

## 数据流与维度

CH 的架构本质上是一个 DeepONet 式可分离双线性算子：**任意序列编码器充当历史支路（Branch）产出展开系数，仅依赖步长的基函数支路（Trunk）产出基向量，两者做内积完成解码**。由于基函数支路与历史完全解耦，任意查询网格的基矩阵均可离线预计算与缓存[^src-continuous-horizon-forecasting]。

```mermaid
flowchart LR
  Y["历史序列 y_{:t} [L]"] --> B["历史编码器 Branch (LSTM / CNN / Transformer / S4)"]
  B --> Th["步长无关系数 θ(y_{:t}) [K+1]"]
  H["查询步长集 H_q [M]"] --> T["连续基构造 Trunk (常数 + 多项式 / 傅里叶 / 插值查表)"]
  T --> Phi["可缓存基矩阵 Φ(H_q) [K+1, M]"]
  Th --> Dot["可分离双线性内积 θ^T Φ"]
  Phi --> Dot
  Dot --> Out["预测输出 ŷ [M] 或 [Q, M]"]
```

> **维度符号**：$L$ 回看窗口长度；$d$ 编码器隐维；$K$ 非常数基函数个数（含常数基准项共 $K+1$ 维）；$M = |\mathcal{H}|$ 单次查询的步长个数；$d_b$ 第 $b$ 类基子块的原始特征维；$Q$ 分位数个数（点预测时 $Q=1$）。为简洁起见，以下按单条单变量序列展开；多样本批处理沿 batch 维并行[^src-continuous-horizon-forecasting]。

### Stage 1 · 历史编码（Branch 支路）

论文构建了模块化的编码器–解码器实验测试床（MQForecaster：固定历史编码器、仅替换解码头以隔离 REC/DIR/MS/CH 策略本身的影响），评测了 LSTM、CNN、Transformer 与 S4 四类骨干。编码器将历史序列压缩为隐表示，再线性投影为 $K+1$ 维系数向量，其中第 $0$ 维 $\theta_0$ 对应跨步长共享的基准水平[^src-continuous-horizon-forecasting]。

$$\begin{aligned}
z &= \operatorname{Encoder}(y_{:t}) && \text{// } [L] \xrightarrow{\text{沿时间维编码}} [d]\ \text{——任意序列骨干提取历史隐状态}\\
\theta(y_{:t}) &= W_{\theta} z + b_{\theta} && \text{// } [K{+}1, \bcancel{d}]\times[\bcancel{d}] \to [K{+}1]\ \text{——生成步长无关系数 } [\theta_0,\dots,\theta_K]^\top
\end{aligned}$$

### Stage 2 · 步长基构造（Trunk 支路，与历史无关）

对任意实数步长 $h\in\mathbb{R}_+$，通用复合基先由若干子基特征 $b_b(h)\in\mathbb{R}^{d_b}$ 分别经线性投影 $A_b\in\mathbb{R}^{K\times d_b}$ 叠加得到非常数基 $\hat{\phi}(h)$，再拼入常数基 $\phi_0(h)\equiv 1$。可选子基包括线性/二次多项式 $[h/H,\,(h/H)^2]$、显式正余弦傅里叶特征 $[\sin(\omega_k h),\cos(\omega_k h)]_{k=1}^m$、线性插值可学查表嵌入 $b_{\mathrm{tbl}}(h)=(1-\lambda)E_{\lfloor h\rfloor}+\lambda E_{\lceil h\rceil}$（$\lambda=h-\lfloor h\rfloor$，$h>H$ 时截断为 $E_H$），以及在频率表征消融中与傅里叶特征并列对照的、与 $h$ 无关的可学常数频率嵌入向量 $E^{(\mathrm{freq})}$[^src-continuous-horizon-forecasting]。

$$\begin{aligned}
\hat{\phi}(h) &= \sum_{b\in\mathcal{B}} A_b\, b_b(h) && \text{// } \sum_b [K, \bcancel{d_b}]\times[\bcancel{d_b}] \to [K]\ \text{——多族连续基线性融合}\\
\phi(h) &= \begin{bmatrix} 1 \\ \hat{\phi}(h) \end{bmatrix} && \text{// } [1] \oplus [K] \to [K{+}1]\ \text{——首维常数 } 1 \text{ 承载共享基准水平 } \theta_0\\
\Phi(\mathcal{H}) &= \big[\phi(h_1),\dots,\phi(h_M)\big] && \text{// } \text{拼接 } M \text{ 个查询步长} \to [K{+}1, M]\ \text{——与历史无关，可离线缓存}
\end{aligned}$$

实际配置存在分叉：合成高斯过程的内插与外推实验启用了含多项式与傅里叶项的复合基；而 M-series 真实基准仅使用**可学查表嵌入基（$K=16$）叠加常数偏置 $\phi_0\equiv 1$**[^src-continuous-horizon-forecasting]。

### Stage 3 · 可分离双线性读出与训练采样

将历史系数与缓存好的基矩阵做单次矩阵乘法即得全部查询步长的预测值；单点查询仅做一次 $[K{+}1]$ 内积，复杂度为 $O(1)$（不随总跨度 $H$ 增长），$M$ 点轨迹并行读出为 $O(M)$。多头分位数输出（如高斯过程实验中的 $Q=7$ 个分位数）只需让 Branch 输出 $[Q, K{+}1]$ 系数矩阵并与同一 $\Phi(\mathcal{H})$ 相乘[^src-continuous-horizon-forecasting]。

$$\begin{aligned}
\hat{y}_{\mathcal{H}} &= \theta(y_{:t})^\top \Phi(\mathcal{H}) && \text{// } [1, \bcancel{K{+}1}]\times[\bcancel{K{+}1}, M] \to [1, M]\ \text{——单点 } O(1)\text{、全轨迹 } O(M)\text{ 并行读出}\\
\hat{Y}_{\mathcal{H}}^{(Q)} &= \Theta(y_{:t})\,\Phi(\mathcal{H}) && \text{// } [Q, \bcancel{K{+}1}]\times[\bcancel{K{+}1}, M] \to [Q, M]\ \text{——多头分位数共享同一离线基矩阵}
\end{aligned}$$

尽管理论目标定义在连续步长积分上，为隔离解码结构差异，论文中所有实验均在**整数步长网格**上训练：M-series 采用均方误差损失，并在每个 mini-batch 中以概率 $p=0.2$ 随机丢弃部分步长（至少保留 $10$ 个）形成训练子集 $S\subseteq\{1,\dots,H\}$，期望等价于全网格均方误差；高斯过程实验在 $h\le 12$ 上以 7 分位数 pinball 损失训练[^src-continuous-horizon-forecasting]。

## 证据

1. **定位与主结论**：论文在 16 个 M-series 数据集（超十万条序列）与 4 类编码器上报告，CH 以与步长无关的解码参数和 $O(1)$ 单点查询开销，在约三分之二的组合上优于 MS（平均相对误差降幅在低个位数百分比），并大比例优于 REC；且随预测跨度拉长优势明显放大（如 M4 Hourly $H=48$ 上四类编码器均优于 MS，误差降幅约三成至近半）。在 5 类连续时间高斯过程模拟上，作者报告 CH 在已见步长、半整数内插（相比 MS/DIR 线性插值避免离散混叠）以及跨度外推（全部优于 REC）上均取得最低误差[^src-continuous-horizon-forecasting]。
2. **真实涨点归因**：高斯过程消融表明，已见与内插步长对基选择和基数 $K$（除过小秩或周期过程误用纯多项式基外）不敏感，而外推强烈依赖基与过程特性的匹配（去掉傅里叶基会显著恶化周期外推精度，非周期/均值回归过程反而是带截断的纯查表基最优；引入历史门控的非可分离变体相对最佳可分离基增益极微）。需要注意的是，M-series 真实基准既未做连续小数采样、也未启用多项式或傅里叶基，步长随机丢弃比例本身对验证误差影响微弱；因此真实基准上的收益主要来自**低秩可分离解码器在长步长下的参数共享正则化**，以及**等参数匹配时 MS 编码器输出宽度被迫缩窄所带来的编码容量差**[^src-continuous-horizon-forecasting]。
3. **证据缺口与负结果**：短年度步长（$H\le 6$）下 CH 与 MS 基本持平；**M4 Daily 上全部 4 类编码器均为 MS 占优**；M1 月/季与 Tourism 月/年上传统统计方法（ETS、ARIMA）仍优于所有神经策略；高噪声线性自回归模拟中 REC 的总误差低于 CH[^src-continuous-horizon-forecasting]。

## 适用边界

论文明确界定了方法与理论的适用范围：通用逼近定理只保证训练区间 $[0,H]$ 内的逼近误差，区间外的外推保证仅适用于周期 $J<H$ 的严格周期过程，非周期过程在外推时会退化至无条件均值；方差占优定理依赖可分离得分协方差与平稳非增严格凸相关核假设；实证部分仅覆盖等间隔整数网格上的单变量点预测（与合成高斯过程分位数模拟），尚未在真实不规则采样序列、真实分数步长观测或含外生协变量的场景下评测，且推理表达受限于所选基函数族张成的 $K+1$ 维低秩子空间[^src-continuous-horizon-forecasting]。

## 相关页面

- [[source-continuous-horizon-forecasting|Continuous Horizon Forecasting（源摘要）]] — 论文原始摘要与轻量化卡片。
- [[direct-forecast|Direct Forecast（DF）]] — 瓶颈接力 $\Delta$：将固定网格输出改写为可分离连续算子，压低估计方差并支持按需查询。
- [[ar-vs-nar-decoding|AR vs NAR Decoding]] — 同槽位互斥：在自回归逐步滚动与非自回归固定网格生成之外，引入连续步长查询算子作为第三条解码轴。
- [[nbeatsx|NBEATSx]] — 同构与演化：同源作者将 NBEATSx 在固定离散网格上的多项式/傅里叶基展开提升为可缓存 Trunk 基的 DeepONet 式连续算子。
- [[implicit-neural-representation|Implicit Neural Representation（INR）]] — 跨领域同构：同属分辨率无关的连续坐标查询范式，CH 以双线性可分离结构把坐标计算从历史编码中解耦以支持基矩阵缓存。

[^src-continuous-horizon-forecasting]: [[source-continuous-horizon-forecasting]]

---
title: "Direct Forecast"
type: concept
tags:
  - time-series-forecasting
  - multi-step-forecast
  - learning-objective
created: 2026-07-13
last_updated: 2026-11-30
source_count: 11
confidence: high
status: active
---

## Definition

**Direct forecast (DF)** is a multi-step forecasting paradigm that maps a history window $X \in \mathbb{R}^{L \times C}$ (length $L$, $C$ channels) to the entire future window $Y \in \mathbb{R}^{H \times C}$ (horizon $H$) in one forward pass via a multi-output head $\hat Y = g(X)$, then optimizes a step-wise loss (typically MSE) over all horizon steps jointly.[^src-fredf]

## Contrast with Iterative Forecast (IF) and Continuous Horizon (CH)

| | Direct forecast (DF / MS) | Iterative forecast (IF / REC) | Continuous Horizon (CH) |
|--|----------------------|-------------------------|-------------------------|
| Generation | All $H$ steps in parallel on a fixed grid | One step at a time, feeding predictions back | Separable bilinear operator $\theta(y_{:t})^\top\phi(h)$ over real-valued query $h\in\mathbb{R}_+$ |
| Single-step query / decoder scaling | Full grid $O(H)$; head grows with $H$ | $O(h)$ sequential rollout | $O(1)$ via cached $\phi(h)$; decoder decoupled from $H$ |
| Label & variance structure | Ignores [[label-autocorrelation]]; variance $V_{\mathrm{MS}}$ below per-horizon DIR | Respects sequential dependence; error propagation on long horizons | Unifies REC/DIR/MS via measure $d\rho(h)$; provably lower estimation variance $V_{\mathrm{CH}}<V_{\mathrm{MS}}<V_{\mathrm{DIR}}$ under convex correlation kernel |
| Modern use | Dominant since Informer; TimesNet, PatchTST, iTransformer, [[tide|TiDE]][^src-tide], [[tft|TFT]] | Early RNNs / DeepAR-style models | [[continuous-horizon-forecasting|CH]] (LSTM/CNN/Transformer/S4 backbones; univariate M-series & GP)[^src-continuous-horizon-forecasting] |

DF became dominant for long-horizon tasks because of faster inference, simpler implementation, and better empirical accuracy than IF under error accumulation. Earlier multi-horizon direct models such as [[tft|TFT]] and MQRNN already forecast all horizons jointly with quantile heads before the LTSF Transformer wave.[^src-fredf][^src-tft] **瓶颈接力 $\Delta$（[[continuous-horizon-forecasting|Continuous Horizon Forecasting]]）**：术语上，LTSF 语境的 DF 对应传统多步策略中的多步向量法（MS / MIMO），区别于逐整数步长单训模型的 DIR；论文将固定输出网格升级为可分离连续算子，作者报告其在 M-series 上借低秩解码参数共享（及等参数预算下无需因输出头膨胀而缩窄编码器）总体略优于或持平 MS、长步长优势进一步放大，但 M4 Daily 上四类骨干仍落后于 MS[^src-continuous-horizon-forecasting]。

## Likelihood Gap

FreDF's Theorem 3.1: the DF MSE objective equals the conditional negative log-likelihood only if $Y_t \perp Y_{t'} \mid X$. When labels are autocorrelated, DF training diverges from maximum-likelihood principles. [[fredf|FreDF]] mitigates this by supervising in an orthogonal frequency domain; [[qdf|QDF]] learns a quadratic $L_\Sigma$ with adaptive $\Sigma$ (autocorrelation + heterogeneous step weights).[^src-fredf][^src-qdf]

[[distdf|DistDF]] ([[source-distdf]], arXiv:2510.24574, ICLR 2026) sharpens the statement: the bias is $\|Y-\hat Y\|^2_{\Sigma_{|x}^{-1}}-\|Y-\hat Y\|^2_2$ under the *conditional* covariance $\Sigma_{|x}$, so it disappears only when future steps are conditionally independent given history, and Fourier/PCA transforms that diagonalize only the marginal covariance leave it in place. DistDF therefore keeps the DF multi-output head but replaces the likelihood objective with [[joint-distribution-wasserstein-alignment|joint-distribution Wasserstein alignment]] between $\mathbb{P}_{Y\mid X}$ and $\mathbb{P}_{\hat Y\mid X}$, using a [[bures-wasserstein|Bures–Wasserstein]] term on joint mean and covariance plus an MSE anchor; inference stays a single forward pass.[^src-distdf] See [[autocorrelation-bias]] for the formal bias and the Traffic case study behind this argument.

## Orthogonal Refinement Axes Beyond Likelihood

围绕标准直接多步预测的其余失效模式（末端误差放大、深层退化、滚动窗口矛盾、表征混乱与极稀疏历史失配），后续路线在**干预槽位**与**是否改动骨干结构**两条正交轴上分叉：

| 路线代表 | 针对问题 | 干预槽位与核心算子 | 是否改骨干结构 | 实证边界与局限 |
|---|---|---|---|---|
| **[[source-tailfix\|TailFix]]**（NeurIPS 2026） | 误差向预测末端放大 | 在 WPMixer 外叠加三处零初始化门控残差 + 尾/头误差比监控 | 是（外挂残差分支） | ETT 单组件消融变动仅约 $1\%\text{–}3\%$，长输入 Traffic 仍逊于原版 WPMixer 与 [[patchtst\|PatchTST]][^src-tailfix] |
| **[[source-renf\|ReNF]]** | 一次前向监督稀疏与深层退化 | 由短到长逐段递进拼接输出（BDO）+ 短程加权时频 MAE + 高衰减 EMA | 是（逐段递进头） | 消融显示主增益来自 BDO 抑退化与 EMA 稳泛化，而非独立验证的新损失[^src-renf] |
| **[[source-alio\|AliO]]**（NeurIPS 2025） | 相邻滚动窗口重叠预测矛盾 | 训练期对重叠未来段施加时域/`FFT` 一致性正则 + 单向 stop-grad 拉齐 | 否（推理零开销） | 跨 7 骨干显著压低重叠差异，但常规 MSE 仅在 ILI 明显降错（17.4%），缺组件级独立消融[^src-alio] |
| **[[source-2602-00297-latenttsf\|LatentTSF]]**（ICML 2026） | 观测空间回归诱发隐态混乱 | 先冻结逐时刻 MLP 自编码器，再将骨干通道维换为潜维 $D$ 纯潜空间训练 | 否（外挂冻结编解码器） | 36 组对照中 35 组平均误差降，主驱动力在冻结潜空间预测；Traffic+DLinear 略逊原版[^src-2602-00297-latenttsf] |
| **[[source-timeseed\|TimeSeed]]**（ICML 2026） | 极稀疏内生历史与密外生失配 | 弃用直接映射，先用稠密外生先验与多尺度上采样重建历史再线性预测 | 是（两阶段重建+预测） | ETTh2/ETTm2 较 DF 显著降错（MSE 约 −27.4%），但 ETTm1 仍逊于两步插补+PatchTST 且未测 TSFM[^src-timeseed] |

## Related

- [[autocorrelation-bias]] — 似然缺口理论根源：条件标签自相关导致 MSE 偏离极大似然[^src-distdf]。
- [[label-autocorrelation]] — 结构前提：未来多步标签间的条件时间依赖[^src-fredf]。
- [[heterogeneous-task-weights]] — 同槽位权重调节：QDF 以 $\Sigma^{-1}$ 建模各预测步的非均匀损失权重[^src-qdf]。
- [[frequency-enhanced-direct-forecast]] — 观测域解法：FreDF 通过频域正交变换缓解步间标签相关性[^src-fredf]。
- [[bures-wasserstein]] — 联合分布对齐解法：DistDF 以均值与协方差 Bures–Wasserstein 散度替代单步独立 MSE[^src-distdf]。
- [[continuous-horizon-forecasting]] — 瓶颈接力 $\Delta$：将 DF 的固定整数输出网格改写为可缓存基的连续步长双线性算子[^src-continuous-horizon-forecasting]。
- [[latent-space-future-state-prediction]] — 跨槽位正交路线：将直接回归整体迁入潜空间进行状态预测的技术汇总（含 LatentTSF 与 WorldTS）[^src-2602-00297-latenttsf]。

---

[^src-fredf]: [[source-fredf]]
[^src-qdf]: [[source-qdf]]
[^src-tide]: [[source-tide]]
[^src-tft]: [[source-tft]]
[^src-distdf]: [[source-distdf]]
[^src-timeseed]: [[source-timeseed]]
[^src-tailfix]: [[source-tailfix]]
[^src-renf]: [[source-renf]]
[^src-alio]: [[source-alio]]
[^src-continuous-horizon-forecasting]: [[source-continuous-horizon-forecasting]]
[^src-2602-00297-latenttsf]: [[source-2602-00297-latenttsf]]

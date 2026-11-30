---
title: "Direct Forecast"
type: concept
tags:
  - time-series-forecasting
  - multi-step-forecast
  - learning-objective
created: 2026-07-13
last_updated: 2026-11-30
source_count: 12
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
| Modern use | Dominant since Informer; TimesNet, PatchTST, iTransformer, [[tide\|TiDE]][^src-tide], [[tft\|TFT]] | Early RNNs / DeepAR-style models | [[continuous-horizon-forecasting\|CH]] (LSTM/CNN/Transformer/S4 backbones; univariate M-series & GP)[^src-continuous-horizon-forecasting] |

DF became dominant for long-horizon tasks because of faster inference, simpler implementation, and better empirical accuracy than IF under error accumulation. Earlier multi-horizon direct models such as [[tft|TFT]] and MQRNN already forecast all horizons jointly with quantile heads before the LTSF Transformer wave.[^src-fredf][^src-tft] **瓶颈接力 $\Delta$（[[continuous-horizon-forecasting|Continuous Horizon Forecasting]]）**：术语上，LTSF 语境的 DF 对应传统多步策略中的多步向量法（MS / MIMO），区别于逐整数步长单训模型的 DIR；论文将固定输出网格升级为可分离连续算子，作者报告其在 M-series 上借低秩解码参数共享（及等参数预算下无需因输出头膨胀而缩窄编码器）总体略优于或持平 MS、长步长优势进一步放大，但 M4 Daily 上四类骨干仍落后于 MS[^src-continuous-horizon-forecasting]。

## Likelihood Gap

FreDF's Theorem 3.1: the DF MSE objective equals the conditional negative log-likelihood only if $Y_t \perp Y_{t'} \mid X$. When labels are autocorrelated, DF training diverges from maximum-likelihood principles. [[fredf|FreDF]] mitigates this by supervising in an orthogonal frequency domain; [[qdf|QDF]] learns a quadratic $L_\Sigma$ with adaptive $\Sigma$ (autocorrelation + heterogeneous step weights).[^src-fredf][^src-qdf]

[[distdf|DistDF]] ([[source-distdf]], arXiv:2510.24574, ICLR 2026) sharpens the statement: the bias is $\|Y-\hat Y\|^2_{\Sigma_{|x}^{-1}}-\|Y-\hat Y\|^2_2$ under the *conditional* covariance $\Sigma_{|x}$, so it disappears only when future steps are conditionally independent given history, and Fourier/PCA transforms that diagonalize only the marginal covariance leave it in place. DistDF therefore keeps the DF multi-output head but replaces the likelihood objective with [[joint-distribution-wasserstein-alignment|joint-distribution Wasserstein alignment]] between $\mathbb{P}_{Y\mid X}$ and $\mathbb{P}_{\hat Y\mid X}$, using a [[bures-wasserstein|Bures–Wasserstein]] term on joint mean and covariance plus an MSE anchor; inference stays a single forward pass.[^src-distdf] See [[autocorrelation-bias]] for the formal bias and the Traffic case study behind this argument.

## Training Objectives and Representation Calibration

Beyond point-wise MSE, DF upgrades diverge along **action slot** (output loss, cross-window consistency, hidden/latent representation, or backbone/input structure) and **inference overhead / empirical trade-offs**:

| Method | Action Slot | Bottleneck Targeted | Core Mechanism | Backbone Change & Empirical Caveat |
|---|---|---|---|---|
| [[fredf\|FreDF]] | Output loss | Marginal label autocorrelation | Orthogonal `FFT` frequency-domain loss + time MSE | No; zero inference cost; leaves conditional correlation intact[^src-fredf][^src-distdf] |
| [[qdf\|QDF]] | Output loss | Conditional covariance & step weights | Bilevel-learned $\Sigma$ in quadratic likelihood $L_\Sigma$ | No; zero inference cost; requires $T\times T$ Cholesky bilevel training[^src-qdf] |
| [[distdf\|DistDF]] | Output loss | Conditional autocorrelation bias | Joint $(X,Y)$ vs $(X,\hat Y)$ [[bures-wasserstein\|BW]] + MSE | No; zero inference cost; Gaussian second-order moment assumption[^src-distdf] |
| [[source-alio\|AliO]] (NeurIPS 2025) | Cross-window loss | Overlapping rolling-window contradiction | Dual-forward time + `FFT` consistency with one-way stop-grad | No (zero inference cost); MSE gain mostly on ILI (17.4%), lacks component ablation[^src-alio] |
| [[source-timealign\|TimeAlign]] (ICLR 2026) | Hidden representation | History–future distribution shift & high-freq loss | Training-only future auto-reconstruction anchor (local cosine + global feature covariance) | No (zero inference cost); alignment-free backbone already nears baselines with $L$ search[^src-timealign] |
| [[source-2602-00297-latenttsf\|LatentTSF]] (ICML 2026) | Pure latent space wrapper | Latent chaos under observation-space regression | Freeze pointwise MLP AE first, then train backbone in $D$-dim latent space (MSE + Frobenius cosine) | Wrapper (frozen AE); 35/36 setups beat observation baseline, Traffic+DLinear trails[^src-2602-00297-latenttsf] |
| [[source-tailfix\|TailFix]] (NeurIPS 2026) | Backbone residual | Horizon-tail error amplification | Three zero-init gated residuals on WPMixer + TAF metric | Yes (gated blocks); ETT single-component delta ~1–3%, Traffic trails PatchTST[^src-tailfix] |
| [[source-renf\|ReNF]] | Decoder architecture | Sparse one-shot supervision & deep MLP decay | Short-to-long progressive block concatenation (BDO) + high-decay EMA | Yes (progressive head); gains stem from BDO + EMA rather than new loss[^src-renf] |
| [[source-timeseed\|TimeSeed]] (ICML 2026) | Two-stage input reconstruction | Sparse endogenous (4%) vs dense exogenous mismatch | Restore complete endogenous history via exogenous priors & multi-scale upsampling before linear forecasting | Yes (two-stage); beats DF on ETTh2/ETTm2 (MSE ~−27.4%), ETTm1 trails imputation+PatchTST[^src-timeseed] |

## Related

- [[autocorrelation-bias]] — 似然缺口理论根源：条件标签自相关导致 MSE 偏离极大似然[^src-distdf]。
- [[label-autocorrelation]] · [[heterogeneous-task-weights]] — 结构前提：未来步间条件依赖与非均匀步长权重[^src-fredf][^src-qdf]。
- [[frequency-enhanced-direct-forecast]] · [[quadratic-form-weighted-objective]] — 观测域/二次型解法：FreDF 频域正交变换与 QDF 双层 $\Sigma^{-1}$ 建模[^src-fredf][^src-qdf]。
- [[joint-distribution-wasserstein-alignment]] · [[bures-wasserstein]] — 联合分布对齐解法：DistDF 以均值与协方差 Bures–Wasserstein 散度替代单步独立 MSE[^src-distdf]。
- [[continuous-horizon-forecasting]] — 瓶颈接力 $\Delta$：将 DF 固定整数输出网格改写为可缓存基的连续步长双线性算子[^src-continuous-horizon-forecasting]。
- [[latent-space-future-state-prediction]] — 跨槽位正交路线：在潜空间进行未来状态对齐或预测的技术汇总（含 TimeAlign、LatentTSF 与 WorldTS）[^src-2602-00297-latenttsf][^src-timealign]。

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
[^src-timealign]: [[source-timealign]]
[^src-2602-00297-latenttsf]: [[source-2602-00297-latenttsf]]

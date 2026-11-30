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

**Direct forecast (DF)** is a multi-step forecasting paradigm that maps a history window $L \in \mathbb{R}^{L \times D}$ to the entire future window $Y \in \mathbb{R}^{T \times D}$ in one forward pass via a multi-output head $\hat Y = g(L)$, then optimizes a step-wise loss (typically MSE) over all horizon steps jointly.[^src-fredf]

## Contrast with Iterative Forecast (IF) and Continuous Horizon (CH)

| | Direct forecast (DF / MS) | Iterative forecast (IF / REC) | Continuous Horizon (CH) |
|--|----------------------|-------------------------|-------------------------|
| Generation | All $T$ steps in parallel on a fixed grid | One step at a time, feeding predictions back | Separable bilinear operator $\theta(y_{:t})^\top\phi(h)$ over real-valued query $h\in\mathbb{R}_+$ |
| Single-step query / decoder scaling | Full grid $O(T)$; head grows with $T$ | $O(h)$ sequential rollout | $O(1)$ via cached $\phi(h)$; decoder decoupled from $T$ |
| Label & variance structure | Ignores [[label-autocorrelation]]; variance $V_{\mathrm{MS}}$ below per-horizon DIR | Respects sequential dependence; error propagation on long horizons | Unifies REC/DIR/MS via measure $d\rho(h)$; provably lower estimation variance $V_{\mathrm{CH}}<V_{\mathrm{MS}}<V_{\mathrm{DIR}}$ under convex correlation kernel |
| Modern use | Dominant since Informer; TimesNet, PatchTST, iTransformer, [[tide\|TiDE]][^src-tide], [[tft\|TFT]] | Early RNNs / DeepAR-style models | [[continuous-horizon-forecasting\|CH]] (LSTM/CNN/Transformer/S4 backbones; univariate M-series & GP)[^src-continuous-horizon-forecasting] |

DF became dominant for long-horizon tasks because of faster inference, simpler implementation, and better empirical accuracy than IF under error accumulation. Earlier multi-horizon direct models such as [[tft|TFT]] and MQRNN already forecast all horizons jointly with quantile heads before the LTSF Transformer wave.[^src-fredf][^src-tft] **瓶颈接力 $\Delta$（[[continuous-horizon-forecasting|Continuous Horizon Forecasting]]）**：术语上，LTSF 语境的 DF 对应传统多步策略中的多步向量法（MS / MIMO），区别于逐整数步长单训模型的 DIR；论文将固定输出网格升级为可分离连续算子，作者报告其在 M-series 上借低秩解码参数共享（及等参数预算下无需因输出头膨胀而缩窄编码器）总体略优于或持平 MS、长步长优势进一步放大，但 M4 Daily 上四类骨干仍落后于 MS[^src-continuous-horizon-forecasting]。

## Likelihood Gap

FreDF's Theorem 3.1: the DF MSE objective equals the conditional negative log-likelihood only if $Y_t \perp Y_{t'} \mid L$. When labels are autocorrelated, DF training diverges from maximum-likelihood principles. [[fredf|FreDF]] mitigates this by supervising in an orthogonal frequency domain; [[qdf|QDF]] learns a quadratic $L_\Sigma$ with adaptive $\Sigma$ (autocorrelation + heterogeneous step weights).[^src-fredf][^src-qdf]

[[distdf|DistDF]] ([[source-distdf]], arXiv:2510.24574, ICLR 2026) sharpens the statement: the bias is $\|Y-\hat Y\|^2_{\Sigma_{|x}^{-1}}-\|Y-\hat Y\|^2_2$ under the *conditional* covariance $\Sigma_{|x}$, so it disappears only when future steps are conditionally independent given history, and Fourier/PCA transforms that diagonalize only the marginal covariance leave it in place. DistDF therefore keeps the DF multi-output head but replaces the likelihood objective with [[joint-distribution-wasserstein-alignment|joint-distribution Wasserstein alignment]] between $\mathbb{P}_{Y\mid X}$ and $\mathbb{P}_{\hat Y\mid X}$, using a [[bures-wasserstein|Bures–Wasserstein]] term on joint mean and covariance plus an MSE anchor; inference stays a single forward pass.[^src-distdf] See [[autocorrelation-bias]] for the formal bias and the Traffic case study behind this argument.

## Training Objectives and Representation Calibration

Beyond point-wise MSE, DF upgrades fall along orthogonal action slots—output-space loss, cross-window consistency, hidden representation alignment, and decoder architecture—with distinct trade-offs on training vs inference cost:

| Method | Action Slot | Bottleneck Targeted | Core Mechanism | Inference Cost & Key Caveat |
|---|---|---|---|---|
| [[fredf\|FreDF]] | Output loss | Marginal label autocorrelation | Orthogonal `FFT` frequency-domain loss + time MSE | Zero; leaves conditional correlation intact[^src-fredf][^src-distdf] |
| [[qdf\|QDF]] | Output loss | Conditional covariance & step weights | Bilevel-learned $\Sigma$ in quadratic likelihood $L_\Sigma$ | Zero; requires $T\times T$ Cholesky bilevel training[^src-qdf] |
| [[distdf\|DistDF]] | Output loss | Conditional autocorrelation bias | Joint $(X,Y)$ vs $(X,\hat Y)$ [[bures-wasserstein\|BW]] + MSE | Zero; Gaussian second-order moment assumption[^src-distdf] |
| [[source-alio\|AliO]] | Cross-window loss | Overlapping rolling-window contradiction | Dual-forward time + `FFT` consistency with one-way stop-grad | Zero; MSE gain mostly on high-inconsistency ILI[^src-alio] |
| [[source-timealign\|TimeAlign]] | Hidden representation | History–future distribution shift & high-freq loss | Training-only future auto-reconstruction anchor (local cosine + global feature covariance) | Zero; alignment-free backbone already nears baselines with $L$ grid search[^src-timealign] |
| [[source-tailfix\|TailFix]] | Backbone residual | Horizon-tail error amplification | Three zero-init gated residuals on WPMixer + TAF metric | Adds gated blocks; ETT single-component delta small, Traffic trails PatchTST[^src-tailfix] |
| [[source-renf\|ReNF]] | Decoder architecture | Sparse one-shot supervision & deep MLP decay | Short-to-long progressive block concatenation (BDO) + high-decay EMA | Multi-stage decoder; gains stem from BDO + EMA rather than new loss[^src-renf] |

## Paradigm Contrast Under Sparse Endogenous Inputs

When endogenous history is extremely sparse (4% or single point) while exogenous variables remain dense, direct multi-step mapping from sparse endogenous points to future horizons suffers severe scale and causality mismatch. **范式对照（[[source-timeseed|TimeSeed]], ICML 2026）**：replacing direct forecasting with two-stage input-side history reconstruction (using dense exogenous priors and multi-scale upsampling to restore complete endogenous history before linear forecasting) drives its primary gain—reducing MSE by ~27.4% and MAE by ~14.2% on average on ETTh2/ETTm2 over direct forecasting—though two-step imputation + PatchTST still outperforms TimeSeed on ETTm1 (0.041 vs 0.068) and TSFMs are not evaluated.[^src-timeseed]

## Related

- [[label-autocorrelation]] · [[heterogeneous-task-weights]] — 理论前提：DF 逐点 MSE 忽视的条件自相关与非均匀步长权重。
- [[frequency-enhanced-direct-forecast]] · [[quadratic-form-weighted-objective]] — 损失详述：FreDF 频域去相关与 QDF 双层协方差二次型。
- [[joint-distribution-wasserstein-alignment]] · [[bures-wasserstein]] — 损失详述：DistDF 联合分布 Wasserstein 上界与闭式散度。
- [[tide|TiDE]] · [[tft|TFT]] — 典型 DF 骨干：LTSF 浪潮前后的多输出直接预测架构。
- [[source-timeseed|TimeSeed]] — 范式对照：极稀疏内生输入下改用两阶段输入侧历史重构替代直接预测（ICML 2026）。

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

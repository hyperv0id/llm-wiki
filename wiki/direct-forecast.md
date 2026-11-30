---
title: "Direct Forecast"
type: concept
tags:
  - time-series-forecasting
  - multi-step-forecast
  - learning-objective
created: 2026-07-13
last_updated: 2026-11-30
source_count: 10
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
| Modern use | Dominant since Informer; TimesNet, PatchTST, iTransformer, [[tide|TiDE]][^src-tide], [[tft|TFT]] | Early RNNs / DeepAR-style models | [[continuous-horizon-forecasting|CH]] (LSTM/CNN/Transformer/S4 backbones; univariate M-series & GP)[^src-continuous-horizon-forecasting] |

DF became dominant for long-horizon tasks because of faster inference, simpler implementation, and better empirical accuracy than IF under error accumulation. Earlier multi-horizon direct models such as [[tft|TFT]] and MQRNN already forecast all horizons jointly with quantile heads before the LTSF Transformer wave.[^src-fredf][^src-tft] **瓶颈接力 $\Delta$（[[continuous-horizon-forecasting|Continuous Horizon Forecasting]]）**：术语上，LTSF 语境的 DF 对应传统多步策略中的多步向量法（MS / MIMO），区别于逐整数步长单训模型的 DIR；论文将固定输出网格升级为可分离连续算子，作者报告其在 M-series 上借低秩解码参数共享（及等参数预算下无需因输出头膨胀而缩窄编码器）总体略优于或持平 MS、长步长优势进一步放大，但 M4 Daily 上四类骨干仍落后于 MS[^src-continuous-horizon-forecasting]。

## Likelihood Gap

FreDF's Theorem 3.1: the DF MSE objective equals the conditional negative log-likelihood only if $Y_t \perp Y_{t'} \mid L$. When labels are autocorrelated, DF training diverges from maximum-likelihood principles. [[fredf|FreDF]] mitigates this by supervising in an orthogonal frequency domain; [[qdf|QDF]] learns a quadratic $L_\Sigma$ with adaptive $\Sigma$ (autocorrelation + heterogeneous step weights).[^src-fredf][^src-qdf]

[[distdf|DistDF]] ([[source-distdf]], arXiv:2510.24574, ICLR 2026) sharpens the statement: the bias is $\|Y-\hat Y\|^2_{\Sigma_{|x}^{-1}}-\|Y-\hat Y\|^2_2$ under the *conditional* covariance $\Sigma_{|x}$, so it disappears only when future steps are conditionally independent given history, and Fourier/PCA transforms that diagonalize only the marginal covariance leave it in place. DistDF therefore keeps the DF multi-output head but replaces the likelihood objective with [[joint-distribution-wasserstein-alignment|joint-distribution Wasserstein alignment]] between $\mathbb{P}_{Y\mid X}$ and $\mathbb{P}_{\hat Y\mid X}$, using a [[bures-wasserstein|Bures–Wasserstein]] term on joint mean and covariance plus an MSE anchor; inference stays a single forward pass.[^src-distdf] See [[autocorrelation-bias]] for the formal bias and the Traffic case study behind this argument.

- **设定归属与末端退化修补（[[source-tailfix|TailFix]], NeurIPS 2026）**：针对 DF 误差沿预测步长向末端放大的现象，在 WPMixer 骨干外叠加三处零初始化近恒等门控残差并提出尾/头误差比指标 TAF（$\rho=0.25$），但 ETT 单组件消融仅变动 $0.004\text{–}0.009$（$1\%\text{–}3\%$）且 Traffic（$L=1200$）MSE $0.410$ 逊于原版 WPMixer（$0.403$）与 [[patchtst|PatchTST]]（$0.391$）[^src-tailfix]。
- **特例与机制改良（[[source-renf|ReNF]]）**：针对 DF 一次前向监督稀疏与深层时间维网络退化，提出将历史与上一层较短子预测拼接输入下一层、由短到长逐段递进输出（BDO），并沿用 TimeBridge 的 $1/n$ 短程加权时频 MAE 损失与高衰减 EMA 早停；消融显示主要收益来自 BDO 抑制深层 MLP 退化与 EMA 稳定泛化，而非独立验证的新损失[^src-renf]。
- **前提归属与跨窗口一致性正则（[[source-alio|AliO]], NeurIPS 2025）**：仅在 DF 一次输出整段未来步时才产生相邻滚动窗口重叠预测矛盾；AliO 不改骨干，训练期同步前向相邻窗口并对重叠未来段施加时域与 `FFT` 复频域一致性对齐及单向 stop-gradient Regression Pulling（推理零开销），跨 7 骨干显著压低重叠差异 TAM（表 1 最高降 70.5%），但常规 MSE 仅在初始一致性极差的 ILI 明显下降（17.4%），ECL/Weather 基本持平[^src-alio]。

## Paradigm Contrast Under Sparse Endogenous Inputs

When endogenous history is extremely sparse (4% or single point) while exogenous variables remain dense, direct multi-step mapping from sparse endogenous points to future horizons suffers severe scale and causality mismatch. **范式对照（[[source-timeseed|TimeSeed]], ICML 2026）**：replacing direct forecasting with two-stage input-side history reconstruction (using dense exogenous priors and multi-scale upsampling to restore complete endogenous history before linear forecasting) drives its primary gain—reducing MSE by ~27.4% and MAE by ~14.2% on average on ETTh2/ETTm2 over direct forecasting—though two-step imputation + PatchTST still outperforms TimeSeed on ETTm1 (0.041 vs 0.068) and TSFMs are not evaluated.[^src-timeseed]

## Related

- [[label-autocorrelation]], [[heterogeneous-task-weights]]
- [[frequency-enhanced-direct-forecast]], [[quadratic-form-weighted-objective]], [[joint-distribution-wasserstein-alignment]], [[bures-wasserstein]]
- [[fredf]], [[qdf]], [[distdf]], [[tide]], [[tft]]
- [[source-fredf]], [[source-qdf]], [[source-distdf]], [[source-tide]], [[source-tft]], [[source-timeseed]], [[source-tailfix]], [[source-renf]], [[source-alio]]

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

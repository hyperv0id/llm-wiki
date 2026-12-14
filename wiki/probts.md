---
title: "ProbTS"
type: entity
tags:
  - time-series
  - benchmark
  - probabilistic-forecasting
  - point-forecasting
  - foundation-model
  - neurips-2024
created: 2026-07-13
last_updated: 2026-12-14
source_count: 3
confidence: medium
status: active
---

# ProbTS

**ProbTS** 是 Microsoft Research Asia 与 HKUST(GZ)/清华联合提出的时间序列预测基准工具，发表于 NeurIPS 2024 Datasets and Benchmarks Track（arXiv:2310.07446）[^src-probts]。它把“跨 horizon 的精确点预测 + 可靠分布预测”视为统一本质需求，提供数据集、指标、模型与分析管线，并开源于 `microsoft/ProbTS`[^src-probts]。

## 设计目标

既有工作常分别优化长程点预测或短程概率估计，导致方法偏好被局部场景扭曲[^src-probts]。ProbTS 的目标是：

1. 在**短程与长程**设定下同时评估模型；
2. 同时报告**点指标**（NMAE、MAE、MSE、NRMSE、MASE 等）与**分布指标**（CRPS、CRPS-sum）；
3. 用可量化数据特征解释“为何某类方法只在某类场景赢”；
4. 显式对比 [[ar-vs-nar-decoding|AR vs NAR]]、分布估计方式与归一化策略[^src-probts]。

## 核心模块

| 模块 | 内容 |
|------|------|
| Data | 短程：Exchange/Solar/Electricity/Traffic/Wikipedia；长程：ETT/Electricity/Traffic/Weather/Exchange/ILI 等；统一切分与预处理[^src-probts] |
| 数据特征 | 趋势 $F_T$、季节 $F_S$（STL 分解）、[[non-gaussianity|非高斯性]]（窗口内经验分布与拟合高斯间的 $\mathrm{JS}$ 散度）[^src-probts] |
| Model | 编码器 $f_\phi$ + 预测头 $p_\theta$；AR：逐步 $h_t=f_\phi(x_{t-1},c_t,h_{t-1})$；NAR：一次生成 $h_{t+1:t+T}$[^src-probts] |
| 分布估计 | 点头 / 预定义似然头（Gaussian、Student-t、混合等）/ 神经生成模块（RealNVP、MAF、Diffusion）[^src-probts] |
| 归一化 | [[instance-normalization|RevIN]]（长程点预测线常见）vs 均值缩放（短程概率线常见）[^src-probts] |
| Evaluator | 统一反归一化后的点/分布指标；概率采样常用 100 条轨迹估计经验 CDF[^src-probts] |

## 覆盖模型（代表性）

- **长程点预测**：iTransformer、[[patchtst|PatchTST]]、TimesNet、N-HiTS、LTSF-Linear 等[^src-probts]
- **短程/概率**：GRU-NVP / GRU-MAF / Trans-MAF、[[timegrad|TimeGrad]]、[[csdi|CSDI]][^src-probts]
- **通用骨架与朴素基线**：Linear、GRU、Transformer、global/batch mean[^src-probts]
- **基础模型（零样本）**：Lag-Llama、[[timesfm|TimesFM]]、Timer、MOIRAI、[[chronos|Chronos]]、UniTS 等[^src-probts]

## 关键经验结论

- 长程定制架构的优势在短程、高非高斯性场景显著收缩[^src-probts]。
- 既有概率方法在长程分布预测上整体不足：AR 误差累积，NAR 扩散显存/效率受限[^src-probts]。
- AR 在强季节性上可胜过 NAR 点预测模型；RevIN 常缓解长程 AR 误差累积，但短程概率线更依赖均值缩放[^src-probts]。
- TSFM 复现同样的 AR 长程劣势与复杂分布建模短板；领域专用概率模型（如 CSDI）在高非高斯性上仍不可被预定义分布头轻易替代[^src-probts]。

## 相关页面

- [[source-probts]] — 论文源摘要：基准动机、评测管线设计与主要经验发现。
- [[fev-bench]] — **瓶颈接力 $\Delta$**：ProbTS 打通了无协变量场景下短程分布与长程点预测的对齐[^src-probts]；[[fev-bench]] 则将评测推向 7 域 96 唯一集（100 项任务）的现实外生协变量（46 项）与多变量任务（35 项），并补齐 9 分位 SQL 技能分、任务级配对 Bootstrap 95% 置信区间与泄露控制[^src-fev-bench]。
- [[k2vae|K²VAE]] — **瓶颈接力 $\Delta$**：针对 ProbTS 揭示的「长程窗口下多步扩散/流模型误差累积且显存受限」瓶颈[^src-probts]，K²VAE 以测量空间混合 Koopman 线性化结合神经网络卡尔曼滤波生成单步变分后验，短程 CRPS 较 CSDI 降约 7.3%、长程较 PatchTST 降约 20.9% 并维持 0.094 GB 级峰值显存（短程高维集 Electricity-S 与 Traffic-S 仍略逊 CSDI/TimeGrad）[^src-k2vae]。
- [[ar-vs-nar-decoding]] — 核心解码对比维度：自回归逐步累积误差与非自回归一步生成间的权衡。
- [[non-gaussianity]] — 核心分布统计维度：刻画窗口非高斯偏离程度以解释不同概率头分化表现。
- [[instance-normalization]] — 归一化策略对照：长程点预测常用的 RevIN 与短程概率模型常用的均值缩放对比。
- [[generative-time-series-forecasting]] — 所属问题类：概率预测模型的生成范式谱系与多步/单步演进背景。

[^src-probts]: [[source-probts]]
[^src-fev-bench]: [[source-fev-bench]]
[^src-k2vae]: [[source-k2vae]]

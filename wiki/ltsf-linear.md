---
title: "LTSF-Linear"
type: entity
tags:
  - time-series
  - forecasting
  - linear-model
  - baseline
  - LTSF
  - transformer-critique
created: 2026-05-30
last_updated: 2026-11-30
source_count: 8
confidence: high
status: active
---

# LTSF-Linear

**LTSF-Linear** is a set of one-layer linear models introduced by Zeng et al. (2022) as a baseline for long-term time series forecasting (LTSF). Despite their simplicity, Zeng et al. report that LTSF-Linear models outperform existing Transformer-based LTSF models on nine benchmarks by 20%–50%, raising fundamental questions about the effectiveness of Transformer architectures for time series forecasting[^src-zeng-2022-are-transformers-effective].

## Core Formulation

Let $L$ denote the lookback window length, $H$ the prediction horizon, and $C$ the number of variate channels. The basic formulation directly regresses historical time series for future prediction via a weighted sum: $\hat{X}_i = W X_i$, where $W \in \mathbb{R}^{H \times L}$ is a linear layer along the temporal axis, $X_i \in \mathbb{R}^L$ is the history of the $i$-th variate ($i=1,\dots,C$), and $\hat{X}_i \in \mathbb{R}^H$ is its forecast. LTSF-Linear shares weights across different variates and does not model cross-channel correlations[^src-zeng-2022-are-transformers-effective].

## Three Variants

### Vanilla Linear
A single one-layer linear model: $\hat{X}_i = W X_i$. Simplest direct multi-step forecasting via temporal linear layer.

### DLinear (Decomposition-Linear)
Combines the decomposition scheme from [[autoformer|Autoformer]] with linear layers:
1. Decompose raw input into **trend** (moving average kernel, size 25) and **seasonal** (remainder) components
2. Apply separate one-layer linear layers to each component
3. Sum the two features for final prediction

DLinear explicitly handles trend, enhancing vanilla linear when there is a clear trend in the data. The decomposition follows [[autoformer|Autoformer]] and [[fedformer|FEDformer]]'s approach[^src-zeng-2022-are-transformers-effective].

### NLinear (Normalization-Linear)
To handle **distribution shift** between training and testing data:
1. Subtract the last value of the input sequence: $X_i' = X_i - X_i^{L}$
2. Pass through linear layer: $\hat{X}_i' = W X_i'$
3. Add back the subtracted value: $\hat{X}_i = \hat{X}_i' + X_i^{L}$

This simple normalization avoids large errors when model predictions fall outside the distribution of true values. NLinear anticipates later [[instance-normalization|RevIN-style]] approaches[^src-zeng-2022-are-transformers-effective].

## Characteristics and Empirical Findings

- **O(1) maximum signal traversing path length**: Shorter path avoids multi-layer attenuation, enabling both short-range and long-range temporal mapping with $H \times L$ weights per layer (two layers in DLinear)[^src-zeng-2022-are-transformers-effective].
- **Interpretability & simplicity**: Weight visualization reveals periodicity patterns (e.g., Traffic weights show daily 24-step and weekly 168-step periodicity) and trend sensitivity, with minimal hyperparameter tuning[^src-zeng-2022-are-transformers-effective].
- **Benchmark profile**: Across nine LSTF benchmarks, the authors report DLinear excels on clear trend/seasonality series (Traffic, Weather), NLinear excels under distribution shift (ETTh1/h2, ILI), and even naive Repeat outperforms Transformer baselines on Exchange-Rate[^src-zeng-2022-are-transformers-effective].

## Why Linear Models Remain Competitive

Zeng et al. argue that long-term forecasting depends primarily on capturing **trend and periodicity** — information that temporal linear layers naturally extract. Self-attention, being permutation-invariant, risks losing temporal ordering despite positional encoding and overfitting temporal noise on longer lookbacks[^src-zeng-2022-are-transformers-effective].

## Limitations

- Cannot capture temporal dynamics from abrupt change points
- Limited model capacity from a single linear layer
- Serves primarily as a strong baseline rather than a general nonlinear dynamics model

## Subsequent Evolution & Wrapper Routes

后续工作围绕**参数/预处理重估**、**线性参数压缩**与**即插即用外围包装**三条正交轴对 LTSF-Linear（尤其是 DLinear）展开再评估或改造：

| 路线代表 | 干预槽位 | 相对原版 DLinear 的 $\Delta$ | 实证定位与边界 |
|---|---|---|---|
| **[[searchcast\|SearchCast]]**（arXiv:2606.27282） | 闭式求解与预处理搜索 | 固定闭式 Ridge 替代 SGD 线性层，预算转向四轴预处理分组搜索[^src-2606-27282-ltsf-linear-models] | 8 基准中 7 项线性类最优、6/8 胜非线性基线，主张线性弱势多源自预处理欠调[^src-2606-27282-ltsf-linear-models] |
| **[[source-timebase\|TimeBase]]**（ICML 2025） | 段级低秩基压缩 | 去掉 MovingAvg，按主周期 $P$ 分段以正交约束线性层抽 $R=6$ 基再线性重构，复杂度 $O(HL)\to O(NR)$[^src-timebase] | 极低参数逼近或持平强基线，但依赖周期 $P$ 先验且保持通道独立[^src-timebase] |
| **[[source-mixlinear\|MixLinear]]**（ICLR 2026） | 时频极低秩因子化 | 下采样后并联时域 2D 分段双线性分解与频域秩-2 复投影，压缩至百参数级[^src-mixlinear] | 8 基准 MSE 与极简基线同量级，但主表缺 MAE 且低维/高维对时频分支依赖分化[^src-mixlinear] |
| **[[source-cats\|CATS]]**（ICML 2024） | 前置虚拟外生包装 | 在保留 DLinear 主体的同时，从原始时间序列（OTS，Original Time Series）派生 8 类虚拟辅助序列并配 OTS 残差捷径与双维稀疏门控[^src-cats] | 显著改善 DLinear，但 CATS 固定输入长 $L=720$ 配时间截断而基线跨 $\{96,192,336,720\}$ 调优[^src-cats] |
| **[[source-2602-00297-latenttsf\|LatentTSF]]**（ICML 2026） | 潜空间迁移包装 | 保留 DLinear 主体，将输入输出通道维 $C$ 换为冻结逐时刻 MLP 自编码器构建的潜维 $D$ 并纯潜空间监督[^src-2602-00297-latenttsf] | 6 长时序基准中 5 项降错（Electricity 仅潜空间 MSE 降错约 8.8%），Traffic 略逊原版且受显存限未测 $D>C$ 扩展[^src-2602-00297-latenttsf] |

## Connections

- **历史基线对照**：[[informer]] — LTSF-Linear 最初质疑并对比的长程注意力基线之一[^src-zeng-2022-are-transformers-effective]。
- **分解继承与对照**：[[autoformer]] — DLinear 的趋势-季节滑动平均分解直接沿用自 Autoformer（并与 [[fedformer]] 同为早期的频域/分解 Transformer 对照）[^src-zeng-2022-are-transformers-effective]。
- **长程设定溯源**：[[lstf|LSTF]] — LTSF-Linear 评测所在的长序列预测任务设定[^src-zeng-2022-are-transformers-effective]。
- **归一化先驱**：[[instance-normalization|RevIN/Instance Normalization]] — NLinear 末值平移预处理的前驱思想[^src-zeng-2022-are-transformers-effective]。
- **鲁棒 MLP 扩展**：[[rstib-mlp|RSTIB-MLP]] — 沿线性/MLP 路线进一步引入信息瓶颈正则化以提升抗噪性[^src-rstib]。
- **容量与协变量扩展**：[[tide|TiDE]] — 保留全局线性残差以包含 DLinear 映射为特例，并叠加残差 MLP 与 [[temporal-decoder|temporal decoder]] 接入协变量[^src-tide]。

[^src-zeng-2022-are-transformers-effective]: [[source-zeng-2022-are-transformers-effective]]
[^src-rstib]: [[source-rstib-mlp]]
[^src-tide]: [[source-tide]]
[^src-2606-27282-ltsf-linear-models]: [[source-2606-27282-ltsf-linear-models]]
[^src-timebase]: [[source-timebase]]
[^src-mixlinear]: [[source-mixlinear]]
[^src-cats]: [[source-cats]]
[^src-2602-00297-latenttsf]: [[source-2602-00297-latenttsf]]

---
title: "Quantifying Uncertainty in Deep Spatiotemporal Forecasting"
type: source-summary
tags:
  - uncertainty-quantification
  - spatiotemporal-forecasting
  - bayesian-inference
  - quantile-regression
  - benchmark-study
  - sgmcmc
created: 2026-12-13
last_updated: 2026-12-13
source_count: 1
confidence: medium
status: active
---

# Quantifying Uncertainty in Deep Spatiotemporal Forecasting

论文指出，深度时空预测研究大多只报告点预测误差，置信区间往往在各自的目标函数与算力预算下单独报告，缺少同一基准下的横向口径[^src-quantifying-uncertainty-st]。本文不提出新骨干模型，而是将六种不确定性量化方案——频率派的 Bootstrap、分位数回归、样条分位数回归、平均区间分数回归，与贝叶斯派的蒙特卡洛 Dropout（MC Dropout）、随机梯度马尔可夫链蒙特卡洛（SG-MCMC）——纳入统一统计决策框架，分别嫁接到同一份点预测主干上，在网格型空气质量、图结构道路交通与州级疫情死亡三类任务上横评[^src-quantifying-uncertainty-st]。结果表明，两类路线在点精度与区间质量上各有侧重：后验采样在均值预测上更稳健，而直接优化分位数或区间分数的方法给出的覆盖更充分[^src-quantifying-uncertainty-st]。计算开销也呈现明确取舍：分位数与区间回归训练单组区间最省算力，但新增置信水平需重新训练；采样类一次采样即可拼接多个置信水平，代价是并行推理与多链采样的开销[^src-quantifying-uncertainty-st]。

## 核心做法

**统一框架**：将预测器记为参数化函数 $f(\theta)$，频率派从数据侧刻画波动（重采样训练集或直接回归区间边界），贝叶斯派从参数侧刻画波动（施加先验并对参数后验采样、以样本均值作点预测）[^src-quantifying-uncertainty-st]。两者差异不在网络结构，而在不确定性来源的建模位置；小样本下先验正则能抑制方差，而重采样在样本稀少时方差更大[^src-quantifying-uncertainty-st]。

**评分口径**：采用平均区间分数（MIS，将区间宽度与上下越界惩罚按显著性水平加权求和后取平均）作为统一标尺；论文证明最小化 MIS 的最优区间恰好对应名义置信水平的经验分位数，因此 MIS 越低说明区间在保持覆盖的同时不过度冗余[^src-quantifying-uncertainty-st]。

**六种装配**（均嫁接于同一份点预测主干之上）[^src-quantifying-uncertainty-st]：

- **Bootstrap**：按随机权重对训练样本索引重采样并独立重训多个模型，以多模型预测的高低分位构成区间。
- **分位数回归**：将单点输出头替换为多分支输出头，用分位数（pinball）损失直接回归各置信水平对应的上下边界。
- **样条分位数回归**：用单调分片线性样条参数化整条分位函数，以连续排序概率分数（CRPS）为损失，靠单调约束防止不同置信水平的区间交叉。
- **MIS 回归**：多头同时输出上界、下界与点预测，直接最小化「区间宽度 + 越界惩罚 + 点误差」的加权目标。
- **MC Dropout**：推理阶段保留 Dropout 掩码执行多次前向传播，将多次输出视为参数后验的近似样本。
- **SG-MCMC**：在参数空间运行带随机梯度的热浴动力学采样，待多条并行链收敛后收集参数样本做前向推理，以样本均值作点预测、样本分位数构成区间。

**主干适配与选型**：网格数据采用卷积长短期记忆网络（ConvLSTM，将站点观测按距离倒数加权插值到规则网格并与气象场联合输入），图结构数据采用扩散卷积循环网络（DCRNN，邻接矩阵由路网距离高斯核或州际日均航空客流构建）[^src-quantifying-uncertainty-st]。选型上，数据与算力充裕时选用 SG-MCMC 或 Bootstrap；算力受限时选用 MIS 或分位数回归；小样本场景下 SG-MCMC 凭借先验正则表现更稳健；需输出多档置信水平时，分位数与区间回归成本随置信水平数线性增长，而采样类无需重训[^src-quantifying-uncertainty-st]。

## 证据

1. **定位与主结论**：本文定位为横评基准而非新模型；在三类时空任务上，论文报告 SG-MCMC 的均值误差全线最低且低于未加不确定性量化的原始主干，而区间分数最好的是直接优化 MIS 的 MIS 回归，分位数回归次之[^src-quantifying-uncertainty-st]。
2. **真实涨点归因**：系统性消融仅覆盖采样数扫描，Bootstrap 与 SG-MCMC 的区间分数均随并行样本数增加而下降，表明区间误差主要源于采样方差而非网络容量，且 SG-MCMC 收敛更快[^src-quantifying-uncertainty-st]。小样本疫情任务中「深度模型修正机理模型残差」将误差降至直接预测的约三分之一，但该增益来自机理先验而非不确定性量化方法[^src-quantifying-uncertainty-st]。
3. **证据缺口与负结果**：在有限样本设定下 Bootstrap 表现偏弱，MC Dropout 均值尚可但区间分数常居末位，样条分位数回归虽消除区间交叉却因样条节点偏少导致区间分数增大[^src-quantifying-uncertainty-st]。实证中区间分数与点精度并不同向，更小的 MIS 常伴随更宽的区间，作者指出此时区间未能真实反映预测误差；此外横评未纳入分布无关的共形校准方法[^src-quantifying-uncertainty-st]。

## 局限

论文自述三点边界：其一，现有方法的置信区间不反映预测精度，作者推测源于样本有限与动力学过于复杂；其二，各方法的推断过程把 minibatch 当作独立同分布样本，没有利用数据的时空结构，作者把「显式利用时空结构设计推断算法」列为后续方向；其三，把贝叶斯可信区间与频率派置信区间结合以同时兼顾均值预测与覆盖，仍是未解决的问题[^src-quantifying-uncertainty-st]。

## 相关页面

- [[traffic-forecasting|交通预测]] — 评测口径对照：本页在 METR-LA 交通数据集上沿用 DCRNN 主干，给出「点误差排序与区间分数排序不同向」的横评结论，可作为该领域报告区间质量时的基线口径。
- [[source-stup|STUP]] — 同槽位对照：STUP 用单模型双流方差头直接补上点估计缺区间的缺口，本页则横评通用不确定性量化装配并指出覆盖与均值精度分属两侧，两者是同槽位上的横评视角与单方法视角。
- [[conformal-prediction|共形预测]] — 槽位空缺：本页横评的六种方法全在分位数、重采样与贝叶斯三族内，分布无关的共形校准未被纳入，正是该页所补的位置。
- [[generative-time-series-forecasting|生成式时序预测]] — 跨槽位正交（本页口径外的对照推断）：生成式路线靠采样得到分布，本页对采样数与区间分数关系的扫描为该路线的采样预算提供一个参照量。

> 出版：arXiv:2105.11982v2（2021-06，KDD '21）；Dongxia Wu、Liyao Gao、Xinyue Xiong、Matteo Chinazzi、Alessandro Vespignani、Yi-An Ma、Rose Yu（UC San Diego / University of Washington / Northeastern University）。

[^src-quantifying-uncertainty-st]: [[source-quantifying-uncertainty-st]]

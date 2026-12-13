---
title: "Spatial-Temporal Identity (STID): A Simple Baseline for Multivariate Time Series Forecasting"
type: source-summary
tags:
  - time-series
  - traffic-forecasting
  - multivariate-forecasting
  - mlp
  - identity-embedding
  - efficiency-baseline
created: 2026-12-13
last_updated: 2026-12-13
source_count: 1
confidence: medium
status: active
---

# Spatial-Temporal Identity (STID): A Simple Baseline for Multivariate Time Series Forecasting

时空图网络在多元时序预测上不断叠加图卷积与序列模块，精度提升却趋于边际；同期纯多层感知机则受限于一道基本障碍：按滑动窗口切片后，不同传感器在同一窗口的历史读数、同一传感器在不同周同一时段的读数往往十分相似，但未来走势不同，模型无从区分这些样本[^src-stid]。STID 的做法是把身份信息直接补入输入——为每个变量、一天内每个时间槽与一周内每一天各自学习一张可训练嵌入表，查表后与历史窗口的线性投影拼接，再送入残差多层感知机和线性预测头[^src-stid]。论文据此主张，时空图网络的收益中有相当部分来自其顺带缓解了空间维度的样本不可区分性；显式注入身份后，图传播不再必需[^src-stid]。论文在五个公开数据集上报告，这套纯多层感知机结构在精度上与同代强图基线持平或略优，单轮训练开销低约一个量级[^src-stid]。

## 核心做法

论文把性能瓶颈归因于样本不可区分性，而非感受野或模型容量，因此只在输入端补入位置标识，整条前向路径均由标准算子组成[^src-stid]：

- **输入线性投影**：将长度 $P$ 的历史窗口通过单层全连接映射到 $D$ 维隐向量，不使用分块、卷积或循环结构[^src-stid]。
- **三张身份嵌入表**：空间身份表 $E\in\mathbb{R}^{N\times D}$ 为 $N$ 个变量各分配一行；日内时刻身份表（Time in Day）$T^{\text{TiD}}\in\mathbb{R}^{N_d\times D}$ 按采样频率将一天划分为 $N_d$ 个槽位；周内日身份表（Day in Week）$T^{\text{DiW}}\in\mathbb{R}^{7\times D}$ 为星期一至星期日各分配一行。三张表均随机初始化并随任务联合训练，不编码观测数值[^src-stid]。
- **通道拼接与残差预测头**：将历史隐向量与查表得到的三个身份嵌入在通道维拼接为 $4D$ 维，经 3 个保持维度不变的残差块（每块为两层全连接、激活函数与跳跃相加）编码后，由末层全连接一次性回归未来 $F$ 步，以平均绝对误差（MAE）和 Adam 优化器训练[^src-stid]。

由于嵌入表按变量与时间位置索引并在全部窗口间共享，其参数量与历史窗口长度和样本数无关[^src-stid]。代价是空间身份表参数随变量数 $N$ 线性增长，且按变量下标查表要求训练与推断的变量集合保持一致；换来的是无需预定义邻接矩阵、图卷积或循环单元[^src-stid]。

## 证据

1. **定位与主结论**：论文报告在五个公开数据集的各预测步上，STID 总体与同代强图基线持平或略优，且不含图传播（PEMS04 平均 MAE 约 18.3，强图基线约 19.0；单轮训练约 5 秒，图方法数十至百余秒）[^src-stid]。
2. **真实涨点归因**：PEMS04 消融实验显示，移除空间身份嵌入导致的精度下降最大（平均 MAE 由 18 出头升至 21 以上），远大于移除日内或周内身份嵌入的影响，表明核心收益来自变量可区分性而非多层感知机深度或周期编码[^src-stid]。
3. **证据缺口与负结果**：实验局限于变量集合固定、预测步长为 12 的五个公开数据集，未验证新增传感器或跨城市迁移场景；依赖预定义图的基线在 Electricity 数据集上未参与对比[^src-stid]。

## 相关页面

- [[stid|STID]] — 同一对象的二手汇总页：本页提供一手出处，该页汇总其他论文对它的复用方式与转引数字。
- [[traffic-forecasting-architecture-trends|交通预测架构趋势]] — 同槽位对照：STID 是「复杂度还债」主线中将图传播降为零的极简方案。
- [[large-scale-spatial-temporal-graph|大规模时空图]] — 开销结构反转：STID 将图传播的平方级开销替换为随变量数线性的身份查表，是该页「无结构方法」的最简形态。
- [[over-smoothing-in-gnns|GNN 过平滑]] — 问题同构、解法正交：两者均针对表征趋同导致的样本不可区分问题，STID 在输入端补身份而非改造消息传递。
- [[traffic-forecasting|交通预测]] — 上位领域页：STID 属于无显式图结构的轻量基线分支。

> 出版：CIKM '22（2022-10，Atlanta）；Zezhi Shao、Zhao Zhang、Fei Wang、Wei Wei、Yongjun Xu（中科院计算所 / 华中科技大学）；arXiv:2208.05233v2。

[^src-stid]: [[source-stid]]

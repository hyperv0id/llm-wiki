---
title: "STRAP: Spatio-Temporal Pattern Retrieval for Out-of-Distribution Generalization"
type: source-summary
tags:
  - spatio-temporal
  - retrieval-augmented
  - out-of-distribution
  - continual-learning
  - graph-neural-network
  - pattern-library
created: 2026-12-13
last_updated: 2026-12-13
source_count: 1
confidence: medium
status: active
---

# STRAP: Spatio-Temporal Pattern Retrieval for Out-of-Distribution Generalization

流式时空图上的预测模型会反复遇到图结构与时间动态同时漂移：沿用旧参数导致灾难性遗忘，从头重训丢掉历史，回放历史样本又分不清哪些旧知识对当前预测真有用[^src-strap]。STRAP 把历史模式搬到模型外面显式存放——每段历史子图配一把由拓扑与信号描述子拼成的键，值是冻结预训练骨干编码出的子图表征，推理时按键的相似度取回若干条模式，与当前观测加权融合后再解码[^src-strap]。键与值分离让检索索引能随数据流持续更新，而模型参数不必承担记住全部历史的职责[^src-strap]。论文报告在三个真实流式图数据集、四种时空图骨干上，其平均误差低于预训练/重训、架构改造、正则约束与历史回放四类基线，改进量级为个位数百分比[^src-strap]。

## 核心做法

论文的核心假设是：历史信息只有一部分对当前预测有正增益，全部压进参数既会忘也会互相干扰，因此要把「存什么」和「用哪一段」解耦[^src-strap]。

- **三路子图切块**：空间路沿时间轴切重叠窗口，窗口内对邻接矩阵与节点特征取均值，压成近似静态图；时间路固定一个中心节点及其多跳邻域，保留整段演化；时空路先用谱聚类把节点划成社区，再按时间窗口截取社区子图[^src-strap]。
- **键 = 手工描述子归一化拼接**：空间侧为度分布统计量、聚类系数、最短路长度统计量与 Forman–Ricci 曲率（边的几何曲率统计）；时间侧为统计矩、傅里叶主频及能量、小波多分辨率系数、自相关函数与熵；时空键取空间键与时间键的逐元素外积[^src-strap]。这些描述子不走梯度，对漂移的响应是确定性的，也不会被新数据覆盖[^src-strap]。
- **值 = 冻结骨干的池化表征**：把子图送进一个冻结的预训练时空图骨干（STGCN、ASTGCN 一类），对输出做均值池化，得到该子图的语义向量[^src-strap]。
- **检索与融合**：当前子图用同一套描述子造查询键，与库内键按欧氏距离的指数衰减打分，每个库取前 $k$ 条；取回的值先按打分做 softmax 加权平均，三个库的结果拼接后过感知机得到历史分支；当前观测另经一个从预训练权重初始化的可训练骨干与另一层感知机得到当前分支；两支按可学习权重 $\gamma$ 凸组合后送入解码器[^src-strap]。

## 证据

1. **定位与主结论**：在所测三个数据集与四种骨干上，MAE、RMSE、MAPE 均值低于四类基线（改进量级为个位数百分比），定位为不改骨干结构的外置记忆插件[^src-strap]。
2. **真实涨点归因**：空间库贡献最大（移除后退化大于时间库与时空库）；键级消融中空间曲率、时间统计与频谱描述子最敏感，小波系数贡献最小，说明增益来自手工键可分性与检索命中[^src-strap]。
3. **证据缺口与负结果**：Air-Stream 上 MAPE 与回放、微调基线基本持平；ENERGY-Stream 上基线误差量级悬殊，部分优势源于基线不稳；消融仅测单数据集单骨干的 MAPE，缺超参敏感性与检索开销实验[^src-strap]。

## 相关页面

- [[retrieval-augmented-spatio-temporal-forecasting|检索增强时空预测]] — 同构：同属「取回历史片段增强当前预测」范式；差异在键是手工拓扑与信号描述子而非学习嵌入，库按空间、时间、时空三分。
- [[spatio-temporal-retrieval-store|时空检索存储]] — 同槽位互斥：两者竞争同一外置记忆槽位，已有检索方案（RAST）用向量索引（FAISS）双库存学习嵌入，STRAP 用三分库存手工键加池化值。
- [[spatio-temporal-ood-learning|时空 OOD 学习]] — 瓶颈接力：把「跨漂移记住历史」从参数更新转移到外置检索库，与参数侧的正则、回放路线互补而非替代。
- [[ood-generalization|OOD 泛化]] — 退化特例：时空分布外（spatio-temporal OOD）的结构、时间与联合三类漂移是通用 OOD 在动态时空图上的实例化。

> 出版：NeurIPS 2025（39th Conference on Neural Information Processing Systems）；Haoyu Zhang、Wentao Zhang、Hao Miao、Xinke Jiang、Yuchen Fang、Yifan Zhang（City University of Hong Kong 等）。

[^src-strap]: [[source-strap]]

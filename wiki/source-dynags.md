---
title: "Dynamic Localisation of Spatial-Temporal Graph Neural Network"
type: source-summary
tags:
  - spatial-temporal
  - graph-neural-network
  - adaptive-graph
  - graph-sparsification
  - distributed-inference
created: 2026-12-13
last_updated: 2026-12-13
source_count: 1
confidence: medium
status: active
---

# Dynamic Localisation of Spatial-Temporal Graph Neural Network

自适应时空图网络（ASTGNN）用一张从数据学出来的稠密自适应邻接矩阵刻画节点间的空间依赖，精度上去了，但每一步推理都要在全部节点对之间搬运数据；放到分布式部署里，节点间通信先于本地算力成为瓶颈[^src-dynags]。已有的静态局部化（localisation）做法（即对照方法 AGS）把「留下哪些边」学成一张不随时间变化的静态 mask，一次性剪完整个序列，隐含假设是空间依赖在整段区间内固定[^src-dynags]。论文的判断是这条假设不成立：必要的空间依赖随时刻变化，静态 mask 在相对训练段发生分布漂移的测试段上，要么漏掉此刻真正需要的邻居，要么继续维持已经失效的连接[^src-dynags]。DynAGS 因此把剪枝改成逐时间步决定，mask 与自适应邻接矩阵都按当前时刻重建，而重建所需的输入只取自单个节点自己的历史与当前观测，不必先做一轮节点间数据交换[^src-dynags]。由此它在同一剪枝强度下取得低于静态 mask 对照方法的误差，并以极高的剪枝度换到接近低剪枝度对照的精度，以及低约一个数量级的通信量[^src-dynags]。

## 核心做法

DynAGS 不动骨干网络的图卷积与循环单元，只替换「给每个时间步提供哪张稀疏图」这一步，核心是一个逐时间步生成稀疏图的中央模块（论文称 Dynamic Graph Generator）[^src-dynags]。

- **长历史压成少量 token**：除常规回看窗口之外，每个节点还额外读取更早的一段残差历史。这段历史过长，因此先用一维平均池化沿时间维下采样以保留周期与季节性，再切分为不重叠的序列块（patch）聚出步级观测看不到的子序列语义，将长历史压缩成少量时间 token[^src-dynags]。
- **时序 cross-attention 融合**：以当前时刻观测为 query、以 patch 化的残差历史为 key 与 value，在时间维做一次 cross-attention，得到每个节点在每个时间步的融合向量[^src-dynags]。这一步逐节点独立完成，不读邻居，因此不产生通信[^src-dynags]。
- **拓扑与权重分开时间化**：融合向量经两条线性通路分别生成图的两半。一路映射成该节点对所有节点的一行打分，用 Hard Concrete 分布（可微的 0/1 门控采样）配合 $L_0$ 正则压稀疏，得到决定「此刻向谁发数据」的 mask 行；另一路生成节点嵌入的时变增量，加回原本静态的那份节点嵌入上，再做点积打分配邻域 softmax 归一化，得到时变自适应邻接矩阵的权重[^src-dynags]。两者逐元素相乘后替换掉骨干图卷积层里原有的静态自适应邻接，后继的图卷积与门控循环单元保持不变[^src-dynags]。
- **个性化与稀疏起点**：$L_0$ 正则权重按节点各自设定，于是每个节点能按自身可用资源选择剪枝强度；训练从静态方法 AGS 预剪枝得到的稀疏图出发，只对其中保留下来的位置计算门控，逐时间步生成 mask 的额外开销随初始稀疏度下降[^src-dynags]。

## 证据

1. **定位与主结论**：在 AGCRN 与 STG-NCDE 两个时空图骨干、九个真实数据集上按 80% 到 99.9% 剪枝度扫描，DynAGS 在同一剪枝度下误差低于唯一对照 AGS，论文报告降幅最多约 13.5%；99.5% 剪枝常达到 AGS 80% 剪枝的精度，节点间通信量再低约 40 倍[^src-dynags]。
2. **真实涨点归因**：两个消融变体分别拆掉一条设计——去掉 cross-attention（等于放弃残差长历史）与把逐时间步 mask 退回静态嵌入生成；两者在交通、区块链、生物监测三类设置上一致退化，静态拓扑变体多数情况下退化更深，说明涨点同时来自长历史多尺度融合与逐时间步拓扑两处，而非单一工程技巧[^src-dynags]。
3. **证据缺口与负结果**：对照基线只有 AGS 一个（论文称其为 ASTGNN localisation 的唯一同类方法），基于特征构造动态图的路线未同台对比；本地计算开销并不占优，同等剪枝度下推理计算量略高于 AGS，收益落在通信而非本地算力；在 PEMS04 上 99.5% 剪枝版本的 MAPE 落后于 TAMP-S2GCNets 与 STG-NCDE 这两个未剪枝架构[^src-dynags]。

## 局限

论文自述了两处边界：残差历史的长度按数据集设上限，因为全量历史会让计算开销不可接受，可用的历史跨度因此受资源约束；同一剪枝度下 DynAGS 的本地计算量略高于 AGS，其收益被明确定位在节点间通信而非本地算力[^src-dynags]。

## 相关页面

- [[meta-dynamic-graph|Meta Dynamic Graph]] — 同构：两者都把「动态」提到图结构本身，DynAGS 是这条原则在 ASTGNN 剪枝场景的特例——mask 与自适应邻接矩阵一起逐时间步生成，而后者把时变化进一步推到 meta 参数。
- [[large-scale-spatial-temporal-graph|Large-Scale Spatial-Temporal Graph Forecasting]] — 同槽位互斥：同样针对空间交互的二次开销，但 DynAGS 保留全部节点、按时间步剪边以压低节点间通信，不走 top-$k$ 邻居截断或 agent 聚合压缩邻域规模那条路。
- [[traffic-forecasting|Traffic Forecasting]] — 瓶颈接力 $\Delta$：静态剪枝把空间计算压下去后，剩余瓶颈从本地算力转到节点间通信，DynAGS 恰好针对这一接力后的瓶颈设计，并在 PEMS 系列与 GLA 上以「剪枝度 → 误差与通信量」的曲线替代单点 MAE 报告。

> 出版：KDD '25（2025-08，ACM SIGKDD，15 页）；arXiv:2501.04239v3（2025-01，Preprint）；Wenying Duan、Shujun Guo、Zimu Zhou、Wei Huang、Hong Rao、Xiaoxi He（Nanchang University / City University of Hong Kong / University of Macau）。

[^src-dynags]: [[source-dynags]]

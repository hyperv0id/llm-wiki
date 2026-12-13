---
title: "CompactST: Scalable Pre-Training of Compact Urban Spatio-Temporal Predictive Models on Large-Scale Multi-Domain Data"
type: source-summary
tags:
  - spatio-temporal
  - foundation-model
  - model-efficiency
  - few-shot
  - normalization
  - mlp
created: 2026-12-13
last_updated: 2026-12-13
source_count: 1
confidence: medium
status: active
---

# CompactST: Scalable Pre-Training of Compact Urban Spatio-Temporal Predictive Models on Large-Scale Multi-Domain Data

时空预测基础模型普遍靠将参数量推向千万至十亿级来换取跨城市、跨领域泛化，难以放进边缘侧资源预算；而论文指出，纯多层感知机小模型虽已在单数据集上逼近 Transformer，却鲜有研究解决如何在三十多个异质数据集上联合预训练一个仅三十万级参数的小模型[^src-compactst]。难点在于三重异质性：小模型容量记不住各域各区域的统计分布，不同数据集的采样率与空间关联尺度相差悬殊，且目标集只与预训练集共享部分知识[^src-compactst]。CompactST 的核心巧思是在入口处剥离分布差异、在出口处按逆序还原，中间仅保留低参数的时空混合算子，并将目标集私有参数全部推迟到微调阶段学习[^src-compactst]。论文报告，在 5% 数据少样本与零样本设置下，CompactST 以小两个数量级以上的参数体积逼近或局部优于多款大模型与专有基线[^src-compactst]。

## 核心做法

论文认为小模型跨城预训练的瓶颈不在算子表达力，而在同一套权重难以同时适配几十个分布，因此将异质性拆给三个阶段分别化解[^src-compactst]：

- **两级实例/逐节点仿射归一化与轻量 MLP 路由（Mixture-of-Normalizers，混合归一化器）**：论文指出，先前工作在训练集上固定均值方差，统计量绑定源域后换城市即失效；而若只做整实例归一化，又会把同一城市内不同节点压成同分布曲线，抹掉预测依赖的个体差异[^src-compactst]。CompactST 因此在入口分两级剥离分布：第一级在「全部节点 × 全部时间步」上做实例归一化以消除域级尺度；第二级仅沿时间维做逐节点统计，并配备一组候选仿射缩放偏移参数池，由轻量多层感知机为每个节点打分并稀疏激活 Top-1 路径，使同批次不同节点可走不同归一化分支[^src-compactst]。预测输出端按相反顺序把节点与域级统计量加回[^src-compactst]。
- **时间切块、线性混合与固定图移位（Multi-Scale Spatio-Temporal Mixer，多尺度时空混合器）**：各数据集的空间先验由预先按地理距离构造的邻接矩阵提供[^src-compactst]。模型先将各节点序列切为不重叠定长块、线性投影并叠加正弦位置编码以缩短序列长度；每层依次执行沿块维的线性混合、沿特征维的线性混合，以及按固定邻接矩阵加权聚合邻居的图移位算子（无额外可学习参数，计算量随边数线性增长）[^src-compactst]。每层结束后将相邻两块合并使块数减半，令深层对应更粗的时间分辨率与更广的空间视野；末尾把各层沿块维平均池化的表征各自线性映射为未来预测步并求和，由数据集自适应侧重短程波动或长程趋势，整体仅以平均绝对误差训练[^src-compactst]。
- **微调阶段延迟引入知识选择门控与低秩节点混合（Adaptive Dataset-Oriented Tuning，面向数据集的自适应调优）**：为避免预训练中的无关或冲突模式造成负迁移，仅在微调目标集时加入两类私有参数[^src-compactst]。其一是形状为「节点数 × 隐维」的逐节点逐通道可学习门控（论文称空间提示），与最终表征逐元素相乘，用以压制不利的预训练通道、实现面向目标集的知识选择[^src-compactst]；其二是目标集私有的节点混合矩阵，用于补充地理邻接矩阵未能覆盖的功能相似性（如地理不相邻但用地类型相同而同步变化的区域），实现上改用两个低秩上下文嵌入相乘（线性注意力形式），将开销从节点数平方压至 $O(N)$[^src-compactst]。

## 证据

1. **定位与主结论**：论文将 CompactST 定位为「以极小容量逼近大模型泛化」的轻量路线，而非在精度上限上超越同代大模型；5% 少样本设置下，见域平均绝对误差低于最优基线 2.8%~32.9%、未见域低 1.3%~3.6%，零样本与 TimesFM、Timer 及 OpenCity 三个规模档位持平或略优，且体积小两个数量级以上[^src-compactst]。
2. **真实涨点归因**：在车流量与交通指数两个数据集上的消融显示，移除逐节点混合归一化的退化大于移除块合并跨尺度融合或微调知识选择，说明主要涨点来自入口处对空间异质性的解耦而非「多尺度」主干；将预训练权重替换为随机初始化同样掉点，且在见过的车流量集上更显著[^src-compactst]。
3. **证据缺口与负结果**：未见域的相对降幅比见域小一个量级，零样本仅持平或略优而非一致领先；论文将移除微调知识选择后未见域的退化归因于负迁移风险犹存。此外，消融仅提供两个数据集的曲线，缺乏十个目标集上的逐组件完整分解[^src-compactst]。

## 局限

论文自述模型按固定回看窗口与预测步长训练，尚无法处理变长输入输出序列，作者将该能力列为后续工作[^src-compactst]。

## 相关页面

- [[spatio-temporal-foundation-model-landscape|时空基础模型全景]] — 同槽位延伸：落在其「问题 2／应对 A 消除空间统计依赖」一支，把 OpenCity 的整实例归一化推进为域归一化叠加逐节点混合归一化，并证明这条路线可以由极小容量承载。
- [[spatio-temporal-foundation-model|Spatio-Temporal Foundation Model]] — 槽位正交（容量轴）：该页按架构与适配机制划分谱系，CompactST 换的是「用约三十万参数换取可部署性」这一轴，不与大参数模型争夺精度上限。
- [[large-scale-spatial-temporal-graph|Large-Scale Spatial-Temporal Graph Forecasting]] — 瓶颈接力 $\Delta$：小模型预训练的主要瓶颈从「容量不足以记住各域分布」移到「节点混合的平方开销」，再用低秩节点混合把它压成线性。
- [[traffic-forecasting|Traffic Forecasting]] — 实证复现对齐：在 DiDi 交通指数、SD 车流量等交通目标集上给出 5% 数据少样本与零样本的对照点，供该页的少样本条目对齐。

> 出版：PVLDB 18(7): 2149-2158（2025），doi:10.14778/3734839.3734851；Jindong Han、Hao Wang、Hui Xiong、Hao Liu（Shandong University / HKUST(GZ)）。

[^src-compactst]: [[source-compactst]]

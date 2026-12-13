---
title: "MIGC-CMamba: Cross-Domain Mamba with Multi-Scale Imaging and Granular-Ball for Traffic Flow Prediction"
type: source-summary
tags:
  - traffic-forecasting
  - mamba
  - spatial-temporal
  - multi-scale-imaging
  - granular-ball-computing
  - cross-domain-fusion
created: 2026-12-13
last_updated: 2026-12-13
source_count: 1
confidence: medium
status: active
---

# MIGC-CMamba: Cross-Domain Mamba with Multi-Scale Imaging and Granular-Ball for Traffic Flow Prediction

针对交通流预测中序列模型容易忽略趋势与周期形状、图网络受限于静态邻接矩阵且难以自适应划分路段粒度、时空分支又常各自独立编码的问题，论文提出将时间与空间两条支路分别做多尺度表达再按通道互补融合[^src-migc-cmamba]。时间侧把节点流量画成多尺度灰度热图交给图像域 MambaVision 主干提取特征，并与时间属性和原始序列 Mamba 支路加权融合；空间侧基于邻接相似度做粒球（granular-ball）聚类，同时在簇级粗粒度图与原始路网图上做图卷积；最后以 BatchNorm 缩放因子衡量通道信息量，把弱信息通道与另一域特征逐元素相乘补足[^src-migc-cmamba]。论文在四个真实路网数据集的单步预测中报称，多数数据集与指标优于统计、RNN、图网络、Transformer 与 Mamba 五类基线（代表量级为 PeMS-Bay 上 RMSE 相对下降约 34%），消融显示三个组件缺一均有掉点，其中多尺度成像贡献最大[^src-migc-cmamba]。

## 核心做法

整体按「时间多路编码 + 空间双粒度图卷积 + 通道级跨域互补」三段装配：

- **多尺度序列成像与三路时序融合（multi-scale sequence imaging）**：对原始序列按不同窗口宽度做不重叠求和得到多尺度序列，再将各节点序列按尺度分行、时间步分列并归一化映射为固定分辨率的灰度热图，送入 MambaVision（卷积块抽局部特征、Mamba 块抽长程依赖、全局平均池化加线性投影）[^src-migc-cmamba]。作者认为灰度热图能同时呈现局部波动与全局趋势，并借用视觉主干的预训练结构先验[^src-migc-cmamba]。成像之外另设两路：小时与星期几各经可学习嵌入、流量值经线性层后融合的时间属性分支，以及原始序列经选择性状态空间扫描（Mamba 块）与线性投影的分支；三路按可学习权重相加得到统一时序表示[^src-migc-cmamba]。
- **多粒度空间图构造（granular-ball clustering）**：由静态邻接矩阵经高斯核计算节点相似度，粒球聚类从随机中心出发按相似度生长球并迭代消解重叠，当簇数不足时依据簇内覆盖率与簇边界纯度将大球分裂成小球，得到节点到簇的映射矩阵[^src-migc-cmamba]。用该映射矩阵将原邻接矩阵聚合为簇级邻接，经 Chebyshev 图卷积提取粗粒度特征后再映射回节点；同时在原始路网上另跑一路 Chebyshev 图卷积保留路段级拓扑，两路各经线性投影后相加[^src-migc-cmamba]。
- **跨域互补增强（complementary enhancement）**：作者假设时空特征在不同通道上的信息密度不均，因此以 BatchNorm 缩放因子衡量通道信息量（空间支路保留缩放符号，时间支路取绝对值），并在两支路最值之间按平衡系数插值出阈值[^src-migc-cmamba]。信息量达标的通道直接保留，未达标的通道与另一域特征逐元素相乘补足；最终将增强后的时空特征拼接，经两层 MLP 回归流量并采用 $L_2$ 损失训练[^src-migc-cmamba]。

## 证据

1. **定位与主结论**：在四个真实路网数据集的单步预测上，论文报称多数指标优于统计、RNN、图网络、Transformer 与 Mamba 五类基线（代表量级为 PeMS-Bay 上 RMSE 相对下降约 34%），少数未领先指标称具备竞争力；实验未报告参数量与推理时延对照[^src-migc-cmamba]。
2. **真实涨点归因**：在单个数据集的逐模块移除消融中，去掉任一核心组件均出现性能下降，论文称多尺度成像贡献最大，粒球聚类改善空间自适应性，跨域互补增强居次[^src-migc-cmamba]。
3. **证据缺口与负结果**：实验仅覆盖单步预测，消融仅在一个数据集上进行，且缺少聚类粒度参数与图卷积阶数的敏感性消融[^src-migc-cmamba]。

## 局限

论文自述计算效率、方法可扩展性与超参敏感性分析尚未评估，留待后续工作完善[^src-migc-cmamba]。

## 相关页面

- [[mamba|Mamba]] 与 [[selective-ssm|Selective SSM（S6）]] — 同构/特例：成像与原始序列两路均以选择性状态空间扫描为核心算子，本文的差异是把主时序分支交由图像域主干 MambaVision 处理。
- [[dst-mamba|DST-Mamba]] — 同槽位互斥：同为 Mamba 系交通预测模型，DST-Mamba 在序列域做季节/趋势分解后送入双向 Mamba，本文则将序列改绘为灰度热图交由视觉主干。
- [[traffic-forecasting|交通流预测]] — 跨槽位正交：在交通流预测的时空双分支范式下，将「时序表示形态（序列转图像）」与「多粒度空间图构造（粒球聚类）」作为两个正交槽位独立替换。
- [[traffic-forecasting-architecture-trends|交通预测架构趋势]] — 同构/特例：为「图先验 vs 数据驱动」争议的数据驱动一侧提供一个多粒度聚类实例，但现有证据仅限单步预测与单数据集消融。

> 出版：WWW '26（2026-04，Dubai, United Arab Emirates）；Wenxia Chang、Chao Zhang、Wentao Li、Deyu Li（山西大学 / 西南大学）；DOI 10.1145/3774904.3792359。

[^src-migc-cmamba]: [[source-migc-cmamba]]

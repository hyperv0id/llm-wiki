---
title: "TrajMamba: An Efficient and Semantic-rich Vehicle Trajectory Pre-training Model"
type: source-summary
tags:
  - trajectory-embedding
  - state-space-model
  - contrastive-pretraining
  - knowledge-distillation
  - trajectory-compression
created: 2026-12-13
last_updated: 2026-12-13
source_count: 1
confidence: medium
status: active
---

# TrajMamba: An Efficient and Semantic-rich Vehicle Trajectory Pre-training Model

车辆 GPS 轨迹的出行语义有两处来源：轨迹点自身呈现的加减速、转弯与直行等运动模式，以及沿途路段与兴趣点（POI）的功能属性所指示的出行目的。论文把现有做法的卡点归为两条：要读进路段与 POI 的文本描述就得引入语言模型，而语言模型比常规轨迹模型大出几个数量级，嵌入阶段的算力代价无法接受；高频采样又在停车与匀速段留下大量冗余点，既拖慢编码又稀释表征，而规则式几何压缩（Douglas-Peucker 一类）时间复杂度过高且不可学习。TrajMamba 的应对是把这两件事分别推到训练管线的两端：主干编码器仅读入坐标、时间与路段编号，文本语义仅作为预训练期的对比教师存在，推理时不进入计算路径；冗余点则交给一个可学习的点级掩码生成器，由冻结教师的全轨迹嵌入约束压缩后的表征。论文报告在两个真实城市数据集的三个下游任务上，它在精度与效率上均优于九个轨迹学习基线[^src-trajmamba]。

## 核心做法

模型不发明新的序列算子，而是把选择性状态空间层装成双支路编码器，再用两个各自独立的预训练阶段分别注入出行目的与压缩能力[^src-trajmamba]。

- **双支路编码器（Traj-Mamba Encoder）**：GPS 支路与路段支路各跑一个 Mamba2 块。GPS 支路先用线性层加因果一维卷积与 SiLU 提取局部依赖，再送进选择性状态空间层；关键在于该层的选择参数 $\Delta, B, C$ 不由 GPS 输入本身算出，而由逐点的速度、加速度与转角组成的三维运动特征经线性投影与 Softplus 得到，等于让「怎么动」决定「从坐标里记什么」。路段支路复用同一结构，但其选择参数取自 GPS 支路的输出，形成「轨迹几何决定路段语义取舍」的单向条件。两支路输出经 RMSNorm 归一化、门控相乘与线性层后，将两路特征拼接并做均值池化，得到轨迹向量[^src-trajmamba]。
- **出行目的感知预训练**：把路段文本与最近邻 POI 文本各自经预训练文本嵌入编码，叠加邻域路段/POI 与起终点的聚合，以及 POI 的可学习索引嵌入，再过两层 Mamba2 块与均值池化，得到路段视图与 POI 视图。以轨迹向量为锚、同批其他轨迹为负样本，用对比损失 InfoNCE 把两个视图拉近。文本侧只在预训练期出现，这正是「不增加嵌入开销」的落地方式[^src-trajmamba]。
- **知识蒸馏压缩预训练**：先用规则去掉停车段的中间点与同路段匀速点，再由一个 Mamba 块读入剩余点的特征，其输出与逐点参数相乘后过 Sigmoid、沿序列取均值，得到每个点的保留强度；训练时再加高斯噪声并裁到 $[0,1]$，即点级保留掩码。压缩轨迹交给由教师权重初始化的编码器做前向编码。损失由两项组成：一项最大化压缩表征与冻结教师全轨迹表征之间的一致性并抬高表征熵，另一项用高斯误差函数约束平均保留强度，从而限制压缩后的序列长度[^src-trajmamba]。

## 证据

1. **定位与主结论**：论文报告在两城三项任务上精度均高于九个轨迹基线，目的地预测的 GPS 坐标误差相对次优基线下降两到四成；模型体积与嵌入耗时比该基线低一个量级，训练耗时反而不是优势项[^src-trajmamba]。
2. **真实涨点归因**：掉点最狠的是压缩蒸馏阶段——去掉压缩步骤，路段准确率与检索平均排名同时明显退化；去掉出行目的对比预训练，检索首位命中率大幅下滑。换成单支路 Mamba 或 Transformer 的掉点幅度明显更小，精度提升主要来自两段预训练而非编码器堆叠[^src-trajmamba]。
3. **证据缺口与负结果**：消融只在成都一个数据集上完成，跨数据源迁移未验证；九个基线全是轨迹专用模型，缺引言据以立论的、以语言模型读路段与 POI 语义的同类做法；去掉显式冗余点过滤后多数指标反而更好，那条手写规则并未兑现收益[^src-trajmamba]。

## 局限

论文自述的边界只有一条：不同数据集里路段与 POI 承载的出行语义并不一致，模型因此无法跨城市迁移，零样本实验也不可行；作者把通用路段与 POI 嵌入列为后续工作[^src-trajmamba]。

## 相关页面

- [[mamba]] — 同构/退化特例：直接以 Mamba2 块充当编码骨架，仅把选择参数的来源换成运动学特征，不改状态空间递推。
- [[selective-ssm]] — 跨槽位正交：选择性 SSM 在此是通用原语，TrajMamba 只做 GPS 与路段两支路的装配，支路间仅单向传参（路段支路的选择参数取自 GPS 支路输出）。
- [[road-network-representation-learning]] — 同槽位互斥：两者都要回答「路段语义怎么进模型」，但 TrajMamba 不产出可复用的路段嵌入，只在预训练期把路段文本压进轨迹向量。
- [[spatio-temporal-foundation-model]] — 瓶颈接力 $\Delta$：论文自述跨城市迁移不可行，这一缺口正是时空基础模型通过零样本泛化路线试图突破的瓶颈。

> 出版：NeurIPS 2025（39th Conference on Neural Information Processing Systems）；Yichen Liu、Yan Lin、Shengnan Guo、Zeyu Zhou、Youfang Lin、Huaiyu Wan（北京交通大学 / Aalborg University）。

[^src-trajmamba]: [[source-trajmamba]]

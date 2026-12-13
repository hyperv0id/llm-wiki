---
title: "轨迹表征、恢复与生成路线对照"
type: analysis
tags:
  - trajectory-learning
  - trajectory-recovery
  - trajectory-generation
  - road-network
  - foundation-model
  - diffusion-model
  - state-space-model
created: 2026-12-13
last_updated: 2026-12-13
source_count: 5
confidence: high
status: active
---

# 轨迹表征、恢复与生成路线对照

移动对象轨迹建模正沿「任务专用单城编码器」向「统一预训练表征、稀疏路网补全与路网约束生成」分化，核心分歧集中在**是否引入地域与路网先验**、**如何消化高频采样冗余或非均匀间隔**，以及**如何匹配骨干容量与下游形态**[^src-unitraj][^src-trajmamba][^src-trajcogn][^src-plmtrajrec][^src-diff-rntraj]。下表按核心任务槽位、三个正交设计轴与迁移代价，汇总五篇轨迹工作的路线取舍。

## 正交设计决策矩阵

| 方法 | 核心任务槽位 | 路网与语义先验处置 | 骨干与训练/生成原语 | 采样间隔与冗余处理 | 迁移边界与主要代价 |
|---|---|---|---|---|---|
| **[[source-unitraj|UniTraj]]**（NeurIPS 2025）[^src-unitraj] | 通用表征（恢复/预测/分类/生成） | 剥离路网与兴趣点（POI），仅保留经纬度与时间戳 | 旋转位置编码（RoPE）Transformer 编码器-解码器 + 四形态序列掩码重建 | 长度自适应抽样 + 等间隔重采样 | 面向跨城零样本；不规则极高采样率集零样本未超专用基线，缺地域先验同台对比 |
| **[[source-trajmamba|TrajMamba]]**（NeurIPS 2025）[^src-trajmamba] | 通用车辆轨迹表征（预测/分类/检索） | 推理零文本；仅预训练期以路段/POI 文本对比损失（InfoNCE）对齐教师 | 双支路状态空间模型（Mamba2，运动学特征驱动经纬度（GPS）支路选择参数并条件化路段支路） | 教师表征蒸馏约束可学习点级保留掩码 | 推理开销与体积低一个量级；路段/POI 语义绑定单城，无法跨城市迁移 |
| **[[source-trajcogn|TrajCogn]]**（arXiv 2024）[^src-trajcogn] | 通用单城轨迹理解（出行时间/目的地/检索） | 路段编号查表 + 起终点 POI 文本段 + 运动形容词锚词跨词空间投影 | 冻结 GPT-2 + 注意力低秩适配（LoRA） + 双向交叉重建预训练 | 一维卷积聚合邻近运动特征（地图匹配后序列） | 参数与预训练/嵌入耗时高于轨迹专用基线数倍，且绑定单城词表 |
| **[[source-plmtrajrec|PLMTrajRec]]**（NeurIPS 2025）[^src-plmtrajrec] | 路网约束稀疏轨迹补全 | 随机初始化路段嵌入核加权 + 二维网格过车流量时空卷积隐式提示 | 冻结 BERT + LoRA + 可学习参考向量交叉注意力桥接 | 自然语言间隔提示 + 统一高密度时间轴对齐 + 混合间隔重采样 | 在未见采样间隔下的精度衰减显著更小；局限于单城小规模路网补全，总参数仍高 |
| **[[source-diff-rntraj|Diff-RNTraj]]**（TKDE 已录用）[^src-diff-rntraj] | 路网约束整条轨迹无条件生成 | 预训练路段嵌入表作连续张量通道与余弦检索码本 + 转移图连通性惩罚 | 连续去噪扩散概率模型（DDPM）+ WaveNet 式空洞一维残差卷积 | 固定采样间隔（15 秒 / 30 秒），生成「路段编号 + 移动比例」 | 跳过后置地图匹配误差链；无条件引导，尚未评估变采样间隔与异常轨迹判别 |

## 路线演进与结构性取舍

1. **地域先验的三种处置路径（剥离 vs 预训练卸载 vs 结构约束）**：[[source-unitraj|UniTraj]] 以去掉路网和 POI 为代价换取跨城市零样本潜力，其收益在消融中被归因于数据侧重采样而非复杂掩码[^src-unitraj]；[[source-trajmamba|TrajMamba]] 则在单城内将高成本的文本语义编码卸载到预训练对比教师，从而在推理期保持低延迟[^src-trajmamba]；而在必须保证输出落回合法道路的补全与生成槽位上，[[source-plmtrajrec|PLMTrajRec]] 与 [[source-diff-rntraj|Diff-RNTraj]] 仍必须依赖路段词表、区域流量或转移图拓扑[^src-plmtrajrec][^src-diff-rntraj]。
2. **语言模型主干的角色边界**：[[source-trajcogn|TrajCogn]] 与 [[source-plmtrajrec|PLMTrajRec]] 均以冻结预训练语言模型加低秩适配替代从头训练序列骨干，消融均指向「预训练语言表征本身」贡献了主要基础精度，但两者的提示构造与语义投影均会放大推理开销[^src-trajcogn][^src-plmtrajrec]；与同时统一轨迹和群体交通流的 [[bigcity|BIGCity]] 相比，这两条路线仍停留在纯轨迹单模态与单城市词表内。
3. **补全与生成的离散-连续混合求解**：稀疏补全（[[source-plmtrajrec|PLMTrajRec]]）和无条件生成（[[source-diff-rntraj|Diff-RNTraj]]）都输出「离散路段编号 + 连续移动比例」二元组，前者以分类头加连续回归头并行输出，后者则借由预训练路段嵌入把离散编号并入同一连续张量做扩散去噪再检索还原[^src-plmtrajrec][^src-diff-rntraj]，在概念上与 [[trajar|TrajAR]] 的多尺度路口多智能体条件预测形成任务互补。

## 相关页面

- [[road-network-representation-learning|道路网络表示学习]] — 上游结构依赖：决定 Diff-RNTraj 嵌入码本上限与 TrajMamba/TrajCogn 的路段消费形态
- [[bigcity|BIGCity]] — 跨模态对照：将个体轨迹与群体交通状态统一编码为时空单元序列的跨模态路线，区别于纯轨迹单模态方案
- [[trajar|TrajAR]] — 邻近任务对照：路口多使用者交互条件预测，区别于城市级无条件轨迹生成与稀疏补全
- [[spatio-temporal-foundation-model|时空基础模型]] — 上位谱系：UniTraj 与城市路网时空基础模型共享「预训练主干 + 轻量适配」结构

[^src-unitraj]: [[source-unitraj]]
[^src-trajmamba]: [[source-trajmamba]]
[^src-trajcogn]: [[source-trajcogn]]
[^src-plmtrajrec]: [[source-plmtrajrec]]
[^src-diff-rntraj]: [[source-diff-rntraj]]

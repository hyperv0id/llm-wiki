---
title: "MuonSSM: Orthogonalizing State Space Models for Sequence Modeling"
type: source-summary
tags:
  - state-space-model
  - mamba
  - orthogonalization
  - momentum
  - long-sequence
created: 2026-12-13
last_updated: 2026-12-13
source_count: 1
confidence: medium
status: active
---

# MuonSSM: Orthogonalizing State Space Models for Sequence Modeling

选择性状态空间模型（SSM）的记忆更新本质上是一阶的：每步只向记忆矩阵累加一个秩一外积，写入方向被当前 key 锁死；序列变长后，奇异值谱容易集中在少数主导方向上，条件数迅速放大，梯度沿时间回传时逐级衰减[^src-muonssm]。此前基于标量门控、归一化或 HiPPO 转移矩阵参数化的改进仅调节更新幅度，并未约束累积记忆更新的几何结构[^src-muonssm]。论文将优化器中的动量与正交化迁移到状态记忆更新中：新增一条时间维度动量通路累积历史更新，并对每步低秩注入做一次轻量的 Newton–Schulz 多项式归一化以压平奇异值谱，同时将两条递推合并为保持线性时间代价的分块并行 scan[^src-muonssm]。作者报告该模块可直接接入语言、视觉与时序三类任务上的多种 SSM 骨干，在语言与时序任务上带来稳定增益，视觉任务上提升微弱[^src-muonssm]。

## 核心做法

一阶秩一更新的瓶颈不在幅度而在几何：每次注入都落在当前 key 张成的方向上，反复累加导致谱分布高度不均，反向梯度易被输入依赖的衰减因子逐级压缩[^src-muonssm]。MuonSSM 在记忆写入处引入两项标准算子操作，且均不破坏状态递推的仿射结构[^src-muonssm]：

- **时间维动量通路（指数移动平均累计更新）**：增设一个与记忆矩阵同形的动量矩阵，对每步归一化后的注入项做指数加权移动平均，再用该动量矩阵驱动记忆状态更新[^src-muonssm]。其形式与优化器动量一致，仅将累加轴从训练迭代步换成序列时间步[^src-muonssm]。
- **单步 Newton–Schulz 归一化（五次多项式近似正交化）**：针对每步随输入剧烈波动的门控外积注入，先按 Frobenius 范数缩放以防数值溢出，再施加一次五次矩阵多项式变换替代显式奇异值分解（SVD），在保持秩结构的同时将非零奇异值映射回 $[0,1]$ 附近，多项式系数沿用 Muon 优化器设置[^src-muonssm]。
- **分块仿射递推（维持并行 scan）**：将记忆矩阵与动量矩阵拼接为增广状态，利用分块转移矩阵统一表达记忆自身转移、动量衰减及动量向记忆的耦合写入[^src-muonssm]。该增广递推满足结合律，可直接沿用并行 scan 计算，保持对数深度 $O(\log L)$ 与线性计算量 $O(L)$（$L$ 为序列长度），Newton–Schulz 仅在每步本地引入常数代价的矩阵乘[^src-muonssm]。

论文的理论分析表明：动量通路在反向 Jacobian 中引入接近 1 的特征值，缓解梯度沿时间指数衰减；单步归一化在前向将最大奇异值约束在略高于 1 的范围内，同时在反向对与当前写入正交的子空间提供更大放大倍数，从而提高动量与记忆矩阵的有效秩[^src-muonssm]。

## 证据

1. **定位与主结论**：预算对齐重训接入 Mamba、LongHorn 与 Gated DeltaNet 后，170M 语言零样本常识平均从 41–42 升至 43–44，人体活动识别三项均升，MambaVision Tiny 提升不足 1 点[^src-muonssm]。
2. **真实涨点归因**：状态维度翻倍基线仅涨约 1 点，本方法仍高出 1.5–2 点，增益源自更新几何而非容量；1 次 Newton–Schulz 优于 5 次（过度正交损及非正交相关）[^src-muonssm]。
3. **证据缺口与负结果**：视觉提升属噪声量级且 Mamba 在 ImageNet-A、PIQA 略降；规模止于 170M 与 Tiny；缺精确 SVD、纯 Frobenius 基线及规模敏感性消融[^src-muonssm]。

## 局限

论文自述实验集中在中等规模模型，且动量衰减、注入缩放与 Newton–Schulz 迭代次数等条件化超参在全部实验中固定未调；更大规模预训练、混合注意力与 SSM 架构及自适应条件化策略被列为后续工作[^src-muonssm]。

## 相关页面

- [[muon-optimizer|Muon]] — 跨槽位正交迁移：同一套五次 Newton–Schulz 多项式，在 Muon 中正交化隐藏层权重梯度，在此正交化逐步的低秩状态记忆注入。
- [[gradient-orthogonalization|梯度正交化]] — 同构：均通过改善更新矩阵的谱条件稳定训练，作用对象从优化器权重更新迁移至 SSM 的输入依赖状态更新。
- [[selective-ssm|Selective SSM（S6）]] — 瓶颈接力 $\Delta$：在输入依赖的秩一记忆写入处叠加动量通路与单步归一化，保留并行 scan 的线性计算结构。
- [[mamba|Mamba]] — 退化特例：当归一化退化为恒等映射且动量衰减置零时，更新规则退回 Mamba 原生的输入依赖加性外积更新。

> 出版：ICML 2026（PMLR 306）；Thai-Khanh Nguyen、Ngoc-Bich-Uyen Vo、Thieu N. Vo、Tan M. Nguyen、Cuong Pham（Dainam University / PTIT / University of Bath / NUS）。

[^src-muonssm]: [[source-muonssm]]

---
title: "OmniCast: A Masked Latent Diffusion Model for Weather Forecasting Across Time Scales"
type: source-summary
tags:
  - weather-forecasting
  - diffusion
  - latent-space
  - s2s
  - masked-generative
  - neurips-2025
  - vae
created: 2026-07-21
last_updated: 2026-12-14
source_count: 1
confidence: medium
status: active
---

# OmniCast（NeurIPS 2025）

中期天气预报由初值主导，延至两到六周的次季节到季节（S2S）尺度时，短步长自回归会累积误差并忽略缓变边界强迫，离散量化掩码生成又会令多变量场严重失真[^src-omnicast]。OmniCast 结合逐帧连续空间压缩与潜空间随机掩码扩散，联合预测整段未来轨迹并在近端附加衰减回归监督[^src-omnicast]。作者报告该设计消除了 S2S 滚动误差累积，在中期较全网格扩散基线提速一个量级，并声称可稳定推演 100 年[^src-omnicast]。

## 核心做法

先训连续变分自编码器（VAE），再冻结潜空间于目标分辨率单阶段训练主干[^src-omnicast]：

- **逐帧连续空间 VAE**：将 69 个物理变量逐帧空间下采样为连续潜图，不压缩时间维，回避码本量化[^src-omnicast]。
- **双向主干与双头监督**：编码器仅读初始场与可见未来 token，解码器补回掩码位做双向全注意力，联合优化全掩码位的逐 token 残差 MLP 扩散去噪头损失与仅前十帧指数衰减均方误差辅助损失[^src-omnicast]。
- **跨时空随机解掩码采样**：复制初始场独立采样多成员集合；S2S 按余弦进度跨时空随机分批去噪，中期回退 2 步（24 小时）短窗做 2 轮解掩码并末帧滚动[^src-omnicast]。

## 证据

1. **定位与主结论**：作者报告次季节两周后追平并概率超越数值集合 ECMWF-ENS（前期略逊）；中期持平 IFS-ENS、略逊扩散 GenCast 但提速 16–20 倍（跨硬件）[^src-omnicast]。
2. **真实涨点归因**：消融显示前十帧均方误差、全序列训练、时空随机解掩码与采样温度 $1.3$ 贡献增益[^src-omnicast]。
3. **证据缺口与负结果**：S2S 未测 GenCast、NeuralGCM 与 FuXi-S2S；中期回退 2 步；缺 VAE/步数消融[^src-omnicast]。

## 局限

论文自述三项边界：VAE 重建与主干容量存在权衡；逐 token 扩散目标待更强框架改进；全序列训练近端精度让位于短期模型[^src-omnicast]。

## 相关页面

- [[omnicast|OmniCast]] — 机制详述页：展开四阶段张量数据流、双头损失及与 MAR 的设计轴对照（MAR 详情见下条）。
- [[masked-autoregressive-model|MAR]] — 同构迁移：沿用其随机顺序双向掩码自回归与逐 token 扩散头结构，扩展至多帧连续气象潜空间并加入近程辅助回归。
- [[diffusion-loss|Diffusion Loss]] — 核心损失：提供无量化连续 token 分布建模的逐 token 残差 MLP 去噪头与温度采样机制。
- [[masked-generative-modeling|掩码生成建模]] — 所属范式：以迭代并行解掩码替代逐帧串行自回归。
- [[subseasonal-to-seasonal-forecasting|S2S 次季节到季节预测]] — 所属问题类：面向两至六周初始条件与边界条件交织的预报尺度。

> 出版：NeurIPS 2025（第 39 届）；arXiv:2510.18707v1（2025-10-20）；Tung Nguyen、Tuan Pham、Troy Arcomano、Veerabhadra Kotamarthi、Ian Foster、Sandeep Madireddy、Aditya Grover（UCLA / UCI / Argonne National Laboratory / Allen Institute for AI）。

[^src-omnicast]: [[source-omnicast]]

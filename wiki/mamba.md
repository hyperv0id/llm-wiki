---
title: "Mamba"
type: entity
tags:
  - state-space-model
  - sequence-modeling
  - linear-complexity
created: 2026-05-08
last_updated: 2026-12-13
source_count: 8
confidence: high
status: active
---

# Mamba

**Mamba** 是一种选择性状态空间模型（Selective State Space Model, SSM），通过输入依赖的参数化机制解决了传统 SSM 在内容感知建模上的局限。Mamba 在语言、视觉等多个领域展现出与 Transformer 竞争的性能，同时保持线性计算复杂度[^src-demystify-mamba-linear-attention-2024]。该定义的原始出处是 Gu & Dao (2023)：Mamba 以选择性 SSM 为核心的注意力无关架构，论文自述在语言建模上 Mamba-3B 匹配两倍大小的 Transformer、推理吞吐 4–5×、上下文外推至 1M 长度[^src-gu-dao-2023-mamba]。机制细节见 [[selective-ssm]]。

## 与线性注意力的统一

Han et al. (NeurIPS 2024) 证明 Mamba 可以重新表述为线性注意力 Transformer 的一个变体，两者之间存在 **六项关键差异**[^src-demystify-mamba-linear-attention-2024]：

1. **输入门**（$\mathbf{\Delta}_i$）：逐元素门控输入，控制信息进入隐藏状态的比例
2. **遗忘门**（$\widetilde{\mathbf{A}}_i$）：输入依赖的指数衰减，控制历史信息的保留程度
3. **捷径连接**（$D \odot x_i$）：从输入到输出的残差连接
4. **无注意力归一化**：Mamba 缺少线性注意力中的归一化分母 $Q_i Z_i$
5. **单头**：Mamba 使用单头而非多头注意力
6. **修改的块设计**：子块顺序交换 + 拼接 + 统一归一化

## 核心机制

Mamba 的选择性机制通过输入依赖的参数 $\mathbf{\Delta}_i$、$\mathbf{B}_i$、$\mathbf{C}_i$ 实现内容感知的序列建模[^src-demystify-mamba-linear-attention-2024]：

$$h_i = \widetilde{A}_i \odot h_{i-1} + B_i(\Delta_i \odot x_i)$$
$$y_i = C_i h_i + D \odot x_i$$

其中遗忘门 $\widetilde{A}_i = \text{diag}(\exp(\Delta_i A))$ 位于 $(0,1)$ 区间，实现输入依赖的指数衰减。注意口径：原始论文的主递推写为 $h_t = \bar{A}_t h_{t-1} + \bar{B}_t x_t$、$y_t = C_t h_t$（Algorithm 2，$\bar{A},\bar{B}$ 由输入依赖的 $\Delta,B$ 离散化而来），主文公式不含 $D\odot x$ 捷径项；含 $D$ 项的形式来自 Han et al. 的形式化[^src-gu-dao-2023-mamba][^src-demystify-mamba-linear-attention-2024]。

## 关键发现

消融实验表明，Mamba 在视觉任务中的成功主要归功于[^src-demystify-mamba-linear-attention-2024]：

- **块设计**（+1.8%）是最有影响力的单一因素
- **遗忘门**（+0.8%）提供局部偏置和输入依赖的位置信息，但可通过位置编码替代以保持并行性
- **归一化的缺失**导致 -5.2% 的准确率下降，说明 Mamba 通过其他机制补偿了归一化

## Mamba as Diffusion Backbone

SSD-TS (KDD 2025) demonstrates Mamba's effectiveness as a denoising backbone in conditional diffusion models for time series imputation, replacing Transformer/S4 backbones with Mamba-based modules [^src-ssdts]. Two key advantages over attention-based diffusion backbones:

1. **Better noise-signal discrimination**: During early diffusion steps when data is mostly noise, attention weights derived from noisy input similarity are misleading. Mamba's state update $h_t = A_t h_{t-1} + B_t x_t$ is independent of content similarity, and its gating mechanism helps filter noise [^src-ssdts].

2. **Controllable frequency response**: SSMs offer frequency response $\hat{K}(\omega) = C(i\omega I-A)^{-1}B$, enabling selective suppression of broadband noise while preserving signal in specific frequency bands — impossible with frequency-unbiased attention [^src-ssdts].

SSD-TS introduces BAM (bidirectional Mamba + temporal attention for intra-channel) and CMB (unidirectional Mamba for inter-channel) as specialized Mamba modules for the diffusion denoising context [^src-ssdts].

## 相关页面

- [[s-mamba|S-Mamba]] — 首个 Mamba-based 多变量时间序列预测框架 (Neurocomputing 2024)
- [[dst-mamba|DST-Mamba]] — 分解式时空 Mamba，用于长程交通预测 (AAAI 2025)
- [[ssd-ts|SSD-TS]] — Mamba 作为扩散模型去噪 backbone 用于时间序列插补 (KDD 2025)
- [[bam|BAM]] — 双向注意力 Mamba，扩散去噪的通道内建模模块
- [[cmb|CMB]] — 通道 Mamba 块，扩散去噪的通道间建模模块
- [[mila|MILA]] — 受 Mamba 启发的线性注意力模型
- [[linear-attention-unified-framework|Mamba ↔ Linear Attention 统一框架]]
- [[gated-delta-rule]] — Mamba2 的 $\alpha_t$ 遗忘门进 delta rule：$S_t=S_{t-1}(\alpha_t(I-\beta_tk_tk_t^\top))+\beta_tv_tk_t^\top$，本页门控更新的定点改写扩展 (ICLR 2025)
- [[forget-gate-in-sequential-models|遗忘门在序列模型中的作用]]
- [[mamba-block-design|Mamba 块设计]]
- [[selective-ssm|Selective SSM（S6）]] — 原始论文口径的机制页：选择机制、硬件感知 scan、块结构
- [[kimi-delta-attention|KDA]] — GDN 的细粒度门控扩展；在 Kimi Linear 报告的合成任务对照中，Mamba2 因更新只有乘性衰减、无 delta 修正项而在 palindrome/MQAR/stack 三个任务全部失败（§5.1、Table 7）[^src-moonshot-2025-kimi-linear]
- [[source-gu-dao-2023-mamba|Mamba 原始论文摘要]]
- [[e2-cstp|E²-CSTP]] — GCN+Mamba 混合时空编码器，17-56% 效率提升 vs Transformer (NeurIPS 2025)
- [[rivermamba|RiverMamba]] — 首个全球 0.05° 河流流量和洪水预报 Mamba 模型，空间填充曲线 + LOAN + Hindcast-Forecast 架构 (NeurIPS 2025)
- [[source-pih|PIH]] — 跨槽位正交混合：在 `Patch Embedding` 后先用 Mamba 承担长程滤波，再经变分信息瓶颈门控加噪（IBF）与分块切分（HTM）交由短序列 Transformer 处理局部交互，$L=1024$ 下显存与耗时降至 PatchTST 的 $1/2\text{–}1/3$，但短窗 $L=96$ 落后 PatchTST 且正文消融仅有图示无量化表[^src-pih]
- [[source-trajmamba|TrajMamba]] — 车辆轨迹预训练中的双支路 Mamba2 应用：运动学特征与 GPS 支路输出驱动选择性参数，辅以预训练期出行目的对比损失与点级掩码蒸馏压缩[^src-trajmamba]
- [[source-muonssm|MuonSSM]] — 记忆写入几何扩展（ICML 2026）：在 Mamba 等骨干的一阶秩一更新上叠加动量通路与单步 Newton–Schulz 正交化，动量衰减置零且去掉正交化时退回原更新规则[^src-muonssm]

[^src-demystify-mamba-linear-attention-2024]: [[source-demystify-mamba-linear-attention-2024]]
[^src-gu-dao-2023-mamba]: [[source-gu-dao-2023-mamba]]
[^src-ssdts]: [[source-ssdts]]
[^src-rivermamba]: [[source-rivermamba]]
[^src-moonshot-2025-kimi-linear]: [[source-moonshot-2025-kimi-linear]]
[^src-pih]: [[source-pih]]
[^src-trajmamba]: [[source-trajmamba]]
[^src-muonssm]: [[source-muonssm]]

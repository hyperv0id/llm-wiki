---
title: "ImputeFormer"
type: entity
tags:
  - transformers
  - spatio-temporal
  - data-imputation
  - low-rank
  - kdd-2024
created: 2026-05-11
last_updated: 2026-12-13
source_count: 9
confidence: medium
status: active
---

# ImputeFormer

**ImputeFormer** (Imputation Transformers) 是由同济大学聂通、秦国阳、梅月雯、孙剑和香港理工大学马玮于 KDD 2024 提出的时空数据填补模型[^src-2312-01728]。核心思想是将低秩归纳偏置（low-rankness inductive bias）系统性地融入 Transformer 架构，在强归纳偏置和高模型表达力之间取得平衡。

## 设计动机

### 两类范式的频谱困境

现有的时空填补方案分为两类，各有不足。精读论文用奇异值频谱（图 1）揭示了问题的本质：

1. **低秩模型**（矩阵分解、张量补全）：提供有效的结构先验但模型容量有限，产生"过度平滑"填补结果——截断奇异值频谱左侧过多的能量，过滤了有信息的信号
2. **深度学习模型**（Transformer、RNN）：表达力强但缺乏数据规律约束，易保留高频噪声并过拟合观测数据——保持频谱右侧过多的能量，生成尖锐的噪声化重构

时空数据的奇异值分布呈长尾特征，缺失数据的存在会**增加数据的秩**（即奇异值）。两种范式分别从频谱的两端偏离了真实分布。ImputeFormer 通过引入低秩性实现了信号-噪声平衡的信噪表征，填补结果在奇异值频谱上达到最佳平衡[^src-2312-01728]。

### 相关工作的细化分类

**低维/低秩模型：**
- 统计插值工具：MICE
- 矩阵/张量补全：TRMF（在时间流形上施加自回归正则化）、TiDER（分解框架下将时间序列分解为趋势、季节性和偏差成分）

**深度学习补全模型：**
- RNN 系列：GRU-D、GRUI、BRITS
- 生成式模型：GAIN、E2GAN
- 扩散模型：NAOMI、[[pristi|PriSTI]]
- **GNN 系列**：[[grin]]（ICLR 2022，首个 GNN 填补模型）、GACN（利用图神经网络建模传感器间相关性）

**Transformer 补全系列（ImputeFormer 的直接竞品）：**
- [[csdi|CSDI]]：跨通道注意力利用维度间相关性
- SAITS：掩蔽填补 + 观测重构双任务，对角掩码自注意力分层重构稀疏数据
- SPIN：稀疏交叉注意力 + 时间自注意力，此前 SOTA

## 架构

### 输入嵌入

- 维度扩展策略：将稀疏观测 X ∈ R^(N×T) 沿新维度展开为 Z^(0) ∈ R^(N×T×D)
- 时间戳编码：正弦-余弦编码表示一天内时间位置（仅考虑 time-of-day）
- 节点嵌入：可学习参数 e_i ∈ R^(D_s)，作为每个传感器的低维稠密抽象，经多头顶展开为时变表示

### 时间投影注意力

两层注意力流程实现显式低秩分解：

1. **Inflow**（信息压缩）：用可学习投影器 P_proj ∈ R^(C×D') 作为查询，将输入压缩为紧凑表示
2. **Outflow**（信息恢复）：用原始状态作为查询，投影器作为键字典，从紧凑表示恢复完整序列

等价于对注意力矩阵做矩阵分解：Attention ≈ Q(P^T P)K^T，秩 r ≤ min(C, D')。复杂度 O(TC) 线性于序列长度。

### 空间嵌入注意力

- 通过节点嵌入的线性投影 Q_e、K_e ∈ R^(N×D_emb) 计算传感器间相关性
- 利用矩阵乘法的结合律和分离 softmax 实现线性复杂度 O(N·D_emb)
- 生成的注意力图秩 r ≤ min(N, D_emb)，低于全注意力 O(N²)

### 傅里叶填补损失 (FIL)

基于 DFT 对角化循环矩阵的等价性：‖DFT(x)‖_1 = ‖C(x)‖_*（核范数）。总损失：

```
L = L_recon + λ · L_FIL
```

- L_recon：在自监督掩蔽点上的 ℓ1 损失
- L_FIL：在频域对完整估计（观测 + 填补）的频谱做 ℓ1 稀疏正则化

## 关键优势

- **通用性**：在交通速度/流量、太阳能发电、能源消耗、空气质量等异构数据集上均取得 SOTA
- **效率**：线性复杂度 O(TC) + O(N·D_emb)，训练速度比 SPIN 快 15×
- **鲁棒性**：在不同缺失率（点缺失和块缺失）、序列长度、零样本迁移场景下均表现稳定

### 可解释性发现

精读论文提供了丰富的可视化证据：

- **低秩性频谱证据**：经过投影注意力层后，隐状态的奇异值分布更接近完整数据的低秩分布（图 6/7），证实 ImputeFormer 在信号-噪声之间取得最佳平衡
- **空间嵌入语义**：节点嵌入的 t-SNE 可视化显示临近传感器形成聚类，端到端学习的空间关系与实际道路拓扑一致（图 8）
- **时间注意力语义**：投影注意力的 inflow 注意力图量化不完整信息流如何在时空图中被压缩到低维空间；outflow 显示少量时间模式即可恢复有效神经表征（图 11）
- **填补结果对比**：在不同缺失率设置下的真实填补可视化显示 ImputeFormer 在保留结构细节和抑制噪声之间取得最佳平衡（图 13）

### 效率验证

- 训练速度比 SPIN 快约 15×（图 3）
- 对输入序列长度呈线性扩展（图 4），长序列下效率优势更显著

## 与相关方法的对比

| 方法 | 时空建模 | 复杂度 | 低秩先验 | 图结构依赖 |
|------|---------|--------|---------|-----------|
| [[grin]] | GNN+RNN | O(N²) | ❌ | ✅ 预定义图 |
| SPIN | 稀疏Cross-Attn | O(N²) | ❌ | ❌ |
| SAITS | 对角掩码Self-Attn | O(T²) | ❌ | ❌ |
| CoFILL | 扩散+TCN+GCN+DCT | O(N²+T²) | ❌ | ✅ 预定义图 |
| **ImputeFormer** | 投影+嵌入Attention | O(TC+N·D_emb) | ✅ (显式) | ❌ |

## 实验结果

### 整体性能

在 10 个基准数据集上，点缺失和块缺失两种模式下均取得 SOTA[^src-2312-01728]：

| 数据集 | 场景 | 相比 SPIN (MAE) |
|--------|------|------------------|
| METR-LA | Point 12.5% | 5.8% ↓ |
| PEMS-BAY | Point 12.5% | 5.9% ↓ |
| PEMS08 | Point 12.5% | 7.5% ↓ |
| PEMS08 | Block 12.5% | **21.3%** ↓ |
| SOLAR | Point | **15.9%** ↓ |
| AQI | Point | **13.2%** ↓ |

在 METR-LA Block missing 场景下 ImputeFormer 以 MAE 17.43 超越所有基线（SPIN 17.82、[[grin]] 20.78、SAITS 21.04）。

### 不同缺失率下的鲁棒性

- **测试阶段观测率**（表 5）：在 METR-LA 上观测率从 12.5% 降至 1% 时，ImputeFormer 的 MAE 增幅最小，保持了最优 rank
- **训练阶段观测率**（表 6）：仅用 1% 训练观测率时，ImputeFormer 在密集测试场景下仍超越基线，验证低秩先验对极度稀疏场景的有效约束
- **块缺失优势**：ImputeFormer 在块缺失下优势更显著（如 PEMS08 Block +21.3%），验证全局时空建模优于局部依赖建模

### 消融实验

| 变体 | PEMS08 Point MAE | PEMS08 Block MAE |
|------|-------------------|-------------------|
| 完整 ImputeFormer | **11.01** | **12.50** |
| — 移除 FIL | 11.35 (+3.1%) | 13.07 (+4.6%) |
| — 移除投影注意力 | 11.48 (+4.3%) | 13.57 (+8.6%) |
| — 移除嵌入注意力 | 11.54 (+4.8%) | 13.36 (+6.9%) |
| — 移除 FIL + 层次化损失替代 | 11.78 (+7.0%) | 13.89 (+11.1%) |

空间嵌入注意力在 Block 场景下更重要（移除后 +6.9%），说明块缺失场景更需要全局空间依赖。层次化损失（[[grin]]/SPIN 使用的方式）替代 FIL 后性能下降最显著（+7.0%/+11.1%），证明 FIL 不仅更简单，而且更有效[^src-2312-01728]。

## 综述归类

Wang & Du 等人的 MTSI 综述将 ImputeFormer 归为预测式-Attention 类插补方法（Table 1 缺失机制标注 MCAR），正文转述其为一个"利用自注意力与时间上下文建模来恢复缺失值"的 Transformer 框架[^src-mts-imputation-survey]。注意该转述未涉及本页所述的低秩归纳偏置核心设计；架构细节与实验数字以原论文口径为准，两套口径分立。

## 统一评测口径（Guo et al. 2025）

Guo、Wei 等人的统一评测（11 模型 × 4 个交通数据集 × 20 个缺失场景，官方代码复现 + 网格搜索调参）将 ImputeFormer 列入评测清单[^src-guo-imputation-evaluation]。该评测复现口径下：ImputeFormer 列 top-4 深度插补模型，在 PEMS04/PEMS08 的空间随机（SR-）模式报告最好，空间连续（SC-）模式下则是 LATC 最好——评测者将两者的共同点归因于张量分解/低秩思路对全局模式（如周期性）的捕捉；按进入 top-1/2/3 的次数计，ImputeFormer 与 BRITS、GCASTN、PriSTI、LATC 同为最稳健的模型[^src-guo-imputation-evaluation]。挑战时段与稳定时段分组（PEMS04、SRTR、0.5）中，ImputeFormer 与 GCASTN、STD-PLM 同属表现最好的三个模型（挑战期 MAE 24.31/RMSE 39.35/MAPE 9.32，稳定期 MAE 7.46/RMSE 12.52/MAPE 17.34 为稳定期 MAPE 最低）[^src-guo-imputation-evaluation]。效率上（PEMS04、SRTR、0.5）训练 15320.95s、推理 8.19s、内存 5234MB，评测者将其与 PriSTI、IGNNK 列为性能-内存平衡较好之选，但不属内存受限（LATC 98MB）或实时推理（TC、E2GAN）的首选[^src-guo-imputation-evaluation]。以上数字均为评测者的复现口径（协议见 [[st-traffic-imputation-benchmark]]），与本页原论文实验数字分立。

## 未来工作方向

精读论文指出的潜在研究方向包括：
- **多任务学习**：将填补与预测联合训练
- **大规模预训练**：在跨领域数据上预训练通用填补基础模型
- **表示学习**：学习不依赖特定缺失模式的更鲁棒的时空表示

> [!note] 由 NuwaTS 实现
> ImputeFormer 设想的三个方向均被 [[nuwats|NuwaTS]] (arXiv 2024) 落地[^src-nuwats]：(1) **大规模跨域预训练**——NuwaTS 在 17.6M 多域融合样本（乃至 LargeST 100.1M）上训练通用插补基础模型；(2) **多任务**——可将插补模型转为预测模型（追加 masked padding token），并用插补数据提升下游预测；(3) **缺失模式无关表示**——通过缺失模式对比学习获得 mask-invariant 表示[^src-nuwats]。差异在于路线：ImputeFormer 走低秩归纳偏置的专用架构，NuwaTS 走复用 PLM 权重的基础模型路线，且 NuwaTS 发现"数据量比归纳偏置更关键"[^src-nuwats]。

## 关联页面

- [[projected-attention]] — 时间投影注意力机制
- [[embedded-attention]] — 空间嵌入注意力机制
- [[fourier-imputation-loss]] — 傅里叶填补损失
- [[grin]] — GRIN，首个 GNN 填补模型（ICLR 2022）
- [[cofill]] — CoFILL 时空填补扩散模型
- [[gsli]] — GSLI 多尺度图结构学习填补（AAAI 2025，处理特征异质性）
- [[nuwats]] — NuwaTS，实现 ImputeFormer 设想的跨域插补基础模型（PLM 路线）
- [[t1]] — T1 (ICLR 2026)，将 ImputeFormer 归为"双轴 tokenization"类（缺失阻断中间路径时受限），并以 channel-head 绑定的 CNN-Transformer 超越之[^src-t1]
- [[maginet|MagiNet]] (arXiv 2024)，与 ImputeFormer 同为交通时空填补，但取消预填充（可学习缺失嵌入）并用掩码加权 Chebyshev 图卷积，是另一条缓解过平滑的路线[^src-maginet]。
- [[loft]] — LOFT (KDD 2026)，把低秩归纳偏置从判别式结构约束转为生成式流匹配的信息先验，并以 ImputeFormer 为判别式基线对比[^src-loft]
- [[traffic-forecasting]] — 交通预测
- [[mts-imputation-taxonomy]] — MTSI 综述的分类框架，ImputeFormer 归为预测式-Attention 类
- [[st-traffic-imputation-benchmark]] — Guo et al. 统一评测：ImputeFormer 的评测口径排名与效率结论
- [[traffic-missing-patterns]] — 评测所用缺失模式四分类（SRTR/SRTC/SCTR/SCTC）
- [[generative-time-series-forecasting]] — 生成式时序预测

[[stamimputer|STAMImputer]] (arXiv 2025) 在论文中将 ImputeFormer 选为主要 SOTA 基线，并继承其低秩诱导思想到 [[lrsgat|LrSGAT]] 空间专家中，但用显式节点采样替代纯可学习 embedding agents[^src-stamimputer]。此外，[[source-helix|HELIX]]（ICML 2026）同样为每个变量引入可学习静态身份向量，但将其与零填充值、正弦位置编码及掩码拼接为单点 token，使其在跨特征注意力打分中充当与取值无关的常量兼容偏置[^src-helix]。

[^src-2312-01728]: [[source-2312-01728]]
[^src-mts-imputation-survey]: [[source-mts-imputation-survey]]
[^src-nuwats]: [[source-nuwats]]
[^src-t1]: [[source-t1]]
[^src-maginet]: [[source-maginet]]
[^src-loft]: [[source-loft]]
[^src-stamimputer]: [[source-stamimputer]]
[^src-guo-imputation-evaluation]: [[source-guo-imputation-evaluation]]
[^src-helix]: [[source-helix]]

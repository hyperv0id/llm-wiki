---
title: "HELIX: Hybrid Encoding with Learnable Identity and Cross-dimensional Synthesis for Time Series Imputation"
type: source-summary
tags:
  - time-series
  - data-imputation
  - transformer
  - feature-embedding
  - attention
created: 2026-12-13
last_updated: 2026-12-13
source_count: 1
confidence: medium
status: active
---

# HELIX

基于注意力的多元时间序列填补通常在每一层由观测值从头计算特征间关系：当多个变量在同一时刻同时缺失并被零填充时，上下文彼此难以区分，跨特征注意力会退化为接近均匀的分布[^src-helix]。图方法虽能引入结构先验，但需要预设拓扑或学习特征数平方规模的邻接矩阵，且默认节点同质，难以直接处理空间站点与语义变量混排的异质特征集[^src-helix]。HELIX 基于「变量间的结构关联稳定、随时间变化的只是观测取值」这一假设，为每个特征分配一条可学习的身份向量（Feature Identity Embedding，FeatID），与零填充值、正弦时间编码、缺失掩码拼接成时空位置表征，使身份向量在注意力打分中充当与取值无关的常量兼容先验[^src-helix]。在此之上，模型通过「双螺旋」层交替推进时间注意力与特征注意力；作者报告这一组合在 5 个公开数据集、21 个实验设置上均取得排名第一，且跨特征相关性越强时相对基线的优势越明显[^src-helix]。

## 核心做法

**解耦变量身份与观测取值。** 每个时间步与特征位置的嵌入由四段拼接：零填充后的观测值、正弦位置编码、对应特征的身份向量、以及缺失掩码位，再经线性投影映射至隐藏维度[^src-helix]。由于身份向量占据输入拼接向量中的固定分段，经线性投影后在隐层表征中保持独立，特征 $i$ 与 $j$ 在时刻 $t$ 的注意力打分可拆成三项：只由身份决定的常量兼容项、身份与上下文的交叉项、以及纯上下文项[^src-helix]。当某时刻多个变量同时缺失导致纯上下文项退化时，前两项仍能提供区分度；作者将这一设计与 NLP 中的 soft prompt 类比，身份向量相当于提示模型当前 token 属于哪一个变量[^src-helix]。

**双螺旋层：先并行解耦，再串行交叉。** 每层由两阶段组成[^src-helix]：

- 第一阶段并行计算两路多头自注意力：一路按特征独立沿时间轴计算，另一路按时间步独立沿特征轴计算，各自配备 LayerNorm 与残差连接[^src-helix]。
- 第二阶段交叉交互：在时间支路输出上继续做特征轴多头自注意力，在特征支路输出上继续做时间轴多头自注意力，使两条支路在融合前均已融合另一维度的表征[^src-helix]。
- 融合与输出：层内将四条支路输出取算术平均；跨层将第 0 层输入嵌入与各层的四条支路输出一同等权平均（跳过层内平均结果以避免重复计入），最后经 LayerNorm 与线性投影得到重构值[^src-helix]。作者报告可学习的门控融合反而不如等权平均，并归因于恒等连接更利于信号与梯度传播[^src-helix]。

**参数查表与训练目标。** 额外参数仅是一张「特征数 $\times$ 身份维」的可学习嵌入查表，规模远小于注意力权重矩阵，且身份维随特征数亚线性增长[^src-helix]。训练沿用双阶段自注意力基线 SAITS 的设定，对观测位置与人工遮蔽位置分别计算 $L_1$ 重建损失并等权相加[^src-helix]。

## 证据

1. **定位与主结论**：论文报告在 5 个数据集、21 个缺失设置（逐点 10/50/90%、连续块 50%、子序列 50%）上均排名第一，ImputeFormer 与 SAITS 平均排名均在 3 名开外；参数量约 80 万（SAITS 约 8800 万）[^src-helix]。
2. **真实涨点归因**：消融中掉点最重的是身份嵌入——移除后全数据集与全模式一致退化（BeijingAir 子序列 50% 缺失下 MAE 升至两倍以上，$p<0.001$）；单独移除双螺旋交叉后长缺失段明显退化[^src-helix]。跨层融合与正弦位置编码在小数据集偶尔负收益，但在 PeMS 长缺失段收益显著[^src-helix]。
3. **证据缺口与负结果**：按缺失模式分别训测，未给出统一应对任意缺失的单模型；扩散模型未入主表，仅借 TSI-Bench 单一设置作参照；身份维无定则，低维集反而需扩维[^src-helix]。

## 局限

论文自述两条边界：身份嵌入按数据集单独学习，跨数据集迁移未验证；特征数超过 $10^3$ 的规模外推也未验证[^src-helix]。

## 相关页面

- [[imputeformer|ImputeFormer]] — 同槽位互斥：两者都给特征配静态可学向量，但 ImputeFormer 的向量只当软性空间索引、不与缺失状态交互，HELIX 把身份与掩码一起拼进 token，使其成为注意力打分中与取值无关的常量项。
- [[stid|STID]] — 同构：同为「每个变量一张可学身份表」，但 STID 的身份嵌入只做加性标识、缺少时间位置编码与掩码通道，也没有跨特征注意力里的常量偏置通道。
- [[mask-aware-imputation-no-prefilling|无预填充的掩码感知填补]] — 跨槽位正交：该类方法主张用可学习嵌入替换零预填充，HELIX 仍零填充值槽、只让掩码与身份作为额外通道参与打分，两者在「缺失值如何进入表征」这一槽位上取不同解。
- [[mts-imputation-taxonomy|MTSI 分类框架]] — 特例归属：在多变量时间序列填补分类框架中，HELIX 属预测式加注意力家族，身份嵌入用于提供特征可区分性，而非建模插补不确定性。

> 出版：Proceedings of the 43rd International Conference on Machine Learning（PMLR 306，2026，Seoul）；Fengming Zhang、Wenjie Du、Huan Zhang、Ke Yu、Shen Qu（北京理工大学 / PyPOTS Research）。

[^src-helix]: [[source-helix]]

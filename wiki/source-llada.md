---
title: "LLaDA: Large Language Diffusion Models"
type: source-summary
tags:
  - diffusion-model
  - language-model
  - masked-diffusion
  - instruction-tuning
  - scaling
created: 2026-12-13
last_updated: 2026-12-13
source_count: 1
confidence: medium
status: active
---

# LLaDA: Large Language Diffusion Models

自回归逐 token 生成长期被视为大语言模型的唯一可行路线：它把联合分布拆成左到右的条件链，代价是每个位置只能读取左侧上下文，反转类任务（给定后一句写前一句）因此系统性失准，生成也必须串行推进。LLaDA 换掉了这条分解：用随机比例的整体遮挡替代链式条件分解，训练一个双向 Transformer 同时预测所有被遮挡位置，并用带权交叉熵逼近最大似然，于是「大模型的能力来自生成式建模原则」这一判断可以被直接检验，而不必绑定在自回归形式上[^src-llada]。作者在 2.3 万亿 token 上从零训练到 8B 参数，报告其零样本与少样本表现超过同数据自建自回归基线、与 LLaMA3 8B 同档，并在反转诗歌补全上取得与正向生成接近的成绩[^src-llada]。

## 核心做法

把「掩码语言模型只能做判别式填空」这一限制解除的关键，在于让遮挡比例随机取 $t\in(0,1]$ 而不是固定的小比例：此时损失对随机比例的期望构成被建模分布负对数似然的上界，模型因此成为一个可采样的生成模型，而非特化的填空器[^src-llada]。具体到算子组合：

- **前向遮挡**：每个训练样本独立抽一个比例 $t\sim U(0,1]$，序列中每个 token 各自以概率 $t$ 独立替换为固定遮挡符 `MASK`（即离散扩散中的吸收态），与左右位置无关[^src-llada]。
- **双向掩码预测器**：主干是去掉因果掩码的标准 Transformer，一次前向就为全部被遮挡位置并行输出词表分布；因为不再能按前缀复用键值缓存（KV cache），作者改用标准多头注意力替换分组查询注意力，并相应缩小前馈维以对齐参数量[^src-llada]。
- **上界目标**：交叉熵只落在被遮挡位置，并按 $1/t$ 加权，把不同遮挡密度下的贡献拉到同一尺度；该加权损失的期望不小于负对数似然，训练即最大化似然的下界[^src-llada]。
- **重掩码采样**：从全掩码回复出发，每步一次前向预测全部剩余掩码，再按时间表把一部分预测位退回掩码，使剩余掩码数量与前向过程的状态对齐；退回位置可按置信度最低挑选，或把回复切块后从左到右逐块反演[^src-llada]。
- **条件化微调**：监督微调（SFT）时 prompt 保持原样、只遮挡回复 token，把 prompt 与掩码回复拼接后当作普通预训练序列送入同一损失；短样本尾部补结束符 `|EOS|` 并在采样时剔除，回复长度由模型自行决定[^src-llada]。

## 证据

1. **定位与主结论**：这是同量级的正面竞争而非低开销逼近。在 $10^{20}$ 至 $10^{23}$ FLOPs 的算力扫描上与同数据自建自回归基线整体持平，15 项零/少样本基准上超过 LLaMA2 7B、与 LLaMA3 8B 同档，数学与中文任务为其相对强项[^src-llada]。
2. **真实涨点归因**：受控对照只有 1B 规模下架构、数据与配置完全对齐的自回归基线，隔离了「随机掩码扩散替代自回归」的整体改动，但未拆出逐组件消融，仅交代采样步数存在效率与质量的取舍[^src-llada]。
3. **证据缺口与负结果**：后训练只做 SFT 而未接强化学习对齐，指令模型在多项指标上小幅落后于 LLaMA3 8B Instruct；SFT 后多学科基准 MMLU 反而下降，作者归因于微调数据质量；与自回归基线的直接对比限于 $10^{23}$ FLOPs 以内，基线未扩到 8B[^src-llada]。

## 相关页面

- [[masked-diffusion-language-model|掩码扩散语言模型]] — 本文机制的独立技术页：把随机比例遮挡、双向并行预测与重掩码反演写成可复用的训练与采样流程。
- [[continuous-diffusion-language-model|连续扩散语言模型]] — 同槽位互斥：同为扩散式语言建模，对照点是离散吸收态掩码与连续 embedding/simplex 去噪两条路线。
- [[masked-generative-modeling|掩码生成建模]] — 上位范式：本文是它在文本上按连续遮挡比例做生成建模的实例，而非固定比例填空。
- [[bert|BERT]] — 退化特例对照：固定比例的 MLM 只覆盖单一遮挡密度，缺少可反演的采样子过程。

> 出版：arXiv:2502.09992v2（2025-02，Preprint）；Shen Nie、Fengqi Zhu、Zebin You、Xiaolu Zhang、Jingyang Ou、Jun Hu、Jun Zhou、Yankai Lin、Ji-Rong Wen、Chongxuan Li（Renmin University of China / Ant Group）。

[^src-llada]: [[source-llada]]

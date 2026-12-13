---
title: "Attention Sink Forges Native MoE in Attention Layers: Sink-Aware Training to Address Head Collapse"
type: source-summary
tags:
  - attention
  - attention-sink
  - mixture-of-experts
  - load-balancing
  - long-context
  - llm
created: 2026-12-13
last_updated: 2026-12-13
source_count: 1
confidence: medium
status: active
---

# Attention Sink Forges Native MoE in Attention Layers

论文指出，大模型常把不成比例的高注意力堆在序列首个 token 上；针对这一现象的既有两条修补路线分别是改 softmax 结构（如 GPT-OSS 用可学习的 sink 参数接住冗余注意力）与在注意力输出上乘逐头门控（如 Qwen3-Next），但两者此前各自报告有效却缺乏统一解释，也未说明训练后为何只有少数头真正参与生成[^src-attention-sink-native-moe]。论文将两条路线读成同一机制：分给 sink 的注意力等价于对非 sink 输出乘上一个逐头隐式门控（值为一减去 sink 权重），从而使多头注意力天生构成一层 MoE——各头即专家，门控即路由，少数头独占工作量即可按专家塌缩理解[^src-attention-sink-native-moe]。据此，论文在不改动前向结构、不引入额外参数的前提下只增加一项头负载均衡辅助损失；作者报告该损失在 0.6B 至 2B 模型的从头训练（覆盖三种注意力机制）与 4B 至 8B 模型的 LoRA 微调上，均改善了头负载分布与下游精度[^src-attention-sink-native-moe]。

## 核心做法

**将三种注意力统一为逐头门控。** 在 Vanilla Attention 中，首个 token 的 value 向量会被训练压到近零以吸收冗余注意力；Sink Attention 则用无 value 的可学习 sink 参数替代首 token 当落点[^src-attention-sink-native-moe]。两种做法都能把注意力输出写成「非 sink token 加权和 $\times$ 逐头缩放系数」：该系数即 $1$ 减去 sink 权重，等价于对「非 sink 注意力打分的对数求和指数（log-sum-exp）与 sink 打分之差」取 sigmoid，与 Gated Attention 在输出端显式乘上的逐头 sigmoid 门控在形式上完全同构[^src-attention-sink-native-moe]。

**解释消除 sink 的几何原因。** 论文认为，用首 token 当 sink 锚点会迫使向量空间呈两极分布：后续 token 的 query 聚向首 token 的 key，自身的 key 又须推离它以免干扰 sink，两侧都挤在窄角度内，从而削弱 softmax 对 query-key 点积的区分度并放大长上下文检索噪声[^src-attention-sink-native-moe]。

**头负载不均衡度与辅助损失。** 论文将各头门控系数在 batch 全部 token 上的均值定义为头重要性，以层内头重要性的标准差与均值之比（变异系数 $\mathrm{CV}$）的跨层均值衡量不均衡度；辅助损失对每层「头数乘 $\mathrm{CV}$」的平方求和，按固定权重 $\lambda$ 加到语言建模损失上[^src-attention-sink-native-moe]。

**微调阶段的分组修正。** 直接在微调时套用上述全局均衡损失会触发 head pinning：预训练期已承担主要生成任务的头门控抗拒改变，其余头只能抬高门控去凑数[^src-attention-sink-native-moe]。论文借鉴 DeepSeekMoE 的共享与路由专家分工，把每层重要性前 $m$ 个头划为共享头，只对其余头施加均衡约束[^src-attention-sink-native-moe]。

**免物化矩阵的在线计算。** 隐式门控可直接由 Flash Attention 返回的每行 log-sum-exp 与首 token 的 query-key 点积反推，无需显式存出完整注意力矩阵，训练仍保持在融合算子核（fused kernel）路径上[^src-attention-sink-native-moe]。

## 证据

1. **定位与主结论**：属训练目标侧无参改动；0.6B–2B 从头训练中 Sink 与 Gated Attention 均优于 Vanilla Attention，叠加均衡损失后三种机制的精度与验证指标同向改善，4B–8B LoRA 微调在六项推理基准平均提分 1 至 2 点[^src-attention-sink-native-moe]。
2. **真实涨点归因**：收益源于机制替换与均衡损失叠加；显式门控使不均衡度早期陡升而隐式门控缓慢振荡上升，微调侧则是在排除前 $m$ 个重要头的分组消融后不均衡度才实质下降[^src-attention-sink-native-moe]。
3. **证据缺口与负结果**：从头训练止于 2B、微调仅用单数据集 LoRA；未对比重要头筛选或 KV 压缩，未在去 sink 与加门控间做等算力对照以拆解净贡献，且未报告权重 $\lambda$ 敏感度消融[^src-attention-sink-native-moe]。

## 局限

论文自述，将从零训练的均衡损失直接迁移至微调会引发 head pinning（主力头固着、次要头被迫抬高门控），因此微调阶段必须改用保留共享头的分组约束版本[^src-attention-sink-native-moe]。

## 相关页面

- [[attention-sink]] — 同一现象的重构：不再把 sink 仅视作待消除的冗余，而是解释为逐头的隐式门控与路由信号。
- [[sdpa-output-gating]] — 同构关系：Qwen 的逐头 sigmoid 门控与本页提出的隐式门控同形，本页补上了二者的等价形式与几何解释。
- [[mixture-of-experts]] — 特例映射：论文主张多头注意力已具备「独立专家 + 路由」结构，头塌缩因而可与专家塌缩（expert collapse）同框分析。
- [[attention-entropy-collapse]] — 跨槽位正交：熵崩溃刻画单头内部注意力分布变尖，头塌缩（head collapse）刻画层内头间利用率失衡，两者互不蕴含。

> 出版：arXiv:2602.01203v1（2026-02，Preprint）；Zizhuo Fu、Wenxuan Zeng、Runsheng Wang、Meng Li（Peking University）。

[^src-attention-sink-native-moe]: [[source-attention-sink-native-moe]]

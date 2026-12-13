---
title: "Direct Preference Optimization: Your Language Model is Secretly a Reward Model (DPO)"
type: source-summary
tags:
  - llm-alignment
  - preference-learning
  - rlhf
  - implicit-reward
  - dpo
created: 2026-12-13
last_updated: 2026-12-13
source_count: 1
confidence: medium
status: active
---

# Direct Preference Optimization（DPO）

让语言模型按人类偏好说话，常见做法是把偏好学习拆成两段：先用成对偏好训一个独立奖励模型，再用近端策略优化（PPO）让策略追这个奖励，同时用 KL 惩罚把它拴在初始模型附近[^src-dpo]。这条流水线要在训练循环里反复从当前模型采样，还要同时维护奖励模型、价值网络与策略，稳定性和调参成本都很高；奖励模型本身只在初始模型附近的分布上可信，策略一旦走远，它给出的方向就不可靠[^src-dpo]。DPO 的出发点是：这个带 KL 惩罚的目标，其最优策略有闭式解，于是可以把奖励反过来写成策略与参考策略的对数概率比；代入 Bradley-Terry 偏好模型后，那个无法枚举的归一化常数在两条候选相减时整体抵消，人类偏好的似然变成只依赖策略的函数[^src-dpo]。剩下要优化的就是一个二元交叉熵：不需要单独的奖励模型，不需要在训练中采样，也不需要强化学习循环[^src-dpo]。

## 核心做法

DPO 不新增网络，它换的是奖励的参数化方式——用策略本身充当奖励[^src-dpo]：

- **隐式奖励**：把奖励定义成当前策略与参考策略在同一条回答上的对数概率之差再乘温度 $\beta$。参考策略固定为监督微调（SFT）模型，于是打分不需要额外奖励头前向，直接从策略输出的词表对数概率累加读出[^src-dpo]。
- **偏好似然**：Bradley-Terry 模型只看两条候选的奖励差，把隐式奖励代入后，偏好概率写成「两条候选的隐式奖励差进 Sigmoid」[^src-dpo]。
- **训练目标**：对每个偏好对最小化该 Sigmoid 输出的负对数，即一个标准二元交叉熵；它与在重参数化后的 Bradley-Terry 模型上做最大似然等价，论文另证该参数化不缩小可表示的奖励类[^src-dpo]。
- **梯度形状**：抬升被偏好回答的对数概率、压低不被偏好的，每个样本按「隐式奖励当前把两条候选排错了多少」加权；论文报告去掉这一权重、直接优化对数概率差的朴素版本会让模型退化[^src-dpo]。

数据侧是静态偏好对，参考策略取 SFT 检查点；拿不到检查点时，改用在被偏好回答上的最大似然重新拟合一个参考策略，以缩小与真实采样分布的偏移[^src-dpo]。

## 证据

1. **定位与主结论**：情感生成上奖励-KL 前沿优于 PPO；TL;DR 摘要的 GPT-4 胜率约 61%（PPO 为 57%），Anthropic HH 单轮对话中超过数据集内被偏好回答[^src-dpo]。
2. **真实涨点归因**：收益来自以分类损失替代采样强化学习循环；消融去掉梯度中的自适应错排权重后模型退化，证明该权重不可或缺[^src-dpo]。
3. **证据缺口与负结果**：实验止于 6B；HH 对话缺超过基座的同源 PPO 对照；分布外泛化仅以 CNN/DailyMail 新闻摘要做初步检验[^src-dpo]。

## 局限

论文自述四处边界：分布外泛化只有初步证据，与显式奖励模型的对比需更完整研究；奖励过优化的表现形态不明，训练后期的轻微回落是否属于此列尚无结论；实验止于 6B 参数，更大规模未验证；GPT-4 评测对 prompt 敏感，自动评测的口径本身待研究[^src-dpo]。

## 相关页面

- [[direct-preference-optimization|DPO 机制页]] — 同构展开：本页只给结论，闭式解、重参数化与梯度权重在那页逐步推导。
- [[kl-regularized-policy-optimization|KL 约束策略优化]] — 同槽位同构：DPO 的最优策略就是该页的指数加权闭式解（两页的 $\beta$ 放置互为倒数），差别是本页把它反解成可优化的损失。

> 出版：NeurIPS 2023；arXiv:2305.18290v3（2024-07-29）；Rafael Rafailov、Archit Sharma、Eric Mitchell、Stefano Ermon、Christopher D. Manning、Chelsea Finn（Stanford University / CZ Biohub）。

[^src-dpo]: [[source-dpo]]

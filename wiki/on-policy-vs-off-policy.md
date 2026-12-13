---
title: "On-policy 与 Off-policy"
type: analysis
tags:
  - reinforcement-learning
  - on-policy
  - off-policy
created: 2026-04-27
last_updated: 2026-12-13
source_count: 3
confidence: medium
status: active
---

# On-policy 与 Off-policy

On-policy 与 Off-policy 的区别在于：行为策略与目标策略是否相同。[^src-chapter-7-temporal-difference-methods]

[[sarsa-algorithm|Sarsa]] 属于 on-policy：采样与更新都围绕同一策略；[[q-learning-algorithm|Q-learning]] 属于 off-policy：可用探索行为采样，但按贪心目标更新。[^src-chapter-7-temporal-difference-methods]

off-policy 的优势是数据复用能力更强；on-policy 常在稳定性与解释性上更直接。[^src-chapter-7-temporal-difference-methods]

大规模 LLM 强化学习中存在一个边界情形：[[dapo|DAPO]] 的采样全部来自当前旧策略，重要性比只用于吸收同一批样本上多次小步更新带来的轻微偏离，不跨策略复用旧数据，仍属严格 on-policy；同时它将同组奖励完全相同的零梯度样本整组丢弃并重采样，而不是留作 off-policy 复用[^src-dapo]。

另一端的边界情形是 [[direct-preference-optimization|DPO]]：它完全不做训练中采样，只用一份由 $\pi_{\text{SFT}}$ 采集的静态偏好对更新，属严格的 offline / off-policy；与 DAPO 的严格 on-policy 恰好构成同一坐标轴的两端[^src-dpo]。

## 相关页面

- [[dapo]] — 所属问题类：严格 on-policy 采样，重要性比仅修正同批数据的多次内层更新
- [[direct-preference-optimization]] — 另一端：静态偏好对更新，训练中零采样

[^src-chapter-7-temporal-difference-methods]: [[source-chapter-7-temporal-difference-methods]]
[^src-dapo]: [[source-dapo]]
[^src-dpo]: [[source-dpo]]

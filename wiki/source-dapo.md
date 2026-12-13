---
title: "DAPO: An Open-Source LLM Reinforcement Learning System at Scale"
type: source-summary
tags:
  - reinforcement-learning
  - policy-optimization
  - grpo
  - rlvr
  - long-chain-of-thought
  - open-source
created: 2026-12-13
last_updated: 2026-12-13
source_count: 1
confidence: medium
status: active
---

# DAPO: An Open-Source LLM Reinforcement Learning System at Scale

在长思维链推理上直接套用 GRPO，会卡在四处：策略熵快速回落导致回答雷同；全对或全错的题目组内优势为零，不产生梯度；样本级损失平均摊薄长回答中每个 token 的权重；超长截断统一扣分误伤正确长推理。DAPO 对症改成非对称裁剪、按正确率拒收并回填采样、token 级平均与超长线性软惩罚，并删去 KL 项[^src-dapo]。在 Qwen2.5-32B 上，模型在 AIME 2024 取得五十点，高于 DeepSeek-R1-Zero-Qwen-32B 的四十七点且更新步数约减半[^src-dapo]。

## 核心做法

四项改动均落在采样、筛除、加权与裁剪的数据口径上，组相对优势与裁剪目标骨架不变[^src-dapo]：

- **只抬高裁剪上界**（论文称 Clip-Higher）：拆开重要性比上下裁剪界并单独放宽上界，给低概率探索 token 留出上涨空间而不下压采样范围[^src-dapo]。
- **拒收零方差组**（论文称 Dynamic Sampling）：筛除全对或全错题目并采样回填，保证每题带非零组内优势[^src-dapo]。
- **token 级平均**：按全组总 token 数而非单条长度平均，使长回答中的重复乱码与有效推理都能按 token 占比分得梯度[^src-dapo]。
- **超长软惩罚与去 KL**：在长度上限前设线性扣分缓坡替代硬截断罚分（消融中另含直接屏蔽截断样本损失的过滤对照），并删去参考模型 KL 约束[^src-dapo]。

## 证据

1. **定位与主结论**：在 Qwen2.5-32B 上把 AIME 2024 提至 $50$（avg@32），高于 DeepSeek-R1-Zero-Qwen-32B 的 $47$，更新步数约减半[^src-dapo]。
2. **真实涨点归因**：按序消融中过滤截断样本（$30\to36$）与拒收零方差组（$42\to50$）贡献最大；抬上界加 $2$ 点，token 级损失加 $1$ 点并稳住长度增长[^src-dapo]。
3. **证据缺口与负结果**：仅验单一基座与数学竞赛，缺单项独立消融与顺序置换；训练奖励与验证精度几无相关，回填效率依赖同步未流水线化生成[^src-dapo]。

## 相关页面

- [[dapo|DAPO]] — 本源的机制页：目标函数、四段计算流程与各机制的取舍。
- [[kl-regularized-policy-optimization|KL 约束策略优化]] — 同槽位互斥：DAPO 把 KL 惩罚项整项删去，改用拆开的裁剪区间约束策略漂移。
- [[flow-grpo|Flow-GRPO]] — 同构迁移：同一套组相对优势加裁剪的目标搬到流匹配采样轨迹上，且保留 KL 项与对称裁剪。
- [[grpo-for-forecasting|GRPO for Forecasting]] — 同构迁移：共享组相对优势与冻结参考策略的 KL 项，奖励换成回归误差，长度项以长度失配惩罚出现而非软坡。
- [[on-policy-vs-off-policy|On-policy 与 Off-policy]] — 所属问题类：采样全部来自当前旧策略，重要性比只用于吸收同一批数据上的多次内层更新。

> 出版：arXiv:2503.14476v2（2025-05-20，Preprint）；ByteDance Seed、清华大学智能产业研究院（AIR）、香港大学、SIA-Lab of Tsinghua AIR and ByteDance Seed。

[^src-dapo]: [[source-dapo]]

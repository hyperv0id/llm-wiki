---
title: "Inference-time Alignment in Continuous Space (SEA)"
type: source-summary
tags:
  - llm-alignment
  - inference-time-alignment
  - energy-based-model
  - langevin-dynamics
  - test-time-compute
created: 2026-12-13
last_updated: 2026-12-13
source_count: 1
confidence: medium
status: active
---

# Inference-time Alignment in Continuous Space（SEA）

推理时对齐长期走的是「先让基础模型采一批回答，再用奖励模型从里面挑一条」这条路：候选池覆盖到哪里由基础模型自己的分布决定，基础模型越弱、候选数越少，挑出来的回答就离奖励模型的高分区越远，而要维持效果就得成倍加大候选规模[^src-sea]。SEA（Simple Energy Adaptation，简单能量适配）把「挑」换成「改」：从最优 RLHF 策略的闭式形式出发，把奖励模型打分与参考模型贴近度合成一个关于回答的能量，再直接在连续的词表分布上做多步带噪梯度更新，把一条已经生成的回答整体推向高奖励区[^src-sea]。因为探索由梯度而不是随机抽样驱动，它不受候选池大小约束，基础模型偏弱时也能离开原分布[^src-sea]。论文在安全、真实性、数学推理三类任务上报告其优于各级粒度的搜索类基线，并把自身定位为把推理时对齐从离散空间搜索扩展到连续空间优化[^src-sea]。

## 核心做法

出发点是一个已有结论而非新理论：带 KL 惩罚的 RLHF 目标，其最优解可以写成参考策略与奖励的指数加权乘积，即一个以 $E(x,y)=\log \pi_{\text{ref}}(y\mid x)+\alpha\, r(x,y)$ 为能量的未归一化分布，其中参考策略就是待对齐的基础模型本身[^src-sea]。关键观察是这个分布要靠配分函数归一化，而配分函数需要遍历所有可能序列，无法直接采样；但它的梯度只依赖参考模型的对数概率与奖励模型打分，因此可以用朗之万动力学（Langevin dynamics，一种带高斯噪声的梯度式马尔可夫链蒙特卡洛采样）逐步逼近该分布[^src-sea]。

落到标准算子，SEA 是一条链走完的流程，全程没有候选池：

1. **取初值**：从基础策略采一条回答，保留其逐位置的 logits 作为连续初值。作者报告用纯随机噪声起链收敛过慢，因此改为从基础策略的样本起链[^src-sea]。
2. **连续化**：把 logits 直接当作输入喂给参考模型与奖励模型，绕开「按词表映射回 token」这一步，使整条回答对梯度可导；前向取 argmax 得到离散 token、反向用 Softmax 的软版本，即直通估计器[^src-sea]。
3. **迭代**：每一步对整条 logits 序列同时求梯度——参考模型的 log 概率梯度把回答拉回原策略，奖励模型的梯度把它推向高奖励区，两项按系数相加后再加一份高斯噪声，一次更新全部位置[^src-sea]。
4. **多链与解码**：主线实验对同一问题并行跑四条朗之万链（多初始化）以覆盖更宽的奖励区域；固定步数后把连续 logits 解码成文本[^src-sea]。

与搜索类基线的差别落在改进信号的来源上：Best-of-N 与拒绝采样只在句级从 $N$ 条里挑一条，token 级搜索（如 ARGS）逐 token 挑，chunk 级搜索（如 CBS）逐块挑，三者的候选都由基础模型的分布决定；SEA 没有候选集，改的是一条回答在全部位置上的词表分布，因此能修复开头就有害的回答，而不是只能在有害开头之后继续续写[^src-sea]。代价是每一步都要对参考模型与奖励模型各做一次前向与反向[^src-sea]。

## 证据

1. **定位与主结论**：不微调参数的前提下，论文报告 SEA 在安全与真实性上优于 Best-of-N（含 $N=64$）及 token 级、chunk 级搜索基线，在 AdvBench 与 MATH 上相对次优基线最多提升约 78% 与 16%；单样本耗时与 Best-of-N 同量级，显存更高[^src-sea]。
2. **真实涨点归因**：贡献最大的组件是并行多链，单链时有害率明显回升（仍好于微调基线）；去掉奖励梯度后同样明显回升但未退回基线，作者据此说明朗之万随机游走本身的探索已贡献了部分增益[^src-sea]。
3. **证据缺口与负结果**：验证仅覆盖 8B 以内模型（LLaMA-3 系列）与单一奖励模型，且优化与平均奖励评估共用同一奖励模型；数学任务绝对准确率仍偏低，且部分搜索基线在该任务上已低于微调基线[^src-sea]。

## 局限

论文自述两处边界：朗之万链只跑固定步数、且步数往往少于链收敛所需，故输出是近似样本而非从最优策略的精确采样；把连续 logits 当作离散序列的替身依赖直通估计，前向离散、反向连续，这一步本身是近似[^src-sea]。

## 相关页面

- [[kl-regularized-policy-optimization]] — 同构：SEA 的能量即该页闭式解的负对数，梯度里的奖励项与参考模型 log 概率项与「logits 加性平移」共享同一目标，差别只在求解算子从一次平移换成多步带噪迭代。
- [[test-time-policy-optimization]] — 同槽位互斥：同属不更新参数、只改输出分布的推理时改进，SEA 的多步梯度迭代与 JitRL 的一次闭式 logit 平移都落在「改 logits 以提升奖励」这一个槽位上，落到具体实现时选其一即可。
- [[latent-reasoning]] — 跨槽位正交：两者都在连续空间计算但槽位不同，SEA 迭代的是投影到词表之后的 logits（可解码回文本），latent reasoning 迭代的是投影之前的隐状态，因此互不冲突。

> 出版：NeurIPS 2025；arXiv:2505.20081v5（2026-03）；Yige Yuan、Teng Xiao、Yunfan Li、Bingbing Xu、Shuchang Tao、Yunqi Qiu、Huawei Shen、Xueqi Cheng（中科院计算所 / 国科大 / 华盛顿大学 / Allen Institute for AI / 阿里巴巴）。

[^src-sea]: [[source-sea]]

---
title: "Memory Caching: RNNs with Growing Memory"
type: source-summary
tags:
  - memory-caching
  - recurrent-neural-networks
  - linear-attention
  - long-context
  - retrieval
created: 2026-12-13
last_updated: 2026-12-13
source_count: 1
confidence: medium
status: active
---

# Memory Caching: RNNs with Growing Memory

循环模型把整段历史压进一个固定大小的记忆状态，序列一长就只能靠遗忘腾位置，长上下文与检索密集型任务因此掉队；Transformer 保留全部历史 token，检索能力强，代价是二次的计算与显存开销[^src-memory-caching]。论文的思路是两条路都不必走到头：把序列切段，每段结束时给记忆状态存一份快照，当前 token 检索时同时读在线记忆与这些历史快照，有效记忆容量便随序列长度增长，而每 token 只多前向若干份压缩过的记忆，开销由段数在循环模型的线性与全注意力的二次之间调节[^src-memory-caching]。在滑动窗口线性注意力、深度线性注意力与 Titans 三类基底上，缓存都带来一致的性能提升；检索类任务上 Transformer 仍保持领先，缓存变体缩小差距并优于同规模循环基线，长上下文检索上则优于 Log-Linear 分段压缩[^src-memory-caching]。

## 核心做法

问题出在记忆的写读不对称：递推记忆每步写一次，却要用同一个固定状态回答整段历史，早期键值被后续写入覆盖[^src-memory-caching]。缓存不改记忆的更新规则（沿用基底模型的递推），只在段边界留下状态快照，把「压缩」与「存取」拆成两件事[^src-memory-caching]。设总序列长度为 $L$、切分为 $N$ 段，给定第 $s$ 段的当前查询 $q_t$，输出由各历史段（长度 $L^{(i)}$）的段末快照 $M^{(i)}_{L^{(i)}}$ 与当前段在线记忆 $M^{(s)}_t$ 共同聚合：

$$y_t = \operatorname{Agg}\Big(\{M^{(i)}_{L^{(i)}}\}_{i<s};\; M^{(s)}_t;\; q_t\Big)$$

每 token 前向 $N$ 份快照，复杂度为 $O(NL)$：$N=1$ 退化回普通循环模型，$N=L$ 则每段只有一个 token、等价于把历史全留下[^src-memory-caching]。聚合函数有四种写法：

- **残差记忆与门控残差（GRM，gated residual memory）**：把各快照的输出直接相加，相当于在记忆状态之间连一条跨段残差。记忆是线性矩阵时各段可预求和，这种写法在数学上退化回固定大小的记忆；作者报告它仍能涨点，原因是求和起到了在跨段间延续远期历史的保留算子（retention）作用[^src-memory-caching]。门控版本给每段乘一个输入相关的系数 $\gamma_t^{(i)}$，系数取 token 投影与段内 key 均值池化的内积再过 softmax，于是「哪一段重要」既看当前 token 也看那一段的上下文；系数取常数值时退回残差写法[^src-memory-caching]。
- **记忆汤（Memory Soup）**：按同一组系数在参数空间插值，现场合成该 token 专用的记忆模块再前向[^src-memory-caching]。线性记忆下它与门控残差等价（先加权参数再乘查询，等同于分别查询再集成），只有换成多层或非线性记忆（如 Titans）时两者才真正区分开来，此时得到逐 token 定制的非线性检索函数[^src-memory-caching]。
- **稀疏选择性缓存（SSC）**：混合专家式路由器用同一相似度打分对历史段取 $\operatorname{Top-}k$，只前向选中的快照加在线记忆[^src-memory-caching]。段均值可预计算，打分与选段可并行，也不必把全部快照常驻显存，只按需加载选中的几份[^src-memory-caching]。作者把它解释成稀疏的统一记忆：写入时激活一个块，读取时激活更大子集，段长决定块的大小[^src-memory-caching]。
- **快照还是独立压缩器**：缓存同一条记忆在训练过程中的检查点（每段接上一段末状态）偏向从优化视角减少遗忘，每段各自从初始状态独立压缩则偏向从压缩视角减少段间干扰；论文按实测表现选用，未给出先验判据[^src-memory-caching]。

## 证据

1. **定位与主结论**：在三类循环基底上，四种聚合方式在语言建模与常识推理上均优于各自不缓存的版本，长上下文检索上领先 Log-Linear 分段压缩；对照注意力，它是以中等开销逼近而非超越[^src-memory-caching]。
2. **真实涨点归因**：消融显示门控与门控系数的段上下文都不是可有可无的：把系数换成常数退回残差写法、或让打分只看当前 token，检索精度都明显下滑，说明增益来自选择性的段加权而非单纯叠加；把记忆换成线性模块只小幅下滑，表明增益对记忆表达力不敏感[^src-memory-caching]。消融只在 Titans 一种基底上做[^src-memory-caching]。
3. **证据缺口与负结果**：检索密集型任务上未追上 Transformer；对比清单里没有 KV cache 压缩或检索增强类方法，缺一条「同样内存预算下谁更划算」的对照；段长与上下文长度的敏感性只作为训练设置给出，没有逐基底的扫查[^src-memory-caching]。

## 局限

论文自述本文组件设计刻意保持简洁：段内池化只用 key 均值，稀疏路由也只用最基础的相似度打分取 $\operatorname{Top-}k$，更复杂的池化与路由机制留作后续探索[^src-memory-caching]。

## 相关页面

- [[kv-cache-compression|KV Cache 压缩]] — 同槽位互斥：两者都在为长上下文的「历史」划内存预算，KV 压缩在原始 KV 上做重要性筛选与驱逐，本页缓存的则是循环记忆的压缩快照，读取对象是段级状态而非单个 token。
- [[linear-attention-rnn-form|Linear Attention 的 RNN 形式]] — 瓶颈接力 $\Delta$：本页直接以该页的递推 $M_t = M_{t-1} + v_t k_t^{\top}$ 为基底，接力点落在其固定容量上，用段末快照把状态数从一份抬到随段数增长。
- [[selective-ssm|Selective SSM]] — 跨槽位正交：两者都引入输入相关的选择，Selective SSM 选择的是时间常数与读写通道（$\Delta/B/C$ 输入函数化），本页选择的是历史段（记忆块路由），作用槽位不同。

> 出版：arXiv:2602.24281v1（2026-02，Preprint）；Ali Behrouz、Zeman Li、Yuan Deng、Peilin Zhong、Meisam Razaviyayn、Vahab Mirrokni。

[^src-memory-caching]: [[source-memory-caching]]

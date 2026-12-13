---
title: "Masked Diffusion Language Model（掩码扩散语言模型）"
type: technique
tags:
  - diffusion-model
  - language-model
  - masked-diffusion
  - discrete-diffusion
  - sampling
created: 2026-12-13
last_updated: 2026-12-13
source_count: 1
confidence: medium
status: active
---

# Masked Diffusion Language Model

掩码扩散语言模型（Masked Diffusion Language Model, MDM）是一类把文本生成写成「逐步擦除、再逐步恢复」的离散扩散模型：它不使用左到右的链式条件分解，而是让序列中每个 token 独立地以随机比例被替换为固定遮挡符 `MASK`（即吸收态），再训练一个双向 Transformer 在所有遮挡位置上并行预测原 token。由于遮挡比例从近乎全留到全遮挡全域随机抽取，模型在训练中见到的是全部噪音水平上的条件分布，而不只是单一比例下的填空任务；按遮挡比例倒数加权的交叉熵期望构成被建模分布负对数似然的上界，因此这个「填空器」同时是一个可采样的生成模型[^src-llada]。

## 问题定位

自回归分解把联合分布写成 $\prod_i p_\theta(x_i \mid x_{<i})$，存在两处结构性代价：生成必须逐 token 串行推进，且每个位置永远看不到右侧上下文，反转类任务（给定后句写前句）因此与正向任务出现系统性落差[^src-llada]。掩码扩散从另一侧绕开这两个限制：训练时每个位置的遮挡与其它位置独立，模型可以双向读取全文；推理时同一时刻并行给出所有剩余掩码的预测，生成顺序由「哪一步揭示哪些位置」这个时间表决定，而不是由位置下标决定[^src-llada]。

固定小比例遮挡的掩码语言模型（如 [[bert|BERT]] 的 15%）只在单一噪音水平上训练，缺少从全掩码状态逐步反演回去的过程与相应目标，因此不能直接当生成模型用[^src-llada]。将遮挡比例从固定值改为全域随机采样，是 MDM 与它的分界所在[^src-llada]。

## 前向过程与反向过程

记长度为 $L$、词表大小为 $V$ 的干净序列 $x_0\in[V]^L$，吸收态为 $M$。前向过程对每个 token 独立施加遮挡：

$$q(x_t^i \mid x_0^i) = \begin{cases} t, & x_t^i = M \\ 1-t, & x_t^i = x_0^i \end{cases}, \qquad t \sim U(0,1]$$

$t=1$ 时序列全掩码，$t=0$ 时退化为原序列。反向过程从 $t=1$ 走到 $0$：在时刻 $t$ 由掩码预测器给出全部被遮挡位置的条件分布 $p_\theta(x_0^i \mid x_t)$，然后只揭示其中一部分、把余下的预测位重新退回掩码，使剩余掩码数量与前向过程在更小时间点上的期望状态一致。论文把这一「按期望比例退回」的规则作为反向转移的定义，并指出它与前向过程对齐是采样正确性的前提[^src-llada]。

离散时间下按 $t_K=1 > \dots > t_1 > t_0=0$ 离散化后，若当前期望掩码位数约为 $t_k L$，一步之后应剩 $t_{k-1}L$ 个掩码位，故揭示比例为 $1-t_{k-1}/t_k$；这与「退回当前掩码位的 $t_{k-1}/t_k$」是同一件事[^src-llada]。

## 训练目标

论文的预训练损失只在被遮挡位置计算交叉熵，并按遮挡比例取倒数加权：

$$\mathcal{L}(\theta) = -\mathbb{E}_{t,\,x_0,\,x_t}\!\left[\frac{1}{t}\sum_{i=1}^{L}\mathbf{1}\!\left[x_t^i = M\right]\log p_\theta\!\left(x_0^i \mid x_t\right)\right] \;\geq\; -\mathbb{E}_{p_{\mathrm{data}}}\!\left[\log p_\theta(x_0)\right]$$

右端不等式是论文引用的结论：该加权交叉熵的期望构成模型分布负对数似然的上界，因此最小化它就是最大化似然的下界，目标具备生成式建模的意义而非仅判别式填空[^src-llada]。$1/t$ 让每个被遮挡位置的权重随遮挡密度反向缩放；一条样本约有 $tL$ 个遮挡位，相乘后整条样本的损失量级基本不随 $t$ 变化，各噪音水平的梯度因此不会被密集遮挡的样本淹没[^src-llada]。

条件生成沿用同一形式：监督微调（SFT）时保留长度为 $L_p$ 的 prompt 序列 $p_0$，只对长度为 $L'$ 的回复 $r_0$ 施加遮挡得到 $r_t$，损失

$$\mathcal{L}_{\mathrm{SFT}}(\theta) = -\mathbb{E}_{t,\,p_0,\,r_0,\,r_t}\!\left[\frac{1}{t}\sum_{i=1}^{L'}\mathbf{1}\!\left[r_t^i = M\right]\log p_\theta\!\left(r_0^i \mid p_0, r_t\right)\right]$$

与预训练完全同构——把 prompt 与回复拼接后，它等价于一条普通训练序列，区别只在于被遮挡的位置恰好都落在回复段[^src-llada]。条件似然评估则改用「按均匀抽样的遮挡位数 $l$ 随机遮挡」的等价形式替代按比例遮挡，以降低方差[^src-llada]。

## 数据流与维度

> **维度符号**：$B$ batch 大小；$L$ 训练序列长度；$L_p$ prompt 长度；$L_r$ 回复长度；$V$ 词表大小；$d$ 隐维；$M$ 吸收态；$E \in \mathbb{R}^{V\times d}$ 词嵌入矩阵；$P_{\text{pos}} \in \mathbb{R}^{L\times d}$ 位置编码；$W_o \in \mathbb{R}^{d\times V}$ 输出投影；$t_k$ 第 $k$ 步遮挡比例（$t_K=1$ 全掩码，$t_0=0$ 全揭示）；$\mathcal{M}$ 当前掩码位置集合（基数 $|\mathcal{M}|$）；$\ell$ 半自回归块长（共 $G$ 块，$L_r = G\ell$）。形状记作 $[\text{行}, \text{列}]$。

### Stage 1 · 抽遮挡比例并施加吸收态

$$\begin{aligned}
t &\sim U(0,1] && \text{// } [\,]\ \text{——每条样本独立抽一个整体遮挡比例，覆盖全部噪音水平}\\
m^i &\sim \operatorname{Bernoulli}(t) && \text{// } [\,]\xrightarrow{\text{沿 } L \text{ 维独立采样}} [L]\ \text{——} L \text{ 个位置的遮挡互不依赖}\\
x_t^i &= \begin{cases} M, & m^i = 1\\ x_0^i, & m^i = 0\end{cases} && \text{// } [L]\xrightarrow{\text{按 } m\in[L] \text{ 逐位替换为 } M} [L]\ \text{——约 } tL \text{ 个位置成为吸收态}
\end{aligned}$$

### Stage 2 · 双向主干一次预测全部遮挡位

$$\begin{aligned}
H &= \operatorname{Transformer}_{\text{bi}}\!\left(E[x_t] + P_{\text{pos}}\right) && \text{// 每层注意力 } [L, \bcancel{d}]\times[\bcancel{d}, L]\to[L, L],\ \text{输出 } H\in[L, d]\ \text{——无因果掩码，第 } i \text{ 行读全部 } L \text{ 列}\\
P_\theta &= \operatorname{softmax}\!\left(H W_o\right) && \text{// } [L, \bcancel{d}]\times[\bcancel{d}, V]\to[L, V]\xrightarrow{\text{沿 } V \text{ 维 softmax}} [L, V]\ \text{——一次前向给出全序列词表分布}
\end{aligned}$$

被遮挡位置与未遮挡位置共享同一次前向，未遮挡位置的上下文不是「前缀」，而是整条序列的其余部分[^src-llada]。

### Stage 3 · 只对遮挡位取 $1/t$ 加权交叉熵

$$\begin{aligned}
L_{\text{tok}}^{b,i} &= -\log p_\theta\!\left(x_0^{b,i} \mid x_{t_b}\right) && \text{// } [B, L, V]\xrightarrow{\text{沿 } V \text{ 维按 } x_0 \text{ 索引取负对数}} [B, L]\ \text{——逐位置交叉熵}\\
\mathcal{L}(\theta) &\approx \frac{1}{B}\sum_{b=1}^{B}\frac{1}{t_b}\sum_{i=1}^{L}\mathbf{1}[x_{t_b}^{b,i} = M]\,L_{\text{tok}}^{b,i} && \text{// } [B, L]\xrightarrow{\text{仅保留遮挡位并按 } 1/t_b \text{ 加权求和平均}} [\,]\ \text{——期望遮挡数 } t_b L \text{ 与 } 1/t_b \text{ 抵消量级}
\end{aligned}$$

每个 batch 中每条序列各抽一个 $t_b$，$t$ 上的期望由单样本蒙特卡洛估计承担，因此一步前向就能得到当步损失的梯度[^src-llada]。

### Stage 4 · 反演：从全掩码逐步揭示

$$\begin{aligned}
x_{t_K} &= [\,p_0,\ r_{t_K}\,],\quad r_{t_K} = M^{\times L_r} && \text{// } [L_p]\oplus[L_r]\to[L_p{+}L_r]\ \text{——prompt 原样保留，回复段从全遮挡起步}\\
\hat{r} &\sim p_\theta(\cdot \mid p_0, r_{t_k}) && \text{// } [L_r, V]\xrightarrow{\text{沿 } V \text{ 维逐位置采样}} [L_r]\ \text{——一次前向预测全部剩余遮挡位}\\
c^i &= \max_v p_\theta(r^i = v \mid p_0, r_{t_k}),\quad i\in\mathcal{M} && \text{// } [|\mathcal{M}|, V]\xrightarrow{\text{沿 } V \text{ 维取最大}} [|\mathcal{M}|]\ \text{——当前遮挡位上的预测置信度}\\
\mathcal{D} &= \operatorname{Top}_{u_k}(c),\quad u_k = \left(1 - t_{k-1}/t_k\right)|\mathcal{M}| && \text{// } [|\mathcal{M}|]\xrightarrow{\text{沿 } \mathcal{M} \text{ 维取 Top-}u_k} [u_k]\ \text{——本步揭示的 } u_k \text{ 个位置}\\
r_{t_{k-1}}^i &= \begin{cases} \hat{r}^i, & i \in \mathcal{D}\\ M, & i \in \mathcal{M}\setminus\mathcal{D}\\ r_{t_k}^i, & i \notin \mathcal{M}\end{cases} && \text{// } [L_r]\to[L_r]\ \text{——已揭示位保留，剩余掩码数约 } t_{k-1}L_r
\end{aligned}$$

揭示位置的选择策略有三种，差别只落在 $\mathcal{D}$ 上：

- **随机重掩码**：$\mathcal{D}$ 由 $\mathcal{M}$ 中均匀抽样得到。这是与反向过程的理论推导严格对应的选择，也是唯一在原理上没有额外假设的一种[^src-llada]。
- **低置信度重掩码**：即上式按 $c$ 取前 $u_k$ 位，先把模型最有把握的位置定下来，不确定的位置留到后续步、借助更多已揭示上下文再判。这一策略借自图像掩码生成的采样做法[^src-llada]。
- **半自回归重掩码**：把回复切成若干定长块，块间从左到右串行推进，块内仍用 Stage 4 的并行反演。

$$\begin{aligned}
\Omega_g &= \{\,i : (g-1)\ell < i \le g\ell\,\},\quad g = 1,\dots,G,\ \ L_r = G\ell && \text{// } [L_r]\xrightarrow{\text{按块长 } \ell \text{ 切分为 } G \text{ 块}} [G, \ell]\ \text{——块下标即从左到右的生成顺序}\\
r^{i} &= M,\ \ \forall i \in \textstyle\bigcup_{g' > g}\Omega_{g'} && \text{// } [L_r]\xrightarrow{\text{冻结后续块并仅解码当前块 } \Omega_g} [\ell]\ \text{——并行度由 } L_r \text{ 缩至 } \ell
\end{aligned}$$

采样步数 $K$ 与初始生成长度 $L_r$ 都是推理期超参数：$K$ 越少单次生成越快，能留给模型的迭代次数也越少，效率与样本质量因此相互牵制；$L_r$ 则因预训练与 SFT 都在变长数据上进行而不敏感[^src-llada]。配套的结束符 `|EOS|` 处理是：SFT 时把它当普通 token 参与训练、采样时剔除，回复长度交给模型自行终止，不必外部指定[^src-llada]。

这套前向结构在主干上有一处结构性代价：没有因果掩码就无法复用前缀键值缓存（KV cache），推理每一步都要对整条序列重算一次前向。LLaDA 因此放弃分组查询注意力、改用标准多头注意力并缩小前馈维，在相同参数量下承担这一差异[^src-llada]。

## 证据

作者在 8B 参数、2.3 万亿 token 的规模上报告了以下实证结果[^src-llada]：

1. **定位与主结论**：它是同量级的正面竞争，而非以更低开销逼近。在 $10^{20}$ 至 $10^{23}$ FLOPs 的算力扫描上，六项基准的整体趋势与同数据自建自回归基线持平，MMLU 与 GSM8K 上更强、PIQA 上更弱但差距随规模收窄；15 项零/少样本基准上超过 LLaMA2 7B、与 LLaMA3 8B 同档，数学与中文为相对强项[^src-llada]。
2. **真实涨点归因**：受控对照集中在 1B 规模下架构、数据与配置完全对齐的一对模型以及算力扫描曲线，「换生成式目标」这一改动被隔离得较干净，但遮挡比例分布、$1/t$ 权重与重掩码策略各自的贡献并未在主要消融中拆开；反转任务上的成绩则由作者归因于「对 token 不加位置方向的归纳偏置」，而非任何专门设计[^src-llada]。
3. **证据缺口与负结果**：后训练只做 SFT、未接强化学习对齐，指令模型多项指标小幅落后于 LLaMA3 8B Instruct；SFT 后多学科基准 MMLU 下降，作者归因于微调数据质量；与自回归基线的直接对比限于 $10^{23}$ FLOPs 以内，基线也未扩到 8B，因此「同规模同等算力下的定量胜负」在本文中尚未闭合[^src-llada]。

## 边界

论文自述的适用边界集中在算力与工程两侧：受计算资源限制，与自回归模型的同数据对照只做到 $10^{23}$ FLOPs 以内，且为把资源让给最大的 LLaDA，自回归基线没有扩到同等规模；没有为 LLaDA 设计专门的注意力机制或位置编码，也未做系统级架构优化；推理侧的引导机制探索仍属初步，模型对推理超参数存在敏感性；尚未进行强化学习对齐，而这对性能与人类意图对齐都是必要环节[^src-llada]。

## 相关页面

- [[source-llada|LLaDA]] — 本源摘要：记录 8B 规模的可扩展性证据与后训练口径。
- [[continuous-diffusion-language-model|连续扩散语言模型]] — 同槽位互斥：同为扩散式语言建模，本页走离散吸收态掩码，对照页走连续 embedding/simplex/latent 去噪。
- [[masked-generative-modeling|掩码生成建模]] — 上位范式：掩码生成是更宽的框架，本页把其遮挡比例从固定值推广到 $(0,1]$ 并配上似然上界目标。
- [[bert|BERT]] — 退化特例关系：固定 15% 遮挡、无反向采样子过程的 MLM 是本机制在单一噪音水平上的截断。

[^src-llada]: [[source-llada]]

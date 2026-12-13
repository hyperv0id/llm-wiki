---
title: "Direct Preference Optimization (DPO)"
type: technique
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

把语言模型对齐到人类偏好，原来的做法是两段拼接：先按成对偏好训一个独立的奖励模型，再让策略在强化学习循环里追这个奖励，同时用 KL 惩罚把它拴在初始模型附近。这条链上有三处开销彼此耦合——奖励模型要单独训、训练循环里要从当前策略采样并打分、更新还得靠价值网络估优势；而奖励模型本身只在初始模型附近的分布上可信，策略一旦走远，它给出的方向就不再可靠[^src-dpo]。DPO 换的是奖励的参数化：带 KL 惩罚的奖励最大化目标，其最优策略有闭式解，把这个解反解出来就得到「策略与参考策略的对数概率比」这一表达式，它是一个不需要额外网络的隐式奖励。再把隐式奖励代回 Bradley-Terry 偏好模型，那个无法枚举的归一化常数在两条候选相减时整体抵消，人类偏好的似然于是只依赖策略本身。剩下的就是一个二元交叉熵——拟合奖励模型这件事被改写成了拟合策略，训练中不再采样、不再需要强化学习循环[^src-dpo]。

## 问题定位

论文把近端策略优化（PPO）式基于人类反馈的强化学习（RLHF）的三段流程（监督微调 SFT、奖励建模、RL 优化）当作对照，指出两处结构性代价[^src-dpo]：

- **奖励模型的适用域有限**：用 $r_\phi$ 拟合偏好数据后，它只在 SFT 策略的采样分布附近准确。KL 惩罚的存在正是为了让策略不要跑到奖励模型失真的区域，但同时也就把可探索的范围压住了[^src-dpo]。
- **离散采样让目标不可微**：奖励定义在整条离散回答上，无法直接对参数求梯度，只能借助强化学习，于是要引入采样循环、价值网络与裁剪等一整套稳定性装置[^src-dpo]。
- **论文的判断**：这两处代价都不是必须的。偏好数据只需要奖励的差，而奖励的差可以被策略的对数概率比完全替代，因此奖励模型可以被消去而不是被训练得更好[^src-dpo]。

## 推导

### 推导 1 · 偏好模型只读奖励差

设潜在的真实奖励函数为 $r^*(x,y)$，给定前缀 $x$ 与两条候选回答 $y_1, y_2$，Bradley-Terry 模型把两条候选各打一个标量分，再让分数差进 Sigmoid 函数 $\sigma(\cdot)$，得到「$y_1$ 优于 $y_2$」的概率 $p^*(y_1 \succ y_2 \mid x)$。它对奖励的绝对值不敏感，只对差值敏感[^src-dpo]：

$$\begin{aligned}
p^*(y_1 \succ y_2 \mid x) &= \frac{\exp\big(r^*(x,y_1)\big)}{\exp\big(r^*(x,y_1)\big)+\exp\big(r^*(x,y_2)\big)} = \sigma\big(r^*(x,y_1)-r^*(x,y_2)\big) && \text{// } [1]\text{ 与 }[1]\to[1] \text{——两条候选各出一个标量分，相减后进 Sigmoid，与 } x \text{ 有关的加性项不可辨识}
\end{aligned}$$

这条「只看差」的性质是后面全部推导的支点：任何只与 $x$ 有关的项都可以在两条候选之间被减掉。

### 推导 2 · KL 正则目标的闭式最优解

设 $\mathcal{D}$ 为偏好数据集，$r(x,y)$ 为任意奖励函数（例如拟合出的 $r_\phi$ 或真实奖励 $r^*$），$\pi_\theta$ 为可训练策略，$\pi_{\text{ref}}$ 为固定的参考策略，$\mathcal{Y}$ 为所有可能回答序列组成的空间（其规模 $|\mathcal{Y}|$ 随序列长度呈指数增长）。待解的目标沿用 RLHF 的写法，即在期望奖励之外减去策略与参考策略的 KL 散度（逐位置比较两个策略在同一前缀下给出的分布，衡量新策略偏离参考策略多少），超参 $\beta > 0$ 控制允许偏离的幅度[^src-dpo]：

$$\max_{\pi_\theta}\ \mathbb{E}_{x\sim\mathcal{D},\,y\sim\pi_\theta(\cdot\mid x)}\big[r(x,y)\big]-\beta\,D_{\mathrm{KL}}\big(\pi_\theta(\cdot\mid x)\,\Vert\,\pi_{\text{ref}}(\cdot\mid x)\big)$$

对 $\pi_\theta$ 逐点求导并令其为零，得到闭式最优解 $\pi_r$——参考策略按奖励的指数重新加权，再由配分函数 $Z(x)$ 归一[^src-dpo]：

$$\begin{aligned}
\pi_r(y\mid x) &= \frac{1}{Z(x)}\,\pi_{\text{ref}}(y\mid x)\exp\!\Big(\frac{1}{\beta}r(x,y)\Big) && \text{// } [|\mathcal{Y}|]\to[|\mathcal{Y}|] \text{——对回答空间逐序列按 } \exp(r/\beta) \text{ 重新加权，}\beta \text{ 越大越贴参考策略}\\
Z(x) &= \sum_{y\in\mathcal{Y}}\pi_{\text{ref}}(y\mid x)\exp\!\Big(\frac{r(x,y)}{\beta}\Big) && \text{// } [|\mathcal{Y}|]\xrightarrow{\text{沿回答空间 } \mathcal{Y} \text{ 求和}} [1] \text{——每个 prompt 一个标量，但回答空间随长度呈指数级，无法枚举}
\end{aligned}$$

### 推导 3 · 反解奖励，把配分函数挪成加性项

把上式两边取对数再乘 $\beta$，奖励就被写成策略、参考策略与一个未知的归一化项[^src-dpo]：

$$r(x,y)=\beta\log\frac{\pi_r(y\mid x)}{\pi_{\text{ref}}(y\mid x)}+\beta\log Z(x)$$

右侧第一项是可以直接算的对数概率比，第二项仍不可算，但它只依赖 $x$、不依赖 $y$——恰好落在推导 1 可以减掉的那一类里。

### 推导 4 · 代入偏好模型，配分函数整体抵消

取 $r = r^*$ 并记对应的最优策略为 $\pi^* = \pi_{r^*}$，同时记成对偏好样本中更受偏好的回答为 $y_w$、不被偏好的回答为 $y_l$。把反解式代回 Bradley-Terry 的分数差，两个 $\beta\log Z(x)$ 逐字相同，相减为零[^src-dpo]：

$$\begin{aligned}
r^*(x,y_w)-r^*(x,y_l) &= \beta\log\frac{\pi^*(y_w\mid x)}{\pi_{\text{ref}}(y_w\mid x)}-\beta\log\frac{\pi^*(y_l\mid x)}{\pi_{\text{ref}}(y_l\mid x)}+\Big(\bcancel{\beta\log Z(x)}-\bcancel{\beta\log Z(x)}\Big) && \text{// } [1]\text{ 与 }[1]\to[1] \text{——两条候选各自反解后作差，只与 } x \text{ 有关的两项逐字相同}
\end{aligned}$$

于是最优策略与参考策略就足以写出人类偏好概率，奖励函数与配分函数都不再出现在式子里[^src-dpo]：

$$p^*(y_w \succ y_l \mid x)=\sigma\!\left(\beta\log\frac{\pi^*(y_w\mid x)}{\pi_{\text{ref}}(y_w\mid x)}-\beta\log\frac{\pi^*(y_l\mid x)}{\pi_{\text{ref}}(y_l\mid x)}\right)$$

### 推导 5 · 负对数似然即二元交叉熵

偏好概率只剩策略，就可以照奖励建模那套做法，直接把可训练策略 $\pi_\theta$ 代入并做最大似然。记隐式奖励 $\hat r_\theta(x,y)=\beta\log\dfrac{\pi_\theta(y\mid x)}{\pi_{\text{ref}}(y\mid x)}$，对从数据集抽样的三元组 $(x,y_w,y_l)\sim\mathcal{D}$，损失写成[^src-dpo]：

$$\mathcal{L}_{\text{DPO}}(\pi_\theta;\pi_{\text{ref}})=-\mathbb{E}_{(x,y_w,y_l)\sim\mathcal{D}}\Big[\log\sigma\big(\hat r_\theta(x,y_w)-\hat r_\theta(x,y_l)\big)\Big]$$

它就是一个把「对数概率比之差」当作 logit 的二元交叉熵：分母上的配分函数被抵消掉，所以策略网络同时承担语言模型与奖励模型两个角色——偏好损失一旦压下去，对应的最优策略也随之成立，不需要再单独拟合一个只输出标量的奖励头。

### 推导 6 · 论证不失一般性

隐式奖励 $\hat r_\theta(x,y)=\beta\log\frac{\pi_\theta(y\mid x)}{\pi_{\text{ref}}(y\mid x)}$ 省去了 $\beta\log Z(x)$，表面上相当于把配分函数强制固定为 $Z(x)=1$，让人担心它只能表达一小部分奖励函数；论文用一个定理（在温和假设下）证明这种参数化不缩小可表示的奖励类[^src-dpo]。证明把所有奖励函数按「只差一个仅依赖 $x$ 的偏移项」划成等价类：由推导 1 与推导 2 可知，同一等价类内的奖励诱导完全相同的偏好分布与完全相同的最优策略[^src-dpo]。因此对任意奖励 $r(x,y)$，只需取同一等价类中的特定代表 $r'(x,y)=r(x,y)-\beta\log Z(x)$，既不改变偏好分布和最优策略，又能由推导 3 精确写成 $\beta\log\frac{\pi_r(y\mid x)}{\pi_{\text{ref}}(y\mid x)}$ 的形式，从而落入 DPO 的参数化族内[^src-dpo]。

## 梯度剖析

对损失求梯度，链式法则只在 $\log\pi_\theta$ 两项上留下导数，$\log\pi_{\text{ref}}$ 是常数[^src-dpo]：

$$\nabla_\theta\mathcal{L}_{\text{DPO}}=-\beta\,\mathbb{E}_{(x,y_w,y_l)\sim\mathcal{D}}\Big[\underbrace{\sigma\big(\hat r_\theta(x,y_l)-\hat r_\theta(x,y_w)\big)}_{\text{排错程度}}\big(\nabla_\theta\log\pi_\theta(y_w\mid x)-\nabla_\theta\log\pi_\theta(y_l\mid x)\big)\Big]$$

梯度下降沿 $-\nabla_\theta\mathcal{L}_{\text{DPO}}$ 更新（抵消式前负号），方向项把被偏好回答 $y_w$ 的对数概率抬高、把不被偏好回答 $y_l$ 的压低，这一项与「在好回答上做监督、在坏回答上做反监督」相同；DPO 的关键差别全部落在前面那个标量权重上。权重的输入是 $\hat r_\theta(x,y_l)-\hat r_\theta(x,y_w)$，直接度量隐式奖励把两条候选排反了多少[^src-dpo]：

- **已经排对且差距明显**：当 $\hat r_\theta(x,y_w)\gg\hat r_\theta(x,y_l)$ 时，括号内的差值为较大的负数，$\sigma(\cdot)$ 趋近 $0$，样本几乎不再推动参数。训练因此自动降低已学会样本的梯度权重，不需要额外的采样筛选或课程设计。
- **打平或排错**：当两条候选差距接近 $0$ 时，$\sigma(0)=0.5$；一旦隐式奖励把顺序给反（$\hat r_\theta(x,y_l)>\hat r_\theta(x,y_w)$），括号内差值为正，$\sigma(\cdot)$ 超过 $0.5$ 并随错排程度趋近 $1$，以更大权重纠正这一对候选。
- **权重被 $\beta$ 同时缩放两次**：把 $\hat r_\theta$ 展开后可以看到，$\beta$ 既乘在 $\sigma(\cdot)$ 内部的对数概率比之差上（同时决定贴近参考策略的强度与权重曲线的陡缓），又作为整体系数乘在梯度最外层缩放步长，这两个作用无法分开调。

去掉这个权重后，梯度只剩抬升与压低两项，形状与论文实验中的 Unlikelihood 基线一致；论文报告这种不加权的朴素版本会让模型退化，因此该权重不是实现细节而是方法成立的条件[^src-dpo]。

## 分阶段计算流程

> **维度符号**：$B$ 偏好对数量；$T$ 候选回答段的 token 长度（将前缀 $x$ 与回答拼接做一次前向后，截取回答对应的 $T$ 个预测位置 logits，批内按最大回答长度补齐并掩码）；$V$ 词表大小。$\pi_{\text{ref}}$ 只在前向出现且参数冻结，反向不经过它。

### Stage 1 · 两条候选各压成一个对数概率

记 $f_\theta$ 与 $f_{\text{ref}}$ 分别为策略 $\pi_\theta$ 与参考策略 $\pi_{\text{ref}}$ 输出词表 logits 的前向函数。教师强制（teacher forcing，把真实 token 直接当作每个位置的输入，因此整条候选可以一次并行前向而不必逐 token 解码）拿到回答段每个位置的 logits，沿词表取出真实 token 的分量再沿时间求和，得到该候选的对数概率；其中 $z_{\text{ref}}^w = f_{\text{ref}}(x \Vert y_w)_{\text{resp}}$ 由冻结的参考策略同法前向得到，不被偏好候选 $y_l$ 走完全相同的计算得到 $\ell_\theta^l$ 与 $\ell_{\text{ref}}^l$（实际实现通常把 $y_w$ 与 $y_l$ 沿批量维拼成 $2B$ 一次前向）[^src-dpo]：

$$\begin{aligned}
z_\theta^{w} &= f_\theta\big(x \Vert y_w\big)_{\text{resp}} && \text{// } [B, T, V] \text{——前缀 } x \text{ 与回答共享同一次前向，截取回答对应的 } T \text{ 个位置 logits}\\
\ell_\theta^{w} &= \sum_{t=1}^{T}\log\operatorname{Softmax}\big(z_\theta^{w}\big)_{t}\big[\,y_{w,t}\,\big] && \text{// } [B, T, \bcancel{V}]\xrightarrow{\text{沿 } V \text{ 维按真实 token 取分量}} [B, T]\xrightarrow{\text{沿 } T \text{ 维求和}} [B] \text{——整条候选压成一个标量}\\
\ell_{\text{ref}}^{w} &= \sum_{t=1}^{T}\log\operatorname{Softmax}\big(z_{\text{ref}}^{w}\big)_{t}\big[\,y_{w,t}\,\big] && \text{// } [B, T, \bcancel{V}]\xrightarrow{\text{同上沿 } V \text{ 取分量并沿 } T \text{ 求和}} [B] \text{——用冻结的 } \pi_{\text{ref}} \text{ 前向，无反向梯度}
\end{aligned}$$

### Stage 2 · 相减得到隐式奖励与成对间距

将 Stage 1 算出的当前策略与参考策略对数概率向量相减再乘 $\beta$，得到批内隐式奖励向量（简记为 $\hat r_\theta^w, \hat r_\theta^l$）；同一 prompt 下两条候选的隐式奖励再作差。推导 4 里被抵消的那一项只与 $x$ 有关，在整条计算路径上根本不需要出现[^src-dpo]：

$$\begin{aligned}
\hat r_\theta^{w} &= \beta\big(\ell_\theta^{w}-\ell_{\text{ref}}^{w}\big) && \text{// } [B]-[B]\to[B] \text{——对数概率比的标量形式，}\beta \text{ 只是一次缩放}\\
s &= \hat r_\theta^{w}-\hat r_\theta^{l} && \text{// } [B]\text{ 与 }[B]\to[B] \text{——同一 prompt 的两条候选作差，只依赖 } x \text{ 的项在此抵消}
\end{aligned}$$

### Stage 3 · 过 Sigmoid 取负对数并沿批量归约

$$\begin{aligned}
\mathcal{L} &= -\frac{1}{B}\sum_{i=1}^{B}\log\sigma\big(s_i\big) && \text{// } [B]\xrightarrow{\sigma \text{ 后逐元素取负对数再沿 } B \text{ 维取均值}} [1] \text{——单个标量损失，反向只穿过策略分支}
\end{aligned}$$

## 与 PPO 式 RLHF 的槽位对照

| 槽位 | PPO 式 RLHF | DPO |
|---|---|---|
| 奖励从哪来 | 单独训一个标量头 $r_\phi$，再交给 RL 优化 | 由策略与参考策略的对数概率比直接读出 |
| 训练中是否采样 | 每轮从当前策略采样并用奖励模型打分 | 不采样，只用静态偏好对 |
| 需要几张网络 | 策略、参考、奖励、价值 | 策略、参考 |
| 目标函数 | 策略重要性比的裁剪替代目标，另加 KL 惩罚项 | 二元交叉熵 |

## 证据

1. **定位与主结论**：在可控情感生成上，DPO 的奖励-KL 前沿优于 PPO，也优于能直接读到真实奖励的 PPO 变体；TL;DR 摘要的 GPT-4 胜率在贪心采样下约 61%，高于 PPO 的 57%，Anthropic HH 单轮对话中它是唯一超过数据集内被偏好回答的轻量方法[^src-dpo]。
2. **真实涨点归因**：收益来自路线替换而非某个模块——同一目标下不需要奖励模型、价值网络与训练中采样；论文给出的关键消融是梯度里的自适应权重，拿掉后朴素版退化，说明「按排错程度缩放步长」是方法成立的条件[^src-dpo]。
3. **证据缺口与负结果**：模型规模只到 6B；对话任务上外来的 PPO 检查点在作者尝试的各 prompt 与温度下都没能超过基座，该任务缺同源 PPO 对照；分布外泛化只用 CNN/DailyMail 一组新闻摘要做初步检验，且该实验里 DPO 未使用 PPO 额外可用的无标注 prompt[^src-dpo]。

## 论文自述边界

- 分布外泛化只有初步证据，与显式奖励模型的对照需要更完整的研究[^src-dpo]。
- 奖励过优化在直接偏好优化下的表现形态尚不清楚，训练后期的轻微回落是否属于此列没有结论[^src-dpo]。
- 实验止于 6B 参数，更大规模未验证；论文把扩展到更大模型列为待办[^src-dpo]。
- 评测主要依赖 GPT-4 的胜率判断，而该判断对 prompt 措辞敏感；作者用人评校验过一致性，但自动评测口径本身仍待研究[^src-dpo]。

## 相关页面

- [[source-dpo|DPO 源摘要]] — 同构展开：那一页给结论与证据，本页给推导与张量流。
- [[kl-regularized-policy-optimization|KL 约束策略优化]] — 同槽位同构：本页推导 2 的闭式解与该页的指数加权解是同一族，差别在指数里放的是 $r/\beta$ 而非 $\beta\hat A$，DPO 的增量是把该解反解成损失。
- [[dapo]] — 同槽位互斥：DAPO 把 KL 惩罚整项删去、交给裁剪区间约束策略漂移，DPO 则把 KL 项留在目标里当作消去奖励模型的桥梁。
- [[on-policy-vs-off-policy|On-policy 与 Off-policy]] — 所属问题类：DPO 只用静态偏好对更新，属 off-policy 一侧，与严格 on-policy 的采样训练形成对照。
- [[source-sea|SEA]] — 同构：SEA 把同一闭式解取负对数当作能量做推理时采样，DPO 把它写成训练时的分类损失；同一目标，一个改 logits，一个改参数。

> 出版：NeurIPS 2023；arXiv:2305.18290v3（2024-07-29）；Rafael Rafailov、Archit Sharma、Eric Mitchell、Stefano Ermon、Christopher D. Manning、Chelsea Finn（Stanford University / CZ Biohub）。

[^src-dpo]: [[source-dpo]]

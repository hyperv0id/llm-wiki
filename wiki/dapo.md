---
title: "DAPO"
type: technique
tags:
  - reinforcement-learning
  - policy-optimization
  - grpo
  - rlvr
  - long-chain-of-thought
  - clipping
created: 2026-12-13
last_updated: 2026-12-13
source_count: 2
confidence: medium
status: active
---

# DAPO

用 GRPO 在长思维链任务上做可验证奖励训练，会很快停在一个低精度平台上：策略熵随训练推进快速下降、同组回答趋于雷同，越来越多的题目又因组内全对或全错而不再产生梯度。DAPO 的判断是，这些停滞来自几处可以被单独拆开处理的口径问题——裁剪区间、批内准入、损失归约与超长惩罚——而不是策略更新公式本身表达力不足。论文把四处分别改成非对称裁剪、按正确率拒收并回填采样、token 级平均与随长度递增的软惩罚，并在删去 KL 惩罚项后训练 Qwen2.5-32B。结果是在 AIME 2024 上取到五十点，高于 DeepSeek-R1-Zero-Qwen-32B 的四十七点，梯度更新步数约为后者一半[^src-dapo]。

## 四处失效

- **熵塌缩**：上下界同一个 $\varepsilon$ 时，裁剪对低概率 token 是紧的、对高概率 token 几乎不设限——把已经常出现的 token 再推高很容易，把罕见 token 抬起来很难，探索空间因此被单侧压窄[^src-dapo]。
- **零梯度组**：一个 prompt 的 $G$ 条回答若全对或全错，组内奖励无差，中心化后优势恒为零，这道题目对梯度零贡献；随训练推进全对组占比上升，每批有效题目数下降，梯度方差抬高[^src-dapo]。
- **样本级长度偏置**：先按 token 平均再按样本平均，使长回答里每个 token 的权重被长度摊薄。后果是双向的：长回答中的推理模式学不充分，长回答中的重复与乱码也罚不动，熵与生成长度因此同时过快上涨[^src-dapo]。
- **截断奖励噪声**：超过生成长度上限的回答默认统一扣分，一条推理成立但写得长的回答与一条推理错误的回答落到同一档奖励，模型难以从奖励里分辨推理质量[^src-dapo]。

## 目标函数

DAPO（Decoupled Clip and Dynamic sAmpling Policy Optimization）沿用 GRPO 的组相对优势与裁剪替代目标，改动集中在四个槽位[^src-dapo]。设 $(q,a)\sim\mathcal{D}$ 为题目与标准答案对，从旧策略 $\pi_{\theta_{\text{old}}}$ 为每题采样 $G$ 条回答 $\{o_i\}_{i=1}^{G}$（各条长度为 $|o_i|$，抽出的最终答案为 $\hat{y}_i$），当前策略 $\pi_\theta$ 的 token 级重要性比为 $r_{i,t}(\theta)$、组相对优势为 $\hat{A}_{i,t}$（均见下节），$\varepsilon_{\text{low}}$ 与 $\varepsilon_{\text{high}}$ 为裁剪下界与上界，$n_{+}(q)=\sum_{i=1}^{G}\mathbb{1}[\hat{y}_i=a]$ 为组内答对数（$\mathbb{1}[\cdot]$ 为指示函数），目标函数写作[^src-dapo]：

$$J_{\text{DAPO}}(\theta)=\mathbb{E}_{(q,a)\sim\mathcal{D},\ \{o_i\}_{i=1}^{G}\sim\pi_{\theta_{\text{old}}}(\cdot\mid q)}\left[\frac{1}{\sum_{i=1}^{G}|o_i|}\sum_{i=1}^{G}\sum_{t=1}^{|o_i|}\min\!\left(r_{i,t}(\theta)\hat{A}_{i,t},\ \operatorname{clip}\!\left(r_{i,t}(\theta),\,1-\varepsilon_{\text{low}},\,1+\varepsilon_{\text{high}}\right)\hat{A}_{i,t}\right)\right]$$

$$\text{s.t.}\quad 0<n_{+}(q)<G,\qquad n_{+}(q)=\sum_{i=1}^{G}\mathbb{1}\left[\hat{y}_i=a\right]$$

| 槽位 | 朴素 GRPO | DAPO |
|---|---|---|
| 策略漂移约束 | 显式 KL 惩罚项 $-\beta D_{\mathrm{KL}}(\pi_\theta \Vert \pi_{\text{ref}})$ | 删去，交由裁剪区间单独约束 |
| 重要性比裁剪 | 对称区间 $[1-\varepsilon,\,1+\varepsilon]$ | 非对称 $[1-\varepsilon_{\text{low}},\,1+\varepsilon_{\text{high}}]$ |
| 损失归约 | $\frac{1}{G}\sum_{i}\frac{1}{\lvert o_i\rvert}\sum_{t}$（每条回答等权） | $\frac{1}{\sum_{i}\lvert o_i\rvert}\sum_{i}\sum_{t}$（每个 token 等权） |
| 批内准入 | 采到的题目全部进入更新 | 拒收 $n_{+}(q)=0$ 或 $n_{+}(q)=G$ 的题目并回填 |

删去 KL 项（系数 $\beta$ 与参考策略 $\pi_{\text{ref}}$）而非调小 $\beta$ 的理由是场景变了：RLHF 阶段要让行为不偏离初始模型，而长思维链训练本就要让策略显著离开初始分布，此时该约束没有必要[^src-dapo]。这条槽位上的反面是 [[direct-preference-optimization|DPO]]：它把 KL 项留在目标里，而且正是靠这一项才把奖励模型消去——同一槽位，一边删去约束换取探索空间，一边保留约束换取免训练奖励模型[^src-dpo]。

## 分阶段计算流程

> **维度符号**：$q,a,G,|o_i|,\hat{y}_i,\pi_\theta,\pi_{\theta_{\text{old}}},\varepsilon_{\text{low}},\varepsilon_{\text{high}}$ 沿用上节定义（实验中 $G=16$，每轮开始从 $\pi_\theta$ 同步一次 $\pi_{\theta_{\text{old}}}$）；$B$ 每个采样轮次的 prompt 批量（$512$）；$N$ 筛后保留并回填到的有效 prompt 数；$L_{\max}$ 长度阈值（$16384$）；$L_{\text{cache}}$ 软惩罚缓坡长度（$4096$）；生成硬上限为 $20480$；$R=[R_1,\dots,R_G]^{\top}\in\mathbb{R}^G$ 为组内总奖励向量；$\mathbf{I}$ 与 $\mathbf{1}$ 分别为 $G\times G$ 单位阵与 $G$ 维全 $1$ 向量。

### Stage 1 · 采样一组回答，把奖励拆成正确性与长度两条支路

每个 prompt 只采一组 $G$ 条回答，正确性由规则判等给出，长度项在同一阶段并入。两条支路相加之后才做组内标准化，因此长度惩罚会改变组内相对高低，而不只是给全体扣一个常数[^src-dapo]。

$$\begin{aligned}
\{o_i\}_{i=1}^{G} &\sim \pi_{\theta_{\text{old}}}(\cdot\mid q) && \text{// } [1]\xrightarrow{\text{按同一 prompt 采 } G \text{ 次}} [G,\ |o_i|]\ \text{——变长输出，不补齐}\\
R_i^{\text{acc}} &= 2\,\mathbb{1}\left[\hat{y}_i=a\right]-1 && \text{// } [G,|o_i|]\xrightarrow{\text{沿 } |o_i| \text{ 维抽答案判等}} [G]\ \text{——正确记 } +1\text{、错误记 } -1\\
R_i^{\text{len}} &= \operatorname{clip}\!\left(\frac{(L_{\max}-L_{\text{cache}})-|o_i|}{L_{\text{cache}}},\ -1,\ 0\right) && \text{// } [G]\xrightarrow{\text{按 } |o_i| \text{ 分三段取值}} [G]\ \text{——缓坡段线性加深，越过 } L_{\max} \text{ 后恒为 } -1\\
R_i &= R_i^{\text{acc}}+R_i^{\text{len}} && \text{// } [G]+[G]\to[G]\ \text{——长度项并入奖励后再标准化}
\end{aligned}$$

上式第三行与论文的三段式分段函数等价：$|o_i|\le L_{\max}-L_{\text{cache}}$ 取 $0$，其后按剩余长度线性下降到 $-1$，再长则截在 $-1$[^src-dapo]。论文先试的做法是过滤而非塑形——直接把截断样本的损失屏蔽，不让它参与更新；软惩罚是第二步，两者在消融里分列两行[^src-dapo]。

### Stage 2 · 拒收零方差组

组内标准化把奖励的公共部分全部消掉，因此只要一组回答的奖励彼此相同，优势就恒为零，这道题目在更新里等同于不存在[^src-dapo]。训练越往后，全对的题目越多，此类空转题目在 batch 里的占比越高，所以 DAPO 在采样阶段就按正确率拒收，并用继续采样回填到固定批次大小 $N$。判定按正确率而非奖励方差给出：当组内回答都落在长度自由区内时，正确率全 $0$ 或全 $G$ 恰好对应奖励方差为零[^src-dapo]。

$$\begin{aligned}
n_{+}(q) &= \sum_{i=1}^{G}\mathbb{1}\left[\hat{y}_i=a\right] && \text{// } [G]\xrightarrow{\text{沿 } G \text{ 维计正例}} [1]\ \text{——单个 prompt 输出一个正例计数}\\
\mathcal{B} &= \left\{\,q : 0<n_{+}(q)<G\,\right\} && \text{// } [B]\xrightarrow{\text{按 } 0<n_{+}(q)<G \text{ 筛除全对与全错并回填}} [N]\ \text{——不足 } N \text{ 时继续采样补齐}
\end{aligned}$$

代价是每批生成量变大。论文的判断是这不必然拖慢训练：在同步且生成阶段未流水线化的系统里，单步生成耗时由长尾样本主导，多采的短样本不占关键路径，而回填带来的梯度质量让收敛所需步数下降[^src-dapo]。

### Stage 3 · 组相对优势与非对称裁剪

同一回答的所有 token 共用一个标量优势，不需要额外的价值网络（critic）。裁剪这一侧的关键是上下界不再共用 $\varepsilon$：取 $\varepsilon=0.2$ 时，旧概率 $0.01$ 的 token 最多涨到 $0.012$，旧概率 $0.9$ 的 token 上限为 $1.08$、越过 $1$ 后等于不设约束，天花板实际只卡住了低概率的探索 token；论文测得被上裁剪的 token 平均概率低于 $0.2$，与该判断一致[^src-dapo]。因此只抬 $\varepsilon_{\text{high}}$（实验取 $0.28$），$\varepsilon_{\text{low}}$ 保持 $0.2$：抬下界会把低概率 token 压向零，缩小采样空间[^src-dapo]。下式中 $\tilde{A}$ 为中心化奖励向量，$g_{i,t}$ 为裁剪后的每 token 替代目标项：

$$\begin{aligned}
\tilde{A} &= \left(\mathbf{I}-\tfrac{1}{G}\mathbf{1}\mathbf{1}^{\top}\right)R && \text{// } [G,\bcancel{G}]\times[\bcancel{G}]\to[G]\ \text{——中心化矩阵消去奖励中的公共常数，只留组内相对高低}\\
\hat{A}_{i,t} &= \tilde{A}_i\big/\operatorname{std}_j\left(\{R_j\}_{j=1}^{G}\right) && \text{// } [G]\xrightarrow{\text{除标准差并沿 } |o_i| \text{ 维广播}} [G,|o_i|]\ \text{——同一回答的全部 token 共用这一标量，无价值网络}\\
r_{i,t}(\theta) &= \frac{\pi_{\theta}(o_{i,t}\mid q,o_{i,<t})}{\pi_{\theta_{\text{old}}}(o_{i,t}\mid q,o_{i,<t})} && \text{// } [G,|o_i|]\xrightarrow{\text{逐 token 同位置相除}} [G,|o_i|]\ \text{——新旧策略同位置概率比，形状不变}\\
g_{i,t} &= \min\!\left(r_{i,t}(\theta)\hat{A}_{i,t},\ \operatorname{clip}\left(r_{i,t}(\theta),1-\varepsilon_{\text{low}},1+\varepsilon_{\text{high}}\right)\hat{A}_{i,t}\right) && \text{// } [G,|o_i|]\xrightarrow{\text{逐元素裁剪后取小}} [G,|o_i|]\ \text{——上界放宽、下界不动}
\end{aligned}$$

### Stage 4 · token 级归约

GRPO 的归约让每条回答等权，长回答内每个 token 分到的权重约按 $1/|o_i|$ 衰减；改成除以全组 token 总数后，每个 token 等权，长回答凭长度占比获得更大的梯度份额，长回答里的重复与乱码也就罚得动了[^src-dapo]。这一项在消融里只值一点精度，论文自己把它的作用定位在训练稳定性与更平缓的长度增长上[^src-dapo]。将单题组内的每 token 项 $g_{i,t}$ 汇总取负，即得最小化的单题组损失 $\mathcal{L}_{\text{DAPO}}$（对应最大化 $J_{\text{DAPO}}(\theta)$）[^src-dapo]：

$$\begin{aligned}
\mathcal{L}_{\text{DAPO}} &= -\frac{1}{\sum_{i=1}^{G}|o_i|}\sum_{i=1}^{G}\sum_{t=1}^{|o_i|}g_{i,t} && \text{// } [G,|o_i|]\xrightarrow{\text{沿 } G \text{ 与 } |o_i| \text{ 维求和并除以总 token 数}} [1]\ \text{——每 token 等权，长回答按长度占比分得更多梯度}
\end{aligned}$$

## 证据

1. **定位与主结论**：在 Qwen2.5-32B 基座上，AIME 2024 的 avg@32（同一评测集重复采样 $32$ 次取均值）从近似零提到 $50$，高于 DeepSeek-R1-Zero-Qwen-32B 报告的 $47$，梯度更新步数约为其一半；同一基座上朴素 GRPO 只到 $30$[^src-dapo]。
2. **真实涨点归因**：按序叠加的消融里两跳最大的是过滤截断样本（$30\to36$）与拒收零方差组（$42\to50$），抬高裁剪上界只加 $2$ 点、token 级损失只加 $1$ 点；涨点主要来自把无梯度与带噪奖励的数据剔除，而非仅靠放宽裁剪换回的熵回升[^src-dapo]。
3. **证据缺口与负结果**：只在单一基座与单一竞赛数学任务上验证，没有第二基座或第二任务族的复现；四项改动以固定顺序累加，缺单项独立消融与顺序置换，交互效应无法排除；拒收采样的效率论证依赖同步且未流水线化的生成阶段[^src-dapo]。

## 论文自述边界

- 实验限于数学任务，作者称做法可迁移到其他任务，但只验证了数学[^src-dapo]。
- 删去 KL 项的前提是长思维链训练中策略分布本就会显著偏离初始模型，作者据此判定该约束在此场景没有必要[^src-dapo]。
- 数据集把答案统一变换成整数（如 $a+c\sqrt{b}$ 改写成 $a+b+c$），以便用规则判等给出奖励信号[^src-dapo]。
- 作者报告训练集奖励与验证集精度几乎不相关（对训练集过拟合），生成长度也不总是单调上升，两者需配合判读[^src-dapo]。

## 相关页面

- [[source-dapo]] — 论文源摘要：四项改动的问题定位与按序叠加的消融链。
- [[kl-regularized-policy-optimization|KL 约束策略优化]] — 同槽位互斥：DAPO 把 KL 惩罚项从目标里整项删去，让拆开的裁剪区间单独承担约束策略漂移的职责。
- [[flow-grpo|Flow-GRPO]] — 同构迁移：同一套组相对优势加裁剪的目标被搬到流匹配的采样轨迹上，并保留 KL 项与对称裁剪。
- [[grpo-for-forecasting|GRPO for Forecasting]] — 同构迁移：共享组相对优势与冻结参考策略的 KL 项，奖励换成回归误差，长度项以长度失配惩罚出现而非软坡。
- [[on-policy-vs-off-policy|On-policy 与 Off-policy]] — 所属问题类：采样全部来自当前旧策略，重要性比只用于吸收同一批数据上的多次内层更新。
- [[direct-preference-optimization|DPO]] — 同槽位互斥：KL 项保留并用作消去奖励模型的桥梁，与 DAPO 删项改裁剪的取舍相反。

> 出版：arXiv:2503.14476v2（2025-05-20，Preprint）；ByteDance Seed、清华大学智能产业研究院（AIR）、香港大学、SIA-Lab of Tsinghua AIR and ByteDance Seed。

[^src-dapo]: [[source-dapo]]
[^src-dpo]: [[source-dpo]]

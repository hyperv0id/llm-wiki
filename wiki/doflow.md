---
title: "DoFlow"
type: entity
tags:
  - time-series
  - causal-inference
  - continuous-normalizing-flow
  - flow-matching
  - counterfactual
  - interventional
  - generative-model
  - anomaly-detection
  - iclr
created: 2026-06-08
last_updated: 2026-12-14
source_count: 2
confidence: medium
status: active
---

# DoFlow

多数多变量时序预测模型停留在观测层面：它们从历史序列里学习相关模式并向外推演，却无法回答「若按计划改变某些变量，未来分布如何变化」的干预问题，也无法回答「若当初改施另一种操作，已发生的那条特定轨迹原本会如何演化」的反事实问题[^src-doflow]。DoFlow 的思路是把[[continuous-normalizing-flow|连续归一化流]]（CNF）直接架在已知的因果有向无环图（DAG）上：每个节点各自配备一个与普通时序步解耦的连续常微分方程流，以循环网络压缩后的自身及父节点历史为条件，并用免仿真的[[flow-matching|条件流匹配]]（CFM）直线路径完成训练[^src-doflow]。由于连续流天然可逆且自带显式密度变换公式，同一套模型既能按拓扑序生成观测与干预概率预测，也能先将事实轨迹前向编码至外生隐空间、替换干预条件后再反向解码出反事实轨迹，同时输出可用于异常预警的轨迹对数似然[^src-doflow]。

## 问题定位

在拓扑排序后的 $K$ 节点因果 DAG 上，设节点 $i\in\{1,\dots,K\}$ 在时刻 $t$ 的标量观测为 $X_{i,t}\in\mathbb{R}$，结构因果模型（SCM）写作[^src-doflow]：

$$X_{i,t} := f_i\!\left(X_{i,t^-},\, X_{\mathrm{pa}(i),t^-},\, U_{i,t}\right)$$

其中 $X_{i,t^-}$ 与 $X_{\mathrm{pa}(i),t^-}$ 分别为节点 $i$ 及其因果父节点集 $\mathrm{pa}(i)$ 在 $t$ 之前的全部历史，$U_{i,t}$ 为跨节点与跨时间相互独立的外生噪声；模型假定全部因果影响至少滞后一个时间步（无同时间步瞬时因果效应）[^src-doflow]。每条序列划分为观测上下文窗 $\{X_1,\dots,X_\tau\}$（永不干预）与预测窗 $\{X_{\tau+1},\dots,X_T\}$，干预调度 $I\subseteq[K]\times\{\tau+1,\dots,T\}$ 指定对 $(i,t)\in I$ 施加 $\operatorname{do}(X_{i,t}:=\gamma_{i,t})$[^src-doflow]。DoFlow 在同一参数化下统一三类查询[^src-doflow]：

| 预测模式 | 条件与外生隐变量来源 | 查询分布 | 输出形态 |
|---|---|---|---|
| 观测预测 | $I=\emptyset$，全节点独立采样 $z_{i,t}\sim\mathcal{N}(0,1)$ | $p(X_{\tau+1:T}\mid x_{1:\tau})$ | 概率分布轨迹 |
| 干预预测 | $(i,t)\in I$ 固定为 $\gamma_{i,t}$，其余节点采样 $\mathcal{N}(0,1)$ | $p(X_{\tau+1:T}\mid x_{1:\tau},\operatorname{do}(X_I:=\gamma_I))$ | 干预下概率分布轨迹 |
| 反事实预测 | 事实未来 $x^F_{\tau+1:T}$ 前向编码得 $z_{i,t}^F$ 后固定复用 | $p(X_{\tau+1:T}^{\mathrm{CF}}\mid x_{1:\tau},x^F_{\tau+1:T},\operatorname{do}(X_I:=\gamma_I))$ | 单条确定性轨迹 |

## 机制拆解

剥离论文封装，DoFlow 的前向与反向计算由五类标准算子组成：**逐节点循环历史编码器（LSTM 或 GRU） + 自身与父节点隐藏状态拼接 + 逐节点浅层 [[neural-ordinary-differential-equation|Neural ODE]] 速度场网络 + 直线插值 CFM 回归损失 + 拓扑序自回归滚动与轨迹散度积分**[^src-doflow]。其结构特征落在两条设计约束上：

- **流演化时间与序列时间解耦、节点级独立参数化**：离散序列步 $t\in\{\tau+1,\dots,T\}$ 内嵌入一段独立连续 ODE 时间 $s\in[0,1]$，其中 $s=0$ 对应数据分布、$s=1$ 对应标准正态分布 $\mathcal{N}(0,1)$；每个节点 $i$ 训练独立的速度场网络 $v_i$，同一节点的速度场跨时间步 $t$ 共享参数，通过条件隐藏状态 $H_{i,t-1}$ 随历史推进而动态调制[^src-doflow]。
- **训练期真值递推与推理期双轨分离**：训练时使用真实观测逐步递推隐藏状态（teacher forcing）以稳定流匹配回归；观测与干预推理时则用预测值或干预值自回归更新状态 $\hat{H}_{i,t}$ 使干预沿图向后代传递；反事实推理严格区分「用于前向溯因的事实隐藏态 $H_{i,t}^F$」与「用于反向生成的反事实隐藏态 $\hat{H}_{i,t}^{\mathrm{CF}}$」，确保干预改写只作用在解码端而保留外生噪声编码不变[^src-doflow]。

```mermaid
flowchart LR
  Hist["观测上下文与父历史"] --> RNN["逐节点 RNN + 父子拼接"]
  Factual["事实未来轨迹"] --> RNN
  Factual -->|"编码初值"| Enc["前向 ODE 编码 (s: 0 → 1)"]
  RNN -->|"事实隐藏态"| Enc
  Noise["采样标准正态噪声"] --> Dec["拓扑序反向 ODE 解码 (s: 1 → 0)"]
  Enc -->|"溯因潜变量"| CFDec["反事实反向 ODE 解码 (s: 1 → 0)"]
  RNN -->|"预测/干预自回归态"| Dec
  RNN -->|"反事实自回归态"| CFDec
  Intv["干预调度（固定目标节点取值）"] --> Dec
  Intv --> CFDec
  Dec --> Forecast["观测/干预预测轨迹"]
  Dec -.->|"步输出自回归更新"| RNN
  Dec --> Lik["轨迹散度积分 → 对数似然异常评分"]
  CFDec --> CFOut["反事实确定性轨迹"]
  CFDec -.->|"反事实步输出自回归更新"| RNN
```

## 数据流与维度

> **维度符号**：$K$ 拓扑排序后的因果 DAG 节点数；$\tau$ 上下文长度，$T$ 序列总长（预测步数 $T-\tau$）；$p_i=|\mathrm{pa}(i)|$ 节点 $i$ 的因果父节点数；$d_h$ 单节点循环网络隐藏维；$s\in[0,1]$ 连续 ODE 时间。下文略去批大小轴，按原文标量定义将单节点取值记作 $[1]$、父节点隐藏态按列表拼接展开写作 $[(1+p_i)d_h]$ 作为张量维数记号[^src-doflow]。

### Stage 1 · 逐节点历史编码与父子状态拼接

无论训练或推理初始化上下文 $t=1,\dots,\tau$，各节点均由循环网络递推单节点状态，并在步 $t$ 前聚合自身及全部因果父节点的滞后隐藏态[^src-doflow]：

$$\begin{aligned}
h_{i,t} &= \operatorname{RNN}\!\left(x_{i,t},\, h_{i,t-1}\right) && \text{// } [1]\oplus[d_h]\xrightarrow{\text{沿序列步 } t \text{ 递推}} [d_h]\ \text{——节点 } i \text{ 截至步 } t \text{ 的压缩历史状态} \\
h_{\mathrm{pa}(i),t-1} &= \{h_{j,t-1} : j\in\mathrm{pa}(i)\} && \text{// } [K, d_h]\xrightarrow{\text{按固定父集 } \mathrm{pa}(i) \text{ 索引并展平}} [p_i d_h]\ \text{——汇聚并展平节点 } i \text{ 全部父节点滞后状态} \\
H_{i,t-1} &= \operatorname{concat}\!\left(h_{i,t-1},\, h_{\mathrm{pa}(i),t-1}\right) && \text{// } [d_h]\oplus[p_i d_h]\to[(1{+}p_i)d_h]\ \text{——构成步 } t \text{ 速度场的局部因果条件}
\end{aligned}$$

### Stage 2 · 直线插值条件流匹配训练

训练阶段对预测窗 $t\in\{\tau+1,\dots,T\}$ 全程以真实观测更新得到的 $H_{i,t-1}$ 为条件，无须调用 ODE 求解器，直接沿连接数据与正态噪声的直线路径回归各节点速度场 $v_i$[^src-doflow]：

$$\begin{aligned}
s &\sim \mathcal{U}[0,1],\quad z\sim\mathcal{N}(0,1) && \text{// } \mathcal{U}[0,1],\,\mathcal{N}(0,1)\xrightarrow{\text{对每个 } (i,t) \text{ 独立采样}} [1],\ [1]\ \text{——抽取流演化时刻与基分布终点样本} \\
\phi(x_{i,t},z;s) &= (1-s)\,x_{i,t} + s\,z && \text{// } [1]{+}[1]\to[1]\ \text{——数据端 } (s{=}0) \text{ 与噪声端 } (s{=}1) \text{ 间的线性插值状态} \\
\partial_s\phi(x_{i,t},z;s) &= z - x_{i,t} && \text{// } [1]{-}[1]\to[1]\ \text{——直线插值路径对应的解析参考速度} \\
\hat{v}_{i,t}(s) &= v_i\!\left(\phi(x_{i,t},z;s),\, s;\, H_{i,t-1}\right) && \text{// } [1]\oplus[1]\oplus[(1{+}p_i)d_h]\xrightarrow{\text{节点专属速度场 } v_i} [1]\ \text{——条件预测瞬时速度} \\
\mathcal{L}_{\mathrm{CFM}}(\theta) &= \mathbb{E}\!\left[\frac{1}{K(T-\tau)}\sum_{i=1}^K\sum_{t=\tau+1}^T \left\|\hat{v}_{i,t}(s) - \partial_s\phi(x_{i,t},z;s)\right\|_2^2\right] && \text{// } [\bcancel{K}, \bcancel{T{-}\tau}]\xrightarrow{\text{沿 } K,t \text{ 平均并对采样取期望}} [1]\ \text{——消去节点与预测步维，联合优化速度场与 RNN 参数}
\end{aligned}$$

### Stage 3 · 观测与干预解码（拓扑序反向积分）

以真实上下文末端状态 $\hat{H}_{i,\tau}=H_{i,\tau}$ 为起点，推理沿时间步 $t=\tau+1,\dots,T$ 推进；每步内按因果拓扑序 $i=1,\dots,K$ 分两条互斥支路算出节点取值，随后自回归更新状态[^src-doflow]：

- **支路 A：非干预节点 $(i,t)\notin I$**。读取当前自回归条件状态 $\hat{H}_{i,t-1}$，以 $x_{i,t}(1)=z_{i,t}$ 为初值从噪声端反向积分回数据端。

$$\begin{aligned}
z_{i,t} &\sim \mathcal{N}(0,1) && \text{// } \mathcal{N}(0,1)\xrightarrow{\text{从标准正态采样}} [1]\ \text{——抽取节点 } i \text{ 在当前时间步的随机外生噪声} \\
\hat{x}_{i,t} &= \Phi_\theta^{-1}\!\left(z_{i,t};\,\hat{H}_{i,t-1}\right) = z_{i,t} - \int_0^1 v_i\!\left(x_{i,t}(s),\,s;\,\hat{H}_{i,t-1}\right)\mathrm{d}s && \text{// } [1]\oplus[(1{+}p_i)d_h]\xrightarrow{\text{沿 } s:1\to 0 \text{ 反向积分}} [1]\ \text{——生成受历史与上游干预塑形的概率预测}
\end{aligned}$$

- **支路 B：干预节点 $(i,t)\in I$**。跳过流积分，直接将节点设定为干预目标值；当 $I=\emptyset$ 时全部节点均走支路 A，退化为标准观测预测。

$$\begin{aligned}
\hat{x}_{i,t} &:= \gamma_{i,t} && \text{// } [1]\to[1]\ \text{——执行 } \operatorname{do}(X_{i,t}:=\gamma_{i,t})\text{，阻断原本父历史对当前步的结构决定}
\end{aligned}$$

- **节点步末汇合与自回归状态更新**：无论节点来自支路 A 或支路 B，均统一更新循环隐藏状态并供后续时间步的自身与后代节点读取[^src-doflow]。

$$\begin{aligned}
\hat{h}_{i,t} &= \operatorname{RNN}\!\left(\hat{x}_{i,t},\,\hat{h}_{i,t-1}\right),\quad \hat{H}_{i,t} = \operatorname{concat}\!\left(\hat{h}_{i,t},\,\hat{h}_{\mathrm{pa}(i),t}\right) && \text{// } [1]\oplus[d_h]\to[d_h]\oplus[p_i d_h]\to[(1{+}p_i)d_h]\ \text{——将预测或干预值写入状态，使干预沿 DAG 向后代传播}
\end{aligned}$$

### Stage 4 · 反事实编码–干预–解码与轨迹对数似然

- **轨道 A：反事实三步法（Abduction–Action–Prediction）**。以上下文末端状态 $h_{i,\tau}^F = \hat{h}_{i,\tau}^{\mathrm{CF}} = h_{i,\tau}$ 与 $H_{i,\tau}^F = \hat{H}_{i,\tau}^{\mathrm{CF}} = H_{i,\tau}$ 为起点，给定已观测的事实未来轨迹 $x^F_{\tau+1:T}$，在每个时间步 $t=\tau+1,\dots,T$ 内按拓扑序分别在「事实编码」与「反事实解码」两条轨道上执行如下计算（其中编码初值取 $x_{i,t}(0)=x_{i,t}^F$、解码初值取 $x_{i,t}(1)=z_{i,t}^F$）[^src-doflow]：

$$\begin{aligned}
H_{i,t-1}^F &= \operatorname{concat}\!\left(h_{i,t-1}^F,\,h_{\mathrm{pa}(i),t-1}^F\right) && \text{// } [d_h]\oplus[p_i d_h]\to[(1{+}p_i)d_h]\ \text{——汇总截至 } t{-}1 \text{ 的事实条件历史} \\
z_{i,t}^F &= \Phi_\theta\!\left(x_{i,t}^F;\,H_{i,t-1}^F\right) = x_{i,t}^F + \int_0^1 v_i\!\left(x_{i,t}(s),\,s;\,H_{i,t-1}^F\right)\mathrm{d}s && \text{// } [1]\oplus[(1{+}p_i)d_h]\xrightarrow{\text{沿 } s:0\to 1 \text{ 前向积分}} [1]\ \text{——溯因：剥离事实历史条件，编码外生噪声潜变量} \\
h_{i,t}^F &= \operatorname{RNN}\!\left(x_{i,t}^F,\,h_{i,t-1}^F\right) && \text{// } [1]\oplus[d_h]\xrightarrow{\text{沿序列步 } t \text{ 递推}} [d_h]\ \text{——用事实观测推进编码侧状态供下一步使用} \\
\hat{x}_{i,t}^{\mathrm{CF}} &= \begin{cases}\gamma_{i,t}, & (i,t)\in I \\ \Phi_\theta^{-1}\!\left(z_{i,t}^F;\,\hat{H}_{i,t-1}^{\mathrm{CF}}\right), & (i,t)\notin I\end{cases} && \text{// } \text{干预取 } [1]\to[1]\text{；非干预 } [1]\oplus[(1{+}p_i)d_h]\xrightarrow{\text{沿 } s:1\to 0 \text{ 反向积分}} [1]\ \text{——复用 } z_{i,t}^F \text{ 在反事实状态下解码} \\
\hat{h}_{i,t}^{\mathrm{CF}} &= \operatorname{RNN}\!\left(\hat{x}_{i,t}^{\mathrm{CF}},\,\hat{h}_{i,t-1}^{\mathrm{CF}}\right) && \text{// } [1]\oplus[d_h]\xrightarrow{\text{沿序列步 } t \text{ 自回归更新}} [d_h]\ \text{——将反事实输出或干预值写入解码侧状态} \\
\hat{H}_{i,t}^{\mathrm{CF}} &= \operatorname{concat}\!\left(\hat{h}_{i,t}^{\mathrm{CF}},\,\hat{h}_{\mathrm{pa}(i),t}^{\mathrm{CF}}\right) && \text{// } [d_h]\oplus[p_i d_h]\to[(1{+}p_i)d_h]\ \text{——更新反事实父子拼接条件，供后代与下一步读取}
\end{aligned}$$

因每次均复用溯因固定的 $z_{i,t}^F$，反事实模式输出单条确定性轨迹；在单调 SCM 且编码潜变量在条件上与历史分布独立的假设下（理论条件与通用双射生成机制的对比详见 [[causal-counterfactual-recovery|反事实恢复]]），该编码–解码过程几乎必然逐点恢复真实反事实[^src-doflow]。

- **轨道 B：轨迹条件对数似然（异常检测，固定单节点省去下标 $i$，令 $q(\cdot)=\mathcal{N}(0,1)$ 且 $v_\theta$ 指该节点的速度场参数化）**。给定基分布样本 $z_{\tau+1:T}\sim q(\cdot)$ 与反向生成的预测轨迹 $\hat{x}_t=\Phi_\theta^{-1}(z_t;\hat{H}_{t-1})$，模型依据异常上下文生成的未来轨迹会偏离正常高密度区域，因此其条件对数似然显著低于正常情形（因数据位于 $s=0$、基分布位于 $s=1$，散度积分项前取正号）[^src-doflow]：

$$\begin{aligned}
\log p_\theta\!\left(\hat{x}_{\tau+1:T}\mid\hat{H}_\tau\right) &= \sum_{t=\tau+1}^T \left[\log q(z_t) + \int_0^1 \nabla\cdot v_\theta\!\left(x_t(s),\,s;\,\hat{H}_{t-1}\right)\mathrm{d}s\right] && \text{// } [\bcancel{T{-}\tau}]\xrightarrow{\text{沿 } t \text{ 对单步散度积分项求和}} [1]\ \text{——消去预测步维；异常上下文拉低自生成轨迹对数密度}
\end{aligned}$$

## 与既有工作的关系

在反事实时序预测槽位中，DoFlow 与 [[source-tadiff|TADiff]] 同属「先将观测历史映射回潜空间剥离条件、再于改写条件后反向生成反事实轨迹」的路线，但在因果结构假设与条件开放性之间构成直接互斥取舍[^src-doflow][^src-tadiff]，核心设计差异见下表：

| 设计轴 | DoFlow | [[source-tadiff\|TADiff]] |
|---|---|---|
| 条件形式与结构约束 | 已知静态因果 DAG 与结构化 $\operatorname{do}(X_I:=\gamma_I)$ 干预[^src-doflow] | 不构建 SCM/DAG，直接以自由自然语言文本为条件[^src-tadiff] |
| 历史剥离与可识别性 | 前向 CNF 积分编码 $z_{i,t}^F$，单调 SCM 下逐点可识别[^src-doflow] | 条件 [[diffusion-model\|DDIM]] 逆推剥离历史文本条件，无逐点可识别保证[^src-tadiff] |
| 反事实输出与微调机制 | 固定溯因噪声输出单条确定性多步轨迹[^src-doflow] | 文本引导去噪生成多步轨迹，并借时序–文本对比一致性做无真值微调[^src-tadiff] |
| 核心取舍与实证代价 | 依赖已知正确图与因果充分性，不支持开放文本[^src-doflow] | 支持开放文本，但反事实对比微调使 Traffic 事实 MSE 由 $0.24$ 升至 $0.27$[^src-tadiff] |

## 证据

论文在合成因果 DAG（树形 Tree、菱形 Diamond 与全连接分层 FC-Layer，分别测试线性加性耦合与非线性非加性耦合机制）及水电系统、癌症治疗两项真实数据上报告了如下定性结论（均采用作者报告口径）[^src-doflow]：

1. **定位与主结论**：在合成任务中，DoFlow 的观测预测整体与改造为父条件输入的 GRU、TFT、TiDE、TSMixer、DeepVAR 和 MQF2 处于同一竞争区间，而在对选定根节点或上游分层节点施加干预后明显压低预测误差（DoFlow 的 RMSE 约 $0.36\text{–}0.62$，对比基线约 $0.72\text{–}1.57$），并独有在加性与非加性机制下稳定恢复反事实轨迹的能力（RMSE 约 $0.11\text{–}0.19$，基线均不支持）；在水电实际断电中能响应上游涡轮干预产生下游发电机特征性功率尖峰并支持似然异常预警，论文同时报告在癌症治疗数据集的未来干预结局估计上显著优于已有基线（两项真实集定量指标与基线明细正文中未展开）[^src-doflow]。
2. **真实涨点归因**：干预与反事实能力的优势来自按已知因果 DAG 拓扑滚动并由可逆 CNF 显式溯因外生噪声，而非依赖相关性外推；但正文**未开展任何消融实验**，循环单元选型（LSTM 与 GRU）、速度场网络宽度深度、上下文长度 $\tau$、ODE 步数与因果图结构错设敏感性均缺乏可控剥离对照（正文仅定性提及单节点网络比 Transformer 浅）[^src-doflow]。
3. **证据缺口与负结果**：第一，在菱形加性合成图的观测预测上略逊于 TSMixer 与 TiDE，在全连接分层加性图观测上仅与 GRU 持平，并非在纯观测点精度上全面占优；第二，真实系统天然缺乏反事实真值，反事实定量恢复仅靠合成数据检验；第三，正文缺水电异常检测与癌症治疗的定量细表，且未验证节点规模极大、因果图时变或存在未观测混杂时的性能退化[^src-doflow]。

## 论文自述边界

- 依赖已知且设定正确的静态因果有向无环图，并假定满足因果充分性（不存在未观测混杂因素）；论文指出未来可结合时间序列因果发现或去混杂生成模型放宽该前提[^src-doflow]。
- 结构因果模型假定节点间的结构依赖固定，且所有因果作用至少滞后一个时间步，不建模同一时间步内的瞬时因果交互[^src-doflow]。
- 反事实逐点恢复定理要求单变量结构方程关于外生噪声严格单调连续，且编码潜变量在给定条件历史下与历史分布独立[^src-doflow]。
- 由于反事实模式固定从事实样本溯因得到的噪声潜变量，模型输出单条确定性轨迹而不提供反事实不确定性区间[^src-doflow]。

## 相关页面

- [[source-doflow]] — 论文源摘要：轻量版核心做法、三行实验判词与出版元信息。
- [[causal-counterfactual-recovery|反事实恢复]] — 理论展开：对应单调结构因果模型下的溯因–干预–预测实现、逐点恢复保证以及与模型无关双射生成机制的假设对比。
- [[causal-time-series-forecasting|因果时间序列预测]] — 所属问题类：将观测、干预与反事实三类条件查询统一至因果 DAG 框架。
- [[continuous-normalizing-flow|连续归一化流]] — 底层算子：提供可逆 Neural ODE 编码–解码与瞬时变量变换对数似然公式。
- [[flow-matching|Flow Matching]] — 训练目标：用直线插值条件流匹配免仿真回归速度场。
- [[neural-ordinary-differential-equation|Neural ODE]] — 动力学形式：将连续 ODE 演化时间 $s\in[0,1]$ 与离散序列索引 $t$ 解耦。
- [[e2-cstp|E²-CSTP]] — 跨槽位正交：在多模态时空观测预测中以后门调整消除混杂偏差，不执行结构化 $\operatorname{do}(\cdot)$ 干预或反事实生成。
- [[causalx|CausalX]] — 跨槽位正交：结合多源因果约束与扩散精炼学习动态因果图以服务观测预测，而非已知 DAG 上的干预推演。
- [[tsflow|TSFlow]] — 同类生成基座异槽位对照：以高斯过程先验与最优传输耦合条件流匹配做纯观测概率预测，未接入因果 DAG 干预。
- [[flowts|FlowTS]] — 同类生成基座异槽位对照：将 rectified flow 与 Transformer 结合用于纯观测时序生成与插补，不建因果结构模型。
- [[source-tadiff|TADiff]] — 同槽位互斥：自由文本条件 DDIM 反事实预测对照（细节见上节对照表）。

> 出版：ICLR 2026；arXiv:2511.02137v2（2026-03-01）；Dongze Wu、Yao Xie、Feng Qiu（Georgia Tech / Northwestern–Argonne）。

[^src-doflow]: [[source-doflow]]
[^src-tadiff]: [[source-tadiff]]

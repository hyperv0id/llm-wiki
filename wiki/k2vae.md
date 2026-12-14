---
title: "K²VAE"
type: entity
tags:
  - time-series
  - probabilistic-forecasting
  - generative-model
  - vae
  - koopman-operator
  - kalman-filter
  - long-term-forecasting
  - one-step-generation
  - icml-2025
created: 2026-06-08
last_updated: 2026-12-14
source_count: 3
confidence: medium
status: active
---

# K²VAE

现有基于扩散与归一化流的生成式模型在短程概率预测上表现出色，但将预测窗口拉长后，分布误差迅速放大、多步迭代采样的耗时与显存开销在高维序列上陡增，精度反而常落于附带高斯输出头的点预测基线之后[^src-k2vae]。K²VAE 把长程概率预测重构为在近似线性演化的测量空间中对动力系统过程不确定性的建模：先由多层感知机测量函数配合「局部伪逆加全局可学习矩阵」将多变量序列转为有偏线性系统外推，再以神经网络化卡尔曼滤波融合历史残差控制信号、逐预测步迭代更新状态并输出协方差矩阵作为变分后验，最后单次重参数化采样并在一步内解码出目标高斯分布[^src-k2vae]。在 ProbTS 短程与长程基准上，该框架同时取得了优于多步生成基线与点预测高斯头基线的分布精度，以及所测 7 个生成式基线中最低的峰值显存与最快的推理速度[^src-k2vae]。

## 问题定位

针对长期概率时间序列预测（Long-term Probabilistic Time Series Forecasting, LPTSF），论文将现有概率模型长程退化归结为两个互耦的结构性困难[^src-k2vae]：

1. **强非线性与不确定性建模困难**：非平稳趋势漂移与跨变量耦合令原始空间难以写出简洁状态转移方程，分布不确定性也随之难以显式刻画[^src-k2vae]。
2. **多步路径复杂与计算代价高企**：预测窗拉长导致目标联合分布高度复杂，扩散或流模型在多步去噪中易累积误差，且反复调用去噪主干带来高昂延迟与显存压力，甚至在长程高维数据集上无法跑通[^src-k2vae]。

与直接用[[variational-autoencoder|普通编码器]]硬回归潜空间均值与方差不同，K²VAE 选择先把非线性系统提升至近似线性的 Koopman 测量空间以缓和跨步误差累积，再用具有显式过程/观测噪声模型的卡尔曼滤波结构赋予潜变量协方差清晰的动力学语义，并借 VAE 单步解码替代多步扩散迭代[^src-k2vae]。

## 机制拆解

剥离论文模块命名，K²VAE 的前向计算完全由标准算子拼装而成：**多变量非重叠分块展平与线性投影 + MLP 测量映射 + 滑窗伪逆与全局矩阵加法的线性递推（KoopmanNet） + 残差驱动的仅编码器 Transformer（Integrator）与可学习线性高斯卡尔曼预测更新（KalmanNet） + 跳跃连接重参数化双头 MLP 一步解码**[^src-k2vae]。整个系统建立在两项核心结构设计上：

- **局部与全局混合算子构造「有偏线性系统」**：所谓有偏线性系统，即有限维测量映射与局部滑窗伪逆拟合仍存在系统性线性近似偏差，需由全局矩阵稳定并由后续残差控制补偿。单纯依赖历史滑窗切片的 Moore–Penrose 伪逆拟合局部算子 $K_{\mathrm{loc}}$，在测量映射 $\psi$ 尚欠拟合或初始化病态时极易发生数值发散；加入全局可学习矩阵 $K_{\mathrm{glo}}$ 并以 $K = K_{\mathrm{loc}} + K_{\mathrm{glo}}$ 执行幂次外推，使系统具备可微的稳定支撑，再由历史重构均方误差协同推动测量空间收敛到线性动态[^src-k2vae]。
- **残差控制编码与对称正定协方差保稳**：线性系统外推的历史重构与真实测量之间必然存在非线性残差。编码器端用仅编码器 Transformer 将该残差变换为未来控制序列注入状态递推，使原本被线性近似丢弃的非线性信号回到预测轨道；协方差更新结合对称化与 Joseph 稳定形式避免浮点失正定，滤波状态序列再与控制序列跳跃相加协同学习「残差的残差」[^src-k2vae]。

```mermaid
flowchart LR
  X["多变量输入序列"] --> Patch["分块展平与线性投影"]
  Patch --> Psi["MLP 测量函数 psi"]
  Psi --> Slice["历史相邻词元切片"]
  Slice --> Kloc["伪逆拟合局部算子 K_loc"]
  Kglo["全局可学习矩阵 K_glo"] --> Ksum["混合算子 K = K_loc + K_glo"]
  Kloc --> Ksum
  Ksum --> Roll["首词元幂次线性外推"]
  Roll --> XhatC["历史线性重构"]
  Roll --> XhatH["未来先验观测"]
  Psi --> Res["历史非线性残差"]
  XhatC --> Res
  Res --> Int["Transformer 残差控制 U"]
  Int --> Kal["KalmanNet 预测与更新递推"]
  XhatH --> Kal
  Kal --> Skip["残差跳跃相加 Z' = Z + U"]
  Int --> Skip
  Skip --> Post["变分后验重参数化采样"]
  Kal -->|"过程协方差 P"| Post
  Post --> Dec["双分支 MLP 逆映射一步解码"]
```

## 数据流与维度

> **维度符号**：$N$ 变量数；$T$ 历史上下文长度，$L$ 预测步长；$s = T/n$ 块（patch）长度，$n$ 历史块数，$m = L/s$ 测量空间未来步数；$d$ 嵌入与测量隐空间维。下文略去批大小轴；`Integrator` 将步长 $n$ 对齐到 $m$ 以及逆映射端分块还原至 $[N, L]$、$[N, T]$ 的形状推断标注为 `[INFERENCE]`[^src-k2vae]。

### Stage 1 · 多变量混合分块与测量映射

读取历史观测 $X \in \mathbb{R}^{N\times T}$，沿时间维以步长 $s$ 非重叠切分为 $n$ 块；区别于[[channel-independence|通道独立]]建模，每块把全部 $N$ 个变量一起展平投影为单个隐词元以保留跨变量交互，再经 MLP 测量函数 $\psi$ 提升至测量空间[^src-k2vae]：

$$\begin{aligned}
X^P &= \operatorname{Patch}_s(X) = [x_1^P,\dots,x_n^P] && \text{// } [N, T]\xrightarrow{\text{按块长 } s=T/n \text{ 非重叠切块}} [N, s, n]\ \text{——每块含全部 } N \text{ 个变量以保留跨变量耦合}\\
X^{P'} &= \operatorname{Projection}\!\left(\operatorname{Flatten}(X^P)\right) && \text{// } [N, s, n]\xrightarrow{\text{展平为 } [N{\cdot}s, n]} [d, \bcancel{N{\cdot}s}]\times[\bcancel{N{\cdot}s}, n]\to[d, n]\ \text{——消去联合特征维，压缩为 } n \text{ 个词元}\\
X^{P^*} &= \psi(X^{P'}) = [x_1^{P^*},\dots,x_n^{P^*}] && \text{// } [d, n]\xrightarrow{\text{MLP 测量函数逐词元映射}} [d, n]\ \text{——提升至可近似线性演化的测量空间}
\end{aligned}$$

### Stage 2 · 混合 Koopman 算子与线性外推

将测量空间历史词元序列错位切片构造相邻步输入对，以 Moore–Penrose 伪逆 $(\cdot)^\dagger$ 执行单步扩展动态模态分解（one-step eDMD）求得局部算子 $K_{\mathrm{loc}}$，加上全局可学习矩阵 $K_{\mathrm{glo}}$ 后从首个历史测量词元 $x_1^{P^*}$ 幂次外推，同时给出历史线性重构 $\hat{X}^C$ 与未来先验预测 $\hat{X}^H$[^src-k2vae]：

$$\begin{aligned}
X_{\mathrm{back}}^{P^*} &= [x_1^{P^*},\dots,x_{n-1}^{P^*}],\quad X_{\mathrm{fore}}^{P^*} = [x_2^{P^*},\dots,x_n^{P^*}] && \text{// } [d, n]\xrightarrow{\text{沿 } n \text{ 维错位切片}} [d, n{-}1],\ [d, n{-}1]\ \text{——对齐相邻测量步状态矩阵}\\
K_{\mathrm{loc}} &= X_{\mathrm{fore}}^{P^*}\!\left(X_{\mathrm{back}}^{P^*}\right)^{\dagger} && \text{// } [d, \bcancel{n{-}1}]\times[\bcancel{n{-}1}, d]\to[d, d]\ \text{——消去历史步数维，最小二乘拟合局部算子}\\
K &= K_{\mathrm{loc}} + K_{\mathrm{glo}} && \text{// } [d, d] + [d, d]\to[d, d]\ \text{——合成局部动态与全局稳定支撑矩阵}\\
\hat{x}_i^C &= K^{i-1} x_1^{P^*}\ (i=1..n),\quad \hat{X}^C = [\hat{x}_1^C,\dots,\hat{x}_n^C] && \text{// } [d, \bcancel{d}]\times[\bcancel{d}, 1]\to[d, 1]\xrightarrow{\text{沿 } i=1..n \text{ 堆叠}} [d, n]\ \text{——线性系统对历史测量的重构}\\
\hat{x}_i^H &= K^{i+n-1} x_1^{P^*}\ (i=1..m),\quad \hat{X}^H = [\hat{x}_1^H,\dots,\hat{x}_m^H] && \text{// } [d, \bcancel{d}]\times[\bcancel{d}, 1]\to[d, 1]\xrightarrow{\text{沿 } i=1..m \text{ 堆叠}} [d, m]\ \text{——充当下一阶段先验观测的线性外推}
\end{aligned}$$

### Stage 3 · 残差控制与 KalmanNet 滤波递推

先将真实测量与历史线性重构作差得非线性残差 $X^{\mathrm{Res}}$，经仅编码器 Vanilla Transformer（Integrator）映射为未来控制序列 $U$；再以历史末态 $z_0 = x_n^{P^*}\in\mathbb{R}^d$ 与对称正定初始协方差 $P_0\in\mathbb{R}^{d\times d}$（递推初值记号，如取 $P_0=I$，`[INFERENCE]`）为起点，建立可学习状态空间 $z_k = A z_{k-1} + B u_k + w_k$ 与观测模型 $o_k = H z_k + v_k$（其中 $A,B,H\in\mathbb{R}^{d\times d}$，过程噪声 $w_k\sim\mathcal{N}(0,Q)$ 与观测噪声 $v_k\sim\mathcal{N}(0,R)$ 的协方差 $Q=L_Q L_Q^\top,\ R=L_R L_R^\top$ 由下三角矩阵参数化并初始化为单位阵 $I$，$L_Q, L_R$ 非奇异时保证 $Q, R$ 对称正定），把 $\hat{X}^H$ 视为先验观测沿 $k=1,\dots,m$ 递推预测—更新并对齐变分后验[^src-k2vae]：

$$\begin{aligned}
X^{\mathrm{Res}} &= X^{P^*} - \hat{X}^C && \text{// } [d, n] - [d, n]\to[d, n]\ \text{——提取测量空间线性外推未解释的非线性残差}\\
U &= \operatorname{Integrator}(X^{\mathrm{Res}}) = [u_1,\dots,u_m] && \text{// } [d, n]\xrightarrow{\text{仅编码器 Transformer 沿 } n \text{ 维提取并对齐至 } m \text{ 步}} [d, m]\ \text{——生成未来残差控制输入 [INFERENCE]}\\
\hat{z}_k &= A z_{k-1} + B u_k,\quad \hat{P}_k = A P_{k-1} A^\top + Q && \text{// } [d, \bcancel{d}]\times[\bcancel{d}, 1]+[d, \bcancel{d}]\times[\bcancel{d}, 1]\to[d, 1],\ [d, \bcancel{d}]\times[\bcancel{d}, \bcancel{d}]\times[\bcancel{d}, d]+[d, d]\to[d, d]\ \text{——预测步推进状态均值与过程协方差}\\
S_k &= H\hat{P}_k H^\top + R && \text{// } [d, \bcancel{d}]\times[\bcancel{d}, \bcancel{d}]\times[\bcancel{d}, d]+[d, d]\to[d, d]\ \text{——计算观测新息协方差}\\
K_k &= \hat{P}_k H^\top S_k^{-1} && \text{// } [d, \bcancel{d}]\times[\bcancel{d}, \bcancel{d}]\times[\bcancel{d}, d]\to[d, d]\ \text{——权衡过程预测与观测置信度的 Kalman 增益}\\
e_k &= \hat{x}_k^H - H\hat{z}_k,\quad z_k = \hat{z}_k + K_k e_k && \text{// } [d, 1]-[d, \bcancel{d}]\times[\bcancel{d}, 1]\to[d, 1],\ [d, 1]+[d, \bcancel{d}]\times[\bcancel{d}, 1]\to[d, 1]\ \text{——更新步融合先验观测新息与预测状态}\\
M_k &= I - K_k H && \text{// } [d, d]-[d, \bcancel{d}]\times[\bcancel{d}, d]\to[d, d]\ \text{——后验协方差收缩矩阵}\\
P_k^{\mathrm{dual}} &= M_k\hat{P}_k M_k^\top + K_k R K_k^\top && \text{// } [d, \bcancel{d}]\times[\bcancel{d}, \bcancel{d}]\times[\bcancel{d}, d]+[d, \bcancel{d}]\times[\bcancel{d}, \bcancel{d}]\times[\bcancel{d}, d]\to[d, d]\ \text{——以等价的 Joseph 稳定形式（两个对称半正定二次型之和）替代 } M_k\hat{P}_k\text{，在 } \hat{P}_k, R \text{ 正定下保正定}\\
P_k &\leftarrow \tfrac{1}{2}\!\left(P_k^{\mathrm{dual}} + (P_k^{\mathrm{dual}})^\top\right) && \text{// } [d, d]\xrightarrow{\text{矩阵对称化}} [d, d]\ \text{——消除浮点舍入非对称偏差，与 Joseph 稳定形式共同维持 } P_k \text{ 正定}\\
Z &= [z_1,\dots,z_m],\quad Z' = Z + U,\quad P = [P_1,\dots,P_m] && \text{// } [d, m],\ [d, m]+[d, m]\to[d, m],\ m\times[d, d]\ \text{——滤波状态与控制输入跳跃相加，定义变分后验 } q(Z\mid X)=\mathcal{N}(Z', P)
\end{aligned}$$

### Stage 4 · 重参数化单步解码与联合损失

对变分后验 $q(Z\mid X)$ 执行单次[[reparameterization-trick|重参数化]]采样算子 $\operatorname{Resample}(\cdot)$，送入双分支 MLP 逆测量函数 $\psi_\mu^{-1}, \psi_\sigma^{-1}$ 一步映射回观测空间预测未来目标 $Y\in\mathbb{R}^{N\times L}$，分别输出逐点均值 $\mu$ 与逐点标准差 $\sigma$，构成逐点独立（对角方差，论文称 isotropic）高斯分布 $p(Y\mid Z) = \mathcal{N}(\mu, \operatorname{diag}(\sigma^2))$（原文简记为 $\mathcal{N}(\mu, \sigma)$）与历史线性重构 $X^{\mathrm{Rec}}$；在给定隐变量 $Z$ 时目标分布条件独立于输入（$p(Y\mid Z,X)=p(Y\mid Z)$），训练取标准正态先验 $p(Z\mid X) = \mathcal{N}(0, I)$，联立变分证据下界 $\mathcal{L}_{\mathrm{ELBO}} = -\mathbb{E}_{q(Z\mid X)}[\log p(Y\mid Z)] + D_{\mathrm{KL}}(q(Z\mid X)\parallel p(Z\mid X))$（其中 $D_{\mathrm{KL}}$ 沿 $m$ 个未来隐步的 $d$ 维高斯分布求和）与历史重构均方误差 $\mathcal{L}_{\mathrm{Rec}} = \|X - X^{\mathrm{Rec}}\|_2^2$[^src-k2vae]：

$$\begin{aligned}
Z^{\mathrm{sample}} &= \operatorname{Resample}\!\left(q(Z\mid X)\right) && \text{// } [d, m],\ m\times[d, d]\xrightarrow{\text{单次可微重参数化采样}} [d, m]\ \text{——以单步重参数化采样替代多步去噪链}\\
\mu &= \psi_\mu^{-1}(Z^{\mathrm{sample}}),\quad \sigma = \psi_\sigma^{-1}(Z^{\mathrm{sample}}) && \text{// } [d, m]\xrightarrow{\text{双分支逆测量函数还原观测维}} [N, L],\ [N, L]\ \text{——一步输出未来逐点均值与标准差 [INFERENCE]}\\
X^{\mathrm{Rec}} &= \psi_\mu^{-1}(\hat{X}^C) && \text{// } [d, n]\xrightarrow{\text{均值分支逆映射历史线性重构}} [N, T]\ \text{——对齐原始历史输入以促进线性化 [INFERENCE]}\\
\mathcal{L} &= \mathcal{L}_{\mathrm{ELBO}} + \mathcal{L}_{\mathrm{Rec}} && \text{// } [N, L],\ [N, T],\ [d, m],\ m\times[d, d]\xrightarrow{\text{沿观测与隐维求和/期望规约}} [1]\ \text{——联合拟合目标分布与约束测量线性化}
\end{aligned}$$

### 理论保证

- **Theorem 3.1（KalmanNet 稳定性）**：协方差更新步 $P_k = (I - K_k H)\hat{P}_k$ 在浮点运算下可能失去正定性；通过将其写为两个对称半正定二次型之和的 Joseph 形式 $P_k^{\mathrm{dual}}$ 并配合对称化修正，可在 $\hat{P}_k, R$ 正定及数值等价前提下保持更新过程的正定性[^src-k2vae]。
- **Theorem 3.2（K²VAE 收敛性）**：随着 $\mathcal{L}_{\mathrm{Rec}}$ 优化使测量空间线性系统的偏差缩小、控制输入 $U \to 0$，KalmanNet 的状态转移方程逐步收敛到 Koopman 算子，保证收敛态不违背测量空间中的 Koopman 线性动态假设[^src-k2vae]。

## 与既有工作的关系

以下按建模基准、残差或外生注入、分布解码与生态位四个正交设计轴，将 K²VAE 与同处于「基准加残差精修」或「Koopman 线性动力学」脉络的代表工作置于同一对照矩阵（各相关页面的有向关系与差异见文末）[^src-k2vae][^src-slide][^src-volarm]：

| 设计轴 | K²VAE | [[source-volarm\|VolaRM]] | [[slide\|SLiDE]] |
|---|---|---|---|
| 基准与线性化形式 | 测量空间混合算子 $K_{\mathrm{loc}} + K_{\mathrm{glo}}$[^src-k2vae] | 原空间二阶多项式与季节锚点基准 $(\mu,\sigma)$[^src-volarm] | 编码与滚动共享两分块对角矩阵 $W$[^src-slide] |
| 残差 / 外生注入 | 无外生；Transformer 提取测量残差注入 KalmanNet[^src-k2vae] | 无外生；目标残差按基准标准差白化[^src-volarm] | 未来已知外生输入经纯加性推力 $\operatorname{MLP}_u(u_\tau)$ 注入[^src-slide] |
| 分布建模与解码 | 过程协方差对齐变分后验 + 双 MLP 一步高斯解码[^src-k2vae] | 白化残差执行 8 步截断去噪扩散隐式模型（[[ddim\|DDIM]]）去噪 + 门控放回[^src-volarm] | 分块 $\operatorname{MLP}_{\hat{y}}$ 求和输出确定性点预测[^src-slide] |
| 生态位与实证验证 | 短/长程概率基准 [[probts\|ProbTS]]（分布与点精度兼顾）[^src-k2vae] | 长程点误差领先多数基线，但缺同生态位连续分级概率评分（CRPS）对照[^src-volarm] | 外生条件点预测与数值越界（Out-of-Range, OOR）及跨驱动迁移泛化[^src-slide] |

## 证据

论文基于 [[probts|ProbTS]] 基准（8 个短程数据集、9 个长程数据集，对比 4 个带高斯头的点预测模型与 7 个生成式模型）及 4 个消融数据集子集，报告了如下实证结论（均采用作者报告口径）[^src-k2vae]：

1. **定位与主结论**：在短程基准上（连续分级概率评分 CRPS 与归一化平均绝对误差 NMAE 均越低越好），K²VAE 平均较最接近的生成基线 [[csdi|CSDI]] 降低 CRPS 约 7.3%、NMAE 约 14.5%；在长程主测试（预测步长 $L=720$，其余基线中多项扩散/流方法在高维集超时或显存溢出）上于全部 9 个数据集位居第一，相对带高斯头的点预测基线 [[patchtst|PatchTST]] 平均降低 CRPS 约 20.9%、NMAE 约 19.9%，并在非平稳汇率数据与高维长序列上优势尤为明显。在所测 7 个生成式基线的样本效率对比中（Electricity-L，$T=L=96$），K²VAE 同时取得最低峰值显存（0.094 GB，显著低于 CSDI 的 1.411 GB）与最快单步采样速度（约 1 秒/样本量级）[^src-k2vae]。
2. **真实涨点归因（Ablation）**：第一，全局算子 $K_{\mathrm{glo}}$ 承担了数值稳定与主体精度——纯局部伪逆 $K_{\mathrm{loc}}$ 在长程任务上因数值不稳定无法跑通，纯 $K_{\mathrm{glo}}$ 已能稳定收敛并逼近完整版，局部项主要补足增量动态增益；第二，去掉残差编码器 `Integrator` 在多数消融数据集上掉点最狠，验证了卡尔曼精炼对非线性残差控制信号的高度依赖（去掉状态转移中的控制输入项 $B u_k$ 与去掉跳跃连接 $+ U$ 次之）；第三，模块贡献存在场景分化——虽论文总结 KoopmanNet 整体影响更大（ETTm1-L、Exchange-S、Solar-S 均验证这一点），但在高维长程数据集 Electricity-L 上去掉 KalmanNet 引起的精度退化反而更重[^src-k2vae]。
3. **证据缺口与负结果**：第一，短程并非全面领先，Electricity-S 两项指标均排第二（次于 CSDI），Traffic-S 的 NMAE 次于 [[timegrad|TimeGrad]]，Exchange-S 与 CSDI、TimeGrad 并列第一；第二，长程 ETTm1-L 仅在标准误差重叠区间内微弱领先带高斯头的点预测基线 Koopa，Weather-L 仅小幅领先 CSDI；第三，样本效率评估仅对照生成式基线，未将轻量化点预测模型纳入同图对比[^src-k2vae]。

## 论文自述边界

- 数据驱动测量函数 $\psi$ 与单步 eDMD 构成的是有偏线性系统；当 $\psi$ 欠拟合或初始化拓扑病态时，伪逆拟合容易发生数值计算偏差或错误收敛方向（须依赖全局矩阵 $K_{\mathrm{glo}}$ 与重构损失联合约束）[^src-k2vae]。
- KalmanNet 基于线性卡尔曼滤波机制，自身不擅长非线性动态建模，对非线性残差的补偿高度依赖前级测量空间线性化与 Transformer 残差控制信号[^src-k2vae]。
- 浮点计算舍入误差易破坏更新协方差矩阵的正定性，必须采用对称化与 Joseph 稳定形式维持正定稳定[^src-k2vae]。
- 论文将进一步提升单步概率生成范式与探索跨数据集零样本概率时间序列基础模型列为后续研究方向[^src-k2vae]。

## 相关页面

- [[source-k2vae]] — **同构展开**：论文源摘要，包含轻量版核心做法、三行实验判词与出版元信息。
- [[koopman-linearization-for-forecasting|Koopman 线性化预测]] — **所属范式**：测量空间线性化与局部—全局混合算子的通用谱系。
- [[kalmannet-uncertainty-modeling|KalmanNet 不确定性建模]] — **核心技术展开**：神经化卡尔曼预测/更新（Predict/Update）精炼过程协方差并定义变分后验。
- [[kalman-filter|Kalman 滤波]] — **底层算子**：提供经典线性高斯状态更新及 Joseph 稳定形式基础。
- [[variational-autoencoder|VAE]] — **生成基座**：依托单步潜空间采样重构长期分布预测框架。
- [[elbo|ELBO]]、[[reparameterization-trick|重参数化]] — **数学工具**：构成变分下界训练目标与可微单次采样机制。
- [[generative-time-series-forecasting|生成式时间序列预测]] — **所属问题类**：定位 VAE 一步生成路线与多步扩散、流匹配方法的分工。
- [[d3vae|D³VAE]] — **同槽位互斥**：同属单步 VAE 概率预测路线，D³VAE 面向短程并以耦合扩散扩充分布，K²VAE 面向长程并以测量空间线性化加滤波建模过程协方差。
- [[csdi|CSDI]]、[[timegrad|TimeGrad]] — **同槽位互斥**：多步扩散概率预测代表基线，面临长程精度退化与高显存多步采样开销。
- [[mmckm|MMCKM]] — **跨槽位正交**：同样在 Koopman 演化中加入控制项，但用于耦合宏观与微观交通流而非概率变分后验。
- [[probts|ProbTS]] — **瓶颈接力 $\Delta$**：揭示既有概率方法长程退化规律，并作为 K²VAE 的短/长程统一评测基准。
- [[source-volarm|VolaRM]] — **同槽位互斥**（完整设计轴对照见上节矩阵）。
- [[slide|SLiDE]] — **算子注入槽位互斥 / 任务生态位跨槽位正交**（完整设计轴对照见上节矩阵）。

> 出版：ICML 2025（Spotlight，PMLR 267）；arXiv:2505.23017v3（2025-07-26）；Xingjian Wu*、Xiangfei Qiu*、Hongfan Gao、Jilin Hu、Bin Yang、Chenjuan Guo（华东师范大学）。

[^src-k2vae]: [[source-k2vae]]
[^src-slide]: [[source-slide]]
[^src-volarm]: [[source-volarm]]

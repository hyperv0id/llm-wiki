---
title: "OmniCast"
type: entity
tags:
  - weather-forecasting
  - diffusion
  - latent-space
  - s2s
  - masked-generative
  - neurips-2025
  - vae
created: 2026-07-21
last_updated: 2026-12-14
source_count: 2
confidence: medium
status: active
---

# OmniCast

全球天气预测在跨越两周之后面临截然不同的物理难度：两周以内的中期预报主要由大气初始场主导，而两到六周的次季节到季节（S2S）尺度同时受初值混沌发散与海洋、陆面等缓变边界条件共同牵引[^src-omnicast]。现有基于深度学习的天气模型多采用短间隔自回归迭代推演，步数拉长后误差逐级累积放大，通过多步微调反传几十天在显存与计算上又难以承受；若为了套用视觉掩码生成而对大气状态做离散码本量化，近百个物理变量的极端压缩则会带来严重的场重建失真[^src-omnicast]。OmniCast 的核心做法是先以连续变分自编码器（VAE）对每帧多变量网格做纯空间压缩，再借由双向掩码自编码器式 Transformer 与逐 token 轻量扩散去噪头联合生成整段未来连续潜序列，并只在训练期前十帧附加指数衰减均方误差监督[^src-omnicast]。作者在 S2S 基准上报告该设计消除了自回归滚动误差累积，并在第 15 天后的概率评分与全程频谱一致性上优于业务数值集合基线，在中期基准上较全网格扩散基线将生成耗时压低一个量级；此外论文声称模型可生成长达 100 年的稳定推演[^src-omnicast]。

## 问题定位

天气预报任务要求由初始大气场 $X_0\in\mathbb{R}^{V\times H\times W}$ 预测未来轨迹 $X_{1:T}\in\mathbb{R}^{T\times V\times H\times W}$，其中 $V=69$ 个变量覆盖 4 项地表要素与 5 项高空要素的 13 个气压层[^src-omnicast]。当目标进入 S2S 尺度时，逐短步长迭代模型不仅存在累积误差，也难以捕捉需要整段序列才能显现的边界强迫；而将整段三维物理场直接塞入潜空间建模，首先卡在离散量化与连续潜表示的取舍上[^src-omnicast]：

- **离散量化（VQ-VAE）的比特压缩瓶颈**：以 100 变量（每值 32 bits）、空间各维 4 倍下采样并取词表大小 $2^{13}=8192$（每 token 13 bits）为例，离散码本对应的比特压缩比高达 $\frac{32\times 100\times H\times W}{13\times(H/4)\times(W/4)}\approx 3938$，从而带来显著的重建误差并拖累下游生成质量[^src-omnicast]。
- **连续潜空间（Continuous VAE）的保真优势**：在相同示例下若将每个潜位置编码为 $D=16$ 维连续向量（32 bits/维），压缩比降至 $\frac{32\times 100\times H\times W}{32\times 16\times(H/4)\times(W/4)}=100$，避免离散近似梯度与码本坍缩；同时由于初步实验显示额外压缩时间维度并未带来明显收益，OmniCast 选择仅做逐帧空间压缩[^src-omnicast]。

## 机制拆解

剥离论文封装，OmniCast 按组件分为两步训练（先训连续 VAE，再在冻结潜空间上直接在目标分辨率单阶段训练生成主干），由五组标准算子组成：**逐帧连续空间 VAE 编解码器 + 随机时空掩码采样 + 双向非对称掩码自编码器（MAE 式 Encoder–Decoder，均 16 层 16 头 1024 维全注意力） + 逐 token 轻量残差扩散去噪头（6 个宽度 2048 的自适应层归一化残差块，AdaLN） + 仅训练期启用的近程指数衰减均方误差（MSE）辅助头**[^src-omnicast]。结构上的两个关键分工如下：

- **双向主干建模时空关联、轻量 MLP 承担分布采样**：与每轮扩散步都要遍历整个骨干网的全网格扩散天气模型（如 GenCast）不同，OmniCast 在每个解掩码迭代轮次中只运行**一次**双向 Transformer 主干产出隐表示条件向量 $z_i$，随后把多步（100 步）反向扩散去噪全部交给每位置共享的轻量 6 块残差 MLP，计算量大幅集中于低维潜序列的单次注意力交互[^src-omnicast]。
- **训练期双头互补、推理期去辅助头余弦解掩码**：训练时在生成扩散损失之外，仅对前 10 个未来帧加设确定性 MSE 头并以帧索引指数衰减加权，既稳住短期预测表征，又避免对 10 天后的混沌大气强行回归条件均值；推理时复制初始场独立采样生成多成员集合预报，仅调用扩散头并在时空二维上按余弦调度完全随机地分批揭示未来 token[^src-omnicast]。

```mermaid
flowchart LR
  X0["初始气象场 X_0"] --> VAE_E["逐帧连续 VAE 编码器"]
  X1T["训练未来场 X_1:T"] --> VAE_E
  VAE_E -->|"条件 token c"| MAE["MAE 式双向编解码器"]
  VAE_E -->|"训练：潜序列 x 经随机掩码"| Mask["潜序列缓冲（训练随机掩码 / 推理逐步填满）"]
  VAE_E -.->|"训练：加噪潜目标 x_i,s"| DiffHead["逐 token AdaLN 扩散头"]
  InitMask["推理全掩码初始化 m^(0)=1"] --> Mask
  Mask -->|"可见 token + 掩码占位"| MAE
  MAE -->|"条件向量 z_i"| DiffHead
  MAE -->|"训练前 10 帧条件 z_i"| MSEHead["辅助确定性 MSE 头（仅训练）"]
  DiffHead -.->|"训练：扩散去噪损失 L_gen"| Loss["训练总损失 L_gen + L_deter"]
  MSEHead -.->|"训练：指数衰减 MSE 损失 L_deter"| Loss
  VAE_E -.->|"训练：近程真值潜目标 x_i"| MSEHead
  DiffHead -.->|"推理每轮：生成子集写回"| Mask
  Mask -->|"推理完成：全部潜 token"| VAE_D["逐帧连续 VAE 解码器"]
  VAE_D --> Out["未来气象轨迹预测"]
  Out -.->|"中期滚动（轨道 B）：末帧回填"| X0
```

## 数据流与维度

> **维度符号**：$V=69$ 物理变量数；$H\times W$ 原始经纬网格，$h\times w$ 空间下采样 $16$ 倍后的潜网格（S2S 为 $8\times 16$、中期为 $45\times 90$）；$D$ 单潜位置通道维（S2S 为 $1024$、中期为 $256$）；$T$ 预测帧数（S2S 为每帧 $24\text{h}$ 共 $44$ 帧、中期为每帧 $12\text{h}$ 共 $2$ 帧）；$M=hw$ 初始条件 token 数，$N=Thw$ 未来 token 总数（S2S 含初值共 $5760$ token，未来 token 按 $0$-based 记作 $i\in\{0,\dots,N-1\}$）；$d=1024$ Transformer 隐维；$d_s$ 扩散步时间嵌入维；$N_{\mathrm{vis}}$ 可见未来 token 数，$N_{\mathrm{mask}}=N-N_{\mathrm{vis}}$ 被掩码位置数；$p_U(\gamma)$ 给定掩码率 $\gamma$ 时的均匀随机掩码分布；$\Delta N_r^{\cos}$ 第 $r$ 轮按常规余弦掩码率调度（由 $\gamma=1.0$ 降至 $0.0$，原文仅文字引用余弦调度而未写显式公式）新增揭示的 token 数；$E_{\mathrm{st}}$ 全序列时空位置嵌入（$[M{+}N, d]$），$E_{\mathrm{st}}^{\mathrm{vis}}$ 为仅取初始条件与当前可见未来位置切片后的时空位置嵌入；$S=1000$ 训练扩散总步数，$S_{\mathrm{inf}}=100$ 推理重采样步数；$K_{\mathrm{iter}}$ 解掩码迭代轮数（默认 $K_{\mathrm{iter}}=T$）。下文略去批大小轴；若 $D\neq d$（如中期 $D=256$），经线性投影对齐至 $d$ 维后叠加时空位置嵌入再送入主干[^src-omnicast]。

### Stage 1 · 逐帧连续 VAE 空间压缩与时空展平

初始帧与各未来帧均独立通过同一套连续空间 VAE 编码器完成 16 倍空间降采样，不压缩时间维度，再展平为 Transformer 输入序列[^src-omnicast]：

$$\begin{aligned}
c &= \operatorname{Flatten}_{hw}\!\left(\operatorname{Enc}_{\mathrm{VAE}}(X_0)\right) && \text{// } [V, H, W]\xrightarrow{\text{空间 } 16\times \text{ 编码并展平空间维}} [M, D]\ \text{——将初始天气场压为 } M{=}hw \text{ 个连续条件 token} \\
x &= \operatorname{Flatten}_{Thw}\!\left(\operatorname{Enc}_{\mathrm{VAE}}(X_{1:T})\right) && \text{// } [T, V, H, W]\xrightarrow{\text{逐帧空间编码并展平 } T,h,w \text{ 维}} [N, D]\ \text{——构造总长 } N{=}Thw \text{ 的连续未来目标序列}
\end{aligned}$$

### Stage 2 · 随机时空掩码与 MAE 式双向编解码

训练每步采样掩码率 $\gamma\sim\mathcal{U}[0.5, 1.0]$ 并从均匀掩码分布 $p_U(\gamma)$ 生成二值掩码 $m\in\{0,1\}^N$（$m_i=1$ 表示待预测掩码位）；编码器仅对初始帧与未被掩码的可见未来 token（配可见切片位置嵌入 $E_{\mathrm{st}}^{\mathrm{vis}}$）做双向注意力编码，随后在解码器端将可学习掩码向量 $e_{\mathrm{mask}}\in\mathbb{R}^d$ 插回被掩码位置并融合完整时空位置嵌入 $E_{\mathrm{st}}$，经双向解码输出每个被掩码位置的条件向量 $z_i$[^src-omnicast]：

$$\begin{aligned}
\gamma &\sim \mathcal{U}[0.5, 1.0],\quad m\sim p_U(\gamma) && \text{// } \mathcal{U}[0.5, 1.0]\xrightarrow{\text{独立采样掩码率并生成二值掩码}} [N]\ \text{——随机划出 } N_{\mathrm{mask}} \text{ 个掩码槽位} \\
x_{\mathrm{vis}} &= x[\,m{=}0\,] && \text{// } [N, D]\xrightarrow{\text{按 } m_i=0 \text{ 筛选可见位置}} [N_{\mathrm{vis}}, D]\ \text{——保留未掩码的未来潜向量} \\
H_{\mathrm{enc}} &= \operatorname{Enc}_{\mathrm{bi}}\!\left(\operatorname{Proj}([\,c,\,x_{\mathrm{vis}}\,]) + E_{\mathrm{st}}^{\mathrm{vis}}\right) && \text{// } [M{+}N_{\mathrm{vis}}, D]\xrightarrow{\text{投影至 } d \text{ 维加可见位置编码并 } 16 \text{ 层双向编码}} [M{+}N_{\mathrm{vis}}, d]\ \text{——编码器仅处理初始条件与可见未来 token} \\
\tilde{H} &= \operatorname{InsertMask}\!\left(H_{\mathrm{enc}},\, e_{\mathrm{mask}},\, m\right) + E_{\mathrm{st}} && \text{// } [M{+}N_{\mathrm{vis}}, d]\oplus[N_{\mathrm{mask}}, d]\to[M{+}N, d]\ \text{——在 } m_i{=}1 \text{ 处补回连续 } \texttt{[MASK]} \text{ 占位并加全序列位置编码} \\
Z_{\mathrm{mask}} &= \operatorname{Dec}_{\mathrm{bi}}\!\left(\tilde{H}\right)[\,m{=}1\,] && \text{// } [M{+}N, d]\xrightarrow{16 \text{ 层双向全注意力解码并取出掩码位}} [N_{\mathrm{mask}}, d]\ \text{——汇总全序列上下文，输出各掩码位条件向量 } z_i
\end{aligned}$$

### Stage 3 · 双头联合训练（逐 token 扩散损失与近程辅助 MSE）

两条监督支路并行读取同一份解码条件张量 $Z_{\mathrm{mask}}$ 并沿双向主干联合反传梯度；下文将前向与反向统一写作标准扩散模型的单步噪声调度系数 $\alpha_s$ 与累积信号保留系数 $\bar{\alpha}_s=\prod_{j=1}^s\alpha_j$（论文前向式简写作 $\alpha_s$）[^src-omnicast]：

- **支路 A：逐 token AdaLN 扩散去噪头（生成主损失）**。对每个被掩码位置 $i$（条件 $z_i\in[d]$、真值 $x_i\in[D]$），在 $S=1000$ 步线性噪声调度中均匀抽取扩散步 $s\sim\mathcal{U}\{1,\dots,S\}$ 与高斯噪声 $\epsilon$，用 6 块宽 $2048$ 的 AdaLN 残差 MLP 预测噪声以等价优化条件负对数似然 $-\log p_\theta(x_i\mid z_i)$[^src-omnicast]：

$$\begin{aligned}
s &\sim \mathcal{U}\{1,\dots,S\},\quad \epsilon \sim \mathcal{N}(0, I_D) && \text{// } \mathcal{U}\{1,\dots,S\},\ \mathcal{N}(0,I_D)\xrightarrow{\text{均匀抽取调度步 } s \text{ 并采样高斯噪声}} [1],\ [D]\ \text{——准备线性调度的加噪步与同维噪声目标} \\
x_{i,s} &= \sqrt{\bar{\alpha}_s}\,x_i + \sqrt{1-\bar{\alpha}_s}\,\epsilon && \text{// } [D]{+}[D]\to[D]\ \text{——按累积系数 } \bar{\alpha}_s \text{ 合成步 } s \text{ 含噪向量} \\
\hat{\epsilon}_{i,s} &= \epsilon_\theta\!\left(x_{i,s},\, s,\, z_i\right) && \text{// } [D]\oplus[d_s]\oplus[d]\xrightarrow{6 \text{ 块 AdaLN 残差 MLP（宽 } 2048\text{）}} [D]\ \text{——将 } z_i \text{ 与 } d_s \text{ 维步嵌入注入层归一化层预测噪声} \\
\mathcal{L}_{\mathrm{diff}}(z_i, x_i; \theta) &= \mathbb{E}_{s, \epsilon}\!\left[\left\|\epsilon_\theta(x_{i,s}, s, z_i) - \epsilon\right\|_2^2\right] && \text{// } [\bcancel{D}]\xrightarrow{\text{沿通道维 } D \text{ 取平方范数并求期望}} [1]\ \text{——单位置去噪回归，作 } -\log p_\theta(x_i\mid z_i) \text{ 代理损失} \\
\mathcal{L}_{\mathrm{gen}}(\theta) &= \mathbb{E}_{m\sim p_U}\!\left[\sum_{i:\, m_i=1} \mathcal{L}_{\mathrm{diff}}(z_i, x_i; \theta)\right] && \text{// } [\bcancel{N_{\mathrm{mask}}}]\xrightarrow{\text{沿全部掩码位置求和并对掩码采样取期望}} [1]\ \text{——联合优化双向主干与扩散头参数}
\end{aligned}$$

- **支路 B：近程确定性辅助 MSE 头（仅训练期启用）**。按 $0$-based 记未来 token 索引为 $i\in\{0,\dots,N-1\}$（使同帧所有空间 token 共享同一帧索引 $f=\lfloor i/(hw)\rfloor$），独立 MLP 头 $g_\phi$ 直接由 $z_i$ 回归点估计 $\hat{x}_i\in[D]$；仅对 $f < 10$ 的前 $10$ 帧赋予指数衰减权重 $w(i)\propto e^{-f}$（即 $f\geq 10$ 的第 $11$ 帧起置 $0$，并将全部非零权重全局归一化至 $\sum_{i=0}^{N-1} w(i)=1$；若总帧数 $T<10$ 则全部预测帧均落在截断内并直接全局归一，原文未另行说明中期 $T=2$ 是否关闭该头），推理阶段不再使用该头[^src-omnicast]：

$$\begin{aligned}
\hat{x}_i &= g_\phi(z_i) && \text{// } [d]\xrightarrow{\text{独立确定性回归 MLP 头}} [D]\ \text{——输出近端潜向量的确定性点预测} \\
\mathcal{L}_{\mathrm{deter}}(\theta, \phi) &= \mathbb{E}_{m\sim p_U}\!\left[\sum_{i:\, m_i=1} w(i)\,\left\|x_i - \hat{x}_i\right\|_2^2\right] && \text{// } [\bcancel{N_{\mathrm{mask}}}, \bcancel{D}]\xrightarrow{\text{前 } 10 \text{ 帧指数衰减加权求和并取期望}} [1]\ \text{——约束短期结构而回避远期混沌均值模糊}
\end{aligned}$$

- **双头损失汇合（训练总目标）**：两条支路损失等权相加驱动双向主干与双头参数联合优化[^src-omnicast]。

$$\begin{aligned}
\mathcal{L}(\theta, \phi) &= \mathcal{L}_{\mathrm{gen}}(\theta) + \mathcal{L}_{\mathrm{deter}}(\theta, \phi) && \text{// } [1]{+}[1]\to[1]\ \text{——兼顾全序列概率分布建模与前 10 帧近端确定性校准}
\end{aligned}$$

### Stage 4 · 跨时空余弦解掩码推理与双尺度部署

推理阶段根据预测时间尺度切换两种执行轨道；两任务均通过复制初始条件 token $c$ 并独立运行生成 $50$ 个集合成员，且推理全程仅调用轻量扩散头而不再启用辅助 MSE 头[^src-omnicast]：

- **轨道 A：S2S 长程全序列联合解码（$1.40625^\circ$，$T=44$ 帧 $\times 24\text{h}$，迭代轮数 $K_{\mathrm{iter}}=44$，温度 $\tau=1.3$）**。从全部未来位置掩码（$m^{(0)}=\mathbf{1}_N$）起步，对外层轮次 $r=0,\dots,K_{\mathrm{iter}}-1$ 按余弦进度将掩码率降至 $0$；每轮对已揭示的可见向量重新运行双向编码、补回剩余掩码位后解码得到全部未知位条件 $z_i^{(r)}$，时空随机抽取本轮待揭示子集 $\mathcal{S}_r$，随后仅在 $\mathcal{S}_r$ 上调用轻量 MLP 扩散头从标准正态噪声起步执行 $S_{\mathrm{inf}}=100$ 步反向去噪（记重采样步索引 $k=S_{\mathrm{inf}},\dots,1$ 对应单调递增的训练线性调度子序列 $0=s_0 < s_1 < \dots < s_{S_{\mathrm{inf}}}=S$，按标准去噪扩散概率模型（DDPM）跨步重采样口径定义步间有效保留系数 $\tilde{\alpha}_k=\bar{\alpha}_{s_k}/\bar{\alpha}_{s_{k-1}}$ 并约定 $\bar{\alpha}_0=1$；反向采样噪声标准差沿用原文记号 $\sigma_{s_k}$，原文引用 MAR / DDPM 跨步重采样而未写出后验或单步方差的显式公式，仅在末步 $k=1$ 置 $\sigma_{s_1}=0$ 不再加噪），写回结果并更新下一轮掩码，全部揭示后经连续 VAE 一次性解码回物理网格[^src-omnicast]：

$$\begin{aligned}
m^{(0)} &= \mathbf{1}_N,\quad \hat{x}^{(0)} = \mathbf{0} && \text{// } \text{常量初始化}\xrightarrow{\text{置全 } 1 \text{ 掩码与零潜向量}} [N],\ [N, D]\ \text{——初始化全部 } N{=}Thw \text{ 个未来位置为待生成掩码状态} \\
H_{\mathrm{enc}}^{(r)} &= \operatorname{Enc}_{\mathrm{bi}}\!\left(\operatorname{Proj}\!\left([\,c,\,\hat{x}^{(r)}[\,m^{(r)}{=}0\,]\,]\right) + E_{\mathrm{st}}^{\mathrm{vis}(r)}\right) && \text{// } [M{+}N_{\mathrm{vis}}^{(r)}, D]\xrightarrow{\text{第 } r \text{ 轮双向编码可见条件}} [M{+}N_{\mathrm{vis}}^{(r)}, d]\ \text{——仅编码初始场与前 } r \text{ 轮（第 } 0 \text{ 至 } r{-}1 \text{ 轮）已揭示潜向量} \\
\tilde{H}^{(r)} &= \operatorname{InsertMask}\!\left(H_{\mathrm{enc}}^{(r)},\, e_{\mathrm{mask}},\, m^{(r)}\right) + E_{\mathrm{st}} && \text{// } [M{+}N_{\mathrm{vis}}^{(r)}, d]\oplus[N_{\mathrm{mask}}^{(r)}, d]\to[M{+}N, d]\ \text{——在尚未知位置补回 } \texttt{[MASK]} \text{ 占位向量} \\
Z_{\mathrm{mask}}^{(r)} &= \operatorname{Dec}_{\mathrm{bi}}\!\left(\tilde{H}^{(r)}\right)[\,m^{(r)}{=}1\,] && \text{// } [M{+}N, d]\xrightarrow{\text{第 } r \text{ 轮主干单次双向解码}} [N_{\mathrm{mask}}^{(r)}, d]\ \text{——每轮仅跑一次主干得全部未揭示位条件 } z_i^{(r)} \\
\mathcal{S}_r &\subset \left\{i : m_i^{(r)}{=}1\right\},\quad |\mathcal{S}_r| = \Delta N_r^{\cos} && \text{// } [N_{\mathrm{mask}}^{(r)}]\xrightarrow{\text{按余弦进度在时空二维随机抽子集}} [|\mathcal{S}_r|]\ \text{——选定本轮揭示的时空位置集合} \\
x_{i, s_{S_{\mathrm{inf}}}} &\sim \mathcal{N}(0, I_D) && \text{// } \mathcal{N}(0,I_D)\xrightarrow{\text{为 } i\in\mathcal{S}_r \text{ 独立采样初始噪声}} [D]\ \text{——初始化本轮选中位置的反向去噪起点} \\
x_{i, s_{k-1}} &= \frac{1}{\sqrt{\tilde{\alpha}_k}}\!\left(x_{i,s_k} - \frac{1-\tilde{\alpha}_k}{\sqrt{1-\bar{\alpha}_{s_k}}}\,\epsilon_\theta(x_{i,s_k}, s_k, z_i^{(r)})\right) + \tau\sigma_{s_k}\delta && \text{// } [D]\oplus[d_s]\oplus[d]\xrightarrow{\text{轻量 MLP 头沿重采样步 } k:S_{\mathrm{inf}}\to 1 \text{ 迭代}} [D]\ \text{——}\delta{\sim}\mathcal{N}(0,I_D)\text{（}k{=}1\text{ 时 }\sigma_{s_1}{=}0\text{），以温度 } \tau \text{ 调离散度} \\
\hat{x}_i^{(r+1)} &= \begin{cases}x_{i,0}, & i\in\mathcal{S}_r \\ \hat{x}_i^{(r)}, & i\notin\mathcal{S}_r\end{cases},\quad m_i^{(r+1)} = \begin{cases}0, & i\in\mathcal{S}_r \\ m_i^{(r)}, & i\notin\mathcal{S}_r\end{cases} && \text{// } [N, D]\oplus[|\mathcal{S}_r|, D],\,[N]\xrightarrow{\text{仅将新生成的 } \mathcal{S}_r \text{ 写入对应槽位}} [N, D],\,[N]\ \text{——写回新生成潜向量并保持其余位状态} \\
\hat{X}_{1:T} &= \operatorname{Dec}_{\mathrm{VAE}}\!\left(\operatorname{Unflatten}_{T\times D\times h\times w}(\hat{x}^{(K_{\mathrm{iter}})})\right) && \text{// } [N, D]\xrightarrow{\text{重排为 } [T, D, h, w] \text{ 后逐帧 VAE 解码}} [T, V, H, W]\ \text{——一次性输出全部 } 44 \text{ 天三维气象场}
\end{aligned}$$

- **轨道 B：中期高分辨率自回归滚动（主任务 $0.25^\circ$，$T=2$ 帧 $\times 12\text{h} = 24\text{h}$，遵循默认每帧 $1$ 轮规则即对 $2$ 帧窗执行 $K_{\mathrm{iter}}=2$ 轮跨时空解掩码，温度 $\tau=1.0$）**。在 $0.25^\circ$ 下连续 VAE 将 $69\times 721\times 1440$ 空间下采样 $16$ 倍至 $256\times 45\times 90$（$M=4050, N=8100, D=256$ 投影至 $d=1024$）；记自回归滚动步为 $u=0,1,\dots$ 且起始输入为初始观测场 $X_0^{(0)} := X_0$，每轮滚动以与轨道 A 结构同构、在 $0.25^\circ$ 上独立单阶段训练的 $\operatorname{Enc}_{\mathrm{bi}}/\operatorname{Dec}_{\mathrm{bi}}$ 与 $\epsilon_\theta$ 对全掩码两帧窗执行相同的 $K_{\mathrm{iter}}=2$ 轮跨时空解掩码采样流程（记作算子 $\operatorname{UnmaskSample}_{K_{\mathrm{iter}}=2}$），解码出未来 $24$ 小时物理场后取第 $2$ 帧回填作下一轮初始条件 $X_0^{(u+1)}$[^src-omnicast]：

$$\begin{aligned}
c^{(u)} &= \operatorname{Flatten}_{45\times 90}\!\left(\operatorname{Enc}_{\mathrm{VAE}}(X_0^{(u)})\right) && \text{// } [69, 721, 1440]\xrightarrow{\text{空间 } 16\times \text{ 编码并展平}} [4050, 256]\ \text{——第 } u \text{ 轮滚动的初始场条件序列} \\
\hat{x}^{(u)} &= \operatorname{UnmaskSample}_{K_{\mathrm{iter}}{=}2}\!\left(c^{(u)};\,\tau{=}1.0\right) && \text{// } [4050, 256]\xrightarrow{\text{投影至 } d{=}1024\text{ 并按与轨道 A 同构的流程执行 } K_{\mathrm{iter}}{=}2 \text{ 轮解掩码采样}} [8100, 256]\ \text{——联合生成未来 } T{=}2 \text{ 帧全部 } 8100 \text{ 个潜向量} \\
\hat{X}_{1:2}^{(u)} &= \operatorname{Dec}_{\mathrm{VAE}}\!\left(\operatorname{Unflatten}_{2\times 256\times 45\times 90}\!\left(\hat{x}^{(u)}\right)\right) && \text{// } [8100, 256]\xrightarrow{\text{重排为 } [2, 256, 45, 90] \text{ 后逐帧 VAE 解码}} [2, 69, 721, 1440]\ \text{——还原未来 } 24 \text{ 小时两帧高分辨率物理场} \\
X_0^{(u+1)} &:= \hat{X}_{2}^{(u)} && \text{// } [\bcancel{2}, 69, 721, 1440]\xrightarrow{\text{切片取末帧 } t{=}2} [69, 721, 1440]\ \text{——将最新预报帧回填为下一轮自回归初始条件}
\end{aligned}$$

## 与既有工作的关系

在非量化连续掩码生成路线中，OmniCast 直接沿用了 [[masked-autoregressive-model|MAR]] 与 [[diffusion-loss|Diffusion Loss]] 的「双向掩码主干 + 逐 token 轻量扩散头」设计，但面向高维物理时序场在四个设计轴上作了实质调整[^src-2406-11838-mar][^src-omnicast]：

| 设计轴 | OmniCast | [[masked-autoregressive-model\|MAR]]（含 [[diffusion-loss\|Diffusion Loss]]） |
|---|---|---|
| 建模对象与条件形态 | 多帧未来大气潜序列 $X_{1:T}$，始终以编码初始场 $c$ 为前置条件[^src-omnicast] | 单张图像二维潜块序列，无条件或以类别嵌入作分类器自由引导[^src-2406-11838-mar] |
| 潜空间压缩与通道压力 | 延续连续空间 VAE 且仅做逐帧空间 $16\times$ 下采样（不压缩时间维）；针对 69 通道气象场回避离散化在百通道示例下高达 $\sim 3938:1$ 的压缩失真（取潜维 $D=1024/256$）[^src-omnicast] | RGB 三通道图像，采用 16 倍空间下采样的连续 KL 正则化 VAE（KL-16，重建质量指标 FID $1.43$）[^src-2406-11838-mar] |
| 辅助确定性头 | 仅在训练期前 10 帧施加指数衰减 MSE 辅助损失，兼顾近端精度与远期不确定性[^src-omnicast] | 纯扩散损失（MAR 消融显示连续 token 直接做确定性 $L_2$ 回归会严重退化，生成 FID $>100$）[^src-2406-11838-mar] |
| 推理策略与尺度适应 | S2S 全序列 44 轮时空随机解掩码（$\tau=1.3$），中期改回 2 步 12h 自回归滚动（$\tau=1.0$）[^src-omnicast] | 单图固定 64–256 步随机顺序渐进解掩码，按 token 级温度调控质量与多样性权衡[^src-2406-11838-mar] |

## 证据

论文在 S2S 基准 ChaosBench（1979–2020 训、2022 测，1–44 天）、中期基准 WeatherBench2（1979–2018 训、2020 测，2–14 天）及计算效率测算上报告如下实证结果（均采用作者报告口径）[^src-omnicast]：

1. **定位与主结论**：在 S2S 尺度，OmniCast 前 10 天的均方根误差（RMSE）与多尺度结构相似性（SSIM）以及前 15 天的连续分级概率评分（CRPS）略逊于强基线，但第 10 天后确定性精度追平欧洲中心次季节业务数值集合基线 ECMWF-ENS（位列参评模型前二）、第 15 天后概率评分超越 ECMWF-ENS，全程保持最低绝对偏差与领先的频谱物理一致性（谱散度 SDIV 与谱残差 SRES）；在中期尺度与欧洲中心业务数值集合基线 IFS-ENS 相当而略逊于全网格扩散模型 GenCast，但在 $0.25^\circ$ 与 $1.0^\circ$ 下生成 15 天预报分别仅需 29 秒与 11 秒（A100），较 GenCast 的 480 秒（TPUv5）与 224 秒（A100）提速约 16–20 倍；生成主干训练在 32 块 A100 上 4 天单阶段（直接于目标分辨率）完成（对比两阶段跨分辨率预训练微调的 GenCast 在 32 块 TPUv5e 上 5 天、混合神经物理环流模型 NeuralGCM 在 128 块 TPUv5e 上 10 天）[^src-omnicast]。
2. **真实涨点归因**：在 S2S 850 hPa 温度变量（T850）上开展的四项消融依次定位了关键组件贡献——其一，去掉辅助 MSE 导致近端精度明显退化（误差上升），而全帧施加 MSE 会把混沌期拉向均值模糊，仅前十帧指数衰减监督最佳；其二，短序列自回归训练虽在近端占优，但拉长至 S2S 后因误差累积劣于 44 帧全序列联合训练；其三，逐帧自回归或整帧随机解掩码均造成集合离散度不足（欠离散），时空全随机顺序引入的随机性同步拉升离散度与综合指标；其四，采样温度 $\tau\le 1.0$ 欠离散、$\tau=1.5$ 因过度离散偏离均值而拉高 RMSE 与 CRPS 误差，$\tau=1.3$ 综合最优[^src-omnicast]。
3. **证据缺口与负结果**：第一，S2S 基准因算力代价未跑 GenCast 与混合神经物理模型 NeuralGCM，亦因输入输出为日均值口径不兼容而排除深度学习 S2S 基线 FuXi-S2S，且从评测曲线可见 S2S 尺度集合离散技巧比（SSR）整体仍低于 $1$（约 $0.6\text{–}0.8$ 区间）；第二，中期高分辨率仍须回退 2 步 12h 自回归滚动而非全序列联合生成，且整体略落后于 GenCast、未测试频谱指标；第三，正文缺少连续 VAE 下采样倍率/潜维消融、扩散采样步数敏感性与单变量重建误差分析，$1.0^\circ$ 中期测速设置与 100 年长期推演稳定性细节亦未在正文展开[^src-omnicast]。

## 论文自述边界

- **VAE 重建与主干容量的内在权衡**：论文结论指出，连续 VAE 压缩质量与掩码生成 Transformer 建模能力之间的权衡仍需系统研究，编码重建误差会约束预报细节上限[^src-omnicast]。
- **逐 token 生成目标待增强**：作者在结论提出未来需探索更先进的生成式目标以强化当前逐 token 扩散头[^src-omnicast]。
- **短期与长程的训练序列权衡**：论文在 S2S 实验与序列长度消融中明确承认，面向长序列联合训练会使模型在近端（第 10 天内）预报精度略逊于专注短期的小步长模型[^src-omnicast]。

## 相关页面

- [[source-omnicast]] — 论文源摘要：轻量版核心算子配方、实验三行判词与出版元信息。
- [[masked-autoregressive-model|MAR]] — 同构迁移来源：提供随机顺序双向掩码自回归框架（四轴设计对比见上节）。
- [[diffusion-loss|Diffusion Loss]] — 核心损失算子：提供无量化连续 token 分布建模的逐 token AdaLN 扩散头与温度采样。
- [[masked-generative-modeling|掩码生成建模]] — 所属范式：迭代并行解掩码在多变量连续物理场上的典型实例。
- [[subseasonal-to-seasonal-forecasting|S2S 次季节到季节预测]] — 所属问题类：面向 2–6 周可预测性过渡区的跨时空联合预测方案。
- [[latent-diffusion-models|潜扩散模型]] — 底层框架：通过连续空间 VAE 降维解决高分辨率网格扩散的计算瓶颈。
- [[mae|MAE]] — 骨干结构：双向编码器仅读可见序列、解码器补回掩码占位符的非对称结构来源。
- [[graphcast|GraphCast]] — 同槽位互斥（中期/S2S）：基于图神经网络的确定性自回归天气模型，S2S 长程易累积滚动误差。
- [[source-climax|ClimaX]] — 同组前序工作：采用逐预报时效直接预测的基础模型，未引入多帧联合扩散生成。
- [[cirt|CirT]] — 同槽位互斥（S2S）：用球面几何与频域注意力直接预测 2–6 周时间平均态，而非瞬时时刻联合概率轨迹。
- [[climatear|ClimateAR]] — 同槽位互斥（概率气候）：采用离散 VQ 分词与粗到细多尺度自回归，与本页连续 VAE 加随机掩码生成路线相对。
- [[weather-foundation-model|天气基础模型]] — 所属领域综述：跨尺度与多任务气象大模型谱系总览。

> 出版：NeurIPS 2025（第 39 届）；arXiv:2510.18707v1（2025-10-20）；Tung Nguyen、Tuan Pham、Troy Arcomano、Veerabhadra Kotamarthi、Ian Foster、Sandeep Madireddy、Aditya Grover（UCLA / UCI / Argonne National Laboratory / Allen Institute for AI）。

[^src-omnicast]: [[source-omnicast]]
[^src-2406-11838-mar]: [[source-2406-11838-mar]]

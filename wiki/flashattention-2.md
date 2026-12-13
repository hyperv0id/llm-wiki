---
title: "FlashAttention-2：非矩阵乘开销削减与线程块/线程束工作划分"
type: technique
tags:
  - attention
  - efficient-attention
  - gpu-kernel
  - gpu-memory-hierarchy
  - online-softmax
  - parallelism
created: 2026-12-13
last_updated: 2026-12-13
source_count: 1
confidence: medium
status: active
---

# FlashAttention-2

FlashAttention 用分块与在线 softmax 把注意力的额外显存从二次降到线性，但它本身的实测算力仍停在 A100 理论峰值的 25–40%，与同代矩阵乘的 80–90% 差出一截。差距既不在数学也不在访存模型：一部分时间花在指数、逐元素缩放这类非矩阵乘运算上，而 GPU 为矩阵乘配了专用单元，非矩阵乘指令的吞吐比矩阵乘低约 16×；另一部分耗在工作划分上，要么线程块数量不够填满片上多处理器，要么线程束之间靠共享内存来回搬运分片结果。FlashAttention-2 保留前作的输出、分块方式与线性额外显存，只重排执行：把分母归一化推迟到循环末尾、只保留一个 logsumexp，把前向与反向沿序列长度维再切一层并行，并把线程束内部的工作从按 K/V 切分改为按 Q 切分。论文在 A100 80GB 上报告注意力算子相对 FlashAttention 快 1.7–3.0×，前向达理论峰值 73%、反向 63%，端到端训练 225 TFLOPs/s（72% 模型 FLOPs 利用率）[^src-flashattention-2]。

## 问题定位

前作的效率缺口可以从两组数字看出来：A100 的 FP16/BF16 矩阵乘理论上限为 312 TFLOPs/s，非矩阵乘 FP32 只有 19.5 TFLOPs/s，因此每个非矩阵乘 FLOP 的实际代价约为矩阵乘 FLOP 的 16 倍；而 FlashAttention 的前向只跑到峰值的 30–50%、反向 25–35%，同期优化过的矩阵乘能到 80–90%[^src-flashattention-2]。要在算子内部保持高吞吐，就得把时间尽量留给矩阵乘 FLOPs[^src-flashattention-2]。

工作划分的两种失效方式各对应一处结构约束[^src-flashattention-2]：

- **占用率不足**。前作一个线程块处理一个注意力头，线程块总数为 batch × 头数，而 A100 有 108 个 SM；长序列训练时 batch 往往很小，线程块数达不到这个量级，算力闲置。
- **共享内存搬运**。线程块内部把 K、V 切给 4 个线程束（split-K），每个线程束的打分行片只能乘上与自己对应的 V 分片，四份部分和必须写共享内存、屏障同步、再相加，前向因此被共享内存的读写拖慢。

## 三条改动

| 设计轴 | FlashAttention | FlashAttention-2 | 换掉的开销 |
|---|---|---|---|
| softmax 归一化与反向统计量 | 每个 K/V 块都把输出块按当前分母逐元素除一次；反向另存行最大值与指数和 | 输出块全程未归一化，每轮只乘一个标量折算基准，循环末尾除一次；只存两者的合成量 logsumexp | 每轮一次 $[B_r, d]$ 的逐元素除法，以及一条 $[N]$ 统计量的写回与读回 |
| 并行维度 | (batch, 头) | (batch, 头) 加序列长度：前向按行块、反向按列块 | 长序列小 batch 下的 SM 空转；反向 dQ 用原子加跨块累加 |
| 线程束内切分 | split-K：切 K、V，分片部分和经共享内存相加 | split-Q：切 Q，每个线程束独占一段输出，线程束间不通信 | 跨线程束的共享内存写入、屏障与求和 |

三处都不改结果：输出仍等于 $\operatorname{softmax}(QK^{\top})V$，FLOPs 仍为 $O(N^2 d)$，额外显存仍为 $O(N)$[^src-flashattention-2]。因果掩码的规则由分块结构直接给出：列下标全部大于行下标的块（长序列下约占一半）整块跳过，行下标严格小于列下标的块不加掩码，于是每行只对一个块施加掩码[^src-flashattention-2]。

## 前向数据流与维度变换

> **维度符号**：$N$ 序列长度；$d$ 单头通道维；$B_r$ 行块大小、$B_c$ 列块大小，$T_r = N/B_r$、$T_c = N/B_c$；$\tau$ 为 softmax 缩放（取 $1/\sqrt{d}$，论文为记号简洁在算法中省略，本页保留）。形状记作 $[\text{行}, \text{列}]$；$m_i$、$\ell_i$ 为逐行 running max 与指数和，$\tilde O_i$ 为未归一化输出块，$L_i$ 为逐行 logsumexp。

### Stage 1 · 装入行块，输出块保持未归一化

每个行块独占一个线程块，整段计算只与自己的统计量和自己的输出块打交道[^src-flashattention-2]。

$$\begin{aligned}
Q_i &\xrightarrow{\text{HBM}\to\text{SRAM}} [B_r, d] && \text{// } i = 1..T_r\ \text{——行块之间不通信，可独立调度到不同线程块}\\
\tilde O_i^{(0)},\ \ell_i^{(0)},\ m_i^{(0)} &= \mathbf{0}_{[B_r, d]},\ \mathbf{0}_{[B_r]},\ -\infty_{[B_r]} && \text{// } \text{初值——}\tilde O \text{ 此后一直不除分母，只在循环末尾归一化一次}
\end{aligned}$$

### Stage 2 · 列块打分与局部统计

内层循环逐个装入 K、V 的列块，打分、取 running max、指数化、累计分母全部在片上完成[^src-flashattention-2]。

$$\begin{aligned}
K_j, V_j &\xrightarrow{\text{HBM}\to\text{SRAM}} [B_c, d] && \text{// } j = 1..T_c\ \text{——每个列块只从 HBM 读一次}\\
S_i^{(j)} &= \tau\, Q_i K_j^{\top} && \text{// } [B_r, \bcancel{d}]\times[\bcancel{d}, B_c]\to[B_r, B_c]\ \text{——消去 } d\text{，行块对列块的打分}\\
m_i^{(j)} &= \max\!\left(m_i^{(j-1)},\ \operatorname{rowmax}(S_i^{(j)})\right) && \text{// } [B_r, B_c] \xrightarrow{\text{沿 } B_c \text{ 维逐行取最大}} [B_r]\ \text{——running max 只增不减}\\
\tilde P_i^{(j)} &= \exp\!\left(S_i^{(j)} - m_i^{(j)}\right) && \text{// } [B_r, B_c]\ \text{逐元素——减去新基准，防止指数上溢}\\
\ell_i^{(j)} &= e^{m_i^{(j-1)} - m_i^{(j)}}\,\ell_i^{(j-1)} + \operatorname{rowsum}\!\left(\tilde P_i^{(j)}\right) && \text{// } [B_r, B_c] \xrightarrow{\text{沿 } B_c \text{ 维逐行求和}} [B_r]\ \text{——旧分母换到新基准后与新块相加}
\end{aligned}$$

### Stage 3 · 输出更新：分母不进更新式

前作在此处写的是 $\operatorname{diag}(\ell_i^{(j)})^{-1}(\cdots)$，即每轮把整个输出块除以当前分母，多出 $B_r d$ 次非矩阵乘除法；FlashAttention-2 把除法留到循环外，旧输出只用标量折算基准[^src-flashattention-2]。

$$\begin{aligned}
\tilde O_i^{(j)} &= e^{m_i^{(j-1)} - m_i^{(j)}}\,\tilde O_i^{(j-1)} + \tilde P_i^{(j)} V_j && \text{// } [B_r, \bcancel{B_c}]\times[\bcancel{B_c}, d]\to[B_r, d]\ \text{——旧输出乘标量、新块矩阵乘后相加，}[B_r, d]\text{ 上不做逐元素除法}
\end{aligned}$$

### Stage 4 · 循环收尾：一次归一化，写回一个 logsumexp

$$\begin{aligned}
O_i &= \operatorname{diag}\!\left(\ell_i^{(T_c)}\right)^{-1}\tilde O_i^{(T_c)} && \text{// } [B_r, d]\ \text{逐行乘 } 1/\ell_i^{(T_c)}\ \text{——整段循环只做这一次除法}\\
L_i &= m_i^{(T_c)} + \log \ell_i^{(T_c)} && \text{// } [B_r]\ \text{——最大值与指数和压成一条 logsumexp，写回 HBM 供反向使用}\\
O_i,\ L_i &\xrightarrow{\text{SRAM}\to\text{HBM}} [B_r, d],\ [B_r] && \text{// } \text{——前向只留下输出与这一个统计量，没有 } N^2 \text{ 大小的中间矩阵}
\end{aligned}$$

论文说明正确性证明与前作的归纳证明相同，因此未重复给出；行块遍历完 $T_c$ 个列块后，$\tilde O_i^{(T_c)}$ 的每一行就是全部列块的指数加权和，除以 $\ell_i^{(T_c)}$ 即为完整 softmax，中间任何一步都不做近似[^src-flashattention-2]。

## 反向数据流

反向与前作同构，改动集中在一处：前向只存 logsumexp，反向据此一步还原归一化概率，不必先用行最大值指数化、再除以指数和[^src-flashattention-2]。列块在外层、行块在内层，dK、dV 在片上累加，只在列块循环结束时写回 HBM[^src-flashattention-2]。

$$\begin{aligned}
D_i &= \operatorname{rowsum}(dO_i \circ O_i) && \text{// } [B_r, d] \xrightarrow{\text{逐元素相乘后沿 } d \text{ 维逐行求和}} [B_r]\ \text{——把对 } N \text{ 维的行规约改写成 } d \text{ 维点积}\\
S_i^{(j)} &= \tau\, Q_i K_j^{\top} && \text{// } [B_r, \bcancel{d}]\times[\bcancel{d}, B_c]\to[B_r, B_c]\ \text{——分块重算，不存 } N^2 \text{ 注意力矩阵}\\
P_i^{(j)} &= \exp\!\left(S_i^{(j)} - L_i\right) && \text{// } [B_r, B_c]\ \text{逐元素——一个 logsumexp 直接给出归一化概率}\\
dV_j &\leftarrow dV_j + P_i^{(j)\top} dO_i && \text{// } [B_c, \bcancel{B_r}]\times[\bcancel{B_r}, d]\to[B_c, d]\ \text{——片上累加，列块循环结束才写 HBM}\\
dP_i^{(j)} &= dO_i V_j^{\top} && \text{// } [B_r, \bcancel{d}]\times[\bcancel{d}, B_c]\to[B_r, B_c]\ \text{——注意力概率矩阵上的上游梯度}\\
dS_i^{(j)} &= P_i^{(j)} \circ \left(dP_i^{(j)} - D_i\right) && \text{// } [B_r, B_c]\ \text{逐元素——softmax 雅可比的展开式}\\
dQ_i &\leftarrow dQ_i + \tau\, dS_i^{(j)} K_j && \text{// } [B_r, \bcancel{B_c}]\times[\bcancel{B_c}, d]\to[B_r, d]\ \text{——查询块梯度累加，跨列块线程块用原子加合并}\\
dK_j &\leftarrow dK_j + \tau\, dS_i^{(j)\top} Q_i && \text{// } [B_c, \bcancel{B_r}]\times[\bcancel{B_r}, d]\to[B_c, d]\ \text{——键块梯度片上累加，列块循环结束写回 HBM}
\end{aligned}$$

多查询与分组查询注意力（MQA / GQA）不需要真的把 K、V 头复制出来，而是按索引隐式复用同一份键值；反向则要把被隐式复制的各头上 dK、dV 累加起来[^src-flashattention-2]。

## 并行与线程束划分

### 线程块：沿序列长度再切一层

前作的线程块数等于 batch × 头数，一个线程块处理一个头；块数足够多（约 80 以上）时能铺满 A100 的 108 个 SM，长序列小 batch 时铺不满[^src-flashattention-2]。前向的外层循环（遍历行块）本身就是 embarrassingly parallel，FlashAttention-2 让每个线程块负责一个行块，块与块之间无需通信；循环次序也一并调换成外层走行块、内层走列块，论文指出这个做法与序列长度维并行最早由 Phil Tillet 在 Triton 实现中提出并实现[^src-flashattention-2]。

反向的切分依据不同：列块之间唯一共享的计算是对 dQ 的更新，其余梯度都只属于本列块。于是反向同样沿序列长度并行，一个线程块负责一个列块，跨线程块的 dQ 累加用原子加完成[^src-flashattention-2]。

### 线程束：split-Q 取代 split-K

一个线程块通常用 4 或 8 个线程束，线程块内部还要再分一次工[^src-flashattention-2]。

- **前作的 split-K**：把 K、V 切给 4 个线程束，Q 对全部线程束可见。每个线程束算出 $QK^{\top}$ 的一段列片，但只能乘上与自己对应的那片 V，四份部分和必须写进共享内存、屏障同步、再相加，输出才完整。这些共享内存读写是前向的直接开销[^src-flashattention-2]。
- **本作的 split-Q**：把 Q 切给 4 个线程束，K、V 对全部线程束可见。每个线程束算出 $QK^{\top}$ 的一段行片后，乘的是完整的 V，得到的就是自己那段输出，不需要与其他线程束交换部分和。跨线程束通信消失，共享内存读写随之减少[^src-flashattention-2]。
- **反向的线程束划分**：同样避开 split-K，但 Q、K、V、O、dO、dQ、dK、dV 之间的依赖比前向复杂，仍需要少量同步[^src-flashattention-2]。

块大小按 head 维与设备共享内存容量从 $\{64, 128\}\times\{64, 128\}$ 中手调：块越大，共享内存读写越少；但寄存器占用随块增长，超过阈值后寄存器溢出或共享内存装不下，kernel 无法启动。四个候选块尺寸靠手工挑选，论文把自动调优留作后续工作[^src-flashattention-2]。

## 证据

1. **定位与主结论**：这次改动不碰精度，只把同一精确注意力算法推到更接近矩阵乘的效率。A100 80GB 上，注意力算子相对 FlashAttention 快 1.7–3.0×（相对 Triton 实现 1.3–2.5×，相对 PyTorch 标准实现 3–10×），前向达理论峰值 73%、反向 63%；端到端训练 1.3B/2.7B GPT 比 FlashAttention 快 1.3×、比不使用 FlashAttention 的基线快 2.8×，达 225 TFLOPs/s 每卡（72% 模型 FLOPs 利用率）[^src-flashattention-2]。
2. **真实涨点归因**：论文没有逐条改动的消融表，三项改动的贡献只在 profiling 与运算计数层面归因——非矩阵乘开销、占用率、共享内存流量三者无法从报告的数字里分离。可单独核对的量是因果掩码整块跳过（长序列下约占一半的块）带来的 1.7–1.8× 加速，而这一项与三条改动无关，前作同样具备[^src-flashattention-2]。
3. **证据缺口与负结果**：完整测速只在 A100 80GB 上给出，H100 的 335 TFLOPs/s 是同一实现未使用 TMA 与四代 Tensor Core 的附注结果；全文只测吞吐，没有数值误差、收敛性或下游质量的对照；FLOPs 按公式计数而非实测，因果掩码下注意力项也未按一半折算，报告的利用率百分比依赖该计数口径。论文把序列长度维并行定位为 batch 与头数不足以铺满 SM 时的补充，因此该部分收益在两者已充足的设置下不存在[^src-flashattention-2]。

## 边界

改动的落点是单个注意力算子的执行层：HBM 与 SRAM 之间的搬运、SM 之间的线程块分配、线程块内部的线程束划分。分块大小、线程束数量与循环次序不进入数学定义，因此输出在数学上与前作等价，仍是无近似的精确注意力[^src-flashattention-2]。论文把块大小的自动调优、以及 H100 上 TMA 与四代 Tensor Core 的使用留给后续工作[^src-flashattention-2]。

## 相关页面

- [[source-flashattention-2]] — 源摘要。
- [[flash-attention|FlashAttention]] — 同槽位前作：同一套精确分块注意力，数学结果与 IO 复杂度不变，本页的分阶段数据流与它逐阶段对应，差别只在归一化时机与工作划分。
- [[paged-attention|PagedAttention]] — 跨槽位正交：作用于推理期 KV cache 的放置与共享，与本文在算子内部削减非矩阵乘开销、提升 SM 占用的工作划分不重叠。
- [[fast-weight-scaling-taxonomy|Fast-Weight Scaling 分类法]] — 跨槽位正交：该分类法按缩放策略与路由拓扑给高效注意力分层，本文不改依赖集合与数学结果，落在这组坐标轴之外。

[^src-flashattention-2]: [[source-flashattention-2]]

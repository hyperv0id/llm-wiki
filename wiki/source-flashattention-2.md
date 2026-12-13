---
title: "FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning"
type: source-summary
tags:
  - attention
  - efficient-attention
  - gpu-kernel
  - gpu-memory-hierarchy
  - parallelism
created: 2026-12-13
last_updated: 2026-12-13
source_count: 1
confidence: medium
status: active
---

# FlashAttention-2

FlashAttention 把注意力的中间矩阵留在片上、把额外显存从二次降到线性，但它本身的实测算力只有 A100 理论峰值的 25–40%（前向 30–50%、反向 25–35%），与同代矩阵乘的 80–90% 有明显距离[^src-flashattention-2]。差距不出在数学或访存模型上，而出在工作划分：一部分时间花在指数、逐元素缩放这类非矩阵乘运算上，而 GPU 的非矩阵乘吞吐比矩阵乘低一个数量级以上；另一部分耗在并行度不足以填满片上多处理器，或者把分片结果反复写进共享内存再相加[^src-flashattention-2]。FlashAttention-2 不改输出、不改分块方式、也不改线性额外显存，只重排执行顺序：把 softmax 的分母归一化推到循环末尾、行最大值与指数和合并成单个 logsumexp，把前向与反向都沿序列长度维再切一层并行，并在线程束内部改按 Q 切分以省掉跨线程束求和[^src-flashattention-2]。这些改动让注意力算子相对 FlashAttention 快 1.7–3.0×，前向达到理论峰值的 73%、反向 63%[^src-flashattention-2]。

## 核心做法

三处改动都不改变输出，分别落在算法与执行两个层面：

- **把归一化推迟到循环末尾**。FlashAttention 每处理完一个 K/V 块，就把整个输出块除以当前累计分母，这一步是对输出块的逐元素除法；反向还要同时保存行最大值与指数和两个统计量。FlashAttention-2 让输出块始终保持未归一化，每轮只用新旧数值稳定基准之比这一个标量折算旧输出，整段循环结束后才除一次最终分母，并把两个统计量合成一个 logsumexp 写回，反向直接用这一个量还原归一化概率[^src-flashattention-2]。动机是 GPU 上的非矩阵乘指令吞吐远低于矩阵乘，减少这类逐元素运算就是减少主导耗时的部分[^src-flashattention-2]。
- **沿序列长度维增加一层并行**。前作把每个（batch, 头）交给一个线程块，长序列训练时 batch 或头数偏小，线程块数量填不满 GPU；FlashAttention-2 前向把输出按行块切给不同线程块，行块之间互不通信，反向按列块切，仅对需要跨块累加的 dQ 用原子加合并[^src-flashattention-2]。
- **线程束内改按 Q 切分（split-Q）**。前作在 4 个线程束之间切分 K、V 并让 Q 对全部线程束可见，每个线程束算出的打分行片只能乘上 V 的一个分片，各分片的部分和必须写进共享内存、同步、再相加；FlashAttention-2 改为切分 Q，K、V 对全部线程束可见，每个线程束的打分行片乘完整 V 就得到自己那段输出，线程束之间不需要通信[^src-flashattention-2]。反向同样避开按 K 切分，但因各输入与梯度之间的依赖更复杂，仍保留少量同步[^src-flashattention-2]。

## 证据

1. **定位与主结论**：输出与前作相同，收益全在效率——A100 80GB 上比 FlashAttention 快 1.7–3.0×（前向达峰值 73%、反向 63%），端到端训练 1.3B/2.7B GPT 快 1.3×（比无 FlashAttention 基线快 2.8×）[^src-flashattention-2]。
2. **真实涨点归因**：无逐项改动的消融，三项贡献仅作 profiling 归因；因果掩码整块跳过可单独核对出 1.7–1.8×，前作已具备[^src-flashattention-2]。
3. **证据缺口**：完整测速只在 A100 给出（H100 仅附注未用新指令的结果）；只测吞吐，未测数值误差或训练质量；FLOPs 按公式计数且因果掩码项未折半[^src-flashattention-2]。

## 相关页面

- [[flashattention-2|FlashAttention-2 机制页]] — 本源的去黑话推导：三条改动在前向、反向与线程束划分上的具体落点。
- [[flash-attention|FlashAttention]] — 瓶颈接力 $\Delta$：同一套精确分块注意力，输出与线性额外显存不变，只把残留的非矩阵乘开销与工作划分不足继续压缩。
- [[paged-attention|PagedAttention]] — 跨槽位正交：同样是注意力内核的工程化改造，但对象是推理期 KV cache 的放置与共享，与本文算子内部的工作划分不重叠。
- [[fast-weight-scaling-taxonomy|Fast-Weight Scaling 分类法]] — 跨槽位正交：该分类法按压缩与路由拓扑给高效注意力分层，本文不改依赖集合与数学结果，落在这组坐标轴之外。

> 出版：arXiv:2307.08691v1（2023-07，Preprint）；Tri Dao（Princeton University / Stanford University）。

[^src-flashattention-2]: [[source-flashattention-2]]

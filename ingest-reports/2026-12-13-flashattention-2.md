# Ingest 报告：flashattention-2

- **分级**：Tier 1 — FlashAttention 谱系的核心算子迭代，改动落在执行层面而非数学层面，且与既有 `source-dao-2022-flashattention` / `flash-attention` 构成同一算法的两代口径，需要独立机制页承载前向、反向与线程束划分的完整数据流。

## 创建

- `wiki/source-flashattention-2.md` — WHY：一源一页的摘要，承载「非矩阵乘开销 / 占用率 / 共享内存搬运」三处失效模式与三条改动的去黑话配方，供后续摘引。
- `wiki/flashattention-2.md` — WHY：Tier 1 机制页，需要分阶段 `aligned` 块表达「分母不进输出更新式」与 split-Q/split-K 的差异；表格放不进这两件事。

## 修改

- 无。本次按批次文件归属约束，未改动 `wiki/index.md`、`wiki/log.md` 及任何既有 `wiki/*.md`；共享页更新以提案形式随交付返回。

## 新建交叉链接（标明关系类型）

- [[flashattention-2]] ↔ [[flash-attention]]（同槽位 / 瓶颈接力 $\Delta$）：输出、FLOPs 阶数与额外显存均不变，瓶颈从 HBM 访存转移到非矩阵乘运算与线程块/线程束划分。
- [[flashattention-2]] ↔ [[paged-attention]]（跨槽位正交）：同为注意力内核工程化，本文动算子内部的工作划分，后者动推理期 KV cache 的放置与共享。
- [[flashattention-2]] ↔ [[fast-weight-scaling-taxonomy]]（跨槽位正交）：分类法按压缩与路由拓扑分层，本文不改依赖集合与数学结果，不落入其五维坐标。

## 核查备注（不写入 wiki 正文）

- 出处：`raw/flashattention-2.txt` 首部标注 arXiv:2307.08691v1（2023-07-17），仅 Tri Dao 一位作者，单位 Princeton CS / Stanford CS；故页尾出版行按 Preprint 记，不写 venue。
- 交叉链接落点：任务书写的是 `pagedattention`，仓库内实际存在的是 `wiki/paged-attention.md`，链接落到后者以避免断链；后续共享页更新也以该文件为准。
- 载体为文本转换稿，公式行存在转换噪声：`O^{(j)}` 更新式在前向推导与 Algorithm 1 中的 $-1$ 指数与括号位置不足以逐字符复现，正文按 online softmax 的标准形式（旧输出乘 $e^{m^{(j-1)}-m^{(j)}}$）书写，未在 wiki 正文讨论该处差异。
- 摘要写前作 25–40%（单一区间），Intro 分前向 30–50%、反向 25–35%；正文按 Intro 的分向口径引用，摘要区间在源摘要首段保留。
- 速率区间的三种口径并存：摘要「约 2×」、§4 开头与 §4.1「1.7–3.0×（对 Triton 1.3–2.5×）」、§4.2 正文一处写作「compared to FlashAttention-2」实指 FlashAttention。页面按可核实口径取 1.7–3.0×，未复述排版级笔误。
- 未读 References、Appendix 与 Related Work；未照搬 Fig. 4–6 与 Table 1 的任何逐行数值，证据段只保留定性趋势与代表性量级。
- 两张 Fig. 4–6 的文本转换把图例与柱值混排（如 `9590 9693`），无法可靠读出逐设置数值，这也是一并放弃逐点核对的原因之一。

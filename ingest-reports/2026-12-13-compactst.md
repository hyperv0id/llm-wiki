# Ingest 报告：compactst

- **分级**：Tier 2 — 未引入新的算子原语（实例归一化、Top-1 路由、块化、线性混合、图移位、线性注意力均为已有积木），价值在「把小模型多域预训练这件事做成」的组合设计与容量-精度取舍，按技能规定轻量化入库，不为其内部拼装子模块新建 `technique` 页。

## 创建

- `wiki/source-compactst.md` — WHY：Tier 2 单源摘要页，记录去黑话后的三段算子配方（两级归一化 / 逐层粗化的时空混合 / 微调期私有参数）与三行实验判词，供领域聚合页矩阵挂行。

## 修改

- 无。按本次任务的文件所有权约束，未修改 `wiki/index.md`、`wiki/log.md` 或任何既有 `wiki/*.md`；新增页因此被 lint 报为孤立页面（warn，非 severe），待合并方补索引与回链后消除。

## 新建交叉链接（标明关系类型）

- [[source-compactst]] ↔ [[spatio-temporal-foundation-model-landscape]]（同槽位延伸）：两者同处「消除空间统计依赖」一支，CompactST 把整实例归一化拆成域级加逐节点级并加 Top-1 归一化器路由。
- [[source-compactst]] ↔ [[spatio-temporal-foundation-model]]（跨槽位正交，容量轴）：既有谱系按架构与适配机制分化，本条补充「极小容量换可部署性」这一正交轴。
- [[source-compactst]] ↔ [[large-scale-spatial-temporal-graph]]（瓶颈接力 $\Delta$）：小模型预训练瓶颈由容量不足转为节点混合的平方开销，低秩节点混合将其压成线性。
- [[source-compactst]] ↔ [[traffic-forecasting]]（实证复现对齐）：提供 DiDi 交通指数、SD 车流量等交通目标集上的 5% 少样本与零样本对照点。

## 核查备注（不写入 wiki 正文）

- 原始文件为双栏 PDF 转文本，图表区域文字与正文交错、Table 4 表体错行严重。因此正文只采用摘要与叙述文字中明确写出的百分比区间（见域 2.8%~32.9%、未见域 1.3%~3.6%），未逐行核对表体数值，也未照搬任何主表。
- 未读取 References（100% 禁读），未读取 Appendix 与 Related Work（后者仅通过目录行号确认边界）；方法段只读到复杂度分析为止，消融结论取自正文叙述。
- 出版信息采信正文首页信息（PVLDB 18(7): 2149-2158, 2025，doi 10.14778/3734839.3734851），未与 arXiv 预印本交叉核验（本环境未访问外部源）。
- 参数规模在摘要写「仅 300K」，可扩展性分析写「0.32M」，两处口径一致（约三十万），正文统一用「约三十万参数」表述，不重复罗列。
- `python3 scripts/lint.py --text --fail-on-severe wiki/source-compactst.md` 返回 severe 0、warn 1（孤立页面，见上），exit 0。

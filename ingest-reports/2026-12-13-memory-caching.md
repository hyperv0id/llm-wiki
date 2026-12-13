# Ingest 报告：memory-caching

- **分级**：Tier 2 — 不引入新算子，把既有循环记忆（线性注意力递推、深度记忆 Titans）的段末状态缓存下来再做加权聚合，属于已有积木的新组合；按规则只建 `source-<slug>.md`，不为 GRM / Memory Soup / SSC 建独立 `technique` 页，跨文对照落到既有概念页矩阵。

## 创建
- `wiki/source-memory-caching.md` — WHY：该源此前无任何页面；Tier 2 需要一页讲清「段末快照 + 四种聚合」的去黑话配方与三行实验判词，并作为 `kv-cache-compression`、`linear-attention-rnn-form` 两个既有页的反向链接入口。

## 修改
- 无（本次受限于文件所有权，未改动 `wiki/index.md`、`wiki/log.md` 及任何既有 `wiki/*.md`；index 条目与共享页更新以提案形式返回给主流程）。

## 新建交叉链接（标明关系类型）
- [[source-memory-caching]] ↔ [[kv-cache-compression]]（同槽位互斥）：两者都在为长上下文的「历史」划内存预算，KV 压缩在 post-RoPE 原始 KV 上做重要性筛选与驱逐，本页缓存的是循环记忆的压缩快照，读取对象是段级状态而非单个 token。
- [[source-memory-caching]] ↔ [[linear-attention-rnn-form]]（瓶颈接力 $\Delta$）：本页直接以 $M_t = M_{t-1} + v_t k_t^{\top}$ 为基底，接力点在其固定容量，用段末快照把状态数从一份抬到随段数增长。
- [[source-memory-caching]] ↔ [[selective-ssm]]（跨槽位正交）：S6 的输入依赖选择作用于时间常数与读写通道（$\Delta/B/C$ 输入函数化），SSC 的选择作用于历史段（记忆块路由），槽位不同。

## 核查备注（不写入 wiki 正文）

- **出处与版本**：`raw/memory-caching.txt` 首行标注 arXiv:2602.24281v1 [cs.LG] 27 Feb 2026，共 6 作者（Behrouz、Li、Deng、Zhong、Razaviyayn、Mirrokni）。arXiv 编号落在 2602（2026-02），本页按原文自标写为 2026-02 Preprint，未做外网核对（无网络证据，也未确认是否已正式发表）。作者单位在原文仅以数字上标与通讯邮箱呈现，上标与机构名的对应关系在文本转换后不可靠，故页面出版行只列作者，不写机构。
- **消融表的 `- Shared u and q` 行数值全为 `00.0`**（Titans GRM 与 SSC 两组共 6 个单元格），与其作为「共享 $u,q$ 投影」对照行的语义不符，疑为占位符或转换缺陷。该行未作为论据使用，正文涨点归因只取 `- Context-dependent`、`- Gating`、`- Linear Memory` 三行。
- **`- Gating` 与 `- Context-dependent` 两行的检索精度差距处在噪声量级**（一个把门控系数换成常数、一个让打分只看当前 token），故正文未宣称「掉点最狠的是某一个组件」，改写为两者都明显下滑、增益来自选择性的段加权。若后续需要精确归因，须回原文或作者代码确认两行的确切定义。
- **未读区间**：References 与 Appendix 全程未读；正文只切取 Abstract、Method（第 3 节及其 4 个变体小节）、5.6 消融与 6 结论。5.1 语言建模段的 Table 1 明细未逐行核对，仅取「各变体相对各自基底一致提升」的定性表述。
- **`lint.py --text --fail-on-severe` 结果**：0 severe，1 warn（`source-memory-caching` 孤立页面，因为 `wiki/index.md` 与其他页面的反向链接不在本次允许写入的范围内）。

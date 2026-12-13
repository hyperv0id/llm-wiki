# Ingest 报告：attention-sink-native-moe

- **分级**：Tier 2（常规方法 / 已有积木的新组合）。论文的分析部分不引入新算子——它把已有的 Sink Attention（GPT-OSS 的可学习 sink 偏置）与 Gated Attention（Qwen3-Next 的 head-specific sigmoid 门控）用一条代数恒等式联系起来，训练部分的收益来自 MoE 领域的辅助负载均衡损失（Shazeer et al. / Fedus et al. 谱系）搬到注意力头上，并借 DeepSeekMoE 的共享专家/路由专家分工处理微调场景。因此按 Tier 2 轻量化入库：只建 `source-<slug>.md`，不为 Sink Attention、Gated Attention 或负载均衡损失这类内部拼装件新建 `source_count: 1` 的 `technique` 页，跨文对照留给既有 concept / technique 页的矩阵行。

## 创建
- `wiki/source-attention-sink-native-moe.md` — WHY：每份 `raw/` 源文件对应一个 source-summary。本页只保留「三种注意力统一成隐式门控 → 消除 sink 的几何收益 → 头重要性变异系数与辅助均衡损失 → 微调期的 head pinning 修正」这条主链，避免把论文的 §3.1 代数推导与 §5 跑分表复述成页面。

## 修改
- 无。按本次任务的写入边界，`wiki/index.md`、`wiki/log.md` 与既有 `wiki/*.md` 均未改动；需要落盘的索引条目、日志条目与四个共享页的增量改动以 `INDEX_ENTRY` / `LOG_SUMMARY` / `SHARED_PAGE_UPDATES` 形式随任务回执提交，由持有写权限的一方合入。

## 新建交叉链接（标明关系类型）
- [[source-attention-sink-native-moe]] → [[attention-sink]]（同一现象的重构）：把 sink 上分到的注意力读成逐头隐式门控 $1-A_{\text{sink}}$，而非待消除的冗余。
- [[source-attention-sink-native-moe]] → [[sdpa-output-gating]]（同构）：Qwen 的显式 head-specific sigmoid 门控与本页推出的隐式门控同形；本页补的是等价记法与几何解释，不新增门控形态。
- [[source-attention-sink-native-moe]] → [[mixture-of-experts]]（特例映射 / 同构）：论文主张多头注意力已满足「独立专家 + 路由」两要件，head collapse 归入 expert collapse 同一机制。
- [[source-attention-sink-native-moe]] → [[attention-entropy-collapse]]（跨槽位正交）：熵崩溃是单头内部注意力分布变尖，head collapse 是层内头间利用率失衡，两者层级不同，页面已显式写明互不蕴含，避免被后续检索误当同一现象。

## 核查备注（不写入 wiki 正文）

- **出处版本**：`raw/attention-sink-native-moe.txt` 首行标注 `arXiv:2602.01203v1 [cs.CL] 1 Feb 2026`，页脚又写 `Preprint. February 3, 2026`，两者相差两天；本页按 2026-02 记出版时间，未在正文展开该差异。
- **文本形态**：原文为双栏 PDF 转文本，两栏内容在 `pdftotext` 输出里逐行交错，公式（尤其式 3、式 4 附近的重排）与图表标题有跨栏混排；已只按语义核对，未逐字校对排版。
- **未读区间**：References（827 行起）全程未读；Appendix（A 的 value-drain 置零实验、B 的隐式/显式门控等价证明、C 的逐层头重要性、D 的 head pinning 分析）未读，正文凡依赖这些结论处均按论文正文自述转写，未补充附录数字。
- **未搬表**：Table 1（0.6B/1B/2B 从头训练）、Table 2（LLaMA3.1-8B 微调）均未照搬，证据段只留定性序关系与「平均提分 1 至 2 点」这一定性量级；未做表内均值验算或两位小数差值比对。
- **限制边界归属**：本页 `## 局限` 只保留论文 4.2 节明确自述的 head pinning。「隐式门控需算子返回 LSE，否则退回 eager 实现」是论文对实现障碍的处理方案，不是自述局限；「验证止于 2B 与单一微调数据集」属本页推断的适用范围。两条均只留本报告，不写入正文。
- **微调对象阵容**：微调实验用 Qwen3-4B、Qwen3-8B、LLaMA3.1-8B，并非同一参数量级；引用时不要写成「三个 7B 级模型」。
- **待后续复核**：(1) 论文未给 $\lambda$ 的敏感度扫描，也未在「去掉 sink」与「加门控」之间做等算力对照，因此「机制收益」与「均衡收益」的相对大小无法从现有数字拆分——若后续有同口径复现实验，应在 [[attention-sink]] 或 [[sdpa-output-gating]] 追加复现对齐条目。(2) `attention-entropy-collapse` 页当前只关联 2 篇源，本页与之是「不同失效层级」的对照而非支持关系，合入时不建议提高该页 confidence。

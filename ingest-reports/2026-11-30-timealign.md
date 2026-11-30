# Ingest 报告：Bridging Past and Future: Distribution-Aware Alignment for Time Series Forecasting (TimeAlign)

- **分级**：Tier 2（ICLR 2026；基于实例归一化 + 分块线性嵌入 + 残差 MLP + 反归一化等既有积木，在训练期增设参数独立的未来自重构分支并以线性投影、截断梯度、`GELU` 平滑铰链局部余弦及特征协方差外积 $L_1$ 对齐和逆比例动态加权约束中间隐态，未改写复杂度阶数或提出独立定理，且无对齐主干本身已接近强基线；不为其内部结构新建 `source_count: 1` 独立页，由现有 `[[latent-space-future-state-prediction]]` 接住谱系对比）

## 创建
- `wiki/source-timealign.md` — WHY：源文件轻量化摘要（`source_count: 1`），记录分布偏移导致低频偏置的矛盾、去黑话双支路与双粒度隐态对齐配方、三行实验判词（6/8 胜出但无对齐主干已近强基线、ETTh1/ETTh2 未赢、iTransformer 插件在 Weather/Solar 退化）及论文自述局限

## 修改
- `wiki/latent-space-future-state-prediction.md` — WHY：该技术页原有未建链的 `TimeAlign` 谱系占位，现补充正交设计决策轴二维对照矩阵与单阶段独立自重构 vs 两阶段共享潜动力学机制对比，`source_count` 1→2
- `wiki/instance-normalization.md` — WHY：将 12+ 篇源的对照整理为「作用位置 × 统计作用域 × 分布偏移应对机制 × 推理开销」二维决策矩阵，并补入 TimeAlign 保留前端历史 RevIN、以训练期未来自重构隐态锚点校准高频与分布特征的瓶颈接力 $\Delta$，`source_count` 12→13
- `wiki/direct-forecast.md` — WHY：将 DF 训练目标与表示校准升级收拢为二维正交对照矩阵并补入 TimeAlign（中间隐态对齐槽位），清理 `## Related` 裸链接逗号拼接，`source_count` 10→11
- `wiki/distdf.md` — WHY：将 `FreDF/DistDF/QDF/AliO/TimeAlign/ReNF` 收拢为作用槽位二维对照矩阵，明确两者同为 ICLR 2026 零推理开销分布感知方案的跨槽位正交关系（输出端联合分布 BW vs 隐层未来自重构锚点），`source_count` 5→6
- `wiki/worldts.md`、`wiki/world-model.md`、`wiki/jepa.md` — WHY：将正文中原有纯文本 `TimeAlign` 升级为 `[[source-timealign|TimeAlign]]` 双向链接，未改动既有论断与 `source_count`
- `wiki/index.md` — WHY：在 `## Sources` 按字母序插入 `[[source-timealign]]`，并同步更新 `[[latent-space-future-state-prediction]]` 一行摘要
- `wiki/log.md` — WHY：追加本次 Tier 2 ingest 记录

## 新建交叉链接（标明关系类型）
- [[source-timealign]] ↔ [[latent-space-future-state-prediction]]（谱系分支：单阶段独立未来自重构锚点 vs 两阶段共享编码潜动力学）
- [[source-timealign]] ↔ [[instance-normalization]]（瓶颈接力 $\Delta$：保留历史 RevIN，训练期以未来自重构隐态弥补跨窗口分布偏移与高频丢失）
- [[source-timealign]] ↔ [[direct-forecast]] / [[distdf]]（跨槽位正交：中间隐层分布对齐 vs 输出空间联合分布 BW 对齐）
- [[source-timealign]] ↔ [[source-alio]]（同槽位对比：均保留单次前向零推理开销，分别为隐态未来重构对齐 vs 跨滑窗重叠输出对齐）

## 核查备注（不写入 wiki 正文）
- 源文件取自 `https://arxiv.org/pdf/2509.14181`（arXiv:2509.14181v4 `[cs.LG]`，2026-03-25；首页标注 Published as a conference paper at ICLR 2026，附代码库 `https://github.com/TROUBADOUR000/TimeAlign`），通过 `pdftotext -layout` 转为不可变纯文本 `raw/2509.14181-timealign.txt`。
- 严格遵循模式 A 物理隔离（Reader 切片脱水 → Writer 全程不碰 `raw/` 落盘 → 独立只读 Reviewer 盲审经两轮修订后第 3 轮获 `PASS`），`scripts/lint.py --text --fail-on-severe` 返回 `0 severe / 0 warn`。
- 保留细节核查：论文 Fig. 3 将局部对齐记为余弦相似度而式 (4) 省略了显式 $L_2$ 归一化符号，式 (5) 外积维度为特征通道维 $D\times D$ 协方差（跨样本/分块平均）；按最小信息原则及「不纠结不影响机制理解的琐碎排版细节」原则，正文直接还原其实际算子语义，不写入挑刺碎语。

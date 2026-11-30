# Ingest 报告：Continuous Horizon Forecasting (arXiv:2611.13228)

- **分级**：Tier 1（具备独立数学结构与复杂度改写：以步长轴测度积分正式统一 REC/DIR/MS/CH 四类多步预测策略，将单点查询复杂度由 $O(H)$ 降至 $O(1)$ 并使解码参数与步长解耦，给出通用算子逼近定理与连续步长方差占优定理）

## 创建
- `wiki/source-continuous-horizon-forecasting.md` — WHY：源文件轻量化摘要（`source_count: 1`），概括离散策略困境、可分离双线性连续算子配方、三行实验判词与论文自述局限
- `wiki/continuous-horizon-forecasting.md` — WHY：Tier 1 独立机制页，完整记录四策略测度统一、术语口径对齐（LTSF 的 DF 对应 MS/MIMO 而非 DIR）、通用逼近与方差占优定理、分阶段 `aligned` 张量维度推导及消融真相

## 修改
- `wiki/direct-forecast.md` — WHY：扩展范式对照矩阵加入 Continuous Horizon（CH）列，阐明 DF=MS/MIMO 术语对齐及瓶颈接力 $\Delta$ 关系，更新 `last_updated` 与 `source_count`（9→10）
- `wiki/ar-vs-nar-decoding.md` — WHY：在决策轴对照表中新增「连续步长算子（CH）」行，并在路线演进段补充测度统一与 M4 Daily 边界，更新 `last_updated` 与 `source_count`（7→8）
- `wiki/nbeatsx.md` — WHY：补充同源作者（Olivares 等）从固定离散网格多项式/傅里叶基展开到实数步长可分离连续算子的同构与演化链接，更新 `last_updated` 与 `source_count`（1→2）
- `wiki/implicit-neural-representation.md` — WHY：补充时间序列连续步长查询作为跨领域同构应用（以双线性可分离结构支持离线缓存基矩阵），更新 `last_updated` 与 `source_count`（1→2）
- `wiki/index.md` — WHY：在 `## Sources` 与 `## Techniques` 按字母序插入 `[[source-continuous-horizon-forecasting]]` 与 `[[continuous-horizon-forecasting]]`
- `wiki/log.md` — WHY：追加本次 Tier 1 ingest 记录

## 新建交叉链接（标明关系类型）
- [[continuous-horizon-forecasting]] ↔ [[direct-forecast]]（瓶颈接力 $\Delta$）
- [[continuous-horizon-forecasting]] ↔ [[ar-vs-nar-decoding]]（同槽位互斥）
- [[continuous-horizon-forecasting]] ↔ [[nbeatsx]]（同构与演化）
- [[continuous-horizon-forecasting]] ↔ [[implicit-neural-representation]]（跨领域同构）

## 核查备注（不写入 wiki 正文）
- 源文件来自 `https://arxiv.org/pdf/2611.13228`（arXiv:2611.13228v1 `[stat.ML]`，2026-11-09），通过 `pdftotext -layout` 转为不可变纯文本落盘至 `raw/continuous-horizon-forecasting.txt`；论文为预印本且正文未提供开源代码链接。
- 严格遵循模式 A 物理隔离（Reader 切片脱水 → Writer 不碰 `raw/` 落盘 → 独立只读 Reviewer 盲审 2 轮修订后获 `PASS`），`scripts/lint.py` 返回 `0 severe / 0 warn`。

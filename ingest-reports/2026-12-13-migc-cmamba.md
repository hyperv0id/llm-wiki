# Ingest 报告：migc-cmamba

- **分级**：Tier 2（常规方法、已有积木的新组合）：主体是把序列成像、粒球聚类、Chebyshev 图卷积、选择性状态空间与通道级阈值补足拼在一起，没有任何新算子或新理论；按 Tier 2 轻量化入库，只建 `source-migc-cmamba.md`，不为其内部模块新建独立 `technique` 页。

## 创建

- `wiki/source-migc-cmamba.md` — WHY：一源一页承载论文的去黑话算子配方（多尺度热图 → MambaVision；粒球聚类 → 多粒度图 + Chebyshev 图卷积；BatchNorm 缩放因子阈值 → 跨域通道补足）与三条实验判词。

## 修改

- 无。仓库写入范围限于本页与本报；`wiki/index.md`、`wiki/log.md` 及既有 `wiki/*.md` 未改动（由主控合入），按合约在最终回复里提交 index 条目、log 摘要与共享页更新提案。

## 新建交叉链接（标明关系类型）

- [[source-migc-cmamba]] ↔ [[mamba]]、[[selective-ssm]]（同构/特例）：三条时序支路都复用选择性状态空间扫描；差异是主时序分支外包给图像域主干 MambaVision。
- [[source-migc-cmamba]] ↔ [[dst-mamba]]（同槽位互斥）：同为 Mamba 系交通预测，DST-Mamba 走序列域季节/趋势分解，本文走多尺度热图。
- [[source-migc-cmamba]] ↔ [[traffic-forecasting]]（跨槽位正交）：换的是「时序表示形态」与「空间图来源」两个槽位，成像分支不被粒球聚类替代。
- [[source-migc-cmamba]] ↔ [[traffic-forecasting-architecture-trends]]（同构/特例）：为「图先验 vs 数据驱动」矛盾的数据驱动一侧提供多粒度聚类实例。

## 核查备注（可选，不写入 wiki 正文）

- 取出切片：仅 Abstract、Introduction 末段（含四条贡献与三处挑战）、Methodology、Experiments 的 Setup/Ablation/Parameter Sensitivity/Conclusion 段。References（自 565 行起）与 Appendix A Related Work（自 611 行起）未读；正文多处把数据集说明、指标定义、基线清单、完整算法分别指向 Appendix B/C/D/E，本轮未核这些附录，故正文对这些内容只作范畴描述、不引具体数值。
- Main Table 1（RQ1 全量对比）与 Table 2（消融数值）未抄录、未逐行复核；正文只保留论文自述的定性结论与 Intro 给出的 PeMS-Bay RMSE 相对下降约 33.94% 这一代表量级（已按量级写为「约 34%」）。
- 出版信息取自论文首页与 ACM Reference Format：WWW '26（2026-04-13–17，Dubai），11 页，DOI 10.1145/3774904.3792359。venue 与 DOI 未对外部数据库交叉验证。
- 论文在贡献列表自述「granular-ball computation is employed in traffic flow prediction for the first time」，属作者主张、无外部佐证，正文未采信为事实。
- 论文公开代码地址在原文写作 `MIGC-CMmaba`（大小写不一致），未核实可达性，未写入正文。
- 消融缺失项（聚类半径/目标簇数、Chebyshev 阶数未单独消融）与「未报告参数量/时延」已按证据判词第 2、3 条写进 `## 证据`，属技能允许的「证据缺口」范畴；`## 局限` 只保留论文自述的后续工作方向。

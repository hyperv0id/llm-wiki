# Ingest 报告：PLMTrajRec

- **分级**：Tier 2（常规方法组合——把已有积木「BERT 主干 + LoRA 微调 + 文本提示 + 卷积流量特征 + 轻量插值」拼成稀疏轨迹补全流水线，未提出新算子或新的复杂度阶；因此只建 `source-<slug>.md`，不为 IF/AF 提示与路况传递机制单独建 `technique` 页。）

## 创建

- `wiki/source-plmtrajrec.md` — WHY：该源把「PLM + 提示」路线落到路网内稀疏轨迹补全这一具体任务上，需要一条可追溯的一手摘要页承载其去黑话配方与三行证据判词。

## 修改

- 无。按本次任务的文件所有权约束，未改动 `wiki/index.md`、`wiki/log.md` 及任何既有页面（含其他论文的 `source-*.md`），索引与日志条目以文本形式回传给上游写入。

## 新建交叉链接（标明关系类型）

- `[[source-plmtrajrec]]` ↔ `[[spatio-temporal-foundation-model]]`（同构/特例）：同属「冻结主干 + 低秩微调 + 提示」把语言模型迁到时空数据的骨架，该源把它收窄到路网内补全单任务。
- `[[source-plmtrajrec]]` ↔ `[[bigcity]]`（同槽位互斥）：两者在「语言模型主干 + 任务提示」槽位上选型一致，BIGCity 一套参数覆盖 8 个多任务、该源只做补全并额外引入区域车流卷积隐式提示。
- `[[source-plmtrajrec]]` ↔ `[[source-unitraj]]`（同槽位互斥）：UniTraj 显式剥离路网与地域先验以换跨区泛化，该源反向把路网嵌入与区域流量当输入先验，仅在单城小规模稠密数据上微调。
- `[[source-plmtrajrec]]` ↔ `[[road-network-representation-learning]]`（同构/退化特例）：路段嵌入退化为随机初始化向量按距离核加权求和，只作轨迹点的局部上下文，不学拓扑或路段功能属性。

## 核查备注（不写入 wiki 正文）

- **读取范围**：仅取 Abstract、Introduction 末段、Method（§3–§4）、Experiments 的 Setup/主表结论/Scalability/Zero-shot/Model Analysis（Ablation + Efficiency）。按最小信息原则未读 Related Work、References、Appendix（含提示模板示例、LFF 证明、数据集统计表、其余数据集扩展表），也未通读 §5.5 超参网格与 §6 Conclusion 原文；因此页面未写「作者自述局限」段——源文件未被确认含明确的适用边界陈述，宁可留空也不代作者归因。
- **出版信息**：首页标注 "39th Conference on Neural Information Processing Systems (NeurIPS 2025)"，作者与机构按首页署名与上标对应写入页尾。源文本中未出现 arXiv 编号，故页尾不写 arXiv 号，避免臆测。
- **口径待复核（不影响定性判词）**：§5.1 正文写「平均提升 16.51% / 9.35%」，未说明该平均是跨指标还是跨间隔聚合；页面只引用定性结论与代表性量级，未复述该百分比。
- **反证细节**：波尔图小数据集在 1 分钟间隔上 `+FT`（逐间隔 LoRA 微调）的 RMSE 反而略高于不微调版本，正文与 5.1 却表述为「进一步提升」；另 §5.1 给出的四档微调增益中波尔图小数据集仅 0.13%。此反转已作为「证据缺口与负结果」的定性判词写入正文，未做两位小数层面的比对。
- **未写入正文的工程数字**：效率表的总参数量、可训练参数占比、训练/推理耗时属于工程指标，按 source-summary schema 不落正文；正文只保留「参数高于轻量基线数倍、可训练约三分之一」这一量级表述。
- **路况提示的性质**：隐式提示的区域流量来自「所有区域与时段」的统计平均，属历史平均路况而非实时路况；论文未做实时输入对照消融，此项已作为证据缺口写入，未升级为对论文动机的批评。
- **结构门禁**：`scripts/lint.py --text --fail-on-severe wiki/source-plmtrajrec.md` 返回 severe 0；仅 1 条 warn「孤立页面（无其他页面链入）」，原因是本任务禁止修改 `wiki/index.md` 与其他页面，反向链接需由上游在写入索引与共享页更新后消除。

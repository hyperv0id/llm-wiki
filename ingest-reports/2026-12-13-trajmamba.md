# Ingest 报告：TrajMamba

- **分级**：Tier 2 — 常规方法 / 已有积木的新组合。编码骨架直接沿用 Mamba2 块，未改动选择性 SSM 递推结构或复杂度阶数；新增部分是「双支路 + 两段预训练」的装配方式与轨迹压缩的蒸馏目标，属常规拼装层面的贡献。

## 创建

- `wiki/source-trajmamba.md` — WHY：Tier 2 轻量入库，按 source-summary 骨架写去黑话算子配方与三行实验判词；内部拼装子模块（GPS-SSM / Road-SSM / 掩码生成器）未新建 `technique` 页，因其为常规原语组合、未改变复杂度阶数。

## 修改

无。本轮未改动 `wiki/index.md`、`wiki/log.md` 或任何既有 `wiki/*.md`（由主控进程统一挂载 index/log 与概念页矩阵）。

## 新建交叉链接（标明关系类型）

- [[source-trajmamba]] ↔ [[mamba]]（同构/退化特例）：以 Mamba2 块为编码骨架，仅替换选择参数来源。
- [[source-trajmamba]] ↔ [[selective-ssm]]（跨槽位正交）：选择性 SSM 为通用原语，本页只做双支路装配。
- [[source-trajmamba]] ↔ [[road-network-representation-learning]]（同槽位互斥）：同为「路段语义进模型」的槽位，但本方法不产出可复用路段嵌入。
- [[source-trajmamba]] ↔ [[spatio-temporal-foundation-model]]（瓶颈接力 Δ）：作者自述跨城市迁移不可行，零样本泛化缺口由 STFM 路线承接。

## 核查备注（不写入 wiki 正文）

- **出处口径**：raw 文本首页标注 NeurIPS 2025（39th Conference on Neural Information Processing Systems），正文用 `TrajMmaba` 拼写（PDF 提取或排版笔误），页内统一写作 TrajMamba。venue 与作者以首页信息为准，未做外部交叉核对。
- **评分口径未核**：正文称三项任务「平均提升 18.28% / 27.89% / 17.68%」，未说明分母是基线相对提升还是误差下降比例；wiki 正文因此改用定性表述（「误差下降两到四成」），未复述这三个百分比。
- **消融覆盖面**：消融表仅标注 Chengdu 数据集；`w/o Filter` 变体（移除停车段/同路段匀速点的规则预处理）在目的地预测 GPS 与到达时间估计上优于完整模型，`w/o KD` 在相似轨迹检索 Acc@1 上亦略优于完整模型。此两点作为负结果写入 `## 证据` 第 3 条，未在 `## 局限` 重复。
- **未读区间**：References（约 681–820 行）、NeurIPS 论文核查清单（约 824–1169 行）、Appendix（1170 行以后）及 Related Work（108–140 行）全部未读；主表逐行数值未抄录、未做两位小数差值或均值验算。
- **建页门槛复核**：「出行目的感知预训练」与「知识蒸馏轨迹压缩」各自只在本篇出现，未达到「≥ 2 篇论文复用或具独立数学结构」的独立建页门槛，故不建页。
- **孤立页面警告**：`lint.py` 报 1 条 warn（孤立即将因为 index 条目与上述四条反向链接出现而消解），非 severe。

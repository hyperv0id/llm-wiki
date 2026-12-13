# Ingest 报告：hutformer

- **分级**：Tier 2 — 常规方法、已有积木的新组合。窗口注意力与分段合并来自 Swin 式视觉层级编码器，跨尺度交叉注意力是 U-Net 侧向连接在非对齐序列上的改写，输入侧分段嵌入与时空位置编码在交通预测里已有先例；没有新算子、复杂度阶数变化或独立理论结果，故只建 `source-summary` 并提交聚合页矩阵行建议，不为内部子模块建独立 `technique` 页。

## 创建

- wiki/source-hutformer.md — WHY：该源首次把"1 天视距交通预测"当作独立设定处理，机制主线是"多尺度表征的生成与使用"，需要一页承载去黑话算子配方（分段线性投影 + 三路位置嵌入 → 窗口自注意力 + 相邻拼接合并 → 交叉注意力逐级细化）与三行判词，供聚合页引用。

## 修改

- 无。本轮遵守文件所有权约束，未编辑 `wiki/index.md`、`wiki/log.md`、任何既有 `wiki/*.md` 或 `research/*`；聚合页矩阵行以建议形式提交给编排方（见下）。

## 新建交叉链接（标明关系类型）

- [[traffic-forecasting]] ↔ [[source-hutformer]]（同槽位互斥）：任务槽位从 1 小时短期推到 1 天视距，与逐时隙图卷积的短期 STGNN 不共享同一视距设定。
- [[large-scale-spatial-temporal-graph]] ↔ [[source-hutformer]]（同槽位互斥·空间建模槽位）：可学习空间位置嵌入替代图卷积的平方级节点聚合，消融显示精度与显存同时占优，属"图算子 vs 嵌入表"二选一的同槽位竞争。
- [[traffic-forecasting-architecture-trends]] ↔ [[source-hutformer]]（瓶颈接力 $\Delta$）：接在"复杂度的还债"主线之后，用分段嵌入加窗口注意力把整天输出的 token 数与感受野解耦。
- [[lstf]] ↔ [[source-hutformer]]（实证复现对齐）：在 ETTh1 / ETT m1 / Weather 上与长序列基线同台，领先幅度收窄，可回填"层级多尺度结构的迁移收益有限"这一条。

### 聚合页矩阵行建议（待编排方落盘）

- `traffic-forecasting-architecture-trends`「矛盾二 · 容量 vs 效率」小节尾追加一句：窗口级注意力把感受野与 token 数解耦，喂给 1 天视距输出时仍保持分段级 token 数，代价是多尺度特征必须由解码器跨尺度检索才能用上（消融中拆掉解码器与拆掉层级均退化）[^src-hutformer]。
- `large-scale-spatial-temporal-graph`「无结构方法」小节追加一行：HUTFormer 用传感器编号 + 时隙 + 星期的三路可学习嵌入替代图卷积，METR-LA 消融中该替换优于 GCN 且显存更低；代价是节点增删必须重训，不具备归纳性[^src-hutformer]。

## 核查备注（不写入 wiki 正文）

- **阅读范围**：按行号切片只读 Abstract、Intro 末段、Model architecture、Experiments 的 setting 与 ablation、Limitations、Conclusions；References（第 2058 行起）、Related Work（第 337 行起）、Appendix 与主结果表逐行明细均未读，未做两位小数差值计算与均值验算。
- **出版口径待核**：文本页眉为 "Communications in Transportation Research" 投稿排版稿，首页另有 `arXiv:2307.14596v2 [cs.LG] 20 Dec 2025`；v2 修订日期晚于初版，期刊卷期页码无法从文本确认，页尾出版行因此只写 arXiv 版本号 + 期刊名，未写年份与 DOI。
- **主表读数受限**：Crossformer 在交通主表因显存溢出被剔除，因此"跨维/多尺度 Transformer"这一类最强竞争者在主任务上无同台数字；正文证据段已据此写入缺口，未把这一点当作负面结果推断。
- **基线改造口径**：为使 STGNN 能处理 288 步输出，所有图卷积基线统一接入分段嵌入（原文表格中以星号标注），故主表不是各基线的原生配置；此点写入证据缺口，未据此否定基线能力。
- **消融覆盖**：消融仅 METR-LA 单数据集；超参与收敛研究在另一节，未纳入证据段。
- **孤立页警告**：`lint.py` 报 `source-hutformer` 无入链（warn，非 severe）。属预期状态——索引条目与聚合页反向链接由编排方按本报告 `INDEX_ENTRY` / `SHARED_PAGE_UPDATES` 落盘后自动消解。

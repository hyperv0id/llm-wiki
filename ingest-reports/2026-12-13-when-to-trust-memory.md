# Ingest 报告：when-to-trust-memory

- **分级**：Tier 2 — 双支概率预测加门控融合是既有积木的新组合（检索 + 高斯混合 + MLP 打分器），未引入新基础算子、未改变复杂度阶、无独立定理，按 Tier 2 轻量入库，只建 `source-<slug>.md` 并在领域概念页提出矩阵行，不为 `REMIND` 内部子模块新建 `technique` 页。

## 创建

- `wiki/source-when-to-trust-memory.md` — WHY：该文提出把检索相似度与检索目标离散度当作「当前观测被历史支撑程度」的可计算统计量，并据此逐样本在两支概率分支间门控；「何时该信任检索记忆」是检索增强时空预测与 OOD 学习两条线共同悬空的问题，需要单源收录以支撑后续跨论文对照。

## 修改

- 无。本任务的文件所有权只允许新建上述 wiki 页与本报告，`wiki/index.md`、`wiki/log.md` 及共享概念页的改动交由主 Agent 落盘。

## 新建交叉链接（标明关系类型）

- [[source-when-to-trust-memory]] ↔ [[stationarity-aware-retrieval]] — **同槽位互斥**：两者都回答「检索证据何时可信」，对方以数据集级平稳性比例离线选择检索与聚合策略，本文以窗口级相似度与记忆离散度在线逐样本门控。
- [[source-when-to-trust-memory]] ↔ [[retrieval-augmented-spatio-temporal-forecasting]] — **同构**：检索目标直接充当可校准的概率先验而非交叉注意力证据，且相似度额外反哺漂移门控。
- [[source-when-to-trust-memory]] ↔ [[spatio-temporal-ood-learning]] — **瓶颈接力 $\Delta$**：补上「逐样本估计漂移程度并据此切换预测策略」一环，把漂移处理从粗粒度处置改为连续加权融合。
- [[source-when-to-trust-memory]] ↔ [[generative-time-series-forecasting]] — **跨槽位正交**：分布刻画走参数化分层高斯混合而非扩散／流匹配采样，在同一批漂移数据集上直接比较概率质量指标。

## 核查备注（不写入 wiki 正文）

- **venue 口径未核实**：任务下达时标注为 NeurIPS '26，但 `raw/when-to-trust-memory.txt` 的 PDF 文本只显示 `arXiv:2610.32329v1 [cs.LG] 23 Oct 2026`，全文切片内未见 NeurIPS 或任何会议录用标识。wiki 页尾出版信息因此仅按 PDF 文本写作 Preprint；若后续确认为 NeurIPS '26 录用，需改该行并复核 `confidence`。
- **源文本转换瑕疵**：`raw/when-to-trust-memory.txt` 在约 offset 34994 处含 NUL 字节，图区（Figure 1–4）字符集乱码，读取时用 `rg -a` 与 `tr -d '\000'` 处理。乱码不影响 Method 正文；未尝试修复 `raw/`（不可变）。
- **未读区段**：按最小信息原则未读 References、Appendix（含 App. A 方差分解推导、App. B 四种检索粒度讨论、App. C.1–C.3）、Related Work、§5.2 主表、§5.4 超参敏感性网格、§5.5 门控行为分析、§6 Conclusion。因此页面**未设 `## 局限` 节**：未读 Conclusion，没有可归因的作者自述边界，按规矩不写 agent 挑刺。
- **未照搬表格**：读取 §5.3 消融叙述时，Table 4 片段随图区混入切片，仅取「与漂移方法对比只能用确定性指标、MAE 领先在百分之一量级」这一定性量级，未抄录任何数值。
- **`## 证据` 篇幅**：511 字符 / 全文 3385 字符 $\approx 15\%$，在 20% 上限内。
- **lint 结果**：`uv run --no-project python scripts/lint.py --text --fail-on-severe wiki/source-when-to-trust-memory.md` → severe 0，warn 1（「孤立页面」）。该 warn 属预期：入链来自共享概念页，本任务禁止编辑，待主 Agent 落 SHARED_PAGE_UPDATES 后自动消解。
- **盲审自查（模式 B 降级盲审）**：首稿有三处需修，已改——(1) 开篇原称「同时超过…专门的漂移方法」，与证据段「漂移方法仅比确定性指标」矛盾，已改为分述；(2) 「时间池化表征内积」缺算子链，已补时间卷积与池化；(3) 方差合成原为一句长定语句，已拆为两项相加后过 Softplus 的显式表述。

# Ingest 报告：quantifying-uncertainty-st

- **分级**：Tier 2 —— 研究性基准/横评，无新算子、无新架构；价值在于把 6 种既有 UQ 装配放到统一框架与统一任务上比较，并给出分场景处方，按 Tier 2 轻量化入库：只建 `source-summary`，不为其内部装配方式新建 `technique` 页。

## 创建

- `wiki/source-quantifying-uncertainty-st.md` — WHY：该文是时空预测不确定性量化的横评基准，后续任何「给时空预测加区间」的方法（STUP、STACI、共形校准类）都需要一个通用基线口径；页面写清「为什么能用 MIS 当同一把尺子」与六种装配的去黑话算子组合，供概念页做对照矩阵行。

## 修改

- 无（本次按任务约束未改动 `wiki/index.md`、`wiki/log.md` 与任何既有页面；`INDEX_ENTRY` / `LOG_SUMMARY` / `SHARED_PAGE_UPDATES` 以文本形式回交，由主控落盘）。

## 新建交叉链接（标明关系类型）

- [[source-quantifying-uncertainty-st]] ↔ [[traffic-forecasting]]（评测口径对照）：本页在 METR-LA 上以 DCRNN 为主干，报告点误差与区间分数排序不同向。
- [[source-quantifying-uncertainty-st]] ↔ [[source-stup]]（同槽位对照）：STUP 是单模型方差头路线，本页是横评路线，二者争同一槽位「给交通预测补区间」。
- [[source-quantifying-uncertainty-st]] ↔ [[conformal-prediction]]（槽位空缺）：本页六法均在分位数/重采样/贝叶斯三族内，共形校准缺席。
- [[source-quantifying-uncertainty-st]] ↔ [[generative-time-series-forecasting]]（跨槽位正交，本页口径外推断）：采样数—区间分数扫描为生成式路线的采样预算提供参照量。

## 核查备注（不写入 wiki 正文）

- 源文件为双栏 PDF 转文本，图表区域（约 400–520 行）与参考文献、附录区域大量错行；本次按最小信息原则只读 Abstract + Intro + Sec.3–4（方法）+ Sec.5.1–5.4（数据与设置）+ Sec.6（消融）。未读 Related Work（Sec.2）、Appendix A/B、References。
- Table 2 仅抽取定性序关系（SG-MCMC 的 MAE 全设置最优；MIS 回归/分位数回归的 MIS 最优），未在正文罗列逐数据集数值；Table 3 的 COVID RMSE 只取「DeepGLEAM 优于 GLEAM、Deep 显著最差」的定性结论。
- 正文 Sec.6.2 的原文表述有重复（两处均写作「DeepGLEAM 的改进」），本次按「平均约 6.6%、单周最高约 17%」理解并只写定性对比，未采用精确百分比。
- 论文为 KDD '21 接收稿（arXiv:2105.11982v2，2021-06-12）。venue 仅作出版信息，未用于质量判断。
- 消融覆盖面偏窄（仅采样数扫描 + 机理残差对照），无逐组件拆解；这属于本页 `## 证据` 第 3 条的缺口描述，不属于论文自述局限。

# Ingest 报告：2602-00297-latenttsf

- **分级**：Tier 2（模型无关的两阶段潜空间训练包装范式——先预训练并冻结逐时刻 MLP 自编码器以固定潜流形，再仅在潜空间用 MSE + Frobenius 余弦对齐训练既有骨干；未引入新神经网络算子或严格变分下界，故轻量化入库 `source-2602-00297-latenttsf.md` 并汇总至已有技术页 `latent-space-future-state-prediction.md`）

## 创建
- `wiki/source-2602-00297-latenttsf.md` — WHY：沉淀 LatentTSF 针对观测空间回归「Latent Chaos」失效模式的冻结自编码流形配方、三行实验判词（35/36 降错、主涨点归因于冻结潜空间预测而非观测域余弦对齐、Traffic+DLinear 负结果与显存/耗时缺口）及论文自述边界。

## 修改
- `wiki/latent-space-future-state-prediction.md` — WHY：将原本单源围绕 WorldTS 的技术页升级为覆盖 LatentTSF 与 WorldTS 的双源技术页（`source_count` 1→2，`confidence` medium→high），建立两阶段冻结顺序、编码感受野、防塌缩机制与观测域反馈的二维对照表，并统一历史/视距符号 `$L, H, C, D$` 与解码器记号 `$\mathrm{Dec}$`。
- `wiki/worldts.md` — WHY：将正文中无链接的 LatentTSF 提及替换为 `[[source-2602-00297-latenttsf|LatentTSF]]` 并补充同槽位阶段顺序对照（`source_count` 1→2，`confidence` medium→high）；同步按盲审意见将 `## 证据` 收口为 ≤20% 三行判词、阐明 `$\mathcal{L}_{sim}$`/`$\mathcal{L}_{latent}$` 并清理列表语法与附录坐标。
- `wiki/world-model.md` — WHY：在「向时间序列预测的迁移」补齐 LatentTSF 的冻结流形机制与 35/36 实证定位及双向链接（`source_count` 2→3，`confidence` medium→high），并修复 `$q, r$` 公式定界符。
- `wiki/direct-forecast.md` — WHY：补充 LatentTSF 作为跨槽位正交监督空间迁移包装的对照，将非似然方法统一迁入「Orthogonal Refinement Axes Beyond Likelihood」二维正交对照矩阵，清理 `## Related` 裸链接堆砌并统一符号 `$X, L, H, C, D$`（`source_count` 10→11）。
- `wiki/jepa.md` — WHY：将无链接 LatentTSF 转为内联链接并说明其通过首阶段冻结自编码器规避联合训练塌缩（`source_count` 5→6，`confidence` medium→high），顺带清理坐标与 `$\pm$` 格式。
- `wiki/ltsf-linear.md` — WHY：补充 LatentTSF 对 DLinear 的包装结果与 Traffic 负例，按盲审意见将后续演进与包装路线重构为二维对照矩阵、补全 `OTS` 全称并统一 `$L, H, C, D$` 符号（`source_count` 7→8，`confidence` high）。
- `wiki/index.md` — WHY：在 Sources 段按字母序登记 `[[source-2602-00297-latenttsf]]`，更新 `[[latent-space-future-state-prediction]]` 摘要及 `last_updated`。
- `wiki/log.md` — WHY：追加本次 Tier 2 ingest 与盲审收口记录。

## 新建交叉链接（标明关系类型）
- `[[source-2602-00297-latenttsf]]` ↔ `[[latent-space-future-state-prediction]]`（所属技术聚合：沉淀冻结 AE 先行 vs 联合动力学先行的两阶段设计分叉）
- `[[source-2602-00297-latenttsf]]` ↔ `[[worldts]]`（同槽位阶段顺序对照：先冻自编码器再纯潜空间训预测器 vs 先联合学多模态动力学配 VICReg 再训解码器）
- `[[source-2602-00297-latenttsf]]` ↔ `[[direct-forecast]]`（跨槽位正交包装：不改骨干直接预测结构，将点态回归与损失整体迁入冻结潜流形）
- `[[source-2602-00297-latenttsf]]` ↔ `[[world-model]]`（概念溯源：将表征空间状态预测原则落地为单模态模型无关时序包装）
- `[[source-2602-00297-latenttsf]]` ↔ `[[jepa]]`（防塌缩设计对照：以首阶段冻结 AE 静态靶标替代非对比正则或停梯度机制）
- `[[source-2602-00297-latenttsf]]` ↔ `[[ltsf-linear]]`（插件宿主与边界对照：DLinear 接入后 5/6 基准降错，Traffic 略逊原版）

## 核查备注（不写入 wiki 正文）
- 源文件文本由 `https://arxiv.org/pdf/2602.00297` 经 `pdftotext -layout` 转换存为 `raw/2602.00297-latenttsf.txt`（arXiv v2 标注 ICML 2026 / PMLR 306；开源代码仓库 `https://github.com/Muyiiiii/LatentTSF` 由用户提供）。
- 全程严格遵守最小信息原则、一源一页（未修改任何既有 `source-*.md`，包括 `source-worldts.md`）与物理隔离盲审流程（3 轮独立 Reviewer 审稿并完成整改）。

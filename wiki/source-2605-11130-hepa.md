---
title: "HEPA: A Self-Supervised Horizon-Conditioned Event Predictive Architecture for Time Series"
type: source-summary
tags:
  - time-series
  - self-supervised-learning
  - event-prediction
  - anomaly-detection
  - survival-analysis
  - jepa
created: 2026-11-30
last_updated: 2026-11-30
source_count: 1
confidence: medium
status: active
---

# HEPA: A Self-Supervised Horizon-Conditioned Event Predictive Architecture for Time Series

工业设备剩余使用寿命（RUL）预测与异常检测长期分别建模，既共用同一套退化背景却难以共享表征，又普遍受限于真实故障标注稀缺；而依赖原始数值重建的自监督预训练容易把模型容量消耗在拟合局部噪声上[^src-2605-11130-hepa]。HEPA 改用潜空间未来表征预测来提取故障或异常出现前的可预测前兆，并在下游冻结主干编码器，只微调与预测步长条件绑定的轻量化预测器和风险概率头，从而输出跨未来时间步单调递增的事件累积概率曲面，将多领域事件预测统一到同一个少样本适配框架中[^src-2605-11130-hepa]。

## 核心做法

HEPA（Horizon-Conditioned Event Predictive Architecture）本身不发明全新的基础算子，而是把分块编码、分布正则化联合嵌入与离散时间生存分析串联为两阶段流程[^src-2605-11130-hepa]：

- **潜空间未来前兆预训练**：先对多变量输入做实例归一化与固定长度分块线性映射（沿用分块嵌入方式），经两层因果 Transformer 编码当前观测窗口表征；随后由两层多层感知机（MLP）结合未来相对步长信号预测对应未来窗口的潜表征[^src-2605-11130-hepa]。目标未来窗口由权重共享的同一编码器加注意力池化生成，训练损失为潜表征预测的 $L_1$ 误差与各向同性高斯分布正则（[[sigreg|SIGReg]]）的加权和，借分布约束直接替代动量编码器（EMA）或截断梯度来避免表征塌缩[^src-2605-11130-hepa]。
- **冻结编码与离散生存曲面微调**：下游适配时完全冻结因果 Transformer 编码器，仅微调两层步长条件预测器与新增的线性风险头[^src-2605-11130-hepa]。风险头经线性变换与 Sigmoid 激活预测每个未来步长的条件危险概率 $\lambda_{\Delta t}$，再将各步非事件概率 $(1-\lambda_j)$ 连乘取补集（$p = 1 - \prod_{j \le \Delta t}(1 - \lambda_j)$），构造随预测步长单调递增的累积事件概率曲面，并直接针对该累积概率曲面以正样本加权二元交叉熵（BCE）损失端到端优化[^src-2605-11130-hepa]。

## 证据

1. **定位与主结论**：14 项跨领域基准中，全量标注下的分视距事件排序（h-AUROC）有 10 项优于基线，下游仅需微调约 198K 参数[^src-2605-11130-hepa]。
2. **真实涨点归因**：检查点消融显示长前兆任务中预训练损失与排序表现负相关，无前兆短窗口突变则收益消失；主对比未单列子模块独立消融[^src-2605-11130-hepa]。
3. **证据缺口与负结果**：2% 标注高保留率仅见于生命周期数据（全库 10% 标注优势数降至 6/14），作用在累积概率曲面上的正样本加权 BCE 损失虽利于排序却会扭曲概率校准，且在局部通道异常、缓漂集及 C-MAPSS 涡扇退化基准的原生 RMSE 上弱于专用基线[^src-2605-11130-hepa]。

## 局限

论文明确自述了三项适用边界：其一，潜空间预测机制依赖事件发生前存在跨时间步的平滑前兆信号，无前兆的突发性异常或过短历史窗口会导致方法失效；其二，前端将多变量通道早期混合后分块会稀释个别传感器的局部异常幅值，从而削弱局部通道异常的检测能力；其三，论文为表征学习推导的互信息留存界中包含依赖真实分布的未知常数，尚未提供从数据中直接估计该常数的机制[^src-2605-11130-hepa]。

## 相关页面

- [[latent-space-future-state-prediction|Latent-Space Future-State Prediction]] — 所属技术谱系：同在潜空间对齐未来状态，HEPA 不解码回观测值而是接入离散时间生存概率头。
- [[sigreg|SIGReg]] — 跨槽位防塌缩组件：直接复用其各向同性高斯分布正则替代动量编码器与截断梯度。
- [[lejepa|LeJEPA]] — 跨槽位训练配方同源：沿用其「权重共享 + 分布正则」联合嵌入设计来避免表示塌缩。
- [[patch-based-tokenization|Patch-based Tokenization]] — 跨槽位输入表示：采用分块嵌入压缩序列长度，但早期通道混合也引入局部异常稀释代价。

> 出版：arXiv:2605.11130v4（2026-06，Preprint）；Jonas Petersen、Gian-Alessandro Lombardi、Riccardo Maggioni、Camilla Mazzoleni、Federico Martelli、Philipp Petersen（ETH Zurich / Forgis / University of Vienna）。

[^src-2605-11130-hepa]: [[source-2605-11130-hepa]]

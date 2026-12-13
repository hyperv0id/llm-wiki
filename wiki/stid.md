---
title: "STID"
type: entity
tags:
  - time-series
  - traffic-forecasting
  - mlp
  - spatial-embedding
created: 2026-09-16
last_updated: 2026-12-13
source_count: 9
confidence: high
status: active
---

# STID

**STID**（Spatial-Temporal IDentity，Shao et al. 2022）是交通预测中结构最简的一类基线：用可学习的空间身份与时间身份嵌入加一个轻量预测头，不含显式图传播[^src-stid][^src-adafre][^src-rstib]。

## 机制与前向数据流

论文将多元时空预测的瓶颈归因于样本在空间与时间维度上的不可区分性——不同传感器在相同窗口、或同一传感器在不同周的相同时段，历史读数可能高度相近而未来走势不同[^src-stid]。STID 通过注入三张可训练身份查表嵌入直接赋予每个时空样本可区分标识，随后仅用三层残差多层感知机（MLP）与共享线性回归头预测未来序列，避免显式图传播[^src-stid]。身份表按位置下标索引并在所有窗口间共享，代价是空间身份表随变量数 $N$ 线性增长，且变量集合必须在训练与推理阶段保持固定[^src-stid]。

> **维度符号**：$N$ 变量（传感器）数；$P$ 历史窗口长度；$F$ 预测步数；$D$ 隐维；$N_d$ 一天内采样时间槽数。

$$\begin{aligned}
H^{t} &= \operatorname{FC}_{\text{emb}}\!\left(X^{t-P:t}\right) && \text{// } [N, \bcancel{P}]\times[\bcancel{P}, D]\to[N, D]\ \text{——整段历史窗口压成单点隐向量，无卷积或循环编码}\\
E &= \text{Table}_{\text{spatial}}[1..N] && \text{// } [N]\xrightarrow{\text{按变量下标查表}}[N, D]\ \text{——每传感器一行可训练空间身份}\\
T_t^{\text{TiD}} &= \text{Table}_{\text{in-day}}[t \bmod N_d] && \text{// } [1]\xrightarrow{\text{按日内槽位查表}}[D]\ \text{——按一天内时间槽对齐，广播至全部 } N \text{ 个变量}\\
T_t^{\text{DiW}} &= \text{Table}_{\text{in-week}}[\lfloor t/N_d\rfloor \bmod 7] && \text{// } [1]\xrightarrow{\text{按周内星期查表}}[D]\ \text{——仅 7 行，区分工作日与周末模式}\\
Z^{t} &= H^{t} \Vert E \Vert T_t^{\text{TiD}} \Vert T_t^{\text{DiW}} && \text{// } 4\times[N, D]\xrightarrow{\text{通道维拼接}}[N, 4D]\ \text{——将时空身份作为常驻特征通道注入}\\
(Z^{t})^{l+1} &= \operatorname{FC}_2^{l}\!\left(\sigma(\operatorname{FC}_1^{l}((Z^{t})^{l}))\right) + (Z^{t})^{l} && \text{// } [N, 4D]\xrightarrow{\text{两层全连接保维}}[N, 4D]\ \text{——三层残差 MLP 混合历史与身份（} l=0,1,2\text{）}\\
\hat{Y}^{t:t+F} &= \operatorname{FC}_{\text{reg}}\!\left((Z^{t})^{3}\right) && \text{// } [N, \bcancel{4D}]\times[\bcancel{4D}, F]\to[N, F]\ \text{——共享线性回归头一次输出未来 } F \text{ 步}
\end{aligned}$$

## 在本 wiki 源文件中的角色

- **对照基线**：[[source-patchstg|PatchSTG]] 把 STID 归为 non-spatial 基线，与 GWNET/AGCRN/STGODE/RPMixer（静态空间）和 DSTAGNN/D2STGNN/DGCRN/STWave/BigST（动态空间）并列，并在 LargeST 上报告"仅靠空间可区分性（STID）就在 CA 这类大规模数据集上超过空间传播方法"，作者把原因归于消息传递中的过平滑比缺失空间交互危害更大[^src-patchstg]。
- **backbone**：[[adafre|AdaFre]] 选择 STID 作为频率分支的 backbone，论文自述理由是凸显频率自适应机制的增益、避开复杂 backbone 的混杂效应[^src-adafre]。
- **提示来源**：[[rstib-mlp|RSTIB-MLP]] 的可学习时空 prompt 是 STID 时空身份嵌入的扩展，包括静态空间 prompt、动态过渡 prompt、time-of-day 与 day-of-week prompt[^src-rstib]。
- **效率基准**：[[rstib-mlp|RSTIB-MLP]] 报告 PEMS04 上自身约 180 秒/epoch，比纯 MLP 基线 STID 的约 150 秒/epoch 略慢，即以 STID 作为速度下界[^src-rstib]。
- **稀疏/噪声场景下的简单基线**：[[source-st-ood|ST-OOD]] 的场景化评估报告 STID/MLP 配合轻度 dropout 在 OUT 场景常胜过复杂 STGNN[^src-st-ood]。
- **填补任务中的身份拼接延伸**：[[source-helix|HELIX]]（ICML 2026）将逐特征可学习身份向量移植至多变量时序填补，并与观测值、正弦时间编码及缺失掩码拼接，为重度缺失下的跨特征注意力提供与取值无关的常量兼容偏置[^src-helix]。

## 报告过的数字

| 数据/设置 | STID 结果 | 对照 | 来源 |
|-----------|-----------|------|------|
| PeMSD7，12→12 | MAE 19.61 | AdaFre 18.58，次优 STAEFormer 19.14 | [^src-adafre] |
| PeMSD4，效率 | 123K 参数 / 10 ms per iter / 15 s per epoch / 1679 MB | AdaFre 337K / 14ms / 23s / 2137MB | [^src-adafre] |
| TaxiBJ 人流 | 27.36 MAE | UniST 26.84 | [^src-unist] |
| Crowd（南京） | 3.85 MAE | UniST 3.00 | [^src-unist] |
| TrafficSH | 0.742 | UniST 0.665 | [^src-unist] |
| EvalST 长时传感器预测 | MAPE 19.9 | UrbanFM 17.0，D2STGNN 20.5 | [^src-urbanfm] |
| SD 8 h / Seattle 8 h–7 d（DeCoDy 主表） | SD 8 h MAE 26.25 / RMSE 40.11；Seattle 8 h–7 d MAE 9.05–10.68 | DeCoDy 22.09 / 34.52；8.33–9.63 | [^src-decody-iclr2027] |

这些数字来自不同论文各自的数据切分与实验协议，不能横向拼成统一排名。

## 关联页面

- [[source-stid]] — 原论文一手摘要（CIKM 2022）
- [[adafre]] / [[source-adafre]] — 以 STID 为频率分支 backbone
- [[rstib-mlp]] — 扩展 STID 时空身份嵌入的鲁棒性变体
- [[source-patchstg]] — LargeST 上 STID 对空间传播方法的比较
- [[source-st-ood]] — STID/MLP 在分布外场景的稳健性
- [[source-unist]] — UniST 与 STID 的多场景对照
- [[source-urbanfm]] — EvalST 基准中的 STID
- [[staeformer]] — 同期 Transformer 基线
- [[traffic-forecasting]] — 交通预测总览

[^src-adafre]: [[source-adafre]]
[^src-rstib]: [[source-rstib-mlp]]
[^src-patchstg]: [[source-patchstg]]
[^src-st-ood]: [[source-st-ood]]
[^src-unist]: [[source-unist]]
[^src-urbanfm]: [[source-urbanfm]]
[^src-decody-iclr2027]: [[source-decody-iclr2027]]
[^src-stid]: [[source-stid]]
[^src-helix]: [[source-helix]]

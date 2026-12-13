---
title: "Spatio-Temporal Uncertainty Quantification"
type: concept
tags:
  - uncertainty-quantification
  - spatio-temporal
  - conformal-prediction
  - probabilistic-forecasting
  - bayesian-deep-learning
created: 2026-12-13
last_updated: 2026-12-13
source_count: 3
confidence: high
status: active
---

# Spatio-Temporal Uncertainty Quantification

**时空不确定性量化**研究如何在输出时空预测或插值结果的同时给出可靠的预测区间或概率分布，核心矛盾在于时空依赖破除了独立同分布与可交换性假设，直接拼接标准区间方法往往导致点精度下降、覆盖率失准或算力开销过高[^src-quantifying-uncertainty-st][^src-stup][^src-staci]。

## 正交设计轴与路线对照

围绕「不确定性来源拆分」「分布假定 vs 免分布保证」「与点预测骨干的耦合方式」三个设计轴，已有文献形成了三条代表性路线[^src-quantifying-uncertainty-st][^src-stup][^src-staci]：

| 路线代表 | 不确定性表征与建模 | 空间/时间依赖处理 | 校准与训练约束 | 实证特征与代价 |
|---|---|---|---|---|
| **统一横评装配族**（自助重采样 Bootstrap / 分位数回归 / 样条分位数 / 平均区间分数（MIS）回归 / 蒙特卡洛 Dropout（MC Dropout）/ 随机梯度马尔可夫链蒙特卡洛（SG-MCMC））[^src-quantifying-uncertainty-st] | 外接至同一时空点预测骨干（ConvLSTM / DCRNN），分频率派区间头与贝叶斯后验采样 | 依赖宿主骨干自身的时空算子，不单独拆分方差演化 | 以统计一致的 MIS 统一评测 | 后验采样（SG-MCMC）均值误差最低且样本复杂度更低；频率派区间覆盖更充分；点误差与区间分数不同向[^src-quantifying-uncertainty-st] |
| **[[source-stup|STUP]]**（双流不确定性图网络）[^src-stup] | 将不确定性拆为静态同方差（时空嵌入）与动态异方差（方差隐状态） | 交通流与方差流共享时空图卷积与全局自注意力算子，经门控循环单元（GRU）交互校准 | 高斯负对数似然联合单点误差驱动的方差下界约束 | 五数据集上点误差低于对比基线且覆盖率约 94%–95%；消融显示核心涨点源于时空嵌入与误差约束而非高斯基初始化[^src-stup] |
| **[[source-staci|STACI]]**（非平稳核 + 局部共形插值）[^src-staci] | 坐标多层感知机特征拼入随机傅里叶特征，粒子变分方法 Stein 变分梯度下降（SVGD）输出均值与未校准工作方差 | 标准化时空距离 $K$ 近邻子集捕捉局域异方差与非平稳结构 | 以局域 $K$ 近邻经验分位数作免分布假设的局部共形校准 | 百万级插值上精度与局部平稳高斯过程混合相当而耗时约三分之一，局部共形使区间分数减半并保持名义覆盖率[^src-staci] |

## 选型权衡与互补边界

1. **点精度与区间质量的背离**：在统一主干横评中，点误差最小的模型并不对应最优区间分数，且更窄的区间或更小的区间分数有时伴随覆盖不足或结构折中，单凭点误差代理无法判定区间可靠性[^src-quantifying-uncertainty-st]。
2. **分布参数化 vs 局部免分布校准**：双流高斯参数化（STUP）一次前向即可给出置信区间、免去多步采样，但依赖高斯假设与训练期误差约束[^src-stup]；粒子变分叠加时空近邻共形（STACI）则将近似推理偏差留给局部经验分位数吸收，不依赖全局可交换性假设，代价是推理期需保存并检索近邻校准点[^src-staci]。

## 相关页面

- [[source-quantifying-uncertainty-st]] — 路线来源（统一横评）：六类频率派/贝叶斯不确定性装配在统一决策论框架与 MIS 口径下的横评基准
- [[source-stup]] — 路线来源（参数化高斯图网络）：双流共享算子演化静态/动态不确定性的交通流预测模型
- [[source-staci]] — 路线来源（非平稳核 + 局部共形）：随机傅里叶特征加 SVGD 与时空近邻局部共形插值方法
- [[conformal-prediction]] — 跨槽位校准基石：STACI 用时空 $K$ 近邻局部共形补足全局可交换性缺口
- [[error-based-uncertainty-estimation]] — 同槽位对照：误差代理回归与直接优化 MIS / 误差下界方差约束的路线差异
- [[generative-time-series-forecasting]] — 跨槽位正交：生成式多步采样路线与单次前向高斯/共形路线的效率-表达力取舍

[^src-quantifying-uncertainty-st]: [[source-quantifying-uncertainty-st]]
[^src-stup]: [[source-stup]]
[^src-staci]: [[source-staci]]

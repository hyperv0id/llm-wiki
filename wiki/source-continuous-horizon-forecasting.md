---
title: "Continuous Horizon Forecasting"
type: source-summary
tags:
  - time-series-forecasting
  - multi-step-forecast
  - continuous-horizon
  - neural-operator
  - bias-variance
  - amazon
created: 2026-11-30
last_updated: 2026-11-30
source_count: 1
confidence: medium
status: active
---

# Continuous Horizon Forecasting

传统多步预测的三种离散策略都将步长视为固定下标：递归法滚动累积误差且难以并行，逐步长直接法割裂步长关联并放大方差，多步向量法锁死固定输出网格而无法按需单点查询或内插外推。本文提出连续步长策略（CH），把预测改写为从历史序列到连续步长函数的算子映射，让步长成为可任意查询的实数变量。论文在给定核假设下证明该视角可保持低偏差并严格压低估计方差；作者报告其在 16 个 M-series 数据集上以常数时间单点查询总体略优于或持平多步向量法，且预测跨度拉长时优势更明显[^src-continuous-horizon-forecasting]。

## 核心做法

- **测度统一**：递归、逐步长直接、多步向量与连续步长分别对应步长轴上的单点、分步点、离散均匀与连续均匀测度，归入同一积分目标[^src-continuous-horizon-forecasting]。
- **可分离双线性算子**：序列编码器（历史支路）把回看窗口压为步长无关系数；仅依赖实数步长的基函数支路以常数偏置叠加多项式、傅里叶或线性插值查表基构造基向量，两者内积得任意步长预测。基矩阵与历史无关，可离线缓存以实现常数时间单点查询，且解码参数量不再随预测跨度线性膨胀[^src-continuous-horizon-forecasting]。
- **实验训练配置**：为隔离解码结构差异，全部实验均在整数步长网格上训练；合成高斯过程采用含多项式与傅里叶项的复合基，M-series 真实基准仅用常数偏置叠加查表嵌入基，并以随机丢弃部分步长的均方误差训练[^src-continuous-horizon-forecasting]。

## 证据

1. **定位与主结论**：作者报告 CH 在 M-series 约三分之二组合上略优于多步向量法、大比例优于递归法，长步长优势扩大，模拟验证了内插与周期外推。
2. **真实涨点归因**：模拟证实外推依赖匹配基；M-series 仅用整数查表基，增益主因低秩解码共享及等参数下多步法输出头膨胀挤占编码宽度。
3. **证据缺口与负结果**：短年度序列与多步法持平，M4 Daily 四类骨干均落后于多步法，部分 M1/Tourism 逊于统计基线，高噪声线性模拟中递归法更优[^src-continuous-horizon-forecasting]。

## 局限

作者指出，逼近定理仅保证训练区间内精度，外推保证限于周期小于训练跨度的严格周期过程，非周期外推会退化至无条件均值；真实评测限于等间隔整数网格单变量点预测，未检验真实不规则采样或外生协变量[^src-continuous-horizon-forecasting]。

## 相关页面

- [[continuous-horizon-forecasting|Continuous Horizon Forecasting（机制页）]] — 同源机制详述：含测度统一、逼近与方差定理及分阶段前向维度推导。
- [[direct-forecast|Direct Forecast（DF）]] — 瓶颈接力 $\Delta$：将固定网格多步输出改为可分离连续算子以压低估计方差。
- [[ar-vs-nar-decoding|AR vs NAR Decoding]] — 同槽位互斥：在自回归与固定网格非自回归之外引入连续步长查询算子。
- [[nbeatsx|NBEATSx]] — 同构与演化：将固定网格多项式/傅里叶基展开推广为可缓存基的连续算子。

arXiv:2611.13228v1（Amazon Forecasting Science / UC Berkeley / MBZUAI，2026-11）[^src-continuous-horizon-forecasting]

[^src-continuous-horizon-forecasting]: [[source-continuous-horizon-forecasting]]

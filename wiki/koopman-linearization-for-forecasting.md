---
title: "Koopman Linearization for Forecasting"
type: concept
tags:
  - koopman-operator
  - time-series
  - dynamical-systems
  - linearization
  - forecasting
created: 2026-06-08
last_updated: 2026-12-14
source_count: 4
confidence: high
status: active
---

# Koopman Linearization for Forecasting

**Koopman 线性化**是一类把非线性时间序列预测转化为**线性动力系统**建模的范式。其理论基础是 Koopman 理论 (Koopman, 1931)：对非线性系统 $x_{k+1}=f(x_k)$，存在一个（理论上无限维的）**测量函数空间** $\psi$，系统状态映射到该空间后，其演化可由一个**线性 Koopman 算子** $\mathcal{K}$ 描述[^src-k2vae]：

$$\psi(x_{k+1}) = \psi(f(x_k)) = \mathcal{K}\circ\psi(x_k)$$

## 为什么对预测有用

非线性使概率/确定性模型都难以写出简洁的状态转移方程，长期预测尤其困难。把系统提升 (lift) 到测量空间后获得线性演化，带来三个好处[^src-k2vae]：

1. **建模简化**：线性系统的状态转移、不确定性传播都有闭式或可微形式；
2. **长期稳健**：线性外推比逐步非线性回归更不易累积误差；
3. **高效**：避免扩散/流模型的多步迭代采样。

## 有限维近似

无限维 Koopman 算子需有限维近似。常见做法[^src-k2vae]：

- **DMD / eDMD (Dynamic Mode Decomposition / extended DMD)**：通过矩阵计算（伪逆）从观测数据拟合线性算子。K²VAE 先经多层感知机测量函数 $\psi$ 将分块序列映射为测量空间词元序列 $Z=[z_1,\dots,z_n]$，取相邻错位切片 $Z_{\mathrm{back}}=[z_1,\dots,z_{n-1}],\ Z_{\mathrm{fore}}=[z_2,\dots,z_n]$，以 **one-step eDMD** 拟合局部算子 $K_{\mathrm{loc}}=Z_{\mathrm{fore}}(Z_{\mathrm{back}})^{\dagger}$（其中 $(\cdot)^\dagger$ 为 Moore–Penrose 伪逆），并相加全局可学习项 $K_{\mathrm{glo}}$ 稳定训练初态与修正病态伪逆（消融显示纯 $K_{\mathrm{loc}}$ 在长程任务上会因数值失稳而失败）[^src-k2vae]。
- **神经网络测量函数**：用 MLP 等学习 $\psi$（及其逆 $\psi^{-1}$ 作为解码器），数据驱动地构造测量空间。
- **酉谱参数化一步演化**：[[source-sonnet|Sonnet]] 对复矩阵 $S\in\mathbb{C}^{K\times K}$ 每次前向做 `QR` 分解得酉矩阵 $U$，构造 $\mathcal{K}=UDU^\dagger$（$D=\operatorname{diag}(e^{ip_k})$）端到端一次性演化整段频谱特征以规避逐步递归误差，代价是每次前向均需执行 `QR` 分解计算[^src-sonnet]。

## 关键性质与代表模型

- **Markov 性 / history-free**：当测量函数时不变时，预测仅依赖当前状态而非历史轨迹（[[mmckm|MMCKM]] 据此实现 history-free 交通预测）[^src-mmckm]。
- **控制输入扩展**：在向 Koopman 线性状态递推注入控制或修正信号时存在三类结构选择——[[mmckm|MMCKM]] 用 CrossAttention 注入宏观流状态耦合影响，[[k2vae|K²VAE]] 用仅编码器 Transformer 提取历史测量残差并注入线性高斯卡尔曼滤波精炼状态与不确定性[^src-k2vae][^src-mmckm]；而 [[slide|SLiDE]]（NeurIPS 2026）改以纯加性外生推力（放弃状态相关输入矩阵 $B(z,u)$，改用跨步共享 $\operatorname{MLP}_u(u_\tau)$）驱动共享两分块对角矩阵 $W$、并在输出端改用分块非线性 MLP 替代线性观测矩阵 $C$，以严格容量约束换取数值越界（Out-of-Range, OOR）与跨驱动迁移泛化[^src-slide]。

| 模型 | 线性算子构造 | 控制 / 外生输入形式 | 输出映射 | 目标任务与预测性质 |
|---|---|---|---|---|
| [[k2vae\|K²VAE]] | one-step eDMD $K_{\mathrm{loc}} + K_{\mathrm{glo}}$ | 无外生变量；仅编码器 Transformer 提取非线性残差注入神经卡尔曼滤波（[[kalmannet-uncertainty-modeling\|KalmanNet]]）[^src-k2vae] | 双 MLP 逆映射解码 | 长期概率分布预测（VAE 一步生成） |
| [[mmckm\|MMCKM]] | 5 模态参数有界 Koopman MoE | CrossAttention 状态耦合控制 $B_z u_t$[^src-mmckm] | 线性 / MLP 解码 | history-free 微观交通轨迹预测 |
| [[slide\|SLiDE]] | 历史编码与未来滚动共享两分块对角矩阵 $W$ | 纯加性外生推力 $\operatorname{MLP}_u(u_\tau)$[^src-slide] | 两分块 $\operatorname{MLP}_{\hat{y}}$ 求和（非 $C$） | 外生条件确定性点预测（侧重数值越界（Out-of-Range, OOR）与跨驱动迁移） |
| [[source-sonnet\|Sonnet]] | `QR` 分解酉参数化 $\mathcal{K}=UDU^\dagger$ | 小波嵌入后沿变量轴 `FFT` 互谱相干注意力（MVCA）[^src-sonnet] | $[5,3,3]$ 三层 1D 卷积 + 线性头 | 窗末单点 $\hat{y}_{t+H}$ 确定性预测（外生变量） |

## 关联页面

- [[k2vae|K²VAE]] — **典型实例（对比见上表）**：混合局部伪逆与全局转移矩阵在线性测量空间执行单步概率预测。
- [[kalmannet-uncertainty-modeling|KalmanNet 不确定性建模]] — **下游衔接**：以有偏 Koopman 线性外推为先验观测并递归精炼过程协方差。
- [[mmckm|MMCKM]]、[[micro-macro-coupled-koopman-modeling|微宏观耦合 Koopman 建模]] — **典型实例（对比见上表）**：参数有界多模态算子配合状态耦合控制服务交通微观预测。
- [[slide|SLiDE]] — **相对 K²VAE / MMCKM 算子注入槽位互斥，相对 K²VAE 任务生态位跨槽位正交**：以纯加性外生推力与共享两分块对角矩阵服务外生条件确定性预测（机制对照见上表）。
- [[source-sonnet|Sonnet]] — **特例对照（对比见上表）**：基于 `QR` 分解的复数域酉约束一步频谱演化。
- [[generative-time-series-forecasting|生成式时间序列预测]] — **所属问题类**：为单步概率变分预测提供线性动力学结构支撑。

[^src-k2vae]: [[source-k2vae]]
[^src-mmckm]: [[source-mmckm]]
[^src-slide]: [[source-slide]]
[^src-sonnet]: [[source-sonnet]]


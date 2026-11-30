---
title: "Instance Normalization (RevIN)"
type: technique
tags:
  - time-series-forecasting
  - normalization
  - distribution-shift
last_updated: 2026-11-30
source_count: 13
confidence: high
status: active
---

# Instance Normalization (RevIN)

实例归一化（Instance Normalization），也称为可逆归一化（RevIN），是时序预测中处理分布漂移的常用技术[^src-cyclenet]。

## 背景

时序数据的统计特性（如均值）往往随时间变化，这称为分布漂移（distributional shifts）。这会导致在历史训练集上训练的模型在应用于未来数据时性能下降[^src-cyclenet]。

## 方法

RevIN 通过在模型输入和输出步骤中移除和恢复统计特性来解决这个问题[^src-cyclenet]：

### 前向归一化

$$x_{t-L+1:t} = \frac{x_{t-L+1:t} - \mu}{\sqrt{\sigma^2 + \epsilon}}$$

其中 $\mu$ 和 $\sigma$ 是输入窗口的均值和标准差，$\epsilon$ 是数值稳定的小常数[^src-cyclenet]。

### 后向反归一化

$$\bar{x}_{t+1:t+H} = \bar{x}_{t+1:t+H} \times \sqrt{\sigma^2 + \epsilon} + \mu$$

## CycleNet 中的使用

CycleNet 采用不含可学习仿射参数的 RevIN 版本[^src-cyclenet]：

```python
# 前向
xt = (xt - mean) / (std + eps)
# 后向
pred = pred * (std + eps) + mean
```

## 消融实验结果

| 数据集 | 有 RevIN | 无 RevIN | 影响 |
|--------|---------|----------|------|
| ETTh2 | 显著提升 | - | 分布漂移严重 |
| Weather | 显著提升 | - | 分布漂移严重 |
| Solar | 性能下降 | - | 夜间零值影响均值计算 |

在大多数情况下 RevIN 带来更好的性能，但在 Solar 数据集上由于夜间零值段的影响导致性能下降[^src-cyclenet]。

## 与其他模型及改进路线的对照

围绕非平稳时序的尺度漂移与分布偏移，主流预测、插补与检索模型沿「作用位置 × 统计作用域 × 分布偏移应对机制 × 推理开销」形成了正交设计取舍[^src-cyclenet][^src-probts][^src-timebridge][^src-timealign]：

| 路线 / 代表工作 | 作用位置 | 统计作用域与机制 | 关系定位与主要边界 | 推理额外开销 |
|---|---|---|---|---|
| 标准 RevIN（[[patchtst\|PatchTST]] / [[tide\|TiDE]] / [[srsnet\|SRSNet]] 等） | 输入入口 + 输出末端 | 整段输入窗口均值/方差归一化并在末端反归一化；TiDE 将开关设为验证集超参 | 经典基线；长程对冲趋势漂移，但在强季节 Traffic 或夜间零值 Solar 上可能退化[^src-cyclenet][^src-patchtst][^src-tide][^src-srsnet][^src-probts] | 极低 |
| 预处理/检索扩展（[[nuwats\|NuwaTS]] / [[zeus\|Zeus]] / [[pir\|PIR]]） | 插补前 / tokenization 前 / 检索编码 | NuwaTS 对缺失置零后做 RevIN；Zeus 在点分词前去尺度；PIR 用 RevIN 统一检索相似度编码 | 同构复用；消除跨域幅度差或相似度漂移，不直接校准未来段分布偏移[^src-nuwats][^src-2607-01918][^src-pir] | 极低 |
| 均值缩放（[[probts\|ProbTS]] 短程概率线） | 输入入口 + 输出末端 | 仅按绝对均值缩放（mean scaling），不做方差归一化 | 同槽位互斥；短程与 NAR 概率模型（CSDI/TimeGrad 等）上比 RevIN 更稳[^src-probts] | 极低 |
| [[trailing-fraction-local-normalization\|尾部比例局部归一化]]（[[searchcast\|SearchCast]]） | 输入入口 + 输出末端 | 仅取输入窗口尾部 $0.3\%\text{–}30\%$ 片段计算统计量 | 瓶颈接力 $\Delta$；Ridge 搜索中整窗 RevIN 几乎不被选中，避免模糊 regime 边界[^src-2606-27282-ltsf-linear-models] | 极低 |
| 非对称局部去趋势（[[timebridge\|TimeBridge]]） | 仅变量内注意力 $Q, K$ | patch 级平滑作差去趋势，$V$ 与跨变量注意力保留原始非平稳性 | 特例演进；保留跨变量长期协整信号并省去末端反归一化[^src-timebridge] | 无独立归一化头 |
| 预测端白化残差（[[source-volarm\|VolaRM]]） | 预测输出端残差 | 以局部外推基准 $(\mu,\sigma)$ 白化未来残差再经门控还原 | 跨槽位正交；逐预测步适配时变波动率，但存在 $\sigma$ 估计误差放大风险[^src-volarm] | 需算基准与门控 |
| 训练期未来重构锚点（[[source-timealign\|TimeAlign]]） | 训练期中间隐层（主干仍保留 RevIN） | 增设参数独立未来自重构支路作截断梯度锚点，对齐局部余弦与特征协方差 | 瓶颈接力 $\Delta$；弥补历史 RevIN 丢失的高频与未来分布特征，受离群值与补零影响[^src-timealign] | 零（推理丢弃重构支路） |

从演进脉络看，早期以 PatchTST 为代表的「RevIN → 通道独立 → patch」流水线将整窗标准化设为默认前置；后续工作分别沿两条轴收敛出差异化取舍[^src-patchtst][^src-probts]：

- **作用域收缩（去趋势与局部化）**：ProbTS 指出 RevIN 主要对冲趋势效应、在短程概率及 NAR 模型上并不总优于均值缩放；SearchCast 在线性测试床上发现整窗统计往往模糊 regime 边界，最优作用域常收缩至窗口尾部比例；TimeBridge 则将去平稳下沉到 patch 级且限制在变量内 $Q,K$，避免剥离跨变量协整[^src-probts][^src-2606-27282-ltsf-linear-models][^src-timebridge]。
- **训练与输出端补足（克服历史统计盲区）**：历史窗口统计量无法预知未来分布突变，VolaRM 转而在预测端估计局部 $(\mu,\sigma)$ 对残差做逐点白化；TimeAlign（ICLR 2026）则保留主干前端历史 RevIN，转在训练期以未来自重构分支校准隐层高频与协方差分布，推理期丢弃该支路[^src-volarm][^src-timealign]。

## 相关页面

- [[unica|UniCA]] — 泛化扩展：统一协变量适应框架，扩展 RevIN 至分类/图像/文本等异构协变量分布漂移[^src-unica]
- [[unified-covariate-adaptation]] — 上位概念：统一协变量适应框架与归一化定位
- [[ar-vs-nar-decoding]] — 跨槽位交互：与归一化方案交互的解码范式轴
- [[latent-space-future-state-prediction]] — 跨槽位连接：TimeAlign 所属的潜空间未来状态监督技术谱系[^src-timealign]

## 引用

[^src-unica]: [[source-unica]]
[^src-cyclenet]: [[source-cyclenet]]
[^src-patchtst]: [[source-patchtst]]
[^src-nuwats]: [[source-nuwats]]
[^src-probts]: [[source-probts]]
[^src-tide]: [[source-tide]]
[^src-srsnet]: [[source-srsnet]]
[^src-pir]: [[source-pir]]
[^src-2606-27282-ltsf-linear-models]: [[source-2606-27282-ltsf-linear-models]]
[^src-2607-01918]: [[source-2607-01918]]
[^src-timebridge]: [[source-timebridge]]
[^src-volarm]: [[source-volarm]]
[^src-timealign]: [[source-timealign]]
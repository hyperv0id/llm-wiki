---
title: "STACI: Spatio-Temporal Aleatoric Conformal Inference"
type: source-summary
tags:
  - spatio-temporal
  - gaussian-process
  - uncertainty-quantification
  - conformal-prediction
  - bayesian-neural-network
  - variational-inference
created: 2026-12-13
last_updated: 2026-12-13
source_count: 1
confidence: medium
status: active
---

# STACI: Spatio-Temporal Aleatoric Conformal Inference

时空场插值长期面对一对取舍：高斯过程（GP）给出可解释的偶然不确定性，但似然计算随观测数三次方增长，只能靠平稳可分离的协方差核维持可算性；深度网络能扩到百万级观测，却常把响应的协方差简化成逐点独立，丢掉场本身的相关结构[^src-staci]。而所有为了可算性做的谱截断与网络近似，又会让方差估计偏离真实值，名义覆盖率随之失效[^src-staci]。STACI 把这一矛盾拆成两段处理：先用神经网络提取坐标隐特征，将平稳核放松为随位置变化的非平稳核，并通过粒子变分训练的贝叶斯网络输出预测均值与未经校准的工作方差；随后对每个预测点只取时空距离最近的若干邻居，在这个局部子集上运行共形推断，把预测区间重新校准到名义覆盖率[^src-staci]。论文报告该组合在两套百万级数据集上的估计误差不高于可扩展 GP 与深度 GP 基线，共形区间则明显更窄、区间分数更低[^src-staci]。

## 核心做法

- **非平稳谱表示**：先用多层感知机（隐式神经表示）从时空坐标提取 $p$ 维隐特征，并将其拼入随机傅里叶特征的相位输入中，使每个频率向量从「空间 2 维 + 时间 1 维」扩展到同时包含这 $p$ 个隐特征分量，协方差因此随位置变化；频率按多元 $t$ 分布采样（对应 Matérn 族的重尾谱），振幅取零均值正态，正弦与余弦两支线性组合成场值，并附加一条把原始坐标直连输出的线性跳连[^src-staci]。这一结构等价于去掉偏置、激活函数取 $\cos$ 与 $\sin$ 的单隐层网络，隐层宽度即傅里叶特征个数[^src-staci]。
- **粒子变分给方差**：用斯坦变分梯度下降（SVGD）替代传统的马尔可夫链蒙特卡洛（MCMC）采样。它同时训练 $M$ 份网络副本，每步沿「核加权平均的对数先验与对数似然梯度」更新，再叠加一个核梯度排斥项防止副本坍缩到同一局部峰；以 $M$ 份副本的经验分布近似后验，预测均值取副本输出的算术平均，工作方差结合了副本间离散度与残差估计的噪声项，开方后得到工作标准误[^src-staci]。
- **局部共形补覆盖率**：先用网络估计的空间与时间尺度将坐标差标准化，按此归一化距离选取 $K$ 个最近邻；随后以「绝对残差除以工作标准误」作为非一致性评分，对每个候选值统计邻居中评分不低于该候选值的比例（含候选点自身共 $K+1$ 项），将比例高于显著性水平 $\alpha$ 的候选值集合作为预测区间[^src-staci]。可交换性仅在邻居子集上近似成立，前一步因谱截断与噪声方差估计带来的偏差由这里的局部经验分位数吸收[^src-staci]。

## 证据

1. **定位与主结论**：瞄准百万级观测的非平稳时空插值。在合成海平面与真实气溶胶数据集（真实集按日抽取一成样本训练）上，随机傅里叶特征主干的误差与似然表现最优，整体精度与局部平稳 GP 混合模型相当而耗时约为后者的三分之一[^src-staci]。
2. **真实涨点归因**：消融实验仅考察了隐层维度与训练采样率，未做核心组件移除；傅里叶主干在 $32$ 至 $256$ 维间的误差持平。区间质量的主要收益来自第二阶段的局部共形校准——单用贝叶斯网络的工作方差时区间分数明显较差，接入局部共形校准后区间分数减半且覆盖率不降[^src-staci]。
3. **证据缺口与负结果**：实证仅覆盖两套数据集，且真实集只取单月；覆盖率评估只报告了单一显著性水平，缺少多覆盖率水平测试；共形步骤对邻居等权处理，可交换性仅在局部近似成立[^src-staci]。

## 局限

论文自述两项边界：斯坦变分梯度下降的训练时间与显存随网络副本数 $M$ 增长，副本数偏小时后验探索不足、可能收敛到次优估计，进而动摇邻居子集可交换性这一前提；共形步骤对所有选中邻居等权，尚未按时空距离加权[^src-staci]。

## 相关页面

- [[conformal-prediction|Conformal Prediction]] — 同构/特例：把全局可交换性收窄为 $K$ 个时空最近邻的局部子集，是局部共形推断在时空场上的具体实例。
- [[spatio-temporal-decoupling|时空解耦]] — 同槽位互斥：显式解耦方案把时间惯性与空间状态记忆拆成双通道门控融合，STACI 则把空间与时间压成由网络估计尺度归一化的单一距离，由同一个邻居集承担两个方向的可交换性。
- [[bayesian-conformal-prediction|Bayesian Conformal Prediction]] — 同槽位互斥：两者都是「贝叶斯方差先给工作区间、共形推断再校正」的两段式，但校正来源不同，前者靠时间维度的指数折扣，STACI 靠时空邻域上的经验分位数。

> 出版：NeurIPS 2025（39th Conference on Neural Information Processing Systems，2025）；Brandon R. Feng、David Keetae Park、Xihaier Luo、Arantxa Urdangarin、Shinjae Yoo、Brian J. Reich（North Carolina State University / Brookhaven National Laboratory / University of the Basque Country）。

[^src-staci]: [[source-staci]]

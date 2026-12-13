---
title: "Diff-RNTraj: A Structure-aware Diffusion Model for Road Network-constrained Trajectory Generation"
type: source-summary
tags:
  - trajectory-generation
  - diffusion-model
  - road-network
  - hybrid-data
  - spatial-validity
created: 2026-12-13
last_updated: 2026-12-13
source_count: 1
confidence: medium
status: active
---

# Diff-RNTraj: A Structure-aware Diffusion Model for Road Network-constrained Trajectory Generation

现有轨迹生成方法输出的是地理坐标系里的经纬度点序列，生成结果不保证落在道路上，必须再跑一次地图匹配才能供下游使用，而地图匹配本身会累积误差：匹配失败的相邻点被接到互不连通的路段上，整条路径随之偏离真实走法[^src-diff-rntraj]。Diff-RNTraj 把生成目标直接换成路网约束轨迹，每个点由所在路段编号与沿该路段的移动比例共同确定，生成这类数据即可跳过地图匹配环节[^src-diff-rntraj]。难点在于路段是离散量、移动比例是连续量，现有扩散模型只对单一数据类型有效；作者的做法是先把离散路段换成预训练嵌入、与移动比例拼成一个连续张量，用连续扩散统一生成，采样后再按嵌入检索还原路段编号[^src-diff-rntraj]。为压住「解码出来的相邻路段互不连通」这一失效模式，训练时把当前估计解码成的路段序列送回由真实轨迹统计的转移图做连通性惩罚[^src-diff-rntraj]。在两个城市出租车数据集上，生成轨迹的分布距离低于规则方法与两阶段基线，且路段连通率最高[^src-diff-rntraj]。

## 核心做法

论文不改造扩散过程本身，只是把「混合类型数据如何用连续扩散生成」拆成向量化、扩散、解码三步，再用一个惩罚项把路网拓扑引入训练目标：

- **向量化：把离散路段映入连续空间。** 先用已有的路网表示方法预训练一张路段嵌入表，再把一条含 $T$ 个点的轨迹表示成连续张量 $X \in \mathbb{R}^{T \times (D+1)}$（$D$ 为嵌入维度）：前 $D$ 个通道是各点所在路段的预训练嵌入，最后一个通道是线性缩放到 $[-1,1]$ 的移动比例[^src-diff-rntraj]。离散编号不进入扩散过程，扩散只需面对稠密张量；路段与比例在同一个张量里一起加噪、一起去噪，这是本文与「分别建两个扩散模型生成路段和比例」的分野，后者会丢掉二者的相关性[^src-diff-rntraj]。
- **扩散：用空洞残差卷积去噪。** 前向过程与标准去噪扩散概率模型（DDPM）相同；反向去噪网络沿用 WaveNet 式结构，由若干层空洞一维卷积（空洞率在块内逐层翻倍）作主干，每层注入扩散步的正弦位置编码，卷积输出经 $\sigma(\cdot) \odot \tanh(\cdot)$ 门控（Sigmoid 与 $\tanh$ 逐元素相乘）后一路做残差、另一路跨层累加成噪声预测[^src-diff-rntraj]。卷积可并行，不必像 LSTM 那样逐步推进；论文另有把主干换成 Transformer 与 LSTM 的对照，两者都更差，作者归因于前者引入远处无关点的噪声、后者只沿历史点递归而看不到后续点[^src-diff-rntraj]。
- **解码：通道拆分 + 嵌入检索。** 采样结果按通道切开，最后一个通道线性还原成移动比例；前 $D$ 个通道与预训练嵌入表逐行算余弦相似度并取最大值，得到路段编号[^src-diff-rntraj]。连续样本由此落回离散候选集，避开了二值编码那种需要阈值判定、单比特错误即可切断整条轨迹的解码方式[^src-diff-rntraj]。
- **训练：三项相加。** 噪声预测误差、由估计噪声反推的干净张量与真值的重构误差，以及空间连通性惩罚（把当前估计解码成路段序列后，相邻两点在转移图中无边即罚 1）[^src-diff-rntraj]。

## 证据

1. **定位与主结论**：在 Porto、Chengdu 两个出租车数据集上，四项分布距离（总距离、分段、网格密度、路段）均低于规则基线（随机游走/马尔可夫）与两阶段基线（生成 GPS 点后再做地图匹配），路段连通率最高；两阶段基线仅约 82%（Porto）与 61%（Chengdu）的生成点能匹配上路网[^src-diff-rntraj]。
2. **真实涨点归因**：去掉空间连通性惩罚后连通率下降最显著（Porto 由约 91% 降至约 80%，Chengdu 由约 93% 降至约 88%）；去掉预训练嵌入、改用二值编码或替换去噪主干（Transformer / LSTM）也均变差，涨点来自「预训练嵌入 + 连通性惩罚」主线[^src-diff-rntraj]。
3. **证据缺口与负结果**：仅在两个固定采样间隔（15 秒 / 30 秒）数据集验证，未与同为路段级的生成方法同台对比，且缺条件引导下的逐条保真度评估；消融中移除连通性惩罚的变体同时退回纯噪声损失，惩罚与重构项的贡献未拆开测量[^src-diff-rntraj]。

## 局限

论文自述模型侧重整体分布建模、缺少条件信息引导，因而无法判断某条生成轨迹是否异常，例如某条看似绕路的轨迹是否属于无效绕行[^src-diff-rntraj]。

## 相关页面

- [[diffusion-model|扩散模型]] — 同构/特例：DDPM 的连续扩散被原样套到「路段嵌入 + 移动比例」拼接张量上，只在解码端增设嵌入检索。
- [[road-network-representation-learning|道路网络表示学习]] — 跨槽位正交：本文不训练路段表示，直接取预训练嵌入作扩散输入与检索码本，路段表示在此是上游组件而非研究对象。
- [[source-unitraj|UniTraj]] — 同槽位互斥（轨迹表示口径）：UniTraj 把输入压到经纬度与时间戳换取跨城市泛化，Diff-RNTraj 把轨迹压到路段编号与移动比例换取生成结果的路网合法性。
- [[trajar|TrajAR]] — 同槽位互斥（任务设定）：TrajAR 条件化预测路口多道路使用者未来轨迹，本文做无条件的整条轨迹生成，只在「离散路段序列 + 连续几何量」的表示形式上相邻。

> 出版：IEEE Transactions on Knowledge and Data Engineering（已录用，卷期未定）；arXiv:2402.07369v2（2024-09-11）；Tonglong Wei、Youfang Lin、Shengnan Guo、Yan Lin、Yiheng Huang、Chenyang Xiang、Yuqing Bai、Huaiyu Wan（北京交通大学）。

[^src-diff-rntraj]: [[source-diff-rntraj]]

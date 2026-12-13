---
title: "Traffic Forecasting"
type: concept
tags:
  - time-series
  - spatial-temporal
  - intelligent-transportation
created: 2026-04-27
last_updated: 2026-12-13
source_count: 80
confidence: high
status: active
---

# Traffic Forecasting

Traffic forecasting is the task of predicting future traffic states (speed, flow, occupancy) based on historical observations from sensor networks[^src-hyperd-hybrid-periodicity-decoupling]. It is a core component of Intelligent Transportation Systems (ITS), enabling route planning, traffic control, and congestion management.

## Core Challenges

Two main dependencies must be modeled simultaneously[^src-hyperd-hybrid-periodicity-decoupling]:

- **Spatial correlations** — dependencies among sensors, including road topology, geographic proximity, and similarity of usage patterns
- **Temporal dynamics** — trends, seasonality, daily/weekly rhythms, and abrupt changes over time

## Methods

### Classical
ARIMA, VAR, and SVR fail to capture non-linear spatial correlations[^src-hyperd-hybrid-periodicity-decoupling].

### Deep Graph-Based
The dominant paradigm since [[dcrnn|DCRNN]] (2018): Graph Neural Networks (GNNs) combined with temporal models (TCN, RNN, attention). Key milestones include [[dcrnn|DCRNN]], [[stgcn|STGCN]] (2018), [[source-astgcn|ASTGCN]] (2019), [[gwnet|GWNet]] (2019), STSGCN (2020), STFGNN (2020), [[d2stgnn|D²STGNN]] (2022), and STGODE (2021)[^src-hyperd-hybrid-periodicity-decoupling].

### Signal-Level Decoupling
[[dcrnn|DCRNN]] 与 [[gwnet|GWNet]] 都把传感器读数整体当成扩散过程的结果。[[d2stgnn|D²STGNN]]（PVLDB 2022）把每条序列拆成从邻居扩散进来的 diffusion signal 与本地产生、与其它传感器无关的 inherent signal，用估计门给出扩散占比、用 backcast 残差分解把已解释的部分扣掉，两支路分别由时空局部化卷积与 GRU+自注意力建模[^src-2206-09112-d2stgnn]。它的解耦对照（Table 4）在 METR-LA h12 MAE 上是 D²STGNN† 3.38 / D²STGNN‡（去掉门与残差）3.51 / GWNet 3.53，说明收益主要来自分解本身而非动态图[^src-2206-09112-d2stgnn]。机制细节见 [[diffusion-inherent-signal-decoupling]] 与 [[spatial-temporal-localized-convolution]]。

### Transformer-Based
STTN (2020), GMAN (2020), [[pdformer|PDFormer]] (2023)[^src-pdformer-jiang-2023], and [[staeformer|STAEformer]] (2024) use attention mechanisms to model global spatial-temporal dependencies[^src-hyperd-hybrid-periodicity-decoupling]. [[source-hutformer|HUTFormer]]（2025）将交通预测视距扩展至 1 天（288 步），用不重叠分段投影与三路可学习时空嵌入替代图卷积，并由分层窗口自注意力 U-Net 编码器配合跨尺度交叉注意力解码器逐级细化长期预测[^src-hutformer]。

### Identity-Injection / Graph-Free MLP
[[stid|STID]]（CIKM 2022）将空间与日内/周内时间身份做成可训练查表嵌入拼入线性投影后的历史窗口，经残差多层感知机与线性回归头直接预测，在 5 个数据集上取得与同代强图基线持平或略优的精度且单轮训练耗时低约一个量级，将时空建模重述为样本可区分性问题[^src-stid]。

### Dataset Distillation
[[source-stemdist|STemDist]]（arXiv 2026）在时间与空间两维同时做数据集蒸馏：以位置数量无关的自注意力位置编码器替换按索引学得的位置嵌入，再结合 K-means 位置聚类与每轮随机子集梯度匹配，在 GBA/GLA/CA 等基准同压缩率下比九个基线训练更快、显存更省且误差更低[^src-stemdist]。

### LLM-Based Traffic Forecasting
2024 年出现一批直接把 LLM 用于交通预测的工作，按 token 化方式和微调策略分成几条不同路线。

[[source-st-llm|ST-LLM]]（MDM 2024）把每个站点每个时间步当一个 token（$N$ 个站点 → $N$ 个 token），把 attention 的序列维度从时间轴**反转**到空间轴，用 GPT2 做站点间 self-attention；三嵌入（pointwise conv token / day+week 位置编码 / 不依赖邻接矩阵的 adaptive spatial）融合后接 PFA——前 $F$ 层全冻结、后 $U$ 层只解冻 MHA（作者判断预训练知识主要在 FFN）。论文正文自述平均 MAE 比 OFA 低 22.5%、比 LLAMA2 低 20.8%（按 Table II 四场景 MAE 均值核算实际约 8% 与 6%，正文与表格不自洽），且只在 2 个 2016 年 NYC 数据集验证，"zero-shot" 仅指 NYC 域内迁移[^src-st-llm]。

[[source-tpllm|TPLLM]]（arXiv 2024）不含自然语言 prompt，完全冻结 GPT-2 只训 LoRA 注入的 attention Q/K（约 0.95% 参数）；PeMS08 全样本 MAE 15.45 vs ASTGCN 18.33，few-shot 退化幅度最小（+2.64 vs +4.14）[^src-tpllm]。

[[source-how-llm-understand-st|STG-LLM]]（arXiv 2024）用 STG-Tokenizer 把**每个节点整体**编码成一个 token（token 内承载 $L\times F$ 完整历史序列），$N$ 个节点只需 $N$ 个 token；STG-Adapter 仅一层线性编码 + 一层带残差解码，冻结 GPT2 只微调位置编码和 layer norm，可训练参数 1.70%。PEMS07 MAE 19.82 全指标超 [[pdformer|PDFormer]]（20.62），且在无显式图结构的 Electricity 上优于 GraphWaveNet 233.72；消融显示 tokenizer 是最关键组件（去掉后 PEMS04 MAE 18.14→26.91）[^src-how-llm-understand-st]。

[[source-physics-aware-reprogramming|REPST]]（arXiv 2024）走 reprogramming 路线：时空数据按 patch 编码成 query，对 Gumbel-Softmax top-K 采样出的 1000 词扩展词汇表做 cross-attention，冻结 GPT-2；物理约束来自 Koopman/DMD 演化矩阵 SVD 得到的可解释模态（红绿灯周期、风向驱动的污染），用于重构降噪，优于 Fourier 频率强度分解。METR-LA MAE 3.63/RMSE 7.43，zero-shot NYC→CHI 2.03 vs TimesFM 9.07[^src-physics-aware-reprogramming]。

[[source-flashst|FlashST]]（ICML 2024）不改 LLM，而是做 model-agnostic 的 prompt-tuning：预训练阶段在 PEMS03/04/07/08 训 300 epochs，适配阶段冻结下游模型只训 prompt 网络 20 epochs，并用 InfoNCE 均匀性损失（τ=0.3、λ=1.0）对齐预训练与下游嵌入分布。四个目标数据集全胜 13 基线（PEMS07(M) MAE 2.59 vs MTGNN 2.70），训练时间降低 20%-80%；与 [[opencity|OpenCity]] 同一一作，代表从 prompt-tuning 到基础模型的演进[^src-flashst]。

### Structural-Entropy-Guided Attention
[[multispans|MultiSPANS]] (WSDM 2024) 用结构熵最小化从路网导出编码树，把逐层社区划分变成多层注意力掩码（L 个掩码分给 L 个注意力头，其余头不掩码保持全局注意力），并以相对结构熵沿编码树路径求和作为层级相关分数加进空间注意力 logits。论文报告在 PEMSD4/8 上相对 SOTA 平均提升 MAE 2.57%、MAPE 2.16%、RMSE 3.78%；更长历史窗口（12→48 步）经时间卷积 stride 压缩后以约 332K 参数继续提升精度[^src-multispans]。见 [[structural-entropy]]。

### Frequency-Domain
[[fedformer|FEDformer]] (ICML 2022) applies Fourier and Wavelet transforms in its [[frequency-enhanced-block|FEB]]/[[frequency-enhanced-attention|FEA]] blocks and [[moe-decomposition|MOEDecomp]] for adaptive seasonal-trend decomposition, but treats frequency components uniformly without separating periodic from residual signals. FreTS (NeurIPS 2023) and StemGNN (2020) follow similar uniform processing in the frequency domain[^src-hyperd-hybrid-periodicity-decoupling].

[[adafre|AdaFre]]（AAAI 2026）把输入按 DFT 有效频带切成 $P=4$ 条 band-limited 时域视图，每个频带配对同序号的拉普拉斯特征向量分组（[[frequency-specific-spatial-embedding|频率特异谱嵌入]]），再以节点级温度 softmax + top-$K$（$K=2$）只激活 $K$ 个频带分支、按归一化权重融合，backbone 取 [[stid|STID]]。与 FEDformer 一路把频域当作统一处理对象不同，AdaFre 显式建模了频率重要性随上下文变化、空间依赖随频率变化这两点，并以均衡损失抑制路由坍塌[^src-adafre]。PeMSD3/4/7/8 输入 288 步预测 12 步，对 22 个基线 MAE 14.27 / 17.89 / 18.58 / 12.99 全部最低（PeMSD4 次优 HimNet 18.14，PeMSD8 次优 STWave 13.42），参数量 337K 低于 AGCRN 763K 与 HimNet 11B[^src-adafre]。见 [[band-limited-temporal-decomposition]]、[[frequency-pathway-routing]]、[[frequency-balance-loss]]。

### Periodicity-Decoupled
[[hyperd|HyperD]] (2025) explicitly decouples periodic and residual components: learnable daily/weekly periodic tables supply the periodic profile, and a frequency-domain branch models the residual[^src-hyperd-hybrid-periodicity-decoupling].

### Accident-Aware
Traditional models assume stationary traffic patterns but fail during accidents which create non-stationary perturbations with directional shockwaves. ConFormer (KDD 2026) addresses this through accident-aware graph propagation and Guided Layer Normalization (GLN), achieving up to 10.7% improvement in accident scenarios[^src-conformer].

### Incident-Guided
Extending beyond accidents, [[igstgnn|IGSTGNN]] (KDD 2026) explicitly models the impact of broader non-recurrent incidents (accidents, weather, hazards, breakdowns, etc.) through two plug-and-play modules: [[incident-context-spatial-fusion|ICSF]] captures heterogeneous spatial influence via attention + spatial relationship tensor, and [[temporal-incident-impact-decay|TIID]] models temporal decay via Gaussian function. Achieves 5.65% average MAE improvement on Alameda dataset[^src-incident-guided-st-forecasting].


### Self-Supervised Deviation Learning
[[st-ssdl|ST-SSDL]] (NeurIPS 2025) introduces self-supervised deviation learning to explicitly model dynamic deviations between current observations and historical patterns. Using weekly historical anchors + learnable prototypes + contrastive/deviation losses on a GCRU backbone, it achieves SOTA on 6 benchmarks (METRLA, PEMSBAY, PEMSD7(M), PEMS04/07/08) with only 100K params on PEMS08[^src-st-ssdl]. Its [[ssdl|SSDL]] method quantifies continuous deviation without external labels, complementing the binary-threshold anomaly detection paradigm.

### Contrastive Auxiliary Regularization
[[stgcl|STGCL]]（SIGSPATIAL 2022）把对比损失当作辅助正则项与预测任务联合训练，不动网络结构、推理零开销。PEMS-04 上两阶段「对比预训练 + 微调」反而劣于基线（GWN 的 MAE 由 19.33 变成 20.22/20.67），因为对比学习优化的 uniformity 利于分类而非连续回归；端到端联合学习并把对比放在图级，则在 GWN、MTGNN、DCRNN 与 AGCRN 上一致改善，并用 time-of-day 阈值剔除时间邻近的假硬负样本[^src-stgcl]。

[[source-st-ssl|ST-SSL]]（AAAI 2023）同样把自监督信号与预测任务联合训练，但方向不同：它显式建模被共享参数空间抹平的**空间/时间异质性**——空间侧用自适应图增强（按区域聚合嵌入余弦相似度 $q_{m,n}$ 决定掩码流量与增删边，扰动比例 0.1）生成软聚类伪标签做 cross-entropy，并用单纯形约束 + 最大熵正则防塌缩；时间侧把同一时间步的区域级与城市级嵌入当正对做对比判别（$g=\sigma(v_{t,n}^\top W_3 s_t)$）。NYCBike1/2、NYCTaxi、BJTaxi 四数据集 8 基线 MAE 全面最优（BJTaxi In 11.31 vs 该列最优基线 ST-ResNet 12.12），但只做 $t+1$ 单步预测、无预训练可迁移性[^src-st-ssl]。

### Large-Scale Long-Horizon
FaST (KDD 2026) addresses computational bottlenecks in large-scale graphs (8,600+ nodes) with long-horizon predictions (672 steps = 1 week) using [[adaptive-graph-agent-attention|AGA-Att]] for O(N·a) spatial complexity and [[mixture-of-experts|Dense MoE]] for efficient feature extraction. Achieves 4.4%-18.4% MAE improvement over SOTA with 1.3x-2.2x faster inference[^src-fast-long-horizon-forecasting].

[[source-stwave|STWave]]（ICDE 2023；期刊扩展版 STWave+ 发表于 TKDE 2023）走频域解耦路线：Disentangling Flow Layer 用一级 DWT 把流量拆成低频趋势与高频波动，双通道分别用 masked temporal self-attention 与 dilated causal convolution 建模；ESGAT 的 Query Sampling 只对 topk-pooling 选出的 $\lceil\log N\rceil$ 个活跃节点算注意力，复杂度从 $O(N^2T)$ 降到 $O(TN\log N)$。四个 Caltrans PeMS 数据集 MAE 全面最优（PeMSD4 18.50 vs AGCRN 19.83，PeMSD7 19.94 vs 22.37，PeMSD8 13.42 vs 15.95）。其 "long-term" 指低频分量的长期趋势依赖，输入输出仍是 12→12 步（1 小时），不是长时程预测[^src-stwave]。

### Pre-training & Masked Autoencoder

Before STD-MAE, [[gpt-st|GPT-ST]] (NeurIPS 2023) pioneered the MAE pre-training paradigm for spatio-temporal graphs. GPT-ST is a plug-and-play pre-training framework that uses a customized temporal hypergraph encoder, a hierarchical spatial capsule clustering network, and a cluster-aware adaptive mask strategy. It seamlessly integrates with 13 diverse downstream STGNN baselines (STGCN, GWN, MTGNN, MSDR, etc.) without modifying their architectures, achieving universal performance improvement across 4 datasets[^src-gpt-st].

[[std-mae|STD-MAE]] (IJCAI-2024) proposes a spatial-temporal-decoupled masked pre-training framework for traffic forecasting. It addresses a critical limitation of end-to-end models: short input horizons (typically 12 steps = 1 hour) that cause a **[[spatiotemporal-mirage|spatiotemporal mirage]]** — similar input sequences leading to dissimilar future values and vice versa. STD-MAE pre-trains two decoupled masked autoencoders (S-MAE for spatial, T-MAE for temporal) on long sequences (e.g., 864 steps = 3 days), learning clear spatiotemporal heterogeneity representations that can enhance any downstream predictor. On six PEMS benchmarks, STD-MAE achieves SOTA performance with 22.6%-72.5% faster pre-training than comparable methods[^src-2312-00516-std-mae].

这条路线可追溯到 [[source-step|STEP]]（KDD 2022）：TSFormer 把历史序列按 patch size 12 切成互不重叠 patch（METR-LA/PEMS-BAY 取 168 个 patch 即一周），随机掩码 75% 后只对被掩 patch 算 MAE 重建损失，非对称 encoder 4 层 + decoder 1 层，可学习位置编码是关键（换 sinusoidal 学不到有效表征）；图结构学习沿用 GTS 框架但改用 TSFormer 表征算 kNN 图做交叉熵正则，$\lambda=1/\lceil epoch/6\rceil$ 逐步衰减跳出 kNN 约束。下游冻结 encoder，patch 表征经 semantic projector 与 Graph WaveNet 隐层相加。METR-LA H3 MAE 2.61 vs GWNet 2.69（$p<0.05$）、PEMS04 H3 17.34 vs 18.15[^src-step]。

[[source-st-mae|STMAE]]（CIKM 2024）把掩码策略细化并做成**即插即用**框架（与 [[std-mae|STD-MAE]] 是不同论文）：空间掩码用 biased random walk（融合 BFS/DFS）掩**路径**而非节点，时间掩码因交通数据信息密度低改用 patch 级 Bernoulli 采样 + 共享 mask token；微调时丢弃两个 decoder，encoder 接回原 backbone。以 AGCRN 为骨干，PEMS04 MAE 19.39→19.05、PEMS08 15.65→15.01，对比式 SSL 的 [[stgcl|STGCL]] 在 PEMS04 为 19.23；不过论文正文"always outperforms STGCL"与自身表格冲突——Table 1 的 DCRNN/PEMS03 上 STGCL 15.64 优于 STMAE 15.74。STMAE 不需要手工数据增强[^src-st-mae]。

### Regularized Adaptive Graph Convolution
[[ragc|RAGC]] (arXiv 2026) tackles two limitations of adaptive graph learning for large-scale networks: O(N²) graph convolution complexity and lack of node embedding regularization. It proposes [[efficient-cosine-operator|ECO]] for O(N) graph convolution via cosine similarity decomposition, and integrates [[stochastic-shared-embedding|SSE]] with adaptive graph convolution through a [[residual-difference-mechanism|residual difference mechanism]] that suppresses SSE-induced noise while retaining regularization benefits. On four LargeST datasets (716–8,600 nodes), RAGC consistently achieves the best prediction accuracy with competitive training/inference speed[^src-ragc-efficient-traffic-forecasting].

### Road Network Representation Learning
While traffic forecasting predicts future values at sensor locations, **road network representation learning** is a related but distinct task: learning reusable vector embeddings for road segments that capture both spatial structure and functional semantics. These embeddings generalize across diverse downstream tasks (next-location prediction, label classification, destination prediction, route planning) rather than being task-specific[^src-hifinet].

[[hifinet|HiFiNet]] (AAAI 2026) introduces hierarchical frequency-decomposition GNNs for this task, constructing a three-level graph (segment→locality→region) where learnable cross-attention assignment matrices enable localized graph frequency decomposition. The model separates low-frequency (smooth global commuting patterns) and high-frequency (local city-center variations) signals, processes them through a [[topology-aware-graph-transformer|Topology-Aware Graph Transformer]], and fuses the enriched components. On Beijing/Chengdu/Xi'an datasets, HiFiNet achieves SOTA across all four tasks, with ablation confirming both hierarchy and frequency decomposition as critical[^src-hifinet]. See [[road-network-representation-learning]] and [[graph-frequency-decomposition]] for detailed treatment.

### Flow Matching / Frequency-Domain
[[freqflow-ts|FrèqFlow/SpectFlow]] (NeurIPS 2025) is the first framework to apply conditional flow matching in the frequency domain for deterministic MTS traffic forecasting. With only 89k parameters, it uses a complex-valued linear layer for frequency interpolation and a flow matching head for residual learning. On Brussels, PEMS08, and PEMS04 datasets, it achieves 7% average RMSE improvement over Moirai-MoE and diffusion baselines ([[d3vae|GCRDD]], [[diffstg|DiffSTG]], [[pristi|PriSTI]], SpecSTG)[^src-2511-16426].

### Dynamic Graph with Meta-Parameters
[[metadg|MetaDG]] (AAAI 2026) proposes a new paradigm: extending dynamics from only generating dynamic adjacency matrices to also generating **meta-parameters** (node-wise model weights) at each time step. This pushes the field from ST-isolated modeling (where spatial and temporal dimensions use separate base model structures) toward [[st-unification|ST-unification]]. Key components: (1) Dynamic Node Generation (DNG) — time-gated fusion of static embeddings and hidden states; (2) Spatio-Temporal Correlation Enhancement (STCE) — spatial cross-attention + temporal smoothing; (3) [[dynamic-graph-qualification|Dynamic Graph Qualification (DGQ)]] — qualifying edge reliability via cross-time-step similarity. SOTA on PEMS03/04/07/08 across all metrics, with particular advantage in long-term prediction[^src-metadg]. [[source-dynags|DynAGS]]（NeurIPS 2025）则聚焦自适应图在分布式部署时的跨节点通信瓶颈：每个节点仅依据自身局部历史与当前观测的时序交叉注意力，在无需节点间通信的前提下逐时间步独立生成稀疏掩码（Hard Concrete + $L_0$ 正则）与时变自适应邻接增量，在九个数据集上实现 99.5% 剪枝率下较静态局部化少约 40 倍通信量而精度相当[^src-dynags]。

### Probabilistic / Diffusion-Based
Deterministic models only output point estimates, lacking uncertainty quantification. Probabilistic methods address this gap:
- **[[specstg|SpecSTG]]** (arXiv 2024) is the first spectral diffusion framework for probabilistic STG forecasting. It generates the graph Fourier representation of future time series instead of raw sequences, naturally embedding spatial dependencies into the diffusion process. With [[fast-spectral-graph-convolution|Fast Spectral Graph Convolution]] reducing graph convolution complexity from $O(N^2)$ to $O(N)$, SpecSTG achieves up to 8% RMSE improvement and 3.33× training speedup over [[d3vae|GCRDD]] (the most efficient existing diffusion method)[^src-2401-08119-specstg].
- **[[ustd|USTD]]** (SIGSPATIAL 2024) unifies forecasting and kriging into a single diffusion framework. Key innovation: pre-trained GWNet-style encoder (with graph sampling + 75% masking) separately from task-specific gated attention denoisers (TGA for forecasting, SGA for kriging). This decoupled training strategy enables USTD to become the first diffusion STG model to surpass deterministic baselines on forecasting (CRPS ↓12% on PEMS-BAY). Other diffusion methods ([[timegrad|TimeGrad]], [[d3vae|GCRDD]], [[diffstg|DiffSTG]], [[pristi|PriSTI]]) operate in the original domain and treat sensors independently during probabilistic generation, limiting spatial information usage[^src-2401-08119-specstg].
- **[[source-diffusion-traffic-flow-inference|DP-TFI]]**（ICASSP 2023）处理的不是预测而是 fine-grained urban traffic flow inference：从 32×32 粗粒度流量图推断 128×128 细粒度图。diffusion 在此不作为主生成器，而是当数据增强器（Diffusion Probabilistic Augmentor）生成带不确定性的流量图实例，生成后仍过 $N^2$-Normalization；标题里的 relaxed structural constraint 指用 relax matrix 放宽「superregion 流量等于 subregion 之和」的硬约束（$\mu\approx0.02$-$0.03$ 最优，严格约束 $\mu=0$ 与过度放宽都更差）。TaxiBJ 四时段 RMSE/MAE/MAPE 全最优（P4 RMSE 3.429 vs UrbanPy 3.470）[^src-diffusion-traffic-flow-inference]。
- **[[ripcn|RIPCN]]**（KDD 2026）走的是**非生成式**第三条路：不学数据生成过程，而是直接参数化未来流量的时空协方差——用道路阻抗驱动的 [[spatiotemporal-principal-component|主成分网络]] 预测未来流量的前 $K{=}3$ 个时空主成分，推理一次前向即可沿主成分构造样本（$\hat{X}^P + t_k \sigma_k \boldsymbol{w}_k$），避开扩散模型的多步去噪。论文报告 PEMS03/04/08 + Seattle 四数据集全指标（含 CRPS/MIS）优于 [[diffstg|DiffSTG]]、[[csdi|CSDI]]、[[deepar|DeepAR]] 等 9 个概率基线，且推理时间低一个数量级（PEMS08 16.77s vs CSDI/PriSTI/DiffSTG 数百秒）[^src-ripcn]。
- **[[source-stup|STUP]]**（ESWA 2024）同样绕开多步采样，采用双流参数化高斯网络：以可学习时空嵌入初始化静态方差隐状态，并让动态方差隐状态与交通隐状态共享时空图卷积与全局自注意力权重同步演化，配合 GRU 门控与误差驱动方差下界约束同时输出点预测与置信区间（五数据集覆盖率约 94%–95%）[^src-stup]。
- **不确定性量化统一横评口径**：[[source-quantifying-uncertainty-st|Wu et al. (KDD 2021)]] 将 Bootstrap、分位数回归、样条分位数回归、MIS 回归、MC Dropout 与 SG-MCMC 接入同一 ConvLSTM / DCRNN 主干并用平均区间分数（MIS）评测，发现贝叶斯后验采样均值误差最低而频率派区间覆盖更充分，且点精度排序与区间质量并不同向[^src-quantifying-uncertainty-st]。系统对比见 [[spatiotemporal-uncertainty-quantification|时空不确定性量化]]。

### Spatial-Temporal Imputation
时空数据填补与预测紧密相关——填补缺失值是许多预测管道的前置步骤。GSLI（AAAI 2025）提出多尺度图结构学习框架，通过节点尺度学习解决特征异质性问题，通过特征尺度学习捕获跨特征空间依赖，在 6 个真实数据集上取得最优填补性能[^src-yang-gsli-2025]。ImputeFormer（KDD 2024）则通过低秩归纳偏置实现线性复杂度的 Transformer 填补[^src-2312-01728]。CoFILL（arXiv 2025）使用条件扩散模型进行时空填补[^src-cofill-spatiotemporal-imputation]。

### Mamba / SSM-Based
Mamba 的选择性状态空间模型也被应用于交通预测。Han et al. (NeurIPS 2024) 的统一框架揭示了 Mamba 的遗忘门 $\widetilde{A}_i$ 在交通场景中对应于空间衰减模式——附近传感器的相关性更强，这与遗忘门的局部偏置特性一致。该框架表明，交通特定的位置编码（如道路距离、转向关系）可替代遗忘门的循环计算，在保持并行性的同时捕获局部空间结构[^src-demystify-mamba-linear-attention-2024]。[[source-migc-cmamba|MIGC-CMamba]]（WWW 2026）则在时间侧将多尺度流量聚合序列绘成灰度热图送入视觉 Mamba 主干（与原始序列 Mamba 支路融合），空间侧以粒球聚类构造多粒度簇级与原图双路 Chebyshev 卷积，并以 BatchNorm 缩放因子门控做通道级时空互补[^src-migc-cmamba]。

### Spectral / Topological Methods

A growing line of work applies spectral and topological techniques to address fundamental GNN limitations in traffic forecasting:

**[[hifinet|HiFiNet]]** (AAAI 2026) introduces hierarchical frequency-decomposition GNNs, explicitly separating low-frequency (smooth global) and high-frequency (local variation) graph signals to mitigate over-smoothing[^src-hifinet].

**[[ssf|SSF (Spectral Sheaf Filtering)]]** (ICLR 2026, under review) is the first framework to model spatio-temporal data using **[[cellular-sheaf|cellular sheaves]]** from algebraic topology. Rather than uniformly propagating information along edges like standard GNNs, SSF assigns learnable **restriction maps** per edge that encode context-dependent transformation dynamics. It then applies a **heat kernel spectral filter** over the [[sheaf-laplacian|sheaf Laplacian]] — a generalization of the graph Laplacian that accounts for both topology and edge-specific transformation semantics. The sheaf Laplacian's eigendecomposition enables frequency-aware decomposition, with the heat kernel $e^{-\alpha\lambda}$ suppressing high-frequency noise while preserving low-frequency structural patterns. SSF achieves SOTA on METR-LA, PEMS-BAY, PEMS04, PEMS08, and NAVER-Seoul, with particularly dramatic long-horizon gains — e.g., NAVER-Seoul MAPE 1.03% at 15min vs. best baseline 8.32%. The sheaf structure naturally mitigates [[over-smoothing-in-gnns|over-smoothing]] because restriction maps prevent node representations from converging[^src-ssf].

### Koopman / Micro-Macro Coupled

A fundamentally different paradigm: modeling traffic at two scales simultaneously — microscopic vehicle trajectories and macroscopic flow density — unified under [[micro-macro-coupled-koopman-modeling|Koopman operator theory]] that lifts nonlinear dynamics to linear observation spaces[^src-mmckm].

**[[mmckm|MMCKM]]** (ICLR 2026 Poster) is the first framework to achieve this bidirectional coupling on dynamic vehicle graphs. Key innovations[^src-mmckm]:

- **[[vehicle-centric-graph-traffic-pde|Vehicle-Centric Graph PDE]]**: Discretizes the LWR advection-diffusion equation directly onto vehicles as Lagrangian graph nodes, preserving high-frequency perturbations that Eulerian grid methods lose. Advection operator $C^{\text{adv}}$ is skew-symmetric (energy-preserving), diffusion operator $L^{\text{diff}}$ is PSD (entropy-producing), both parameterized with constructive physical guarantees[^src-mmckm].
- **History-Free Koopman Evolution**: Both macro (density) and micro (trajectory) dynamics are evolved by time-invariant linear Koopman operators from a single snapshot — eliminating the trajectory tracking overhead of sequence-based methods. Spectral alignment couples Koopman eigenvalues to PDE operator spectra for stability[^src-mmckm].
- **[[intent-discriminator-koopman|Intent Discriminator]] (MoE)**: Selects among 5 parameter-bounded Koopman operators (free flow, car-following, lane changing, merging, emergency) with distinct spectral radii, oscillation frequencies, and actuation bounds. Koopman control via CrossAttention injects macro flow into micro dynamics with ISS stability guarantees[^src-mmckm].

On NGSIM and HighD, MMCKM achieves history-free trajectory prediction matching history-dependent SOTA methods (BAT, MS-STGCN, Vit-Traj) while outperforming CV at all horizons. Operator interval creates a trade-off: 0.1s excels short-term (RMSE=0.33 at 1s), 1.0s excels long-term via fewer iterations. Ablation: diffusion term critical (removal degrades macro 2.9–4.6%); Intent Discriminator contributes 29% at short horizon; Koopman control reduces error 37% at 5s[^src-mmckm].

### Mixture of Experts / Adaptive Routing
[[testam|TESTAM]] (ICLR 2024) is the first MoE-based spatio-temporal attention model for traffic forecasting. It uses three heterogeneous experts — identity (temporal-only), learnable static graph, and spatial attention — adaptively routed via [[memory-augmented-gating|memory-augmented gating]] with two classification losses that solve the MoE routing freeze problem in regression. With only 224K params, TESTAM achieves SOTA on METR-LA, PEMS-BAY, and EXPY-TKY, excelling on large-scale graphs (1,843-node EXPY-TKY) and non-recurring conditions through in-situ spatial modeling[^src-testam]. The [[time-enhanced-attention|time-enhanced attention]] mechanism eliminates autoregressive error propagation by directly attending from source to target time steps.

### Neuron-Level Analysis / Pattern Neuron Fine-Tuning

A fundamentally different approach operates at the **neuron level** rather than the architecture level. [[pn-train|PN-Train]] (ICLR 2025) discovers that specific neurons in transformer-based UTSMs — called [[pattern-neuron|pattern neurons]] — are stably associated with low-frequency patterns (holidays, extreme weather). By fine-tuning only the detected pattern neurons (<10% of total parameters) while freezing the rest, PN-Train significantly improves holiday forecasting without degrading non-holiday performance[^src-pn-train].

Key findings[^src-pn-train]:
- Pattern neurons concentrate in attention query/key components, confirming the attention mechanism's role in pattern capture
- Shallow layers capture general patterns, middle layers refine low-level features (hierarchical distribution)
- Perturbation-based detection (directly measuring prediction impact) outperforms gradient-based methods
- Only ~10 fine-tuning samples (R=10) needed — making it a low-cost enhancement to existing UTSMs

PN-Train uses [[staeformer|STAEformer]] as its backbone and outperforms 9 baselines including [[testam|TESTAM]] on Metro-Traffic, Pedestrian, and GBAP datasets[^src-pn-train].

### Lightweight / MLP-Based

A growing direction challenges the dominance of heavy Transformer-based STGNNs, prioritizing efficiency without sacrificing accuracy:

**[[bist|BiST]]** (PVLDB 2025) is the first model to break the input-label spatiotemporal consistency assumption via a **bidirectional learning paradigm**[^src-bist]. The forward process uses pure MLP layers with temporal decomposition and spatiotemporal embedding prompts to generate base predictions. The backward process explicitly models [[spatiotemporal-deviation|spatiotemporal deviation]] between input and label representations through a residual decoupling module (context features via virtual clusters + personalized features) and adaptive diffusion smoothing. On 13 datasets (up to 16,972-node XTraffic, 20-year XXLTraffic) vs 26 baselines, BiST achieves **8.13% improvement over SOTA** while using only **1.86% of training time** and **7.36% of memory**[^src-bist]. The GMRF-based spatiotemporal dynamics theory proves that optimal prediction = base prediction + diffusion-smoothed correction term[^src-bist].

STID (Shao et al., CIKM 2022) uses learnable node embeddings to characterize spatiotemporal structure, assisting pure MLP in learning — a strong yet simple baseline for large-scale data.

**[[graphsparsenet|GraphSparseNet (GSNet)]]** (PVLDB 2025) addresses GNN scalability from a different angle: it observes that well-trained adaptive adjacency matrices are highly sparse, so learning the full N×N matrix is wasteful[^src-graphsparsenet]. GSNet replaces it with two small matrices — K (C×C low-dimensional adjacency) and U (combination coefficients) — performing all graph operations in a compressed C-dimensional space where C ≪ N. Two O(N) modules (Feature Extractor + Relational Compressor) achieve linear complexity while theoretically preserving the expressiveness of full-rank adjacency via Theorem 3.1[^src-graphsparsenet]. On CA (8,600 nodes), GSNet achieves SOTA MAE 19.76 with 3.51× faster training than BigST and 64–70× faster than GWNet/AGCRN[^src-graphsparsenet]. See [[low-dimensional-graph-adjacency]] for the compressed adjacency concept.
### Mixed-Graph Algorithm Unrolling

A new paradigm that bridges model-based optimization and data-driven learning: instead of designing larger attention mechanisms, **unroll a mixed-graph optimization algorithm into a lightweight, interpretable Transformer**[^src-lightweight-mixed-graph-unrolling].

Qi et al. (ICML 2026) propose constructing two graphs — an undirected graph $G^u$ for spatial correlations and a directed acyclic graph $G^d$ for temporal sequential relationships — and minimizing an optimization objective combining GLR (for $G^u$), [[directed-graph-laplacian-regularizer|DGLR]] ($\ell_2$), and [[directed-graph-total-variation|DGTV]] ($\ell_1$) via ADMM. Each ADMM iteration (CG solve, soft-thresholding, multiplier update) is unrolled into a neural layer, with periodically inserted graph learning modules that serve as [[graph-learning-as-self-attention|self-attention substitutes]]. The unrolled network achieves competitive performance with only **38K parameters** — 7.2% of transformer-based [[pdformer|PDFormer]] (1,404K) and 4.9% of its inference cost[^src-lightweight-mixed-graph-unrolling].

Key advantages[^src-lightweight-mixed-graph-unrolling]:
- **Interpretability**: each layer corresponds to an optimization step (low-pass graph filter on $G^u$ and $G^d$)
- **Parameter efficiency**: graph learning modules replace Q/K/V matrices with compact Mahalanobis distances
- **Data efficiency**: maintains stable performance under limited training data where larger models degrade
- **Directed temporal modeling**: $G^d$ naturally captures time's arrow, outperforming undirected temporal graphs

See [[mixed-graph-spatiotemporal-modeling]], [[directed-graph-laplacian-regularizer|DGLR]], [[directed-graph-total-variation|DGTV]], and [[graph-learning-as-self-attention]] for detailed mechanism pages.

### Fine-Grained / Multi-Granularity Prediction

**[[fine-grained-traffic-prediction|Fine-grained traffic prediction]]** encompasses both road-level and lane-level forecasting within a unified framework[^src-minitraffic]. Unlike traditional large-scale urban traffic prediction that treats road segments as atomic units, fine-grained prediction models the internal lane structure of each road segment — critical for lane-change guidance in autonomous vehicles, dynamic lane system control, and precise signal optimization[^src-minitraffic].

The core challenge is **data imbalance**: road-level data is abundant (METR-LA, PeMS-Bay), but lane-level annotations are scarce and expensive to collect. [[mcgvae|McgVAE]] (CIKM 2024) was the first model to jointly handle both granularities using an ensemble VAE architecture, but it lacks a pre-training mechanism[^src-minitraffic].

**[[minitraffic|MiniTraffic]]** (ICML 2026) is the first lightweight pre-trained model (~119K params) specifically designed for this task. It uses [[frequency-domain-stability-augmentation|FDA]] to augment road-level data with frequency-domain perturbations that simulate lane-level variability, paired with contrastive clustering to construct small-scale semantic graphs for efficient attention[^src-minitraffic]. On 6 fine-grained datasets vs 29 baselines, MiniTraffic reduces lane-level MAE by 7%–39% and road-level FLOPs by ~85% compared to [[gpt-st|GPT-ST]][^src-minitraffic].


### Spatial Patching / Efficient Dynamic Spatial Modeling

Dynamic spatial attention (dot-product between all node pairs) has quadratic complexity O(N²d), making it intractable for large-scale networks. Three approaches have emerged to reduce this cost:

- **Linear-based** (e.g., BigST): O(Nd²) complexity by computing Q(K^T V) instead of (QK^T)V. Fast but loses interpretability — spatial correlations cannot be explicitly shown[^src-patchstg].
- **Low-rank-based** (e.g., STWave, AirFormer): Projects to reduced rank R ≪ N, achieving O(NRd). Loses fidelity — critical information is not guaranteed to survive the low-rank compression[^src-patchstg].
- **Patching-based** ([[patchstg|PatchSTG]]): O(NRd) complexity but retains both interpretability and fidelity. Borrows the patching idea from vision Transformers (ViT) and adapts it to irregular traffic points via [[leaf-kdtree|leaf KDTree]] spatial partitioning[^src-patchstg].

[[patchstg|PatchSTG]] (KDD 2025) is the first framework to bridge KDTree spatial data management and Transformer patching. It uses [[irregular-spatial-patching|irregular spatial patching]] (leaf KDTree → BFS → cosine-similarity padding → subtree backtracking) to create balanced, non-overlapping patches, then applies interleaved depth (within-patch local) and breadth (cross-patch global) attention. On LargeST (up to 8,600 nodes), PatchSTG achieves SOTA with **10× training speedup** and **4× memory reduction** vs D2STGNN/DSTAGNN[^src-patchstg]. Ablation confirms leaf KDTree is the most critical component — spatial message passing is only beneficial between geographically adjacent points[^src-patchstg].

### Learnable Subgraph Partitioning / Memory-Efficient STGNN

[[lets-group|Let's Group]] (IJCAI 2025) attacks the same quadratic bottleneck from the memory-overhead angle: SGPM uses M learnable memory vectors as anchors to select top-K similar nodes into overlapping subgraphs, each subgraph builds a K×K correlation matrix with a shared graph constructor, and SGFAM averages each node's features across subgraphs to remove overlap redundancy — overall complexity O(N²)→O(N+K²) (Sec. 3.6 of that paper)[^src-lets-group]. The authors report that attaching SGL to 8 backbone models (GMAN, STWave variants, [[staeformer|STAEformer]], DGCRN, DDGCRN, DGCNet variants) on PEMS03/04/07/08 keeps accuracy comparable while cutting average GPU memory overhead by up to 56.4% (abstract; DDGCRN −60.5% on PEMS07, Table 3)[^src-lets-group].

### Foundation Model

**[[unist|UniST]]** (KDD 2024) is the first one-for-all spatio-temporal foundation model, using MAE pre-training with four complementary masking strategies and knowledge-guided memory-based prompt learning. A single 6.71M-parameter model covers 20+ datasets across multiple cities and domains with zero-shot prediction surpassing few-shot baselines — e.g., Crowd zero-shot RMSE 14.67 vs ACFM 1%-shot 21.17[^src-unist].

**[[urbanpg|UrbanPG]]** (AAAI 2026) approaches foundation model capability from a different angle: prompt-backbone decoupling with STCA linear attention (O(N·d²)). Unifies three paradigms — large-scale prediction (SOTA on CA 8600 nodes), few-shot generalization (fine-tune only prompts), and continual learning (expand spatial prompts, zero forgetting). Key trade-off: cannot support multi-task parallel training like UrbanFM[^src-urbanpg].

**[[uniflow|UniFlow]]** (arXiv 2024) is the first foundation model to unify both grid-based and graph-based flow prediction. Using Transformer + ST-MRA (4 learnable memory pools for time/frequency/spatial patterns), it achieves SOTA on 9 datasets (6 grid + 3 graph, >10K nodes) with 9.1% average RMSE improvement over baselines. Zero-shot performance surpasses most trained baselines. Same Tsinghua FIB Lab as UrbanDiT and UniST[^src-uniflow].

**[[urbangpt|UrbanGPT]]** (KDD 2024) is the first spatio-temporal LLM, using Vicuna-7b + multi-level gated dilated convolution encoder + instruction-tuning paradigm. It replaces graph-based spatial modeling with textual POI descriptions that the LLM interprets semantically, enabling cross-region and cross-city zero-shot prediction — NYC-taxi inflow MAE=6.16 vs best baseline ASTGCN 9.75 (↓36.8%). Key limitation: 7B parameters, 174s inference per sensor, impractical for large-scale deployment[^src-urbangpt].

[[most|MoST]] (KDD 2026) is the first multi-modality spatio-temporal foundation model for traffic prediction, enabling zero-shot cross-city generalization using satellite imagery, POI text, and location as background context[^src-most]. Unlike task-specific models, MoST uses an SNR-based [[multi-modality-refinement|modality selector]] to adaptively filter noisy modalities and [[multi-modality-guided-spatial-expert|multi-modality-guided spatial experts]] to capture region-specific local spatial patterns[^src-most]. Its zero-shot performance surpasses most full-shot end-to-end models and the OpenCity foundation model across five datasets[^src-most].

[[opencity|OpenCity]] (2024) is an early pure-numerical ST foundation model using instance normalization + patch embedding + TimeShift Transformer (PTTM+DTP dual attention) + GCN spatial aggregation. Pre-trained on 21 datasets (151M observations), it achieves zero-shot performance surpassing full-shot baselines on 4/6 test datasets including unseen data types (NYC-BIKE), with <3s inference latency per city[^src-opencity].

[[urbanfm|UrbanFM]] (arXiv 2026) advances the foundation model paradigm by adopting scaling as the central design principle. It introduces WorldST (100+ cities, 1B+ data points — 33-145× more than predecessors), MiniST (KD-Tree clustering to unify sensor/grid tokens), and a minimalist factorized attention architecture with ST-RoPE. UrbanFM achieves 39-70.2% zero-shot improvement over existing foundation models, surpasses full-shot expert models, and supports imputation without imputation training[^src-urbanfm].

[[factost|FactoST]] (NeurIPS 2025 / arXiv 2026) proposes a fundamentally different approach — the Pattern Factorization Hypothesis — arguing that effective ST generalization requires decoupling universal temporal dynamics from domain-specific spatial contexts. FactoST-v2 factorizes training into two stages: UTP (encoder-only Transformer, 11B+ time points, 8 domains) learns graph-agnostic temporal patterns with linear O(N) complexity, then STA (lightweight adapter with STMF+STF+DSPA+CMR) injects spatial awareness. Achieves SOTA on few-shot/full-shot/zero-shot across all PEMS benchmarks, with 4.4M default parameters and 11s inference. Same HKUST(GZ) group as UrbanFM (Yuxuan Liang as corresponding author)[^src-factost].

**[[bigcity|BIGCity]]** (arXiv 2024) is the first MTMD (Multi-Task, Multi-Data modality) spatio-temporal model, unifying individual-level trajectory data and population-level traffic state data within a single GPT-2+LoRA framework with task-oriented prompts. It covers 8 heterogeneous tasks across 3 cities, surpassing 18 independently trained baselines. BIGCity represents a fundamental expansion of ST foundation model scope — from traffic-only (MTSD) to trajectory+traffic (MTMD)[^src-bigcity].

### LLM-Augmented Few-Shot
[[fstllm|FSTLLM]] (ICML 2025) targets the data-scarce regime where STGNNs and TSFMs fail: it encodes node-specific text (e.g., car-park descriptions, reviews) with a frozen LLaMA-2-7B to build a semantically meaningful adjacency matrix via α-Entmax, runs a swappable graph-diffusion-convolution STGNN backbone, then QLoRA-fine-tunes an LLM to calibrate the numerical predictions with six-part prompts (task, node description, node pattern, history, prediction token, future token). It is plug-and-play — wrapping GPT4TS and [[itransformer|iTransformer]] improves them without retraining — and FSTLLM trained on 3 days of data beats baselines trained on 30 days, with ~30% MAPE reduction on Nottingham parking and >50% on ECL[^src-fstllm].

### Continual Spatio-Temporal Learning

While foundation models aim for zero-shot cross-city generalization, **[[continual-spatio-temporal-forecasting|CSTF]]** addresses a complementary challenge: sequentially learning from streaming, evolving data within a single domain without catastrophic forgetting. This is critical for real-world deployments where traffic networks continuously expand (new sensors added) and distributions shift over time[^src-stbp].

**[[team|TEAM]]** (PVLDB 2024) is the first framework to address traffic forecasting on **evolving RNs** — where nodes and edges can be both added and removed over time[^src-team]. TEAM formalizes the problem as a graph snapshot sequence, uses a hybrid Conv+Attention architecture (CAST) for efficient learning on small-scale incremental data, and introduces a continual learning module based on the [[wasserstein-metric|Wasserstein metric]] (EMD). The module measures per-node stability by comparing data histograms before/after evolution: stable nodes (low EMD) go to a consolidation buffer for rehearsal, unstable nodes (high EMD) go to an update buffer for re-training. With elastic weight consolidation (EWC) regularization, TEAM achieves 4× faster training than full retraining while maintaining competitive accuracy[^src-team]. See [[evolving-rn-traffic-forecasting]] for the problem formulation.

Key methods in this paradigm:

- **[[trafficstream|TrafficStream]]** (Chen et al., IJCAI 2021): First CSTF framework, using historical data replay and parameter smoothing[^src-stbp].
- **STKEC** (Wang et al., 2023): Influence-based knowledge expansion and memory-augmented consolidation for expanding graphs[^src-stbp].
- **[[pecpm|PECPM]]** (Wang et al., KDD 2023): Pattern-matching-based representative pattern bank with conflict detection and traceability mechanisms[^src-stbp].
- **STRAP** (Zhang et al., NeurIPS 2025): Retrieval-augmented multi-dimensional pattern library for OOD generalization[^src-stbp].
- **[[eac|EAC]]** (Chen & Liang, ICLR 2025): Dynamic prompt pool with expand-and-compress operations, lightweight parameter-efficient CSTF[^src-stbp].
- **[[stbp|STBP]]** (Liu & Zhang, ICLR 2026): Fixed general backbone + incrementally expanding [[contextual-pattern-bank|contextual pattern bank]]. Freezes backbone to prevent forgetting, expands only parametric bank for adaptation. Achieves 21.44% MAE reduction over EAC on PEMS-Stream via frequency-domain processing (FreNet) and dual-stream linear graph attention (DLGA)[^src-stbp].

### Federated / Privacy-Preserving Training

数据不集中时，各区域客户端只训练本地模型、服务器聚合参数，跨区域节点的相关性因此缺失。[[source-fedhint|FedHINT]]（AAAI 2026）从本地数据抽 [[hidden-global-components|隐藏全局成分]] 生成 [[proxy-node-generation|代理节点]] 顶替这些节点，只上传模型参数；key/value 先经 [[time-shifted-filters|时移滤波]]；隐藏成分提取器与 global encoder 参与聚合，local encoder 与 predictor 留在客户端（[[personalized-aggregation-strategy|PAS]]）[^src-fedhint]。METIS 切成 6 客户端的 PEMS03/04/07/08 上，论文报告相对次优方法平均降 MAE 3.73、RMSE 4.81；按 Table 1 核算 RMSE 平均降幅为 5.11，与自述不一致[^src-fedhint]。范式与基线谱系见 [[federated-traffic-prediction|联邦交通预测]]。

### Out-of-Distribution Generalization / Cross-Network Zero-Shot

Recent work argues the node-to-node message-passing core of STGNNs is itself a source of out-of-distribution fragility: [[stop|STOP]] (ICML 2025) blocks node-to-node messages and routes all interaction through a small set of shared Context-Aware Units, improving OOD generalization by up to 17.01% and inductive performance on new sensors by up to 18.44%[^src-stop].

A complementary **explicit graph modeling** line is [[stunet|STUNet]] (KDD 2026): instead of blocking messaging, it tokenizes the **adjacency matrix into frozen spatial patches**, fuses them with temporal tokens via [[query-aggregate-attention|query-aggregate attention]], and evaluates **train-on-A / zero-shot-on-B** across non-overlapping LargeST subnetworks (SD/GBA/GLA) and velocity datasets—claiming best zero-shot metrics vs STGCN, PatchSTG, STID, etc., while remaining competitive in-domain (often best RMSE)[^src-stunet].

For **same-city year-over-year** shifts, the [[st-ood|ST-OOD]] benchmark (IEEE TMC 2025) trains on year *Y* and tests on the same calendar window of *Y+1* across six urban tasks (bike, taxi, pedestrians, speed, flow, 311). Leading STGNNs suffer ~40%–116% RMSE degradation on OUT; STID/MLP often generalize better than complex graph/attention models, specialized OOD methods (CaST/CauSTG/STONE) tend to underfit rather than learn invariants, and moderate dropout (0.2–0.3) substantially improves OUT with little IN cost[^src-st-ood].

A counter-position from the **dynamic-graph** side: [[dynastar|DynaSTar]] (IJCAI 2026) treats continuous topology evolution — not just signal drift — as the source of deployment degradation, and addresses it with a [[momentum-updated-probabilistic-graph|momentum-updated Bernoulli graph prototype]] (ST Gumbel-Softmax sparse sampling in training, >0.5 thresholding at inference) plus [[node-heterogeneous-invariant-learning|per-node FiLM-modulated invariant learning]] trained over sampled neighborhood environments ($L_{total}=L_{pred}+0.01\,L_{node}+1\,L_{inv}$). On LargeST SD/SGBA (716/1278 sensors, 2019-train → 2020-test split into near-term Jan–Jun and long-term Jul–Dec deployment), it reports the best MAE/MAPE at all horizons in both phases against 10 baselines spanning GNN (STGCN/GWNet/AGCRN), temporal-OOD (AdaRNN/Diversify/RevIN) and ST-OOD (CaST/CauSTG/STONE/STEVE) models — e.g., SD long-term 60min MAE 27.94 vs STONE 38.22; zero-shot transfer to unseen NWGBA/NEGBA subgraphs and the lowest runtime/highest throughput vs STEVE/STONE are also reported[^src-dynastar].

### Unobserved-Region Forecasting

A different generalization axis is **spatial coverage, not distribution shift**: forecast a contiguous region with *no traffic sensors at all*. Kriging (IGNNK, INCREASE) and virtual-node methods (KITS) target *scattered* unobserved points and lose their local information flow once the unobserved area is large and contiguous; STSM (EDBT 2024), the previous SOTA, picks locations by *static* features (POI, coordinates) for masked contrastive training[^src-gencast]. See [[unobserved-region-forecasting]] for the task lineage.

[[source-gencast|GenCast]] (AAAI 2026) keeps STSM's masked-subgraph contrastive backbone and adds three kinds of guidance[^src-gencast]: an [[lwr-traffic-pde|LWR]] velocity-form residual $R=\partial\hat{X}/\partial TE_{enc}+(2\hat{X}-X_{fspd})\odot\partial\hat{X}/\partial L_{enc}$ penalized by a Huber loss with a warm-up-quantile $\delta$ (which requires the continuously differentiable [[differentiable-spatial-embedding|SE-L / SE-H]] embeddings); a weather encoder aligning each node to its nearest ERA5-Land station and fusing a 12h context (temperature, solar radiation, precipitation, runoff) via cross-attention and gating; and a per-layer spatial grouping module whose entropy loss suppresses location-specific features.

Under a 4:1:5 spatial split (test region unobserved, $T=T'=2$h) it reports the best RMSE/MAE/MAPE/$R^2$ against GE-GAN, IGNNK, INCREASE, STSM and KITS on PEMS07/PEMS08/PEMS-Bay/METR-LA and a Melbourne CBD dataset — PEMS-Bay RMSE 8.683 vs STSM 8.773, Melbourne $R^2$ 0.061 vs 0.027 (error reduction up to 3.1%, $p\ll10^{-8}$); ring-split PEMS-Bay $R^2$ +27.51%; NREL solar +1.46%~5.83%[^src-gencast]. The authors note the still-low absolute $R^2$ on Melbourne[^src-gencast].

### Test-Time Calibration / Distribution Shift
[[st-ttc|ST-TTC]] (NeurIPS 2025 Spotlight) corrects non-stationary distribution shift at inference time without retraining: it appends a lightweight [[spectral-domain-calibration|spectral-domain calibrator]] (per-node amplitude/phase modulation) after a frozen backbone and updates it via a leakage-free [[flash-gradient-update|flash gradient update]] on historical labels, yielding consistent ~1–2% MAE/RMSE gains across 6 backbones on PEMS03/04/07/08, KnowAir, and UrbanEV (METR-LA RMSE 7.43→7.21 with GWNet), and complementing OOD and continual learning methods[^src-st-ttc].

## Key Models

Several influential models span the development of traffic and spatial-temporal forecasting:

- **[[source-st-resnet|ST-ResNet]]** (AAAI 2017) — one of the first deep learning approaches for citywide crowd flow prediction, using residual convolutional units to model spatial-temporal dependencies[^src-st-resnet].
- **[[source-astgcn|ASTGCN]]** (AAAI 2019) — combines attention mechanisms with graph convolution to jointly capture spatial and temporal patterns in traffic flow[^src-astgcn].
- **[[source-prnet|PRNet]]** — introduces periodic residual learning to explicitly model recurring temporal patterns in crowd flow forecasting[^src-prnet].
- **[[penguin|PENGUIN]]** (AISTATS 2026) — a patch-Transformer whose attention scores carry a period-folded relative bias (one attention group per period, $K/V$ shared inside the group); on the 862-channel Traffic benchmark (periods $\{24,168\}$) it reports 0.388 MSE / 0.262 MAE averaged over horizons 96/192/336/720, the lowest in its own Table 2[^src-penguin].

For a comprehensive overview of deep learning methods for time series, including traffic forecasting, the [[source-deep-time-series-survey|TSLib survey]] provides systematic benchmarking across multiple domains[^src-deep-time-series-survey].

For the architecture evolution across all these paradigms — from graph convolution to Transformers, SSM/Mamba, foundation models, generative/diffusion, retrieval-augmented, efficiency, and LLM fusion — see [[traffic-forecasting-architecture-trends|交通预测架构趋势]].

## Related Tasks

[[multimodal-traffic-profiling|Multimodal Traffic Profiling]] — Unlike forecasting (predicting future values), profiling is a **classification** task that identifies traffic states (smooth/slow/congested) or events (accidents/construction). [[mtp|MTP]] (AAAI 2026) augments numerical time series into visual and textual modalities, processing all three in the frequency domain with hierarchical contrastive fusion for SOTA classification results on 6 traffic datasets[^src-mtp].

### Cross-City Traffic Flow Generation

While traffic forecasting predicts future values from historical data, **traffic flow generation** synthesizes realistic flow data from static geographic features — critical for cities with limited or no historical records[^src-craft]. The task has evolved through three stages: physics-based models (gravity/radiation), static flow generation (DeepGravity, DeepFlowGen), and dynamic flow generation (GANs, diffusion models)[^src-craft].

[[craft|CRAFT]] (NeurIPS 2025) is the first method explicitly designed for **zero-shot cross-city traffic flow generation**. It uses a DDPM backbone with two lightweight plug-in modules: [[geographic-feature-alignment|Geographic Feature Alignment (GFA)]] to solve cross-city domain shift via optimal transport, and [[retrieval-based-condition-augmentation|Retrieval-based Condition Augmentation (RCA)]] to enrich diffusion conditions by retrieving similar flow patterns from source cities[^src-craft]. On four bicycle-sharing datasets (Chicago, DC, Toronto, NYC), CRAFT achieves 59.7% improvement over baseline average and only 10.4% degradation vs. training on real target city data[^src-craft]. See [[cross-city-traffic-flow-generation]] for the problem domain overview.

### Mobile Network Traffic

While the above sections address **vehicle traffic** (road sensors), mobile traffic forecasting addresses **wireless network traffic** — predicting data volumes at cellular base stations. [[uomo|UoMo]] (KDD 2025) is the first universal foundation model for this domain, unifying short-term prediction, long-term prediction, and zero-history generation under a single transformer-based diffusion model with task-oriented masking and contrastive context alignment[^src-uomo]. Deployed on China Mobile's [[jiutian-platform|Jiutian platform]], UoMo achieves +25.3% served users in BS deployment and -40.7% equipment depreciation in BS sleep control[^src-uomo]. See [[mobile-traffic-forecasting]] for the domain page and [[masked-diffusion-pre-training]] for the pre-training technique.

### Large-Scale Linear-Complexity Modeling

As road networks grow to tens of thousands of nodes, the $O(N^2)$ adaptive-adjacency cost of [[gwnet|GWNet]]-style STGNNs becomes prohibitive. [[bigst|BigST]] (PVLDB 2024) decouples long-sequence modeling into a cached [[long-sequence-feature-extractor|feature extractor]] and replaces dense graph convolution with [[linearized-spatial-convolution|linearized spatial convolution]] (PRF-kernel factorization), achieving $O(N)$ complexity and scaling to ~100K nodes (Beijing, 99,716 segments) while beating GWNet/AGCRN/DCRNN by 6–9% MAE[^src-bigst]. Related scalable approaches include [[ragc|RAGC]] (cosine-similarity $O(N)$ graph conv) and [[patchstg|PatchSTG]] (KDTree spatial patching); see [[large-scale-spatial-temporal-graph]] for the full landscape[^src-bigst].

[[stgformer|STGformer]] (arXiv:2410.00385, 2024) takes a complementary route: SGC-style multi-order graph propagation (retaining orders 0..k) feeds a unified spatiotemporal attention with shared Q/K/V — softmax($QK^\top$) across nodes, softmax($Q^\top K$) within nodes — linearized to decomposed inner products for $O(N+T)$ time/memory, all in a single attention layer instead of stacked separable attention. Its authors report 100× speedup and 99.8% GPU-memory reduction vs [[staeformer|STAEformer]] in batch inference on the 8,600-sensor California graph, with better accuracy than STAEformer across all reported metrics on LargeST (SD/BA/LA), PEMS03/04/07/08, and cross-year 2019→2020 tests[^src-stgformer].

### Virtual Node Augmentation

[[virtual-nodes-traffic|Virtual Nodes]] (Zhuang et al., arXiv 2025) attack the long-term prediction limit of ST-GNNs from the graph rewiring side: auxiliary nodes connected to all real nodes let information aggregate across the entire graph within a single GNN layer, targeting the over-squashing bottleneck instead of stacking layers or switching to global attention. A semi-adaptive adjacency matrix combines the distance-based graph with MTGNN-style anti-symmetric adaptive weights for the virtual-node connections. On LargeST SD (716 nodes, 5-min sampling), the authors report that 10 semi-adaptive virtual nodes on STGCN give the lowest RMSE/MAPE among all 12 tested adjacency configurations, with a 6.27% RMSE / 5.04% MAPE reduction over the distance baseline at the 75-100 min average horizon (Table 2)[^src-virtual-nodes].

### Compact Multi-Domain Pre-Training
[[source-compactst|CompactST]]（PVLDB 2025）以约三十万参数做多域交通预训练：以域级与逐节点 Top-1 路由两级实例归一化剥离分布差异，结合多尺度 MLP 混合与无参数图移位，在 DiDi 与 SD 等基准的 5% 少样本与零样本设定中以极小模型容量逼近大型时空基础模型[^src-compactst]。

## Benchmarks

The standard benchmarks are the PeMS (Caltrans Performance Measurement System) datasets from California highways: PEMS03, PEMS04, PEMS07, PEMS08. Standard setup: 12 input steps (1 hour) → 12 output steps (1 hour)[^src-hyperd-hybrid-periodicity-decoupling].

The XTraffic benchmark provides incident-aligned traffic datasets for California (2023), with 521-990 sensor nodes and 5,587-18,700 incident records[^src-incident-guided-st-forecasting].

[^src-hyperd-hybrid-periodicity-decoupling]: [[source-hyperd-hybrid-periodicity-decoupling]]
[^src-2206-09112-d2stgnn]: [[source-2206-09112-d2stgnn]]
[^src-pdformer-jiang-2023]: [[source-pdformer-jiang-2023]]
[^src-st-resnet]: [[source-st-resnet]]
[^src-astgcn]: [[source-astgcn]]
[^src-prnet]: [[source-prnet]]
[^src-penguin]: [[source-penguin]]
[^src-deep-time-series-survey]: [[source-deep-time-series-survey]]
[^src-conformer]: [[source-conformer]]
[^src-fast-long-horizon-forecasting]: [[source-fast-long-horizon-forecasting]]
[^src-incident-guided-st-forecasting]: [[source-incident-guided-st-forecasting]]
[^src-most]: [[source-most]]
[^src-ragc-efficient-traffic-forecasting]: [[source-ragc-efficient-traffic-forecasting]]
[^src-2401-08119-specstg]: [[source-2401-08119-specstg]]
[^src-yang-gsli-2025]: [[source-yang-gsli-2025]]
[^src-demystify-mamba-linear-attention-2024]: [[source-demystify-mamba-linear-attention-2024]]
[^src-2312-00516-std-mae]: [[source-2312-00516-std-mae]]
[^src-2511-16426]: [[source-2511-16426]]
[^src-uniflow]: [[source-uniflow]]
[^src-2312-01728]: [[source-2312-01728]]
[^src-cofill-spatiotemporal-imputation]: [[source-cofill-spatiotemporal-imputation]]
[^src-gpt-st]: [[source-gpt-st]]
[^src-urbangpt]: [[source-urbangpt]]
[^src-opencity]: [[source-opencity]]
[^src-unist]: [[source-unist]]
[^src-urbanfm]: [[source-urbanfm]]
[^src-urbanpg]: [[source-urbanpg]]
[^src-factost]: [[source-factost]]
[^src-bigcity]: [[source-bigcity]]
[^src-mtp]: [[source-mtp]]
[^src-hifinet]: [[source-hifinet]]
[^src-metadg]: [[source-metadg]]
[^src-testam]: [[source-testam]]
[^src-uomo]: [[source-uomo]]
[^src-craft]: [[source-craft]]
[^src-patchstg]: [[source-patchstg]]
[^src-stbp]: [[source-stbp]]
[^src-ssf]: [[source-ssf]]
[^src-mmckm]: [[source-mmckm]]
[^src-stop]: [[source-stop]]
[^src-fstllm]: [[source-fstllm]]
[^src-st-ttc]: [[source-st-ttc]]
[^src-bist]: [[source-bist]]
[^src-graphsparsenet]: [[source-graphsparsenet]]
[^src-bigst]: [[source-bigst]]
[^src-lightweight-mixed-graph-unrolling]: [[source-lightweight-mixed-graph-unrolling]]
[^src-stgcl]: [[source-stgcl]]
[^src-minitraffic]: [[source-minitraffic]]
[^src-pn-train]: [[source-pn-train]]
[^src-st-ssdl]: [[source-st-ssdl]]
[^src-stunet]: [[source-stunet]]
[^src-st-ood]: [[source-st-ood]]
[^src-team]: [[source-team]]
[^src-lets-group]: [[source-lets-group]]
[^src-stgformer]: [[source-stgformer]]
[^src-virtual-nodes]: [[source-virtual-nodes]]
[^src-multispans]: [[source-multispans]]
[^src-st-ssl]: [[source-st-ssl]]
[^src-stwave]: [[source-stwave]]
[^src-step]: [[source-step]]
[^src-st-mae]: [[source-st-mae]]
[^src-st-llm]: [[source-st-llm]]
[^src-tpllm]: [[source-tpllm]]
[^src-how-llm-understand-st]: [[source-how-llm-understand-st]]
[^src-physics-aware-reprogramming]: [[source-physics-aware-reprogramming]]
[^src-flashst]: [[source-flashst]]
[^src-diffusion-traffic-flow-inference]: [[source-diffusion-traffic-flow-inference]]
[^src-gencast]: [[source-gencast]]
[^src-fedhint]: [[source-fedhint]]
[^src-adafre]: [[source-adafre]]
[^src-dynastar]: [[source-dynastar]]
[^src-ripcn]: [[source-ripcn]]
[^src-stid]: [[source-stid]]
[^src-hutformer]: [[source-hutformer]]
[^src-migc-cmamba]: [[source-migc-cmamba]]
[^src-compactst]: [[source-compactst]]
[^src-stemdist]: [[source-stemdist]]
[^src-dynags]: [[source-dynags]]
[^src-stup]: [[source-stup]]
[^src-quantifying-uncertainty-st]: [[source-quantifying-uncertainty-st]]

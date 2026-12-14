## [2026-11-24] ingest | MixLinear: Extreme Low Resource Multivariate Time Series Forecasting with 0.1K Parameters（ICLR 2026）

Tier 2 轻量化入库（不建独立实体页）。问题：百参数级极轻量模型难以兼顾局部时域形态与全局周期趋势。机制：输入按步长 $\pi$ 下采样作隐式低通滤波，再将「二维分段时域双线性分解」与「频域秩 $n_z=2$ 复数矩阵投影」双支直接相加，全模型仅 45–176 参数。证据：8 基准上 MSE 与 SparseTSF、FITS 同量级，Exchange 相对 SparseTSF 显著降错且提速约 3.2 倍；消融呈明显维度分化，低维 ETTh1/h2 去时域支掉点最重（0.425→0.474、ETTh1 去频域支仅 0.425→0.423），高维 ECL/Traffic 去频域支掉点最重（Traffic 0.452→0.528）。缺口：主表只报 MSE 不报 MAE，RPD 仅对标 SparseTSF，缺 iTransformer/TimeMixer/TimeBase 同生态位基线，参数削减存在 81% vs 11%–81% 口径出入。
创建的页面：[[source-mixlinear]]
更新的页面：[[sparsetsf]]（加宽骨架与 Exchange 提速对照，source_count 4→5）, [[source-sparsetsf]]（瓶颈接力 Δ 与口径对照，source_count 1→2）, [[source-timebase]]（0.1K 同槽位互斥对照，source_count 1→2）, [[cyclenet]]（同槽位互斥对照，source_count 3→4）, [[ltsf-linear]]（0.1K 因子化演进对照，source_count 5→6）, [[source-frets]]（跨槽位正交对照，source_count 1→2）, [[index]]
ingest 报告：[[ingest-reports/2026-11-24-mixlinear|WHY 报告]]

## [2026-11-24] ingest | SLiDE: Structured Linear Dynamics for Forecasting with Exogenous Inputs（NeurIPS 2026）

Tier 1 入库。问题：交叉注意力或深层 MLP 等柔性外生融合模型在测试期外生变量超出训练取值范围（OOR）或驱动机制切换时易过拟合伪相关。机制：以跨步共享 $\operatorname{MLP}_y,\operatorname{MLP}_u$ 嵌入观测与外生输入，强制历史滞后不变循环编码与未来前向滚动共用同一 $N=2$ 分块对角线性矩阵 $W$ 及纯加性外生推力（放弃状态相关控制项 $B(z,u)$），输出端改用分块非线性 $\operatorname{MLP}_{\hat{y}}$ 求和替代线性观测矩阵 $C$。证据：EPF-5、Favorita 与 Bouc-Wen 共 8 项任务 8 次进前二、平均排名 1.87 居首，推理接近 TSMixer，EPF-DE OOR 与跨驱动迁移分别降错约 20% 与 30%；将 $W$ 换为两层 ReLU MLP 后 Bouc-Wen 同分布精度更佳（0.035 vs 0.085）但迁移崩溃（0.741 vs 0.296）且 Favorita OOR 落后约 18%，实证线性转移专门服务于分布偏移泛化；编码改回普通 MLP 使均排跌至 2.47，$N=2\to 4$ 无差、$N=8$ 退化约 19%。缺口：有限维线性假设未覆盖连续谱，稳定性仅经验检验，对外生缺失/时间错位敏感且 OOR 样本偏小。
创建的页面：[[slide]], [[source-slide]]
更新的页面：[[koopman-linearization-for-forecasting]]（补 SLiDE 纯加性同槽位口径与三模型对照表，source_count 1→3）, [[k2vae]]（补机制对照，source_count 1→2）, [[mmckm]]（补简化特例对照，source_count 2→3）, [[intent-discriminator-koopman]]（补简化特例对照，source_count 1→2）, [[tide]]（补机制增量 $\Delta$，source_count 3→4）, [[gcgnet]]（补同生态位对照，source_count 1→2）, [[source-timexer]]（补同生态位对照，source_count 3→4）, [[heterogeneous-covariates]]（补 future-known/past-only/static 时序角色异构节，source_count 2→3）, [[index]]
ingest 报告：[[ingest-reports/2026-11-24-slide|WHY 报告]]

## [2026-10-27] lint | Engram ingest 独立复核（2 新建 + 2 关联文件）

对照 raw/engram-2601-07372.pdf 逐项核查：4 个 Stage 的维度链（$d_h=1280/16=80$、$d_{\mathrm{mem}}=16\times80$、$W^V/W^{K(b)}:[1280,2560]$、残差 $[T,2560]$）、参数记账（27B 档 5.79B 对论文 5.7B、40B 档 18.53B）、Table 1 的 27 项逐项差值与 Table 2 全部数字、Table 4 的 1.92%/2.78%、Table 6 的 23.43%、Figure 3/5/6 的关键数值，以及「无 top-k 检索、无 KV 压缩/量化、无 STE」三条纠正与 10 条边界，均与原文一致。修 5 处：source-summary 原为 0 处内联引用，补 8 处并加 [[engram]] 回链；参数反推「差在四舍五入」改为「比论文 5.7B 高 0.09B」；MMLU 冲突补 §1 亦写 +3.4；§7 谱系句改回论文自述的两处差别（评测口径、系统位置）。复跑 lint.py：severe 132 / warn 47 / info 1147，与修前持平。
更新的页面：[[engram]], [[source-deepseek-2026-engram]]
lint 报告：lint-reports/2026-10-27.md
## [2026-10-27] ingest | Conditional Memory via Scalable Lookup: A New Axis of Sparsity for LLMs（Engram, arXiv:2601.07372v2）

问题：Transformer 没有原生查表原语，命名实体与固定搭配这类静态模式要靠早期注意力与 FFN 逐层重建，占掉本可用于推理的深度。机制：后缀 $N$-gram 先经词表压缩（128k 词表缩小 23.43%）与 8 头乘法-XOR 哈希映射到素数槽位表，每 token 固定读 $(N-1)K=16$ 行拼成 1280 维记忆向量，用当前隐藏状态做 query 的 sigmoid 门控，接 depthwise 因果卷积后以残差注入第 2、15 层；表可分片训练（All-to-All 收集活跃行、回传梯度），推理按确定性下标预取并可整体卸载到主机内存。证据：固定总参与激活参数下按 $\rho$ 分配 MoE 专家与 Engram 槽位，5.7B/9.9B 两档均呈 U 形，约 20%–25% 稀疏预算给 Engram 最优（9.9B 档验证 loss 1.7248→1.7109）；Engram-27B（3.8B 激活、262B token）在 Table 1 的 27 项下游基准全部高于同参同 FLOPs 的 MoE-27B（BBH +5.0、CMMLU +4.0、HumanEval +3.0）；Table 2 长上下文 MQ NIAH 97.0 vs 84.2、VT 89.0 vs 77.0；Table 4 100B 表卸载吞吐损失最高 2.8%。边界：40B 疑似欠训练，只系统测 2/3-gram，长上下文只到 32k，未给哈希碰撞率与表精度，也未与 NSA/DSA 同台。
创建的页面：[[engram]], [[source-deepseek-2026-engram]]
更新的页面：[[index]]（Sources/Techniques 各 1 条）
ingest 报告：[[ingest-reports/2026-10-27-engram|WHY 报告]]
数值备注：摘要 MMLU +3.4 与 Table 1/§4.2 的 +3.0 不一致，两处并列；§3.1 称 "10B regime" 而 $P_{\rm tot}\approx9.9$B；摘要 "<3%" 与 Table 4 最大 2.8% 一致；Figure 5 消融与 Figure 6 保留率只有曲线/范围，正文无逐项数值；Table 3 为转引 Ghandeharioun et al. 2024，非本文实验。
## [2026-10-27] ingest | BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding（arXiv:1810.04805v2, NAACL 2019）

问题：预训练语言表示的两条迁移路线（feature-based ELMo / fine-tuning GPT）都用单向 LM，限制可用架构，且对需要双侧上下文的 token 级任务不利。机制：encoder-only 双向 Transformer，输入为 token+segment+position 嵌入之和，预训练用 MLM（遮 15%，80/10/10，只预测被遮位置）与 NSP（50/50），BASE 12/768/110M、LARGE 24/1024/340M，BooksCorpus 800M + Wikipedia 2,500M 词、128k token/batch × 1M 步（90% 步长 128、10% 步长 512），微调只加一个输出层并全参数训练。证据（表号回打）：Table 1 GLUE 平均 79.6/82.1 对 GPT 75.1、官方榜 80.5 对 72.8；Table 2 SQuAD 1.1 test F1 93.2（7 模型集成 + TriviaQA）；Table 3 SQuAD 2.0 test F1 83.1；Table 4 SWAG test 86.3；Table 5 去 NSP 使 QNLI 88.4→84.9、LTR&No NSP 使 SQuAD 88.5→77.8；Table 6 3L/768→24L/1024 使 MNLI 77.9→86.6；Table 7 固定特征末四层拼接 NER 96.1 对全参数微调 96.4；Table 8 微调对掩码策略不敏感、特征式 NER 对 100% MASK 最敏感（94.0）。边界：[MASK] 造成的预训练-微调不匹配只被缓解，15% 监督使 MLM 收敛略慢（C.1），GLUE 排除 WNLI 且 Table 1 平均分与官方分口径不同。
创建的页面：[[bert]], [[source-devlin-2019-bert]]
更新的页面：[[generative-pretraining]]（intro 补一句双向 encoder 路线指针）, [[self-supervised-imputation-training]]（BERT 掩码建模改为链接）, [[index]]（Sources/Techniques 各一条）
ingest 报告：[[ingest-reports/2026-10-27-bert|WHY 报告]]
数值备注：摘要 +7.7 与 Table 1 平均 +7.0 是两套对照（官方榜 80.5 对 72.8 vs Table 1 的 82.1 对 75.1），非矛盾；§4.1 的 +4.5/+7.0 实为对 GPT 75.1 的差值，对 Pre-OpenAI SOTA 74.0 则为 5.6/8.1；Table 4 BERT_LARGE test 86.3 低于 dev 86.6，照录；Table 7 特征式六行只报 dev F1；论文正文未描述嵌入层 LayerNorm，机制页按官方实现标注 [INFERENCE]；A.2 的 128k token/batch 与 90% 步用长度 128 并列，页面未替论文调和。

## [2026-10-27] ingest | Switch Transformers（arXiv:2101.03961, JMLR 2022）

把 MoE 路由简化为 top-1 并改用单一乘性辅助损失 $\alpha \cdot N\sum_e f_e P_e$（$\alpha{=}10^{-2}$，均匀路由时损失退化为 $\alpha$），expert 容量减半、派发通信简化；bfloat16 训练靠 selective precision（仅 router 函数体内 float32）与初始化尺度缩 10 倍稳定。证据（表号回打）：Table 1 FLOP-matched 下 Switch-Base 容量因子 1.0 时 62.8h 达标对 MoE 80.1h；Fig. 4–6 64 expert 达 T5-Base 质量省 7.5 倍步数/7 倍墙钟；Table 9 Switch-XXL 500k 步 -1.008 对 T5-XXL -1.095、Switch-C 1571B/2048 expert 快 4 倍；Table 5 微调 SuperGLUE 79.5 vs 75.1；Fig. 7–8 mT5 101 语言全增益、平均 5 倍加速；蒸馏 97–99% 压缩保留约 30% 增益（Table 6–8）。边界：Switch-XXL 间歇不稳定，最大档上游优势未完全转化为推理型下游（§8、附录 E）。谱系锚点 [[sparse-gated-moe-layer]] 与 [[gshard]] 库内尚无对应页面，按悬空 wikilink 处理，前作口径取自本文 §2.1–2.2 的转述。
创建的页面：[[switch-transformer]], [[source-fedus-2022-switch-transformer]]
更新的页面：[[cluster-based-gating]]（动机段补一句 Switch 谱系反链）, [[index]]（Sources/Techniques 各一条）
ingest 报告：[[ingest-reports/2026-10-27-switch-transformer|WHY 报告]]
数值备注：任务简报中四项不在本源（Router z-loss、微调 expert 扩容 +4%、容量因子微调放大 2.5/5–10、附录 hierarchical 与编码器容量上限推导），系与 ST-MoE（Zoph et al., 2022）混淆，均未写入；Table 11 图注 "(lower is better)" 与附录 C 正文"jitter 最好"矛盾（jitter 值最高），两说并列；无表格转换缺陷。

## [2026-10-27] lint | AttnRes ingest 核查（2 新页 + 4 关联文件）

对照 raw/ 原文逐符号核查式 1–10、附录 B 式 11–17、6 个 Stage 数据流块与 Table 1–5/Fig. 4–8 数值，均与论文一致；修复 8 处，核心是 mHC(-lite) 对照口径：「五档全胜」与 Table 2 的 241M 档（mHC(-lite) 1.869 为全场最低）矛盾，改为论文正文口径与逐档数字并录；另改 Fig. 8 模型描述（16 块→16 头，$L_b{=}16$）、mHC(-lite) 归属档位（48B→scaling law）、删「唯一动机」、$\leq$528M 转 LaTeX。复跑 lint.py，severe/warn 无新增。
更新的页面：[[attnres]], [[source-moonshot-2026-attnres]], [[index]]

## [2026-10-27] ingest | Attention Residuals（AttnRes，arXiv:2603.15031）

把残差连接对全部前序层输出的固定单位权重累加换成深度维 softmax 注意力：每层一个零初始化伪查询 $w_l$ + 键上 RMSNorm，凸组合聚合；Block 变体块内标准残差、跨块只对块级表示做注意力，显存/通信 $O(Ld)\to O(Nd)$，配跨 stage 缓存与两阶段 online softmax 推理。理论侧把标准残差/Highway/（m）HC 统一为深度维线性注意力（$M$ 半可分离秩 1/$m$），AttnRes 为深度维 softmax 注意力（Full 秩 $L$、Block 介于 $N$ 与 $N+S$）。证据：五档 scaling law 均低于基线（436M 档 Full 1.737、mHC(-lite) 1.747、基线 1.766；241M 档 mHC(-lite) 1.869 为全场最低），Block 等效 1.25× 计算；48B/1.4T Kimi Linear 十五基准十四升一平（GPQA-D +7.5）；训练 PP 下 <4%、推理 <2% 开销。边界：Full 的 $O(Ld)$ 显存当前硬件不可行，故取 $N\approx 8$；深度偏好不作部署建议。

创建的页面：[[attnres]], [[source-moonshot-2026-attnres]]
更新的页面：[[hyper-connections]]（末尾补一行谱系句）, [[manifold-constrained-hyper-connections]]（相关概念补一行谱系条目）, [[index]]（Sources/Techniques 各一条）
ingest 报告：[[ingest-reports/2026-10-27-attnres|WHY 报告]]
数值备注：无。表格（Table 1–5）与图内数值（Fig. 4–8）均可从 PDF 文本层回打；Fig. 6 各 $S$ 档取值为图内标签，正文口径（$S{=}2/4/8\approx 1.746$）已并列。

## [2026-10-26] ingest | Fast Transformer Decoding: One Write-Head is All You Need（MQA，arXiv:1911.02150）

MQA 去掉 K/V 的 head 维、保留 query 的 head 维：$H$ 组 query 共享一份 $K,V$，打分与加权仍逐 head 独立，拼头投影不变。解码单步 K/V 读字节 $8bHMd_k\to 8bMd_k$、乘加数不变，算术强度 0.5→4 FLOP/byte（$H=8$），瓶颈由算力换成带宽；每步重写整段 K/V 的开销同比例下降，标题的 write-head 指写入记忆的这一端。WMT14 EN-DE dev $\ln(\text{PPL})$ 1.424→1.439、test beam-4 BLEU 28.4→28.5；Billion-Word dev PPL 29.9→30.2；单张 TPUv2 8 核、序列长 128、batch 1024 下解码 46→3.8 µs/token（12.1×，beam-4 203→32），训练 13.2→13.0 与 encoder 1.7→1.5 几乎不动，局部注意力叠加后 3.3 µs。v1 无附录，kernel 细节以 §2.4 伪代码与代码清单给出。

创建的页面：[[source-shazeer-2019-mqa]], [[multi-query-attention]]
更新的页面：[[transformer-architecture]]（Stage 3 补 MQA 一句，source_count 1→2）, [[kv-cache-compression]]（新增「副本数」轴，source_count 5→6）, [[native-sparse-attention]]（GQA/MQA 条目接 MQA 端点，source_count 2→3）, [[deepseek-sparse-attention]]（MLA 的 MQA 模式接机制页，source_count 2→3）, [[scaling-factor-sqrt-dk]]（补缩放因子折算进 $P_q,P_k$ 的省略写法，source_count 3→4）
ingest 报告：[[ingest-reports/2026-10-26-mqa|WHY 报告]]
数值备注：§2.4.1 的超参假设印作 "$k=v=hd$"，按字面推不出 $\Theta(bn^2d)$ 与 $1/h$，取 $k=v=d/h$（Vaswani 约定）才自洽；§2.4 代码清单里多头增量分支用了未定义的 `M`（应为 `x`）、末尾 einsum 用未定义的 `O`（应为 `o`）、`P_v` 形状一行的方括号残缺。

## [2026-10-26] ingest | Train Short, Test Long: Attention with Linear Biases Enables Input Length Extrapolation

ALiBi 用加性线性偏置替代位置编码：在 $q_iK^{\top}$ 上加 $m_h\cdot[-(i-1),\dots,-1,0]$（不乘 $1/\sqrt{d_k}$），$n$ 头斜率 $m_h=2^{-8h/n}$，右端恒为 $2^{-8}$；网络任何位置都不加位置向量，位置只经 Q/K 逐层进入、不进 V。WikiText-103 非重叠评估上，$L=512$ 的模型在 $L_{valid}=3072$ 处 18.40，低于 sinusoidal 在 $L=3072$ 训练的同列 18.67，且训练快 1.84 倍；同 $L=3072$ 时 ALiBi 17.60 对 T5 bias 18.01、rotary 18.57、sinusoidal 18.67（Table 4、Table 5）。同 $L$ 开销持平（28.3k 对 28.5k WPS、15.3 GB），多出 $n\times L\times L$ 掩码。边界：滑窗 $S=1$ 评估下困惑度随 $L_{valid}$ 持平，$L_{valid}>L$ 的收益主要来自 early token curse 缓解，ALiBi 未必真用到超过 $L$ 的上下文（Appendix B、Table 15）。

创建的页面：无
更新的页面：[[alibi]]（新增四阶段数据流、斜率几何级推导与距离尺度、外推机制/边界、四方法对照表；修正斜率序列写法与效率口径）, [[source-alibi]]（补官方 URL/版本/代码/本地副本，改为四段摘要，confidence medium）, [[geometric-slope-schedule]]（补各条 §节出处、序列两端固定与距离尺度推导）, [[position-extrapolation]]（外推曲线按 WikiText-103 与 CC100 两设置分写，补收益来源边界）, [[context-window-extension]]（ALiBi 行的最大扩展改按两设置实测口径）
ingest 报告：[[ingest-reports/2026-10-26-alibi-derivation|WHY 报告]]
数值备注：`pdftotext` 丢指数负号（$2^{-1}$ 被提为 "21"、$2^{-0.5}$ 为 "20.5"）；图内数值不可读，全部改用 Table 1–15；摘要的「训练快 11%、显存省 11%」对应 1.3B 模型同时长比较（Table 11），同 $L$ 下为速度持平、显存相同，两处口径已分写。
## [2026-10-26] ingest | GLU Variants Improve Transformer

Shazeer 把 GLU（两条线性投影的逐元素积，其中一条先过 sigmoid）推广为一族门控激活，并作为 Transformer 的逐位置 FFN 与两矩阵 ReLU/GELU/Swish FFN 做等参数、等算力对照：门控激活取 σ、ReLU、GELU、Swish$_1$ 与恒等分别得 GLU、ReGLU、GEGLU、SwiGLU、Bilinear，第三个矩阵 $W_2$ 把宽度降回 $d_{\text{model}}$，三矩阵对两矩阵按 $d_{ff}\to\frac{2}{3}d_{ff}$ 折算（T5-base 3072→2048，式 6、§3.1）。T5-base（编码器/解码器各 12 层、$d_{\text{model}}=768$、$h=12$）在 C4 上 span-filling 预训练 524,288 步，batch 128，Adafactor + 逆平方根学习率、末 10% 线性衰减，预训练不用 dropout，另训 4 个 65,536 步模型测跨次方差。heldout log-perplexity（表 1）：GEGLU 1.633、SwiGLU 1.636 最低，ReLU 基线 1.677，五个门控变体全部低于 ReLU/GELU/Swish。微调 131,072 步、lr $10^{-3}$、每模型一次并报 dev 最佳 checkpoint（表 2–4）：GLUE 均分 ReGLU 84.67、SwiGLU 84.36 对 ReLU 83.80，SuperGLUE SwiGLU 74.56 对 72.76，SQuAD EM 最高 Bilinear 83.82、F1 最高 ReGLU 91.18，GLU 在 SQuAD 两项反低于 ReLU。论文结论节不给机制解释，证据限于一套 T5-base 文本迁移设置，预训练长程列为单次运行、微调方差未测，表内标准差行取自 Raffel et al.。机制拆解页把「门控为何有效」的三条读法标为无原文支撑的推断。

创建的页面：[[source-shazeer-2020-glu-variants]], [[swiglu]]
更新的页面：[[glu-gated-linear-unit]]（补无偏置三矩阵形式、变体映射与 SQuAD 反例，source_count 1→2）, [[gated-linear-units]]（SwiGLU 行更正为 Swish 门控 + 两升一降，留历史论断，source_count 1→2）, [[transformer-architecture]]（Stage 4 前馈补一句门控变体与折算，source_count 1→2）, [[index]]
ingest 报告：[[ingest-reports/2026-10-26-glu-variants|WHY 报告]]
数值备注：pdftotext 把「factor of 3/2」抽成「factor of 32」，按 3072→2048 判定为 $3/2$；§3.1「thee weight matrices」为 three 的拼写错误；表 1 的 524,288 步列无标准差；表 4 中 GLU 低于 ReLU 基线，与「多数任务最好」的概括并存。
## [2026-10-26] contradiction | gated-linear-units | 情形 1

旧论断（2026-05-31 版）把 SwiGLU 记为 $\sigma(W_1x)\odot(W_2x)\odot W_3x$：门控激活写成 sigmoid、三个矩阵排成连乘。新论断（Shazeer 式 4–6）：门控分支为 $\operatorname{Swish}_1(xW)$，内容分支为 $xV$，两者逐元素相乘后才过 $W_2$，三矩阵是两升一降、门控激活不是 sigmoid。解决方案：情形 1——新源是 SwiGLU 的原始定义、证据更强，表格行就地更正，旧写法移入 [[gated-linear-units]] 的「历史论断」。

## [2026-09-09] ingest | Elucidating Flow Matching ODE Dynamics via Data Geometry and Denoisers

PDF 归档到 `raw/2412.18730v4.pdf`（79 页，arXiv v4 2025-06-03，ICML 2025 Poster；venue 依据 icml.cc poster/44549 与 OpenReview f5czhqYK3H 著录。Zhengchao Wan、Qingsong Wang 共同一作，Gal Mishne、Yusu Wang 共同末位，UCSD HDSI / University of Missouri）。论文以 denoiser $m_t(x)=\mathbb{E}[X\mid X_t=x]$ 为中心做 FM ODE 单条轨迹的全程理论分析：noise-to-signal ratio $\sigma=\beta_t/\alpha_t$ 统一调度坐标下 ODE 化为 $dx_\sigma/d\sigma=-(1/\sigma)(m_\sigma-x_\sigma)$；吸引（attracting）/吸收（absorbing）两条元定理（锐角条件 + 避开 medial axis）导出三阶段图景——初始向数据均值（Prop 4.2 显式阈值与速率）、中间被局部簇吸收（Local Cluster Assumption + Prop 4.3/4.4）、终端收敛（Thm 5.3：正 reach + 密度下界下流映射 $\Psi_1$ 对 a.e. $x$ 存在，速率 $O(\sigma_t^{\zeta/2})$，子流形 $O(\sqrt{\sigma_t})$、离散 $O(\sigma_t)$；作者称首个覆盖低维子流形支撑的 FM ODE 收敛结果）。配套：良定性（Thm 4.1，有限 2-moment，覆盖子流形支撑）、denoiser→投影收敛 $O(\sigma^\zeta)$（Thm 5.1）、流映射对相似变换等变性（Prop 5.7，仿射子空间可降维训练）、终端奇异性刻画（medial axis 处 denoiser 极限不连续、Lipschitz 爆炸；非满支撑时向量场发散，Prop C.4）。记忆理论（Prop 5.9/5.10）：离散分布下每训练点以 $\sigma_0(V_i^\epsilon)$ 刻画吸收强度（重复样本抬权重 → 解释 Somepalli 复制现象；CIFAR-10 $\epsilon=1.0$ 平均 $\sigma_0\approx 0.17$ 对应 EDM 最后四分之一采样步）；渐近最优 denoiser 必然重现训练数据 → 泛化要求终端 denoiser 逼近真实流形投影而非训练点投影。实验（作者报告）：合成三簇阶段预测与轨迹转向点定量吻合；CIFAR-10（1 万种子）初始 4 步均值吸引相对误差 <1%，扰动渐近最优 denoiser 下轨迹仍收敛至距训练集约 1.0（均值范数 27.2）；FFHQ 无显式簇时轨迹仍被照度高密度区吸收。矛盾检查：无现有论断与新源冲突，未触发矛盾解决策略。

创建的页面：[[source-2412-18730]], [[fm-ode-trajectory-stages]], [[fm-ode-terminal-convergence]], [[diffusion-memorization-geometry]]
更新的页面：[[flow-matching]], [[x-prediction]], [[probability-flow-ode]], [[consistency-models]], [[index]]

## [2026-09-02] ingest | MultiSPANS: A Multi-range Spatial-Temporal Transformer Network for Traffic Forecast via Structural Entropy Optimization

PDF 归档到 `raw/multispans-wsdm2024.pdf`（WSDM 2024，DOI 10.1145/3616855.3635820；Dongcheng Zou、Senzhang Wang、Xuefeng Li、Hao Peng、Yuandong Wang、Chunyang Liu、Kehua Sheng、Bo Zhang，北航/中南大学/清华/滴滴；代码 github.com/SELGroup/MultiSPANS）。MultiSPANS 用结构熵最小化（deDoc 贪心 combination/merge 树算子）把路网抽象为编码树：逐层社区划分生成多层注意力掩码（L 个掩码分给 L 个头，其余 H−L 头保持全局），相对结构熵沿编码树路径求和作层级相关分数加进空间注意力；MFCL 多滤波卷积（多尺寸时间滤波 + 多跳图滤波）生成 ST-token，时间卷积 stride 可压缩长历史窗口（12→48 步，332K 参数、269s/epoch vs STTN 931s/epoch）。论文报告 PEMSD4/8 上相对 SOTA 平均提升 MAE 2.57%/MAPE 2.16%/RMSE 3.78%；消融中结构熵掩码优于 Infomap 掩码（2.33% vs 1.83% 贡献）。论文自述首次将结构熵理论用于优化空间注意力机制。

创建的页面：[[source-multispans]], [[multispans]], [[structural-entropy]]
更新的页面：[[pdformer]], [[traffic-forecasting]], [[graph-node-clustering]], [[source-stg-mamba]], [[index]]

## [2026-09-01] query | 图节点聚类方案

用户提问「图节点聚类有什么聚类方案」。综合 wiki 12 个源文件（Let's Group/GAMMA-Net/UniFlow/PatchSTG/Moirai-MoE/PFRP/UrbanFM/GPT-ST/MiniTraffic/FENCE/STBP/ST-SSDL），归档为 analysis 页 [[graph-node-clustering]]：三分类法——拓扑结构驱动（Louvain/METIS/KD-Tree）、特征/相似度驱动（k-means/k-medoids/DTW+METIS/随机），可学习聚类（胶囊路由/对比聚类/记忆向量锚点/注意力分数 k-means/涌现聚类/原型），附用途选择表与静态 vs 动态取舍。经典算法（谱聚类/标签传播/Girvan-Newman）标注为课程层面通用知识、无 wiki 源文件。

创建的页面：[[graph-node-clustering]]
更新的页面：[[index]], [[large-scale-spatial-temporal-graph]], [[log]]

## [2026-08-26] maintenance | 交通预测架构趋势分析重写

用户反馈原 analysis 页「先射箭后画靶子」——九时代叙事把时间先后说成因果、论文清单式罗列、ASCII 溯源地图事后编排。按 AGENTS.md 文案原则全篇重写为**问题驱动**结构：七个设计矛盾（图先验 vs 数据驱动、容量 vs 效率、生成式 vs 确定性、专用 vs 泛化、窗口 vs 记忆、静态 vs 漂移、数值 vs 语义）+ 两条贯穿主线（复杂度还债、外生信息加冕）+ 未解决问题。证据口径收紧为严格归因：论文自述（「论文提出」「论文报告」「论文自称」）、实证（数据集/指标/对照）、课程推断明确标注。删除 ASCII 图与「范式转折」「直接导火索」等伪因果措辞。68 个 `[^src-*]` 引用 1:1 保留，无孤儿无未用；source_count 68 不变。

更新的页面：[[traffic-forecasting-architecture-trends]]

## [2026-08-26] query | 交通预测架构趋势分析

用户提问「近年来的交通预测架构趋势」。后台 research 子代理通读 wiki/ 68 个 source 页面（raw/ 语料库已入库的交通/时空预测一手源），综合为 analysis 页 [[traffic-forecasting-architecture-trends]]：九时代演化（图卷积 2017–2020 → Transformer 2021–2024 → SSM/Mamba 2024–2026 → 基础模型 → 生成式 → 检索增强 → 效率/大规模 → 持续/鲁棒/OOD → LLM 融合）+ 六条跨时代趋势（图先验→数据驱动、专用→基础模型、点预测→生成式、线性复杂度、外生/多模态/事件、时空解耦）+ 未解决问题。68 个 `[^src-*]` 引用全部 1:1 有定义、指向存在页面；正文 wikilink 全部可解析（7 处裸 entity 链按仓库惯例改指 source 页）。

创建的页面：[[traffic-forecasting-architecture-trends]]
更新的页面：[[index]]

## [2026-08-26] ingest | LOFT: Low-Rank Prior-Induced Consistency Flow Matching for Efficient Traffic Imputation

PDF 归档到 `raw/loft-low-rank-prior-induced-consistency-flow-matching-efficient-traffic-imputation.pdf`（12 页，KDD 2026，DOI 10.1145/3770855.3818063；Xiaowei Mao 等，北京交通大学 + Aalborg University；代码 github.com/maoxiaowei97/LOFT）。LOFT 面向高稀疏交通插补：(1) 低秩先验估计——掩码低秩分解经神经参数化单次前向求解（结合律重排等价线性注意力，O(NKd_m)），解码先验均值与 MIS 监督的不确定性，流初始化为 N(μ_prior, I)；(2) 速度一致性目标 L_CT + Lemma 4.1/误差界 Theorem 4.2；(3) 不确定性感知矫正——论文报告 L_CFM 与 L_CT 梯度余弦相似度全程为负且与数据不确定性相关，矫正系数 α 按样本不确定性与训练进度动态仲裁。作者报告：推理 2 NFE（扩散基线 50、流匹配基线 20），PEMS03/04/08 SR-TC/SC-TC 80% 全部 MAE/RMSE/MAPE 组合最低，PeMS04 SC-TC 90% 下 RMSE 47.01（次优 FENCE 53.61），效率约十倍提升，NFE=2 为精度-效率平衡点。

创建的页面：[[source-loft]], [[loft]], [[low-rank-prior-estimation]], [[uncertainty-aware-rectification]], [[trajectory-consistency-flow-matching]]
更新的页面：[[flow-matching]], [[rectified-flow]], [[consistency-models]], [[tsflow]], [[imputeformer]], [[csdi]], [[pristi]], [[cofill]], [[fence]], [[loft-llm]], [[index]]

备注：ingest 进行中检测到并发 FENCE 重审会话（/tmp 共享提取文件被覆写、wiki/fence.md 被并发更新），故 fence.md 的反向链接在并发会话落定后补做（另见列表 + [^src-loft] 脚注 + source_count 1→2）。

## [2026-08-26] ingest | FENCE: Spatial-Temporal Feedback Diffusion Guidance for Controlled Traffic Imputation (Mao et al., AAAI 2026) — 重审校正

用户提交 `3.pdf`（AAAI-26 会议版，Proceedings pp. 15528–15536），经核验与 raw/ 已有 arXiv v1（`2601.04572.pdf`）为同一篇论文，核心内容一致（π=0.5、N/20、6.26% MAPE 提升均吻合），会议版无附录。将会议版另存为 `raw/fence-spatial-temporal-feedback-diffusion-guidance-aaai26.pdf`（raw 不可变，原 arXiv 版不动）。

按用户要求"不瞎整理、客观、不乱加料"，对照论文逐页校正现有 FENCE 相关 wiki 页面中的臆测与无引用推断：
1. source-fence.md — 修正发表信息（补 AAAI 会议出处与页码）；补 Koulischer et al. 2025 归因（加性误差公式与后验估计均论文标注采用/受启发）；贡献章节改为论文自述三条并标注归因；删除无依据的"两阶段训练增加训练时间""k-means 增加推理开销"局限性推断，仅保留论文未报告泛化性一条；修正两阶段训练描述（权重初始化后微调，非冻结）。
2. fence.md — 同步 Koulischer 归因；对比表 PriSTI 行删除"先验引导注意力""静态地理邻接矩阵"等论文未提及的臆测细节，改为如实标注"论文仅述 integrates geographic context"；局限性删除无引用推断，仅保留论文未报告泛化性。
3. cluster-aware-guidance.md — 删除"与静态地理邻接矩阵不同"的论文未做对比；保留方差/稳定性论断（论文原文 "statistically unstable"/"more stable estimate" 支持）。
4. self-supervised-imputation-training.md — 修正 FENCE 训练描述：原写"在 CSDI 的自监督训练基础上"，实为论文所述两阶段训练（先无条件后条件微调），非 CSDI 掩码自监督；补 [^src-fence] 引用与脚注定义；source_count 1→2。
5. feedback-diffusion-guidance.md — 校验通过，"首次引入时空插补领域"范围界定准确，加性误差引用 Koulischer 正确，仅更新日期。
6. test-time-adaptation-st.md — 校验通过，FENCE 表行内容准确（无需标签、后验动态 CFG），未改。

更新的页面：[[source-fence]], [[fence]], [[cluster-aware-guidance]], [[feedback-diffusion-guidance]], [[self-supervised-imputation-training]]

## [2026-08-19] ingest | TS-Memory: Plug-and-Play Memory for Time Series Foundation Models

PDF: `raw/ts-memory-time-series-foundation-models-kdd26.pdf`（11 页，KDD 2026；Lyu/Zhong/Chen/Ruan/Liu/Lv/Wen/Wong/Liang，HKUST-GZ + Tencent + Squirrel AI）。TS-Memory 提出 Parametric Memory Distillation 范式——将在线 kNN 检索的预测分布知识离线蒸馏为轻量 PlugMem 模块，推理时仅两次前向传播、$O(1)$ 复杂度、无外部检索。Stage I 构建泄漏安全 kNN 教师（冻结 TSFM 编码器嵌入 + shift alignment + softmax 加权分位数目标 + 检索置信度）；Stage II 置信门控蒸馏（advantage gate 选择性蒸馏 + anchor loss 回归 backbone + quantile crossing 正则 + 线性融合 $\alpha$）。4 种冻结 backbone（ChronosBolt/Chronos2/Sundial/TimesFM）× 8 数据集平均 MSE 降 5.8%/MAE 降 2.1%，推理延迟仅增 3.8–4.7%；跨 backbone 迁移 MSE 降 6–10%；跨模型规模复用（205M→9M）。

创建的页面：[[source-ts-memory-time-series-foundation-models-kdd26]], [[ts-memory]], [[parametric-memory-distillation]], [[confidence-gated-distillation]]


两个只读审查子代理（WikiConformanceReview、MathDerivationReview）完成，数学侧对照 WIRE 原文 PDF 并做 numpy 数值验证（电阻恒等式/度量/树等号/逐块旋转 MC/网格电阻/精确路线消元），推导主体全 OK。修复：规范 3 项（S_i 式改挂 [[linear-attention-unified-framework]]；图频率句收紧至源页覆盖范围；index last_updated）；数学 4 项（记号统一：γ 为核衰减率、ω²=2γ，消除 e^{−γR} 与 e^{−γR/2} 分歧；幂律指数修正为 d^{−γ/π} 且仅 2D 成立，1D 指数衰减、3D 饱和；秩≤m 改秩≤特征维；补 O(N) 特征维因子与一次性谱预计算、精确路线 C(m+T,T)）。


更新的页面：[[spectral-kernel-linear-attention]], [[index]]

## [2026-08-13] query | 谱核线性注意力：从 WIRE 推导链重推为线性注意力

用户问：能否从 WIRE 推导链重推，但不推导成位置编码而是一种线性注意力。答案：WIRE 旋转 = 内容×有效电阻核的随机特征映射；Theorem 3 的一阶展开是高斯特征函数的 Taylor 首项，期望下精确值为 $q^\top k\, e^{-\gamma R}$；落地为 O(N) 归一化线性注意力。两条实现路线（旋转路线固定维度、精确路线 Taylor+key 重加权）；设计旋钮（多尺度 ω、逐层时标、m 截断低通、谱核菜单 $f(\lambda)$）；风险（γR>1 负注意力、仅 2D 网格幂律、秩≤特征维）。综合 WIRE/SpecSTG/Mamba↔LA/HiFiNet 四源。

创建的页面：[[spectral-kernel-linear-attention]]
更新的页面：[[wire]], [[index]]

## [2026-08-11] maintenance | IGSTGNN venue 与数字核实（KDD 2026 确认）

对 IGSTGNN 按 AGENTS.md 证据等级做全量核查。结论：**原 wiki 标注全部正确**——论文正文明确 "accepted for publication at KDD 2026"（DOI 10.1145/3770854.3780215，pp. 243-254，researchr/dblp 佐证），arXiv HTML 全文可访问。此前 leads.md 标注 "VENUE UNVERIFIED" 系当时论文 PDF 不可访问所致，现已通过 arXiv HTML 逐项核实：数据集统计（表 1）、avg MAE 12.69/13.43/13.13（表 4）、5.65%/4.1%（§4.2）、σ_t=1.0（§4.1.3）、ICSF 8.85%/TIID 9.85%/双模块 13.23%（§4.3）、ICSF vs MLP/IMP 10.3%/12.5%（§4.4）、消融 12.69→13.23（表 5）——全部与 wiki 一致，无瞎讲内容。

操作：`raw/2602.02528.pdf` 收录论文全文；[[source-incident-guided-st-forecasting]] 补 DOI/页码/raw 路径；[[igstgnn]] 补 DOI；4 页 last_updated 更新。中间曾误标 "venue 未确认" 并加证据警告块，已全部回滚（用户指正 ConFormer 系 KDD，IGSTGNN 同理）。

更新的页面：[[igstgnn]], [[source-incident-guided-st-forecasting]], [[temporal-incident-impact-decay]], [[incident-context-spatial-fusion]]

## [2026-08-11] maintenance | 压缩 Non-Fusion / TiMi / TESS 笔记

去掉范式升格与免责声明墙；只留机制、设定、数字。TESS 术语用 Temporal Evolution Semantic Space。

更新：[[non-fusion-guidance]], [[source-timi]], [[timi]], [[source-tess]], [[tess]], [[event-driven-reasoning]], [[multimodal-time-series-forecasting]], [[mmoe]], [[mixture-of-experts]], [[constrained-text-fusion]], [[vot]], [[index]]

## [2026-08-06] lint | PIR ingest 终审（AGETNS 全量）

对照 AGETNS 清单，范围：PIR 本轮新建/修改页（5 新建 + 13 更新 + index/log/ingest-report）。终审全页通读，数字与论文全文逐项核对。

### 已修
- [x] source-pir.md — 移除 source-summary 自引用循环（8 处 `[^src-pir]` 自引 + 自指脚注），source_count 1→0、confidence medium→low（WeatherPEFT 2026-07-25 lint 同款修复）
- [x] pir.md — 相关页面补 4 个反向链接：[[prediction-refinement]] · [[test-time-computing-st]]、[[retrieval-augmented-spatio-temporal-forecasting]]、[[source-time-mmd]]
- [x] ingest-reports/2026-08-06-pir.md — 4 对单向链接标注（↔ → →）+ M5 链接转换审计行
- [x] channel-independence.md — 修复预存乱码字节（U+FFFD）；`[^src-srsnet]` 定义未用 → 在 SRSNet 提及处补引用；simdiff 引用未补（论文不支持"降低计算复杂度"表述）

### 通过
- 结构：18/18 frontmatter 齐全、type 合法、status active，无 superseded/disputed 违规
- 引用：18/18 source_count == 正文实际唯一引用数；全部引用有定义且指向存在的 source-* 页（16 个）
- 链接：全部 wikilink 目标存在（~70 唯一目标）；5 个新页均非孤立（source-pir ← 19 文件）
- 时效：last_updated 均为 2026-08-06；无 source_count:1 概括性陈述；无 confidence:high 且 source_count<2
- 文案/口径：无禁用词、无 emoji；结果全部归因（论文报告/作者报告/论文自述）；ETTm2 −0.71% 负增益如实记录
- PIR ↔ Zeus 并发 ingest 交互检查：提交交错无覆盖，共享文件（channel-independence/patchtst/instance-normalization/index/log）脚注集不相交、source_count 各自计入、无重复登记

## [2026-08-06] ingest | PIR: Improving Time Series Forecasting via Instance-aware Post-hoc Revision

PDF: `raw/improving-time-series-forecasting-via-instance-aware-post-hoc-revision.pdf`（26 页，NeurIPS 2025；Zhiding Liu 等，中科大认知智能全国重点实验室；代码 github.com/icantnamemyself/PIR）。PIR：模型无关的预测后（post-forecasting）识别-修订框架——两层 FC 误差估计器 δ=f_ue(x,ȳ,E) 以逐实例 MSE 为代理（MAE 损失 L_ue）识别失效实例；局部修订用协变量预测 + 外生信息（时间戳/文本）经通道注意力 Transformer 输出 y_local；全局修订用仅含训练对的检索库，RevIN 编码 + 余弦 top-K {10,20,50} Softmax 加权求和输出 y_global；融合 y=ȳ+α·y_local+β·y_global（α=σ(Linear(δ))、β=σ(MLP(δ,w))）。论文报告 48 设置平均 MSE 降幅：PatchTST 8.99% / SparseTSF 25.87% / iTransformer 3.47% / TimeMixer 2.34%；ETTm2 PatchTST −0.71%；SparseTSF ETTh1 最大单实例误差 2.85→0.81；R² 0.9067/0.7500（ETTm1，附录 D）。局限（论文自述）：只处理输入序列侧实例级变化、组件结构简单。

创建的页面：[[source-pir]], [[pir]], [[instance-level-variation]], [[post-hoc-forecast-revision]], [[error-based-uncertainty-estimation]]
更新的页面：[[channel-independence]], [[prediction-refinement]], [[gtr]], [[instance-normalization]], [[time-mmd]], [[source-time-mmd]], [[retrieval-augmented-spatio-temporal-forecasting]], [[ratd]], [[patchtst]], [[sparsetsf]], [[itransformer]], [[timemixer]], [[test-time-computing-st]], [[index]]

## [2026-08-06] ingest | Zeus: Towards Tuning-Free Foundation Model for Time Series Analysis

PDF: `raw/2607.01918.pdf`（arXiv:2607.01918v1, ICML 2026, PMLR 306；中科院计算所/国科大/厦门数据智能研究院）。Zeus：unified tuning-free TSFM，点/概率预测、插补、异常检测、分类五任务免微调；point-wise tokenization + U 形多尺度 encoder-only（[1,8,32,8,1]，约 100M 参、ctx 4096）+ MOTM 三级掩码预训练 + quantile head；约 300B 观测（Chronos 94B + GiftEvalPretrain 230B + Aegis-Syn ~10%）。点预测 24 项 19 最优（MSE −9.0% vs 前 SOTA、−40.3% vs Timer）、GIFT-Eval MASE 0.693/CRPS 0.480 第一、插补全面优于监督基线（−24.4%/−18.8%）、UCR 42 数据集 adjusted F1 0.900 第一、UEA linear probing 0.728 最高；vs Time-MoEbase 2.1×/3.1× 效率。

创建的页面：[[source-2607-01918]], [[zeus]], [[multi-objective-temporal-masking]]
更新的页面：[[patch-based-tokenization]], [[channel-independence]], [[instance-normalization]], [[time-moe]], [[motm]], [[tabpfn-ts]], [[source-sundial]], [[source-time-moe]], [[patchtst]], [[index]]

## [2026-08-01] ingest | Language in the Flow of Time: Time-Series-Paired Texts Weaved into a Unified Temporal Narrative

PDF: `raw/language-in-the-flow-of-time-iclr2026.pdf`（ICLR 2026 camera-ready；与 raw/language-flow-time-tats.pdf 即 arXiv:2502.08942v3 实质同文，新增 ACK/ethics/reproducibility 声明）。TaTS：CTR 现象（PRH 依据、月度序列与文本同周期 12）+ TT-Wasserstein 谱距离度量 + 文本作辅助变量拼接（GPT-2 1.5B 编码 → 三层 MLP → U=[X;Zᵀ]），任意 TS 模型即插即用；18 数据集 × 9 模型，6/9 超 5% 提升、Environment >30%、插补最高 30%、~1% 参数/~8% 训练时间换 ~14% MSE。

创建的页面：无（同文已有页面，更新为主）
更新的页面：[[source-language-in-the-flow-of-time]], [[source-language-flow-time]], [[tats]], [[tess]], [[index]]

## [2026-08-01] maintenance | 合并重复 source 页面：Language in the Flow of Time

2026-06-18 Bulk Ingest 静默创建的中文 source 页 [[source-language-flow-time]] 与 2026-05-03 的 [[source-language-in-the-flow-of-time]] 为同一论文（ICLR 2026, arXiv:2502.08942）。核对两版论文文本后：中文页内容更全且无错误，英文页有 2 处无据论断（RoBERTa 编码器、monthly>daily 增益，被 Table 5 反证）已修正。方案：保留英文 slug（完整标题 + 8 引用页），中文独有内容（14% 效率分析、编码器消融、鲁棒性消融）并入英文页；中文页标 superseded → [[source-language-in-the-flow-of-time]]，内容存档保留。

更新的页面：[[source-language-in-the-flow-of-time]], [[source-language-flow-time]], [[index]]

## [2026-08-01] ingest | From Text to Forecasts: Bridging Modality Gap with Temporal Evolution Semantic Space

PDF: `raw/Li_2026_ICLR_TemporalEvolutionSpace.pdf`（arXiv:2603.12664v2，标注 ICLR 2026，Li/Wang/Deng/Gong 等，山东大学/波士顿大学/北航/南科大）。TESS：半合成诊断（FNSPID+GPT-5.2、焦点比 Rt<0、Signal-Only≪Numerical）→ 冻结 LLM 分类四类离散时序原语（mean shift/volatility/shape/lag）+ margin 置信门控 → prefix 条件化 PatchTST；定理 4.1/A.5/A.6；四数据集最高 29% MSE 降幅（Bitcoin vs NewsForecasting +18.2%/+29.1%/+15.8%）；Non-Fusion Guidance 第二实现（TiMi 后）；论文内部不一致：正文消融百分比 vs Table 2、FNSPID 粒度栏 vs 表题。

创建的页面：[[source-tess]], [[tess]], [[temporal-semantic-primitives]]
更新的页面：[[timi]], [[non-fusion-guidance]], [[constrained-text-fusion]], [[event-driven-reasoning]], [[multimodal-time-series-forecasting]], [[patchtst]], [[time-llm]], [[tats]], [[source-from-news-to-forecast]], [[index]]

## [2026-07-31] ingest | FusionBench: Unified Library and Benchmark for Deep Model Fusion

PDF: `raw/jmlr-25-1243.pdf`（JMLR 26 (2025) 1–38，Tang/Shen/Luo et al.）。首个深度模型融合综合基准+库：Algorithm/ModelPool/TaskPool；ensemble/merging/mixing(+compression)；CLIP 八任务上 WEMoE/SMILE≈89.2–89.3 逼近 MTL 88.6；层间 AdaMerging 82.6≫任务级 68.7；任务向量近正交；未见任务负迁移与腐蚀鲁棒；对照 MergeKit/MergeBench。

创建的页面：[[source-jmlr-25-1243]], [[fusionbench]], [[deep-model-fusion]], [[model-merging]], [[task-arithmetic]]
更新的页面：[[mixture-of-experts]], [[index]]
笔记：`notes/20260731T204831--paper-fusionbench__paper.org`

## [2026-07-28] ingest | On the Value of Cross-Modal Misalignment in Multimodal Representation Learning

PDF: `raw/on-the-value-of-cross-modal-misalignment-in-multimodal-representation-learning.pdf`（arXiv:2504.10143v7, NeurIPS 2025）。LVM 形式化 selection/perturbation bias；MMCL block-identify 无偏共享语义；全语义预训练应缓解、OOD 不变表示可利用；仿真 + MPI3D + Causal3DIdent + OpenCLIP/LAION 验证。

创建的页面：[[source-cross-modal-misalignment]], [[cross-modal-misalignment]]
更新的页面：[[ts-vl-alignment]], [[constrained-text-fusion]], [[contrastive-learning]], [[multimodal-time-series-forecasting]], [[time-mmd]], [[index]]

## [2026-07-28] ingest | Rethinking Multimodal Fusion: Text Modalities Need Constrained Fusion

PDF: `raw/rethinking-multimodal-fusion-for-time-series-text-modalities-need-constrained-fusion.pdf`（arXiv:2603.22372v3, KDD ’26 MILETS）。Time-MMD 九域 ×14 TS×4 文本：naive add/concat 常低于 unimodal；Gating/FiLM/Orthogonal/CFA 约束融合更稳；CFA 低秩残差 plug-in（+0.61% 参），9/9 域胜 unimodal、13/14 骨干提升。

创建的页面：[[source-constrained-text-fusion]], [[constrained-text-fusion]]
更新的页面：[[multimodal-time-series-forecasting]], [[time-mmd]], [[non-fusion-guidance]], [[timi]], [[vot]], [[time-vlm]], [[ts-vl-alignment]], [[index]]

## [2026-07-28] ingest | Time Series, Vision, and Language: Exploring the Limits of Alignment

PDF: `raw/time-series-vision-language-exploring-the-limits-of-alignment.pdf`（arXiv:2602.19367v1）。独立预训练 TS/V/L 近正交；冻编码器 + 对称 InfoNCE 投影对齐有限且不对称（TS–IMG ≫ TS–TXT）；ID/尺度饱和；图像可中介；外生多模态需显式耦合。

创建的页面：[[source-ts-vl-alignment]], [[ts-vl-alignment]]
更新的页面：[[time-vlm]], [[multimodal-time-series-forecasting]], [[contrastive-learning]], [[index]]

## [2026-07-28] ingest | Time-VLM: Exploring Multimodal Vision-Language Models for Augmented Time Series Forecasting

PDF: `raw/time-vlm-exploring-multimodal-vision-language-models-for-augmented-time-series-forecasting.pdf`（arXiv:2502.04395v2, ICML 2025）。冻结 VLM 统一时序/视觉/文本：RAL 层次检索记忆、VAL 时序成图、TAL 统计/域 prompt；自增强无外生模态。~143.6M 参；5% few-shot ETTh1 相对 Time-LLM MSE 约 −29.5%；消融 RAL 主导。

创建的页面：[[source-time-vlm]], [[time-vlm]]
更新的页面：[[multimodal-time-series-forecasting]], [[vot]], [[time-mmd]], [[st-vision-llm]], [[source-raf]], [[source-solar-vlm]], [[index]]

## [2026-07-28] ingest | Time-MMD: Multi-Domain Multimodal Dataset for Time Series Analysis

PDF: `raw/time-mmd-multi-domain-multimodal-dataset-for-time-series-analysis.pdf`（arXiv:2406.08627v4, NeurIPS 2024 D&B）。首个 9 域数值–文本时序数据集：细粒度对齐、fact/prediction 拆分控污染、MM-TSFlib 试点；>1000 实验约 95% 多模态优于单模态，MSE 平均降 >15%（富文本域 ~40%）。

创建的页面：[[source-time-mmd]], [[time-mmd]]
更新的页面：[[multimodal-time-series-forecasting]], [[source-cora]], [[cora-tsfm]], [[tsfm-covariate-adaptation-comparison]], [[source-gpt4mts]], [[source-from-news-to-forecast]], [[source-event-driven-ts-forecasting]], [[vot]], [[index]]

## [2026-07-27] lint | ST-OOD ingest 全量检查 + 修复

对照 PDF（pdftotext）与 CLAUDE.md 清单，聚焦本轮新建/修改页。

### 严重（已修复）
- [x] traffic-forecasting.md — 正文已有 `[^src-team]` 但脚注未定义（ingest 前既有）；补 `[^src-team]: [[source-team]]`，source_count 同步为 50

### 本轮页面验证通过
- source-st-ood.md: source_count:0, confidence:low（source-summary 仓库惯例，无自引用）
- st-ood.md: source_count:1, confidence:medium
- ood-generalization.md: source_count:3（stop/stunet/st-ood）
- spatio-temporal-ood-learning.md: source_count:4（cast/stop/stunet/st-ood）
- traffic-forecasting.md: source_count:50，含 st-ood
- 全部 frontmatter type 合法；无 broken 新 wikilink；inbound ≥6
- 关键交叉：作者/TMC 2025/六场景/RMSE 40.06–116.44%/STID·MLP/CaST·CauSTG·STONE underfitting/dropout 0.2–0.3/FlowSC 54.35→24.12 与 PDF 一致

### 信息（预存，未动）
- traffic-forecasting.md — 历史断链 [[astgcn]]、[[wasserstein-metric]]（非本轮引入）
- log/index 中若干历史维护删除留下的断链记录

更新的页面：[[traffic-forecasting]], [[log]]


## [2026-07-27] ingest | ST-OOD: Evaluating Spatiotemporal Generalization in Urban Scenarios (IEEE TMC 2025)

PDF 归档到 raw/st-ood-evaluating-generalization-spatiotemporal-urban.pdf。Wang/Chen/Pan/Dong/Jiang/Song，IEEE TMC 24(12) 2025。主叙事：现有 ST 基准近 IID；提出六场景跨年 IN/OUT 协议；SOTA 跨年 RMSE 退化 40–116%；STID/MLP 常优于复杂 GNN；CaST/CauSTG/STONE 更像 underfitting；dropout 0.2–0.3 抬 OUT。

创建的页面：[[source-st-ood]], [[st-ood]]
更新的页面：[[ood-generalization]], [[spatio-temporal-ood-learning]], [[traffic-forecasting]], [[index]]


## [2026-07-27] ingest | STUNet: Unified Spatio-Temporal Tokens for Generalizable Traffic Forecasting (KDD 2026)

PDF 归档到 raw/stunet-unified-spatio-temporal-tokens-generalizable-traffic-forecasting.pdf（Zotero V92EZQHC）。Chen/Tu 等，KDD 2026。用户侧重点：论文主叙事是**跨网络泛化/零样本**——显式邻接矩阵 spatial tokens + 冻结，避免时序污染结构表示；Query-Aggregate Attention 融合。

创建的页面：[[source-stunet]], [[stunet]], [[spatial-tokenizer-adjacency-patches]], [[query-aggregate-attention]]
更新的页面：[[traffic-forecasting]], [[ood-generalization]], [[spatio-temporal-ood-learning]], [[patchstg]], [[stop]], [[index]]

## [2026-07-16] maintenance | 清理 ICML 2026 Spotlight 筛选分析整组
删除 analysis 页与 source-summary；index 去掉对应条目；保留 immutable 源 `raw/icml-2026-spotlight-papers.md`。
删除的页面：[[icml-2026-spotlight-vs-multimodal-exogenous-spatiotemporal]], [[source-icml-2026-spotlight-papers]]
删除的报告：ingest-reports/2026-07-12-icml-2026-spotlight-analysis.md
更新的页面：[[index]]
保留：raw/icml-2026-spotlight-papers.md；各单篇 ICML 论文 source/entity 页不动

## [2026-07-25] lint | WeatherPEFT ingest 全量 Lint + 幻觉检查 + 修复

对照 PDF 全文（pdftotext）逐条核实，按 CLAUDE.md 完整检查清单执行。

### 严重（已修复）
- [x] source-weatherpeft.md — 自引用循环（5 处 `[^src-weatherpeft]` + 脚注定义）。source-summary 不应自引用（仓库惯例）。移除全部自引用，source_count: 1→0，confidence: medium→low

### 警告（已修复）
- [x] weather-prompt.md — ingest report 声称 `[[task-adaptive-dynamic-prompting]] ↔ [[weather-prompt]]` 但 weather-prompt.md 未反向链接。已在「相关页面」补 TADP 条目
- [x] projected-fisher-divergence.md — ingest report 声称 `[[stochastic-fisher-guided-adaptive-selection]] ↔ [[projected-fisher-divergence]]` 但 projected-fisher-divergence.md 未反向链接。已在「相关页面」补 SFAS 条目

### 幻觉交叉验证通过
作者（12 人：Cao, Lin, Cheng, Liu, Li, Wang, Zheng, Liang, Jin, Qin, Cheng & Fu）/机构（SYSU + HKUST-GZ + HKUST + CUHK + NSCS + Huawei + Tsinghua）/ICLR 2026/TADP 和 SFAS 方法名/Aurora 1.3B 3D Swin Transformer U-Net/降尺度 5.625°→1.40625° 68 变量/WeatherPEFT 3.48M/Full-Tuning 1239.94M/DoRA 3.75M T2m ∼36% worse/ENS-10 Z500 CRPS 72.701 vs 73.760/ERA5-CH 0.25° TP-6hr/SEEPS+ACC+RMSE/Task-selective 方法（SCT/Child-Tuning/SAM）/∼4% 参数超越 Full-Tuning/局限性声明（单骨干/无自适应 k/无不确定性量化）——全部与 PDF 原文一致，无捏造或错引。

### 已验证
- source-weatherpeft.md: source_count:0, confidence:low（source-summary 仓库惯例）——合规
- weatherpeft.md: source_count:1, confidence:medium ——合规
- task-adaptive-dynamic-prompting.md: source_count:1, confidence:medium ——合规
- stochastic-fisher-guided-adaptive-selection.md: source_count:1, confidence:medium ——合规
- weather-foundation-model.md: source_count:4, confidence:medium ——合规
- 全部 frontmatter type 合法，无 superseded/disputed 违规
- 全部 wikilink 存在，无断链
- 全部新页面已在 index.md 对应类别登记
- 全部交叉引用双向（修复后）

### 仍存风险
- source-weatherpeft.md: source_count:0 + confidence:low，待被其他源引用后升级
- 论文对 Prithvi WxC 的实验仅在附录 B.2 提供初步结果，wiki 已在局限性中标注
- Top-k 超参数 k 需按任务调节：论文讨论了 k 的消融实验（附录 B.1），但未提出自动选择机制

更新的页面：[[source-weatherpeft]], [[weather-prompt]], [[projected-fisher-divergence]]


## [2025-07-25] ingest | WardropNet: Traffic Flow Predictions via Equilibrium-Augmented Learning

PDF 物理文件拷贝到 raw/wardropnet-traffic-flow-predictions-via-equilibrium-augmented-learning.pdf。ICLR 2025 论文，提出 COAML 管道将 Wardrop 均衡嵌入为可微 NN 层。

创建的页面：[[source-wardropnet]], [[wardropnet]], [[combinatorial-optimization-augmented-machine-learning]], [[wardrop-equilibrium]], [[fenchel-young-loss]]
更新的页面：无（全新 ingest，无冲突现有页面）
交叉链接：[[wardropnet]] ↔ [[combinatorial-optimization-augmented-machine-learning]] ↔ [[wardrop-equilibrium]] ↔ [[fenchel-young-loss]] ↔ [[source-wardropnet]]

## [2025-07-25] lint | WardropNet 本轮 ingest 全量 Lint + 幻觉检查

对照 PDF 全文（pdftotext）逐条核实，按 CLAUDE.md 完整检查清单执行。

发现的严重问题：
- 所有 5 个新建页面缺少相互 [[wikilinks]]，ingest report 声称的交叉链接未在正文中实现

发现的警告：
- [[wardropnet]]、[[wardrop-equilibrium]]、[[fenchel-young-loss]] 三个页面 confidence: high 但 source_count: 1，已降为 medium

修复内容：
- 补全 wardropnet ↔ COAML ↔ wardrop-equilibrium ↔ fenchel-young-loss 之间的 wikilinks
- 修复 wardrop-equilibrium.md 和 fenchel-young-loss.md 的重复 last_updated 字段

幻觉检查：通过。作者、年份、方法名、定理、指标数字均与 PDF 原文一致，无捏造内容。

更新的页面：[[wardropnet]], [[wardrop-equilibrium]], [[fenchel-young-loss]], [[combinatorial-optimization-augmented-machine-learning]]

## [2026-07-16] ingest | UrbanDiT PDF 正式入库 + 交叉引用验证

PDF 物理文件拷贝到 raw/urbandit-diffusion-transformers-open-world-spatiotemporal-foundation-models.pdf。原 ingest 已于 2026-05-28 完成（source-summary + entity + unified-prompt-learning），本次为 PDF 归档 + 交叉引用完整性验证。

更新的页面：[[source-urbandit]], [[urbandit]]

交叉引用验证通过：urbandit ↔ unified-prompt-learning ↔ rectified-flow ↔ spatio-temporal-foundation-model

## [2026-07-16] lint | UrbanDiT 本轮 ingest 全量 Lint + 幻觉检查

对照 PDF 全文（pdftotext）逐条核实，按 CLAUDE.md 完整检查清单执行。

发现 6 项问题，全部已修复：
- 严重：urbandit.md vs MoST 行错误标注 `[^src-urbandit]` → 去除错引，标注为 wiki 分析
- 严重：ingest report 2026-05-28 错误声称 confidence 改为 high → 修正为保留 medium（source_count=1）
- 警告：source-urbandit.md UniST 首次出现未 wikilink → 补 `[[unist|UniST]]`
- 警告：urbandit.md DDPM 未 wikilink → 补 `[[ddpm|DDPM]]`
- 信息：urbandit.md TaxiNYC 城市列 "纽" → "纽约"
- 信息：index.md unified-prompt-learning 误放在 Entities → 移至 Techniques

幻觉核验通过项：作者、NeurIPS 2025、5 任务、3 memory pool、模型配置（S/M/L 层数/维度/头数）、数据集（6 grid + 3 graph，分辨率与节点数）、性能数字（11.3%、30.4%、25×）、rectified flow/InstaFlow、频域 4 种 FFT 配置、局限性声明——均与 PDF 原文一致。


## [2026-07-25] ingest | TimeGrad: gap-filling pass（PDF 验证 + 交叉引用补全 + CRPS 新页）

原始 ingest 已于 2026-05-31 完成（source-summary、entity、index、log）。本次：
1. 对照用户提供的 PDF（md5=b093d9fe，与 raw/2101.12072.pdf 一致）完整验证 pdftotext 内容
2. 创建 [[crps]] 概念页 — CRPS 是 TimeGrad 的核心评估指标（Section 4.1），wiki 此前缺失
3. 更新 [[langevin-dynamics]] — 添加 TimeGrad 退火 Langevin 采样在时序扩散中的应用
4. 更新 [[energy-based-model]] — 添加 TimeGrad 作为首个自回归 EBM 时序预测方法的引用
5. 更新 frontmatter（last_updated → 2026-07-25）和交叉链接
6. Lint：source-timegrad 移除自引用循环（source_count 1→0, confidence medium→low）；timegrad 修复局限性引用范围 + 列表格式

创建的页面：[[crps]]
更新的页面：[[source-timegrad]], [[timegrad]], [[langevin-dynamics]], [[energy-based-model]], [[index]]

源文件：raw/2101.12072.pdf（已存在，未修改）


## [2026-07-25] ingest | Time-MoE: Billion-Scale Time Series Foundation Models with Mixture of Experts

Ingest ICLR 2025 论文 Time-MoE（稀疏 MoE 时序基础模型，2.4B 参数，Time-300B 数据集）。
创建的页面：[[source-time-moe]], [[time-moe]], [[time-300b]]
更新的页面：[[mixture-of-experts]], [[moirai-moe]], [[source-moirai-moe]], [[token-level-specialization]], [[index]]


## [2026-07-25] lint | Time-MoE ingest Lint + 幻觉检查 + 修复

对照 PDF (pdftotext) 逐条验证作者、方法名、数据集、指标数字。

### 严重（已修复）
- [x] time-moe.md — **Top-8 幻觉**：wiki 称「Top-8 激活」但论文 Table 6 base 推理速度 0.095 s/iter 与 Table 7 Top-2 匹配，Top-8 0.269/0.129 s/iter 更差。修正：Top-8→Top-2
- [x] time-moe.md — **source_count 错误**：frontmatter source_count:1 但 body 使用 [^src-time-moe] 和 [^src-moirai-moe]（2 源）。修正：source_count 1→2

### 警告（已修复）
- [x] source-time-moe.md — confidence:high + source_count:0 违规（source-summary 无交叉来源验证）。修正：high→low
- [x] time-300b.md — confidence:high + source_count:1 违规（单源）。修正：high→medium
- [x] time-moe.md — 缺交叉链接 → [[mixture-of-experts]] 和 → [[token-level-specialization]]，已补

### 幻觉交叉验证通过
作者/ICLR 2025/Princeton+Xiaohongshu+Squirrel Ai+Griffith/decoder-only+Sparse MoE+SwiGLU+RoPE+RMSNorm/三档模型(50M-200M-1.1B 激活/113M-453M-2.4B 总参)/16 专家+K=2/309.09B/{1,8,32,64} horizon/AdamW lr=1e-3 warmup 10K cosine/128×A100 BF16 FlashAttn/Huber+auxiliary balance loss/零样本 20%+/全样本 24%/训练降 78% 推理降 39%/消融(0.262→0.267/0.272/0.275)/23%-30%-11% vs Chronos/Moment/Moirai — 全部与 PDF 原文一致

### 已验证
- time-moe.md: source_count:2, confidence:high — 合规
- time-300b.md: source_count:1, confidence:medium — 合规
- source-time-moe.md: source_count:0, confidence:low — 合规（仓库惯例）
- moirai-moe.md/mixture-of-experts.md/token-level-specialization.md 现有 frontmatter 合规
- 全部 wikilink 存在，无断链；跨页反向链接完整

### 仍存风险
- source-time-moe.md: source_count:0+confidence:low，待被其他源引用后升级
- time-moe.md 「先于 Moirai-MoE」措辞：Moirai-MoE 论文自身定位为「concurrent work」，wiki 称「先于」略有 editorial 色彩但非事实错误

更新的页面：[[source-time-moe]], [[time-moe]], [[time-300b]]
## [2026-07-25] lint | TiDE ingest Lint + 幻觉检查 + 修复

对照 PDF（raw/2304.08424.pdf）全量检查 source-tide.md、tide.md、temporal-decoder.md。

### 结构
- [x] source-tide.md: confidence high→medium（source_count=1 不允许 high）
- [x] temporal-decoder.md: confidence high→medium（同上），last_updated: 07-13→07-25
- [x] 全部页 frontmatter 齐全，type 合法，无 superseded/disputed 问题

### 幻觉/引用错引（关键）
- [x] source-tide.md §Limitations: "Evaluation focuses on... later studied by TimeXer/ExoST/KITE-class work" 带 [^src-tide] 引用——TiDE 论文不可能讨论后期工作。拆分为：事实句保留 [^src-tide]，editorial 句去掉引用。
- [x] tide.md §Historical Position: "Later exogenous-aware models often cite TiDE" 带 [^src-tide] 引用——此论断非来自 TiDE 论文。将 [^src-tide] 移到 TiDE 特定论断句尾，editorial 句去掉引用。
- [x] temporal-decoder.md §Relation to Broader Designs: "TimeXer / ExoTST-style" 带 [^src-tide] 引用——同上。拆分为：TiDE 实现细节保留 [^src-tide]，后期比较去掉引用。
- [x] 核心数字验证通过（M5 WRMSSE 0.611±0.009 vs 0.789/0.976；Traffic H=720 10.6%；5–10× faster；L≥1440 OOM；spectral radius/γ<1 LDS 条件）

### 链接
- [x] temporal-decoder 非孤立（tide、source-tide、index 均引用）
- [x] tide ↔ source-tide ↔ temporal-decoder 互链完整

### 时效/置信
- [x] 三页 source_count:1 均已 confidence:medium

更新的页面：[[source-tide]], [[tide]], [[temporal-decoder]]


## [2026-07-25] ingest | TiDE ingest 补全

补全 2026-07-13 遗漏的 ingest-reports/source-tide.md；修复 source-tide.md 和 tide.md 的 last_updated 日期（07-13→07-16，对齐 maintenance pass）。
创建的页面：ingest-reports/source-tide.md
更新的页面：[[source-tide]], [[tide]]


## [2026-07-24] maintenance | TFT ingest 补全 + lint 修复

将新 PDF 副本复制到 raw/（tft-temporal-fusion-transformers-for-interpretable-multi-horizon-time-series-forecasting.pdf）。
修复 lint 违规：source-tft、gated-residual-network、variable-selection-network、interpretable-multi-head-attention 四个页面 confidence:high→medium（source_count:1，不合规）。
更新的页面：[[source-tft]], [[gated-residual-network]], [[variable-selection-network]], [[interpretable-multi-head-attention]]

## [2026-07-24] lint | TFT ingest 完整 Lint + 幻觉检查 + 修复

对照 PDF (pdftotext) 逐条验证作者、方法名、数据集、指标数字。

### 严重（已修复）
- [x] source-tft.md — 缺少 `created` 字段（frontmatter 必需）。已补充 `created: 2026-07-13`

### 警告（已修复）
- [x] tft.md — Historical Position 段落对 NBEATSx/TiDE/TimeXer/ExoTST/ExoST/CrossLinear 的跨模型论断超出单一源 [^src-tft] 支持范围，添加编辑性定位 callout 标注

### 幻觉交叉验证通过
作者(Bryan Lim/Sercan Ö. Arık/Nicolas Loeff/Tomas Pfister)、机构(Oxford/Google Cloud AI)、arXiv:1912.09363v3 Sep 2020、方法名(GRN/GLU/Variable Selection/Static Covariate Encoders/Interpretable Multi-Head Attention/Temporal Fusion Decoder)、数据集配置(Electricity 370/k=168/τmax=24、Traffic 440/k=168/τmax=24、Retail 130k/k=90/τmax=30、Volatility 41/k=252/τmax=5)、性能数字(P50 ~7% lower/P90 ~9% lower vs next-best)、消融数字(gating +1.9% avg +4.1% Vol、variable selection >4.1% avg、local processing+self-attention >6% avg)、可解释用例(Bhattacharyya distance/2008 S&P 500/Favorita 变量重要性)——全部与 PDF 原文一致，无捏造或错引。

### 已验证
- tft.md / source-tft.md / gated-residual-network.md / variable-selection-network.md / interpretable-multi-head-attention.md — source_count:1, confidence:medium，合规
- 全部 frontmatter type 合法，无 superseded/disputed 违规
- 全部 wikilink 存在，无断链
- 交叉引用页面（direct-forecast/heterogeneous-covariates/nbeatsx/tide/source-timexer/source-exost/glu-gated-linear-unit）均已正确添加 TFT 反向链接
- index.md 中 source/entity/technique 条目齐全

### 仍存风险
- tft.md Historical Position 跨模型比较属编辑性分析，待对应模型 source 页面被更多来源交叉验证后升级
- source-tft.md source_count:1 + confidence:medium，source-summary 无独立验证来源

## [2026-07-24] ingest | TCP-Diffusion: A Multi-modal Diffusion Model for Global Tropical Cyclone Precipitation Forecasting

ICML 2025 论文。浙江工业大学 + 布里斯托大学。首个基于 DL 的全球热带气旋降水预测模型。核心创新：ARP（Adjacent Residual Prediction）将训练目标从绝对降水值改为相邻时间步变化量、多模态编码器框架（3D CNN + MLP-Transformer + ResNet-18）、NWP 集成（ERA5-IFS 引导扩散去噪）。12h 预测时效，超越 ECMWF-IFS。

创建的页面：[[source-tcp]], [[tcp-diffusion]], [[tropical-cyclone-precipitation-forecasting]], [[adjacent-residual-prediction]]
更新的页面：[[precipitation-nowcasting]], [[diffusion-models]], [[extreme-weather-forecasting]], [[index]]

## [2026-07-25] lint | TCP-Diffusion ingest 完整 Lint + 幻觉检查 + 修复

对照 PDF (pdftotext) 逐条验证作者、方法名、数据集、指标数字。

### 严重（已修复）
- [x] tcp-diffusion.md — ETS-24 "PreDiff 0.106" 幻觉：PDF Table 1 中 U-Net ETS-24=0.10587, PreDiff ETS-24=0.11931，错将 U-Net 值归于 PreDiff。修正为 0.119，提升率 ~39%→~23%
- [x] precipitation-nowcasting.md — 同一幻觉传播（PreDiff 仅 0.106→0.119）

### 警告（已修复）
- [x] adjacent-residual-prediction.md — TCP-Diffusion 提及缺 wikilink → [[tcp-diffusion]]
- [x] tropical-cyclone-precipitation-forecasting.md — TCP-Diffusion 提及缺 wikilink ×2、precipitation nowcasting 缺 wikilink → [[tcp-diffusion]] + [[precipitation-nowcasting]]
- [x] tcp-diffusion.md — ARP 提及缺 wikilink → [[adjacent-residual-prediction|ARP]]

### 幻觉交叉验证通过
作者（Huang, Mu, Bai & Watson, ZJUT + Bristol）/ICML 2025 PMLR 267/ARP/三编码器/EA-3DUNet SA+TA/N=200/1877 TC 1980-2020 六洋区/126 test TC 2018-2020/ETS-6 0.412 vs ECMWF-IFS 0.302/TPM AE 0.474 vs 0.507/消融 ARP 0.1-15.0% + M 5.6-13.0% + F 2.0-9.3%/1.253 s/sample/72h A100 训练/形成期/消散期性能瓶颈——全部与 PDF 原文一致

### 已验证
- source-tcp.md: source_count:0, confidence:low（source-summary 仓库惯例）——合规
- tcp-diffusion.md / tropical-cyclone-precipitation-forecasting.md / adjacent-residual-prediction.md: source_count:1, confidence:medium ——合规
- precipitation-nowcasting.md: source_count:4, confidence:high ——合规
- extreme-weather-forecasting.md: source_count:6, confidence:medium ——合规
- diffusion-models.md: source_count:12, confidence:high ——合规
- 全部 frontmatter type 合法，无 superseded/disputed 违规
- 全部 wikilink 存在，无断链
- 新页面均在 index.md 对应类别登记

### 仍存风险
- source-tcp.md: source_count:0 + confidence:low，待被其他源引用后升级
- adjacent-residual-prediction.md 中 GenCast/GraphCast 对应关系来自对 PDF 作者-年份引用的推断（Price et al. 2025/Oskarsson et al. 2024），非论文直接命名

更新的页面：[[tcp-diffusion]], [[adjacent-residual-prediction]], [[tropical-cyclone-precipitation-forecasting]], [[precipitation-nowcasting]]
更新的文件：ingest-reports/tcp-diffusion-2026-07-24.md

---
## [2026-07-23] ingest | StormInsight: Hierarchical Environmental Forcing and Vertical Coupling for Convective Systems Evolution

ICML 2026 论文。HKUST-GZ + 广州气象台。将临近预报从 2D 雷达外推重新定义为环境条件化的 3D 垂直动力学推理。三分量编码（Convective State + Vertical Interaction MoE + Atmospheric Environment）+ Conditional Flow Matching 分层调制。自建 StormBench 基准（美法双区域 65+ ERA5 变量 + 多源观测）。MAE −12.4%, mCSI +34.0%。

创建的页面：[[source-storminsight]], [[storminsight]], [[stormbench]], [[environment-conditioned-nowcasting]]
更新的页面：[[precipitation-nowcasting]], [[extreme-weather-forecasting]], [[flow-matching]], [[index]]

## [2026-07-23] lint | StormInsight ingest 完整 Lint + 幻觉检查 + 修复

对照 PDF (pdftotext) 逐条验证作者、方法名、数据集、指标数字。

### 幻觉交叉验证通过
作者（8 人）/机构（HKUST-GZ + 广州气象台）/ICML 2026 PMLR 306/Kerrville 250mm 130+人/三分量编码（SetConv/MSIM/VAE/FiLM + MoE 四向路径 + Multi-mesh Message Passing）/CFM Global/Local AdaLN/StormBench 美法双区域 ERA5 65 变量/384km×384km 49 帧 5min/550km×550km 2016-2018/推理 372.52±4.10ms H100/消融结论/局限（无完整 3D/无偏振雷达变量）——全部与 PDF 原文一致，无捏造或错引。

### 严重（已修复）
- [x] source-storminsight.md — 自引用循环（3 处 `[^src-storminsight]` + 脚注定义），source-summary 不应自引用。移除全部自引用，source_count: 1→0，confidence: high→low

### 警告（已修复）
- [x] storminsight.md — confidence: high→medium（实体页单源，source_count=1）
- [x] stormbench.md — confidence: high→medium（实体页单源，source_count=1）

### 仍存风险
- source-storminsight.md: source_count: 0 + confidence: low，待被其他源引用后升级
- 论文自身称 "ten competitive baselines" 但主 Table 1 仅列 9 个

更新的页面：[[source-storminsight]], [[storminsight]], [[stormbench]]
更新的文件：ingest-reports/storminsight-2026-07-23.md


## [2026-07-23] lint | Stochastic Interpolants / InterFlow 完整 Lint + 幻觉检查 + 修复

对照 PDF (pdftotext) 逐条验证作者、方法名、数据集、指标数字。

幻觉检查：全部 22 项关键论断与原文一致，无捏造或错引。

### 修复
- stochastic-interpolant.md：confidence high→medium（单源概念页，source_count=1）
- interflow.md：confidence high→medium（单源技术页，source_count=1）

### 保留
- source-stochasticinterpolants.md：confidence:high（source-summary 准确描述来源内容，confidence 表示摘要准确度而非跨源一致性）

### 仍存风险
- 无。已核验所有引用，交叉引用 13 个页面回链正确。

## [2026-07-23] verify | Stochastic Interpolants / InterFlow — 重新验证 + 日期刷新

重新完整阅读论文 PDF，验证已有 ingest 的完整性。

结论：论文已于 2026-07-13 完整摄入，无需新建或修改任何页面。
- source-stochasticinterpolants.md：覆盖全部 4 个 Proposition + 附录关键结果
- stochastic-interpolant.md：概念页完整（gradient velocity / KILBO / factored interpolant / SB 视角）
- interflow.md：技术页完整（方法管线 / 基线对比 / 实现要点 / 局限）
- 13 个交叉引用页面全部回链正确
- raw/ 副本 `StochasticInterpolants_Albergo_2023_ICLR.pdf` 与外部源 md5 一致

更新的页面：source-stochasticinterpolants.md、stochastic-interpolant.md、interflow.md（last_updated → 2026-07-23）
更新的报告：ingest-reports/stochasticinterpolants-why.md（追加验证记录）


## [2026-07-23] lint | STPDE ingest 完整 Lint + 幻觉检查 + 修复

对照 PDF (pdftotext) 逐条验证作者、方法名、数据集、指标数字。

### 幻觉交叉验证通过
作者 (Aoyu Liu, Liming Wei, Yaying Zhang, Tongji University)、ICML 2026 (PMLR 306)、方法名/公式 (Eq 1, Theorem 4.1/4.2)、超参数 (K=4, Top-2, D=256, ρ=0.2, λ=0.1)、数据集、基线、消融发现 — 全部与 PDF 原文一致。

### 严重（已修复）
- [x] source-stpde.md — source_count: 1→0, confidence: high→low（source-summary 无 body 内联 [^src-*]）

### 警告（已修复）
- [x] stpde.md — confidence: high→medium（单源 entity 页）
- [x] invariant-diffusion-operator.md — confidence: high→medium（单源 technique 页）
- [x] environment-basis-manifold.md — confidence: high→medium（单源 technique 页）；"w/o P 的退化最大"→"OOD 下 w/o P 的退化最大"
- [x] pde-driven-spatio-temporal-forecasting.md — type: technique→concept（匹配 index）；DYffusion/PI-MFM wikilinks 补全
- [x] stpde.md — 补 → [[pde-driven-spatio-temporal-forecasting]] 反向链接

### 仍存风险
- "Spatio-Temporal Partial Differential Equation" 为推断性全称展开，论文原文未给出 STPDE 缩略词全称
- pde-driven-spatio-temporal-forecasting.md 中非 STPDE 方法（CTENet/DYffusion/PI-MFM）描述依赖单 source

更新的页面：[[source-stpde]], [[stpde]], [[invariant-diffusion-operator]], [[environment-basis-manifold]], [[pde-driven-spatio-temporal-forecasting]]
更新的文件：ingest-reports/stpde-2026-07-23.md

## [2026-07-23] ingest | STPDE — PDE-inspired framework for robust spatio-temporal forecasting

STPDE (Liu, Wei & Zhang, Tongji University, ICML 2026) 论文入仓。核心贡献：将时空预测重新形式化为非齐次 PDE 演化，通过 Invariant Diffusion Operator（Green 函数 ↔ 线性注意力）和 Environment Basis Manifold 的显式解耦，统一处理 ID/OOD/跨城迁移/持续学习四场景。

创建的页面：[[source-stpde]], [[stpde]], [[invariant-diffusion-operator]], [[environment-basis-manifold]], [[pde-driven-spatio-temporal-forecasting]]
更新的页面：[[index]]


## [2026-07-23] ingest | STOP — PDF 归档 + 补全缺口 + 交叉引用 + 新建衍生页面

STOP (Ma et al., USTC, ICML 2025) 已于 2026-06-09 在批量 ingest 时建立了 source-stop.md（source-summary）、stop.md（entity）、centralized-message-passing.md（technique）、context-aware-units.md（technique）、generalized-perturbation-unit.md（technique）。当时无本地 PDF，仅有 PMLR 在线版。本次补全：

**PDF 归档**：将用户提供的完整 PDF（14 页正文 + appendix）拷贝至 raw/stop-robust-spatio-temporal-centralized-interaction-ood-learning.pdf。

**验证现有页面**：对照 pdftotext 提取的 5993 行全文逐条验证已有页面，所有方法描述、实验数字（17.01%/18.44%/20× 加速）、数据集（LargeST×4 + PEMSD3-Stream + KnowAir）、OOD 协议（T-OOD: 第一年训练后续年测试；S-OOD: 移除 10% + 新增 30% 节点）与原文一致，无需修正。

**增强 source-stop.md**：新增「ST-OOD Evaluation Protocol」节，详述 T-OOD/S-OOD 评估协议和六数据集详情；修正 source_count: 1→0（source-summary 自引用不计入）。

**新建概念页**：
- [[spatio-temporal-ood-learning]] — ST-OOD 学习的系统概念页，定义 T-OOD/S-OOD 双轴、解释 STGNN 为何在 OOD 下失效、汇总六种解决路线（causal/centralized messaging/IB/continual/test-time/perturbation+DRO），以 [^src-stop] 和 [^src-cast] 为引用

**反向链接**：[[ood-generalization]] 添加 → [[spatio-temporal-ood-learning]] 链接；[[index]] 新增 spatio-temporal-ood-learning 条目。

**更新 frontmatter**：source-stop.md、stop.md、centralized-message-passing.md、context-aware-units.md、generalized-perturbation-unit.md、ood-generalization.md、distributionally-robust-optimization.md 全部更新 last_updated: 2026-07-23。

创建的页面：[[spatio-temporal-ood-learning]]
更新的页面：[[source-stop]], [[stop]], [[centralized-message-passing]], [[context-aware-units]], [[generalized-perturbation-unit]], [[ood-generalization]], [[distributionally-robust-optimization]], [[index]]

源文件：raw/stop-robust-spatio-temporal-centralized-interaction-ood-learning.pdf（本次新增）

## [2026-07-22] ingest | STBP — 补全缺口 + 交叉引用 + 新建衍生页面

STBP (Liu & Zhang, ICLR 2026) 论文已于早期 ingest（~2026-06-08）建立了 source-stbp.md（source-summary）、stbp.md（entity）、contextual-pattern-bank.md（technique）。本次补全：

**验证现有页面**：对照完整 PDF（含 appendix）逐条验证 source-stbp 和 stbp 的方法描述、实验数字、架构细节。全部一致，无需修正。更新 last_updated。

**新建 4 个衍生页面**（均以 [^src-stbp] 为引用）：
- [[dlga-dual-stream-linear-graph-attention]] — DLGA 技术页：线性注意力 + dual-stream 结构，O(N²)→O(N)
- [[frenet-frequency-domain-network]] — FreNet 技术页：FFT + learnable frequency embedding，抑制高噪提取低频稳定成分
- [[trafficstream]] — TrafficStream 实体页：首个 CSTF 框架，replay + parameter smoothing (IJCAI 2021)
- [[pecpm]] — PECPM 实体页：pattern-matching-based CSTF，无需历史数据 (KDD 2023)

**修复断裂链接**：contextual-pattern-bank、stbp、continual-spatio-temporal-forecasting 中原本指向 trafficstream/pecpm 的 [[wikilink]] 现均已解析。

**增强交叉引用**：stbp.md 添加 → DLGA、FreNet 链接；contextual-pattern-bank.md 添加 → DLGA 链接。

**更新页面**：[[source-stbp]], [[stbp]], [[contextual-pattern-bank]], [[continual-spatio-temporal-forecasting]], [[index]]

创建的页面：[[dlga-dual-stream-linear-graph-attention]], [[frenet-frequency-domain-network]], [[trafficstream]], [[pecpm]]
更新的页面：[[source-stbp]], [[stbp]], [[contextual-pattern-bank]], [[continual-spatio-temporal-forecasting]], [[index]]

源文件：raw/stbp-iclr2026.pdf (已存在，未修改)

## [2026-07-22] lint | STBP ingest 完整 Lint + confidence 修复

按 CLAUDE.md 检查清单全项检查本轮 STBP 相关改动（source-stbp/stbp/contextual-pattern-bank/dlga/frenet/trafficstream/pecpm/continual-spatio-temporal-forecasting）。

### 幻觉检查（全部通过）
- 对照 pdftotext 提取的 PDF 全文逐条验证：作者、会议、年份、代码 URL、全部 MAE 指标数字（12.31/15.77/23.64、21.44%/21.93%/2.35%）、few-shot（13.58/17.11）、数据集统计（PEMS 655→871 +33%, CA 480→1698 +254%, AIR 1087→1202 +10%）、DLGA Eq 8-9、FreNet Eq 6、gating Eq 5、展开公式，全部与原文一致。

### 发现
- **source-stbp.md**: confidence:high + source_count:1（实际无内联引用，应为 0）违规 → source_count: 1→0, confidence: high→medium
- **stbp.md**: confidence:high + source_count:1 违规 → confidence: high→medium
- **contextual-pattern-bank.md**: confidence:high + source_count:1 违规 → confidence: high→medium

### 验证通过
- 全部 7 个页面 frontmatter 齐全、type 合法
- 全部 [^src-stbp] 脚注定义存在指向 [[source-stbp]]
- 全部 [[wikilink]] 目标页面存在
- 4 个新页面均有 incoming links，无孤立页面
- 结构检查：无 superseded/disputed 违规

### 修改
- wiki/source-stbp.md — source_count: 1→0, confidence: high→medium
- wiki/stbp.md — confidence: high→medium
- wiki/contextual-pattern-bank.md — confidence: high→medium

## [2026-07-21] lint | ST-TTC ingest 完整 Lint + 幻觉检查 + 修复

对照 PDF (pdftotext) 逐条验证作者、方法名、数据集、指标数字。

### 严重（已修复）
- [x] source-st-ttc.md — source_count: 1→0 + confidence: medium→low（source-summary 不自引，仓库惯例）
- [x] source-st-ttc.md + st-ttc.md — METR-LA "RMSE drops from 7.43 to 7.21" 不精确：7.43 是 TTT-MAE 结果而非 GWNet 基线，已改为 "ST-TTC RMSE 7.21 vs TTT-MAE 7.43 (both on GWNet)"

### 警告（已修复）
- [x] continual-spatio-temporal-forecasting.md — 缺对 test-time-computing-st 和 st-ttc 的反向链接（test-time-computing-st 在对比表中将 CSTF 列为对照范式），已在正文和 Related Pages 补全；source_count: 3→4
- [x] spectral-domain-calibration.md — FreTS 提及无 wikilink → [[source-frets|FreTS]]

### 幻觉交叉验证通过
作者 (Wei Chen & Yuxuan Liang, HKUST-Guangzhou)、NeurIPS 2025 Spotlight、方法名 (SD-Calibrator + Flash Gradient Update)、6 backbone × 6 数据集、理论 (Parseval bound, controlled descent)、G=4, lr=1e-4, $2NG$ vs $2NM$、4.64× faster, 37.12% less GPU, 32.6% MAE reduction — 全部与 PDF 原文一致。

### 已验证
- st-ttc.md / test-time-computing-st.md / spectral-domain-calibration.md / flash-gradient-update.md — source_count:1, confidence:medium，合规
- label-autocorrelation.md — source_count:3, confidence:high，合规
- index.md 中 source/entity/concept/technique 条目齐全
- 全部 wikilink 存在，无断链
- 全部交叉引用双向（st-ttc ↔ test-time-computing-st ↔ label-autocorrelation ↔ continual-spatio-temporal-forecasting ↔ spectral-domain-calibration ↔ flash-gradient-update）

### 仍存风险
- source-st-ttc.md: source_count:0 + confidence:low，待被其他源引用后升级
- METR-LA GWNet 纯基线 RMSE 未在论文 Table 3 中给出，现有数字均以 TTT-MAE 为参照

更新的页面：[[source-st-ttc]], [[st-ttc]], [[spectral-domain-calibration]], [[continual-spatio-temporal-forecasting]]

## [2026-07-21] ingest | ST-SSDL: Self-Supervised Deviation Learning for Spatio-Temporal Forecasting (NeurIPS 2025)

Ingest ST-SSDL paper (Gao, Dong, Yong, Fukushima, Taura & Jiang; U Tokyo / Toyota; NeurIPS 2025; code: github.com/Jimmy-7664/ST-SSDL). Core innovations: (1) First self-supervised method explicitly modeling dynamic deviations between current inputs and historical patterns in spatio-temporal forecasting; (2) Historical anchors — weekly averaged patterns as context-aware reference for deviation quantification; (3) Learnable prototypes discretizing continuous latent space into structured regions, enabling deviation measurement via prototype-proxy distances; (4) Two self-supervised objectives: contrastive loss (triplet variant for prototype discriminability) and deviation loss enforcing relative distance consistency (D1>D2 ⇒ D̃1>D̃2); (5) GCRU encoder-decoder backbone with adaptive graph generation from prototype-enhanced representations. SOTA on 6 benchmarks (METRLA, PEMSBAY, PEMSD7(M), PEMS04/07/08); only 100K params on PEMS08.

创建的页面：[[source-st-ssdl]], [[st-ssdl]], [[ssdl]], [[relative-distance-consistency]]
更新的页面：[[spatiotemporal-deviation]], [[contrastive-learning]], [[index]]

源文件：raw/st-ssdl.pdf


## [2026-07-21] lint | ST-SSDL ingest 完整 Lint + 幻觉检查 + 修复

对照 PDF (pdftotext) 逐条验证作者、年份、方法名、架构、指标数字。

### 严重（已修复）
- [x] ssdl.md — 断链 [[historical-anchor]]（页面不存在），已移除

### 警告（已修复）
- [x] st-ssdl.md — "第二轻量模型 AGCRN"：论文正文自称 second-lightest 但完整 Table 7 中 STID(117K)/GRU(126K) 更轻，已修正为仅保留 66% 数字比较并注明不一致
- [x] source-st-ssdl.md — "对非周期性数据可能不适用"非论文原文明确声明，已标注为编辑性分析
- [x] relative-distance-consistency.md — "速度下降 40 km/h" 论文仅说 "D1≈40, D2≈20" 无物理单位，已修正为中性措辞
- [x] traffic-forecasting.md — 缺 ST-SSDL/SSDL 反向链接，已补 Self-Supervised Deviation Learning 小节 + [^src-st-ssdl]，source_count: 46→47

### 幻觉交叉验证通过
作者 (Haotian Gao, Zheng Dong, Jiawei Yong, Shintaro Fukushima, Kenjiro Taura, Renhe Jiang; U Tokyo / Toyota)、NeurIPS 2025、GCRU backbone、6 数据集 (METRLA/PEMSBAY/PEMSD7(M)/PEMS04/07/08)、M=20 prototypes d=64、100K params on PEMS08、对比损失 (triplet) + 偏差损失 (relative distance consistency)、未来方向 (hierarchical prototype structures)——全部与 PDF 原文一致。

### 已验证
- st-ssdl.md / ssdl.md / relative-distance-consistency.md — source_count:1, confidence:medium，合规
- spatiotemporal-deviation.md — source_count:2, confidence:high，合规
- contrastive-learning.md — source_count:4, confidence:medium，合规
- 全部新页面已在 index.md 对应类别登记
- 所有 wikilink（除已修 historical-anchor 外）均存在，无断链

### 仍存风险
- source-st-ssdl.md: source_count:0 + confidence:low（source-summary 无自引用，符合仓库惯例），待被其他源引用后升级
- 论文自身 Section 5.4 称 AGCRN 为 "second-lightest" 但内部 Table 7 矛盾（STID 117K/GRU 126K < AGCRN 150K），已在 wiki 标注
- 论文声称 Limitations 在 appendix 但 extracted text 未找到独立 Limitations section

更新的页面：[[st-ssdl]], [[source-st-ssdl]], [[ssdl]], [[relative-distance-consistency]], [[traffic-forecasting]]
## [2026-07-21] ingest | RiverMamba: A State Space Model for Global River Discharge and Flood Forecasting (NeurIPS 2025)

Ingest RiverMamba paper (Shams Eddin, Zhang, Kollet, Gall; University of Bonn & Research Centre Jülich; NeurIPS 2025). Core innovations: (1) First global 0.05° river discharge and flood forecasting DL model, using Mamba selective SSM for linear-complexity spatio-temporal modeling; (2) Space-filling curves (Sweep and Gilbert) for serializing sampled spatial points into 1D sequences; (3) Hindcast-Forecast layered architecture — 3 Hindcast layers encode historical reanalysis with temporal downsampling, 7 Forecast layers sequentially integrate ECMWF HRES meteorological forcing; (4) LOAN (Location-Aware Adaptive Normalization) for conditioning on static river attributes (catchment morphology from LISFLOOD); (5) Flood return period-weighted MSE loss to handle rare extreme events. Outperforms GloFAS physics-based model and LSTM baselines on both GloFAS reanalysis (R² 0.8728, F1 0.4589) and GRDC observations (R² 0.5057, F1 0.2427) across all lead times (1-7 days).

创建的页面：[[source-rivermamba]], [[rivermamba]], [[space-filling-curves]], [[location-aware-adaptive-normalization]], [[flood-forecasting]]
更新的页面：[[mamba]], [[deep-state-space-model]], [[index]]

源文件：raw/rivermamba-state-space-model-for-global-river-discharge-and-flood-forecasting.pdf

## [2026-07-21] lint | RiverMamba ingest 完整 Lint + 幻觉检查 + 修复

### 严重（已修复）
- [x] source-rivermamba.md — confidence:high + source_count:1 违规 → source_count: 1→0, confidence: high→low
- [x] rivermamba.md line 51 — GloFAS 性能数字（R² 0.8287/KGE 0.8837/F1 0.4248）无法在主论文 Table 1 验证（Table 1 整体平均: R² 0.8728/KGE 0.9125/F1 0.4589）。替换为 Table 1 可验证数字。同理 F1 0.0854(GloFAS)/0.1318(LSTM) 无法验证 → 替换为 LSTM Test F1 0.3582
- [x] source-rivermamba.md line 30 — Zigzag 曲线虽被研究但未用于最终模型 → 改为 Sweep 和 Gilbert
- [x] log.md line 3 — 同上 Zigzag + 数字修正

### 幻觉交叉验证
对照 PDF (pdftotext) 逐条验证：作者（4 人）/机构（Bonn & Jülich）/NeurIPS 2025/方法名（LOAN/Hindcast-Forecast/Mamba）/架构参数（192-dim, 3 Hindcast, 7 Forecast, T=4）/训练策略（洪水加权 MSE, ŵ=r, û=e^(α(L-l+1)), α=0.25）/GRDC 数字（R² 0.5057, KGE 0.6612, F1 0.2427）/消融实验结论/局限——除上述已修正项外全部与 PDF 原文一致。

### 已验证
- rivermamba.md / space-filling-curves.md / location-aware-adaptive-normalization.md / flood-forecasting.md — source_count:1, confidence:medium，合规
- mamba.md (source_count:3) / deep-state-space-model.md (source_count:2) — 引用计数准确
- 所有 wikilink（mamba-block-design, instance-normalization 等）均存在，无断链
- 全部新页面已在 index.md 对应类别登记

### 仍存风险
- source-rivermamba.md: source_count:0 + confidence:low，待被其他源引用后升级
- 替换后的数字为 Table 1 整体平均值而非 7-day lead time 特定值；原数字可能来自补充材料但无法通过主论文验证

更新的页面：[[source-rivermamba]], [[rivermamba]]
更新的文件：ingest-reports/rivermamba-neurips-2025.md

## [2026-07-16] ingest | RainPro-8: Efficient Deep Learning Model for Rainfall Probability over 8 Hours (ICLR 2026)

Ingest RainPro-8 paper (Rafael Pablos Sarabia et al., Aarhus University & Cordulus; ICLR 2026). Core innovations: (1) Ordinal Consistent Loss — conditional probability formulation enforcing monotonicity across precipitation intensity classes via Bayes chain rule; (2) Single-Pass Predictions — all 48 lead times in one forward pass (48× faster than lead-time conditioning); (3) Multi-source data fusion at heterogeneous resolutions (radar 4km/8km, satellite 8km, GFS 16km, topography 4km) via U-Net+MaxViT (36.7M params, 16% of MetNet-3). RainPro-8 achieves CRPS 0.061, CSI 0.279, FSS 0.537 in Europe, outperforming operational NWP by 65%. RainPro-2R (radar-only variant) achieves SOTA on SEVIR benchmark. Proposal includes comprehensive ablation, Integrated Gradients attribution, and MetNet-3* faithful reimplementation.

创建的页面：[[source-rainpro]], [[rainpro]], [[metnet]], [[ordinal-consistent-loss]]
更新的页面：[[precipitation-nowcasting]], [[index]]

源文件：raw/rainpro-8-rainfall-probability-iclr-2026.pdf

## [2026-07-21] lint | RainPro ingest 完整 Lint + 幻觉检查 + 修复

### 严重（已修复）
- [x] rainpro.md — 训练时间幻觉："约 13.6 小时" → "约 13 小时"（PDF 原文 "approximately 13 hours"）

### 警告（已修复）
- [x] ordinal-consistent-loss.md — Fernandes & Cardoso (2018) 句末缺 [^src-rainpro]

### 幻觉交叉验证通过
对照 PDF (pdftotext) 逐条验证：作者/机构/年份/CRPS 0.06096/CSI 0.279/FSS 0.537/36.7M/EUMETSAT 11 通道/GFS 122/Copernicus DEM/H100 ~13h/α=10/Ordinal Consistent Loss/Fernandes & Cardoso/SEVIR DiffCast 13×/IG 归因/MetNet-3*/65%——除 13.6h→13h 笔误外全部一致，无捏造。

### 仍存风险
- 无。单源 ingest，所有新建页面 source_count≤1，符合策略。

更新的页面：[[rainpro]], [[ordinal-consistent-loss]]
更新的文件：ingest-reports/rainpro-8-iclr-2026.md


## [2026-07-21] lint | QDF ingest 深度 Lint + 幻觉检查 + 修复

### 严重（已修复）
- [x] source-qdf.md — 自引用循环（6 处 `[^src-qdf]` + 脚注定义）。Source-summary 不应自引用（前例：ProbTS lint）。移除全部自引用，source_count: 1→0，confidence: medium→low

### 警告（已修复）
- [x] joint-distribution-wasserstein-alignment.md — confidence:high + source_count:1 违规 → confidence: medium

### 信息（已修复）
- [x] qdf.md — "Same author line as FreDF and DistDF" 不够准确（共享 4/10 作者）→ "Overlapping author group with"

### 幻觉交叉验证通过
对照 PDF (pdftotext) 逐条验证：作者（10 人）/机构（Xiaohongshu/PKU/Purdue/SUFE/ZJU/Squirrel AI）/arXiv:2511.00053/方法名/ECL 61.4% 偏相关/PEMS08 MSE 0.120 vs TQNet 0.139/<2ms at T=720/MAML 系列对比/Cholesky+softplus/收敛条件 ‖Σ‖_F<1e-4/K-fold 时序划分/hypernetwork 扩展方向——全部与 PDF 原文一致，无捏造。

### 仍存风险
- source-qdf.md: source_count:0 + confidence:low，待被其他源引用后升级

更新的页面：[[source-qdf]], [[qdf]], [[joint-distribution-wasserstein-alignment]]
更新的文件：ingest-reports/qdf-why.md


## [2026-07-16] ingest | ProbTS: 补充 raw PDF 副本与交叉验证（补充 ingest）

ProbTS 论文初始已于 2026-07-13 ingest。本次：将 kebab-case 命名 PDF 副本 `raw/probts-benchmarking-point-and-distributional-forecasting.pdf` 加入 raw/（已有 `raw/2310.07446.pdf` 保留不动）。交叉验证 source-summary 五项主要发现与论文 §4.1–§4.2 全部一致。

更新的页面：[[source-probts]]（补充 raw 路径 + last_updated），[[probts]]（last_updated）
更新的文件：ingest-reports/2026-07-16-probts-supplement.md
源文件：raw/probts-benchmarking-point-and-distributional-forecasting.pdf（新增）


## [2026-07-16] lint | ProbTS ingest 完整 Lint + 幻觉检查 + 修复

### 严重（已修复）
- [x] source-probts.md — 15 处 `[^src-probts]` 自引用 + 脚注定义形成循环引用（source-summary 不应自引用，仓库惯例已多次应用）。移除全部自引用，`source_count: 1→0`，`confidence: medium→low`
- [x] source-probts.md — `[[generative-style-decoder|NAR]]` 指向 Informer 专用 NAR 技术页 → 改为 `[[ar-vs-nar-decoding|NAR]]`（ProbTS 讨论的是通用 AR/NAR 解码，非 Informer Generative Style Decoder）

### 幻觉交叉验证通过
对照 PDF (pdftotext) 逐条验证：作者（6 人）/机构（HKUST(GZ)/MSRA/Tsinghua）/NeurIPS 2024 D&B/arXiv:2310.07446v5、方法轴（AR/NAR 公式、分布头三类、RevIN vs mean scaling）、数据特征公式（FT/FS/非高斯性 JS、STL 分解、短窗口 30/长窗口 336）、100 采样（附录 B.2 CRPS 节）、五项主要发现与 §4.1–§4.2 对照——全部与 PDF 原文一致。

### 已验证
- probts.md — source_count:1 confidence:medium（合规，entity 页单源）；所有 wikilink 均存在
- ar-vs-nar-decoding.md / non-gaussianity.md — source_count 与 confidence 合规；索引已登记
- 全部新页面已在 index.md 对应类别登记

### 仍存风险
- source-probts.md 移除自引用后 source_count:0 + confidence:low — source-summary 无交叉来源验证，待该论文被其他源引用后再升级 confidence

更新的页面：[[source-probts]]
更新的文件：ingest-reports/2026-07-16-probts-supplement.md
## [2026-07-16] lint | PN-Train ingest 完整 Lint + 幻觉检查 + 修复

### 严重（已修复）
- [x] source-pn-train.md — 数据集归属错误：32.39→32.25/8.21%→8.18% 实际来自 GBAP Table 4，非 Metro-Traffic。已修正为 Metro-Traffic (443.23→430.40, 6.62%→6.40%) + GBAP (32.39→32.25, 8.21%→8.18%)
- [x] source-pn-train.md — confidence:high 但 source_count:1 违规 → confidence:medium, source_count:0
- [x] pattern-neuron.md — 捏造三种神经元类型名称（Holiday-Specific/General/Non-Holiday），论文从未命名。已替换为论文准确描述

### 警告（已修复）
- [x] pattern-neuron.md — 断链 [[neuron-interpretability]] → 页面不存在，已移除

### 幻觉交叉验证通过
作者/机构/会议/方法名/超参数/数据集/指标/消融结论 — 全部与 PDF 原文一致

### 仍存风险
- pn-train.md: PND 归因公式简化为 Attr_p = |L(x) − L(x + ε)|，论文实际使用激活范数和（Eq 2），属于合理简化

更新的页面：[[source-pn-train]], [[pattern-neuron]]
更新的文件：ingest-reports/2026-07-16-pn-train.md


## [2026-07-16] lint | PN-Train ingest 完整 Lint + 幻觉检查 + 修复

### 严重（已修复）
- [x] source-pn-train.md — 数据集归属错误：32.39→32.25/8.21%→8.18% 实际来自 GBAP Table 4，非 Metro-Traffic。已修正为 Metro-Traffic (443.23→430.40, 6.62%→6.40%) + GBAP (32.39→32.25, 8.21%→8.18%)
- [x] source-pn-train.md — confidence:high 但 source_count:1 违规 → confidence:medium, source_count:0
- [x] pattern-neuron.md — 捏造三种神经元类型名称（Holiday-Specific/General/Non-Holiday），论文从未命名。已替换为论文准确描述

### 警告（已修复）
- [x] pattern-neuron.md — 断链 [[neuron-interpretability]] → 页面不存在，已移除

### 幻觉交叉验证通过
作者/机构/会议/方法名/超参数/数据集/指标/消融结论 — 全部与 PDF 原文一致

### 仍存风险
- pn-train.md: PND 归因公式简化为 Attr_p = |L(x) − L(x + ε)|，论文实际使用激活范数和（Eq 2），属于合理简化

更新的页面：[[source-pn-train]], [[pattern-neuron]]
更新的文件：ingest-reports/2026-07-16-pn-train.md


## [2026-07-16] ingest | PN-Train: Investigating Pattern Neurons in Urban Time Series Forecasting (ICLR 2025)

Ingest PN-Train paper (ICLR 2025). PN-Train is the first work to confirm and leverage pattern neurons in Urban Time Series Models (UTSMs). Core innovations: (1) PND (Pattern Neuron Detector) — fine-grained perturbation-based detector evaluating neuron importance at every linear layer; (2) PNO (Pattern Neuron Optimizer) — fine-tunes only detected pattern neurons (<10% params). Uses STAEformer as backbone UTSM, outperforms 9 baselines on Metro-Traffic, Pedestrian, and GBAP. Key findings: pattern neurons concentrate in attention query/key components, hierarchical distribution (shallow→general, middle→refined), perturbation-based detection outperforms gradient-based.

创建的页面：[[source-pn-train]], [[pn-train]], [[pattern-neuron]]
更新的页面：[[staeformer]], [[testam]], [[traffic-forecasting]], [[index]], [[log]]

源文件：raw/pn-train-pattern-neurons-urban-tsf-iclr2025.pdf

## [2025-07-14] ingest | PIPE: Physics-Informed Position Encoding for Typhoon Forecasting (NeurIPS 2025)

Ingest PIPE paper (Li et al., HKUST CSE & ENVR; NeurIPS 2025). PIPE proposes physics-informed positional encoding for aligning satellite images and time series in VLM-based typhoon forecasting. Core innovations: (1) physics-informed positional indexing — mapping physical metadata (day-of-year, hour, latitude, longitude) to positional IDs with negative-value mapping; (2) variant-frequency positional encoding — per-physical-variable sinusoidal wavelengths. Based on Qwen-2.5-VL, achieves SOTA on Digital Typhoon with 12% intensity MAE improvement. Represents a novel third PINN paradigm: encoding-informed.

创建的页面：[[source-pipe]], [[pipe]], [[physics-informed-position-encoding]], [[variant-frequency-positional-encoding]], [[digital-typhoon-dataset]]
更新的页面：[[multimodal-time-series-forecasting]], [[rope]], [[physics-informed-neural-network]], [[index]], [[log]]


## [2026-07-14] lint | PIPE ingest 相关页面

### 严重
- digital-typhoon-dataset.md: confidence:high 但 source_count:1 → 改为 medium
- variant-frequency-positional-encoding.md: "贡献了约 2%-4%" → 实际 ~6%（对照 PDF Table 2: 1.639→1.545）
- source-pipe.md: 训练时间范围 "2.1-3.7h" 遗漏 32B LoRA 0.7h → "0.7-3.7h"
- multimodal-time-series-forecasting.md, rope.md, physics-informed-neural-network.md: last_updated 年份 2025 应为 2026 的 typo

### 警告
- source-pipe.md, pipe.md, multimodal-time-series-forecasting.md: "12% 比此前最优方法" → 补全为"比此前最优的无视觉方法（TiDE）"
- physics-informed-position-encoding.md: 补上缺失的 [[digital-typhoon-dataset]] wikilink
## [2026-07-21] ingest | OmniField: Conditioned Neural Fields for Robust Multimodal Spatiotemporal Learning (ICLR 2026)

Ingest OmniField paper (Valencia et al., UCLA/Columbia/BNL; ICLR 2026, arXiv:2511.02205). OmniField proposes a continuity-aware multimodal conditioned neural field (CNF) for robust spatiotemporal learning from sparse, irregular, noisy scientific observations. Core innovations: (1) Gaussian Fourier Features + sinusoidal initialization for high-frequency learning; (2) Multimodal Crosstalk (MCT) block with global feature z for cross-modal information exchange; (3) Iterative Cross-Modal Refinement (ICMR) that progressively aligns heterogeneous modal signals; (4) Fleximodal Fusion with presence masks for arbitrary input modality subsets. Unifies reconstruction, interpolation, forecasting, and cross-modal prediction without gridding. Consistently outperforms 8 baselines (22.4% avg error reduction) and remains near-clean under heavy sensor noise. Evaluated on ClimSim-THW, EPA-AQS, CIFAR-10, RainNet.

创建的页面：[[source-omnifield]], [[omnifield]], [[multimodal-crosstalk]], [[iterative-cross-modal-refinement]], [[fleximodal-fusion]]
更新的页面：[[index]]

源文件：raw/omnifield-conditioned-neural-fields-iclr2026.pdf

## [2026-07-21] ingest | OmniCast: A Masked Latent Diffusion Model for Weather Forecasting Across Time Scales (NeurIPS 2025)

Ingest OmniCast paper (Nguyen et al., UCLA/UCI/Argonne/AI2; NeurIPS 2025). OmniCast proposes a two-stage masked latent diffusion model for probabilistic weather forecasting unifying medium-range and S2S timescales. Core innovations: (1) continuous VAE latent space (not VQ-VAE) for weather data with ~100:1 compression, (2) masked generative transformer with per-token diffusion MLP head for direct sequence modeling, (3) joint space-time iterative decoding avoiding autoregressive error accumulation, (4) auxiliary weighted MSE on first 10 frames. On ChaosBench, SOTA at S2S across deterministic, physics-based, and probabilistic metrics; on WeatherBench2, competitive with GenCast/IFS-ENS while 10–20× faster. Generates stable rollouts up to 100 years.

创建的页面：[[source-omnicast]], [[omnicast]], [[masked-generative-modeling]]
更新的页面：[[subseasonal-to-seasonal-forecasting]], [[latent-diffusion-models]], [[source-climax]], [[index]]

源文件：raw/omnicast-masked-latent-diffusion-weather-forecasting.pdf


## [2026-07-21] lint | OmniCast ingest Lint + 幻觉检查 + 修复

### 严重（已修复）
- [x] omnicast.md — 幻觉："6层MLP"→"轻量MLP"（论文从未指定去噪 MLP 层数），已修正
- [x] latent-diffusion-models.md — 数据错误：~3939:1→~3938:1，与论文原文 ≈3938 不一致，已修正
- [x] masked-generative-modeling.md — 数据错误：~3939:1→~3938:1，同上，已修正
- [x] omnicast.md — 断链修复 5 处：[[climax]]→[[source-climax|ClimaX]]（无实体页）、[[stormer]]→Stormer（无页面）、[[gencast]]→GenCast（无页面）、[[neuralgcm]]→NeuralGCM（无页面）、[[chaosbench]]→ChaosBench（无页面）

### 警告（已修复）
- [x] masked-generative-modeling.md — confidence: medium→low，source_count=1 但跨 MaskGIT/MAGE/MAR 多模型的概括性论述缺乏多重来源

### 幻觉交叉验证
对照 PDF(pdftotext) 逐项核实：作者(Nguyen et al., UCLA/UCI/Argonne/AI2)、会议(NeurIPS 2025)、69变量、13气压层、50–100% 掩码(γ~U[0.5,1.0])、τ=1.3(S2S)/1.0(中期)、44帧@24h间隔、32×A100×4天训练、T850/Z500/Q700 评估变量、SDIV/SRES 物理指标、100年 stable rollout、29s(A100)vs 480s(TPUv5) — 均与 PDF 原文一致

### 仍存风险
- [ ] masked-generative-modeling.md — 关于 MaskGIT(CVPR 2022)、MAGE(CVPR 2023) 的起源论断无独立 raw/ 来源支持，后续 ingest 相关论文时应补引用
- [ ] omnicast.md / source-omnicast.md — D=1024 潜空间下实际压缩比约 17:1(69×128×256→1024×8×16)，wiki 中 ~100:1 源自论文 Section 3.3 示例(D=16)，非实际实现，可加注但不算错误

## [2026-07-21] ingest | New Bounds on Diffsequences (Clifton, arXiv:2110.10760, 2022)

Ingest Ramsey 理论论文 New Bounds on Diffsequences。核心贡献：对 D={2ⁱ} 给出指数下界 Δ(D,k) ≥ 2^√(2k)，验证 CCLS 猜想；证明阶乘集合非 2-accessible；完整分类乘积集合 D_{aₙ} 的 2-accessibility（当且仅当 {aₙ} 含任意长连续 2 的串）。技术：Thue-Morse 染色族、Beatty 序列染色、嵌套区间构造。

创建的页面：[[source-new-bounds-on-diffsequences]], [[diffsequence]], [[ramsey-theory]]
更新的页面：[[index]]

源文件：raw/2110.10760.pdf（已存在，不可变）

## [2026-07-21] lint | New Bounds on Diffsequences ingest Lint + 幻觉检查 + 修复

对照 PDF (pdftotext) 逐条验证作者、年份、方法名、指标数字。全部通过，无捏造/错引。

### 发现
- source-new-bounds-on-diffsequences.md: source-summary 自引用 [^src-*] 循环引用 → source_count: 1→0
- diffsequence.md: Fibonacci/素数 已知结果行缺引用 → 补 [^src-new-bounds-on-diffsequences]
- diffsequence.md: Ramsey 理论缺 wikilink → [[ramsey-theory|Ramsey 理论]]
- ramsey-theory.md: 算术级数 modulo m 等变体行缺引用 → 补 [^src-new-bounds-on-diffsequences]
- ramsey-theory.md: 稀疏集合分类行缺引用 → 补 [^src-new-bounds-on-diffsequences]
- ramsey-theory.md: Diffsequence 行缺 wikilink → [[diffsequence|Diffsequence]]
- source-new-bounds-on-diffsequences.md: 缺交叉 wikilink → 补 [[ramsey-theory]]、[[diffsequence]]

### 修复
- source_count fix ×1; 引用补全 ×4; wikilink 补全 ×4; last_updated 刷新 (today)

### 已验证通过（幻觉检查）
- 作者 Alexander Clifton / IBS Daejeon、arXiv:2110.10760v4 [math.CO], Dec 2022 ✓
- Thm 1.1 指数下界公式与 CCLS 猜想引用 ✓
- Prop 1.2 Beatty α 染色避免长度 ≥4 ✓
- Thm 1.3 乘积集合分类条件 ✓
- 方法：Thue-Morse 染色族 P_t / P_{t,u}、嵌套区间构造 ✓
- 局限性：Θ(√k) vs Θ(k) gap、Conjecture 5.1、开放问题 ✓

### 仍存风险
- ramsey-theory.md Frank Ramsey (1930) 为常识性陈述，非 Clifton 论文直接内容
- diffsequence/ramsey-theory 全新数学领域，仅 1 篇 source，待后续充实

更新的页面：[[source-new-bounds-on-diffsequences]], [[diffsequence]], [[ramsey-theory]], [[index]]

## [2026-07-21] lint | NBEATSx ingest Lint + 幻觉检查 + 修复

对照 PDF (pdftotext) 逐条验证作者、年份、方法名、数值指标。全部通过，无捏造/错引。

### 发现
- wiki/source-nbeatsx.md: confidence: high + source_count: 1 → confidence: medium
- wiki/nbeatsx.md: confidence: high + source_count: 1 → confidence: medium

### 修复
- confidence fix ×2; last_updated refresh ×2

更新的页面：[[source-nbeatsx]], [[nbeatsx]]

## [2026-07-20] ingest | Moirai-MoE: Empowering Time Series Foundation Models with Sparse Mixture of Experts (ICML 2025)

Ingest Moirai-MoE paper (Liu, Liu, Woo, Aksu, Liang, Zimmermann, Liu, Li, Savarese, Xiong, Sahoo; Salesforce AI Research / NUS / HKUST-GZ; ICML 2025, PMLR 267)。Moirai-MoE 是首个将 Sparse Mixture of Experts 引入时间序列基础模型预训练的框架，核心创新：(1) 移除 Moirai 的频率级投影层，在 Transformer 内部使用 MoE（32 experts, Top-2 activation）实现数据驱动的 token 级专业化；(2) 提出簇基门控函数——从预训练 dense 模型提取 token 嵌入 k-means 聚类中心引导 expert 分配；(3) 采用 next-token prediction 预训练目标替代 masked filling。39 数据集（29 in-distribution + 10 zero-shot）全面 SOTA，Moirai-MoE-S 以 11M 激活参数超越 Moirai-S 17%，以 65× 更少激活参数优于 Chronos-L。模型分析首次揭示时间序列 MoE 的 inner workings：频率不变表示、渐进式去噪（浅层多 expert→深层集中）、与 LLM MoE 相反的浅-深行为模式。

创建的页面：[[source-moirai-moe]], [[moirai-moe]], [[token-level-specialization]], [[cluster-based-gating]]
更新的页面：[[mixture-of-experts]], [[timesfm]], [[chronos]], [[index]]

源文件：raw/moirai-moe-empowering-time-series-foundation-models-with-sparse-mixture-of-experts-icml2025.pdf（不可变）


## [2026-07-21] lint | Moirai-MoE ingest 幻觉修正

### 严重（已修复）
- [x] wiki/chronos.md — Chronos-S MAE 误写为 0.71（实际 ~0.77，系 Chronos-B 数值）。修正为 ~0.77 并补 Chronos-B (~0.71)
- [x] wiki/timesfm.md — "Moirai-MoE-S 在 CRPS 上全面优于 TimesFM" 与 Table 2 矛盾（MMoE-S 在 6/10 数据集 CRPS 不如 TimesFM，聚合 Avg 也不如）。修正为 MMoE-B 与 TimesFM 持平的准确描述
- [x] wiki/moirai-moe.md — `[[moirai-moe|Moirai]]` 自链接（无 wiki/moirai.md），改为纯文本 Moirai

### 信息（已知未修）
- [i] wiki/source-moirai-moe.md — source_count: 0（source-summary 未自引 body 内 [^src-*]，参数正确但非标准实践）
- [i] Moirai (Woo et al., 2024) 无独立 entity 页面，多处引用需 plain text



## [2026-07-20] lint | Module Embedding Theorem via Towers of Algebras ingest Lint + hallucination check + fix

对照 PDF (pdftotext) 逐条验证作者、年份、方法名与定理陈述——全部通过，无捏造/错引。

### 发现
- wiki/source-module-embedding-theorem-towers-algebras.md — confidence: high but source_count: 1, violation. Changed to medium.
- wiki/subfactor-planar-algebra.md — module embedding theorem section missing inline citation and cross-link to module-embedding-theorem-subfactor. Fixed.
- wiki/index.md — duplicate mcgvae entry (pre-existing). Removed.

### 修复
- confidence fix x1; cross-link added x1; citation added x1; index dedup x1
- last_updated refreshed x3

更新的页面：[[source-module-embedding-theorem-towers-algebras]], [[subfactor-planar-algebra]], [[module-embedding-theorem-subfactor]], [[index]]
## [2026-07-16] ingest | Module Embedding Theorem via Towers of Algebras (Coles, Huston, Penneys, Srinivas; arXiv 2018)

Ingest pure mathematics paper in operator algebras/subfactor theory. The paper generalizes the Jones-Penneys (2011) embedding theorem using Markov towers of algebras, showing a finite depth subfactor planar algebra embeds in the bipartite graph planar algebra of the fusion graph of any of its cyclic modules. First paper in this domain ingested into the wiki.
创建的页面：[[source-module-embedding-theorem-towers-algebras]], [[subfactor-planar-algebra]], [[module-embedding-theorem-subfactor]]
更新的页面：[[index]]

## [2026-07-16] ingest | MiniTraffic: Mini-sized Contrastive Learning Pre-trained Models for Fine-grained Traffic Task (ICML 2026)

Ingest MiniTraffic paper (Li, Yang, Fei, Cui, Ma, Zhang; Fudan / CUHK / Alibaba / Guangzhou University, ICML 2026). MiniTraffic is the first lightweight (~119K params) pre-trained model specifically designed for fine-grained traffic prediction — unifying road-level and lane-level forecasting. Core innovations: (1) Frequency Domain Stability Augmentation (FDA) — bounded spectral perturbations simulating lane-level variability from road data; (2) Contrastive Clustering Graph Partitioning — InfoNCE-based patch similarity learning + k-NN sparse graph construction, reducing attention from O(N²) to O(k·N); (3) Granularity-Aware Fine-Tuning — road-level Extension+Pooling vs lane-level FDA retention.

创建的页面：[[source-minitraffic]], [[minitraffic]], [[frequency-domain-stability-augmentation]], [[fine-grained-traffic-prediction]], [[mcgvae]]
更新的页面：[[gpt-st]], [[traffic-forecasting]], [[contrastive-learning]], [[index]], [[log]]

## [2026-07-19] lint | MiniTraffic ingest Lint + 幻觉检查 + 修复

对照 PDF (pdftotext) 逐条验证作者、方法名、数字指标。

### 发现
- source-minitraffic.md: `confidence: high` + `source_count: 1` → `confidence: medium`
- minitraffic.md: `confidence: high` + `source_count: 1` → `confidence: medium`
- gpt-st.md: `source_count: 3` → `2`（仅 2 个脚注定义）
- mcgvae.md: 「三个互联通道」→「多通道集成架构」（原文仅称 ensemble architecture，通道数未明确）
- mcgvae.md: 缺 fine-grained-traffic-prediction 回链 → 新增 ## 相关 节

### 已验证（幻觉检查）
- 作者列表（Li, Yang, Fei, Cui, Ma, Zhang；Fudan/CUHK/Alibaba/广州大学）✓
- ICML 2026, PMLR 306 ✓
- ~119K 参数量（Appendix C Figure 8 确认 119k，intro 称 ~100k）✓
- McgVAE ~544K, GPT-ST ~1,126K 参数量（Appendix C Figure 8）✓
- PeMS-Lane h=6: McgVAE 4.89 → MiniTraffic 3.94（−19.4%）✓
- HuaNan-Lane h=6: McgVAE 5.72 → MiniTraffic 4.11（−28.1%）✓
- PeMS-Road h=6: GPT-ST 3.72 → MiniTraffic 3.12（−16.1%）✓
- MAE 降幅 7-24%（PeMS-Lane）、24-39%（HuaNan-Lane）✓
- 推理延迟降 40%+、FLOPs 降约 85%（Appendix B.1）✓
- CC 移除→参数 119K→820K ✓
- FlashST 为 ICML 2024 ✓
- 代码仓 github.com/ShuhaoLii/Mini-Traffic ✓

### 仍存风险
- fine-grained-traffic-prediction.md: 「METR-LA 650 万观测点」未在 MiniTraffic 论文正文确认（附件 H/I 未完整提取），但为数据集已知事实
- mcgvae.md 架构细节（多通道分工）部分超出 MiniTraffic 论文描述范围，属合理推断

## [2026-07-19] lint | MAGE ingest 完整 Lint + 幻觉检查 + 修复

对照 PDF (pdftotext) 逐条验证作者、方法名、数字指标。

### 发现
- source-mage.md: `confidence: high` + `source_count: 0` → `confidence: medium`
- mage.md: `confidence: high` + `source_count: 1` → `confidence: medium`
- bigst.md: `source_count: 1` → `2`（新增 src-mage 未更新计数）
- graphsparsenet.md: `source_count: 1` → `2`（同上）
- 4 对摄入报告声明的交叉链接未实际建立 → 已补全双向链接
- ingest-reports/mage-2026-07-19.md: header typo "mages" → "mage"

### 已验证（幻觉检查）
- 作者列表（Jiaming Ma, Binwu Wang et al., USTC, 8 人）✓
- NeurIPS 2025 ✓
- 去 ReLU → kernel 近似（Φ/Ψ 指数激活）✓
- O(N·d·dG) 复杂度 ✓
- Rank(A) ≤ dG ≪ N ✓
- KG=16, K=4, d=128, dG=32, L=3 ✓
- 17 数据集 / 14 基线 / 94%(48/51) SOTA ✓
- 118–960× faster than D²STGNN, 4.7× vs PatchSTG, 1.72× memory ✓
- 16:0 Linear:Full Pareto-optimal ✓
- 负载均衡 6.25%(1/16), μ=10⁻³ ✓

### 备注
- PDF 摘要称 17 数据集、Setup 称 18 数据集 — 论文自身不一致，wiki 从摘要

## [2026-07-19] ingest | MAGE: Less but More — Linear Adaptive Graph Learning

创建的页面：[[source-mage]], [[mage]], [[edge-noise-amplification]], [[linear-adaptive-graph-learning]], [[sparse-balanced-mixture-of-experts-st]]
更新的页面：[[source-gwnet]], [[bigst]], [[graphsparsenet]], [[mixture-of-experts]], [[low-dimensional-graph-adjacency]]

### 摘要
- MAGE (NeurIPS 2025, USTC): kernel-based 线性自适应图学习 + sparse-balanced MoE 克服低秩瓶颈
- 核心理论贡献：ReLU 边噪声放大、低秩瓶颈、单步卷积等价多步卷积
- 17 数据集 / 14 基线 / 94% 指标 SOTA；比 D²STGNN 快 118-960×
- 与现有页面交叉引用：GWNet（ReLU 争议）、BigST/GSNet（线性竞争者）、MoE（图层面应用）、低维图邻接（低秩瓶颈）

## [2026-07-16] lint | Lightweight Mixed Graph Unrolling ingest 完整 Lint + 幻觉修复

对照 PDF (pdftotext) 逐条验证作者、年份、方法名、指标数字。

### 发现
- source-lightweight-mixed-graph-unrolling.md: `confidence: high` + `source_count: 1` → `source_count: 0`, `confidence: medium`
- source-lightweight-mixed-graph-unrolling.md: 论文声称 7.2% 但 38/1404≈2.7%，已加注
- graph-learning-as-self-attention.md: 7.2% vs 2.7% 不一致，已加注；缺 [[algorithm-unrolling]] 反向链接
- algorithm-unrolling.md §5: 新条目缺四个概念/技术页面的 wikilink → 已补
- traffic-forecasting.md: 重复 `last_updated` → 已去重；`source_count: 45` → 44

### 已验证（幻觉检查）
- 作者、机构、ICML 2026、Code URL ✓
- DGLR/DGTV 定义和公式 ✓
- Theorem 3.1（DAG DGLR → undirected line GLR）✓
- 5 ADMM blocks × 25 layers, K=6, H=4, 38K ✓
- PEMS03 (358n/547e), METR-LA (207n/1315e) ✓
- 推理 FLOPs 0.087 vs PDFormer 1.771 (4.9%) ✓
- 训练设置 Adam LR 5e-4, Huber δ=1, 70 epochs, 6:2:2 split ✓

### 修改页面
- [[source-lightweight-mixed-graph-unrolling]], [[graph-learning-as-self-attention]], [[algorithm-unrolling]], [[traffic-forecasting]], ingest-reports/2026-07-16-lightweight-mixed-graph-unrolling.md

### 仍存风险
- 论文自身 7.2% vs 38/1404=2.7% 数值矛盾
- algorithm-unrolling `confidence: high` + `source_count: 2` 为阈值边界


## [2026-07-16] ingest | Lightweight and Interpretable Transformer via Mixed Graph Algorithm Unrolling for Traffic Forecast

Ingest Qi et al. (Tsinghua/York, ICML 2026) 混合图算法展开交通预测论文。该文将 ADMM 优化算法展开为轻量级类 Transformer 网络：无向图 $G^u$ 建模空间相关性，有向图 $G^d$ 建模时间顺序关系，设计 DGLR（$\ell_2$）和 DGTV（$\ell_1$）两个有向图正则项，图学习模块数学等价于自注意力。38K 参数达到 PDFormer (1,404K) 的可比性能，推理计算量仅 PDFormer 的 4.9%。

创建的页面：[[source-lightweight-mixed-graph-unrolling]], [[mixed-graph-spatiotemporal-modeling]], [[directed-graph-laplacian-regularizer]], [[directed-graph-total-variation]], [[graph-learning-as-self-attention]]
更新的页面：[[algorithm-unrolling]], [[traffic-forecasting]], [[index]]

源文件：raw/lightweight-mixed-graph-unrolling-traffic-forecast.pdf（不可变）

## [2026-07-18] ingest | GMF: Geometry-based Schrödinger Bridges for Trustworthy Multimodal Fusion

Ingest GMF 论文（Geometry-based Schrödinger Bridges for Trustworthy Multimodal Fusion），该文提出使用潜在空间传输几何（DSB/Rectified Flow）进行多模态融合可靠性评估的框架，打破统计方法中依赖分类器置信度的循环依赖。

核心贡献：(1) 模态内/模态间传输代价估计（Rectified Flow 速度网络）；(2) 熵正则化 Gibbs 分布融合权重（Theorem 4.4）；(3) 几何屏障原理（Theorem 4.5）——语义冲突下跨模态传输代价 $\geq (\delta-2\epsilon)^2$，指数抑制冲突模态；(4) 梯度分离训练。NYU Depth V2/UPMC Food-101/MVSA-Single/PneumoniaMNIST 四基准全面验证，语义冲突 Safe Rejection Rate 76.8%（vs 最佳基线 35.2%）。

创建的页面：[[source-gmf]], [[gmf]], [[circular-dependency-in-multimodal-fusion]], [[geometric-barrier-principle]], [[transport-based-reliability-assessment]]
更新的页面：[[schrodinger-bridge]], [[building-schrodinger-bridges]], [[rectified-flow]], [[index]], [[log]]

源文件：raw/gmf-geometry-based-schrodinger-bridges-multimodal-fusion.pdf（不可变）


## [2026-07-18] lint | FreDF ingest 完整 Lint + 幻觉修复

对照论文 PDF (pdftotext) 逐条验证作者、年份、方法名、指标数字。

### 发现
- **source-fredf.md 自引用脚注**：`[^src-fredf]: [[source-fredf]]` 循环引用 → 移除全部自引用，`source_count: 1→0`
- **source-fredf.md Limitations 错引**：DistDF/QDF 批评以 `[^src-fredf]` 引用，FreDF 论文早于两者无法包含 → 移除错引，保留为编辑性交叉引用
- **fredf.md confidence:high + source_count:1** 违规 → 修正 Relation to Later Work 中 DistDF/QDF 批评的引用为各自 source-summary，`source_count: 1→3`, confidence:high 保留
- **fredf.md Relation to Later Work 错引**：DistDF/QDF 论断以 `[^src-fredf]` 引用 → 分别改为 `[^src-distdf]`/`[^src-qdf]`
- **frequency-enhanced-direct-forecast.md confidence:high + source_count:1** 违规 → Limitations 中 DistDF 批评改为 `[^src-distdf]`，`source_count: 1→2`
- **frequency-enhanced-direct-forecast.md Limitations 错引**：同上
- **broken wikilinks `[[frets]]`**：fredf.md 和 frequency-enhanced-direct-forecast.md 中 `[[frets]]` → `[[source-frets]]`（无 entity 页 `wiki/frets.md`）
- **缺失反向链接**：itransformer/fedformer/autoformer/frequency-enhanced-block 不链接回 fredf（警告级）

### 已验证通过（幻觉检查）
- 作者 Wang/Pan/Chen/Yang/Zhang/Yang/Liu/Li/Tao、机构 ZJU/CSU/NTU/SJTU/PKU、arXiv:2402.02399 (Feb 2024) ✓
- Theorem 3.1（条件独立假设）、DML 37.5%/3.6% 阈值、Weather T=192 ✓
- 方法：L^(feq) 复数模长和（非平方）、L_α 混合、α≈0.8–1.0 最优 ✓
- 指标：ETTm1 MSE 0.392 vs 0.415、M4 SMAPE 12.112/MASE 1.648/OWA 0.877、30% 数据匹配全量 ✓
- 泛化：iTransformer/DLinear/Autoformer/Transformer/FreTS backbone、1D-T/1D-D/2D FFT、Fourier/Legendre/Chebyshev/Laguerre bases ✓
- 相位特别关键、消融（纯频域已帮助、时频联合边际提升）✓
- 局限：固定 Fourier bases 不能适应数据几何、PCA 建议、标签结构扩展至 3D/Speech/Images ✓

### 修改
- wiki/source-fredf.md — 移除自引用 [^src-fredf] 和脚注定义，source_count: 1→0, confidence: high→medium
- wiki/fredf.md — 修正 DistDF/QDF 引用，source_count: 1→3；broken [[frets]]→[[source-frets]]
- wiki/frequency-enhanced-direct-forecast.md — 修正 DistDF 引用，source_count: 1→2；broken [[frets]]→[[source-frets]]
- ingest-reports/fredf-why.md — 追加 lint 修复记录

### 仍存风险
- itransformer/fedformer/autoformer/frequency-enhanced-block 缺少 FreDF 反向链接（警告级，不阻塞）
- rstib-mlp.md 中 `[[frets|FreTS]]` 同样链接到不存在的 entity 页（预存问题，本轮未修复）
- source-fredf.md source_count:0 后 confidence:medium（source-summary 无交叉来源验证，单一源总结页惯例）


## [2026-07-18] maintenance + lint | Flow Matching (2210.02747) 补全缺口

补全 2026-04-28 初始 ingest 遗留缺口 + Lint 修复：
- 修复 [[source-flow-matching]] 自引用 `[^src-flow-matching]` — 移除，`source_count: 2→1`
- 修复 [[flow-matching]] `source_count: 6→4`（4 个实际引用 vs 6 标注），移除未使用脚注 `[^src-tsflow]`/`[^src-flowts]`/`[^src-sundial]`
- 修复 [[index]] 中 venue 标注 ICLR 2023 → NeurIPS 2023
- 创建缺失的 `ingest-reports/flow-matching-2026-04-28.md` WHY 报告
- 幻觉检查：对照 PDF pdftotext，作者/方法/定理/指标全部一致

更新的页面：[[source-flow-matching]], [[flow-matching]], [[index]]

## [2026-07-16] ingest | ERDM: Elucidated Rolling Diffusion Models for Probabilistic Forecasting of Complex Dynamics (Cachay et al., NeurIPS 2025)

Ingest ERDM paper (Cachay & Yu, UC San Diego; Vahdat, Aittala, Kreis, Mardani, Brenowitz, NVIDIA)。ERDM 首次将 Rolling Sequence Diffusion (RSDM) 与 EDM 设计空间统一，三大贡献：(1) 不确定性感知的损失重加权（对数正态 PDF 聚焦 mid-range 过渡区间）；(2) 预训练 EDM 初始化首个窗口替代 RSDM 双任务训练；(3) 混合 3D 时空架构（2D U-Net + causal temporal attention）。Navier-Stokes 64 步 CRPS 提升 50%（vs EDM），ERA5 1.5° 与 IFS ENS 竞争，仅需 4 H200 GPU × 5 天。创建 source-summary、ERDM entity、rolling-diffusion-models concept 页面；更新 EDM/DYffusion/TEDM/diffusion-model 页面添加交叉引用。

创建的页面：[[source-erdm]], [[erdm]], [[rolling-diffusion-models]]
更新的页面：[[edm]], [[dyffusion]], [[tedm]], [[diffusion-model]], [[index]], [[log]]

## [2026-07-16] lint | ERDM ingest 完整 Lint + 幻觉修复

对照论文 PDF (pdftotext) 逐条验证作者、年份、方法名、架构、指标数字、消融结论。

### 发现
- **日期 typo**：全部 ERDM 相关页 frontmatter `2025-07-16` → `2026-07-16`，影响 source-erdm/erdm/rolling-diffusion-models/diffusion-model/edm/dyffusion/tedm/index/log 共 9 个文件
- **source-erdm.md source_count: 1→0**：source-summary 无任何 `[^src-*]` 内联引用（与 EAC lint 同模式）
- **Broken wikilink**：rolling-diffusion-models.md 链接 `[[progressive-noise-schedule]]`，页面不存在 → 已移除

### 已验证通过（幻觉检查）
- 作者 (Cachay/Yu/Vahdat/Aittala/Kreis/Mardani/Brenowitz)、NeurIPS 2025 ✓
- ρ=−10, W=6, N=1.25/2, Pmean/Pstd, Heun sampler ✓
- 50% CRPS (Navier-Stokes 64步), up to 10% CRPS (ERA5) ✓
- 4× 2D通道堆叠退化, >2× loss weight 移除退化 ✓
- 49GB vs 21GB 推理内存 (Table 1) ✓
- 4 H200 × 5天 vs NeuralGCM 128 TPUv5 × 10天 ✓
- 时间相关噪声先验 (Ge et al., α=1), causal temporal attention ✓
- EDM 首个窗口初始化, importance sampling 局限 ✓

### 修改
- wiki/source-erdm.md — 日期 2025→2026, source_count: 1→0
- wiki/erdm.md — 日期 2025→2026
- wiki/rolling-diffusion-models.md — 日期 2025→2026；移除 broken link [[progressive-noise-schedule]]
- wiki/diffusion-model.md — last_updated 2025→2026
- wiki/edm.md — last_updated 2025→2026
- wiki/dyffusion.md — last_updated 2025→2026
- wiki/tedm.md — last_updated 2025→2026
- wiki/index.md — last_updated 2025→2026
- wiki/log.md — 日期 2025→2026

### 仍存风险
- GenCast 多次被 erdm.md 提及但无对应实体页面（警告级，不阻塞）
- 日志日期 2026-07-16 早于已存在的 2026-07-18 条目；条目位于 log 顶部（prepend-only 惯例下位置优先于日期），但严格时间顺序不成立

## [2026-07-18] ingest | EAC: Expand and Compress — Exploring Tuning Principles for Continual Spatio-Temporal Graph Forecasting (Chen & Liang, ICLR 2025)

Ingest EAC paper (Wei Chen, Yuxuan Liang, HKUST-GZ, ICLR 2025)。EAC 提出基于 prompt pool 的持续时空图预测框架：冻结 backbone STGNN，仅通过节点级可学习参数池（continuous prompt parameter pool）适应流式数据。核心贡献：（1）推导两个 tuning principles——expand（异质性驱动的 prompt pool 扩展以适应新节点）和 compress（低秩分解 A^(τ)B 以抑制参数膨胀，k=6 仅 ~59% 参数）；（2）理论证明 prompt pool 严格增加特征空间离差（Proposition 1）且满足低秩性质（Proposition 2）；（3）三领域数据集（交通 PEMS-Stream、空气质量 Air-Stream、风能 Energy-Stream）上全面 SOTA，平均 MAE 降幅 1.75%–4.85%，训练加速 1.26–3.02×。作者团队（HKUST-GZ, Yuxuan Liang 通讯作者）后续产出 UrbanFM 和 FactoST。创建 source-summary、entity 和 technique 页面；更新 CSTF 概念页面添加 [^src-eac] 引用。

创建的页面：[[source-eac]], [[eac]], [[continuous-prompt-parameter-pool]]
更新的页面：[[continual-spatio-temporal-forecasting]], [[index]], [[log]]

## [2026-07-18] lint | EAC ingest 完整 Lint + 幻觉修复

对照论文 PDF (pdftotext) 逐条验证，按 CLAUDE.md 检查清单全项检查。

### 发现
- **source-eac.md 自引用脚注**：`[^src-eac]: [[source-eac]]` 在自身页面造成循环引用 → 移除全部自引用，`source_count: 1→0`
- **eac.md + continuous-prompt-parameter-pool.md confidence:high 但 source_count:1** → 均改为 medium
- **continuous-prompt-parameter-pool.md 跨论文引用**：STBP 相关论断以 `[^src-eac]` 为引用，EAC 论文早于 STBP 无法支持 → 移除该句脚注
- **source-eac.md Proposition 2 措辞**：'with high probability' 改为更精确的 'when n grows large'

### 已验证通过（幻觉检查）
- 作者 (Wei Chen, Yuxuan Liang, HKUST-GZ)、ICLR 2025 ✓
- 全部指标数字 (MAE 13.53/20.75/5.10、降幅 3.90%/1.75%/4.85%、加速 1.26–3.02×、参数 59%/33%) ✓
- 6 种 STGNN 架构、Proposition 1/2、节点收缩 claim、7 年 max span、sparsification/pruning ✓

### 修改
- wiki/source-eac.md — 移除自引用脚注和所有 `[^src-eac]`，source_count: 1→0
- wiki/eac.md — confidence: high→medium
- wiki/continuous-prompt-parameter-pool.md — confidence: high→medium；移除 STBP 句 `[^src-eac]`
- ingest-reports/eac-2026-07-18.md — 追加 lint 修复记录



## [2026-07-17] lint | E²-CSTP ingest 完整 Lint + 幻觉修复

对照论文 PDF (pdftotext) 逐条验证作者、年份、方法名、架构、指标数字、消融结论。

### 发现
- **GreenEarthNet 幻觉**：source-e2-cstp.md 和 e2-cstp.md 中最佳基线错标为 HimNet (MAE 0.13) 且声称 tied。实际：HimNet MAE=0.16，最佳基线 UniST MAE=0.14，E²-CSTP (0.13) 改善约 7.14%。论文自身声称改善范围 1.61%–9.66%，无持平。→ 已修正
- **消融解读过强**：'largest impact on BjTT' 非论文文字，论文仅称 especially under confounding conditions。→ 已改用论文原文措辞

### 修改
- wiki/source-e2-cstp.md — GreenEarthNet 行：HimNet→UniST, tied→7.14%；消融句改用论文措辞
- wiki/e2-cstp.md — 同上；消融表 'Largest degradation on BjTT'→'Reduced robustness under confounding'；'most critical'→'each removal causes non-trivial performance degradation'
- ingest-reports/e2-cstp-2026-06-04.md — 追加 lint 修复记录

### 已验证通过
- 作者（Huang, Fang, Zeng, Chen, Gao）、Zhejiang University、NeurIPS 2025
- 三核心模块、BERT+CNN+Cross-Modal Attention+Fusion Gate
- DeepSHAP+EMA、SCM 后门调整、三层 GCN+Mamba
- 复杂度 O(B·T·N²·d)、Terra/BjTT/BikeNYC 指标、效率 17.37%–56.11%
- λ/β 参数敏感度、损失函数——均与 PDF 原文一致

### 仍存风险
- e2-cstp.md confidence:high + 2 sources 技术通过，但 [^src-doflow] 仅用于一处对比句，主体依赖单一来源
- 消融相对重要性依赖 Fig 3 柱状图，不可文本验证精确排序


## [2026-07-17] gap-fill | E²-CSTP ingest 补全：交叉引用 + Backdoor Adjustment 页面

补全 2026-06-04 ingest 遗留的缺口。

创建的页面：[[backdoor-adjustment]]
更新的页面：[[mamba]], [[do-calculus]], [[index]], [[log]]

### 新建页面
- [[backdoor-adjustment]] — Pearl 后门调整概念页，以 E²-CSTP (NeurIPS 2025) 和 CaST (NeurIPS 2023) 为例说明 backdoor adjustment 在时空预测中的应用，source_count=2

### 交叉引用补全
- [[mamba]] → [[e2-cstp]]（GCN+Mamba 混合时空编码器，17-56% 效率提升）
- [[do-calculus]] → [[e2-cstp]] + [[backdoor-adjustment]]（E²-CSTP 是 do-calculus 在时空预测中的关键应用）


## [2026-07-17] lint | DynaMix ingest 全面 Lint + 修复

对照论文 PDF (pdftotext) 逐条验证作者、年份、方法名、架构参数、指标数字。

### 发现
- **confidence:high + source_count:1**：dynamix / dynamical-systems-reconstruction / almost-linear-rnn / sparse-teacher-forcing 共 4 页违反规则 → confidence→medium
- **STF 归属错误（幻觉）**：sparse-teacher-forcing.md 将 STF 理论归为 Hess et al. (ICML 2023)，实际 DynaMix 论文引用 [60] Mikhaeil et al. (NeurIPS 2022) 为 STF 理论来源；Hess et al. (ICML 2023) 为 Generalized Teacher Forcing → 已修正
- **~500 参数不可核实**：almost-linear-rnn.md 和 dynamix.md 比较表中 AL-RNN ~500 参数量未见于 DynaMix 论文 → 改为"极低参数量"或"DynaMix 中 10 专家总计约 10k"
- **交叉引用缺失**：sparse-teacher-forcing.md 未反向链接 [[dynamix]]；dynamix.md 未链接 [[dynamical-systems-reconstruction]] 和 [[mixture-of-experts]]

### 修改
- wiki/dynamix.md — confidence→medium；~500→极低；补 [[dynamical-systems-reconstruction]] 和 [[mixture-of-experts]] wikilink
- wiki/dynamical-systems-reconstruction.md — confidence→medium
- wiki/almost-linear-rnn.md — confidence→medium；~500 参数→极低参数量
- wiki/sparse-teacher-forcing.md — confidence→medium；Hess→Mikhaeil；补 [[dynamix]] wikilink

### 已验证通过
- 作者（Hemmer & Durstewitz）、NeurIPS 2025、J=10、M=30、P=2、τ=10、~10k 参数、34 训练/54 测试系统、Dstsp/DH/MASE 指标、RADAM+指数衰减学习率、MSE+方差正则化、消融结论——均与 PDF 原文一致
- chronos.md / timesfm.md / mixture-of-experts.md 中 DynaMix 对比章节的 DSR 失败分析、Lyapunov 指数（0.02/0.96/0.87）、Lorenz-96 MASE（4.82 vs 1.02）、context parroting 描述——均与 PDF 原文一致
- AL-RNN 初始化协议（W~N(0,0.011²)、h=0、A=PSD 对角）——与 PDF 附录一致

### 仍存风险
- chronos.md "~200M" 和 timesfm.md "200M" 并非来自 DynaMix 论文原文，而是各模型自身已知规格；引用 [^src-dynamix] 包含参数对比语境
- AL-RNN 页面 source_count:1 导致一些 AL-RNN 专属细节（如初始化协议）仅能从 DynaMix 论文附录交叉验证，严谨性略低于直接引用 AL-RNN 原始论文

## [2026-07-17] ingest | DynaMix: True Zero-Shot Inference of Dynamical Systems Preserving Long-Term Statistics

Hemmer & Durstewitz (NeurIPS 2025) 提出首个 DSR 零样本基础模型 DynaMix——MoE + AL-RNN + STF 架构，仅约 10k 参数，从上下文信号重建新动力系统的长期统计特性。在 54 个测试系统上超越所有 TS 基础模型（Chronos、TimesFM、Mamba4Cast、TTM、Panda），且在未见于训练的实证数据（交通、天气、fMRI、EEG）上仍具竞争力。

创建的页面：[[source-dynamix]], [[dynamix]], [[dynamical-systems-reconstruction]], [[almost-linear-rnn]], [[sparse-teacher-forcing]]
更新的页面：[[chronos]], [[timesfm]], [[mixture-of-experts]], [[index]], [[log]]

## [2026-07-17] gap-fill | DistDF ingest 补全：交叉引用 + Bures-Wasserstein 页面

补全 2026-07-13 ingest 遗留的缺口。

创建的页面：[[bures-wasserstein]]
更新的页面：[[joint-distribution-wasserstein-alignment]], [[source-distdf]], [[optimal-transport]], [[direct-forecast]]
更新的文件：ingest-reports/distdf-why.md

### 交叉引用补全
- [[joint-distribution-wasserstein-alignment]] ↔ [[optimal-transport]]（Wasserstein 是 OT 度量）
- [[joint-distribution-wasserstein-alignment]] ↔ [[direct-forecast]]（DistDF = Distribution-aware DF）
- [[joint-distribution-wasserstein-alignment]] ↔ [[bures-wasserstein]]（实用闭式度量）
- [[source-distdf]] → [[optimal-transport]], [[direct-forecast]]
- [[optimal-transport]] → [[joint-distribution-wasserstein-alignment]], [[bures-wasserstein]]
- [[direct-forecast]] → [[joint-distribution-wasserstein-alignment]]

### 新建页面
- [[bures-wasserstein]] — BW 闭式 W₂ 度量，均值+协方差对齐，被 DistDF 和 Gaussian SB 使用


## [2026-07-16] lint | DeepAR ingest 全面 Lint + 修复

### 发现
- **幻觉/错引**：source-deepar.md 局限性 section 将 "后续 TimeGrad 等以扩散替换输出分布" 及 "后续 AR vs NAR / ProbTS" 引用为 [^src-deepar]，但 DeepAR 论文（2017/2019）无法讨论其后出版工作。已拆分：事实部分保留引用，编辑性交叉引用移除错引。
- **时效/置信**：tft.md / tide.md 原 confidence:high + source_count:1，已在 07-16 maintenance pass 中修正为 medium（lint 确认通过）。
- **交叉引用**：tide.md 已含 [[deepar]] 反向链接（lint 确认通过）；deepar.md "后续影响" section 未含错引（lint 确认通过）。

### 修改
- wiki/source-deepar.md — 修复局限性 section 2 处错引

### 仍存风险
- deepar.md source_count:1 的实体页包含跨多篇论文的"后续影响"论断，当前作为无引用的交叉引用描述处理，严谨性略低于逐条引用对应源页面。
- 部分交叉引用描述（"DeepState 刻意..." "TimeGrad 保留..."）无法从 src-deepar 独立验证，其准确性依赖对应实体页面的自身质量。

## [2026-07-16] maintenance | DeepAR: 交叉引用补全 + kebab-case PDF 入库

DeepAR 已于 2026-07-13 ingest；本次补全遗漏的交叉引用反向链接与 PDF 副本。
拷贝 PDF → raw/deepar-probabilistic-forecasting.pdf（与 raw/1704.04110.pdf 字节一致）。
更新的页面：[[deepar]]（frontmatter last_updated）, [[source-deepar]]（frontmatter last_updated）, [[timegrad]]（[[deepar]] 反向链接）, [[probts]]（[[deepar]] 反向链接）, [[tft]]（[[deepar]] 反向链接）
更新的文件：ingest-reports/deepar-why.md（补 PDF 入库 + 反向链接修改记录）

## [2026-07-16] maintenance | CrossLinear: PDF 入库 + frontmatter 更新

将 PDF 从外部路径拷贝至 `raw/crosslinear-kdd-2025.pdf`，补全 2026-07-13 ingest 遗留的 raw/ 缺失。
更新的页面：[[source-crosslinear]], [[crosslinear]], [[cross-correlation-embedding]]（frontmatter last_updated）
更新的文件：ingest-reports/crosslinear-why.md（补充 PDF 入库说明）
源文件：raw/crosslinear-kdd-2025.pdf

## [2026-07-16] ingest | ClimateAR: Multi-Scale Autoregressive Generative Modeling for Climate Forecasting (ICML 2026)

ClimateAR (Yu, Chen, Wu, Cui, Jiang, Shang, Wu, Sun & Chen; Zhejiang Univ, Alibaba DAMO, IAP CAS) 是首个将 Visual Autoregressive (VAR) 范式引入概率气候预测的模型。核心创新：(1) 对齐 VQ 分词器——分段码本 + 浅层分离深层共享架构实现 CMIP6-ERA5 跨域语义对齐；(2) 混合尺度条件控制——intra-scale mix token + hybrid-scale prompt 同时捕获尺度内局部一致性和跨尺度全局交互。CMIP6 预训练 + ERA5/ORAS5 微调，在 1–10 月 lead time 上平均 ACC 提升 37.56% vs Pangu/GraphCast/Oneforecast/ClimaX/DWD，ENSO 概率预测校准优良。

创建的页面：[[source-climatear]], [[climatear]], [[mixed-scale-conditioning]]
更新的页面：[[weather-foundation-model]], [[generative-time-series-forecasting]], [[index]]
源文件：raw/climatear-multi-scale-autoregressive-generative-climate-forecasting-icml2026.pdf

## [2026-07-16] lint | ClimateAR ingest 完整 Lint + 幻觉检查

对照论文 PDF (pdftotext) 逐条验证：
- 作者、机构、会议、方法名、指标数字（37.56% ACC）均与原文一致 ✓
- 修复：lead time 1–12 月 → 1–10 月（论文 Fig 2 主评估为 1–10 月），影响 source-climatear、climatear、generative-time-series-forecasting、log
- 修复：SSR "接近 1" → 改为"集合预报能有效捕获观测 ENSO 变率"（论文 SSR 呈上升趋势而非恒定接近 1，且未单独报告 ENSO 的 SSR）
- 修复：方法对比表中 ClimateAR 行插入导致的 SimDiff 重复行 + 分隔符错位
- 已验证：SSIM 感知项（$L_s = 1 - \text{SSIM}$）、分段码本、浅层分离深层共享、消融结论、零样本迁移、34 channels、三阶段训练流程均与原文一致

## [2026-07-15] lint | CirT ingest 完整 Lint + 幻觉检查

更新的页面：[[fourier-self-attention]], [[cirt]], [[spherical-geometry-inductive-bias]]
修复内容：
- fourier-self-attention.md：删除 FEDformer 对比表中无法从 CirT 论文核实的细节（M=64、O(D²M)、element-wise 可学习核），替换为基于论文可核实的叙述性对比。论文仅引 Zhou et al. 2022 一次（line 270），未涉及 FEDformer 机制。
- cirt.md：同上，修正 FEDformer 对比句，删除「随机模式选择」等非论文来源的细节。
- spherical-geometry-inductive-bias.md：SFNO 条目补 [^src-cirt] 引用，并将「球谐域」修正为论文实际表述（基于 FNO 框架的球面谱域）。
幻觉检查：对照 PDF 全文（pdftotext, 2747 行），核验作者、年份（ICLR 2025）、架构（Circular Patching + Fourier Self-Attention）、数据集（ERA5, 1.5°, 63 var, 1979–2018）、指标（z500 RMSE 602→477, 16M/2.2G）、消融结论。除上述 FEDformer 细节外全部一致。仍存风险：fourier-self-attention.md 中 FEDformer 对比仍依赖外部知识，CirT 论文本身仅提及 FEDformer 一次且未讨论机制差异。

## [2026-07-14] ingest | CirT: Geometry-Inspired Spherical Transformer for S2S Climate Forecasting (ICLR 2025)

创建的页面：[[source-cirt]], [[cirt]], [[subseasonal-to-seasonal-forecasting]], [[spherical-geometry-inductive-bias]], [[circular-patching]], [[fourier-self-attention]]
更新的页面：[[weather-foundation-model]], [[source-climax]]

核心贡献：HKUST Guangzhou + Alibaba DAMO 提出的 CirT，将球面几何归纳偏置显式引入 S2S Transformer 设计——圆形分块（按纬度线分块消除面积失真）+ 傅里叶域自注意力（DFT→频域注意力→IDFT 编码空间周期性）。在 ERA5 上全面超越 FourCastNetV2/PanguWeather/GraphCast/ClimaX 及 ECMWF/UKMO/NCEP/CMA 等数值系统，仅 16M 参数/2.2G FLOPs。Ablation 证实两设计缺一不可。

## [2026-07-14] lint | CausalX ingest 完整 Lint + 幻觉检查
更新的页面：[[causalx]], [[source-causalx]], [[multi-source-causal-constraints]], [[source-e2-cstp]], [[source-cast]], [[e2-cstp]]
修复内容：
- causalx.md + source-causalx.md：confidence high→medium（source_count:1 不满足 high 需 ≥2 规则）
- multi-source-causal-constraints.md：Granger 公式从 min_{b,ℓ} 修正为 1/B Σ_b min_ℓ（对照 PDF 原文）
- source-e2-cstp.md：source_count 1→2（本轮新增 [^src-causalx] 引用未计入）
- source-cast.md：last_updated 2026-07-07→2026-07-14（本轮修改未更新）
- e2-cstp.md：补全缺失的 created 字段，修复重复 last_updated（预存问题）
幻觉检查：对照 PDF 全文验证作者/年份/架构/方法/数据集/指标，（1）TCNM 24h 改善论文称 19.9 km 但 Table 2 实际 93.08→74.55=18.53 km，论文自身混淆百分比与绝对值，wiki 如实复现论文声称，已标注为风险；（2）其余全部一致。


## [2026-07-14] ingest | CausalX: A Unified and Causally-Interpretable Plug-and-Play Model for Multi-modal Spatio-Temporal Forecasting
创建的页面：[[source-causalx]], [[causalx]], [[granger-causality]], [[do-calculus]], [[multi-source-causal-constraints]]
更新的页面：[[causal-time-series-forecasting]], [[e2-cstp]], [[source-e2-cstp]], [[source-cast]], [[index]]
核心贡献：CausalX (ICML 2026) 提出统一因果可解释即插即用多模态时空预测模型。创新：多源因果约束（Granger + do-calculus + TDMI + VAE）+ 扩散精炼学习动态因果启发图。在行人轨迹和热带气旋预测两个高风险场景、5 个 backbone 上一致提升精度。新建 5 个页面：source-summary + 实体 + Granger 因果技术页 + do-calculus 技术页 + 多源因果约束技术页。更新 4 个现有页面添加交叉引用。
源文件：raw/causalx-causally-interpretable-multimodal-st-forecasting.pdf（不可变）

## [2026-07-14] ingest | CTENet: Chemical Transport Eulerian Network for Air Quality Forecasting
创建的页面：[[source-ctenet]], [[ctenet]], [[physics-informed-neural-network]], [[advection-diffusion-reaction-equation]], [[air-quality-forecasting]], [[radial-basis-function-interpolation]]
更新的页面：[[source-pi-mfm]], [[source-multimodal-pinn]], [[multimodal-exogenous-guided-long-term-st-forecasting]], [[index]]
核心贡献：CTENet (NeurIPS 2025) 是首个在空气质量预测中采用欧拉连续空间表示的 PINN，将 ADR 偏微分方程以 FTCS 有限差分离散化嵌入神经网络架构（架构嵌入型 PINN），而非损失函数约束。中美数据集 RMSE 分别降低 45.8% 和 21.0%。新建 6 个页面：source-summary + 实体(entity) + 3 个概念页(PINN/ADR方程/空气质量预测) + 1 个技术页(RBF插值)。更新 2 个现有 PINN source-summary 添加交叉引用；分析页添加 CTENet 至中心缺口拼图表。
源文件：raw/ctenet-eulerian-neural-network-chemical-transport-air-quality-forecasting.pdf（不可变）

## [2026-07-14] lint | CTENet ingest 完整 Lint + 幻觉检查
更新的页面：[[ctenet]], [[advection-diffusion-reaction-equation]], [[air-quality-forecasting]], [[physics-informed-neural-network]]
修复内容：补全 12 处缺失的 [^src-*] 内联引用（ctenet 架构列表 4 处、ADR 方程离散化列表 + 源项 3 处、空气质量预测方法分类 + 外生信息 4 处、PINN 定义 + 优势劣势 3 处）；幻觉检查：对照 PDF 原文验证作者/年份/方法名/数据集/指标数字，全部一致，无捏造/错引发现。

## [2026-07-14] re-ingest | CSDI — 补全缺口（source-summary 扩展 + 概念页 + 交叉引用）
创建的页面：[[self-supervised-imputation-training]]
更新的页面：[[source-csdi]], [[index]]
核心贡献：扩展 source-summary 从 231→290 词（方法细节、消融实验、噪声调度）；新建自监督插补训练概念页（四种策略、后续采用、BERT/MAE 对比）；csdi 页关联链接。
源文件：raw/2107.03502.pdf（不可变）
---

## [2026-07-13] ingest | DeepAR — Probabilistic Forecasting with Autoregressive Recurrent Networks (arXiv:1704.04110)
创建的页面：[[source-deepar]], [[deepar]]
更新的页面：[[index]], [[generative-time-series-forecasting]], [[deep-state-space-model]], [[deepstate]], [[source-deepstate]], [[timegrad]], [[ar-vs-nar-decoding]]
核心贡献：全局共享 AR-LSTM 输出高斯/负二项似然参数；Monte Carlo 轨迹分位数；幂律尺度下 νi 缩放 + 速度加权采样；parts/ec/electricity/traffic 上相对 ISSM/ETS/MatFact 等约 15% 量级提升；工业概率预测经典基线。
源文件：raw/1704.04110.pdf（不可变；外部路径 `/run/media/jcheng/WD-Data/yjs/INSIS/多模态外生信息引导的长期时空预测/1704.04110.pdf`）
---

## [2026-07-13] ingest | Temporal Fusion Transformers for Interpretable Multi-horizon Time Series Forecasting (arXiv:1912.09363)
创建的页面：[[source-tft]], [[tft]], [[gated-residual-network]], [[variable-selection-network]], [[interpretable-multi-head-attention]]
更新的页面：[[index]], [[direct-forecast]], [[heterogeneous-covariates]], [[source-nbeatsx]], [[nbeatsx]], [[source-tide]], [[tide]], [[source-timexer]], [[source-exost]], [[glu-gated-linear-unit]]
核心贡献：TFT 对齐 static / past-observed / future-known 三类输入；GRN+GLU 自适应深度、实例级变量选择、静态上下文编码、LSTM 局部处理 + 可解释多头注意力；多 horizon 分位数输出；Electricity/Traffic/Retail/Volatility 上优于 DeepAR/MQRNN/ConvTrans 等；支持变量重要性、持续时序模式与 regime 解释。
源文件：raw/1912.09363.pdf（不可变；外部路径 `/run/media/jcheng/WD-Data/yjs/INSIS/多模态外生信息引导的长期时空预测/1912.09363.pdf`）
---

## [2026-07-13] ingest | DeepState — Deep State Space Models for Time Series Forecasting (NeurIPS 2018)
创建的页面：[[source-deepstate]], [[deepstate]], [[deep-state-space-model]]
更新的页面：[[index]], [[kalman-filter]], [[generative-time-series-forecasting]]
核心贡献：全局共享 RNN 从协变量映射线性高斯 SSM 时变参数；Kalman 滤波解析边际似然与预测后验；目标值不直接作网络输入（相对 DeepAR）；小样本 electricity/traffic 与 M4/tourism/parts 上优于/对标 ETS、ARIMA、DeepAR、MatFact。
源文件说明：磁盘路径 `deepstate-rangapuram-2018.pdf`（及 raw/ 同名副本）内容错标为 Coles et al. module embedding theorem（arXiv:1810.07049），未改 raw/；正文依据 NeurIPS 2018 官方 PDF（hash 5cf68969…Paper.pdf）。详见 ingest-reports/deepstate-why.md。
---

## [2026-07-13] ingest | Multi-scale Attention Flow for Probabilistic Time Series Forecasting (arXiv:2205.07493)
创建的页面：[[source-maf]], [[manf]], [[multi-scale-attention]]
更新的页面：[[index]], [[generative-time-series-forecasting]], [[normalizing-flow]], [[ar-vs-nar-decoding]], [[timegrad]]
核心贡献：MANF = 多尺度注意力（动态相对位置）编码器 + 条件 RealNVP 非自回归 one-shot 生成；六数据集 CRPS-sum/MSE 文中 SOTA；抗预测长度加倍与缺失噪声；对比 LSTM/Transformer-MAF 与 NKF。
源文件：raw/2205.07493.pdf（不可变；外部路径 `/run/media/jcheng/WD-Data/yjs/INSIS/多模态外生信息引导的长期时空预测/2205.07493.pdf`）
---

## [2026-07-13] ingest | Predict, Refine, Synthesize / TSDiff (NeurIPS 2023, arXiv:2307.11494)
创建的页面：[[source-prs]], [[tsdiff]], [[observation-self-guidance]], [[linear-predictive-score]]
更新的页面：[[index]], [[generative-time-series-forecasting]], [[source-timegrad]], [[timegrad]], [[source-csdi]], [[csdi]], [[source-tsflow]], [[tsflow]], [[classifier-guidance]], [[classifier-free-guidance]]
核心贡献：无条件 DiffWave+S4 时序扩散 TSDiff；observation self-guidance（MS/分位）推理期条件化；能量先验精炼基预测；LPS 评合成样本；Predict/Refine/Synthesize 三用例。与 [[source-timegrad]]、[[source-csdi]]、[[source-tsflow]] 交叉链接。
源文件：raw/2307.11494.pdf（不可变；外部路径 `/run/media/jcheng/WD-Data/yjs/INSIS/多模态外生信息引导的长期时空预测/2307.11494.pdf`）
---

## [2026-07-13] ingest | ProbTS: Benchmarking Point and Distributional Forecasting across Diverse Prediction Horizons
创建的页面：[[source-probts]], [[probts]], [[ar-vs-nar-decoding]], [[non-gaussianity]]
更新的页面：[[index]], [[instance-normalization]], [[timegrad]], [[csdi]], [[patchtst]], [[timesfm]], [[chronos]], [[generative-time-series-forecasting]]
核心贡献：统一点/分布、短/长 horizon 基准；趋势/季节/非高斯性数据特征；AR vs NAR 与 RevIN vs 均值缩放方法轴；发现长程概率预测仍是开放问题，AR 误差累积与复杂分布建模是 TSFM 共性短板。NeurIPS 2024 D&B / arXiv:2310.07446。
源文件：raw/2310.07446.pdf（不可变；外部路径见 ingest-reports/probts-why.md）
---

## [2026-07-13] ingest | CrossLinear: Plug-and-Play Cross-Correlation Embedding for Time Series Forecasting with Exogenous Variables
创建的页面：[[source-crosslinear]], [[crosslinear]], [[cross-correlation-embedding]]
更新的页面：[[index]], [[source-timexer]], [[source-exost]], [[source-exollm]], [[source-exotst]], [[source-gcgnet]], [[gcgnet]], [[channel-independence]]
核心贡献：many-to-one 外生预测；单层 1D conv 交叉相关嵌入仅建模时不变直接依赖 + α residual；patch + linear head；O(T)；12 数据集多数优于 TimeXer，且可即插提升 SparseTSF/RLinear/PatchTST 等。KDD 2025 / arXiv:2505.23116。
源文件：外部 PDF（不可变 raw/ 策略；路径见 ingest-reports/crosslinear-why.md）
---

## [2026-07-13] ingest | Building Normalizing Flows with Stochastic Interpolants
创建的页面：[[source-stochasticinterpolants]], [[stochastic-interpolant]], [[interflow]]
更新的页面：[[index]], [[flow-matching]], [[rectified-flow]], [[continuous-normalizing-flow]], [[optimal-transport]], [[benamou-brenier-algorithm]], [[building-schrodinger-bridges]], [[source-flow-matching]], [[source-rectified-flow]]
核心贡献：随机插值过程 + 二次速度目标 $G(\hat v)$ 的仿真无关 CNF（InterFlow）；路径与目标解耦；max-min 通往 Benamou–Brenier OT；$W_2$ 误差受 $H(\hat v)$ 控制；Gaussian base 下速度↔score 对偶；表格/CIFAR/ImageNet/128×128 Flowers 验证。ICLR 2023 / arXiv:2209.15571。
源文件：外部 PDF（不可变 raw/ 策略；路径见 ingest-reports/stochasticinterpolants-why.md）
---

## [2026-07-13] ingest | SRSNet: Enhancing Time Series Forecasting through Selective Representation Spaces
创建的页面：[[source-srsnet]], [[srsnet]], [[selective-representation-space]], [[selective-patching]], [[dynamic-reassembly]], [[adaptive-fusion]]
更新的页面：[[index]], [[patchtst]], [[patch-based-tokenization]], [[crossformer]]
核心贡献：批评固定 adjacent patching 的表示空间；提出可微 Selective Patching + Dynamic Reassembly + Adaptive Fusion 的即插即用 SRS 模块；SRSNet=SRS+MLP 在多域 LTSF 上 SOTA，并可提升 PatchTST/Crossformer 等 patch 骨干。NeurIPS 2025 / arXiv:2510.14510。
源文件：外部 PDF（不可变 raw/ 策略；路径见 ingest-reports/srsnet-why.md）

## [2026-07-21] ingest 补全 | SRSNet 交叉引用与 frontmatter 补全
补全 2026-07-13 ingest 的缺口：
- channel-independence.md：新增 SRS 引用（SRS 在 CI 设定下做 selective patch）
- instance-normalization.md：新增 SRS 引用（SRS 采用 RevIN 预处理）
- 全部 6 个 SRS 页面 frontmatter last_updated → 2026-07-21
- ingest-reports/srsnet-why.md 更新交叉链接
Raw: raw/srsnet-selective-representation-spaces-patch-perspective.pdf
---

## [2026-07-21] lint | SRSNet ingest 完整 Lint + 幻觉检查 + 修复

### 严重（已修复）
- [x] source-srsnet.md — 自引用循环（6 处 `[^src-srsnet]` + 脚注），source_count: 1→0, confidence: high→low
- [x] srsnet.md — confidence:high→medium (source_count:1)
- [x] selective-representation-space.md — confidence:high→medium
- [x] selective-patching.md — confidence:high→medium
- [x] dynamic-reassembly.md — confidence:high→medium
- [x] adaptive-fusion.md — confidence:high→medium

### 幻觉交叉验证：全部通过
对照 PDF (pdftotext) 逐条验证：作者/机构/会议/方法名/数据集/指标数字/效率数据/组合公式——全部与 PDF 原文一致，无捏造。

### 已验证
- 更新页面 source_count 与实际引用匹配
- 全部新页面已在 index.md 对应类别登记
- 所有 wikilink 目标页面存在，无断链，无孤立

### 仍存风险
- source-srsnet.md: source_count:0 + confidence:low，待被其他源引用后升级
- 其余 SRS 页面 source_count:1 + confidence:medium，合规但待加固

更新的页面：[[source-srsnet]], [[srsnet]], [[selective-representation-space]], [[selective-patching]], [[dynamic-reassembly]], [[adaptive-fusion]]
更新的文件：ingest-reports/srsnet-why.md

---

---
title: Log
type: concept
created: 2026-04-26
last_updated: 2026-07-21
## [2026-07-13] ingest | QDF: Quadratic Direct Forecast for Training Multi-Step Time-Series Forecast Models
创建的页面：[[source-qdf]], [[qdf]], [[quadratic-form-weighted-objective]], [[heterogeneous-task-weights]]
更新的页面：[[index]], [[source-fredf]], [[source-distdf]], [[fredf]], [[label-autocorrelation]], [[direct-forecast]], [[autocorrelation-bias]], [[joint-distribution-wasserstein-alignment]]
核心贡献：在 DF 学习目标中同时处理标签自相关（Σ^{-1} 非对角）与异质任务权重（Σ^{-1} 非均匀对角）；双层优化学习 PSD 加权矩阵后以二次型 NLL 训练，模型无关；相对 FreDF/Time-o1/DistDF 的同组兄弟工作。arXiv:2511.00053（ICLR 2026 preprint）。
源文件：外部 PDF（不可变 raw/ 策略；路径见 ingest-reports/qdf-why.md）
---

## [2026-07-21] maintenance | QDF ingest gap fix
修复：source-qdf/qdf/quadratic-form-weighted-objective confidence:high→medium（lint：source_count=1）；joint-distribution-wasserstein-alignment 移除 broken wikilink [[source-time-o1]]→plain "Time-o1"。
更新的页面：[[source-qdf]], [[qdf]], [[quadratic-form-weighted-objective]], [[joint-distribution-wasserstein-alignment]]
---


## [2026-07-13] ingest | GCGNet: Graph-Consistent Generative Network for Time Series Forecasting with Exogenous Variables
创建的页面：[[source-gcgnet]], [[gcgnet]], [[joint-temporal-channel-correlation]], [[graph-structure-aligner]], [[graph-refiner]], [[variational-generator-exogenous]]
更新的页面：[[index]], [[source-timexer]], [[source-kite]], [[kite]], [[dag]]
核心贡献：批评外生预测的两步时间/通道串行建模，提出 VAE 粗生成 + Graph Structure Aligner（patch 图 VAE + L1 对齐）+ Graph Refiner（top-k GCN）联合建模相关并抗噪声；12 个外生数据集 ICLR 2026 SOTA。
源文件：外部 PDF（不可变 raw/ 策略；路径见 ingest-reports/gcgnet-why.md）
---

## [2026-07-18] maintenance | GCGNet cross-reference fix
修复：source-gcgnet.md 中 TFT 链接由 [[source-timexer|TFT]] 修正为 [[source-tft|TFT]]（TFT 与 TimeXer 是不同模型），并修正 CrossLinear 为 wikilink [[source-crosslinear|CrossLinear]]。
更新的页面：[[source-gcgnet]]

## [2026-07-18] lint | GCGNet ingest pages

### 严重（已修复）
- 5 个页面 `confidence: high` + `source_count: 1` → 降为 `medium`：[[source-gcgnet]], [[gcgnet]], [[graph-structure-aligner]], [[graph-refiner]], [[variational-generator-exogenous]]

### 幻觉检查
- 对照 raw/GCGNet_Li_2026_ICLR.pdf（pdftotext），所有事实性论断（作者、年份、方法名、数据集、指标数字）与原文一致，未发现捏造或错引。

更新的页面：[[source-gcgnet]], [[gcgnet]], [[graph-structure-aligner]], [[graph-refiner]], [[variational-generator-exogenous]]


## [2026-07-13] ingest | FreDF: Learning to Forecast in Frequency Domain
创建的页面：[[source-fredf]], [[fredf]], [[label-autocorrelation]], [[direct-forecast]], [[frequency-enhanced-direct-forecast]]
更新的页面：[[index]], [[autocorrelation-bias]]
核心贡献：指出 DF 多步预测忽略标签自相关（Theorem 3.1），提出在频域对齐预测与标签的模型无关训练范式 L_α = α·L_feq + (1-α)·L_tmp；在 ETT/ECL/Traffic/Weather 与 M4 上提升 iTransformer/FreTS 等骨干。arXiv:2402.02399（源文件标注 ICLR 2025）。
源文件：raw/FreDF_Wang_2025_ICLR.pdf（不可变，仅读取外部 PDF 路径）
---


## [2026-07-12] query | ICML 2026 Spotlight 与多模态外生信息引导长期时空预测的相关分析
从 OpenReview 抓取 ICML 2026 全部 538 篇 spotlight 论文的标题+摘要，按方向“多模态外生信息引导的长期时空预测”分三层筛选：直接相关、方法可迁移、基础设施。
创建的页面：[[source-icml-2026-spotlight-papers]], [[icml-2026-spotlight-vs-multimodal-exogenous-spatiotemporal]]
更新的页面：[[index]]
源文件：raw/icml-2026-spotlight-papers.md（538 篇）
---

## [2026-07-08] ingest | ST Foundation Models Survey (2501.09045)
创建的页面：[[source-st-foundation-models-survey]]
更新的页面：[[index]]
核心贡献：提出 STFMs 系统愿景与 4 维泛化能力框架（领域/空间/时间/尺度），定性评估 6 个现有 STFM（UniST/OpenCity/UrbanGPT/ClimaX/Pangu/W-MAE），指出碎片化与空间偏差问题，展望统一架构/跨域协同/多模态训练/分布偏移适应。A*STAR 2025。

## [2026-07-08] ingest | Multi-modal Time Series Survey (2503.13709)
创建的页面：[[source-multimodal-ts-survey]]
更新的页面：[[index]]
核心贡献：系统综述多模态时间序列分析，提出统一跨模态交互框架（融合/对齐/迁移），覆盖 40+ 方法和多领域数据集（Terra/Time-MMD/MIMIC/FNSPID），讨论推理/决策/泛化/偏见的未来方向。arXiv 2025。


## [2026-07-07] ingest | STFM Pipeline Review — Unraveling Spatio-Temporal Foundation Models via the Pipeline Lens
创建的页面：[[source-stfm-pipeline-review]]
更新的页面：[[index]]
核心贡献：Pipeline 视角 STFM 综述，覆盖数据协调→模型设计（原始/迁移分类法）→训练目标→迁移适配→应用，涵盖 UniST/UrbanDiT/ClimaX/Moirai/Chronos。arXiv 2025 / TKDE。
---
## [2026-07-07] ingest | Multimodal PINN for Mean Radiant Temperature Modeling
创建的页面：[[source-multimodal-pinn]]
更新的页面：[[index]]
核心贡献：多模态 PINN 框架融合数值特征 + 鱼眼图像（ResNet-50）+ 辐射传输物理损失函数，MaRTy 数据集上 RMSE 3.50 / R² 0.88，阴影预测准确率 94%。arXiv 2025。
---
## [2026-07-07] ingest | What If TSF (WIT) — Scenario-Guided Multimodal Forecasting Benchmark
创建的页面：[[source-whatif-tsf]]
更新的页面：[[index]]
核心贡献：首个场景引导多模态时序预测基准，5352 样本覆盖 4 领域，含可能/反事实场景，方向准确率评估，LLM 利用场景引导显著优于纯时序方法。arXiv 2026。
---
## [2026-07-07] ingest | CaST: Deciphering Spatio-Temporal Graph Forecasting — A Causal Lens and Treatment
创建的页面：[[source-cast]]
更新的页面：[[index]]
核心贡献：首次将 SCM + do-calculus 系统应用于 STG 预测，后门调整处理时序 OoD（环境解缠 + VQ codebook），前门调整 + Hodge-Laplacian 边卷积建模动态空间因果关系的涟漪效应。NeurIPS 2023。
## [2026-07-07] ingest | ClimaX: A Foundation Model for Weather and Climate
创建的页面：[[source-climax]]
更新的页面：[[index]]
核心贡献：首个气象/气候基础模型，variable tokenization + cross-attention aggregation 处理异构数据，CMIP6 预训练 + randomized forecasting objective，WeatherBench 与 IFS 竞争，ClimateBench SOTA。ICML 2023。
## [2026-07-07] ingest | DP-GPT4MTS: Dual-Prompt LLM for Textual-Numerical Time Series Forecasting
创建的页面：[[source-gpt4mts]]
更新的页面：[[index]]
核心贡献：双提示机制（explicit-hard prompt + textual-soft prompt via BERT）解耦任务指令与文本上下文，frozen GPT-2 骨干仅微调位置/层归一化，GDELT/Time-MMD 上 SOTA。

## [2026-06-22] ingest | Classifier-Free Diffusion Guidance (Ho & Salimans, 2022)

## [2026-06-22] ingest | DDIM (ODE 视角) + 苏剑林博客
创建的页面：[[source-ddim]], [[source-ddim-ode-spaces-ac-cn]], [[ddim]]
更新的页面：[[probability-flow-ode]], [[diffusion-model]], [[ddpm]], [[index]]
核心视角：从 Fokker-Planck 方程的等价变换推导概率流 ODE，DDIM 本质 = PF-ODE 在 VP SDE 下的一阶 Euler 离散化。加速采样 = ODE 大步长离散化，一致性 = ODE 确定性，可逆性 = ODE 双向求解。

Ingested the original classifier-free guidance paper by Ho & Salimans (Google Research Brain, arXiv:2207.12598, July 2022). This is the foundational work that introduced CFG — the dominant conditional generation technique for diffusion models, used in Stable Diffusion, DALL-E 2, Imagen, and virtually all modern diffusion pipelines.

Created: [[source-classifier-free-diffusion-guidance]]
Updated: [[classifier-free-guidance]], [[classifier-guidance]], [[index]]

Key insights captured:
- Original CFG formulation: $\tilde{\epsilon}_\theta = (1+w)\epsilon_\theta(z_\lambda,c) - w\epsilon_\theta(z_\lambda)$
- Joint training with $p_\text{uncond}$ random conditioning dropout; $p_\text{uncond} \in \{0.1, 0.2\}$ optimal
- Implicit classifier motivation: $p^i(c|z) \propto p(z|c)/p(z)$, but actual scores need not be conservative → CFG is not an adversarial attack
- Continuous-time framework (log SNR $\lambda$, hyperbolic secant distribution)
- 128×128 ImageNet: FID=2.43 at $w=0.3$ beats classifier-guided ADM-G (FID=2.97); IS=421 at $w=4.0$
- Intuitive explanation: decreases unconditional likelihood while increasing conditional likelihood
- Updated [[classifier-guidance]] with the paper's critique of classifier guidance (adversarial attack concerns, GAN similarity)

## [2026-06-22] ingest | RoFormer: Rotary Position Embedding (Su et al., 2021/2023)

Ingested the original RoPE paper by Su Jianlin (苏剑林) et al. from Zhuiyi Technology (arXiv:2104.09864v5, Nov 2023). This is the foundational work that introduced Rotary Position Embedding — the multiplicative position encoding scheme now used by virtually all major LLMs (LLaMA, Mistral, Qwen, DeepSeek, etc.).

Created: [[source-roformer]], [[rope]], [[roformer]]
Updated: [[siren-rope]], [[temporal-rotation]], [[learnable-frequency-scaling]], [[index]]

Key insights captured:
- Core formulation: encode absolute position with rotation matrices → self-attention inner product depends only on relative position
- θ_i = 10000^{-2(i-1)/d} frequency schedule inherited from sinusoidal PE
- Three key properties: long-term decay, sequence length flexibility, linear attention compatibility
- Experiments: WMT EN-DE, BERT pre-training (faster convergence), GLUE, Performer+RoPE, Chinese long text
- First relative position encoding compatible with linear (O(N)) self-attention

## [2026-06-22] ingest | mHC: Manifold-Constrained Hyper-Connections (Xie et al., 2026)

Ingested arXiv 2512.24880v2 from DeepSeek-AI — proposes Manifold-Constrained Hyper-Connections, a framework that constrains Hyper-Connections' residual mapping $H_l^{res}$ to the Birkhoff polytope of doubly stochastic matrices via Sinkhorn-Knopp projection, restoring the identity-mapping property and enabling stable large-scale LLM pretraining.

Created: [[source-mhc-manifold-constrained-hyper-connections]], [[manifold-constrained-hyper-connections]], [[hyper-connections]], [[birkhoff-polytope]], [[identity-mapping-property]]
Updated: [[sinkhorn-algorithm]], [[residual-connections-as-diffusion]], [[index]]

Key insights captured:
- HC expands residual stream width but breaks identity mapping; composite $H_l^{res}$ gain peaks near 3000 in 27B models
- mHC constrains $H_l^{res}$ to doubly stochastic matrices: spectral norm $\leq 1$, closed under multiplication, preserves mean/norm
- Infrastructure: TileLang kernel fusion, selective recomputation with $L_r^* \approx \sqrt{nL/(n+2)}$, DualPipe communication overlap
- 27B MoE results: loss -0.021 vs baseline, 6.7% time overhead for expansion rate $n=4$

## [2026-06-18] ingest | Multimodal Spatial Reasoning in the Large Model Era: A Survey and Benchmarks (Zheng et al.)

Ingested arXiv 2510.25760 — a comprehensive survey covering multimodal spatial reasoning with MLLMs across 2D, 3D, embodied AI, and novel modalities (video, audio). The paper provides a systematic taxonomy, evaluates methods across four dimensions (test-time scaling, post-training, architecture, explainability), and introduces open benchmarks.

Created: [[source-2510-25760]], [[multimodal-spatial-reasoning]], [[multimodal-large-language-model]], [[3d-visual-grounding]], [[vision-language-action]], [[vision-language-navigation]], [[embodied-question-answering]]
Updated: [[index]]

Key insights captured:
- 10 types of spatial reasoning + 6 evaluation dimensions
- Three 3D grounding approaches: 3D input, multi-view, hybrid
- Four VLA enhancement directions: spatial modalities, multi-task co-training, explicit reasoning, backbone evaluation
- VLN taxonomy: environment understanding → intention interpretation → path planning
- Root causes of MLLM spatial failures: representation imbalance, attention bias (only 15-20% on spatial relations), lack of geometric priors

## [2026-06-18] ingest | Bulk Ingest: 13 Exogenous Multimodal Spatio-Temporal Papers

批量收录 13 篇外生变量驱动/多模态时空预测与轨迹建模论文：

Exogenous Variables & Causal:
- [[source-select-then-balance]] — Select, then Balance: Exogenous Variable Modeling for ST Forecasting
- [[source-causal-st-prediction]] — E²-CSTP: Causal Spatio-Temporal Prediction via Multi-Modal Approach (NeurIPS 2025)
- [[source-causal-llm]] — Causal-LLM: Spatiotemporal Foundation Model

LLM + Geolocation & Mobility:
- [[source-geolocation-llm-st]] — LLMGeovec: Geolocation Representation from LLMs for ST Learning (AAAI 2025)
- [[source-beyond-imitation-mobility]] — Beyond Imitation: Human Mobility from LLM Reasoning (MobiGeaR)

Prediction Applications:
- [[source-jstc]] — JSTC: Travel Time Prediction with Joint Spatial-Temporal Correlation
- [[source-flightdiff]] — FlightDiff: Dual-Constraint Guided Diffusion for Flight Prediction
- [[source-deepfec]] — DeepFEC: Energy Consumption Prediction for Smart Cities

Language & Text Integration:
- [[source-language-flow-time]] — Language in the Flow of Time: TaTS Framework (ICLR 2026)

Surveys:
- [[source-multimodal-spatial-reasoning-survey]] — Multimodal Spatial Reasoning Survey (Zheng et al., 2025)
- [[source-trajectory-dl-survey]] — Deep Learning for Trajectory Data Management Survey

Representation & Retrieval:
- [[source-clmtr]] — CLMTR: Contrastive Multi-modal Trajectory Representation
- [[source-retrieval-augmented-st-traffic]] — RAST: Retrieval Augmented Spatio-Temporal Framework for Traffic

已创建页面：[[source-select-then-balance]], [[source-causal-st-prediction]], [[source-causal-llm]], [[source-geolocation-llm-st]], [[source-beyond-imitation-mobility]], [[source-jstc]], [[source-flightdiff]], [[source-deepfec]], [[source-language-flow-time]], [[source-multimodal-spatial-reasoning-survey]], [[source-trajectory-dl-survey]], [[source-clmtr]], [[source-retrieval-augmented-st-traffic]]
已更新页面：[[index]]
修复 frontmatter：日期修正（3 页 2025→2026）、confidence high→medium（9 页）、补 status: active（1 页）

## [2026-06-18] maintenance | 交叉链接补充：multimodal-spatial-reasoning ↔ spatio-temporal-reasoning

收录后 lint 发现 [[multimodal-spatial-reasoning]] 与既有 [[spatio-temporal-reasoning]] 应为双向交叉链接——二者分属同一空间推理概念谱系的不同层次（前者是 MLLM 通用框架，后者是图结构时序数据的特化）。已为双方添加反向链接。
更新的页面：[[multimodal-spatial-reasoning]], [[spatio-temporal-reasoning]]

## [2026-06-16] maintenance | SB ingest 补充：交叉链接、frontmatter 修复与重复页面处理

修复 SB ingest 的多项遗漏：
- 为 [[diffusion-models]], [[optimal-transport]], [[flow-matching]], [[score-based-generative-modeling]] 添加 SB 交叉链接
- 将 [[stochastic-optimal-control]] 标记为 superseded → [[stochastic-optimal-control-sb]]
- 修复 index.md 中 hopf-cole-transform 双分类重复
- 统一修正所有单 source 页面的 confidence: high → medium，补全缺失的 frontmatter 字段（confidence, status, last_updated）
- 更新受影响页面的 last_updated 和 source_count

## [2026-06-16] maintenance | Rewrote 5 SB pages to full Chinese with all formulas

重写了 5 个 Schrödinger bridge 相关页面，将正文改为中文，保留所有技术公式，加入 `> [!note]` callout。所有页面格式完整：frontmatter、wikilinks、公式、[[cross-links]]、脚注。

更新的页面：[[stochastic-optimal-control-sb]], [[girsanov-theorem]], [[diffusion-schrodinger-bridge-matching]], [[adjoint-matching]], [[gaussian-schrodinger-bridge]]

## [2026-06-16] ingest | Foundations of Schrödinger Bridges for Generative Modeling (Tang, 2026)

Ingested arXiv:2603.18992, a 220-page comprehensive tutorial unifying SB theory for generative modeling. Paper was fully read (all 9 sections + appendices). Created source-summary + 22 concept/technique pages in Chinese (正文中文，技术名词英文)，each with complete mathematical formulations.

创建的页面：[[source-schrodinger-bridges-generative-modeling]], [[schrodinger-bridge]], [[entropic-optimal-transport]], [[sinkhorn-algorithm]], [[hopf-cole-transform]], [[girsanov-theorem]], [[building-schrodinger-bridges]], [[stochastic-optimal-control-sb]], [[doob-h-transform]], [[iterative-markovian-fitting]], [[diffusion-schrodinger-bridge-matching]], [[adjoint-matching]], [[adjoint-schrodinger-bridge-sampler]], [[conditional-score-flow-matching]], [[gaussian-schrodinger-bridge]], [[discrete-schrodinger-bridge]], [[fractional-schrodinger-bridge]], [[multi-marginal-schrodinger-bridge]], [[unbalanced-schrodinger-bridge]], [[generalized-schrodinger-bridge]], [[branched-schrodinger-bridge]]
更新的页面：[[index]]


## [2026-06-16] creation | SB Generative Modeling Algorithms and Variations

Created four detailed technique/concept pages with complete mathematical formulations from the source "Foundations of Schrödinger Bridges for Generative Modeling" (Tang, 2026). These pages provide all key formulas for the generative modeling algorithms and problem variations in the SB framework.

创建的页面：[[diffusion-schrodinger-bridge-matching]] (rewritten with full DSBM loss formulas), [[adjoint-matching]] (lean AM, SB-AM, corrector matching, adjoint sampling), [[gaussian-schrodinger-bridge]] (closed-form Gaussian SB with Bures-Wasserstein geometry), [[fractional-schrodinger-bridge]] (fBM, OU approximation, Doob's h-transform in augmented space)
更新的页面：[[index]], [[log]]

## [2026-06-16] creation | Schrödinger Bridge Technique Pages

Created four technique/concept pages from the source "Foundations of Schrödinger Bridges for Generative Modeling". These cover the core mathematical machinery of the SB framework: the Hopf-Cole linearization, stochastic optimal control formulation, Doob's h-transform construction, and Iterative Markovian Fitting algorithm.

创建的页面：[[hopf-cole-transform]], [[stochastic-optimal-control]], [[doob-h-transform]], [[iterative-markovian-fitting]]
更新的页面：[[index]], [[log]]

## [2026-06-16] ingest | Benamou-Brenier 算法（博客笔记）

Ingest Better_Yu 的博客园笔记《最优传输算法——Benamou Brenier算法》(2021-05-09). The blog introduces the Benamou-Brenier algorithm — a continuous numerical method for optimal transport that reformulates the OT problem as a convex variational problem in (d+1)-dimensional space-time. Key ideas: (1) Dynamic OT formulation — find Wasserstein geodesics μ_t instead of static map T; (2) Variable substitution E_t = v_t ϱ_t to convert a non-convex, nonlinearly-constrained problem into a convex optimization with linear constraints; (3) Numerical solution via augmented Lagrangian — three-step iteration (Laplace solve O(N log N) + pointwise projection O(N) + dual ascent). Strengths: handles vanishing densities without special assumptions, works with general convex costs, supports density constraints and multi-population extensions. 与 Flow Matching 中的 OT 路径有深层联系（连续性方程 → Fokker-Planck 的无噪声版）。

创建的页面：[[source-benamou-brenier-blog]], [[benamou-brenier-algorithm]]
更新的页面：[[optimal-transport]], [[index]], [[log]]

## [2026-06-16] ingest | DiffusionBlocks — Block-wise Neural Network Training via Diffusion Interpretation (ICLR 2026)

Ingest DiffusionBlocks paper (Makoto Shing, Masanori Koyama, Takuya Akiba; Sakana AI, University of Tokyo; ICLR 2026; arXiv:2506.14202v4; code: github.com/SakanaAI/DiffusionBlocks). DiffusionBlocks provides the first theoretically grounded framework for block-wise neural network training by interpreting residual connections as discretized steps of continuous-time diffusion processes. Core insight: residual updates z_ℓ = z_{ℓ-1} + f(z_{ℓ-1}) naturally correspond to Euler discretization of the probability flow ODE in diffusion models, enabling partitioning networks into blocks that each handle specific noise-level ranges and train independently via score matching. Key innovations: (1) Equi-probability partitioning — divide noise range by equal cumulative probability mass (not uniform spacing) to ensure balanced learning difficulty across blocks; (2) Independent block training — each block trains with gradients for only L/B layers, achieving B× memory reduction for ALL components (parameters, gradients, optimizer states, activations); (3) Systematic conversion recipe for transformer architectures — partition layers, assign noise ranges, add noise conditioning. Experimental results across diverse architectures while matching/exceeding end-to-end performance: ViT (CIFAR-100: 59.30% vs 60.25%, 3× memory, vastly outperforms Forward-Forward 7.85%), DiT (ImageNet FID 9.00 vs 9.01, 3× training+inference memory), Masked Diffusion (text8: 1.45 vs 1.56 BPC — better), Autoregressive LMs (comparable MAUVE, 4× memory), Recurrent-depth (Huginn: 0.70 vs 0.49 MAUVE while eliminating 32 iterations). Surprising finding: moderate partitioning (B=2-3) sometimes outperforms end-to-end due to specialization-induced curriculum learning. Wall-time overhead minimal (~7% from noise conditioning). Composable with activation checkpointing. First method achieving continuous-time + block-wise + competitive performance. 高质量论文，理论扎实，实验全面，影响深远。

创建的页面：[[source-diffusionblocks]], [[diffusionblocks]], [[block-wise-training]], [[residual-connections-as-diffusion]], [[equi-probability-noise-partitioning]], [[memory-efficient-training]], [[activation-checkpointing]]
更新的页面：[[edm]], [[dit]], [[index]], [[log]]

## [2026-06-15] ingest | PAST — Primary-Auxiliary Spatio-Temporal Network for Traffic Time Series Imputation (PVLDB)

Ingest PAST paper (Hanwen Hu, Zimo Wen, Shiyou Qian, Jian Cao; Shanghai Jiao Tong University; PVLDB, arXiv:2511.13414, 2025; code: github.com/Hanwen-Hu/PAST). PAST is a traffic time series imputation model that disentangles spatio-temporal patterns into primary (internal data relationships) and auxiliary (external features like timestamps and node attributes). Core innovations: (1) Graph-Integrated Module (GIM) — pure GNN with dynamic directed temporal graphs, interval-aware dropout, and multi-order spatial convolutions for primary pattern extraction; (2) Cross-Gated Module (CGM) — bidirectional sigmoid+tanh gating on temporal and spatial embeddings for auxiliary pattern extraction; (3) Ensemble self-supervised training framework (GBDT-inspired residual fitting). Evaluated on METR-LA, PeMS-Bay, LargeST-SD across 27 missing conditions vs 7 baselines: up to 26.2% RMSE reduction and 31.6% MAE reduction in block missing scenarios.

创建的页面：[[source-past]], [[past]], [[primary-auxiliary-patterns]], [[interval-aware-dropout]], [[cross-gated-mechanism]]
更新的页面：[[index]], [[log]]

## [2026-06-15] ingest | STD-PLM — Understanding Both Spatial and Temporal Properties of Spatial-Temporal Data with PLM (AAAI 2025)

Ingest STD-PLM paper (Yiheng Huang, Xiaowei Mao, Shengnan Guo, Yubin Chen, Junfeng Shen, Tiankuo Li, Youfang Lin, Huaiyu Wan; Beijing Jiaotong University; AAAI 2025; code: github.com/Hyheng/STD-PLM). STD-PLM is a unified PLM-based framework for both spatial-temporal forecasting and imputation, using GPT-2 backbone (first 3 layers) with LoRA fine-tuning. Core innovations: (1) Spatial-Temporal Tokenizer — generates tokens from both spatial (node-level) and temporal (system-level) dimensions, a first among PLM-based ST models; (2) Topology-Aware Node Embedding — uses Laplacian eigenvector embeddings for inductive cross-graph transfer; (3) Sandglass Attention (SGA) — precoder-decoder attention module that aggregates N node tokens into M region tokens (M<N) then recovers, capturing high-order correlations while reducing compute; (4) Unified forecasting+imputation in one model with mask tokens for missing awareness. On PEMS03/04/07/08: SOTA or runner-up for forecasting, SOTA for imputation (RM 70% + CM 70%). Remarkable few-shot: 5% training data matches full LSTM, 20% surpasses full ASTGCN. Zero-shot cross-dataset transfer maintains acceptable accuracy.

创建的页面：[[source-std-plm]], [[std-plm]], [[sandglass-attention]], [[spatial-temporal-tokenizer]], [[topology-aware-node-embedding]]
更新的页面：[[index]], [[log]], [[time-llm]], [[nuwats]]

## [2026-06-10] ingest | TEAM — Topological Evolution-aware Framework for Traffic Forecasting (PVLDB 2024)

Ingest TEAM paper (Duc Kieu, Tung Kieu, Peng Han, Bin Yang, Christian S. Jensen, Bac Le; U. of Science HCM/Aalborg U/UESTC/ECNU; PVLDB 18(2): 265-278, 2024; code: github.com/kvmduc/TEAM-topo-evo-traffic-forecasting). TEAM is the first framework for traffic forecasting on evolving road networks. Core innovations: (1) Problem formalization — traffic forecasting as graph snapshot sequence with add/remove nodes and edges; (2) CAST — hybrid Conv+Attention architecture (ChebNetII + GAT + dilated TCN + temporal attention) with doubly residual stacks for efficient learning on small-scale incremental data; (3) Continual learning module — Wasserstein/EMD-based node stability measurement, dual buffers (consolidation Bc + update Bu), elastic weight consolidation. On PEMS03-Evolve and PEMS04-Evolve (7-month evolution), TEAM achieves 4× faster training than full retraining while maintaining competitive accuracy. First work to handle both RN expansion and shrinkage with rehearsal-based continual learning for regression. PVLDB 2024 published paper — confidence: high.

Created pages: [[source-team]], [[team]], [[evolving-rn-traffic-forecasting]]
Updated pages: [[traffic-forecasting]], [[index]], [[log]]

## [2026-06-10] ingest | GraphSparseNet — A Novel Method for Large Scale Traffic Flow Prediction (PVLDB 2025)

Ingest GraphSparseNet paper (Weiyang Kong, Kaiqi Wu, Sen Zhang, Yubao Liu; Sun Yat-Sen University; PVLDB 18(7): 2295-2307, 2025; code: github.com/PolynomeK/GSNet). GSNet is a scalable GNN framework that replaces full N×N adjacency matrix learning with low-dimensional (C×C) compressed graph operations. Core innovations: (1) Theoretical proof (Theorem 3.1) that rank-C adjacency can be equivalently expressed by two small matrices K and U; (2) Feature Extractor — compress-decompress pipeline based on node embeddings for node feature learning; (3) Relational Compressor — compress input to C-dim → concatenate coefficient U → feature fusion via K → decompress, all O(N). Evaluated on 4 datasets (up to 8,600-node CA) vs 13 baselines. On CA: SOTA MAE 19.76, 3.51× faster training than BigST, 64-70× faster than GWNet/AGCRN. Ablation confirms RC module and K matrix are most critical. PVLDB 2025 published paper — confidence: high.

Created pages: [[source-graphsparsenet]], [[graphsparsenet]], [[low-dimensional-graph-adjacency]]
Updated pages: [[traffic-forecasting]], [[index]], [[log]]

## [2026-06-10] ingest | BiST — A Lightweight and Efficient Bi-Directional Model for Spatiotemporal Prediction (PVLDB 2025)

Ingest BiST paper (Jiaming Ma, Binwu Wang, Pengkun Wang, Zhengyang Zhou, Xu Wang, Yang Wang; USTC; PVLDB 18(6): 1663-1676, 2025; code: github.com/PoorOtterBob/BiST). BiST is a lightweight bidirectional spatiotemporal prediction model that challenges the input-label consistency assumption of existing STGNNs. Core innovations: (1) Spatiotemporal dynamics theory via GMRF proving optimal prediction = base prediction + diffusion-smoothed correction term; (2) Bidirectional architecture — forward MLP-only process for base prediction + backward residual correction process with label representations; (3) Residual decoupling module decomposing features into context (virtual clusters) and personalized features; (4) Adaptive diffusion kernel for residual smoothing. Evaluated on 13 datasets (up to 16,972-node XTraffic, 20-year XXLTraffic) vs 26 baselines — 8.13% improvement over SOTA with only 1.86% training time and 7.36% memory. Excels at handling sudden data surges and plummets (spatiotemporal deviation). PVLDB 2025 published paper — confidence: high.

Created pages: [[source-bist]], [[bist]], [[spatiotemporal-deviation]], [[bidirectional-spatiotemporal-prediction]]
Updated pages: [[traffic-forecasting]], [[index]], [[log]]

## [2026-06-08] ingest | Swift — An Autoregressive Consistency Model for Efficient Weather Forecasting (arXiv 2025)

Ingest Swift paper (Jason Stock, Troy Arcomano, Rao Kotamarthi; Argonne National Laboratory; arXiv:2509.25631, Sep 2025; code: github.com/stockeh/swift). Swift is the **first autoregressive consistency model for probabilistic weather forecasting**, achieving 39× faster inference than diffusion baselines with 75-day stable forecasts. Core innovations: (1) Temporal consistency model — applies TrigFlow-based continuous-time CM to autoregressive weather rollouts, reducing NFE from 20–40 to 1 per step; (2) CRPS autoregressive finetuning — first use of continuous ranked probability score loss through multi-step (K=1–8) rollouts to calibrate ensemble forecasts from a consistency model, balancing accuracy and ensemble dispersion; (3) 225M Swin Transformer with shifted windows, adaLN modulation, and dynamic time intervals (δi ∼ U{6, 12, 24}) for training regularization. Two-stage training: Muon optimizer for consistency pretraining (15M images) + AdamW for CRPS finetuning (5M images). Evaluated on ERA5 (WeatherBench 2) at 1.40625° resolution: 4 surface + 5 atmospheric variables × 13 pressure levels. Results: competitive with IFS ENS, underdispersive but stable to 75 days, captures realistic tropical cyclone tracks (Hurricane Laura), reproduces equatorial wave modes in Hovmöller diagrams, models seasonal cycles correctly. arxiv preprint — confidence: medium.

Created pages: [[source-swift]], [[swift]], [[autoregressive-consistency-models]], [[crps-autoregressive-finetuning]]
Updated pages: [[consistency-models]], [[generative-time-series-forecasting]], [[diffusion-models]], [[probability-flow-ode]], [[index]], [[log]]

## [2026-06-08] ingest | MMCKM — Micro-Macro Coupled Koopman Modeling on Graph for Traffic Flow Prediction (ICLR 2026 Poster)

Ingest MMCKM paper (ICLR 2026 Poster, accepted). MMCKM is the first framework to unify microscopic vehicle trajectory prediction and macroscopic traffic density evolution within a single Koopman operator-based architecture on dynamic vehicle graphs. Core innovations: (1) Vehicle-Centric Graph PDE — Lagrangian discretization of LWR advection-diffusion traffic flow equation directly onto vehicles as graph nodes, with constructive parameterization guaranteeing skew-symmetric advection (energy-preserving) and PSD diffusion (entropy-producing). This preserves high-frequency vehicle-level perturbations that Eulerian grid methods inherently lose. (2) Unified History-Free Koopman Modeling — both macro density and micro trajectory dynamics are lifted to linear observation spaces and evolved by time-invariant Koopman operators from a single snapshot, eliminating trajectory tracking overhead. Spectral alignment loss couples Koopman eigenvalues to PDE operator spectra (diffusion ↔ magnitude, advection ↔ rotation). (3) Physics-Guided Multi-Regime Micro Dynamics — Intent Discriminator (MoE) selects among 5 parameter-bounded Koopman operators (free flow, car-following, lane changing, merging, emergency) with distinct spectral radii, oscillation frequencies, and actuation bounds. CrossAttention-based Koopman control injects macro flow with ISS stability guarantees (no unbounded error growth). Evaluated on NGSIM and HighD: history-free trajectory prediction matches history-dependent SOTA (BAT, MS-STGCN, Vit-Traj), outperforms CV at all horizons (1–5s). Optimal operator interval 0.4s on HighD (ADE=1.65). Ablation: diffusion term critical (removal degrades macro 2.9–4.6%), Intent Discriminator 29% improvement at 1s, Koopman control 37% error reduction at 5s. KDE bandwidth sensitivity analysis reveals diffusion is only beneficial with physically meaningful density gradients. ICLR 2026 accepted paper — confidence: high.

Created pages: [[source-mmckm]], [[mmckm]], [[vehicle-centric-graph-traffic-pde]], [[micro-macro-coupled-koopman-modeling]], [[intent-discriminator-koopman]]
Updated pages: [[traffic-forecasting]], [[index]], [[log]]

## [2026-06-08] ingest | SSF — Spectral Sheaf Filtering: A Topological Approach to Spatio-Temporal Modeling (ICLR 2026 under review)

Ingest SSF paper (Anonymous authors, under double-blind review at ICLR 2026; code: github.com/anonymous-submisssion/SSF). SSF is the first framework to bridge cellular sheaf theory (algebraic topology) with spectral graph filtering for spatio-temporal traffic forecasting. Core innovations: (1) Cellular Sheaf Construction — assigns stalk vector spaces and learnable restriction maps to graph edges, encoding context-dependent, non-uniform information propagation that addresses fundamental GNN limitations; (2) Sheaf Laplacian — generalizes the combinatorial graph Laplacian, incorporating edge-specific transformation semantics; (3) Heat Kernel Spectral Filtering — eigendecomposition of sheaf Laplacian ($L_F = U\Lambda U^T$) followed by $e^{-\alpha\lambda}$ filtering that suppresses high-frequency noise while preserving low-frequency structural patterns. Evaluated on 5 benchmarks (METR-LA, PEMS-BAY, PEMS04, PEMS08, NAVER-Seoul) across 15/30/60min horizons, achieving SOTA on all, with dramatic long-horizon gains — NAVER-Seoul MAPE 1.03% at 15min vs. best baseline 8.32%. Ablation: spectral filtering is critical (removing it causes RMSE 20.72 vs 3.89 at 60min on NAVER-Seoul); optimal $k=3$ eigenvalues; stalk dimension $d$ trades accuracy for computation. Theoretical contribution: Theorem 1 proves sheaf Laplacian eigendecomposition properties, extending spectral graph theory to sheaf setting. Under review — confidence: medium.

Created pages: [[source-ssf]], [[ssf]], [[cellular-sheaf]], [[sheaf-laplacian]]
Updated pages: [[traffic-forecasting]], [[over-smoothing-in-gnns]], [[index]], [[log]]

## [2026-06-08] ingest | STBP — A General Spatio-Temporal Backbone with Scalable Contextual Pattern Bank for Urban Continual Forecasting (ICLR 2026)

Ingest STBP paper (Aoyu Liu, Yaying Zhang; Tongji University; ICLR 2026 Poster; code: github.com/Aoyu-Liu/STBP). STBP proposes a continual spatio-temporal forecasting (CSTF) framework that pairs a frozen general-purpose backbone with a dynamically expanding contextual pattern bank. Core innovations: (1) Contextual Pattern Bank — three-component parametric memory (gating/scaling/attention key) that autonomously distinguishes node relevance and heterogeneity, expanding via concatenation as new nodes arrive; (2) Dual-Stream Linear Graph Attention (DLGA) — random-feature linear attention reducing O(N²)→O(N) with pattern bank parameters as additional keys; (3) FreNet — frequency-domain network extracting stable low-frequency components via FFT+learnable embedding. After initial joint training, backbone is frozen permanently; only pattern bank expands and fine-tunes. Evaluated on PEMS-Stream (7 periods), CA-Stream (4 periods, +254% node explosion), AIR-Stream (4 periods) vs 9 baselines. SOTA: 21.44%/21.93%/2.35% MAE reduction over EAC on PEMS/CA/AIR. Few-shot (10% data): MAE 13.58/17.11 on PEMS/CA. Efficiency comparable to lightweight CSTF methods despite richer backbone. Explicitly positions fixed-backbone+expandable-bank as stepping stone toward cross-domain ST foundation models.

Created pages: [[source-stbp]], [[stbp]], [[contextual-pattern-bank]], [[continual-spatio-temporal-forecasting]]
Updated pages: [[traffic-forecasting]], [[spatio-temporal-foundation-model]], [[index]], [[log]]

## [2026-06-08] ingest | PatchSTG — Efficient Large-Scale Traffic Forecasting with Transformers: A Spatial Data Management Perspective (KDD 2025)

Ingest PatchSTG paper (Yuchen Fang, Yuxuan Liang, Bo Hui, Zezhi Shao, Liwei Deng, Xu Liu, Xinke Jiang, Kai Zheng; UESTC/HKUST-GZ/Auburn/ICT-CAS/NUS/PKU; KDD 2025; code: github.com/LMissher/PatchSTG). PatchSTG is the first framework to bridge KDTree spatial data management with Transformer patching for irregularly distributed traffic points. Core innovations: (1) Leaf KDTree — a novel KDTree variant ensuring all points land in leaf nodes, enabling balanced, non-overlapping spatial partitioning via BFS traversal; (2) Irregular Spatial Patching — three-stage pipeline: leaf KDTree → cosine-similarity padding → subtree backtracking, producing equal-occupancy patches with preserved spatial locality; (3) Dual Attention Encoder — interleaved depth attention (within-patch local) and breadth attention (cross-patch global) for efficient dynamic spatial modeling without information loss. Complexity O(max(P,R)·M·d) vs O(N²d) for dot-product methods. Evaluated on LargeST (SD 716 / GBA 2,352 / GLA 3,834 / CA 8,600 nodes, 12→12 forecasting) vs 10 baselines. SOTA on all four datasets. Up to 10× training speedup and 4× memory reduction on CA vs D2STGNN/DSTAGNN. Leaf KDTree is the most critical component; METIS and KMeans alternatives fail. PatchSTG is the only efficient dynamic spatial paradigm that simultaneously achieves no information loss, interpretability, and domain knowledge incorporation.

Created pages: [[source-patchstg]], [[patchstg]], [[irregular-spatial-patching]], [[leaf-kdtree]]
Updated pages: [[traffic-forecasting]], [[large-scale-spatial-temporal-graph]], [[index]], [[log]]

## [2026-06-08] ingest | CRAFT — Cross City Traffic Flow Generation via Retrieval Augmented Diffusion Model (NeurIPS 2025)

Ingest CRAFT paper (Yudong Li, Jingyuan Wang*, Xie Yu, Peiyu Wang; Beihang University; Qian Huang; Huawei; NeurIPS 2025; code: github.com/lyd1881310/CRAFT). CRAFT is a DDPM-based diffusion model for zero-shot cross-city traffic flow generation, the first work explicitly targeting this task. Core innovations: (1) Geographic Feature Alignment (GFA) — two complementary losses: Traffic Flow Alignment (TFA) aligns geographic representations with flow patterns, and Cross-City Alignment (CCA) uses optimal transport to project similar regions across cities into proximity without requiring explicit correspondence labels; (2) Retrieval-based Condition Augmentation (RCA) — retrieves similar historical flow patterns from source cities based on geo-representation similarity + temporal matching (month/day/hour), then aggregates via self-attention to augment diffusion conditions. Both modules are lightweight plug-ins requiring no backbone modifications. Evaluated on 4 real-world bicycle-sharing datasets (Chicago, DC, Toronto, NYC) in leave-one-out cross-city setup vs 8 baselines (GMEL, DFG, KSTDiff, CGAN, Diffwave, DiT, DDPM, CVAE). SOTA zero-shot: 59.7% improvement over baseline average, 22.5% over second-best GMEL, 61.5% over ordinary DDPM. Downstream utility: only 10.4% avg degradation vs. training on real data. Ablation: GFA most critical component (domain shift is dominant challenge), temporal embedding largest contributor within RCA. TFA+CCA t-SNE analysis confirms alignment. Sensitivity robust (max 8.8% fluctuation). Long-horizon (up to T=168): CRAFT most stable. Authors from Jingyuan Wang's lab at Beihang (same group as BIGCity, GTG, PDformer, HiFiNet).

Created pages: [[source-craft]], [[craft]], [[geographic-feature-alignment]], [[retrieval-based-condition-augmentation]], [[cross-city-traffic-flow-generation]]
Updated pages: [[traffic-forecasting]], [[spatio-temporal-foundation-model]], [[diffusion-models]], [[index]], [[log]]

Ingest UoMo paper (Chai, Zhang, Qi, Qiu, Li; Tsinghua University + China Mobile; KDD 2025 ADS Track, arXiv:2410.15322; code: github.com/tsinghua-fib-lab/UoMo). UoMo is the first universal foundation model for mobile traffic forecasting, unifying short-term prediction, long-term prediction, and distribution generation under a transformer-based diffusion model with task-oriented masking and contrastive context alignment. Evaluated on 9 real-world datasets (7 Chinese cities + Munich, Germany + Hangzhou) vs 13 baselines; avg 27.85% RMSE improvement in long-term prediction, 18.57% in short-term, 15.6% in generation. Deployed in production on China Mobile's Jiutian platform (Nanning, Guangxi): +25.3% served users in BS deployment, -40.7% equipment depreciation in BS sleep control. Scaling analysis: 5M-200M parameter variants, diminishing returns beyond 100M at fixed data size.

Created pages: [[source-uomo]], [[uomo]], [[jiutian-platform]], [[mobile-traffic-forecasting]], [[masked-diffusion-pre-training]], [[contrastive-diffusion-alignment]]
Updated pages: [[traffic-forecasting]], [[spatio-temporal-foundation-model]], [[index]], [[log]]

## [2026-06-08] ingest | UrbanMind — Urban Dynamics Prediction with Multifaceted Spatial-Temporal Large Language Models (KDD 2025)

Ingest UrbanMind paper (Anonymous, KDD 2025, August 3-7, Toronto; code: github.com/Yliu1111/UrbanMind). UrbanMind is a multifaceted spatio-temporal LLM for urban dynamics prediction that integrates three key innovations: (1) Muffin-MAE — a dual-encoder masked autoencoder with temporal (p_t=0.33), spatial (p_s=0.25), and global masking that captures inter-correlated dependencies across multiple urban dynamics (speed, inflow, demand); (2) Semantic-aware prompting with selective LLaMA3 fine-tuning — frozen early layers, query-only (W_q) updates in later layers, preserving pretrained LLM knowledge; (3) Test-time adaptation — a masked reconstruction mechanism with a shared-weight reconstructor G that adapts to distributional shifts at inference by recovering masked LLM embeddings through few-epoch updates. Evaluated on 9 datasets (3 cities — Shenzhen/Xi'an/Chengdu × 3 dynamics — traffic speed/taxi inflow/travel demand) vs 11 baselines (DYffusion, TGC-LSTM, GCRN, GAGCN, GATGPT, GCNGPT, ST-LLM, TPLLM, LLaMA3, STG-LLM, UrbanGPT). SOTA in both zero-shot and standard prediction. Key results: 8.5% lower MAE than UrbanGPT in Shenzhen→Xi'an cross-city transfer; ablation confirms Muffin-MAE is the most critical component; temporal masking ratio 0.33 and spatial masking ratio 0.25 are optimal; more multifaceted dynamics consistently improve RMSE. Training: 70.9s/epoch; test-time adaptation: 16.5s/epoch. Support: Yanhua Li (NSF IIS-1942680/CNS-1952085/DGE-2021871), Jun Luo (ITF ITP/012/25LP).

创建的页面：[[source-urbanmind]], [[urbanmind]], [[muffin-mae]], [[test-time-adaptation-st]]
更新的页面：[[urbangpt]], [[urbanpg]], [[spatio-temporal-foundation-model]], [[index]], [[log]]

## [2026-06-08] ingest | CoGenCast — A Coupled Autoregressive–Flow Generative Framework for Time Series Forecasting (ICML 2026)

Ingest CoGenCast paper (Yaguo Liu, Mingyue Cheng, Daoyu Wang, Xiaoyu Tao, Qi Liu; USTC State Key Laboratory of Cognitive Intelligence; ICML 2026, arXiv:2602.03564). CoGenCast is the first hybrid generative framework that couples pre-trained LLMs (Qwen3) with flow-matching mechanism for time series forecasting. Core innovations: (1) Reconfigures decoder-only LLMs into encoder-decoder backbone via attention topology modification only — bidirectional encoder for context understanding + causal decoder for autoregressive generation; (2) Continuous flow-matching mechanism conditioned on LLM-generated autoregressive representations — denoising decoder predicts interval-conditioned average velocity; (3) JVP-corrected optimization objective explicitly penalizes velocity curvature, enabling one-step generation (NFE=1). Evaluated on 10 benchmarks vs 8 baselines (LLM4TS, Time-LLM, FlowTS, CDPM, CSDI, TimeDART, PatchTST, Autoformer). ~11% MSE reduction vs LLM baselines, ~7% vs transformer baselines. Linear noise scheduler significantly outperforms cosine. Code: github.com/liuyaguo/_CoGenCast.

创建的页面：[[source-cogencast]], [[cogencast]], [[hybrid-llm-flow-matching-forecasting]], [[one-step-flow-generation]], [[average-velocity-modeling]]
更新的页面：[[flow-matching]], [[generative-time-series-forecasting]], [[sundial]], [[time-llm]], [[index]], [[log]]

## [2026-06-08] ingest | Sundial — A Family of Highly Capable Time Series Foundation Models (ICML 2025)

Ingest Sundial paper (Yong Liu\*, Guo Qin\*, Zhiyuan Shi, Zhi Chen, Caiyin Yang, Xiangdong Huang, Jianmin Wang, Mingsheng Long; Tsinghua University, BNRist; ICML 2025, arXiv:2502.00816v4). Sundial is the first family of native and flexible time series foundation models, using Flow Matching-based TimeFlow Loss for generative pre-training on continuous-valued time series without discrete tokenization or parametric priors. Core innovations: (1) TimeFlow Loss — a parameterized flow-matching training objective for autoregressive Transformers to learn per-patch predictive distributions and sample flexibly; (2) Sundial model family (32M/128M/444M) with enhanced Transformer (RoPE, Pre-LN, FlashAttention, KV Cache, multi-patch prediction); (3) TimeBench — a 1.032 trillion time point pretraining corpus spanning finance, IoT, meteorology, and healthcare. Key results: SOTA zero-shot on TSLib (8 wins, avg MSE 7.57% better than Time-MoE), GIFT-Eval MASE #1 CRPS #2 across 23 datasets, FEV Leaderboard outperforms 70% of supervised methods, 35× faster inference than Chronos. Key findings: continuous patch tokenization > discrete tokenization; TimeFlow > diffusion > MSE for probabilistic forecasting; generative modeling mitigates mode collapse causing over-smooth predictions from MSE; test-time calibration via more samples/steps without retraining. Code: github.com/thuml/Sundial. Checkpoints: huggingface.co/thuml/sundial-base-128m.

创建的页面：[[source-sundial]], [[sundial]], [[timeflow-loss]], [[timebench]]
更新的页面：[[flow-matching]], [[generative-time-series-forecasting]], [[timesfm]], [[chronos]], [[patch-based-tokenization]], [[index]], [[log]]

## [2026-06-08] ingest | FlowTS — Time Series Generation via Rectified Flow (arXiv 2025)

Ingest FlowTS paper (Yang Hu, Xiao Wang, Zezhen Ding et al.; Westlake University, UW, HKUST, USTC, KTH, UNC Chapel Hill; arXiv:2411.07506v3, Feb 2025). FlowTS is the first model to apply rectified flow to time series generation, replacing diffusion models' iterative ODE/SDE solvers with straight-line transport in probability space. Core innovations: (1) ODE-based rectified flow learning geodesic paths with exact linear trajectory simulation; (2) adaptive sampling strategy inspired by exploration-exploitation trade-off, using $t^k$ scaling factor to balance noise adaptation and precision; (3) trend-seasonal decomposition (Trend Synthetic Layers + Fourier Synthetic Layers) for explicit periodic/long-term pattern modeling; (4) attention register tokens for global context aggregation; (5) Rotary Position Embedding (RoPE) for temporal position encoding; (6) seamless unconditional-to-conditional adaptation without retraining. Architecture: encoder-decoder Transformer with N encoder + M decoder blocks. Evaluated on 6 datasets: Stocks, ETTh, Energy, fMRI, Sines, MuJoCo (unconditional) + Solar, MuJoCo (conditional). Key results: unconditional Context-FID 0.019 (Stocks) and 0.011 (ETTh) vs previous best 0.067/0.061; solar forecasting MSE 213 (43.2% improvement over previous best 375); MuJoCo imputation MSE 7e-5 at 70% missing (74.1% reduction vs Diffusion-TS). Only 30 sampling steps (N=30) and 2,500 training iterations to surpass Diffusion-TS at 200 steps + 10,000 iterations. Ablation confirms RoPE (50k freq) + 128 attention registers as optimal combination. Code: github.com/UNITES-Lab/FlowTS.

创建的页面：[[source-flowts]], [[flowts]], [[rectified-flow-for-time-series]], [[adaptive-sampling-flow-matching]]
更新的页面：[[flow-matching]], [[generative-time-series-forecasting]], [[tsflow]], [[rectified-flow]], [[index]], [[log]]

## [2026-06-08] ingest | TSFlow — Flow Matching with Gaussian Process Priors for Probabilistic Time Series Forecasting (ICLR 2025)

Ingest TSFlow paper (Marcel Kollovieh, Marten Lienen, Leo Schwinn, David Lüdke, Stephan Günnemann; TU Munich; ICLR 2025, arXiv:2410.03024v2). TSFlow is the first Conditional Flow Matching (CFM) model for probabilistic time series forecasting. Core innovations: (1) Gaussian Process priors (SE/OU/PE kernels) instead of isotropic Gaussian to align prior distribution with temporal structure; (2) mini-batch optimal transport couplings for straighter probability paths; (3) dual conditioning strategies: unconditional model conditioned via Langevin dynamics (CPS) + guidance at inference, and conditional model with GP regression prior trained directly. Architecture: DiffWave-style with S4 layers, 3 residual blocks, ~176k params, Euler ODE 32 steps. Evaluated on 8 univariate datasets (Electricity, Exchange, KDDCup, M4-Hourly, Solar, Traffic, UberTLC, Wikipedia). Key results: SOTA CRPS on 6/8 datasets, GP priors outperform isotropic prior even at 4 NFE vs 16 NFE, PE kernel best for unconditional (LPS 6/8 datasets), OU kernel best for conditional forecasting. Code: github.com/marcelkollovieh/TSFlow.

创建的页面：[[source-tsflow]], [[tsflow]], [[gaussian-process-prior-flow-matching]], [[conditional-prior-sampling]]
更新的页面：[[flow-matching]], [[generative-time-series-forecasting]], [[index]], [[log]]

## [2026-06-08] ingest | SADI — Self-attention-based Diffusion Model for Time-series Imputation in Partial Blackout Scenarios (AAAI 2025)

Ingest SADI paper (Islam, Tadepalli & Fern; Oregon State University; AAAI 2025, arXiv:2503.01737). SADI is a two-stage self-attention diffusion model for multivariate time series imputation that introduces the "partial blackout" missingness framework — where a subset of features is missing for consecutive time steps — unifying random missing, interpolation, complete blackout, and forecasting as special cases. Core innovations: (1) FDE (Feature Dependency Encoder) — 1-D dilated convolution + self-attention on feature dimension to capture time-aware feature correlations; (2) GTA (Gated Temporal Attention) — self-attention-based residual blocks (inspired by DiffWave/WaveNet) with GLU activation to model non-local temporal dependencies; (3) Two-stage imputation with learnable weighted combination — second GTA block refines first-stage imputation with noise data reintroduced as grounding signal, combined via attention-weight-derived dynamic coefficients. Two training strategies: SADI-RM (random missing) and SADI-MPB (mixed partial blackout: RM pre-training → alternating RM+PB fine-tuning). SOTA on all 4 datasets (AgAID, Air Quality, Electricity, NACSE) across all missing-feature counts in MSE and CRPS, outperforming CSDI, BRITS, SAITS, and MICE. Key finding: SADI handles high-dimensional datasets (370 Electricity features, 352 NACSE features) without reducing channels, while CSDI fails due to GPU memory constraints. Ablation confirms FDE critical for high-feature-correlation datasets (NACSE, Electricity), two-stage weighted combination essential. Code not public (anonymous.4open.science).

创建的页面：[[source-sadi]], [[sadi]], [[partial-blackout]], [[feature-dependency-encoder]], [[gated-temporal-attention]], [[two-stage-imputation]], [[mixed-partial-blackout-training]]
更新的页面：[[csdi]], [[cofill]], [[index]], [[log]]

## [2026-06-08] ingest | SSD-TS — Exploring the Potential of Linear State Space Models for Diffusion Models in Time Series Imputation (KDD 2025)

Ingest SSD-TS paper (Hongfan Gao et al., ECNU; KDD 2025, arXiv:2410.13338). SSD-TS is the first work to use the Mamba selective state space model as the denoising backbone in a conditional diffusion model for probabilistic time series imputation. Core innovations: (1) Replaces Transformer/S4 attention backbones with Mamba-based PNM (Parallel Mamba Block) as the core computation unit in DDPM noise prediction; (2) BAM (Bidirectional Attention Mamba) — bidirectional Mamba with integrated temporal attention for intra-channel dependency modeling; (3) CMB (Channel Mamba Block) — unidirectional Mamba on the channel dimension for inter-channel dependency modeling, shown superior to SENet-style channel attention; (4) SMM (Sequential Mamba Module) stacking BAM+CMB pairs. Two theoretical advantages over attention backbones: content-independent parameter updates (avoiding misleading attention weights from noisy input) and controllable frequency response via SSM transfer function. Linear complexity O(NCL) vs Transformer O(CL²). SOTA on MuJoCo (65.8% MSE improvement over SSSD at 90% missing), PhysioNet (best RMSE at all 3 missing rates), AQI (2nd best), and ETTm1 forecasting. Best CRPS in 3/4 probabilistic tasks. 87.57M params but 1.6× faster inference and 2.5× lower GPU memory than Transformer-backbone variant. Ablation confirms all three components essential; temporal attention has largest impact; CMB with Mamba >> Channel Attention. Code: github.com/decisionintelligence/SSD-TS.

创建的页面：[[source-ssdts]], [[ssd-ts]], [[bam]], [[cmb]]
更新的页面：[[mamba]], [[s-mamba]], [[csdi]], [[index]], [[log]]

## [2026-06-08] ingest | DiTS — Multimodal Diffusion Transformers Are Time Series Forecasters (arXiv 2602)

Ingest DiTS paper (Haoran Zhang*, Haixuan Liu*, Yong Liu*, Yunzhong Qiu, Yuxuan Wang, Jianmin Wang, Mingsheng Long; Tsinghua University; arXiv:2602.06597, Feb 6 2026). DiTS is a flow-matching-based probabilistic time series forecasting framework that adapts the Multimodal Diffusion Transformer (MM-DiT) architecture to multivariate time series. Core innovations: (1) Dual-stream MM-DiT backbone treating endogenous and exogenous variates as distinct modalities with independent processing streams and joint attention interaction; (2) Orthogonal dependency decomposition into Time Attention (intra-variate temporal dynamics, shared across streams) and Variate Attention (inter-variate cross-covariate modeling via joint attention with per-stream QKV projections); (3) Adaptive modulation via global conditioning embedding Z_y = covariate mean pooling + sinusoidal timestep, modulating all sub-layers through AdaLN scale/shift/gate parameters; (4) Flow matching paradigm with rectified flow (5-step Log-Normal sampling) replacing DDPM for efficient probabilistic generation. SOTA on FEV-Bench (WQL 0.070, MASE 0.601 — #1 among 11 models including zero-shot foundation models Chronos-2, Moirai-2.0, Sundial-Base), EPF deterministic forecasting (avg MSE 0.274, 10%+ improvement over TimeXer, especially dominant at 360-step horizon), and univariate LTSF (beats PatchTST on all 6 benchmarks). Key ablations: (a) DiTS attention (Joint + AdaLN) > TimeXer-style > iTransformer-style > Timer-XL-style; (b) DiTS conditioning (Joint attention + AdaLN) > Joint-only > Cross-only > AdaLN-only — the MM-DiT-style concurrent use of both is essential; (c) metric misalignment discovered: more inference steps (>5) increase MSE while CRPS stays flat, attributed to time series' low information density. Implemented PyTorch, single RTX 4090 (24GB). ⚠️ arXiv preprint — not yet peer-reviewed; code not public.

创建的页面：[[source-dits]], [[dits]], [[mm-dit-for-time-series]], [[dual-stream-attention-time-series]], [[flow-matching-forecasting]]
更新的页面：[[index]], [[log]]

## [2026-06-08] ingest | MiDDiR — Mixed Channel Dependency Diffusion Model with Retrieval Guidance for Time Series Forecasting (ICLR 2026 under review)

Ingest MiDDiR paper (Anonymous authors, under review at ICLR 2026). MiDDiR is a mixed channel dependency diffusion model that proposes two core innovations for probabilistic multivariate time series forecasting: (1) Mixed Channel Dependency — encoding historical time series in a channel-dependent manner (FC + multi-head attention) for informative cross-channel representation, while denoising in a channel-independent manner (DiT-like blocks with AdaLN) to decrease modeling complexity; (2) Retrieval Guidance — at inference time, retrieves similar historical patterns from the training set and analytically tilts the diffusion score estimation via exponential tilted distribution to enhance conditional sampling quality, especially for low-density regions of the data manifold. SOTA on 7 datasets (ETTh1/ETTh2/ETTm1/ETTm2/Electricity/Traffic/Weather) across 4 prediction lengths — CRPS avg 0.243 (surpassing NsDiff by ~21.9%), QICE avg 2.322 (surpassing TMDM by ~41.0%), MAE avg 0.336 (best among generative models). GIFT-Eval: MAPE #1 among non-fundamental models, MSE/NMRSE #3 of 39 total models. Ablation confirms CD encoding critical for high-dim (Traffic 862 channels: +10.8% MAE without CD), retrieval guidance most beneficial in high-dimensional settings. Retrieval overhead minimal: 0.054-0.176 ms per variable, 0.51%-0.86% extra sampling step time. ⚠️ Paper under review — not yet accepted; code not public.

创建的页面：[[source-middir]], [[middir]], [[mixed-channel-dependency]], [[retrieval-guidance]]
更新的页面：[[index]], [[log]]

Ingest TimeDiT paper (Defu Cao, Wen Ye, Yizhou Zhang, Yan Liu; USC; KDD 2025, arXiv:2409.02322). TimeDiT is the first model to unify DiT-style transformer backbone with diffusion probabilistic sampling as a time series proto-foundation model. Core innovations: (1) unified masking mechanism (random/block/stride/reconstruction) that enables a single model to handle forecasting, imputation, anomaly detection, and data generation without task-specific architecture changes; (2) physics-informed sampling via energy-based prior — PDE knowledge injected at inference time through Langevin dynamics with closed-form Boltzmann distribution solution (Theorem 3.1), requiring no model retraining; (3) AdaLN condition injection adapted for time series. Four model sizes (S 33M / B 130M / L 460M / XL 680M), pre-trained on Chronos dataset (~5B time points). SOTA zero-shot forecasting vs Moirai, SOTA uncertainty quantification with missing values/multi-resolution, zero-shot physics sampling surpasses fully trained baselines. Code not yet public.

创建的页面：[[source-timedit]], [[timedit]], [[timedit-masking]], [[timedit-physics-informed]]
更新的页面：[[diffusion-models]], [[dit]], [[timesfm]], [[index]], [[log]]

## [2026-06-08] ingest | StaTS — Spectral Trajectory Schedule Learning for Adaptive Time Series Forecasting with Frequency Guided Denoiser (arXiv 2603)

Ingest StaTS paper (Anonymous, arXiv 2603.00037, submitted concurrently with PAFM to ICML). StaTS proposes a diffusion forecasting framework that jointly optimizes noise scheduling and denoising through two components: STS (Spectral Trajectory Scheduler) learns data-adaptive noise schedules via frequency-domain regularized projected gradient descent; FGD (Frequency Guided Denoiser) estimates schedule-induced spectral distortion to modulate denoising strength. Core findings: (1) Learned schedules depart from standard monotonic templates, following a nonlinear pattern (sharp early rise → flat middle → steep end) that avoids over-compressing critical spectral information. (2) StaTS achieves SOTA CRPS (10.67%–17.43% improvement vs best baseline) and MAE on all 8 benchmarks (ECL, ILI, ETTh1/m1/m2, Traffic, SolarEnergy), with only 27 MB training memory (vs CSDI 3512 MB). (3) STS yield largest gains with small diffusion steps — T=10 reduces CRPS by 55.4% vs linear schedule on ETTm1. (4) Two theorems: PGD monotonic convergence to first-order stationarity (Thm 3.1), Lipschitz-stable forward drift under schedule updates (Thm 3.2). (5) STS converges to consistent schedule pattern regardless of initialization (linear/cosine/quadratic). SOTA in probabilistic time series forecasting with extremely low compute. Code: github.com/zjt-gpu/StaTS.

创建的页面：[[source-stats]], [[stats]], [[spectral-trajectory-scheduler]], [[frequency-guided-denoiser]]
更新的页面：[[diffusion-models]], [[nsdiff]], [[timegrad]], [[index]], [[log]]

## [2026-06-08] ingest | VisiFold — Long-Term Traffic Forecasting via Temporal Folding Graph and Node Visibility (arXiv 2026)

Ingest VisiFold paper (Zhiwei Zhang, Xinyi Du, Weihao Wang, Xuanchi Guo, Wenjuan Han; Beijing Jiaotong University / Beijing Normal University; arXiv 2603.11816). VisiFold addresses two critical bottlenecks in long-term traffic forecasting: snapshot-stacking inflation (resource overhead grows with time steps T) and cross-step fragmentation (temporal dependencies partitioned across separate snapshots). Core innovations: (1) Temporal Folding Graph (TFG) — collapses all attributes across T snapshots into a single token per node, compressing N×T×C input to N×T, eliminating the temporal module and cross-step message passing entirely; (2) Node Visibility — node-level masking (randomly hiding nodes from the encoder, following MAE design) + subgraph sampling (randomly partitioning remaining nodes into fixed-size subgraphs) serves as both efficiency mechanism and implicit regularizer; (3) VisiFold architecture — TFG → embedding fusion (spatial + time-of-day + day-of-week) → node visibility → Transformer encoder → MLP prediction head with Huber loss. SOTA on PEMS04, PEMS08, and SEATTLE across 24/36/48-step horizons vs. 12 baselines. Remarkable efficiency: ~7× training speedup and ~4× GPU memory saving vs STAEformer, inference <1s. Key finding: model maintains performance with up to 80% nodes masked (r=0.8), revealing substantial data redundancy. Spatial embeddings are the dominant accuracy driver; TFG >> spatial folding (SF). Node-level masking outperforms alternative strategies (AllZero/PartialZero/RandomValue). Subgraph interaction (leader tokens) and node-specific temporal embeddings provide no additional benefit. Code available at github.com/PlanckChang/VisiFold.

创建的页面：[[source-visifold]], [[visifold]], [[temporal-folding-graph]], [[node-visibility]]
更新的页面：[[ragc]], [[index]], [[log]]

## [2026-06-08] ingest | GAMMA-Net — GAT + Multi-Axis Mamba Interleaved for Traffic Forecasting (arXiv 2026)

Ingest GAMMA-Net paper (First Author et al., arXiv 2604.16859). GAMMA-Net introduces a novel interleaved GAT + multi-axis Mamba architecture for spatio-temporal traffic forecasting that addresses a persistent trilemma: no existing approach simultaneously offers efficient long-horizon memory, fully adaptive graph reasoning, and a lightweight footprint suitable for real-time ITS deployment. Core innovations: (1) Interleaved GAT-Mamba architecture — (GAT → Mamba_Temporal) × L → (GAT → Mamba_Spatial) × L with L=3, forming a closed-loop information flow where temporal understanding is distilled before each graph topology update and vice versa; (2) Dual-axis Mamba scans — temporal Mamba captures long-range dependencies with linear complexity while spatial Mamba disperses context-rich signals over the graph; (3) Dynamic graph re-weighting via GAT — suppresses obsolete influences (e.g., closed ramps) and amplifies emergent patterns (e.g., spill-back links) at each time step. SOTA on 6 benchmarks (METR-LA, PEMS-BAY, PEMS03/04/07/08) with up to 16.25% MAE reduction vs baselines. Ablation: removing both Mamba axes causes MAE to surge 44% (METR-LA) and 45% (PEMS-BAY) at 60min horizon. SVD analysis of state transition matrices confirms spatial component captures local dependencies while temporal component captures broader patterns. Code not yet public. Created source-summary, entity, and technique pages. Updated s-mamba and stgcn with cross-references.

创建的页面：[[source-gamma-net]], [[gamma-net]], [[interleaved-gat-mamba]]
更新的页面：[[s-mamba]], [[stgcn]], [[index]], [[log]]

## [2026-06-08] ingest | RSTIB-MLP — Information Bottleneck-guided MLPs for Robust Spatial-temporal Forecasting (ICML 2025)

Ingest RSTIB-MLP paper (Min Chen, Guansong Pang, Wenjun Wang, Cheng Yan; Tianjin University & SMU; ICML 2025). The paper addresses whether simple MLP networks can achieve robust spatial-temporal forecasting under noise while maintaining efficiency. Key contributions: (1) Identifies the dual noise effect — under the sliding window mechanism, noise harms both input and target ends simultaneously, causing faster feature variance degradation; (2) Proposes the Robust Spatial-Temporal Information Bottleneck (RSTIB) principle, theoretically generalizing RGIB by lifting the Z–X–Y Markov assumption, explicitly minimizing noisy information from both ends through interaction information I(X;Y;Z) decomposition; (3) Instantiates RSTIB on pure MLP networks (RSTIB-MLP) with analytical KL-divergence regularization bounds and data reparameterization; (4) Introduces a knowledge distillation training regime with noise impact indicator α̂_i to dynamically balance regularization per time series; (5) Comprehensive evaluation on six datasets (PEMS04/07/08, LargeST, Weather2K-R, Electricity) under 0%–50% noise ratios, achieving superior robustness-efficiency trade-off vs 10+ baselines including STGNNs (GWN, STG-NCDE, TrendGCN) and MLP models (STID, FreTS). Created source-summary, entity (rstib-mlp), concept (rstib), and technique (noise-impact-indicator) pages. Updated ltsf-linear and timemixer with RSTIB cross-references.

创建的页面：[[source-rstib-mlp]], [[rstib-mlp]], [[rstib]], [[noise-impact-indicator]]
更新的页面：[[ltsf-linear]], [[timemixer]], [[index]], [[log]]

## [2026-06-08] ingest | TESTAM — A Time-Enhanced Spatio-Temporal Attention Model with Mixture of Experts (ICLR 2024)

Ingest TESTAM paper (Hyunwook Lee, Seungmin Jin, Hyeshin Chu, Hongkyu Lim, Sungahn Ko; UNIST; ICLR 2024 Poster, accepted). TESTAM is the first MoE-based spatio-temporal attention model for traffic forecasting with three heterogeneous experts using different spatial modeling methods (identity matrix / learnable static graph / spatial attention), adaptively routed via memory-augmented gating networks. Core innovations: (1) time-enhanced attention — transfers attention domain from historical to future time steps, eliminating autoregressive error propagation; (2) memory-augmented gating with dual classification losses (worst-route avoidance + best-route selection) that solve the MoE routing freeze problem in regression; (3) in-situ spatial modeling — routing to the most appropriate spatial expert per traffic condition. SOTA on all 3 benchmarks (METR-LA, PEMS-BAY, EXPY-TKY), particularly strong on large-scale graphs (1,843-node EXPY-TKY) and non-recurring conditions. Only 224K params — fewest among all compared models. ICLR 2024 accepted paper. Created source-summary (source-testam), entity (testam), technique (time-enhanced-attention, memory-augmented-gating) pages. Updated traffic-forecasting with TESTAM reference.

创建的页面：[[source-testam]], [[testam]], [[time-enhanced-attention]], [[memory-augmented-gating]]
更新的页面：[[traffic-forecasting]], [[index]], [[log]]

## [2026-06-08] ingest | DPGNet — Dynamic Graph Prediction Network (ICLR 2026, under review)

Ingest DPGNet paper (Anonymous authors, under review at ICLR 2026). DPGNet is a spatiotemporal forecasting model with two core components: (1) AGL (Adaptive Graph Learner) — a plug-and-play dynamic graph generator using L stacked G-RNN units that combine self-attention with gating (update gate + reset gate) to capture time-varying implicit node relationships while suppressing weak connections; (2) ASL (Adaptive Season Learner) — a multi-scale temporal decomposition module that separates trend and seasonal components, extracts features via TCN (trend) and FFT→Linear→iFFT (seasonal), and constructs pattern-specific graphs per scale with bottom-up (seasonal) and top-down (trend) fusion. SOTA on 5 datasets (METR-LA, PEMS-Bay, PEMS08, Electricity, Weather) vs 5 baselines. AGL replacement experiments show 85% improvement rate across GWNet, PMC-GCN, STIDGCN, STGCN, WAVGCRN. Only 184K params — lowest among compared models. ⚠️ Paper under review — not yet accepted; findings preliminary. Created source-summary, entity (dpgnet), and technique (adaptive-graph-learner, adaptive-season-learner) pages. Updated gwnet and dcrnn with DPGNet cross-references.

创建的页面：[[source-dpgnet]], [[dpgnet]], [[adaptive-graph-learner]], [[adaptive-season-learner]]
更新的页面：[[gwnet]], [[dcrnn]], [[index]], [[log]]

## [2026-06-08] ingest | HEPHAESTUS — Hierarchical Periodic Heterogeneous Adaptive Spatio-Temporal Unified System (ICLR 2026, under review)

Ingest HEPHAESTUS paper (Anonymous authors, under review at ICLR 2026). HEPHAESTUS is a unified spatio-temporal traffic forecasting framework with three core innovations: (1) AMS-MoE — Adaptive Multi-Scale Mixture of Experts with Moving-Patch and noise-injected Top-K sparse routing for input-adaptive temporal scale selection (M=4 experts, K=2 optimal); (2) PTA — Periodic Temporal Attention with learnable daily (288 intervals) and weekly (2016 intervals) embedding matrices as queries; (3) HSA — Heterogeneous Spatial Attention with low-rank pattern library (r=8 optimal) and gated fusion balancing shared global vs. node-specific spatial patterns. SOTA on 6 benchmarks (METR-LA, PEMS-BAY, PEMS03/04/07/08) vs 15 baselines. 716K params, 5475MB GPU memory. Key insight: input-adaptive scale routing outperforms fixed multi-scale decomposition (TimeMixer/PathFormer). Ablation confirms AMS-MoE > PTA > HSA in importance. ⚠️ Paper under review — not yet accepted; findings preliminary. Created source-summary (source-hephestus), entity (hephestus), and technique (ams-moe, periodic-temporal-attention, heterogeneous-spatial-attention) pages. Updated phat and timemixer with cross-references.

创建的页面：[[source-hephestus]], [[hephestus]], [[ams-moe]], [[periodic-temporal-attention]], [[heterogeneous-spatial-attention]]
更新的页面：[[phat]], [[timemixer]], [[index]], [[log]]

## [2026-06-08] ingest | DST-Mamba — Decomposed Spatio-Temporal Mamba for Long-Term Traffic Prediction (AAAI 2025)

Ingest DST-Mamba paper (Sicheng He, Junzhong Ji, Minglong Lei; Beijing University of Technology; AAAI 2025). DST-Mamba is a decomposed spatio-temporal Mamba framework for long-term traffic prediction that addresses the spatio-temporal entanglement problem overlooked by pure temporal decomposition methods (Autoformer, FEDformer). Core innovations: (1) Temporal decomposition — moving average separates traffic series into trend (X_TR) and seasonal (X_SE) parts; (2) Seasonal component → bidirectional Mamba encoder in spatial perspective — node tokens via graph aggregation (EI = S·X_SE) + learnable adaptive spatial embeddings → forward + backward Mamba pipelines → FFN; (3) Trend component → multi-scale linear prediction — down-sampling to m scales + top-down mixing + per-scale linear predictors; (4) Final prediction Ŷ = Ŷ_SE + λŶ_TR. SOTA on 5 datasets (Traffic, PEMS03/04/07/08) vs 8 baselines (iTransformer, Crossformer, PatchTST, FEDformer, Autoformer, DLinear, S-Mamba, SOR-Mamba). Key findings: decomposition is foundational (+16.8% MSE gain); seasonal component more critical than trend (w/o Sea. Avg MSE 0.513 vs 0.119); bidirectional Mamba >> unidirectional. Computational complexity ~O(N) via Mamba's near-linear SSM, favorable efficiency vs Transformer's O(N²). Created source-summary (source-dst-mamba), entity (dst-mamba), concept (spatio-temporal-decomposition), and technique (multi-scale-linear-prediction) pages. Updated s-mamba and mamba with cross-references.

创建的页面：[[source-dst-mamba]], [[dst-mamba]], [[spatio-temporal-decomposition]], [[multi-scale-linear-prediction]]
更新的页面：[[s-mamba]], [[mamba]], [[index]], [[log]]

## [2026-06-08] ingest | RAST — Retrieval-Augmented Spatio-Temporal Framework for Traffic Prediction (AAAI 2026)

Ingest RAST paper (Weilin Ruan, Xilin Dang, Ziyu Zhou, Sisuo Lyu, Yuxuan Liang; HKUST-GZ / CUHK; AAAI 2026 / arXiv:2508.16623). RAST is the first framework to integrate RAG-style retrieval-augmented mechanisms with spatio-temporal modeling for traffic prediction. Core innovations: (1) Dual-dimension feature disentanglement — separate temporal (1D Conv) and spatial (graph transform) encoding for dimension-specific retrieval; (2) Spatio-Temporal Retrieval Store — FAISS-indexed dual memory banks with momentum EMA updates and info-theoretic scoring; (3) Context-aware query generator — residual FFN fusing spatio-temporal embeddings with cross-attention fusion of retrieved patterns; (4) Universal backbone predictor — compatible with frozen pre-trained STGNNs or simple MLPs. SOTA on 6 datasets (PEMS03/04/07/08 + LargeST SD/GBA), fastest training/inference on large-scale networks (154s/epoch on GBA, 3.7GB memory vs D2STGNN 45.1GB). Ablation: query generator most critical (MAE ↓25.6%), dual encoders indispensable (spatial ↓17.2%, temporal ↓21.2%). Information-theoretic foundation: external memory extends parameter-bound mutual information. Created source-summary (source-rast), entity (rast), concept (retrieval-augmented-spatio-temporal-forecasting), and technique (spatio-temporal-retrieval-store, dual-dimension-feature-disentanglement) pages. Updated gtr and ragc with cross-references.

创建的页面：[[source-rast]], [[rast]], [[retrieval-augmented-spatio-temporal-forecasting]], [[spatio-temporal-retrieval-store]], [[dual-dimension-feature-disentanglement]]
更新的页面：[[gtr]], [[ragc]], [[index]], [[log]]

## [2026-06-08] ingest | MetaDG — Meta Dynamic Graph for Traffic Flow Prediction (AAAI 2026)

Ingest MetaDG paper (Yiqing Zou, Hanning Yuan, Qianyu Yang, Ziqiang Yuan, Shuliang Wang, Sijie Ruan; Beijing Institute of Technology; AAAI 2026 / arXiv:2601.10328). MetaDG is a GCRU-based spatio-temporal prediction framework that simultaneously models dynamics and heterogeneity by extending dynamic modeling beyond spatial topology to meta-parameters. Core innovations: (1) Dynamic Node Generation (DNG) — time-gated fusion of static node embeddings and hidden states to generate per-timestep dynamic embeddings; (2) Spatio-Temporal Correlation Enhancement (STCE) — spatial cross-attention (SCE) followed by temporal smoothing (TCE) in fusion-before-smoothing order; (3) Dynamic Graph Qualification (DGQ) — qualifies edge reliability via cross-time-step similarity, producing adaptive scaling coefficients for proportional edge strengthening/weakening; (4) Meta-DGCRU — generates meta-parameters, raw adjacency matrix, and edge-weight adjustment matrix at each time step, pushing ST-isolated base models toward ST-unification. SOTA on PEMS03/04/07/08 across all metrics. Key framing: ST-isolated → ST-unification spectrum, where dynamics bridges spatial and temporal dimensions. Created source-summary (source-metadg), entity (metadg), concepts (meta-dynamic-graph, st-unification), and technique (dynamic-graph-qualification) pages. Updated gwnet, stgcn, dcrnn, and traffic-forecasting with cross-references.

创建的页面：[[source-metadg]], [[metadg]], [[meta-dynamic-graph]], [[st-unification]], [[dynamic-graph-qualification]]
更新的页面：[[gwnet]], [[stgcn]], [[dcrnn]], [[traffic-forecasting]], [[index]], [[log]]

## [2026-06-08] ingest | LSCD — Lomb–Scargle Conditioned Diffusion for Time Series Imputation (ICML 2025)

Ingest LSCD paper (Fons, Sztrajman, El-Laham, Ferrer, Vyetrenko, Veloso; J.P. Morgan AI Research / Cambridge / UBA / CONICET; ICML 2025 / arXiv:2506.17039). LSCD is the first method to integrate a differentiable Lomb–Scargle periodogram layer into a conditional score-based diffusion model for time series imputation. Core innovations: (1) differentiable Lomb–Scargle layer computes power spectra directly from irregularly-sampled data, eliminating interpolation/zero-filling artifacts that plague FFT-based methods; (2) attention-based spectrum encoder Espec encodes inter-frequency and inter-feature dependencies, injecting spectral conditioning into every denoising step; (3) two-stage training: standard score matching followed by spectral consistency loss LSCons that enforces frequency-domain alignment between imputed and observed signals. SOTA on synthetic sine waves (S-MAE ↓62.5% vs CSDI at 10% missing), PhysioNet (MAE 0.211 vs CSDI 0.219 at 10%), and PM2.5 (MAE 9.069 vs CSDI 9.670). Ablation confirms LS conditioning > Espec > LSCons in importance. Theoretical foundation: conditional entropy of reverse process strictly decreases with spectral conditioning. Created source-summary (source-lscd), entity/technique (lscd), concept (lomb-scargle-periodogram), and technique (spectral-consistency-loss) pages. Updated CSDI with LSCD as follow-up work.

创建的页面：[[source-lscd]], [[lscd]], [[lomb-scargle-periodogram]], [[spectral-consistency-loss]]
更新的页面：[[csdi]], [[index]], [[log]]

## [2026-06-08] ingest | NsDiff — Non-stationary Diffusion For Probabilistic Time Series Forecasting (ICML 2025 Spotlight)

Ingest NsDiff paper (Yifan Li, Xiongxiao Xu, Weiye Wang, Huiyu Li, Cungen Cao, Kai Shu; IIT/Chinese Academy of Sciences; ICML 2025 Spotlight). NsDiff is the first method to integrate Location-Scale Noise Model (LSNM) into DDPM-based probabilistic time series forecasting. Core innovations: (1) LSNM replaces DDPM's fixed unit variance assumption with learnable endpoint distribution N(f_φ(X), g_ψ(X)) where both mean and variance are estimated; (2) Uncertainty-Aware Noise Schedule (UANS) injects data-dependent time-varying variance β_t²g_ψ(X) + β_tα_tσ_Y₀ directly into the forward diffusion process; (3) Inference-time σ_Y₀ estimation via Vieta quadratic solving from σ_θ. SOTA on 9 real-world datasets (CRPS + QICE), QICE reduced 47.9% on ETTh1, 53.6% on ETTh2, 66.3% on Traffic (uncertainty variation=181.83). Unifies TMDM (g_ψ(X)=I) and TimeGrad (f_φ(X)=0, g_ψ(X)=I) as special cases. Created source-summary (source-nsdiff), entity (nsdiff), concept (location-scale-noise-model), and technique (uncertainty-aware-noise-schedule) pages. Updated diffusion-models (added NsDiff reference) and timegrad (added cross-reference to NsDiff).

创建的页面：[[source-nsdiff]], [[nsdiff]], [[location-scale-noise-model]], [[uncertainty-aware-noise-schedule]]
更新的页面：[[diffusion-models]], [[timegrad]], [[index]], [[log]]

## [2026-06-08] ingest | HiFiNet: Hierarchical Frequency-Decomposition GNN for Road Network Representation Learning (Ma, Wang & U, AAAI 2026)

Ingest HiFiNet paper (Jingtian Ma, Jingyuan Wang et al., Beihang University/University of Macau, AAAI 2026 / arXiv:2511.12507). HiFiNet is the first unified spatial-spectral GNN framework for road network representation learning. Core innovations: (1) Three-level hierarchy (segment→locality→region) with learnable cross-attention assignment matrices enabling localized frequency analysis; (2) Decomposition–updating–reconstruction paradigm that explicitly separates low-frequency (smooth global) and high-frequency (local variation) graph signals; (3) Topology-Aware Graph Transformer (TGT) blending global self-attention with local adjacency via learnable parameter α; (4) Theoretical proof that hierarchical projection acts as spectral low-pass filter, naturally separating frequency components and mitigating over-smoothing. SOTA on Beijing/Chengdu/Xi'an datasets across 4 tasks (next location prediction, label classification, destination prediction, route planning). Created source-summary (source-hifinet), entity (hifinet), concepts (road-network-representation-learning, graph-frequency-decomposition, over-smoothing-in-gnns), and technique (topology-aware-graph-transformer) pages. Updated traffic-forecasting (added Road Network Representation Learning section) and stgcn (added HiFiNet cross-links).

创建的页面：[[source-hifinet]], [[hifinet]], [[road-network-representation-learning]], [[graph-frequency-decomposition]], [[over-smoothing-in-gnns]], [[topology-aware-graph-transformer]]
更新的页面：[[traffic-forecasting]], [[stgcn]], [[index]], [[log]]

## [2026-06-08] ingest | MTP: Multimodal Urban Traffic Profiling with Modality Augmentation and Spectrum Fusion (Xiang et al., AAAI 2026)

Ingest MTP paper (Haolong Xiang, Peisi Wang et al., NUIST/NJU/Macquarie/Auckland, arXiv:2511.10218, submitted to AAAI 2026). MTP is the first multimodal framework for urban traffic state profiling (classification rather than forecasting). Core innovations: (1) Modality augmentation — converts numerical time series into visual (FFT frequency images + periodicity images) and textual (LLM-generated descriptions) modalities; (2) Frequency-domain unified processing — all three modalities processed via FFT → complex-valued frequency MLPs (numerical) or FIR filter + Hamming window + average pooling (visual/textual) → IFFT; (3) Cross-modal spectrum enhancement — text spectrum ⊙ visual spectrum; (4) Hierarchical contrastive fusion — supervised contrastive + InfoNCE unsupervised + JS divergence distribution alignment. SOTA on 6 datasets (Chinatown, Melbourne, PEMS-BAY, METR-LA, DodgerLoop, PEMS-SF) vs 8 baselines. Key ablation: visual branch removal drops DodgerLoop F1 from 0.585 to 0.105. Created source-summary, entity (mtp), concept (multimodal-traffic-profiling), and technique (modality-augmentation, hierarchical-contrastive-fusion) pages. Updated multimodal-time-series-forecasting (added MTP classification section) and traffic-forecasting (added Related Tasks section).

创建的页面：[[source-mtp]], [[mtp]], [[multimodal-traffic-profiling]], [[modality-augmentation]], [[hierarchical-contrastive-fusion]]
更新的页面：[[multimodal-time-series-forecasting]], [[traffic-forecasting]], [[index]], [[log]]

## [2026-06-08] ingest | FENCE: Spatial-Temporal Feedback Diffusion Guidance for Controlled Traffic Imputation (Mao et al., AAAI 2026)

Ingest FENCE paper (Xiaowei Mao, Huihu Ding et al., Beijing Jiaotong University/Aalborg University/中国地质大学/华东师范大学; AAAI 2026 / arXiv:2601.04572). FENCE is a dynamic feedback diffusion guidance method for spatio-temporal traffic data imputation that solves the fixed CFG guidance scale problem. Core innovations: (1) Feedback guidance — guidance scale λ(x_k, k) is dynamically computed from posterior likelihood p(c|x_k), increasing when imputed values diverge from observations; (2) Cluster-aware guidance — nodes clustered by spatial attention scores at each denoising step with cluster-level posteriors aggregated for stable estimation; (3) Two-stage training — first unconditional model for prior, then fine-tuned for conditional imputation. SOTA on PEMS04/07/08 with 80% missing rate, MAPE avg 6.26% improvement over CSDI/PriSTI/ImputeFormer. Created source-summary, entity (fence), and technique (feedback-diffusion-guidance, cluster-aware-guidance) pages. Updated CSDI, PriSTI, classifier-free-guidance, diffusion-models with FENCE cross-references.

创建的页面：[[source-fence]], [[fence]], [[feedback-diffusion-guidance]], [[cluster-aware-guidance]]
更新的页面：[[csdi]], [[pristi]], [[classifier-free-guidance]], [[diffusion-models]], [[index]], [[log]]

## [2026-06-04] ingest | E²-CSTP: Causal Spatio-Temporal Prediction — An Effective and Efficient Multi-Modal Approach (Huang et al., NeurIPS 2025)

Ingest E²-CSTP paper (Yuting Huang, Ziquan Fang et al., Zhejiang University; NeurIPS 2025). E²-CSTP integrates cross-modal attention (BERT+CNN for text+image), dual-branch causal inference (backdoor adjustment blocking Xst←S→Yst confounders), and GCN+Mamba hybrid ST encoder. Core innovations: (1) DeepSHAP-based causal matrix construction blended with prior graph; (2) Dual-branch design — main branch pure ST, auxiliary multi-modal fused → MLP combined output; (3) Linear O(B·T·N²·d) complexity via GCN+Mamba vs Transformer's O(B·T²·N²·d). SOTA on 4 datasets (Terra, BjTT, GreenEarthNet, BikeNYC) with up to 9.66% MAE improvement and 17.37%-56.11% efficiency gains. Created source-summary and entity pages. Updated spatio-temporal-foundation-model (Multi-Modal entry) and multimodal-time-series-forecasting (cross-link).

创建的页面：[[source-e2-cstp]], [[e2-cstp]]
更新的页面：[[spatio-temporal-foundation-model]], [[multimodal-time-series-forecasting]], [[index]], [[log]]

## [2026-06-04] ingest | STReasoner: Empowering LLMs for Spatio-Temporal Reasoning in Time Series via Spatial-Aware Reinforcement Learning (Ni et al., 2026)

Ingest STReasoner paper (Juntong Ni, Shiyu Wang et al., Emory/Microsoft/Griffith; arXiv 2026). STReasoner is the first TS-LM designed for explicit spatio-temporal reasoning — answering queries like "Which source node caused the congestion?" by tracing propagation paths through spatial dependencies and temporal dynamics. Core innovations: (1) ST-Bench — a 4-task benchmark (etiological/entity/correlation/in-context forecasting) built via network SDE-based multi-agent data synthesis; (2) STReasoner architecture — lightweight MLP TS encoder interleaved with LLM text tokens, trained in 3 stages (alignment + SFT-CoT via rejection sampling + spatial-aware RL); (3) S-GRPO — contrastive spatial reward that compares performance with/without spatial structure, explicitly incentivizing spatially grounded reasoning. Key results: 95.65% etiological ACC (GPT-5.2 text: 83.09%), 98.82% zero-shot on real-world CausalRivers, at 0.004× cost ($0.27 vs $22.48). Created source-summary, entity (streasoner), and concept (spatio-temporal-reasoning) pages. Updated time-llm (evolution link) and multimodal-time-series-forecasting (new STReasoner section).

创建的页面：[[source-streasoner]], [[streasoner]], [[spatio-temporal-reasoning]]
更新的页面：[[time-llm]], [[multimodal-time-series-forecasting]], [[index]], [[log]]

## [2026-06-04] ingest | AllSpark: A Multimodal Spatio-Temporal General Intelligence Model with Ten Modalities via Language as a Reference Framework (Shao et al., 2024)

Ingest AllSpark paper (Run Shao, Cheng Yang et al., Central South University; arXiv 2024, revised Jan 2025). AllSpark is a unified multimodal model integrating 10 spatio-temporal modalities (1D: language/code/table; 2D: RGB/SAR/MSI/HSI/graph/trajectory; 3D: point cloud) using Language as Reference Framework (LaRF) principle. Core innovations: (1) LaRF — language serves as universal alignment anchor balancing cohesion and autonomy across heterogeneous modalities; (2) Modal bridge (Perceiver-based) — learnable query vectors project diverse modality tokens into unified 4096-dim language space; (3) Training-free few-shot learning — 95.58% 5-way 1-shot on UC-Merced RGB without meta-learning, up to 41.82% improvement; (4) Cross-modality adaptability — competitive with SOTA across all 10 modalities despite no expert knowledge. Created source-summary, entity (allspark), and concept (language-as-reference-framework) pages. Updated spatio-temporal-foundation-model (added as multi-modal entry alongside MoST) and multimodal-time-series-forecasting (new AllSpark section). First ingestion covering remote sensing-specific modalities (SAR, hyperspectral, multispectral) in the wiki.

创建的页面：[[source-allspark]], [[allspark]], [[language-as-reference-framework]]
更新的页面：[[spatio-temporal-foundation-model]], [[multimodal-time-series-forecasting]], [[index]], [[log]]

## [2026-06-04] ingest | DYffusion: A Dynamics-informed Diffusion Model for Spatiotemporal Forecasting (Cachay et al., NeurIPS 2023)

Ingest DYffusion paper (Salva Rühling Cachay, Bo Zhao, Hailey Joren, Rose Yu; UC San Diego, NeurIPS 2023). DYffusion proposes a novel dynamics-informed diffusion model for spatiotemporal forecasting that replaces the standard Gaussian noise-based diffusion process with temporal interpolation and forecasting. Core innovations: (1) Two-stage training — train a stochastic time-conditioned interpolator network to reconstruct intermediate snapshots, then freeze it and train a deterministic forecaster network (diffusion backbone) to predict the final snapshot from interpolated states; (2) Diffusion-dynamics coupling — diffusion steps map directly to physical time steps via a schedule, operating entirely in data space (never in noise space); (3) Cold Sampling inference — adapted from Cold Diffusion, alternating forecast+interpolate steps, theoretically proven equivalent to Euler's method for solving an implicit dynamical system ODE; (4) Constant training memory (only 3 snapshots: x_t, x_{t+i}, x_{t+h}) vs video diffusion models' O(h) memory; (5) Few diffusion steps (<50 vs 1000+ for MCVD). Evaluated on SST (sea surface temperatures), Navier-Stokes flows, and Spring Mesh systems — outperforms Dropout/DDPM/MCVD baselines in CRPS/MSE/SSR, with significant computational efficiency gains. Key ablation: Cold Sampling >> Naive Sampling (SST CRPS 0.181 vs 0.681), interpolator dropout indispensable (disabled: CRPS 0.181 → 0.320). Created source-summary, entity, and technique pages; added cross-links to diffusion-models, generative-time-series-forecasting.

创建的页面：[[source-dyffusion]], [[dyffusion]], [[cold-sampling]]
更新的页面：[[diffusion-models]], [[generative-time-series-forecasting]], [[index]], [[log]]

## [2026-06-04] ingest | Time-LLM: Time Series Forecasting by Reprogramming Large Language Models (Jin et al., ICLR 2024)

Ingest Time-LLM paper (Ming Jin, Shiyu Wang et al., Monash/Ant Group/IBM/Griffith/Alibaba/HKUST-GZ, ICLR 2024 / arXiv:2310.01728). Time-LLM is the first framework to repurpose frozen LLMs (Llama-7B/GPT-2) for general time series forecasting via model reprogramming — no backbone fine-tuning required. Core innovations: (1) Patch Reprogramming — multi-head cross-attention with learned text prototypes aligns time series patches to the LLM's pretrained word embedding space, each patch represented by a sparse combination of text prototypes like "periodic", "seasonal", "quantile"; (2) Prompt-as-Prefix (PaP) — natural language prompts with dataset context, task instructions, and input statistics guide the frozen LLM's transformation of reprogrammed patches; (3) output patches from LLM flattened + projected to forecasts. Only ~6.6M trainable parameters (0.2% of Llama-7B). SOTA on long-term (7/8 datasets MSE best), short-term (M4 benchmark), 10%/5% few-shot, and zero-shot cross-domain forecasting; scaling law preserved across backbones. PaP + Patch Reprogramming jointly essential: ablating either degrades >8% (full-shot) and >17% (few-shot). Key ablation: input statistics are the most critical PaP component (10.2% MSE impact). Created source-summary, entity, technique (patch-reprogramming, prompt-as-prefix), and concept (model-reprogramming) pages; added wikilinks from CVPE, source-cvpe-2025, multimodal-time-series-forecasting.

创建的页面：[[source-time-llm]], [[time-llm]], [[patch-reprogramming]], [[prompt-as-prefix]], [[model-reprogramming]]
更新的页面：[[cvpe]], [[source-cvpe-2025]], [[multimodal-time-series-forecasting]], [[index]], [[log]]

## [2026-06-01] query | 专题：扩散模型频域理论

创建分析页面 [[diffusion-frequency-domain-theory]]，以倒读法问题演化叙事综合 8 个源文件：谱偏置两种解释（经典 F-Principle 架构偏置 vs Wang & Pehlevan 数据驱动反比方差谱定律）、DDPM 前向加噪制造的频率层级（Falck EqualSNR）、频域噪声控制与 SAGD（归纳偏置塑造）、EqualSNR 的公平加噪与 FlippedSNR 失败、推理阶段 SNR-t Bias 与 DCW 小波域校正、范式转移（FreqFlow 双分支频率引导、SpecSTG 图谱域扩散、FEDformer 频域注意力、Crabbé 频域 SDE 时间序列谱系）。补充了图书管理员发现的 20+ 篇外部文献：Rissanen 逆热方程扩散、Dieleman "谱自回归"框架、Kadkhodaie 几何自适应调和偏置、Guth 小波 SGM、Spectrum Matching 感知价值论证、PaCoDi/StaTS/SpectFlow 时间序列频域扩散新进展。

创建的页面：[[diffusion-frequency-domain-theory]]
更新的页面：[[index]], [[log]]

## [2026-06-01] query | 专题：时空基础模型全景

创建分析页面 [[spatio-temporal-foundation-model-landscape]]，综合 12 个源文件从设计哲学（三重分裂：Scaling 派/先验注入派/解耦派）、架构范式（六条路线：纯 Transformer、Diffusion Transformer、Transformer+GNN、LLM-Based、因子化两阶段、VFM 重编程）、预训练策略（四象限：联合/解耦 × 重建/预测）、泛化机制（零样本/少样本/持续学习）四维深度解剖时空基础模型领域。揭示深层张力与收敛趋势：解耦派和 Scaling 派正收敛到同一洞察（时间和空间应分别处理）；Prompt → Zero-Shot 适配机制正在简化；单模态 → 多模态是下一代方向。补充了外部文献发现：UniSTD、ST-VFM（VFM 重编程路线）、天气/地球系统 FM 谱系、5 篇综述文献索引。

创建的页面：[[spatio-temporal-foundation-model-landscape]]
更新的页面：[[index]], [[log]]

## [2026-06-01] ingest | UrbanVerse: Learning Urban Region Representation Across Cities and Tasks (Sun et al., arXiv 2026)

Ingest UrbanVerse paper (Fengze Sun, Egemen Tanin, Shanika Karunasekera, Zuqing Li, Flora D. Salim, Jianzhong Qi; University of Melbourne / UNSW, arXiv:2602.15750, Feb 17 2026). UrbanVerse is a foundation-style model for cross-city urban region representation learning and cross-task urban analytics. Core paradigm shift from city-centric to region-centric: partitions cities into 150m hexagonal grid cells, uses Node2vec random walks + Transformer mask-reconstruct (CELearning) to learn transferable cell embeddings that aggregate into region embeddings via AdaRegionGen (inherited from FlexiReg). Cross-task learning via HCondDiffCT — a heterogeneous conditional diffusion regression module that models p(y|h,u) using region-conditioned prior retrieval (RegCondP, Top-5 cosine-similar neighbors) and task-conditioned denoising (TaskCondD, element-wise modulation of timestep+task embeddings). 3 cities (NYC/CHI/SF) × 6 tasks (Crime/Check-in/Service Call/Population/Carbon/Nightlight), 7 baselines. Cross-city: UrbanVerse consistently outperforms all baselines, R² gains up to +35.89% (SF crime) over FlexiReg. Suburban generalization: Staten Island population R²=0.781 vs FlexiReg 0.609 (+28.2%). HCondDiffCT as plug-and-play module: GURPP-DiffCT nightlight R² 0.035→0.171 (+388.6%), UrbanCLIP-DiffCT carbon R² 0.021→0.204 (+871.4%). Only uses POI+neighbor features (15-dim), minimal feature set maximizes cross-city transfer. Complementary to UrbanFM (traffic sequences vs. region attributes), both arXiv Feb 2026. Limitations: no temporal dimension, requires ≥2 training cities, only continuous regression tasks, US-city training bias. Created source-summary and technique pages; added reciprocal wikilinks to 4 existing pages (urbanfm, urbangpt, urbanpg, spatio-temporal-foundation-model).

创建的页面：[[source-urbanverse]], [[urbanverse]]
更新的页面：[[urbanfm]], [[urbangpt]], [[urbanpg]], [[spatio-temporal-foundation-model]], [[index]], [[log]]

## [2026-06-01] ingest | UrbanPG: An Efficient Framework with Personalized Context and General Backbone Interaction for Urban Spatio-Temporal Learning (Liu & Zhang, AAAI 2026)

Ingest UrbanPG paper (Aoyu Liu, Yaying Zhang; Tongji University, AAAI 2026). UrbanPG is an efficient and scalable urban spatio-temporal learning framework that decouples personalized context prompts (time/spatial embeddings with random perturbation regularization) from a general backbone (STCA linear spatio-temporal context attention via Performers' random feature mapping, O(N·d²) complexity). This decoupling allows UrbanPG to simultaneously address three challenges: large-scale forecasting (8600 nodes, SOTA with 48-72% efficiency gains over PatchSTG), few-shot generalization (10% training data, fine-tune only prompts), and continual learning (freeze backbone, expand spatial prompts for new nodes — zero forgetting). Three learning paradigms: standard, pre-training+fine-tuning, and continual prompt expansion. Evaluated on 8 datasets across 3 tasks (LargeST SD/GBA/GLA/CA, CA-D3/D5, PEMS-Stream, AIR-Stream). Ablation shows spatial context >> temporal context > random perturbation > STCA in importance. Only limitation: cannot support multi-task parallel training. Created source-summary and technique pages; added reciprocal wikilinks to 7 existing pages (spatio-temporal-foundation-model, traffic-forecasting, urbanfm, urbangpt, opencity, bigcity, linear-attention-unified-framework).

创建的页面：[[source-urbanpg]], [[urbanpg]]
更新的页面：[[spatio-temporal-foundation-model]], [[traffic-forecasting]], [[urbanfm]], [[urbangpt]], [[opencity]], [[bigcity]], [[linear-attention-unified-framework]], [[index]], [[log]]

## [2026-06-01] ingest | FactoST: Learning to Factorize and Adapt — A Versatile Approach Toward Universal Spatio-Temporal Foundation Models (Zhong et al., NeurIPS 2025 / arXiv 2026)

Ingest FactoST-v2 paper (Siru Zhong, Junjie Qiu, Yangyu Wu, Yiqiu Liu, Yuanpeng He, Zhongwen Rao, Bin Yang, Chenjuan Guo, Hao Xu, Yuxuan Liang; HKUST-GZ / Peking U / Huawei / ECNU, arXiv:2601.12083, Jan 2026 — journal extension of NeurIPS 2025 conference version). FactoST-v2 proposes the Pattern Factorization Hypothesis: effective ST generalization requires decoupling domain-invariant temporal dynamics from domain-specific spatial contexts. Two-stage framework: (1) UTP (Universal Temporal Pretraining) — minimalist encoder-only Transformer with random sequence masking, p-RoPE, gated attention, and quantile prediction, pretrained on 11B+ time points across 8 domains; (2) STA (Spatio-Temporal Adaptation) — lightweight adapter (STMF + STF + DSPA + CMR) injecting spatial awareness into frozen backbone. Achieves linear O(N) complexity vs. quadratic O(N²) for joint STFMs. SOTA on few-shot/full-shot/zero-shot across 9 benchmarks. Key findings: 10% labeled data nears full-shot performance; model scales (2.5M-30.4M params); architectural disentanglement trumps brute-force joint pretraining for zero-shot generalization. Same corresponding author (Yuxuan Liang) as UrbanFM. Created source-summary and technique pages; added reciprocal wikilinks to 6 existing pages.

创建的页面：[[source-factost]], [[factost]]
更新的页面：[[spatio-temporal-foundation-model]], [[traffic-forecasting]], [[urbanfm]], [[uniflow]], [[bigcity]], [[index]], [[log]]

## [2026-06-01] ingest | BIGCity: A Universal Spatiotemporal Model for Unified Trajectory and Traffic State Data Analysis (Xie Yu et al., arXiv 2024)

Ingest BIGCity paper (Xie Yu, Jingyuan Wang, Yifan Yang, Qian Huang, Ke Qu; Beihang University / Huawei, arXiv:2412.00953, Dec 2024). BIGCity is the first MTMD (Multi-Task, Multi-Data modality) spatio-temporal model — a single model simultaneously handling individual-level trajectory data and population-level traffic state data across 8 heterogeneous tasks. Core innovations: (1) ST-unit — a novel unified representation (static road features + dynamic traffic state + timestamp) that expresses both trajectories and traffic states as identical-format sequences, eliminating the modality gap; (2) ST Tokenizer — four-module pipeline (static GAT + dynamic GAT + fusion cross-attention + temporal MLP with δ_τ) converting ST-units to LLM-consumable tokens; (3) VMTP — GPT-2 backbone (1.5B) with LoRA (r=8) processing task-oriented prompts (text instruction + ST-tokens + [CLAS]/[REG] placeholders) to unify heterogeneous tasks without per-task fine-tuning; (4) two-stage training — masked ST-unit reconstruction pre-training → task-oriented prompt tuning. 3 cities (Beijing 101M trajectories/40K segments, Xi'an 385K/5K, Chengdu 560K/6K), 8 tasks, 18 baselines, SOTA across all. Cross-city generalization: BJ→XA/CD <7% avg performance loss. Ablation ranking: prompt removal (10.5% impact) >> dynamic encoder > static encoder. BIGCity is the first model to prove that trajectories and traffic states can share an atomic representation (ST-unit), and that cross-modal multi-task training yields stronger mutual benefit than same-modal. Created source-summary and technique pages; added reciprocal wikilinks to 8 existing pages (spatio-temporal-foundation-model, traffic-forecasting, urbangpt, unist, uniflow, opencity, urbandit, gpt-st).

创建的页面：[[source-bigcity]], [[bigcity]]
更新的页面：[[spatio-temporal-foundation-model]], [[traffic-forecasting]], [[urbangpt]], [[unist]], [[uniflow]], [[opencity]], [[urbandit]], [[gpt-st]], [[index]], [[log]]

## [2026-06-01] ingest | UrbanFM: Scaling Urban Spatio-Temporal Foundation Models (Chen et al., arXiv 2026)

Ingest UrbanFM paper (Wei Chen, Yuqian Wu, Junle Chen, Xiaofang Zhou, Yuxuan Liang; HKUST(GZ)/HKUST, arXiv:2602.20677, Feb 2026). UrbanFM is the first scaling-centric urban spatio-temporal foundation model that systematically addresses three dimensions grounded in first-principles: (1) WorldST — data scaling with 100+ cities, 8 domains, 1B+ data points (33-145× larger than UniST/OpenCity/BigCity); (2) MiniST — computation scaling via KD-Tree greedy capacity-constrained clustering unifying sensor and grid data into learnable tokens; (3) UrbanFM architecture — minimalist factorized spatio-temporal attention with ST-RoPE (T-RoPE + S-RoPE) and generative modeling objective unifying forecasting and imputation. Evaluated on EvalST (12 datasets, 22 baselines, 4 countries, 7 cities): zero-shot MAPE improvement 39.0-70.2% over existing foundation models, surpasses full-shot experts in long-term sensor forecasting; few-shot 28.2-65.2% further gains; cross-task imputation without imputation training; power-law scaling with data/model; 4× faster than Chronos, 10× faster than TimeMoE. Created source-summary and entity pages; added reciprocal wikilinks to 6 existing pages (spatio-temporal-foundation-model, opencity, unist, uniflow, urbangpt, traffic-forecasting).

创建的页面：[[source-urbanfm]], [[urbanfm]]
更新的页面：[[spatio-temporal-foundation-model]], [[opencity]], [[unist]], [[uniflow]], [[urbangpt]], [[traffic-forecasting]], [[index]], [[log]]

## [2026-06-01] ingest | USTD: Towards Unifying Diffusion Models for Probabilistic Spatio-Temporal Graph Learning (Hu et al., SIGSPATIAL 2024)

Ingest USTD paper (Junfeng Hu, Xu Liu, Zhencheng Fan, Yuxuan Liang, Roger Zimmermann; NUS/UTS/HKUST-GZ, SIGSPATIAL 2024, arXiv:2310.17360). USTD is the first framework to unify spatio-temporal forecasting and kriging into a single diffusion model. Core innovations: (1) Pre-trained GWNet-style ST encoder with graph sampling (80% nodes) and masking (75%, MAE-style) — decoupled from denoiser training, solving the "diffusion STG cannot beat deterministic baselines" problem that plagued CSDI/PriSTI/DiffSTG; (2) Task-specific denoising decoders — TGA (Temporal Gated Attention) for forecasting with cross-attention on temporal axis + self-attention across nodes + gated fusion; SGA (Spatial Gated Attention) for kriging with cross-attention on spatial axis; (3) TCN without zero-padding compresses conditions to low-dimensional latent space, enabling ~47% faster inference than CSDI. USTD surpasses all probabilistic baselines on 4 datasets (PEMS-03/BAY, AIR-BJ/GZ), and overturns the consensus by surpassing nearly all deterministic baselines on forecasting (CRPS ↓12% on PEMS-BAY). Kriging: USTD beats ALL baselines (MAE ↓10.5% on AIR-GZ). Created source-summary and entity pages; added reciprocal wikilinks to 6 existing pages (diffstg, specstg, traffic-forecasting, generative-time-series-forecasting, spatio-temporal-foundation-model, uniflow).

创建的页面：[[source-ustd]], [[ustd]]
更新的页面：[[diffstg]], [[specstg]], [[traffic-forecasting]], [[generative-time-series-forecasting]], [[spatio-temporal-foundation-model]], [[uniflow]], [[index]], [[log]]

## [2026-05-31] ingest | UniFlow: A Foundation Model for Unified Urban Spatio-Temporal Flow Prediction (Yuan et al., arXiv 2024)

Ingest UniFlow paper (Yuan Yuan, Jingtao Ding, Chonghua Han, Zhi Sheng, Depeng Jin, Yong Li, Tsinghua University, arXiv:2411.12972). UniFlow is the first foundation model to unify grid-based and graph-based urban spatio-temporal flow prediction into a single Transformer model. Core innovations: (1) multi-view spatio-temporal patching — 3D-CNN for grid data + METIS graph partitioning for graph data, converting heterogeneous formats into unified sequences; (2) Spatio-Temporal Memory Retrieval Augmentation (ST-MRA) — four structured learnable memory modules (time-domain, frequency-domain, time-spatial, frequency-spatial) that store shared spatio-temporal patterns and generate personalized prompts via cosine-similarity retrieval, enabling cross-learning across different data types; (3) encoder-decoder Transformer with MRA-augmented prompts. 9 datasets (6 grid + 3 graph, >10K nodes), 9.1% average RMSE improvement over best baselines in short-term prediction, 11.9% in long-term, superior few-shot/zero-shot capability, near-immune to noise perturbations (10% noise → only 10% RMSE increase vs baseline 148%). Same lab as UrbanDiT (NeurIPS 2025) and UniST (KDD 2024). Created source-summary and technique pages; added reciprocal wikilinks to 10 existing pages (spatio-temporal-foundation-model, traffic-forecasting, urbandit, urbangpt, opencity, gpt-st, stgcn, dcrnn, gwnet, channel-independence).

创建的页面：[[source-uniflow]], [[uniflow]]
更新的页面：[[spatio-temporal-foundation-model]], [[traffic-forecasting]], [[urbandit]], [[urbangpt]], [[opencity]], [[gpt-st]], [[stgcn]], [[dcrnn]], [[gwnet]], [[channel-independence]], [[index]], [[log]]

## [2026-05-31] ingest | UrbanGPT: Spatio-Temporal Large Language Models (Li et al., KDD 2024)

Ingest UrbanGPT paper (Zhonghang Li, Lianghao Xia, Jiabin Tang et al., HKU/SCUT/Baidu, KDD 2024 / arXiv:2403.00813). UrbanGPT is the first spatio-temporal large language model, integrating a multi-level gated dilated convolution encoder (graph-free) with Vicuna-7b instruction-tuning paradigm. Core innovations: (1) ST dependency encoder avoids graph structures entirely for zero-shot flexibility; (2) textual POI descriptions let LLM infer spatial semantics instead of using adjacency matrices; (3) regression layer resolves LLM's discrete-output vs continuous-regression mismatch by having LLM output rich hidden vectors Γ (not numbers), fused with raw ST features H to produce precise predictions. Four datasets (NYC-taxi/bike/crime, CHI-taxi), zero-shot superiority over 10 baselines (NYC-taxi inflow MAE=6.16 vs best baseline 9.75, ↓36.8%), crime prediction Recall=0.34 vs baselines≈0. Key limitations: 7B params, 174s inference per sensor, LLM backbone dependency, no graph exploitation when topology is available. Created source-summary and technique pages; added reciprocal wikilinks to ST foundation model, GPT-ST, OpenCity, traffic-forecasting, and related pages.

创建的页面：[[source-urbangpt]], [[urbangpt]]
更新的页面：[[spatio-temporal-foundation-model]], [[traffic-forecasting]], [[gpt-st]], [[opencity]], [[index]], [[log]]

## [2026-05-31] ingest | Rectified Flow: Flow Straight and Fast (Liu et al., arXiv 2022)

Ingest Rectified Flow paper (Xingchao Liu, Chengyue Gong & Qiang Liu, UT Austin, arXiv 2022 / arXiv:2209.14577). Rectified Flow is an ODE-based generative model that learns straight trajectories from noise to data through "rectification" — an iterative procedure that straightens probability flow ODE paths by learning deterministic mappings between source and target distributions sampled from the current flow. Core contributions: (1) rectification guarantees monotonic path length reduction and convergence to straight-line trajectories; (2) with independent coupling, rectified flow converges to the optimal transport (OT) map under convex cost; (3) Reflow — an unsupervised variant using only source samples — enables 1-2 step high-quality generation (CIFAR-10 FID≈4.85 in 2 steps, 4.23 in 4 steps). This work directly inspired InstaFlow (text-to-image, ICLR 2024), Shortcut Models, and the flow matching adoption in SD3/FLUX. Created source-summary and technique pages; added reciprocal wikilinks to [[flow-matching]], [[optimal-transport]], [[diffusion-model]], [[consistency-models]], [[shortcut-models]], [[urbandit]].

创建的页面：[[source-rectified-flow]], [[rectified-flow]]
更新的页面：[[flow-matching]], [[optimal-transport]], [[urbandit]], [[shortcut-models]], [[consistency-models]], [[diffusion-model]], [[index]], [[log]]

## [2026-05-31] ingest | InstaFlow: One Step is Enough for High-Quality Diffusion-Based Text-to-Image Generation (Liu et al., ICLR 2024)

Ingest InstaFlow paper (Xingchao Liu, Xiwen Zhang, Jianzhu Ma, Jian Peng, Qiang Liu, UT Austin/UIUC/Tsinghua, ICLR 2024 / arXiv:2309.06380). InstaFlow is the first work to successfully distill large-scale Stable Diffusion into a high-quality one-step text-to-image model. Core discovery: direct distillation of SD fails catastrophically (FID=40.9 vs SD 22.8), but Text-Conditioned Rectified Flow reflow before distillation reduces the teacher-student gap by half. InstaFlow-0.9B achieves FID-5k=23.4, FID-30k=13.1 at 0.09s (first one-step diffusion model to match GAN quality), InstaFlow-1.7B with Stacked U-Net achieves FID-5k=22.4 at 0.12s. Training cost ~199 A100 GPU days (vs SD from scratch ~6250). Key innovations: text-conditioned reflow training formula, two-stage L2+LPIPS distillation, CFG adaptation for rectified flow (optimal α≈1.5 vs SD's 5-7.5), and compatibility with pre-trained ControlNet. This work bridged academic Rectified Flow theory to industrial-scale generation, directly enabling SD3 and FLUX to adopt flow matching/rectified flow paradigms. Created source-summary and technique pages; added reciprocal wikilinks to existing pages.

创建的页面：[[source-instaflow]], [[instaflow]]
更新的页面：[[index]], [[log]], [[urbandit]], [[source-urbandit]], [[flow-matching]], [[diffusion-model]], [[ddpm]], [[probability-flow-ode]], [[dpm-solver]], [[consistency-models]], [[shortcut-models]], [[classifier-free-guidance]], [[optimal-transport]]

## [2026-05-31] ingest | DiT: Scalable Diffusion Models with Transformers (Peebles & Xie, ICCV 2023)

Ingest DiT paper (Peebles & Xie, UC Berkeley, ICCV 2023 / arXiv:2212.09748). DiT replaces the U-Net backbone in diffusion models with a Vision Transformer (ViT), operating in VAE latent space (reusing Stable Diffusion's pretrained VAE). Core innovations: (1) adaLN-Zero conditioning -- adaptive layer norm with zero-initialized residual scaling that makes each block an identity function at initialization, enabling extremely stable training across all model sizes without lr warmup/dropout/weight decay; (2) Gflops-based scaling analysis across 12 variants (S/B/L/XL x p=8/4/2) showing FID is strongly anti-correlated with Gflops (r=-0.93), not parameter count -- doubling Gflops reduces FID by ~0.3-0.35x; (3) SOTA ImageNet 256x256 FID=2.27 (cfg=1.50) and 512x512 FID=3.04. DiT uses roughly 1/10 the compute of pixel-space ADM to achieve better quality. Became the foundational architecture for Sora, SD3, Flux, PixArt-alpha, and UrbanDiT. Created source-summary and technique pages; added reciprocal wikilinks to 7 existing pages (diffusion-model, ddpm, latent-diffusion-models, classifier-free-guidance, urbandit, mae, source-urbandit).

创建的页面：[[source-dit]], [[dit]]
更新的页面：[[diffusion-model]], [[ddpm]], [[latent-diffusion-models]], [[classifier-free-guidance]], [[urbandit]], [[mae]], [[index]], [[log]]

## [2026-05-31] ingest | GWNet: Graph WaveNet for Deep Spatial-Temporal Graph Modeling (Wu et al., IJCAI 2019)

Ingest GWNet paper (Wu, Pan, Long, Jiang & Zhang, UTS/Monash, IJCAI 2019, ~1,600+ citations). GWNet is a spatial-temporal graph neural network whose defining contribution is the self-adaptive adjacency matrix — learning hidden spatial dependencies end-to-end via node embeddings E₁E₂ᵀ, without requiring a predefined graph. Combined with stacked dilated causal convolutions (from WaveNet) for exponentially growing temporal receptive fields, and non-autoregressive output (all 12 future steps in one forward pass). SOTA on METR-LA and PEMS-BAY traffic datasets, surpassing DCRNN, STGCN, and GGRU. Training 5× faster than DCRNN; inference 8× faster than STGCN (2.27s). Founded the adaptive graph learning paradigm, later continued by same team's MTGNN (KDD 2020). Created source-summary and technique pages; added wikilinks to 12 existing pages where GWNet appeared in plain text.

创建的页面：[[source-gwnet]], [[gwnet]]
更新的页面：[[stgcn]], [[hybrid-periodicity-decoupling]], [[diffstg]], [[ragc]], [[pristi]], [[guided-layer-normalization]], [[specstg]], [[dcrnn]], [[node-embedding-regularization]], [[spatiotemporal-mirage]], [[source-2401-08119-specstg]], [[source-2312-00516-std-mae]], [[source-astgcn]], [[index]], [[log]]

## [2026-05-31] ingest | MAE: Masked Autoencoders Are Scalable Vision Learners (He et al., CVPR 2022)

Ingest MAE paper (He, Chen, Xie, Li, Dollár & Girshick, FAIR, CVPR 2022 / arXiv Nov 2021). MAE is a foundational self-supervised vision pretraining method based on masked autoencoding with two core designs: (1) asymmetric encoder-decoder — encoder operates only on visible patches (no mask tokens), lightweight decoder processes full token set; (2) extremely high masking ratio (75%) — eliminates spatial redundancy in images, creating a challenging pretext task requiring holistic scene understanding. ViT-H achieves 87.8% on ImageNet-1K (pure IN1K SOTA at the time), transfer learning on COCO (+4.0 APbox) and ADE20K (+3.7 mIoU) outperforms supervised pretraining. MAE broke contrastive learning's monopoly in vision self-supervision, pivoting the field back toward autoencoding paradigms. Created source-summary and technique pages; cross-linked existing pages referencing MAE/masked autoencoder.

创建的页面：[[source-mae]], [[mae]]
更新的页面：[[std-mae]], [[patchtst]], [[source-patchtst]], [[inductive-bias-shaping]], [[index]], [[log]]

## [2026-05-31] ingest | DCRNN: Diffusion Convolutional Recurrent Neural Network (Li et al., ICLR 2018)

Ingest DCRNN paper (Li, Yu, Shahabi & Liu, USC/UCLA, ICLR 2018, ~3,000+ citations). DCRNN is the first end-to-end deep learning framework combining diffusion convolution (spatial on directed graphs) + DCGRU (temporal) + Seq2Seq + Scheduled Sampling (long-term prediction). Models traffic flow as a bidirectional K-step diffusion process on directed road networks — key innovation is replacing spectral GCN's undirected constraint with a diffusion operator based on random walks, handling directed graphs naturally. 12-15% improvement over FC-LSTM, advantage grows with horizon. Created source-summary and concept pages; added cross-links to traffic-forecasting, diffstg, specstg.

创建的页面：[[source-dcrnn]], [[dcrnn]]
更新的页面：[[traffic-forecasting]], [[diffstg]], [[specstg]], [[index]], [[log]]

## [2026-05-31] ingest | STGCN: Spatio-Temporal Graph Convolutional Networks (Yu et al., IJCAI 2018)

Full ingest of STGCN paper (Yu, Yin & Zhu, Peking University, IJCAI 2018, ~2,200 citations). STGCN is the first pure convolutional spatio-temporal graph network for traffic forecasting — replaces RNN with gated 1D causal convolution (GLU) for temporal modeling, uses spectral graph convolution (Chebyshev + 1st-order) for spatial modeling, organized as "sandwich" ST-Conv Blocks (time→space→time). Achieves 14× training speedup over GCGRU (272s vs 3825s on PeMSD7-M), SOTA on BJER4/PeMSD7 datasets across 15/30/45min horizons. Created source-summary and technique pages; added cross-links from 7 existing pages that already referenced STGCN in plain text. Founding paper of the STGNN lineage: STGCN → GWNet → ASTGCN → DiffSTG → SpecSTG → UrbanDiT.

创建的页面：[[source-stgcn]], [[stgcn]]
更新的页面：[[traffic-forecasting]], [[diffstg]], [[spatio-temporal-foundation-model]], [[most]], [[mtgnn]], [[source-mtgnn]], [[hybrid-periodicity-decoupling]], [[index]], [[log]]

## [2026-05-31] ingest | CSDI + PriSTI (Integration)

Integration ingest: CSDI (Tashiro, Song, Song & Ermon, NeurIPS 2021) and PriSTI (Liu, Huang et al., ICDE 2023). CSDI is the first conditional diffusion model for probabilistic multivariate time series imputation — core innovation is replacing post-hoc conditioning with explicit conditional training via self-supervised masking + dual-axis Transformer attention. PriSTI upgrades CSDI for spatiotemporal settings by separating conditional prior extraction from noise-guided denoising — linear interpolation enhanced conditions + prior-guided attention (Q,K from clean prior, V from noisy input) + virtual node spatial downsampling. Created source-summary and technique pages; updated shared files and cross-links in 7 existing related pages.

创建的页面：[[source-csdi]], [[csdi]], [[source-pristi]], [[pristi]]
更新的页面：[[index]], [[log]], [[cofill]], [[specstg]], [[traffic-forecasting]], [[imputeformer]], [[freqflow-ts]], [[gsli]], [[generative-time-series-forecasting]]

## [2026-05-31] lint | 全量 Wiki 检查

扫描 404 个 wiki 页面，发现 6 大类共 197 个问题。严重问题 22 个，警告 54 个，信息 121 个。

严重：2 个 YAML 解析错误 + 8 个断链（缺 source 页面）+ 9 个断链（缺 concept/technique 页面）+ 9 个 `|` 格式错误 + 7 个脚注指向不存在页面
警告：17 个子目录页面孤立 + 23 个 confidence 过高 + 25 个 source_count 不一致 + 29 个孤立脚注定义
信息：137 个过期页面（>30 天未更新）+ 2 个概括性陈述缺支撑 + 1 个缺 required 字段

## [2026-05-31] ingest | S-Mamba: Is Mamba Effective for Time Series Forecasting? (Neurocomputing 2024, arXiv:2403.11144)

Ingest Zihan Wang et al. S-Mamba paper。首个将 Mamba 选择性 SSM 引入多变量时间序列预测（MTSF）的 baseline 框架。核心设计：双向 Mamba VC Encoding 层捕获全局跨变量相关性 + FFN TD Encoding 层提取时间依赖。13 数据集 × 9 SOTA 对比：Mamba 在 VC 编码上优于 Transformer，FFN 在 TD 编码上保持统治。关键发现：变量顺序不敏感、40%→100% 泛化、增窗性能持续提升、可提升现有 Transformer。GPU 内存和训练时间均低于 Transformer 基线。

创建的页面：[[source-s-mamba]], [[s-mamba]]
更新的页面：[[index]], [[log]]

## [2026-05-31] ingest | LSTNet: Modeling Long- and Short-Term Temporal Patterns with Deep Neural Networks (SIGIR 2018)

Ingest LSTNet paper (Lai, Chang, Yang & Liu, CMU, SIGIR 2018, ~1,728 citations)。首个跨维度多变量时间序列深度学习框架：CNN 提取跨变量局部依赖 + GRU 建模长期趋势 + Skip-RNN（周期跳跃连接 p）捕获超长周期模式 + 并行 AR 线性模型解决神经网络尺度不敏感问题。4 数据集 × horizon 3/6/12/24 → 17 项最佳 (LSTNet-skip) + 7 项 (LSTNet-Attn)。MTS 深度学习路线的奠基之作。

创建的页面：[[source-lstnet]], [[lstnet]]
更新的页面：[[index]], [[log]], [[cross-dimension-dependency]]

## [2026-05-31] ingest | TimeCAP: Learning to Contextualize, Augment, and Predict Time Series Events with LLM Agents (AAAI 2025 Oral)

Ingest TimeCAP paper (Lee, Yu, Shin, Cheng & Chen, KAIST / NEC Labs, AAAI 2025 Oral)。TimeCAP 首次将 LLM 用作时间序列的上下文理解器（而非仅预测器），通过双 LLM agent（AC contextualizer + AP predictor）+ 多模态编码器（BERT + Transformer）实现输入增强和提示增强。在 7 个真实数据集上平均 F1 提升 28.75%，仅 contextualization 即贡献 21.98%。LMaaS 兼容、数据稀缺友好、提供可解释性。

创建的页面：[[source-timecap]], [[timecap]]
更新的页面：[[index]], [[log]], [[timesfm]], [[chronos]]

## [2026-05-31] ingest | GTR: Enhancing Multivariate Time Series Forecasting with Global Temporal Retrieval (ICLR 2026)

Ingest GTR paper (Cao, Dai, Han & Xiong, HKUST-GZ/HKUST/SDU, ICLR 2026)。GTR 是一个轻量级即插即用模块，通过维护可学习的全局时间嵌入 Q ∈ R^(L×N)，根据绝对时间位置检索全周期信息，以 2D 卷积和残差连接融合局部与全局依赖。在 6 个数据集上全面超越 SOTA，与简单 MLP 主干组合仅 0.98M 参数。Pearson 相关性分析揭示全局周期相关性（0.96）强于局部邻近（0.94）——这是 GTR 设计的核心洞察。理论证明在贝叶斯框架下 GTR 能严格缩小相关性估计误差。

创建的页面：[[source-gtr]], [[gtr]]
更新的页面：[[index]], [[log]]

## [2026-05-31] ingest | TEDM: Time Series Forecasting with Elucidated Diffusion Models (ICLR 2026)

Ingest TEDM paper (Solano-Carrillo, Naveenachandran & Niebling, DLR, ICLR 2026)。TEDM 将 EDM 的完整设计空间迁移到时间序列预测，两大创新：(1) 扩散时间轴 = 物理时间轴，采样复杂度从 O(SH) 降至 O(H)；(2) 从数据中经验估计 noise/scale schedule，避免人工预设 schedule 的归纳偏置。8 个数据集上对比 5 个扩散 + 4 个非扩散 baseline，ETTh2/ETTm2/Exchange 上 SOTA，训练仅 0.004s/batch、21 MB 内存。

创建的页面：[[source-tedm]], [[tedm]]
更新的页面：[[index]], [[log]]

## [2026-05-31] ingest | CoRA: Covariate-Aware Adaptation of Time Series Foundation Models (ICLR 2026)

Ingest CoRA paper (Anonymous, ICLR 2026 double-blind)。CoRA 提出面向 TSFMs 的通用协变量适配框架，创新在于：冻结基础模型作为特征提取器 + 因果嵌入（Causality Embedding）实现可解释的 Granger 因果选择 + 零初始化 adaLN 条件注入避免灾难性遗忘。兼容 TimesFM/Chronos/Moirai/FlowState/Sundial，在单模态、多模态、多元预测任务上全面超越 UniCA 和其他适配方法。

创建的页面：[[source-cora]], [[cora-tsfm]]
更新的页面：[[index]], [[log]]

## [2026-05-31] ingest | PHAT: Modeling Period Heterogeneity for Multivariate Time Series Forecasting (Ma et al., ICLR 2026)

Ingest Ma et al. (USTC, ICLR 2026) PHAT。首篇显式建模周期异质性的多变量时序预测工作——FFT 检测每变量周期→按周期分组形成 periodic bucket→折叠为 3D 张量（变量组 × phase-aligned × intra-period offsets）→PNA（正负分解注意力 + modulation 项注入周期先验 + cross-bucket masking 防干扰）。14 数据集 × 18 baselines → 73.95% metrics SOTA。数学支撑：stick-breaking 解释 + 方差削减证明。

创建的页面：[[source-phat]], [[phat]]
更新的页面：[[index]], [[log]]

## [2026-05-31] ingest | LogTrans: Enhancing the Locality and Breaking the Memory Bottleneck (Li et al., NeurIPS 2019)

Ingest Li et al. (UCSB, NeurIPS 2019) LogTrans。首个将 Transformer 成功应用于时间序列预测的工作——卷积自注意力用因果卷积替代线性投影使注意力匹配基于局部形状；LogSparse 注意力每层仅关注 O(log L) 个指数间隔历史位置，堆叠层保证全信息流通，总内存 O(L(log L)²)。开创 Transformer-for-time-series 研究范式。

创建的页面：[[source-logtrans]], [[logtrans]], [[logsparse-self-attention]]
更新的页面：[[logtrans]]（source_count 1→2）, [[index]], [[log]]

## [2026-05-31] ingest | Pyraformer: Low-Complexity Pyramidal Attention (Liu et al., ICLR 2022 Oral)

Ingest Liu et al. (Ant Group / SJTU / TU Wien, ICLR 2022 Oral) Pyraformer。首个同时达成 O(L) 复杂度 + O(1) 最大信号传播路径的 Transformer——PAM（金字塔注意力模块）C-叉树 inter-scale + intra-scale 连接；CSCM（粗尺度构建模块）带 Bottleneck 的卷积降尺度。Q-K pairs 较 LogTrans 减 65.4%，较全注意力减 96.6%；序列 20000 时仅 1.91GB（Informer OOM）。ETTh1 上 MSE 较 Informer 降 24.8%–28.9%。

创建的页面：[[pyraformer]], [[source-pyraformer]]
更新的页面：[[index]], [[log]]

## [2026-05-31] ingest | S-Mamba: Mamba for MTS Forecasting (Wang et al., Neurocomputing 2024)

Ingest Wang et al. (Neurocomputing 2024) S-Mamba。首个 Mamba-for-MTS 基线——双向 Mamba VC (变量相关性) + FFN TD (时序依赖)；CI backbone + selective SSM 替代 Transformer attention；13 datasets × 9 baselines lead with lower GPU/time；变量顺序不变、40%→100% 泛化。

创建的页面：[[source-s-mamba]], [[s-mamba]]
更新的页面：[[mamba]], [[channel-independence]], [[index]], [[log]]

## [2026-05-31] ingest | TimeCAP: LLM-Agent Contextualize + Predict (Lee et al., AAAI 2025 Oral)

Ingest Lee et al. (KAIST / NEC Labs, AAAI 2025 Oral) TimeCAP。双 LLM agent (contextualizer AC + predictor AP) + 多模态 encoder + mutual augmentation；7 真实数据集平均 28.75% F1 提升（仅 contextualization 贡献 21.98%），黑盒 LMaaS 兼容、零样本强、可解释。

创建的页面：[[source-timecap]], [[timecap]]
更新的页面：[[timesfm]], [[chronos]], [[index]], [[log]]

## [2026-05-31] ingest | LSTNet: Long- and Short-Term Temporal Patterns (Lai et al., SIGIR 2018)

Ingest Lai et al. (CMU, SIGIR 2018) LSTNet。首个跨维度 MTS 深度学习模型——CNN (短期局部) + RNN/GRU (长期趋势) + Skip-RNN skip=p (周期季节) + AR (尺度不变线性)。~1,728 citations，开创 CD 建模路线。

创建的页面：[[source-lstnet]], [[lstnet]]
更新的页面：[[cross-dimension-dependency]], [[index]], [[log]]

## [2026-05-31] ingest | GTR: Global Temporal Retrieval (Cao et al., ICLR 2026)

Ingest Cao et al. (HKUST-GZ/HKUST/SDU, ICLR 2026) GTR。轻量级可插拔全局时序检索模块——自适应全局时序嵌入 + 绝对位置检索 + 2D 卷积局部-全局融合。核心发现：全局周期相关性 (0.96) 强于局部邻近 (0.94)。MLP backbone 仅 0.98M 参数 (19% of iTransformer)。6 数据集 SOTA，Solar 降 8.2% MSE。

创建的页面：[[source-gtr]], [[gtr]]
更新的页面：[[index]], [[log]]

## [2026-05-31] ingest | TEDM: Elucidated Diffusion Models for TS (Carrillo et al., ICLR 2026)

Ingest Carrillo et al. (DLR, ICLR 2026) TEDM。首次将 EDM 框架适配时序预测——扩散时间 = 物理时间 (O(SH)→O(H))，经验估计噪声/尺度 schedule，structured noise + denoiser + ODE/SDE 数值积分。轻量架构 21MB / 0.004s-batch，ETTh2/ETTm2/Exchange SOTA。对角线近似下极简推理适配实时部署。

创建的页面：[[source-tedm]], [[tedm]]
更新的页面：[[edm]], [[simdiff]], [[index]], [[log]]

## [2026-05-31] ingest | PHAT: Modeling Period Heterogeneity (Ma et al., ICLR 2026)

Ingest Ma et al. (USTC, ICLR 2026) PHAT。周期异质性感知 Transformer——FFT 检测周期→按周期分桶→3D 张量展开 (variate groups × phase-aligned time × intra-period offsets)→PNA (Positive-Negative Attention) X 形注意 + modulation gating→cross-bucket masking 防干扰→Bucket B0 处理非周期变量。14 datasets × 18 baselines → 73.95% metrics SOTA, top-2 84.38%。

创建的页面：[[source-phat]], [[phat]]
更新的页面：[[periodicity-modeling-in-time-series]], [[index]], [[log]]

## [2026-05-31] ingest | CoRA: Covariate-Aware Adaptation of TSFMs (ICLR 2026)

Ingest Qin et al. (ICLR 2026, double-blind) CoRA。TSFM 协变量感知适配框架——冻结预训练 backbone 作 embedding extractor，Causality Embedding (Granger 因果评估) + zero-initialized condition-injection (防灾难遗忘)，支持多模态协变量 (时序+语言+图像)；31.1% MSE reduction on covariate-aware benchmarks，兼容 TimesFM/Chronos-Bolt/Moirai。

创建的页面：[[source-cora]], [[cora-tsfm]]
更新的页面：[[index]], [[log]]

## [2026-05-31] ingest | xCPD: Routing Channel-Patch Dependencies (Li et al., ICLR 2026)

Ingest Li et al. (UTokyo + MSRA, ICLR 2026) xCPD。图频谱分解 + 动态 MoE routing 实现 patch 级通道依赖自适应建模——频谱嵌入→低/中/高频分组→频谱路由。4 backbone × 9 数据集一致提升；CI backbone 零样本迁移最大获益 15.2%。

创建的页面：[[source-xcpd]], [[xcpd]]
更新的页面：[[index]], [[log]]

## [2026-05-31] ingest | CPiRi: Channel Permutation-Invariant Relational Interaction (Xu et al., ICLR 2026)

Ingest Xu et al. (SHUFE/ZUFE, ICLR 2026) CPiRi。CI+CD 解耦框架——frozen CI 时序编码器 + 可训练 CD 空间模块 + 通道 shuffle 训练策略实现排列不变跨通道交互；CD 模型通道重排后误差 +400%，CPiRi 保持稳定。

创建的页面：[[source-cpiri]], [[cpiri]]
更新的页面：[[channel-independence]], [[cross-dimension-dependency]], [[index]], [[log]]

## [2026-05-31] ingest | TimeMixer: Decomposable Multiscale Mixing (Wang et al., ICLR 2024)

Ingest Wang, Wu et al. (Ant Group / Tsinghua, ICLR 2024) TimeMixer。全 MLP 架构，PDM（Past-Decomposable-Mixing）在 fine-to-coarse 和 coarse-to-fine 两方向分别混合多尺度季节与趋势分量；FMM（Future-Multipredictor-Mixing）集成多尺度预测器。长短期预测均 SOTA——Weather MSE 0.240（vs PatchTST 0.265），Solar-Energy MSE 0.216（↓24.7%）。

创建的页面：[[source-timemixer]], [[timemixer]]
更新的页面：[[index]], [[log]]

## [2026-05-31] ingest | MTGNN: Connecting the Dots (Wu et al., KDD 2020)

Ingest Wu, Pan, Long, Jiang, Zhang (UTS/Monash, KDD 2020) MTGNN。首个通用 GNN-based MTS 预测框架，端到端学习图结构：graph learning layer（单向稀疏邻接矩阵）、mix-hop propagation（防过平滑）、dilated inception temporal convolution（多尺度周期）、curriculum learning。SOTA on Solar/Traffic/Electricity；无空间先验下与 METR-LA/PEMS-BAY 上预定义图 STGNN 持平。

创建的页面：[[source-mtgnn]], [[mtgnn]]
更新的页面：[[mtgnn]]（source_count 1→2）, [[index]], [[log]]

## [2026-05-30] ingest | PatchTST: A Time Series is Worth 64 Words (Nie et al., ICLR 2023)

Ingest Nie, Nguyen, Sinthong & Kalagnanam (Princeton/IBM, ICLR 2023) PatchTST 论文。PatchTST 是首个将 patch tokenization 和 channel independence 同时引入时序 Transformer 的模型，证明正确设计下 Transformer 可超越简单线性模型。Patching 将时间序列分段为子序列级 token（P=16, S=8），降低注意力复杂度并保留局部语义；Channel Independence 独立处理各通道，共享权重增加训练数据量。在大数据集上取得 21% MSE 降幅（vs 最佳 Transformer 基线），训练时间最高 22× 加速。自监督 masked patch autoencoder 支持表示学习和迁移学习。

创建的页面：[[source-patchtst]], [[patchtst]]
更新的页面：[[patch-based-tokenization]], [[channel-independence]], [[instance-normalization]], [[informer]], [[lstf]], [[tslib]], [[simdiff]], [[index]], [[log]]

## [2026-05-30] lint | 全量 Wiki 修复
修复 Lint 报告 + Oracle 两轮验证中发现的所有问题：
- 修复 17 个拼写错误/不一致的引用 slug
- 修复 source_count 不一致的页面
- 降级 confidence=high 但 source_count<2 的页面为 medium/low
- 为 12 个 source_count=0 的 source-summary 页面添加自引用脚注
- 将 10 个脚注定义从纯文本格式转为 `[[wikilink]]` 格式
- 为 6 个非 source 的 source_count=0 页面添加自引用并设 confidence=low
- 移除 kellerjordan-muon-blog 断裂引用
- 修复脚注格式问题（孤立冒号）
- index.md 全面修复：去重、去幽灵、补缺失
更新的页面：约 100 个文件

## [2026-05-30] ingest | Crossformer: Transformer Utilizing Cross-Dimension Dependency for MTS Forecasting (Zhang & Yan, ICLR 2023)

Ingest Zhang & Yan (ICLR 2023) Crossformer 论文。Crossformer 是首个显式利用跨维度依赖的 MTS Transformer，提出 DSW embedding（2D 向量阵列）、TSA layer（两阶段注意力 + Router 机制）和 HED（分层编码器-解码器）。在 6 个数据集 58 个设置中 36 个 top-1、51 个 top-2。Router 机制后被 CVPE 借鉴。

创建的页面：[[source-crossformer-2023]], [[crossformer]], [[cross-dimension-dependency]], [[dsw-embedding]], [[two-stage-attention]], [[router-mechanism-for-cross-dimension]], [[hierarchical-encoder-decoder-ts]]
更新的页面：[[channel-independence]], [[patch-based-tokenization]], [[lstf]], [[cvpe]], [[index]], [[log]]

## [2026-05-30] ingest | CVPE: Enhancing Channel-Independent Time Series Forecasting via Cross-Variate Patch Embedding (Shin & Zhang, arXiv 2025)

下载 arXiv 2505.12761v3 PDF 并 ingest。CVPE 由 Donghwa Shin (Humanity Unleashed / UVA) 和 Edwin Zhang (OpenAI) 提出，是一种轻量级模块，将跨变量上下文注入通道独立 (CI) 时间序列预测模型，仅需修改 patch embedding 步骤。核心创新：(1) 可学习位置编码 $W_P \in \mathbb{R}^{P \times d_m}$ 编码 patch 在时间和变量维度上的相对位置；(2) Router-Attention 机制（借鉴 Crossformer）通过两步 MHA（聚合-分发）高效注入跨变量信息，复杂度 $O(NP)$；(3) 仅修改 patch embedding 层，保留 CI backbone 鲁棒性。集成到 Time-LLM (GPT-2 backbone) 后，Weather ↓4.6% MSE, Traffic (Modified) ↓6.7% MSE；但 ETTh2/ETTm2 ↑5.2%（过拟合弱相关特征）。

创建的页面：[[source-cvpe-2025]], [[cvpe]], [[router-attention-for-cvpe]], [[learnable-patch-position-encoding]]
更新的页面：[[channel-independence]], [[patch-based-tokenization]], [[multimodal-time-series-forecasting]], [[index]], [[log]]

## [2026-05-28] ingest | UrbanDiT: Diffusion Transformers as Open-World Spatiotemporal Foundation Models (Yuan et al., NeurIPS 2025, 完整论文)

收到完整论文 PDF（arXiv:2411.12164v2），对之前基于摘要+README 创建的 Wiki 页面进行全面重写和大幅扩展。新增核心内容：
- 数据统一化机制（3D CNN / GCN / temporal patching）
- Rectified Flow 训练（InstaFlow / 25× 加速 vs DDPM）
- 掩码策略公式 $X_t = X_t \odot (1-M) + X_0 \odot M$
- 统一提示学习：三个 memory pool（时域/频域/空域）+ task-specific mask prompt 的完整实现细节
- 消融实验（频域 prompt 影响最大）
- 三种模型规模（S/M/L）+ 扩展性分析
- 6 grid + 3 graph 数据集的完整统计
- 20+ 基线的全面对比
- 关键性能数据（11.3% 提升 on forward prediction, 30.4% 提升 on backward prediction）

创建的页面：[[unified-prompt-learning]]
更新的页面：[[source-urbandit]], [[urbandit]], [[spatio-temporal-foundation-model]], [[index]], [[log]]
源文件：raw/urbandit.pdf

## [2026-05-13] ingest | Generative Modeling with Flux Matching (Pao-Huang et al., Stanford, arXiv 2026)

下载 arXiv 2605.07319 PDF 并 ingest。Flux Matching 由 Peter Pao-Huang、Xiaojie Qiu 和 Stefano Ermon（Stanford University）提出，是一种全新生成建模范式，将 score-based 模型推广到任意"生成向量场"（不限于保守的得分函数）。核心创新：(1) 基于 Fokker-Planck 平稳条件的 Flux Matching 损失，不要求逐点匹配得分，仅匹配概率通量的散度；(2) 投影 Fisher 散度 (Projected Fisher Divergence)，在保持 $L^2(p_{\text{data}})$ 几何的同时兼容非保守向量场；(3) 噪声退火扩展使其可接入现有扩散框架。应用：加速采样（优化混合速度）、可解释生成（RNA 速度的机制性 ODE）、因果掩码嵌入有向依赖、独立图像生成（CIFAR-10 / CelebA）。

创建的页面：[[source-2605-07319]], [[flux-matching]], [[projected-fisher-divergence]], [[generative-vector-field]]
更新的页面：[[index]], [[log]], [[score-matching]], [[fokker-planck-equation]], [[score-based-generative-modeling]]

## [2026-05-12] ingest | UrbanDiT: Diffusion Transformers as Open-World Spatiotemporal Foundation Models (NeurIPS 2025)

Ingested UrbanDiT paper from Zotero storage (Yuan et al., Tsinghua FIB Lab, NeurIPS 2025). UrbanDiT is a spatiotemporal foundation model based on Diffusion Transformer (DiT) architecture with prompt learning, unifying diverse urban spatiotemporal data types. Supports four tasks: bi-directional prediction, temporal interpolation, spatial extrapolation, and spatio-temporal imputation. Key advantage: zero-shot generalization surpassing many trained baselines. Applicable to traffic flow, crowd movement, taxi demand, bike-sharing, cellular network traffic, etc.

创建的页面：[[source-urbandit]], [[urbandit]]
更新的页面：[[index]], [[log]]

## [2026-05-12] ingest | Flow-GRPO: Training Flow Matching Models via Online RL (NeurIPS 2025)

下载 arXiv 2505.05470 PDF 并 ingest。Flow-GRPO 首次将在线策略梯度 RL（GRPO）引入流匹配模型。核心创新：(1) ODE-to-SDE 转换将确定性 ODE（dxt = vt dt）转换为等效 SDE，通过 Fokker-Planck 方程推导出漂移系数 fSDE = vt + (σt²/2)∇log pt，最终得到 Euler-Maruyama 离散化更新规则，在保持边缘分布的前提下引入随机性；(2) Denoising Reduction 训练时用 10 步去噪加速训练 4 倍以上，推理时保持 40 步保证质量。在 GenEval 上将 SD3.5-M 准确率从 63% 提升至 95%，超越 GPT-4o，且 reward hacking 极低。

创建的页面：[[source-flow-grpo]], [[ode-to-sde-conversion]], [[denoising-reduction]], [[flow-grpo]]
更新的页面：[[index]], [[log]]

## [2026-05-11] ingest | GSLI: Graph Structure Learning for Spatial-Temporal Imputation (AAAI 2025)

Ingested Yang et al. (Nankai University & HIT Shenzhen, AAAI 2025) paper proposing multi-scale graph structure learning for spatial-temporal imputation. GSLI addresses feature heterogeneity and cross-feature spatial dependencies through three innovations: (1) Node-scale graph structure learning — independent meta-graphs per feature with prominence modeling, solving the problem that standard graph convolution cannot handle different spatial correlations for different features (Propositions 1 & 2); (2) Feature-scale graph structure learning — meta-feature graph capturing common spatial correlations across features within all stations; (3) Cross-feature and cross-temporal representation learning via Transformer self-attention. Evaluated on 6 real-world incomplete datasets with consistent superiority across MCAR/MAR/MNAR mechanisms.

创建的页面：[[source-yang-gsli-2025]], [[gsli]], [[node-scale-graph-structure-learning]], [[feature-scale-graph-structure-learning]], [[prominence-modeling-gsl]]
更新的页面：[[imputeformer]], [[cofill]], [[traffic-forecasting]], [[index]], [[log]]

## [2026-05-11] maintenance | ImputeFormer 精读增强

基于微信公众号论文精读文章补充了 ImputeFormer 页面内容：
- 增加设计动机中的频谱可视化证据（图 1：低秩模型 vs 深度模型的奇异值分布差异）
- 增加相关工作的细化分类（低秩类：TRMF、TiDER；深度类：GRU-D、BRITS、GAIN、PriSTI、CSDI 等）
- 增加详细的实验结果数据（各数据集 MAE 对比、不同观测率鲁棒性、消融实验具体数值）
- 增加可解释性发现（频谱分析、t-SNE 空间嵌入、inflow/outflow 可视化、填补结果对比）
- 增加未来工作方向（多任务学习、大规模预训练、表示学习）
- 在 source-summary 中补充核心动机（频谱视角）和更完整的消融/鲁棒性数据

更新的页面：[[imputeformer]], [[source-2312-01728]]

## [2026-05-11] ingest | ImputeFormer: Low Rankness-Induced Transformers for Generalizable Spatiotemporal Imputation (KDD 2024)

Downloaded arXiv 2312.01728 PDF and ingested ImputeFormer paper by Nie et al. (Tongji University & Hong Kong Polytechnic University, KDD 2024). ImputeFormer 是一种低秩性引导的 Transformer 时空填补模型，核心创新包括：(1) 时间投影注意力（Projected Attention）通过可学习投影器实现显式低秩分解，复杂度 O(TC)；(2) 空间嵌入注意力（Embedded Attention）利用节点嵌入作为低维代理计算空间相关性，复杂度 O(N·D_emb)；(3) 傅里叶填补损失（Fourier Imputation Loss）基于 DFT 核范数等价性，对填补频谱进行 ℓ1 稀疏正则化。在 10 个基准数据集的点缺失和块缺失场景下均取得 SOTA，训练速度比 SPIN 快 15×。

创建的页面：[[source-2312-01728]], [[imputeformer]], [[projected-attention]], [[embedded-attention]], [[fourier-imputation-loss]]
更新的页面：[[cofill]], [[index]], [[log]]

## [2026-05-11] ingest | CoFILL: Spatiotemporal Data Imputation by Conditional Diffusion (arXiv 2025)

Ingested CoFILL paper by He et al. (Hebei University of Technology, Tiangong University, University of Southern Queensland). CoFILL 是一种用于时空数据填补的新型条件扩散框架，核心创新包括：(1) 非递归扩散结构解决误差累积问题；(2) 双流架构同时处理时域（TCN+GCN）和频域（DCT）特征，通过 Cross-Attention 融合；(3) 双策略预处理（Forward Interpolation + Gaussian Noise）。在 AQI-36、METR-LA、PEMS-BAY 三个数据集上，在 MAE/MSE/CRPS 指标上 12/15 配置达到最优，相比 PriSTI 在 METR-LA Block 场景提升 10.22%。

创建的页面：[[source-cofill-spatiotemporal-imputation]], [[cofill]], [[dual-stream-temporal-frequency-processing]]
更新的页面：[[generative-time-series-forecasting]], [[spatio-temporal-foundation-model]], [[traffic-forecasting]], [[index]], [[log]]

## [2026-05-09] ingest | A Fourier Space Perspective on Diffusion Models / EqualSNR (Microsoft Research, 2025)

Ingested arXiv:2505.11278 by Falck et al. (Microsoft Research). 论文从傅里叶空间重写 DDPM 前向过程，给出每频率 SNR 公式 $s_t^{\mathrm{DDPM}}(i)=\bar\alpha_t C_i/(1-\bar\alpha_t)$，说明自然图像等数据的傅里叶功率律会让高频分量更早、更快降 SNR。核心贡献包括：(1) 理论与 KDE 可视化证明高频快速加噪会使反向后验 $q(y_{t-1}\mid y_t)$ 更易偏离单一高斯假设；(2) 提出 EqualSNR，令 $\Sigma_{ii}=cC_i$ 使所有频率等 SNR 加噪，并给出 $C^{-1/2}$ 加权傅里叶损失及其 ELBO 解释；(3) 在 CIFAR-10/CelebA/LSUN Church 上 FID 与 DDPM 大体持平，在高频谱统计与 Dots 高频任务上显著优于 DDPM；(4) FlippedSNR 多次训练失败，提示低频到高频层级可能具有优化价值但非绝对必要。

创建的页面：[[source-equal-snr]], [[equal-snr]], [[frequency-hierarchy-in-diffusion]]
更新的页面：[[diffusion-model]], [[frequency-based-noise-control]], [[ddpm]], [[inductive-bias-shaping]], [[index]], [[log]]

## [2026-05-09] ingest | An Analytical Theory of Spectral Bias in the Learning Dynamics of Diffusion Models (NeurIPS 2025, Harvard)

Ingested Wang & Pehlevan (Kempner Institute, Harvard, NeurIPS 2025) 论文，首次对"扩散模型为什么先学低频"给出严格理论解答。核心贡献：利用高斯等价原理求解线性 denoiser 的梯度流闭式解，积分 PF-ODE 得到生成分布的解析表达式。发现反比方差谱定律 $\tau_k^* \propto \lambda_k^{-1}$——高方差模式（粗结构）比低方差模式（细纹理）收敛快一个数量级。扩展到深度线性网络和卷积网络，证明权重共享加速但不消除偏置，而局部卷积带来质的改变。MLP-UNet 实验确认谱定律存在；CNN-UNet 中谱偏置几乎消失，说明卷积架构重塑了学习动力学。

创建的页面：[[source-spectral-bias-learning-dynamics]], [[spectral-bias-training-dynamics]]
更新的页面：[[frequency-based-noise-control]], [[inductive-bias-shaping]], [[frequency-diffusion]], [[index]], [[log]]

## [2026-05-09] ingest | SAGD: Spectrally Anisotropic Gaussian Diffusion (arXiv 2510.09660)

Ingested SAGD 完整版论文（Scimeca, Jiralerspong, Earnshaw, Hartford, Bengio, 2025），将 workshop 版（2502.10236）的频域噪声控制形式化为各向异性高斯协方差 $\Sigma_w$ 框架。核心理论贡献：(1) 推导各向异性 score-$\epsilon$ 关系 $\nabla_{x_t} \log q_{w,t} = -\frac{1}{\sigma_t}\Sigma_w^{-1}\epsilon_\theta$；(2) 证明 $\Sigma_w \succ 0$ 时 $t \to 0$ score 收敛到真实数据 score；(3) rank-deficient $\Sigma_w$ 下 projected score 的选择性忽略理论。提出 plw-SAGD（幂律加权）和 bpm-SAGD（带通掩码）两种算子。ImageNet-1k 256×256 DiT 实验 FID 8.68→7.55（↓13%）。Workshop 版标记为 superseded。

创建的页面：[[source-sagd]]
更新的页面：[[source-2502-10236]]（superseded），[[frequency-diffusion]]，[[frequency-based-noise-control]]，[[inductive-bias-shaping]]，[[two-band-mixture-noise]]，[[index]]，[[log]]

## [2026-05-09] ingest | Elucidating the SNR-t Bias of Diffusion Probabilistic Models (CVPR 2026)

Ingested Yu et al. (AMAP Alibaba Group & Lanzhou University, CVPR 2026). 论文识别并理论证明了扩散模型中的 SNR-t Bias——推理阶段预测样本 SNR 与时间步之间的错配。核心贡献：(1) 通过滑动窗口实验发现 Key Finding 1（低 SNR → 高估噪声预测）和 Key Finding 2（逆过程 SNR 系统性低于前向过程）；(2) 提出更准确的重建样本假设 $x_\theta^0 = \gamma_t x_0 + \phi_t \epsilon_t$（修复了此前 $x_\theta^0 = x_0 + \phi_t \epsilon_t$ 与方差恒等式的矛盾），严格证明逆过程 SNR 始终低于前向过程 (Theorem 5.1)；(3) 提出 DCW 方法，在小波域对各频率子带做差分校正，用 $\sigma_t$ 动态调度低/高频校正系数。实验覆盖 9 种模型 (IDDPM/ADM/DDIM/A-DPM/EDM/PFGM++/FLUX/Qwen-Image/DiT)、4 个数据集、多种采样步数，FID 降幅最高 42.9%，计算开销仅 0.08%~0.47%。详细数学推导记录在 source-summary 页面 (>100 行)。

创建的页面：[[source-snr-t-bias]], [[snr-t-bias]], [[dcw]]
更新的页面：[[diffusion-model]], [[tweedies-formula]], [[index]], [[log]]

## [2026-05-09] ingest | FreqFlow: Frequency-Aware Flow Matching (arXiv 2026)

Ingested FreqFlow paper (arXiv:2604.15521) by Ren et al. (JHU & ByteDance, 2026). FreqFlow proposes a frequency-aware flow matching framework with a two-branch architecture: a frequency branch that separately processes low- and high-frequency components via DFT/Gaussian filtering, and a spatial branch (ConvNeXt) guided by frequency features. Key innovations: (1) adaptive time-dependent frequency integration $\omega_t = \sigma(\text{MLP}(h_t^L, h_t^H, t))$; (2) dual-domain supervision combining spatial L2 loss and frequency FFT loss; (3) unified frequency branch (ViT) outperforming separate networks. Achieves SOTA FID 1.38 on ImageNet-256, surpassing DiT (+0.79) and SiT (+0.58). Detailed mathematical derivations recorded in technique page (>100 lines).

创建的页面：[[source-freqflow]], [[freqflow]], [[frequency-aware-conditioning]]
更新的页面：[[flow-matching]], [[diffusion-model]], [[frequency-based-noise-control]], [[frequency-diffusion]], [[index]], [[log]]

## [2026-05-09] ingest | Shaping Inductive Bias in Diffusion Models through Frequency-Based Noise Control (ICLR 2025 Workshop)

Ingested Jiralerspong, Earnshaw, Hartford, Bengio & Scimeca (Mila/Valence Labs, 2025) 论文，提出频域扩散方法——通过在前向加噪过程中对噪声的频谱进行目的性操控来显式塑造扩散模型的归纳偏置。核心假设：前向加噪中被抹除的信息恰好是去噪模型有压力学习的信息。提出三种频域加权方式（幂律、指数衰减、带通混合），实验验证5个数据集中3个显著受益，并展示选择性忽略被噪声破坏频段的能力。

创建的页面：[[source-2502-10236]], [[frequency-diffusion]], [[frequency-based-noise-control]], [[inductive-bias-shaping]], [[two-band-mixture-noise]]
更新的页面：[[diffusion-model]], [[edm-design-space]], [[index]], [[log]]

## [2026-05-08] ingest | Demystify Mamba in Vision: A Linear Attention Perspective (NeurIPS 2024)

Ingested Han et al. (Tsinghua & Alibaba, NeurIPS 2024) paper that unifies Mamba and linear attention within a single framework, identifying 6 key differences. Created MILA architecture page and supporting technique/concept pages. Updated 4 existing pages with cross-references.

创建的页面：[[source-demystify-mamba-linear-attention-2024]], [[mamba]], [[mila]], [[linear-attention-unified-framework]], [[forget-gate-in-sequential-models]], [[mamba-block-design]]
更新的页面：[[linear-attention-bias]], [[generalized-positional-encoding-framework]], [[traffic-forecasting]], [[glu-gated-linear-unit]], [[index]], [[log]]

## [2026-05-08] ingest | SpecSTG: A Fast Spectral Diffusion Framework for Probabilistic Spatio-Temporal Traffic Forecasting

Ingest arXiv:2401.08119v3 (Lin, Shi, Han & Gao, 2024)。SpecSTG 是首个在图谱域执行扩散过程的概率时空图预测框架，通过生成图傅里叶表示而非原始序列来利用空间依赖关系，实现 8% RMSE 提升和 3.33× 训练加速。

创建的页面：[[source-2401-08119-specstg]], [[specstg]], [[fast-spectral-graph-convolution]], [[spectral-recurrent-encoder]]
更新的页面：[[traffic-forecasting]], [[generative-time-series-forecasting]], [[index]], [[log]]

## [2026-05-04] ingest | FEDformer: Frequency Enhanced Decomposed Transformer (ICML 2022) — 深度增强
详细 ingest FEDformer 论文完整 PDF，深度增强已有 source-summary 和 entity 页面。创建 3 个核心技术页面，更新 9 个交叉引用页面，并添加反向链接。

核心增强内容：
- **source-summary**：补充 Theorem 1（随机 Fourier 采样理论保证）、RIP 矩阵低秩近似理论、完整架构公式（Encoder/Decoder 的 Equations 1-7、MOEDecomp 公式）、消融研究详细结果（V1/V2/V3 的 10/12/16 改进数）、KS 分布检验完整分析、MOEDecomp vs 单一分解 (+2.96%)、复杂度表格对比、与 Autoformer 的 5 个关键差异
- **entity 页面**：重写为包含完整架构流程、复杂度对比表、6 个数据集的性能汇总、Connection 链完善（11 个关联页面）
- [[frequency-enhanced-block]] — FEB-f/FEB-w 的完整数学公式、递归分解流程、与标准 self-attention 的对比表
- [[frequency-enhanced-attention]] — FEA-f/FEA-w 的交叉注意力设计、消融证据（16/16 改进）、与标准 cross-attention 的对比
- [[moe-decomposition]] — MOEDecomp 的输入自适应加权机制、编码器/解码器中的三层部署、效果对比（+2.96%）、其他分解方法的全面对比

创建的页面：[[frequency-enhanced-block]], [[frequency-enhanced-attention]], [[moe-decomposition]]
更新的页面：[[source-fedformer]], [[fedformer]], [[autoformer]], [[dualsformer]], [[informer]], [[hyperd]], [[frequency-aware-residual-representation]], [[tslib]], [[traffic-forecasting]], [[periodicity-modeling-in-time-series]], [[index]], [[log]]

执行完整 lint 检查并修复以下问题：
- 修正 33 个页面 source_count 与页面内实际引用数量不一致
- 19 个页面 confidence: high → medium（source_count=0 或 1，不满足 high 标准）
- 修复 2 个 typo 断链：probparse → probsparse（informer.md, source-zhou-informer-2021.md）
- 修正 log.md 中 spurious-patterns-in-attention → spurious-patterns（页面不存在）
- 创建 7 个 stub 页面修复 broken wikilinks：energy-based-model, glu-gated-linear-unit, heterogeneous-moe-routing, staeformer, tweedies-formula, score-based-generative-models
- 更新 index.md 添加新 stub 页面条目

Pages created: [[energy-based-model]], [[glu-gated-linear-unit]], [[heterogeneous-moe-routing]], [[staeformer]], [[tweedies-formula]], [[score-based-generative-models]]
Pages updated: [[informer]], [[source-zhou-informer-2021]], [[log]], [[index]] + 33 source_count fixes + 19 confidence fixes

## [2026-05-04] ingest | TimesNet: Temporal 2D-Variation Modeling (ICLR 2023) — 补完

从 Zotero 存储解析 TimesNet 完整 PDF 并增强已有 source-summary。仅保留 arXiv 链接，不存储 PDF。
主要修改：
- **修复**：补充 `source-timesnet.md` 中缺失的脚注定义
- **扩充**：添加 FFT 周期发现公式、TimesBlock 六步架构流程、五个任务详细基准与定量结果、效率分析、加深的批判分析
- 更新 `timesnet.md` 实体页面：Connections 添加内联引用，移除未使用脚注

Pages updated: [[source-timesnet]], [[timesnet]]

## [2026-05-04] ingest | Informer: Beyond Efficient Transformer for Long Sequence Time-Series Forecasting (AAAI 2021 Best Paper)

Ingested Informer paper from Zotero storage. Informer is the seminal work that pioneered efficient Transformer architectures for LSTF, addressing all three vanilla Transformer bottlenecks simultaneously: $O(L^2)$ computation → $O(L \log L)$ via ProbSparse attention, $O(J \cdot L^2)$ memory → $O((2-\epsilon) L \log L)$ via self-attention distilling, and slow autoregressive decoding → one-forward-pass generative decoder. AAAI 2021 Best Paper. Evaluated on ETT, ECL, and Weather datasets, significantly outperforming ARIMA, Prophet, LSTMa, LSTnet, DeepAR, LogTrans, and Reformer. Updated 10 existing pages (autoformer, fedformer, timesnet, source-autoformer, source-fedformer, source-timesnet, source-frets, source-deep-time-series-survey, source-language-in-the-flow-of-time, periodicity-modeling-in-time-series) with cross-references and Informer citations.

Pages created: [[source-zhou-informer-2021]], [[informer]], [[probsparse-self-attention]], [[generative-style-decoder]], [[lstf]]
Pages updated: [[autoformer]], [[fedformer]], [[timesnet]], [[source-autoformer]], [[source-fedformer]], [[source-timesnet]], [[source-frets]], [[source-deep-time-series-survey]], [[source-language-in-the-flow-of-time]], [[periodicity-modeling-in-time-series]], [[index]], [[log]]

## [2026-05-04] ingest | 数学直觉系列（二）：VAE与重参数化
Ingested bluuuuue 小红书技术教程文章（第二期），将重参数化技巧定位为让随机性与梯度共存的结构性方案。核心论点：采样不可导→REINFORCE高方差→两步分离重参数化→双重功效（打通反传+降方差）→适用前提（连续+位置-尺度族）→三大应用（扩散/VLA/SAC）。
创建的页面：[[source-bluuuuue-reparameterization-trick]], [[reparameterization-trick]]
更新的页面：[[variational-autoencoder]], [[elbo]], [[diffusion-model]], [[ddpm-simplified-training-objective]], [[index]], [[log]]

## [2026-05-04] ingest | 数学直觉系列（一）：缩放因子 1/√dₖ —— 注意力机制的数值稳定性条件
Ingested bluuuuue 小红书技术教程文章，将 Scaled Dot-Product Attention 的缩放因子 $1/\sqrt{d_k}$ 重新定位为数值稳定性条件。核心论点：点积方差膨胀（$Var(Z)=d_k$）导致 Softmax 饱和与梯度消失；$1/\sqrt{d_k}$ 将方差归一化至 1；选择 $\sqrt{d_k}$ 而非 $d_k$ 避免过缩放；缩放保持 argmax 不变。更新了 4 个现有注意力稳定性相关页面添加交叉引用。
创建的页面：[[source-bluuuuue-scaling-factor-intuition]], [[scaling-factor-sqrt-dk]]
更新的页面：[[attention-entropy-collapse]], [[attention-logit-explosion]], [[attention-temperature-scaling]], [[key-normalization]], [[index]], [[log]]

## [2026-05-03] query | 多模态数据的语义理解
基于 7 个源文件（MindTS, VoT, TaTS/CTR, Aurora, MoST, UniCA, SimDiff）综合分析多模态语义理解的对齐范式（对比对齐/频域融合/自然共振）、融合策略（注意力引导/交叉视图/同质化/SNR门控/频域加权）和冗余过滤（信息瓶颈压缩/SNR模态选择）。提炼三层统一框架（理论基础→对齐机制→模型实例）和四个开放问题。归档为 analysis 页面。

Pages created: [[multimodal-semantic-understanding]]
Pages updated: [[index]], [[log]]

## [2026-05-03] lint | 近 6 篇论文（42 页面）lint 检查与修复
执行 lint 检查，修复以下问题：
- 修正 aurora.md source_count=5→4（实际仅引用 4 个源文件）
- 重命名 MindTS 系列页面 4 个文件中的脚注 slug：`src-multimodal-ts-ad` → `src-multimodal-ts-anomaly-detection`（不符合源文件命名规则）
- 创建 6 个 stub 页面修复 broken wikilinks：[[signal-to-noise-ratio-modality-selection]], [[opencity]], [[mutual-information]], [[cross-view-text-fusion]], [[contrastive-learning]], [[information-bottleneck-principle]]
- 更新 [[index]] 添加新 stub 页面条目

Pages created: [[signal-to-noise-ratio-modality-selection]], [[opencity]], [[mutual-information]], [[cross-view-text-fusion]], [[contrastive-learning]], [[information-bottleneck-principle]]
Pages updated: [[aurora]], [[mindts]], [[multimodal-time-series-anomaly-detection]], [[fine-grained-time-text-semantic-alignment]], [[content-condenser-reconstruction]], [[index]], [[log]]

## [2026-05-03] ingest | UniExtreme: A Universal Foundation Model for Extreme Weather Forecasting (arXiv 2025)
Ingested UniExtreme paper (arXiv:2508.01426v2) by Ni, Zhang & Liu (HKUST Guangzhou). UniExtreme is the first extreme weather foundation model trained on both labeled data from 18 types of real-world extreme weather events and general meteorological data. Key innovations: (1) Adaptive Frequency Modulation (AFM) — learnable Beta-distribution spectral filters + multi-granularity spatiotemporal band aggregation that captures the "right-shift" spectral disparity between normal and extreme weather regions; (2) Event Prior Augmentation (EPA) — categorized extreme event memory pool + dual-level (intra-type + inter-type) attention fusion that resolves hierarchical extreme diversity and compound event schema. Empirical analysis on ~36.4M normal and ~882K extreme US weather regions confirms spectral right-shift (Wasserstein distance 3.1e-3 vs 2.4e-4) and 86% composite extreme co-occurrence rate. UniExtreme achieves ~11% MAE and ~10% RMSE improvement over best baseline in extreme weather forecasting, and reduces normal-extreme gap by ~37% for MSL. Built HR-Extreme-V2 (26TB, 2019-2024, 18 event types).
Pages created: [[source-uniextreme]], [[uniextreme]], [[extreme-weather-forecasting]], [[adaptive-frequency-modulation]], [[event-prior-augmentation]]
Pages updated: [[aurora]], [[simdiff]], [[timesfm]], [[index]], [[log]]

## [2026-05-03] ingest | Language in the Flow of Time: TaTS (ICLR 2026)
Ingested TaTS paper (arXiv:2502.08942) by Li et al. (UIUC/Meta/IBM Research). TaTS is a plug-and-play multimodal time series framework that treats time-series-paired texts as auxiliary variables, enabling any existing TS model to handle multimodal data without architecture modification. Key innovations: (1) Chronological Textual Resonance (CTR) — the discovery that time-series-paired texts exhibit periodic properties mirroring the original time series, motivated by the Platonic Representation Hypothesis; (2) TT-Wasserstein — a metric to quantify CTR level and alignment quality; (3) Texts as Time Series (TaTS) — a simple framework that encodes texts via LLM, reduces dimensionality via MLP, and concatenates as auxiliary variables. Evaluated on 18 datasets across 9 TS models, achieving >5% average improvement on 6/9 datasets and >30% on the largest dataset. Compared with VoT (LLM reasoning), MindTS (anomaly detection), UniCA (covariate adaptation), Aurora (generative foundation model), and Chronos (tokenization).
Pages created: [[source-language-in-the-flow-of-time]], [[tats]], [[chronological-textual-resonance]], [[tt-wasserstein]], [[texts-as-auxiliary-variables]]
Pages updated: [[multimodal-time-series-forecasting]], [[vot]], [[chronos]], [[endogenous-text-alignment]], [[fine-grained-time-text-semantic-alignment]], [[aurora]], [[index]], [[log]]

## [2026-05-03] ingest | Aurora: Towards Universal Generative Multimodal Time Series Forecasting (arXiv 2026)
Ingested Aurora paper (arXiv:2509.22295) by Wu, Jin, Qiu, Chen, Shu, Yang & Guo. Aurora is the first Multimodal Time Series Foundation Model supporting multimodal inputs (text, image, numerical) and zero-shot inference. Key innovations: (1) Modality-Guided Multi-head Self-Attention — extracts domain knowledge from text/image modalities via tokenization-encoding-distillation and injects it into temporal representation modeling; (2) Prototype-Guided Flow Matching — uses multimodal representations to generate conditions and prototypes for future tokens, enabling generative probabilistic forecasting. Evaluated on 5 benchmarks (TimeMMD, TSFM-Bench, ProbTS, TFB, EPF), achieving SOTA on both unimodal and multimodal scenarios. Aurora fills the gap between single-modal TSFMs (TimesFM, Chronos) and end-to-end multimodal supervised models by supporting both multimodal inputs and zero-shot inference.
Pages created: [[source-aurora]], [[aurora]], [[modality-guided-self-attention]], [[prototype-guided-flow-matching]], [[generative-time-series-forecasting]]
Pages updated: [[multimodal-time-series-forecasting]], [[simdiff]], [[most]], [[timesfm]], [[chronos]], [[flow-matching]], [[vot]], [[mindts]], [[index]], [[log]]

## [2026-05-03] ingest | VoT: Event-Driven Reasoning and Multi-Level Alignment for Time Series Forecasting (ICLR 2026)
Ingested VoT paper (arXiv:2603.15452) from East China Normal University. VoT is a multimodal time series forecasting method that unlocks the value of text through two complementary mechanisms: (1) Event-driven Reasoning with Historical In-Context Learning (HIC) — a three-step generative pipeline that uses LLMs to reason over exogenous text (news, policy documents) and retrieves corrected historical examples as error-informed guidance; (2) Multi-level Alignment — Endogenous Text Alignment (ETA) at the representation level (decomposed trend/seasonal contrastive learning) and Adaptive Frequency Fusion (AFF) at the prediction level (learnable per-band frequency fusion). Evaluated on 10 real-world datasets, achieving 20/20 first-place counts against baselines. Same lab (ECNU) as MindTS.
Pages created: [[source-event-driven-ts-forecasting]], [[vot]], [[event-driven-reasoning]], [[historical-in-context-learning]], [[multi-level-alignment]], [[endogenous-text-alignment]], [[adaptive-frequency-fusion]]
Pages updated: [[multimodal-time-series-forecasting]], [[fine-grained-time-text-semantic-alignment]], [[mindts]], [[content-condenser-reconstruction]], [[index]], [[log]]

## [2026-05-03] ingest | Multimodal Time Series Anomaly Detection with Semantic Alignment and Condensed Interaction (ICLR 2026)
Ingested MindTS paper (arXiv:2603.21612) from East China Normal University. MindTS is the first dedicated multimodal anomaly detection model that jointly leverages time series and text modalities. Key innovations: (1) fine-grained time-text semantic alignment via cross-view fusion of endogenous and exogenous text, and (2) content condenser reconstruction using Information Bottleneck principle to filter redundant text and enhance cross-modal interaction. Evaluated on 6 real-world multimodal datasets, outperforming 17 baselines.
Pages created: [[source-multimodal-ts-anomaly-detection]], [[mindts]], [[multimodal-time-series-anomaly-detection]], [[fine-grained-time-text-semantic-alignment]], [[content-condenser-reconstruction]]
Pages updated: [[multimodal-time-series-forecasting]], [[channelmts]], [[most]], [[multi-modality-refinement]], [[index]], [[log]]

## [2026-04-26] maintenance | Wiki reset
Cleared sample/demo content. Vault is empty and ready for first ingest.

## [2026-04-27] ingest | Mathematical Foundations of Reinforcement Learning (Readme + Grid World Code)
Ingested two source files from `raw/math-foundation-rl/`. Created full wiki scaffolding for the RL textbook and its grid-world environment code.
Pages created: [[source-math-foundation-rl-readme]], [[source-grid-world-code-readme]], [[math-foundation-of-reinforcement-learning]], [[shiyu-zhao]], [[grid-world-environment]], [[bellman-equation]], [[temporal-difference-learning]], [[rl-learning-path-mfrl]]
Pages updated: [[index]], [[log]]

## [2026-04-27] ingest | HyperD: Hybrid Periodicity Decoupling Framework for Traffic Forecasting
First ingest. Downloaded arXiv 2511.09275 PDF and created full wiki scaffolding.
Pages created: [[source-hyperd-hybrid-periodicity-decoupling]], [[hyperd]], [[hybrid-periodicity-decoupling]], [[traffic-forecasting]], [[frequency-aware-residual-representation]], [[spatial-temporal-attentive-encoder]], [[dual-view-alignment-loss]], [[demlp-decoder]]
Pages updated: [[index]], [[log]]

## [2026-04-30] ingest | ChannelMTS: Multi-modal Time-Series Framework for High-Speed Railway Channel Prediction
Ingested KDD 2026 paper from Zotero storage. ChannelMTS solves HSR channel prediction by integrating environmental information (position, K-factor, RMS delay) with channel states through retrieval-augmented statistical channel (RAGC), modality alignment (median+IQR normalization), and adaptive fusion.
Pages created: [[source-channelmts]], [[channelmts]], [[retrieval-augmented-statistical-channel]]
Pages updated: [[multimodal-time-series-forecasting]], [[index]], [[log]]

## [2026-04-29] ingest | UniCA: Unified Covariate Adaptation for Time Series Foundation Model
Ingested ICLR 2026 paper from Zotero storage. UniCA solves the problem of adapting Time Series Foundation Models (TSFMs) to handle heterogeneous covariates (categorical, image, text).
Pages created: [[source-unca]], [[unified-covariate-adaptation]], [[covariate-homogenization]], [[heterogeneous-covariates]], [[conditional-attention-pooling]], [[multimodal-time-series-forecasting]], [[timesfm]], [[source-timesfm]], [[chronos]], [[source-chronos]]
Pages updated: [[index]], [[log]]
为便于理解，扩充了 11 个极短的强化学习概念/算法页面。
扩充的页面：[[mdp-formal-definition]], [[exploration-vs-exploitation]], [[value-iteration]], [[policy-iteration]], [[policy-evaluation]], [[truncated-policy-iteration]], [[q-learning-algorithm]], [[sarsa-algorithm]], [[expected-sarsa]], [[epsilon-greedy]], [[contraction-mapping-theorem]]
主要增加内容：算法细节、收敛性分析、对比表格、变体扩展等。

## [2026-04-27] ingest | Mathematical Foundations of RL Chapters 1/2/7 (Deep Ingest)
第二轮深度 ingest：围绕第 1/2/7 章补充 MDP、贝尔曼方程与 TD 算法主线，新增章节级 source-summary 与算法专题页。
Pages created: [[source-chapter-1-basic-concepts]], [[source-chapter-2-state-values-and-bellman-equation]], [[source-chapter-7-temporal-difference-methods]], [[mdp-formal-definition]], [[policy-evaluation]], [[action-value-function]], [[sarsa-algorithm]], [[expected-sarsa]], [[n-step-sarsa]], [[q-learning-algorithm]], [[on-policy-vs-off-policy]]
Pages updated: [[bellman-equation]], [[temporal-difference-learning]], [[grid-world-environment]], [[rl-learning-path-mfrl]], [[math-foundation-of-reinforcement-learning]], [[index]], [[log]]

## [2026-04-28] ingest | Understanding Diffusion Models: A Unified Perspective (Luo, 2022)
核心论文 ingest：扩散模型统一视角教程论文，提供 VAE → HVAE → VDM 的完整数学推导。
Pages created: [[source-understanding-diffusion-models]], [[diffusion-model]], [[elbo]], [[variational-autoencoder]], [[score-function]], [[classifier-guidance]], [[classifier-free-guidance]]
Pages updated: [[index]], [[log]]

## [2026-04-27] ingest | Mathematical Foundations of RL Chapters 3/4/5 (Deep Ingest)
第三轮深度 ingest：补齐最优性方程、动态规划算法与蒙特卡洛主线。
Pages created: [[source-chapter-3-optimal-state-values-and-bellman-optimality-equation]], [[source-chapter-4-value-iteration-and-policy-iteration]], [[source-chapter-5-monte-carlo-methods]], [[bellman-optimality-equation]], [[value-iteration]], [[policy-iteration]], [[truncated-policy-iteration]], [[monte-carlo-methods-rl]], [[epsilon-greedy]], [[exploration-vs-exploitation]], [[contraction-mapping-theorem]]
Pages updated: [[bellman-equation]], [[policy-evaluation]], [[temporal-difference-learning]], [[rl-learning-path-mfrl]], [[math-foundation-of-reinforcement-learning]], [[index]], [[log]]

## [2026-04-29] lint | 全量 lint 检查与修复
执行完整 lint 检查，修复以下问题：
- 修复 9 个 wikilinks 指向不存在页面
- 修正 39 个页面 source_count 不一致
- 将 142 个页面的 confidence 从 high 改为 medium（source_count=1 不满足 high 标准）
- 修复 3 个 source-summary 引用 raw/ 目录的错误
- 为 2 个孤立页面添加入口链接
- 修正 9 个页面中对不存在源文件的引用

## [2026-04-28] ingest | Deep Time Series Forecasting — 12 papers
Bulk ingest of 12 papers covering frequency-domain models, periodicity-based approaches, spatio-temporal forecasting, and a comprehensive survey.
Pages created: [[source-dualformer]], [[source-fedformer]], [[source-frets]], [[source-afe-tfnet]], [[source-timesnet]], [[source-penguin]], [[source-prnet]], [[source-autoformer]], [[source-tips]], [[source-st-resnet]], [[source-astgcn]], [[source-deep-time-series-survey]], [[dualsformer]], [[fedformer]], [[timesnet]], [[autoformer]], [[tslib]]
Pages updated: [[traffic-forecasting]], [[hyperd]], [[hybrid-periodicity-decoupling]], [[frequency-aware-residual-representation]], [[index]], [[log]]

## [2026-04-28] analysis | 新增"时序周期性建模文献梳理"专题研究
Added a comprehensive literature review page that synthesizes periodicity modeling approaches (frequency-domain, decomposition-based, adaptive period extraction) across the ingested time series forecasting papers.
Pages created: [[periodicity-modeling-in-time-series]]
Pages updated: [[index]], [[log]]

## [2026-04-28] ingest | DDPM: Denoising Diffusion Probabilistic Models (NeurIPS 2020)
里程碑式论文，首次证明扩散模型可生成高质量图像。CIFAR-10 达到 IS 9.46, FID 3.17。建立扩散模型与去噪得分匹配的数学等价性，提出简化训练目标 L_simple。
Pages created: [[source-ddpm]], [[ddpm]], [[ddpm-simplified-training-objective]]
Pages updated: [[diffusion-model]], [[ncsn]], [[index]], [[log]]

## [2026-04-28] ingest | Score-Based SDE: SMLD and DDPM unified (ICLR 2021)
里程碑论文，用 SDE 统一 NCSN (SMLD) 和 DDPM。引入 VE SDE、VP SDE、Sub-VP SDE，PC 采样器，概率流 ODE。CIFAR-10 取得 IS 9.89, FID 2.20，NLL 2.99 bits/dim。首次实现 1024×1024 生成。
Pages created: [[source-sde]], [[score-based-sde]], [[predictor-corrector-sampling]], [[probability-flow-ode]]
Pages updated: [[diffusion-model]], [[ncsn]], [[ddpm]], [[index]], [[log]]

## [2026-04-28] ingest | DPM-Solver: fast ODE solver for diffusion models (NeurIPS 2022)
快速扩散模型采样，利用半线性 ODE 结构在约 10 步内生成高质量样本。揭示 DDIM 等价于 DPM-Solver-1。提出一/二/三阶求解器，训练免费、即插即用。CIFAR-10: 4.70 FID@10 NFE, 2.87@20。
Pages created: [[source-dpm-solver]], [[dpm-solver]]
Pages updated: [[diffusion-model]], [[index]], [[log]]

## [2026-04-28] ingest | Consistency Models (ICML 2023)
单步生成扩散模型，通过学习 PF ODE 轨迹上任意点到起点的映射。支持蒸馏训练 (CD) 和独立训练 (CT) 两种模式。保留多步采样和零样本编辑能力。CIFAR-10: 1步 FID 3.55, 2步 2.93。
Pages created: [[source-consistency-models]], [[consistency-models]]
Pages updated: [[diffusion-model]], [[index]], [[log]]

## [2026-04-28] correction | 补充 HyperD 到周期性建模专题
HyperD (2025) 是短/长周期解耦的代表性工作，原专题遗漏。补充 HyperD 章节、频率分离策略表格、时间线标记。
Pages updated: [[periodicity-modeling-in-time-series]]

## [2026-04-28] ingest | Tutorial on Diffusion Models for Imaging and Vision
Ingested Stanley Chan's diffusion model tutorial (arXiv:2403.18103v3). This comprehensive tutorial covers VAE, DDPM, SMLD, SDE, and Fokker-Planck equations with rigorous mathematical foundations.
Pages created: [[source-chan-diffusion-tutorial]]
Pages updated: [[index]], [[log]]

## [2026-04-28] ingest | ConFormer: Accident-Informed Traffic Forecasting (KDD 2026)
Ingested KDD 2026 paper on accident-aware traffic forecasting. ConFormer addresses the critical gap where existing models fail during accidents which create non-stationary perturbations with directional shockwaves.
Pages created: [[source-conformer]], [[conformer]], [[guided-layer-normalization]], [[accident-aware-traffic-forecasting]]
Pages updated: [[traffic-forecasting]], [[index]], [[log]]

## [2026-04-28] enhancement | 添加论文发表 venue 信息
通过 web search 补充各模型的中稿会议/期刊信息，添加到时间线表格。确认 HyperD 中稿 AAAI 2026。
Pages updated: [[periodicity-modeling-in-time-series]]

## [2026-04-28] ingest | TQNet: Temporal Query Network for Efficient Multivariate Time Series Forecasting
Ingested ICML 2025 论文，提出 Temporal Query (TQ) 技术——用周期性偏移的可学习向量作为注意力 Query，融合全局和局部变量相关性。极简架构（单层注意力 + 浅层 MLP）在 12 个数据集上取得 SOTA。
Pages created: [[source-tqn]], [[tqn]], [[temporal-query-technique]]
Pages updated: [[index]], [[log]]

## [2026-04-28] ingest | SparseTSF: Lightweight and Robust Time Series Forecasting via Sparse Modeling
Ingested TPAMI 2026 论文（ICML 2024 Oral），提出 Cross-Period Sparse Forecasting 技术——通过跨周期下采样将模型参数量降至 1k 以下。首次从理论上证明稀疏技术等价于隐式 L1 正则化。
Pages created: [[source-sparsetsf]], [[sparsetsf]], [[cross-period-sparse-forecasting]]
Pages updated: [[index]], [[log]], [[periodicity-modeling-in-time-series]]

## [2026-04-28] ingest | CycleNet: Modeling Periodic Patterns for Time Series Forecasting (NeurIPS 2024)
Ingested NeurIPS 2024 论文，提出 Residual Cycle Forecasting (RCF) 技术——使用可学习的循环周期 Q ∈ ℝ^(W×D) 显式建模时序数据的周期性模式，然后对残差分量进行预测。CycleNet 在电力、天气、能源等多个数据集上取得 SOTA，参数减少 90%+。RCF 可作为即插即用模块显著提升 PatchTST 和 iTransformer 的性能。
Pages created: [[source-cyclenet]], [[cyclenet]], [[residual-cycle-forecasting]], [[learnable-recurrent-cycles]], [[instance-normalization]]
Pages updated: [[index]], [[log]], [[periodicity-modeling-in-time-series]]

## [2026-04-28] ingest | ALiBi: Attention with Linear Biases Enables Input Length Extrapolation (ICLR 2022)
Ingested ICLR 2022 论文提出 Attention with Linear Biases (ALiBi) 方法——通过在注意力分数上添加与距离成线性关系的偏置来实现位置编码首次实现 Transformer 在训练短序列后能高效外推到更长序列进行推理。1.3B 参数模型在 L=1024 训练可外推到 L=2048 性能与 sinusoidal L=2048 相当训练速度快 11%内存节省 11%。
Pages created: [[source-alibi]], [[alibi]], [[linear-attention-bias]], [[position-extrapolation]], [[geometric-slope-schedule]]
Pages updated: [[index]], [[log]]

## [2026-04-28] ingest | YaRN: Efficient Context Window Extension of Large Language Models (2023)
Ingested 2023 论文提出 YaRN (Yet another RoPE extensioN method) 方法——整合 NTK-aware 插值、NTK-by-parts 插值和注意力温度缩放三项技术在仅使用 <0.1% 原始预训练数据微调后即可达到 SOTA 上下文扩展性能。将 Llama 2 7B/13B 从 4k 扩展到 128k。Dynamic-YaRN 在零微调情况下可扩展 2x 以上上下文。
Pages created: [[source-yarn]], [[yarn]], [[ntk-aware-interpolation]], [[ntk-by-parts-interpolation]], [[attention-temperature-scaling]], [[dynamic-scaling]], [[context-window-extension]]
Pages updated: [[index]], [[log]]

## [2026-04-28] ingest | Long Context, Less Focus: A Scaling Gap in LLMs (Gu et al., 2026)
Ingested 2026 论文提出 PAPerBench 基准评估长上下文下个性化生成和隐私推理能力揭示了统一的长上下文缩放 gap——随着上下文长度增加，所有模型的个性化与隐私性能均一致下降。理论分析表明 Attention Dilution 机制（注意力按 O(1/n) 衰减）是根本原因。大型模型渐进式下降，小模型提前崩溃。
Pages created: [[source-paperbench]], [[paperbench]], [[long-context-scaling-gap]], [[attention-dilution]], [[decoy-injection]], [[long-context-personalization]], [[privacy-reasoning]]
Pages updated: [[index]], [[log]]

## [2026-04-28] ingest | Vetcha 2026: Towards Infinite Length Extrapolation - A Unified Approach
Ingested 2026 论文提出统一位置编码框架 (GPE)，将注意力分数分解为乘法变换和加性偏置。基于此提出 Adaptive Positional Encoding (APE)，结合自适应频率调制和线性+对数+平方根衰减偏置。理论证明无限上下文外推的四个关键条件：收敛归一化、熵有界性、远距离相关性保持 (LDCP)、梯度位置敏感性 (GPS)。同时发布 LongTinyStories 数据集用于长上下文评估。
Pages created: [[source-vetcha-2026-towards-infinite-length-extrapolation]], [[adaptive-positional-encoding]], [[generalized-positional-encoding-framework]], [[convergent-normalization]], [[entropy-boundedness]], [[long-distance-correlation-preservation]], [[gradient-positional-sensitivity]], [[long-tiny-stories-dataset]]
Pages updated: [[index]], [[log]]

## [2026-04-28] ingest | SimDiff: Simpler Yet Better Diffusion Model for Time Series Point Forecasting (AAAI 2026)
Ingested AAAI-26 论文，提出首个纯端到端扩散模型 SimDiff，在时间序列点预测任务上取得 SOTA 结果，无需依赖任何外部预训练或联合训练的回归器。核心创新包括：Normalization Independence (N.I.) 技术缓解分布漂移、Median-of-Means (MoM) 集成将概率样本聚合为精确点估计、统一 Transformer 同时作为去噪器和预测器、无跳跃连接设计避免噪声放大。9 个数据集平均 rank 1.33，推理速度比现有扩散方法提升超 90%。
Pages created: [[source-simdiff]], [[simdiff]], [[normalization-independence]], [[median-of-means-ensemble]], [[patch-based-tokenization]], [[channel-independence]]
Pages updated: [[index]], [[log]]

## [2026-04-28] ingest | QUEST: A Robust Attention Formulation Using Query-Modulated Spherical Attention (ICLR 2026)
Ingested ICLR 2026 论文提出 QUEST (Query-modulated Spherical Attention) 方法——通过仅对键进行 ℓ2 归一化来消除键范数对注意力的"窃取"效应，同时保持每个查询独立控制其注意力锐度。核心洞见：查询范数控制锐度、键范数导致"全局注意力窃取"、Q-K 交叉依赖导致训练不稳定。实验验证：标准注意力在 ViT-Base/Large 上训练崩溃，QUEST 可稳定训练所有规模；ImageNet Top-1 提升 0.5-6.5%；对抗攻击和数据损坏下更鲁棒。
Pages created: [[source-quest]], [[quest-attention]], [[key-normalization]], [[attention-logit-explosion]], [[attention-entropy-collapse]], [[spurious-patterns]]
Pages updated: [[index]], [[log]]

## [2026-04-28] maintenance | ELBO concept page
Created concept page for Evidence Lower Bound (ELBO) covering its definition, derivation via Jensen's inequality and KL divergence, forms in VAE and diffusion models (VDM), and importance in variational inference. Page includes required frontmatter and inline citation placeholder.
Pages created: [[elbo]]
Pages updated: [[index]], [[log]]

## [2026-04-28] ingest | NCSN: Generative Modeling by Estimating Gradients of the Data Distribution (Song & Ermon, 2020)
Ingested NeurIPS 2019/2020 paper proposing Noise Conditional Score Networks (NCSN). Core innovations: score matching for score estimation, multi-noise-level perturbation to handle manifold hypothesis and low-density regions, annealed Langevin dynamics for sampling. Achieved SOTA Inception Score 8.87 on CIFAR-10 (unconditional), FID 25.32.
Pages created: [[source-ncsn]], [[ncsn]], [[score-based-generative-modeling]], [[annealed-langevin-dynamics]]
Pages updated: [[index]], [[log]]

## [2026-04-28] ingest | EDM: Elucidating the Design Space of Diffusion-Based Generative Models (Karras et al., NeurIPS 2022)
Ingested Karras et al. NeurIPS 2022 paper presenting unified design space for diffusion models. Core contributions: Heun 2nd-order ODE solver, EDM preconditioning (cskip/cout/cin), log-normal noise distribution, non-leaking augmentation. Achieved CIFAR-10 FID 1.79 (conditional), 1.97 (unconditional), ImageNet-64 FID 1.36.
Pages created: [[source-edm]], [[edm]], [[edm-design-space]], [[heun-sampler]], [[edm-preconditioning]], [[edm-stochastic-sampler]], [[edm-noise-distribution]], [[non-leaking-augmentation]]
Pages updated: [[index]], [[log]]

## [2026-04-28] ingest | LDM: High-Resolution Image Synthesis with Latent Diffusion Models (Rombach et al., CVPR 2022)
Ingested Rombach et al. CVPR 2022 paper presenting latent diffusion model. Core contribution: perceptual compression via pretrained autoencoders (f=4-16), latent space diffusion training, cross-attention conditioning for flexible multimodal conditioning. Achieved CelebA-HQ FID 5.11, text-to-image FID 12.63 on MS-COCO, class-conditional ImageNet FID 3.60.
Pages created: [[source-rombach-ldm-2022]], [[latent-diffusion-models]], [[perceptual-compression]], [[cross-attention-conditioning]]
Pages updated: [[index]], [[log]]

## [2026-04-28] ingest | Neural ODE: Neural Ordinary Differential Equations (Chen et al., NeurIPS 2018)
Ingested Chen et al. NeurIPS 2018 paper presenting Neural ODE. Core contribution: continuous-depth networks via ODE solver, adjoint sensitivity method for memory-efficient backprop, instantaneous change of variables formula for continuous normalizing flows (CNF). Achieved MNIST 0.42% error, density estimation SOTA on Two Circle/Two Moons.
Pages created: [[source-neural-ode]], [[neural-ordinary-differential-equation]], [[adjoint-sensitivity-method]], [[continuous-normalizing-flow]]
Pages updated: [[index]], [[log]]

## [2026-04-28] ingest | Glow (NeurIPS 2018)
归一化流生成模型，引入可逆 1×1 卷积层替代 RealNVP 的固定通道置换。ActNorm 层解决小批量训练问题。首个高效生成 256×256 高分辨率图像的似然模型。CIFAR-10 bits/dim 3.35, ImageNet 64×64 3.81。
Pages created: [[source-glow]], [[glow]], [[normalizing-flow]]
Pages updated: [[index]], [[log]]

## [2026-04-28] ingest | Flow Matching (NeurIPS 2023)
Flow Matching 提出无需模拟的训练 CNF 框架，通过条件概率路径构造和条件流匹配 (CFM) 目标实现。核心贡献：1) FM 目标直接回归向量场；2) CFM 目标与 FM 梯度等价；3) 高斯条件路径的解析向量场公式；4) OT 路径比扩散路径更简单高效。OT 路径：直线轨迹、恒定方向。CIFAR-10 FID 6.35 (OT) vs 7.48 (DDPM)，采样 NFE 142 vs 274。
Pages created: [[source-flow-matching]], [[flow-matching]], [[optimal-transport]]
Pages updated: [[index]], [[log]]

## [2026-04-28] ingest | Shortcut Models (arXiv 2025)
Shortcut Models 提出单网络、单训练阶段的少步/单步生成模型。核心思想：不仅根据噪声水平 t，还根据期望步长 d 调节网络。训练目标：Flow Matching 目标 (d=0) + 自一致性目标 (d>0)。自一致性约束：s(t,2d) = 0.5*s(t,d) + 0.5*s(t+d,d)。优势：无需两阶段训练、灵活推理预算、仅比基础扩散模型多 16% 计算量。CelebA-HQ-256: 1步 FID 20.5 vs Flow Matching 280.5。ImageNet-256: 1步 FID 40.3 vs 324.8。
Pages created: [[source-shortcut-models]], [[shortcut-models]]
Pages updated: [[index]], [[log]]

## [2026-04-28] ingest | TIPS: Integrating Inductive Biases in Transformers via Distillation for Financial Time Series Forecasting (AAAI 2026)
TIPS 提出金融时序预测需要"状态依赖的归纳偏置适应"——不同市场环境下需要不同的归纳偏置（因果性、局部性、周期性）。核心创新：1) 通过注意力掩码训练 7 个偏置专业化教师；2) 正则化知识蒸馏将偏置融合到单一学生模型；3) 发现"合并惩罚"现象——直接训练多偏置模型反而性能下降。TIPS 将 ALiBi 的距离衰减作为"局部性"归纳偏置之一应用于金融时序。在四个股票市场取得 SOTA，年化收益 +55%，Sharpe +9%，Calmar +16%。
Pages created: [[source-tips]], [[tips]]
Pages updated: [[index]], [[log]], [[alibi]]

## [2026-04-29] ingest | SIREN-RoPE: Temporal and Semantic Rotary Encoding (arXiv 2026)
首篇 ingest 2026-04-27 新发布的 arXiv 论文，提出将 RoPE 旋转流形从固定序数索引扩展为可学习的时间条件化空间。核心贡献：1) 双分支 SIREN-DNN 将时间戳映射为旋转角，捕获日/周周期和近因衰减；2) 可学习频率缩放替代固定逆频率；3) 可学习门控 λ 融合时间与序数信号。在 LinkedIn 生产社交信息流数据集上，三个参与度任务的校准和排序指标均取得一致提升，额外参数量仅 0.2%。
Pages created: [[source-siren-rope]], [[siren-rope]], [[dual-branch-siren]], [[temporal-rotation]], [[ordinal-temporal-fusion]], [[learnable-frequency-scaling]]
Pages updated: [[index]], [[log]]

## [2026-04-29] ingest | CBSA: Towards Interpretable and Efficient Attention (NeurIPS 2025)
Wen, Huang & Li (BUPT) 提出 CBSA (Contract-and-Broadcast Self-Attention)，一种通过算法展开从 MCR² 优化目标推导出的可解释且高效的注意力机制。核心贡献：1) 引入代表性 token 概念，将"压缩所有 token"转化为"收缩少数代表"，实现线性复杂度；2) CBSA 可统一 softmax/linear/channel/agent attention 作为不同代表结构下的实例；3) CBT 在 ImageNet-1K 以 ViT-S 30% 参数达到 71.4% (vs 72.4%)，语义分割 ADE20K mIoU 超越 Segmenter 1.5%。
Pages created: [[source-cbsa]], [[cbsa]], [[cbt]], [[crate-white-box-transformer]], [[algorithm-unrolling]], [[mcr2]], [[coding-rate]], [[union-of-subspaces-model]], [[contract-and-broadcast-mechanism]], [[representative-token-extraction]]
Pages updated: [[index]], [[log]]

## [2026-04-29] ingest | FaST: Long-Horizon Forecasting for Large-Scale Spatial-Temporal Graph via MoE (KDD 2026)
Zhao, Zhong, Wang, Wen, Jin, Liang, Wan, Wu 提出 FaST 框架，解决大规模时空图长视野预测的计算瓶颈。核心创新：1) 异质性感知 MoE (HA-MoE) 使用 GLU experts 和动态路由解决 expert 极化；2) 自适应图代理注意力 (AGA-Att) 用 a ≪ N 个代理 tokens 将空间复杂度从 O(N²) 降至 O(Na)。首次实现 672 步（1 周）预测在 8600 节点上可训练，MAE 提升 4.4%-18.4%，推理速度 1.3x-2.2x SOTA。Dense MoE 设计配合 GLU 并行化实现高效计算。
Pages created: [[source-fast-long-horizon-forecasting]], [[mixture-of-experts]], [[adaptive-graph-agent-attention]], [[gated-linear-units]], [[large-scale-spatial-temporal-graph]]
Pages updated: [[traffic-forecasting]], [[index]], [[log]]

## [2026-04-29] ingest | UniCA: Unified Covariate Adaptation for Time Series Foundation Model (ICLR 2026)
Han, Liu, Li, Deng, Jiang, Sun, Yu, Wang, Lu, Ma, Ye, Zhan (Nanjing University & Ant Group) 提出 UniCA 框架，解决时间序列基础模型（TSFMs）无法处理异构协变量（分类/图像/文本）的问题。核心创新：1) 协变量同质化（Covariate Homogenization）通过预训练编码器（CLIP/BERT）+ 线性投影将异构协变量转换为统一表示；2) 注意力双融合模块（Pre-fusion + Post-fusion）在 TSFM 编码前后双阶段注入协变量信息；3) 保持 TSFM 主干冻结，仅训练轻量级融合模块。UniCA 是首个系统化处理 TSFMs 异构协变量适应问题的通用框架，在 12 个单模态数据集和 2 个多模态基准（MMSP、Time-MMD）上超越 ChronosX、TTM-R2 等基线方法。
Pages created: [[source-unica]], [[unica]], [[covariate-homogenization]], [[covariate-fusion-module]], [[unified-covariate-adaptation]]
Pages updated: [[instance-normalization]], [[normalization-independence]], [[timesnet]], [[tqn]], [[source-deep-time-series-survey]], [[index]], [[log]]

## [2026-04-30] ingest | Muon: An optimizer for hidden layers in neural networks (Jordan, 2024)
Keller Jordan 提出 Muon 优化器，针对神经网络隐藏层的 2D 参数。核心创新：在 SGD-动量更新后应用 Newton-Schulz 迭代进行正交化。实验结果：CIFAR-10 速度纪录 3.3→2.6 A100-秒，NanoGPT 速度纪录提升 1.35x，1.5B 模型训练 10h vs 13.3h AdamW。提出竞争性任务框架来解决优化器研究中的基线调优不足问题。
Pages created: [[source-muon-optimizer]], [[source-kellerjordan-muon-blog]], [[muon-optimizer]], [[newton-schulz-iteration]], [[gradient-orthogonalization]]
Pages updated: [[index]], [[log]]

## [2026-04-30] ingest | Muon优化器赏析：理论补充 (苏剑林, 2024)
补充科学空间的深度理论分析，从谱范数视角解释 Muon 的有效性。核心洞见：1) msign 是 sign 函数的矩阵推广；2) Muon 等价于谱范数约束下的最速下降；3) 当 Shampoo 的 β=0 时与 Muon 等价；4) 2015 年论文已提出类似算法 (Stochastic Spectral Descent)。详细推导了 Newton-Schulz 迭代的系数优化过程。
Pages created: [[source-kexue-muon-analysis]]
Pages updated: [[muon-optimizer]], [[newton-schulz-iteration]], [[index]], [[log]]

## [2026-05-03] ingest | IGSTGNN: Incident-Guided Spatiotemporal Traffic Forecasting (KDD 2026)
Ingested KDD 2026 论文，提出 IGSTGNN 框架通过 ICSF + TIID 两个即插即用模块显式建模非重复性事件对交通预测的时空影响。基于 XTraffic 基准构建三个事件对齐数据集，SOTA 全面超越。ICSF/TIID 可集成到 AGCRN、GWNET、STTN、D2STGNN 等骨干网络。
Pages created: [[source-incident-guided-st-forecasting]], [[igstgnn]], [[incident-context-spatial-fusion]], [[temporal-incident-impact-decay]]
Pages updated: [[accident-aware-traffic-forecasting]], [[traffic-forecasting]], [[large-scale-spatial-temporal-graph]], [[conformer]], [[index]], [[log]]

## [2026-05-03] ingest | MoST: A Foundation Model for Multi-modality Spatio-temporal Traffic Prediction (KDD 2026)
MoST 是首个多模态时空交通预测基础模型，通过 SNR 自适应模态选择和多模态引导空间专家实现零样本跨城市泛化。在五个大规模数据集上零样本超越所有基线（包括 OpenCity 基础模型和多数全量训练模型）。
Pages created: [[source-most]], [[most]], [[multi-modality-refinement]], [[multi-modality-guided-spatial-expert]], [[spatio-temporal-foundation-model]]
Pages updated: [[traffic-forecasting]], [[multimodal-time-series-forecasting]], [[large-scale-spatial-temporal-graph]], [[mixture-of-experts]], [[timesfm]], [[chronos]], [[unified-covariate-adaptation]], [[index]], [[log]]

## [2026-05-03] ingest | Aurora: Towards Universal Generative Multimodal Time Series Forecasting (arXiv 2026)
Aurora 是首个多模态时间序列基础模型，支持文本/图像/数值多模态输入和零样本推理。通过 Modality-Guided Self-Attention 注入领域知识，Prototype-Guided Flow Matching 实现生成式概率预测。在 5 个基准上单模态和多模态场景均 SOTA。
Pages created: [[source-aurora]], [[aurora]], [[modality-guided-self-attention]], [[prototype-guided-flow-matching]], [[generative-time-series-forecasting]]
Pages updated: [[simdiff]], [[chronos]], [[timesfm]], [[mindts]], [[vot]], [[most]], [[flow-matching]], [[multimodal-time-series-forecasting]], [[index]], [[log]]

## [2026-05-12] ingest | STD-MAE: Spatial-Temporal-Decoupled Masked Pre-training for Spatiotemporal Forecasting (IJCAI-2024)

Downloaded arXiv 2312.00516 PDF and ingested STD-MAE paper by Gao et al. (The University of Tokyo, SUSTech, UTS, IJCAI-2024). STD-MAE proposes a spatial-temporal-decoupled masked pre-training framework using two decoupled masked autoencoders for spatiotemporal forecasting. Key innovations: (1) Spatial-Temporal-Decoupled Masking — separately masking along spatial (S-Mask) and temporal (T-Mask) dimensions to learn clear heterogeneity; (2) non-architecture-modifying integration — pre-trained representations seamlessly added to any downstream predictor's hidden states; (3) identification of "spatiotemporal mirage" — a fundamental limitation of end-to-end models under short input windows. Achieves SOTA across PEMS03/04/07/08, METR-LA, and PEMS-BAY with 22.6%-72.5% pre-training speedup compared to STEP.

创建的页面：[[source-2312-00516-std-mae]], [[std-mae]], [[spatiotemporal-mirage]]
更新的页面：[[traffic-forecasting]], [[index]], [[log]]

## [2026-05-13] ingest | ELF: Embedded Language Flows (arXiv 2605.10938, MIT)

Downloaded arXiv PDF (2605.10938) and ingested ELF paper by Hu, Qiu, Li, Kim, Lu, Zhao, Andreas, He (MIT, equal contribution). ELF is a continuous diffusion language model based on Flow Matching that operates entirely in continuous embedding space, discretizing only at the final time step. Key contributions: (1) showing continuous DLMs can be highly competitive with proper design — the performance gap vs discrete DLMs is due to algorithmic design, not inherent discreteness of language; (2) shared-weight denoiser-decoder via x-prediction parameterization; (3) native CFG support for language diffusion, enabling direct inheritance of image-domain diffusion advances; (4) 10x fewer training tokens than leading discrete DLMs, with better quality at fewer sampling steps. ELF achieves Gen. PPL 24 @ 32 steps (OWT), BLEU 26.4 (WMT14 De-En), and ROUGE-1 36.0 (XSum), outperforming both discrete (MDLM, Duo) and continuous (FLM, LangFlow) baselines.

Pages created: [[source-elf-embedded-language-flows]], [[elf]], [[continuous-diffusion-language-model]]
Pages updated: [[flow-matching]], [[index]], [[log]]

## [2026-05-13] ingest | Back to Basics: Let Denoising Generative Models Denoise (arXiv 2511.13720, MIT)

Downloaded arXiv PDF (2511.13720) and ingested paper by Tianhong Li and Kaiming He (MIT). The paper argues that under the manifold assumption, predicting clean data (x-prediction) is fundamentally different from predicting noise (ε-prediction) or velocity (v-prediction), because clean data lies on a low-dimensional manifold while noised quantities fill the entire high-dimensional space. Proposes JiT (Just image Transformers) — a plain ViT on pixel patches with x-prediction, achieving competitive generation quality without tokenizers, pre-training, or extra losses. Key results: JiT-G/16 achieves 1.82 FID on ImageNet 256×256 (383 Gflops); JiT-G/32 achieves 1.78 FID on ImageNet 512×256 (384 Gflops); ε-/v-prediction fail catastrophically at high patch dimensions. The paper also reveals that EDM's pre-conditioner deviates from x-prediction and similarly fails in high-dimensional settings.

Pages created: [[source-back-to-basics-let-denoising-generative-models-denoise]], [[jit]], [[x-prediction]]
Pages updated: [[diffusion-model]], [[edm-design-space]], [[index]], [[log]]

## [2026-05-13] ingest | Flow-OPD: On-Policy Distillation for Flow Matching Models (arXiv 2605.08063)

Downloaded arXiv PDF (2605.08063) and ingested Flow-OPD paper by Fang, Huang et al. (USTC, UCLA, CUHK, Xiaohongshu). Flow-OPD is the first framework to integrate On-Policy Distillation (OPD) into Flow Matching post-training, addressing two multi-task alignment bottlenecks: reward sparsity and gradient interference. Proposes two-stage alignment: (1) single-reward GRPO fine-tuning yields domain-specialized teachers; (2) multi-teacher OPD with Cold-Start, task-routing labeling, and dense trajectory-level supervision consolidates expertise into a single student. Introduces Manifold Anchor Regularization (MAR) with a task-agnostic aesthetic teacher to prevent RL-induced aesthetic degradation. Built on SD3.5-Medium, raises GenEval from 63→92 and OCR from 59→94, achieving ~10-point improvement over vanilla GRPO with emergent teacher-surpassing effect.

创建的页面：[[source-flow-opd]], [[flow-opd]], [[manifold-anchor-regularization]]
更新的页面：[[flow-grpo]], [[index]], [[log]]

## [2026-05-13] ingest | FrèqFlow/SpectFlow: Long-term forecasting using lightweight flow matching (NeurIPS 2025)

Downloaded arXiv 2511.16426 PDF 并 ingest。FrèqFlow（别名 SpectFlow）由 Moghadas 等人（Vrije Universiteit Brussel & imec, NeurIPS 2025）提出，首次将条件流匹配（Conditional Flow Matching）引入频域进行多元时间序列确定性预测。核心创新：(1) 复值线性层在频域中插值频谱，通过复乘法建模幅度缩放和相位平移；(2) 低通滤波保留 6 次谐波内低频结构；(3) 流匹配头专用于残差学习，频率插值头提供趋势和季节性。仅 89k 参数（比扩散模型小一个数量级），在 Brussels/PEMS08/PEMS04 三个交通数据集上平均 RMSE 提升 7%，超越 [[d3vae|GCRDD]]/DiffSTG/PriSTI/SpecSTG 和 Moirai-MoE 基础模型。

创建的页面：[[source-2511-16426]], [[freqflow-ts]]
更新的页面：[[traffic-forecasting]], [[flow-matching]], [[generative-time-series-forecasting]], [[index]], [[log]]

## [2026-05-31] analysis | UrbanDiT Paper River
4 层向后引文搜索，追溯 UrbanDiT (NeurIPS 2025) 从基础模型到最终产品的完整演化链。
创建的页面：[[urbandit-paper-river]]
涉及的源文件：STGCN (IJCAI 2018), DDPM (NeurIPS 2020), MAE (CVPR 2022), PatchTST (ICLR 2023), DiT (ICCV 2023), CSDI (NeurIPS 2021), STD-MAE (IJCAI 2024), GPT-ST (NeurIPS 2023), ST-SSL (AAAI 2023), GPD (ICLR 2024), UniST (KDD 2024), UrbanGPT (KDD 2024), OpenCity (2024)

## [2026-05-31] ingest | TimeGrad: Autoregressive Denoising Diffusion for Multivariate Probabilistic Time Series Forecasting (ICML 2021)

Ingest Rasul, Seward, Schuster & Vollgraf (Zalando Research, ICML 2021) TimeGrad。首个将 DDPM 扩散模型引入多变量时间序列概率预测的方法。核心设计：RNN 自回归时间编码（2 层 LSTM, h=40）+ DDPM 条件扩散去噪（8 块膨胀卷积残差网络, GAU 门控）取代预设参数化输出分布。6 数据集上 5 个 CRPS_sum 第一；消融揭示 N≈10 即接近最优（vs 图像扩散 1000 步）——RNN 隐状态已提供强引导信号。为 CSDI/DiffSTG/SpecSTG 等后续扩散+时序工作奠定范式基础。主要局限：推理需 2400 次前向（24 步×100），自回归串行无并行。

创建的页面：[[source-timegrad]], [[timegrad]]
更新的页面：[[index]], [[log]]

## [2026-05-31] ingest | DiffSTG: Probabilistic Spatio-Temporal Graph Forecasting with Denoising Diffusion Models (AAAI 2023)

Ingest Wen et al. (北京交通大学/NUS/DAMO Academy/HKUST(GZ), AAAI 2023) DiffSTG。首个将 DDPM 扩散推广到时空图预测的非自回归框架。核心创新：(1) 广义条件扩散——将历史和未来统一为 X^all，通过 mask 使去噪网络同时学习历史重建和未来预测；(2) UGnet——TCN 门控因果卷积 + Unet 多尺度 + vanilla GCN 的三维异构去噪架构；(3) 非自回归一次全窗口生成 + DDIM 子集采样 + 尾步复用，推理加速约 3200× vs TimeGrad。PEMS08/AIR-BJ/AIR-GZ 三数据集 CRPS 降 4.3–14.3%。确定性精度落后最佳 STGNN 约 5–10%（ELBO 系统性局限）。开创扩散+STG 范式，后续催生 SpecSTG/D3/DiffLoad/UrbanDiT。

创建的页面：[[source-diffstg]], [[diffstg]]
更新的页面：[[index]], [[log]]

## [2026-05-31] integration | TimeGrad + DiffSTG cross-linking and index update

将 TimeGrad 和 DiffSTG wiki 页面接入共享文件，修复交叉链接。更新 [[index]] 添加四个新页面条目，在 [[source-diffstg]] 和 [[diffstg]] 中将 TimeGrad 纯文本提及替换为 [[timegrad|TimeGrad]] wikilink，在 [[specstg]] 和 [[traffic-forecasting]] 中将已有 TimeGrad/DiffSTG 纯文本提及转为 wikilink，在 [[generative-time-series-forecasting]] 中添加 TimeGrad 作为扩散预测路线奠基工作的条目。创建 WHY 报告 `ingest-reports/timegrad-diffstg-2026-05-31.md`。

更新的页面：[[index]], [[source-diffstg]], [[diffstg]], [[specstg]], [[traffic-forecasting]], [[generative-time-series-forecasting]]

## [2026-05-31] ingest | VideoMAE: Masked Autoencoders are Data-Efficient Learners for Self-Supervised Video Pre-Training (Tong et al., NeurIPS 2022)

Ingest VideoMAE paper (Tong, Song, Wang & Wang, Nanjing University / Tencent AI Lab / Shanghai AI Lab, NeurIPS 2022, arXiv:2203.12602). VideoMAE extends MAE's masked autoencoding paradigm to video, introducing two key designs: (1) tube masking — same spatial position masked/kept across all frames to prevent temporal information leakage; (2) extremely high mask ratio (90-95%) exploiting video's spatial + temporal redundancy. Key contributions: vanilla ViT trained from scratch on video data alone achieves 87.4% on Kinetics-400 and 75.4% on SSV2 (no extra data), data-efficient learner works with only 3.5k videos (HMDB51 62.6% vs MoCo v3 39.2%), and data quality > data quantity proven (42k in-domain > 240k cross-domain). Information density ladder: language 15% → image 75% → video 90%+ mask ratio. Created source-summary and technique pages; added wikilinks to 4 existing pages where VideoMAE or masked autoencoding was mentioned.

创建的页面：[[source-videomae]], [[videomae]]
更新的页面：[[mae]], [[source-mae]], [[std-mae]], [[patchtst]], [[index]], [[log]]

## [2026-05-31] ingest | D³VAE (GCRDD): Generative Time Series Forecasting with Diffusion, Denoise, and Disentanglement (NeurIPS 2022)

Ingest Li, Lu, Wang & Dou (Baidu Research / Zhejiang University, NeurIPS 2022, arXiv:2301.03028) D³VAE paper。首个将耦合扩散（Coupled Diffusion）+ BVAE 逆向过程 + 多尺度降噪得分匹配（DSM）+ 潜变量 Total Correlation 解耦四者统一为端到端框架的生成式时间序列预测模型。核心设计：(1) 耦合扩散——对输入序列 X 和目标序列 Y 以不同方差调度同步扩散，在不增加随机不确定性的前提下扩充数据分布空间，理论保证 Lemma 1-2；(2) BVAE 替换传统扩散的逆向过程，一次前向生成而无需 T 步迭代采样；(3) 多尺度 DSM 通过能量函数梯度跳跃将生成目标矫正回真实方向，同时提供不确定性显式估计；(4) TC 最小化解耦潜变量，不同维度对应不同时序模式（趋势/季节等）。6 真实数据集 + 2 合成数据集上平均 43% MSE 降低、23% CRPS 降低；Traffic 数据集 input-8-predict-8 设定下 MSE 降低 90%、CRPS 降低 73%。在后续 STG 文献（SpecSTG, FrèqFlow 等）中，该模型的图卷积变体被广泛引用为 GCRDD 基线——"当前最高效的 STG 扩散方法"（训练速度 1.0×, SpecSTG 以其为速度基准 3.33×）。D³VAE 区别于 [[timegrad|TimeGrad]]/[[diffstg|DiffSTG]]/[[csdi|CSDI]] 的核心特征在于"扩散作为数据扩充, VAE 作为生成引擎"的非自回归范式。主要局限：扩散偏差控制依赖精细调参（β, ω）、无监督解耦缺乏真实因子标签、GCRDD 形态的空间信息仅编码阶段利用。

创建的页面：[[source-gcrdd]], [[d3vae]]
更新的页面：[[index]], [[log]], [[traffic-forecasting]], [[generative-time-series-forecasting]], [[specstg]], [[freqflow-ts]], [[source-dcrnn]], [[source-2511-16426]], [[source-2401-08119-specstg]]

## [2026-05-31] ingest | GPT-ST: Generative Pre-Training of Spatio-Temporal Graph Neural Networks (Li et al., NeurIPS 2023)

Ingest GPT-ST paper (Zhonghang Li, Lianghao Xia, Yong Xu, Chao Huang, SCUT / HKU / PAZHOU LAB, NeurIPS 2023, arXiv:2311.04245). GPT-ST is the first general-purpose spatio-temporal pre-training framework that seamlessly integrates with 13 diverse downstream STGNN baselines without architecture modification. Core contributions: (1) customized temporal pattern encoding — time-specific and region-specific parameters generated via a parameter learner, using temporal hypergraph propagation (H_T=8 hyperedges); (2) hierarchical spatial pattern encoding — hypergraph capsule clustering network with dynamic routing soft-assigns regions to H_S=10 cluster centroids, plus a high-level cross-cluster hypergraph (H_M=16 hyperedges) modeling inter-cluster migration patterns; (3) cluster-aware adaptive mask strategy — progressively increases mask difficulty from intra-cluster (easy) to whole-cluster (hard) with rt=0.25 total mask ratio. All 13 baselines improved on all 4 datasets (PEMS08, METR-LA, NYC Taxi, NYC Citi Bike) across all 3 metrics. Classic baselines (STGCN, TGCN) benefit much more than advanced ones (MSDR, STWA). Pre-trains 26× faster (12.5s vs 327.8s/epoch) and outperforms STEP while using only 12-step input. Replaced stub [[source-gpt-st]] with formal source-summary; created [[gpt-st]] technique page; cross-linked [[traffic-forecasting]], [[spatio-temporal-foundation-model]], [[mae]], [[std-mae]], [[urbandit-paper-river]].

创建的页面：[[gpt-st]]
更新的页面：[[source-gpt-st]] (stub→formal), [[traffic-forecasting]], [[spatio-temporal-foundation-model]], [[mae]], [[std-mae]], [[urbandit-paper-river]], [[index]], [[log]]

## [2026-05-31] ingest | OpenCity: Open Spatio-Temporal Foundation Models for Traffic Prediction (Li et al., arXiv 2024)

Ingest OpenCity paper (Zhonghang Li, Long Xia, Lei Shi, Yong Xu, Dawei Yin, Chao Huang, HKU / SCUT / Baidu, arXiv:2408.10269, August 2024). OpenCity is a spatio-temporal foundation model enabling zero-shot traffic prediction across unseen cities without any fine-tuning. Core innovations: (1) instance normalization replaces Z-score, eliminating dependence on training statistics; (2) patch embedding (P=12, hourly) compresses sequences and improves robustness; (3) TimeShift Transformer (PTTM + DTP dual attention) decouples periodic and dynamic patterns; (4) Laplacian eigenvector spatial encoding provides zero-external-data spatial context; (5) GCN mixed aggregation with α=0.05 for robust cross-city transfer. Pre-trained on 21 datasets (151M observations), achieves zero-shot performance surpassing full-shot baselines on 4/6 test datasets. vs UniST/UrbanGPT on CHI-TAXI: MAE 1.74 (OpenCity_mini 2M) vs 2.94 (UniST) vs 3.26 (UrbanGPT); inference 1.5s vs 45,000s (~30,000×). Fast adaptation with 3-epoch fine-tuning: SZ-DIDI MAE 2.42 vs best baseline 2.87, training 2.8s vs 46.8s. Three scales: mini 2M, base 5M, plus 26M. Replaced stub [[opencity]] (entity→technique) with full page; created formal source-summary; cross-linked [[spatio-temporal-foundation-model]], [[traffic-forecasting]], [[most]], [[gpt-st]].

创建的页面：[[source-opencity]]
更新的页面：[[opencity]] (stub→full technique page), [[spatio-temporal-foundation-model]], [[traffic-forecasting]], [[most]], [[index]], [[log]]

## [2026-06-01] ingest | GPD: Spatio-Temporal Few-Shot Learning via Diffusive Neural Network Generation (Yuan et al., ICLR 2024)

Ingest GPD paper (Yuan, Shao, Ding, Jin & Li, Tsinghua FIB Lab, ICLR 2024, arXiv:2402.11922)。GPD 是时空少样本学习的生成式预训练框架——核心创新在于参数空间预训练：使用 Transformer-based 扩散模型作为 hypernetwork，在多个 source cities 上学习从 prompt（spatial UKG + temporal MAE-style）条件生成时空预测模型参数的能力。与 DiffSTG/SpecSTG 在数据空间做扩散预测不同，GPD 的扩散过程发生在参数空间。Model-agnostic，兼容 STGCN/GWN/STID 三种 base model。4 数据集平均较最优 baseline 降低 7.87% 误差，长期预测优势显著（Baltimore Step 6 MAE -22.1% vs STGFSL）。位于 Tsinghua FIB Lab 研究脉络中从传统 transfer learning 向参数化少样本生成的过渡节点。

创建的页面：[[source-gpd]], [[gpd]]
更新的页面：[[source-urbandit]], [[urbandit-paper-river]], [[index]], [[log]]

## [2026-06-08] query | 多模态外生信息引导的长期时空预测：研究路线分析

结合用户提供的《2026 AI/ML 顶会论文汇编》（2048 篇 ICLR/ICML/CVPR/AAAI Oral/Highlight/最佳候选，2026-06-05 快照）与本知识库，对研究方向"多模态外生信息引导的长期时空预测"做系统调研与方向规划。方法：17 路并行挖掘（11 个 PDF 分区 + 6 个 wiki 集群，~1.8M tokens）综合出现状地图与缺口结构，再综合为分层研究议程。核心结论：(1) 中心缺口——无任何工作同时具备〔多模态外生融合〕＋〔显式长期影响机制〕＋〔因果去混杂〕＋〔可解释归因〕且在长 horizon 验证（E²-CSTP/IGSTGNN/VoT/FactoST/VisiFold/Swift 各缺一角）；(2) 重构——时空幻象本质是"消歧"问题，外生信息是未被点名的消歧器，可把 STD-MAE 掩码预训练扩出跨模态第三轴；(3) 统一架构论点——分解骨干 + 晚注入外生适配器 + 分模态分频滞后核 + 因果双分支 + 可靠性闸门；(4) 分层方向（快赢/核心赌注/登月/横切基础设施）与优先级（先做基准 EN1 + 滞后核 QW1，主线 CB2→CB1）。归档为 analysis 页，source_count=25，confidence=medium（描述性高、处方性为提案）。

创建的页面：[[multimodal-exogenous-guided-long-term-st-forecasting]]
更新的页面：[[index]], [[log]], [[spatiotemporal-mirage]], [[spatio-temporal-foundation-model-landscape]]

## [2026-06-09] ingest | 批量摄入时空/时序预测论文（13 成功 / 2 跳过）
通过 workflow 一次只开 2 个并发子代理，下载并摄入用户提供的 15 篇候选论文。
跳过 (2)：**pi-stgnn**（ICML 2025 *workshop*，仅 OpenReview 且 /pdf 返回 403，无 arXiv/PMLR 镜像）；**bigst**（VLDB host 从沙箱不可达 / TLS error 35，非 arXiv，ACM/ResearchGate 受阻）。
创建源页面 (13)：[[source-stop]]、[[source-fstllm]]、[[source-st-ttc]]、[[source-s2dbm]]、[[source-ratd]]、[[source-armd]]、[[source-doflow]]、[[source-k2vae]]、[[source-weathergfm]]、[[source-maginet]]、[[source-stamimputer]]、[[source-st-vision-llm]]、[[source-motm]]
创建实体页 (12)：[[stop]]、[[fstllm]]、[[st-ttc]]、[[s2dbm]]、[[ratd]]、[[armd]]、[[doflow]]、[[k2vae]]、[[weathergfm]]、[[maginet]]、[[stamimputer]]、[[st-vision-llm]]
创建概念/技术页 (28)：含 [[ood-generalization]]、[[distributionally-robust-optimization]]、[[kalman-filter]]、[[koopman-linearization-for-forecasting]]、[[causal-time-series-forecasting]]、[[weather-foundation-model]]、[[mask-aware-imputation-no-prefilling]]、[[few-shot-traffic-forecasting]]、[[test-time-computing-st]]、[[vision-language-traffic-forecasting]]、[[brownian-bridge-diffusion]]、[[sliding-window-diffusion]]、[[spectral-domain-calibration]]、[[centralized-message-passing]] 等。
更新页面 (~44)：为 43 个既有页面添加引用反向链接（[[traffic-forecasting]]、[[diffusion-models]]、[[timegrad]]、[[csdi]]、[[time-llm]]、[[imputeformer]]、[[urbangpt]]、[[continuous-normalizing-flow]] 等）；[[motm]] 富化为主要来源。

## [2026-06-09] contradiction | [[motm]] | 解决方案：corroboration（增强，非矛盾）
既有 [[motm]] 由评测论文（TMLR 2026）建立；新增原始论文 [[source-motm]]（AALTD 2025）与之一致 → 采用情况 1 式增强（非历史论断）；source_count 1→2，confidence medium→high。

## [2026-06-09] ingest | BigST（补摄入，用户提供 PDF）
此前因 VLDB host 从沙箱不可达而跳过的 BigST，用户提供 PDF（raw/bigst-pvldb2024.pdf，ACM DOI 10.14778/3641204.3641217）后补摄入。
创建：[[source-bigst]]、[[bigst]]、[[linearized-spatial-convolution]]、[[long-sequence-feature-extractor]]
更新（反向链接）：[[gwnet]]（直接前身，O(N²) 自适应邻接→O(N)）、[[large-scale-spatial-temporal-graph]]、[[ragc]]、[[traffic-forecasting]]、[[centralized-message-passing]]（恢复 BigST 链接）
仍跳过：PI-STGNN（用户无访问权限）。

## [2026-07-04] ingest (cross-linking) | CoRA 全方位整合：从孤立论文到方法全景

原始 CoRA ingest（2026-05-31）仅创建了 source-summary 和 entity 页面，缺乏与 wiki 中相关工作的交叉链接。本次执行"全方位 ingest"——将 CoRA 置于 TSFM 协变量适配方法的全景图中：
- 创建跨方法分析页面 [[tsfm-covariate-adaptation-comparison]]（CoRA/UniCA/DiTS/ChronosX/AdaPTS/Gen-P-Tuning 六路线系统对比）
- 创建通用概念页 [[zero-initialized-adaptation]]（LoRA→DiT→CoRA 的零初始化适配谱系）
- 为 CoRA/UniCA/Sundial/DiTS 等 7 个实体页面及 5 个技术页面添加双向交叉链接（共 30+ 新链接）
- CoRA 页面 source_count 从 1→4（新增 source-unica/source-dit/source-dits/source-sundial 引证），confidence 从 medium→high

创建的页面：[[tsfm-covariate-adaptation-comparison]], [[zero-initialized-adaptation]]
更新的页面：[[cora-tsfm]], [[source-cora]], [[unica]], [[dits]], [[mm-dit-for-time-series]], [[sundial]], [[heterogeneous-covariates]], [[covariate-homogenization]], [[covariate-fusion-module]], [[conditional-attention-pooling]]

## [2026-07-07] ingest | ExoST (arXiv:2509.05779)

> [!warning] 该行已被 2026-07-28 维护降格
> 下文的“首次系统研究…即插即用范式”是未经同行评审的 arXiv 预印本首次 ingest 时的原话（按作者自述记录），**不应作为已接收或社区认可的工作引用**。详情见 [[#2026-07-28 maintenance | ExoST 降格]]。

ExoST 框架：**作者自述**首次系统研究时空预测外生变量建模的两大挑战（不一致变量效应 + 不平衡类型效应），提出 select-then-balance 范式。⚠️ 此 ingest 按原文记录；**该文为 arXiv 预印本，未经同行评审，已于 2026-07-28 统一降格**（见本条日志尾部维护记录）。旧 slug 页面 [[source-select-then-balance]] 已被本页面取代。
创建的页面：[[source-exost]]
更新的页面：[[source-select-then-balance]]（标注 superseded → [[source-exost]]），[[index]]
## [2026-07-07] ingest | ExoLLM (WWW 2025)
首个 LLM-driven 外生变量预测方法。Meta-task Instruction 激活 LLM 从 NLP 到 FEV 的跨任务迁移，Multi-grained Prompts 捕获外生变量的多粒度影响，Dual TS-Text Attention 对齐文本-数值特征空间。
创建的页面：[[source-exollm]]
更新的页面：[[index]]
## [2026-07-07] ingest | Solar-VLM (arXiv:2604.04145)
Solar-VLM: unified multimodal VLM framework fusing satellite imagery, text weather reports, and time series with GAT + cross-site attention for multi-site solar power spatiotemporal prediction. Evaluated on 8 PV stations in Hebei, China — outperforms 7 baselines across all horizons (T=3 to 96).

创建的页面：[[source-solar-vlm]]
更新的页面：[[index]]

## [2026-07-07] ingest | From News to Forecast (NeurIPS 2024)
From News to Forecast: LLM generative agent iteratively filters news/event text, uses reflection + CoT-style reasoning to assess impact on time series, fuses with numerical data for prediction. Cross-linked with [[source-exollm]].

创建的页面：[[source-from-news-to-forecast]]
更新的页面：[[index]]

## [2026-07-07] ingest | STLLM (arXiv:2507.05258)
Spatio-Temporal LLM: multimodal STLLM fusing point cloud, video, and text for reasoning about environments and actions. REA dataset (5 tasks, 24K+ samples) + two STLLM baselines (STLLM-3D and STLLM-Aligner). Cross-linked with [[source-st-vision-llm]].

创建的页面：[[source-stllm]]
更新的页面：[[index]]

## [2026-07-07] ingest | Terra (NeurIPS 2024)
Terra: large-scale multimodal Earth spatiotemporal dataset — 6.48M global grids × 45 years hourly meteorological time series, geo-images, and LLM-generated explanatory text. Critical benchmark enabling multimodal exogenous ST research. Cross-linked with [[source-exost]], [[source-aurora]].

创建的页面：[[source-terra]]
更新的页面：[[index]]

## [2026-07-07] ingest | PI-MFM (2512.23056)
PI-MFM: Physics-informed multimodal foundation model for solving PDEs by M. Zhu, J. Sun, Z. Zhang, H. Schaeffer, L. Lu (Yale, JHU, Notre Dame, UCLA, 2025). First PDE-encoding MOL framework that directly enforces governing equations as physics losses during pretraining and adaptation, with automatic vectorized PDE residual computation from symbolic expressions. On 13 parametric 1D time-dependent PDE families, consistently outperforms purely data-driven counterparts especially under sparse data and enables zero-shot physics-informed fine-tuning to unseen PDE families (~1% error). PROSE backbone.

创建的页面：[[source-pi-mfm]]
更新的页面：[[index]]

## [2026-07-07] ingest | ExoTST (2410.12184)
ExoTST: Exogenous-Aware Temporal Sequence Transformer for Time Series Prediction by K. Tayal, A. Renganathan, X. Jia, V. Kumar, D. Lu (ORNL, UMN, Pitt, 2024). Treats past and future exogenous variables as distinct modalities with a cross-temporal fusion module (aggregation token + cross-attention), enabling autoregressive Transformer to incorporate current/projected exogenous drivers. Outperforms TiDE, PatchTST, iTransformer by 8-12% on carbon flux datasets. Robust to missing/noisy exogenous drivers.

创建的页面：[[source-exotst]]
更新的页面：[[index]]

## [2026-07-07] ingest | TimeXer — Empowering Transformers for Time Series Forecasting with Exogenous Variables

Ingested TimeXer paper (Wang et al., Tsinghua; NeurIPS 2024; arXiv:2402.19072). TimeXer proposes a dual-granularity representation: patch-wise self-attention for endogenous variables and variate-wise cross-attention for exogenous variables, with a learnable global token bridging the two. Achieves consistent SOTA on 12 benchmarks for forecasting with exogenous variables.

Created: [[source-timexer]]
Updated: [[index]]
Cross-linked: [[source-patchtst]], [[source-exost]]

## [2026-07-07] ingest | STG-Mamba — Spatial-Temporal Graph Learning via Selective State Space Model

Ingested STG-Mamba paper (Li et al., UNSW; arXiv:2403.12418). First exploration of selective SSM (Mamba) for STG prediction. Proposes GS3B (Graph Selective State Space Block) + KFGN (Kalman Filtering GNN) for adaptive graph structure upgrading with linear complexity. Surpasses Transformer-based SOTA on PeMS04, HZMetro, and KnowAir.

Created: [[source-stg-mamba]]
Updated: [[index]]
Cross-linked: [[source-diffstg]], [[source-s-mamba]], [[source-dst-mamba]]

## [2026-07-07] ingest | RAF — Retrieval Augmented Time Series Forecasting

Ingested RAF paper (Tire, Taga, Ildiz, Oymak; UT Austin / U. Michigan; arXiv:2411.08249). First principled RAG framework for time series foundation models. Formulates TS-R (Time-Series Retrieval) problem, proves two-layer Transformer can solve it. Shows RAF improves zero-shot forecasting across Chronos, Moirai, TimesFM, Lag-Llama with gains scaling with model size.

Created: [[source-raf]]
Updated: [[index]]
Cross-linked: [[source-time-llm]], [[chronos]], [[retrieval-augmented-spatio-temporal-forecasting]]
## [2026-07-08] 勘误 | ExoST
确认 ExoST (arXiv:2509.05779) 截至 2026-07 仅发布于 arXiv，未经同行评审。已更新 source-exost、source-select-then-balance、research-gaps-analysis、research-multimodal-exogenous-spatiotemporal、paper-river 笔记中的相关标注。

## [2026-07-12] ingest | KITE (ICML 2026)
KITE: Knowledge-Guided Probabilistic Modeling for Time Series Forecasting with Exogenous Variables (Cheng, Zhou, Shu, Guo; ECNU). 全维度 ingest，并显式串联 History-Conditional Manifold、Knowledge-Guided Conditioning、Classifier-Free Guidance。

创建的页面：[[source-kite]], [[kite]], [[history-conditional-manifold]], [[knowledge-guided-conditioning]], [[kite-manifold-guidance-chain]]
更新的页面：[[classifier-free-guidance]], [[flow-matching-forecasting]], [[tsflow]], [[gaussian-process-prior-flow-matching]], [[source-timexer]], [[index]]
源文件：raw/kite-cheng-2026.pdf（不可变拷贝自 Zotero BM79KEZT）

## [2026-07-12] ingest | DAG (IJCAI 2026)
DAG: A Dual Correlation Network for Time Series Forecasting with Exogenous Variables (Qiu, Zhu, Li, Wu, Yang, Hu; ECNU). 沿时间+通道双维发现并注入外生-内生相关性。

创建的页面：[[source-dag]], [[dag]], [[dual-correlation-injection]]
更新的页面：[[kite]], [[source-kite]], [[index]]
源文件：raw/dag-qiu-2026.pdf（不可变拷贝自 Zotero 3MBN63QI）

## [2026-07-13] ingest | DistDF (ICLR 2026)
DistDF: Distribution-aware Direct Forecast for time-series forecasting via joint-distribution Wasserstein alignment. 提出 MSE 的自相关偏差理论（Theorem 3.1），用联合分布 Wasserstein discrepancy 替代似然估计，Bures-Wasserstein 实现均值+协方差对齐，模型无关即插即用。

创建的页面：[[source-distdf]], [[autocorrelation-bias]], [[joint-distribution-wasserstein-alignment]]
更新的页面：[[index]]
源文件：raw/DistDF_Wang_2026_ICLR.pdf

## [2026-07-13] ingest | TiDE (arXiv:2304.08424)
TiDE: Time-series Dense Encoder for Long-term Forecasting (Das, Kong, Leach, Mathur, Sen & Yu; Google Research / Google Cloud / UCSD). Residual-MLP encoder–decoder with feature projection, dense encoder/decoder, temporal decoder, and global linear residual; channel-independent LTSF with static/dynamic covariates; LDS theory + 5–10× faster than PatchTST.

创建的页面：[[source-tide]], [[tide]], [[temporal-decoder]]
更新的页面：[[lstf]], [[ltsf-linear]], [[patchtst]], [[channel-independence]], [[instance-normalization]], [[direct-forecast]], [[index]]
源文件：raw/2304.08424.pdf

## [2026-07-13] ingest | NBEATSx (arXiv:2104.05522)
NBEATSx: Neural basis expansion analysis with exogenous variables for electricity price forecasting (Olivares, Challu, Marcjasz, Weron & Dubrawski; CMU / Wrocław; IJF 2022). Extends NBEATS with interpretable (trend/seasonality/exogenous bases) and generic (TCN/WaveNet exo encoder) stacks; ~20% over NBEATS/ESRNN without time-dependent covariates and up to ~5% over LEAR/DNN on five EPF markets.

创建的页面：[[source-nbeatsx]], [[nbeatsx]]
更新的页面：[[source-exost]], [[source-exotst]], [[source-timexer]], [[source-crosslinear]], [[source-tide]], [[tide]], [[source-exollm]], [[heterogeneous-covariates]], [[index]]
源文件：raw/2104.05522.pdf（不可变；外部路径 `/run/media/jcheng/WD-Data/yjs/INSIS/多模态外生信息引导的长期时空预测/2104.05522.pdf`）

## [2026-07-18] re-ingest | FSTLLM 补全（ICML 2025）
FSTLLM（Jiang et al., ICML 2025）先前于 2026-06-09 批量 ingest，已有 source-summary、entity、概念页。本次补全缺口：创建 LLM-Enhanced Graph Construction 和 Domain Knowledge Injection 技术页，更新交叉引用与 frontmatter。

创建的页面：[[llm-enhanced-graph-construction]], [[domain-knowledge-injection]]
更新的页面：[[fstllm]], [[source-fstllm]], [[index]]
源文件：raw/fstllm-icml2025.pdf

## [2026-07-19] ingest-completion | MANF PDF 入库 + ingest 报告补全

已有 wiki 页面（2026-07-13 创建）经全文对照验证无误。本次补全：
创建的页面：无（所有页面已于 2026-07-13 创建）
新增 raw 文件：raw/manf-multi-scale-attention-flow.pdf
新增报告：ingest-reports/manf-why.md
验证的页面：[[source-maf]], [[manf]], [[multi-scale-attention]], [[normalizing-flow]], [[ar-vs-nar-decoding]], [[generative-time-series-forecasting]], [[timegrad]]

## [2026-07-19] lint | MANF ingest 完整 Lint + 幻觉检查 + 修复

对照 PDF (pdftotext) 逐条验证作者、方法名、数字指标。

### 幻觉检查（通过）
- 作者列表（Shibo Feng, Chunyan Miao, Ke Xu, Jiaxiang Wu, Pengcheng Wu, Yang Zhang, Peilin Zhao）✓
- 机构（NTU LILY / Tencent AI Lab / 山东大学齐鲁医院）✓
- arXiv:2205.07493v3, 2023-07-21 ✓
- 消融变体 MANF-T/MANF-P/MANF-M/MANF-L 四组 ✓
- 指标数字 CRPS-sum/MSE（对照 Table 2 原文）✓
- Θ=[1/3L,1/2L,L], L=4×预测长度, batch=64, lr=5e-4/1e-3, 60 epoch, 3 stacks, hidden=100, 100 samples ✓
- Electricity 训练/测试 ~2.2s/epoch ✓
- Mixup 增广、GluonTS、PyTorch、BN 双射 ✓
- Flow++ 与 dequantization 局限原文明确提及 ✓

### 发现并修复
- **manf.md#89**: "相对后续 TimeGrad" → 移除"后续"（TimeGrad ICML 2021 早于 MANF arXiv 2022，"后续"为事实错误）
- **source-maf.md#60**: "与后续 TimeGrad" → "与同期 TimeGrad"
- **generative-time-series-forecasting.md#66**: "及 AR 扩散（TimeGrad）" → "及并行的 AR 扩散路线（[[timegrad|TimeGrad]] 等）"（消除时序歧义）
- 更新 manf.md / source-maf.md / generative-time-series-forecasting.md 的 last_updated → 2026-07-19
- 更新 ingest-reports/manf-why.md 反映修复

### 备注
- Raw 文件名 `manf-multi-scale-attention-flow.pdf` 与 wiki slug `source-maf` 不严格匹配（PDF 后入库），已知历史遗留，不影响功能
- manf.md → [[tsflow]] / [[glow]] 为单向链接（两个页面未回链），glow 预早于 MANF 无可厚非，tsflow 可后续考虑补充

## [2026-07-16] ingest | Station2Radar: QCGS for Precipitation Field

首次 ingest ICLR 2026 论文：Query-Conditioned Gaussian Splatting for Heterogeneous Precipitation Nowcasting (QCGS/Station2Radar, Kim et al., KAIST, arXiv:2603.00418)。

创建的页面：[[source-qcgs]], [[qcgs]], [[gaussian-splatting]], [[implicit-neural-representation]], [[precipitation-nowcasting]]
更新的页面：[[extreme-weather-forecasting]]（新增降水临近预报交叉引用）
交叉链接：qcgs ↔ gaussian-splatting ↔ implicit-neural-representation ↔ precipitation-nowcasting ↔ extreme-weather-forecasting

Raw: qcgs-query-conditioned-gaussian-splatting-precipitation-nowcasting.pdf

### 备注
- pdftotext 因 PDF 字体问题仅提取出标题/摘要/引言开头，主要文本内容从 arXiv HTML (2603.00418v1) 和 PaperNotes 分析中获取
- 论文提及但尚未创建的潜在页面：ConvLSTM, PreDiff, Sat2Radar/NPM, IMERG, MSWEP, GSMaP（可作为未来 ingest 的目标源）

## [2026-07-21] ingest | SIFusion: Multi-Granularity Arctic Sea Ice Forecasting (NeurIPS 2025)

源文件：raw/sifusion-multi-granularity-arctic-sea-ice-forecasting.pdf

创建的页面：[[source-sifusion]], [[sifusion]], [[multi-granularity-sea-ice-forecasting]], [[granularity-variates]], [[independent-spatial-tokenization]], [[sea-ice-concentration-forecasting]], [[arctic-amplification]]

更新的页面：[[subseasonal-to-seasonal-forecasting]], [[itransformer]], [[multi-scale-attention]]

新建交叉链接：sifusion ↔ multi-granularity-sea-ice-forecasting ↔ granularity-variates ↔ independent-spatial-tokenization ↔ sea-ice-concentration-forecasting；sifusion → subseasonal-to-seasonal-forecasting；granularity-variates → itransformer；multi-granularity-sea-ice-forecasting → multi-scale-attention

## [2026-07-21] lint | SIFusion ingest 深度 lint + 幻觉交叉验证

### 发现
- source-sifusion.md：7 个自引用 `[^src-sifusion]` + 脚注自引用（违反 qdf lint 先例）
- sifusion.md：缺少到 arctic-amplification 的交叉引用

### 修复
- source-sifusion.md：移除全部自引用，替换为到 sifusion/itransformer/independent-spatial-tokenization/granularity-variates/multi-granularity-sea-ice-forecasting/sea-ice-concentration-forecasting/arctic-amplification 的 wikilink
- sifusion.md：新增 arctic-amplification 相关页面链接

### 幻觉检查（通过）
- 作者、会议（NeurIPS 2025）、Swin V2、三粒度（日/周/月）、patch partition（2×2）、spatial channels（32）、NSIDC G02202 v4 参数（448×304, 25km）、训练/验证/测试划分（1978–2013/2014–2015/2016–2023）、六个指标、Table 1/2/3 数字：全部与 PDF 原文一致

### 配置文件
- source-sifusion.md, sifusion.md, ingest-reports/sifusion-why.md

## [2026-07-15] maintenance | ST-TTC 交叉引用补全 + ingest-report 生成

ST-TTC 已于 2026-06-09 批量摄入，页面完整（source-summary/entity/concept/technique × 2），但缺少：
(1) 单独的 ingest-report（批量摄入时未生成）；
(2) `[[label-autocorrelation]]` 反向交叉引用（ST-TTC 的核心使能属性）。

创建的页面：ingest-reports/ingest-st-ttc.md（WHY 报告）
更新的页面：[[label-autocorrelation]]（source_count 2→3，新增 ST-TTC 行 + 段落 + 交叉链接）, [[test-time-computing-st]]（wikilink label-autocorrelation + 相关页面）, [[st-ttc]]（wikilink label-autocorrelation）, [[source-st-ttc]]（wikilink label-autocorrelation）

## [2026-07-23] lint | STOP 本轮 ingest 全面 Lint（含幻觉检查）

对 [[source-stop]]、[[stop]]、[[spatio-temporal-ood-learning]]、[[ood-generalization]]、[[centralized-message-passing]]、[[context-aware-units]]、[[generalized-perturbation-unit]]、[[distributionally-robust-optimization]]、[[index]] 共 9 个页面执行 Lint 检查清单 + 幻觉验证。

### 幻觉检查（通过）
- 对照 pdftotext 提取的 5993 行 PDF 全文验证：作者/会议/实验数字/方法名/数据集/指标与已有页面一致，无捏造或错引
- 关键验证项：17.01%（OOD）、18.44%（inductive）、14.01%（大规模数据集）、16.35%（rapid-expansion, train 30% nodes）、20× 加速（60.57 vs 1220.79 s/epoch）、K = {8,24,32,64,8,4}、M = {3,3,3,3,2,4}、窗口=12（traffic）/24（KnowAir）、ξ=3/7、8 head、dp=64：**全部与原文一致**

### 发现并修复
- [[index]] `last_updated: 2026-07-22` → `2026-07-23`（新增 spatio-temporal-ood-learning 条目后未更新）
- [[distributionally-robust-optimization]] 缺少到 [[spatio-temporal-ood-learning]] 的交叉引用 → 在「Application in STOP」节末尾补回向链接
- [[centralized-message-passing]] 缺少到 [[spatio-temporal-ood-learning]] 的交叉引用 → 在「Role in STOP」节末尾补回向链接
- [[context-aware-units]] 缺少到 [[spatio-temporal-ood-learning]] 的交叉引用 → 在「Hyperparameter sensitivity」节末尾补回向链接
- [[generalized-perturbation-unit]] 缺少到 [[spatio-temporal-ood-learning]] 的交叉引用 → 在「Sensitivity」节末尾补回向链接

### 仍存风险（低）
- [[ood-generalization]]：source_count=1, confidence=medium。开篇对 ERM/OOD 的概括性断言仅以 STOP 为唯一 source。广义 ML 概念页仅有单一来源，日后有新 OOD 论文 ingress 时建议补引。
- [[distributionally-robust-optimization]]：同上，DRO 理论概念页仅有 [^src-stop]。STOP Appendix D 对 DRO 推导充分，但非 DRO 原典。
- [[spatio-temporal-ood-learning]] 表格中 CaST/STONE 行未逐一加脚注——但 [^src-cast] 已在首句使用，source_count=2 准确，属可接受的表格简化写法。

## [2026-07-25] ingest 补全 | TSDiff / Predict, Refine, Synthesize (2307.11494)

补全 Prediction Refinement 技术页面。原三用例中 Predict（observation-self-guidance）和 Synthesize（LPS）已有独立页面，Refine 缺失。
创建的页面：[[prediction-refinement]]
更新的页面：[[tsdiff]], [[source-prs]], [[observation-self-guidance]], [[index]]

## [2026-07-25] lint | TSDiff / PRS ingest 完整 Lint + 幻觉检查 + 修复

对照 PDF (pdftotext) 逐条验证作者、方法名、数据集、架构、指标数字。

### 严重（已修复）
- [x] source-prs.md — 30 处 [^src-prs] 自引用 + 脚注形成循环引用（source-summary 不应自引用，仓库惯例已多次应用）。移除全部自引用，source_count: 1→0，confidence: medium→low

### 幻觉交叉验证通过
作者（Marcel Kollovieh TUM*/Abdul Fatir Ansari AWS*/M. Bohlke-Schneider/J. Zschiegner/H. Wang/Yuyang Wang）/NeurIPS 2023/arXiv 2307.11494v3/SSSD + S4 + DiffWave 架构/3 残差层 × 64 通道/T=100 线性 β₁=0.0001 β₁₀₀=0.1/GluonTS mean scaler/Adam lr=1e-3 1000 epoch batch 64/8 GluonTS 基准（Solar, Electricity, Traffic, Exchange, M4-Hourly, UberTLC, KDDCup, Wikipedia）/TSDiff-Q 5/8 最低或次低 CRPS/Missing context RM/BM-B/BM-E 50%/Refine 20 迭代 λ=1/LMC/ML-MS/Q/inference time 201s vs Cond 163s/LPS 10,000 样本 ridge CRPS——全部与 PDF 原文一致，无捏造或错引。

### 已验证
- tsdiff.md: source_count=1, confidence=medium ——合规
- source-prs.md: source_count=0, confidence:low ——合规（source-summary 无自引用）
- observation-self-guidance.md: source_count=1, confidence=medium ——合规
- linear-predictive-score.md: source_count=1, confidence=medium ——合规
- prediction-refinement.md: source_count=1, confidence=medium ——合规
- 全部 frontmatter type 合法，无 superseded/disputed 违规
- 全部 wikilink 存在，无断链
- 新页面均在 index.md 对应类别登记
- 源文件计数（source_count）与实际 [^src-*] 引用数一致


### 仍存风险
- source-prs.md: source_count: 0 + confidence: low，待被其他源引用后升级
- 各技术/实体页 source_count=1 + confidence=medium，待更多源文件交叉验证后升级

## [2026-07-25] lint 补遗 | TSDiff/PRS TSFlow 引用错引修复

对照 PDF 再次检查发现 TSFlow 相关断言错引 [^src-prs]——PRS 论文发表于 TSFlow 之前（NeurIPS 2023 vs ICLR 2025），全文中 TSFlow/Flow Matching/GP prior 出现次数为 0。

### 严重（已修复）
- [x] wiki/tsdiff.md — "实验中 TSFlow-Cond 以更少 NFE 超越含 TSDiff 在内的扩散基线" 错引 [^src-prs]→[^src-tsflow]；添加脚注，source_count: 1→2
- [x] wiki/observation-self-guidance.md — "TSFlow 将同类思想迁移到流匹配" 同上 [^src-prs]→[^src-tsflow]；source_count: 1→2
- [x] wiki/linear-predictive-score.md — "后续 TSFlow 继续采用 LPS" 同上 [^src-prs]→[^src-tsflow]；source_count: 1→2，last_updated: 2026-07-13→2026-07-25

更新的页面：[[tsdiff]], [[observation-self-guidance]], [[linear-predictive-score]]
更新的文件：ingest-reports/prs-tsdiff-why.md

## [2026-07-25] ingest | TiMi: Empower Time Series Transformers with Multimodal Mixture of Experts

清华大学 Lin/Wang/Luo/Wang/Pei, ICML 2026。核心贡献：(1) Non-Fusion Guidance 范式——LLM 独立推理文本因果知识→MoE 门控引导时序 backbone，放弃模态融合；(2) MMoE (TMoE+SMoE) 即插即用模块替换 Transformer FFN；(3) 16 个多模态基准 SOTA，PatchTST+MMoE 平均 MSE 降低 18.2%。

创建的页面：[[source-timi]], [[timi]], [[mmoe]], [[non-fusion-guidance]]
更新的页面：[[multimodal-time-series-forecasting]], [[mixture-of-experts]], [[event-driven-reasoning]], [[index]]

## [2026-07-25] maintenance | VoT 论文补全：拷贝 PDF 到 raw/ + 创建 ingest-report

VoT 论文已于 2026-05-03 完成 wiki 页面 ingest，但 PDF 未拷贝到 raw/，且缺少 ingest-reports/ WHY 报告。

操作：
- 拷贝 PDF → raw/vot-event-driven-reasoning-multi-modal-time-series-forecasting.pdf
- 创建 ingest-reports/vot-2026-05-03.md（回溯补全 WHY 报告）

Note: source slug 沿用已有的 src-event-driven-ts-forecasting（cf. 用户建议 src-vot），因现有 slug 已被 7 个 wiki 页面和 1 个 analysis 页面引用，改 slug 会导致全库断链。

## [2026-07-25] lint | VoT ingest 全量 Lint + 幻觉检查 + 修复

发现并修复：
- 幻觉：source-summary 中 "decomposed contrastive learningODIS" → 删除 "ODIS"
- 幻觉：historical-in-context-learning 中 "patternsoro" → "patterns"
- 幻觉：historical-in-context-learning 中 "approachorate" → "approach"
- 缺引用：source-summary HIC/ETA/Dual-Branch/Experiments 段落补 [^src-event-driven-ts-forecasting]
- 更新 last_updated：source-event-driven-ts-forecasting, historical-in-context-learning

结构/来源计数/置信度/交叉引用：全部通过。

## [2026-07-25] ingest | WeatherPEFT: Task-Adaptive Parameter-Efficient Fine-Tuning for Weather Foundation Models (ICLR 2026)

创建的页面：[[source-weatherpeft]], [[weatherpeft]], [[task-adaptive-dynamic-prompting]], [[stochastic-fisher-guided-adaptive-selection]]
更新的页面：[[weather-foundation-model]]

WeatherPEFT 是首个针对 WFM 的 PEFT 框架，包含 TADP（前向任务自适应动态提示）和 SFAS（反向随机 Fisher 引导自适应选择），在降尺度/集合后处理/区域降水预报三任务上以极少参数逼近 Full-Tuning。PDF 拷贝至 raw/ 并完成全流程 ingest。

## [2026-07-16] 勘误 | source-terra 对 ExoST 的定性拔高
source-terra.md 第73行原称未评审的 ExoST (arXiv:2509.05779) 为“方法论级别的框架”，属定性拔高且无审稿状态标注。已降格为中性描述并补“arXiv 预印本，未经同行评审”标注。
更新的页面：[[source-terra]]

## [2026-07-17] maintenance | 多模态外生 ST 研究地图（canon + 爬虫 brief + 可迁移流派）

基于只读盘点 paper-catalog（OpenReview 25/26）、Zotero sqlite（~276 关键词命中）与既有 wiki，写入三份 analysis 与两份 inventory/WHY 报告；并抽样 12 篇 catalog .txt 作内容证据。

产物已移出 wiki，现位于：
`/run/media/jcheng/WD-Data/yjs/INSIS/多模态外生信息引导的长期时空预测/0717/`
- 外生ST-Canon必读地图.md
- 外生ST-非OpenReview数据源与爬虫规格.md
- 外生ST-可迁移技术流派地图.md
- 外生ST-库存盘点.md
- 外生ST-研究地图WHY报告.md

已从 wiki/index 与议程页移除对应 wikilink，避免断链。

## [2026-07-27] ingest | Better & Faster Large Language Models via Multi-token Prediction (Gloeckle et al., ICML 2024)

创建的页面：[[source-gloeckle-2024-multi-token-prediction]], [[multi-token-prediction]], [[self-speculative-decoding]]
更新的页面：[[sparse-teacher-forcing]], [[dcrnn]], [[index]]

Ingest Gloeckle / Youbi Idrissi / Rozière / Lopez-Paz / Synnaeve (FAIR Meta), arXiv:2404.19737。用共享 trunk + n 独立输出头做多 token 预训练；逐 head 串行反传保持 O(V+d) 峰值显存；代码任务随规模增益（13B HumanEval/MBPP 约 +12%/+17% 解题），4-token self-speculative 约 3× 推理，byte-level 更显著。机制：加重 choice points、放大 I(X;Y)、促进 induction。PDF → raw/gloeckle-2024-multi-token-prediction.pdf。


## [2026-07-28] ingest | CoRA: Boosting TSFMs through Correlation-aware Adapter (Cheng et al., ICLR 2026)

创建的页面：[[source-cheng-2025-cora-correlation-aware-adapter]], [[cora-correlation-aware-adapter]], [[dynamic-correlation-estimation]], [[heterogeneous-partial-contrastive-learning]], [[time-aware-polynomial-correlation]]
更新的页面：[[channel-independence]], [[cora-tsfm]], [[source-cora]], [[index]]

与既有协变量 CoRA（[[cora-tsfm]]）同缩写消歧。本文提出 TSFM 下游通道相关插件：DCE（低秩时变/时不变 + 时间多项式 + Pearson）、异质投影、HPCL 双对比、门控融合；训练 O(N²)、推理 O(N)。10 数据集 5% few-shot 上提升六类 TSFM；优于 LIFT/C-LoRA。PDF → raw/cheng-2025-cora-correlation-aware-adapter.pdf（Zotero KH6B8NT4）。

## [2026-07-28] ingest | ChronosX: Adapting Pretrained Time Series Models with Exogenous Variables (AISTATS 2025)

创建的页面：[[source-chronosx]], [[chronosx]]
更新的页面：[[tsfm-covariate-adaptation-comparison]], [[cora-tsfm]], [[source-cora]], [[unica]], [[source-unica]], [[chronos]], [[timesfm]], [[zero-initialized-adaptation]], [[index]]

Pineda Arango / Mercado et al. (Amazon, AISTATS 2025, arXiv:2503.12107)。IIB 用 past 协变量残差更新 token 嵌入，OIB 用 future 协变量残差修正 logits；可冻结 backbone；扩展 TimesFMX/MOMENTX。32 合成协变量基准（4 主信号 × 4 协变量 × {+,×}）+ 18 真实集；适配器相对 Chronos Small 约 −22% 聚合 WQL/MASE。PDF → raw/chronosx-adapting-pretrained-time-series-models-with-exogenous-variables.pdf（未改 raw）。

## [2026-07-28] lint | ChronosX ingest 聚焦检查

对照 AGETNS 清单，范围：本轮新建/修改页。

### 严重
- 无本轮引入的 broken wikilink / 缺 frontmatter（index 历史断链 multimodal-exogenous…、log 无 frontmatter 为仓库惯例）

### 已修
- [x] source-unica.md — ChronosX 表行补 `[^src-chronosx]`，消除未使用脚注
- [x] tsfm-covariate-adaptation-comparison.md — 对比表注入位置改为「IIB 前 + OIB 后」与机制锚点一致

### 通过
- source-chronosx / chronosx frontmatter、自引脚注、index/log/ingest-report 齐全
- raw PDF 只增（gitignore *.pdf，本地保留）

## [2026-07-28] query | 多模态外生信息引导长期时空预测路线

补全索引已挂但缺失的分析页 [[multimodal-exogenous-guided-long-term-st-forecasting]]。
综合 ExoST/ExoTST/CrossLinear/ChronosX/CoRA/CFA 与 H30 `~/datasets/{METR-LA,PEMS-BAY,NYC-Taxi}` 真实张量：论证直接 concat 变差的六机制；给出 Select→Balance→零初始化残差 + horizon gate 的默认架构与三集实验协议。
路径澄清：H30 无 `/datasets`，数据根为 `/data/JinjunChen/datasets`。
创建的页面：[[multimodal-exogenous-guided-long-term-st-forecasting]]

## [2026-07-28] maintenance | ExoST 降格 —— 统一降低推荐等级

持续收到 LLM 推荐时夸大 ExoST（arXiv:2509.05779）的反馈。此前已有 2026-07-08 勘误标注 arXiv-only，但摘要仍按作者自述表述“首次系统性”，实验数字未加“作者报告”限定，索引 one-liner 也用了“首个系统/即插即用范式”等拔高表述。

本次统一降格：
- **source-exost.md**：confidence medium → low；+“作者自述”限定摘要；+推荐策略警告 callout；实验段加“（作者报告）”前缀；“优于 TimeXer/MAGCRM/ChronosX”改为“作者称优于”并加 caveat。
- **source-select-then-balance.md**：frontmatter same treatment；同文“首次系统性”改为“作者自述”；实验段加“作者报告”前缀；贡献段加“（作者声称）”。
- **index.md**：两个 one-liner 降格，“首个系统/即插即用范式” → “arXiv 预印本，未接收；仅 related-work 级参考”。

更新的页面：[[source-exost]]，[[source-select-then-balance]]，[[index]]

## [2026-08-05] ingest | Aurora 完整论文补全（ICLR 2026 full paper）

PDF: `raw/2509.22295.pdf`（40 页 ICLR 2026 camera-ready，arXiv:2509.22295v6）。此前 2026-05-03 仅基于 arXiv 摘要 ingest（当时 raw 无 PDF），本次基于完整论文补全：Corr 桥接公式（$V_{\text{Attn}}\cdot W\cdot T_{\text{Attn}}^\top$ 注入自注意力打分）、1000 原型（三角/指数/对数/多项式基初始化）+ PrototypeRetriever + Algorithm 1 + OT 路径损失、预训练语料（>10 亿点、9 域来源、GPT-4 生成 + 双重质检）、训练配置（8×A800 ~30 天、batch 8192、11+4 token）、实验细节（TimeMMD vs Sundial −27.0%、TSFM-Bench vs Time-MoE −15.1%、ProbTS vs CSDI −21.5%、TFB MASE 2.13）、消融（Economy MSE 0.033→0.277 ≈8.4×）、效率（210.8M/83.5ms/样本）、模态缺失训练。`source-aurora` confidence medium→high。笔记：`notes/20260805T181911--paper-aurora__paper.org`。

更新的页面：[[source-aurora]], [[aurora]], [[modality-guided-self-attention]], [[prototype-guided-flow-matching]], [[generative-time-series-forecasting]], [[index]]

## [2026-08-05] ingest | LoFT-LLM: Low-Frequency Time-Series Forecasting with LLMs (KDD 2026)

PDF: `raw/2512.20002.pdf`（12 页，KDD 2026 camera-ready，arXiv:2512.20002v3；You/Jingcheng Yang 等，哈工大深圳为主）。三阶段流水线：① PLFM（Patch Low-Frequency forecasting Module）——LPF 低通监督 + FFT 频域目标 + 重叠 patch 局部谱 + 双 MLP 拟合实/虚部，FALoss（受 FreDF 启发的傅里叶系数 L1）训练；② 残差学习——HPF 高通输入 + iTransformer 骨干拟合高频残差，同一 FALoss；③ LLM 校准——Qwen3-8B + QLoRA SFT，PromptBuilder 打包低频/残差/辅助变量，LLM 输出数值列表，prompt 模板由 ChatGPT-4o 辅助生成。实验：FundAR（日频基金流，2024 天池）与 Solar（GEFCom 2014）两数据集，70/10/20 划分，12 基线对比，论文报告 FundAR 30 项中 26 项最优（平均 MAE 较最佳基线降 26.53%）、Solar 30 项中 27 项最优（降 15.42%）；few-shot（FundAR 10% 数据、Solar 最近 7 天）平均 MAE 降幅超 40%；消融显示 FundAR 上 LLM 模块退化更大、Solar 上频率模块退化更大；低频有效性（表 6）平均改善约 23%。论文无独立局限性章节；source 页按「论文自述 / 本课程评估」分层标注（仅两数据集、小样本、未讨论概念漂移）。

创建的页面：[[source-loft-llm]], [[loft-llm]], [[patch-low-frequency-forecasting]]
更新的页面：[[index]]

## [2026-08-05] ingest | MIDAS: Mutual Information Disentanglement with Uncertainty-Aware Fusion for Incomplete Multimodal Sentiment Analysis

PDF: `raw/Wen 等 - 2026 - MIDAS Mutual Information Disentanglement With Uncertainty-Aware Fusion for Incomplete Multimodal Se.pdf`（14 页，IEEE TPAMI accepted，DOI 10.1109/TPAMI.2026.3713694；Wen 等，北邮 + 清华）。不完全多模态情感分析统一框架，三组件：① 变分建模（VM）——每模态分解为共享/独有多元高斯潜变量，方差量化 aleatoric 不确定性；② 互信息 minimax（MIM）——最小化 I(Z^s;Z^e)（interaction information 分解 + 变分上界）实现解耦，最大化跨模态 I(Z^s;Z^s)（Deep InfoMax JSD 估计器 + 独有特征硬负样本）实现对齐，另加辅助分类与重构损失防塌缩；③ 不确定性感知融合（UAF）——后验方差微分熵映射为可靠性权重做自适应加权。实验：MOSI/MOSEI/CH-SIMS 三基准，论文报告 CH-SIMS 全指标最优（Acc-2 73.68%、F1 72.15%，超 EMT-DLFR 2.27%/1.06%）、MOSEI 全指标最优（MAE 0.653、Corr 0.607）、MOSI 多数指标最优（MAE 1.074 略高于基线最低 1.065）；消融显示 MIM 最关键、去掉 L_pred 退化最大（MOSI Acc-2 71.88→61.96）。随机缺失率实验设置；论文自述现实缺失模式更复杂（不对称、时间演化）留待未来。领域为情感分析（非时序预测），与 wiki 现有 multi-modality/不确定性内容交叉链接。

创建的页面：[[source-midas]], [[midas]], [[mutual-information-disentanglement]]
更新的页面：[[mutual-information]], [[multimodal-semantic-understanding]], [[index]]

## [2026-08-08] lint-fix | OmniField | AGETNS 审查修复
修复严重 0 项、警告 4 项：补 [[omnifield]] 反向链接、ICMR 对比表补 [^src-omnifield] 引用、MCT 相关区补 [[fleximodal-fusion]] 反向链接、修正局限中「线性增长」措辞（PDF 原文仅说随 token 与潜容量增长）。
更新的页面：[[source-omnifield]], [[iterative-cross-modal-refinement]], [[multimodal-crosstalk]]

## [2026-08-08] lint-fix | ERDM | AGETNS 审查修复
修复严重 2 项、警告 3 项：更正 ERDM vs DYffusion 的 CRPS 归属（3× 为重训练 DYffusion 相对原论文的改进）、EDM source_count 3→2、index 的 Navier-Stokes/ERA5 SOTA 口径、GenCast 对比补论文口径（附录 D.4 六项差异）、diffusionblocks 时效刷新。
更新的页面：[[dyffusion]], [[edm]], [[erdm]], [[diffusionblocks]], [[index]]

## [2026-08-08] lint-fix | PIPE | AGETNS 审查修复
修复严重 5 项、警告 8 项：RoPE 机制改论文口径（变频率编码加入输入嵌入、物理索引 position IDs 经 RoPE 编码相对位置）、补 3 个缺失互链、几何级数表格改 $p \to p \cdot 10000/2$、消融归因更正（变频率 7.6% 1.639→1.515、物理索引 6% 1.617→1.515）、五页时效刷新；警告：source-pipe confidence high→medium、删「首次提出」「训练成本极低」无据表述、lightweight 挂论文口径、PINN 页补写推论标注 wiki 分析、digital-typhoon [21] 改 [^src-pipe]、d_model=128 标注为 Figure 4 示例。
更新的页面：[[pipe]], [[source-pipe]], [[physics-informed-position-encoding]], [[variant-frequency-positional-encoding]], [[digital-typhoon-dataset]], [[multimodal-time-series-forecasting]], [[physics-informed-neural-network]]

## [2026-08-08] lint-fix | OmniCast | AGETNS 审查修复
修复严重 2 项、警告 11 项：S2S/中期结果按指标归因（ECMWF-ENS 并列/超越边界、Stormer 短中期更优、ClimaX 可比）、删除 PDF 无据的多模态局限改为论文自述 VAE 重建质量权衡、补「论文报告」SOTA 归因与 ClimaX/Stormer/GenCast/NeuralGCM/Fuxi-S2S 引用、MAGE 改 MAGVIT、对比表补引用并标注课程无来源行、CirT 描述去除 ClimaX 逐 lead time 微调特性、mae 补反向链接。
更新的页面：[[omnicast]], [[source-omnicast]], [[masked-generative-modeling]], [[subseasonal-to-seasonal-forecasting]], [[latent-diffusion-models]], [[mae]]

## [2026-08-08] lint-fix | Time-MoE | AGETNS 审查修复
修复严重 5 项、警告 9 项：专家数 16→8（PDF Table 2 为 N=8+1 共享；log.md:261 曾误验证 16 专家，予以更正）、source-time-moe 删除 PDF 无据的两条局限、LOTSA 归属与规模更正（Moirai 数据集 27B/231B、Chronos 语料 84B）、Time-300B 删去幻造 3~10 倍、各页「首个」论断补论文自述归因、缩放定律与 Monash 对比口径修正、Time-MoE 门控描述按 Eq 8 更正、sundial 对比表 Time-MoE 行改连续 Point/Huber（Sundial Table 6 归类为 Continuous）、sundial/source-moirai-moe frontmatter 合规化、补建 [[time-300b]] ↔ [[timebench]] 交叉链接。
更新的页面：[[time-moe]], [[source-time-moe]], [[time-300b]], [[mixture-of-experts]], [[moirai-moe]], [[token-level-specialization]], [[sundial]], [[source-moirai-moe]], [[timebench]], [[index]]

## [2026-08-08] lint-fix | VoT | AGETNS 审查修复
修复严重 2 项、警告 11 项：AFF 频域方向按 PDF 修正（低频 0–10% 事件驱动分支更强、高频 70–100% 数值分支更强）、局限第 3 条改按论文附录 B.3 口径（仅无有效文本极端情形显著下降）、vot/event-driven-reasoning/streasoner 的 first/unique/SFT 表述改归因或修正口径、vot 补 [[timi]]/[[tess]] 互链、multi-level-alignment 补 [[chronological-textual-resonance]]、三页时效刷新、dual-stream 张冠李戴修正；index 与 landscape 断链改纯文本——git 历史确认 commit f876596（2026-07-17）系有意删除该页（产物已移出 wiki 至 /run/media/jcheng/WD-Data/yjs/INSIS/多模态外生信息引导的长期时空预测/0717/），故不恢复页面仅移除 wikilink。
更新的页面：[[vot]], [[source-event-driven-ts-forecasting]], [[adaptive-frequency-fusion]], [[event-driven-reasoning]], [[historical-in-context-learning]], [[multi-level-alignment]], [[endogenous-text-alignment]], [[dual-stream-temporal-frequency-processing]], [[streasoner]], [[index]], [[spatio-temporal-foundation-model-landscape]]

## [2026-08-08] lint-fix | TCP-Diffusion | AGETNS 审查修复
修复严重 4 项、警告 8 项：性能节 5 条量化论断逐句补 [^src-tcp]；「首个」表述统一为论文自称（To our knowledge）口径（含 index）；删除论文未声称的 NWP 集成「首次」；GenCast/GraphCast 残差预测推断改为论文引用文献（Price et al. 2025 等）；TIGGE 对比补数字（ETS-6 0.412 vs 0.302、TPM AE 0.474 vs 0.507）；NWP 数据描述更正为 ERA5-IFS 输入 / ECMWF-IFS 仅对比；「依赖 ERA5-IFS 外生输入」改为条件输入口径（消融支持）；ARP「独特之处」改中性表述；补 tcp-diffusion 反向链接小节。
更新的页面：[[tcp-diffusion]], [[source-tcp]], [[adjacent-residual-prediction]], [[tropical-cyclone-precipitation-forecasting]], [[precipitation-nowcasting]], [[diffusion-models]], [[index]]

## [2026-08-08] lint-fix | WeatherPEFT | AGETNS 审查修复
修复严重 2 项、警告 7 项：删除两处补写/幻觉局限（Top-k 自适应选择、概率预报口径——ENS-10 实为输出均值+标准差并用 CRPS 评估的概率任务），改为论文自述局限；「首个」表述统一归因论文（含 index）；降尺度结果按参数档位区分口径（默认 3.48M 优于全部 PEFT 基线，~4% 预算 52.47M 下逼近 Full-Tuning）；机构列表补深圳国家超算中心；WeatherGFM/VPT 对比标注本课程对比并修正引用错配，删 AdaptFormer/SSF 无据引申；weather-foundation-model 的 ~0.3% 预算表述改为「大幅缩小差距」+「~3-4% 预算持平或更优」；跨领域借鉴论断改本课程认为并移除引用。
更新的页面：[[weatherpeft]], [[source-weatherpeft]], [[task-adaptive-dynamic-prompting]], [[weather-foundation-model]], [[index]]

## [2026-08-09] ingest | Rotary Position Encodings for Graphs (WIRE)
创建 WIRE 技术页面（wiki/wire.md）：图 Laplacian 谱坐标驱动的旋转位置编码，覆盖算法、理论性质（RoPE 特例、有效电阻依赖、线性注意力兼容）、实验证据与局限性；更新 index 增加 [[wire]] 与 [[source-2509-22259]] 条目，rope.md 补 WIRE 反向链接。
创建的页面：[[source-2509-22259]], [[wire]]

更新的页面：[[index]], [[rope]]

## [2026-08-09] lint-fix | WeatherGFM | AGETNS 审查修复
修复严重 6 项、警告 4 项、信息 3 项：weathergfm/source-weathergfm/weather-foundation-model/index/spatio-temporal-foundation-model 五处「首个」表述统一归因论文（含 index 的 first 与 landscape 的 First）；weathergfm 关键结果 5 条与 source-weathergfm 结果节补「论文报告/作者报告」口径，删除「表明/验证了突破上限」越级结论；对比表与互补段标注本课程对照（weatherpeft 先例）；source-weathergfm 移除自引用循环（全文 `[^src-weathergfm]` + 自指脚注），source_count 1→0、confidence medium→low（仓库惯例），并按 300-500 字指引压缩；weathergfm 相关页面补 [[weatherpeft]]/[[task-adaptive-dynamic-prompting]] 反向链接；index 的 weather-foundation-model 条目删误导性 (ICLR 2025) 后缀；五页 last_updated 刷新。mixed-modal-masked-image-modeling 复核无内容问题，仅时效警告保留。
更新的页面：[[weathergfm]], [[source-weathergfm]], [[weather-foundation-model]], [[spatio-temporal-foundation-model]], [[index]]
## [2026-08-19] ingest | QuiZSF (WWW 2026)
QuiZSF: A Retrieval-Augmented Framework for Zero-Shot Time Series Forecasting (Ma et al., WWW 2026)。将 RAG 从 NLP 扩展到时序预测：构建 ChronoRAG Base 层次化时序数据库（27 数据集/7 域/48M time points），设计 HHTR 混合检索（域内局部+全局原型）、MSIL 多粒度交互学习（Interaction Pattern + Average Pattern + Cross-Attention）、MCC 双分支适配器（Numerical Coherer for TTM-Base, Language Coherer for Time-LLM + LLaMA-7B）。Non-LLM 设定 75% Top1，LLM 设定 87.5% Top1。消融：去 RAG 降 3.14–5.34%，去 MSIL 降，去 Coherer 降~2%。
创建的页面：[[quizsf]], [[chronorag-base]], [[source-quizsf-zero-shot-forecasting-www26]]
更新的页面：[[time-llm]], [[ratd]], [[index]]

## [2026-08-19] ingest | TRACE: Grounding Time Series in Context for Multimodal Embedding and Retrieval

PDF: `raw/trace-neurips2025.pdf`（NeurIPS 2025；Chen, Zhao, Nurbek, Feng, Maatouk, Tassiulas, Gao, Ying；Yale / McGill / UTRGV；代码 github.com/Graph-and-Geometric-Learning/TRACE-Multimodal-TSEncoder）。TRACE：首个多模态时序检索器——两阶段训练（Stage 1 encoder-only Transformer + CIT + CbA + RoPE + patch + 掩码重建；Stage 2 冻结编码器 + 冻结 Sentence-Transformer + 双级硬负采样 InfoNCE 跨模态对齐）。RAG 框架：soft prompt 增强冻结 TSFM（Time-MoE/Timer-XL/Moment），分类 +4.56%、预测 −4.55%。独立编码器在 Weather/Health/Energy/Environment 预测 SOTA，分类 89.76% Acc（+RAG）。自建 74,337 实例天气多模态数据集（NOAA 事件报告 + GHCN-h 时序 + ChatGPT 通道描述），在 Time-MMD 上验证跨域泛化。10.78M 总参数，微调激活 0.12M。

创建的页面：[[source-trace-neurips2025]], [[trace]], [[channel-identity-token]], [[channel-biased-attention]], [[dual-level-hard-negative-mining]]
更新的页面：[[contrastive-learning]], [[retrieval-augmented-spatio-temporal-forecasting]], [[multimodal-time-series-forecasting]], [[channel-independence]], [[time-mmd]], [[index]]

## [2026-08-19] ingest | SARAF (KDD 2026)
SARAF: Stationarity-Aware Retrieval-Augmented Time Series Forecasting。论文提出平稳性感知的检索增强预测框架，通过诊断实验揭示相似度检索可靠性与平稳性的关系（Spearman ρ 从 1.000 降至 0.285），并引入时间对齐增强、平稳性控制多样性 MMR 和自适应 Gaussian 聚合。在 8 个数据集上相比 RAFT 平均 MSE 降 3.85%，相比 DUET 降 4.05%。
创建的页面：[[source-stationarity-aware-retrieval-augmented-forecasting-kdd26]], [[saraf]], [[stationarity-aware-retrieval]], [[time-aligned-retrieval-enhancement]], [[diversity-based-retrieval-selection]], [[dataset-stationarity-estimation]]
更新的页面：[[gtr]], [[pir]], [[retrieval-augmented-spatio-temporal-forecasting]], [[nsdiff]], [[source-raf]], [[index]]

## [2026-08-19] maintenance | SARAF ingest 后 frontmatter/结构清理
SARAF ingest 时因多 Agent 并发，shared wiki/ 工作区已含 TS-Memory/PFRP 未提交编辑；提交后导致部分文件 frontmatter 出现 `PUT` 前缀或 source_count 不匹配。本次清理：
- 全 wiki 修复 `PUT last_updated:` / `PUT source_count:` 前缀
- 修复 `retrieval-augmented-spatio-temporal-forecasting.md` 脚注与章节结构
- 校正 source_count：[[sundial]] 2→3、[[tsfm-covariate-adaptation-comparison]] 6→9、[[retrieval-augmented-spatio-temporal-forecasting]] 6→7
更新的页面：[[retrieval-augmented-spatio-temporal-forecasting]], [[sundial]], [[tsfm-covariate-adaptation-comparison]]



## [2026-08-29] ingest | Feedback Guidance of Diffusion Models (NeurIPS 2025)
FBG（Koulischer, Handke, Deleu, Demeester, Ambrogioni；Ghent University - imec / Radboud Donders Institute；NeurIPS 2025 poster；arXiv:2506.06085 v2；代码开源）。[[fence|FENCE]] 引导机制的理论来源，本次 ingest 补齐该原始出处缺口。论文将引导公式解释为误差模型反转：以加性混合假设 p_θ(x|c)=(1−π)p(x)+πp(x|c) 替换 CFG 的隐式乘性假设，导出状态与时间相关的引导尺度 λ(x,t)=q/(q−(1−π))，q=p(c|x)/p(c)；后验沿反向马尔可夫链追踪（偏移 δ 修正自我参照偏差，τ/δ 重参数化为 t0/t1）。作者报告：ImageNet512 EDM2-XS 随机采样器下 FBG_pure 优于 CFG 与 LinCFG、与 LIG 相当（FID 3.76 vs 5.00，FD_DinoV2 89.0 vs 100.2，表 1），PFODE 设定下亦优于 CFG++；SDv2 T2I MS-COCO FID 18.63 vs CFG 19.64（表 2）；难 prompt 自动获得更强引导。与 FENCE 的差异已记录：FENCE 采用省略 p(c) 归一化的公式简写，π 取值 0.5 vs FBG 论文 ≥0.999（ImageNet）。
创建的页面：[[source-feedback-guidance-diffusion-models-arxiv25]]
更新的页面：[[feedback-diffusion-guidance]], [[fence]], [[classifier-free-guidance]], [[index]]
raw 新增：raw/feedback-guidance-diffusion-models-arxiv25.pdf（arXiv v2 下载）

## [2026-08-29] lint-fix | FBG ingest 审查修复（严重 1 项 + 警告 2 项）
按 AGENTS.md 文案原则与论文口径审查本次 ingest 涉及页面后的修复。严重：source-summary 与 log 中"FBG_pure 优于 CFG/CFG++/LinCFG"写在"随机采样器"限定下，但表 1 中 CFG++ 无随机采样器结果（附录 F.1：CFG++ 不适用于纯随机 DDPM 采样器），改为"随机采样器下优于 CFG 与 LinCFG、与 LIG 相当；PFODE 设定下亦优于 CFG++（FID 2.50 vs 3.66）"。警告：classifier-free-guidance 动态 CFG 节首句概括性陈述补 [^src-fbg][^src-fence] 引用并改写含混表述；"FBG 是该思路的原始出处"收窄为"FENCE 所用反馈引导机制的原始出处"（FBG 论文自称的"首个"仅限第一性原理导出状态/时间相关尺度，时间调度型动态引导如 LIG 早于它）。信息级 5 项（无条件歧义措辞、图 4/附录 F.5 引注范围、callout 仓库自指、T2I 定位说明两页差异、fence 引注粒度）未修复，待后续处理。
更新的页面：[[source-feedback-guidance-diffusion-models-arxiv25]], [[classifier-free-guidance]]

## [2026-08-29] ingest | GiFlow: Spatiotemporal Imputation with Graph-Informed Flow Matching (ICML 2026)
GiFlow（Zepeng Zhang, Aref Einizade, Jhony H. Giraldo, Olga Fink；EPFL IMOS / Télécom SudParis / Télécom Paris；ICML 2026；arXiv:2606.06682；代码开源）。以时空图滤波构造图信息先验替代高斯先验的流匹配时空插补：乘积图 Kronecker 和拉普拉斯上的指数滤波 X_τ = e^{−τηLη}X₁ᴹe^{−τξLξ}，滤波因子由对齐+平滑最小化问题在训练数据上优化，Proposition 3.1 给出截断误差界（滤波因子=自适应时空感受野），Theorem 3.2 证明期望二次传输代价不高于高斯先验（α_τ=0）；线性条件流 + 空间注意力/时间注意力/时空传播混合向量场，确定性 ODE 推理无需多次采样平均。作者报告：Air-36/AQI/PeMS08 + 合成数据 point/block missing（主表 ρ=20%）总体最优（Air-36 point MAE 9.54 vs GRIN 9.94）；推理 Air-36 0.28 min vs PriSTI 9.30 / CoSTI 0.37；先验消融传输代价 299.62→104.29 且影响大于架构组件；5 Euler 步仍优于次优基线。局限：滤波因子优化依赖含真值训练数据、依赖图结构质量（极端阈值退化）、未与 LOFT 等同期低秩/一致性 FM 插补对比。该工作为此前 LOFT 引用分析（query 会话）中推荐 ingest 的候选之一。
创建的页面：[[source-giflow]], [[giflow]], [[graph-informed-prior]]
更新的页面：[[tsflow]], [[flow-matching]], [[loft]], [[pristi]], [[grin]], [[index]]
raw 新增：raw/giflow-graph-informed-flow-matching-imputation-arxiv26.pdf（arXiv v1 下载）
lint 顺手修复：[[tsflow]] source_count 3→2（正文实际引用 2 个源，既有不一致）

## [2026-08-29] ingest | Consistency-FM: Defining Straight Flows with Velocity Consistency (arXiv:2407.02398)
Consistency-FM（Ling Yang 等 9 人，北大/UT Austin 等；arXiv v1 2024-07-02；OpenReview 有提交记录 bS76qaGbel 但未见接收著录，venue 状态未核实）。LOFT $L_{CT}$ 的方法来源，本次 ingest 前先按 AGENTS.md 口径完成审查（论文口径/证据等级核对），再补齐缺口。机制：Lemma 1（速度沿轨迹恒定 ⟺ 端点预测时不变，与 LOFT Lemma 4.1 同一等价关系）；Eq. 6 损失 = f 项 + α 加权速度项，目标端 EMA 参数 θ⁻ 稳定，(x_t, x_{t+Δt}) 取预定义路径分布；K 段 piecewise linear 多段训练（引 SD3 中段更难训的观察）；Theorem 1 渐近平衡论证、Theorem 2 + Cor 2.1 误差分解；另有从预训练 FM 蒸馏变体。作者报告（自述 preliminary，仅无条件图像生成）：CIFAR-10 NFE=2 FID 5.34 vs CM 5.83 / 1-RF 378（表 2）；AFHQ-Cat 6 NFE 22.5 vs RF 61.5 / RF+Bellman 36.2（表 3）；收敛比 CM 快 4.4×、比 RF 快 1.7×（图 1）。与 LOFT $L_{CT}$ 的四点实现差异（EMA vs stop-gradient、f 项有无、α 符号冲突、多段线性化未采用）已记入 [[consistency-fm]] 与 [[trajectory-consistency-flow-matching]]；LOFT Table 1 中 Consistency-FM 插补数字为 LOFT 自行适配复现，非本文报告。
创建的页面：[[source-yang-consistency-fm-arxiv24]], [[consistency-fm]]
更新的页面：[[trajectory-consistency-flow-matching]], [[consistency-models]], [[uncertainty-aware-rectification]], [[loft]], [[index]]
raw 新增：raw/yang-consistency-fm-arxiv24.pdf（arXiv v1 下载；此前 raw/ 缺失该 LOFT 引用原文，本次审查时补齐）

## [2026-08-29] ingest | AlphaFlow: Understanding and Improving MeanFlow Models (arXiv:2510.20771)
AlphaFlow / α-Flow（Huijie Zhang 等，Snap Inc. / 密歇根大学，一作实习工作；arXiv v1 2025-10-23，页面无 venue 信息；代码开源）。将 MeanFlow 损失恒等分解为轨迹流匹配 L_TFM 与轨迹一致性 L_TCc（附录 D.1），实证测得两者梯度余弦相似度通常低于 −0.4、95% 以上训练步强负相关（DiT-B/2，ImageNet-256，400K 步），并把 MeanFlow 75% 样本取 r=t 的启发式重新解释为 L_TFM 的代理损失（占约四分之三训练计算）。提出带一致性步长比 α 的统一目标族 L_α（定理 1）：α=1 为轨迹流匹配、α=1/2 为 Shortcut Models（L_SC=½L_α）、α→0 梯度等价 MeanFlow、r≡0+z_0 参数化涵盖离散/连续一致性训练；训练用 sigmoid 课程将 α 从 1 退火至 0（温度 γ=25，两端夹紧 η=5×10⁻³）分离梯度冲突，并推导自适应损失权重 ω=α/(‖Δ‖²+c)。作者报告（ImageNet-256，与 MeanFlow 相同 DiT 骨干）：α-Flow-XL/2 240 epochs FID 2.95（1-NFE）/ 2.34（2-NFE）vs MeanFlow 同设置复现 3.47/2.46；α-Flow-XL/2+（240+60 epochs）2.58/2.15（均衡类采样 1.95），论文称 vanilla DiT 从头训练的少步模型最优，以约 23% 训练轮数超过 FACM-XL/2 的 2.07 FID†。局限（论文自述）：连续（α→0）目标仍不可省略；大规模+引导下偶发不稳定且非通用解；梯度分析为实证性质。本条目为上一中断会话收尾补记（ingest 报告同步补写）。
创建的页面：[[source-alphaflow]], [[alphaflow]], [[meanflow]]
更新的页面：[[shortcut-models]], [[average-velocity-modeling]], [[index]]

## [2026-08-29] lint-fix | GiFlow / Consistency-FM / AlphaFlow 三篇 ingest 审查修复（警告 3 项 + 信息 7 项）
按 AGENTS.md 文案原则与论文口径对三篇论文 ingest 涉及页面逐条核对 raw PDF 后的修复。警告：[[consistency-fm]] 中 Lemma 1 与 LOFT Lemma 4.1 "两文各自独立给出"删去"独立"表述（LOFT 自述 L_CT 受本文启发，独立出处无据，改为"LOFT 自述受本文启发、两文表述可互相印证"）；[[giflow]] 先验消融行"FM-Gauss 劣于 Table 2 多数基线"改为"多个基线"（论文原文 several，实测 6/12 基线优于 FM-Gauss）；[[giflow]] 缺失率鲁棒性行"各缺失率下 MAE/RMSE/MAPE 一致优于"改为"论文报告各缺失模式与指标下总体最优（图 2 展示 MAE/MAPE）"（论文正文仅报告图 2 展示 MAE/MAPE，RMSE 无出处）。信息：[[source-alphaflow]] 消融表述按 Table 2(a) 两个消融维度拆分（预训练起点消融最优 Sigmoid150K→250K；过渡时长消融最优 Sigmoid0K→400K），原"先充分预训练再平滑过渡的课程最优（Sigmoid150K→250K）"与表格不符；[[average-velocity-modeling]] 与 MeanFlow 同构论断中 CoGenCast 公式侧补 [^src-cogencast] 引用；[[alphaflow]] "23% 训练量"精确为"训练轮数（epochs）"（论文原文 23% of the training epochs）；[[index]] giflow 条目"推理时间较扩散基线降低一个数量级"改为具体数字锚定（Air-36 0.28 vs 9.30 min；PeMS08 仅约 7.5 倍，不足一个数量级）；[[source-giflow]] source_count 1→0、confidence medium→low 对齐 source-summary 页仓库惯例，并精简至 500 字口径；[[meanflow]] "LOFT 著录其为 NeurIPS Vol.38"补 [^src-loft] 引用；[[shortcut-models]] "与 α-Flow 的统一关系"节删去论文无据的"对 Shortcut 的梯度冲突解释同样适用"，改为附录 G.2 实际内容（离散 α-Flow 变体缩小 Shortcut 与 MeanFlow 差距；推测 Shortcut 式目标仅在 α 较大时有效）。另补记上一会话中断遗漏的 AlphaFlow ingest log 条目。核对结论：三篇论文的主表数字、消融数字、推理时间、定理/命题表述、数据集与基线清单均与 raw PDF 一致，未发现编造数字。未修复（待后续）：raw/ 无 LOFT 原文 PDF（LOFT ingest 时即未入库），[[loft]]、[[meanflow]] 中归属 [^src-loft] 的著录细节（含"LOFT 参考文献引用 GiFlow"）暂无法对照原文复核，待 LOFT 原文入库后核实；[[consistency-fm]] venue 注记中 OpenReview 记录 bS76qaGbel 亦属外部核查信息，维持"未核实"表述。
更新的页面：[[giflow]], [[consistency-fm]], [[source-alphaflow]], [[average-velocity-modeling]], [[alphaflow]], [[index]], [[source-giflow]], [[meanflow]], [[shortcut-models]], [[log]]

## [2026-08-29] ingest | MeanFlow: Mean Flows for One-step Generative Modeling (arXiv:2505.13447)
MeanFlow（Zhengyang Geng, Mingyang Deng, Xingjian Bai, J. Zico Kolter, Kaiming He；CMU/MIT；arXiv v1 2025-05-19；PDF 内无接收信息，[[loft|LOFT]] 著录的 NeurIPS Vol.38 未在 PDF 内核实，venue 记 arXiv preprint）。本次 ingest 将此前转述自 α-Flow 的占位页 [[meanflow]] 升级为原文直接引用，删除「来源限制」callout。机制要点：平均速度 u(z_t,r,t)=(1/(t−r))∫_r^t v dτ 作为新 ground-truth field（Eq. 3）；MeanFlow Identity u=v−(t−r)du/dt（Eq. 6），全导数沿轨迹展开为 Jacobian 对切向 [v,0,1] 的 JVP（Eq. 8）；训练目标 u_tgt=v_t−(t−r)(v_t ∂z u_θ+∂t u_θ)（Eq. 11），整个目标施加 stop-gradient；CFG 写入 ground-truth 场保持 1-NFE 采样（Sec. 4.2，附录 B.1 κ 混合）。作者报告：ImageNet-256 从头训练 XL/2 1-NFE FID 3.43 / 2-NFE 2.93、XL/2+ 2.20（Tab. 2）；CIFAR-10 无条件 1-NFE 2.92（Tab. 3）；消融 r≠t 占比 25% 最优、0%（=FM）1-NFE 失效（FID 328.91，Tab. 1a）。「75% r=t」核实结论：确系 MeanFlow 自身训练设计（原文 Sec. 4.3 "set a certain portion of random samples with r=t"，ImageNet 配置取 25% r≠t（Tab. 4），CIFAR-10 则取 75% r≠t——比例按设置调节）；α-Flow 将其解释为 L_TFM 代理损失、"目标为 Δt→0 一致性目标"的解读保留 α-Flow 归因。与 α-Flow 转述的出入（逐条核对）：原文用整体 stop-gradient 目标而非 θ⁻ 目标网络记法，[[meanflow]] 已改用原文记法；α-Flow 复现值 3.47/2.46 与原文自报 3.43/2.93 并存（[[alphaflow]] 页「本文复现」表述不动，[[meanflow]] 注明两组数字各归其源）。原文正文引 SiT-XL/2 为 FID 2.15、Tab. 2 列 2.06，论文内部不一致，分别归因记录。另：raw/ 中已有 geng-improved-meanflows-arxiv-2025.pdf（MeanFlow 后续工作）尚未 ingest，留待后续。
创建的页面：[[source-meanflow]]
更新的页面：[[meanflow]], [[average-velocity-modeling]], [[consistency-models]], [[shortcut-models]], [[one-step-flow-generation]], [[flow-matching]], [[index]]
raw 新增：raw/geng-meanflow-one-step-generative-arxiv-2025.pdf（arXiv v1 下载）

## [2026-08-29] lint-fix | MeanFlow ingest 审查修复（警告 2 项 + 信息 3 项）
对照 raw/geng-meanflow-one-step-generative-arxiv-2025.pdf 全文逐条核对 [[meanflow]] 与 [[source-meanflow]] 的数字与论断后的修复。警告：[[meanflow]] α-Flow 解读 callout 中原文引文 "no extra consistency heuristic is needed" 的出处由 Sec. 4.1 更正为 Sec. 1（Introduction，Sec. 4.1 的对应表述为 "naturally derived from this definition, with no extra assumption"，已并列标注）；[[shortcut-models]] "vs MeanFlow" 对比中"均从头训练 240 epochs"改为"两者均属 Tab. 2 从头训练 1-NFE 组；240 epochs 训练时长为 MeanFlow 侧设置"（论文 Tab. 2 脚注只说明 MeanFlow 系列训练 240 epochs，未报告 Shortcut-XL/2 的训练轮数）。信息：[[meanflow]] 与相关工作节 CM 段"训练需要离散化课程"出自 Sec. 1（Introduction），原句统一挂 Sec. 4.1，已拆分为（Sec. 1）与（Sec. 4.1）并按原文措辞将"无需额外一致性启发式"改为"无需额外一致性假设"；[[meanflow]] Tab. 1a "1-NFE 完全失效"改为论文原表述 "fails to produce reasonable results"；[[one-step-flow-generation]] "图像侧与 CoGenCast 目标形式最接近的是 MeanFlow"删去无据的"最接近"级差表述，改为"采用同类平均速度建模目标"，与 [[average-velocity-modeling]] 已收窄的"目标形式相近"口径一致。核对结论：两页全部数字（Tab. 1a–1f、Tab. 2/3/4/5、Eq. 3/6/8–13/20–22、附录 A/B.1/B.4）与 raw PDF 一致，未发现编造；ingest 代理报告的 5 处「转述 vs 原文」出入（75% r=t 双比例、整体 stop-gradient vs θ⁻ 记法、3.47/2.46 复现值 vs 3.43/2.93 自报值、SiT 2.15 vs 2.06 内部不一致、"离散化即一致性目标"解读口径）在页面中均已正确分立归因；venue 保持"arXiv preprint，LOFT 著录 NeurIPS Vol.38 未在 PDF 内核实"；[^src-meanflow]/[^src-alphaflow] 引用无错配，footnote 定义、source_count（meanflow 3）、last_updated、wikilink 目标检查通过。维持不动：[[alphaflow]] 的 θ⁻ 表述与"本文复现"3.47/2.46 保持 α-Flow 论文归因（α-Flow 论文自身的记法与数字）；既有 ingest log 条目不追溯修改。
更新的页面：[[meanflow]], [[shortcut-models]], [[one-step-flow-generation]], [[log]]

## [2026-08-29] ingest | Improved Mean Flows: On the Challenges of Fastforward Generative Models (arXiv:2512.02012)
iMF（Zhengyang Geng, Yiyang Lu, Zongze Wu, Eli Shechtman, J. Zico Kolter, Kaiming He；CMU/MIT/Adobe/THU；MeanFlow 同团队后续工作；arXiv **v2** 2026-05-09，首页水印 `arXiv:2512.02012v2 [cs.CV]`，题名页印作 "Improved Mean Flows: On the Challenges of Fastforward Generative Models"——主标题仍为 Improved Mean Flows、副标题即用户著录的改题内容，按 PDF 实际记录；PDF 内无 venue 信息）。完成此前 MeanFlow ingest 条目预告的后续工作 ingest。机制要点：将 MeanFlow identity 反解并证明原 u-loss 目标完全等价于 v-loss 经 $u_\theta$ 再参数化的复合函数 $V_\theta$（Eq. 8–10），暴露 $V_\theta$ 以条件速度 $e-x$ 为额外输入的非合法回归形式（JVP 切向量本应取边缘 $v$、其方差被放大，论文分析），修正为 JVP 切向量取网络预测边缘 $v_\theta$（边界条件 $u_\theta(z_t,t,t)$ 或辅助头，Eq. 12），stop-gradient 移入预测函数内部；CFG 尺度 $\omega$ 与区间 $\Omega=\{\omega,t_{min},t_{max}\}$ 改写为条件变量（幂律采样，1-NFE 下支持可变引导与 CFG interval）；多 token in-context conditioning 替代 adaLN-zero（模型缩小约 1/3，133M→89M）+ SwiGLU/RMSnorm/RoPE。作者报告（ImageNet-256 类条件、1-NFE、从头训练）：消融链 32.69→29.42→5.97→（ω 条件）5.52→（Ω 条件）4.57→（in-context）4.09→（高级块）3.82→（640ep）3.39（Tab. 1）；iMF-XL/2 1-NFE FID 1.72（IS 282.0）vs MF-XL/2 3.43，2-NFE 1.54（Tab. 2/3）。矛盾处理：对 [[meanflow]] 采用「正文新增 + 互链」而非 superseded——同一团队后续改进、论文未声明取代，[[meanflow]] 新增「后续工作」节记录两项修正与 Fig. 3 训练动态观察（t≠r 样本上原 MF 损失非降、高方差），该观察与原论文"更稳定训练"表述并存、分别归因；另在 [[meanflow]] r=t 设计节补记 iMF 配置表 r≠t 占比 50% 与原 MF ImageNet 配置 25% 的差异（iMF 论文未讨论）。转引口径差异记录：iMF Tab. 3 将 α-Flow-XL/2+ 列为 2-NFE 1.95，α-Flow 原文常规 2-NFE 自报 2.15（1.95 为均衡类采样设定），[[alphaflow]] 与 [[improved-meanflows]] 均双源分别归因；iMF 对"原目标哪里不理想"的机制解释（JVP 输入方差）与 α-Flow 的解释（L_TFM/L_TCc 梯度冲突）并存，iMF 未回应 α-Flow 的冲突分析（iMF Sec. 2 仅概括性提及），对照标注「本课程层面」。分类器引导条件化已同步至 [[classifier-free-guidance]]。未为 Decoupled MeanFlow / CMT / TiM 建页（仅按 iMF Sec. 2 口径在技术页提及）。
创建的页面：[[improved-meanflows]], [[source-improved-meanflows]]
更新的页面：[[meanflow]], [[alphaflow]], [[one-step-flow-generation]], [[average-velocity-modeling]], [[consistency-models]], [[shortcut-models]], [[classifier-free-guidance]], [[flow-matching]], [[index]]
ingest 报告：ingest-reports/2026-08-29-improved-meanflows.md

## [2026-08-29] ingest | DiffPuter: Empowering Diffusion Models for Missing Data Imputation (ICLR 2025)
DiffPuter（Hengrui Zhang, Liancheng Fang（UIC）, Qitian Wu（Broad Institute）, Philip S. Yu（UIC，通讯）；ICLR 2025；本地 PDF 为 camera-ready 排版，每页页眉 "Published as a conference paper at ICLR 2025"，首页带 arXiv:2405.20690v2 (2025-05-24) 水印，会议著录已在 PDF 内核实）。本条目为中断会话收尾补记：前次运行已完成页面创建与内容页修改，index/log 条目由本次补齐，全部数字经 raw PDF 全文复核一致。机制要点：把 x^obs/x^mis 当观测/隐变量做 EM 交替（Sec. 3.2）——M 步固定缺失值训练 VE-SDE 简化版扩散（线性噪声 σ(t)=t，附录 C）拟合完整数据联合密度，Remark 2（引 Song et al. 2021a Corollary 1）论证 score matching 损失为负对数似然上界、故近似 MLE（Sec. 4.1）；E 步 RePaint 式混合采样——观测维前向加噪、缺失维反向去噪、按掩码合并（Eq. 5-7，引 Lugmayr et al. 2022），Theorem 1 证明 Δt→0 时样本精确来自 p_θ(x|x^obs)（附录 B.1），N 次采样取均值为 EAP 估计（Sec. 4.2）；实现为 one-hot 编码 + 按列标准化 + 缺失项列均值初始化，五层 MLP 去噪器（附录 D.4）。作者报告：9 个表格数据集（California/Letter/Gesture/Magic/Bean/Adult/Default/Shoppers/News）MCAR 30% in-sample 相对最强基线平均提升 6.94% MAE / 4.78% RMSE（图 2 题注）；离散列 Accuracy 均值 62.82 排名 1/19，判别式 Remasker 62.06 居次（表 1）；out-of-sample 题注提升 13.37% MAE / 4.43% RMSE、表中 Average 行 13.09%/4.60%（题注与表内不一致，分别记录，表 6）；训练时间与 SOTA 同量级、对应性能提升 8%-25%（表 2）；EM 换用 MIWAE/HIWAE/VAEM/HH-VAEM 均改进但不及 DiffPuter（表 3）；k=1（纯扩散无迭代）仅次优、4-5 次 EM 迭代收敛（图 3），N≥10 稳定（图 4），M=50→20 省约 25% 训练时间降约 3% 性能（图 5），99% 缺失率下趋向均值插补下界（图 6）。论文内部计数不一致已如实记录：摘要 "ten datasets" vs 第 1 节 "nine" vs 附录 D.2 "ten"（表 5 实列 9 个）；基线 16（Sec. 5.1）/17（图 2 题注）/19（表 1 题注，含 Mean/Median/MF 与 KNN 统计基线）。矛盾处理：无冲突——[[csdi]] 的「首个条件扩散多元时序插补」与本文「首个扩散+EM 组合」（均论文自述）范围不同；[[prdim]]（EM+扩散后续，hard EM+模式识别器处理 MNAR）以「vs DiffPuter」对照并互链，PRDIM 将 DiffPuter 刻画为 soft EM 属转引口径。范围澄清：DiffPuter 为表格数据插补，未评测时空/时序数据，其图基线 IGRM（Zhong et al., AAAI 2023，迭代图重建）与 [[grin]]（ICLR 2022）是不同工作，未混淆。loft.md 处理：任务前提称 LOFT 以 DiffPuter 为扩散插补基线，但 [[loft]]/[[source-loft]] 记录的 11 个基线无 DiffPuter 且 raw/ 无 LOFT 原文 PDF，按「论文来源受限时保留可核实内容、禁止猜测」原则未改 loft.md，留待 LOFT 原文入库核实。顺手修复：[[em-diffusion-interleaving]] 数学环境内 `\*` 转义改为 `^*`（对齐全 wiki 惯例，避免 MathJax 渲染风险）。
创建的页面：[[source-diffputer]], [[diffputer]], [[em-diffusion-interleaving]]
更新的页面：[[csdi]], [[prdim]], [[pattern-recognizer-guidance]], [[missing-not-at-random]], [[index]], [[log]]
ingest 报告：ingest-reports/2026-08-29-diffputer.md

## [2026-08-29] ingest | RDPI: A Refine Diffusion Probability Generation Method for Spatiotemporal Data Imputation (arXiv:2412.12642, AAAI 2025 著录)
RDPI（Zijin Liu, Xiang Zhao, You Song（通讯）；北京航空航天大学；本地 PDF 为 arXiv v1（2024-12-17，letter 双栏 AAAI 模板排版），首页含 AAAI 2025 版权声明（Copyright © 2025, AAAI）但无会议论文集页眉——AAAI 2025 会议著录来自用户、与版权声明一致，未在 PDF 内以 proceedings 形式核实）。本条目为中断会话收尾补记：前次运行已留下 rdpi.md/source-rdpi.md/forward-process-conditioning.md 三个未审查页面与 grin/pristi/csdi 的部分修改，本次以 raw PDF 全文（pdftotext 及 -layout 重抽 Table 1-6 与第 1 页版式）逐数字逐论断核对后收尾。机制要点：两阶段框架——初始阶段确定性插补模型（实验用 GRIN）生成粗插值，精炼阶段以残差 z_0^m = f_θ(x_0^c) − x_0^m（初值减真值，Algorithm 1 第 4 行）为扩散目标训练条件扩散模型，采样以初值减预测残差得最终插补（Algorithm 2 第 8 行），L_joint = L_simple + λL_init 联合训练（Eq 14）；把观测值 z_0^c 写入前向转移（Eq 3，均值 √(1−β_t)(z_{t-1}^m + z_0^c)），据此推导含前向条件的 ELBO（Eq 6，推导在附录）与 ε-预测目标（Eq 11-13，原文网络实参中 z_0^c 出现两次）；DDIM 式加速但保留全部随机项（论文表述：无随机版本会损害插补质量）。作者报告：Table 3/4 中 RDPI 的 MAE/MSE 在四数据集全部模式最优（AQI36 In-sample MAE 7.98±0.24 vs MIDM 9.41/CSDI 9.60；作者称 In-sample MSE 相对最近基线 AQI36 降超 34%、AQI 降超 50%），MRE 例外（AQI In-sample MIDM 16.87 优于 RDPI 17.17，作者归因概率采样对残差的平滑）；Table 5 消融六变体 MAE 均劣于完整 RDPI，−f_θ 变体（目标反向）显著退化；Table 6 Kriging 节点 14/31 相对 GRIN MAE 降 31%/26%；Table 2 超参数（交通 50 步/加速 10/λ=0.2，空气质量 100 步/加速 40/λ=0.5）。论文内部不一致分立记录：正文数据集段落 PEMS-BAY/METR-LA 节点数（207/325）与 Table 1 互换且称 "three datasets" 而表列四个；predicting xθ 变体 AQI36 MSE 153.66 低于完整 RDPI 238.25，与正文 "x 预测不是最优选择" 总结不完全一致；摘要 "significantly reduces sampling computational costs" 无正文耗时数据支撑。口径处理：Out-of-sample 空单元格（MIDM 在 AQI36/AQI OOS 三项均 "-"，CSDI 在 AQI36 OOS 的 MRE 与 AQI OOS 整行 "-"）下的"最优"限定在已报告基线内；基线不含 PriSTI 而协议沿用 GRIN 与 PriSTI（Settings 节自述），pristi 页加注两套数字不可混用；无跨源矛盾，未触发矛盾解决策略。半成品处置：三页面数字全对保留，口径修正 5 处（缩写展开出处、AAAI 著录核实口径、Eq 16 输入描述、预训练动机、stochastic refinement 对照归因）；two-stage-imputation 补"框架级 vs 网络级"辨析使 rdpi/forward-process-conditioning 的既有引用落地。loft.md 处理：grep 证实 loft.md/source-loft.md 及全 wiki 均无 RDPI 提及，不存在 LOFT 复现数字与 RDPI 原文数字混写风险，未修改。
创建的页面：[[rdpi]], [[forward-process-conditioning]], [[source-rdpi]]
更新的页面：[[grin]], [[pristi]], [[csdi]], [[two-stage-imputation]], [[index]], [[log]]
ingest 报告：ingest-reports/2026-08-29-rdpi.md

## [2026-08-29] lint-fix | Improved Mean Flows ingest 审查修复（严重 2 项 + 警告 2 项 + 信息 4 项）
对照 raw/geng-improved-meanflows-arxiv-2025.pdf（v2）全文逐条核对 [[improved-meanflows]]、[[source-improved-meanflows]] 及 8 个被修改页面的数字与论断后的修复。严重 1：[[improved-meanflows]] "$\Omega$ 条件的 1.11 增益（5.52→4.57）"数字配对错误——iMF 论文 Tab. 1(b) 的 "improves the FID, by 1.11 to 4.57" 中 1.11 = 5.68−4.57（基线为 Tab. 1(a) 最佳行），5.52−4.57 = 0.95，已改为 5.68→4.57 并注明基线。严重 2：[[improved-meanflows]] 三处"原 MF Eq. N"实为 iMF 论文编号冒充原 MF 论文编号——原 MF 论文（raw/geng-meanflow-one-step-generative-arxiv-2025.pdf 核实）中 MeanFlow Identity 为 Eq. 6（非 Eq. 4）、JVP 全导数展开为 Eq. 7–8（非 Eq. 5）、条件速度目标 $u_{tgt}$ 为 Eq. 11（非 Eq. 6），且与 [[meanflow]] 页已核实的"原文 Eq. 8"记法冲突；已分别改为"iMF 论文 Eq. 6，对应原 MF 论文 Eq. 11""原 MF 论文 Eq. 6，iMF 论文 Eq. 4""原 MF 论文 Eq. 8"，原 MF Eq. 13（vcfg）两文编号恰好一致、保留并统一为"原 MF 论文 Eq. 13"。警告 1：[[improved-meanflows]] 与 [[meanflow]] "论文证明原 u-loss 目标完全等价于…"改为"论文说明…（原文 "It is easy to show"）"——论文正文写 "It is easy to show that the reformulation in (9)(10) is fully equivalent to the original MF objective in (6)(7)"，未附证明步骤。警告 2：[[improved-meanflows]] α-Flow 对照节"课程调度 + EMA/目标网络"改为"课程调度 + stop-gradient 目标网络 $\theta^-$，消融后不使用 EMA"，与 [[alphaflow]] 页记录一致（α-Flow 消融后取 $\tilde v_{s,t}=v_t$ 且不使用 EMA）。信息 4：[[improved-meanflows]] 引文对齐为 [[meanflow]] 页所录"实践中带来更稳定训练"；"不是合法形式"补 fully（原文 "not a fully legitimate prediction function"）；"SD-VAE 潜空间"改为论文原文口径"预训练 VAE tokenizer 潜空间（论文引文为 LDM 的 VAE）"（论文未用 SD-VAE 一词）；[[source-improved-meanflows]] SwiGLU/RMSnorm/RoPE 的章节号 Sec. 4.3 更正为 Sec. 5.1（沿用 LightningDiT）。核对结论：[[improved-meanflows]]/[[source-improved-meanflows]] 全部数字（Tab. 1a–c/2/3/4、Fig. 3/4/6、Eq. 4–16、附录 A）与 raw PDF 一致，未发现编造数字；两挑战论证、ω/Ω 条件化（幂律采样 [1.0, 8.0]、β=1 或 2、$t_{min}\sim U[0,0.5]$）、in-context 133M→89M、消融链 32.69→29.42/5.97→5.68→5.52→4.57→4.09→3.82→3.39、iMF-XL/2 1.72（IS 282.0）/2-NFE 1.54、Tab. 3 对照数字（iCT 34.24、Shortcut 10.60、TiM 3.26、α-Flow 2.58/1.95、蒸馏 π-Flow 2.85/DMF 2.16/FACM 1.76）均逐项核对通过；α-Flow 2-NFE 口径差异（iMF Tab. 3 转引 1.95 vs α-Flow 原文常规 2.15）双源分别归因无误；"本课程层面"标注使用正确；venue 处理正确（PDF 无 venue 信息，未写会议接收）；[^src-improved-meanflows]/[^src-alphaflow] 引用无错配，source_count（improved-meanflows 2、各修改页 +1 均与实际引用一致）、last_updated 2026-08-29、wikilink 目标检查通过；index/log 条目与实际文件改动一致；source-summary 正文约 340 中文字符在 300–500 区间。未动 DiffPuter/RDPI 相关文件与条目。
更新的页面：[[improved-meanflows]], [[source-improved-meanflows]], [[meanflow]], [[log]]

## [2026-08-29] lint-fix | DiffPuter ingest 审查修复（严重 2 项 + 警告 4 项 + 信息 4 项）
对照 raw/zhang-diffputer-iclr-2025.pdf 全文（pdftotext 及 -layout 重抽表 1/表 3）逐数字逐论断复核 [[diffputer]]、[[source-diffputer]]、[[em-diffusion-interleaving]] 与 4 个修改页：核心机制（Remark 2 引 Song et al. 2021a Corollary 1、Theorem 1 Δt→0、式 5-7 混合采样、VE-SDE 简化版 σ(t)=t、五层 MLP）、图 2 题注 6.94%/4.78%、表 1（DiffPuter 62.82 第 1 / Remasker 62.06 第 2、题注 "19 imputation methods"）、表 2（DiffPuter 1927.2s/2142.9s，HyperImpute 1277.3/1806.9、Remasker 1320.1/1902.4、IGRM 1267.5/3865.1，8%-25%）、表 6 题注 13.37%/4.43% vs 表内 Average 13.09%/4.60%、图 3-6 消融（4-5 次迭代收敛、N≥10、M=50→20 省约 25% 训练时间降约 3% 性能）、表 9 MNAR Adult（ReMasker 47.66 vs DiffPuter 48.59）均与 PDF 一致，未发现编造数字；「首个扩散+EM」为第 2 节论文自述且范围限定正确；[[em-diffusion-interleaving]] 无需改动（`\*`→`^*` 修复完整）。严重 1：[[diffputer]] 表 3 行原写「EM 与 MIWAE/HIWAE/VAEM/HH-VAEM 组合均较单模型有改进」——无归因断言且与表 3 矛盾，改为分立归因（论文正文 "leads to performance improvements" vs 表 3 中 EM+HIWAE 在 Default/Shoppers/News 三列劣于 HIWAE 单模型，如 Default 0.4314 vs 0.3989；EM+HH-VAEM 的 Default/News 列论文本就未报告）。严重 2：[[diffputer]] 图 6 表行写「性能趋向均值插补的下界」而局限条目写「性能以均值初始化为上界」，同页方向相反且未注明出处——统一为「性能接近直接用观测均值插补的水平」，并分立记录论文正文 "performance lower bound" 与图 6 题注 "upper-bounded by ... mean imputation" 两种措辞。警告 1：[[diffputer]] 表 6 行「IGRM 在全部数据集上失败」标注为第 5.2 节正文口径并补表内实况（5 列给出大幅劣化数值、仅 Default 列 OOM，正文与表格口径不一）。警告 2：[[diffputer]] TabCSDI「是 CSDI 条件扩散框架的表格适配版」原标 [^src-diffputer]，但论文原文只说其在表格数据上采用条件扩散模型、学习以未掩码观测条目为条件的被掩码条目分布——改标为 wiki 依名称与机制所作推断，非论文原文表述。警告 3：[[source-diffputer]] 脚注定义原指向 raw 路径、不合 [^src-X]→[[source-X]] 惯例——改为 [[source-diffputer]]（其余 source 页均为自引 wikilink，raw 路径信息保留页首）。警告 4：[[diffputer]] type entity→technique（内容为方法机制页，与 csdi.md 同类；AGENTS.md 中 entity 限人物/组织/产品/地点），index.md 条目由「实体」移入「技术」。信息 1：[[diffputer]] 默认 N=10 出处由「第 4.2 节」改标第 5.3 节与附录 D.4。信息 2：[[diffputer]] 补记论文内部不一致两处（表 1 题注 "five datasets" 实列 4 个；附录 D.2 写 "ten" 且称五个混合特征数据集却列 4 个）。信息 3：[[prdim]]「vs DiffPuter」句 [^src-diffputer] 移至「首个」自述之后、"soft EM" 明确标注为 PRDIM 转引口径。信息 4：[[missing-not-at-random]] 协议出处补 Zhao et al. (2023)（MAR/MNAR 掩码生成沿用该文，附录 D.3）。引用三方一致性（[^src-diffputer]/[^src-prdim] 的使用、定义、目标页）与 source_count 逐页核对无误（diffputer 2、source-diffputer 1、em-diffusion-interleaving 2、csdi 12、prdim 2、pattern-recognizer-guidance 1、missing-not-at-random 2）；wikilink 目标全部存在；venue 表述与 PDF 页眉（Published as a conference paper at ICLR 2025，arXiv:2405.20690v2）一致；index/log 条目与实际文件改动一致；ingest 报告已附审查修复补记（ingest-reports/2026-08-29-diffputer.md）；未动 Improved Mean Flows/RDPI 相关文件与条目。
更新的页面：[[diffputer]], [[source-diffputer]], [[prdim]], [[missing-not-at-random]], [[index]], [[log]]

## [2026-08-29] lint-fix | RDPI ingest 审查修复（警告 3 项 + 信息 5 项）
对照 raw/liu-rdpi-refine-diffusion-imputation-arxiv-2024.pdf 全文（pdftotext 与 -layout 重抽 Table 1-6）独立复核 RDPI ingest：[[rdpi]]、[[source-rdpi]]、[[forward-process-conditioning]] 及 [[grin]]/[[pristi]]/[[csdi]]/[[two-stage-imputation]] 的 RDPI 相关改动中全部数字（Table 1 数据集统计、Table 2 超参数、Table 3/4 主结果与 MRE 例外、Table 5 消融七行、Table 6 节点 14/31 与 31%/52%/31%、26%/39%/26% 降幅、34.1%/52.6% 计算核对）、Eq 3/4/5/16、Algorithm 1/2 行号、两阶段框架与前向条件化推导均与论文一致，未发现编造；补完代理的 5 处口径修正（缩写展开出处、AAAI 著录、Eq 16 输入、预训练动机、stochastic refinement 归因）确认改对；论文内部不一致（正文 207/325 节点数与 Table 1 互换、"three datasets" vs 四行表、predicting xθ AQI36 MSE 153.66 低于 238.25、摘要采样成本主张无耗时数据）均如实分立归因，未抹平。警告 1：[[rdpi]] Out-of-sample 空单元格注记不完整——原注记仅举 MIDM（AQI36/AQI OOS）与 CSDI 的 METR-LA MRE，漏掉 CSDI（主要扩散基线）与 GP-VAE 在 AQI OOS 整行 "-"、GP-VAE/CSDI 在 AQI36 OOS 的 MRE、GP-VAE 在 METR-LA 的 MRE（log/ingest 报告原记录完整，页面与之不同步），已按 -layout 表格逐格补全。警告 2：[[rdpi]] "PriSTI 使用相同数据集与协议"不实且无引用——[[pristi]] 数据集为 PEMS-BAY/METR-LA/AQI36（未含 437 节点的 AQI），改为分源表述（协议沿用出自 RDPI Settings 节 [^src-rdpi]，数据集清单出自 [^src-pristi]），rdpi source_count 1→2（confidence medium 维持）。警告 3：[[two-stage-imputation]] source_count 4 与正文唯一源数 2（[^src-sadi]/[^src-rdpi]）不符——ingest 在错误基数 3 上机械 +1，改 2。信息 1：[[grin]] RDPI 行"相对其运行的 GRIN"改中性"相对 GRIN"（论文未说明 Table 6 的 GRIN 数字为作者自行运行）。信息 2：[[rdpi]] "完全确定性采样会损害插补质量"改"去除随机性的版本可能损害"（原文 "may compromise"）。信息 3：[[rdpi]] "Table 2-6"改"Table 1-6"（数据集统计出自 Table 1）。信息 4：[[csdi]] RDPI 条目补"其中 AQI 的 Out-of-sample 未报告 CSDI"（Table 3 中该格整行为 "-"）。信息 5：[[two-stage-imputation]] 辨析节 [^src-sadi] 锚定到 SADI 行（"前四行均网络内部"系页面综合，SADI 原文不在 raw/ 无法核对其余各行）。引用三方一致性（[^src-rdpi]/[^src-pristi] 等的使用、定义、目标页）与 source_count 逐页核对（rdpi 2、source-rdpi 1、forward-process-conditioning 3、grin 4、pristi 6、csdi 12、two-stage-imputation 2）；wikilink 目标全部存在；[[source-rdpi]] 正文 461 汉字在 300-500 区间；index/log 条目与实际文件改动一致；ingest 报告已附审查补记（ingest-reports/2026-08-29-rdpi.md）；未动 Improved Mean Flows/DiffPuter 相关文件与条目。
更新的页面：[[rdpi]], [[grin]], [[csdi]], [[two-stage-imputation]], [[log]]

## [2026-08-29] ingest | Let's Group: A Plug-and-Play SubGraph Learning Method for Memory-Efficient Spatio-Temporal Graph Modeling (IJCAI-25)
Let's Group/SGL（Wenchao Weng, Hanyu Jiang, Mei Wu, Xiao Han, Haidong Gao, Guojiang Shen, Xiangjie Kong 通讯；浙江工业大学、杭电 ITMO 联合学院；IJCAI-25 官方 proceedings pp. 3471–3479——PDF 每页页眉 + 页码 3471–3479 + pdfinfo Subject "Paper accepted and presented at IJCAI-2025" 已核实为官方 proceedings 排版；用户著录论文集编号 No. 386 未在 PDF 正文与元数据出现；被引来源 FENCE (AAAI-26) 参考文献著录页码与 PDF 一致）。核心机制（以 PDF 为准）：任务为时空图建模/交通预测的 GPU 内存开销降低，与插补无关——SGPM（Sec. 3.3, Fig. 2）以 M 个随机初始化可学习记忆向量为锚点，softmax 相似度 top-K 选节点构成可重叠子图（Eq. 5–7）；各子图共享同一 G() 建 K×K 相关矩阵（Eq. 8–9）；SGFAM（Sec. 3.5, Fig. 3）把同一节点跨子图特征取平均消除重叠冗余（Eq. 10–12）；复杂度 O(N²)→O(NM+MK+K²+N)≈O(N+K²)（Sec. 3.6）。作者报告：PEMS03/04/07/08（Table 1）× 8 个模型行（GMAN、STWave 两种注意力变体、STAEformer、DGCRN、DDGCRN、DGCNet 两种变体，Table 3）SGL 变体性能相当，平均 GPU 内存最高降 56.4%（摘要，未说明平均口径），DDGCRN 在 PEMS08/PEMS07 降 18.2%/60.5%（Sec. 4.1）；消融 SGPM 优于随机/DTW+METIS/聚类表示、平均聚合优于 max/sum（Table 4–5）；K×M≥N 时性能追平原模型（Fig. 4）；T-SNE 证实节点跨子图重叠（Fig. 5）。被引口径差异（引用语境归类，非事实冲突，未触发矛盾解决策略、分立归因）：FENCE Related Work 将本文与 BRITS/GRIN-D 并列归入「判别式时空插补模型」，但本文无插补实验、任务设定为交通预测——已在 [[source-lets-group]]、[[source-fence]]、[[fence]]、[[lets-group]] 分别记录，以本文原文口径为准。无既有页面论断冲突：[[patchstg]]「First to bridge KDTree and Transformer patching」为 PatchSTG 自述且范围不重叠；[[traffic-forecasting]] 的 Linear/Low-rank/Patching 三分类出自 PatchSTG 框架，SGL 以独立小节并列不改原口径。未建子页面：SGPM/SGFAM 为同一流水线两模块，单页承载；LarSTL（Wang et al., IJCAI-24, 受限 GPU 内存时空图建模）无 raw PDF 未建页，仅在 [[lets-group]] 相关工作语境提及；本文正文将 Lee and Ko 2024 的 MoE 工作称 "EXPERT"（参考文献条目为 TESTAM），页面按正文记法标注并括注 [[testam]]。
创建的页面：[[lets-group]], [[source-lets-group]]
更新的页面：[[patchstg]], [[memory-efficient-training]], [[large-scale-spatial-temporal-graph]], [[traffic-forecasting]], [[node-visibility]], [[staeformer]], [[fence]], [[source-fence]], [[index]]
ingest 报告：ingest-reports/2026-08-29-lets-group.md

## [2026-08-29] ingest | Deep Learning for Multivariate Time Series Imputation: A Survey (arXiv:2402.04059v3)
MTSI 综述（Jun Wang, Wenjie Du 共同一作等；PyPOTS Research/HKUST/Oxford/KCL/Huawei Noah's Ark Lab/HKUST-GZ/Squirrel Ai；本地 PDF 为 arXiv v3（2025-05-20 水印），9 页 pdfTeX 排版，PDF 内无 IJCAI 接收标识、"IJCAI" 仅见于参考文献——IJCAI 2025 著录来自用户、未在 PDF 内核实，source 页已如实记录）。综述三大贡献：(1) 双视角分类——按插补不确定性分预测式（确定值重构损失）与生成式（分布采样量化不确定性），按架构分 RNN/CNN/GNN/Attention（预测式）与 VAE/GAN/Diffusion（生成式），大模型（PFM/LLM）单列第三类；Table 1 对 33 个方法标注类别/架构/机制，绝大多数标注 MCAR，仅 supnotMIWAE 标注 MNAR、SADI 标注 MCAR/MAR/MNAR；(2) 工具箱梳理——imputeTS/mice/GluonTS/Sktime/ImputeBench 等，重点介绍 PyPOTS 生态（37 个插补模型）与 TSI-Bench（172 数据集、28 算法、34,804 实验）；(3) 未来方向——MNAR（现有方法多以 MCAR/MAR 运作、MNAR 不可忽略）、下游集成（impute-and-predict 两阶段 vs encode-and-predict 端到端）、可扩展性、面向 MTSI 的 LLM。作者自称首个深度 MTSI 系统综述。本次 ingest 定位为「综述口径」补充：不建综述引用论文的页面，只沉淀综述自身贡献，并为现有插补页面补归类引用。逐页矛盾核对：GRIN（"首个 GNN 填补" vs 综述"首个基于图的循环 MTSI 架构"）、CSDI（"首个条件扩散插补" vs 综述"首个专门为 MTSI 设计的扩散模型"）均互证无冲突；SADI（综述 Table 1 标注 MCAR/MAR/MNAR vs 原文 partial blackout 口径）、ImputeFormer（综述转述缺低秩核心）、TimesNet（综述单任务归类 vs 原文五任务通用）按「两套口径分立 + 归因」处理，未替换原文数字；two-stage-imputation 与综述 "impute and predict" 属不同层级"两阶段"概念（模型内精炼 vs 插补+下游流水线），新增命名辨析章节防混淆。FENCE（AAAI-26）与 LOFT（KDD 2026）论文引用本综述（ingest 著录），两页各补一条分析性定位（综述未收录该二工作，定位为 wiki 依框架外推、非综述原文论断）。未建页：SAITS（综述有明述且 wiki 多页悬链 [[saits]]，但属综述引用论文，留待其原文 ingest，已在报告中记录缺口）；GRU-D/BRITS/SPIN/GP-VAE/SSSD/CSBI/MIDM/FGTI/MTSCI/SPD/MOMENT/Timer/GPT4TS 等同理由；TimeGrad 综述未提及、costi 页面属并行 ingest 代理新建文件均未触碰。
创建的页面：[[source-mts-imputation-survey]], [[mts-imputation-taxonomy]], [[pypots]]
更新的页面：[[csdi]], [[pristi]], [[grin]], [[imputeformer]], [[sadi]], [[nuwats]], [[timesnet]], [[missing-not-at-random]], [[two-stage-imputation]], [[fence]], [[loft]], [[index]]
ingest 报告：ingest-reports/2026-08-29-mts-imputation-survey.md

## [2026-08-29] ingest | CoSTI: Consistency models for (a faster) spatio-temporal imputation (KBS 327 (2025) 114117)
CoSTI（J. Solís-García, B. Vega-Márquez, J.A. Nepomuceno, I.A. Nepomuceno-Chamorro；University of Seville）。版式核实：PDF 为 Elsevier/ScienceDirect 正式期刊排版——页眉 "Knowledge-Based Systems 327 (2025) 114117"、DOI 10.1016/j.knosys.2025.114117、CC BY 开放获取，投稿 2025-03-31 / 录用 2025-07-14 / 在线 2025-07-21；用户著录（KBS 327 正式排版版）与 PDF 一致，文件名中 "arxiv" 为命名残留、非 arXiv 版式。核心内容（以 PDF 为准）：将 Consistency Models 经 Consistency Training 适配到 MTSI——Karras 调度（σ_min=0.002、σ_max=80、ρ=7）+ skip 参数化 + Pseudo-Huber 一致性匹配损失（Sec. 3.2）；MTSI 适配：PriSTI 式条件信息（线性插值、邻接矩阵、掩码）、仅真值位置的损失、dropout 0.2、AdamWScheduleFree、N 从 10 到 200 线性课程、100 采样取中位数（Sec. 4.1）；架构为双分支 U-Net：STFEM 扩展 PriSTI 条件特征提取模块（BiMamba + 空间自注意力 + MPNN），NEM 源自 CSDI 并适配 CM（时间 transformer 换双向 Mamba、保留 transformer 做 cross-attention）（Sec. 4.2）；复杂度分析给出 ~T 理论推理加速（Sec. 4.3）。作者报告：推理时间最多降低 98%（摘要/Sec. 6；Table 3：AQI-36 0.005 h vs TIMBA 0.44 h 等 6 数据集）；精度与扩散基线相当（PhysioNet 2019 上最优 MAE 2.47/MSE 388.31，Pems08 最差并自述归因孤立节点）；Table 6 沿用 GRIN 基准五组设置 MAE/MSE 均低于 GRIN；论文自述两变体处于 Pareto 前沿（Fig. 4）；消融条件头退化最重（Table 10）；训练时间无一致优势（Table A.13，如 METR-LA 79.42 h vs CSDI 43.67 h），加速主张限于推理侧。"首个 CM→MTSI" 为论文自述（Sec. 1 无限定、Sec. 6 以 "To the best of our knowledge" 限定）。矛盾与口径处理：LOFT（KDD 2026）定位表述"一致性路线在时空插补中未被探索"（论文表述）与 CoSTI（2025-07 刊出）存在张力——按矛盾策略在 [[loft]] 定位节以 [!warning] callout 并列呈现两种论断，status 保持 active（wiki 原句为带归因转述本身无误）；raw/ 无 LOFT PDF，其参考文献是否含 CoSTI 未在 PDF 内核实，缺口记录于 ingest 报告。CoSTI 论文内部不一致两处已在 [[costi]] 分立归因：Sec. 5.4.1 称 AQI-36 上 CoSTI 用 TIMBA 时间 0.91%，按 Table 3 直接相除为 1.14%（0.005/0.44）；Table 3 与 Table A.13 的 PriSTI PhysioNet 推理时间 15.86 vs 15.87 h。三套 CoSTI 相关数字口径分立不混用：CoSTI 原文 Table 3（RTX A5000）、GiFlow Table 7 复测（A100）、FENCE 相关工作节的定性引用（另在 [[giflow]] 补口径注记、[[fence]] 补 mention）。未建子页面：STFEM/NEM 均在 [[costi]] 单页承载（NEM 非本文原创，源自 CSDI）；diffputer/consistency-fm/meanflow/shortcut-models 判断为无直接关联不改动。本次与 lets-group、mts-imputation-survey 两个 ingest 并行：csdi/pristi/grin/fence/loft 的他人改动均以重读后合入方式处理，未覆盖、未触碰其文件。
创建的页面：[[costi]], [[source-costi]]
更新的页面：[[consistency-models]], [[csdi]], [[pristi]], [[grin]], [[giflow]], [[fence]], [[loft]], [[rdpi]], [[index]]
ingest 报告：ingest-reports/2026-08-29-costi.md

## [2026-08-29] lint-fix | Let's Group ingest 审查修复（严重 1 项 + 信息 2 项）
对照 raw/weng-lets-group-ijcai-2025.pdf 全文（pdftotext 与 -layout 双版本）独立复核 Let's Group ingest：[[lets-group]]、[[source-lets-group]] 及 [[patchstg]]/[[memory-efficient-training]]/[[large-scale-spatial-temporal-graph]]/[[traffic-forecasting]]/[[node-visibility]]/[[staeformer]]/[[fence]]/[[source-fence]] 的 Let's Group 相关改动中全部数字（Table 1 数据集统计、Table 2 的 M/K 设置、Table 3 的 15 行 MAE/RMSE/MAPE/GPU cost/train/inference、Table 4–5 消融逐格、56.4%/18.2%/60.5%、GMAN PEMS07 16.22→4.71 GB 与 166.77→80.48 s/epoch、DGCRN PEMS03 106.95→125.32 s/epoch、STAEformer PEMS07 GPU 22.11→9.34 GB）、Eq. 5–12、复杂度推导 O(N²)→O(NM+MK+K²+N)→O(N+K²)、Fig. 4–5 描述、EXPERT（论文正文记法；Lee and Ko 2024 参考文献条目实为 TESTAM）注记均与论文一致。FENCE 引用口径核实：raw/fence PDF Related Work（Spatial-Temporal Imputation 段）作 "Discriminative models (Cao et al. 2018; Che et al. 2018; Weng et al. 2025)"，参考文献 Cao 2018 = BRITS、Che 2018 = GRU-D 论文（Scientific reports 8(1):6085），Weng et al. 2025 著录 IJCAI-25, 3471–3479 与本 PDF 一致；四处（[[source-lets-group]]/[[source-fence]]/[[fence]]/[[lets-group]]）均以本文原文口径为准、归类写作 FENCE 的语境。前次审查补记的 6 处修复确认均已落盘。本次修复 3 处：
1.（严重）Table 3 STAEformer 行数据集错标——PEMS07 的 STAEformer MAE 实为 19.22→19.16，18.25→18.29 是 PEMS04 的数字，原稿把它与 PEMS07 GPU cost 22.11→9.34 GB 并列且未标数据集（[[staeformer]] 原文明确写作 "PEMS07 MAE 18.25→18.29"）；[[lets-group]]、[[staeformer]]、ingest 报告修改节三处同步更正（[[staeformer]] 补 PEMS04 数字并保留数据集标签），ingest 报告审查补记增补第 7 条。
2.（信息）[[source-lets-group]]「性能追平原模型」改「性能与原模型相当」（原文 "matches that of DDGCRN"；避免体育化表达）。
3.（信息）[[source-lets-group]] 局限节「串行 RNN 型 backbone 无并行加速收益」改论文原口径「不产生并行加速，其 SGL 变体运行效率与原型相当、大节点规模时更优」（Sec. 4.1）。
另核：log 的 ingest 条目中「BRITS/GRIN-D」系笔误（应为 GRU-D），按 append-only 不回改，以 ingest-reports/2026-08-29-lets-group.md 审查补记第 1 条与本条为准；[[source-lets-group]] 正文 307 汉字在 300–500 区间（本次修正后仍在区间内）；引用三方一致性（使用/定义/目标页）与 source_count 逐页核对（lets-group 4、source-lets-group 2、patchstg 3、memory-efficient-training 2、large-scale-spatial-temporal-graph 6、traffic-forecasting 51、node-visibility 2、staeformer 3、fence 5、source-fence 2）；wikilink 目标全部存在（含单向 [[testam]]、[[std-mae]]）；index 的 [[lets-group]]/[[source-lets-group]] 条目摘要与页面一致；未触碰 CoSTI/MTS 综述的文件与其 index/log 条目。
更新的页面：[[lets-group]], [[source-lets-group]], [[staeformer]], [[log]]

## [2026-08-29] lint-fix | CoSTI ingest 审查修复（严重 1 项 + 警告 3 项 + 信息 2 项）
对照 raw/solis-garcia-costi-arxiv-2025.pdf 全文（pdftotext 与 -layout 重抽 Table 2–12、Table A.13）独立复核 CoSTI ingest：[[costi]]、[[source-costi]] 及 [[consistency-models]]/[[csdi]]/[[pristi]]/[[grin]]/[[giflow]]/[[fence]]/[[loft]]/[[rdpi]] 的 CoSTI 相关改动中，Karras 调度（σ_min=0.002、σ_max=80、ρ=7）+ skip 参数化（式 3/4）+ Pseudo-Huber（c=0.00054d）+ 线性课程 N=10→200 + 100 采样取中位数、Table 3–12 与 Table A.13 全部数字（Table 3 六行推理时间、Table 4 PhysioNet CoSTI 2.47/388.31 最优、Pems08 11.09 最差与 Table 1 的 81 个孤立节点、Table 6 五组设置均低于 GRIN、Tables 7/8 敏感性 90% MAE 2.44、Table 9 节点 31 占优、Table 10/11/12 消融各行、A.13 训练时间逐格）、论文自述"首个 CM→MTSI"归因（Sec. 1/Sec. 6）、Sec. 5.2 转引口径（CSDI/PriSTI/TIMBA 数字 sourced from TIMBA 论文、PhysioNet 除外——转引有 PDF 依据）、论文内部不一致两处（Sec. 5.4.1 的 0.91% vs Table 3 相除 1.14%；Table 3 vs A.13 的 15.86/15.87 h）、三套数字口径分立、训练时间无一致优势与 98% 限于推理侧的客观边界、[[loft]] 口径张力 callout 的并列呈现均核对无误、未发现编造。FENCE 相关工作节提及（"employs consistency training to reduce inference times"，与 CSBI/MTSCI/DSDI 并列）与 GiFlow Table 7（"The inference time on test set"，CoSTI 行 0.37/8.41/3.63 min、A100 80GB）已分别对 raw/fence 与 raw/giflow 原文核实。本次修复 6 处：
1.（严重）[[costi]] Table 2 口径数字错误——2 步采样第二噪声级 METR-LA point 误写 0.621（该值为 METR-LA block/ETTh-1/Pems08 的 σi2），按 Table 2 改 0.821。
2.（警告）[[costi]]/[[source-costi]] 符号混用——论文区分 𝒳t（线性插补）与 X̃t（含缺失数据），"条件信息"参数化与 STFEM 条件流两处用 $\tilde X_t$ 指线性插补、与同页"合成缺失后的 $\tilde X_t$"自相矛盾，统一改论文记号 $\mathcal{X}_t$。
3.（警告）[[costi]] Table 10/11 数据集归因原写作实（"METR-LA point"），实为按 CoSTI 行数字与主结果相同的推断（论文表题未注明数据集、Table 10 表题写 "across datasets"），改标明推断依据。
4.（警告）[[source-costi]] 正文 298 汉字低于 300-500 要求，补 GRIN 基准五组对比与 Table 4/5 转引口径（均 PDF 已核实），现 327 汉字。
5.（信息）[[costi]] "与一致性路线其他成员相比"句中 Consistency-FM/LOFT 论断无引注，补 [^src-yang-consistency-fm-arxiv24][^src-loft]（页底补两条脚注定义），"无引用关系"补 CoSTI 参考文献核对依据，source_count 3→5。
6.（信息）[[costi]] Table 6 方法表述"15 个非扩散或判别式"改"15 个非扩散方法"（V-RIN/GP-VAE/rGAIN 属论文分类中的生成式）；训练时间"仅 PEMS-BAY 等少数设置略低"精确化为"仅 PEMS-BAY 上低于全部三个基线（108.75 vs CSDI 114.67、PriSTI 118.33、TIMBA 196.42），其余设置均不低于 CSDI"（A.13 逐格核对）。
另核：引用三方一致性（使用/定义/目标页）与 source_count 逐页核对（costi 5、source-costi 1、consistency-models 6、csdi 14、pristi 8、grin 6、giflow 2、fence 5、loft 3、rdpi 2）均一致；wikilink 目标全部存在；index/log 条目与实际改动一致；审查补记已附 ingest 报告（ingest-reports/2026-08-29-costi.md）；未动 Let's Group/MTS 综述相关文件与其 index/log 条目，未改 raw/。
更新的页面：[[costi]], [[source-costi]], [[log]]

## [2026-08-29] lint-fix | MTS 插补综述 ingest 审查修复（严重 2 项 + 警告 2 项 + 信息 2 项）
对照 raw/wang-mts-imputation-survey-arxiv-2024.pdf 全文（pdftotext，Table 1 逐行对位）独立复核 MTSI 综述 ingest 的 4 个新建文件（[[source-mts-imputation-survey]]、[[mts-imputation-taxonomy]]、[[pypots]]、ingest-reports/2026-08-29-mts-imputation-survey.md）与 14 个修改页面的综述相关改动。核实无误的部分：双视角分类框架、Table 1 确为 33 个方法（12 预测式/16 生成式/5 大模型）且仅 supnotMIWAE 标 MNAR、SADI 标 MCAR/MAR/MNAR；PyPOTS 37 个插补模型、TSI-Bench 172 数据集/28 算法/34,804 实验均出自综述 Sec.6 原文（引用挂接无误）；GRIN"首个基于图的循环 MTSI 架构"、CSDI 双 Transformer 二次复杂度、PriSTI 时空条件机制（架构标注 Diffusion+Attention+GNN+CNN）、ImputeFormer 转述缺低秩核心、SADI 病患间相似性、NuwaTS §5.1 PFM 归类、TimesNet FFT→2D、"impute and predict"原文措辞等转述逐条与 PDF 一致且"综述认为/综述 Table 1 标注"归因口径齐全；IJCAI 2025 著录不确定性表述保持；9 页/pdfTeX/2025-05-21 与 pdfinfo 一致。修复：严重 1——[[source-mts-imputation-survey]] "综述第三项贡献是工具箱梳理"与 PDF 贡献列表不符（工具箱为第 2 项），改"第二项贡献"；同页 "impute-then-predict" 改综述原文 "impute and predict"。严重 2——[[loft]]/[[mts-imputation-taxonomy]] 原称"LOFT 论文引用了该综述（据本仓库 ingest 著录）"，仓库内不可溯源（raw/ 无 LOFT PDF、[[source-loft]] 未记录其参考文献），改标"未在仓库内核实"。警告 1——[[fence]] "FENCE 论文引用了该综述"属实但挂 [^src-mts-imputation-survey] 属引用错配，经 raw/fence-...aaai26.pdf 参考文献核实（含 Wang et al. 2024, arXiv:2402.04059）后改挂 [^src-fence]。警告 2——[[source-mts-imputation-survey]] 599 汉字超 300-500 区间，压缩至 499（著录备注、Table 1 归类、pypots 数字、两套口径警示均保留）。信息 1——ingest 报告声称与 [[giflow]] 双向互链但 giflow.md 实未被本 ingest 修改，已在 giflow 相关页面补指向 [[mts-imputation-taxonomy]] 的结构性链接（未动并行代理改动）。信息 2——报告的 source_count 记录为自身增量口径，已附并行合并终值备忘（csdi 14、grin 6、pristi 8、loft 3、fence 5、taxonomy 因补 [^src-fence] 由 1→2 等），审查补记已附 ingest 报告。另核：15 个相关页面脚注使用/定义/目标页三方一致且 source_count 与正文唯一源数全部相符；wikilink 目标全部存在（[[saits]] 悬链系 [[sadi]]/[[two-stage-imputation]] 既有内容、非本 ingest 新增，未处理）；未动 CoSTI/Let's Group 相关文件与其 index/log 条目，未改 raw/。
更新的页面：[[source-mts-imputation-survey]], [[mts-imputation-taxonomy]], [[fence]], [[loft]], [[giflow]], [[log]]

## [2026-08-29] ingest | MTSCI: A Conditional Diffusion Model for Multivariate Time Series Consistent Imputation (CIKM 2024)
raw/zhou-mtsci-arxiv-2024.pdf（arXiv:2408.05740v1 水印 + ACM CIKM'24 会议排版：页眉 "CIKM '24, October 21–25, 2024, Boise, ID, USA"、ACM 版权块、ISBN 979-8-4007-0436-9/24/10、DOI 10.1145/3627673.3679532——CIKM 2024 著录在 PDF 内核实成立）。作者 Jianping Zhou、Junhao Li、Guanjie Zheng（通讯）、Xinbing Wang（上海交通大学）与 Chenghu Zhou（中国科学院）。核心贡献：提出插补一致性（imputation consistency）并分为 intra/inter 两类，以条件扩散实现——complementary mask 互补双视图 + InfoNCE 式 intra contrastive loss（插补值与观测值互相重构）+ mixup 机制融合相邻窗口条件（推理期退化为单窗口条件，Sec. 4.3.2）；vanilla + inverted transformer 双块编码器（作者称受 iTransformer 启发，式 18）；作者报告 ε-预测优于 x0-预测（Table 4）。名称辨析："MT" = Multivariate Time Series，任务是单一多元时序插补、非 multi-task（Sec. 3.1 Problem 1）。实验（作者报告口径）：ETT/Weather/METR-LA、13 基线、point（20%）/block 缺失、MAE/RMSE/MAPE、5 次运行平均；Table 2/3 九组设置数值均最低、平均提升 17.88% MAE/15.09% RMSE/13.64% MAPE；CRPS 六组低于 CSDI（Table 5）；Table 6 缺失率 10–70%（列序经 -layout 复核为 MTSCI/CSDI/CSBI）；Table 7 跨缺失模式并非全指标占优（ETT Block→Point 上 CSDI 三项更低、ETT Point→Block 上 CSBI MAE/MAPE 略低、METR-LA Point→Block 上 CSDI RMSE 略低；论文表述 "relatively better performance"）——均如实分立、未替论文选更好看的数字。数字口径警示：LOFT/FENCE/PRDIM 表中 MTSCI 数字为各自复现/适配口径且任务设置不同，与 MTSCI 原文 Table 2/3 数字分立，已在 [[loft]]（callout）、[[prdim]]、[[mtsci]] 注明。矛盾核对：无源间矛盾，未触发矛盾解决策略（无页面 status 变更）；未建 MTSCI 引用的基线页面（留待其原文 ingest）；未动其他并行论文（lcr/fgti 等）的文件，未改 raw/。
创建的页面：[[mtsci]], [[source-mtsci]], [[imputation-consistency]]
更新的页面：[[csdi]], [[pristi]], [[loft]], [[fence]], [[prdim]], [[mts-imputation-taxonomy]], [[self-supervised-imputation-training]], [[costi]], [[contrastive-learning]], [[index]]
ingest 报告：ingest-reports/2026-08-29-mtsci.md

## [2026-08-29] ingest | LCR: Laplacian Convolutional Representation for Traffic Time Series Imputation (arXiv:2212.01529v3)
raw/chen-laplacian-convolutional-representation-arxiv-2022.pdf。版本核实：arXiv v3 水印 2024-06-24 [cs.LG]；IEEE 期刊双栏排版（Index Terms、作者简介、"Senior Member, IEEE" 齐全），但 PDF 内无 "IEEE Transactions on Knowledge and Data Engineering" 字样或接收信息——TKDE 2024 著录来自用户、未在 PDF 内核实，[[source-lcr]] 如实记录。作者 Xinyu Chen、Zhanhong Cheng、HanQin Cai、Nicolas Saunier（通讯）、Lijun Sun（Polytechnique Montreal/McGill/UCF）。核心内容（以 PDF 为准）：面向交通时空插补的非深度凸优化方法——全局趋势用 circulant matrix nuclear norm（Lemma 1：‖C(x)‖*=‖F(x)‖₁，FFT 可算），局部趋势用论文新提出的 Laplacian kernelized temporal regularization（Definition 1：度 2τ 无向 circulant 图 Laplacian 第一列；式 5 circular convolution 形式；式 8 Parseval 频域等价；Remark 2：QV 正则为其有向度 2 特例），两块 ADMM 求解，x-子问题化为频域复空间 ℓ1 最小化 + shrinkage 闭式解（Lemma 2），每次迭代 O(T log T)；多元扩展 LCR-2D（circulant tensor nuclear norm + 可分离核 K=ℓsℓᵀ，二维 FFT，Algorithm 2）；circulant 首尾相连假设以翻转操作补救（Remark 1、Fig. 7），日周期强的数据可省略（第 5、6.2 节）。实验（作者报告口径）：Portland 速度 95% 缺失 MAPE 2.13% vs CircNNM 2.47%/ConvNNM 2.33%/ConvNNM+ 2.30%（Fig. 5）、体积 19.59% vs 33.18%（Fig. 6）；HighD（142×595×3）/CitySim（126×442×3）速度场重建 Table 1 全部最优；PeMS-4W（11,160 传感器×2018 前 4 周、11160×8064、约 9000 万观测）Table 2 中 LCR-2D/LCR_N/LCR 优于 CircNNM/LRMC/HaLRTC/LRTC-TNN/NoTMF（90% 缺失 LCR-2D 3.19/3.05 vs CircNNM 5.34/3.96）。"首个 Laplacian 核时域正则 + circular convolution → FFT" 为论文自述（第 2.2 节），页面内保留归因。矛盾核对：LCR 此前未在现有页面展开讨论（仅 LOFT/FENCE 基线列表提名），无实质矛盾、未触发矛盾解决策略；口径区分已落实——LOFT/FENCE 表格中 LCR 数字为二者复现口径（PEMS 设置），与 LCR 原文 Portland/HighD/CitySim/PeMS 实验设置（MAPE/RMSE）分立，在 [[loft]]、[[fence]] 各加口径 callout；MTSI 综述未收录 LCR（综述范围为深度学习方法，raw PDF 全文检索未见 LCR/Laplacian/circulant 条目），已在 [[mts-imputation-taxonomy]] 注明。grin/csdi/pristi/imputeformer 页面判断不添加反向链接（与 LCR 仅弱关联，图谱连通经 [[lcr]] 相关页面节的单向链接达成）。本次与 mtsci 等并行 ingest 共存：loft/fence/taxonomy 中他人的 MTSCI 改动均以重读后合入方式处理，未覆盖、未触碰其文件与其 index/log 条目，未改 raw/。
创建的页面：[[lcr]], [[laplacian-kernel-temporal-regularization]], [[source-lcr]]
更新的页面：[[loft]], [[fence]], [[low-rank-prior-estimation]], [[mts-imputation-taxonomy]], [[index]]
ingest 报告：ingest-reports/2026-08-29-lcr.md

## [2026-08-29] ingest | Frequency-aware Generative Models for Multivariate Time Series Imputation (FGTI, NeurIPS 2024)
FGTI（Xinyu Yang, Yu Sun, Xiaojie Yuan；南开大学 + Xinyang Chen；哈工大深圳）。版式核实：每页页脚 "38th Conference on Neural Information Processing Systems (NeurIPS 2024)" + 文末 NeurIPS Paper Checklist，为官方 proceedings 排版，用户著录在 PDF 内核实成立。核心机制（以 PDF 为准）：插补误差主要来自 STL 分解的残差项（Figure 1 调查，pre-decomposed KDD 10% 缺失），残差项与高频分量相关 + 深度网络高频泛化差（论文引 Rahaman 2019 spectral bias / Tancik 2020 Fourier features）→ 条件 C = 时域观测 X_C + high-frequency filter（逐属性插值后 FFT、保留截止频率以上分量，默认 F=0.3）+ dominant-frequency filter（幅值 top-κ，默认 κ=10）；两组条件经 Transformer 编码后由 time-frequency（式 8）与 attribute-frequency（式 10）两个 cross-attention 模块融合，两模块 Q/K 均来自频域表示 C_F、V 来自时域隐表示（与 PriSTI 先验引导注意力同构，wiki 层面对照）；DDPM 前向 + 条件反向（式 14）、ε 预测（式 15），命题 3.1：加入频域条件严格降低反向过程条件熵（附录 A.1 链式法则证明）。作者报告：KDD/Guangzhou/PhysioNet、15 基线、MCAR 10-40%、5 次平均下 RMSE/MAE 全部最优（Table 1，如 KDD 10% 0.406/0.149 vs CSDI 0.459/0.177、PriSTI 0.472/0.169；Guangzhou 10% MAE 与 PriSTI 并列 0.170 已如实记录）；CRPS 同向（Table 5，KDD 10% 0.158）；消融四变体均退化、PhysioNet 去 high-frequency filter 退化最大（Table 2）；分项案例研究示趋势项受高频条件干扰、残差项主对应高频条件（Table 7，完整 FGTI 非单项最优已注明口径差异）；下游空气质量预测（AdaBoost/PM2.5）与死亡率预测（MLP/AUC）最佳（Figure 6）；资源消耗与其他扩散方法同量级、略高于 CSDI（Figure 5，论文自述局限即此，NeurIPS checklist 第 2 问）。口径注记：GRIN/PriSTI 用单位阵邻接矩阵（Sec 4.1.3）；对比实验忽略真实缺失、应用研究保留（Sec 4.1.1）；附录图 7 绘有 MoE 模块但正文未说明（如实记录，不以图推正文）。矛盾核对：无源间事实矛盾、未触发矛盾解决策略。三类口径分立归因：LOFT 复现口径 vs FGTI 原文口径（[[loft]] 数字口径 callout 补 FGTI 行）；LSCD 所引 "Yang et al. (2024a)" 条件熵理论与本文命题 3.1 结构一致但对应关系未核实（仓库无 LSCD raw PDF，[[lscd]] 考证注记）；LSCD "先插值再 FFT 失真" 主张与 FGTI 实际做法记为方法口径差异。MTSI 综述 Table 1 已列 FGTI，且 FGTI 参考文献 [48] 即该综述（双向引用，raw PDF 核实），[[mts-imputation-taxonomy]] 补条目。未建子页面：两个 filter 与两个 cross-attention 模块为同一流水线组件，单页承载；diffputer/rdpi/costi/fourier-imputation-loss 判断为无直接关联不改动。并行安全：csdi/pristi/loft/taxonomy 编辑时检测到 MTSCI/LCR 代理改动，均重读后合并追加未覆盖；index/log 最后追加。
创建的页面：[[fgti]], [[source-fgti]]
更新的页面：[[csdi]], [[pristi]], [[grin]], [[loft]], [[mts-imputation-taxonomy]], [[frequency-aware-conditioning]], [[frequency-aware-residual-representation]], [[lscd]], [[frequency-diffusion]], [[index]]
ingest 报告：ingest-reports/2026-08-29-fgti.md

## [2026-08-29] lint-fix | MtSci ingest 审查修复（警告 1 项 + 信息 3 项）
对照 raw/zhou-mtsci-arxiv-2024.pdf（pdftotext 流式 + -layout 双抽取）逐条复核 [[mtsci]]、[[imputation-consistency]]、[[source-mtsci]]、ingest-reports/2026-08-29-mtsci.md 及 11 个修改页面的 MtSci 相关改动。核实无误的部分：Table 2/3/4/5/7 全部数字逐格核对一致（Table 2/3 各 9 列共 18 格 MTSCI 均最低、Table 7 三处非占优点如实分立）；Table 6 列序经 -layout 复核确为 MTSCI/CSDI/CSBI（流式抽取确实打乱，交叉核验：Table 6 point 30% 列 1 与 Table 2 point 20% MTSCI 数值衔接、block 列 3 与 Table 3 CSBI Weather 行衔接）；+17.88%/+15.09%/+13.64% 与 +42.07%/+24.15%/+39.76% 均为论文 Sec. 5.2 自述数字、非 wiki 计算；"MT = Multivariate 非 multi-task" 辨析成立（PDF 全文无 multi-task，forecasting 仅作下游动机与参考文献）；综述 Table 1 收录 MTSCI 经 raw/wang-mts-imputation-survey-arxiv-2024.pdf 核实（Table 1 行 "MTSCI [Zhou et al., 2024] CIKM generative ... Diffusion, Attention MCAR"）；FENCE 仅相关工作提及 MTSCI、无对比数字（FENCE PDF 全文仅相关工作节与参考文献两处）；[[csdi]]/[[pristi]]/[[loft]]/[[fence]]/[[prdim]]/[[mts-imputation-taxonomy]]/[[self-supervised-imputation-training]]/[[costi]]/[[contrastive-learning]] 各页 MtSci 改动引用挂接无误，12 个页面 source_count 与正文唯一源数全部相符，wikilink 目标全部存在，无营销词/禁用表达。修复：警告 1——[[mtsci]] Table 6 段原只转述论文"各缺失率下优于两个基线"的总结性表述，未分立其自设 Table 6 中 point 10%/30%/50% 档 CSDI 的 RMSE 低于 MTSCI（15.524/14.952/16.923 vs 16.831/15.711/18.417），已按表分立（MAE/MAPE 全部 8 组最低、RMSE 仅 block 4 档 + point 70% 最低）并附列序复核注记。信息 1——[[mtsci]] 与 [[source-mtsci]] "九组设置"计数口径改为"Table 2/3 各 9 列（3 数据集 × 3 指标，共 18 格）"。信息 2——[[source-mtsci]] confidence high→medium（source_count 1，对应 lint 检查项"confidence: high 但 source_count < 2"；同页补 Table 6 分立口径后 410 字、在 300-500 区间）。信息 3——ingest 报告补并行合并终值备忘（csdi 16、pristi 10、loft 6、fence 7、taxonomy 5 系与 LCR/FGTI 并行 ingest 合并后终值）及本次修复记录。未动 LCR/FGTI 的文件与其 index/log 条目，log 既有 ingest 条目未改（append-only），未改 raw/。
更新的页面：[[mtsci]], [[source-mtsci]], [[log]]

## [2026-08-29] lint-fix | LCR ingest 审查修复（严重 4 项 + 警告 3 项 + 信息 2 项）
对照 raw/chen-laplacian-convolutional-representation-arxiv-2022.pdf 全文（pdftotext 流式 + -layout 双抽取，Definition 1、式 3-8/12-16/20-31/33-40、Lemma 1/2、Remark 1/2/5、LCR-2D、Fig. 1/3-7、Table 1/2、第 5/6.1/6.2 节逐条）复核 [[lcr]]、[[laplacian-kernel-temporal-regularization]]、[[source-lcr]]、ingest-reports/2026-08-29-lcr.md 及 loft/fence/low-rank-prior-estimation/taxonomy/index/log 的 LCR 相关改动。核实无误的部分：Definition 1 核向量公式与 τ ≤ (T−1)/2、式 5/8 频域等价与 1/(2T) 系数、Remark 2 有向核→QV 正则、Remark 1 翻转拼接（式 4、x_new=[x; J_T x]）、Lemma 1/2 与 shrinkage 闭式解（δ_t=(γ|ℓ̂_t|²+λ)/T）、式 31 z-更新与 η=c·λ（c∈{10²,10³}）、O(T log T) 对 ConvNNM O(τ̃²T) 与 Fig. 3（2^10–2^20、默认 50 次迭代）、LCR-2D 可分离核 ℓ_s=e_1 与隐式空间建模说明、Portland 15 分钟×3 天长度 288 与 Fig. 4/5/6 全部 MAPE（1.42/1.69；2.13 vs 2.47/2.33/2.30；36.31/33.18/19.59）、HighD 142×595×3 与 CitySim 126×442×3 及 Table 1 全率最优（3.57/1.41、8.88/2.71 等）、超参（η=10²λ；HighD λ=10⁻³NT、τ=1/2；CitySim λ=10⁻⁴NT、τ=3）、PeMS-4W 11160×8064 约 9000 万观测与 Table 2（90% 缺失 LCR-2D 3.19/3.05 vs CircNNM 5.34/3.96、LRTC-TNN 3.40/3.10）、O(min{N²T,NT²}) vs O(NT log(NT))、"首个 Laplacian 核时域正则+circular convolution→FFT"保留第 2.2 节作者自述归因、TKDE 2024 著录不确定性表述保持、Portland/PeMS 免翻转与 HighD/CitySim 用翻转的分立、综述 raw PDF 检索复核（laplacian/circulant/LCR 均 0 命中，taxonomy 页检索依据成立）；7 个页面脚注使用/定义/目标页三方一致，source_count 与正文唯一源数全部相符（lcr 4、laplacian-kernel 1、source-lcr 1、loft 6、fence 7、low-rank 2、taxonomy 5），wikilink 目标全部存在。修复：严重 1——[[loft]] 定位表 LCR 行"非迭代，FFT 一次求解"与论文不符（LCR 为两块 ADMM 迭代求解，论文按默认 50 次迭代报告运行时间），改"无 NFE 口径；ADMM 迭代求解，每次迭代以 FFT 为主"。严重 2——[[fence]] 另见条目称 LCR 为"FENCE 的判别式基线之一"，但 FENCE 原文（raw/fence-...aaai26.pdf Baselines 段）将 8 个基线分为 machine learning/判别式/生成式三类且 LCR 单列为其 machine learning 方法，改按原文分类并补挂 [^src-fence]。严重 3——[[lcr]] 翻转 bullet 引用"（第 5、6.1.3、6.2 节）"错位：第 6.1.3 节恰是速度场实验采用翻转输入的设置，改"（第 5、6.2 节）"并补记"速度场实验（HighD/CitySim）则使用翻转后的矩阵作为输入（第 6.1.3 节）"。严重 4——[[source-lcr]] 实验段把 Table 1 与 Table 2 合并成"LCR-2D/LCR_N/LCR 均优于 LRMC、HaLRTC、LRTC-TNN、NoTMF"超出各表范围（Table 1 无向量化 LCR 变体与 NoTMF），拆分为 Table 1（LCR-2D 全率优于 LCR_N/CTNNM/QVC/LKC/LRMC/HTF/HaLRTC/LRTC-TNN）与 Table 2（三变体优于 CircNNM/LRMC/HaLRTC/LRTC-TNN/NoTMF）。警告 1——[[mts-imputation-taxonomy]] "未被该综述收录[^src-lcr]"引用错配（LCR 论文不支撑未收录论断），[^src-lcr] 移至 LCR 描述之后、未收录论断由其后的 raw 检索依据句承担。警告 2——[[loft]] 另见 LCR 条目"LOFT 的判别式基线之一"补挂 [^src-loft]（基线状态出自 [[source-loft]] 的 11 基线记录）。警告 3——[[lcr]] 第 2.2 节引文标注"原文表述"实为中译，改"作者自述，中译"。信息 1——ingest-reports/2026-08-29-lcr.md 补并行合并终值备忘（fence 7、loft 6、taxonomy 5、low-rank 2）。信息 2——[[source-lcr]] 正文 361 汉字在 300-500 区间内（含英文术语总长约 510，未超实质边界，不压缩）。未动 MtSci/FGTI 的文件与其 index/log 条目，未改 raw/。
更新的页面：[[lcr]], [[source-lcr]], [[loft]], [[fence]], [[mts-imputation-taxonomy]], [[log]]

## [2026-08-29] lint-fix | FGTI ingest 审查修复（严重 1 项 + 警告 2 项 + 信息 1 项）
对照 raw/yang-fgti-neurips-2024.pdf 全文（pdftotext 流式 + -layout 双抽取，Table 1/2/5/6/7、式 1-15、命题 3.1、附录 A.1/A.3/A.4/A.5 逐条）复核 [[fgti]]、[[source-fgti]]、ingest-reports/2026-08-29-fgti.md 及 csdi/pristi/grin/loft/mts-imputation-taxonomy/frequency-aware-conditioning/frequency-aware-residual-representation/lscd/frequency-diffusion/index/log 的 FGTI 相关改动。核实无误的部分：Table 1 全部 RMSE/MAE（含 KDD 10% FGTI 0.406/0.149 vs CSDI 0.459/0.177、PriSTI 0.472/0.169；Guangzhou 10% MAE 0.170 与 PriSTI 并列、RMSE 0.230 vs 0.242）、Table 2 消融 12 格、Table 5/6 CRPS、Table 7 分项（趋势项去高频滤波最优 0.0409/0.0143、残差项主对应高频条件、"分项最优非完整 FGTI"口径注记）、high-frequency filter F=0.3（图 2 题注 + A.4.2）、dominant-frequency filter κ=10（A.4.2）、两个 cross-attention 的 Q/K/V 来源（式 8/10：Q,K←C_F、V←R_in/R_tf，经 -layout 上标复核）、DDPM ε 预测（式 15）、命题 3.1 与附录 A.1 链式法则证明、数据集口径（KDD 8,034 读数/9 站/4.46%、Guangzhou 214 路/1.29%、PhysioNet 11,988 患者/79.71%/1,707 死亡）、15 基线与 GRIN/PriSTI 单位阵邻接（Sec 4.1.3）、LaST/FreTS 按 TimesNet 设置改造、对比实验忽略真实缺失/应用研究保留（Sec 4.1.1）、资源消耗略高于 CSDI 为论文自述局限（Sec 4.4 + checklist 第 2 问）、附录图 7 绘有 MoE 模块但正文未说明（如实记录）；全文无 "首个" 类新增归因，"achieves the best imputation accuracy"/"surpasses the state-of-the-art generative imputation models" 均保留论文自述措辞与归因；综述双向引用两方向均核实（综述 Table 1 有 FGTI 行 + FGTI 参考文献 [48]=arXiv:2402.04059）；[[lscd]] 考证注记 "仓库内无 LSCD raw PDF、对应关系未核实" 表述恰当（raw/ 检索确认无 LSCD 文件）；11 个相关页面脚注使用/定义/目标页三方一致，source_count 与正文唯一源数全部相符（fgti 7、source-fgti 1、csdi 16、pristi 10、grin 7、loft 6、taxonomy 5、frequency-aware-conditioning 2、frequency-aware-residual-representation 2、lscd 2、frequency-diffusion 3），wikilink 目标全部存在，[[source-fgti]] 316 汉字在 300-500 区间。修复：严重 1——[[source-fgti]] "RMSE/MAE/CRPS 均优于 15 个基线" 超出论文范围（CRPS 仅对 TimeCIB/GAIN/CSDI/SSSD/PriSTI 五个概率生成式基线，Table 5），拆分为 RMSE/MAE vs 15 基线（Table 1）与 CRPS vs 五基线（Table 5）。警告 1——[[fgti]] "与其他方法的关系"节引用错配：LOFT 50-NFE/PEMS 复现口径、LSCD Lomb–Scargle 主张、HyperD 高频-残差映射、ImputeFormer Fourier loss、综述 Table 1 收录等跨源断言挂 [^src-fgti] 或无引注，已按各源挂接 [^src-loft]/[^src-lscd]/[^src-2312-01728]/[^src-hyperd-hybrid-periodicity-decoupling]/[^src-mts-imputation-survey]/[^src-pristi] 并补脚注定义，source_count 1→7；同节 "综述 Table 1 将 FGTI 列为...代表之一" 的 "代表" 为 wiki 添词，改 "收录" 并附 Table 1 实际标注。警告 2——[[mts-imputation-taxonomy]] FGTI 条目 "Table 1 的 Diffusion-based 行列名" 与 Table 1 实际标签不符（Table 1 无 "Diffusion-based" 行列名，其为综述 Sec 4.4 小节标题；FGTI 行为 Category=generative、Architecture=Diffusion, Attention），改为如实转述。信息 1——[[loft]] 关联条目 "LOFT 的 50-NFE 扩散基线之一[^src-fgti]" 错配改挂 [^src-loft]；[[pristi]] 对照段 "PriSTI 用线性插值" 补挂 [^src-pristi]；[[frequency-aware-conditioning]] FreqFlow 对照句 FreqFlow 侧断言补挂 [^src-freqflow]，晦涩的 "插补目标不参与前向加噪的中间态复用" 改为 "两组条件均提取自观测序列，不来自加噪中间态 X̂_t"。审查补记已附 ingest-reports/2026-08-29-fgti.md。未动 MtSci/LCR 的文件与其 index/log 条目（taxonomy/loft/pristi 仅动 FGTI 相关句），未改 raw/，未执行任何 git 写操作。
更新的页面：[[fgti]], [[source-fgti]], [[mts-imputation-taxonomy]], [[loft]], [[pristi]], [[frequency-aware-conditioning]], [[log]]

## [2026-08-29] ingest | A Survey and Benchmarking of Spatial-Temporal Traffic Data Imputation Models (Guo et al., arXiv:2412.04733v2)
raw/guo-imputation-evaluation-st-traffic-arxiv-2024.pdf。版本核实：PDF 水印 arXiv:2412.04733v2 [cs.LG] 17 Oct 2025，题名 "A Survey and Benchmarking of Spatial-Temporal Traffic Data Imputation Models"（v2 改题后题名，PDF 内核实成立）；v1 题名 "An Experimental Evaluation of Imputation Models for Spatial-Temporal Traffic Data"（2024）依 FENCE（AAAI 2026）参考文献著录在 raw/fence-*.pdf 内核实，本仓库无 v1 PDF。作者 Shengnan Guo、Tonglong Wei（共同一作）等（北京交通大学）+ Yan Lin（Aalborg）。评测型 ingest：统一评测管线（缺失场景构造→预处理→模型构造→评估，代码公开）评测 11 模型（BRITS/E2GAN/mTAN/IGNNK/LATC/PriSTI/GCASTN/AGCRN/ASTGNN/ImputeFormer/STD-PLM，另含 LAST 基线）× 4 数据集（PEMS04/PEMS08/TW/Seattle）× 20 场景（SRTR/SRTC/SCTR/SCTC × 缺失率 10-90%）；主要结论（评测复现口径，全部归因表述）：缺失率 >0.5 全体显著恶化；ImputeFormer/GCASTN/BRITS/STD-PLM 为 top-4 深度模型；按 top-3 次数计 BRITS/GCASTN/PriSTI/ImputeFormer/LATC 最稳健（评测者归因先验知识引入，作者自述为猜测）；PEMS04/08 上 ImputeFormer SR- 模式最好、LATC SC- 模式最好；Seattle 上 BRITS 一致最优；TW 上 IGNNK 多数模式最好但 SCTR 最差（LATC 最好）；挑战/稳定期（PEMS04 SRTR 0.5）GCASTN/STD-PLM/ImputeFormer 前三（GCASTN 挑战期 MAE 22.77/RMSE 34.96/MAPE 8.79 表内最低）；效率 LATC 内存最小 98MB 且无推理、PriSTI 推理 8553.77s 最慢、STD-PLM 内存 8744MB 最大、GCASTN 训练 138565.63s 最久；模型选择建议 SRTC→GCASTN、SCTR→BRITS、内存受限→TC(LATC)、实时→TC/E2GAN/BRITS、平衡→PriSTI/ImputeFormer/IGNNK；预测模型 ASTGNN/AGCRN 经 masked SSL 改造后低缺失率可比、高缺失率失效。论文自身不一致如实记录三处：摘要/贡献 11 模型 vs 正文两处 "10"（实列 11）；正文称 LATC 训练时间最小 vs Table IV 中 E2GAN 312.42s < LATC 829.00s；正文称深度方法 E2GAN 推理最快 BRITS 次快 vs 表中 IGNNK 1.59s < BRITS 17.46s。与现有页面口径分立（非矛盾，未触发矛盾解决策略、无 status 变更）：PriSTI 原文优势声明（自设协议）vs 评测复现口径下 BRITS 在 Seattle 一致最优；ImputeFormer 原文 "10 基准 SOTA" vs 评测口径下 PEMS04/08 SR- 模式最好、SC- 模式 LATC 最好——评测排名一律限定协议范围表述。GRIN/CSDI 为综述正文提及但未入评测清单（仅在评测页注明，未改其页面）；FENCE/LOFT/MTSCI/DiffPuter/CoSTI/RDPI/LCR/FGTI/GiFlow 等 2024-26 方法不在评测清单，各自协议对比数字维持分立。LOFT raw PDF 缺失，其对本文的引用关系未在 raw 核实（页面内如实注明）；FENCE 引用已核实。
创建的页面：[[source-guo-imputation-evaluation]], [[st-traffic-imputation-benchmark]], [[traffic-missing-patterns]]
更新的页面：[[pristi]]（评测口径节，source_count 11）, [[imputeformer]]（评测口径节，source_count 8）, [[std-plm]]（评测口径节，source_count 2，confidence high→medium 对齐规则）, [[index]], [[log]]
ingest 报告：ingest-reports/2026-08-29-guo-imputation-evaluation.md

## [2026-08-29] ingest | Flow Matching Guide and Code (Lipman et al., arXiv:2412.06264v1, 2024-12)
raw/lipman-flow-matching-guide-arxiv-2024.pdf。版本核实：水印 arXiv:2412.06264v1 [cs.LG] 9 Dec 2024 + 扉页 Date: December 10, 2024，pdfinfo 核实全文 83 页（正文至第 75 页 + 参考文献/附录）；作者 Yaron Lipman、Marton Havasi、Peter Holderrieth、Neta Shaul、Matt Le、Brian Karrer、Ricky T. Q. Chen、David Lopez-Paz、Heli Ben-Hamu、Itai Gat（FAIR at Meta、MIT CSAIL、Weizmann Institute of Science），配随 PyTorch 库 flow_matching（github.com/facebookresearch/flow_matching）。教程型权威长文 ingest：本 wiki FM 方法页已丰富（flow-matching/rectified-flow/interflow/meanflow/tsflow/loft 等），本次定位为用指南的框架口径为现有页面补充归类与公式体系引用，不为指南提到的每个方法建页（Discrete FM/Riemannian FM/CTMC 均为指南转述他人工作，未立页）。指南口径落点（全程"指南认为/指南将…归类为/指南转述"归因，未引入任何指南二手实验数字）：FM blueprint 四步设计体系；Marginalization Trick 命名（指南定理 3）与一般条件化 Z 推广；Bregman 散度仿射不变性统一 FM 家族全部损失（命题 1/定理 4）；线性 conditional OT 路径最小化 kinetic energy 上界 + 直线路径单步 Euler 精确；三种条件化（Z=X1/X0/(X0,X1)）仅双侧 diffeomorphism 时等价、单纯插值（C² 反例）不足以保证边缘速度生成边缘路径；multisample couplings（转述 Pooladian/Tong）；velocity/x1/x0/score 参数化转换表（Table 1）、可去奇点、scheduler 等价与训练后变换；CFG 速度场形式（式 4.93，转述 Zheng et al. 2023）+"CFG 精确采样分布未知"口径；扩散训练 = Gaussian 路径 + x0/score 再参数化 + 时间约定反转的 FM 特例、SDE 采样 = 叠加 divergence-free Langevin 分量；CTMP/generator 统一框架（第 8-9 章）、universal characterization（Rd 上 generator = flow + diffusion + jump）、组合模型（Markov superposition/divergence-free/predictor-corrector）。矛盾核对：未触发矛盾解决策略、无页面 status 变更；两处命名/口径差异按分立归因记录——flow-matching.md 沿用原论文"定理 1/2"编号 vs 指南"定理 3/4"命名与推广；SI 双侧插值充分性警示与 SI 原文自备额外条件不矛盾（指南是对条件可验证性的评价）。loft.md 为共享页仅追加框架对照 callout（raw/ 无 LOFT PDF，LOFT 原文是否引用指南未核实、页面内如实注明）；x-prediction/probability-flow-ode/classifier-free-guidance/tsflow/rectified-flow/interflow/stochastic-interpolant/flow-matching 仅追加指南归类小段并同步 frontmatter（source_count：flow-matching 修正为 5 与正文唯一源数一致、rectified-flow 6、interflow 2、stochastic-interpolant 2、tsflow 3、cfg 10、pf-ode 4、x-prediction 2、loft 7）。自检：全部修改页 [^src-flow-matching-guide] 使用/定义/目标页三方一致、wikilink 目标全部存在、无营销词。并行安全：index/log 最后追加；未动 guo 评测综述代理的文件，未改 raw/，未执行任何 git 写操作。
创建的页面：[[source-flow-matching-guide]], [[flow-matching-design-space]], [[generator-matching]]
更新的页面：[[flow-matching]], [[rectified-flow]], [[interflow]], [[stochastic-interpolant]], [[tsflow]], [[classifier-free-guidance]], [[probability-flow-ode]], [[x-prediction]], [[loft]], [[index]], [[log]]
ingest 报告：ingest-reports/2026-08-29-flow-matching-guide.md

## [2026-08-29] lint-fix | Flow Matching Guide ingest 审查修复（警告 3 项 + 信息 4 项）
对照 raw/lipman-flow-matching-guide-arxiv-2024.pdf 全文（pdftotext 抽取，83 页逐节核对）复核 [[source-flow-matching-guide]]、[[flow-matching-design-space]]、[[generator-matching]]、ingest-reports/2026-08-29-flow-matching-guide.md 及 flow-matching/rectified-flow/interflow/stochastic-interpolant/tsflow/classifier-free-guidance/probability-flow-ode/x-prediction/loft/index 的本论文相关改动。核实无误的部分：定理/命题编号全部正确（Theorem 3 Marginalization Trick = Sec 4.4、Theorem 4 梯度等价 + 归因 Holderrieth et al. 2024、Theorem 5 单点 target 动态 OT 解析解、Theorem 10/14 流形/离散 Marginalization Trick、Theorem 18 universal characterization（改编 Courrège 1965/von Waldenfels 1965，证明在 Holderrieth et al. 2024）、Theorem 19 General Marginalization Trick 且明言定理 3/10/14 为其特例、Theorem 20 GM 梯度等价且 "Dx must necessarily be a Bregman divergence"、Proposition 1 Bregman 学习条件期望、Proposition 3 组合模型三式含 α1−α2=1）、公式编号全部正确（式 4.28-4.31 条件流构造、4.89 score 三项关系、4.92 重排、4.93 CFG 速度形式转述 Zheng et al. 2023、4.94 Bernoulli(p_uncond)、KFE 式 8.40）、章节号全部正确（2 quick tour CondOT、3 含 Instantaneous Change of Variables 与 simulation 训练、4.7 kinetic energy 上界经 Jensen + 单步 Euler、4.8 Table 1 参数化转换/可去奇点/u0,u1 端点解析式/scheduler 等价（Shaul 2023a）/训练后 scale-time 变换（Karras 2022、Shaul 2023b、Pokle 2023）/Gaussian 路径按边缘覆盖 VP-VE 且 p0 非精确 Gaussian、4.9 multisample couplings（doubly stochastic、二次代价 k→∞ 逼近 OT、转述 Pooladian/Tong）、4.10 CFG、"The exact distribution which CFG samples from is unknown" 四引文（Dieleman 2022、Guo 2024、Chidambaram 2024、Bradley & Nakkiran 2024）与 "at the time of writing" 两处、5.6 geodesic exp/log 闭式时 simulation-free 而 premetric 需训练内模拟 + 紧致流形奇点、7.5 factorized/mixture、8-9 GM/Feller 1:1 对应/mixture KFE 强度 λ=κ̇/(1−κ) 跳向 δz、9.8 多模态 + Campbell 2024、10.1 时间约定严格单调递减映射、10.4 ODE 采样等价 + SDE=叠加 divergence-free Langevin + βt≥0 理论同边缘/实践经验最优、10.5 概率流 ODE 非 Anderson (1982) 完整时间反转 + "current state-of-the-art for sampling with a low number of neural network evaluations (Karras et al., 2022)" + 真时间反转可能次优（Ma et al. 2024）、10.6 "informal rule" 自认）、bridge matching 极限（转述 Shi et al. 2023; Liu et al. 2023）、Esser et al. 2024 时间采样 ω(t) 转述、C² ReLU 型插值反例与 SI/RF 额外条件 "harder to verify" 口径、版本信息（水印 v1 2024-12-09、扉页 December 10, 2024、83 页、10 位作者与三单位、github URL、摘要 image and text generation）、[[source-flow-matching-guide]] 316 汉字在 300-500 区间；12 个页面 source_count 与正文唯一源数全部相符（source 1、design-space 5、generator-matching 2、flow-matching 5、rectified-flow 6、interflow 2、stochastic-interpolant 2、tsflow 3、cfg 10、pf-ode 4、x-prediction 2、loft 7），脚注使用/定义/目标页三方一致，wikilink 目标全部存在，loft.md 对照 callout 已含"LOFT 是否引用指南未核实"声明。修复：警告 1——双侧 diffeomorphism 等价条件被写成必要性：指南原文仅给充分性（"when ψt is in addition a diffeomorphism in x0 ... and in x1 ... the three constructions leads to the same marginal velocity"，Sec 4.6.3），[[flow-matching-design-space]] "并证明三者仅在…时"、[[flow-matching]] "三者仅在…时"、[[stochastic-interpolant]] "仅当…才" 三处改为充分条件表述（[[interflow]] 原文已是充分性口径，未动）。警告 2——[[rectified-flow]] "指南并把 multisample couplings 列为 reflow 之外…的另一条训练侧途径" 归因错配：指南全文未讨论 reflow（仅参考文献含 Rectified Flow 引文），"reflow 之外" 对照属 wiki 归类，改为页面内明示"（指南未讨论 reflow；把该途径与本页 rectification 的重生成耦合并列对照，是本 wiki 的归类）"。警告 3——ingest-reports/2026-08-29-flow-matching-guide.md 记 flow-matching.md "source_count 5→6" 与实际不符（frontmatter 保持 5，正文唯一源数 4→5），已更正。信息 1——[[flow-matching-design-space]] "即扩散文献的 ε-prediction 与 x0-prediction 成比例" 歧义，按指南原文（扩散文献把 x0-prediction 称为 noise-prediction/ε-prediction，score 与 x0-prediction 成比例，式 4.74-4.77）改写。信息 2——design-space 与 flow-matching 的 "recipe …逐字保留" 中 "逐字" 为添词（指南原文 "the Flow Matching recipe remains the same"），改 "保持不变"。信息 3——design-space 配对耦合实例 "如插补、超分" 改为指南实际例子（图像超分辨率、in-painting、去模糊，Sec 4.9.1）。信息 4——[[source-flow-matching-guide]] 的 index 条目 "FM 权威教程" 改中性 "FM 长篇教程（含代码指南）"，ingest 报告 "教程型权威长文" 同步改 "教程型长文"（log 上一条 ingest 条目按仅追加原则未回改，以本条为准）。修复后全部页面无营销词、无新增引注需求（source_count 不变）。审查补记已附 ingest-reports/2026-08-29-flow-matching-guide.md。未动 guo 评测综述代理的文件与其 index/log 条目（index/log 中本论文条目之外无改动），未改 raw/，未执行任何 git 写操作。

## [2026-08-29] lint-fix | Guo 评测综述 ingest 审查修复（警告 3 项 + 信息 5 项）
对照 raw/guo-imputation-evaluation-st-traffic-arxiv-2024.pdf 全文（pdftotext 默认 + -layout 双抽取，Table III/IV 逐格对位复核）复核 [[source-guo-imputation-evaluation]]、[[st-traffic-imputation-benchmark]]、[[traffic-missing-patterns]]、ingest-reports/2026-08-29-guo-imputation-evaluation.md 及 pristi/imputeformer/std-plm/index 的本论文相关改动。核实无误的部分：评测范围（11 模型 BRITS/E2GAN/mTAN/IGNNK/LATC/PriSTI/GCASTN/AGCRN/ASTGNN/ImputeFormer/STD-PLM + LAST 朴素基线 × 4 数据集 PEMS04/PEMS08/TW/Seattle（307/170/315/323 节点、5min/5min/5min/1h）× 20 场景（4 模式 × 缺失率 10/30/50/70/90%））、SRTR/SRTC/SCTR/SCTC 四分类定义（S/T=空间/时间维、R/C=随机/连续）与掩码构造协议（SRTR 逐元素概率 α 置零、SRTC 时间 patch、SCTR 图聚类分簇、SCTC 时空块）及四类现实成因（Fig 2 题注）、指标 RMSE/MAE/MAPE 仅统计缺失位置、挑战/稳定期按方差 top/bottom 25% 分组（PEMS04 SRTR 0.5）、Table III 全部数字（GCASTN 挑战期 MAE 22.77/RMSE 34.96/MAPE 8.79 三指标表内最低、ImputeFormer 24.31/39.35/9.32 与稳定期 7.46/12.52/17.34 为稳定期 MAPE 最低、STD-PLM 23.57/35.38/9.14 与 7.64/12.00/18.63）、Table IV 全部数字（LATC 训练 829.00s/推理无/内存 98MB 最小、PriSTI 推理 8553.77s 最长、STD-PLM 内存 8744MB 最大、GCASTN 训练 138565.63s 最久、E2GAN 训练 312.42s 与推理 0.86s、IGNNK 推理 1.59s、BRITS 推理 17.46s）、排名结论均有协议限定（top-4 深度模型 ImputeFormer/GCASTN/BRITS/STD-PLM、top-1/2/3 计数最稳健五模型 BRITS/GCASTN/PriSTI/ImputeFormer/LATC 及先验归因、PEMS04/08 ImputeFormer SR- 最好与 LATC SC- 最好、Seattle BRITS 一致最优 GCASTN 第二、TW IGNNK 多数模式尤其 TC- 最好与 SCTR 下 LATC 最好、预测模型 ASTGNN/AGCRN 低缺失率可比高缺失率失效）；论文自身三处不一致均如实分立（摘要/贡献 11 vs 正文 "10"、正文称 LATC 训练时间最小 vs 表中 E2GAN 312.42s < 829.00s、正文称深度方法 BRITS 推理次快 vs 表中 IGNNK 1.59s < 17.46s）；PriSTI 原文优势声明与评测口径（BRITS Seattle 最优）、ImputeFormer 原文 "10 基准 SOTA"（自设协议）与评测口径（SC- 模式 LATC 最好）均保留归因未替任何一方圆场；v1 题名经 raw/fence-spatial-temporal-feedback-diffusion-guidance-aaai26.pdf 参考文献复核成立（"Guo, S.; Wei, T.; Huang, Y.; Zhao, M.; Chen, R.; Lin, Y.; Lin, Y.; and Wan, H. 2024. An Experimental Evaluation of Imputation Models for Spatial-Temporal Traffic Data. arXiv preprint arXiv:2412.04733"）；PDF 全文无 MCAR/MAR/MNAR/Rubin 术语（[[traffic-missing-patterns]] 与 [[missing-not-at-random]] 分立成立）；LOFT raw PDF 缺失、其对本文引用关系未在 raw 核实的不确定性表述保持；GRIN/CSDI 未入评测清单的注记属实。引用完整性：6 个相关页面脚注使用/定义/目标页三方一致，source_count 与正文唯一源数全部相符（source-guo 1、benchmark 1、missing-patterns 1、pristi 11、imputeformer 8、std-plm 2），std-plm confidence high→medium 合规（2 源无反驳），[[source-guo-imputation-evaluation]] 428 汉字在 300-500 区间，评测转述句全部挂 [^src-guo-imputation-evaluation] 无引注错配，wikilink 目标全部存在（fence/loft/mtsci/diffputer/costi/rdpi/lcr/fgti/giflow/probts/st-ood/mts-imputation-taxonomy/grin/csdi/message-passing-imputation/missing-not-at-random/partial-blackout 均在 wiki/），index 条目类别与摘要与页面一致，无营销词、无 emoji。修复：警告 1——"TW 上 IGNNK 在 SCTR 下最差"超出论文表述（原文 "under the SCTR missing pattern, IGNNK performed poorly"，未称最差），[[source-guo-imputation-evaluation]]、[[st-traffic-imputation-benchmark]]、[[traffic-missing-patterns]] 三处改 "表现差"。警告 2——"正文 Sec. IV/V 两处写 '10'"计数不准，论文实际三处（Sec. IV "select the following 10 models"、V.B.3 "10 recently proposed sequence imputation and prediction models"、V.B.4 "10 baselines"），两页与 ingest 报告改为三处并补原文短语。警告 3——[[pristi]] 评测节 "（PriSTI 对应线性插值先验）" 归因语境错配：top-1/2/3 计数语境（Fig 13 段）论文将 PriSTI 与 BRITS/GCASTN 同归为利用时延机制，"先行线性插值"出自模型设计建议节（Sec V.F.1），改为两处口径分别注明。信息 1——[[source-guo-imputation-evaluation]] "缺失率超过 50% 后所有模型误差显著上升"对齐论文口径（低于 0.5 相对稳定、达到 0.7 与 0.9 显著恶化）。信息 2——[[st-traffic-imputation-benchmark]] 数据集相关性句原在"时空相关性"名下只给时间维数字（95.11%/96.47% vs 7.30%/4.64%），补空间维（62.31%/72.62% vs 8.29%/1.30%）。信息 3——[[st-traffic-imputation-benchmark]] 主要结论补表/图定位（Fig 7-10、Fig 11/12、Fig 13、Table III、Table IV、Sec V.F.2/V.F.3），对齐"实证结果须写清表/图/章节范围"。信息 4——[[pristi]] 评测节补评测数据集级结论（BRITS 在 Seattle 一致最优、PriSTI 未被列为任一数据集整体最优），使原文/评测两套口径的分立在页面本身显式化、不互相否定。信息 5——"时间连续缺失（SRTC）选 GCASTN、空间连续缺失（SCTR）选 BRITS"的模式映射系 wiki 消歧（论文原话为 temporal continuous / spatial continuous 缺失模式，未逐一点名四类中的哪一个），[[st-traffic-imputation-benchmark]] 与 [[traffic-missing-patterns]] 改用论文原词并注明未点名。log 上一条 Guo ingest 条目按仅追加原则未回改，其三处对应表述（"SCTR 最差"、"正文两处"、"SRTC→GCASTN、SCTR→BRITS"）以本条与 ingest 报告审查补记为准。审查补记已附 ingest-reports/2026-08-29-guo-imputation-evaluation.md。并行安全：未动 FM Guide 的文件与其 index/log 条目（loft.md 改动属 FM 代理、未触碰），未改 raw/，未执行任何 git 写操作。
更新的页面：[[source-guo-imputation-evaluation]], [[st-traffic-imputation-benchmark]], [[traffic-missing-patterns]], [[pristi]], [[log]]
ingest 报告：ingest-reports/2026-08-29-guo-imputation-evaluation.md

## [2026-08-30] ingest | PDFormer: Propagation Delay-Aware Dynamic Long-Range Transformer for Traffic Flow Prediction (Jiang, Han, Zhao & Wang, AAAI 2023)
raw/pdformer-jiang-2023.pdf（7.8MB）。版本核实：水印 arXiv:2301.07945v3 [cs.LG] 7 Mar 2024，正文为 AAAI-23（vol 37 no 4）会议版；作者 Jiawei Jiang、Chengkai Han（共同一作）、Wayne Xin Zhao（人大高瓴）、Jingyuan Wang（通讯，北航计算机学院，单位兼挂鹏城实验室与北航经管学院），代码 BUAABIGSCity/PDFormer。下载过程如实记录：首次按记忆的 arXiv ID 2301.12705 下载到的是引力物理论文（pdftotext 首页核验发现），已删除该错误文件并从检索确认正确 ID 2301.07945 后重新下载。论文内容：GNN 系交通预测三局限（静态空间依赖、over-smoothing 致长程缺失、immediate message passing 忽略传播时延）→ 时空 Transformer：数据嵌入（图拉普拉斯特征向量 + 周/日周期嵌入）、空间自注意力 + 地理掩码（hop<λ）与语义掩码（DTW top-K）双 mask、延迟感知特征变换 DFT（k-Shape 模式库加权更新 GeoSSA 的 key，只接地理注意力）、时间自注意力、三类异构头融合、skip 直出多步。论文报告：6 数据集（PeMS04/07/08 12→12 步；NYCTaxi/CHIBike/T-Drive 6→1 步）× 17 基线全面最优（t-test 0.01），相对第二名平均提升 MAE 4.58%/MAPE 5.00%/RMSE 4.79%；表 4 效率 PeMS04 每 epoch 训练 133.871s/推理 8.120s（vs ASTGNN 208.724s/52.016s）；消融（w/ GCN、w/o Mask、w/o GeoSAH、w/o SemSAH、w/o Delay 全部变差）与注意力可视化（北京区域 592/252）支持各组件必要性。口径分立：PDFormer 原文只报告运行时间，参数量 1,404K/GFLOPs 1.771 出自 [[source-lightweight-mixed-graph-unrolling]] 的测量表、显存 8295MB 出自 [[source-hephestus]]，pdformer 页内均已注明数字来源为后续论文。[[source-craft]] 的实验室归属声明（Jingyuan Wang lab 负责 PDFormer 等）经 PDFormer 原文通讯作者信息核实成立，该页补主源引注（source_count 1→2）。本次为"既有红链转正"型 ingest：PDFormer 此前在 14 个页面被提及但无独立页。无矛盾触发，无 status 变更。
创建的页面：[[pdformer]], [[source-pdformer-jiang-2023]], [[jingyuan-wang]]
更新的页面：[[traffic-forecasting]]（attention 路线补主源引注 + 反链，source_count 51→52）, [[metadg]], [[st-unification]], [[hyperd]], [[source-hyperd-hybrid-periodicity-decoupling]], [[source-craft]]（归属核实 + 引注）, [[source-lightweight-mixed-graph-unrolling]], [[graph-learning-as-self-attention]], [[algorithm-unrolling]], [[source-hephestus]], [[source-stg-mamba]], [[source-2312-00516-std-mae]], [[opencity]]（以上 11 页仅加 [[pdformer]] 反链并更新 last_updated）, [[index]], [[log]]
ingest 报告：ingest-reports/2026-08-30-pdformer.md

## [2026-08-30] lint-fix | PDFormer ingest 审查修复（警告 2 项 + 信息 3 项）
对照 AGENTS.md lint 清单与 raw/pdformer-jiang-2023.txt 全文复核本次 ingest 全部改动（3 新页 + 14 更新页 + index/log/报告）。核实无误的部分：[[source-pdformer-jiang-2023]] 355 汉字在 300-500 区间；[[traffic-forecasting]] 脚注定义 52 与 source_count 一致；[[pdformer]] 唯一源数 6 与 frontmatter 一致；新页 wikilink 目标全部存在；禁用词与 emoji 扫描通过；论文数字逐项复核与原文一致（PeMS04/07/08 MAE 18.321/19.832/13.583 及次优值、表 4 效率 133.871s/8.120s vs ASTGNN 208.724s/52.016s、平均提升 4.58%/5.00%/4.79%、t-test 0.01、重复 10 次、节点数 307/883/170、DFT 公式链 式 7-11）。修复：警告 1——hephestus.md 实体页 Efficiency 节的 PDFormer 提及漏加反链（上一条 ingest 条目的页面清单也漏记该页），补 [[pdformer]] 链接并更新 last_updated。警告 2——[[source-pdformer-jiang-2023]] confidence: high 违反"high 需多源支持"规则（source_count 1），改 medium（对齐 source-hyperd-hybrid-periodicity-decoupling 等 1 源页惯例）。信息 1——[[pdformer]] 作者句补全单位归属（Jiang/Han 北航、Zhao 人大高瓴、Wang 通讯北航）。信息 2——[[pdformer]] DFT 描述按原文式 (9)-(10) 精化：相似度权重由记忆向量内积 softmax 得到、施加于模式质心加权求和（原句易读作对记忆向量加权）。信息 3——[[pdformer]] "在后续工作与 wiki 中的位置"首条引注归属重排：主源支持"PDFormer 属 attention 路线"，HyperD 源支持"并列归类与超越结论"，避免用主源支撑 wiki 页面的归类行为；[[jingyuan-wang]] 首个 PDFormer 提及补 [[pdformer]] 反链。修复后复扫：含 PDFormer 的页面反链齐全、confidence/source_count 全部合规。审查补记已附 ingest-reports/2026-08-30-pdformer.md。未改 raw/，未执行任何 git 写操作。
更新的页面：[[hephestus]], [[jingyuan-wang]], [[source-pdformer-jiang-2023]], [[pdformer]], [[log]]
ingest 报告：ingest-reports/2026-08-30-pdformer.md

## [2026-08-30] ingest | STGformer: Efficient Spatiotemporal Graph Transformer for Traffic Forecasting (Wang et al., arXiv:2410.00385v2)
raw/stgformer-nie-2024.pdf（8.3MB，pdftotext -layout 抽取为同名 .txt）。版本核实：水印 arXiv:2410.00385v2 [cs.LG] 15 Oct 2024；作者 Hongjun Wang、Jiyuan Chen、Tong Pan、Zheng Dong、Lingyu Zhang（SUSTech–东京大学联合研究中心/滴滴）、Renhe Jiang（东京大学）、Xuan Song（吉林大学/SUSTech）；IEEE 期刊模板排版，PDF 内无接收 venue 信息，页面按 arXiv 预印本著录。文件名注记：raw 文件名后缀 "nie" 为下载时误标（实际一作 Wang），遵守 raw/ 不可变策略未重命名，著录以 PDF 内水印与作者栏为准。核心内容：STG-Attention（SGC 式图传播保留 0..k 阶输出 X_k=L^k X + 空间/时间共享同一组 QKV、时间转置复用 QᵀK + 分解内积线性化 O(N+T) + 递归门控 p_{n+1}=a_n(q_n)⊙g_n(p_n) 1×1 卷积交互）单层替代 STAEformer 式堆叠 2L 层时空可分离注意力；数据嵌入沿用 STAEformer（FC 投影 + 星期/日内嵌入 + 时空位置编码 Xste ∈ R^{N×T×d}）。论文报告：8600 节点 CA 图批量推理较 STAEformer 100× 加速、99.8% GPU 内存降幅（摘要）；FLOPs 比值 0.00131/计算量降 99.869%（T=12、N=8600、d=32、K=3、|E|=201,363、L=3，Sec IV-D）；LargeST Table I（SD/BA/LA 三子集）与 PEMS03/04/07/08 Table III 全面优于 STAEformer/PDFormer/STID 等（SD 平均 MAE 17.36 vs 18.01、PEMS03 平均 RMSE 27.55→25.08、PEMS 计算成本约 0.2%、LA 参数 705K vs 4.7M）；跨年 2019→2020 Table II 三子集均最优（SD h3 RMSE 31.55→27.09、BA 32.66→28.20、LA 33.97→29.52），论文归因单块结构与更少参数；消融 Fig 5（SD/BA）W/o SA 退化最重（退化为前馈）、W/o Graph 次之。口径注记（页面内已注明）：精度实验无 CA 全图行，8600 节点仅用于效率测量与 FLOPs 计算；泛化证据为同图跨年，Xste 节点维随 N 变化，跨网 zero-shot 未评测。矛盾核对：[[st-ood]]「简单模型常在 OUT 占优」与 STGformer 跨年自报优势协议不同（六类城市数据 IN/OUT vs LargeST 交通流 2019→2020），分立归因记录于 [[spatio-temporal-ood-learning]]，未触发矛盾解决策略、无 status 变更。设计文档衔接：本 ingest 补齐「Scaling 时空预测模型设计」计划中 STGformer（DP1-C 线性注意力来源 + 8600 节点效率锚点）的引用空缺；页面如实记录 STGformer 含随 N 变化的 Xste、非跨网 zero-shot 模型，不能作泛化证据使用。
创建的页面：[[source-stgformer]], [[stgformer]], [[stg-attention]]
更新的页面：[[staeformer]], [[large-scale-spatial-temporal-graph]], [[spatio-temporal-ood-learning]], [[traffic-forecasting]], [[linear-attention-unified-framework]], [[index]], [[log]]
ingest 报告：ingest-reports/2026-08-30-stgformer.md

## [2026-08-30] lint-fix | STGformer ingest 审查修复（严重 1 项 + 警告 1 项）
提交/推送前按 AGENTS.md lint 清单与证据等级规则自查 [[source-stgformer]]、[[stgformer]]、[[stg-attention]] 及 5 个关联页改动，对照 raw/stgformer-nie-2024.txt 逐格复核 Table I/II/III。核实无误的部分：摘要 100× 加速/99.8% GPU 内存降幅（8600 节点 CA 批量推理）、Sec IV-D FLOPs 比值 0.00131（T=12、N=8600、d=32、K=3、|E|=201,363、L=3）与 99.869% 计算量降幅、SD 平均 MAE 17.36 vs STAEformer 18.01（−3.61%/−2.83%/−6.73% 论文自述）、PEMS03 平均 RMSE 27.55→25.08（−8.97%）、PEMS 计算成本约 0.2%、LA 参数 705K vs 4.7M、跨年较 STAEformer 三个子集全部指标逐格一致改进（SD/BA/LA × h3/h6/12/avg 全查）、SD h3 RMSE 31.55→27.09（−14.14%）/BA 32.66→28.20（−13.66%）/LA 33.97→29.52（−13.10%）、PEMS Table III 4 数据集 × 3 指标平均格全部低于全部基线、消融 Fig 5 四变体定性结论、机制四步（SGC 式保留各阶/统一 QKV 转置复用/分解内积 (1/n)(QKᵀ)V 与 (1/n)(QᵀK)V/递归门控 p_{n+1}=a_n(q_n)⊙g_n(p_n)）、嵌入拼接 Xemb=Xdata||Xw||Xd||Xste、LargeST 12→12 与 6:2:2 时序划分、masked 指标口径、无接收 venue。修复：严重 1——「Table I 全面优于 STAEformer/PDFormer/STID 等全部对比基线」与「跨年 Table II 三子集均最优」超出论文范围：Table I SD 平均 RMSE 被 D2STGNN 微弱超过（29.51 vs 29.52）、BA 平均 MAPE 被 D2STGNN 超过（15.04% vs 15.22%）；Table II 平均 MAPE SD 被 STID 超过（26.88% vs 27.54%）、平均 RMSE/MAPE BA 被 STID 超过（39.30 vs 39.73、21.68% vs 22.54%）、LA 被 GWNET 超过（40.85 vs 41.76、22.51% vs 27.04%）；论文自身主张仅为「consistently outperforms STAEformer across all evaluated datasets」（Abstract/Sec V-A）与跨年较 STAEformer 的 RMSE 改进（Sec V-A）。[[source-stgformer]]、[[stgformer]]、[[spatio-temporal-ood-learning]] 三处改为精确口径：Table I/跨年平均 MAE 三子集均为对比模型最低 + 全部指标一致优于 STAEformer + 列明 RMSE/MAPE 例外格；PEMS Table III 保留「平均格全部最低」（逐格核实成立）。[[traffic-forecasting.md]] 措辞同步改为「better accuracy than STAEformer across all reported metrics」。警告 1——[[stgformer]] 范围注记「Xste 按节点索引，参数量含随 N 变化成分」中「可学习/随 N 变化」系依 STAEformer 设计的推断：raw/ 无 STAEformer 原文、[[source-staeformer]] 为 stub，无法在原文层核实 STE 可学习性；已改为显式推断标注（「若按 STAEformer 原设计为可学习自适应嵌入…」并注明未核实）。[[staeformer]] 与 [[traffic-forecasting]] 的 Xste 表述仅陈述「沿用嵌入层/含 Xste」，无推断成分，未动。自检：[[source-stgformer]] 修复后 423 汉字在 300-500 区间；6 个相关页面脚注使用/定义/目标页三方一致；wikilink 目标全部存在；无营销词、无 emoji、无新增引注需求（source_count 不变）。上一条 ingest 条目按仅追加原则未回改，以本条为准。
更新的页面：[[source-stgformer]], [[stgformer]], [[spatio-temporal-ood-learning]], [[traffic-forecasting]], [[log]]

## [2026-08-30] lint | STGformer ingest 二次复核（效率出处 + 例外格补全 + 文件名核实）
ingest 代理对上一条目做二次复核，逐数字对照 raw/stgformer-nie-2024.txt 补齐三处遗漏。修正 1（效率出处）：grep 全文确认 100× 加速/99.8% GPU 内存降幅仅见于摘要与引言贡献列表，正文实验章节（Sec V）无对应测量表/图与批量设置；在 [[stgformer]]「论文报告的数字」、[[stg-attention]]「论文报告的证据」、[[source-stgformer]]「论文报告的实验」三处效率句注明出处限定，效率相关的正文证据限定为 Sec IV-D FLOPs 解析对比（0.00131/99.869%）。修正 2（例外格补全）：上一条目的例外清单漏 BA 平均 RMSE（GWNET 33.41 vs STGformer 33.50）与 per-horizon 例外（SD h3 MAE 14.97 vs D2STGNN 14.92、SD h3 RMSE 24.96 vs 24.95、SD h6 RMSE 29.26 vs 29.24、BA h3/h6 MAPE 被 D2STGNN 超过），已在 [[stgformer]] 与 [[source-stgformer]] 例外注记补全。修正 3（设置口径）：[[stgformer]] 范围注记中 12→12 步长明确归属 LargeST（论文原文），PEMS 的输入/输出步长论文未逐条写明。文件名核实：web 检索证实 arXiv:2410.00385 作者为 Wang 等，未检索到 Tong Nie 的同名 ST 论文（同名工作检索到 3D 人体姿态 STGFormer，arXiv:2407.10099；Tong Nie 为同领域另一位研究者）；ingest 报告原备注「Tong Nie 等的同名工作（另一篇 ST 论文）」说法不成立，[[source-stgformer]] 注记改为「疑为混淆误标」，ingest-reports/2026-08-30-stgformer.md 已追加复核补记更正。[[source-stgformer]] 现为 496 汉字，仍在 300-500 区间。关联页处置：[[quest-attention]]、[[wire]] 经 grep 未提及 STGformer 且主题相关性弱（softmax 键归一化/谱旋转位置编码），不加链；[[staeformer]]、[[large-scale-spatial-temporal-graph]]、[[linear-attention-unified-framework]]、[[traffic-forecasting]] 四页 STGformer 增补段逐句核对与 PDF 一致，未动；并行审查进程在本条目前对 [[stgformer]]、[[source-stgformer]]、[[spatio-temporal-ood-learning]] 的口径精修（含 Xste 推断标注）逐条核实无误后保留。
更新的页面：[[stgformer]], [[stg-attention]], [[source-stgformer]], [[log]]
ingest 报告：ingest-reports/2026-08-30-stgformer.md（复核补记节）

## [2026-08-30] ingest | Recipe for a General, Powerful, Scalable Graph Transformer (GraphGPS, Rampášek et al.)
raw/graphgps-rampasek-2022.pdf（pdftotext 抽取全文阅读）。版式核实：PDF 第 1 页有「36th Conference on Neural Information Processing Systems (NeurIPS 2022)」会议标识，venue 在 PDF 内核实为 NeurIPS 2022（抽取排版为 arXiv v4, 2023-01-15）。核心内容：三配方（PE/SE 嵌入 + local MPNN + global attention）组合成单个 GPS 层（Sec 3.3 Eq.1-4：MPNN 分支接边特征、注意力分支只接节点特征，输出求和过 2 层 MLP）；PE/SE 的 local/global/relative 分类（Sec 3.1 Table 1）；论文摘要自述首个 O(N+E) 图 Transformer（边特征排除出注意力以避免实例化 N×N 矩阵，Performer/BigBird 线性注意力 O(N) + MPNN O(E)，稀疏图 E=Θ(N)）；CSL 图与 Decalin 分子论证 MPNN 受 1-WL 限制需 PE/SE（Sec 3.2）；消融 Table 2（去 MPNN 分支 ZINC MAE 0.070→0.217；RWSE 分子图增益一致、SignNet+DeepSets 单项最佳；ZINC 无注意力增益归因于 cLogP/SA-score 局部子结构计数）；Table 3-6 基准（ZINC 0.070±0.004、PCQM4Mv2 验证 MAE 0.0858/19.4M 参数优于 GRPE/EGT/Graphormer、MalNet-Tiny 93.36%、LRGB 4/5 项优于全部基线）；论文自述局限（超参敏感、缺长程图数据集，Sec 5）。RWSE 专项：wiki 零提及（grep 证实），新建独立页，机制（m 步随机游走矩阵对角线，Fig 1/Table 1）、出处归因（Dwivedi et al. LSPE，即论文文献 [16]）、Table 2b 消融数字、RWSE-20/16 使用位置（Tables A.2/A.3/B.2）、复杂度口径（论文仅定性「相对较低计算代价」，无渐近记号）均以 PDF 为准。矛盾核对：[[over-smoothing-in-gnns]]「global attention 绕过迭代平滑」与论文 Sec 3.3 一致、[[wire]]「成对距离 RPE 无法与线性注意力兼容」与 Sec 3.1 一致，无矛盾触发，无 status 变更、无争议章节。并行安全：未触碰 stgformer/stg-attention/source-stgformer/detr 相关文件；index/log 为最后一步追加，Edit 冲突时重读重试。
创建的页面：[[graphgps]], [[rwse]], [[source-graphgps]]
更新的页面：[[wire]]（GraphGPS 骨干句补引注与链接，source_count 1→2）, [[source-2509-22259]]（GraphGPS wikilink，source_count 不变）, [[quest-attention]]（应用场景 GraphGPS 条目补链接与引注，source_count 1→2）, [[over-smoothing-in-gnns]]（缓解表 Graph transformers 行补 GPS 与引注，source_count 2→3）, [[topology-aware-graph-transformer]]（对比表补 GPS 行 + 引注，source_count 1→2）, [[index]], [[log]]
ingest 报告：ingest-reports/2026-08-30-graphgps.md

## [2026-08-30] ingest | End-to-End Object Detection with Transformers（DETR, Carion et al.）
raw/detr-carion-2020.pdf（pdftotext 抽取全文阅读）。版式核实：PDF 首页水印 arXiv:2005.12872v3 [cs.CV] 28 May 2020，全文无 ECCV 2020 等会议排版标识（"ECCV" 仅见于参考文献著录）、无 Springer/LNCS 版权声明——arXiv v3 preprint 版式，venue 未在 PDF 内核实。核心内容：论文将目标检测建模为 direct set prediction（Sec 1）；集合预测损失（Sec 3.1 式 1-2：固定 N 个预测、匈牙利算法求最优一对一匹配、∅ 类 log 概率项降权 10 倍、box loss = GIoU + L1 线性组合支持绝对坐标直接预测）；架构（Sec 3.2：CNN backbone + encoder 全局自注意力 + decoder 以 N 个 learned object queries 逐层并行解码、与原始 Transformer 自回归解码不同 + 共享 FFN + 各 decoder 层辅助损失）；实验（Sec 4/Table 1：COCO 2017，作者报告 DETR 42.0 AP / APL 61.1 / APS 20.5 与强化 Faster R-CNN-FPN+ 42.0 AP 相当、大目标占优小目标落后，DETR-DC5-R101 44.9；Table 2-4 消融：无 encoder −3.9 AP、去 FFN −2.3 AP、去 spatial pos enc −7.8 AP、GIoU 贡献大部分框性能；Fig 4：NMS 仅在浅 decoder 层有益，验证设计上免 NMS；Fig 5/7：query slot 区域/尺寸特化且无强类别特化（训练集无 >13 长颈鹿图像仍检出 24 只）；Table 5：panoptic DETR-R101 PQ 45.1（COCO val）、stuff 类优势、像素 argmax 免掩码对齐启发式）；论文自述局限（小目标、超长训练 schedule、训练/优化挑战，Sec 1/Sec 5）。矛盾核对：grep 证实 wiki 此前无任何 DETR 内容页与论断（log 中 "detr" 字样仅为 GraphGPS ingest 的并行安全声明），无矛盾触发，无 status 变更、无争议章节。谱系定位（wiki 组织口径，非论文声明）：DETR learned object queries + 逐 query 并行解码作为「learned query 解码」设计点的出处参照，与可学习 query 时序变体（TQN/temporal query/query-aggregate attention）及 NAR 解码页建立交叉链接。逐页判断后未修改：quest-attention（key 归一化主题）、pdformer（DFT 为模式记忆/匹配机制而非 learned query 解码）、traffic-forecasting（DETR 非交通方法，插入破坏分类口径）、graph-learning-as-self-attention 与 algorithm-unrolling（无机制交集）、masked-generative-modeling（迭代掩码解码与一次性并行集合解码范式不同）、query-aggregate-attention（Q 来自时间 token，仅从 detr/object-queries 侧单向链接）。并行安全：未触碰 stgformer/stg-attention/source-stgformer/graphgps 及 over-squashing 相关文件；index/log 为最后一步追加。
创建的页面：[[detr]], [[object-queries]], [[source-detr]]
更新的页面：[[tqn]]（新增「与可学习 Query 设计家族的关系」小节 + 引注，source_count 1→2）, [[temporal-query-technique]]（对比表补 DETR 行 + 表后机制句 + 引注，source_count 1→2）, [[ar-vs-nar-decoding]]（研究线偏好补视觉域 NAR 锚点条目 + 引注，source_count 3→4）, [[generative-style-decoder]]（NAR 一节补 DETR 并行解码对照句 + 引注，source_count 1→2）, [[index]], [[log]]
ingest 报告：ingest-reports/2026-08-30-detr.md

## [2026-08-30] lint | STGformer 未提交改动独立复核（Table I 例外格清单失全修复）
独立审查代理对 STGformer ingest 的未提交修正做逐数字复核（对照 raw/stgformer-nie-2024.txt）。核实无误、未改动的部分：效率句出处限定成立（100× 加速/99.8% GPU 内存降幅仅见摘要与引言贡献列表，Sec V 仅 Table I/II/III、Fig 5/6，无效率测量表/图与批量设置）；Sec IV-D FLOPs 公式 KC(|E|+N+T+NTC) 与 L(TN²C+NT²C)、参数 T=12/N=8600/d=32/K=3/|E|=201,363/L=3、比值 0.00131 与 99.869%、PEMS 节 0.2% 计算成本；Table I「平均 MAE 三子集均对比模型最低」与「全部指标一致优于 STAEformer」（3 子集 × 12 格全查）成立；Table II「较 STAEformer 三子集全部指标一致改进」（36 格全查）成立且 [[stgformer]] 的 4 个平均格例外清单完整；Table III 12 个平均格全部最低成立；一作 Hongjun Wang/通讯 Xuan Song 更正、著录与 venue 不确定性、Xste 推断标注、消融、机制四步、frontmatter（last_updated/source_count/confidence）、脚注使用/定义/目标页三方一致、wikilink 目标存在、[[index]] 三条目无「均最优」类过强表述；[[staeformer]]、[[large-scale-spatial-temporal-graph]]、[[spatio-temporal-ood-learning]]、[[traffic-forecasting]]、[[linear-attention-unified-framework]] 五页 STGformer 表述与 PDF 一致（归因措辞齐全），未动。修复（警告 1）：上一条 lint 条目与 ingest 报告声称 Table I 例外格「已在两页补全」，但 [[stgformer]] 与 [[source-stgformer]] 实际仅列 4 格，漏 SD h3 RMSE 24.96 vs 24.95、SD h6 RMSE 29.26 vs 29.24、BA h3 MAPE 12.72% vs 12.12%、BA h6 MAPE 15.12% vs 14.89%（对手均为 D2STGNN）；已在两页列全 Table I 全部 8 个例外格（LA 无例外格），[[source-stgformer]] 的 Table II 例外注记同步补全 BA STID（39.30 vs 39.73、21.68% vs 22.54%）与 SD STID MAPE（26.88% vs 27.54%），补全后 496 汉字仍在 300-500 区间。ingest 报告复核补记「修正 4」同步改为列举全部新增例外格；上一条 lint 条目中「现为 498 汉字」随页面实际字数更正为 496。外部论断抽查：arXiv:2407.10099 确为 3D 人体姿态估计的 STGFormer，Tong Nie 确为时空交通领域研究者，报告与日志的相关表述无误。
更新的页面：[[stgformer]], [[source-stgformer]], [[log]]
ingest 报告：ingest-reports/2026-08-30-stgformer.md

## [2026-08-30] lint-fix | DETR ingest 审查修复（对照 raw/detr-carion-2020.pdf 逐条核对）
独立审查代理对 DETR ingest 做逐数字核对（pdftotext 全文）。核实无误、未改动：集合预测损失与匈牙利匹配（式 1-2）、∅ 类 log 概率项降权 10 倍、匹配代价用概率而非 log 概率、GIoU+L1 框损失、Table 1（DETR 42.0/AP50 62.4/APS 20.5/APM 45.8/APL 61.1、86 GFLOPS/28 FPS/41M 参数其中 transformer 17.8M、Faster R-CNN-FPN+ 42.0/APS 26.6/APL 53.4、DETR-R101 43.5、DETR-DC5-R101 44.9）、Table 2-4 消融（−3.9/−6.0、+8.2/9.5、FFN −2.3、位置编码 32.8/−7.8/−1.3、GIoU −0.7、L1 −4.8）、Fig 4 免 NMS 验证、Fig 5（13 长颈鹿/检出 24）、Table 5（PQ 45.1、PQst 37.0、things mask AP 落后至多 8 mAP、test 46 PQ）、超长训练与 16 V100/3 天/batch 64 等表述均与 PDF 一致；论文无 first/首个自述（摘要仅 "We present a new method that views object detection as a direct set prediction problem"，引言仅 "This paper aims to bridge this gap"），wiki 各页亦未编造新颖性声明；object-queries 置换不变性论证与 Sec 3.2 原文逐句一致；venue 保持「未在 PDF 内核实」口径；frontmatter、脚注使用/定义/目标页三方一致、source_count 与唯一源数一致、index 三条目摘要与页面一致、wikilink 目标全部存在。修复（严重 1、警告 4）：[[detr]] 位置编码消融的 −1.4 行口径错误（原文称「sine 位置编码只在 decoder 输入传入一次」，Table 3 该行实为 sine spatial enc 与输出位置编码均只在输入传入一次的原 Transformer 方式）已改写；[[detr]] 与 [[object-queries]] 的 Fig 7 表述「每个 slot」改为「20 个（共 N=100）query slot」（论文图注：20 out of total N = 100 prediction slots）；[[detr]] Fig 3 句补论文原 hedge（"The encoder seems to separate instances"）；[[object-queries]]「为什么必须是可学习的」改为「为什么输入嵌入必须互异」并注明 learnability 非论文论证（论文仅论证输入必须互异；Table 3 所有模型均用 learned output positional encodings，未做 learned vs fixed 消融）；[[detr]] 消融五条、Query slot/Panoptic 两段、局限三条及 [[source-detr]] 贡献四条、局限一条补齐缺失的 [^src-detr] 引注；[[tqn]] TQ 用途句补 [^src-tqn]、对照段标注 wiki 组织口径、删「系统化」；[[detr]]「DETR 也常被引为…」改为 wiki 口径措辞、[[generative-style-decoder]] 删无依据的 "canonical" 标签、[[ar-vs-nar-decoding]]「代表例子」条目因紧跟论文自述归因予以保留。未触碰 stgformer/stg-attention/source-stgformer/graphgps 及 over-squashing 相关文件与条目。
更新的页面：[[detr]], [[object-queries]], [[source-detr]], [[tqn]], [[generative-style-decoder]], [[log]]

## [2026-08-30] ingest | Virtual Nodes Improve Long-term Traffic Prediction (Zhuang et al., arXiv:2501.10048v1)
raw/virtual-nodes-zhuang-2025.pdf（pdftotext 抽取全文阅读）。版式核实：水印 arXiv:2501.10048v1 [cs.LG] 17 Jan 2025、每页页脚 "A PREPRINT - JANUARY 20, 2025"，全文无会议排版标识（ICLR/ICML 仅见于参考文献著录），venue 未在 PDF 内核实，按 arXiv v1 预印本著录。核心内容：将 Virtual Nodes（连接全部真实节点的辅助节点，单层完成全图聚合、不改原图拓扑）引入 ST-GNN 长期交通预测，动机为 over-squashing（概念沿引 Alon & Yahav 2020）；机制为 semi-adaptive 邻接矩阵（Sec 4.2 式 6-9）：Aadapt = ReLU(E1E2ᵀ − E2E1ᵀ)（单向性依据引自 Wu et al. 2020，即 MTGNN）、阈值 r 剪枝、与距离矩阵 Adist 分块拼接，另设纯 adaptive 变体与 All-ones 基线；基座模型 STGCN（Sec 4.1）。论文报告：LargeST SD（716 节点、17,319 边、密度 0.0338、5min 采样、2019-2020 训练/测试 35,040 帧）上 12 种邻接配置中 Semi-10 V.N. 在全部 4 个 horizon 与 2 个平均列的 RMSE/MAPE 均最低（Table 2 逐格复核成立），75-100 分钟平均 RMSE 42.32/MAPE 0.1735 对距离基线 45.15/0.1827（−6.27%/−5.04%，论文自述，Sec 5.3）；敏感性分析 adaptive 全部不优于距离基线、semi 随 1→10 改善、10 最优、20 回落（Fig 6）；虚拟节点 3/8/10 连接最强且高权重集中于交叉口等交通活跃区域（Fig 7）。范围注记（页面内已注明）：仅 SD 子集与 STGCN 基座，更大规模与更多模型为论文自述未来工作（Sec 5.3/6）；实验步长 5-100 分钟，报告的长程改进区间为 75-100 分钟平均；最优虚拟节点数 10 为该实验设置下的结果。矛盾核对：grep 证实 wiki 此前无虚拟节点页面与论断（log 中 "virtual node" 字样出自 PriSTI ingest 记录文字，pristi.md 正文无命中，与本文无关），无矛盾触发，无 status 变更、无争议章节；large-scale-spatial-temporal-graph 的 LargeST 表（15min/2019）与本文 5min/2017-2021 为同基准不同配置，分立表述、未动原表。并行安全：未触碰 graphgps/rwse/source-graphgps/detr/object-queries/source-detr/over-squashing/source-over-squashing/fully-adjacent-layer 及 stgformer/stg-attention/source-stgformer、wire/quest-attention/over-smoothing-in-gnns/topology-aware-graph-transformer/source-2509-22259；over-squashing 页面由并行代理创建（本 ingest 期间出现），新页面 [[over-squashing]] 链接已按实际文件名核对一致；index/log 为全部工作的最后一步追加。
创建的页面：[[virtual-nodes-traffic]], [[source-virtual-nodes]]
更新的页面：[[traffic-forecasting]]（新增 Virtual Node Augmentation 小节 + 脚注，source_count 52→53）, [[stgcn]]（基座用途句 + 关联页行，2→3）, [[mtgnn]]（Aadapt 公式沿用句 + 相关页行，2→3）, [[graph-learning-layer]]（相关页行，结构性，source_count 不变）, [[gwnet]]（Legacy 谱系表行 + 相关页行，2→3）, [[large-scale-spatial-temporal-graph]]（SD 使用配置与主结果 + 相关页行，7→8）, [[index]], [[log]]
ingest 报告：ingest-reports/2026-08-30-virtual-nodes.md

## [2026-08-30] ingest | On the Bottleneck of Graph Neural Networks and its Practical Implications（over-squashing, Alon & Yahav）
raw/over-squashing-alon-2020.pdf（pdftotext 抽取全文阅读）。版式核实：PDF 每页页眉「Published as a conference paper at ICLR 2021」，venue 在 PDF 内核实为 ICLR 2021 会议论文；首页水印 arXiv:2006.05205v4 [cs.LG] 9 Mar 2021；作者 Uri Alon & Eran Yahav（Technion）。核心内容：提出 over-squashing——覆盖问题半径 r 需 K ≥ r 层，感受野 O(exp(K))（论文引 Chen et al., 2018），式 (2)(3) 求和把指数增长的信息压进固定长度向量，模型只学到短程信号（Sec 1/3）；与 RNN seq2seq 瓶颈类比（RNN 感受野线性增长 vs GNN 指数增长，Fig 1）；Tree-Neighbors-Match 合成基准（Sec 4.1/Fig 3：r=4 起 GCN 训练准确率 70%，r=5 起全部 GNN 无法完美拟合；GCN/GIN 最多完美拟合 r=3，GAT/GGNN 达 r=4；挤压量与长程本身解耦的控制实验见 Appendix A）；真实基准最后一层改 fully-adjacent layer（FA）验证瓶颈（Sec 4.2-4.4：QM9 六种 GNN 误差平均相对降 42%（Table 1/4）、NCI1 4.8%、ENZYMES 12%、VarMisuse SeenProj 88.4%/UnseenProj 83.8%（作者自述新 SOTA）；QM9 直径分析（平均 6.35±0.91、90 分位 8 vs K=8）排除 under-reaching 解释；Appendix B 消融：隐藏维度翻倍仅 −5.5%、All-FA +1520%、Penultimate-FA −45.2%、0.5×FA −31.5%）；组合下界（Sec 5/Eq 4-5：b^{f·d} > (m^r)!/(m!)^{m^r−1}，d=32 时最大 r=7、d=512 经验上最多拟合 r=7；论文称 combinatorial lower bound，为计数论证而非定理-证明，脚注 1 限定分析对 GCN/GIN 成立、GAT 类上界至多 +1）；与 under-reaching 分立且更紧（Sec 6）、与 over-smoothing 分立（Appendix E 两个构造性例子）。矛盾核对：grep 证实 wiki 此前无 over-squashing 页面与论断（log 中该词仅为并行代理的并行安全声明与 [[virtual-nodes-traffic]] 新页）；[[over-smoothing-in-gnns]] 既有论断与新源不冲突——论文不反驳 over-smoothing，只把其实证证据限定于短程任务并以假设口径（we hypothesize）提出长程问题的另一解释，不触发矛盾解决策略任何情形，无 status 变更、无争议章节。over-smoothing 区分处理：[[over-squashing]] 与 [[over-smoothing-in-gnns]] 两页各设显式区分章节互链，概念页用警告 callout 注明两现象不可混写；grep 复核全 wiki 无混写两概念的既有页面（[[graphgps]] 将二者与 1-WL 并列为不同限制，口径正确）。逐页判断后未修改：[[rwse]]（并行安全禁改，且结构编码与容量瓶颈无机制交集）、[[wire]]（图位置编码主题，无机制交集）、[[grin]]（其源不讨论 over-squashing，归因属无源推断）、[[centralized-message-passing]]（STOP 动机是 OOD 鲁棒性而非容量瓶颈）。遗留项：[[graphgps]] 正文提及 over-squashing 为纯文本未链 [[over-squashing]]，因并行安全禁改，建议后续 lint 补链。并行安全：未触碰 detr/object-queries/source-detr/graphgps/rwse/source-graphgps 及 stgformer 组文件；[[virtual-nodes-traffic]]/[[source-virtual-nodes]] 已由并行代理落定后仅在概念页补一条对向链接；index/log 为全部工作的最后一步追加；未执行任何 git add/commit/push。
创建的页面：[[over-squashing]], [[fully-adjacent-layer]], [[source-over-squashing]]
更新的页面：[[over-smoothing-in-gnns]]（新增「与 Over-Squashing 的区分」章节 + 引注，source_count 3→4）, [[topology-aware-graph-transformer]]（动机补 over-squashing 容量侧论证 + Related Pages + 引注，source_count 2→3）, [[over-squashing]]（创建后补 [[virtual-nodes-traffic]] 对向链接）, [[index]], [[log]]
ingest 报告：ingest-reports/2026-08-30-over-squashing.md

## [2026-08-30] lint-fix | GraphGPS ingest 审查修复（对照 raw/graphgps-rampasek-2022.pdf 逐条核对）
独立审查代理对 GraphGPS ingest 做逐数字核对（pdftotext 全文 + -layout 表格）。核实无误、未改动：GPS 层 Eq.1-4（MPNN 分支接节点+边特征/注意力分支只接节点特征/输出求和过 2 层 MLP、residual+BN 公式中省略）、PE/SE local/global/relative 六分类条目（Table 1/Fig 1）、「first」为摘要自述的 O(N+E) 归因、复杂度路径（排除边特征避免 N×N 注意力矩阵、线性注意力 O(N)+MPNN O(E)、稀疏图 E=Θ(N)）、196s vs SAN 883s（ogbg-molpcba、~6M 参数、同型号 GPU）、CSL/Decalin 论证及归因（[46][42][16][67]）、Table 2a/2b 全部数字、Table 3-6 全部基准数字（ZINC 0.070±0.004、MNIST 98.051、CIFAR10 72.298、PATTERN 86.685、CLUSTER 78.016、molhiv 0.7880/molpcba 0.2907/ppa 0.8015/code2 0.1894、PCQM4Mv2 验证 MAE 0.0858/19.4M、MalNet-Tiny 92.72%/93.36%、LRGB 五项）、「16 任务中 11 项超过所有对比 GT、8 项 SOTA」为 Sec 5 原话且 16=5+5+5+1、RWSE-20/16 使用位置（Tables A.2/A.3/B.2）、RWSE 复杂度仅定性无渐近记号（附录 A.3 墙钟时间含 PE precompute 列）、Sec 5 两条局限、NeurIPS 2022 会议标识与 arXiv v4 分立记录。修复（严重 3）：(1) 消融种子数——原「每项 4 个随机种子」与附录 A.2/B 不符（ZINC 与 CIFAR10 为 4 seeds，PCQM4Mv2 子集与 MalNet-Tiny 为 3 seeds），[[graphgps]]、[[rwse]]、[[source-graphgps]] 三处改为按数据集分列；(2) 消融数据集「CIFAR10 子集」——PDF 消融用完整 CIFAR10（Table 2 列头、附录 B「Ablation study on CIFAR10」），「子集」仅属 PCQM4Mv2，三页已改；(3) 内联引注缺失——[[graphgps]] 除首段外、[[source-graphgps]] 全文正文无 [^src-graphgps] 内联引注（仅「（Sec X）」节号），违反内联引用规则且 source_count: 1 无从核对，已按 wiki 惯例逐事实句补齐（graphgps 内联补至 33 处、source-graphgps 补至 7 处，均含底部定义）。修复（警告 4）：(a) [[rwse]]「GraphGPS 论文对……这一编码的命名」——论文未自称命名 RWSE（仅使用该名称，Table 1 归因 [16]），改为「使用的名称」并注明「论文并未自称首次命名」，[[graphgps]]/[[source-graphgps]] 相关页面句的「命名」同步删除；(b)「RWSE 对分子数据增益一致」把 Table 2b 图注的全数据集「一致增益」与 Sec 4.1「对分子数据更有益」合并改写，三处已分开归因（含 [[index]] rwse 条目）；(c) [[rwse]]「RWPE 基于随机游走特征」——raw/ 无 WIRE 原文不可核实，改为与 [[wire]] 记载一致口径（避免谱分解、稀疏图 O(N)）；(d)「三配方/三层配方」措辞（论文为「3 main ingredients」的 recipe）在 [[graphgps]]、[[source-graphgps]]、[[index]] 三处统一为「三要素配方」。修复（信息 2）：(i) [[graphgps]] local PE 补注论文 Fig 1（按行求和）与 Table 1（按列求和）自身不一致，分别归因；(ii) [[source-graphgps]]「MalNet-Tiny（5,000 节点图）」歧义改为「（最高 5,000 节点）Transformer 版」。补链（承接 over-squashing ingest 遗留项）：[[graphgps]] 首次提及的 over-smoothing/over-squashing 补 [[over-smoothing-in-gnns]]/[[over-squashing]] 链接（纯 wikilink，无新事实断言）。顺带修复：[[source-2509-22259]] source_count 0→1（正文 14 处 [^src-2509-22259]，既有不一致，本 ingest 曾触及该页）。核对保留：[[topology-aware-graph-transformer]] 悬空脚注修复 [^src-hifinite]→[^src-hifinet] 正确（页面定义与全 wiki 均用 hifinet）；[[over-smoothing-in-gnns]] GPS 行有 Sec 3.3 原文支撑（"allowing information to spread across the graph via full-connectivity"）；[[wire]]/[[quest-attention]] 增补表述各归其源；over-smoothing-in-gnns（现 4 源）与 topology-aware-graph-transformer（现 3 源）的 source_count 由并行 over-squashing ingest 更新，未触碰。修复后 [[source-graphgps]] 366 汉字在 300-500 区间；各页脚注使用/定义/目标页三方一致；wikilink 目标全部存在；source_count 与唯一源数一致。未触碰 stgformer/detr/virtual-nodes/over-squashing 组文件与其 index/log 条目；未执行 git add/commit/push。
更新的页面：[[graphgps]], [[rwse]], [[source-graphgps]], [[source-2509-22259]], [[index]], [[log]]

## [2026-08-30] lint-fix | Over-squashing ingest 审查修复（对照 raw/over-squashing-alon-2020.pdf 逐条核对）
独立审查代理对 Over-squashing ingest 做逐数字核对（pdftotext 全文）。核实无误、未改动：problem radius 定义与 K ≥ r / under-reaching（Sec 1/4.2）、感受野 O(exp(K)) 的 Chen et al. 2018 归因（Sec 3）、RNN seq2seq 瓶颈类比与线性/指数增长对比（Fig 1）、Tree-Neighbors-Match 结果（r=4 起 GCN 训练准确率 70%、r=5 起全部 GNN 无法完美拟合、GCN/GIN 最多完美拟合 r=3、GAT/GGNN 达 r=4，Fig 3；d=32）、挤压量与长程解耦的控制实验（Appendix A「Over-squashing or just long-range?」）、QM9 直径分析（平均 6.35±0.91、最大 10、90 分位 8 vs K=8，排除 under-reaching；10 层无改进）、组合下界 Eq 4-5 公式与 d=32 时最大 r=7、d=512 经验最多 r=7（Fig 4）、「combinatorial lower bound、非定理-证明」口径（Sec 5 全文无定理/证明环境；脚注 1 限定分析对 GCN/GIN 成立、GAT 类 r 上界至多 +1）、FA 层全部数字（QM9 六种 GNN 平均相对 −42%（Table 1/4）、NCI1 4.8%/ENZYMES 12% 及 GIN+FA +1.5%/+8.1%/+2.5%（Table 2）、VarMisuse 88.4%/83.8% 作者自述新 SOTA（Table 3）、消融 2×d −5.5%/All-FA +1520%/2×FA −43.3%/Penultimate-FA −45.2%/partial-FA −8.4%/−31.5%/−37.1%（Tables 5/6））、与 over-smoothing 分立（Appendix E 三节点完全图与 Tree-Neighbors-Match 两个构造性例子）与 Sec 1/6 假设口径（we hypothesize）、相关工作三条未命名瓶颈手段（Sec 6）、venue ICLR 2021（页眉核实）与 arXiv:2006.05205v4 水印。修复（严重 1、警告 1）：(1) [[source-over-squashing]] 正文无任何 [^src-over-squashing] 内联引注（仅节号），违反内联引用规则且 source_count: 1 无从核对——按 [[source-graphgps]] 修复先例逐事实句补齐 6 处（核心论点 2、证据 4 条各 1、局限 1），并补全 VarMisuse UnseenProj 83.8%；(2) [[topology-aware-graph-transformer]] 把控制实验的章节归到「Sec 4.1-4.2, Table 1/4」，控制实验实际在 Appendix A，已拆分归因（Appendix A；Sec 4.2, Table 1/4）。遗留项核对：[[graphgps]] 正文 [[over-squashing]] 补链已由并行 GraphGPS 审查代理完成并落库（见同日 GraphGPS lint-fix 条目），无遗留。frontmatter（last_updated 2026-08-30、type concept/technique/source-summary、source_count 2/1/1 与唯一源数一致、confidence medium 合规）、index.md 三条目摘要、ingest-reports/2026-08-30-over-squashing.md 清单均与实际一致；[[virtual-nodes-traffic]] 对向链接经核对属实（该页动机即 over-squashing 并已回链）；新改页面全部 wikilink 目标存在。未触碰 raw/ 及 stgformer/detr/virtual-nodes/rwse/wire 等并行代理文件；未执行 git add/commit/push。
更新的页面：[[source-over-squashing]], [[topology-aware-graph-transformer]], [[log]]

## [2026-08-30] ingest | Rethinking Attention with Performers（Choromanski et al., ICLR 2021）
raw/performer-choromanski-2020.pdf（pdftotext 抽取全文阅读）。版式核实：每页页眉 "Published as a conference paper at ICLR 2021"，venue 在 PDF 内核实为 ICLR 2021 会议论文；首页水印 arXiv:2009.14794v4 [cs.LG] 19 Nov 2022；作者 Choromanski、Likhosherstov、Dohan、Song、Gane 等 13 人（Google/Cambridge/DeepMind/Alan Turing Institute，前五人共同一作）。核心内容：FAVOR+ = FA（核化注意力 A(i,j)=K(qᵢ,kⱼ)、K(x,y)=E[φ(x)ᵀφ(y)]，按 Q′((K′)ᵀV) 结合律计算，O(Lrd) 时间/O(Lr+Ld+rd) 空间，Sec 2.2）+ OR+（softmax 核估计：sin/cos 三角特征无偏但核值趋 0 时 MSE 发散、负特征值破坏归一化，Lemma 2；正随机特征 PRF 无偏且 MSE 趋 0，Lemma 1/2；ORF 正交化对任意维度 d 降方差并给出严格更小的指数尾界，Theorems 2/3 与附录 Theorems 5/6；SMREG 为 softmax 核通用下界，Theorem 1；投影数 m 只依赖 d/ε/R 不依赖 L，Theorem 4；因果注意力 prefix-sum，Appendix B.1）。作者报告：V100 反向传播近线性时间接近 OPT 线（Fig 3）、正交/正特征降近似 MSE（Fig 4）、PG-19 三角特征不稳定需正特征+重采样才匹配 Transformer（Fig 5）、36 层 TrEMBL 上 Reformer/Linformer 显著掉点且 ReLU 核 Performer test acc (U) 31.58/(B) 36.09 vs Transformer 30.80/33.32、OOD 两集略低（Table 2；正文「softmax 近似同精度」与表格数字分别归因）、ImageNet64 L=12288 上 Performer/6 层≈Reformer/12 层（Fig 7）、附录转引 LRA 自述在速度 >100 examples/sec 可扩展方法中分数最高（Fig 19）、Linear Transformer (elu+1) 在 ProGen 设置梯度爆炸（D.4）。论文自述局限：固定 m 无法近似无限长序列 hard attention（Appendix F.6）、近似误差被 Lipschitz 放大故迁移需小量微调（Sec 4.3/Fig 14）、ORF 要求 m≤d（Sec 2.4）。命名细节：附录 A.3/A.4 规定无后缀 "Performer" 默认指 generalized ReLU 核设置、softmax 近似标 "Performer-SOFTMAX"，[[wire]]/[[graphgps]] 所用 "ReLU Performer" 即前者（新页已注明）。矛盾核对：grep 证实全 wiki 无既有 Performer 机制论断与 PDF 冲突（[[graphgps]]「Performer 低于全秩但可扩展」、[[wire]] 实验数字均归各自源；[[urbanpg]] 的「sin/cos 编码」为对 UrbanPG 论文的转述，与 Performer 主张正特征的差异属转述口径而非事实矛盾，在 [[positive-random-features]] 按来源分立归因），无矛盾触发、无 status 变更、无争议章节。逐页判断后未修改：[[stg-attention]]（用户指定只读不改）、[[traffic-forecasting]]/[[gwnet]]/[[large-scale-spatial-temporal-graph]]（并行代理未提交改动范围，PRF 链接补全留待 lint）。并行安全：未触碰 over-squashing/virtual-nodes/graphcast/stgformer/detr/rwse 组文件；index/log 为全部工作的最后一步追加；未执行 git add/commit/push。
创建的页面：[[performer]], [[positive-random-features]], [[source-performer]]
更新的页面：[[long-sequence-feature-extractor]]（补 PRF 机制引用+链接，source_count 1→2）, [[linearized-spatial-convolution]]（同上，1→2）, [[linear-attention-unified-framework]]（相关页条目+引用，2→3）, [[bigst]]（Performer 链接+关联行）, [[source-bigst]]（Performer 链接）, [[wire]]（首现链接+相关页行）, [[urbanpg]]（Performers 链接+相关页行）, [[spectral-kernel-linear-attention]]（链接+相关页行）, [[graphgps]]（首现链接+相关页行）, [[source-graphgps]]（链接）, [[mage]], [[linear-adaptive-graph-learning]], [[ragc]]（PRF 链接）, [[index]], [[log]]
ingest 报告：ingest-reports/2026-08-30-performer.md

## [2026-08-30] lint-fix | Virtual Nodes ingest 审查修复（严重 0、警告 3、信息 2）
独立审查代理对 Virtual Nodes ingest 做逐数字核对（pdftotext 全文 + -layout 表格）。核实无误、未改动：Aadapt = ReLU(E1E2ᵀ − E2E1ᵀ)（Sec 4.2 式 6）、单向性依据引自 Wu et al. 2020（即 MTGNN）且页面注明「论文未明言沿用 MTGNN 公式」、阈值 r 剪枝（式 7）与 Adist 分块拼接（式 8-9）、Table 2 逐格复核 Semi-10 V.N. 在全部 6 列 × RMSE/MAPE 共 12 格均为 12 配置最低、75-100 分钟平均 42.32/0.1735 vs 距离基线 45.15/0.1827（−6.27%/−5.04%，Sec 5.3 论文自述）、范围限定（仅 SD 子集与 STGCN 基座、实验步长 5-100 分钟、长程改进区间为 75-100 分钟平均、最优 VN 数 10 为该设置结果，Sec 5.3/5.4/6）、over-squashing 动机归因（摘要/Sec 2.3/3.1，未与 over-smoothing 混写）、LargeST 5min/2017-2021（Table 1）与 large-scale 页既有 15min/2019 表分立、venue 未在 PDF 内核实口径保持、SD 训练/测试 35,040 帧与 5 分钟采样口径不符已按 wiki 观察口径注明（2019-2020 两年应为 210,528 帧）。修复（警告 3，均在 [[virtual-nodes-traffic]]）：(1) 「已有多项工作将 ST-GNN 的长期预测归为受限场景」改为论文原口径「此前研究主要将 ST-GNN 用于短期预测（5 分钟粒度下通常不超过 60 分钟 horizon）」（Sec 2.3）；(2) 敏感性段补注论文自身出入——Sec 5.4/Fig 6a 自述 adaptive 配置全部 horizon 不优于距离基线，但 Table 2 中 Adaptive-20 在 H15/H20 两格 MAPE（0.1782/0.1834）略低于距离基线（0.1791/0.1839），按「正文与表格不一致分别归因」规则补注；(3) 可解释性段「与全网多数区域的连接最强」改为与原文一致的「与大量真实节点存在显著更强的连接（其中虚拟节点 8 最强）」（Sec 5.5 "significant connectivity with a wide range of real nodes"）。修复（信息 2）：(1) [[large-scale-spatial-temporal-graph]] 「以 5 分钟采样、2017-01-01 至 2021-12-31 的数据使用 SD 子集」易误读为实验使用全部跨度，改为注明 Table 1 为数据集时间跨度、实验训练/测试实际使用其中 2019-2020 年数据；(2) ingest-reports/2026-08-30-virtual-nodes.md 三处描述与实际不符——traffic-forecasting 实为 52→54、gwnet 实为 2→4（两页旧 frontmatter 均已落后于实际引注数，ingest 后新值与正文唯一源数一致，页面本身无需改动）、source-summary 字数实为 402 汉字（原记 384，仍在 300-500 区间）。引用/结构核对：[^src-virtual-nodes] 在 7 个页面使用/定义/目标页三方一致；source_count（2/1/54/3/3/2/4/8）与各页实际唯一源数逐一相符，无悬空无冗余脚注；confidence medium 符合 source_count≤2 及仓库 source-summary 先例（[[source-graphgps]]/[[source-over-squashing]] 同为 medium）；index.md 两条目（Sources/Techniques continued 块）与本论文 log ingest 条目已随 947fe56 入库、内容核对属实；ingest 报告创建/修改/未修改清单与 git 实际一致；全部 wikilink 目标存在（含单向出链 [[over-squashing]]/[[graphgps]]/[[over-smoothing-in-gnns]]/[[stgformer]]，[[over-squashing]] 已有对向链接）。并行安全：未触碰 GraphCast/Performer/STGformer/DETR/GraphGPS/Over-squashing 组文件；未执行 git add/commit/push。
修改的页面：[[virtual-nodes-traffic]], [[large-scale-spatial-temporal-graph]]
修改的报告：ingest-reports/2026-08-30-virtual-nodes.md

## [2026-08-30] ingest | GraphCast: Learning skillful medium-range global weather forecasting（Lam et al., Google DeepMind）
raw/graphcast-lam-2022.pdf（pdftotext 抽取全文阅读）。版式核实：首页水印 arXiv:2212.12794v2 [cs.LG] 4 Aug 2023，全文无 Science 期刊排版标识（正文 "Science" 字样仅属参考文献著录），Science 著录未在 PDF 内核实，按 arXiv v2 preprint 著录。核心内容：直接从 ERA5 再分析数据训练的 MLWP；encode-process-decode GNN（36.7M 参数，编码器/解码器各 1 层 GNN、处理器 16 层不共享）在 multi-mesh 上消息传递——icosahedron 6 次细分（M0 12 节点→M6 40,962 节点/81,920 面），M0–M6 全层级边叠加共 327,660 条 mesh 边（M6 自身 245,760），Grid2Mesh 1,618,746 条（0.6×M6 最长边截断）、Mesh2Grid 3,114,720 条（含点三角面三顶点），Table 4/Supp Sec 3.3；输入当前+6h 前两状态预测下一状态、自回归滚动 10 天 0.25°（721×1440 格点、227 变量/点、474 输入特征/点，Supp Sec 3.3）；层加权 MSE、AR 步数课程 1→12（6h–3d），39 年（1979–2017）数据、32 块 TPU v4 约 4 周，单卡 10 天预报不足 60 秒（Supp Sec 3.2/4）。验证协议：ERA5 与 HRES-fc0 分立真值、仅评 06z/18z 起报对齐 +3h 同化前瞻、69 组合×20 时效=1380 目标、排除总降水（Supp Sec 5）；作者报告 90.3% 目标 RMSE 优于 HRES、显著（p≤0.05，n∈{729,730}）89.9%（Fig 2d）、z500 skill score +7–14%（Fig 2a–c）、平流层例外（排除 50/100 hPa 后 99.7%，Supp Sec 7.2.2）、双方最优模糊化对照 88.0%（Supp Sec 7.4）、vs Pangu-Weather 99.2%/252 目标（Supp Sec 6）；气旋路径配对 18h–4.75d 显著（Fig 3a-b，IBTrACS 真值）、ivt 短时效约 25%（Fig 3c）、极端温度 5/10 天 P-R 更优而 12h HRES 更优（Fig 3d）；数据时效四变体（Fig 4，作者以 speculate 口径陈述）；multi-mesh 消融：仅 M6 边的消融模型证实多级边为位势短时效优势的必要结构（Supp Sec 7.3.1/Fig 29）。论文自述局限（确定性预报/MSE 模糊化表达不确定性、0.25°/37 层/6h vs HRES 0.1°/137 层/1h 的分辨率差距、模型家族口径、依赖 NWP 同化再分析数据、定位为补充而非替代）与审稿式批评分立，未补写论文外数字。矛盾核对：grep 全 wiki 的 GraphCast 提及页逐页判断——既有论断（cirt.md「仅做局部消息传递」、circular-patching「无投影」、masked-generative-modeling「自回归逐 token 串行」、subseasonal-to-seasonal-forecasting「迭代扩展 S2S 累积误差」等）均为他人论文对比口径，与 PDF 内容无冲突，无矛盾触发、无 status 变更、无争议章节。并行安全：未触碰 virtual-nodes/over-squashing/graphgps/rwse/detr/performer/stgformer 组文件及 raw/；index/log 为全部工作最后一步追加；未执行 git add/commit/push。
创建的页面：[[graphcast]], [[multi-mesh-representation]], [[source-graphcast]]
更新的页面：[[precipitation-nowcasting]]（补 [^src-graphcast] 引注+链接，source_count 4→5）, [[spherical-geometry-inductive-bias]]（GraphCast 条目拆分归因+链接，1→2）, [[storminsight]]（GraphCast/multi-mesh 链接）, [[circular-patching]]（表行链接+相关页）, [[cirt]]（表头与 vs 条目链接+相关页）, [[subseasonal-to-seasonal-forecasting]]（两处链接+相关页）, [[uniextreme]]（两处链接）, [[source-uniextreme]]（链接）, [[source-climatear]]（链接）, [[source-cirt]]（链接+相关页）, [[masked-generative-modeling]]（表行链接）, [[generative-time-series-forecasting]]（链接）, [[weather-foundation-model]]（相关页条目，纯导航）, [[index]], [[log]]
ingest 报告：ingest-reports/2026-08-30-graphcast.md

## [2026-08-30] lint-fix | Performer ingest 审查修复（严重 1、警告 1、信息 1）
独立审查代理对 Performer ingest 做逐条核对（pdftotext 全文 + -layout 首页复核）。核实无误、未改动：FA 复杂度 O(Lrd) 时间/O(Lr+Ld+rd) 空间（Sec 2.2）、注意力矩阵 O(Ld²log d) vs LSH O(Ld²log L)（Sec 2.1）、Lemma 1 恒等式与 SMm^+/SMm^hyp+ 构造、Lemma 2 三条 MSE 闭式（SM(x,y)→0 时 trig→∞、正特征→0、hyp+ 优于两倍特征数的 SMm^+）、SMREG 构造（√d·ω/‖ω‖、Haar 测度）与 Theorem 1 通用下界（inf ≥ 1−2/d^(1/3)+o(d^(−1/3))、sup ≤ 1、d≥2 无需 L∞ 条件即 Areg ≤ A）、Theorem 2 显式 gap（2(m−1)/(m(d+2)) 项）、Theorem 3 与附录 beautiful functions 框架 Theorems 5/6（F.4，Theorem 2/3 为特例）、Theorem 4 仅定性转述（m 依赖 d/ε/R 不依赖 L，抽取公式损坏属实，页面未补写公式）、prefix-sum O(L) 步/O(log L) 并行深度（B.1）、Algorithm 1 O(Lmd)（B.3）、R-ORF/H-G-ORF 变体参数（B.2）、命名约定（附录 A 开头说明：无后缀 "Performer" 默认 generalized ReLU 核 256 特征、softmax 近似标 "Performer-SOFTMAX"）、Table 2 全部数字（UNI 30.80/31.58、BID 33.32/36.09/33.00、OOD 19.70/18.44 与 25.07/24.10；正文「softmax 近似同精度」与表格数字分立归因）、Sec 4.1-4.5 与附录 D 数字（V100 (8,6,2048,512)、L=4096/d=16、LM1B 初始 0.07、ImageNet64 100K 步 3.67/3.69/3.67 BPD、拼接 TrEMBL L=8192 约 19% vs 约 24%、Performer/6 层≈Reformer/12 层、约 2 倍快、Linear Transformer elu+1 梯度爆炸含 125K 步、LRA >100 examples/sec 作者自述口径）、论文自述局限（F.6 hard attention 及「实验长度内未显现」、Lipschitz 放大 Sec 4.3/Fig 14、m≤d Sec 2.4/B.2、trig 不稳定与重采样）、结论 "to our knowledge the first" 归因、venue ICLR 2021（页眉核实）与 arXiv:2009.14794v4、[[urbanpg]]「sin/cos 编码」转述口径分立归因。修复（严重 1）：[[source-performer]] 「前五人共同一作」为事实错误——PDF 首页 Choromanski/Likhosherstov/Dohan/Song/Gane/Sarlos/Hawkins/Davis 共 8 位作者行带 ∗（脚注 "Equal contribution"），改为「前八人共同一作」；本 log 上方 ingest 条目中同一错误按 log 仅追加原则不回改，以此条为准。修复（警告 1）：[[performer]] 命名细节章节归属——命名约定出自附录 A 开头说明（A.1 之前），A.3/A.4 仅给 softmax/generalized 两组默认超参，引注从「（Appendix A.3/A.4）」改为「（命名约定见附录 A 开头说明，两组默认超参见 A.3/A.4）」。修复（信息 1）：[[positive-random-features]] 末句「秩上限（≤ 特征维）是表达力约束」在 Performer 论文无对应论断且无引注，改为指向 [[spectral-kernel-linear-attention]] 推导的指针句（结构性句子免引注）。引用/结构核对：[^src-performer] 在 6 个页面使用/定义/目标页三方一致；source_count 逐页核对（performer 3、positive-random-features 2、source-performer 1、long-sequence-feature-extractor 2、linearized-spatial-convolution 2、linear-attention-unified-framework 3）与正文唯一源数相符；[[source-performer]] 368 汉字在 300-500 区间；confidence medium（核心论断单一源文件、无反驳）合规；修改页 frontmatter（last_updated 2026-08-30、type 合法）核对无误；index.md 三条目摘要与页面内容一致（条目内容随 947fe56 入库、页面改动随 7c9bd59 入库，内容本身核对属实）；ingest-reports/2026-08-30-performer.md 创建/修改/未修改清单与 git 提交一致；全部 wikilink 目标存在；[[urbanpg]] 的 3 个既有悬空链接（[[flashst]]/[[stid]]/[[personalized-context-prompt]]）核实属实，属既有遗留非本次引入，未修（超范围）。并行安全：未触碰 GraphCast/Virtual Nodes/Over-squashing 组文件；未执行 git add/commit/push。
修改的页面：[[source-performer]], [[performer]], [[positive-random-features]]

## [2026-08-30] lint-fix | GraphCast ingest 审查修复（严重 1、警告 1、信息 3）
独立审查代理对 GraphCast ingest 做逐数字核对（pdftotext 全文）。核实无误、未改动：架构数字（编码器/解码器各 1 层 GNN、处理器 16 层不共享、36.7M 参数、6h 步长、0.25°/721×1440/227 变量、474 输入特征、AR 课程 1→12、32 TPU v4 约 4 周、单卡 60 秒内，正文/Supp 3.2/3.3/4）；结果数字（90.3%/1380 与显著 89.9% p≤0.05 n∈{729,730}（Fig 2d 上文正文）、z500 +7–14%（Fig 2a–c）、排除 50/100 hPa 后 96.9%/99.7%、模糊化对照 88.0%（Supp 7.4）、vs Pangu 99.2%/252 目标（Supp 6）、气旋 18h–4.75d 配对显著、ivt 25%/10%、极端温度 top 2% P-R 5/10 天优而 12h HRES 优（Fig 3）、数据时效四变体（Fig 4，speculate 口径））；multi-mesh 数字（M0 12 节点→M6 40,962 节点/81,920 面、multi-mesh 边 327,660（M6 自身 245,760）、Grid2Mesh 1,618,746（0.6×M6 最长边、保证每格点至少一连）、Mesh2Grid 3,114,720（含点三角面三顶点）、16.4%/6.5% 边长差异（Supp 3.3 脚注 4）、低层级节点为长程通信 hub、Supp 7.3.1 消融三条结论与 Fig 29）；「90.3% 优于 HRES」口径与原文一致（RMSE skill scorecard 上 1380 目标的 90.3%，69 组合×20 时效与 227 变量关系已交代）；「补充而非替代」等论文自述定位如实（Conclusions 原文措辞逐句核对）；7 人共同一作、arXiv:2212.12794v2/2023-08-04 与 Science 未核实口径保持；无 operational/SOTA 表述、无营销词。修复（严重 1）：[[precipitation-nowcasting]] 脚注已定义 [^src-graphcast] 且 source_count 已改 5，但正文无任何内联引用（ingest 报告与上方 ingest log 均声称已补引注，实际 diff 只加了链接）——在「已在中程超越 NWP」子句后补 [^src-graphcast]（[[graphcast]] 论文 90.3% 目标 RMSE 优于 HRES 直接支撑），使 source_count 5、脚注使用/定义/目标页三方一致。修复（警告 1）：[[graphcast]] 「论文将 MLWP 定位为替代路线」与论文结论「不应被视为替代、而是补充」措辞冲突，改为「另一条路线」。修复（信息 3）：(1) [[graphcast]]/[[source-graphcast]] 平流层排除 96.9%/99.7% 的出处从「（Supp Sec 7.2.2）」改为「（正文；平流层定位分析见 Supp Sec 7.2.2）」——数字出自正文，论文在该处指向 Supp 7.2.2 的只是平流层定位与损失权重分析；(2) [[graphcast]] 降水排除出处从「（Supp Sec 1.2/5）」改为「（正文 Verification methods；另见 Supp Sec 1.2/5）」——排除理由在正文；(3) [[graphcast]] 极端温度条「12h HRES 更好（与 2t skill score 接近零一致，Figure 3d）」图号归位——skill score 接近零出自 Figure 2d，P-R 曲线才是 Figure 3d，改为「P-R 曲线（Figure 3d）…论文注这与 2t skill score 接近零一致（Figure 2d）」。引用/结构核对：[^src-graphcast] 在 5 个页面使用/定义/目标页三方一致（graphcast、multi-mesh-representation、source-graphcast、precipitation-nowcasting、spherical-geometry-inductive-bias）；source_count 逐页核对（graphcast 1、multi-mesh-representation 1、source-graphcast 1、precipitation-nowcasting 5、spherical-geometry-inductive-bias 2、其余补链接页 source_count 未动）与正文唯一源数相符；confidence medium/source_count 规则合规；[[source-graphcast]] 371 汉字在 300-500 区间且含内联引注（对照 [[source-graphgps]]/[[source-over-squashing]] 先例）；仅补链接的 11 页均未新增引注（他人对比口径保持原引用，含 [[cirt]] 表中 37M 为 CirT 原文口径不动）；被改页 last_updated 均为 2026-08-30、type 合法；index.md 三条目（Sources/Techniques continued 块）摘要与页面内容一致；log 的 GraphCast ingest 条目已随 6321cca（Performer 提交）入库，属并行提交夹带，条目内容核对属实且引注描述经本次修复后成立；ingest 报告创建/修改清单与 git 实际一致；全部 wikilink 目标存在，三个新页面均有充分入链。并行安全：仅改 GraphCast 相关内容，未触碰 Performer/Virtual Nodes 文件及其 index/log 条目；log 追加为最后一步；未执行 git add/commit/push；未修改 raw/。
修改的页面：[[precipitation-nowcasting]], [[graphcast]], [[source-graphcast]]

## [2026-08-30] ingest | TriAttention: Efficient Long Reasoning with Trigonometric KV Compression（Mao et al., ICML 2026）
raw/triattention.pdf（pdftotext 抽取全文阅读）+ raw/triattention-openreview.md（用户提供的 OpenReview 页面存档，forum 0tgzJK50Jz，Submission 10803）。版式核实：PDF 首页水印 arXiv:2604.04921v1 [cs.CL] 6 Apr 2026，无会议排版标识，按 arXiv v1 preprint 阅读；venue 由 OpenReview 记录确认为 ICML 2026 regular，Decision: Accept (regular)（Program Chairs, 2026-04-30，页面显示 Published 2026-05-01），4 位评审 5/4/4/4（7qmr 5；S1NU/gCHe/Ct9M 4），meta 评论称 rebuttal 后一致正面。前三位作者共同一作（Weian Mao/Xi Lin/Wei Huang，脚注 Equal contribution）。核心内容：KV cache 压缩的 pre-RoPE 路线。观察（Q/K concentration，§3.1）：pre-RoPE 空间中多数头的 Q/K 向量集中于固定非零中心、跨位置/内容稳定，MRL R=‖E[q]‖/E[‖q‖]（方向统计量，逐频带 R_f），Qwen3-8B 1152 头绝大多数 R→1，Math/Coding/Chat 三域 mean MRL 0.977–0.980、约 90% 头 R>0.95（§3.3），MLA（GLM-4.7-Flash，940 头）R>0.95 占 96.6% vs GQA 84.7%（附录 I）；作者在 rebuttal 中说明现象最初在数学数据上观察到、后在 code/对话数据验证成立（仅见于 OpenReview）。机制（§3.2/附录 B）：RoPE logit 精确式 Σ_f ‖q_f‖‖k_f‖cos(ω_f Δ+φ_f)，集中时用中心替换得只依赖 Q-K 距离 Δ 的三角级数（式 3/17，a_f、b_f 由中心决定；RoPE 频率为几何级数而非调和级数，论文称原理类似 Fourier synthesis），距离偏好可由中心预测——不同中心产生不同 attention-vs-distance 曲线，近距成峰（局部）与远距成峰（sink 型）并存；验证（§3.3/式 4-5）：对数间隔距离上预测 logit 与实际 logit 的 Pearson 相关，Qwen3-8B 第 1 层第 1 头 r̄=0.72（论文称避免 cherry-picking），三模型族（Qwen3/Qwen2.5/Llama3）r̄ 分布峰值 0.6–0.9、均值 >0.5。方法（§4）：S_trig（式 6，Q 中心代理未来 query 按位置打分）+ S_norm（式 8-9，(1−R_f)·E[‖q_f‖]·‖k_f‖=（E[‖q_f‖]−‖E[q_f]‖)·‖k_f‖，集中弱时范数补位），总分离线在几何间隔未来偏移集 D={1,2,4,…,2^16} 上平均（式 11）；每 128 token 触发一次超预算才剪枝的 top-B 剪枝（遵循 R-KV 协议，默认预算 2048；DS-Llama/MATH 500 用 512）；GQA 下逐 query 头 z-score 归一后取 max 聚合（式 12-13）；校准 50k–960k token 稳定（45.4–45.8%）、Google 首页 HTML 46.2% ≈ ShareGPT 46.7%（Table F）、coding 校准→reasoning 测试与同域相当（Table 3C）。结果（论文报告口径）：Table 1 AIME24/25 同预算下四模型（Qwen3-8B 42.1/32.9 vs Full 57.1/40.8、R-KV 25.4/17.5、SnapKV 34.6/20.0；DS-Llama 33.8/19.6；DS-Qwen 42.5/30.0；GPT-OSS-20B 59.2/49.2）均为压缩方法最优；AIME25 同精度 40.8% 时吞吐 2.5×（563.5 vs 222.8 tok/s）或 KV 内存 10.7× 缩减（预算 3072 vs 32k），MATH 500 同精度档 6.3×（1405.2 tok/s，预算 1024，68.4 vs 69.6）（Table 4）；vs R-KV 同精度预算减半且吞吐 +85%、同预算 MATH 500 +8.0/AIME24 +15.4pp（Table 5）；预算扫描 512–4096 全档优于 R-KV，AIME25 预算 4096 得 43.3% 超 Full Attention 40.8%（Fig 5）；自建递归状态查询基准（DFS 模拟、栈完全匹配，步数 6–20、每档 80 样本、预算 2048）depth≤16 与 Full 相当、R-KV depth 14→16 从约 61% 骤降至 31%（§5.2.2/附录 C）；消融去 S_trig 42.1→18.8（AIME24，Table 3A）、去 S_norm 45.8→40.4（正文）、去 (1−R_f) 加权 41.3/28.7 vs 42.1/32.9（Table 3B）、偏移上限 128→4096 增益 41.7→48.8、几何间隔 45.8 vs 线性 28.7（Table E）；附录 E–F：LazyEviction 官方框架 AIME24（DS-Qwen-7B）10/20/30% 预算 40.0/43.3/46.7 全档高于 LazyEviction（33.3/40.0/43.3）、30% 追平 FullKV 46.7，LongBench 16 子任务平均 48.1（16 项中 11 项最优，Full 47.2、Ada-KV+SnapKV 45.6，H2O 可运行 12 子任务中 10 项被胜出），RULER 66.1（SnapKV 55.6、StreamingLLM 61.1）；部署演示 Qwen3-32B AWQ INT4 单张 RTX 4090 跑 OpenClaw 多轮 agent，Full Attention OOM、TriAttention 完成（附录 J）。评审动态：初始批评（评测域窄、基线缺 LazyEviction/Ada-KV、校准敏感性、偏移集未消融、Ct9M 质疑未利用语义重要性）由 rebuttal 补实验回应，多数并入 arXiv v1 附录 E–I；仅见于 rebuttal 的论断——语义重要 token（实体名/标点/话语标记）key 范数系统性偏大——已在 [[source-triattention-openreview]] 注明出处层级；S1NU 对多轮交互/任务混合场景保持部分保留；chairs 参考文献自动核查标记 Hong et al. 2024 与 Su et al. RoFormer 2024 两条「作者无法核验」（本 wiki 的 [[source-roformer]] 著录不受影响）。论文自述局限（附录 A）：三角级数与剪枝无专门 kernel（列为首要后续工作）、评测拟扩展 coding/agentic、head-specific 预算未来工作。内部不一致如实记录：Table 1/3A 报 AIME24（Qwen3-8B，预算 2048）42.1%，而附录消融（S_norm 正文、Table E、Table F）同配置报 45.8%，论文未解释，wiki 两组数字分别归因、未择优采用。矛盾核对：grep 全 wiki 无既有 KV cache 压缩/Q/K 集中/attention sink 论断（此前 KV cache 字样仅散见于 sundial/factost/terra 等页的无关语境），无矛盾触发、无 status 变更、无争议章节；[[rope]] 的「长期衰减」为 RoFormer 内积上界论证，与本文「部分头远距成峰」分属上界主张与经验偏好，不构成矛盾，未并置。命名辨析：论文 related work 引用的 QUEST（Tang et al. 2024, query-aware sparsity）与 wiki 既有 [[quest-attention]]（Query-modulated Spherical Attention, ICLR 2026）同名不同文，为避免混淆本次新页面均未链接 quest 组页面（另注：index 中 [[source-quest]]/[[quest-attention]] 条目摘要与文件实际内容不一致，属既有遗留，未动、超本次范围）。并行安全：未触碰 quest/stgformer/performer/graphcast/virtual-nodes 等既有组文件；index/log 为全部工作最后一步追加；未执行 git add/commit/push；raw/ 仅新增两文件、未修改既有文件。
创建的页面：[[source-triattention]], [[source-triattention-openreview]], [[triattention]], [[qk-concentration]], [[attention-distance-preference]], [[kv-cache-compression]], [[attention-sink]]
更新的页面：[[rope]]（后续发展补 pre-RoPE 几何条目 + 相关页面 3 链接 + [^src-triattention]，source_count 3→4）, [[context-window-extension]]（新增相关页面链接 [[kv-cache-compression]]，纯结构性，source_count 不变）, [[index]], [[log]]
ingest 报告：ingest-reports/2026-08-30-triattention.md

## [2026-08-30] ingest | JitRL: Just-In-Time Reinforcement Learning — Continual Learning in LLM Agents Without Gradient Updates（Li et al., NUS, ICML 2026）
raw/jitrl.pdf（pdftotext 抽取全文阅读，27 页含附录 A–R）。版式核实：PDF 首页水印 arXiv:2601.18510v3 [cs.LG] 8 Jun 2026，首页直接印有 "Proceedings of the 43rd International Conference on Machine Learning, Seoul, South Korea. PMLR 306, 2026"——camera-ready 版式，venue 从原文核实为 ICML 2026，无需 OpenReview。作者 8 人（Yibo Li/Zijie Lin/Ailin Deng/Xuan Zhang/Yufei He/Shuo Ji/Tri Cao/Bryan Hooi），NUS，通讯 Shuo Ji。核心内容：免训练 LLM agent 持续学习框架，[[test-time-policy-optimization]] 的代表实现。机制三组件（§4/附录 A）：(1) 记忆构建——非参数记忆 M={(s_i,a_i,G_i)}，G_t=Σ_{u=t}^T γ^{u-t} r_u（式 3），逐步奖励 r_t 由 LLM Evaluator 于 episode 末回看整条轨迹产生（WebArena −3..+3 含确定性评级、Jericho 按游戏奖励尺度校准，[[reflective-stepwise-reward]]）；状态抽象原则"功能等价状态→相似表示"，WebArena 用正则化 URL（ID→占位符实现跨实例迁移）+局部动作历史，Jericho 用 [State: 名词][Action: 动词] 压缩 + [SUMMARY]/[PROGRESS]/剪回路 [LOCATION] 层级上下文（§4.1/附录 F）；(2) 测试时价值估计——Jaccard 相似度 top-k 邻域（WebArena 两级：URL 过滤→有效状态 Jaccard；Jericho 状态/历史双索引 0.75/0.25 加权 + Jaccard 过滤），V̂=邻域 G 均值（式 4）、Q̂=动作匹配子集均值（式 5）、未见动作以概率 λ 给 V̂+α/|N(s)| 乐观 bonus 否则置 0（式 6，[[exploration-vs-exploitation]] 的测试时实例）、Â=Q̂−V̂（式 7）；(3) 策略更新——候选集扩充 C=C_LLM∪{检索动作}（基 logit 置 0，式 23；WebArena 动作语义归一化 ID→accessibility tree、Jericho 约束合法动作集）、闭式加性更新 z'=z+βÃ（式 10/12，Ã=A/(max|A|+ε) 式 25）；黑盒模型两种 logit 提取：Token-level（编号 token log-prob）与 Verbalized（0–100 置信度转 logits）。理论三定理（§4.4/附录 B–D，[[kl-regularized-policy-optimization]]）：Thm 4.1 加性 logit 更新是 max E[Â]−(1/β)KL(π'||π_θ) 的精确闭式解（Lagrangian，π*∝π_θ e^{βA}，与 WebRL 附录 E 引用的目标同形）；Thm 4.2 非平稳策略序列 (π_t) 下 V̂/Q̂/Â 依概率收敛真值（假设 C.1–C.6：状态 Lipschitz、噪声零均值有界方差、kNN 机制 k→∞/k/N→0、动作频率 k_a→∞、慢策略漂移 Δ_t→0、策略正则性；证明误差分解=状态失配+策略漂移+方差三项逐项消失）；Thm 4.3 策略更新收敛到真优势诱导的 KL 正则最优策略（连续映射定理）。实验（论文报告口径）：主表骨干 JitRL 与 training-free 基线 Gemini-2.5-flash，WebRL/SFT 用 Llama-3.1-70B 官方 checkpoint，Jericho GRPO 为逐游戏 Qwen3-32B。RQ1：WebArena 微平均 46.98/51.35（Avg/Final）高于 Static 35.63/36.30、Memory 41.36/43.00、Reflexion 41.08/42.12、AWM 39.37/40.32、EvoTest 39.24/42.49（Table 1），Shopping 较 Static +73.2%（论文自述，41.67 对 24.06），Reflexion 在 Map 有 reflection noise；WebArena-Lite held-out JitRL 60.00 对 WebRL 46.06、SFT 23.00（Table 2，跨骨干：JitRL Gemini vs WebRL Llama-70B，WebRL 在其余 WebArena 训练）；Jericho 三游戏 JitRL 25.9/30、53.0/69、3.1/5 全部第一（Table 3，最强基线 EvoTest 21.5/46.8/2.6；GRPO 13.6/16.2/1.1），学习曲线前 10–15 episodes 即有竞争力、GRPO 全程高方差、Memory/AWM 早平台化（§5.2.2/Fig 3）。RQ2：GPT-5-mini 与 DeepSeek-V3.2 上大多数最优（Table 4）；跨任务冷启动（仅不相交任务记忆）仍全面领先（Table 5，Shopping 36.98 vs Static 23.44），跨任务记忆占检索上下文均值 47.03%（Table 6，论文称约一半）。RQ3：logit 层修正语义先验案例（Table 7/17：Marketing vs Catalog、Forums vs 全局搜索、hover vs click；Library give ID to attendant、Zork1 Loud Room echo、Zork3 tie rope 先于 climb down）。RQ4：Logit Update 52.31/57.64 对同检索 Prompt Update 49.46/53.02（Table 8，论文归因长上下文注意力不稳）；k∈[8,14] 稳健（Fig 4）；λ Jericho 0.65 最优（λ=0 时 20.8/42.1/2.1）、WebArena 0.05 最优（附录 N）；α=5 最平衡（附录 O）；结构化文本状态表示优于稠密嵌入（嵌入把拓扑不同但描述相似的状态判高相似→检索错配，附录 L）。成本（Table 9/附录 R）：Static $200/Memory $230/Reflexion $220/AWM $250/EvoTest $220/JitRL $290（OpenRouter API 口径）/WebRL ≈$9,900（≈$9,856：154h×16×H200 双节点×$64/h；SFT 10h+8 RL 阶段中任务生成 8h、rollout 48h、ORM 标注 2h、actor-critic 86h）。同骨干受控对照（设定区分是本次 ingest 重点）：附录 I Llama-3.1-8B on-the-fly（每任务 5 次尝试轨迹同用）JitRL 32.97 对 WebRL 27.27（Table 12，低数据在线场景 JitRL 胜）；附录 J.1 Llama-3.1-70B 分离训练/评测（JitRL 离线收集记忆、评测不 adaptation）JitRL 40.88（$200）对 SFT 23.00（$640）、WebRL 46.06（$9,900）——该设定下 WebRL 更高，论文自注此设定偏向权重更新方法、JitRL 主打无离线数据集的持续学习 regime（Table 13）；附录 Q GRPO 扫描最优配置（rollout 8/batch 8/PPO epochs 1/lr 1e-5）Zork1 验证均值 40.7/最高 55 可逼近 JitRL 同骨干 53.0，但消耗 3,200 条轨迹为 JitRL（50 条）的 64 倍（主文设定 400 条为 8 倍）（Table 24）。规模性（附录 P）：Library 记忆 0–500→2000–2500 条检索 15–22ms→47ms、均分 18.1→30.0。超参（附录 H）：Jericho γ=0.5/k=10/λ=0.65/α=5/阈值 0.95/step limit 60；WebArena γ=0.1/k=10/λ=0.05/α=5/阈值 0.8/任务相似度阈值 0.27/历史:任务权重 0.7:0.3/step limit 10；附录 Table 11 另列 Number of episodes 50 与正文 L=5 未调和，[[jitrl]] 以正文协议为准并加注。论文自述局限（Limitations）：只能在基模型候选集内重加权、无法发现基模型不会生成的动作；依赖 LLM evaluator 归因质量；文本检索不适配空间推理/时序预测等难文本化任务；Impact Statement 另提记忆库存真实轨迹的隐私风险。矛盾核对：grep 全 wiki 无既有 test-time policy optimization/非参数策略记忆/JitRL 论断；[[in-context-learning]] 的 ICL 定义（weathergfm 口径）与本文对 ICL 的适用范围批评不冲突（能力定义 vs 范围），无矛盾触发、无 status 变更、无争议章节。并行安全：未触碰 TriAttention 组与 quest/stgformer 等既有组文件；index/log 为全部工作最后一步追加；未执行 git add/commit/push；raw/ 仅新增 jitrl.pdf。
创建的页面：[[source-jitrl]], [[jitrl]], [[test-time-policy-optimization]], [[non-parametric-policy-memory]], [[kl-regularized-policy-optimization]], [[reflective-stepwise-reward]]
更新的页面：[[in-context-learning]]（相关范式补 [[test-time-policy-optimization]] 条目，纯结构性，source_count 不变）, [[exploration-vs-exploitation]]（新增测试时 optimism bonus 小节 + 引注，source_count 1→2）, [[ts-memory]]（相关方法补 JitRL/非参数策略记忆对照条目 + 引注，source_count 1→2）, [[index]], [[log]]
ingest 报告：ingest-reports/2026-08-30-jitrl.md

## [2026-08-31] query | PatchSTG 双注意力的稀疏注意力形式
问题：[[patchstg]] 的 dual attention 是否本质为稀疏注意力、掩码能否显式表达。基于 arXiv:2412.09972v2（raw/ 已无原文，经 arXiv HTML 全文核对 Eq. 7–9、Sec 4.3/4.5、Table 1/4）形式化：depth = 块对角掩码 δ_{r,r'} 下的 R 个 P×P softmax，breadth = 位置对齐掩码 δ_{p,p'} 下的 P 个 R×R softmax，一层算子为二者的复合 A^B·A^D（不可并约为并集掩码单 softmax）；复杂度 M(P+R) logit vs 稠密 M²，与论文 O(max(P,R)Md) 一致。归类：static structured sparsity 路线，与线性化（STG-Attention）、token 化（STUNet/FaST）并列为避开 N² 配对交互的三条路线；「无损」按论文自述口径标注，静态划分的批评按 [[lets-group]] 作者自述标注。
创建的页面：[[patchstg-sparse-attention-form]]
更新的页面：[[patchstg]]（Context 补链接）, [[stg-attention]]（谱系位置补结构化稀疏路线）, [[irregular-spatial-patching]]（补掩码结构交叉引用）, [[index]], [[log]]

## [2026-08-31] query | PatchSTG breadth 同位置对齐的必要性与一般化
追问：breadth 的同 index 对齐换成「只看第一个 / 随机配对」效果损失多大、是方便处理还是建模必要。推导对齐方式一般化：位置轴划分 ψ:[P]→K 下的类分组注意力（logit $R^2\sum_k|C_k|^2$，K=P 退回 breadth、K=1 退回跨块稠密），及两条正交省算力轴（查询子采样 $|S|R^2$、anchor 池化 $MK_a$）。结论：同位置不是省算力妥协——同价替代在跨块值带宽或对应先验上严格更弱；论文唯一近邻证据是 w/o FGGC（更激进的 Q/K/V 一并融合，MAE +1.1–2.8%，Table 4），「只看第一个」的干净消融论文未做，按推理分层标注。为 [[patchstg-sparse-attention-form]] 新增「对齐方式的一般化」一节（本页推导与归类均标注）。
更新的页面：[[patchstg-sparse-attention-form]], [[log]]

## [2026-08-31] query | PatchSTG / MAGE / STOP「同一东西」判断的整理归档
用户直觉判断三篇「做的是同一个东西」，经对抗裁决后整理为 analysis 页。成立层 = 空间混合算子骨架同构：O(c) 共享低维中介混合 + 逐节点个性化项 + support 静态 + 单复合层全图可达 + 各自消融支持「逐对交互非必需」（MAGE 16:0 纯线性 Pareto 最优 / STOP -graph 变体 OOD 更好 / PatchSTG 引 STID over-smoothing 洞察）。不成立层 = 参数化族（PatchSTG 可分离满秩 / MAGE 静态低秩图库+标量路由、秩 ≤ 2K_G d_G / STOP K 秩瓶颈）、N 绑定（MAGE transductive / STOP 归纳 / PatchSTG 混合）、证据包（效率共享锚 D²STGNN；in-domain SOTA 仅 MAGE，OOD/归纳仅 STOP）。关键推导：PatchSTG 复合矩阵元素精确分解 M_{(r,p),(r',p')}=B^{(p)}_{r,r'}·D^{(r')}_{p,p'}（稠密、以概率 1 满秩、自由度可分离），P+R−1 仅为计算图 key 预算而非 support。修正四条误读；识别共同空白 = 内容动态 support（对接 [[lets-group]] 静态划分批评；最小消融：固定地理 K 近邻候选集上静态排序 vs 动态重排序）。
创建的页面：[[patchstg-mage-stop-shared-skeleton]]
更新的页面：[[patchstg-sparse-attention-form]]（谱系定位补骨架页链接）, [[mage]]（关联补链接）, [[stop]]（Relationship 补链接）, [[stg-attention]]（谱系位置补骨架观察）, [[index]], [[log]]

## [2026-08-31] maintenance | shared-skeleton 页重写
重排为单线推导：三个等效算子 → 共同性质（预算/可达/reweight）→ 差异表 → 共同空白；删除「常见误读」节与谱系折返，归因改为随文标注。
更新的页面：[[patchstg-mage-stop-shared-skeleton]]

## [2026-09-04] query | GWNet 为何在 2026 年仍是主力基线（归档）
用户请求 ingest graph wavenet。核查：raw/ 无新增 GWNet 源文件（最新为 2026-09-02 multispans），[[source-gwnet]] 已于 2026-05-31 完整 ingest，故按「查询→归档」处理用户论点「2019 模型 2026 仍能打」。
证据核实（原文层）：STGformer Table I（GWNET SD 311K 平均 MAE 17.74 vs STGformer 17.36；BA 平均 RMSE 33.41 优于 STGformer 33.50）与 Table II（跨年 LA 平均 RMSE 40.85/MAPE 22.51% 优于 STGformer 41.76/27.04%）；SCALE 附录 E.1 Table 4/6/7 以 GWNet（tsl 默认超参）为第一阶段骨干出全套区间结果；MAGE 附录（w/o ReLU 全线下降、Shanghai Mobile 3,042/Milan Internet 10,000 节点 O(N²) 方法 OOM）。其余引用（USTD/IGSTGNN/ST-OOD/RAGC）取自对应 wiki 页已有记载。
创建的页面：[[gwnet-longevity]]
更新的页面：[[gwnet]]（Legacy 段补指路 + 相关页行）, [[stgformer]]（相关页行，frontmatter 去重）, [[index]], [[log]]

## [2026-09-05] ingest | LagLLM: LLM-empowered lead–lag dependency learning for spatial-temporal time series forecasting（Wu et al., 浙大, ICML 2026）
raw/lagllm-icml2026.pdf（pdftotext 抽取全文阅读，用户提供：/home/jcheng/Desktop/8046_LagLLM_LLM_empowered_lead.pdf）。版式核实：首页脚注 "Proceedings of the 43rd International Conference on Machine Learning, Seoul, South Korea. PMLR 306, 2026"，camera-ready，venue 从原文核实为 ICML 2026；PDF metadata Subject 同。作者 4 人（Binqing Wu/Jian Zhou/Zongjiang Shang/Ling Chen），浙大区块链与数据安全全国重点实验室 + 计算机学院，通讯 Ling Chen，代码 github.com/w2obin/LagLLM-2026。核心内容：lead–lag 依赖 $\tau_{ij}=|t_1-t_2|$（式 Prelim，空间/时间依赖为一维退化形式）显式建模的 LLM 框架。机制四模块（§4）：(1) ST Tokenizer——节点序列 patch 化 + 可学习分配矩阵 S=softmax(QK^T/√ds) 聚 N 节点为 Ng 组，分组损失 L_group=||A_S−S^⊤S||_F（式 12）；(2) HLLG——A_D=softmax(E_F E_F^T)（E_S/E_T 广播相加，式 5）×(M_S+M_K)：M_S=SA_S S^⊤（式 6），M_K 为 frozen LLM 依四组件 prompt（Task Instruction/Time Series Statistics/Lead-Lag Criteria/Question，Criteria 可学习部分=M_S+A_D 权重、预定义部分=cross-correlation/Granger/stability/interpretability 仅文字引导）判 yes/no 经软分类头得 [0,1] 掩码，每组只取 M_S Top-K 邻组批处理（式 7）；A_L=A_D⊗(M_S+M_K)（式 8）；(3) STS——特征向量中心度 B_G=S·MLP(V_N)+时间位置 B_T，A_L 上 L 层消息传递（PyG Temporal），按 B^L 重排 token lead 前 lag 后（式 9-10），prefix tokens P 拼接稳定表示；(4) GPT-2 骨干——layer norm/position embedding 全更新、注意力 LoRA、FFN 冻结，输出 S^⊤ 还原到节点线性投影（式 11）。实验（§5）：8 数据集（PEMS03/04/07/08 流量、METR-LA/PEMS-BAY 速度、NYCTaxi 需求 30min、ChinaAQI 空气 1h 输入96预测24，其余 12→12），22 基线（15 STGNN/Attention + 7 预训练模型），NNI 贝叶斯调参，2×A100 80GB。论文报告：27 例 22 例最优、MAE 平均超 STD-PLM 1.76%；ChinaAQI RMSE 超 CrossST 2.27%（风驱污染物传播强 lead–lag）；PEMS07 5%/10% few-shot MAE 提升 7.42%/9.67%、5% MAPE 提升 17.20%（表 4）；PEMS08 MAE 13.21 vs STD-PLM 13.31、METR-LA 3.09 劣于 MegaCRN 2.94（表 3 正文自述相对较弱，作者归因局地模式主导跨区 lead–lag 有限）、METR-LA 3.09 劣于 MegaCRN 2.94（作者归因局地模式主导跨区 lead–lag 有限，表 3 正文）；消融（表 5，-layout 复核列对齐）：PEMS08/ChinaAQI LagLLM 13.21/19.14、w/o llg 14.14/19.74、w/o dm 13.58/19.52、w/o km 13.63/19.41、w/o sort 13.34/19.47、ssort 13.28/19.36；表 6：w/o Lgroup 13.24/19.18、w/o criteria 13.33/19.26、learn 全可学习 prompt 13.59/19.20、LLaMA3 13.19/18.97、GPT2 13.21/19.14；效率（表 7，PEMS04）：LagLLM 36.24 s/epoch、3.5M 可训练、18.14GB vs STD-PLM 16.78/3.1M/11.80，收敛约 80 vs 120 epoch（图 4）；超参 Ng 最优 32(PEMS08)/64(PEMS04)、K 最优 3/2（图 3）；案例：ChinaAQI 2018-12-03 00:00 Group 6 leads Group 13/11，污染物 12h 扩散方向与 semantic mask 一致（图 5）。论文自述局限：METR-LA 相对较弱、每 epoch 开销高；未来：元数据丰富化 + semantic mask 缓存 + 蒸馏 LLM。无附录。
创建的页面：[[source-lagllm-icml2026]], [[lagllm]], [[lead-lag-dependency]], [[hybrid-lead-lag-graph]], [[structural-token-sorting]]
更新的页面：[[time-llm]]（Connections 补 LagLLM 演化条目+引注，7→8）, [[std-plm]]（对比表加行+Connections 对比条目+引注）, [[pdformer]]（后续工作章节补 LagLLM 归类行+相关页+引注，7→8）, [[spatial-temporal-tokenizer]]（对比表加行+Connections 后续条目+引注）, [[urbangpt]]（Related Pages 补条目+引注）, [[pir]]（局部修订行补 [[lead-lag-dependency]] 链接，纯导航）, [[cross-correlation-embedding]]（lead–lag effects 句补概念链接+Links 行，纯导航）, [[query-aggregate-attention]]（Related 补 token 排序对照条目+引注）, [[index]], [[log]]
ingest 报告：ingest-reports/2026-09-05-lagllm.md

## [2026-09-06] query | ConFormer graph propagation 的精确形式（归档）
追问 [[conformer]] 的 K-hop 图拉普拉斯算子形态。raw/ 无该论文原文，经 arXiv:2512.09398 HTML 全文核对 §4.1：Eq.(2) 为 $X^c=[X^o\,\|\,\mathcal{L}X^o\,\|\,\dots\,\|\,\mathcal{L}^KX^o]$，即 GCN 原型 $\sigma(\sum_{k}\theta_k\mathcal{L}^kX)W$ 删去逐跳权重 $\theta_k$、特征混合 $W$ 与激活 $\sigma$ 的简化版（文字明说省略 $W$），仅保留逐跳扩散，$\{\mathcal{L}^k\}$ 为多项式滤波器基；$\mathcal{L}\in[0,1]^{N\times N}$，论文未给显式归一化公式，取值与 renormalized 传播算子一致（推断已标注）。超参研究（东京，图 7）报告阶数 1–2 已足够、更高阶收益有限。同时修正 [[conformer]] 中「spread asymmetrically」的归因：不对称性出自引言动机（Wu et al. 2019 / Zhang et al. 2020），非 Eq.(2) 算子性质。
更新的页面：[[conformer]]（新增 Graph Propagation 精确形式小节 + 归因修正）, [[source-conformer]]（补 arXiv/代码链接 + 核对小节）, [[log]]

## [2026-09-09] ingest | TG-MSFM: Time-Gated Multi-Scale Flow Matching for Time-Series Imputation（Wang & Sugiyama, NII/SOKENDAI, ICLR 2026）
raw/time-gated-multi-scale-flow-matching.pdf（用户提供：~/Desktop/20132_Time_Gated_Multi_Scale_F.pdf，pdftotext 抽取全文阅读，21 页含附录 A–E）。版式核实：首页水印 "Published as a conference paper at ICLR 2026"，venue 从原文核实。Table 1/2 数字经 pdftotext -layout 复核列对齐（纯文本流下 ETTm1/Electricity 列错位：PatchTST 0.050 属 ETTm1、Electricity 次优为 SAITS 0.114，wiki 未引用错位数字）。核心内容：多元时间序列确定性插补——数据条件 FM ODE，linear bridge 从高斯噪声到结构化端点 x̃=[x⊙M, m, xL, xR]（D+3 通道，条件通道不受监督、被 DC 钳制）；visibility-masked self-attention（加性 −∞ 偏置）阻止从未观测时间戳泄漏；时间门控多尺度速度头（1D 金字塔 S={1,2,4} + softmax(MLP(t)) 门控凸组合 + 细分支 3–5 tap 抗混叠 + tanh 有界，附录 A.2）；gap-only supervision（FM 损失仅缺失坐标，App A.1 无偏子采样论证）；Heun 二阶积分 + 每步 DC 投影（Prop A.1 oracle 速度下精确、Prop A.2 正交投影非扩张）。作者报告：MSE 十数据集全列最低，MAE 7/10 最低（ETTh2/Weather/Traffic 以 0.002–0.008 落后最佳基线）；ETTh1 AUPC 0.626 vs CSDI 0.380；消融去时间门退化最大（Electricity MSE 0.101→0.212）；种子方差 Table E3（Electricity 0.112±0.003 vs CSDI 0.568±0.028）；全部实验在 88 核 CPU（Xeon E7-8880 v4）+ 3TB RAM，超参跨数据集固定。论文自述定位确定性点估计、与概率扩散互补；局限：linear bridge/全局调度未自适应、二次注意力、无校准不确定性、仅公共基准。备注：兑现 2026-08-29 yang-consistency-fm 报告「未为 MSFM 建页：待源文件入库后另行 ingest」的既有承诺；[[loft]] 基线 MSFM（时间门控多尺度速度场）经缩写与机制描述比对判定为本文，LOFT 复现口径 20 NFE 单列注记不与原文 300 步 Heun+DC 混用。
创建的页面：[[source-time-gated-multi-scale-flow-matching]], [[tg-msfm]], [[data-consistency-projection]], [[time-gated-multi-scale-velocity]]
更新的页面：[[loft]]（MSFM 基线行补链接 + 20 NFE 复现口径注记 + 相关页）, [[source-loft]]（相关页补链接）, [[csdi]]（后续影响补 TG-MSFM 条目 + 引注，source_count 16→17）, [[tsflow]]（相关页补 TG-MSFM 对照）, [[giflow]]（相关页补源分布两端对照）, [[mts-imputation-taxonomy]]（未覆盖的 FM 插补路线名单补 TG-MSFM）, [[heun-sampler]]（新增时序插补应用节 + 引注，source_count 1→2）, [[index]], [[log]]
ingest 报告：ingest-reports/2026-09-09-tg-msfm.md

## [2026-09-13] ingest | Trace as State: Reasoning Traces as Conditional States for Long-Context Transformers

用户请求深入整理 https://arxiv.org/html/2609.02702。核实作者为 Xu Zou（Z.ai）与 Jie Tang（Tsinghua University），版本 arXiv:2609.02702v1（2026-09-02，preprint）；完整阅读 21 页 PDF、HTML 正文与附录 A–F，并核对 TeX 表格和原图。原文保存为 `downloads/trace-as-state.pdf`，TeX 包为 `downloads/trace-as-state.tar.gz`；遵守 `raw/` 只读约束，没有向其中新增、修改或删除文件。[^src-trace-as-state]

方法主线：以同题首轮 reasoning traces 构成文本状态代理 `T`，在新一遍中比较 `[T,x,q]` 与 `[x,T,q]`；主实验收集 5 条首轮轨迹，每条最多前 50,000 字符，问题保持末尾。理论只证明确定性、精确、单遍有限状态任务族的最坏情况 cut-state 内存差，不推出现实 LLM 的指数显存节省。实验核对：26/27 个均值高于后置，唯一反例为 GLM-5.2 BFS F1；Table 5 的 24 个配对区间中 20 个完全大于零，均为未校正区间；NUB-1M 只有 20 题。原文缺少的 NUB 提示、judge 全文、solver 解码参数与逐题 records 均明确记录，没有补造配置。[^src-trace-as-state]

补充材料：四篇关键相关论文 Re2、CoRe、State over Tokens、ReContext，及 GraphWalks、MRCR、NUB-1M 三套基准的一手资料；各自建立 source-summary 与原始链接。主入口负责机制，三个 analysis 页分别承担证据、定位、复现与成本，避免将短摘要写成全篇复述。

创建的页面（13）：[[conditional-state-update]], [[source-core-context-repetition]], [[source-graphwalks-dataset]], [[source-mrcr-dataset]], [[source-nub-1m-benchmark]], [[source-re-reading-improves-reasoning]], [[source-recontext]], [[source-state-over-tokens]], [[source-trace-as-state]], [[trace-as-state]], [[trace-as-state-evidence]], [[trace-as-state-positioning]], [[trace-as-state-reproduction]]。

更新的页面：[[context-window-extension]], [[in-context-learning]], [[kv-cache-compression]], [[long-context-scaling-gap]], [[non-parametric-policy-memory]], [[prompt-as-prefix]], [[structural-token-sorting]], [[index]], [[log]]。

矛盾检查：未发现需要替换既有来源的直接冲突；与 Attention Dilution、KV 压缩、PaP、STS 和 JitRL 的联系标为不同问题维度或 wiki 分析，不将新论文写成对旧结果的否定。论文自身的简写/真实 prompt、示例分隔符/附录标签、tail windows/截前字符、输出预算/未显式设置上限，以及数据集卡与论文评分的差异均分开记录。

交付证据：Table 2 的 81 个数、Table 3 的 40 个数、Table 5 的 72 个差值/区间端点、Table 6 的 180 个数全部与 TeX 转录一致；Figure 3/4 的 132 个带符号标签与 PDF 抽取一致，12 个分箱剖面按题数回算与 Table 2 增益最大差 0.05 个百分点。运行四状态构造的完整枚举（256 个自映射、32,640 对不同映射），确认 2/8 比特示例及退化边界；这不是被测模型基准的独立复现。保留 12 个原图 PNG 面板，来源与 CC BY 4.0 许可见 [[source-trace-as-state]]。

ingest 报告：[[ingest-reports/2026-09-13-trace-as-state|创建、修改、交叉链接与验证 WHY 报告]]。

[^src-trace-as-state]: [[source-trace-as-state]]

## [2026-09-15] ingest | When Do Contrastive Learning Signals Help Spatio-Temporal Graph Forecasting? (STGCL, SIGSPATIAL 2022 / arXiv:2108.11873v2)

源文件：arXiv HTML 与 PDF（v2，2022-11-03 定稿），落盘 `downloads/stgcl.pdf`（SHA256 `5f6a27a9…b85cf`）与 `downloads/stgcl.txt`（SHA256 `84f51b70…daa5`）。作者 Xu Liu、Yuxuan Liang、Chao Huang、Yu Zheng、Bryan Hooi、Roger Zimmermann；发表信息为 The 30th ACM SIGSPATIAL 2022（DOI 10.1145/3557915.3560939），代码 https://github.com/liuxu77/STGCL。

方法主线：论文针对交通传感器时空图样本量有限（PEMS-04/08 各约 1.7 万个时空切片）造成的过拟合，围绕四个问题做对照实验。Q1 训练范式：预训练-对比-微调在 PEMS-04 上令 GWN 的 MAE 从 19.33 变差到 20.22（node）/20.67（graph），AGCRN 同样全面变差；端到端联合学习（预测损失加 lambda 倍对比损失，原始输入兼作第一视图）在全部模型与数据集上改善。Q2 对比层级：节点级完整时空对比为 O(M^2 N^2)，按空间/时间维度因子化后降至 O(M^2 + N^2)；联合学习下图级对比优于节点级（t 检验显著比例 54% 对 83%）。Q3 增强：边掩码、输入掩码、时域平移插值与频域 DCT 平滑，四者调优后最优值差距很小，论文据此写「对增强语义不敏感」，其中输入掩码对扰动幅度最敏感，1% 掩码率被推荐为默认。Q4 负样本过滤：无类别标签，改用输入自带的 time-of-day 差阈值 r_f 剔除假硬负样本，30~60 分钟最佳，120 分钟因剔除过多负样本反而变差。

口径与边界：论文自称"首个系统化探索"，此为作者归属表述；"不敏感"结论严格限于本文提出的四种增强在 PEMS-04 与 PEMS-08 上的调参结果（BAY 只参与 Table 5 的骨干对比）。本文是 2021–2022 年的早期实证基准，不含掩码建模、时空大模型或多模态自监督；论文自身在 4.5 节把掩码建模、自适应增强与动态硬负样本加权列为未来方向。

创建的页面（2）：[[stgcl]], [[source-stgcl]]。

更新的页面：[[contrastive-learning]]（新增时空图预测小节 + Applications 条目，source_count 8→9）、[[traffic-forecasting]]（新增 Contrastive Auxiliary Regularization 小节，source_count 55→56）、[[index]]、[[log]]。

矛盾检查：未发现需要替换既有来源的直接冲突。与 [[st-ssdl]] 的关系记为不同问题维度（ST-SSDL 建模偏差与原型离散化，STGCL 用对比信号作编码器正则），不写成互相否定。

交付证据：Table 2 的 20 个 MAE（两数据集 × 十种配置）、Table 3 的 horizon 表（4 个骨干 × 两对比层级 × 15/30/60 分钟 × 两数据集）、Table 6 的 48 个超参取值（8 个配置 × 3 个数据集的 lambda 与 r_f）均自 `downloads/stgcl.txt` 抽取核对；首页摘要、四个问题与四条回答（A1–A4）逐条对照原文，Figure 9/10 的调参趋势表述按正文文字记录。未做独立复现，也未复现其 PEMS 训练。

ingest 报告：[[ingest-reports/2026-09-15-stgcl|创建、修改、交叉链接与验证 WHY 报告]]。

[^src-stgcl]: [[source-stgcl]]

## [2026-09-15] ingest | Foundation Models for Spatio-Temporal Data Science: A Tutorial and Survey (Liang et al., KDD 2025)
首个覆盖 ST 数据科学全流程的 STFM 综述。STFM 分 LLM + PFM 两类，应用按生命周期三阶段（data sensing / data management / data mining）组织，PFM 方法论三维（架构/预训练目标/数据模态）。覆盖 Pangu-Weather、ClimaX、UniST、OpenCity、TrajFM、UniTraj 等 15+ 模型。与 [[source-st-foundation-models-survey]]（A*STAR 2025）互补：本篇新增 sensing/management 阶段和 inferential 问题。
创建的页面：[[source-fm-st-data-science]]
更新的页面：[[index]], [[log]]
ingest 报告：[[ingest-reports/2026-09-15-fm-st-data-science|WHY 报告]]

[^src-fm-st-data-science]: [[source-fm-st-data-science]]

## [2026-09-15] ingest | Large Models for Time Series and Spatio-Temporal Data: A Survey and Outlook (Jin et al., arXiv 2023, v3 2026)
最早系统梳理 TS+ST 大模型的综述。四维分类（数据类别/架构 LLM-vs-PFM/范围/任务），LM4STD 按模态三分（STG/TKG/视频），Table 2 收 43 个 TS 方法。LLM4TS 四路线（prompting/tokenization/decomposition/reprogramming），三大共性挑战。6 个未来方向中 3 个已被后续工作验证。
创建的页面：[[source-large-models-ts-st-survey]]
更新的页面：[[index]], [[log]]
ingest 报告：[[ingest-reports/2026-09-15-large-models-ts-st-survey|WHY 报告]]

[^src-large-models-ts-st-survey]: [[source-large-models-ts-st-survey]]

## [2026-09-15] ingest | A Survey on Diffusion Models for Time Series and Spatio-Temporal Data (Yang et al., arXiv 2024)
首篇同时覆盖 TS+ST 的 diffusion 综述（arXiv:2404.18886，投 ACM CSUR）。四维分类：模型类别（unconditional/conditional，五型 DDPM/score-based/conditional/LDM/DDIM）、任务（forecasting/generation/imputation/anomaly detection）、数据模态（univariate/multivariate/ST graph/trajectory）、应用领域（8 个）。Table 1 汇总 60 个方法（2020 WaveGrad 起）。与 [[source-deep-time-series-survey]]（预测架构视角）、[[source-mts-imputation-survey]]（插补视角）互补。
创建的页面：[[source-diffusion-ts-st-survey]]
更新的页面：[[index]], [[log]]
ingest 报告：[[ingest-reports/2026-09-15-diffusion-ts-st-survey|WHY 报告]]

[^src-diffusion-ts-st-survey]: [[source-diffusion-ts-st-survey]]

## [2026-09-15] ingest | ST-LLM: Spatial-Temporal Large Language Model for Traffic Prediction (Liu et al., MDM 2024)
把每个站点每时间步当 token（N 站点→N token），attention 序列维度从时间轴反转为空间轴；GPT2 6 层 + PFA（前 F 层全冻结、后 U 层仅解冻 MHA，消融 U 0→6 误差单调降）。NYCTaxi（35M 行程/266 站）+ CHBike，全量 MAE 5.29，比 OFA 平均低 22.5%、比 LLAMA2 低 20.8%。与 [[source-opencity]]（跨城市基础模型）、[[source-urbangpt]]（指令微调）路线不同：单数据集全量微调，zero-shot 仅指 NYC 域内迁移。
创建的页面：[[source-st-llm]]
更新的页面：[[index]], [[log]]
ingest 报告：[[ingest-reports/2026-09-15-st-llm|WHY 报告]]

[^src-st-llm]: [[source-st-llm]]

## [2026-09-15] ingest | TPLLM: A Traffic Prediction Framework Based on Pretrained Large Language Models (Ren et al., arXiv 2024)
无自然语言 prompt，交通时序重塑为数值 token 输入冻结 GPT-2（D=768）；graph embedding（GCN $GEF(X)=\mathrm{ReLU}(\tilde{D}^{-1/2}\tilde{A}\tilde{D}^{-1/2}XW+b)$）+ sequence embedding（1-D CNN）融合；LoRA 仅注入 attention Q/K（0.95% 可训练参数，α=32，最优 r=48）。PeMS04/08，全样本 PeMS08 MAE 15.45 vs ASTGCN 18.33；few-shot 退化幅度最小（+2.64 vs ASTGCN +4.14）；去掉 sequence embedding 退化最重（PeMS08 few-shot 27.86 vs 完整 18.09）。
创建的页面：[[source-tpllm]]
更新的页面：[[index]], [[log]]
ingest 报告：[[ingest-reports/2026-09-15-tpllm|WHY 报告]]

[^src-tpllm]: [[source-tpllm]]

## [2026-09-15] ingest | REPST: Language Model Empowered Spatio-Temporal Forecasting via Physics-Aware Reprogramming (Wang et al., arXiv 2024)
探索实验：reprogrammed GPT-2 仅加 Fourier 分解即可降 METR-LA MAE 2.68→2.34 (-12.69%)、PEMS-BAY 6.33→5.82 (-8.06%)。方法：Koopman/DMD 演化矩阵 $X_{2:t}=AX_{1:t-1}$ 经 SVD 得可解释模态（红绿灯周期、风向驱动污染），按能量贡献取 top-k 重构降噪；selective discrete reprogramming 用 Gumbel-Softmax top-K 采样 1000 词扩展词汇表，patch embedding 作 query 做 cross-attention，冻结 GPT-2。6 数据集：METR-LA MAE 3.63/RMSE 7.43、PEMS-BAY 1.92/4.33；zero-shot NYC→CHI 2.03 vs TimesFM 9.07。
创建的页面：[[source-physics-aware-reprogramming]]
更新的页面：[[index]], [[log]]
ingest 报告：[[ingest-reports/2026-09-15-physics-aware-reprogramming|WHY 报告]]

[^src-physics-aware-reprogramming]: [[source-physics-aware-reprogramming]]

## [2026-09-15] ingest | STG-LLM: How Can Large Language Models Understand Spatial-Temporal Data? (Liu et al., arXiv 2024)
STG-Tokenizer 把每个节点编码为一个 token（token 内承载完整 L×F 历史序列，token 间注意力捕获空间语义），N 节点仅 N token；STG-Adapter 一层线性编码 + 一层带残差解码；prompt 经 Text-Tokenizer 注入事故/天气/日期。冻结 GPT2 3 层，可训练参数 1.70%（1,033,704/60,885,480）。PEMS07 MAE 19.82 全指标超 PDFormer (20.62)；Electricity MAE 214.11 优于 GraphWaveNet 233.72（无显式图数据同样成立）；few-shot 50 样本接近传统方法全量性能；tokenizer 是最关键组件（去掉 MAE 恶化至 26.91）。
创建的页面：[[source-how-llm-understand-st]]
更新的页面：[[index]], [[log]]
ingest 报告：[[ingest-reports/2026-09-15-how-llm-understand-st|WHY 报告]]

[^src-how-llm-understand-st]: [[source-how-llm-understand-st]]

## [2026-09-15] ingest | ST-SSL: Spatio-Temporal Self-Supervised Learning for Traffic Flow Prediction (Ji et al., AAAI 2023)
针对交通流预测中空间/时间异质性被共享参数空间忽略的问题，把两个辅助 SSL 任务（空间软聚类伪标签 + 时间步区域-城市嵌入对比判别 $g=\sigma(v_{t,n}^\top W_3 s_t)$）与主预测任务**单阶段联合训练**（$L_{joint}=L_p+L_s+L_t$），与 [[source-2312-00516-std-mae]] 的两阶段掩码预训练+微调形成范式对照。自适应图增强按区域聚合嵌入余弦相似度 $q_{m,n}$ 度量异质性，扰动比例 0.1。NYCBike1/2、NYCTaxi、BJTaxi 四数据集 8 基线 MAE 全面最优（BJTaxi In 11.31 vs AGCRN 12.30），LibCity 5 seeds。
创建的页面：[[source-st-ssl]]
更新的页面：[[index]], [[log]]
ingest 报告：[[ingest-reports/2026-09-15-st-ssl|WHY 报告]]

[^src-st-ssl]: [[source-st-ssl]]

## [2026-09-15] ingest | STMAE: Revealing the Power of Masked Autoencoders in Traffic Forecasting (Sun et al., CIKM 2024)
即插即用生成式 SSL 框架：空间掩码用 biased random walk（融合 BFS/DFS，掩码单元是**路径**而非节点）作用于邻接矩阵边集；时间掩码用 patch 级 Bernoulli 采样（交通数据信息密度低，稀疏单点掩码易被插值恢复，改用共享可学习 mask token）。两个轻量 decoder 分别重建数据与结构，$L_{pretrain}=\lambda L_A+L_X$ 仅在被掩区域计算；微调丢弃 decoder，encoder 接回原 backbone。AGCRN backbone PEMS04 MAE 19.39→19.05（STGCL 19.27）、PEMS08 15.65→15.01；MTGNN/DCRNN 一致提升。**与 [[source-2312-00516-std-mae]] 是不同论文**，页面已显式标注区分。
创建的页面：[[source-st-mae]]
更新的页面：[[index]], [[log]]
ingest 报告：[[ingest-reports/2026-09-15-st-mae|WHY 报告]]

[^src-st-mae]: [[source-st-mae]]

## [2026-09-15] ingest | STEP: Pre-training Enhanced Spatial-temporal Graph Neural Network (Shao et al., KDD 2022)
TSFormer 掩码自编码预训练：历史序列按 patch size L=12 切 P 个 patch（METR-LA/PEMS-BAY P=168 即一周），随机掩码 r=75%，仅对被掩 patch 计算 MAE 重建损失；非对称 encoder 4 层 Transformer（d=96，4 头）+ decoder 1 层，可学习位置编码是关键（换 sinusoidal 学不到有效表征）；r=75% 训练 279.3 s/epoch vs r=20% 的 738.6 s/epoch。图结构学习沿用 GTS 框架但改用 TSFormer 表征，Gumbel-Softmax 采样得可微软化离散邻接矩阵，$\lambda=1/\lceil epoch/6\rceil$ 衰减跳出 kNN 约束。下游冻结 encoder，patch 表征经 semantic projector（MLP）与 Graph WaveNet 隐层相加。METR-LA H3 MAE 2.61 vs GWNet 2.69（t-test p<0.05）、PEMS-BAY H3 1.26 vs 1.30、PEMS04 H3 17.34 vs 18.15。
创建的页面：[[source-step]]
更新的页面：[[index]], [[log]]
ingest 报告：[[ingest-reports/2026-09-15-step|WHY 报告]]

[^src-step]: [[source-step]]

## [2026-09-15] ingest | FlashST: A Simple and Universal Prompt-Tuning Framework for Traffic Prediction (Li et al., ICML 2024)
model-agnostic 时空 prompt-tuning 框架：在 PEMS03/04/07/08 预训练 300 epochs，冻结下游模型仅训 prompt 网络 20 epochs。Prompt 网络 = 时空上下文蒸馏（time-of-day/day-of-week 嵌入 + Laplacian 最小非平凡特征向量作区域属性）+ 时空依赖编码（门控时间编码器 + GCN 消息传递含残差防过平滑）；InfoNCE 均匀性损失（τ=0.3、λ=1.0）对齐预训练与下游嵌入分布。4 个目标数据集（PEMS07(M)/CA-D5/ChengDu-DIDI/NYC Citi Bike）全胜 13 基线（PEMS07(M) MAE 2.59 vs MTGNN 2.70），未微调直接迁移崩溃（STGCN 8.07）→ 全参微调 3.18 → FlashST 2.68；训练时间降低 20%-80%（GWN 1042s→222s，PDFormer 7524s→1220s）。与 [[source-opencity]] 同一一作（Zhonghang Li/HKUDS）：prompt-tuning → 基础模型的演进。
创建的页面：[[source-flashst]]
更新的页面：[[index]], [[log]]
ingest 报告：[[ingest-reports/2026-09-15-flashst|WHY 报告]]

[^src-flashst]: [[source-flashst]]

## [2026-09-15] ingest | STWave: Multi-Scale Efficient Spectral Graph Attention Network (Fang et al., ICDE 2023)
Disentangling Flow Layer 用一级 DWT（低通 g/高通 h，↓2 下采样减半时间步，$g^T/h^T$ 逆滤波复原）把流量解耦为高低频；ESGAT（Efficient Spectral Graph Attention Network）含 Query Sampling（topk-pooling 采 $\lceil\log N\rceil$ 个活跃节点，复杂度 $O(N^2T)\to O(TN\log N)$）与图小波基位置编码（$\rho=\Phi\cdot G_s^{1/2}$，s 可学习）。4 个 Caltrans PeMS 数据集对 15 基线：PeMSD3 MAE 14.93（AGCRN 15.98）、PeMSD4 18.50（AGCRN 19.83）、PeMSD7 19.94（AGCRN 22.37）、PeMSD8 13.42（AGCRN 15.95）。long-term 指低频分量的长期趋势依赖，**非长时程预测**（仍 12→12 步）。TKDE 2023 扩展版 STWave+ 补 multi-level DWT 与 multi-scale 图小波位置编码。
创建的页面：[[source-stwave]]
更新的页面：[[index]], [[log]]
ingest 报告：[[ingest-reports/2026-09-15-stwave|WHY 报告]]

[^src-stwave]: [[source-stwave]]

## [2026-09-15] ingest | DP-TFI: Diffusion Probabilistic Modeling for Fine-Grained Urban Traffic Flow Inference (Xu et al., ICASSP 2023)
解决 FUFI（fine-grained urban traffic flow inference）——从粗粒度流量图推断细粒度图（北京出租车 32×32 上采样到 128×128，N=4，30 分钟间隔），是推断而非时序预测。DPA（Diffusion Probabilistic Augmentor）基于 DDPM forward/reverse process 生成带不确定性的流量图实例，仅用作训练增强；RDU（Relaxed Distributional Upsampling）即标题中的 relaxed structural constraint，用 relax matrix $R_f=2\mu\cdot\mathrm{Sigmoid}(\mathrm{Conv2d}(H_{ef}))-(\mu+1)J$ 放宽 superregion 流量必须等于 subregion 之和的硬约束，$\mu\approx0.02\text{-}0.03$ 最优（μ=0 严格约束和 μ 过大都更差）。TaxiBJ P1-P4 四时段 RMSE/MAE/MAPE 全部最优（P4 RMSE 3.429 vs 次优 UrbanPy 3.470）。
创建的页面：[[source-diffusion-traffic-flow-inference]]
更新的页面：[[index]], [[log]]
ingest 报告：[[ingest-reports/2026-09-15-diffusion-traffic-flow-inference|WHY 报告]]

[^src-diffusion-traffic-flow-inference]: [[source-diffusion-traffic-flow-inference]]

## [2026-09-15] maintenance | Efficient Large-Scale Traffic Forecasting 已覆盖，不重复建页
核查用户清单中的 "Efficient Large-Scale Traffic Forecasting with Transformers: A Spatial Data Management Perspective"：该论文即 [[source-patchstg|PatchSTG]]（Fang et al., KDD 2025, arXiv:2412.09972, github.com/LMissher/PatchSTG），wiki 已有完整 source-summary（2026-06-08 ingest，含 Irregular Spatial Patching / leaf KDTree / Dual Attention / LargeST 实验）。按 [[AGENTS|链接规则]] 不建立重复页面，仅登记本次核查。
创建的页面：无
更新的页面：[[index]], [[log]]

## [2026-09-15] maintenance | 为 13 篇新 ingest 页面补反向链接
按 AGENTS.md「创建新页面时，检查应该链接到它的现有页面，并添加反向链接」，在 hub 页面补入反向链接：
- [[traffic-forecasting]] 新增 `### LLM-Based Traffic Forecasting` 章节，对照 ST-LLM / TPLLM / STG-LLM / REPST / FlashST 五条路线的 token 化与微调策略；另在 `### Contrastive Auxiliary Regularization` 补 ST-SSL、`### Large-Scale Long-Horizon` 补 STWave、`### Pre-training & Masked Autoencoder` 补 STEP 与 STMAE、`### Probabilistic / Diffusion-Based` 补 DP-TFI；新增 10 条脚注定义。
- [[diffusion-model]] 的 `## 相关概念` 补入 [[source-diffusion-ts-st-survey|TS/ST 扩散综述]] 与 [[source-diffusion-traffic-flow-inference|DP-TFI]]。
创建的页面：无
更新的页面：[[traffic-forecasting]], [[diffusion-model]], [[log]]

## [2026-09-15] maintenance | 源文本抽取统一迁入 raw/
用户指令：把 `downloads/` 下的 .txt 移到 `raw/`。执行 `git mv downloads/*.txt raw/`，共 19 个文件（本批 STFM/交通预测 13 个 + 既有 stgcl、trace-as-state、re-reading-improves-reasoning、core-context-repetition、state-over-tokens、recontext 6 个），git 全部识别为 rename（内容未变）。同批删除子代理遗留的 `raw/step.txt`——它是 downloads/step.txt 的副本，`cmp` 确认逐字节相同后删除，避免重名冲突。
同步更新引用与过时表述：[[source-physics-aware-reprogramming]]、[[source-st-mae]]、[[source-stgcl]]、[[source-trace-as-state]]（含「归档边界」句）、[[source-graphwalks-dataset]]、[[source-mrcr-dataset]]、[[source-nub-1m-benchmark]]、[[source-re-reading-improves-reasoning]]、[[source-core-context-repetition]]、[[source-state-over-tokens]]、[[source-recontext]]。
未动：`downloads/` 下的 PDF、TeX 包与 .md 快照（指令只涉及 txt）；[[log]] 与 ingest-reports/ 中的历史路径按「仅追加」原则不改写。
创建的页面：无
更新的页面：上述 11 个 source 页、[[log]]

## [2026-09-16] ingest | GenCast: Generalising Traffic Forecasting to Regions Without Traffic Observations (Su et al., AAAI 2026)
无观测区域（连续无传感器片区）交通预测。沿用 STSM 掩码子图对比骨干，加三类外部知识：LWR 守恒律经 Greenshields 关系化为速度形式残差，用自动微分 + Huber 损失约束（$\delta$ 取热身轮残差的 $\tau$-分位数，因此要求可微时空嵌入）；节点按最近邻对齐 ERA5-Land 气象站，取 12h 上下文做 cross-attention + 门控融合；逐层空间分组软聚类 + 熵最小化压制节点局部特异特征。空间嵌入并列两版：SE-L（冻结 LLaMA3-8B 读 OSM/POI 文本）与 SE-H（GeoHash + character-BERT，训练中更新）。
4 个高速数据集 + Melbourne CBD，4:1:5 空间切分、测试区无观测、$T=T'=2$h：对 GE-GAN/IGNNK/INCREASE/STSM/KITS 全指标最优（PEMS-Bay RMSE 8.683 vs STSM 8.773；Melbourne $R^2$ 0.061 vs 0.027，误差最多降 3.1%，$p\ll10^{-8}$；环形切分 $R^2$ +27.51%；NREL 1.46%~5.83%）。论文自述 Melbourne $R^2$ 绝对值仍低。注意与 Google DeepMind 气象模型 GenCast 同名。
创建的页面：[[source-gencast]], [[unobserved-region-forecasting]], [[lwr-traffic-pde]], [[differentiable-spatial-embedding]]
更新的页面：[[traffic-forecasting]]（新增 `### Unobserved-Region Forecasting`；source_count 56→67，按实测唯一引用数修正）、[[physics-informed-neural-network]]、[[source-geolocation-llm-st]]、[[vehicle-centric-graph-traffic-pde]]（补反向链接）、[[index]], [[log]]
ingest 报告：[[ingest-reports/2026-09-16-gencast|WHY 报告]]
[^src-gencast]: [[source-gencast]]

## [2026-09-16] ingest | Inter-Client Dependency Recovery with Hidden Global Components for Federated Traffic Prediction (FedHINT, Zhou et al., AAAI 2026)
联邦交通预测：客户端只见本地子图，跨区域节点相关性缺失。论文从本地数据抽出隐藏全局成分生成 $N$ 个代理节点顶替缺失节点（key/value 先经按 $j=t \bmod L$ 选行的频域时移滤波），用 global/local 两张掩码把 AGCRN 编码器分两支，query 之间加正交正则；聚合只上传隐藏成分提取器与 global encoder 的参数。
PEMS03/04/07/08，METIS 切 6 客户端：对 FedGRU/CNFGNN/CTFL/FedGCN/FedGTP/FedTPS 全指标最优（PEMS03 11.95/19.12 vs 次优 15.48/23.92）。四个消融项均掉点，去代理节点在 PEMS03/04/07 降幅最大。自述平均降 MAE 3.73 与 Table 1 核算一致，自述平均降 RMSE 4.81 与核算的 5.11 不一致；隐私论证只到「不上传数据特征」。
创建的页面：[[source-fedhint]], [[federated-traffic-prediction]], [[inter-client-dependency]], [[hidden-global-components]], [[proxy-node-generation]], [[time-shifted-filters]], [[personalized-aggregation-strategy]]
更新的页面：[[traffic-forecasting]]（新增 `### Federated / Privacy-Preserving Training`；source_count 67→68）、[[virtual-nodes-traffic]]、[[node-embedding-regularization]]（补反向链接）、[[index]], [[log]]
ingest 报告：[[ingest-reports/2026-09-16-fedhint|WHY 报告]]
[^src-fedhint]: [[source-fedhint]]

## [2026-09-16] ingest | Adaptive Frequency Pathways for Spatiotemporal Forecasting (AdaFre, Qin et al., AAAI 2026)
时间侧对 DFT 有效频带（前 ⌊T/2⌋+1 个 bin）均匀切 $P=4$ 带，带外置零后 IFFT 回时域得 band-limited 视图；空间侧把归一化拉普拉斯特征向量按特征值等量切 $P$ 组，与时间频带一一配对；节点级温度 softmax 打分后取 top-$K{=}2$ 频带，各带过独立 STID backbone，再按 softmax 权重融合；$L_{\text{total}}=L_{\text{pred}}+L_{\text{bal}}$，均衡项惩罚各频率在 batch 上的平均选择概率偏离 $1/P$。
四个 Caltrans PeMS 数据集、输入 288 步预测 12 步、22 基线 MAE 与 RMSE 全最低、MAPE 除 PeMSD8 与 STAEFormer 并列 8.88% 外最低（MAE 14.27/17.89/18.58/12.99；PeMSD4 次优 HimNet 18.14，PeMSD8 次优 STWave 13.42）；三项消融（去分带 / 共享谱嵌入 / 去自适应路径）在四数据集均掉点，全模型优于三个变体。如实记录的不一致：式(13) L2 与正文 MAE 冲突、式(10) 分母写 $K$ 而语义为 $P$、式(14) 双重求和只除以 $B$、式(8) 说明文字写 "covers $P$ consecutive eigenvectors"、正文引用 "STWave (Fang et al. 2023b)" 与参考文献 2023a/2023b 对调、正文称相对 STAEFormer/PDFormer/STFGNN 显著更省算力而 Table 3 未列这三者。
创建的页面：[[source-adafre]], [[adafre]], [[band-limited-temporal-decomposition]], [[frequency-specific-spatial-embedding]], [[frequency-pathway-routing]], [[frequency-balance-loss]], [[stid]]
更新的页面：[[traffic-forecasting]], [[graph-frequency-decomposition]], [[source-stwave]], [[adaptive-frequency-fusion]], [[adaptive-frequency-modulation]], [[index]], [[log]]
ingest 报告：[[ingest-reports/2026-09-16-adafre|WHY 报告]]
[^src-adafre]: [[source-adafre]]

## [2026-09-16] ingest | Tracking Topological Shifts: How Can Dynamic Graph Invariant Learning Enable Reliable Out-of-Time Spatio-Temporal Prediction? (DynaSTar, Hao et al., IJCAI 2026)
论文提出 out-of-time（OOT）泛化设定：部署后按 temporal phase 划分时间线，信号分布与邻接拓扑同时在相位间持续演化，既有 OOD 方法用静态图建模漂移故随部署时间退化。方法两段式：4.1 动态拓扑追踪——L=3 时空注意力块编码 → 32×32 memory bank cross-attention 提纯 → 节点对相关分数得瞬时图 → 动量规则 $\mathcal{G}^{proto}_t \leftarrow \beta\mathcal{G}^{proto}_{t-1}+(1-\beta)\mathcal{G}^p_t$ 平滑更新 → sigmoid 化逐边 Bernoulli 概率图 → 训练以 Straight-Through Gumbel-Softmax（温度 10、每 batch 2 张）采样稀疏二值图、推理以 >0.5 阈值化；4.2 节点异质不变学习——按节点邻域 Bernoulli 分布采样环境集（$p_e{=}2$）、条件向量 $c_i^t=\mathrm{MLP}(z_i^t+e_{time}(t))$ 生成逐层 FiLM 仿射参数调制共享预测器、InfoNCE 节点对比（$\gamma_1{=}0.01$）+ 跨环境风险方差惩罚（IRM 风格，$\gamma_2{=}1$）。
LargeST SD（716 传感器）/SGBA（1278）子集，2019 训练 → 2020 测试（上半年近期部署、下半年长期部署），12 步输入预测 12 步、3/6/12 步平均、5 次运行：论文报告两数据集两阶段全指标对 10 基线最优（SD 长期 60min MAE 27.94 vs STONE 38.22；SGBA 长期 29.23 vs STEVE 32.45）；消融 w/o MG（去动量图）长期降幅最大（26.87→28.49）；NWGBA/NEGBA 未见图零样本优于 STONE/STEVE；稀疏图聚合带来最低运行时间与最高吞吐。
创建的页面：[[source-dynastar]], [[dynastar]], [[out-of-time-generalization]], [[momentum-updated-probabilistic-graph]], [[node-heterogeneous-invariant-learning]]
更新的页面：[[traffic-forecasting]]（OOD 小节补动态图反方段落；source_count 69→70）、[[spatio-temporal-ood-learning]]（解法全景加 Dynamic Topology Tracking 行；source_count 5→6）、[[ood-generalization]]（补 OOT 重构段落；source_count 3→4）、[[reparameterization-trick]]（补离散图采样应用与关系表行；source_count 2→3）、[[index]], [[log]]
ingest 报告：[[ingest-reports/2026-09-16-dynastar|WHY 报告]]
[^src-dynastar]: [[source-dynastar]]

## [2026-09-16] ingest | RIPCN: A Road Impedance Principal Component Network for Probabilistic Traffic Flow Forecasting (Lv, Lin, Guo et al., KDD 2026)
概率交通流预测（PTFF）：BPR 阻抗 + 流量变异因子经 temporal attention 演化为动态阻抗图（$\mathcal{L}_R$ 监督），ST-Graph 块直接预测未来流量的 $K{=}3$ 个时空协方差主成分（$\mathcal{L}_D$ 方向对齐 + $\mathcal{L}_V$ 幅值匹配，Schmidt 正交化），推理按 $\hat{X}^P + t_k \sigma_k \boldsymbol{w}_k$ 单次前向构造样本。PEMS03/04/08 + Seattle 对 9 个概率基线全指标最优（PEMS08 MAE 15.14、CRPS 0.0565）；消融 w/o ST-Graph 降幅最大；推理较扩散基线快一个量级。
创建的页面：[[source-ripcn]], [[ripcn]], [[road-impedance]], [[spatiotemporal-principal-component]]
更新的页面：[[traffic-forecasting]]（source_count 70→71）、[[diffstg]]（1→2）、[[generative-time-series-forecasting]]（19→20）、[[index]], [[log]]
ingest 报告：[[ingest-reports/2026-09-16-ripcn|WHY 报告]]
[^src-ripcn]: [[source-ripcn]]


## [2026-09-17] query+ingest | MoE 在时序/时空领域的机制谱系（本地 wiki + Zotero storage 汇总）
用户要求汇总时序/时空领域的 MoE 技术，来源限定为本地仓库与 `/run/media/jcheng/WD-Data/yjs/Zotero/storage/`。检索方法：Zotero 全库 155 个 `.zotero-ft-cache`（PDF 全文纯文本）命中 mixture of experts，逐篇定性后筛出真正把 MoE 当组件或少数组件的工作；本地侧清点 wiki 中 35 个描述 MoE 机制的页面与 `raw/` 一手源。
关键结论：(1) 插入位置分七类——层内 FFN 替换、输入/尺度/频率选择、空间与图结构生成、分解滤波器、框架外层路由、输出/形状层、事后装配；(2) 路由信号是最大区分维度，从 token 线性投影、加噪 top-k、原始序列 + 异质性 bias、预训练表示簇中心距离、多模态/外生文本嵌入、记忆库检索、观测稀疏度、抽象状态注意力、频率能量，到域标签与可解释模型自身输出；(3) 负载均衡不是默认配置——Zotero 新增四篇时序/时空 MoE 里三篇（TFPS、DutyTTE、TS-RAG）无任何均衡损失，TransferTraj 用加噪代替；把均衡当核心主张的是 MAGE（βk 符号 SGD、每专家约 6.25% 激活率）与 Time-MoE（去辅助损失 0.262→0.275）；(4) 边界案例必须单列：GMDN 走 MDN 而非 MoE、AdapTraj 是「借专家集合思想但无门控」、SMARTraj2 正文没有专家集合、MSHLLM 的 mixture of prompts 是提示融合。
噪声处理：多数 Zotero 命中只是把 Time-MoE / Moirai-MoE 当零样本基线或只在 related work 引用（TimeMosaic、Timer-XL、Zeus、AdaPTS、TimeTIC、MSHLLM、STUnet、ST-SSDL、STOP、HUTFormer），未收入机制谱系。新 source 页的证据源为 Zotero 全文缓存，不在 `raw/`，页面内已注明路径。
创建的页面：[[moe-in-time-series-and-spatio-temporal]], [[source-soft-shape]], [[source-interpgn]], [[source-tfps]], [[source-dutytte]], [[source-transfertraj]], [[source-adaptraj]], [[source-tsrag]], [[source-flownet]], [[source-smartraj2]], [[source-graph-mixture-density-networks]]
更新的页面：[[mixture-of-experts]]（补谱系页指路）、[[index]], [[log]]
ingest 报告：[[ingest-reports/2026-09-17-moe-ts-st|WHY 报告]]

## [2026-10-08] ingest | MoBA: Mixture of Block Attention for Long-Context LLMs (arXiv:2502.13189)
Moonshot AI 的块稀疏 MoE attention（KV 块即专家、top-k 门控选块、可与 full attention 无缝切换）。新建技术页与源摘要；MoE 页补「MoE 原则用于 attention」一节；attention-sink 页补 MoBA 论文对其的特例归类（归因于论文自述）；kv-cache-compression 页补训练期架构稀疏正交路线。
创建的页面：[[moba-attention]], [[source-moba-mixture-of-block-attention]]
更新的页面：[[mixture-of-experts]], [[attention-sink]], [[kv-cache-compression]], [[index]], [[log]]
ingest 报告：[[ingest-reports/2026-10-08-moba|WHY 报告]]

## [2026-10-08] maintenance | MoBA 相关页面去冗余
删除同页内重复陈述与空转过渡句：moba-attention 导语与「无缝切换」段、source-moba 贡献列表与局限中与核心论点重复的条目、attention-sink / kv-cache-compression 插入段的冗余修饰、index 条目尾部。
更新的页面：[[moba-attention]], [[source-moba-mixture-of-block-attention]], [[attention-sink]], [[kv-cache-compression]], [[index]], [[log]]

## [2026-10-08] maintenance | MoBA 页面归因措辞改写
去掉逐句「论文自述/论文称/论文据此主张」前缀：实证数字靠「设置+脚注」定位（证据节开头一句声明来源），机制解释写明验证状态（如「原因未直接验证」），只有真正的定位性断言保留归因且改用结构化表达（如「仅论文一条来源」）。
更新的页面：[[moba-attention]], [[source-moba-mixture-of-block-attention]], [[attention-sink]], [[kv-cache-compression]], [[mixture-of-experts]], [[log]]

## [2026-10-13] ingest | A Path Towards Autonomous Machine Intelligence (LeCun v0.9.2, 2022-06-27) + JEPA Focus on Slow Features (arXiv:2211.10831)
LeCun 立场论文（可配置认知架构 + JEPA/H-JEPA + 非对比 SSL + 不确定下分层规划）落为 7 个机制页；Sobal et al. 用移动点 toy 环境检验 JEPA，其固定噪声下的失效并入 [[jepa]] 作为已知局限。
创建的页面：[[jepa]], [[hierarchical-jepa]], [[non-contrastive-ssl]], [[autonomous-agent-architecture]], [[intrinsic-cost-and-critic]], [[mode-1-mode-2-planning]], [[world-model]], [[source-autonomous-machine-intelligence]], [[source-jepa-focus-on-slow-features]]
更新的页面：[[energy-based-model]], [[contrastive-learning]]（补对比方法的代价一节，并修正其 source_count 基数）, [[index]], [[log]]
ingest 报告：[[ingest-reports/2026-10-13-lecun-jepa|WHY 报告]]

## [2026-10-13] ingest | VICReg: Variance-Invariance-Covariance Regularization (Bardes, Ponce & LeCun, ICLR 2022)
三项防塌缩损失（不变 MSE + 方差 hinge + 协方差去相关），分支独立正则使两分支可用不同权重、架构、输入模态。线性评估 73.2%（1000 ep）；DW/DA 配置与 MS-COCO 图文检索优于 Barlow Twins，BYOL 在 DW/DA 直接塌缩；方差正则使 predictor 冗余，BYOL/SimSiam 的缓慢塌缩证据（嵌入 std 精确匹配 $1/\sqrt{d}$ 而表征层 std 下降）。全部新增/修改文案经 Gemini（gemini-3.8-flash:high）润色。
创建的页面：[[vicreg]], [[source-vicreg-variance-invariance-covariance-regularization]]
更新的页面：[[non-contrastive-ssl]]（source_count 1→2，VICReg 段补一手源与证据）, [[jepa]]（VICReg 链接）, [[contrastive-learning]]（batch size 实证，source_count 9→10）, [[index]], [[log]]
ingest 报告：[[ingest-reports/2026-10-13-vicreg|WHY 报告]]

## [2026-10-13] maintenance | VICReg ingest 文案整页重润色
应用户要求改为整页结合论文全文润色：每个触及页面（vicreg、source-vicreg、non-contrastive-ssl、contrastive-learning、jepa）连同论文 pdftotext 全文送 `pi --model google/gemini-3.8-flash:high`，以论文为准核对并补入硬事实（半监督 54.8/69.5、迁移 Places/VOC/iNat/COCO det 数字、expander 双重作用、标准差而非方差的梯度论证、多模态分支异系数）。Gemini 幻觉 2 处已人工核对修正：SimSiam 增益数字（论文无，改为"增益更小"）、Sobal 平凡解结论误挂 [^src-vicreg]（改挂 [^src-jepa-focus-on-slow-features]，source-summary source_count 1→2）。
更新的页面：[[vicreg]], [[source-vicreg-variance-invariance-covariance-regularization]], [[non-contrastive-ssl]], [[contrastive-learning]], [[jepa]], [[log]]

## [2026-10-13] ingest | WorldTS: World Modeling for Multimodal Covariate-aware Time Series Forecasting (Zhu et al., arXiv:2609.31162)
多模态协变量（数值/文本/图像）编码为潜表征直接条件化未来状态预测：Stage 1 用共享编码器编码真值未来观测的状态做 stop-gradient state matching（L1+cosine）+ VICReg 防塌缩正则，Stage 2 冻结编码器与 predictor 只训解码器（预测+重建）。数值协变量 12/12 数据集平均 MSE/MAE 最低、Time-MMD 8 域 16 组对比 14 组第一、MMSP MSE 0.061 最低；消融中单阶段观测空间训练误差更高。新建技术页接住 TimeAlign/LatentTSF 谱系；核实 UrbanFM 的 WorldST（数据语料组件）与 WorldTS 无关，不构成混淆。
创建的页面：[[worldts]], [[latent-space-future-state-prediction]], [[source-worldts]]
更新的页面：[[world-model]]（时序迁移段，source_count 1→2）, [[jepa]]（时序实例，source_count 2→3）, [[vicreg]]（时序应用段，source_count 2→3）, [[constrained-text-fusion]]（CFA 下游采用，source_count 3→4）, [[time-mmd]]（谱系表新增行，source_count 5→6）, [[texts-as-auxiliary-variables]]（融合策略表新增行，source_count 1→2）, [[heterogeneous-covariates]]（非同质化路线，source_count 1→2）, [[multimodal-time-series-forecasting]]（WorldTS 段落，source_count 19→20）, [[index]], [[log]]
ingest 报告：[[ingest-reports/2026-10-13-worldts|WHY 报告]]

## [2026-10-13] maintenance | WorldTS 页面归因措辞改写
对齐 2026-10-08 MoBA 归因口径：删逐句「论文提出/论文报告/据论文/论文自述」前缀与「不代表/不构成」式免责句；实证数字靠「设置+脚注」定位（证据节开头一句声明来源与协议），机制段主语改为 WorldTS/模块名并补设计动机（state matching 塌缩 → VICReg 正则，动力学学习与解码耦合 → 两阶段解耦），Table 5 逐 horizon 例外直接陈述；仅定位性断言保留归因（worldts 与 source-worldts 各 1 处）。ingest 报告数值备注的 MMSP 数字不一致改为待查记录。
更新的页面：[[worldts]], [[latent-space-future-state-prediction]], [[source-worldts]], [[multimodal-time-series-forecasting]], [[world-model]], [[jepa]], [[vicreg]], [[constrained-text-fusion]], [[time-mmd]], [[ingest-reports/2026-10-13-worldts|WHY 报告]], [[log]]

## [2026-10-13] maintenance | WorldTS ingest 文案重润色
WorldTS ingest 触及的全部文案（3 整页 + 8 处局部段落/表行/单句）连同论文 pdftotext 全文送 `pi --model google/gemini-3.8-flash:high` 重新润色，逐字 diff 核对后仅应用 4 处安全改动：worldts 开头段去「出发点：」标签、补「会把…纠缠在一起」因果连接并把「各模态编码器」精确为「各模态专用编码器」；multimodal WorldTS 节首句按「机制／两阶段训练」切分；source-worldts「MMSP 图像协变量最低」补「预测误差」；heterogeneous 非同质化节整段换 Gemini 拆句版。Gemini 其余改动整体回退（违规约 20 处，要点）：latentspace 新增「取适中」「全面上升」判断（论文与原表只支持非零最优、误差上升）；worldts 无中生有「联合优化编码器与 predictor」、删证据节首声明与消融「六变体」、把「逐超参扫描」误作「单超参扫描」、「无一致增益」丢「一致」、「沿用」降格为「参考」、丢「（PatchTST 式）」；jepa「…的思想」被改成「…的机制」并删引号；time-mmd 表行「用其中 8 域」丢「其中」指代；constrained-text-fusion 表行丢「下游采用：」关系定位、「原文」被改「原设计」；texts 段 "latent-state-space residuals" 丢 "-space"；vicreg 节丢「两组序列」限定；world-model 节「真值」被改「真实」；multimodal 节丢「与上列方法不同：」定位并新增「显著」。数字、数据集、指标、[^src-*] 脚注、[[wikilink]]、LaTeX、表格与标题结构、frontmatter、两处「论文将其定位为」归因均零变化；source-worldts 润色后 353 个中文字符（300–500 内）。
更新的页面：[[worldts]], [[source-worldts]], [[multimodal-time-series-forecasting]], [[heterogeneous-covariates]], [[log]]

## [2026-10-13] ingest | VISReg: Variance-Invariance-Sketching Regularization for JEPA training (Wu, Balestriero & Levine, arXiv:2606.02572)
把 VICReg 的协方差正则替换为 Sliced Wasserstein sketching、保留方差项的联合嵌入训练正则化：stop-gradient 归一化解耦 scale/shape，塌缩区梯度有界（SIGReg 在塌缩区梯度消失），复杂度 O(NDK)，切片数 K 可按 GPU 数分摊保持常数。ImageNet-1K 预训练 ViT-B/L：域内线性探针落后 DINO/iBOT，OOD 六数据集平均 70.63 超过 ImageNet-1K 预训练对比组，ImageNet-22K 训练后 72.94 与 10 倍数据 DINOv2（72.93）相当；低质量数据（ImageNet-LT 35.14、Galaxy10 80.76）经 shape 4:1 重加权后为各方法最好。数值备注（Figure 3 显存口径歧义、消融/主模型视图数口径不一、OOD 结论限定 IN-1K 预训练组）记入 ingest 报告，未触发矛盾流程。
创建的页面：[[visreg]], [[sliced-wasserstein-distance]], [[source-visreg]]
更新的页面：[[jepa]]（训练节补正则化演进句，source_count 3→4）, [[vicreg]]（谱系位置补 VISReg 后继关系，source_count 3→4）, [[non-contrastive-ssl]]（二阶统计量→全分布形状演进，source_count 2→3）, [[index]], [[log]]
ingest 报告：[[ingest-reports/2026-10-13-visreg|WHY 报告]]

## [2026-10-13] ingest | LeJEPA: Provable and Scalable Self-Supervised Learning Without the Heuristics (Balestriero & LeCun, arXiv:2511.08544v3)
把 JEPA 防塌缩从启发式换成分布目标：证明各向同性高斯是协方差标量约束族内唯一最小化 worst-case 下游预测风险的嵌入分布（线性探针偏差/方差两引理 + k-NN/kernel 积分平方偏差定理），以 SIGReg（1D 随机投影 + Epps-Pulley 特征函数检验，损失/梯度/曲率有界，O(N)）实现，预测损失与正则的单超参凸组合移除 stop-gradient/teacher-student/调度器。10+ 数据集、60+ 架构超参扫描无塌缩；训练损失与下游准确率 Spearman 85%、λ 缩放律修正后 93.8–99.2%（无标签模型选择）；Galaxy10 域内预训练超 DINOv2/v3 迁移；IN-1K 在线线性探针 ViT-L 77.1%、ConvNeXtV2-H 78.5%、摘要口径 ViT-H/14 79%；1.8B ViT-g 平稳训练。数值备注（正文 consistently outperform 与 Table 2 1-shot 均值出入、Fig 11 与附录 Fig 19 相关数取整差、Table 5 自然图像小数据集上 I-JEPA/22K 迁移仍更高）记入 ingest 报告，未触发矛盾流程；并发 VISReg ingest 期间恢复 jepa.md 被误删的 [^src-worldts] 脚注定义。
创建的页面：[[lejepa]], [[sigreg]], [[isotropic-gaussian-embeddings]], [[source-lejepa]]
更新的页面：[[jepa]]（训练节补 LeJEPA 分布目标段，source_count 4→5）, [[vicreg]]（谱系位置补矩检验退化极限与 Thm 3 批评，source_count 4→5）, [[non-contrastive-ssl]]（新增 LeJEPA 分布目标节，source_count 3→4）, [[index]], [[log]]
ingest 报告：[[ingest-reports/2026-10-13-lejepa|WHY 报告]]

## [2026-10-20] ingest | TrajAR: Long-Term Trajectory Prediction at Urban Intersections via Multi-scale Interaction Perception (IJCAI-26, pp. 2635–2643)
路口多道路使用者轨迹预测。论文把任务难点定位为隐式交互与长时预测：隐式交互由运动趋势、使用者类型、信号状态与路权规则共同决定（近距离不等于交互）；长时预测上逐步自回归累积误差、非自回归整体偏置。解法是把自回归单位从 next-step 换成 next-scale（VAR 思路），配三次插值构造细尺度起点、block-wise causal mask、全尺度 RMSE；编码器为运动趋势层 + Motion MoE（类型/信号 indicator experts + 8 个趋势 route experts）+ 高斯核边权 GAT + Transformer 情境感知。
创建的页面：[[source-trajar]], [[trajar]], [[scale-wise-autoregressive-decoding]], [[motion-moe]], [[intersection-trajectory-prediction]]
更新的页面：[[mixture-of-experts]]（新增「在轨迹预测中的应用（Motion MoE）」节 + 相关技术链接，source_count 10→11）, [[moe-in-time-series-and-spatio-temporal]]（1.1 异质性补 TrajAR 动机条、门控表补「学得质心 + Sigmoid 亲和度」、专家形态表补「属性查表 + 质心路由 FFN」、相关页面，source_count 31→32）, [[climatear]]（相关页面补 [[scale-wise-autoregressive-decoding]] 交叉链接）, [[index]], [[log]]
ingest 报告：[[ingest-reports/2026-10-20-trajar|WHY 报告]]
数值备注：表 1/2 的 Imp.(Δ%) 行以逐列最优基线为参照、分母取本方法自身（28 格逐列复算与 Imp 行的差均在 0.1pp 内，均值 19.2%）；摘要「平均提升 23.8%」按 KI-GAN 参照、ADE/FDE 八格同口径复算为 23.9%，换成基线分母为 19.1%，正文未声明该约定。表 3 四列为 Motion MoE｜GAT & ESA｜Fully Connection｜Decoder（PDF 里是两行表头），正文 +118.1%/+105.8% 与 +115.6%/+103.1% 分别对应只移除 Motion MoE、只移除 GAT & ESA 的行，与表格自洽（初版把表头读成「Motion GAT & MoE｜ESA」三列而误判，已修正）。

## [2026-10-20] maintenance | TrajAR ingest 复核修正 + index 重建
复核指出三处需改：（1）表 3 表头为两行排版，四列是 Motion MoE｜GAT & ESA｜Fully Connection｜Decoder，初版读成三列后推出的「正文归因与表格不符」不成立，已删并按正确列逐行重算（去掉 MoE +118.1%/+105.8%、去掉 GAT & ESA +115.6%/+103.1%，均与正文一致）；（2）摘要 23.8% 的待查项收口：Imp 行在 28 格上与「逐列最优基线为参照、本方法为分母」复算的差均在 0.1pp 内，23.9% 的 KI-GAN ADE/FDE 八格口径是唯一落在 0.1pp 内的候选，换成基线分母为 19.1%；（3）InD-Frankenburg 的 ADE 最优基线是 STDAN 0.572（不是 FJMP 0.583），已改正。核算细节收归 [[trajar]] 的待查节，其余文件只留一句 + 指向。另：[[intersection-trajectory-prediction]] 补 [[source-adaptraj]] 同任务不同轴向的链接与区分说明，[[motion-moe]] 同步补链；按复核要求重建 [[index]]（按 frontmatter type 分五段、字母序、每页一条）。另补做 Gemini 润色：5 页输出均整页可用性不达标（扩写 22–57%，4 页结构校验不通过，其中 [[trajar]] 丢掉了「28 格复算差 ≤0.1pp」的证据），整页不采用，只取 3 处归属补写（[[motion-moe]]、[[intersection-trajectory-prediction]]、[[source-trajar]]）。

## [2026-10-23] ingest | MAR + VAR：连续 token 自回归与 next-scale 自回归（arXiv:2406.11838 / arXiv:2404.02905）
结合 ingest 两篇同期"重新设计视觉自回归单位"的论文。MAR（Tianhong Li、Yonglong Tian、Kaiming He 等，MIT/Google DeepMind/清华，NeurIPS 2024，PDF 内核实）论证 VQ 并非自回归的必要条件：per-token 概率分布由小型去噪 MLP（Diffusion Loss）在连续潜空间建模，并把 raster AR、随机顺序 AR、masked generative 统一为广义自回归（MAE 式双向注意力 + next set-of-tokens prediction）；MAR-H 943M ImageNet 256×256 w/CFG FID 1.55（对照 DiT-XL/2 2.27），MAR-L 400ep 训练 2.6 天 vs DiT-XL/2 4.6 天（16×8 V100）。VAR（Keyu Tian 等，PKU/ByteDance，arXiv:2404.02905v2，PDF 内标注 Preprint. Under review.）把自回归单位换成整张 token map：多尺度 VQVAE 残差量化 + 块状因果注意力，尺度间自回归、尺度内并行；VAR-d30 2B FID 1.73（rejection sampling）、约 20× 快于 VQGAN、对 DiT-XL/2 45×，并报告 18.5M–2B 的 LLM 式 power-law scaling（Pearson ≈ −0.998）与零样本 in/out-painting、类条件编辑。两文同期不同团队、互不引用；wiki 将三条"组间自回归 + 组内并行"路线（MAR 随机组 / VAR 尺度组 / TrajAR 连续坐标尺度组）统一接线，ClimateAR、TrajAR、generative-time-series-forecasting 等页原先引用 VAR 范式均无一手源页，本次补上。
创建的页面：[[source-2406-11838-mar]], [[diffusion-loss]], [[masked-autoregressive-model]], [[source-2404-02905-var]], [[next-scale-prediction]]
更新的页面：[[masked-generative-modeling]]（MAR 统一视角改写"与自回归不同"的二分表述 + VQ-16/KL-16 rFID 对照，source_count 1→2，confidence low→medium）, [[mae]]（新增"架构形式在生成模型中的复用"节，1→2）, [[dit]]（Subsequent Impact 补 MAR/VAR 两条对照，4→6）, [[latent-diffusion-models]]（新增"在自回归生成中的复用"节，2→3）, [[jit]]（意义节补同作者前作谱系，1→2）, [[scale-wise-autoregressive-decoding]]（VAR 一手源接线 + 四点批评作移植动机，2→3）, [[climatear]]（VAR 范式一手引用，1→2）, [[generative-time-series-forecasting]]（VAR 范式一手引用，20→21）, [[index]], [[log]]
ingest 报告：[[ingest-reports/2026-10-23-mar-var|WHY 报告]]
数值备注：MAR pdftotext 提取的 Table 4 w/o CFG 列部分单元格缺失，w/ CFG FID 列 9 值按行序对齐（与正文 1.55/2.35 叙述一致）；VAR 为 arXiv v2，接收 venue 未在 PDF 内核实；VAR 摘要"20× faster"口径为相对 VQGAN/ViT-VQGAN，相对 DiT-XL/2 为 45×。

## [2026-10-24] ingest | MiTA: Mixture of Top-k Attention（arXiv:2602.01219）
把 attention 的二次复杂度重述为 fast-weight 宽度问题。论文先把 SDPA 写成宽度等于序列长度 $N$ 的两层 fast-weight MLP（权重为缩放后的 K、V，偏置零，激活 exp），据此提出五维分类法（缩放策略／专家数量／专家类型／专家构造／路由拓扑），把 Linear attention、Linformer、Agent attention、TTT、Deformable DETR、DAT、MoBA、NSA、Spark attention、DSA 排进一张表（Table 1）。方法 MiTA 同时走压缩与路由：landmark query 取该层 $Q$ 的分段平均池化（$m=25$），一次打分同时供 top-$k$ 选 KV（$k=25$，专家组宽度固定）与 landmark values，共享专家对全体 query 常开，query 以 argmax 路由到 $1$ 个专家后拼接做单次 attention（式 5–12，Algorithm 1；每 query 看 $m+k=50$ 对）。证据以 ImageNet-1K/ViT 尺度为主：从头训练 MiTA-ViT-T 72.9 vs ViT-T 73.1、S 78.5 vs 77.9，MACs 略低、参数相同；ImageNet-21K 微调四尺寸均为 ViT 之后第二名（75.6/80.9/82.8/85.5）；ADE20K 仅换 Segmenter 解码器时 Tiny 双指标反超；LRA 平均 59.26 vs full attention 59.37。两处机制主张（形变专家 vs 刚性块、可复用 top-$k$ 集合 vs 逐 query top-$k$）只有分析论证，全文无 MoE/top-$k$ attention baseline、无 $m/k/s$ 消融、无 MoE 家族同台对照；token-pruning、$(m,k)$ 外推、checkpoint 换机制三项只有热图/曲线，无表格数值。
创建的页面：[[source-2602-01219-mita]], [[fast-weight-mlp-view-of-attention]], [[fast-weight-scaling-taxonomy]], [[deformable-fast-weight-experts]], [[mita-attention]]
更新的页面：[[mixture-of-experts]]（MoE 原则用于 attention 补 fast-weight 专家与 MiTA 段 + 相关技术两条，11→12）, [[moba-attention]]（范围与边界补 MiTA 对刚性块的判断，1→2）, [[linear-attention-unified-framework]]（新增与 fast-weight scaling 视角的分工节，3→4）, [[cbsa]]（新增压缩支下游节：landmark query 与 patch 池化口径，1→2）, [[representative-token-extraction]]（Landmarks 行补 MiTA 取法，1→2）, [[index]], [[log]]
ingest 报告：[[ingest-reports/2026-10-24-mita|WHY 报告]]
数值备注：源为 LaTeXML 转换的 HTML 全文（`raw/2602.01219-mita.md`），arXiv 题名与正文题名不一致；Table 1 名义五维、实际四列（专家类型与数量合并），NSA 行仅剩缩放策略一格、其余三维丢失，Deformable DETR 年份标为 2017 而正文引 Zhu et al. 2021；Table 2 的黑/灰行（同配方重训 vs 引自原论文）依赖印刷颜色，转换后不可恢复，因此哪些行可比未定；式（7）缺 $1/\sqrt d$，与式（3）、Algorithm 1 的口径不一致；式（3）的等价不严格（$\hat V$ 含依赖 $q$ 的归一化因子）；Fig. 6–8 与 Fig. 5 的数值只在图内，全部记为不可读。

## [2026-10-24] maintenance | MiTA ingest 文案交 Gemini 润色压实
五个新页（source / fast-weight 视角 / 分类法 / 形变专家 / MiTA 机制）连同文体规则送 `omp -p --model google/gemini-3.8-flash:high`（无工具、无会话）做压缩。首轮输出把语体推向书面文言（「遂、亦、须、未予、仅余」等），整体弃用；第二轮在 prompt 里禁掉文言虚词与评价性措辞、要求表格/mermaid/frontmatter 逐字保留后重跑。核对方式：字节级抽查 frontmatter、全部表格块、mermaid 块与脚注定义均与原稿一致（脚本比对通过），随后仅保留不改变断言强度与信息量的改写。共回退 8 处：共享专家「类比 shared expert」的归属、专家数量与硬件「挂钩」被写成「决定」、分类维度「不含评测口径」被写成「未涵盖评测任务」、「不能互相替代」被删、复杂度上界「只覆盖式（10）」被写成「注意力合并步」、「唯一取得某列最优的表」被写成「该任务」、Fig. 7 的「先以较小 $m,k$ 训练」被泛化成「小参数」、「只有分析论证」被抬成「理论论证」。另按用户要求把被触及页面里的非 LaTeX 公式改为 `$...$`（mixture-of-experts 的 dense MoE 门控式、Time-MoE 的 $f_i\times r_i$、MAGE 的 $A^{(k)}$ 差分图、Mamba-MoE 的 $G_\ell$ 式、representative-token-extraction 的 $R(U_k^{\top}Z)$ 与两处 $O(N^2)$、cbsa 复杂度表）。尚未完成：cbsa 页仍存在与 index 对 QUEST 描述的既有矛盾（本次论文不涉及 QUEST，未处理）。
更新的页面：[[source-2602-01219-mita]], [[fast-weight-mlp-view-of-attention]], [[fast-weight-scaling-taxonomy]], [[deformable-fast-weight-experts]], [[mita-attention]], [[mixture-of-experts]], [[cbsa]], [[representative-token-extraction]]

## [2026-10-24] lint | 全库 Lint（1286 页）
严重 12 项：frontmatter 缺必填字段 9 处（building-schrodinger-bridges 缺 confidence；cora-tsfm、pristi、source-flownet 缺 created；overview 缺 source_count/confidence/status；stgformer 缺 source_count；time-llm 缺 status），引用无定义 3 处（source-loft 的 `src-loft` 5 次引用无定义；spatio-temporal-foundation-model-landscape 的 `src-gpt-st`、spatio-temporal-foundation-model 的 `src-urbangpt` 均未定义）。警告 121 项：source_count 与正文唯一引用数不一致 58 页（34 页少报、24 页多报；387 个 source 页中 356 页符合约定，7 页声明 1 却零引用）；悬空 wikilink 目标 63 个（83 处，已排除 log.md 与 assets，`\|` 转义已归一化），其中 5 处仅缺 `source-` 前缀（astgcn、flashst、frets、stg-mamba、timexer），6 处为垃圾占位（`raw`、`mask`、`source-sec4.2.2`、两个 PDF 路径），其余为提及但未建页的概念或作品（information-bottleneck、gradient-accumulation、seq2seq、pathformer 等）。信息 1392 项：1219 页 last_updated 超过 30 天且 status: active（最早 2025-07-25）；136 页 confidence: high 而 source_count < 2；37 处 footnote key 与 source 页 slug 不一致（src-lagllm→source-lagllm-icml2026 等 7 组）；4 个非元页零内联引用。孤立页 0，type 越界 0，superseded/disputed 越界 0，脚注指向不存在页 0。修复建议见当日 lint 报告，待批准后应用。

已应用（用户批准第 1–3 批，source_count 改写与 footnote key 统一未动）：
- 补 frontmatter：building-schrodinger-bridges 加 `confidence: medium`；cora-tsfm 与 pristi 加 `created: 2026-05-31`（据 log 创建条目）；source-flownet 加 `created: 2026-09-17`；overview 加 `source_count: 0` / `confidence: medium` / `status: active`；stgformer 加 `source_count: 1`；time-llm 加 `status: active`。
- 补引用定义：source-loft 加 `[^src-loft]: [[source-loft]]`；spatio-temporal-foundation-model-landscape 加 `[^src-gpt-st]: [[source-gpt-st]]`；spatio-temporal-foundation-model 加 `[^src-urbangpt]: [[source-urbangpt]]`。
- 修链接：astgcn（heterogeneous-spatial-attention、traffic-forecasting）、flashst（urbanpg ×2）、frets（rstib-mlp）、stg-mamba（rivermamba）、timexer（kite）补 `source-` 前缀；`[[raw|DCRNN source paper]]`→`[[source-dcrnn|…]]`；`[[mask]]` 改纯文本；`[[ELF]]`→`[[elf|ELF]]`；`[^sec4.2.2]` 定义由 `[[source-sec4.2.2]]` 改为 `[[source-channelmts]]`；source-trace-as-state 与 source-eac 的两处 PDF wikilink 改为代码路径（EAC 的 PDF 不在 `raw/` 下，已注明链接移除）。
- 复核：64 页 frontmatter 必填字段缺口 0，`[^src-*]` 无定义 0（log.md 除外），悬空目标由 63 降为 52（余下全部是「提及但未建页的概念/作品」）。
更新的页面：[[log]]


## [2026-10-24] maintenance | mita-attention 补「数据流与维度」节
新增一节，按 Algorithm 1 的形状注记逐行核对（`raw/2602.01219-mita.md` 的 `// [N, m]`、`// [m*k]`、`// [d, m]`、`cu_seqlens_q=CumSum(BinCount(...))`、`cu_seqlens_k=[0,k,…,mk]`）：张量清单 12 行、逐步形状变化 11 行、三处结构要点（key 侧宽度变常数、路由为 $N\to m\to N$ 往返、路由分数与共享专家 logits 同源）、单 query 路径与配置换算（$25+25$ 与 ADE20K $36+36$、$N=1024$）。文案经 `omp --model google/gemini-3.8-flash:high -p`（`--no-tools --no-session`）润色，公式/表格/脚注逐字比对通过，改动仅措辞；回退 1 处（$36\times36=1296$ 的「并集上限达到」改回「上限为」，避免读成实际覆盖全部 token）。
更新的页面：[[mita-attention]]


## [2026-10-24] maintenance | mita-attention 数据流节改为分阶段计算图块
按用户要求撤掉「张量清单」与「逐步形状变化」两张表（线性罗列无法体现并行支路与矩阵乘法消维），改为 Stage 1–4 的 `aligned` 块：Stage 1 池化、Stage 2 打分 + Top-$k$ + gather、Stage 3 分两支路（A 共享专家、B 形变专家）并行、Stage 4 拼接收敛。每行按「公式 & 维度推导」对齐，矩阵乘法用 `\bcancel{}` 标出被消去的维度，规约/采样用 `\xrightarrow{\text{沿某维 …}}` 标注方向，gather/ArgSort 标明索引张量形状如何作用于原张量。补记 $Q^{(i)}\in[d,n_i]$ 的定义，$\arg\max$ 记号改为 $\operatorname{ArgMax}_{m}$ 以消除维度歧义。散文部分（维度符号、支路定义、实现说明、结构要点、配置换算）送 `omp --model google/gemini-3.8-flash:high -p`（`--no-tools --no-session`）润色，逐段校验行内 `$...$` 序列与原稿逐字节一致后应用，改动仅措辞。
更新的页面：[[mita-attention]]

## [2026-10-24] ingest | DeepSeek-V3.2：DSA（arXiv:2512.02556）
DSA 用 FP8 lightning indexer 给每个前序 token 打分，每个 query 只对 top-$k$ 个 MLA latent 做注意力：主注意力 $\mathcal{O}(L^2)\to\mathcal{O}(Lk)$，indexer 仍 $\mathcal{O}(L^2)$。继续预训练两阶段，warm-up 2.1B token（冻结除 indexer 外参数）、sparse 943.7B token（$k=2048$，indexer 输入 detach）。质量 parity 只有定性表述（唯一数字 AA-LCR +4），成本只有 Figure 3 曲线；无 $k$ 敏感性、无 indexer 消融、无 NSA/MoBA 同台对比、评测止于 128K。
创建的页面：[[source-2512-02556-deepseek-v3-2]], [[deepseek-sparse-attention]], [[deepseek-v3-2]]
更新的页面：[[fast-weight-scaling-taxonomy]] 1→2, [[deformable-fast-weight-experts]] 1→2, [[kv-cache-compression]] 3→4, [[moba-attention]] 2→3, [[index]]
ingest 报告：[[ingest-reports/2026-10-24-deepseek-v3-2|WHY 报告]]
数值备注：源按 arXiv HTML v1 新建 `raw/2512.02556-deepseek-v3-2.md`；Figure 3、Figure 7、Table 4 的 ICPC 行在转换中残缺。


## [2026-10-24] ingest | Native Sparse Attention（NSA，arXiv:2502.11089）
论文把稀疏注意力拆成推理加速与训练可微两个约束，指出推理期插入的方法至少有一个阶段拿不到加速、逐 head 独立选块在 GQA 下访存量退化为组内并集，ClusterKV 的聚类与 HashAttention 的逐 token 读取则破坏计算图连续性与块访存。NSA 的解法是把每个 query 的前序 KV 重映射成三条支路：块压缩（$l=32$、步长 $d=16$ 的带块内位置编码 MLP）、块选择（$l'=64$、top-$n=16$，重要性分直接复用压缩支路的注意力分数，GQA 组内各 head 求和后共用一份选块）、滑动窗口（$w=512$）；三支路各自 softmax，再由 sigmoid 门控加权求和，$N_t=\lfloor (s-l)/d\rfloor+nl'+w\ll t$。kernel 侧按 GQA 组把组内全部 query head 装入 SRAM、共享同一组块索引，解码期每步只读 $N_t$ 个 token。证据：27B 总参 / 3B 激活模型在 8k 上预训练 270B token（§1 写 260B，两处不一致），Table 1 平均 0.456 vs 0.443（9 项中 7 项更高），Table 2 LongBench 平均 0.469 vs Full 0.437 / Exact-Top 0.423，Table 3 AIME 24 在 16k 生成限制下 0.146 vs 0.092，Figure 6 在 64k 上 forward 9.0× / backward 6.0×，Table 4 解码 11.6×（5632 vs 65536 等价 token）。边界：单一模型规模、$l,d,l',n,w$ 无消融、对照全为推理期稀疏方法、未与 MoBA 一类训练期稀疏同台、加速比来自 Triton 实现与按访存量推算的期望值。
创建的页面：[[source-2502-11089-nsa]], [[native-sparse-attention]]
更新的页面：[[fast-weight-scaling-taxonomy]]（Table 1 补 NSA 行三维并标注来源，source_count 2→3）, [[mita-attention]]（补拼接单次 softmax vs 三分支门控的对照表，1→2）, [[deepseek-sparse-attention]]（补四处结构差异，1→2）, [[moba-attention]]（补谱系定位，3→4）, [[mixture-of-experts]]（补门控合并与选块打分来源，12→13）, [[kv-cache-compression]]（补训练期块稀疏一段，4→5）, [[index]], [[log]]
ingest 报告：[[ingest-reports/2026-10-24-2502-11089-nsa|WHY 报告]]
数值备注：Table 2 有一列表头在 PDF 文本层缺失（位置在 GovRptDur 与 PassR-en 之间，数值完整、计入 Avg，未代填子集名）；token 数 260B（§1）/270B（§4.1）并列报告；§4.3 的 2560 token 预算与 Table 4 在 32768 下的 3584 并列（2560 等于 Table 4 中 16384 的值）；Table 4 的 5632 与 §5.2 的 $\lfloor (s-l)/d\rfloor$ 差 2 个 token（取整）；Figure 6 backward 面板有一处残留的「9.0 ×」标注，按正文 6.0× 取值；Figure 4、Figure 5、Figure 7 无数值可抄；式 (9) 的求和下标 $m,n$ 与 top-$n$ 冲突，页内改用 $a,b$ 并注明。


## [2026-10-24] ingest | Agent Attention：softmax 与线性注意力的整合（arXiv:2312.08874）
Agent attention 把注意力从 $(Q,K,V)$ 扩成四元组 $(Q,A,K,V)$：$n$ 个 agent token $A$ 先以 query 身份从 $K,V$ 聚合出 agent feature，再以 key 身份广播回全部 query，$Q$ 与 $K$ 之间不再两两配对。论文的核心论断是式 4 的恒等式 $\sigma(QA^{\top})\sigma(AK^{\top})V=\phi_q(Q)\phi_k(K)^{\top}V$（$\phi_q=\sigma(QA^{\top})$、$\phi_k=\sigma(AK^{\top})^{\top}$），即两段 softmax 的复合等价于以 agent token 参数化的核化线性注意力；按结合律先算 $\phi_k(K)^{\top}V$ 正是 aggregation 一步，$n$ 即核映射维数，模块总开销 $4NC^2+NC+2nNC+2NnC+k^2NC$（式 7），相对 $\mathcal{O}(N^2)$ 为 $\mathcal{O}(Nnd)$。模块另加由列/行/块三分量构成的 agent bias 与 DWC。证据：ImageNet-1K Agent-DeiT-T 74.9 vs 72.2、Agent-PVT-S 82.2 vs 79.8（20.6M vs 24.5M）、Agent-Swin-T 82.6 vs 81.3、Agent-CSwin-B 84.7 vs 84.2（Table 1、Table 13）；COCO Agent-PVT-L box AP 46.9 vs 42.9（Table 2）；ADE20K Agent-PVT-T mIoU 40.18 vs 36.57（Table 3）；$224^2$ 实测 CPU 1.7–2.1 倍、GPU 1.4–1.7 倍（Fig. 5），$1024^2$ 省 75% FLOPs（Fig. 7b）；Stable Diffusion 上 1.84 倍/1.69 倍加速且 FID 由 28.84 降至 28.42（Table 9）。边界：仅视觉任务，无长序列与语言建模；agent token 数只在 Agent-Swin-T 上消融；与 GPViT/GRL 仅有定性区分；源文无 DeiT-III 与 Agent-ViT 行。
创建的页面：[[source-2312-08874-agent-attention]], [[agent-attention]]
更新的页面：[[mita-attention]]（共享专家即 aggregation + broadcast 两段，source_count 1→2）, [[fast-weight-scaling-taxonomy]]（Agent attention 行补一手佐证，澄清 Agent-ViT 出处，2→3）, [[cbsa]]（「无收缩」一行补一手形式，2→3）, [[representative-token-extraction]]（第 4 类补 Table 17 取法证据并修正「可学习 token」表述，2→3）, [[linear-attention-unified-framework]]（新增「核函数的另一类取法：中介 token」一节，4→5）, [[index]], [[log]]
ingest 报告：[[ingest-reports/2026-10-24-2312-08874-agent-attention|WHY 报告]]
数值备注：pymupdf 转储把上标压平（2242=224²、10242=1024²、72/562=7²/56²），式 2–7 的 LaTeX 被换行打散；Fig. 4/5/6a/7/9/10/11 为曲线或可视化，无数值可读，CPU 1.7–2.1 倍、GPU 1.4–1.7 倍与 75% 只取正文；正文 §5.1 的「30% 参数量」与 Table 1 复算 33.6% 不符（FLOPs 40.8% 相符），§5.4 的「同速 FID 低 0.9」只能由同 $r=0.2$ 的 28.68→27.77 复现而两行并不等速；COCO 训练用 80k/35k 子集（§D.2），与正文 §5.2 的 118K/5K 口径不同；Table 7 首行 Diff. 印作 `-0.0`；任务书所要求的 DeiT-III 与 Agent-ViT 对照在源文中不存在，Agent-ViT 数字出自 MiTA Table 2/3。


## [2026-10-24] ingest | Learning Weekly Urban Evolution（DeCoDy，ICLR 2027 投稿）
从真实交通数据的三项观测（邻接节点偏差起始错开并重叠累积、偏差跨午夜且滞后相关随相位变化、日 profile 共享但局部峰谷不同）推出三项建模要求。解法把预测写成相对收缩周期背景 $P_i(\tau)=\alpha\mu^{week}+(1-\alpha)\mu^{day}$（$\alpha=n/(n+\lambda)$，$\lambda=5$）的残差，由历史表示与已知未来日历逐时步生成节点持续性 $d_i$、驱动 $s_i[k]$ 与五个延迟档（1/2/3/6/12 步 = 5–60 min）的耦合 $A_{ij\ell}[k]$；耦合经尺度化归一使行增益低于 $\rho=0.8$，由此得到与 horizon 无关的响应上界。因 $d_i$ 在 horizon 内固定，递推的自回归项折叠为指数核卷积（$a_i=e^{-d_i}$、$b_i=(1-e^{-d_i})/d_i$），其余跨节点延迟耦合构成 $(I-\mathcal{K})r=r^{base}$，用零填充 FFT + 图消息的并行不动点迭代求解；正延迟使 $\mathcal{K}$ 幂零（精确解为 $Q=H$ 项 Neumann 级数），收缩性只用于每 4 次迭代检查一次的后验误差界（原始单位 ≤0.05，上限 64 次）。Table 1 的 16 个 setting 中 MAE 最低 14 个（SD 的 1 d 与 7 d 落后），7 天在四数据集 RMSE 全最低；Table 2 五个消融变体在 12 个 setting 全劣于完整模型但多数差距 0.1–1%；PEMS08 上 $H=2016$ 时并行 32.54 ms 对串行 1136.20 ms。边界：PEMS04/08 用节点子集不可与已发表全节点结果比数、模型中混入天气与事件因而无法分离归因、单种子、无参数量与端到端时延、未与 PDFormer 等延迟建模方法对比。
创建的页面：[[source-decody-iclr2027]], [[decody]], [[multi-delay-coupled-accumulation]], [[constrained-full-horizon-response-solver]], [[shrinkage-periodic-background]]
更新的页面：[[periodicity-modeling-in-time-series]]（路线五补收缩背景小节，source_count 17→18）, [[stid]]（报告数字表补 DeCoDy 主表一行，6→7）, [[source-fast-long-horizon-forecasting]]（补作为 DeCoDy 强基线的落点，1→2）, [[index]]
ingest 报告：[[ingest-reports/2026-10-24-decody|WHY 报告]]
数值备注：§4.2 正文写「lowest RMSE in 9 settings」，按 Table 1 逐格计数为 10 个，两处并列报告并以表格为准；Table 1 的粗体/下划线在 pymupdf 抽取中丢失，次优标记不可读；Fig. 4（$\rho$、$\lambda$ 敏感性）与 Fig. 5 案例只有曲线，数值只取正文与附录 B.4；全文未报告 MAPE、参数量、训练时长、端到端推理时延与显存实测；式 (5) 中 $P_i[k-1]$ 在 $k=1$ 的取值原文未给；$\eta$、$\phi$、$\epsilon$、$\sigma$ 的具体形式原文未定义。


## [2026-10-24] lint | 全库 Lint（1298 页）
严重 139 / 警告 46 / 信息 1219。严重项集中为 `confidence: high` 与 `source_count` 冲突（121 页 source_count=1、15 页 source_count=0）；警告项为 44 页 `source_count` 与正文唯一引用数不一致（少报 38、多报 6）、2 项语义问题；信息项 1219 条几乎全为 `last_updated` 超 30 天。`log.md` 的 3 项严重与 1 项警告是把追加式日志当页面解析的脚本误报，建议在 `scripts/lint.py` 加白名单。本轮 ingest 的 8 个页面无问题，按技能要求先报告、未改库。
报告：[[lint-reports/2026-10-24|lint 报告]]


## [2026-10-24] maintenance | DeCoDy 五页文案压实（polisher 不可用）
Polisher 子 agent 三次调用全部失败：两次 `MALFORMED_FUNCTION_CALL`（google/gemini-3.8-flash，重试 10 次耗尽），一次 `ECONNRESET` 等待 29 分钟，另一次子 agent 无文件读取工具。改用主 agent 手工压缩 + 一轮外部编辑意见。字符数降幅 2.0%–3.8%，未达技能建议的 10%–20%：五页正文以公式块、表格与维度注解为主，可删字面集中在已改写过的过渡句，继续压缩只能删事实或限定语，故停止。复核结果：数字、`[^src-*]` 唯一集、wikilink、表格与公式行逐项不变（合并相邻同源句使重复引用标记由 2 减为 1，段落级引用仍在）。备份在 `.scratch/*.before.md`。

## [2026-10-24] ingest | How Good Can Linear Models Be for Time-Series Forecasting?（SearchCast）
arXiv:2606.27282v2（PDF 标注 Preprint，ICLR 2027 投稿著录来自用户）主张长程预测的精度差距主要由预处理欠调而非模型容量造成：固定闭式 Ridge（channel-independent），把预算花在 context length / 局部归一化 / 正则 / 增广四轴的 $(g_h, g_s)$ 分组搜索上。8 个 benchmark 中线性类 7/8 平均最优（ETTh2 与 FITS 打平 0.334 vs 0.333，对 OLS 降幅最高 Exchange 14.8%）、6/8 胜非线性基线，两负均输 PatchTST 且都在最大两个数据集。三个诊断发现：最优 lookback 幂律指数 +0.46（ETTm2）至 −0.19（Exchange/Traffic），L=96 默认双向错误；局部归一化 62–100% 被选中且最优尾部分数 0.3%–30%；跨序列超参共享粒度是数据集属性。BDS 残差检验显示 PatchTST 优势并非来自非线性结构捕获。证据缺口：非线性基线取原论文数字非联合重调、计算成本无量化数字、SearchCast 链接为占位符。
创建的页面：[[source-2606-27282-ltsf-linear-models]], [[searchcast]], [[lookback-horizon-scaling]], [[trailing-fraction-local-normalization]], [[grouped-hyperparameter-search]]
更新的页面：[[ltsf-linear]]（补 Toner & Darlow 统一 → SearchCast 重估，source_count 3→4）, [[instance-normalization]]（补全窗口统计被搜索证据挑战，source_count 9→10）, [[lstf]]（补 lookback 幂律与 L=96 双向错误，source_count 5→6）, [[channel-independence]]（补 CI 超参共享粒度测量，source_count 15→16）, [[index]]
ingest 报告：[[ingest-reports/2026-10-24-2606.27282-ltsf-linear-models|WHY 报告]]
数值备注：PDF 表格加粗/下划线格式丢失（次优标记不可见）；Fig. 2 图内数值与单元格对应不可靠、Fig. 8 行序不可辨，均未入页；正文与 Fig. 3(b) 的 ETTm1 指数口径差异已在页面并列注明

## [2026-10-24] maintenance | 2606.27282 五页文案压实（polisher）
Polisher 子 agent 压缩 5 个新页正文后字符数约降 6%–10%（数字、表/图/节编号、LaTeX、wikilink、表格逐字保留）。回退项：polisher 输出删除了全部段内 [^src-*] 行内引用标记，违反引用义务约束，主 agent 在段落级逐一恢复后落盘；其余改动原样采纳。

## [2026-10-24] lint | 2606.27282 ingest 后复跑
本轮 11 个涉及页面 0 严重 0 警告；发现并修复初版 slug 含点号问题（`source-2606.27282-*` → `source-2606-27282-*`，按 MiTA 先例）。全库存量 severe 139（136 项 confidence/source_count 冲突为主）维持上午报告口径，未动。
报告：[[lint-reports/2026-10-24|lint 报告]]

## [2026-10-25] ingest | WITRAN: Water-wave Information Transmission and Recurrent Acceleration Network for Long-range Time Series Forecasting
NeurIPS 2023（北交大）。主张 long-range 需同时捕获 global-local 相关与长短周期重复模式，RNN 因信息遗忘（ECL 实证：输入超阈值后 LSTM/GRU 误差不再降）不能直接用；解法是把 RNN 输入按人工自然周期（$C\in\{12,24,48\}$，非 TimesNet FFT 自适应）重排成 $R\times C$ 网格，水平/垂直双向 GSC 递推（主/副状态 + selection gate 逐通道凸组合），反对角线 slice 并行把串行步数降到 $R+C-1=O(\sqrt L)$、内存 $O(L)$（论文口径"time complexity"；总算术量仍 $O(L)$，已在页面辨析）。5 数据集单通道、1h 频率、40 任务中 35 个 MSE 最优，long/ultra 平均 MSE 降 5.803%/14.275%（数据集级等权平均，无法逐任务复现）；效率只有定性曲线（无加速倍数，TimesNet OOM 未入图）。边界：周期人工设定且 $H\bmod C=0$、全部单通道、消融 ETTh1 336-720 全变体反超 WITRAN、未给最终超参与参数量。
创建的页面：[[witran]], [[recurrent-acceleration-network]], [[source-witran-jia-2023]]
更新的页面：[[periodicity-modeling-in-time-series]]（路线二加 WITRAN 小节，source_count 18→19）, [[timesnet]]（Connections 加周期设定对照，source_count 4→5）, [[patchtst]]（补 patch 洞察迁移到 RNN，source_count 7→8）, [[cross-period-sparse-forecasting]]（加同形不同用对照，source_count 1→2）, [[channel-independence]]（补单通道评估实例，source_count 16→17）, [[index]]
ingest 报告：[[ingest-reports/2026-10-25-witran-jia-2023|WHY 报告]]
数值备注：PDF 转文本对勾/叉号成 (cid:33)/(cid:37)、Table 3/4/9 数据集与方法名镜像、公式下标断裂（已复原）；$L$ 一符多义、式 (2) 维度标注疑与式 (5) 互换；§4.1 百分比聚合公式未给出（复核为等权平均）；Table 10 norm 列跨行合并缺值

## [2026-10-25] maintenance | WITRAN 三页文案压实（polisher 不可用）
外部模型（omp -p google/gemini-3.8-flash:high）三次调用全部中断/超时（600s、900s×2，"error: interrupted"），与 10-24 DeCoDy 轮同症状；首轮唯一产出降幅 0.8% 且私自新增两个 '5'，弃用。回退主 agent 手工压缩：[[witran]] -1.8%、[[recurrent-acceleration-network]] -2.7%、[[source-witran-jia-2023]] 0%。未达 10%–20% 目标：三页正文以数字、公式块、表/图/节编号与归因限定语为主，可删字面集中在连接词，继续压缩只能删事实，故停止。校验：数字 Counter、[^src-*] 唯一集、wikilink 集、公式块逐字、heading 集全部比对通过（witran 唯一 delta 为页内 "Stage 2" 自引用 +1 与删除句中一个 §3.2，非数据改动）。基线备份 .scratch/*.baseline。同轮顺带把 witran.md 数据流 Stage 2–4 重排为技能规定的支路列表 + 汇合结构，单行公式块包 \begin{aligned}，Stage 3/4 补维度注解。

## [2026-10-25] ingest | PENGUIN: Enhancing Transformer with Periodic-Nested Group Attention for Long-term Time Series Forecasting（AISTATS 2026）
复旦（Sun/Chen/Sun，小红书合作）。问题：LTSF 上 Transformer 是否有效仍在争议，论文回答的是注意力里没写周期。机制：在 PatchTST 式通道独立 patch embedding 上，把 [[alibi|ALiBi]] 的距离惩罚改成相位惩罚——$u=|i-j|\bmod P_S^{(r)}$（$P_S^{(r)}=P_r/S$，要求 $S\mid P_r$），三角折叠 $\min(u,P_S-u)$ 后乘固定斜率 $m_k=2^{-k/8}$ 加进 softmax 前的打分；多头分 $g$ 组、一组绑一个周期、组内 $n=h/g$ 头共享该组 $K,V$（$K,V$ 宽度 $g d_h$ 而非 $h d_h$），另留线性非周期组供 $\mathcal{P}=\varnothing$ 与「两者并存」。证据：9 数据集（$L=336$，$H$ 四个 horizon 平均）均值 0.300/0.330，CycleNet 0.317/0.339、CATS 0.319/0.339，但 6 个数据集分组里只有 ETT 与 Traffic 的 MSE 最低（Electricity 第三、Weather/Exchange 第二），且主表单种子无显著性检验；Table 3 显示偏置本身贡献最大（Traffic 0.407→0.396→0.390）；Table 7 显示 ETTm1 周期给错比不给更差（0.349 vs 0.343 正确）。边界：周期先验给定、作者自述不适合周期漂移信号、$g$ 与组-周期对应未消融、注意力仍 $N\times N$、效率只有对数散点无绝对值。次轮修正：旧页把机制写成「模运算即可」、把局限写成「非平稳上弱于 CATS」，与 Table 2 不符（MSE 更优、MAE 更差），本轮按表重述（属同源误读修正，非跨源矛盾）。
创建的页面：[[penguin]], [[periodic-nested-attention-bias]]
更新的页面：[[source-penguin]]（41 行英文摘要重写为机制/证据/未报告/数值缺陷四段，补 Table 2/10/3/7 数字）, [[alibi]]（新增「时序预测中的扩展」小节，source_count 3→4）, [[periodicity-modeling-in-time-series]]（路线三 PENGUIN 小节重写机制与证据强度）, [[hybrid-periodicity-decoupling]]（把 "learned period" 改为先验给定 + 折叠公式，source_count 1→2）, [[temporal-query-technique]]（PENGUIN 行补引用与分工说明，source_count 2→3）, [[traffic-forecasting]]（PENGUIN 条目换成 Traffic 实际设置与数值）, [[index]]
ingest 报告：[[ingest-reports/2026-10-25-penguin|WHY 报告]]
数值备注：表格加粗/下划线全丢，最优基线为按数值复算；正文「相对 Autoformer/FEDformer 改进 over 45%」与 Table 10 均值复算 42.6%/31.4% 冲突，两处并列；正文称 Electricity 上 CATS 更好但表格 MSE 相反（仅 MAE 成立）；Table 15 的 Weather $P/S=8/8$ avg 行等于其 720 行（排版错误）；百分比分母在不同段落不统一；p.13–14/18–20 右栏被裁切、Table 10 多数逐 horizon 单元格在文本层错位（仅 PENGUIN 行与聚合值可复原）；编码器层数、优化器、参数量/MACs 原文未给
## [2026-10-25] contradiction | HyperD（6 页 + 分析页） | 情况 1（主源取代二手摘要）
旧：`raw/hyperd-hybrid-periodicity-decoupling.md` 称 RFFT 高/中/低三频段聚类、短/长周期双编码器（STFE + FR-STFE）、fDMLP 去趋势解码器、Soft-DTW + 余弦相似度 DVA。新：arXiv:2511.09275v2 原文用日/周可学习周期表按时间戳取行相加得到周期剖面，残差 $R=X-S$ 在空间、时间两轴做 FFT → 复值 MLP → IFFT，DVA 把预测频谱按预定义 $F_{low}$ 切段后分别对周期支、残差支做 MSE；论文没有三频段、双路径与 fDMLP。解决方案：以原文重写 [[hyperd]]、[[source-hyperd-hybrid-periodicity-decoupling]] 与 4 个组件页，删除 [[demlp-decoder]]，新增 [[correction-hyperd-secondary-summary]] 记录逐条差异；`raw/` 未改。

## [2026-10-25] maintenance | 周期梳理页补数据流 + CycleNet 去检索误读
[[periodicity-modeling-in-time-series]] 的 HyperD、CycleNet 两节补分阶段维度块，明写 HyperD 的周期分量是「每节点 × 墙钟槽位参数表」、CycleNet 的 $Q$ 按 $t\bmod W$ 查表而非检索；同步修正三频段表、周期认知层级、分解粒度、路线四与时间线。[[residual-cycle-forecasting]] 与 [[cyclenet]] 补相位取值说明。全文改动的横向引用（fedformer / timesnet / dualsformer / pdformer / fgti / source-autoformer / traffic-forecasting）一并按原文校正。
创建的页面：[[correction-hyperd-secondary-summary]]
更新的页面：[[hyperd]]（source_count 1→2）, [[source-hyperd-hybrid-periodicity-decoupling]], [[periodicity-modeling-in-time-series]], [[frequency-aware-residual-representation]], [[spatial-temporal-attentive-encoder]], [[dual-view-alignment-loss]], [[hybrid-periodicity-decoupling]], [[cyclenet]], [[residual-cycle-forecasting]], [[index]]
删除的页面：[[demlp-decoder]]
ingest 报告：[[ingest-reports/2026-10-25-hyperd-correction|WHY 报告]]
数值备注：二手摘要与原文在作者、模块、基线数、消融与效率数字上系统性冲突（见更正页）；PEMS03 MAPE 非最优（DGCRN 15.42% vs HyperD 15.76%）；$T_1'$、Table 4 Reduction 基线与 $W_o$ 维度按上下文推断，已标 [INFERENCE]

## [2026-10-25] ingest | TQNet 补数据流与数值回打
同一源（arXiv:2505.12917v2，ICML 2025 / PMLR 267）的第二次 ingest。首轮缺前向数据流，且把 Table 2 Count 行的 22/24 误写成 24/24。本轮补 Stage 1–6 分阶段维度块：先按 $t \bmod W$ 从 $C\times W$ 参数表取 $[C,L]$ 片段作 Q，K/V 由输入投影，注意力在通道轴形成 $[C,C]$ 打分后消去通道维，多头拼回残差、压到 $d$、输出 $H$ 并反归一化；$W<L$ 时索引回绕、query 列按周期重复，式 3 的 $\sqrt{L}$ 与单头宽度不符，均标 [INFERENCE]。同时按原文补 §5 三条局限与附录 A.3 单周期假设，新增 Table 3 三配置实测（Traffic 上全自注意力 0.426 优于 Q=TQ 的 0.445）。polisher 输出相对草稿为 -1.9%/-2.0%/-4.4%；补相关页面与两处口径修正后终稿 -1.5%/-1.5%/+0.0%。未达 10%–20%：三页以数字、公式块与归因限定语为主，继续压缩只能删事实，故停止。
创建的页面：无
更新的页面：[[tqn]]（新增数据流、结构与复杂度、边界；性能 24/24→22/24）, [[source-tqn]]（补 arXiv/PMLR/raw 溯源，局限按 §5+A.3 重写，公式转 LaTeX，source_count 1）, [[temporal-query-technique]]（公式转 LaTeX，$W$ 表补 Solar/Weather 并修正 ETTm2，新增 Table 3 实测表）
ingest 报告：[[ingest-reports/tqn-2026-10-25|WHY 报告]]
数值备注：源 md 丢失 §5 第三条局限（Figure 8），按 PDF 补回；旧版 24/24 与 §4.2「22 out of 24」及 Count 行冲突已改；Table 3 Traffic 例外并列两值；$d$ 原文明示未给，不补

## [2026-10-25] ingest | Do ResNets Route? Sparse Interaction Experts in Residual Networks
arXiv:2610.02907v1（Yan et al.，复旦/华盛顿/同济/山大/Datacanvas，preprint）。问题：标准 ResNet 对每个输入执行全部残差块、没有 router，path-ensemble 视角只数结构路径不解释功能贡献。机制：把残差支路开关当布尔格，$2^L$ 个掩码下做 Möbius 反演，得 shortcut 基线 + 一阶修正 + 高阶 interaction 的唯一精确分解；Prop 2.3 证明光滑残差堆的 $k$ 阶系数满足 $\mathcal{O}(\lambda^k)$。证据：ImageNet ResNet-18（$L=8$，$N=10{,}000$）与 ResNet-34（$L=16$，$N=1{,}000$）穷举全部掩码，朴素求和的相对误差 79.2/18,851.9 而 Möbius 重构到浮点精度；平方系数质量峰在 $k=5/10$（$\kappa^v=5.001/9.887$，$M_L/M_1=32.21/341.4$）；缩放 $\lambda$ 压低阶次但 top-1 一致率同步崩到 0.0518/0.0450；ResNet-18 保留 25% 字典得 93.64% 向量质量却只有 30.48% 一致率，ResNet-34 需 99.495% 的项才到 10% 误差。边界：只覆盖两个 ImageNet 检查点，Top-$K$ 是事后解析支撑，不与 sparse execution 或加速等同。
创建的页面：[[source-resnets-route-without-routers]], [[residual-interaction-decomposition]], [[interaction-order-spectrum]], [[implicit-residual-experts]], [[implicit-functional-routing]]
更新的页面：[[mixture-of-experts]]（新增「反向视角」小节 + 链接与脚注，source_count 13→14）, [[index]]
ingest 报告：[[ingest-reports/2026-10-25-resnets-route-without-routers|WHY 报告]]
数值备注：§3 与 Table 1 称阶谱在 validation 子集上算，附录 F.2/G/H 与 Table 8 称 unlabeled test split，两处并列未择一；标量类差 0.125/0.044 仅见 Figure 5；PDF 文本层变音符与上下标断裂，Table 4–11 逐格核对后可读，图片类图表按正文数字引用

## [2026-10-25] maintenance | ResNets Route 五页文案压实（polisher 不可用）
polisher 两轮调用（6 文件一次、2m25s；重试 2m29s）均以 `[google/gemini-3.8-flash] Retry budget exhausted after 10 retries: MALFORMED_FUNCTION_CALL` 失败，与 10-24/10-25 前两次同一症状，无产出。回退主 agent 手工压缩：5 个新页 + WHY 报告总字符数 −2.9% 至 −6.6%、正文（剔除表格与 `$$` 块）−4.5% 至 −8.3%（source-summary −4.1%/−4.5%、residual-interaction-decomposition −4.1%/−6.7%、interaction-order-spectrum −2.9%/−5.1%、implicit-residual-experts −6.1%/−7.9%、implicit-functional-routing −6.5%/−8.3%、报告 −6.6%/−6.6%）。未达 10%–20% 目标：页面主体是数字、Table 4–11 表格与 aligned 维度块，继续压缩只能删事实，故停止。校验脚本比对压缩前后：数字多重集、`$$` 块逐字、表格整行、heading 集、`[^src-*]` 集、wikilink 集全部一致；过程中发现并恢复三处被压掉的限定（`top-1` 指标名、`λ=1` 对照、21.870/27.754 的模型归属）。`raw/*.pdf` 按 `.gitignore` 不入库。
## [2026-10-25] ingest | Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach（Huginn，背景源 Tosea.ai 博客）
arXiv:2502.05171v2（Geiping et al.，ELLIS Tübingen/UMD/LLNL）。问题：推理模型扩测试时算力只能多生成 CoT token，串行深度因此被绑在词表投影上。机制：将 decoder 拆成 prelude（2 层）/core（4 层共享块，迭代 $r$ 次）/coda（2 层 + tied 头），每轮把输入嵌入与状态拼接后经 $A:\mathbb{R}^{2h}\to\mathbb{R}^h$ 重注入，$s_0$ 从截断正态采样，二者合起来保证 path independence（故刻意不加 step embedding）；$r\sim$ log-normal Poisson（$\bar r=32$），损失只在最后一轮算 CE，反向只穿最后 $k=8$ 轮，激活显存与 $r$ 无关。证据：3.5B/800B token（Frontier 4096×MI250X，16M token/step），$r=32$ 时 ARC-E 69.91、ARC-C 38.23、MMLU 31.38、GSM8K CoT 34.80/42.08；同设置循环 vs 非循环 53.62 vs 46.42、9.02 vs 1.82（Table 4），而 $r=1$ 的 0.8T 模型 GSM8K CoT 仍为 0.00 —— 增益全部来自迭代而非 prelude/coda。作者给的能力口径是 FLOP 等价（预训练≈32B、测试时≈50B 固定深度），精度上只与 OLMo-7B 相当。边界：proof-of-concept、单次 run、LR 未 cooldown、架构消融基本定性、4–6 操作数加法失败、多段循环与 MoE/线性注意力结合留作 future work。背景源 Tosea.ai 博客补谱系表与 2026-09 关于 OpenAI Astra 使用 recurrent depth 的报道，已分级标注为二手/未确认。
创建的页面：[[source-2502-05171-recurrent-depth]], [[source-tosea-looped-transformer]], [[recurrent-depth]], [[latent-reasoning]]
更新的页面：[[mixture-of-experts]]（新增「与循环深度的互补」小节，source_count 14→15）, [[index]]
ingest 报告：[[ingest-reports/2026-10-25-recurrent-depth|WHY 报告]]
数值备注：学习率 §4.1 5e-4 vs §4.3 4e-5 两处并列；参数量 3.5B 与 Fig 1 的 3.6B 并存；「50B」是 FLOP 口径而 Fig 1 材料化参数轴到 103B，博客混用已在博客页并列；博客 r=1 行 SciQ 47.19 vs 论文 47.10、GSM8K 0.00/0.15 vs 0.00/0.00；Table 2 flexible/strict 列序按 caption 引用但保留风险；47000 步 ×16M ≈ 752–788B 与 800B 不吻合，论文未解释；训练总 GPU·小时未给
文案压实：polisher 本轮再试单文件仍以 `MALFORMED_FUNCTION_CALL` 失败（`omp -p` 侧 gemini/sonnet 两条路径均超时无产出），经用户确认跳过，四页按初稿入库。

## [2026-10-26] ingest | Attention Is All You Need

Vaswani et al., NIPS 2017（arXiv:1706.03762v7）。问题：循环模型沿符号位置串行、样本内无法并行；卷积路线并行但任意两位置间操作数随距离增长。机制：编码器/解码器各 6 层，多头自注意力 + 逐位置 FFN，子层先加残差再层归一化（post-LN），位置以正弦向量在栈底加一次；解码器自注意力以上三角 $-\infty$ 掩码维持自回归，第三子层 cross-attention 的 key/value 取编码器输出。多头把 $d_{\text{model}}$ 切 $h$ 份并行计算再拼接，任意两位置路径长度降为常数，代价是每层 $O(n^2 d)$ 复杂度与注意力平均的分辨率损失。点积除以 $\sqrt{d_k}$ 的依据是分量独立、零均值、单位方差时点积方差为 $d_k$；正弦编码使固定位移 $k$ 对应逐对固定旋转（整条编码乘一个与位置无关的分块旋转矩阵）。证据：WMT 2014 EN-DE 28.4 / EN-FR 41.8 BLEU（Table 2），base 12 小时、big 3.5 天（8×P100）；单头掉 0.9 BLEU、去 dropout 掉 1.2、正弦 vs 学习式位置嵌入 25.8 vs 25.7（Table 3）；WSJ 句法分析 F1 91.3/92.7。
创建的页面：[[source-attention-is-all-you-need-1706-03762]], [[transformer-architecture]], [[sinusoidal-positional-encoding]]
更新的页面：[[scaling-factor-sqrt-dk]]（补 §3.2.1 的方差条件与加法注意力对照，source_count 1→2）, [[variant-frequency-positional-encoding]]（标准正弦基线接原文出处，1→2）, [[interpretable-multi-head-attention]]（标准多头投影与 $h=8$、$d_k=d_v=64$ 出处，1→2）, [[inverted-transformer-architecture]]（原生组件定义出处，1→2）, [[probsparse-self-attention]]（canonical self-attention 复杂度出处，1→2）, [[index]]
ingest 报告：[[ingest-reports/2026-10-26-attention-is-all-you-need-1706-03762|WHY 报告]]
数值备注：EN-FR big 模型 BLEU 在 §6.1 正文写 41.0，Table 2 与摘要写 41.8；Table 3 行 (B) 只印一列 16/32 且版面落在 $d_v$ 列，正文称其变化的是 $d_k$
## [2026-10-26] ingest | Self-Attention with Relative Position Representations
arXiv:1803.02155v1（Shaw / Uszkoreit / Vaswani，Google，2018-03-06，5 页；v1 无 venue 著录，PDF 归档 `raw/shaw-2018-relative-position-1803-02155.pdf`）。问题：Transformer 的自注意力对元素顺序不变，位置信息只能靠加到输入上的绝对正弦编码提供，打分被钉在 $i$、$j$ 各自的绝对位置上。机制：把序列看成标号有向全连接图，边 $a_{ij}\in\mathbb{R}^{d_a}$ 以加法进入 value（式 3）与兼容性函数（式 4），序列上边标签退化为 $\operatorname{clip}(j-i,k)$ 决定的 $2k+1$ 个向量、取 $d_a=d_z$；式 (5) 把打分拆成内容项与位置项，位置项按位置 gather 边向量后以 $n$ 组并行矩阵乘计算，空间 $O(hn^2d_a)\to O(n^2d_a)$，步速约降 7%。证据：WMT14 Table 1 的 base EN-DE 26.5→26.8、EN-FR 38.2→38.7，big EN-DE 27.9→29.2、EN-FR 41.2→41.5；Table 2 在 $k\ge 2$ 后落在 25.5–25.9、$k=0$ 掉到 12.5；Table 3 只留 $a^K$ 与两条都留同为 25.8、去掉 $a^K$ 为 25.3、两条都不留 12.5。绝对编码被整体替换而非叠加；裁剪「让模型泛化到未见长度」是动机陈述，论文未做外推实验。
创建的页面：[[source-shaw-2018-relative-position]], [[relative-position-representation]], [[relation-aware-self-attention]]
更新的页面：[[rope]]（补相对位置偏置这一支的来源与对比表说明，source_count 4→5）, [[alibi]]（补相对位置表示与固定斜率的差别，source_count 4→5）, [[generalized-positional-encoding-framework]]（边向量位置项不在 $b(n)$/$W(n)$ 的覆盖内，source_count 2→3）, [[scaling-factor-sqrt-dk]]（内容项与位置项共用同一 $1/\sqrt{d_z}$，source_count 1→2）, [[index]]
ingest 报告：[[ingest-reports/2026-10-26-shaw-relative-position|WHY 报告]]
数值备注：摘要的 1.3 / 0.3 BLEU 只对应 big 模型的差值；Table 1 基线是同库复现值；「叠加绝对位置编码无进一步收益」无对应表格；$k\ge2$ 的饱和结论只在开发集 newstest2013 上；PDF 文本层无边标签表，$w_{-k..k}$ 按 §3.2 正文与 Figure 1 复原
## [2026-10-26] maintenance | RoPE / RoFormer 推导补全与数值回打
RoFormer（arXiv:2104.09864v5，Su et al.）把位置编码从「加到表示上」改成「乘在投影结果上」：$d$ 维按相邻两维分成 $d/2$ 对，第 $i$ 对按 $m\theta_i$、$\theta_i=10000^{-2(i-1)/d}$ 旋转，$R_m^\top R_n=R_{n-m}$ 使内积只依赖相对位移，且全程保范、无新增参数、代价 $O(Nd)$。本轮补三块此前缺失的材料：Stage 1–3（含线性注意力 Stage 2′）的维度数据流；长距离衰减 $|s_{mn}|\sqrt d\le 2\|q_m\|\|k_n\|\sum_i|S_{i+1}|$ 的完整链条与三条成立前提（成对分组、几何频率、范数有界），并指出该上界从 $\Theta(d^2)$ 降到 $\Theta(d^{3/2})$ 后持平而非趋零；RoPE 与加法型相对编码在注入点上的结构差别。证据按原表号回打：WMT 27.5 对 27.3（表 1）、GLUE 六项三升三降（表 2）、中文 CAIL2019-SCM 69.79% 对 WoBERT-512 68.10%（表 5）。论文的「序列长度灵活」与 ALiBi 记录的 rotary 外推失效按「定义层面性质 vs 无插值时实测失效」在正文分述，不设争议章节。
创建的页面：无
更新的页面：[[rope]]（补推导、数据流、衰减前提与外推分界，source_count 4→6）, [[roformer]]（Table 1/2/4/5 全列并补实验设置，source_count 1→3）, [[source-roformer]]（source_count 0→1、confidence 改 medium、补脚注、摘要重写为 493 字、补版本行）, [[learnable-frequency-scaling]]（纠正「高维编码细粒度」的方向性错误，页内留更正说明）, [[linear-attention-bias]]（Rotary 行补引用 + 乘性注入对照，source_count 3→4）, [[siren-rope]]（标准 RoPE 行补引用）, [[index]]
维护报告：[[ingest-reports/2026-10-26-roformer-derivation|WHY 报告]]
数值备注：§4.5.4 称 1024 长度绝对提升 1.5%，表 5 测试列差 1.69、验证列差 2.00，三处并列；Figure 2 纵轴即式 (37) 后交代的 $\frac{1}{d/2}\sum_{i=1}^{d/2}|S_i|$，读数约 20→8；频率编号 §3.2.2 为 1 基 $10000^{-2(i-1)/d}$、§3.4.3 为 0 基 $10000^{-2i/d}$，同一 schedule 的两种下标
## [2026-10-26] ingest | Extending Context Window of Large Language Models via Positional Interpolation（PI，arXiv:2306.15595）
RoPE 模型直接外推时，2048 窗口的 LLaMA 在 4096 以上 perplexity 超过 $10^3$；PI 把位置下标除以 $s=L'/L$ 压回预训练区间，注意力打分变成 $a((m-i)/s)$，不改结构也不加参数。LLaMA 7B/13B 经 Pile 1000 步全参数微调把 2048 扩到 32768、33B 到 16384、65B 到 8192，PG19 perplexity 随评估窗口单调降到 6.77（7B），微调 200 步后 passkey 有效窗口达到 $L'$；原窗口基准随倍数退化（7B 扩到 32768 时 BoolQ 76.1→64.7）。插值上界比 RoPE 外推界小约 600 倍（LLaMA 7B 设置），代价是全部 $d/2$ 对频率共用一个 $s$ 且需要微调。
创建的页面：[[source-position-interpolation-2306-15595]], [[position-interpolation]]
更新的页面：[[context-window-extension]]（PI 行改为 2048→32768 并补引用，新增历史论断，source_count 4→5）, [[ntk-aware-interpolation]]（动机段补 PI 机制与结果，source_count 1→2）, [[yarn]]（PI 行加协议注，source_count 1→2）, [[rope]]（后续发展加 PI）, [[learnable-frequency-scaling]]（对照表加 PI 链接）, [[dynamic-scaling]]（固定 $s$ 标注为 PI 用法）, [[index]]
ingest 报告：[[ingest-reports/2026-10-26-position-interpolation|WHY 报告]]
数值备注：§3 称可扩 32 倍而实验最大 32768/2048=16×；§3.4 称退化最多 2% 而 Table 5 中 7B 的 BoolQ 76.1→73.2 为 2.9 点；Table 2 上 32768 窗口 perplexity 高于 16384（7B 2.48 vs 2.24），原文「趋势延伸到 32768 无衰减」只在 PG19 上成立；Table 4 的 7B/32768 模型在 600 步一档记为 18432；yarn 页 PI 行 PPL 与原文 Table 2 口径不同，已在页内注明
## [2026-10-26] contradiction | context-window-extension | 情况 1
旧论断：PI 的最大扩展记为「~8x」，表格该格没有引用来源。新论断：原文在 LLaMA 7B–65B 上把 2048 扩到 32768（16×），配 1000 步全参数微调。解决方案：情况 1，旧论断移入 `## 历史论断`，正文写 16× 并挂原文引用。
## [2026-10-26] ingest | Language Models are Unsupervised Multitask Learners（GPT-2，OpenAI 2019 技术报告）
2019 年报告，非同行评议。问题：NLP 任务按任务建监督数据集，模型是窄域专家；作者主张大语料上的语言模型以无监督方式学任务，目标是 $p(\text{output}\mid\text{input},\text{task})$。机制：WebText（Reddit karma $\geq 3$ 外链、去重后 800 万篇 / 40 GB、剔除 Wikipedia）+ byte-level BPE（基础词表 256、禁跨字符类别合并）+ 四尺寸 Transformer，最大者 1.5B / 48 层 / $d_{model}=1600$；结构沿用 GPT，四处改动为 LayerNorm 移到每个子块输入端、最后一个 attention block 后补一层 LayerNorm、残差层权重初始化乘 $1/\sqrt{N}$、词表 50,257，上下文 512→1024。证据：零样本 8 个语言建模数据集 7 个刷新最好成绩（WikiText-2 18.34 对 39.14、PTB 35.76 对 46.54、LAMBADA 8.63 对 99.8），1BW 42.16 对 21.8 落后；CoQA 零样本 55 F1。边界：摘要式任务指标仍 rudimentary、far from use-able，四尺寸均未收敛于 WebText，结构改动无消融、pre-LN 贡献未分离；梯度范数与 warmup 的机制解释不属该报告，留给 arXiv:2002.04745 的专门分析。
创建的页面：[[source-gpt2-2019-language-models]], [[pre-ln-transformer]]
更新的页面：[[sundial]]（Pre-LN 条目接新页）, [[source-sundial]]（架构特性补 wikilink）, [[zeus]]（block 描述补 wikilink）, [[index]]
ingest 报告：[[ingest-reports/2026-10-26-gpt2-preln|WHY 报告]]
数值备注：$1/\sqrt{N}$ 的 $N$ 是块数(48)还是残差分支数(96)报告未定；§2.3 未给头数、FFN 宽度、位置嵌入类型；Table 3 十列对应 8 数据集（LAMBADA、CBT 各两指标）；PTB/WikiText-2 数字依赖 de-tokenizer，正文差 2.5–5 困惑度；CBT 因测试集含 WebText 内书籍改用验证集
## [2026-10-26] ingest | YaRN 补数据流、NTK-by-parts 推导与温度来源
同一源（arXiv:2309.00071v3，Nous Research，20 页）的第二次 ingest。首轮只有方法清单与结果表，缺前向数据流、缺「为什么这么分段」的论证。本轮在 [[yarn]] 补 Stage 1–5 分阶段维度块：$\theta_d=b^{-2d/|D|}$ → $\lambda_d=2\pi/\theta_d$ → $r(d)=L/\lambda_d$（圈数）→ 用 $\gamma_d=\operatorname{clip}((r-\alpha)/(\beta-\alpha),0,1)$ 把 $|D|/2$ 个复维切成 keep/ramp/interp 三段 → $\theta_d'=[(1-\gamma_d)/s+\gamma_d]\theta_d$ 后构造 $\cos/\sin$ 位置表并按绝对位置 gather → 温度以 $c=\sqrt{1/t}$ 乘进旋转嵌入、与 $1/\sqrt{|D|}$ 合成分母 $t\sqrt{|D|}$（$c^2=1/t$）；末段交代固定 $s$ 与 $s=\max(1,l'/L)$ 的差别只在 $\cos/\sin$ 表是否重建。代入 $|D|=128$、$b=10^4$、$L=4096$ 得 $d\le 20$ 不插值、$21\le d\le 45$ 落 ramp、$d\ge 46$ 全插值，三段都非空。推导部分给出相位覆盖论证（低频维相位只占圆周一段弧、故须压缩回训练范围；高频维相位已铺满整圈、压缩只会毁掉近距分辨率；中间段线性混合），并明确这套规则是 Definition 1 的工程规则、$\alpha=1,\beta=32$ 属实测标定，NTK 理论只支撑「别抹掉高频」这一否定性结论。温度侧标明 Eq. 15 是 LLaMA 7b–65b 不微调扫点的拟合结果，熵与 $t$ 无定量关系。旧页两处论断按原文改正：ntk-aware 页把 $d$ 与频率的对应标反、ntk-by-parts 页「无越界外推」与 §3.2 相反；ALiBi 对照表里的「~3L / 32L」在原文无出处，删除。跨页分工改为 yarn 只留组合与数据流，四块组件各自成页并互相回指。
创建的页面：无
更新的页面：[[yarn]]（数据流 Stage 1–5、NTK-by-parts 推导、温度拟合来源、证据按 Table 1/3/4/5/6/7/8/9/10 重写、ALiBi 段按 §1 重述）, [[source-yarn]]（「平均 <0.5%」改回 §4.4 的 $s=16$ 与 $s=32$ 之间 0.49%；「首次完整记录」改为 §1 原话；局限改为可核实的拟合范围与 131072 上限）, [[ntk-aware-interpolation]]（新增 $\theta_d'/\theta_d=s^{-2d/(|D|-2)}$ 推导，修正 $d$ 与频率的对应，补「高频维继续外推」）, [[ntk-by-parts-interpolation]]（删「所有维度严格在插值范围内」，加相位论证指向）, [[attention-temperature-scaling]]（Eq. 14 分母 $t\sqrt{|D|}$ 与 $c=\sqrt{1/t}$ 的对应、Eq. 15 拟合对象）, [[dynamic-scaling]]（指向 Stage 5）, [[index]]
ingest 报告：[[ingest-reports/2026-10-26-yarn-derivation|WHY 报告]]
数值备注：Table 5 是 2048/4096/8192/16384/32768 五列，lint 轮把旧表跳过的 4k 列补回（PI 4.95、NTK-aware 3.92、NTK-by-parts 3.75、YaRN 3.77）；YaRN 在 2k/4k 两列落后 NTK-by-parts（4.19 对 4.14、3.77 对 3.75），原文未解释，旧页「唯一单调下降」已改；Eq. 21 的指数 $(|D|-2)/|D|$ 与 Eq. 8 的 $2d/|D|$ 差一个因子 2，按 $d=|D|/2-1$ 读才自洽，ntk-aware 页补了两种记法的换算；$|D|=128$ 取自 LLaMA 配置、原文未给，算例标 [INFERENCE]；PDF 按 slug 规则存为 `raw/yarn.pdf`（批次给定 `yarn-2309-00071.pdf` 会使 slug 与 6 页既有引用脱节）
## [2026-10-26] lint | YaRN ingest 二次复核（8 页）
严重 3 修 3：Eq. 14 分母初稿写成 $\sqrt{t|D|}$，与 $c=\sqrt{1/t}$ 的合并式差一个 $\sqrt{t}$，按 PDF 字形（`t` 在根号外）改为 $t\sqrt{|D|}$（`yarn`、`attention-temperature-scaling`）；`source-yarn` 的「变动在 $\pm1.3$ 以内」与 Table 3 不符（MMLU 为 $-1.3/-2.1/-3.0/-3.9$），改为「除 MMLU 外 $\pm1.7$ 以内」。警告 4 修：Table 5 补回 4k 列（正文引用了该列）；微调行 PI 单调下降，「PI 与 NTK-aware 在高列上翘」只对 NTK-aware 成立；`yarn` 开头把 $s=16$/400 步说成直达 128k（实为 64k，续训 200 步到 128k）；Table 7 列名 98k 改 98304。Stage 1–3 算例（$r(20)=36.66$、$r(21)=31.75$、$r(45)=1.004$、$r(46)=0.87$、$d^{\ast}\approx20.94/45.03$、$\gamma$ 与温度取值）逐项复算一致；脚本复跑 severe 139、warn 46，与基线相同。
## [2026-10-26] ingest | Root Mean Square Layer Normalization

Zhang & Sennrich, NeurIPS 2019（arXiv:1910.07467v1）。问题：LayerNorm 每步算均值与方差两个统计量，RNN 上的开销抵掉更快收敛的净收益（Figure 1：loss 到 7.0 时 LayerNorm 同步数 5.4、同时间 5.9）。机制：删掉 re-centering、只按均方根归一化 $\bar a_i=a_ig_i/\mathrm{RMS}(a)$，均值恰为零时与 LayerNorm 逐元素相同；$\mathrm{RMS}^2=\sigma^2+\mu^2$ 说明分母即标准差换成均方的差别，共模平移不再被消掉，权重矩阵与数据的 re-centering 不变性随之失去（Table 1）；梯度侧 $\partial L/\partial W$ 对输入缩放不变、对权重缩放负相关，起隐式学习率调节（式 8–10），对 $a$ 的 Jacobian 比 LayerNorm 少中心化投影项。pRMSNorm 只用前 $p\%$ 分量估 RMS，齐次性保证不变性不变，$p=6.25\%$ 可用。证据：WMT14 En-De（GRU RNNSearch、base Transformer）、CNN/Daily Mail、MS COCO、CIFAR-10 上质量与 LayerNorm 相当，运行时间降 7%~64%（Table 2/3/4/6/8/10）；Table 5 显示未归一化的均值也比 Baseline 稳定。边界：加速比随框架与结构在 6.9%~40.8% 间浮动，图像任务不如 BatchNorm/WeightNorm，pRMSNorm 实测未稳定提速。

创建的页面：[[source-zhang-2019-rmsnorm]], [[rmsnorm]]
更新的页面：[[attention-logit-explosion]]（RMSNorm 一栏接原文出处与 [[rmsnorm]] 链接，source_count 2→3）, [[transformer-architecture]]（相关页面接 [[rmsnorm]]）, [[index]]
ingest 报告：[[ingest-reports/2026-10-26-rmsnorm|WHY 报告]]
数值备注：清单条目提到的 MNIST、Enwik8 在原文中不存在，实际任务为 WMT14 En-De、CNN/Daily Mail、MS COCO、CIFAR-10；梯度推导在 §4.2 正文而非附录；§6.4 正文称 RMSNorm 超 Baseline 0.013%，Table 10 为 8.83% vs 8.96%，差 0.13 个百分点；式 6 写 $\mathrm{RMS}(\alpha x)=\alpha\mathrm{RMS}(x)$，严格形式为 $|\alpha|$；式 4 的 $\bar a$ 不含 $b$，式 5/8 含 $b$，该 $b$ 是式 1 原有神经元偏置
## [2026-10-26] ingest | On Layer Normalization in the Transformer Architecture
arXiv:2002.04745v2（Xiong et al.，ICML 2020 / PMLR 108）。问题：训练 Post-LN Transformer 必须配学习率预热，缺了就发散，而预热拖慢优化且 $T_{\mathrm{warmup}}$ 本身敏感。机制：层归一化的位置决定初始化梯度尺度——Post-LN（子层 → 加残差 → LN）每层残差和幅值被钉在 $\sqrt{d}$，层间雅可比每层收缩 $\sqrt{2/3}$，浅层梯度按 $(2/3)^{(L-l)/2}$ 衰减、输出侧维持 $\mathcal{O}(d\sqrt{\ln d})$；Pre-LN（LN → 子层 → 加残差，外加一次出口 LN）残差流不经过归一化、层间雅可比近似恒等，整条梯度被出口归一化除以 $\sqrt{L}$。定理 1 的两条界为 $\mathcal{O}(d\sqrt{\ln d})$ 与 $\mathcal{O}(d\sqrt{\ln d/L})$，前提是单头、$W^Q=W^K=0$、Xavier、$\gamma=1$、隐藏态 $(\epsilon,\delta)$-bounded，且只覆盖最后一层 $W^{2,L}$。证据：IWSLT14 De-En（6+6、$d=512$、4 头）Post-LN 去 warmup BLEU 8.45 vs 约 34，$T_{\mathrm{warmup}}=500$ 得 31.16 / 2.77；SGD 无 warmup 15 epoch 内 BLEU 略高于 0；Pre-LN 无 warmup 约 34 BLEU / 验证损失约 4，第 9 checkpoint 追平 Post-LN 第 15，另配置达 35.5 test BLEU（脚注 1）。边界：梯度尺度到「大 lr 发散」之间没有解析的 lr 上限，论文以 warmup 后梯度变小与固定 $10^{-4}$ 可训但更慢两条实验衔接；WMT/BERT 终值只在曲线中。
创建的页面：[[source-xiong-2020-layernorm-placement]], [[pre-ln-vs-post-ln-analysis]]
更新的页面：[[identity-mapping-property]]（新增「LN 放置对恒等路径的影响」一节并补引用，source_count 1→2）, [[index]]
ingest 报告：[[ingest-reports/2026-10-26-layernorm-placement|WHY 报告]]
数值备注：§4.2 的 BERT 加速比方向与步数相反（Post-LN 500k vs Pre-LN 700k 却称 40% 加速，同段又称加速 200k），页面并列陈述；全文无 $\eta$ 上限表达式，任务预期的定理式学习率界不存在，已按梯度界写；任务记的 Theorem 3.1 在 arXiv v2 中编号为 Theorem 1；全文仅 Table 1 一张表，其余指标均为曲线，散文数字仅 8.45/约 34/31.16/2.77/约 4/35.5/1.69；IWSLT 上口径为 comparable，未给出 Pre-LN 更低的结论
## [2026-10-26] ingest | Query-Key Normalization for Transformers（QK-NORM，arXiv:2010.04245，Findings of EMNLP 2020）
源把注意力尺度的来源从「按 $d$ 除」改成「归一化后乘一个可学习标量」：沿 head 维对 query 与 key 做 ℓ2 归一化，打分退化为余弦相似度、取值被限制在 $[-1,1]$，再乘 $g$（初值 $\log_2(L^2-L)$，$L$ 为训练序列长度的 97.5 分位），V 不归一、与 LayerNorm 并用。证据是 5 个低资源 NMT 方向（TED Talks 四向 + IWSLT'15 en→vi）：Table 2 的 Moses 口径平均 +0.928 BLEU（bootstrap $p<0.01$），其中 gl→en 一项 +2.20、其余四向 +0.45 至 +0.68；Table 3 用 SacreBLEU 复评后逐列平均 +0.99（论文未报告该平均）。边界：对照模型同时把 ScaleNorm 换成 LayerNorm，没有保留基线只换注意力打分的消融（Table 6 在方法内部逐项移除）；机制解释以 conjecture 措辞给出，未测量 logit 幅度或注意力熵。
创建的页面：[[source-henry-2020-qk-norm]]、[[qk-norm]]
更新的页面：[[scaling-factor-sqrt-dk]]（补学习式尺度一节与 qk-norm 表行，source_count 3→4）、[[key-normalization]]（区分只归一 K 与两侧都归一，QKNorm 行给出 $g$ 与出处，source_count 2→3）、[[attention-logit-explosion]]（QKNorm 行改为有出处的机制描述并注明动机在差值过小一侧，source_count 2→3）、[[attention-temperature-scaling]]（补第三种尺度取值 $g$，source_count 2→3）、[[index]]
ingest 报告：[[ingest-reports/2026-10-26-qk-norm|WHY 报告]]
数值备注：Table 2 与 Table 3 的 en→vi 基线不同（32.79 vs 32.41），论文交代 Table 2 取 Nguyen & Salazar 报告值、复现最好值为 32.48/32.41；摘要的 0.928 对应 Table 2，Table 3 逐列平均为 0.99 而论文未报告；Table 1 的 10k 例句 / 0.37M token 直接取自 Nguyen & Salazar，与 31M 参数模型规模不成比例，照录不改；Figure 1–2 的 19.4→24.33 属独立小实验（IWSLT 2016 de→en、10 epoch），论文自称 obviously not systematic；$g_0=\log_2(L^2-L)$ 原文只称 rule of thumb，页内另给的临界值推导标 [INFERENCE]；附录 Table 4–6 只覆盖 en→vi 单方向
## [2026-10-26] ingest | GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints（Ainslie et al., Google Research, EMNLP 2023, arXiv:2305.13245v3）
解码每步必须把全部 K/V 读进芯片，带宽而非算力是瓶颈；多查询注意力（MQA）把 K/V 头压到一份能大幅降带宽，但掉质量、训练不稳，且 T5、LLaMA 等公开多头模型无法直接受益。两项贡献：uptraining——把 MHA checkpoint 的组内 K/V 投影按组取算术平均，再沿用原配方继续预训练 $\alpha$ 比例的原步数（$\alpha=0.05$ 约 600 TPUv3 chip-days）；GQA——query head 分 $G$ 组各共享一份 K/V，GQA-1 即 MQA、GQA-$H$ 即 MHA，每步读取字节、KV cache 与 K/V 投影参数都按 $G/H$ 缩放，注意力算术量不变，故算术强度提高 $H/G$。证据取自 T5.1.1 Large/XXL：Table 1 中 GQA-8-XXL 平均 47.1 对 MHA-XXL 47.2、MQA-XXL 46.6，每样本 0.28 s 对 1.51 s 与 0.24 s；Figure 4 的 mean pooling 初始化优于取单头与随机，Figure 5 两者都在 5% uptraining 取得主要收益、10% 后递减，Figure 6 组数 1→8 只添少量开销，Appendix A 记录从零训练的 MQA 遇 loss spike 且长输入微调即发散。边界：只在 encoder-decoder 上验证；受算力限制未与从头训练的 GQA 对比；uptraining 依赖原始 checkpoint 与原配方；摘要质量依赖 ROUGE。
创建的页面：[[source-ainslie-2023-gqa]], [[grouped-query-attention]]
更新的页面：[[kv-cache-compression]]（补头共享一条，含 $G/H$ 读取量、算术强度与 Table 1 数值，source_count 5→6）, [[native-sparse-attention]]（相关页面加组内共用 K/V 的背景链接）, [[deepseek-sparse-attention]]（相关页面加 $G=1$ 端点链接）, [[index]]
ingest 报告：[[ingest-reports/2026-10-26-gqa|WHY 报告]]
数值备注：Table 1 的 $T_{\text{infer}}$ 列名记 s，Figure 3 横轴记 ms，两处数值同为 0.24–1.51 量级；论文未给 T5 Large/XXL 的层数、$d_{model}$ 与头数 $H$，Table 1 的 5.4× 无法按 $G/H$ 拆分；Figure 4/5 只能读出轴范围与走势，点值不可读；v3 共 7 页，除 Appendix A 外无其他附录
## [2026-10-26] ingest | Gated Attention for Large Language Models: Non-linearity, Sparsity, and Attention-Sink-Free
arXiv:2505.06708v1（Qiu et al., Qwen Team）。问题：gate 在 LSTM、Highway、SSM、线性注意力里普遍存在，但在 softmax attention 里缺少受控归因，Switch Heads、NSA、MoSA 把门控与路由/稀疏设计捆在一起。机制：$Y'=Y\odot\sigma(XW_\theta)$，在 $G_1$–$G_5$ 五个位置、headwise/elementwise 两档粒度、head 独立或共享、乘性/加性、sigmoid/SiLU 上扫 30 个变体；最优是 SDPA 输出之后、$W_O$ 之前、head-specific、逐元素 sigmoid 门控，$X$ 取 pre-norm 后的层输入，故门控逐 token、逐 head、逐通道。两条机理：$W_VW_O$ 可合成秩 $\le d_k$ 的单一映射，门控的逐元素非线性打断这一合并（$G_5$ 在 $W_O$ 之后无增益）；门控分数均值 0.116 给出输入相关稀疏。证据：15A2B MoE 400B token 上 PPL 6.026→5.761、MMLU 58.79→60.82，压过 k=8（50M）5.979、q=48（201M）5.953、加 4 专家（400M）5.964；1.7B dense 48 层 lr $8\times10^{-3}$ 下 baseline 发散、门控得 7.078（表 2）；首 token 注意力 0.467→0.048、层内最大激活 1053→94，而 $G_2$ 位置压住激活却不消 sink（0.297），大激活不是 sink 的必要条件；RULER 32k 内 79.50→79.77，YaRN 128k 31.65→58.82。边界：全部为同配置自建基线与 15B/1.7B 两档规模，长上下文收益集中在外推之后，sink 到长上下文泛化之间只有假设。
创建的页面：[[source-gated-attention-for-large-language-models-2505-06708]], [[sdpa-output-gating]]
更新的页面：[[attention-sink]]（补一手 F-Attn/M-Act 量测与 $G_2$ 反例，二手转述说明收窄到 StreamingLLM/VATP 两条，source_count 2→3）, [[native-sparse-attention]]（边界补「门控贡献未拆解」与分支级/逐元素粒度对照，source_count 2→3）, [[moba-attention]]（相关页面接 [[sdpa-output-gating]]，论断未改）, [[index]]
ingest 报告：[[ingest-reports/2026-10-26-gated-attention|WHY 报告]]
数值备注：表 1 第 11 行 score shape 与 0.2M 参数不符（按 $n\times k$ 才自洽）；表 1 第 12/13 行 head-shared 的 shape 与参数量两种口径并存；$d_\text{model}=2048$、24 层由表 1 参数量反解；表 4 第 5 行 GSM8k 51.33 与表 1/表 3 的 53.97 冲突；表 5 一列小数位不齐（−41.56）；「RULER 涨 10 分以上」只在 16k 及之后成立；massive activation 源层正文与附录不一（layer 5 vs 第 6 层）；摘要 0.2 PPL / §5.2 dense 1B 为论文内部口径差（实际 0.265 / 1.7B）
## [2026-10-26] ingest | Efficient Memory Management for LLM Serving with PagedAttention（vLLM）
Kwon et al., SOSP '23（arXiv:2309.06180v1）。问题：LLM 服务的批大小被 KV cache 显存卡死，而现有系统按请求最大长度预分配连续 chunk，留下预留槽位、内部碎片、外部碎片三类浪费，实测有效显存只有 20.4%–38.2%（Fig 2，§3.1）。机制：把 KV cache 切成固定大小的块（默认 16 个 token），块表记录逻辑块→物理块号与已填槽数，注意力按块改写为跨块求和（式 4），kernel 按块表 gather 并派一个 warp 读一块；物理块带引用计数，并行采样/束搜索/共享前缀共享块，写共享块触发块级写时复制；抢占用 FCFS + all-or-nothing 淘汰，恢复走换出到 CPU（空间上界 = GPU 上 KV 区）或重算。证据：OPT-13B/66B/175B 与 LLaMA-13B、A100、ShareGPT/Alpaca——ShareGPT 上同延迟可承受请求率比 Orca (Oracle) 高 1.7×–2.7×、比 Orca (Max) 高 2.7×–8×、比 FasterTransformer 最高 22×，OPT-13B 并发批 30.42 对 13.62/7.00（Fig 12–13）；块共享省 6.1%–9.8%（并行采样，Alpaca）与 37.6%–55.2%（束搜索），共享前缀 1.67×/3.58×（Fig 15–16）；代价是注意力 kernel 慢 20%–26%（Fig 18a）。边界：只改放置不改每 token 字节数，收益依赖并发度——175B + Alpaca 转 compute-bound 时优势收窄（Fig 12f）；块大小需扫描（§7.2），静态形状负载上加间接寻址反而更慢（§8）。
创建的页面：[[paged-attention]], [[source-kwon-2023-pagedattention]]
更新的页面：[[kv-cache-compression]]（新增「放置轴（与压缩正交）」一节与交叉链接，source_count 5→6）, [[index]]
ingest 报告：[[ingest-reports/2026-10-26-pagedattention|WHY 报告]]
数值备注：arXiv v1 16 页无附录，块表/kernel/分布式分别在 §4.2–§4.3、§5.1、§4.6；全文只有 Table 1，性能数字全在 Fig 2、Fig 12–19；Fig 2 的 vLLM 柱除 96.3% 外只剩不可读的细窄条；Fig 2 的 20.4% 与按 ShareGPT 均值算的 24.4%（499.3/2048）差 4 个百分点，因时间加权与数据集混合，原文未说明；Table 1 的 GB 须读作 GiB 才复现 15.7K/60.1K 槽（66B 算得 9,557 对表值 9.7K）；加速比三套口径（摘要与 §9 的 2–4×、§6.2 的请求率 1.7–8×、Fig 13 的并发批 2.2×/4.3×）不互相换算；§7.3 原文「重算 ≤ 换出延迟的 20%」与同段「块大时换出更高效」矛盾，疑为「至多慢 20%」，页面并列
## [2026-10-26] ingest | DeepSeek-V2 技术报告：Multi-head Latent Attention
arXiv:2405.04434v5（DeepSeek-AI，2024-05，预印本）。问题：MHA 每 token 要缓存 $2n_hd_hl$ 个元素，MQA/GQA 靠共享头压 cache 但质量下降（7B 同参数下 BBH 37.0 / 35.6 / 33.2）。机制：K 与 V 联合下投影成 $d_c=512$ 的 latent（$1/32$ 于 $d_hn_h=16384$），推理只缓存 latent；RoPE 会插在 $W^{UQ}$ 与 $W^{UK}$ 之间破坏上投影吸收，故拆出 $d^R_h=64$ 的解耦位置分支，cache 为 $(d_c+d^R_h)l=34{,}560$ 元素/token，等价 2.25 组 GQA。证据：MoE 两规模上 MLA 对 MHA 的 BBH 为 39.0/37.9（小）与 50.7/46.6（大），cache 降至 14% 与 4%（表 9）；摘要的 93.3% cache 降幅需按 67B 的 8 组 GQA、95 层与 6 bit 量化复算才成立，5.76× 吞吐与 42.5% 训练成本含 MoE 与 FP8 的整体账；$d_c$、$d^R_h$ 无消融，表 9 大模型 MHA 列 860.2K 与正文头配置不自洽。
创建的页面：[[multi-head-latent-attention]], [[source-deepseek-v2-2405-04434]]
更新的页面：[[index]]（Sources / Techniques 段各一条）
ingest 报告：[[ingest-reports/2026-10-26-deepseek-v2-mla|WHY 报告]]
数值备注：表 9 大 MoE 的 MHA 列 860.2K 反推每层 $n_hd_h=7168$，与 $n_h=128$、$d_h=128$ 不符；小模型 C-Eval MLA 50.9 vs MHA 51.6 是唯一反向格；93.3% 依赖 67B 的层数/组数（论文未列）与 6 bit 量化，同配置 MHA 对 MLA 为 1.76%
## [2026-10-26] ingest | Decoupled Dynamic Spatial-Temporal Graph Neural Network for Traffic Forecasting（D²STGNN）
arXiv:2206.09112v4 / PVLDB 15(11): 2733–2746（Shao et al.，中科院计算所 / 华中科大 / UNSW / Aalborg）。问题：既有 STGNN 把交通系统整体当扩散过程，忽略与其它传感器无关的 inherent signal；预定义邻接矩阵又是静态的。机制：DSTF 每层用估计门（日内槽 + 星期 + source/target 节点嵌入 → 标量 $\Lambda$）切出 $\mathbf{X}^{dif}$，扩散块 backcast 后上残差给出 $\mathbf{X}^{inh}$，固有块再 backcast 得下一层输入；实例 D²STGNN 的扩散块是时空局部化卷积（$k_t$ 个滞后并进节点维，$[N,k_tN]$ 转移矩阵对角块置零让出自身模式，forward/backward/自适应三拓扑各一套参数），固有块是逐节点 GRU + 时间维多头自注意力，动态图用自注意力打分逐元素调制静态转移矩阵且在层循环外只算一次。证据：四数据集 12 基线，METR-LA h3/6/12 MAE 2.56/2.90/3.35（最优基线 DGCRN 2.62/2.99/3.44），PEMS04 17.44/18.28/19.55；Table 4 解耦对照 METR-LA h12 MAE D²STGNN† 3.38 / D²STGNN‡ 3.51 / GWNet 3.53 / DGCRN† 3.64；Table 5 消融 w/o decouple 3.51、w/o gate 3.44、w/o res 3.37、switch 3.35；每 epoch 训练时间 D²STGNN 98.1 s vs GMAN 548.3 s。边界：两类隐藏信号无真值，解耦只能由预测精度间接支持；层数 $L$ 全文未给，Figure 7 各点数值不可读，无局限段落；§6.2.2「所有数据集所有 horizon 最好」的自述与 Table 3 三格（PEMS04 h12 RMSE 31.99、PEMS08 h12 RMSE 26.41、PEMS-BAY h12 MAPE 4.37%）不符，已在页面并列。
创建的页面：[[source-2206-09112-d2stgnn]], [[d2stgnn]], [[diffusion-inherent-signal-decoupling]], [[spatial-temporal-localized-convolution]]
更新的页面：[[traffic-forecasting]]（新增 Signal-Level Decoupling 小节，里程碑裸写改 wikilink，source_count 71→72）, [[dcrnn]]（Limitations #1 补 D²STGNN 这条调制路线，source_count 1→3）, [[gwnet]]（Legacy 谱系表补 D²STGNN 行，source_count 4→5）, [[index]]
ingest 报告：[[ingest-reports/2026-10-26-2206-09112-d2stgnn|WHY 报告]]
数值备注：PEMS08 时间步正文 17,833 vs Table 2 17856 并列；Table 4 PEMS-BAY h6 GWNet 印作 `1,63`；Table 1 用 $T_p$ 而正文用 $T_f$；式 13 通道下标 $C$/$d$ 混用、式 14 后两个矩阵同印 $f,t$；STGCN 有 Table 3 数值但不在基线清单；源不在 `raw/`（用户给 arXiv URL，文本存 /tmp），页面只指向 source-summary
## [2026-10-27] lint | DeepSeek-V2 ingest 独立复核（3 页 + 2 新建）
严重 2 类修 2：index.md 把 technique 页 [[multi-head-latent-attention]] 插进了 Concepts 段（WHY 报告声称 Techniques 段），移至 Techniques 段 multi-delay-coupled-accumulation 与 multi-mesh-representation 之间；MLA 页 5 处 [[multi-query-attention]]/[[grouped-query-attention]] 悬空，按单源（V2 报告表 1/表 8/表 9 口径，全程归因措辞）新建 [[multi-query-attention]]、[[grouped-query-attention]] 两页补齐并插入 index Techniques 段。维度 2 处修：Stage 5 折叠矩阵 $\tilde{W}^{UQ}_i$ 的维度标注由整体形状 [512, 16384]×[16384, 1536] 改为逐头 [512, 128]×[128, 1536]；吸收后 query 补 $[\tilde{W}^{UQ}_ic^Q_t;\ q^R_{t,i}]$ 拼接，与下一条 576 维内积自洽。表 1/8/9 逐格、cache 公式与复算（34,560 / 1,966,080 / 1.76% / 56.9× / 2.25 组 / 69,120 B）、93.3% 与 42.5% 的整体口径、§2.1.1–3.2.3 与附录 B/C/D 节号引用逐项与 PDF 核对无出入；表 9 大 MoE MHA 列 860.2K 不自洽维持页面与报告并列的记法。
创建的页面：[[multi-query-attention]], [[grouped-query-attention]]
更新的页面：[[multi-head-latent-attention]], [[index]]
## [2026-10-26] ingest | Longformer: The Long-Document Transformer（arXiv:2004.05150v2，Beltagy, Peters & Cohan, AI2）
问题：自注意力 $O(n^2)$ 把预训练模型锁在 512 token，既有稀疏注意力集中在自回归 LM，pretrain–finetune 的文档级迁移场景空缺。机制：注意力模式稀疏化为滑动窗口 + 空洞 + 任务驱动 global 的混合，整体 $O(n)$；global 位置对称地与全序列互看并用独立投影 $Q_g,K_g,V_g$；打分实现 loop/chunk/CUDA 三种，chunk 把显存从 $O(n^2)$ 降到 $O(nw)$。预训练从 RoBERTa 继续 MLM：新位置嵌入复制旧嵌入初始化，BPC 10.299→1.957，65K 步后 1.705（Table 5）。证据：text8/enwik8 小模型 BPC 1.10/1.00（作者报告 SOTA，Table 2）、大模型 enwik8 0.99 匹配 Sparse Transformer（Table 3）；六下游任务 dev 一致超 RoBERTa-base（Table 7），WikiHop 81.9 / TriviaQA 77.3 为提交时点 SOTA（Table 8）；LED arXiv 摘要 R-1/R-2/R-L 46.63/19.62/41.83（Table 11）。边界：global 位置需任务指定；dilation 与 RoBERTa 权重不兼容（其脚注 6）；HotpotQA 落后 HGN 一分（Table 9）。
创建的页面：[[source-beltagy-2020-longformer]], [[longformer-attention]]
更新的页面：[[pyraformer]]（Overview 稀疏变体清单接机制页链接）、[[patchstg-sparse-attention-form]]（static structured sparsity 一族接 Longformer）、[[index]]
ingest 报告：[[ingest-reports/2026-10-26-longformer|WHY 报告]]
数值备注：Table 12 的 Phase 5 LR 在 pdftotext 中丢前缀成 `000015625`，按 §4.2「每 phase 学习率减半」口径读作 0.000015625；同表 Phase 5 窗口的顶层值在文本转换中缺失（Phase 1 为 32–8,192 可读）；任务提示的 text90 不存在，字符级数据集为 text8/enwik8（各 100M 字符，90/5/5 切分，附录 B）；Fig 1/3 只能读趋势与端点值；[[flash-attention]] 为前向链接（20 号论文尚未入库，最终页名未定）
## [2026-10-27] ingest | Generating Long Sequences with Sparse Transformers

Child et al. 2019（OpenAI，arXiv:1904.10509v1，raw/sparse-transformer-1904-10509.pdf）。问题：自注意力 $O(n^2)$ 的时间与显存把 Transformer 挡在长序列之外。机制：注意力矩阵按 $p{=}2$ 头稀疏分解——strided（局部窗口 + 同列历史）与 fixed（块内互看 + 块末摘要单元广播），任意位置对 $\le 2$ 步连通、每头 $|A|\propto\sqrt{n}$，总量 $O(n\sqrt{n})$；配套 pre-activation 残差 + $1/\sqrt{2N}$ 初始化、反向重算激活、block-sparse kernel。证据：Enwik8 0.99（95M fixed，追平 277M Transformer-XL）、CIFAR-10 2.80（59M strided）、ImageNet-64 3.44（152M strided）、音乐 1.97（Table 1）；同上下文 fixed 0.99 对 dense 1.00、每步 0.55 对 1.31（Table 2）；音频长度 ×4 需容量 ÷$4\sqrt{4}=8$，百万步只剩 3M 参数（Table 4）。边界：只测密度建模，文本上 strided 失败改 fixed，无翻译/BLEU 任务。库内 logsparse-self-attention 实为 LogTrans 完整页而非空壳（缺的只是 index 摘要），不合并，仅接链接。

创建的页面：[[source-child-2019-sparse-transformer]], [[sparse-transformer-strided-fixed]]
更新的页面：[[logsparse-self-attention]]（方法对照表接入新页与本源链接）, [[probsparse-self-attention]]（区分小节 Sparse Transformer 条接链接，source_count 2→3）, [[index]]（Sources/Techniques 各一条，补 logsparse 的 TODO 摘要）
ingest 报告：[[ingest-reports/2026-10-26-sparse-transformer|WHY 报告]]
数值备注：任务清单所列 text8/BooksCorpus/Wikipedia/CNN-DailyMail/天体摄影/BLEU 均不在该论文；"fast weights 跨块缓存 K/V" 非本文机制，参数不变来自 §5.1 的 attend 内维按 $1/n_h$ 收缩；"close to √n" 与 "$4\sqrt{4}=8$" 的根号在 pdftotext 丢失，按上下文恢复
## [2026-10-27] lint | Sparse Transformer ingest 核查（7 文件）

对照 pdftotext 原文逐项核查：Table 1–4 数字与设置、±/单次运行标注、式 3–15 编号、§5.1 参数不变表述、index 字母序与摘要行、frontmatter/脚注/source_count 均无误。修复技术页两处代数错：strided 窗口实为 $l{+}1$ 个位置（$t=\max(0,i-l)$，原写 $\le l$ 且窗口起点偏移 1）；两步连通构造改为判据方向 $a=i-l\lfloor(i-j)/l\rfloor$（初稿 $a=i-((i-j)\bmod l)$ 在 $i-j\ge 2l$ 时 $j$ 落在 $a$ 窗口外）。复跑 scripts/lint.py：本次页面无 severe/warn。

更新的页面：[[sparse-transformer-strided-fixed]]（Stage 2 窗口大小、连通性构造、依赖集计数口径）, [[ingest-reports/2026-10-26-sparse-transformer|WHY 报告]]（同步推导描述）
## [2026-10-27] ingest | DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence（arXiv:2606.19348v1，preview）
问题：vanilla attention 的二次复杂度卡住超长上下文与 test-time scaling。机制：CSA 把每 $m{=}4$ 个 token 的 KV 经重叠双支路压成 1 个 entry（净压缩率 $1/4$）后在其上跑 DSA top-$k$（Flash 512 / Pro 1024），indexer keys 同步压缩、主注意力与 indexer 共享低秩 query latent $c^{Q}_t$；HCA 每 $m'{=}128$ 个 token 压 1 个 entry（非重叠）并对全部条目做 dense 共享 KV MQA；两者交错并共用滑窗（$n_{win}{=}128$）、QK RMSNorm、partial RoPE（输出乘位置 $-i$）与 attention sink。证据：1M 上下文下单 token FLOPs 为 V3.2 的 27%（Pro）/10%（Flash）、KV cache 为 10%/7%，约为 BF16 GQA8 基线的 2%；base 对照 LongBench-V2 40.2→44.7→51.5，Pro-Max SimpleQA-Verified 57.9、LiveCodeBench 93.5、Codeforces 3206、MRCR 1M 83.5（仍低于 Opus-4.6 的 92.9）。边界：无 CSA/HCA 配比与 $m$、$k$、$m'$ 敏感性消融，效率为 Figure 1 估计值，论文自述架构偏复杂、Anticipatory Routing 与 SwiGLU clamping 机理未明。模型另引入 mHC（$n_{hc}{=}4$）与 Muon（hybrid Newton-Schulz、因 QK RMSNorm 免 QK-Clip），已并入既有页。
创建的页面：[[source-deepseek-v4-2606-19348]], [[compressed-sparse-attention]], [[heavily-compressed-attention]], [[deepseek-v4-hybrid-attention]]
更新的页面：[[deepseek-sparse-attention]]（新增「在压缩 KV 上实例化」一节，source_count 3→4，顺带修复 frontmatter 重复的 source_count 键）, [[manifold-constrained-hyper-connections]]（新增 V4 落地一节，source_count 1→2）, [[muon-optimizer]]（新增 V4 落地一节，source_count 2→3）, [[native-sparse-attention]]（相关页面加两链接）, [[multi-query-attention]]（相关页面加链接）, [[grouped-query-attention]]（相关页面加链接）, [[index]]
ingest 报告：[[ingest-reports/2026-10-26-deepseek-v4|WHY 报告]]
数值备注：Figure 1 右为估计曲线，点值未给，百分比与倍数取自摘要与 §1 正文；Figure 9 的 MRCR 分长度点值仅部分可读（8k–128k 区间两系列 0.84–0.94、1024k 处 Pro-Max 0.59 / Flash-Max 0.49），以图为准未作表；mHC 的 $C_l=2\sigma(\tilde C_l)$ 因子 2 出自 V4 转述、未对照 mHC 原文；CSA 压缩 softmax 在 $2m$ 元素上的归一化轴正文仅一句带过（细节推给开源仓库）；Pro 的 dense 预热 token 数与「交错」具体排布未给出；报告文件名沿用任务指定的 2026-10-26，实际操作日为 2026-10-27
## [2026-10-27] ingest | FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness
arXiv:2205.14135v2（Dao, Fu, Ermon, Rudra, Ré；Stanford/Buffalo，NeurIPS 2022）。问题：注意力各步 memory-bound，标准实现把 $N\times N$ 矩阵落 HBM，近似方法降 FLOP 却常无 wall-clock 加速。机制：精确注意力不改数学结果——tiling 分块装 SRAM，running max/rowsum 在线重缩放增量合并 softmax（不变量归纳证明 Theorem 1），反向只存 $O(N)$ 统计量加 PRNG 状态、块级重算，单 CUDA kernel 融合；HBM 访问从 $\Theta(Nd+N^2)$ 降到 $\Theta(N^2d^2M^{-1})$（$M$ 为 SRAM 大小），并证明对所有 $M$ 无渐近更优的精确算法（Prop 3）。证据（A100，作者报告）：BERT-large 17.4 对 20.0 分钟（15%，表 1）；GPT-2 small 对 HF 3.5×/对 Megatron 2.0×、medium 3.0×/1.8×（表 2）；LRA 平均 59.8、加速 2.4×，block-sparse 版 59.6、2.8× 全表最快（表 3）；4K 上下文 ppl 好 0.7 仍快 30%（表 4）；Path-X 61.4（16K）、Path-256 63.1（64K）首超随机（表 6）；注意力显存线性、比精确基线至多省 20×（图 3、表 21）。边界：块大小须适配 SRAM（d=128、T4 收益缩水）、手写 CUDA 不可移植、单 GPU、近似扩展仅 butterfly 块稀疏。与 18/19 号改依赖集合的稀疏路线（Sparse Transformer、Longformer，本库落点 [[logsparse-self-attention]] 等）区分：本库尚无该两页，链接落在现有稀疏注意力页。
创建的页面：[[source-dao-2022-flashattention]], [[flash-attention]]
更新的页面：[[native-sparse-attention]]（IO-aware 路线起点一句与链接，source_count 3→5：4 个定义在 ingest 前已与 3 不符）, [[activation-checkpointing]]（新增 Relation to FlashAttention 一节：重算换显存但靠减 HBM 访问把速度赚回，source_count 1→2）, [[logsparse-self-attention]]（精确 vs 改依赖集合的正交区分，source_count 2→3）, [[index]]（Sources / Techniques 段各一条）
ingest 报告：[[ingest-reports/2026-10-27-flashattention|WHY 报告]]
数值备注：GPT-2 加速三处口径不一（摘要 3×；§4 开头列表 1.8× 对 Megatron；§4.1 正文与表 2 caption 至多 1.7×；表 2 内 small 3.5×/2.0×、medium 3.0×/1.8×），页面并列照录；摘要「6.4 点提升」为 MIMIC +4.3 与 ECtHR +8.5 的平均（表 5 可复算）；表 6 基线单元格只印「7」无小数无口径；pdftotext 丢失 $\lceil\rceil$ 与分式，Algorithm 1 块大小经 -raw 模式核对为 $\lceil M/(4d)\rceil$、$\min(\lceil M/(4d)\rceil, d)$；任务提示的「GPT-2 1.5B、4k 省显存倍数」不在论文中，显存数字按论文实际（表 21 与图 3 右 20×/2×）落页
## [2026-10-27] lint | FlashAttention ingest 独立复核（2 新建 + 3 修改 + 1 报告）
对照 arXiv:2205.14135v2 原文逐项核查：Algorithm 1 循环结构（外层 j 装 K/V、内层 i 装 Q/O）、Theorem 1 不变量与 FLOPs、Theorem 2/5 访存计数、B.2 式 (4) 与 softmax 雅可比、B.5 与 Rabe & Staats 对照、Proposition 3/4、表 1–7/21 与图 2/3 数字均与页面一致。修 2 类 4 处：GPT-2 medium 对 Megatron 表内括号实为 1.8×（页面误作 1.7×），1.7×/1.8× 的出处改为 §4.1 正文与 caption / §4 开头列表（摘要只写 3×），原「摘要与 §4 正文写 1.8×」归因有误；访存分析「摘要与 Proposition 3 用 $\Omega(Nd+N^2)$」改为 §1 引言用 $\Omega(Nd+N^2)$ 对照、Theorem 2 用 $\Theta$、Proposition 3 是 $o(N^2d^2M^{-1})$ 全域下界。[[native-sparse-attention]] source_count 4→5（ingest 前即 4 定义对 3 不符）。log/报告同步更正。
更新的页面：[[flash-attention]], [[native-sparse-attention]], [[log]]
复跑 scripts/lint.py：severe 136（log.md 缺 frontmatter 等既有项，无本次新增）、warn 49（较修复前 50 消除 native-sparse-attention 一条）
## [2026-10-27] maintenance | MoBA 数据流推导补强
对照原文（arXiv:2502.13189v1，arXiv 未见更新版本）核验 [[moba-attention]] 与 [[source-moba-mixture-of-block-attention]] 全部数字与论断：§2 分块/门控/因果处理、五步实现、§3 全部实验数字、[[native-sparse-attention]] 对照段均一致；新增分阶段数据流（分块 mean-pool → 块级 top-k 门控 → 当前块 causal/历史块 non-causal 两段 → online softmax 合并）与门控归一化推导（淘汰块概率严格为 0 的条件、与 full attention 的分母差异、退化口径 $k\geq\lceil\mathrm{pos}(\bm{q})/B\rceil$）。修 2 处：删去论文未出现的「无需自定义 CUDA kernel」；source 页作者行由「全部署名 Moonshot AI」改为 23 Moonshot + 清华/之江浙大各 1。
更新的页面：[[moba-attention]]（新增「数据流与维度变换」「门控归一化与 full attention 的关系」两节）、[[source-moba-mixture-of-block-attention]]（作者行、实现句、last_updated）
报告：[[ingest-reports/2026-10-27-moba-derivation|WHY 报告]]
数值备注：论文 §3.1 同段先算出 8K 稀疏度 81.25%、段末又写 75%；Figure 3 标题写 last 1K、图内表格写 last 2K（页面已注明，取表格口径）；式 (1)(2) 未写 $1/\sqrt{d_k}$ 温度项，数据流按原文口径省略
## [2026-10-27] lint | MoBA 推导补全独立核查（2 页 + 报告）
数据流 4 个 Stage 的 aligned 块逐式验可乘性与规约轴，与 Algorithm 1 及式 (2)–(6) 一致；§2/§3 全部数字（81.25%/75%、1e-3、1e-2、拟合指数、块 4096 top-12、RULER 62.5%、6.5×/16×、末 3 层、90/10、插值时点、query head 级 TP）与原文对上；$k\geq\lceil\mathrm{pos}(\bm{q})/B\rceil$ 退化口径在边界位置（pos 恰在块边界、pos=1）自洽。修 2 处（[[moba-attention]]）：缩放定律段并列论文同段 81.25% vs 75% 口径差（log 已记而页面此前未列）；「训练完成后不能即插即用作推理期近似」自论文归因句拆出，标为本页推导判断（原文 approximate 仅指线性 attention 与逼近静态稀疏架构）。复跑 scripts/lint.py，本次页面 severe/warn 无新增（source 页 source_count warn 为全库 27 个 source 页既有脚本误报，不动）。
## [2026-10-27] maintenance | NSA 推导核验与补强
对照 `raw/2502.11089-nsa.txt` 复算 [[native-sparse-attention]] 的 Stage 1–5 与全部数字：Table 1–4、§4.1 配置、§3.4 kernel、Figure 6 数值均与原文一致；修 3 处——Stage 1 value 侧输入维 $[d_v,l]$ 改 $[d_v,t]$、Stage 2/3 块数统一为 $\lfloor(t-l)/d\rfloor+1$、$\psi$ 共享与否改标 [INFERENCE]（原文只称 analogous formulation）。补强：$N_t$ 完整推导（64k 三口径 5630/5631/5632，差 2 定位到压缩支路是否减 $l$ 的取整口径，$l/d=2$ 整除故 $\lfloor s/d\rfloor=\lfloor(s-l)/d\rfloor+2$）；两支路算例演示「支路内 softmax+门控」与「拼接单次 softmax」权重不可比（[INFERENCE]）；式(9) 适用前提与 8 项实为 5 个不同下标（权重 $1,2,2,2,1$）；$\varphi$ 带块内位置编码补原文表述。frontmatter 单源已是 medium，无 severe。
更新的页面：[[native-sparse-attention]], [[source-2502-11089-nsa]]（解码读取量补 Table 4 取整口径注）
核验报告：[[ingest-reports/2026-10-27-nsa-derivation|推导核验报告]]
## [2026-10-27] lint | NSA 推导补全独立复核
独立复算 [[native-sparse-attention]] 的 Stage 1–5、$N_t$ 三口径（5630/5631/5632）、Table 4 四档（按 $\lfloor s/d\rfloor+nl'+w$ 全部复现）、门控两口径算例（0.881/0.119 与 0.440/0.060）与式 (9) 下标重叠（8 项实为 5 个不同下标，权重 1,2,2,2,1），并与 raw/ 原文逐条核对通过；修 2 处——source_count 3→4（正文唯一脚注 4 个）、框架节引文「式 3–5」补为「式 3–6」（显示式含式 6 的 $N_t$ 定义）。复跑 lint：本次相关 severe/warn/info 均为 0，无新增 severe。
更新的页面：[[native-sparse-attention]]
核验报告：[[ingest-reports/2026-10-27-nsa-derivation|推导核验报告]]（本轮复核未改动）
## [2026-10-27] maintenance | DSA 推导逐项核验

对照 arXiv:2512.02556 复算 [[deepseek-sparse-attention]] 四个 Stage 的维度与变换：全部无误；§2 编号公式仅式 1–4，wiki 引用一致；v1 与 latest HTML 正文逐字相同，无版本漂移；未发现与原文冲突的论断。新增推导：ReLU 单头非负而总分可负的含义、top-$k$ 在 logits 域排序的单调等价与上限语义、gather 落在 latent 粒度的省算理由、省算量乘加比不等式 $\frac{H^I d^I}{2n_h d_h}+\frac{k}{L}<1$、top-$k$ 梯度路径（论文未给 STE）、$p_{t,:}$ 口径推断；两阶段 token 复算（2.1B/943.7B）吻合；论文无任何 kv cache/成本数值，§2.3 无可复算项。修复 frontmatter 重复 `source_count`（3）。
更新的页面：[[deepseek-sparse-attention]]（新增推导与复算、frontmatter 去重、新增 [[multi-head-latent-attention]] 入链）
核验报告：[[ingest-reports/2026-10-27-dsa-derivation|推导核验报告]]
## [2026-10-27] lint | DSA 推导补全核查（1 页）

对照 raw 原文逐条核查 [[deepseek-sparse-attention]] 四个 Stage 维度块与六条新增推导：维度可乘性与 $\bcancel$/规约轴、省算不等式 $\frac{H^I d^I}{2n_h d_h}+\frac{k}{L}$、top-$k$ 单调等价、2.1B/943.7B 复算、[INFERENCE] 标注、脚注与 source_count=3 均通过。修复三处表述：ReLU 段的 $p_{t,:}$ 由「概率之和」改回论文原词「分数求和」并指向训练节的口径推断，删去「单头非负使 Softmax 可对齐非负混合」（softmax 输出恒非负，该因果不成立）；$p_{t,:}$ 口径推断的 logits 反例由「L1 归一化后不构成分布」更正为「负分取绝对值后不再与注意力分数成比例」；两阶段顺序的理由由「绕开选择不可导与无训练信号」更正为「KL 先对齐，引入 top-$k$ 时选择才落在有意义的分数上」。复跑 scripts/lint.py：本页无 severe/warn，severe 计数与基线持平。

更新的页面：[[deepseek-sparse-attention]]、[[ingest-reports/2026-10-27-dsa-derivation|推导核验报告]]（同步修正说明）
## [2026-10-27] ingest | Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention

Katharopoulos et al.（Idiap/EPFL，ICML 2020，arXiv:2006.16236；PDF raw/transformers-are-rnns-2006-16236.pdf，v3 通读、diff 核对 v1 正文一致）。问题：softmax 注意力 $O(N^2)$ 时间显存卡住长上下文与自回归解码。机制：广义注意力只要求 sim 非负——覆盖全部正定核，取特征映射 $\phi$ 后按结合律先算 $\phi(K)^{\top}V$ 把复杂度降到 $O(N)$；实验用 $\phi(x)=\operatorname{elu}(x)+1$（elu 替代 relu 为负区梯度不归零）；因果掩码下分子分母都是前缀和，$s_i=s_{i-1}+\phi(k_i)v_i^{\top}$、$z_i=z_{i-1}+\phi(k_i)$ 递推构成双状态 RNN，解码每步常数成本，梯度沿 $1..N$/$N..1$ 累积和线性时间（附录 A）。证据：MNIST 0.644 bpd / 142.8 img/s（317×，Table 1）、CIFAR-10 3.40 bpd / 17.85 img/s（4,462×，Table 2，对 stateful-softmax 仍 >50×，Table 4）、WSJ CTC PER 8.08 / 824 s/epoch 优于 Bi-LSTM 与 LSH-4 但不及 softmax 5.12（Table 3）；任务清单所列 text8/WikiText-103/IMDB/AAHQ 语言建模实验不在论文任何版本中。边界：语音质量差距、CIFAR-10 的 bpd 优势来自 3 倍 epoch（caption 自述）、$\phi$ 的选择经验性（§5 开放方向）。

创建的页面：[[source-katharopoulos-2020-linear-attention]], [[linear-attention-rnn-form]]
更新的页面：[[linear-attention-unified-framework]]（循环形式公式补原始出处引用，source_count 5→6）, [[performer]]（对照 Linear Transformer 条补引用与链接，source_count 3→4）, [[positive-random-features]]（结合律重排补原始出处，source_count 2→3）, [[fast-weight-mlp-view-of-attention]]（相关页面加链接）, [[spectral-kernel-linear-attention]]（落成线性注意力节加原始推导链接）, [[index]]（Sources/Techniques 各一条）
ingest 报告：[[ingest-reports/2026-10-27-linear-attention|WHY 报告]]
数值备注：任务提示的 autoencoder 之外的语言建模实验（text8、WikiText-103、IMDB、AAHQ）在 v1–v3 均不存在，论文实验为 MNIST/CIFAR-10 自回归图像生成 + WSJ 语音识别 + 吞吐基准；§C.2 正文"almost 6.6× faster"与 Table 5 数字不直接对应（GPU 300.1/61.3≈4.9×、CPU 8,651.4/45.1≈191.8×），页面并列照录未采信单一口径；摘要"up to 4000×"对应 Table 2 的 4,462×
## [2026-10-27] ingest | Mamba: Linear-Time Sequence Modeling with Selective State Spaces（arXiv:2312.00752v2）
原始论文入库，为库内 Mamba 相关论断补上原始出处。核心机制：把 $\Delta,B,C$ 参数化为输入的函数（S4→S6）获得沿序列的选择能力，Theorem 1 证明其涵盖 RNN 门控；LTI 丧失使卷积形式失效，改用 kernel 融合 + work-efficient 并行 scan + 反向重计算，把 $(B,L,D,N)$ 扩展态只留在 SRAM，IO 减少 $O(N)$ 倍（实测 scan 比标准 PyTorch 实现快 20–40×、推理吞吐 4–5×）；块层面把 H3 与 MLP 合成单一 Mamba block（$E=2$、两块对齐 $12D^2$）。关键证据：语言建模 125M–1.3B Chinchilla 缩放论文自述首个匹配 Transformer++，Mamba-2.8B 七任务平均 63.3 对 Pythia-2.8B 59.1、超 Pythia-6.9B 61.7（Table 3）；DNA HG38 上约 3–4× 更少参数匹配基线、大猿分类 1M 长度 81.31% 对 HyenaDNA 54.87%（Table 13）；SC09 FID 0.94/0.67 对 SaShiMi 1.99（Table 4）。边界（作者自述）：缩放仅验证至约 3B，7B+ 未评估；选择机制在长音频等连续均匀信号上反而有害（LTI 更优，Figure 10）。
创建的页面：[[source-gu-dao-2023-mamba]], [[selective-ssm]]
更新的页面：[[mamba]]（核心机制补原始出处与 $D\odot x$ 口径澄清，source_count 3→4，confidence medium→high）、[[linear-attention-unified-framework]]（SSM 递推式补原始出处，source_count 5→6）、[[fast-weight-mlp-view-of-attention]]（补 Appendix A 对 selection 与 fast weights 的划界，source_count 1→2）、[[mamba-block-design]]（加口径区分 callout：重构消融 vs 原始块，source_count 1→2）、[[deep-state-space-model]]（补结构化 SSM 与统计 SSM 的术语谱系切割，source_count 2→3）、[[index]]（2 条新页）
ingest 报告：[[ingest-reports/2026-10-27-mamba|WHY 报告]]
数值备注：PDF 为 arXiv v2（2024-05-31，36 页），pdftotext -layout 全文可读；Table 3 个别单元格在文本转换中有粘连（Pythia-2.8B HellaSwag 列显示 64.7`），本库引用的 Pile ppl 与 Average 列清晰；Figure 4/5/7 为曲线图无表值，「3–4× 更少参数」「5× 吞吐」等数字取自正文句子；任务描述中「HumanMD」实为 HG38 数据集（人类基因组约 4.5B token，§4.3/E.3.1），「IndieLLM」实为 §4.2 语言建模实验。
## [2026-10-27] ingest | MiniMax Sparse Attention
arXiv:2606.13392v2（Xunhao Lai 等 17 人，MiniMax + 北大/NVIDIA/浙大等，标题/机构与任务清单一致）。问题：超长上下文（数十万至百万 token）下 softmax 注意力平方成本。机制：GQA 原生块稀疏两支路——Index Branch 每 GQA 组一个索引 query 头 + 全组共享一个索引 key 头，token 打分块内 max 池化后逐组独立 top-k（$B_k=128$、$k=16$，local block 强制入选），Main Branch 只在选中块的因果可见 token 上做精确 softmax（每 query 预算 2048 token、与 $N$ 无关）；训练用 KL 对齐（教师＝组内 $G$ 个主支路分布概率级平均、stopgrad）+ 索引输入 detach + 40B token warmup；kernel 用 exp-free top-k、KV-outer 遍历（算术强度约 $\tfrac{2}{3}B_k$ 对 Q-outer 的约 $G$）、槽位预分配两阶段合并。证据：109B/6B MoE、3T token，Table 2 上 MSA-PT/CPT 与 GQA 基线整体可比（MSA-PT RULER-8K 84.2 对 79.8、EgoSchema 37.6 对 29.6），Figure 4 在 1M 处 FLOPs 降 28.4×、H800 实测 prefill 14.2×/decode 7.6×，Table 3 长上下文扩展后 HELMET-128K −0.60 / RULER-128K +0.12。边界：未与其他稀疏方法实验同台（§6 仅定性）、残差长程检索缺口自述待解、消融多在 10B 试点或子集评测。
创建的页面：[[source-minimax-2026-sparse-attention]], [[minimax-sparse-attention]]
更新的页面：[[native-sparse-attention]]（相关页面加链接）, [[moba-attention]]（相关页面加链接）, [[deepseek-sparse-attention]]（相关页面加链接）, [[compressed-sparse-attention]]（相关页面段落加链接）, [[longformer-attention]]（区分段加链接）, [[index]]（Sources / Techniques 段各一条）
ingest 报告：[[ingest-reports/2026-10-27-minimax-msa|WHY 报告]]
数值备注：Figure 2/3 与 Figure 7–14 曲线/柱状数值图内不可读（Figure 3 recall 仅能读出 0.70–0.95 轴带与分数 recall 高于块 recall 的相对关系）；正文与表格不一致一处——C.2 Table 5 的 RULER-32K 无强制 61.5 对强制 65.8（差 4.3 分）而正文写「comparable」，页面并列照录；$d_{idx}$ 与 KL 系数 λ 论文未给数值；C.2/C.3 消融所用模型规模论文未说明
## [2026-10-27] lint | MiniMax Sparse Attention ingest 独立复核（2 新建 + 5 修改 + 1 报告）
对照 arXiv:2606.13392v2 原文逐项核查：式 5–16（组共享索引 key 头、块内 max 池化、逐组 top-k、式 12 的 4 系数主支路、KL 概率级教师 + stopgrad、Q-outer/KV-outer 的 $G$ 与 $\tfrac{2}{3}B_k$）、Table 1 全部 4 行、Table 2 全部 34 行、Table 3、Figure 4（28.4×/14.2×/7.6×）、附录 B.1–B.6 与 C.1–C.3 数字均与页面一致；5 个稀疏注意力页反向链接、index 字母序、frontmatter/脚注目标核验无缺。修 6 处：两条训练路线句章节归因 §3.1→§1、§3、§3.2；Main Branch 小节与 KL/detach 两条补脚注；「全组共享一个索引 key 头」改「全部 GQA 组共享」消歧；边界段 C.1 的「更少迭代与评测子集」不再外推至 C.2/C.3；谱系训练路线句给 NSA/DSA 各补出处。
更新的页面：[[minimax-sparse-attention]], [[source-minimax-2026-sparse-attention]]
复跑 scripts/lint.py：severe 135、warn 48、info 1163，两页均无条目（无新增 severe）
## [2026-10-27] ingest | Improving Language Understanding by Generative Pre-Training（GPT-1，OpenAI 技术报告 2018）
问题：判别任务标注稀缺，预训练目标与迁移方式当时无共识。机制：BooksCorpus（7000+ 本书，token 困惑度 18.4）上 LM 目标预训练 12 层 post-LN decoder-only Transformer（768 维、12 头、BPE 40k merges、GELU、可学习位置嵌入），目标任务以 $\mathcal{L}_2+0.5\mathcal{L}_1$ 微调，任务特定输入变换（traversal 拼接、`$` 分隔、句对双序相加、多选逐答案 softmax）把结构化输入折成单序列，架构在 12 任务间几乎不动。证据：9/12 任务 SOTA——Story Cloze 86.5（+8.9，Table 3）、RACE 59.0（+5.7）、MNLI-m 82.1（+1.5，Table 2）、QNLI +5.8、SciTail +5.0、QQP +4.2、STS-B +1.0、CoLA 45.4（+10.4，Table 4）、GLUE 72.8 对 68.9；消融去预训练 −14.8、换单层 LSTM −5.6、辅助 LM 目标大数据有益小数据无益、迁移层数越多越好（Table 5、Figure 2）；zero-shot 四启发式随预训练稳定上升。边界：RTE 56.0 低于多任务 biLSTM 61.7（未探索多任务微调）、SST-2/MRPC 未超 SOTA、仅判别式任务。
创建的页面：[[source-radford-2018-gpt]], [[generative-pretraining]]
更新的页面：[[transformer-architecture]]（相关页面段加 [[generative-pretraining]] 链接，合并既有 HEAD/1a32967 冲突块（[[rmsnorm]]、[[multi-query-attention]] 与 [[source-attention-is-all-you-need-1706-03762]] 均保留），source_count 2→3 为对页面既有 3 个唯一引用的补计，wikilink 不计入）, [[pre-ln-transformer]]（开头补 GPT-1 仍为 post-LN 的谱系对照句，source_count 1→2）, [[index]]（Sources / Techniques 段各一条）
ingest 报告：[[ingest-reports/2026-10-27-gpt|WHY 报告]]
数值备注：引言（§1）称 GLUE「absolute improvements … 5.5%」，Table 4 为 72.8 对 68.9（差 3.9 点；3.9/68.9≈5.7% 与相对提升口径接近，论文未解释），页面两处并列不取舍；Table 5 的 MNLI 列 81.8 与 Table 2 的 MNLI-m 82.1 不同（正文未说明口径，照录）；摘要 9/12 SOTA 与表格逐项核对一致（RTE、MRPC、SST-2 三项未达）
## [2026-10-27] ingest | Universal Transformers (Dehghani et al., ICLR 2019)

Dehghani et al.（UvA/DeepMind/Google Brain，ICLR 2019，arXiv:1807.03819v3；PDF raw/universal-transformers-1807-03819.pdf，23 页通读）。问题：标准 Transformer 固定层栈缺迭代归纳偏置、训练长度之外泛化差。机制：同一组自注意力+transition 权重沿深度循环 $T$ 步（步取 1 即 Transformer，固定 $T$ 即全层权重绑定的多层 Transformer，attention 恒等+卷积 transition+$T$=输入长度归约出 Neural GPU），每步重加正弦位置-时间编码；ACT 逐位置停机按附录 C 伪代码转写（阈值 $\epsilon$、余量、状态凸组合；Graves 的 ponder-cost 损失项不在本论文中）。证据：bAbI 平均错误 0.21/0.29（10K）、4.55/7.78（1K）、20 任务零失败（Table 1）；LAMBADA test PPL 142、RC 0.5625（Table 3）；WMT14 En-De 28.9 BLEU、+0.9 vs Transformer base 且不用 ACT（Table 7）；算法任务 train 40→test 400 外推改善但不完美（Table 4）。边界：ACT 在 MT 上略降；1K bAbI 任务 17/19 仍失败；计算通用依赖步数可为输入长度函数与足够内存（附录 B）。
创建的页面：[[source-dehghani-2019-universal-transformers]], [[universal-transformer]]
更新的页面：[[recurrent-depth]]（谱系段 UT 条改挂一手源并核实与 Huginn 的共享粒度/停机/注入差别，source_count 2→3）, [[index]]（Sources/Techniques 各一条）
ingest 报告：[[ingest-reports/2026-10-27-universal-transformer|WHY 报告]]
数值备注：任务提示的 bAbI 基线口径（LSTM/Neural Programmer-Interpreter）与论文不符，Table 1 对照为 QRNet/Sparse DNC/GA+MAGE/MemN2N/Transformer；论文无 MLM 实验，语言建模 PPL 来自 LAMBADA（Table 3）；ACT 停机公式论文只给附录 C 伪代码，页面为转写并标注；式 (1) 的 $\sqrt{d}$ 中 $d$ 按式内定义是 Q 的列数，页面按原式加注
## [2026-10-27] lint | Universal Transformers ingest 独立核查（2 新建 + 1 修改 + 1 报告）
对照 arXiv:1807.03819v3 逐项核查：Table 1–7 全部数字、式 1/4–8、附录 B/E/F（10 seed 平均与任务 17/19 best seed）、Stage 5 与附录 C Listing 1–2 的转写、recurrent-depth 谱系段改挂一手源与 source_count 2→3 均一致。修 2 处（[[universal-transformer]]）：Stage 5 的 $\pi_t$/$w_t$ 中 $\rho_t$ 项补 $\mathbb{1}[\pi_{t-1}+p_t>\epsilon]\odot\mathbb{1}[\pi_{t-1}<1]$ 掩码，使已停机位置 $w_t=0$、状态复制与 Listing 2 一致（$\rho_t=(1-\pi_{t-1})$ 口径经 pdftotext -layout 复核 L19/L21 行序证实正确，未误改）；Stage 2 的 $\mathrm{head}_i$ 输入由 $H^{t-1}$ 统一为 $H^{t-1}+P^t$，与式 5 一致。复跑 scripts/lint.py：本次页面 severe/warn/info 命中 0，全库 severe 135 / warn 46 / info 1160。
更新的页面：[[universal-transformer]]
## [2026-10-27] ingest | MiniMax-01: Scaling Foundation Models with Lightning Attention（arXiv:2501.08313）

问题：线性注意力提出九年后从未进入主流 LLM——causal 场景右积退化为 cumsum，阻碍高效并行。机制：lightning attention 把因果注意力分块，块内左积（$B\times B$ 因果注意力，SRAM 上并行）、块间右积（$\mathbf{KV}$ 状态外积累加），复杂度 $O(nd^2+nBd)$；检索缺陷由每 8 层 1 个 softmax 块的 7:1 混合补齐（"Going Through a Book" 机理：softmax 等价于每步重算隐藏状态的线性 RNN，容量 $O(d)$ 对 lightning 的 $O(d^2/h)$）。关键证据：Table 2 同预算 hybrid loss 更低（$3.4797C^{-0.0763}$ 对 softmax $3.7087C^{-0.0798}$）；Table 3/4 NIAH 95.7/98.0 对 hybrid-window 全部 ≤57.9；Table 5 的 28B/5B 消融 BBH 28.2→32.2；最终模型 RULER 1M 0.910（Table 9）、训练 1M 推理外推 4M（Figure 14）、MoE 纯通信开销降 50%、1,024,000 token 处 lightning 延迟占比 <12% 对 softmax 实现 95%。边界：1/8 softmax 是论文自述妥协（目标彻底去掉 softmax）、7:1 无比例扫描消融、编程基准垫底（MBPP+ 71.7）、长上下文评测集偏人工场景。
创建的页面：[[source-minimax-2025-01]], [[lightning-attention]]
更新的页面：[[index]]（Sources/Techniques 各一条）、[[linear-attention-rnn-form]]（位置段加链接）、[[flash-attention]]（与稀疏/近似路线的区分段加链接）、[[native-sparse-attention]]（相关页面加链接）、[[deepseek-sparse-attention]]（lightning indexer 名称消歧链接）
ingest 报告：[[ingest-reports/2026-10-27-minimax-01|WHY 报告]]
数值备注：Figure 4/7/8 图内数值只有坐标轴刻度进入文本层，不可读；Eq. 1 括号错位、Eq. 9 求和下标笔误与 Table 1 分式压扁均按 arXiv HTML 核正；LASP+ 收益原句「computation speed … up to $1/N_{pcn}$ of the original LASP」字面与加速语义相反且通信量明言增加，按原文转写；任务提示的 CSC 算子与 T同步训练在论文中不存在（实际为 LASP+/varlen ring attention 与渐进式上下文扩展），4M 为推理外推而非训练长度；NSA 归属为 DeepSeek-AI 而非 MiniMax 同机构，未采用提示中的说法。
## [2026-10-27] ingest | Gated Delta Networks: Improving Mamba2 with Delta Rule
arXiv:2412.06464v3（Yang, Kautz & Hatamizadeh, MIT/NVIDIA, ICLR 2025；v1/v2 比对确认实验范围一致）。问题：线性 Transformer 的外积关联记忆超维度后记忆碰撞，Mamba2 的均匀衰减不能定点改写、DeltaNet 不能快速清空。机制：gated delta rule $S_t=S_{t-1}(\alpha_t(I-\beta_tk_tk_t^\top))+\beta_tv_tk_t^\top$，$\alpha_t\to0$ 清空状态、$\alpha_t\to1$ 退化为纯 delta rule；WY 表示扩展后 chunk 内仅 Gram 矩阵换 $\Gamma\odot KK^\top$，张量核友好训练。证据：1.3B/100B 上 LM 与常识推理平均 55.32 对 Mamba2 54.89、DeltaNet 52.14（Table 3）；S-NIAH-1 8K 91.8 对 Mamba2 30.4、S-NIAH-2 2K 99.8 对 DeltaNet 45.6（Table 2）；混合 H1/H2 真实检索 39.0/40.1 超 Transformer++ 37.0（Table 4）、LongBench 17.8/18.4；消融换回 naive delta rule PPL 27.35→30.87（Table S.1）。边界：长度外推结果混合（论文自述）、真实检索优势小、吞吐比 Mamba2 慢 2–3K tokens/sec；全部实验 ≤1.3B/100B，任务简报所称 2.7B/380B、"Gated Delta Slot"、"GATED DELTA NIAH"、GTA/VDeltaD 在三个版本中均不存在，未补写。
创建的页面：[[source-yang-2024-gated-delta]], [[gated-delta-rule]]
更新的页面：[[trace-as-state-reproduction]]（§2「GDN + GA」补一手出处，source_count 4→5）、[[mamba]]（相关页面加链接）、[[selective-ssm]]（与其他页面段补谱系句，source_count 2→3）、[[linear-attention-rnn-form]]（在本 wiki 中的位置补谱系句）、[[index]]（Sources / Techniques 段各一条）
ingest 报告：[[ingest-reports/2026-10-27-gated-delta|WHY 报告]]
数值备注：正文称 Table 3 覆盖 400M 与 1.3B 但表内仅 1.3B 行（页面边界节并列照录）；chunkwise 公式上下标经页面图渲染核对；Fig 1–3 图内数值不可读，相关结论取自正文。
## [2026-10-27] lint | Gated DeltaNet ingest 独立复核（2 新建 + 6 修改 + 1 报告）
对照 arXiv:2412.06464v3 原文逐项核查：Eq. 10 与四个 Stage 的 aligned 块逐行验可乘性与收缩/规约轴（$F^r_{[t]}=\gamma^r_{[t]}P^r_{[t]}$、UT transform 的 $\Gamma\odot KK^\top$、跨 chunk 两式、转置箭头记号）、Table 2–5 与 S.1/S.2 全部数字、§1/§3.2/§4/§5 边界归因均与页面一致；index 字母序、frontmatter/脚注目标核验无缺。修 4 处：Stage 3 两处未定义记号 $\bar\gamma^r$ 改回论文的 $\gamma^r_{[t]}$（PDF 无 bar 记号）；Table 3 的 Avg 55.32 系 8 项（LMB acc + 7 常识）平均，「十项平均」改「八项平均」；linear-attention-rnn-form 谱系句补 [^src-yang-2024-gated-delta] 引用与脚注，source_count 1→2。
更新的页面：[[gated-delta-rule]], [[linear-attention-rnn-form]]
复跑 scripts/lint.py：severe 135、warn 47、info 1156，与修前持平，本次页面均无条目（无新增 severe）
## [2026-10-27] ingest | Qwen3-Next（80B-A3B）：GDN + GA 3:1 hybrid 技术发布

来源是技术发布（官方博客 2025-09-11 + HF 模型卡），非论文：无消融表，所有数字按出处（博客/模型卡）逐条标注、评测一律归因厂商自述。机制：48 层按 `12*(3*(Gated DeltaNet->MoE)->1*(Gated Attention->MoE))` 交替——75% 层用常数状态线性注意力 GDN、25% 层保留 softmax attention 并加输出门控（沿用其 arXiv:2505.06708）、单头 256、partial RoPE 前 25% 位置维；MoE 512 选 10+1 shared（80B 总参激活 3B≈3.7%）；Zero-Centered RMSNorm + norm 权重 weight decay + router 初始化归一化；原生 MTP 多步训练兼作投机解码 draft。关键数字：训练 15T/36T tokens、9.3% Qwen3-32B 计算成本（博客）；LiveCodeBench v6 56.6、Arena-Hard v2 82.7 为模型卡对照表最高，MMLU-Pro 80.6 / AIME25 69.5 低于 235B-A22B-2507（模型卡表）；RULER-1M 平均 91.8（YaRN）对 235B 版 92.5（DCA）、256K 及以内各档高于 235B 版（模型卡表）；>32K 上下文 prefill/decode 均 >10x（博客，依赖实现）。边界：3:1 优于单一架构、GDN 优于 SWA/Mamba2、RL 稳定性已解决均为博客自述、无数据；基准图为位图。
创建的页面：[[source-qwen3-next-blog-2025-09]], [[source-qwen3-next-modelcard-2025-09]], [[qwen3-next-hybrid]]
更新的页面：[[mixture-of-experts]]（加 LLM ultra-sparse 实例段，source_count 15→16）, [[multi-token-prediction]]（加 Qwen3-Next 原生 MTP 工程落地段，source_count 1→3）, [[index]]（Sources 段 2 条 + Techniques 段 1 条）
ingest 报告：[[ingest-reports/2026-10-27-qwen3-next|WHY 报告]]
数值备注：博客基准图为位图、图内数字不可读，评测数字取自模型卡 Performance 与 Long-Context Performance 两表；博客正文 `Qwen3-30A-3B` 为型号笔误（应为 Qwen3-30B-A3B），照录不采信；「less than 10% training cost」与「9.3% of the compute cost of Qwen3-32B」并存，取 9.3% 为精确口径；qwen.ai 为纯客户端 SPA，正文经无头 Chromium 渲染提取，部署命令代码块未随渲染导出、以模型卡为准；任务给的文件名 `qwen3-next-blog-2026-09` 与博客实际日期 2025-09-11 不符，按实际日期归档为 raw/qwen3-next-blog-2025-09.md（slug 与页名随之）。
## [2026-10-27] lint | Qwen3-Next ingest 独立复核（3 新建 + 3 修改 + 1 报告）
对照 raw 两源逐项核查：五个 Stage 的 aligned 块全部可乘（12×4=48 层、36 GDN+12 GA 3:1、16×128=2048 QK、32×128=4096 V、16×256=4096 GA Q、64/256=25% RoPE、16/2=8 GQA 组、top-10+1 对应 3.7%≈3B），主表 5 行与 RULER 三行均值逐数核对一致；博客/模型卡归因与 [INFERENCE] 标注齐全。修 2 处事实偏差：RULER「256K 及以内各档高于 235B 版」与模型卡表格矛盾（192K 档 94.0 对 94.5 低于、4K 档 98.5 持平），改为博客口径与表格逐档并列；「MTP 未进入 HF transformers 主线」与源文不符（模型代码已进主线、MTP 功能 not generally available），三处改为「MTP 未在 HF transformers 中提供」。[[gated-delta-rule]] 为有意前向链接（本库尚无此页，另次 ingest 建页）。
更新的页面：[[qwen3-next-hybrid]], [[source-qwen3-next-modelcard-2025-09]], [[multi-token-prediction]]
复跑 scripts/lint.py：severe 135、warn 47、info 1156，本次页面均无条目（无新增 severe）
## [2026-10-27] ingest | Kimi Linear: An Expressive, Efficient Attention Architecture（arXiv:2510.26692v2）

问题：纯线性注意力受有限状态容量约束、长上下文检索与复制落后，此前 hybrid 规模有限或评测不全。机制：KDA 把 GDN 的每头标量遗忘门细化为逐通道对角门（DPLR 转移的 $a{=}b{=}k$ 特化，二级分块计算 4→2、省 3 个矩阵乘、kernel 约 2×），与 Full MLA 按 3:1 层间混合且 MLA 全 NoPE（位置由 KDA 门控衰减承载）；48B/3B 激活 MoE、1.4T 同配方对照。关键证据：短上下文 MMLU-Pro 51.0 对 MLA 47.2（Table 3）、长上下文八项平均 54.5 对 52.2 且 RULER 84.3（Table 5）、数学 RL 全程占优（Figure 6）、KV cache 省 75%、1M 解码 2.3×（batch 1）至 6.3×（大 batch 理论上限）；5.7T instruct 版 RULER@1M 94.8（Table 9）；合成任务 KDA > GDN，Mamba2 全败（Figure 4）；scaling law 约 1.16×（Figure 5）。边界：检索兜底靠 3:1 混入的全局层；EvalPlus/MATH500/LongBench V2/Frames 个别回退；scaling law 沿用 MLA 超参未细调；与 Moonlight 的长上下文对照因对方 8K 上限不完整。
创建的页面：[[source-moonshot-2025-kimi-linear]], [[kimi-delta-attention]], [[gated-delta-rule]]
更新的页面：[[multi-head-latent-attention]]（相关页面补 Kimi Linear 的 MLA-NoPE 用法，source_count 1→2）, [[lightning-attention]]（补 3:1 对 7:1 混合比例对照，source_count 2→3）, [[minimax-sparse-attention]]（补线性 vs 稀疏路线对照，source_count 6→7）, [[mamba]]（相关页面补 KDA 与 Mamba2 全败证据，source_count 4→5）, [[selective-ssm]]（补 Table 7 无修正项归类，source_count 2→3）, [[index]]（Sources/Techniques 各按字母序落条）
ingest 报告：[[ingest-reports/2026-10-27-kimi-linear|WHY 报告]]
数值备注：任务提示的「大海捞针/VD 编码」专项在论文中不存在（长上下文仅聚合 RULER 等 Table 5 八项）；Figure 7b 图内标注 2.2× 与正文 §6.3 口径 2.3× 并列保留；Moonlight-Instruct 长上下文多项 "-"；式 1/8/9 下图形示意与 Figure 6 曲线点值在文本层不可读。
## [2026-10-27] lint | Kimi Linear ingest 独立复核（2 新建 + 5 修改 + 1 报告 + 1 将删页）
对照 arXiv:2510.26692v2 原文（pdftotext + 第 3–6、25–26 页渲染）逐项核查：Tables 1–5/8–9 全部数字、式 1/6–10/13–14、Figure 1/2/4–7 口径、附录 B Proposition 1–2、kernel 2×（batch 1、16 头、至 64k）、DPLR 参数化 $a_t=\beta_t k_t$、$b_t=k_t\odot\alpha_t$、3× 稀疏度（结论章口径）、NoPE/RL/Moonlight 边界均与页面一致。修 9 处（[[kimi-delta-attention]]）：Stage 3–6 按论文式 6/7/8/9/10 核正——M 式改 $\operatorname{Diag}(\beta)$ 外乘 $(\Gamma^{1\to C}\odot K)(K_{1\to C}\Gamma)^\top$ 结构、W 式补 $M(\Gamma\odot K)$ 括号、式 8 转置移至 $(\Gamma^{i\to C}\odot K)^\top$ 整体、O_intra 补 K 侧衰减归一 $(K_{1\to C}\Gamma)^\top$、式 10 补 $W_o(\cdot\odot\cdot)$ 外括号（含机制段一处）；另修 Stage 2 读出侧维度标注与 Stage 3 W/U 行 \bcancel 收缩轴、符号表补 $K_{1\to C}\Gamma$ 记号声明。[[index]] Sources 段 moonshot 条目移至 moirai 之后恢复字母序；本 log ingest 条目「Table 5 七项」改「八项」（与页面 8 列平均口径一致）。[[gated-delta-rule]] 按合并计划视为将删页，仅核验 [[kimi-delta-attention]] 的链接不依赖文件存在。
更新的页面：[[kimi-delta-attention]], [[index]], [[log]]
复跑 scripts/lint.py：severe 135、warn 47、info 1157，与修复前基线逐条一致，本次页面无任何条目（无新增 severe）
## [2026-10-27] maintenance | multi-token-prediction 推导优化（arXiv:2404.19737）
对照 arXiv 原文（29 页 PDF，.tmp 提取文本）逐条核验 [[multi-token-prediction]] 与 [[source-gloeckle-2024-multi-token-prediction]]：方法节补 Stage 1–3 数据流（共享 trunk $[T,d]$ → n 头各自一层 transformer、共享 unembedding $[T,\bcancel{d}]\times[\bcancel{d},V]$ → 条件独立交叉熵求和）与显存账推导（逐 head 串行反传释放 logits，峰值 $O(nV+d)\to O(V+d)$；replicated unembedding 的 $(d,nV)$ 反例；正文「no expense in runtime」与 Table S5 的 1.07–1.22× 口径并列）；新增推理侧 self-speculative 对照段（Stern 线性头→transformer 头、全损失项参与训练、上界 $k$、Table S2/S3 数字）；「约 ≥3B 反超」回打表 S7（0.3B/0.6B 全面更差、3B 起六项首全面不低于 n=1）；机制段三条全部落 §5.1/L.3、§5.2/L.2、§4.1–4.2。数字与原文逐项一致，无需修正的数值；source 页记号 $L_n\to L^n$ 对齐原文、补自引用脚注与出处（source_count 0→1、confidence low→medium）。
更新的页面：[[multi-token-prediction]], [[source-gloeckle-2024-multi-token-prediction]]
ingest 报告：[[ingest-reports/2026-10-27-mtp-derivation|推导核验报告]]
数值备注：Figure 3 图内逐尺寸数字进不了文本层，规模阈值改以表 S7 为准；「6 个 NLP 基准」（正文）vs 附录 G 列 7 个 vs 图 S12 图注列 8 个（含 MMLU）为论文内部不一致，页面不采用具体个数；raw/ 本 worktree 无 Gloeckle PDF（ingest 报告所记路径不存在），核验用 arXiv 官方 PDF。
## [2026-10-27] lint | MTP 推导补全独立核查（2 页 + 报告）

对照 arXiv:2404.19737v1 逐项核查：式 (1)(2)、§5.2/L.2 互信息分解与 $\frac{n(n+1)}{2}$、平均 $\frac{n+1}{2}$（L.3）均与页面公式一致；Stage 1–3 aligned 块逐行验可乘性与 $\bcancel$/规约轴（trunk $[T,d]$ 前向一次、$f_u$ 消去 $d$、softmax 沿 $V$ 维、逐头交叉熵求和）；显存账 $(n,V)$ 物化、逐头串行反传、$(d,nV)$ replicated 反例、Table S13 byte 特例与原文 §2/Appendix B 一致；Table 1/S2/S3/S5/S6/S7/S9 全部数字（3.05×/2.74×/2.67×/3.50、6.39×、1.02–1.22×、12.7/11.1、30.5/26.0、15.8/14.1、+3.8/+2.1/+3.2 等九组差值、+2.4/+3.2、+0.51/+0.46→+0.28/+0.31、byte +67%/+20%）、Figure 2（n=2）与 Figure S10（batch 轴 1–40）、Stern「随机选一头」与 Medusa top-k、Appendix B 三变体、Llama-2「changes the initialization too brutally」（Table S6）均核对通过；mtp 页 source_count 3 与三个唯一脚注一致。修 5 处机械项：Unicode 数学符转 LaTeX（何时有效表 $n'$、任务类型行 $\approx$、机制段 $\leq$/$\geq$；source 页 $n'$ 两处），「Table S13 图注」改「表注」。
更新的页面：[[multi-token-prediction]], [[source-gloeckle-2024-multi-token-prediction]], [[log]]
复跑 scripts/lint.py：severe 135、warn 47、info 1154，两页均无条目（无新增 severe）
核验报告：[[ingest-reports/2026-10-27-mtp-derivation|推导核验报告]]（本轮独立复核未改动报告）
## [2026-10-27] ingest | Hyper-Connections（arXiv:2409.19606v3, ICLR 2025, ByteDance Seed）

问题：Pre/Post-Norm 在梯度消失与表示坍缩间跷跷板，连接强度被预先固定。机制：隐向量复制 $n$ 流（expansion rate），每子层一个 $(n{+}1)\times(n{+}1)$ 连接矩阵——$\mathbf{A_m}$ 加权读流、$\mathbf{B}$ 广播写流、$\mathbf{A_r}$ 流间混合；DHC 经 norm→线性→tanh→可学习缩放（初始 0.01）动态生成，静态分量按 Eq. 14 初始化为严格 Pre-Norm 等价。证据：500B tokens 上 OLMo-1B DHC×4 V2 loss 2.811→2.781（Table 1）、7B 下游 70.1→71.0（Table 5）、OLMoE-1B-7B ARC-C 41.8→47.8 且收敛快 1.8×（Table 6、Fig. 1）、DiT FID 2.36→2.18 与 ViT-Large 77.25→79.94（Tables 10–11），开销参数 +0.033%/FLOPs +0.200%（Tables 7–8）。边界：$n{=}1$ 劣于基线（Appendix F）、ViT 增益随训练递减（Fig. 11）；原 wiki 页的「复合映射增益约 3000」为 mHC 论文观察，留 mHC 页不入本页。
创建的页面：[[source-seed-2024-hyper-connections]]
更新的页面：[[hyper-connections]]（全页改挂一手源，记号从 mHC 的 $H^{pre}/H^{res}/H^{post}$ 换回原文 $\mathbf{A_m}/\mathbf{A_r}/\mathbf{B}$，source_count 1→2）, [[index]]（Sources 1 条 + Techniques 摘要更新）
ingest 报告：[[ingest-reports/2026-10-27-hyper-connections|WHY 报告]]
数值备注：任务提示中的「depth multiplier $m$、depth reduction 推理加速、分子/语音多模态、scaling law」原文均不存在（grep 零命中），未写入页面；输出模块初始化系数按页面渲染核对为原文 "by a factor of $\sqrt{n}$"，照录；DHC×4 的 V3 Eval Loss 在 Table 1 与 Table 2/3 间为 2.514/2.515，两处并存。
## [2026-10-27] lint | Hyper-Connections ingest 独立复核（1 新建 + 1 重写 + 3 修改 + 1 报告）
对照 arXiv:2409.19606v3 原文逐项核查：Eq. 1–7、10–16、公式 2 更新式与式 14 逐字比对；五个 Stage 的 aligned 块逐行验可乘性与收缩/规约轴（$[1,\bcancel{n}]\times[\bcancel{n},d]$、$[n,\bcancel{d}]\times[\bcancel{d},1]$ 转置、外积写回 $[n,\bcancel{1}]\times[\bcancel{1},d]$、末端行求和）；初始化等价 Pre-Norm 论证、缩放因子 0.01（Algorithm 2）与输出 std 乘 $\sqrt{n}$（§4 Implementation）归因核验；Tables 1–11、7–9 数字全表核对（DHC×4 2.781/2.514/63.8、7B 2.559/71.0、OLMoE ARC-C 41.8→47.8、参数 +0.03349%、FLOPs 2.3536→2.3583 即 +0.200%、显存 41.11→51.86 GB 即 +26.1%、DiT FID 2.36→2.18、ViT-Large 79.94）；1.8×（§1、Fig. 1）、WC/B 冻结差 +0.021/+0.017（Table 3 第 4/6 行）、§4.5 可视化（Λ 形、嵌入除末层、PTB layer 11/12、two-hop、HC×1 废层）与边界（无 depth reduction、仅视觉附录、无 scaling law）均与原文一致。修 2 处：Stage 5 的 $\mathbf{h}^L/\mathbf{H}^L$ 层指标上标与全页「上标=流、下标=层」记号冲突，改回 Algorithm 1 的下标 $\mathbf{h}_L/\mathbf{H}_{L,i,:}$；[[source-mhc-manifold-constrained-hyper-connections]] 本次改 confidence 后 last_updated 未随更新，补为 2026-10-27。Table 1 与 Table 2/3 的 V3 loss 2.514/2.515 并列保留，未替论文择一。
更新的页面：[[hyper-connections]], [[source-mhc-manifold-constrained-hyper-connections]]
复跑 scripts/lint.py：severe 133、warn 47（与修前持平，均为全库既有项）、info 1154→1153，本次页面无 severe/warn 条目
## [2026-10-27] maintenance | mHC 优化推导：对照 arXiv:2512.24880v2 逐条核验补强
原文 19 页 PDF 归档 raw/mhc-2512-24880.pdf，式 (1)–(9)、(14)–(20)、三条性质与实验数字逐条回打原文。确认论文无定理/证明环境：三条性质是 §4.1 论列，谱范数 $\leq 1$ 与乘法封闭补证明骨架，「混合单调、稳健融合」标注作者论断；Sinkhorn 收敛论文未给前提（正矩阵前提标注经典结果推断）。修 2 处事实偏差：$H^{post}$ 约束是 $2\sigma$ 非 Sigmoid（式 8，DeepSeek-V4 段「因子 2 未对照」同步闭环）；mHC 系数公式相对 HC 去 tanh（式 5 vs 7）。数字落位：3 系数核 + 2 应用核、应用核 I/O 读 $(3n+1)C\to(n+1)C$ 写 $3nC\to nC$（§4.3.1）、$L_r^*=\sqrt{nL/(n+2)}$ 由式 (20) 目标求驻点、6.7%（§1/§4.3）、0.021（Fig. 5a）、3000→1.6（Fig. 3b/Fig. 7b）、Table 4 八项含指标与 shot 数（MATH 上 mHC 26.0 低于 HC 26.4，如实并列）、Table 1 消融 −0.022/−0.025/−0.027、Table 5 超参（27B：30 层、262B tokens、$t_{max}=20$）。
更新的页面：[[manifold-constrained-hyper-connections]]（新增「恒等映射恢复的推导骨架」「Sinkhorn 迭代的收敛前提」两节）, [[source-mhc-manifold-constrained-hyper-connections]]（σ/2σ 修正，confidence high→medium）, [[birkhoff-polytope]]（confidence high→medium，补推导链接）, [[sinkhorn-algorithm]]（补论文未给前提与 $t_{max}=20$）, [[identity-mapping-property]]（补 3000→1.6 实测锚点）
推导报告：[[ingest-reports/2026-10-27-mhc-derivation|推导报告]]
数值备注：Fig. 2/3/5–7 图内数值文本层不可读，取正文陈述；式 (4) 乘积上下标 PDF 文本层乱码，按语义重排并注明；本轮未跑 lint、未 commit（任务约束）。
## [2026-10-27] ingest | Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer（arXiv:1701.06538, ICLR 2017）

问题：条件计算理论上让容量与计算解耦，此前无大规模实证；机制：$n$ 个单隐层 FFN expert + noisy top-k 门控（$G(x)=\operatorname{Softmax}(\operatorname{KeepTopK}(H(x),k))$，$H$ 加 Softplus 幅值高斯噪声），CV² importance/load 双软约束（load 经噪声 CDF $\Phi$ 把离散计数松弛成可微负载），标准层同步数据并行 + expert 单副本模型并行把 expert batch 从 $kb/n$ 恢复到 $kbP/n$；证据：1B word 等算力 4096 expert ppl 降 24%（Table 7），137B 参数 65536 expert 在 100B word 上 28.9 对基线 47.0（−39%，Table 8），WMT'14 En→Fr/En→De 40.56/26.03 BLEU 对无 RL GNMT +1.34/+1.12（Table 2/3），多语 11/12 语言对胜 GNMT-Multi（Table 5）；均衡损失消融（Table 6）显示任一损失即可恢复质量，131072 expert 退化（29.2、0.30 TFLOPS/GPU）。
创建的页面：[[sparse-gated-moe-layer]], [[source-shazeer-2017-sparse-moe]]
更新的页面：[[mixture-of-experts]]（末尾加谱系句指向新页，source_count 16→17）, [[index]]（Sources/Techniques 各 1 条）
ingest 报告：[[ingest-reports/2026-10-27-sparse-gated-moe|WHY 报告]]
数值备注：任务提示所称「k=1/2/4 消融、噪声开关消融」与「train speedup 列」论文中不存在——唯一消融是 Table 6（$w_{\text{importance}}$/$w_{\text{load}}$ 六组合）；训练开销以 training time 与 TFLOPS/GPU 列呈现。Table 5 GNMT-Multi 硬件栏 PDF 原文即「96 k20s」（疑为 k80 排印误），页面只写 96 GPU。附录 C.2 称低 18%，按 Table 1 的 28.0/34.7 实算 19.3%，页面照录论文口径。§3.1 单设备 expert batch 处 pdftotext 读作「kb/n b」，多设备处 kbd/n 且自洽于 factor of d，取 $kb/n$ 与 $kbP/n$。
## [2026-10-27] lint | Shazeer 2017 ingest 页独立核查（就地修 4 处）
对照 raw 逐符号核查式 (1)–(14)、5 个 Stage 维度块可乘性与 $\bcancel$/规约轴、Table 1–9 抽样数字与附录 C.2 的 18% 口径，公式与数字零错。修 4 处归因与结构：technique 页「首个在工业规模上兑现条件计算收益」改为论文自述口径（首次兑现 + 容量提升超 1000 倍，§1.1）；「factor of $d$ improvement」由通信内容子句移回 expert batch 主张、通信内容句移入 §3.2 句；source 页 CV² 改 $CV^2$；「局限」列表区分论文自述与页内观察。
更新的页面：[[sparse-gated-moe-layer]], [[source-shazeer-2017-sparse-moe]]
复跑 scripts/lint.py：severe 135、warn 47、info 1154，本次页面零条目（无新增 severe）
## [2026-10-27] ingest | GShard: Scaling Giant Models with Conditional Computation and Automatic Sharding (arXiv:2006.16668, ICLR 2021)

问题：Transformer 缩到数千亿参数时 dense 计算超线性、巨型计算图编译不可行。机制：每隔一层放 position-wise MoE，top-2 gating（第一 expert 确定性、第二 expert 以 $2g_2$ 概率随机派发）+ 组级辅助均衡损失 $\ell_{\mathrm{aux}}=\frac{1}{E}\sum_e (c_e/S)m_e$ + 组容量 $2N/(GE)$ 溢出直通；系统侧 replicate/split/shard 注解 + SPMD 编译器自动分片，dispatch/combine 走 $O(\sqrt{D})$ AllToAll。证据：600B MoE(2048E,36L) 2048 TPU v3 四天训 1T token，X→英语平均 BLEU 44.3 / +13.5，22.4 core years 对 dense T(96L) 约 235.5；experts 128→512 +3.3 BLEU、512→2048 仅 +1.3，容量瓶颈在 128–512 之间；16× 设备执行时间仅 1.7×。边界：60L/bfloat16/1T 数值不稳定未收录、$C\geq 1$ 缩放极限、溢出率全文无数值、辅助损失权重与 gating 变体无消融。
创建的页面：[[gshard]], [[source-lepikhin-2020-gshard]]
更新的页面：[[mixture-of-experts]]（新增「稀疏 MoE 的大规模化起点（GShard）」一节，source_count 16→17）, [[index]]（Sources 1 条 + Techniques 1 条）
ingest 报告：[[ingest-reports/2026-10-27-gshard|WHY 报告]]
数值备注：Table 1 行 (1)(2) experts 总数印刷 36684/12228 与按每两层一 MoE 层的推算 36864/12288 疑为数字换位；§4.4 正文 "MoE(36E, 128L)" 应为 MoE(128E, 36L)（37B 吻合）；随机路由概率正文 "∝ g2" 与伪代码注释 "∝ 2·g2" 两处口径并存；全文无溢出率/capacity factor 数值；§6 引 Shazeer 2017 为 69B（与常见 137B 口径不一致，照录不采信）。
## [2026-10-27] lint | GShard ingest 独立复核（2 新建 + 1 新节 + 1 报告）
对照 arXiv:2006.16668 原文逐项核查通过：Algorithm 1 两循环与计数器语义、Algorithm 2 五条 einsum 逐字、式 (1)–(3) 与 $\ell_{\mathrm{aux}}$、随机路由 "∝ $g_2$"/"∝ 2·$g_2$" 两口径照录无误、Figure 6 内嵌表、Table 2（321/66/82/995）、Table 3、消融 +2–3/+3.3/+1.3、系统 1.7×/9×/3.75×/28%+34%/16%→36%、A.2 超参与 Table 1 印刷疑误备注；Table 2 "1/2–1/3" 系原文 "2 to 3 times fewer tokens" 忠实转写不改。修 4 处（gshard.md）：Stage 3 收缩轴标注（contraction 维是 $S$ 而非 $E,C,M$）、"<10%" 归因限定为 ArgMax/Cumsum 等门控通用算子（dispatch/combine einsum 为 $O(GC)=O(1)$ 另述）、训练样本补「聚焦 X→En 后约 13B」、§1.1 障碍补齐第四条（分区手工实现负担重）。复跑 scripts/lint.py：severe 132、warn 47、info 1150 与修前持平，本次页面无 severe/warn。
更新的页面：[[gshard]]
lint 报告：lint-reports/2026-10-27.md
## [2026-10-27] ingest | Mixtral of Experts（arXiv:2401.04088v1, Mistral AI）

问题：dense Transformer 容量与每 token 计算同步膨胀；机制：Mistral 7B 架构下每层 FFN 换成 8 个 SwiGLU 专家，router $G(x)=\operatorname{Softmax}(\operatorname{Top2}(xW_g))$ 每 token 选 2 专家加性合并，47B 总参/13B 激活、32k 上下文，论文未提及辅助负载均衡损失，路由均衡是 §5 观测到的近 $1/8$ 均匀结果；证据：同一管线重跑多数基准持平或超 Llama 2 70B（MMLU 70.6 vs 69.9、MATH 28.4 vs 13.8、GSM8K 74.4 vs 69.6，Table 2），MT-Bench 8.30 对 GPT-3.5 8.32（Table 3），法德西意三项基准全超（Table 4），passkey 检索 100% 且 proof-pile 困惑度随上下文单调下降（Figure 4）；路由按句法而非主题分工，连续 token 同专家率第 15 层达 61.6%–67.0%（Table 5）。边界：内存按 47B 总参计、路由开销适合 batched 负载、训练数据与硬件未披露。
创建的页面：[[mixtral-of-experts]], [[source-mistral-2024-mixtral]]
更新的页面：[[mixture-of-experts]]（谱系源头节加一行指向新页，source_count 17→18）, [[index]]（Sources/Techniques 各 1 条）
ingest 报告：[[ingest-reports/2026-10-27-mixtral|WHY 报告]]
数值备注：arXiv v1 附录无独立编号的 A/B/C 节（仅 Figure 9/10）；§3.3 偏差表题注为 Figure 5 而正文称 Table 5；§3 正文 "47B tokens" 为参数之排印误；BOLD religious_ideology 组（0.144 vs 0.188）是「情感更积极」概括的表内例外。
## [2026-10-27] lint | Mixtral ingest 页独立核查（就地修 7 处）

对照 raw 逐符号核查 §2.1 的 $y=\sum_{i=0}^{n-1}G(x)_iE_i(x)$ 与 $G(x)=\operatorname{Softmax}(\operatorname{TopK}(x\cdot W_g))$（TopK 置 $-\infty$）、4 个 Stage 维度块、Table 1–5 与 Figure 4–10 抽样数字，公式与数字零错。修 7 处：句法路由一句按原意改为「跨多 token 的词其各 token 同专家」（原文指词内多 token 同专家，非 self 与 Question 两词同专家）；Table 2/3 差异句补 [INFERENCE] 并注明论文未解释；辅助均衡损失表述 4 处（technique 页、source 页、谱系行、index 摘要）统一为「论文未提及」；source 页「独特贡献」改为「§5 显示」。
更新的页面：[[mixtral-of-experts]], [[source-mistral-2024-mixtral]], [[mixture-of-experts]], [[index]]
复跑 scripts/lint.py：severe 132、warn 47、info 1150，与 HEAD 基线集合完全相同（页数 1379→1381），本次页面零条目。
## [2026-10-27] ingest | DeepSeekMoE: Towards Ultimate Expert Specialization in Mixture-of-Experts Language Models（arXiv:2401.06066v1）

问题：GShard 式 top-$K$ 稀疏 MoE 的专家数少（8 或 16），单个专家被迫装杂糅知识，不同专家又重复学公共知识，专家特化受限。机制：细粒度分割把每个 FFN 专家沿中间维切 $m$ 份、总专家 $mN$、激活 $mK$（参数与算力同 top-$K$ 持平，$N=16,K=2,m=4$ 时激活组合数 $120\to4{,}426{,}165{,}368$），共享专家隔离抽出 $K_s$ 个恒激活、无门控权重的专家并把路由激活数降为 $mK-K_s$；门控为对专家质心的 softmax + top-$k$（无噪声、无 bias），负载均衡用 expert-level $f_iP_i$ 与 device-level $f_i'P_i'$，2B/16B 不丢 token。证据：2B/100B token 在总参、激活、4.3T FLOPs/2K token 对齐下 Pile loss 1.808 对 GShard 1.867，并与专家参数 1.5 倍的 GShard×1.5（2.83B、5.8T）同为 1.808（表 1、表 2）；16B（16.4B/2.8B）以 40.5% 计算量对 DeepSeek 7B（Pile BPB 0.74 对 0.75）、39.6% 对 LLaMA2 7B（HumanEval 26.8 对 14.6，表 3、表 4）；145B 仅训 245B token，Pile loss 1.876 对 GShard 137B 1.961、DeepSeek 67B 1.905，28.5% 计算量（表 6）。边界：选择题任务弱（MMLU 45.0 对 48.2，论文归因 attention 参数仅 0.5B），门控变体与 balance factor 无消融，145B 属初步结果。
创建的页面：[[deepseekmoe]], [[source-dai-2024-deepseekmoe]]
更新的页面：[[source-deepseek-v2-2405-04434]]（加一句指向新页，不展开）, [[gshard]]（谱系句补后继，source_count 1→2）, [[mixture-of-experts]]（GShard 节末补一段指针，source_count 17→18）, [[index]]（Sources/Techniques 各 1 条）
ingest 报告：[[ingest-reports/2026-10-27-deepseekmoe|WHY 报告]]
数值备注：图 3–6 的柱值、坐标刻度与部分图例数字在 PDF 文本层因字体编码偏移不可读，只取正文结论句；图 4 的屏蔽比例、图 5 的曲线数值正文未给；附录 B 实为「与更大模型对比」（表 8–10），不含专家分布图，冗余分析在 §4.5 与图 4–6；表 3 表注 40.5% 与正文「about 40%」并存，照录。
## [2026-10-27] lint | DeepSeekMoE ingest 独立复核（2 新建 + 3 指针 + 1 报告）

对照 raw/deepseekmoe-2401-06066.pdf 逐项核查式 (5)–(17)、5 个 Stage 维度块可乘性与规约轴、表 1–6/8–10 抽样数字、图 3–6 与 §4.5 结论句、附录表 10，公式与主要数字无误。修 15 处（11 处在 [[deepseekmoe]]，其余 4 处在既有页与 WHY 报告）：[[deepseekmoe]] 的 Stage 1 删去原文未限定的 softmax 求和范围断言、均衡损失「另加设备层」改为「逐专家计算 + 另加设备层」、表 1「11 项均为最高」改为「均最优（Pile loss 最低）」、Shazeer 行「合计激活 4」改为「随实验设定，多语 k=2」、机制表出处补 §4.1.3/§5.1.2、选择题弱点限定为对 DeepSeek 7B、2.5× 推理速度补「算子优化」前提、两处「全量 softmax」改为「softmax 原值/打分」、CV² 转 LaTeX、修错字；[[gshard]] 谱系句「组级均衡损失」改为「辅助负载均衡损失」；[[source-dai-2024-deepseekmoe]] 选择题对照点名 DeepSeek 7B；WHY 报告修正引句与一处虚标的反向链接。
复跑 scripts/lint.py：severe 132 / warn 48 / info 1150，与修复前一致。既有未修：[[mixture-of-experts]] source_count=18 而正文与脚注各 19 个（HEAD 即 17 对 18），属既有账差。
## [2026-10-27] ingest | Auxiliary-Loss-Free Load Balancing Strategy for Mixture-of-Experts（arXiv:2408.15664, 2024-08 preprint）

问题：MoE 的辅助负载均衡损失在「压住路由塌缩」与「不干扰语言建模梯度」之间没有好折中。机制：每个 routed expert 一个标量 bias $b_i$，只加在 top-$K$ 选择前的打分上，输出加权仍用未加 bias 的 $s_{i,t}$（式 3）；每步训练后按 $b_i\leftarrow b_i+u\,\mathrm{sign}(\bar c_i-c_i)$ 更新，只用上一 batch 的负载（避免未来 token 泄漏），$u$ 固定 0.001、无调度。证据：DeepSeekMoE 骨干、sigmoid 门控，1B/100B 与 3B/200B token；表 2 困惑度 9.50/7.92 对辅助损失基线 9.56/7.97，MaxVio 0.04/0.04 对 0.72/0.52；表 3、4 支持 sign 加性而非线性/乘性；附录 C 的 softmax 门控只剩均衡收益（9.599 对 9.604、0.027 对 0.937）；§5.1 论证 computation batch 增大时本方法持续改善、基线走平。边界：无下游 benchmark、无 bias 与辅助损失组合实验、bias 只在 1B 调参。
创建的页面：[[auxiliary-loss-free-load-balancing]], [[source-wang-2024-aux-free]]
更新的页面：[[index]]（Sources 1 条 + Techniques 1 条）
ingest 报告：[[ingest-reports/2026-10-27-auxfree|WHY 报告]]
数值备注：§6 结论把 3B 的 token 数写成 300B，与 §4.1、摘要、附录 B 的 200B 冲突，页面并列报告；Algorithm 1 的 $e_i$ 在 PDF 文本层为 $c_i-c_i$，按图像核对为 $\bar c_i-c_i$。
## [2026-10-27] lint | auxfree ingest 独立核查（就地修 10 处）

对照 arXiv:2408.15664 核式 (1)–(7)、Algorithm 1、五个 Stage 维度块、Table 2/3/4/6 与 Figure 2/4；§6 的 300B 与 §4.1、摘要、附录 B 的 200B 冲突，以及 Algorithm 1 的 $\bar c_i-c_i$ 图像口径均留痕。修 10 处：Stage 3 删去「sigmoid 下 K 个权重之和小于 1」、梯度论证限定在选中集合不变的分段、MaxVio 记法补 $\overline{\mathrm{Load}_i}$、泄漏界方向「最多」→「至少」、shuffle 改为「打乱后再切 chunk」、表 4 均衡表述、困惑度方向、softmax 对比归因；source 摘要删去图 2 的 1B 归因；log 数值备注精简。
更新的页面：[[auxiliary-loss-free-load-balancing]], [[source-wang-2024-aux-free]]
复跑 scripts/lint.py：severe 132、warn 48、info 1150，本次页面零条目
## [2026-10-27] ingest | DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compression（arXiv:2609.19969, 2026-09）

问题：长上下文 agent 负载让 prefill 计算与 KV 存储/搬运成为主要成本。机制：CED 把 40 层切成 20+20，解码器全局 KV 由编码器末层 $H^{L/2}$ 经逐层权重投影（式 1），SWA 仍逐层自算、只重放最后 $n_{win}=128$ 个 token，prefill 复杂度 $O(NL)\to O(NL/2+n_{win}L/2)$；CSA2 用 Full/Reindex/Reuse 三模式跨层共享主 KV 与 indexer K、复用 Top-$k$ 下标，压缩器去掉 CSA 的跨块重叠与绝对位置偏置、indexer K 改由主 KV 投影，解码器首个 Full 层建 $2{,}048\times8=16{,}384$ 位置候选池，主 KV 转 FP4（E2M1 + 每 16 通道 1 个 E4M3 scale）。证据：全局 KV 890 bytes/token（V4-Flash 的 $1/4$、V1 的 $1/437$），持久化 KV 为 V4-Flash 的 $1/8$，4K→1M decode FLOPs 只增 $1/4$，prefill/decode 每 token 激活 8B/16B；Base（Table 1）MMLU-Pro 74.1 对 V4-Pro 73.5，LongBench-V2 45.2 对 51.5；后训练（Table 3）Codeforces 3471、DeepSWE v1.1 74.2、Terminal-Bench 2.1 90.6。边界：CED 与 CSA2 都没有与 V4 的同台消融，退化只写「negligible」无数字，FP4 主 KV 的 QAT 只在 post-training 做。
创建的页面：[[source-deepseek-v4-1-2609-19969]], [[csa2]], [[ced]]
更新的页面：[[compressed-sparse-attention]]（谱系段加 CSA2 后继，source_count 5→6）, [[heavily-compressed-attention]]（V4.1 取消 HCA 支路，source_count 2→3）, [[deepseek-v4-hybrid-attention]]（加纯 CSA2 + CED 替代句，source_count 1→2）, [[manifold-constrained-hyper-connections]]（Single-Pass mHC 与 Mega-mHC 访存，source_count 2→3）, [[index]]（Sources 1 条 + Techniques 2 条）
ingest 报告：[[ingest-reports/2026-10-27-v4-1-flash|WHY 报告]]
数值备注：§2.3 未给 CSA2 的压缩器公式（只给与 CSA 的差异），Stage 1–2 按 CSA 式 (11)(12) 去重叠的同形写法补并标 [INFERENCE]；§3.2.2「2$L$ 个解码器层」与解码器 $L/2$ 层冲突，按 $L/2$ 理解；CED 式 (1) 的逐层 $W_l^{KV}$ 与 §2.3.1「只有 Full 层物化全局 KV」并置，按后者理解才与 890 bytes/token 自洽（反算差约 1%）。
## [2026-10-27] lint | V4.1-Flash ingest 独立核查（就地修 14 处）

对照 arXiv:2609.19969 核 §1、§2.2–2.3.2、§2.4.4、§3.2、§4.2.1、§6、Table 1/3 与 csa2/ced 的 aligned 块：Stage 9 分组输入应为 $4096$（$64/8\times512$）而非 2048；Reindex 只复用 Full 层的主 KV；CSA 侧无「未压缩」形态，HCA 不能记成未压缩；HSI 块大小与 top-$512$ 的关系是 $4{,}096<16{,}384$；层配比与 Figure 1b 口径收窄；反算差约 1.1%，不写「≤1%」；式(1) 注释限于全局 KV。两处后继指针补 §1。
更新的页面：[[csa2]], [[ced]], [[deepseek-v4-hybrid-attention]], [[heavily-compressed-attention]], [[log]]；ingest 报告同步容差
复跑 scripts/lint.py：severe 132、warn 47、info 1147，本次页面零条目
## [2026-10-27] ingest | Scaling Latent Reasoning via Looped Language Models（Ouro, arXiv:2510.25741v6）

问题：CoT 把推理推到后训练与生成 token，循环深度想在预训练阶段用隐状态迭代提供第三条扩展轴。机制：同一组 24/48 层 Transformer 栈循环 4 轮，每轮接 LM head 与退出门，损失按退出分布加权各步 NLL 并加均匀先验熵正则（$\beta$ 0.1→0.05），Stage II 冻结 LM 用损失下降量训门，推理按 CDF 的 $q$ 分位早停；7.7T token 下 1.4B/2.6B 报告对齐 4B/8B dense（BBH 71.02/80.46、MATH500 82.40/90.85，Table 7–8），但同参数小规模对照标准 Transformer 仍高 0.015–0.039（Table 18）。边界：只在 $T=4$ 训练、外推退化，RLVR 未超过 SFT，prefill 不能共享 KV。
创建的页面：[[ouro]], [[source-seed-2025-ouro]]
更新的页面：[[index]]（Sources/Techniques 各 1 条）, [[recurrent-depth]]（谱系段加 Ouro 指针，source_count 3→4）, [[universal-transformer]]（谱系段加 Ouro 指针，source_count 1→2）, [[latent-reasoning]]（机制证据加 Ouro 一段，source_count 2→3）, [[source-tosea-looped-transformer]]（谱系表加一手源指针）
ingest 报告：[[ingest-reports/2026-10-27-ouro|WHY 报告]]
数值备注：任务书假设的「MTP/中间监督插入」在论文中不存在，中间监督是每轮 LM head + 退出门；预训练是四段数据加门的 Stage I/II 两段；摘要「up to 12B」与 §5.1「4B/8B」、结论「4B/8B」口径不一；Table 18 的规模（170M/340M/680M/1.3B）与 §D.1 的五档（53M–1.36B）不一致，论文未解释；Figure 2 雷达图标签在 PDF 文本层拆散、数值与 Table 9 一致，页面统一取 Table 9；Figure 6 右表为图内嵌表、无表号；Figure 8 基座安全只有曲线无数值表；scaling law 只给函数形式与 $R^2$，未给拟合系数。
## [2026-10-27] lint | Ouro ingest 独立核查（就地修 6 处）

对照 arXiv:2510.25741v6 核式 (1)–(6)、Stage 1–7 维度链、Table 7–15/18、Figure 8–9 与 §D–E 的 scaling law，公式与抽样数字无错；修 6 处：Theorem 1 对照表的 Universal Transformer 步数由 $\log^2$ 改为原文 $\log$、Stage 7 的「低阶项」补 $M\gg d$ 条件、Table 18 的 170M–1.3B 标签与 §D.1 五档并列、§5.4.1 的 67.35 与 Table 10 的 67.45 并存标注，以及 WHY 报告与 log 里 Figure 2「数值不可读」的误述。
更新的页面：[[ouro]]
lint 报告：lint-reports/2026-10-27.md
复跑 scripts/lint.py：severe 132、warn 47、info 1147，本次页面零条目（无新增 severe）。
## [2026-10-27] ingest | You Only Cache Once: Decoder-Decoder Architectures for Language Models

Sun et al.（MSR + 清华，arXiv:2405.05254v2 通读；PDF raw/yoco-2405-05254.pdf）。问题：KV cache 的层数×长度乘积与平方 prefill 把长上下文推理变成 memory-bound（65B+GQA+8bit 在 512K 占约 86 GB）。机制：decoder-decoder——前 $L/2$ 层 self-decoder 用常数 cache 的高效自注意力（gated retention，含并行/循环/块循环三等价表示；或滑窗 1024）编码唯一一份全局 KV cache $\hat K,\hat V$，后 $L/2$ 层 cross-decoder 以标准 cross-attention（GQA 兼容）只读不写，cache 记账 $O(LND)$→$O((N+L)D)$、prefill 可提前退出且注意力项降到 $O(LND)$。证据：YOCO-3B 1T/1.6T token 对照 StableLM 系 Eval Harness 平均 0.634/0.636、1M 版 0.645；160M–13B scaling 曲线 gRet 版最优（160M PPL 3.530 对 Transformer 3.564、Mamba 3.645）；1M NIAH 近满分、128K 多针 0.98/0.98/0.84/0.56；部署 512K prefill 180 s→6 s 内（1M 71.82×）、吞吐 512K 9.56×（4.5→43.1 token/s）、65B KV cache 约省 80×。边界：once 仅指全局 cache（self 侧常数窗口/状态除外），全局记忆固定为 $X^{L/2}$ 的一次投影、cross 层只读；质量证据止于 3B（1.6T token）与 160M–13B（各 10B token），无 SFT/对话评测。
创建的页面：[[source-sun-2024-yoco]], [[yoco-architecture]]
更新的页面：[[multi-query-attention]], [[multi-head-latent-attention]], [[compressed-sparse-attention]], [[native-sparse-attention]], [[paged-attention]], [[kv-cache-compression]], [[index]]
ingest 报告：[[ingest-reports/2026-10-27-yoco|WHY 报告]]
数值备注：§2.3 的 $O(N+CL)$ 与 Table 1 的 $O((N+L)D)$ 两口径并列照录（每层常数按 $C$ 还是 $D$ 量级记）；Figure 7a/8 的中间档倍数为图内标注，长度与规模的对应依赖版面顺序。任务提示所称「优化器可扩展性对照」与「先训 self-decoder 再加 cross-decoder 的层次化训练」均不在论文中：§4.2 是 160M–13B 模型规模损失曲线（同一 AdamW），训练为端到端联合，论文中的分阶段仅指 64K→256K→1M 长度课程（Table 7）。
## [2026-10-27] lint | YOCO ingest 独立核查（2 新页 + 6 页指针）

对照 arXiv:2405.05254v2 复核 [[yoco-architecture]] 的 Stage 1–6 维度链、式(2)–(6)、Table 1/3/4/8 与 §4.4 全部数字，以及六个既有页的指针句。修复 6 处：source_count 1→3（正文 3 个脚注）、gRet 循环式与块循环式的 $K^{\top}$ 缺失、全局 cache 行宽由 $d_{model}$ 改为 $d_{kv}=n_{kv}d_h$（与 2048 元素/token 记账一致）、ZeroSCROLLS 对照集由「Mamba/H3/RetNet」更正为 Figure 12 的 Mamba/Sparse Transformer/Hybrid H3、[[kv-cache-compression]] 新段补 [^src-sun-2024-yoco] 与脚注（source_count 8→9）、[[source-sun-2024-yoco]] 质量证据范围补齐 160M–13B。log 的 ingest 条目同步精简并更正 0.634/0.636 与 token 数口径。复跑 lint：相关 severe/warn/info 均为 0。
更新的页面：[[yoco-architecture]], [[source-sun-2024-yoco]], [[kv-cache-compression]]
## [2026-10-28] ingest | On Expressive Power of Looped Transformers: Theoretical Analysis and Enhancement via Timestep Encoding

Xu & Sato（东京大学，ICML 2025, PMLR 267）给单层 looped Transformer 建立逼近率：目标为 $[0,1]^{d\times N}$ 上连续且置换等变的序列到序列函数，误差以 $\delta=((r-N)/2)^{-1/((N+1)d+1)}$ 随循环次数 $r$ 收缩、参数量固定 $O(d)$；界里比标准 Transformer 多出 token 连续性与 contextual 连续性两个 modulus，论文归因于 weight-tied FF（同一 FF 迭代 $K-1$ 次不能逐 step 调步长，Lemma 4.1），无限精度下取 $r\to\infty$ 得通用逼近，bit complexity $O(\delta^{-(N+1)d})$。修法 TMLT：正弦 timestep 编码经共享 MLP 生成 $\alpha_1,\alpha_2,\gamma_1,\gamma_2$ 四个缩放向量，调制 time-dependent RMSNorm 增益与两个子层输出，Theorem 4.2 把逐点记忆误差从 $\le\varepsilon_i$ 压到 $=0$。证据是小模型（4 头、256 维）序列任务：ED(60) $r=100$ 47.7→88.3，LCS(60) 96.9→97.1，Sudoku $r=16$ 反降 62.0 vs 65.6；ICL 测试 MSE 1.4e-02→1.7e-03、WikiText-103 test PPL 20.6→19.6（Table 2–4，无标准差）。边界：单层、固定长度、$r>N$、排除 LayerNorm，多层与变长输入自述 open question。
创建的页面：[[source-xu-2025-looped-transformers-timestep-encoding]], [[looped-transformer-approximation-rate]], [[timestep-modulated-looped-transformer]]
更新的页面：[[recurrent-depth]]（新增「表达力：逼近率与 timestep 调制」一节并区分 Huginn 的 step-embedding 结论，source_count 4→5）, [[universal-transformer]]（谱系段补理论侧定位，source_count 2→3）, [[index]]（Sources/Concepts/Techniques 各 1 条）
ingest 报告：[[ingest-reports/2026-10-28-xu-2025-looped-transformers-timestep-encoding|WHY 报告]]
数值备注：Theorem 3.6 的 $(Nd)^{1/p}$ 在 PDF 中无可见括号，按式 10/13 推回作用范围；式 16 字面形式与式 15 方向不一致，只引式 17；$W_5\in\mathbb{R}^{4d\times d}$ 与 $b_5\in\mathbb{R}^{d}$ 维度不自洽；附录 C.1.3 batch 64 与 C.3 batch 48 冲突；Step 3 loop 数有 $K-1$ 与 $2\delta^{-(N+1)d}-1$ 两口径；Table 2–4 无标准差与种子数。

## [2026-11-02] ingest | VETime: Vision Enhanced Zero-Shot Time Series Anomaly Detection
针对 1D 数值模型因滑动窗口感受野局限难以捕捉长程上下文异常、2D 视觉与 VLM 模型因非可逆映射或粗粒度窗口破坏时间索引且推理昂贵的两难困境，VETime 提出通过可追溯图像转换（TIC，季-趋分解映射 RGB + 周期自适应折叠）与补丁级时序对齐（PTA，逆折叠插值池化 + 位置编码恢复时间顺序）建立可逆共享时间轴，后端结合双向交叉注意力后的异常窗口对比学习（AWCL，短点异常窗内对比、长上下文异常窗间池化对比）与任务自适应多模态融合（TMF，动态门控路由时序/视觉/异常专家 + 序列重构辅助任务 + 利用率负熵正则项 $L_e$），在仅基于 0.5B 数学方程合成数据预训练的严格零样本协议下，于 TSB-AD 26 个数据集（11 单变量、15 多变量）评测中 104 项指标取得 58 项第一，单变量平均排名 2.05、多变量平均排名 1.58（显著优于 TimeRCD、Chronos、DADA 等 1D 零样本模型及全样本监督基线），较视觉大模型基线 VLM4TS 实现约 100 倍推理加速（单序列耗时 0.02–0.04s vs 1.72–9.27s）；但在非周期信号（MGAB 确定性混沌、Stock 随机游走）上强制折叠引发伪模式噪声，在周期性尖峰异常（Power）上周期折叠将尖峰误编码为背景纹理导致路由受骗与负迁移（VUS-PR 21.48% 降至 11.54%），且固定 $224 \times 224$ 画布在序列长 5000 下单点单像素物理上限约 10 个变量，存在像素混叠瓶颈。
创建的页面：[[source-2602-16681-vetime]], [[vetime]], [[traceable-image-conversion]], [[patch-level-temporal-alignment]], [[anomaly-window-contrastive-learning]], [[task-adaptive-multimodal-fusion]]
更新的页面：[[multimodal-time-series-anomaly-detection]]（补充视觉-时序双模态密集对齐路线与预测型模型任务错位对照，source_count 1→2）, [[timesnet]]（补充 TIC 作为周期 2D 折叠在零样本异常检测中的延伸演进对照，source_count 5→6）, [[periodicity-modeling-in-time-series]]（周期分解谱系增补 VETime 自适应周期折叠机制与失效边界，source_count 19→20）, [[channel-independence]]（补充多变量 CI 独立分解、实例 Gamma 校正、GCD 周期及画布容量极限，source_count 17→18）, [[time-vlm]]（引言任务边界补充预测型多模态模型在逐点异常定位中的任务错位评述，source_count 3→4）, [[aurora]]（对比章节补充生成式预测基础模型与密集异常定位在任务导向与对齐粒度上的差异，source_count 4→5）, [[mae]]（补充视觉骨干消融实验中 MAE-Base vs CLIP-Base vs CNN 的表征特性实证，source_count 2→3）
ingest 报告：[[ingest-reports/2026-11-02-2602-16681-vetime|WHY 报告]]
数值备注：Table 2 报告 MSL 单序列耗时为 0.02s，附录 Table 11 详细运行时间表中 MSL 报告为 74.11 ms（约 0.07s），正文并列记录（0.02 s / 74.11 ms）；单变量全样本对比（Table 7）平均排名 2.02（基线池 6 个）与单变量零样本对比（Table 1）平均排名 2.05（基线池 8 个）为不同基线池口径，分别归因记录；附录 Table 17 模块消融显示 Power 数据集引入路由（V4）较时序分支（V3）出现异常回落（VUS-PR 21.48% 降至 11.54%），正文如实记录周期折叠引发的负迁移失效；附录 C.3 单点单像素容量上限约 10 变量为论文自述物理推断；pdftotext 文本层提取完整，无负号丢失或表格截断。

## [2026-11-07] ingest | UniST: A Prompt-Empowered Universal Model for Urban Spatio-Temporal Prediction (KDD 2024)
单一网格模型用 21 数据集（14 城 6 域）掩码重建预训练 + 双 memory pool（512 条）知识 prompt 做 one-for-all 预测：短期 7/7 最优（Crowd 3.00 vs PromptST 3.52，×10³）、zero-shot Crowd 14.665 超 1% 基线，但完整基准 4 数据集（TrafficBJ/WH、BikeNYC-2、TDrive）输基线；同日修订删考据与免责，超参与损失按 arXiv 附录 Algorithm 1/2 与官方代码补齐（patch (2,2,2)、掩码率 0.5、预测即 temporal 掩码重建）。
创建的页面：（无）
更新的页面：[[unist]], [[source-unist]], [[videomae]], [[unified-prompt-learning]], [[spatio-temporal-foundation-model]], [[index]]
ingest 报告：[[ingest-reports/2026-11-07-unist|WHY 报告]]
数值备注：Crowd/Cellular 数值 ×10³；Table 7 的 Best baseline 列与 Table 2 冲突（以 Table 2 为准）。

## [2026-11-07] ingest | STONE: A Spatio-temporal OOD Learning Framework Kills Both Spatial and Temporal Shifts (KDD 2024)
用 Fréchet 锚点距离嵌入（新节点免重训获表示）+ 空间/时间双语义图 + 可学习节点采样干预（原图 + 编辑图两环境）+ 对抗式方差目标，同时处理时间漂移与传感器增删；LargeST SD/GBA 36 格多数 MAE 最优（最大 −29.2%），但纯时间漂移时与 GWNet 持平、5 格落后，增益集中于新增节点，与独立 ST-OOD 评测「专用方法在自然跨年 T-OOD 上难胜常规基线」的观察一致。
创建的页面：[[source-stone]], [[stone]]
更新的页面：[[stop]]（修正机制描述）, [[spatio-temporal-ood-learning]], [[ood-generalization]], [[st-ood]], [[index]]
ingest 报告：[[ingest-reports/2026-11-07-stone|WHY 报告]]
数值备注：Table 3 CauSTG 列与 STNN 列相同疑复制错误；§5.1.3 写 3/6/9 步而表格为 3/6/12；输入窗口论文未给（代码默认 12）。

## [2026-11-09] ingest | DistDF: Time-Series Forecasting Needs Joint-Distribution Wasserstein Alignment (ICLR 2026, arXiv:2510.24574v3)
DF 用 MSE 估计条件 NLL，等价于假设未来各步条件独立；论文把偏差写成条件协方差与单位阵之差的二次型（Theorem 3.1），并指 FreDF 的 Fourier 与 Time-o1 的 PCA 只对角化边缘协方差——Traffic（$T=192$）上条件偏相关矩阵逾 50.3% 非对角元 $|\rho|>0.1$，两种变换后残余相关仍在（Fig. 1b–c）。方法改用联合分布 Wasserstein 差异 $W_p(\mathbb{P}_{x,y},\mathbb{P}_{x,\hat{y}})$：Lemma 3.3 给出期望条件差异的上界，Theorem 3.4 由 Wasserstein 正定性得零差异蕴含条件分布相等，高斯假设下取 Bures–Wasserstein 闭式并与 MSE 按 $\gamma$ 混合。Table 1 的 8 组 4-horizon 均值 MSE 全部最低，Table 2 的均值/协方差两项消融与 Table 3 的度量替换均支持分布项有效，最优 $\gamma$ 落在 $0.001\text{--}0.1$，推理零开销、训练额外开销低于 1 ms。边界：BW 在高斯假设下只匹配一阶与二阶矩；接入需联合调 $\gamma$ 与学习率 $\eta$。
创建的页面：[[distdf]]
更新的页面：[[source-distdf]], [[joint-distribution-wasserstein-alignment]], [[bures-wasserstein]], [[autocorrelation-bias]], [[fredf]], [[source-fredf]], [[frequency-enhanced-direct-forecast]], [[qdf]], [[source-qdf]], [[quadratic-form-weighted-objective]], [[heterogeneous-task-weights]], [[label-autocorrelation]], [[direct-forecast]], [[optimal-transport]], [[index]]
ingest 报告：[[ingest-reports/2026-11-09-distdf|WHY 报告]]
数值备注：无。

## [2026-11-20] ingest | CLA: Reducing Transformer Key-Value Cache Size with Cross-Layer Attention (arXiv:2405.12981v1)
MIT CSAIL + MIT-IBM 把 MQA/GQA 的 head 间共享推到层间：每 $f$ 层只有组首层计算 K/V 投影、组内其余层删除 K/V 投影复用同份激活，KV cache 份数 $L\to\lceil L/f\rceil$，与 MHA/MQA/GQA 正交可组合。1B/3B 从零训练（SlimPajama 30B/100B token）证明 MQA+CLA2 以 2× 缩减换 ppl 至多退 0.04 点（Table 3），3B 第一组以一半缓存同时低于两个基线（val 9.34 对 9.52/9.48，Table 5）；sharing factor $>2$ 与 KeepEnds/DenseFront/DenseBack 全部非均匀模式被消融否定，CLA 偏好更高学习率。边界：收益是容量而非每步带宽（共享 KV 逐层仍重读），端到端服务效率未实测，全部从零训练、无 checkpoint 转换路径，规模止于 3B。
创建的页面：[[cross-layer-attention]], [[source-2405-12981-cla]]
更新的页面：[[multi-query-attention]]（相关页面补层维共享对照，source_count 1→2）、[[grouped-query-attention]]（补 CLA 正交性与 GQA+CLA2 消融，1→2）、[[kv-cache-compression]]（层数轴补温和变体，9→10）、[[yoco-architecture]]（层数轴对照补 CLA，3→4）、[[index]]
ingest 报告：[[ingest-reports/2026-11-20-2405-12981-cla|WHY 报告]]
数值备注：§3.2.1 称 CLA3/CLA4 匹配 H32/H46-MQA 内存但 Table 1 中 CLA3=3584 介于两者之间；同节「仅 GQA2-CLA2 打赢」与 Table 1 不符（H128-GQA4-CLA2 13.48 亦优于同内存 13.52）；§3.2.2 下游「1–5 个百分点」口径下 CLA2 对同 head 维度基线七项输五项；§3.3「H64-MQA-CLA2 baseline 重训」按上下文应为 H64-MQA 基线，疑笔误。

## [2026-11-22] maintenance | 合并 4 组重复页并校正 source_count
合并 [[diffusion-models]]→[[diffusion-model]]、[[source-unca]]→[[source-unica]]、[[source-chan-diffusion-tutorial]]→[[source-chan-2025-diffusion-tutorial]]、[[stochastic-optimal-control]]→[[stochastic-optimal-control-sb]] 四组同主题重复页：副页转为 superseded 重定向，主页面补入 SDE 统一视角与广义扩散、UniCA 形式化定义与实验数字、Chan 教程章节细节、SOC 损失族与相关页面，26 处 wikilink 改指主页，消除入链分裂；另校正 8 页 frontmatter 的 source_count 与实际脚注数不符。
更新的页面：[[diffusion-model]], [[diffusion-models]], [[source-unica]], [[source-unca]], [[source-chan-2025-diffusion-tutorial]], [[source-chan-diffusion-tutorial]], [[stochastic-optimal-control-sb]], [[stochastic-optimal-control]], [[adaptive-season-learner]], [[spatial-temporal-tokenizer]], [[query-aggregate-attention]], [[motm-ridge-orchestrator]], [[multispans]], [[d3vae]], [[urbangpt]], [[contrastive-learning]], [[index]]

## [2026-11-22] maintenance | 核心机制页脱水重写（Batch 2 前 8 页）
按实验三行判词规范重写 8 个长页面：证据节整表照搬与两位小数流水删除、改为定位/归因/缺口三判词，句中源码坐标移句末，首段补人话大义；机制与数据流小节保留。mita-attention 255→161 行（旧证据大表与十条待查清单废止）、minimax-sparse-attention 203→131、ouro 276→160、vetime 235→140、agent-attention 195→132、cross-layer-attention 140→105、distdf 160→107、engram 265→179；证据节占比均从 32–44% 降到 3.7–16.2%。
更新的页面：[[mita-attention]], [[minimax-sparse-attention]], [[ouro]], [[vetime]], [[agent-attention]], [[cross-layer-attention]], [[distdf]], [[engram]]

## [2026-11-24] maintenance | 重构 MiTA Attention 为 Tier 1 标杆范例页并接入质量门禁脚本
按新版最小信息原则与可读性规范重写 [[mita-attention]]：首段改为无公式碎片的纯人话大义、剥离句中源码坐标、保留 4 阶段 `aligned` 维度流、显式标明与 [[agent-attention]] 的数学同构及与 [[native-sparse-attention]] 的同槽位对照，并将原 95 行四张实验大表与 10 条排版瑕疵清单压缩为 3 条定性实验判词（`scripts/lint.py --quality` 零告警）。
更新的页面：[[mita-attention]]

## [2026-11-24] maintenance | 重构 DistDF 为 Tier 1 时序理论/损失类标杆范例页
按最小信息原则与可读性规范重写 [[distdf]]：首段纯人话大义、剥离全部句中公式/章节坐标、将算法步骤改写为两阶段 `aligned` 损失计算流、明确与 [[fredf]] 的瓶颈接力 $\Delta$ 及与 [[qdf]] 的同槽位对照矩阵，并将占全文 48% 的 Table 1–3 与附录 Table 6–13 跑分大表压缩为 3 条定性实验判词（`scripts/lint.py --quality` 零告警）。
更新的页面：[[distdf]]


## [2026-11-24] ingest | Time-IMM: A Dataset and Benchmark for Irregular Multimodal Multivariate Time Series
Tier 2 入库（NeurIPS 2025 D&B 基准工作，无新算子或理论）。针对真实多变量时序采样不均、通道异步与文本日志并存的场景，按触发、约束、故障三类成因构建九亚类数据集，文本经大模型筛选压缩为五句摘要；IMM-TSF 在时间融合（高斯近因平均 vs 时间编码交叉注意力）与模态融合（门控循环残差相加 vs 固定权重交叉注意力相加）上实证：加文本平均降误差约 7%、强相关场景近 38%，门控循环残差相加因抑噪更优，两种时间融合及不同规模冻结编码器间无明显差异。缺口：仅测已知查询时刻预测，缺复合不规则与非预测任务，未消融原始文本与微调编码器。
创建的页面：[[source-time-imm]]
更新的页面：[[multimodal-time-series-forecasting]]（数据集节补 Time-IMM 与基准对照表并清理禁用字符，source_count 20→21）, [[multimodal-semantic-understanding]]（融合策略与过滤表补 IMM-TSF 与五句摘要，source_count 6→7）, [[constrained-text-fusion]]（谱系表补异步基准抑噪实证对齐，source_count 4→5）, [[source-time-mmd]]（局限与谱系位置补瓶颈接力 Δ，source_count 2→3）, [[index]]
ingest 报告：[[ingest-reports/2026-11-24-time-imm|WHY 报告]]

## [2026-11-24] ingest | TiRex: Zero-Shot Forecasting Across Long and Short Horizons with Enhanced In-Context Learning
Tier 1 入库（NeurIPS 2025）。TiRex 以 35M 纯 sLSTM 残差解码块（彻底删去 mLSTM 与注意力）配合连续块掩码（CPM）预训练及未来占位延续，免去逐窗自回归点估计回喂；在 GiftEval-ZS（剔除重叠后的 81 项）与 Chronos-ZS（27 集）概率指标及排名居首，长程首次零样本超越监督 PatchTST/TFT，推理较 Chronos-Bolt-Base 快 4 倍以上、TimesFM-2.0 快 11 倍以上；消融证实纯 sLSTM 与多块占位均关键。缺口：仅支持单变量、GiftEval-ZS 排除 16/97 项、超参未精调、深度与宽度细节仅见附录。
创建的页面：[[source-tirex]], [[tirex]]
更新的页面：[[zeus]]（补 GIFT-Eval 97 vs 81 项实证复现对齐，source_count 1→2）, [[timesfm]]（补同槽位互斥对照并清理式坐标告警，source_count 9→10）, [[chronos]]（补同数据重训 Chronos-Bolt 对照，source_count 8→9）, [[ar-vs-nar-decoding]]（矩阵增补 CPM 占位延续并精简长列表为演进分析，source_count 4→5）, [[patchtst]]（补长程零样本超越对照，source_count 8→9）, [[in-context-learning]]（补时序上下文条件化同词异构辨析并清理坐标告警，source_count 2→3）, [[index]]
ingest 报告：[[ingest-reports/2026-11-24-tirex|WHY 报告]]


## [2026-11-24] ingest | Timer-XL: Long-Context Transformers for Unified Time Series Forecasting
Tier 1 入库（ICLR 2025）。Timer-XL 将多变量与协变量的非重叠时间块按时间优先展平为统一上下文，在因果解码器注意力中以时序 RoPE 与头级双标量偏置 $(u,v)$ 保变量置换等变，并用变量图 $C$ 与下三角时序掩码 $T$ 的 Kronecker 积 $M=C\otimes T$ 统一单/多变量、协变量及零样本预测；FlashAttention 将显存压至 $\mathcal{O}(NT)$，高维多变量较 Timer 降错约 $6\%\text{–}13\%$，ERA5-MS 与 EPF 消融证实显式跨变量、因果解码与外生因果掩码均必要。缺口：月/年超长单变量增益放缓或退化、理论算力仍为 $\mathcal{O}(N^2 T^2)$（已被 CPiRi 在 8,600 通道上实测 OOM 印证）、正文缺 $(u,v)$ 与 RoPE 独立消融。
创建的页面：[[source-timer-xl]], [[timer-xl]]
更新的页面：[[cross-dimension-dependency]]（增补展平二维因果注意力并建正交决策轴矩阵，source_count 5→7）, [[ar-vs-nar-decoding]]（矩阵增补多变量块自回归，source_count 5→6）, [[itransformer]]（补同槽位互斥对照，source_count 2→3）, [[patchtst]]（补多变量因果扩展对照，source_count 9→10）, [[cpiri]]（补 OOM 实证复现对齐与链接，source_count 1→2）, [[dits]]（补同槽位注意力消融对照，source_count 1→2）, [[timesfm]]（补单变量向多变量 AR 瓶颈接力对照，source_count 10→11）, [[index]]
ingest 报告：[[ingest-reports/2026-11-24-timer-xl|WHY 报告]]


## [2026-11-24] ingest | DMMV: Multi-Modal View Enhanced Large Vision Models for Long-Term Time Series Forecasting
Tier 2 入库（NeurIPS 2025；主要贡献在诊断 VisionTS 偏爱周期整数倍段长而压制全局趋势的失效模式，以及两趟半幅掩码回测残差分解配合标量门控的双视图分工，无新底层算子）。$\mathrm{D_{MMV}\text{-A}}$ 通过右/左半幅掩码两趟回测拼出历史重建 $\hat{x}$，将残差 $\Delta x = x - \hat{x}$ 送入线性模型预测趋势，全图送入仅微调归一化层的 MAE 预测周期后门控混合；8 项标准长程预测基准获 6 项平均 MSE 最优且不带文本整体优于 [[time-vlm|Time-VLM]]，消融证实回测残差分解与归一化层微调贡献最大，而线性分支换为 [[patchtst|PatchTST]] 几乎不掉点。缺口：Time-VLM 缺 Illness 未纳对比，VisionTS 被重跑至 $T=336$ 口径不利，Illness 仅 966 步致部分分析受限，ETTm1/Illness 仍部分继承周期 $P$ 敏感性。
创建的页面：[[source-dmmv]]
更新的页面：[[multimodal-time-series-forecasting]]（图像-时序节与伪多模态二维决策矩阵，source_count 21→22）, [[time-vlm]]（谱系对照表补伪多模态路线分叉并合并 5%/10% few-shot 行使表宽合规，source_count 4→5）, [[patchtst]]（Connections 补数值分支消融跨槽位正交注记，source_count 10→11）, [[traceable-image-conversion]]（补周期折叠成像可逆性定位对照，source_count 1→2）, [[index]]
ingest 报告：[[ingest-reports/2026-11-24-dmmv|WHY 报告]]


## [2026-11-24] ingest | Overcoming the Modality Gap in Context-Aided Forecasting (CAF-7M & DoubleCast)
Tier 1 入库（ICML 2026，PMLR 306）。针对「多模态时序预测常弱于单模态」的根因争论，论文把问题定位在现有语料文本从未被证明对预测有用：用 Llama-3.3-70B 读全窗生成解释文本后，按有/无文本经验 CRPS 下降筛选出 904 条验证测试窗（65 集/11 域，另有 743 万未过滤训练窗）构成 CAF-7M；配套基线 DoubleCast 冻结 Chronos（T5-large）编码器与 Qwen3-14B 文本编码器，在解码块中串行插入 DualT5 文本交叉注意力适配器。CAF-7M 零样本稳定优于 Chronos/Chronos-2，CGTSF 多数设定领先 ChatTime，GIFT-Eval 几乎保留原精度；真实涨点归因于数据筛选而非架构创新（无训练侧组件消融，推理去文本/错配文本分别恶化 CRPS 18.3%/26.5%，而 Time-LLM 去文本反降 8.0%）。缺口：MSPG 超步长迁移落后 Chronos、Time-MMD 仅 7/9 域胜出、743 万训练窗未过滤、GPT-5.2 既作筛选器又作被测对象存在自我验证偏置（4 模型一致率 43.5%–54.0%），且缺窗内局部时间索引。
创建的页面：[[source-doublecast]], [[doublecast]]
更新的页面：[[multimodal-time-series-forecasting]]（补 CAF-7M 基准行与归因二维矩阵，source_count 22→23）, [[constrained-text-fusion]]（补归因对立对照，source_count 5→6）, [[time-mmd]]（补经验效用筛选瓶颈接力 Δ 并压缩九域表行数，source_count 6→7）, [[chronos]]（补 DualT5 条件化扩展与 GIFT-Eval/MSPG 对照，source_count 9→10）, [[aurora]]（补同生态位路线与干扰文本退化对照并清理表内符号，source_count 5→6）, [[circular-dependency-in-multimodal-fusion]]（补测试集筛选循环偏置案例，source_count 1→2）, [[index]]
ingest 报告：[[ingest-reports/2026-11-24-doublecast|WHY 报告]]


## [2026-11-24] ingest | Rethinking Multimodal Time-Series Forecasting Evaluation（TimesX）
Tier 1 入库（提取核心切片未带会议水印与机构名，本仓库 OpenReview CCF-A 调研记录其录用于 ICML 2026）。针对现有合成或无知识截断隔离的多模态时序基准会反转模型排序、高估 LLM 并低估 TSFM 的问题，TimesX 构建 19 域 190 变量（日/周频，2018-01 至 2025-10，$L=96,H=12$，含 2024-07-01 起算无泄露主评测集）真实基准，自动采集并核查严格早于预测起点的四类上下文（元信息、已知节假日、同域协变量统计摘要与四步限时检索核查时间戳事件，50 条人工抽检精确率 94%）。真实无泄露评测下排序从 `CodeRev > Gemini > TimesFM` 反转为 `TimesFM > Gemini > CodeRev`；越过 2024-06 cutoff 后两类大模型 MASE 恶化约 13%–15% 而时序基础模型波动不足 2%；同数值替换 `Time-MMD` 文本事件即可将几何均值 MASE 从 0.906 降至 0.840；四类上下文齐备较纯元信息提升约 16%，且协变量与事件必须成对配合才有效；三类免训练修订代理均弱于简单等权集成 `AvgEns`，`TextRev-ICL` 加入历史示例与保守不改回退后可超越集成。缺口：仅覆盖日/周频英文单变量，依赖同域变量领先信号假设，核查流水线约 0.7 美元/变量/三月块。
创建的页面：[[source-timesx]], [[timesx]]
更新的页面：[[multimodal-time-series-forecasting]]（补 TimesX 基准行与要点，source_count 23→24）, [[time-mmd]]（补瓶颈接力 Δ 与事件替换复现对齐，source_count 7→8）, [[timesfm]]（补排序反转实证对齐，source_count 11→12）, [[in-context-learning]]（补 TextRev-ICL 跨槽位正交节与二维设计矩阵，source_count 3→4）, [[source-time-imm]]（补同槽位基准对照，source_count 1→2）, [[doublecast]]（补同生态位数据构建对照，source_count 6→7）, [[index]]
ingest 报告：[[ingest-reports/2026-11-24-timesx|WHY 报告]]


## [2026-11-24] ingest | TimeSeed: Effective Time Series Forecasting with Sparse Endogenous Variables
Tier 2 轻量化入库（ICML 2026；全由 MovingAvg、RFFT 能量分带线性、多倍率上采样 MLP 与 Gumbel-Softmax 等既有标准算子组合，未为方法或内部缩写新建 `source_count: 1` 独立页）。针对内生观测稀疏至 4% 甚至单点时外生→内生直接映射的尺度与因果失配，TimeSeed 改写任务为「先借助稠密外生时频线性上下文与多尺度内生上采样重建完整内生历史，再做线性预测」，参数约 0.19M、显存 10.5 MB（vs TimeXer 14.69 MB）。7 个 LTSF 基准与 PhysioNet 上整体优于 11 个线性/Transformer 基线及两步插补管线，但真实主要涨点来自「先重建历史再预测」对直接多步预测的范式改写（ETTh2/ETTm2 平均降 MSE 27.4%、降 MAE 14.2%），频域高能分带单独贡献最弱（约 5.31%）。缺口：ETTm1 上两步「插补+PatchTST」（0.041）胜过 TimeSeed（0.068）；全文漏测时间序列基础模型（TSFM）；对外生数量与长度高度敏感；零样本冷启动留待后续。
创建的页面：[[source-timeseed]]
更新的页面：[[tsfm-covariate-adaptation-comparison]]（补极稀疏内生输入侧历史重构对照列与漏测 TSFM 缺口并清理禁用 emoji，source_count 9→10）, [[source-timexer]]（补同槽位互斥与显存/速度对比，source_count 1→2）, [[crosslinear]]（补同槽位互斥与场景分支，source_count 1→2）, [[timemixer]]（补多尺度方向与选择同构反转并精简实验表至 $\le 5$ 行，source_count 3→4）, [[tide]]（补同槽位互斥对照，source_count 1→2）, [[direct-forecast]]（补稀疏内生下两阶段历史重构范式对照，source_count 5→6）, [[index]]
ingest 报告：[[ingest-reports/2026-11-24-timeseed|WHY 报告]]



## [2026-11-24] ingest | What if Tomorrow is the World Cup Final? Counterfactual Time Series Forecasting with Textual Conditions (TADiff)
Tier 2 轻量化入库（核心切片未见具体会议年份水印，仓库 OpenReview CCF-A 调研记录其录用于 ICML 2026；底层沿用 DDIM 条件去噪与对比微调，未为 `tadiff`、`TA`、`DTTC` 新建独立页）。针对自然语言反事实条件无法写成固定离散干预且缺少真实反事实标签的问题，TADiff 先逆用条件感知前向 DDIM 概率流剥离历史文本条件 $c_h$ 得到固有初始隐态 $x_{h,T}$，再以目标文本 $c_f$ 引导去噪，并对无真值样本最大化与评测同源的解耦对比分数 DTTC。实验上在 Synth 与四项真实集上 DTTC 分数领先，但事实预测精度提升源于前向归因初始化——去掉反事实微调后 Traffic 事实 MSE 反而由 $0.27$ 改善至 $0.24$（MAE $0.35\to 0.31$）。缺口与矛盾：Weather 正文宣称最优 MSE 而 Table 1 实测 IATSF（$0.09$）低于 TADiff（$0.11$，MAE $0.12$ vs $0.15$）；真实集反事实条件靠启发式构造且 DTTC 评测与微调损失同源存循环评价风险；前向归因链使采样计算约翻倍，变长预测下模型类指标不可靠。
创建的页面：[[source-tadiff]]
更新的页面：[[multimodal-time-series-forecasting]]（补文本反事实与场景条件二维矩阵与循环评价提醒，source_count 24→27）, [[doflow]]（补无 SCM 文本反事实同槽位对照，source_count 1→2）, [[causal-counterfactual-recovery]]（补不可识别性口径对照，source_count 1→2）, [[source-whatif-tsf]]（补同生态位场景基准对照并转写 Unicode 下标，source_count 1→2）, [[diffusion-model]]（补 DDIM 归因初始隐态变体，source_count 29→30）, [[index]]
ingest 报告：[[ingest-reports/2026-11-24-tadiff|WHY 报告]]



## [2026-11-24] ingest | XLinear: A Lightweight and Accurate MLP-Based Model for Long-Term Time Series Forecasting with Exogenous Inputs
Tier 2 轻量化入库（AAAI 2026；由 `RevIN`、共享线性嵌入、可学习全局 token 与时间/变量双层 `MLP + Sigmoid` 门控及单层 FC 头拼装，未为 `xlinear`、`TGM`、`VGM` 新建 `source_count: 1` 独立页）。针对 [[source-timexer|TimeXer]] 类注意力外生模型带来的二次计算与显存开销，XLinear 用可学习全局 token 充当通道间瓶颈，先沿时间轴做内生门控滤波、再沿变量轴做外生门控聚合后直接拼接预测，复杂度降至 $O(Td)$。7 个公开基准与 5 个农业/水文实景集上在多数 Many-to-One/Many-to-Many 设定取得最优或次优（Weather 上提速 $\ge 39.3\%$、显存降约 $43.7\%$）；消融证实去掉全局 token（GT）或外生通路（ES）均明显掉点（Weather-96 MSE $0.149 \to$ GT $0.153$ / ES $0.175$），证明主要涨点来自保留外生信息通路。缺口与负结果：862 维 Traffic Many-to-Many 上落后于 TimeXer（$0.432$ vs $0.428$）与 iTransformer，反映单全局 token 配单层门控在高维去噪上的容量不足；论文未对 TGM/VGM 顺序、门控激活或参数共享做细粒度组件消融，作者亦自述高维扩展性仍待提升。
创建的页面：[[source-xlinear]]
更新的页面：[[source-timexer]]（补同槽位互斥与 862 维 Traffic 对照，source_count 2→3）, [[crosslinear]]（补同槽位互斥对照，source_count 2→3）, [[itransformer]]（补复现口径与机制对照，source_count 3→4）, [[tide]]（补复现口径与机制对照，source_count 2→3）, [[channel-independence]]（补单全局 token 外生折中对照并清理 VETime 首段既有坐标告警，source_count 18→19）, [[index]]
ingest 报告：[[ingest-reports/2026-11-24-xlinear|WHY 报告]]


## [2026-11-24] ingest | CometNet: Contextual Motif-guided Long-term Time Series Forecasting
Tier 2 轻量化入库（AAAI 2026；由离线 `MovingAvg + FFT + DTW` 聚类抽取与在线 Dense MoE 内容门控、生命周期相对相位信号及多尺度滤波 `Linear` 头拼装而成，未为 `cometnet` 或 `k-DFH` 新建 `source_count: 1` 独立页）。针对固定回看窗与滑窗训练无法捕捉跨数千步重现规律的瓶颈，CometNet 先在训练前从全训练集抽取 $K$ 个跨尺度代表性母题原型，在线预测时以短回看窗（$L=96$）做内容门控检索并注入窗口在母题生命周期中的相对相位。固定 $L=96$ 的 8 个标准 LTSF 基准上 7 项平均 MSE/MAE 最优；消融（仅覆盖 4 个低维 ETT 的 $H=720$）显示去掉母题引导掉点最狠（ETTh1 MSE $0.391\to 0.544$），其次为去 MoE 门控路由（$0.476$）与多尺度发现（$0.447$），ETTh2 上生命周期相位重要性高于多尺度发现（$0.292$ vs $0.331$）。缺口与负结果：862 维 Traffic 上平均 MSE/MAE 逊于 TimeMixer++ 排第二，高维集依赖未在正文展开的频域哈希分组并行加速，离线构库成本、$K$ 上限与跨数据集迁移能力均缺充分评测。
创建的页面：[[source-cometnet]]
更新的页面：[[gtr]]（补同槽位互斥对照，source_count 5→6）, [[contextual-pattern-bank]]（补非参数母题库同构对照，source_count 1→2）, [[patchtst]]（补窗外母题外推瓶颈接力 Δ，source_count 11→12）, [[mixture-of-experts]]（补离线母题原型 MoE 架构特例与设计决策二维矩阵，同步修正 source_count 18→21）, [[lookback-horizon-scaling]]（补绕开长回看约束路线对照并清理既有首段/句中坐标告警，source_count 1→2）, [[index]]
ingest 报告：[[ingest-reports/2026-11-24-cometnet|WHY 报告]]


## [2026-11-24] ingest | Empowering Time Series Analysis with Large-Scale Multimodal Pretraining (HORAI)
Tier 2 轻量化入库（核心切片未带会议水印、仅引文含 2026 年条目，本仓库 OpenReview CCF-A 调研记录其录用于 NeurIPS 2026 Poster；内部由 `FFT` 二值切分、`Flow-Attention`、Sigmoid 门控与时频 MoE-FFN 等既有模块拼装，未为 `horai`、`Time-Frequency MoE`、`MM-TS` 新建 `source_count: 1` 独立页）。针对多模态时序预训练中频带动态表达差异，HORAI 在 10 亿+点、6 域 MM-TS 语料上按 $\alpha=0.05$ 切分低频（`Flow-Attention` 对齐 `Qwen-0.5B` 文本）与中高频（对齐 `ViT-Base` 折线图），门控融合后经时频 MoE 自回归解码。模态真实性边界：预训练折线图由数值历史渲染、内生文本由 GPT-4o 读同窗生成（均属输入重编码），仅 GDELT 过滤新闻与下游 Time-MMD/FNSPID 为真实外部文本。实验上 Time-MMD 九域零样本仅 5 域第一（Agriculture 逊于 Chronos-2、Environment/Traffic 逊于 Aurora、Social Good 逊于 TimesFM），5 集异常检测 15 指标 12 项第一；Band–Modality 互换（中高频配文本、低频配图像）在 Social Good 上由 $0.819$ 恶化至 $1.237$，差于直接删模态的 $1.058$，证实涨点主要来自「低频配文本 + 中高频配折线图」固定配对先验与大语料预训练，且缺更大规模多模态骨干与主文效率对照。
创建的页面：[[source-horai]]
更新的页面：[[aurora]]（补同槽位互斥与 Time-MMD 复现对照，source_count 6→7）, [[time-vlm]]（谱系表补瓶颈接力 Δ，source_count 5→6）, [[time-mmd]]（谱系位置补九域评测与互换消融对照，source_count 8→9）, [[multimodal-time-series-forecasting]]（补多模态基础模型与模态边界二维矩阵，source_count 27→28）, [[frequency-pathway-routing]]（路由表补静态频带分工与时频门控特例，source_count 1→2）, [[mixture-of-experts]]（补解码器时频 MoE 架构特例与二维矩阵，source_count 21→22）, [[index]]
ingest 报告：[[ingest-reports/2026-11-24-horai|WHY 报告]]


## [2026-11-24] ingest | TimeBase: The Power of Minimalism in Efficient Long-term Time Series Forecasting
Tier 2 轻量化入库（ICML 2025, PMLR 267；由周期分段重排、正交正则约束 `Linear(P → R)` 与 `Linear(R → N')` 构成，未为 `timebase` 或 `BasisExtract` 新建 `source_count: 1` 独立页）。针对长时预测模型参数冗余与一维周期序列低秩特性的失配，TimeBase 按主周期 $P$ 切分历史为 $N$ 个不重叠段并提取 $R=6$ 个正交时间基再映射未来分段，将参数降至百参数级（ECL $720\to 720$ 仅 $0.39\text{K}$、CPU 延迟 $0.98\text{ ms}$），并可前置嵌入 PatchTST 削减 $77.7\%\text{–}93.0\%$ MACs；在 17 个常规集取得 16 个 Top-2（ETTh2 例外），主定位为极低算力逼近或持平强基线。证据缺口：正文仅给出基底数 $R$ 消融（$R=2$ 退化、$R\ge 4$ 趋稳）与正交权重曲线，缺乏去掉段级分解或正交正则的独立组件级消融表；PatchTST 插件在 ETTh1/ETTh2（$H=720$）与 Weather（$H=336$）上 MSE 轻微退回，且依赖周期 $P$ 先验、通道独立不建模跨变量依赖。
创建的页面：[[source-timebase]]
更新的页面：[[sparsetsf]]（补同槽位互斥对照，source_count 2→3）, [[cyclenet]]（补同槽位对照，source_count 1→2）, [[patchtst]]（补跨槽位前置压缩宿主关系，source_count 12→13）, [[ltsf-linear]]（补瓶颈接力 Δ，source_count 4→5）, [[large-scale-spatial-temporal-graph]]（补 8,600 维 CA 纯时间算力对照参考，source_count 8→9）, [[index]]
ingest 报告：[[ingest-reports/2026-11-24-timebase|WHY 报告]]


## [2026-11-24] ingest | Baguan-TS: A Sequence-Native In-Context Learning Model for Time Series Forecasting with Covariates
Tier 1 入库（ICML 2026, PMLR 306；建立机制页与源摘要页，未为 RBfcst 等内部组件建独立页）。针对表格化 ICL（如 [[tabpfn-ts|TabPFN-TS]]）依赖人工特征且延迟较高、而 [[timesfm|TimesFM]]/[[chronos|Chronos]] 等端到端序列模型缺乏推理期免梯度多示例 ICL 能力的断点，Baguan-TS 在序列原生四维张量 $[C{+}1, S, M{+}1, D]$ 上沿时间（RoPE）、变量、上下文三轴依次分解注意力，配合目标空间近邻检索校准（RBfcst）、训练期上下文过拟合辅助目标与 $[-10,10]$ 5,000 分箱 2D/3D 集成，单次前向约 $0.43\text{ s}$（约为 TabPFN-TS 延迟的 $1/10$）。在 `fev-bench-cov` 30 项任务上点预测（SQL $0.7997$、MASE）领先 TabPFN-TS（$0.8404$）与 TimesFM-2.5（$0.8276$），27 能源集居首，但概率校准 WQL 落后于 TabPFN-TS（$0.1724$ vs $0.1643$）；消融显示去掉 RBfcst 掉点最明显（$0.3859\to 0.4284$），而 X-space 检索已达 $0.4005$，表明主涨点在局部校准而非 Y-space 宣称。证据缺口：仅支持单目标+多元协变量预测；context-overfitting 缺下游指标表且 3D 三轴未逐轴消融；22.4M 参数量明细未见核心切片正文，全文无专设 Limitations 节。
创建的页面：[[baguan-ts]], [[source-baguan-ts]]
更新的页面：[[tsfm-covariate-adaptation-comparison]]（增补序列原生多样例 ICL 路线及对比矩阵列，source_count 10→11）, [[unified-covariate-adaptation]]（补同槽位互斥对照并清理 5 处禁用 emoji，source_count 1→2）, [[timesfm]]（补 `fev-bench-cov` 复现对齐与范式对照，source_count 12→13）, [[chronos]]（补离散分箱概率输出与协变量 ICL 分化对照，source_count 10→11）, [[tirex]]（补同词异构 ICL 与单/多变量边界对照，source_count 4→5）, [[in-context-learning]]（补序列原生多元 ICL 章节与对比矩阵行，source_count 4→5）, [[retrieval-based-condition-augmentation]]（补 RBfcst 与 RCA 跨槽位检索对照，source_count 1→2）, [[tabpfn-ts]]（补同槽位互斥与 `fev-bench-cov` 复现对齐，source_count 1→2）, [[index]]
ingest 报告：[[ingest-reports/2026-11-24-baguan-ts|WHY 报告]]


## [2026-11-24] ingest | DSR-TSF: Spectrum-Driven Dynamic Routing for Efficient Long-Horizon Time Series Forecasting
Tier 2 轻量化入库（NeurIPS 2026；在 [[sparsetsf|SparseTSF]]「周期分段 + 共享头」骨架前拼接 `rFFT` 谱条件软路由与 $R$ 条时域周期响应基残差，并对共享头施加低秩约束，未为 `dsr-tsf` 或其内部路由/低秩头新建 `source_count: 1` 独立页）。针对同变量在不同窗口主导周期漂移导致固定周期步长错配的问题，DSR-TSF 提取 `rFFT` Top-$K$ 对数幅值与归一化频率特征做含静态先验的温度 `softmax` 软路由，修正输入后再经低秩头预测。7 个标准 LTSF 数据集平均 MSE 相对 SparseTSF 降约 $2.37\%$（ETTh1 $0.393$ 逼近 MixLinear $0.395$）；消融中核尺寸对齐变体与 SparseTSF 持平（$0.433$ vs $0.432$）排除感受野解释，但去掉低秩头约束（$0.393\to 0.404$）掉点略重于改静态路由（$0.393\to 0.402$），4 个 ETT 集顺序一致，工程低秩头贡献不低于动态路由。缺口与矛盾：正文称 Traffic「仍有提升」，但 Table 1 实测 DSR-TSF/MLP（$0.403$）劣于 SparseTSF/MLP（$0.396$）、Linear（$0.412$）仅持平且 MAE 落后（$0.274$ vs $0.264$）；关键超参 $(K, R, \tau)$ 敏感性正文缺位。
创建的页面：[[source-dsr-tsf]]
更新的页面：[[sparsetsf]]（补瓶颈接力 Δ 与 Traffic 复现口径矛盾注记，source_count 3→4）, [[cross-period-sparse-forecasting]]（补瓶颈接力 Δ 与 Traffic 复现对照，source_count 2→3）, [[frequency-pathway-routing]]（补同构对比及对比矩阵行，source_count 2→3）, [[mixture-of-experts]]（补谱条件软路由前置残差特例与二维矩阵行，source_count 22→23）, [[cyclenet]]（补跨槽位正交对照，source_count 2→3）, [[hybrid-periodicity-decoupling]]（补跨槽位正交对照，source_count 2→3）, [[index]]
ingest 报告：[[ingest-reports/2026-11-24-dsr-tsf|WHY 报告]]


## [2026-11-24] ingest | TailFix: Mitigating Error Accumulation and Correcting Tail Deterioration in Long-Horizon Forecasting
Tier 3 边缘轻量化入库（NeurIPS 2026；仅在既有 WPMixer 骨干的尺度混合、通道增强与末端精修三处叠加零初始化近恒等门控残差，未为方法或内部模块/指标新建独立页）。针对直接多步预测（DF）误差向预测窗口末端放大的现象，TailFix 用恒等直连加零初始化门控残差（`AvgPool` + 两层 MLP 尺度门控、两层 MLP 通道门控、末端 1D 深度可分离卷积精修）作温和修正并定义尾/头误差比指标 TAF（$\rho=0.25$）。7 个标准基准中 5 个平均 MSE 最优，但 ETT 上单组件消融仅变动 $0.004\text{–}0.009$（$1\%\text{–}3\%$）且未排除仅靠门控平滑优化的可能；Traffic（$L=1200$）MSE $0.410$ 实际逊于原版 WPMixer（$0.403$）与 PatchTST（$0.391$），Electricity 上未居首，TAF 为自造指标且缺下游相关性验证。
创建的页面：[[source-tailfix]]
更新的页面：[[direct-forecast]]（补设定归属与 TAF 引用，source_count 6→7）, [[timemixer]]（补同槽位对照引用，source_count 4→5）, [[ar-vs-nar-decoding]]（补同槽位互斥引用，source_count 6→7）, [[patchtst]]（补 Traffic 实测对比口径，source_count 13→14）, [[index]]
ingest 报告：[[ingest-reports/2026-11-24-tailfix|WHY 报告]]


## [2026-11-24] ingest | PESD-TSF: A Period-Aware and Explicit Structured Decomposition Framework for Long-Term Time Series Forecasting
Tier 2 轻量化入库（ICML 2026, PMLR 306；按三阶段串行重组日历周期乘性门控、$3\times 1$ 平滑去趋势非对称时间注意力、双分支下采样与时间 GAP 跨变量注意力及正交隐分量正则，未为 `pesd-tsf`、`IntAttention`、`CSCA`、`RLC` 新建 `source_count: 1` 独立页）。针对深层架构稀释日历先验与纯通道独立（CI）模型忽略跨变量协同的矛盾，PESD-TSF 前端以已知月/日/时日历编码做乘性调制 $(1+\gamma G)\odot X$，中段保持 CI 并将去趋势分量送入 $Q/K$（$V$ 保留趋势），后端经 `Conv1d+MaxPool` 下采样后沿时间维 GAP 压缩再做变量自注意力。实验在 19 个常规与跨领域基准多数进前二，但 ETTh1（$H=720$）消融揭示满配 $0.437$ 在跳过 Stage 2 跌至 $0.452$、重排顺序跌至 $0.448$ 而去 CSCA 仅升至 $0.447$，说明精度收益主由多尺度层级与串行顺序驱动，CSCA 主要价值在于 5,826 维高维显存可行性（Mobility $8.37\text{ GB}$ / $15.56\text{ s}$ vs iTransformer $19.30\text{ GB}$ / $30.76\text{ s}$）。缺口：不含通用动态外生协变量（仅利用已知日历先验），GAP 抹平时间分辨率且缺弱周期数据主表对照，Mobility 仅报显存与耗时工程指标而未报预测精度。
创建的页面：[[source-pesd-tsf]]
更新的页面：[[itransformer]]（补同构退化特例与 Mobility 显存/耗时对照，source_count 4→5）, [[patchtst]]（补瓶颈接力 Δ 与消融归因，source_count 14→15）, [[cross-dimension-dependency]]（二维矩阵收录前段 CI 后段 GAP 协同，source_count 7→8）, [[channel-independence]]（补跨槽位正交串行分工，source_count 19→20）, [[timer-xl]]（补高维同槽位互斥对照，source_count 6→7）, [[hybrid-periodicity-decoupling]]（补前置日历乘性门控跨槽位正交对照，source_count 3→4）, [[index]]
ingest 报告：[[ingest-reports/2026-11-24-pesd-tsf|WHY 报告]]



## [2026-11-24] ingest | Rethinking Post-Training Recipes for Multimodal Time-Series Forecasting (PostTime)
Tier 2 轻量化入库（NeurIPS 2026；基于冻结 [[timesfm|TimesFM-2.5]] 数值先验、仅预测期有效轨迹筛选、`CoT-SFT` 与 `GRPO` 既有积木的后训练配方改进，未为 `posttime` 或 `ImpRatio` 新建 `source_count: 1` 独立页）。针对时序基础模型忽略外部事件而通用 LLM 不擅长直接做数值外推的问题，PostTime 训练 4B 小模型基于文本上下文判断修正、维持或回退 TimesFM-2.5 先验，并对 5 次采样全败（$0/5$）的难例构造直接回退先验的目标 $(\tau_{\text{fb}}, \tilde{y})$。在严防泄露刷新版 [[timesx|TimesX]]（cutoff 2025-01-30，88 ID / 11 OOD）上总体 nMAE 优于 TimesFM-2.5 先验及多数零样本 `REV`/`ENS` 基线；消融揭示直接用 SFT 拟合真实 horizon 退化最重（$0.881/1.266$ 劣于先验 $0.788/0.729$），采样暴露历史观测亦退回先验（$0.789/0.748$），主精度提升源自 Stage-1 `CoT-SFT` 配方，Stage-2 GRPO 仅微调 OOD nMAE（$0.772\to 0.746$）与 ID（$0.739\to 0.738$），`ImpRatio` 支撑主要在训练动力学方差（近零奖励组 $28\%\to 4.7\%$）。缺口：OOD 仅 11 变量且 `Gemini-3.1-Pro ENS`（$0.742$）与 PostTime（$0.746$）同级；仅测文本与强 TimesFM-2.5 先验（未测弱先验）；Top-3 筛选利用真实未来误差存隐式后见偏差风险；约 $1.9\text{ s}$ 推理耗时见附录核心切片未核。
创建的页面：[[source-posttime]]
更新的页面：[[timesx]]（补严防泄露刷新版基准延续与复现对照，source_count 4→5）, [[post-hoc-forecast-revision]]（补文本上下文 LLM 预测后修订特例，source_count 2→3）, [[timesfm]]（补下游后修订强先验依赖与未测弱先验边界，source_count 13→14）, [[grpo-for-forecasting]]（补固定尺度 NRMSE vs ImpRatio 同槽位互斥对照，source_count 1→2）, [[in-context-learning]]（补从 TextRev-ICL 到权重内化的瓶颈接力 Δ 及对照表行，source_count 5→6）, [[multimodal-time-series-forecasting]]（补预测后文本修订二维对照矩阵并收录，source_count 28→29）, [[index]]
ingest 报告：[[ingest-reports/2026-11-24-posttime|WHY 报告]]


## [2026-11-24] ingest | ReNF: Rethinking the Design of Neural Long-Term Time Series Forecasters
Tier 2 轻量化入库（核心切片正文未印具体会议名称、采用 PMLR 格式，本仓库 OpenReview CCF-A 调研记录其录用于 ICML 2026；基于 `RevIN + Dropout + 时间维 Linear + MLP Block` 迭代拼接与沿用 TimeBridge 的 $1/n$ 短程加权时频 MAE 损失及 EMA 早停，未为 `renf`、`VRH`、`BDO` 新建 `source_count: 1` 独立页）。针对直接多步预测（DF）单次监督稀疏、深层时间维 MLP 易高方差退化的问题，ReNF 提出方差缩减假设（VRH），将纯时间维 MLP 重构为由短到长逐段拼接输入「历史 + 上层子预测」的层级结构（BDO），配高衰减率 EMA（$0.99\text{–}0.999$）早停。主文在 8 个 LTSF 基准上 6 集 MSE/MAE 最优；Traffic 上 MSE（$0.365$）略逊 TimeBridge（$0.357$）而 MAE（$0.245$）最优，FLOPs 约为 TimeBridge 的 $1/20$（$22.8$ vs $479.2$），但参数量反而更高（$21.5\text{M}$ vs $12.4\text{M}$）。Ablation 与边界：去掉 BDO 递归拼接（退化为普通 DO）掉点最狠，实质作用是让深度 MLP 不再随加深而退化，EMA 早停次之（ETTh2/Electricity 决定早停与泛化）；时频 MAE 损失与 $1/n$ 短程加权整段沿用 TimeBridge 且从未在主文单独消融；VRH 依赖 i.i.d. 启发假设而非严格证明，ETTh1 子预测 oracle 组合（$0.270$）与实得（$0.391$）差距显示收益主在深度可用化与 EMA；仅在 MLP 骨干验证且短程任务未展开。
创建的页面：[[source-renf]]
更新的页面：[[direct-forecast]]（补 DF 特例与机制改良，source_count 7→8）, [[timemixer]]（补纯 MLP 同槽位互斥对照，source_count 5→6）, [[distdf]]（补跨槽位正交对照，source_count 3→4）, [[fredf]]（补时频 MAE 损失复用口径对照，source_count 3→4）, [[patchtst]]（补 8 项 LTSF 基准实证复现对齐，source_count 15→16）, [[median-of-means-ensemble]]（补跨槽位方差缩减与 VRH 启发边界对照，source_count 1→2）, [[index]]
ingest 报告：[[ingest-reports/2026-11-24-renf|WHY 报告]]



## [2026-11-24] ingest | TimeBridge: Non-Stationarity Matters for Long-term Time Series Forecasting
Tier 1 入库（ICML 2025, PMLR 267；建立独立机制页与源摘要页，未为内部组件 `Integrated Attention` / `Cointegrated Attention` 建独立页）。针对时序预测中全局去平稳抹平跨变量趋势而全量保留又在短期变量内诱发伪相关的矛盾，TimeBridge 将序列切分为 patch 后以 `Pad + AvgPool` 作平滑差，在变量内通道独立注意力中仅将去趋势稳态分量送入 $Q,K$、$V$ 保留原始表示（免去反归一化），随后经 MLP 将时间块压至 $M$ 个时间槽并在各槽位上保留非平稳性执行跨变量自注意力，最后展平线性输出。主实验（固定 $L=720$ vs 基线调优 $L$ 口径）在 9 个 LTSF 基准中取得 8 项最优（较 TimeMixer 平均降 MSE $13.66\%$、较 ModernTCN 降 $5.56\%$），PeMS 亦领先，但在 ETTh2 上逊于 ModernTCN（$0.341$ vs $0.322$）与 PatchTST、PeMS04 MAE 略逊 TimeMixer，金融集 ARR 提升但波动与最大回撤更差；消融显示最大掉点来自放反去平稳作用域（Traffic $0.360\to 0.381$）或颠倒阶段顺序（$0.360\to 0.396$），单独去趋势贡献仅 $0.001\text{–}0.02$；协整假说在正文缺形式化定理（仅附录 OLS/ADF 定性佐证），且全文无独立 Limitations 节。
创建的页面：[[timebridge]], [[source-timebridge]]
更新的页面：[[source-pesd-tsf]]（补 `IntAttention` 继承关系与瓶颈接力 Δ，source_count 1→2）, [[source-renf]]（补时频 MAE 损失复用与 Traffic 0.357 vs 0.365 / FLOPs 复现对照，source_count 1→2）, [[itransformer]]（补同槽位互斥对照，source_count 5→6）, [[patchtst]]（补瓶颈接力 Δ，source_count 16→17）, [[timemixer]]（补同槽位互斥与复现口径对照，source_count 6→7）, [[channel-independence]]（补跨槽位正交阶段分工，source_count 20→21）, [[instance-normalization]]（补特例演进对照，source_count 10→11）, [[dataset-stationarity-estimation]]（补跨槽位正交对照，source_count 1→2）, [[index]]
ingest 报告：[[ingest-reports/2026-11-24-timebridge|WHY 报告]]


## [2026-11-24] ingest | Sonnet: Spectral Operator Neural Network for Multivariable Time Series Forecasting
Tier 2 轻量化入库（AAAI 2026, arXiv:2505.15312；由可学习调制小波、变量轴 `FFT` 互谱相干注意力 MVCA 与 `QR` 酉约束 Koopman 一步演化组合而成，未为 `sonnet` 或 `MVCA` 新建 `source_count: 1` 独立页）。针对外生变量预测价值随频时动态变化、常规点积注意力易受幅度起伏与非平稳共漂误导的问题，Sonnet 先以 $K$ 个调制小波抽取频带原子特征，再沿变量轴计算互谱相干打分加权外生信息，随后经酉参数化 Koopman 算子 $\mathcal{K}=UDU^\dagger$ 一次性推进频谱演化并由三层 1D 卷积解码窗末单点 $\hat{y}_{t+H}$。主表（单点 $\hat{y}_{t+H}$ 口径，整窗对比推至 arXiv 附录 E.8）在 12 集 47 项任务取得 34 项最优（较 DeformTime 平均降 MAE $2.2\%$）；MVCA 替换 PatchTST/Samformer/iTransformer 点积在 ILI 上平均降 MAE $10.7\%$，但删去原注意力不掉点甚至个别步长更好，表明涨点在频谱相干打分替代点积而非注意力容量。缺口与负结果：可学习小波与酉约束 Koopman 的独立消融推至 arXiv 附录 E.3（AAAI 正文无法判断哪一子模块掉点最狠）；在 6 外生短跨度 ETT 集上偏弱（ETTh2 $H=720$ $0.4335$ vs $0.3640$）；内部替换 FEDformer MAE 异常升至约 $6$（作者报告存疑）；漏测 [[crosslinear|CrossLinear]] 且缺实测显存与耗时对比。
创建的页面：[[source-sonnet]]
更新的页面：[[source-timexer]]（补同槽位互斥对照，source_count 4→5）, [[itransformer]]（补同槽位互斥与 MVCA 替换归因，source_count 6→7）, [[crosslinear]]（补同槽位对比与漏测指针，source_count 3→4）, [[koopman-linearization-for-forecasting]]（二维矩阵与正文补酉谱一步演化特例，source_count 3→4）, [[frequency-pathway-routing]]（对照表与正文补跨槽位正交，source_count 3→4）, [[fedformer]]（补内部替换异常退化复现疑点，source_count 3→4）, [[index]]
ingest 报告：[[ingest-reports/2026-11-24-sonnet|WHY 报告]]


## [2026-11-24] ingest | VolaRM: Volatility-Whitened Probabilistic Residual Modeling for Long-Term Time Series Forecasting
Tier 2 轻量化入库（NeurIPS 2026；由局部多项式+季节锚点概率基准 $(\mu,\sigma)$、标准化白化残差 8 步截断 DDIM 与接缝连续正则组成，未为 `volarm` 或 `seam token` 新建 `source_count: 1` 独立页）。针对原始空间直接扩散易被高波动通道主导且残差精修易在历史—未来接缝处跳变的问题，VolaRM 先估计 $(\mu,\sigma)$ 基准并将残差白化为 $(Y-\mu)/(\sigma+\varepsilon)$ 后做 8 步截断 DDIM 去噪与门控还原。主表在 8 个 LTSF 数据集上 7 集最优（相对 iTransformer/Pathformer 降约 4%–12.7%，相对 TimeDART 降约 3.4%），但 Traffic 落后 TimeDART（0.404 vs 0.388）。消融显示去掉波动率白化掉点最狠（ETTm1 0.275→0.397、Weather 0.144→0.172、ECL 0.130→0.161），去掉扩散只留基准亦接近不白化档，表明主收益源于「基准 $(\mu,\sigma)$ + 白化残差坐标变换」，而固定 $\sigma$、去边界条件或 $\mathcal{L}_{\text{seam}}$ 仅约 0.01 量级。缺口：主表缺 NsDiff/K²VAE/CSDI/TimeGrad 同台对照，逐集窗口 $L$ 细节置附录 B 且 Table 1/2 存在口径差异（0.400 vs 0.359），ETTm1 某消融变体出现 MSE 恶化而 MAE 更优的矛盾。
创建的页面：[[source-volarm]]
更新的页面：[[nsdiff]]（补同槽位互斥对照，source_count 4→5）, [[location-scale-noise-model]]（补白化残差坐标同构对接并规范首段，source_count 1→2）, [[k2vae]]（补两阶段机制对照，source_count 2→3）, [[ddim]]（补 8 步截断条件采样特例，source_count 3→4）, [[instance-normalization]]（补预测端局部白化对照，source_count 11→12）, [[diffusion-model]]（谱系对照表增补条目，source_count 30→31）, [[index]]
ingest 报告：[[ingest-reports/2026-11-24-volarm|WHY 报告]]



## [2026-11-24] ingest | AliO: Output Alignment Matters in Long-Term Time Series Forecasting
Tier 2 轻量化入库（NeurIPS 2025；在训练损失侧附加相邻滚动窗口重叠未来段的时域与 `FFT` 复频域一致性对齐及单向 stop-gradient Regression Pulling，推理零额外开销，未为 `alio` 或 `output-alignment` 新建 `source_count: 1` 独立页）。针对直接多步预测（DF）对相邻滚动窗口在重叠未来步给出相互矛盾预测的问题，AliO 在不改预测骨干的前提下，于训练期同步前向相邻窗口（默认 $l=1, N=2$）并仅回传距真值更远一侧的梯度，以防两路向错误均值坍缩。在 7 类 CI/CD 骨干 $\times$ 8 个数据集上显著压低重叠差异指标 TAM（正文表 1 最高降 70.5%），但常规 MSE 在 ECL/Weather 等数据集基本持平，大幅降错集中在初始一致性极差的 ILI（降 17.4%）。缺口与代价：正文仅给出 $\lambda_T, \lambda_F$ 与 $(l, N)$ 网格敏感性，缺乏「去掉单向 stop-gradient Regression Pulling / 去掉频域对齐」的独立组件消融表；摘要（TAM 最高降 58.2%、MSE 最高降 27.5%）与正文表 1（70.5% / 11.5% / ILI 17.4%）存在口径差异；训练期每步需双前向与重叠窗 FFT，作者自述高波动数据集慎用一致性正则。
创建的页面：[[source-alio]]
更新的页面：[[direct-forecast]]（补 DF 前提归属与跨窗口一致性正则，source_count 8→9）, [[distdf]]（补同槽位目标改造互斥对照，source_count 4→5）, [[qdf]]（补同槽位目标改造互斥对照，source_count 2→3）, [[fredf]]（补跨槽位频域损失对象对照，source_count 4→5）, [[frequency-enhanced-direct-forecast]]（补跨槽位频域对齐对象对照，source_count 2→3）, [[patchtst]]（补官方 336 回看实证复现对齐，source_count 17→18）, [[index]]
ingest 报告：[[ingest-reports/2026-11-24-alio|WHY 报告]]


## [2026-11-24] ingest | fev-bench: A Realistic Benchmark for Time Series Forecasting
Tier 1 入库（核心切片未带会议水印、引文含 2026 年工作，本仓库 OpenReview CCF-A 调研记录其录用于 NeurIPS 2026 E&D；未为 `fev-bench-mini` 单独建页）。针对现有预测基准领域偏窄、清洗时剥离真实协变量及排名缺少显著性检验的问题，fev-bench 构建覆盖 7 域 96 唯一集共 100 项任务的统一基准（含 46 项三类协变量任务与 35 项多变量任务，滚动窗口 20/10/1），以 MASE 与 9 分位点 SQL 汇总胜率 $W$ 与截断于 $[10^{-2}, 100]$ 的几何平均技能分 $S$，并做 $B=1000$ 任务级配对 Bootstrap 95% CI、以 `Chronos-Bolt (Base)` 插补自报重叠泄露及 `Seasonal Naive` 填充崩溃任务。实证上 Chronos-2 双指标第一而 TiRex 与 TimesFM-2.5 的 95% CI 大幅重叠（第二名统计不可分）；42 项动态协变量开关消融将 Chronos-2 与 TabPFN-TS 的 SQL 技能分分别提至 $47.0$（原 $40.9$）与 $42.5$（原 $34.1$），而 35 项原生多变量开关仅微升（Chronos-2 $54.4\to 55.0$、Toto-1.0 $54.1\to 54.7$），确认当前增益主要源自吃进协变量而非原生多变量交互。缺口：排除亚分钟级高频数据，非全盲测前瞻平台且依赖自报泄露，域/频任务分布不均并受单卡 A10G 24 GB 显存限制。
创建的页面：[[fev-bench]], [[source-fev-bench]]
更新的页面：[[probts]]（补瓶颈接力 Δ，source_count 1→2）, [[timesx]]（补同槽位防泄露互斥对照与表行，source_count 5→6）, [[tsfm-covariate-adaptation-comparison]]（补零样本验收尺节与二维矩阵并清理 2 条未引旧脚注，source_count 11→12）, [[baguan-ts]]（回链并将纯文本 `fev-bench-cov` 转为 `[[fev-bench|fev-bench-cov]]`，source_count 9→10）, [[chronos]]（补 Chronos-2 协变量跃升与 Chronos-Bolt 插补锚点，source_count 11→12）, [[tabpfn-ts]]（补 42 任务动态协变量开关增益对齐，source_count 2→3）, [[tirex]]（补与 TimesFM-2.5 的 95% CI 不可分实证对齐，source_count 5→6）, [[timesfm]]（补与 TiRex 95% CI 不可分实证对齐，source_count 14→15）, [[index]]
ingest 报告：[[ingest-reports/2026-11-24-fev-bench|WHY 报告]]


## [2026-11-24] ingest | CATS: Enhancing Multivariate Time Series Forecasting by Constructing Auxiliary Time Series as Exogenous Variables
Tier 2 轻量化入库（ICML 2024, PMLR 235；基于八类异构 `Conv1d`/线性/嵌入构造器生成虚拟辅助外生序列 ATS、共享 2 层 MLP、OTS 残差捷径、连续性平滑损失与通道/时间稀疏截断既有积木重组，未为 `cats`、`ATS`、`OTS shortcut` 新建 `source_count: 1` 独立页）。针对纯多变量模型易受跨序列伪相关污染而通道独立（CI）骨干丢失跨通道交互的问题，CATS 将跨序列交互搬运至内部自造的 ATS 辅助通道上与原序列并行预测。实验在 9 个标准集（36 设定）取 28/36 最优，但平均相对 Repeat MSE 仅略优 ARM（43.9% vs 44.9%，PatchTST 55.4%），拉开差距集中在自建强耦合合成集 Multi20–200（56%–63% vs ARM 64%–78%）；消融呈强弱耦合反转——Multi 上去通道+时间稀疏最狠（158%）、去构造器异质性次之（146%）、去连续性损失（142%），ETTh2 反而是去 OTS shortcut 最狠（110% vs 其余 103%–105%），且配 Mean pooling 亦有效表明增益不在 MLP 容量。缺口：ATS 数量预先固定无法训练中自动扩展；本质无真实外部外生数据源；CATS 固定 $L_I=720$ 配时间截断而基线按 $\{96,192,336,720\}$ 调优，缺等算力对照且主表只报平均 MSE/MAE。
创建的页面：[[source-cats]]
更新的页面：[[source-timexer]]（补真实外部外生 vs 内部自造 ATS 同槽位互斥，source_count 5→6）, [[crosslinear]]（补同槽位互斥对照与 Links，source_count 4→5）, [[channel-independence]]（补 CI/CD 演进折衷与强弱耦合反转消融，source_count 21→22）, [[patchtst]]（补同槽位对比与窗口口径差异，source_count 18→19）, [[ltsf-linear]]（补 DLinear 插件宿主增益与输入口径对照，source_count 6→7）, [[index]]
ingest 报告：[[ingest-reports/2026-11-24-cats|WHY 报告]]


## [2026-11-24] ingest | Enhancing the Maximum Effective Window for Long-Term Time Series Forecasting (PIH)
Tier 2 轻量化入库（核心切片未见明确会议标识、仅 checklist 为 AAAI 模板，本仓库 OpenReview CCF-A 调研记录其录用于 NeurIPS 2025 Poster；基于 PatchTST + `MLP + Sigmoid` / `Gumbel-Sigmoid` 变分信息瓶颈加噪（IBF）+ Mamba 长程滤波与分块短序列 Transformer（HTM），未为 `pih`、`maximum-effective-window`、`IBF`、`HTM` 新建 `source_count: 1` 独立页）。针对长回看窗历史冗余诱发注意力摊薄与过拟合的问题，PIH 形式化定义最大有效窗口（MEW）并通过 IBF 与 HTM 联合推长有效窗口；在 $L=1024$ 下总体优于 PatchTST、Bi-Mamba 与 DLinear 且显存与耗时降为 PatchTST 的 $1/2\text{–}1/3$，但在短窗 $L=96$ 反而落后 PatchTST。Ablation 与边界：正文唯一消融仅给出柱/折线图而无数值表，无法量化拆出单个组件的精确掉点量级；对 PatchTST 的 MEW 扩张较温和（ETTh1/ECL $512\to 1024$、ETTm1 $1024\to 1440$，Traffic/ETTh2 基本持平或触顶、Weather 拉长后 MSE 仍微升）；与 [[lookback-horizon-scaling]] / [[source-2606-27282-ltsf-linear-models|SearchCast]]（按单序列-单步长搜索最优 $L^*$ 且可呈负斜率）形成视角张力对照；缺 Exchange 数据集、统计显著性检验与 LLM/TSFM 基线，且 MEW 取整依赖离散粗网格。
创建的页面：[[source-pih]]
更新的页面：[[patchtst]]（补长窗滤波与 MEW 温和扩窗及 $L=96$ 落后瓶颈接力 Δ，source_count 19→20）, [[lookback-horizon-scaling]]（补架构滤波推长 MEW vs 逐序列步长幂律 $L^*$ 视角张力，source_count 2→3）, [[source-2606-27282-ltsf-linear-models]]（补 SearchCast 跨源视角张力与去正文中开篇章节坐标，source_count 1→2）, [[information-bottleneck-principle]]（补长程时序窗口滤波 `Gumbel-Sigmoid` 同构应用，source_count 1→2）, [[mamba]]（补 Mamba 长程滤波 + 分块 Transformer 跨槽位正交混合，source_count 5→6）, [[index]]
ingest 报告：[[ingest-reports/2026-11-24-pih|WHY 报告]]


## [2026-11-27] maintenance | Issue #5 全批次重写与独立盲审（45 页）
按升级后的「`lint.py` 硬结构 + 独立只读 LLM 盲审」流程，在分支 `fix/issue-5-reingest` 上完成 SearchCast 组（5 页）、2026-11-24 全批次 27 篇论文（含 8 组 Tier 1 机制/实体页）及 E 类 5 篇被跨页污染旧摘要页的重写、盲审与收口。修复一源一页跨页污染、开篇免责与审计挑刺、公式与工程数字堆砌、三位小数流水账、图谱重复与裸链接，并顺带纠偏多处原文事实误差（XLinear 显存降幅与 GT 消融方向、SLiDE 11 指标实例口径、MixLinear 3.5 节敏感性归属、PIH 触顶数据集归属、SearchCast 通道归属与 Stage 2 `aligned` 语法）。全批 45 页经 `scripts/lint.py --text --fail-on-severe` 复验均为 0 severe / 0 warn。
更新的页面：[[source-2606-27282-ltsf-linear-models]], [[searchcast]], [[lookback-horizon-scaling]], [[trailing-fraction-local-normalization]], [[grouped-hyperparameter-search]], [[source-pesd-tsf]], [[source-dsr-tsf]], [[source-posttime]], [[source-volarm]], [[source-alio]], [[source-fev-bench]], [[fev-bench]], [[source-timesx]], [[timesx]], [[source-tirex]], [[tirex]], [[source-timer-xl]], [[timer-xl]], [[source-doublecast]], [[doublecast]], [[source-baguan-ts]], [[baguan-ts]], [[source-slide]], [[slide]], [[source-timebridge]], [[timebridge]], [[source-cats]], [[source-time-imm]], [[source-dmmv]], [[source-timeseed]], [[source-tadiff]], [[source-xlinear]], [[source-cometnet]], [[source-horai]], [[source-timebase]], [[source-tailfix]], [[source-renf]], [[source-sonnet]], [[source-mixlinear]], [[source-pih]], [[source-frets]], [[source-sparsetsf]], [[source-time-mmd]], [[source-timexer]], [[source-whatif-tsf]]


## [2026-11-30] ingest | Continuous Horizon Forecasting
Tier 1 入库（arXiv:2611.13228v1，Amazon Forecasting Science / UC Berkeley / MBZUAI；具备独立数学结构与复杂度改写）。针对传统多步预测中递归误差累积、逐步长直接高方差及多步向量法锁死离散网格且解码参数随步长膨胀的问题，论文以步长轴测度积分统一 REC/DIR/MS/CH 四类策略，提出 DeepONet 式可分离双线性算子 $\theta(y_{:t})^\top\phi(h)$ 使基矩阵离线可缓存、单点查询降至 $O(1)$，并在可分离得分协方差与严格凸相关核假设下证明方差占优 $V_{\mathrm{CH}}(h)<V_{\mathrm{MS}}(h)<V_{\mathrm{DIR}}(h)$ 及区间内通用逼近（周期外推限于严格周期过程）。作者在 16 个 M-series 数据集与四类编码器上报告约三分之二组合略优于多步向量法且长步长优势扩大，高斯过程模拟验证内插与匹配基外推；但真实基准仅在整数网格使用纯查表基，收益主因低秩解码参数共享与等参数下多步法输出头挤占编码器宽度，且 M4 Daily 四类骨干全部落后、部分 M1/Tourism 逊于统计基线、未验证真实不规则采样或协变量。
创建的页面：[[source-continuous-horizon-forecasting]], [[continuous-horizon-forecasting]]
更新的页面：[[direct-forecast]]（扩展范式对照矩阵并对齐 DF=MS 术语口径，source_count 9→10）, [[ar-vs-nar-decoding]]（决策轴表增连续步长算子行与演进取舍，source_count 7→8）, [[nbeatsx]]（补固定网格基展开到连续步长算子同构与演化，source_count 1→2）, [[implicit-neural-representation]]（补时间序列连续步长查询跨领域同构，source_count 1→2）, [[index]]
ingest 报告：[[ingest-reports/2026-11-30-continuous-horizon-forecasting|WHY 报告]]


## [2026-11-30] ingest | LatentTSF: From Observations to States — Latent Time Series Forecasting
Tier 2 轻量化入库（ICML 2026 / PMLR 306，arXiv:2602.00297；模型无关的两阶段冻结自编码潜空间训练包装，未新建独立 `entity`/`technique` 页，汇总至 [[latent-space-future-state-prediction]]）。针对观测空间点态回归诱发内部隐表征时间跳变与频谱失真（Latent Chaos）的问题，LatentTSF 首阶段预训练并冻结逐时刻两层编码/一层解码 MLP 自编码器构建静态潜流形，次阶段将既有预测骨干通道维换为潜维并仅在潜空间以 MSE 与矩阵级 Frobenius 余弦对齐联合监督（关闭训练期观测域解码损失）。6 基准 × 6 骨干共 36 组对照中 35 组平均误差优于观测空间原版且有效秩与时间连续性同步提升；消融证实主涨点来自冻结潜流形预测本身而非观测域余弦对齐，端到端联合训练或开启观测域解码损失均恶化精度；负结果与缺口为 Traffic+DLinear 略逊原版、高维集受显存限未测 $D>C$ 扩展，及未系统对比两阶段训练耗时。
创建的页面：[[source-2602-00297-latenttsf]]
更新的页面：[[latent-space-future-state-prediction]]（升为双源页并建 LatentTSF vs WorldTS 二维对照表，source_count 1→2）, [[worldts]]（补同槽位阶段顺序对照与证据三行判词收口，source_count 1→2）, [[world-model]]（补 LatentTSF 迁移条目，source_count 2→3）, [[direct-forecast]]（补跨槽位正交包装与非似然方法二维矩阵，source_count 10→11）, [[jepa]]（补冻结 AE 防塌缩关联，source_count 5→6）, [[ltsf-linear]]（补 DLinear 包装结果与演进对照矩阵，source_count 7→8）, [[index]]
ingest 报告：[[ingest-reports/2026-11-30-latenttsf|WHY 报告]]


## [2026-11-30] ingest | Bridging Past and Future: Distribution-Aware Alignment for Time Series Forecasting (TimeAlign)
Tier 2 轻量化入库（ICLR 2026，arXiv:2509.14181v4，Tsinghua / UIC / DAMO Academy / Dartmouth；基于实例归一化 + 分块线性嵌入 + 残差 MLP + 反归一化，训练期增设参数独立的未来自重构分支作截断梯度锚点，以线性投影、`GELU` 平滑边距局部余弦与特征协方差外积 $L_1$ 矩阵及逆比例动态加权对齐中间隐态，推理期丢弃重构支路零开销，未为其内部积木新建独立 `technique` 页）。作者报告低开销下在 6/8 标准长程基准上优于强基线（较次优 MSE/MAE 均降约 3%/5%），接入 DLinear 与 iTransformer 作插件多数设定降幅约 1%–4%；消融显示全去对齐退化最大、全局特征协方差对齐贡献大于局部余弦对齐，但无对齐主干本身已接近强基线且主实验搜索了回看窗口长度，ETTh1/ETTh2 未超越强基线，iTransformer 插件在 Weather/Solar 退化。
创建的页面：[[source-timealign]]
更新的页面：[[latent-space-future-state-prediction]]（并入 TimeAlign 单阶段独立重构 vs LatentTSF/WorldTS 二维矩阵对比，source_count 2→3）, [[instance-normalization]]（重构为 4 轴二维对照矩阵并补入 TimeAlign 瓶颈接力 $\Delta$，source_count 12→13）, [[direct-forecast]]（合并训练目标与表示校准二维矩阵，source_count 11→12）, [[distdf]]（矩阵化并补入 ICLR 2026 零推理开销分布感知跨槽位正交对照，source_count 5→6）, [[worldts]], [[world-model]], [[jepa]]（将原有纯文本 TimeAlign 补全为内链）, [[index]]
ingest 报告：[[ingest-reports/2026-11-30-timealign|WHY 报告]]


## [2026-11-30] ingest | HEPA: Horizon-Conditioned Event Predictive Architecture
Tier 2 轻量化入库（arXiv:2605.11130v4, 2026-06，PDF 页脚标 Preprint，用户著录为 ICML26 Poster；ETH Zurich / Forgis / University of Vienna；组合实例归一化、分块因果 Transformer、LeJEPA 权重共享+SIGReg 与离散时间生存分析，未新建子模块独立 `technique` 页）。针对剩余寿命（RUL）与异常检测割裂、故障标注稀缺及数值重建易耗费容量拟合噪声的问题，HEPA 在潜空间预训练步长条件未来窗口预测以提取前兆并借 SIGReg 防塌缩，下游冻结编码器仅微调约 198K 参数的预测器与线性风险头输出单调累积事件概率曲面。14 项基准中全量 h-AUROC 有 10 项优于基线，长前兆任务上预训练损失与排序表现负相关；但 2% 标注高保留率集中于生命周期数据（全库 10% 标注优势数降至 6/14），作用在累积概率曲面上的正样本加权 BCE 扭曲概率校准，主对比未单列子模块独立消融，且在无前兆突变、局部通道异常（MBA、BATADAL）、缓漂集（SMAP、ETTm1）及 C-MAPSS 原生 RMSE 上弱于专用基线。
创建的页面：[[source-2605-11130-hepa]]
更新的页面：[[latent-space-future-state-prediction]]（并入 HEPA 为第四分支并按两条设计轴重构，source_count 3→4）, [[jepa]]（补时序事件预测延伸与受限边界，source_count 6→7）, [[lejepa]]（补跨领域延伸与检查点消融实证，source_count 1→2）, [[index]]
ingest 报告：[[ingest-reports/2026-11-30-2605-11130-hepa|WHY 报告]]


## [2026-12-13] ingest | MIGC-CMamba: Cross-Domain Mamba with Multi-Scale Imaging and Granular-Ball Computing for Traffic Flow Prediction
Tier 2 轻量化入库（WWW 2026）。将交通流量序列绘制为多尺度灰度热图送入视觉 Mamba 主干并与原始序列 Mamba 支路融合，空间侧以粒球聚类基于邻接相似度构建多粒度簇级图与原图并行做 Chebyshev 卷积，再以 BatchNorm 缩放因子门控完成通道级时空互补；四真实路网单步预测多数优于五类基线（PeMS-Bay RMSE 相对降约 34%），缺口为仅测单步、消融仅单数据集且未比推理时延。
创建的页面：[[source-migc-cmamba]]
更新的页面：[[traffic-forecasting]]（补入 Mamba / SSM-Based 跨槽位正交条目，source_count 72→77）, [[traffic-forecasting-architecture-trends]]（补入图先验与数据驱动折中路线，source_count 68→71）, [[dst-mamba]]（补相关页面对照）, [[index]]
ingest 报告：[[ingest-reports/2026-12-13-migc-cmamba|WHY 报告]]


## [2026-12-13] ingest | HUTFormer: Hierarchical U-Net Transformer for Long-Term Traffic Forecasting
Tier 2 轻量化入库。面向 1 天（288 步）长视距交通预测，以分段投影加传感器/日内/星期三路可学习嵌入替代图卷积，编码器以窗口自注意力与分段合并构造多尺度表征，解码器以跨尺度交叉注意力两阶段冻结细化；四交通数据集 1–24 h 六视距优于 STGNN 与 LSTF 基线，消融显示主要增益来自空间与周期嵌入及层级结构，缺口为消融仅覆盖单个数据集且 Crossformer 未完成交通主表对比。
创建的页面：[[source-hutformer]]
更新的页面：[[traffic-forecasting]]（补入 Transformer-Based 长视距交通条目）, [[large-scale-spatial-temporal-graph]]（补无结构方法条目，source_count 9→13）, [[traffic-forecasting-architecture-trends]]（补矛盾二长视距对照）, [[lstf]]（补长视距交通关联，source_count 6→7）, [[index]]
ingest 报告：[[ingest-reports/2026-12-13-hutformer|WHY 报告]]


## [2026-12-13] ingest | STID: Spatial-Temporal Identity: A Simple yet Effective Baseline for Multivariate Time Series Forecasting
Tier 1 经典基线一手入库（CIKM 2022）。针对多元时序在空间与时间维的样本不可区分性，STID 为每个传感器、日内时刻槽与周内星期分配可训练身份查表嵌入，拼入历史窗口线性投影后过三层残差 MLP 与线性回归头，无需图传播即在 5 个数据集上与同代强 STGNN 持平或略优且单轮训练快约一个量级；消融确认空间身份是主要涨点来源，缺口为传感器集合固定且不适用新增节点迁移。
创建的页面：[[source-stid]]
更新的页面：[[stid]]（补入一手出处机制与分阶段 aligned 数据流，source_count 7→8）, [[traffic-forecasting]]（新增 Identity-Injection / Graph-Free MLP 小节）, [[large-scale-spatial-temporal-graph]]（补空间标识一手出处与开销）, [[traffic-forecasting-architecture-trends]]（补线性化旁证）, [[over-smoothing-in-gnns]]（补输入端绕开图传播对照，source_count 4→5）, [[index]]
ingest 报告：[[ingest-reports/2026-12-13-stid|WHY 报告]]


## [2026-12-13] ingest | CompactST: Scalable Pre-Training of Compact Urban Spatio-Temporal Predictive Models on Large-Scale Datasets
Tier 2 轻量化入库（PVLDB 2025）。以约三十万参数实现多域城市时空预训练：通过域级与逐节点 Top-1 路由两级实例归一化剥离分布异质性，采用多尺度 MLP 混合与无参数图移位，并将目标域私有通道门控与 $O(N)$ 低秩节点混合推迟到微调期；5% 少样本与零样本下逼近或微超大型基础模型，消融表明涨点主要来自逐节点归一化而非多尺度融合，缺口为未见域收益显著小于见域。
创建的页面：[[source-compactst]]
更新的页面：[[spatio-temporal-foundation-model]]（补轻量容量轴对比，source_count 18→19）, [[spatio-temporal-foundation-model-landscape]]（补问题 2 归一化路线延伸，source_count 12→13）, [[traffic-forecasting]]（新增 Compact Multi-Domain Pre-Training 小节）, [[large-scale-spatial-temporal-graph]]（补微调期 $O(N)$ 节点混合）, [[index]]
ingest 报告：[[ingest-reports/2026-12-13-compactst|WHY 报告]]


## [2026-12-13] ingest | STemDist: Effective Dataset Distillation for Spatio-Temporal Forecasting with Bi-dimensional Compression
Tier 2 轻量化入库（arXiv 2026）。同时压缩数据集的时间步与监测位置数：用参数共享且位置数无关的单头自注意力位置编码器替代按索引学习的嵌入，结合 K-means 位置聚类压缩蒸馏规模，再以每轮随机位置子集梯度匹配补回空间相关性；同等压缩率下训练速度最多提升约 6 倍、显存最多省约 8 倍且误差最多降约 12%，缺口为蒸馏耗时仍慢于轨迹匹配法且地理约束聚类未见明显收益。
创建的页面：[[source-stemdist]]
更新的页面：[[large-scale-spatial-temporal-graph]]（补数据侧双维压缩正交路线）, [[traffic-forecasting]]（新增 Dataset Distillation 小节）, [[index]]
ingest 报告：[[ingest-reports/2026-12-13-stemdist|WHY 报告]]


## [2026-12-13] ingest | DynAGS: Dynamic Localisation of Spatial-Temporal Graph Neural Network
Tier 2 轻量化入库（NeurIPS 2025）。针对自适应时空图网络在分布式部署中的跨节点通信瓶颈与静态稀疏掩码难适应分布漂移的矛盾，各节点仅基于自身池化分块残差历史与当前观测的时序交叉注意力逐时间步本地生成稀疏掩码（Hard Concrete + $L_0$ 正则）与时变图增量；九数据集上同剪枝率误差低于静态对照 AGS，99.5% 剪枝下通信量低约 40 倍而精度相当，代价是本地计算开销略高。
创建的页面：[[source-dynags]]
更新的页面：[[traffic-forecasting]]（补动态图局部化条目，source_count 77→79）, [[large-scale-spatial-temporal-graph]]（补结构感知稀疏化条目，source_count 13→14）, [[meta-dynamic-graph]]（补局部通信优化对照，source_count 1→2）, [[index]]
ingest 报告：[[ingest-reports/2026-12-13-dynags|WHY 报告]]


## [2026-12-13] ingest | When to Trust Memory: Retrieval-Guided Probabilistic Spatiotemporal Forecasting under Distribution Shift
Tier 2 轻量化入库（arXiv 2026）。将检索相似度与检索目标离散度用作逐样本漂移程度信号，在线门控「低秩可分离仿射校准检索先验」与「当前观测 + 偏差残差」两支高斯分布预测并输出分层高斯混合；CAMELS/PEMS/ENERGY 上点精度与概率指标（CRPS/ES）优于八类概率基线，消融表明主要涨点来自偏差感知分支与检索离散度信号而非单纯复用记忆，缺口为消融仅在 ENERGY 单集且未验证记忆库缺失冷启动。
创建的页面：[[source-when-to-trust-memory]]
更新的页面：[[retrieval-augmented-spatio-temporal-forecasting]], [[spatio-temporal-ood-learning]], [[stationarity-aware-retrieval]]（source_count 1→2）, [[ood-generalization]], [[generative-time-series-forecasting]], [[index]]
ingest 报告：[[ingest-reports/2026-12-13-when-to-trust-memory|WHY 报告]]


## [2026-12-13] ingest | STRAP: Spatio-Temporal Pattern Retrieval for Out-of-Distribution Generalization
Tier 2 轻量化入库（NeurIPS 2025）。针对流式时空图的空间、时间与联合分布漂移，将历史模式外置为空间/时间/时空三路键值库（键为手工拓扑与信号统计描述子，值为冻结预训练骨干均值池化表征），推理按 RBF 相似度检索前 $k$ 条并与当前分支凸组合；三数据集四骨干误差优于四类连续学习基线（个位数百分比提升），空间库与曲率键贡献最大，缺口为 Air-Stream MAPE 仅持平回放基线且未展开超参敏感性与检索开销对比。
创建的页面：[[source-strap]]
更新的页面：[[retrieval-augmented-spatio-temporal-forecasting]]（source_count 7→9）, [[spatio-temporal-ood-learning]]（source_count 7→9）, [[ood-generalization]]（source_count 5→7）, [[spatio-temporal-retrieval-store]]（source_count 1→2）, [[index]]
ingest 报告：[[ingest-reports/2026-12-13-strap|WHY 报告]]


## [2026-12-13] ingest | STACI: Spatio-Temporal Aleatoric Conformal Inference
Tier 2 轻量化入库（NeurIPS 2025）。面向时空场插值，先用坐标多层感知机隐特征拼入随机傅里叶特征构建非平稳核，再由 SVGD 粒子变分训练多副本网络输出均值与未校准工作方差，最后在标准化时空距离 $K$ 近邻上执行局部共形校准区间；百万级数据集上精度与局部平稳 GP 混合相当而耗时约三分之一，局部共形使区间分数减半并保持覆盖率，缺口为消融无逐组件移除且真实数据仅单月单显著性水平。
创建的页面：[[source-staci]]
更新的页面：[[conformal-prediction]]（source_count 2→3）, [[spatio-temporal-decoupling]]（source_count 1→2）, [[bayesian-conformal-prediction]]（source_count 0→1）, [[index]]
ingest 报告：[[ingest-reports/2026-12-13-staci|WHY 报告]]


## [2026-12-13] ingest | STUP: Spatial–temporal uncertainty-aware graph networks for promoting accuracy and reliability of traffic prediction
Tier 2 轻量化入库（ESWA 2024）。将不确定性拆为静态同方差（时空嵌入初始化）与动态异方差（与交通隐状态共享时空图卷积与全局自注意力算子同步演化，配合 GRU 门控互校），并以误差驱动方差下界约束与高斯 NLL 联合训练；五数据集上点误差低于所比基线且经验覆盖率约 94%–95%，消融显示涨点主要来自时空嵌入与约束损失而非高斯基初始化，缺口为个别数据集 MAE 略逊且未测突发事故与跨路网迁移。
创建的页面：[[source-stup]]
更新的页面：[[traffic-forecasting]], [[error-based-uncertainty-estimation]]（source_count 2→3）, [[kalmannet-uncertainty-modeling]]（source_count 1→2）, [[generative-time-series-forecasting]]（source_count 21→23）, [[index]]
ingest 报告：[[ingest-reports/2026-12-13-stup|WHY 报告]]


## [2026-12-13] ingest | Quantifying Uncertainty in Deep Spatiotemporal Forecasting
Tier 2 横评基准（KDD 2021）。将 Bootstrap、分位数回归、样条分位数回归、MIS 回归、MC Dropout 与 SG-MCMC 六种频率派和贝叶斯不确定性量化装配接入同一时空骨干并用平均区间分数（MIS）统一评测；贝叶斯后验采样均值误差最低而频率派区间覆盖更充分，点误差与区间质量并不同向，缺口为横评未包含免分布假设的共形校准。
创建的页面：[[source-quantifying-uncertainty-st]], [[spatiotemporal-uncertainty-quantification]]
更新的页面：[[traffic-forecasting]]（source_count 79→80）, [[conformal-prediction]]（source_count 3→4）, [[error-based-uncertainty-estimation]]（source_count 3→4）, [[index]]
ingest 报告：[[ingest-reports/2026-12-13-quantifying-uncertainty-st|WHY 报告]]


## [2026-12-13] ingest | IFNMTPP: Rare-Mark-Aware Next-Event Prediction for Marked Temporal Point Processes
Tier 2 轻量化入库（ICLR 2025 投稿）。针对高频标记挤占稀疏高影响事件预测的问题，把两个反常积分合并为单条尾部积分并用非负权重单调神经网络直接拟合，无需数值积分或预设闭式分布即可一次前向求标记概率与二分逆变换采样；各标记时间误差低于所对比基线且计算耗时降一至两个数量级，缺口为稀疏标记分类 F1 仍偏低且缺少组件级消融。
创建的页面：[[source-ifnmtpp]]
更新的页面：[[generative-time-series-forecasting]]（source_count 23→24）, [[non-gaussianity]]（source_count 1→2）, [[index]]
ingest 报告：[[ingest-reports/2026-12-13-ifnmtpp|WHY 报告]]


## [2026-12-13] ingest | UniTraj: Learning a Universal Trajectory Foundation Model from Billion-Scale Worldwide Traces
Tier 2 轻量化入库（NeurIPS 2025）。构建 245 万条全球 GPS 轨迹（WorldTrace），剥离路网与 POI 语义仅留经纬度与时间戳，通过长度自适应等间隔重采样与多形态序列掩码在 RoPE 编码器-解码器上预训练；微调恢复误差全测数据集最低、部分区域零样本达标，消融证明主要涨点来自数据重采样而非掩码形态，缺口为未对比地域先验表示学习基线且极不规则采样集零样本未胜过专用基线。
创建的页面：[[source-unitraj]]
更新的页面：[[spatio-temporal-foundation-model]]（source_count 19→22）, [[spatio-temporal-foundation-model-landscape]]（source_count 14→15）, [[road-network-representation-learning]]（source_count 1→4）, [[bigcity]]（source_count 1→3）, [[intersection-trajectory-prediction]]（source_count 2→3）, [[index]]
ingest 报告：[[ingest-reports/2026-12-13-unitraj|WHY 报告]]


## [2026-12-13] ingest | TrajMamba: An Efficient and Semantic-rich Vehicle Trajectory Pre-training Model
Tier 2 轻量化入库（NeurIPS 2025）。采用运动学特征与分支交互驱动的双支路 Mamba2 编码器，将路段/POI 文本语义退至预训练期作 InfoNCE 对比对齐教师，并由教师蒸馏约束点级保留掩码以压缩高频冗余点；两城三下游任务精度优于九个基线且体积与嵌入耗时降一个量级，缺口为消融仅覆盖单集、未对比语言模型基线且跨城不可迁移。
创建的页面：[[source-trajmamba]]
更新的页面：[[road-network-representation-learning]], [[spatio-temporal-foundation-model]], [[selective-ssm]]（source_count 4→5）, [[mamba]]（source_count 6→7）, [[index]]
ingest 报告：[[ingest-reports/2026-12-13-trajmamba|WHY 报告]]


## [2026-12-13] ingest | TrajCogn: Leveraging LLMs for Cognizing Movement Patterns and Travel Purposes from Trajectories
Tier 2 轻量化入库（arXiv 2024）。将轨迹经地图匹配、路段与时段查表加一维卷积后，通过以移动模式形容词为锚点的多头点积注意力投影入冻结 GPT-2 词义空间，拼接起终点 POI 混合提示配合 LoRA 与双向交叉重建预训练统一三类单城任务；成都、西安两城指标优于对比基线，但涨点主因在于交叉重建预训练且计算与参数开销高于轨迹专用模型。
创建的页面：[[source-trajcogn]]
更新的页面：[[bigcity]], [[spatio-temporal-foundation-model]], [[road-network-representation-learning]], [[spatio-temporal-reasoning]]（source_count 1→2）, [[index]]
ingest 报告：[[ingest-reports/2026-12-13-trajcogn|WHY 报告]]


## [2026-12-13] ingest | PLMTrajRec: A Scalable and Generalizable Trajectory Recovery Method with Pre-trained Language Models
Tier 2 轻量化入库（NeurIPS 2025）。针对稀疏—稠密配对稀缺、采样间隔变化及缺失点路况不可观测问题，采用冻结 BERT + 注意力 LoRA，以自然语言间隔提示、统一目标时间轴占位对齐及二维区域车流时空卷积+前后点时间指数插值补全路况；成都/波尔图四数据集三档间隔路段命中率与位置误差优于十二个基线，消融证实双向预训练语言表征贡献核心基础增益，缺口为波尔图小图逐间隔微调增益近零且总参数高于轻量基线数倍。
创建的页面：[[source-plmtrajrec]], [[trajectory-representation-and-generation]]
更新的页面：[[spatio-temporal-foundation-model]]（source_count 22→23）, [[bigcity]]（source_count 3→4）, [[road-network-representation-learning]]（source_count 4→6）, [[index]]
ingest 报告：[[ingest-reports/2026-12-13-plmtrajrec|WHY 报告]]


## [2026-12-13] ingest | Diff-RNTraj: A Structure-aware Diffusion Model for Road Network-constrained Trajectory Generation
Tier 2 轻量化入库（IEEE TKDE 已录用）。将离散路段换成预训练嵌入表并与连续移动比例拼成连续张量，以 WaveNet 式空洞一维残差卷积跑标准连续 DDPM，采样端余弦检索还原路段并对真实转移图不连通相邻点施加惩罚；波尔图/成都两城生成轨迹分布距离最低且连通率最高，缺口为仅测固定 15/30 秒间隔且缺条件引导下的异常判别能力。
创建的页面：[[source-diff-rntraj]]
更新的页面：[[diffusion-model]]（source_count 31→33）, [[road-network-representation-learning]], [[index]]
ingest 报告：[[ingest-reports/2026-12-13-diff-rntraj|WHY 报告]]


## [2026-12-13] ingest | HELIX: Hybrid Encoding with Learnable Identity and Cross-dimensional Synthesis for Time Series Imputation
Tier 2 轻量化入库（ICML 2026）。针对重度缺失下零填充导致跨特征注意力退化问题，将逐特征可学习身份嵌入与零填充值、正弦时间编码及掩码拼接提供取值无关兼容先验，配以并行时间/特征注意力、跨维交叉注意力与四支路等权融合；5 数据集 21 缺失设置下平均排名第一且参数约 800K，消融表明身份嵌入贡献主要涨点，缺口为按缺失模式分别训练且未与扩散插补同台。
创建的页面：[[source-helix]]
更新的页面：[[mts-imputation-taxonomy]]（source_count 5→6）, [[imputeformer]]（source_count 8→9）, [[stid]]（source_count 8→9）, [[mask-aware-imputation-no-prefilling]]（source_count 1→2）, [[index]]
ingest 报告：[[ingest-reports/2026-12-13-helix|WHY 报告]]


## [2026-12-13] ingest | LLaDA: Large Language Diffusion Models
Tier 1 机制级入库（arXiv 2025）。以随机遮挡比例 $t\in(0,1]$ 的吸收态前向掩码、无因果掩码双向 Transformer 并行预测及仅遮挡位 $1/t$ 加权交叉熵（似然上界）构建掩码扩散语言模型，2.3T token 从零预训练至 8B 并做 SFT；受控计算预算上持平自建自回归基线，15 项基准整体与 LLaMA3 8B 同档并破除反转诅咒，缺口为正文缺逐组件消融、未做 RL 对齐且缺 KV cache。
创建的页面：[[source-llada]], [[masked-diffusion-language-model]]
更新的页面：[[continuous-diffusion-language-model]]（source_count 1→2）, [[masked-generative-modeling]]（source_count 2→3）, [[diffusion-model]], [[bert]]（source_count 1→2）, [[index]]
ingest 报告：[[ingest-reports/2026-12-13-llada|WHY 报告]]


## [2026-12-13] ingest | MuonSSM: Orthogonalizing State Space Models for Sequence Modeling
Tier 2 轻量化入库（ICML 2026）。针对选择性 SSM 一阶秩一记忆更新引起的奇异值谱塌缩与梯度沿时间衰减，在记忆写入端引入指数移动平均动量与单步五次多项式 Newton–Schulz 近似正交化，并通过分块仿射递推保持并行 scan 线性复杂度；170M 语言模型与时序任务获稳定增益且容量对齐实验归因于优化几何，缺口为视觉任务提升微弱且未验证更大参数规模。
创建的页面：[[source-muonssm]]
更新的页面：[[muon-optimizer]]（source_count 3→4）, [[gradient-orthogonalization]]（source_count 1→2）, [[selective-ssm]]（source_count 5→6）, [[mamba]]（source_count 7→8）, [[index]]
ingest 报告：[[ingest-reports/2026-12-13-muonssm|WHY 报告]]


## [2026-12-13] ingest | Memory Caching: RNNs with Growing Memory
Tier 2 轻量化入库（arXiv 2026）。针对循环模型固定状态容量在长上下文与检索上的瓶颈，在不改递推的前提下于段边界保存记忆快照，并以求和、上下文门控、参数插值（记忆汤）或 MoE 式 Top-$k$ 段路由聚合历史记忆，把复杂度置于 $O(NL)$ 区间；在 SWLA、DLA、Titans 上语言建模、常识推理及 NIAH 一致改进，缺口为检索类任务仍逊于 Transformer、未与 KV cache 压缩同台且消融只在 Titans 上完成。
创建的页面：[[source-memory-caching]]
更新的页面：[[kv-cache-compression]]（source_count 10→11）, [[linear-attention-rnn-form]]（source_count 2→3）, [[selective-ssm]]（source_count 6→7）, [[index]]
ingest 报告：[[ingest-reports/2026-12-13-memory-caching|WHY 报告]]


## [2026-12-13] ingest | FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning
Tier 1 机制级入库（arXiv 2023）。围绕 FlashAttention 在 A100 上仅达 25%–40% 理论峰值算力的瓶颈，将 softmax 归一化推迟到分块循环末尾并仅保存 logsumexp 以减少非矩阵乘运算，新增沿序列长度维并行提升占用率，并在 warp 内以 split-Q 取代 split-K 省去共享内存规约写回；A100 上注意力算子达前作 1.7–3.0×（前向最高 73% / 反向最高 63% 峰值，GPT 端到端 225 TFLOPs/s），缺口为三项改动无逐条消融、测速仅在 A100 且无模型质量指标。
创建的页面：[[source-flashattention-2]], [[flashattention-2]]
更新的页面：[[flash-attention]]（source_count 1→2）, [[paged-attention]]（source_count 1→2）, [[fast-weight-scaling-taxonomy]]（source_count 4→5）, [[index]]
ingest 报告：[[ingest-reports/2026-12-13-flashattention-2|WHY 报告]]


## [2026-12-13] ingest | Attention Sink Forges Native MoE in Attention Layers: Sink-Aware Training to Address Head Collapse
Tier 2 轻量化入库（arXiv 2026）。论文将分配给 sink token 的注意力权重读成对非 sink 输出的逐头隐式门控 $1 - A_{\text{sink}}$，使 Vanilla/Sink Attention 与 Gated Attention 在形式上同构为原生 MoE，并直接引入基于头重要性变异系数平方的负载均衡损失（微调阶段保留前 $m$ 个共享头避免 head pinning）；0.6B–2B 从头训练与 4B–8B LoRA 微调均同步改善头均衡度与下游指标，缺口为未做去 sink 与加门控间等算力对照及损失权重 $\lambda$ 敏感度消融。
创建的页面：[[source-attention-sink-native-moe]]
更新的页面：[[attention-sink]]（source_count 3→4）, [[sdpa-output-gating]]（source_count 1→2）, [[mixture-of-experts]]（source_count 23→24）, [[attention-entropy-collapse]], [[index]]
ingest 报告：[[ingest-reports/2026-12-13-attention-sink-native-moe|WHY 报告]]


## [2026-12-13] ingest | Inference-time Alignment in Continuous Space (SEA)
Tier 2 轻量化入库（NeurIPS 2025）。针对离散测试时对齐依赖候选池或受限于逐 token 近视搜索的局限，将 KL 正则化 RLHF 闭式最优分布视为关于整段回答的能量函数，把参考模型对数概率梯度与奖励模型梯度相加并在连续词表 logits 上执行多链朗之万动力学迭代，经直通估计器解码回文本；安全性（AdvBench 有害率 5.58% 对 Best-of-N-64 的 43.85%）与真实性领先、耗时同量级，缺口为多链探索本身贡献显著、平均奖励由同一奖励模型自评且实验止于 LLaMA-3 8B。
创建的页面：[[source-sea]]
更新的页面：[[kl-regularized-policy-optimization]]（source_count 1→2，confidence 升至 high）, [[test-time-policy-optimization]]（source_count 1→2）, [[latent-reasoning]]（source_count 3→4）, [[index]]
ingest 报告：[[ingest-reports/2026-12-13-sea|WHY 报告]]


## [2026-12-13] ingest | DAPO: An Open-Source LLM Reinforcement Learning System at Scale
Tier 1 机制级入库（arXiv 2025）。针对长 CoT RLVR 中 GRPO 出现的熵塌缩、全对/全错零梯度组、样本级平均偏置及截断噪声四类失效，对应采用非对称裁剪替代 KL 项、按组内正确率拒收并回填、token 级损失归约及超长缓坡软惩罚；Qwen2.5-32B 上 AIME 2024 avg@32 从 30 升至 50（步数约为 R1-Zero-Qwen 报道步数的一半），但累积消融显示主要跃升来自过滤截断与拒收零方差组，且为单基座单任务固定顺序累加验证。
创建的页面：[[source-dapo]], [[dapo]]
更新的页面：[[kl-regularized-policy-optimization]]（source_count 2→3）, [[flow-grpo]]（source_count 3→4）, [[grpo-for-forecasting]]（source_count 2→3）, [[on-policy-vs-off-policy]]（source_count 1→2）, [[index]]
ingest 报告：[[ingest-reports/2026-12-13-dapo|WHY 报告]]


## [2026-12-13] ingest | Direct Preference Optimization (DPO)
Tier 1 机制级入库（NeurIPS 2023）。针对 KL 正则化 RLHF 需先训练奖励模型再用 PPO 在线采样的长链路问题，将最优策略闭式解反解为隐式奖励，代入 Bradley-Terry 成对偏好模型后配分函数 $Z(x)$ 整体抵消，把偏好对齐简化为二元交叉熵，并借梯度中的 $\sigma(\hat r_l-\hat r_w)$ 权重抑制退化；TL;DR 摘要达约 61% 胜率（PPO 57%）、HH 对话超越参考标签，缺口为仅测至 6B 规模、HH 缺同源 PPO 对照且分布外仅一组新闻摘要。
创建的页面：[[source-dpo]], [[direct-preference-optimization]]
更新的页面：[[kl-regularized-policy-optimization]]（source_count 3→4）, [[on-policy-vs-off-policy]]（source_count 2→3）, [[dapo]]（source_count 1→2）, [[index]]
ingest 报告：[[ingest-reports/2026-12-13-dpo|WHY 报告]]


## [2026-12-14] ingest | DoFlow: Flow-based Generative Models for Interventional and Counterfactual Forecasting on Time Series
Tier 1 机制级升级入库（ICLR 2026，arXiv:2511.02137v2，补存 raw/doflow.txt 并按现行规范重写旧页）。在已知因果 DAG 上以逐节点 LSTM/GRU 拼接自身与父节点隐藏态、配逐节点独立 CNF 速度场并以直线插值 CFM 免仿真训练，统一观测推演、拓扑序干预预测、单调 SCM 下逐点可识别的反事实恢复及 Liouville 轨迹似然异常检测；合成干预误差明显低于改造强基线（RMSE 约 0.36–0.62 对 0.72–1.57）且独有加性与非加性反事实恢复，缺口为正文无任何消融实验、部分加性观测与纯观测基线持平或略逊且真实集定量结果在附录。
创建的页面：无（存量页面升级，补存 raw/doflow.txt）
更新的页面：[[source-doflow]]（按轻量骨架重写）, [[doflow]]（英文旧页升级为中文 Tier 1 分阶段数据流与三行判词，保留 TADiff 对照）, [[index]]
ingest 报告：[[ingest-reports/2026-12-14-doflow|WHY 报告]]


## [2026-12-14] ingest | K²VAE: A Koopman-Kalman Enhanced Variational AutoEncoder for Probabilistic Time Series Forecasting
Tier 1 机制级升级入库（ICML 2025 Spotlight，arXiv:2505.23017v3，补存 raw/k2vae.txt 并按现行规范重写旧页）。针对长程概率预测中的强非线性与多步采样误差累积及算力瓶颈，先将多变量分块词元经 MLP 提升至测量空间并以「one-step eDMD 局部伪逆 + 全局可学习矩阵」做有偏线性外推，再用仅编码器 Transformer 提取历史线性重构残差作为控制序列驱动可学习线性高斯卡尔曼滤波，以矩阵对称化与 Joseph 稳定形式输出过程协方差定义变分后验，最后单步重参数化解码为逐点独立高斯分布；ProbTS 基准上短程 CRPS/NMAE 较扩散基线 CSDI 降约 7.3%/14.5%、长程 9 个数据集均居首（较带高斯头 PatchTST 降约 20.9%/19.9%）且在所测 7 个生成基线中显存最低，缺口为短程 Electricity-S 与 Traffic-S（NMAE）次于 CSDI 或 TimeGrad、ETTm1-L 与 Koopa 处标准误重叠区间、Electricity-L 上 KalmanNet 贡献高于 KoopmanNet 且效率对比未纳点预测模型。
创建的页面：无（存量页面升级，补存 raw/k2vae.txt）
更新的页面：[[source-k2vae]]（按轻量骨架重写）, [[k2vae]]（升级为中文 Tier 1 四阶段数据流与三行判词，保留 VolaRM/SLiDE 对照）, [[probts]]（补瓶颈接力 Δ 并去重，source_count 2→3）, [[koopman-linearization-for-forecasting]]（对齐 v3 记号与 SLiDE 槽位口径并清备注）, [[generative-time-series-forecasting]]（移除单篇段改按正交轴入矩阵并修表头）, [[index]]
ingest 报告：[[ingest-reports/2026-12-14-k2vae|WHY 报告]]


## [2026-12-14] ingest | OmniCast: A Masked Latent Diffusion Model for Weather Forecasting Across Time Scales
Tier 1 机制级升级入库（NeurIPS 2025，arXiv:2510.18707v1，补存 raw/omnicast.txt 并按现行规范重写旧页）。针对自回归天气模型在 S2S 尺度的滚动误差累积与离散 VQ-VAE 在高通道气象场上的压缩失真，采用逐帧 16 倍连续空间 VAE 配 MAE 式双向掩码生成 Transformer 与逐 token 6 块 AdaLN 残差 MLP 扩散头，并在训练期前 10 帧施加指数衰减均方误差辅助监督、推理期按余弦进度时空随机分批解码；S2S 第 10/15 天后追平并超越 ECMWF-ENS 且中期提速约 16–20 倍，四项消融验证前十帧辅助监督与时空随机解掩码增益，缺口为短期前 10 天略逊强基线、S2S 未跑 GenCast/NeuralGCM、中期回退 2 步自回归且缺 VAE 重建与扩散步数消融；同步勘正既有概念页「2–3× 重建误差」与加速尺度口径。
创建的页面：无（存量页面升级，补存 raw/omnicast.txt）
更新的页面：[[source-omnicast]]（英文旧页重写为中文轻量骨架）, [[omnicast]]（升级为 Tier 1 四阶段数据流、MAR 对照与三行判词）, [[masked-autoregressive-model]]（补迁移关联，source_count 2→3）, [[weather-foundation-model]]（补跨尺度概率路线，source_count 4→5）, [[masked-generative-modeling]]（勘正压缩对比口径）, [[subseasonal-to-seasonal-forecasting]]（勘正 GenCast 加速尺度）, [[index]]
ingest 报告：[[ingest-reports/2026-12-14-omnicast|WHY 报告]]

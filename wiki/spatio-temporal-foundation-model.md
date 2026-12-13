---
title: "Spatio-Temporal Foundation Model"
type: concept
tags:
  - foundation-model
  - spatial-temporal
  - zero-shot
  - generalization
created: 2026-05-03
last_updated: 2026-12-13
source_count: 23
confidence: high
status: active
---

# Spatio-Temporal Foundation Model

A **spatio-temporal foundation model** is a large-scale pre-trained model designed for cross-city/cross-domain spatio-temporal prediction without requiring per-dataset training or fine-tuning[^src-most]. Unlike task-specific spatio-temporal models (e.g., [[stgcn|STGCN]], GWN) that are trained and evaluated on the same dataset, foundation models aim to capture universal spatio-temporal patterns transferable to unseen cities[^src-most].

## Motivation

Traditional spatio-temporal models face two deployment barriers[^src-most]:
1. **High cost**: Each new city requires collecting data, training a model from scratch, and tuning hyperparameters
2. **Poor generalization**: Models overfit to specific sensor topologies and fail on cities with different spatial configurations

Foundation models address both by pre-training once on diverse multi-city data and enabling zero-shot prediction on unseen cities[^src-most].

## Existing Models

### Pre-Foundation ST Pre-Training

Before the emergence of true foundation models, **[[gpt-st|GPT-ST]]** (NeurIPS 2023) pioneered the MAE pre-training paradigm for spatio-temporal graphs. It demonstrated that pre-trained representations can universally enhance diverse downstream STGNNs without architecture modification, but remained task-specific (per-dataset pre-training required)[^src-gpt-st]. [[std-mae|STD-MAE]] (IJCAI 2024) further developed this with spatial-temporal-decoupled masking[^src-2312-00516-std-mae].

### Mobile Network Domain

- **[[uomo|UoMo]]** (KDD 2025): First universal foundation model for mobile traffic forecasting, unifying short-term prediction, long-term prediction, and distribution generation under a transformer-based diffusion model with task-oriented masking and contrastive context alignment. Deployed in production on China Mobile's [[jiutian-platform|Jiutian platform]], achieving +25.3% served users and -40.7% equipment depreciation in live network optimization[^src-uomo]. From Tsinghua FIB Lab (same group as [[urbandit|UrbanDiT]], [[unist|UniST]], [[uniflow|UniFlow]]).
- **[[opencity|OpenCity]]** (2024): Transformer + GNN architecture with instance normalization for zero-shot traffic prediction. Uses TimeShift Transformer (PTTM + DTP dual attention) to decouple periodic and dynamic patterns, and Laplacian eigenvectors for spatial context encoding. Pre-trained on 21 datasets (151M observations), achieves zero-shot performance surpassing full-shot baselines on 4/6 test datasets. Three scales: 2M (mini), 5M (base), 26M (plus)[^src-opencity].
- **[[urbanpg|UrbanPG]]** (AAAI 2026): Prompt-backbone decoupled architecture with STCA linear attention (O(N·d²)), unifying large-scale, few-shot, and continual learning under one framework. Freeze general backbone, fine-tune/expand only personalized context prompts. SOTA on CA 8600 nodes with 48-72% efficiency gains over PatchSTG[^src-urbanpg].
- **[[urbandit|UrbanDiT]]** (NeurIPS 2025): Diffusion Transformer (DiT) backbone with unified prompt learning (time/frequency/spatial memory pools). Unifies grid-based and graph-based spatio-temporal data, supports 5 tasks (forward/backward prediction, temporal interpolation, spatial extrapolation, spatio-temporal imputation). Uses rectified flow for 25× inference acceleration. Zero-shot outperforms nearly all trained baselines[^src-urbandit].
- **[[unist|UniST]] (KDD 2024): First one-for-all grid-based spatio-temporal foundation model using MAE pre-training + knowledge-guided memory-based prompt learning. Single model covers 21 datasets (14 cities, 6 domains); zero-shot surpasses 1%-shot baselines on Crowd, though not uniformly across datasets (loses on BikeNYC/TaxiBJ)[^src-unist]. Same Tsinghua FIB Lab as [[urbandit|UrbanDiT]].
- **[[uniflow|UniFlow]]** (arXiv 2024): First unified grid+graph foundation model using pure Transformer + ST-MRA (Spatio-Temporal Memory Retrieval Augmentation). Four structured learnable memory pools store shared spatio-temporal patterns for cross-learning. 9 datasets (6 grid + 3 graph), 9.1% avg RMSE improvement. Same Tsinghua FIB Lab as UrbanDiT and UniST[^src-uniflow].
- **[[urbanfm|UrbanFM]]** (arXiv 2026): First scaling-centric ST foundation model with WorldST (100+ cities, 1B+ data points), MiniST (KD-Tree clustering tokenization), and minimalist factorized attention architecture. Achieves 39-70.2% zero-shot improvement over existing foundation models, surpasses full-shot experts. Imputation capability without any imputation training[^src-urbanfm].
- **[[factost|FactoST]]** (NeurIPS 2025 / arXiv 2026): Factorized two-stage STFM — Universal Temporal Pretraining (UTP, encoder-only, 11B+ time points) + Spatio-Temporal Adaptation (STA, lightweight adapter). First STFM to achieve linear O(N) complexity through complete stage-level factorization. 4 model scales (2.5M-30.4M), SOTA on few-shot/full-shot/zero-shot across 9 benchmarks. Same HKUST-GZ group (Yuxuan Liang) as UrbanFM[^src-factost].
- **[[source-compactst|CompactST]]** (PVLDB 2025): Compact multi-domain pre-training along the capacity/edge-budget axis (~300K parameters). Uses two-level instance normalization (domain + node-wise top-1 routed normalizers), multi-scale MLP mixing, and parameter-free graph shifts during pre-training, deferring target-specific prompts and $O(N)$ low-rank node mixing to fine-tuning; matches or slightly outperforms several larger STFMs (TimesFM/Timer/OpenCity) in zero-shot and 5% few-shot settings while remaining over two orders of magnitude smaller[^src-compactst].
- **[[source-unitraj|UniTraj]]** (NeurIPS 2025): Trajectory foundation model pre-trained on 2.45M worldwide OSM traces (WorldTrace) using length-adaptive & uniform resampling plus multi-pattern masked autoencoding with RoPE; strips POI and road-network priors to enable cross-city transfer across recovery, prediction, and classification[^src-unitraj].
- **[[source-trajmamba|TrajMamba]]** (NeurIPS 2025): Dual-branch Mamba2 vehicle trajectory pre-training that offloads road/POI text semantics into pre-training InfoNCE alignment and distillation-guided point pruning, avoiding runtime LLM cost while remaining single-city due to road-vocabulary mismatch[^src-trajmamba].
- **[[source-trajcogn|TrajCogn]]** (arXiv 2024): Pre-foundation single-city trajectory model freezing GPT-2 with LoRA and anchor-word cross-attention over road-segment lookups and POI prompts, requiring per-city segment vocabulary reconstruction[^src-trajcogn].
- **[[source-plmtrajrec|PLMTrajRec]]** (NeurIPS 2025): Freezes BERT with LoRA and dual prompts (natural-language sampling-interval text + spatio-temporal grid flow convolution) for road-network trajectory recovery, demonstrating robustness to unseen sampling intervals while remaining single-city[^src-plmtrajrec].
- Cross-paper trajectory synthesis: see [[trajectory-representation-and-generation|轨迹表征、恢复与生成路线对照]].
- **[[urbangpt|UrbanGPT]]** (KDD 2024): First spatio-temporal LLM using Vicuna-7b + instruction-tuning paradigm. Encoder uses multi-level gated dilated convolution (no graph), spatial reasoning delegated to LLM via textual POI descriptions. Processes one sensor at a time, making it computationally expensive (7B parameters, 174s inference)[^src-urbangpt].
- **[[urbanmind|UrbanMind]]** (KDD 2025): Extends the LLM-based ST paradigm with multifaceted dynamics learning. Core innovations: (1) Muffin-MAE — dual-encoder masked autoencoder with temporal/spatial/global masking that captures inter-correlations across multiple urban dynamics (speed, inflow, demand); (2) selective LLaMA3 fine-tuning — frozen early layers, query-only update in later layers; (3) test-time adaptation — masked reconstruction module that shares layers with predictor, adapting to distributional shifts at inference. SOTA zero-shot across 9 urban dynamics datasets (3 cities × 3 dynamics), 8.5% MAE improvement over UrbanGPT in cross-city transfer, ~33-47% MAE reduction on multiple tasks[^src-urbanmind].
- **Pangu-Weather / Fengwu**: Weather-specific foundation models on Euclidean grids[^src-most].
- **[[weathergfm|WeatherGFM]]** (ICLR 2025): Paper-proposed first *weather generalist* foundation model. Unlike grid forecasters such as Pangu-Weather/Fengwu, it unifies 10+ heterogeneous weather understanding tasks (forecasting, super-resolution/downscaling, image translation, post-processing) within a single plain-ViT model via [[weather-prompt|weather prompts]] and [[mixed-modal-masked-image-modeling|mixed-modal masked image modeling]]. Represents the "task-unification + in-context" route in the weather domain, analogous to [[unist|UniST]]/[[urbandit|UrbanDiT]] in the urban domain; demonstrates generalization to unseen (OOD) tasks[^src-weathergfm].

### Continuous Learning / Continual Adaptation
- **[[urbanpg|UrbanPG]]** (AAAI 2026): Prompt-backbone decoupled architecture with STCA linear attention (O(N·d²)), unifying large-scale, few-shot, and continual learning under one framework. Freeze general backbone, fine-tune/expand only personalized context prompts. SOTA on CA 8600 nodes with 48-72% efficiency gains over PatchSTG[^src-urbanpg].
- **[[stbp|STBP]]** (ICLR 2026): Fixed general backbone + incrementally expanding [[contextual-pattern-bank|contextual pattern bank]] for continual spatio-temporal forecasting. After initial joint training, the backbone is frozen permanently; only the parametric pattern bank expands and fine-tunes as new data arrives. Achieves 21.44% MAE reduction over EAC on PEMS-Stream. The paper explicitly positions this paradigm as a stepping stone toward cross-domain ST foundation models[^src-stbp]. See [[continual-spatio-temporal-forecasting|CSTF]] for the broader paradigm.

### Traffic Flow Generation (Cross-City)

- **[[craft|CRAFT]]** (NeurIPS 2025): First model explicitly targeting zero-shot cross-city traffic flow generation. DDPM diffusion backbone + [[geographic-feature-alignment|GFA]] (geographic representation alignment via optimal transport) + [[retrieval-based-condition-augmentation|RCA]] (RAG-style retrieval of source city flow patterns). 59.7% improvement over baseline average, only 10.4% degradation vs. real data. Cross-city generation is complementary to ST foundation models — it generates data for unseen cities with zero historical records, while foundation models predict from existing data[^src-craft].

### Multi-Modal
- **[[most|MoST]]** (KDD 2026): First multi-modality spatio-temporal foundation model. Supports satellite imagery, POI text, location, and time series as input modalities with adaptive SNR-based selection[^src-most].
- **[[allspark|AllSpark]]** (Shao et al., 2024): Unifies **10 spatio-temporal modalities** (1D: language/code/table, 2D: RGB/SAR/MSI/HSI/graph/trajectory, 3D: point cloud) via the [[language-as-reference-framework|LaRF]] principle, using language as the universal alignment anchor[^src-allspark]. Extends beyond traffic to remote sensing and general geospatial intelligence.
- **E²-CSTP** (NeurIPS 2025): Causal multi-modal ST prediction with cross-modal attention (text+image+ST), dual-branch causal inference via backdoor adjustment, and GCN+Mamba hybrid encoder achieving 17-56% efficiency gains over Transformers[^src-e2-cstp].

## Key Challenges

1. **Modality variability**: Different cities have different available modalities with varying quality[^src-most]
2. **Spatial heterogeneity**: Local spatial patterns are highly region-specific and resist uniform modeling[^src-most]
3. **Scalability**: Must handle thousands of sensors efficiently[^src-most]

## Comparison with Time Series Foundation Models

| Dimension | ST Foundation Models | TS Foundation Models ([[timesfm|TimesFM]], [[chronos|Chronos]]) |
|-----------|---------------------|------------------------------------------------------------------|
| Input structure | Graph (sensors + topology) | Independent time series |
| Spatial modeling | Explicit (GNN, attention, experts) | None (channel-independent) |
| Modalities | Multi (image, text, location) | Single (numerical TS) |
| Primary task | Traffic/weather prediction | General forecasting |

## Related Pages

- [[most]] — MoST, first multi-modality ST foundation model
- [[urbandit]] — UrbanDiT, diffusion transformer for open-world spatiotemporal prediction
- [[gpt-st]] — GPT-ST, MAE pre-training for ST graphs, precursor to foundation models
- [[std-mae]] — STD-MAE, spatial-temporal-decoupled masked pre-training
- [[urbangpt]] — UrbanGPT, first spatio-temporal LLM with instruction-tuning (KDD 2024)
- [[uniflow]] — UniFlow, unified grid+graph ST foundation model with ST-MRA (arXiv 2024)
- [[traffic-forecasting]] — general traffic prediction
- [[multimodal-time-series-forecasting]] — multimodal TS forecasting
- [[large-scale-spatial-temporal-graph]] — large-scale ST graph challenges
- [[urbanfm]] — UrbanFM, scaling-centric ST foundation model with WorldST+MiniST+minimalist Transformer (arXiv 2026)
- [[factost]] — FactoST, factorized ST foundation model with UTP+STA, linear complexity (NeurIPS 2025 / arXiv 2026)
- [[urbanverse]] — UrbanVerse, complementary model for cross-city/cross-task urban region attribute prediction (crime/population/carbon/nightlight), non-temporal (arXiv 2026)
- [[spatio-temporal-foundation-model-landscape]] — 时空基础模型全景分析：设计哲学、架构范式、预训练策略、泛化机制深度比较
- [[urbanpg]] — UrbanPG, prompt-backbone decoupled ST framework unifying large-scale + few-shot + continual learning (AAAI 2026)
- [[ustd]] — USTD, task-unified ST diffusion (SIGSPATIAL 2024), complementary to foundation model paradigm
- [[allspark]] — AllSpark, 10-modality geospatial intelligence via language as reference framework
- [[language-as-reference-framework]] — LaRF principle
- [[urbanmind]] — UrbanMind, multifaceted ST-LLM with Muffin-MAE and test-time adaptation (KDD 2025)
- [[uomo]] — UoMo, first universal model for mobile traffic forecasting, deployed at China Mobile (KDD 2025)
- [[mobile-traffic-forecasting]] — mobile traffic forecasting domain
- [[jiutian-platform]] — China Mobile's AI platform
- [[stbp]] — STBP, continual ST forecasting with fixed backbone + expandable pattern bank (ICLR 2026)
- [[continual-spatio-temporal-forecasting]] — CSTF paradigm

[^src-most]: [[source-most]]
[^src-urbandit]: [[source-urbandit]]
[^src-gpt-st]: [[source-gpt-st]]
[^src-2312-00516-std-mae]: [[source-2312-00516-std-mae]]
[^src-opencity]: [[source-opencity]]
[^src-unist]: [[source-unist]]
[^src-uniflow]: [[source-uniflow]]
[^src-urbanfm]: [[source-urbanfm]]
[^src-urbanpg]: [[source-urbanpg]]
[^src-factost]: [[source-factost]]
[^src-allspark]: [[source-allspark]]
[^src-e2-cstp]: [[source-e2-cstp]]
[^src-urbanmind]: [[source-urbanmind]]
[^src-uomo]: [[source-uomo]]
[^src-craft]: [[source-craft]]
[^src-stbp]: [[source-stbp]]
[^src-weathergfm]: [[source-weathergfm]]
[^src-urbangpt]: [[source-urbangpt]]
[^src-compactst]: [[source-compactst]]
[^src-unitraj]: [[source-unitraj]]
[^src-trajmamba]: [[source-trajmamba]]
[^src-trajcogn]: [[source-trajcogn]]
[^src-plmtrajrec]: [[source-plmtrajrec]]
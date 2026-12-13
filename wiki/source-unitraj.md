---
title: "UniTraj: Learning a Universal Trajectory Foundation Model from Billion-Scale Worldwide Traces"
type: source-summary
tags:
  - trajectory-foundation-model
  - trajectory-recovery
  - masked-autoencoding
  - gps-trajectory
  - dataset-curation
  - zero-shot-transfer
created: 2026-12-13
last_updated: 2026-12-13
source_count: 1
confidence: medium
status: active
---

# UniTraj: Learning a Universal Trajectory Foundation Model from Billion-Scale Worldwide Traces

论文指出，既有轨迹建模通常按任务与地区分头定制：恢复、预测、分类各自训练一套模型，并普遍把兴趣点（POI）、路网等地域专属信息当作输入，一旦切换城市或改变采样率便容易失效[^src-unitraj]。UniTraj 把这几处依赖一并拆掉：先从 OpenStreetMap 众包 GPS 轨迹整理出跨 70 个国家、245 万条轨迹的 WorldTrace 数据集，再将模型输入压缩到只剩经纬度与时间戳，用「按轨迹长度自适应重采样 + 多形态掩码」做掩码重建预训练，得到一个编码器-解码器主干，下游仅接轻量适配器[^src-unitraj]。论文报告：零样本在恢复、预测、分类三类任务的部分数据集上达到或超过专用基线，微调后在六个数据集的轨迹恢复上取得最低误差[^src-unitraj]。代价同样明确：在采样最不规则的几个数据集上零样本未能超过专用基线，各预训练策略的收益也随数据集质量改变[^src-unitraj]。

## 核心做法

动机是让主干不带任何地域先验，只从点位运动本身学表征，使跨城市、跨采样率的迁移成为可能；于是数据侧要抹平「采样频率不一致」，模型侧要保证「输入信息受控时仍能覆盖多任务」[^src-unitraj]。

- **数据底座（WorldTrace）**：原始记录取自 OpenStreetMap 的 GPX 轨迹，统一重采样到秒级，剔除点数过少、距离过短与速度异常的样本，并在离线清洗阶段用地图匹配把点位吸附到路网以压低定位误差（模型输入本身不带路网特征）；最终覆盖 70 个国家、约 245 万条轨迹，每条平均含数百个采样点、长度数公里、时长数分钟[^src-unitraj]。
- **输入与主干**：空间分量（经纬度）经一维卷积映射为空间嵌入，时间分量（相邻点时间间隔）经线性层映射为时间嵌入，二者合成为统一 token；Transformer 编码器只读未掩码点，解码器把编码输出按原位置重排、与可学习掩码向量拼回等长序列，回归被掩码处的坐标，损失只统计掩码位置的均方误差[^src-unitraj]。注意力用旋转位置编码（RoPE）取代绝对位置下标，使同一主干可处理不同长度与不同采样间隔的轨迹[^src-unitraj]。
- **按长度与等间隔重采样（论文称自适应轨迹重采样，ATR）**：由两个组件组成。其一是按轨迹长度调整抽样密度，抽样比沿对数曲线在最小抽样比与 $1$ 之间平滑变化，短轨迹留密、长轨迹压稀，顺带约束过拟合；其二是强制轨迹内相邻点等间隔，把「时间采样模式」与「地区」解耦，使模型不把某个地区的典型间隔当成特征[^src-unitraj]。
- **多形态序列掩码（论文称自监督轨迹掩码，STM）**：四种互补的缺失形态——随机撒点、连续整块、关键转折点（用 Ramer-Douglas-Peucker 抽稀挑出的拐点）、末尾若干点（模拟只有历史可用的预测场景）；掩码位置用可学习向量占位，迫使解码器依靠上下文补全[^src-unitraj]。
- **下游适配**：预训练主干与任务侧解耦，分类、恢复、预测、生成各训一个轻量适配器即可复用同一表征，同一主干不必按任务重构[^src-unitraj]。

## 证据

1. **定位与主结论**：微调后六个真实数据集的恢复误差均为最低；零样本在自有 WorldTrace 与成都、西安三个数据集上超过专用基线，输入先验仅为经纬度与时间戳[^src-unitraj]。
2. **真实涨点归因**：掉点最多的是数据侧重采样：去掉按长度自适应的重采样后，WorldTrace 与 Grab-Posisi 的恢复误差升到百米乃至公里级。掩码形态的贡献明显小于重采样：去掉连续块掩码后，有四个数据集的误差反而更低[^src-unitraj]。
3. **证据缺口与负结果**：基线刻意排除依赖 POI 与路网的表示学习方法，缺少与地域先验模型的同台对比；零样本在 GeoLife、Grab-Posisi、Porto 的恢复上未超过专用基线，GeoLife 的预测均方根误差（RMSE）也弱于专用基线[^src-unitraj]。

## 局限

论文自述了三项适用边界：输入只保留经纬度与时间戳，刻意不含 POI 与地理上下文，以此换取区域无关性；各预训练策略的收益依数据集而定，部分策略在部分数据集上为负，需要按数据集配置策略组合；完整 WorldTrace 噪声更多，数据量超出百万级后收益递减，精选高质量子集比全量更可靠[^src-unitraj]。

## 相关页面

- [[spatio-temporal-foundation-model|时空基础模型]] — 同构/特例：同属「预训练主干 + 多任务适配器」骨架，本页是面向移动对象轨迹的特例分支，输入与任务族不同于路网交通状态类时空基础模型。
- [[spatio-temporal-foundation-model-landscape|时空基础模型全景]] — 瓶颈接力 $\Delta$：全景页把空间先验当作可注入的知识，本页取反向假设，先剥离地域语义、再靠全球数据覆盖补回跨区泛化。
- [[road-network-representation-learning|路网表示学习]] — 同槽位互斥：该路线把路网与 POI 作为输入的一部分，本页明确排除这类地域先验，论文也因此把这一族方法排除在基线之外。
- [[bigcity|BIGCity]] — 同槽位互斥：两者都在「通用时空 token + 预训练主干」这一槽位上选型，BIGCity 采用 LLM 主干与任务提示，本页采用轻量编码器-解码器与掩码重建。
- [[intersection-trajectory-prediction|Intersection Trajectory Prediction]] — 跨槽位正交：同为未来轨迹回归，但该页处理路口车-车交互级预测，本页处理城市级 GPS 点位续写，输入先验与时间尺度不同。

> 出版：NeurIPS 2025（第 39 届 Conference on Neural Information Processing Systems）；Yuanshao Zhu、James Jianqiao Yu、Xiangyu Zhao、Xun Zhou、Liang Han、Xuetao Wei、Yuxuan Liang（SUSTech / CityU HK / HKUST(GZ) / HIT Shenzhen）；代码与数据集开源（GitHub: Yasoz/UniTraj）。

[^src-unitraj]: [[source-unitraj]]

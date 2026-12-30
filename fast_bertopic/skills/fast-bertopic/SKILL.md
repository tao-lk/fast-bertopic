---
name: fast-bertopic
version: 0.0.4
display_name: fast-bertopic主题建模加速
display_name_en: Fast BERTopic Topic Modeling
description: fast-bertopic包的使用手册。进行BERTopic主题建模、预计算嵌入拟合、成员概率计算、子模型替换、动态主题、分层主题、在线主题、监督与半监督主题、多视角主题表示、结果读取、可视化与序列化时，应先阅读本文件。用户提到fast-bertopic、fast_bertopic、BERTopic、c-TF-IDF、UMAP、HDBSCAN、主题概率、KeyBERTInspired、MaximalMarginalRelevance、topics_over_time、hierarchical_topics、partial_fit或Rust加速主题建模时使用。
description_zh: fast-bertopic主题建模加速包的使用手册。覆盖默认建模流程、预计算嵌入、概率计算、HDBSCAN与c-TF-IDF及UMAP的Rust加速边界、子模型与表示模型选择、主题变体、结果读取、可视化、序列化与故障诊断。
description_en: Manual for fast-bertopic, a Rust-accelerated BERTopic-compatible topic modeling package with matching public APIs. Covers fitting with precomputed embeddings, membership probabilities, sub-models, representation models, topic variants, visualization, serialization and troubleshooting.
---

# fast-bertopic使用手册

`fast-bertopic`保留BERTopic 0.17.4的公开类、函数、方法签名与默认行为，导入包名为`fast_bertopic`，与上游`bertopic`隔离。核心改写集中在本地建模路径：HDBSCAN树处理与全体成员概率、c-TF-IDF词权重、UMAP余弦距离矩阵。嵌入模型推理不包含在Rust加速范围内。

本文件用于确认任务入口、默认参数、最小可运行示例与结果读取方式。细则按需查阅以下参考文档：

| 文件 | 内容 |
|---|---|
| `references/api.md` | `BERTopic`构造参数、方法签名、输出属性、可视化与序列化 |
| `references/submodels.md` | 嵌入后端、降维、聚类、向量化、c-TF-IDF与主题表示模型 |
| `references/variants.md` | 动态主题、分层主题、在线主题、监督与半监督、引导与零样本、多视角与模型合并 |
| `references/pitfalls.md` | 环境依赖、Rust加速开关、内存预算、概率口径与常见故障 |

## 任务类型与入口

| 目标 | 入口 |
|---|---|
| 从文本直接建模 | `BERTopic().fit_transform(docs)` |
| 已有文档嵌入 | `BERTopic().fit_transform(docs, embeddings=embeddings)` |
| 输出完整主题概率矩阵 | `BERTopic(calculate_probabilities=True)` |
| 替换降维、聚类或向量化步骤 | 构造时传入`umap_model`、`hdbscan_model`、`vectorizer_model`、`ctfidf_model` |
| 改进主题关键词 | 传入`representation_model`，可选`KeyBERTInspired`、`MaximalMarginalRelevance`、生成式模型或多个视角 |
| 预测新文档主题 | `topic_model.transform(new_docs, embeddings=new_embeddings)` |
| 增量处理数据块 | `topic_model.partial_fit(docs)`，配合支持增量拟合的子模型 |
| 主题随时间或类别变化 | `topics_over_time`、`topics_per_class` |
| 主题层级关系 | `hierarchical_topics` |
| 合并、删除、缩减主题 | `merge_topics`、`delete_topics`、`reduce_topics` |
| 离群文档回填 | `reduce_outliers` |
| 保存与读取模型 | `save`、`load` |
| 绘图 | `visualize_topics`、`visualize_documents`、`visualize_barchart`等 |

## 安装与版本核对

```powershell
pip install fast-bertopic
pip install "fast-bertopic[embedding,plotting]"
```

安装名为`fast-bertopic`，导入名为`fast_bertopic`。当前Windows x64稳定ABI轮子标签为`cp38-abi3-win_amd64`，支持CPython 3.8至3.14；其他平台需要从源码构建Rust扩展。

基础依赖包含`hdbscan`、`umap-learn`、`numpy`、`pandas`、`scikit-learn`与`tqdm`。`sentence-transformers`位于`embedding`扩展，`plotly`位于`plotting`扩展，`torch`与`transformers`位于`transformers`扩展，图像主题建模使用`vision`扩展，地图绘图使用`datamap`扩展。

版本核对：

```python
import fast_bertopic
import sys

print(fast_bertopic.__version__, fast_bertopic.__file__, sys.executable)
```

从源码目录运行时，将仓库根目录加入`PYTHONPATH`，不要只加入`fast_bertopic`子目录。安装后应确认`fast_bertopic.__file__`位于`site-packages`，避免源码与已安装版本混用。

### 随包skill同步

本skill随wheel分发，位于包的`skills/fast-bertopic`目录，包含本文件与`references/`下四份参考文档。执行`import fast_bertopic`时，包按`fast_bertopic.__version__`将skill同步到`~/.agents/skills/fast-bertopic`，目标目录版本相同时跳过覆盖。设置环境变量`FAST_BERTOPIC_NO_SKILL=1`可关闭同步。修改skill但未提升包版本时，可显式刷新：

```python
import fast_bertopic
fast_bertopic._skill_install.install(fast_bertopic.__version__, force=True)
```

同步失败不会影响建模，也不改变`fast_bertopic.__all__`的公共接口。

## 最小建模示例

```python
import numpy as np
from fast_bertopic import BERTopic

docs = [
    "rust acceleration keeps topic assignments stable",
    "topic probabilities match the reference implementation",
    "umap and hdbscan remain interchangeable backends",
    "class based tf idf extracts representative words",
    "precomputed embeddings avoid repeated encoding",
]
embeddings = np.random.default_rng(42).normal(size=(len(docs), 16)).astype("float32")

topic_model = BERTopic(calculate_probabilities=True)
topics, probabilities = topic_model.fit_transform(docs, embeddings=embeddings)
print(topic_model.get_topic_info())
print(topic_model.get_topic(0))
```

最小流程说明：

1. 文本与嵌入一一对应。传入`embeddings`时不再调用嵌入模型。
2. 默认`umap_model`为5维余弦UMAP，默认`hdbscan_model`为HDBSCAN，默认`min_topic_size=10`，默认`calculate_probabilities=False`。
3. 需要完整文档主题概率矩阵时显式设置`calculate_probabilities=True`。不开启时返回每个文档所分配主题的概率，HDBSCAN场景下为一维向量。
4. `fit_transform`返回主题列表和概率；拟合后的模型保存在`topic_model`中，后续读取和更新都依赖同一对象。
5. 主题编号`-1`表示离群文档。主题总数读取`get_topic_info()`，不应直接把`len(set(topics))`当作有效主题数。

## 常用参数选择

| 参数 | 默认值 | 作用与调整原则 |
|---|---|---|
| `language` | `"english"` | 选择默认嵌入模型语言，不传`embedding_model`时生效 |
| `top_n_words` | `10` | 每个主题保留的词数，过高会增加解释噪声 |
| `n_gram_range` | `(1, 1)` | 默认CountVectorizer的词元长度范围 |
| `min_topic_size` | `10` | HDBSCAN最小簇大小，小语料应相应调小 |
| `nr_topics` | `None` | 拟合后主题缩减目标，`"auto"`使用自动合并 |
| `low_memory` | `False` | 降低UMAP内存峰值，不改变公开接口 |
| `calculate_probabilities` | `False` | 计算全部主题的文档级概率，大语料会增加耗时与内存 |
| `seed_topic_list` | `None` | 以种子词引导c-TF-IDF词权重 |
| `zeroshot_topic_list` | `None` | 零样本主题名称，按文档嵌入相似度分配 |
| `embedding_model` | `None` | 自定义嵌入模型或后端，`None`时按语言选择 |
| `umap_model` | `None` | 自定义降维模型，必须提供`fit`与`transform` |
| `hdbscan_model` | `None` | 自定义聚类模型，需提供`fit`、`labels_`及预测能力 |
| `vectorizer_model` | `CountVectorizer` | 文档词频矩阵，用于主题词表示 |
| `ctfidf_model` | `ClassTfidfTransformer` | 主题词权重变换 |
| `representation_model` | `None` | 关键词微调模型或按视角组织的字典 |

主题数量不合适时优先调整`min_topic_size`，其次检查降维邻居数与向量化停用词，最后再使用`nr_topics`或`reduce_topics`。需要可复现实验时显式设置UMAP的`random_state`，默认UMAP没有固定随机种子。

## 拟合后结果读取

| 属性或方法 | 含义 |
|---|---|
| `topics_` | 每篇文档的主题编号 |
| `probabilities_` | 主题概率，形状取决于`calculate_probabilities`与聚类模型 |
| `topic_sizes_` | 每个主题的文档数 |
| `topic_representations_` | 主题到词与权重的映射 |
| `c_tf_idf_` | 主题词项矩阵，列名通过`vectorizer_model.get_feature_names_out()`读取 |
| `topic_embeddings_` | 主题中心嵌入 |
| `representative_docs_` | 每个主题的代表文档 |
| `topic_labels_` | 主题编号到默认标签的映射 |
| `topic_aspects_` | 多视角主题表示 |
| `get_topic_info()` | 主题概览表，包含Topic、Count、Name、Representation与自定义列 |
| `get_topic(topic)` | 返回单个主题的词与权重，零样本或空主题可能返回False |
| `get_document_info(docs)` | 返回文档主题、概率、代表性和所属主题标签 |
| `get_representative_docs(topic)` | 返回代表文档列表 |
| `get_topic_freq()` | 返回主题频次表或单个主题频次 |

概率口径需明确区分：`calculate_probabilities=True`时`probabilities_`为文档乘以主题的矩阵，零样本模型下来自文档与主题嵌入的余弦相似度；`calculate_probabilities=False`时只保留所分配主题的概率，不能用于绘制完整分布图。`approximate_distribution`返回的是基于词项窗口的近似主题分布，不等同于HDBSCAN成员概率。

## 推荐分析顺序

1. 生成或加载文档嵌入，固定随机种子并检查嵌入维度与文档数是否一致。
2. 使用`BERTopic`默认子模型或替换子模型拟合，读取`get_topic_info()`与代表文档。
3. 检查离群比例与空主题，必要时调整`min_topic_size`、`min_samples`或调用`reduce_outliers`。
4. 使用`KeyBERTInspired`、`MaximalMarginalRelevance`或生成式模型改进主题词，需要多角度解释时传入字典形式的`representation_model`。
5. 根据研究问题运行`topics_over_time`、`topics_per_class`、`hierarchical_topics`或`approximate_distribution`。
6. 可视化前确认已安装`plotly`，文档图需要降维坐标或嵌入；导出后保留主题表、代表文档与模型版本。
7. 保存模型时记录`fast_bertopic.__version__`及依赖版本。需要跨环境复现时优先使用`safetensors`或`pytorch`序列化，`pickle`会保存全部子模型且体积较大。

## 变体模型速览

| 需求 | 关键做法 |
|---|---|
| 动态主题 | 拟合后调用`topics_over_time(docs, timestamps)`，需要Plotly可视化时调用`visualize_topics_over_time` |
| 分层主题 | 调用`hierarchical_topics(docs)`得到主题树，再用`visualize_hierarchy`或`visualize_hierarchical_documents`展示 |
| 在线更新 | 使用`IncrementalPCA`、`MiniBatchKMeans`与`OnlineCountVectorizer`，循环调用`partial_fit` |
| 半监督主题 | `fit_transform(docs, y=labels)`，未知类别用`-1`标记 |
| 监督主题 | 拟合后使用`topics_per_class(docs, classes)`或自定义分类表示模型 |
| 引导主题 | 构造时传入`seed_topic_list` |
| 零样本主题 | 构造时传入`zeroshot_topic_list`与`zeroshot_min_similarity` |
| 多视角主题 | `representation_model`传入带`"Main"`键的字典，每个视角对应一个表示模型 |
| 多模态主题 | 使用`MultiModalBackend`并传入`images`参数 |
| 合并多个模型 | 使用`BERTopic.merge_models`，按主题表示相似度合并 |

## 常见约束

- `partial_fit`不能与`fit`混用。在线模式只保留最近一批文档的`topics_`，需要全局主题列表时自行累计。
- 自定义`umap_model`需要同时支持`fit`与`transform`，`transform`阶段依赖训练后的降维器。
- 自定义`hdbscan_model`若不是HDBSCAN，就不会生成HDBSCAN全主题成员概率，`calculate_probabilities=True`的效果取决于该模型是否提供预测概率。
- 零样本模型会移除HDBSCAN聚类步骤，主题分配由余弦相似度决定。
- `nr_topics`与`reduce_topics`会改变主题编号，旧主题编号通过`topic_mapper_`追踪。
- 主题词是c-TF-IDF权重而非概率。需要主题词概率解释时改用主题模型或`approximate_distribution`，不要把权重直接解释为概率。
- 导入`fast_bertopic`会自动同步随包skill；需要关闭时设置`FAST_BERTOPIC_NO_SKILL=1`。

更完整的参数、变体示例与故障处理见`references/`下文档。
# 子模型与表示模型

BERTopic流程由六步组成：文档嵌入、降维、聚类、词频统计、c-TF-IDF主题词权重、结果微调。每一步都可以替换为兼容的模型。`fast-bertopic`保持这些替换点与上游一致，Rust加速只改变内部计算路径，不改变公开接口。

## 嵌入模型

默认嵌入行为：

| 场景 | 行为 |
|---|---|
| `embedding_model=None`且`language="english"` | 使用`sentence-transformers/all-MiniLM-L6-v2` |
| `embedding_model=None`且`language="multilingual"` | 使用`paraphrase-multilingual-MiniLM-L12-v2` |
| 传入`sentence-transformers`模型名或对象 | 使用该模型编码文档与词 |
| 传入预计算`embeddings` | 跳过嵌入模型，直接使用提供矩阵 |
| 未安装`sentence-transformers` | 基础安装回退到`TfidfVectorizer`与`TruncatedSVD`组合嵌入 |

常用后端位于`fast_bertopic.backend`：

| 后端 | 依赖 | 适用场景 |
|---|---|---|
| `BaseEmbedder` | 无额外依赖 | 自定义嵌入模型基类，需要实现`embed`方法 |
| `WordDocEmbedder` | 无额外依赖 | 文档嵌入与词嵌入分别由两个模型提供 |
| `OpenAIBackend` | `openai` | 调用OpenAI嵌入接口 |
| `CohereBackend` | `cohere` | 调用Cohere嵌入接口 |
| `FastEmbedBackend` | `fastembed` | 本地轻量嵌入 |
| `Model2VecBackend` | `model2vec` | 蒸馏与轻量嵌入 |
| `LangChainBackend` | `langchain` | 接入LangChain嵌入对象 |
| `MultiModalBackend` | `vision`扩展 | 文本与图像联合嵌入 |

预计算嵌入示例：

```python
from fast_bertopic import BERTopic

topic_model = BERTopic(embedding_model=None)
topics, probabilities = topic_model.fit_transform(docs, embeddings=embeddings)
```

需要稳定复现时，嵌入模型名称、版本与运行设备都应记录。传入预计算嵌入不会自动校验嵌入质量，需确保嵌入维度一致、无全零向量且文档顺序对应。

## 降维模型

默认降维器为UMAP，默认参数为`n_neighbors=15`、`n_components=5`、`min_dist=0.0`、`metric="cosine"`、`low_memory=False`，默认不固定`random_state`。要复现主题结果时显式传入固定种子：

```python
from umap import UMAP
from fast_bertopic import BERTopic

umap_model = UMAP(
    n_neighbors=15,
    n_components=5,
    min_dist=0.0,
    metric="cosine",
    random_state=42,
)
topic_model = BERTopic(umap_model=umap_model)
```

替换方案：

- `PCA`或`TruncatedSVD`：速度优先或线性降维，需要`fit`与`transform`。
- `IncrementalPCA`：在线建模，与`partial_fit`配合。
- `BaseDimensionalityReduction`：跳过降维，适合嵌入已经是低维或需要保留全部维度的场景。
- `cuml.manifold.UMAP`：GPU降维，需要可用的RAPIDS环境。

Rust加速边界：

- 加速覆盖UMAP的余弦距离矩阵计算，包含float32与float64内核。
- 新版UMAP对float32输入返回float32距离矩阵时，Rust内核输出与上游逐位一致；旧版UMAP返回float64距离矩阵时自动回退上游路径。
- 样本量小于4096时走UMAP稠密距离矩阵路径；超过阈值后UMAP自身切换为近似近邻路径，仍可使用Rust余弦行分块计算。
- 默认内存预算为可用物理内存的50%，最小保留64MB；超过预算时分块计算并写入临时memmap文件。可用`BERTOPIC_UMAP_MEMORY_LIMIT`与`BERTOPIC_UMAP_CHUNK_BYTES`覆盖，单位为字节。
- 设置`BERTOPIC_DISABLE_RUST_UMAP=1`可禁用UMAP Rust路径，用于对照诊断。

降维器必须支持`fit`与`transform`。`partial_fit`场景要求降维器支持增量更新，或先用大批量数据完成拟合再固定变换。

## 聚类模型

默认聚类器为HDBSCAN，默认参数为`min_cluster_size=min_topic_size`、`metric="euclidean"`、`cluster_selection_method="eom"`、`prediction_data=True`。HDBSCAN会产生离群主题`-1`。

```python
from hdbscan import HDBSCAN
from fast_bertopic import BERTopic

hdbscan_model = HDBSCAN(
    min_cluster_size=10,
    min_samples=5,
    metric="euclidean",
    cluster_selection_method="eom",
    prediction_data=True,
)
topic_model = BERTopic(hdbscan_model=hdbscan_model)
```

替代聚类器：

- `KMeans`或`MiniBatchKMeans`：不产生离群标签，主题数由簇数控制，适合已知主题粒度或在线建模。
- `BaseCluster`：跳过实际聚类，新文档按与主题嵌入的余弦相似度分配。
- `cuml.cluster.HDBSCAN`：GPU聚类，需要RAPIDS环境。
- 自定义聚类器：必须提供`fit`、`labels_`与`predict`或概率输出；缺失预测能力时`transform`会退化为最近主题分配。

HDBSCAN的Rust覆盖边界：

- Rust重写覆盖树处理、离群分数与全体成员概率等路径，主题分配与上游一致。
- Boruvka最小生成树仍使用上游Cython实现，完整HDBSCAN拟合仍受该部分耗时影响。
- 设置`BERTOPIC_DISABLE_RUST_HDBSCAN=1`可禁用HDBSCAN Rust路径。
- 成员概率矩阵超过内存预算时切换为分块memmap计算，结果与内存路径逐位一致。预算由`BERTOPIC_PROBABILITY_MEMORY_LIMIT`控制，默认可用内存的四分之一且不少于64MB；分块大小为`BERTOPIC_PROBABILITY_CHUNK`，单位为文档数，默认5000。
- 流式路径用于降低峰值内存，不保证比内存路径更快。

## 向量化与c-TF-IDF

默认向量化器为`sklearn.feature_extraction.text.CountVectorizer(ngram_range=n_gram_range)`。常用调整：

```python
from sklearn.feature_extraction.text import CountVectorizer
from fast_bertopic import BERTopic

vectorizer_model = CountVectorizer(
    ngram_range=(1, 2),
    stop_words="english",
    min_df=5,
)
topic_model = BERTopic(vectorizer_model=vectorizer_model)
```

`min_df`可以显著缩小词表与稀疏矩阵，适合大规模语料；去停用词应在生成嵌入与聚类之后进行，不要为了去除主题停用词而破坏嵌入语义。

`ClassTfidfTransformer`位于`fast_bertopic.vectorizers`，用于主题词权重计算：

```python
from fast_bertopic.vectorizers import ClassTfidfTransformer
from fast_bertopic import BERTopic

ctfidf_model = ClassTfidfTransformer(
    bm25_weighting=False,
    reduce_frequent_words=False,
    seed_words=None,
    seed_multiplier=2,
)
topic_model = BERTopic(ctfidf_model=ctfidf_model)
```

参数用途：

- `bm25_weighting=True`：用BM25式饱和词频降低高频词的线性放大。
- `reduce_frequent_words=True`：弱化跨主题常见词，效果接近自动停用词过滤。
- `seed_words`或`BERTopic(seed_topic_list=...)`：提高指定种子词权重。种子词适合用作引导，不应替代对主题质量的检查。

`OnlineCountVectorizer`用于在线建模，提供`decay`与`delete_min_df`控制历史词频衰减和低频词清理：

```python
from fast_bertopic.vectorizers import OnlineCountVectorizer

vectorizer_model = OnlineCountVectorizer(stop_words="english", decay=0.01)
```

c-TF-IDF的Rust路径覆盖主题聚合词频与权重变换，输出与上游一致。主题词权重是描述权重，不是概率分布，不应直接按概率解释。

## 主题表示模型

默认主题表示为c-TF-IDF得分最高的词。需要语义或生成式改进时传入`representation_model`。

常用表示模型：

| 模型 | 构造参数 | 作用 |
|---|---|---|
| `KeyBERTInspired` | `top_n_words=10, nr_repr_docs=5, nr_samples=500, nr_candidate_words=100, random_state=42` | 用代表文档与候选词的嵌入相似度重排主题词 |
| `MaximalMarginalRelevance` | `diversity=0.1, top_n_words=10` | 在相关性与词间多样性之间折中，减少重复词 |
| `PartOfSpeech` | 模型名与词性模式 | 按词性筛选主题词，需要`spacy` |
| `TextGeneration` | 模型、提示词、文档样本数 | 使用本地transformers文本生成模型生成主题标签，需要`transformers`扩展 |
| `ZeroShotClassification` | 候选主题列表、模型名、最小概率 | 用零样本文本分类模型为文档分配候选主题，需要`transformers`扩展 |
| `OpenAI`、`Cohere`、`LlamaCPP`、`LiteLLM`、`LangChain` | 对应客户端与模型参数 | 调用大语言模型生成主题名称或描述 |
| `VisualRepresentation` | 视觉模型配置 | 为图像主题生成文本描述，需要`vision`扩展 |
| `BaseRepresentation` | 自定义基类 | 实现`extract_topics`方法接入自定义表示流程 |

示例：

```python
from fast_bertopic import BERTopic
from fast_bertopic.representation import KeyBERTInspired, MaximalMarginalRelevance

representation_model = [
    KeyBERTInspired(),
    MaximalMarginalRelevance(diversity=0.3),
]
topic_model = BERTopic(representation_model=representation_model)
```

多个表示模型按顺序串联，后一个模型基于前一个模型的主题词继续处理。需要同时保留不同视角时，使用字典形式：

```python
from fast_bertopic import BERTopic
from fast_bertopic.representation import KeyBERTInspired, MaximalMarginalRelevance

representation_model = {
    "Main": KeyBERTInspired(),
    "Diverse": MaximalMarginalRelevance(diversity=0.3),
}
topic_model = BERTopic(representation_model=representation_model)
topic_model.fit_transform(docs, embeddings=embeddings)
print(topic_model.get_topic_info())
print(topic_model.topic_aspects_["Diverse"])
```

字典中的`"Main"`视角用于默认表格与主要可视化，其余视角保存在`topic_aspects_`。每个视角可以对应单个模型或模型列表。

表示模型选择原则：

- 需要提升关键词语义相关性且已有文档嵌入时优先使用`KeyBERTInspired`。
- 需要减少主题词重复时使用`MaximalMarginalRelevance`。
- 需要自然语言主题名称时使用生成式模型，但必须检查幻觉与标签一致性。
- 生成式模型默认只使用少量代表文档和候选词，不适合替代定量主题分配。
- 表示模型只改变主题词或主题标签，不改变`topics_`聚类结果；`update_topics`可重新运行表示流程。
- 缺少可选依赖时相关类会变成`NotInstalled`占位对象，调用时抛出安装提示。应按提示安装对应扩展，不要把占位对象当作可用模型。
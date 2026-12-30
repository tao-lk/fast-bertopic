# 主题变体与扩展流程

本文件覆盖动态主题、分层主题、在线主题、监督与半监督、引导、零样本、多视角、多模态、模型合并与主题分布。所有变体继续使用`BERTopic`公开接口，返回结构与上游一致。

## 动态主题：topics_over_time

适用问题：主题流行度与主题词随时间如何变化。

```python
from fast_bertopic import BERTopic

topic_model = BERTopic()
topics, probabilities = topic_model.fit_transform(docs, embeddings=embeddings)
topics_over_time = topic_model.topics_over_time(
    docs,
    timestamps,
    topics=topics,
    nr_bins=20,
    datetime_format=None,
    evolution_tuning=True,
    global_tuning=True,
)
print(topics_over_time.head())
fig = topic_model.visualize_topics_over_time(topics_over_time, top_n_topics=15)
```

要点：

- `timestamps`长度必须与`docs`一致，可为整数、日期字符串或日期对象。
- 时间点超过约100个时应设置`nr_bins`分箱，否则每个时间点都重新计算主题词，结果稀疏且耗时。
- 日期字符串格式不标准时传`datetime_format`，例如`"%Y-%m-%d"`。
- `evolution_tuning=True`让相邻时间点主题词平滑演化，`global_tuning=True`将全局主题词融入各时间点表示。
- 返回DataFrame包含`Topic`、`Words`、`Freq`、`Time`等列，可直接用于`visualize_topics_over_time`。
- 需要可复现时固定UMAP的`random_state`并固定时间分箱边界。

## 分层主题：hierarchical_topics

适用问题：主题之间是否存在层级结构与可合并的父主题。

```python
hierarchical_topics = topic_model.hierarchical_topics(docs, use_ctfidf=True)
fig = topic_model.visualize_hierarchy(hierarchical_topics=hierarchical_topics)
fig = topic_model.visualize_hierarchical_documents(
    docs,
    hierarchical_topics,
    embeddings=embeddings,
    nr_levels=10,
)
print(topic_model.get_topic_tree(hierarchical_topics))
```

要点：

- `use_ctfidf=True`基于c-TF-IDF距离构建主题层级，也可传入自定义`linkage_function`与`distance_function`。
- `hierarchical_topics`只计算主题树，不改变模型主题编号。
- `visualize_hierarchy`展示树状图，`visualize_hierarchical_documents`把文档分布叠加到层级结构上。
- 文档量很大时可先设置`top_n_topics`或`topics`限制展示主题，绘图时可用`sample`抽样。
- `get_topic_tree`输出文本树，适合无法显示图形时检查层级。

## 在线主题：partial_fit

适用问题：数据分批到达、内存不足以一次载入或需要持续更新主题。

```python
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import IncrementalPCA
from fast_bertopic import BERTopic
from fast_bertopic.vectorizers import OnlineCountVectorizer

umap_model = IncrementalPCA(n_components=5)
cluster_model = MiniBatchKMeans(n_clusters=50, random_state=0)
vectorizer_model = OnlineCountVectorizer(stop_words="english", decay=0.01)

topic_model = BERTopic(
    umap_model=umap_model,
    hdbscan_model=cluster_model,
    vectorizer_model=vectorizer_model,
)
all_topics = []
for docs in doc_chunks:
    topic_model.partial_fit(docs)
    all_topics.extend(topic_model.topics_)
```

要点：

- 在线模式要求降维器支持`partial_fit`或先完成固定拟合，聚类器通常使用`MiniBatchKMeans`，向量化器使用`OnlineCountVectorizer`。
- `partial_fit`不能与`fit`混用。调用`fit`后模型进入全局拟合状态，再调用`partial_fit`的行为不在支持范围内。
- `topics_`只保留最近一批文档的结果，需要全局主题序列时在循环中显式累计。
- `OnlineCountVectorizer`的`decay`控制历史词频衰减，`delete_min_df`清理低频词，二者共同控制词表规模。
- 在线流程中`hierarchical_topics`等依赖完整文档与主题列表的方法需要自行维护全局文档、主题与时间信息。

## 半监督与监督主题

适用问题：已有部分或全量文档标签，希望主题空间向标签结构靠近或按类别比较主题。

半监督拟合：

```python
labels = [-1] * len(docs)
for index in labeled_indices:
    labels[index] = category[index]
topic_model = BERTopic()
topics, probabilities = topic_model.fit_transform(docs, embeddings=embeddings, y=labels)
```

要点：

- `y`长度与文档数一致，未知标签用`-1`。
- 有标签文档会引导降维与聚类空间，使主题更贴近已知类别，但仍可能发现更细的主题。
- `y`只影响拟合阶段的空间结构，不替代主题词表示或人工命名。
- 全量标签可用于有监督探索，但不是分类器，预测新文档仍使用`transform`。
- 类别主题比较使用`topics_per_class`：

```python
topics_per_class = topic_model.topics_per_class(docs, classes=categories)
fig = topic_model.visualize_topics_per_class(topics_per_class, top_n_topics=10)
```

`topics_per_class`按类别汇总每个主题的文档数与主题词表示，适合描述类别间主题流行度差异。它不提供统计显著性检验，组间差异解释需结合研究设计。

## 引导主题：seed_topic_list

适用问题：希望某些领域词在对应主题中获得更高权重。

```python
seed_topic_list = [
    ["medicine", "hospital", "patient"],
    ["finance", "bank", "credit"],
    ["education", "school", "teacher"],
]
topic_model = BERTopic(seed_topic_list=seed_topic_list)
topic_model.fit_transform(docs, embeddings=embeddings)
```

要点：

- 每组种子词对应一个引导主题，种子词通过`ClassTfidfTransformer`的种子乘数放大。
- 种子词只影响主题词权重，不保证一定生成独立主题；仍需检查主题是否被正确分离。
- 引导词过少或与文档分布不匹配时，主题可能仍被高频普通词主导。
- 可在`ClassTfidfTransformer(seed_words=..., seed_multiplier=...)`中直接控制种子权重。

## 零样本主题：zeroshot_topic_list

适用问题：已有预定义主题名称，需要把文档分配到这些主题，同时保留发现新主题的能力。

```python
zeroshot_topic_list = ["Clustering", "Topic Modeling", "Large Language Models"]
topic_model = BERTopic(
    zeroshot_topic_list=zeroshot_topic_list,
    zeroshot_min_similarity=0.85,
)
topics, probabilities = topic_model.fit_transform(docs, embeddings=embeddings)
```

要点：

- 预定义主题名称会先被嵌入，再与文档嵌入计算余弦相似度，超过`zeroshot_min_similarity`的文档分配给零样本主题。
- 未命中的文档继续走常规聚类流程，可能发现新主题。
- 阈值需要根据嵌入模型与数据分布调整，过高导致零样本主题几乎无文档，过低导致普通文档被错误吸收。
- 零样本路径不使用HDBSCAN聚类分配，主题标签来自`zeroshot_topic_list`。
- 零样本主题概率来自余弦相似度，不等同于HDBSCAN成员概率，解释时需注明口径。
- 主题名称应具有描述性，避免只用单个宽泛词。

## 多视角主题表示

适用问题：同一组主题需要同时查看多个关键词视角或生成式标签。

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
print(topic_model.topic_aspects_["Diverse"][0])
```

要点：

- 字典必须包含`"Main"`视角，用于默认表格与主要可视化；其他键名作为主题方面名称。
- 每个视角可以是单个表示模型，也可以是模型列表，按顺序执行。
- `get_topic_info()`会为每个视角追加列；`get_topic(topic, full=True)`返回包含全部视角的字典。
- 多视角只改变主题表示，不改变`topics_`聚类结果。

## 多模态主题与模型合并

多模态主题需要`vision`扩展与`MultiModalBackend`：

```python
from fast_bertopic import BERTopic
from fast_bertopic.backend import MultiModalBackend

embedding_model = MultiModalBackend("clip-ViT-B-32")
topic_model = BERTopic(embedding_model=embedding_model)
topics, probabilities = topic_model.fit_transform(docs, images=images)
```

图像参数可以是本地路径或图像对象，文本与图像数量需对应。多模态路径的可视化与表示能力取决于所安装的视觉后端。

模型合并用于把多个已拟合模型的主题空间合并，适合流式数据分块建模或联邦式聚合：

```python
merged_model = BERTopic.merge_models(
    [topic_model_1, topic_model_2, topic_model_3],
    min_similarity=0.7,
)
```

要点：

- 模型按顺序合并，首个模型的主题顺序保留，后续模型相似度低于`min_similarity`的主题作为新主题追加。
- 合并依据主题嵌入相似度，提高`min_similarity`会增加新增主题数量。
- 合并模型不保留新增主题的代表文档，新增主题标签带原模型编号，需要人工命名。
- 不同模型应使用兼容的嵌入模型与特征空间，否则主题嵌入相似度不可比。

## 主题分布近似

适用问题：单篇文档包含多个主题，但聚类模型只给出单个主题标签。

```python
topic_distribution, token_distribution = topic_model.approximate_distribution(
    docs,
    window=4,
    stride=1,
    min_similarity=0.1,
    batch_size=1000,
    padding=False,
    calculate_tokens=True,
)
fig = topic_model.visualize_distribution(topic_distribution[0])
```

要点：

- 该方法按词元滑动窗口计算c-TF-IDF相似度，返回文档乘以主题的近似分布，不代表HDBSCAN成员概率。
- `window`控制窗口词数，常用4至8；`stride`控制窗口移动步长，增大可提速。
- 大语料会按内存预算自动进入流式路径，可通过`BERTOPIC_APPROX_MEMORY_LIMIT`与`BERTOPIC_APPROX_CHUNK`控制。
- `calculate_tokens=True`时返回词元级分布，可交给`visualize_approximate_distribution`。
- 词元级可视化样式依赖`jinja2`，未安装时返回普通DataFrame。

## 主题搜索与结果更新

```python
topics, similarity = topic_model.find_topics("language model", top_n=5)
topic_model.update_topics(
    docs,
    topics=topics,
    top_n_words=10,
    vectorizer_model=vectorizer_model,
    representation_model=representation_model,
)
new_topics = topic_model.reduce_outliers(docs, topics, strategy="embeddings")
```

- `find_topics`按文本或图像检索相关主题，适合在大量主题中定位候选主题。
- `update_topics`只重新计算主题表示或指定主题的词权重，不重新聚类；需要改变聚类时重新拟合或使用`merge_topics`、`reduce_topics`。
- `reduce_outliers`返回新主题列表，不会自动修改`topics_`；需要持久化时手动赋值或使用模型提供的方法更新。
- 所有更新操作完成后重新检查`get_topic_info()`、`topic_mapper_`与概率矩阵维度，避免旧主题编号与新结果错位。
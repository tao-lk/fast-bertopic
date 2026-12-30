# 核心API与结果读取

`BERTopic`是包的主类。构造参数、方法签名与默认值与BERTopic 0.17.4保持一致。以下签名中的`self`省略，调用时按普通实例方法使用。

## 构造参数

```python
BERTopic(
    language="english",
    top_n_words=10,
    n_gram_range=(1, 1),
    min_topic_size=10,
    nr_topics=None,
    low_memory=False,
    calculate_probabilities=False,
    seed_topic_list=None,
    zeroshot_topic_list=None,
    zeroshot_min_similarity=0.7,
    embedding_model=None,
    umap_model=None,
    hdbscan_model=None,
    vectorizer_model=None,
    ctfidf_model=None,
    representation_model=None,
    verbose=False,
)
```

关键参数说明：

| 参数 | 取值与语义 |
|---|---|
| `language` | 默认嵌入模型语言，`english`对应`all-MiniLM-L6-v2`，`multilingual`对应`paraphrase-multilingual-MiniLM-L12-v2` |
| `embedding_model` | 字符串模型名、SentenceTransformer对象、后端包装器或已填充自定义后端 |
| `umap_model` | 自定义降维器，需提供`fit`与`transform`；不传时使用UMAP，缺少UMAP时回退PCA |
| `hdbscan_model` | 自定义聚类器，需提供`fit`、`labels_`与预测能力；不传时使用HDBSCAN |
| `vectorizer_model` | 默认`CountVectorizer(ngram_range=n_gram_range)`，用于词频矩阵与主题词 |
| `ctfidf_model` | 默认`ClassTfidfTransformer`，用于主题词权重 |
| `representation_model` | 单个表示模型、表示模型列表或按视角命名的字典 |
| `seed_topic_list` | 每个主题一组种子词，用于放大主题内种子词权重 |
| `zeroshot_topic_list` | 预定义主题名列表，按余弦相似度分配并移除HDBSCAN |
| `min_topic_size` | 默认HDBSCAN的最小簇大小，必须小于文档数 |
| `nr_topics` | `None`不缩减，整数表示目标主题数，`"auto"`自动合并 |
| `calculate_probabilities` | 默认`False`；设为`True`计算文档乘以全部主题的概率矩阵 |
| `low_memory` | 传入默认UMAP的`low_memory`参数，降低内存峰值 |
| `verbose` | 输出阶段日志，日志级别为DEBUG |

## 拟合与预测

```python
fit(documents, embeddings=None, images=None, y=None)
fit_transform(documents, embeddings=None, images=None, y=None) -> topics, probabilities
transform(documents, embeddings=None, images=None) -> predictions, probabilities
partial_fit(documents, embeddings=None, y=None)
```

使用规则：

1. `documents`长度必须与`embeddings`行数一致，嵌入为二维数组且每行对应一篇文档。
2. 不传`embeddings`时用`embedding_model`编码文档；`embedding_model=None`且未安装`sentence-transformers`时使用`TfidfVectorizer`与`TruncatedSVD`回退嵌入。
3. `fit`只拟合不返回主题，结果保存在`topics_`与`probabilities_`；`fit_transform`返回相同结果。
4. `transform`使用已训练的降维、聚类和表示信息预测新文档主题。默认HDBSCAN路径依赖预测数据；`BaseCluster`路径改用主题嵌入余弦相似度。
5. `partial_fit`用于在线主题建模，与`fit`互斥。每批更新后`topics_`只对应当前批次。
6. 有`images`时进入多模态路径，需要`MultiModalBackend`与`vision`扩展。

## 结果属性

| 属性 | 类型与形状 | 说明 |
|---|---|---|
| `topics_` | 长度等于文档数的列表 | 每篇文档的主题编号，离群为`-1` |
| `probabilities_` | 一维或二维数组 | `calculate_probabilities=False`时为分配主题概率；为`True`时为文档乘以主题概率矩阵 |
| `topic_sizes_` | 映射主题到文档数 | 包含离群主题`-1`时也记录其数量 |
| `topic_representations_` | 映射主题到词权重列表 | 列表元素为词与分数二元组 |
| `c_tf_idf_` | 稀疏矩阵 | 行对应主题，列对应词表 |
| `topic_embeddings_` | 主题数乘以嵌入维度 | 每个主题的文档嵌入中心 |
| `representative_docs_` | 映射主题到代表文档列表 | 默认选每个主题的代表性文档 |
| `topic_labels_` | 映射主题到标签字符串 | 默认由主题编号和前四个主题词拼接 |
| `custom_labels_` | 列表或空值 | 调用`set_topic_labels`后写入 |
| `topic_aspects_` | 嵌套字典 | 多视角表示结果，按视角名读取 |
| `topic_mapper_` | `TopicMapper` | 记录合并、删除与缩减后的新旧主题编号映射 |
| `_topic_sizes` | 内部属性 | 不建议直接修改 |

## 主题读取与编辑

```python
get_topics(full=False)
get_topic(topic, full=False)
get_topic_info(topic=None)
get_topic_freq(topic=None)
get_document_info(docs, df=None, metadata=None)
get_representative_docs(topic=None)
topic_labels_
get_params(deep=False)
```

读取建议：

- `get_topics()`返回字典，键为词，值为元组`(词, 分数)`；`full=True`时包含主题全部候选词。
- `get_topic(topic)`返回单个主题的词权重；主题不存在或零样本未分配时可能返回`False`。
- `get_topic_info()`返回DataFrame，常用列为`Topic`、`Count`、`Name`、`Representation`与`Representative_Docs`。多视角模型会为每个视角追加列。
- `get_document_info(docs)`返回DataFrame，包含文档、主题、概率、代表性与自定义标签。
- `get_topic_freq()`不传主题时返回主题频次表，传主题时返回该主题计数。
- `set_topic_labels()`接受列表或映射，修改后的标签用于表格与图形显示。
- `generate_topic_labels()`可按指定词数、前缀、分隔符与视角生成标签列表，不会自动写入模型。

主题调整方法：

```python
merge_topics(docs, topics_to_merge, images=None)
delete_topics(topics_to_delete, docs)
reduce_topics(docs, nr_topics=20, images=None, use_ctfidf=False)
reduce_outliers(documents, topics, images=None, strategy="distributions",
                probabilities=None, threshold=0, embeddings=None,
                distributions_params={})
update_topics(docs, images=None, topics=None, top_n_words=10,
              n_gram_range=None, vectorizer_model=None,
              ctfidf_model=None, representation_model=None)
```

`merge_topics`配合`topic_mapper_`保持旧主题可追踪。`delete_topics`移除指定主题并重编号。`reduce_topics`默认使用表示模型相似度，`use_ctfidf=True`改用c-TF-IDF相似度。`reduce_outliers`支持`distributions`、`embeddings`、`c-tf-idf`与`probabilities`策略，返回新主题列表，不会自动写回模型。`update_topics`用于替换主题词表示或重新运行c-TF-IDF，可与新的向量化器或表示模型配合。

## 动态、分层与类别分析

```python
topics_over_time(docs, timestamps, topics=None, nr_bins=None,
                 datetime_format=None, evolution_tuning=True, global_tuning=True)
topics_per_class(docs, classes, global_tuning=True)
hierarchical_topics(docs, use_ctfidf=True, linkage_function=None, distance_function=None)
find_topics(search_term=None, image=None, top_n=5)
approximate_distribution(documents, window=4, stride=1, min_similarity=0.1,
                         batch_size=1000, padding=False, use_embedding_model=False,
                         calculate_tokens=False, separator=" ")
```

- `topics_over_time`返回包含`Topic`、`Words`、`Freq`、`Time`等列的DataFrame。时间戳数量多时设置`nr_bins`分箱，避免每个时间点都重新计算主题词。
- `topics_per_class`返回按类别与主题汇总的DataFrame，适合比较不同类别的主题流行度与用词。
- `hierarchical_topics`返回主题树DataFrame，可交给`visualize_hierarchy`、`visualize_hierarchical_documents`或`get_topic_tree`。
- `find_topics`按文本或图像检索相关主题，返回主题编号与相似度。
- `approximate_distribution`返回文档级近似主题分布，`calculate_tokens=True`同时返回词元级分布。大语料超过内存预算时自动切换流式路径，可通过`BERTOPIC_APPROX_MEMORY_LIMIT`与`BERTOPIC_APPROX_CHUNK`控制。

## 可视化方法

所有Plotly图形都要求安装`fast-bertopic[plotting]`。未安装时调用相关方法会抛出导入提示。

```python
visualize_topics(topics=None, top_n_topics=None, use_ctfidf=False,
                 custom_labels=False, title="<b>Intertopic Distance Map</b>",
                 width=650, height=650)
visualize_documents(docs, topics=None, embeddings=None, reduced_embeddings=None,
                    sample=None, hide_annotations=False, hide_document_hover=False,
                    custom_labels=False, title="<b>Documents and Topics</b>",
                    width=1200, height=750)
visualize_document_datamap(docs=None, topics=None, embeddings=None,
                           reduced_embeddings=None, custom_labels=False,
                           title="Documents and Topics", sub_title=None,
                           width=1200, height=750, interactive=False,
                           enable_search=False, topic_prefix=False,
                           datamap_kwds={}, int_datamap_kwds={})
visualize_hierarchical_documents(docs, hierarchical_topics, topics=None,
                                 embeddings=None, reduced_embeddings=None,
                                 sample=None, hide_annotations=False,
                                 hide_document_hover=True, nr_levels=10,
                                 level_scale="linear", custom_labels=False,
                                 title="<b>Hierarchical Documents and Topics</b>",
                                 width=1200, height=750)
visualize_term_rank(topics=None, log_scale=False, custom_labels=False,
                    title="<b>Term score decline per Topic</b>",
                    width=800, height=500)
visualize_topics_over_time(topics_over_time, top_n_topics=None, topics=None,
                           normalize_frequency=False, custom_labels=False,
                           title="<b>Topics over Time</b>",
                           width=1250, height=450)
visualize_topics_per_class(topics_per_class, top_n_topics=10, topics=None,
                           normalize_frequency=False, custom_labels=False,
                           title="<b>Topics per Class</b>",
                           width=1250, height=900)
visualize_distribution(probabilities, min_probability=0.015,
                       custom_labels=False,
                       title="<b>Topic Probability Distribution</b>",
                       width=800, height=600)
visualize_approximate_distribution(document, topic_token_distribution,
                                   normalize=False)
visualize_hierarchy(orientation="left", topics=None, top_n_topics=None,
                    use_ctfidf=True, custom_labels=False,
                    title="<b>Hierarchical Clustering</b>",
                    width=1000, height=600, hierarchical_topics=None,
                    linkage_function=None, distance_function=None,
                    color_threshold=1)
visualize_heatmap(topics=None, top_n_topics=None, n_clusters=None,
                  use_ctfidf=False, custom_labels=False,
                  title="<b>Similarity Matrix</b>",
                  width=800, height=800)
visualize_barchart(topics=None, top_n_topics=8, n_words=5,
                   custom_labels=False, title="Topic Word Scores",
                   width=250, height=250, autoscale=False)
```

选择建议：

- 主题间相似度与主题图谱使用`visualize_topics`与`visualize_heatmap`。
- 文档分布与主题组织使用`visualize_documents`；数据量很大时设置`sample`并复用已有`reduced_embeddings`。
- 交互式大数据地图使用`visualize_document_datamap`，需要安装`datamap`扩展。
- 主题词重要性排序使用`visualize_barchart`与`visualize_term_rank`。
- 层级结构使用`visualize_hierarchy`与`visualize_hierarchical_documents`。
- 动态与类别分析使用`visualize_topics_over_time`与`visualize_topics_per_class`。
- 完整概率分布使用`visualize_distribution`；没有开启`calculate_probabilities`时不能绘制完整概率分布。

## 序列化与模型合并

```python
save(path, serialization="pickle",
     save_embedding_model=True, save_ctfidf=False)
BERTopic.load(path, embedding_model=None)
BERTopic.merge_models(models, min_similarity=0.7, embedding_model=None)
push_to_hf_hub(repo_id, ...)
```

序列化选择：

| 格式 | 适用场景 | 注意点 |
|---|---|---|
| `pickle` | 完整保存所有子模型与状态 | 体积大，加载时执行反序列化代码，需信任来源 |
| `safetensors` | 轻量保存主题嵌入与配置 | 不保存UMAP与HDBSCAN等子模型，需要安装`safetensors` |
| `pytorch` | 轻量保存并与PyTorch生态衔接 | 不保存降维与聚类子模型，需要安装`torch` |

保存时建议同时记录`fast_bertopic.__version__`、Python版本以及主要依赖版本。跨版本加载不做兼容保证。`save_ctfidf=True`会额外保存c-TF-IDF矩阵，便于读取主题词权重。`save_embedding_model=True`保存当前嵌入模型配置；也可传入特定模型名称。`push_to_hf_hub`依赖`huggingface_hub`与登录凭据。

## 重要行为说明

- `topic_labels_`是动态属性，根据当前`topic_representations_`生成；修改主题表示后标签会变化。需要用固定标签时先调用`set_topic_labels`。
- `probabilities_`在`calculate_probabilities=True`时列对应主题编号，离群主题不进入概率矩阵列。使用`visualize_distribution`时传入单篇文档的概率行。
- 零样本主题的标签来自`zeroshot_topic_list`，不是自动生成的前四个词。
- 主题词权重不是概率；`c_tf_idf_`中的数值可用于排序和相似度计算，不满足归一化主题词分布语义。
- 需要稳定复现时给`umap_model`设置`random_state`，并固定嵌入模型版本、样本顺序与Numba线程配置。
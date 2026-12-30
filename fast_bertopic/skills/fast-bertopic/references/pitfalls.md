# 常见问题与诊断顺序

## 安装、导入与版本

| 现象 | 原因 | 处理 |
|---|---|---|
| `ModuleNotFoundError: fast_bertopic` | 从源码目录运行但未设置路径 | 将仓库根目录加入`PYTHONPATH`，不要只加入`fast_bertopic`子目录 |
| `fast_bertopic.__version__`与预期不一致 | 命中了旧源码目录或旧扩展文件 | 输出`fast_bertopic.__file__`与`sys.executable`，清理旧构建后重新安装 |
| 导入时报Rust扩展缺失或加载失败 | 当前平台没有匹配轮子或扩展未构建 | 确认轮子平台标签，Windows x64使用`cp38-abi3-win_amd64`，Linux x86_64使用`manylinux_2_17_x86_64`轮子；其他平台从源码构建Rust扩展 |
| 升级`umap-learn`后导入失败或余弦距离补丁未生效 | 不同版本的UMAP内部距离入口不同 | 0.5.x使用`umap.umap_.pairwise_distances`，0.6.x使用`umap.distances.numba_aware_pairwise_distances`；0.0.4及以上版本自动识别并适配两种入口 |
| 缺少`plotly`时调用可视化报错 | `plotly`属于`plotting`扩展 | 执行`pip install fast-bertopic[plotting]` |
| 缺少`sentence-transformers`时默认嵌入不可用 | 该依赖属于`embedding`扩展，基础安装回退到Tfidf与SVD | 执行`pip install fast-bertopic[embedding]`，或显式传入预计算嵌入 |
| 缺少`torch`或`transformers`时文本生成与零样本分类不可用 | 相关类属于`transformers`扩展 | 执行`pip install fast-bertopic[transformers]` |
| `NotInstalled`对象被调用并报安装提示 | 可选依赖未安装，相关类被占位对象替代 | 按提示安装对应扩展，不要把占位对象传给模型 |
| skill未更新 | 包版本未变化，同步逻辑按版本跳过 | 执行`fast_bertopic._skill_install.install(fast_bertopic.__version__, force=True)`，或提升版本后重新安装 |
| 不希望写入`~/.agents/skills` | 自动同步默认开启 | 设置环境变量`FAST_BERTOPIC_NO_SKILL=1` |
| 源码目录与已安装包混用 | `PYTHONPATH`或当前工作目录优先级导致 | 确认`fast_bertopic.__file__`，测试时固定工作目录与安装环境 |

## 概率、主题与结果

| 现象 | 原因 | 处理 |
|---|---|---|
| `probabilities`形状与预期不符 | `calculate_probabilities=False`只返回分配主题概率 | 需要完整文档乘以主题矩阵时设置`calculate_probabilities=True` |
| 零样本模型`probabilities`口径不同 | 零样本按文档与主题嵌入余弦相似度分配 | 解释时说明概率来自相似度，不是HDBSCAN成员概率 |
| 自定义聚类器不产生完整主题概率 | 只有HDBSCAN路径提供全体成员概率 | 改用默认HDBSCAN，或明确接受该聚类模型的输出语义 |
| 主题数过少 | `min_topic_size`过大、文档量太少或嵌入区分度不足 | 降低`min_topic_size`，检查嵌入质量，必要时减小UMAP邻居数 |
| 离群比例过高 | HDBSCAN参数过严或主题结构不明显 | 降低`min_samples`，调整`min_topic_size`，或用`reduce_outliers`回填 |
| 主题为空白或关键词为空 | 主题文档过少或向量化器过滤过严 | 检查`CountVectorizer`的`min_df`与`stop_words`，检查代表文档数量 |
| 主题编号在合并后对不上 | 主题被合并、删除或缩减 | 通过`topic_mapper_`查询旧主题到新主题的映射 |
| `get_topic`返回`False` | 主题不存在或零样本主题未分配文档 | 先检查`get_topic_info()`中的主题编号 |
| 主题词权重被当作概率 | c-TF-IDF是描述权重，不归一化为概率 | 需要概率语义时改用`approximate_distribution`或专门概率主题模型 |
| 结果每次运行有差异 | UMAP默认没有固定随机种子 | 传入带固定`random_state`的UMAP，并固定嵌入模型与样本顺序 |

## 大样本与内存

| 现象 | 原因 | 处理 |
|---|---|---|
| 概率计算内存峰值过高 | 文档乘以主题矩阵超过预算 | 包会自动切换流式memmap路径，也可通过`BERTOPIC_PROBABILITY_MEMORY_LIMIT`与`BERTOPIC_PROBABILITY_CHUNK`显式控制 |
| UMAP距离矩阵分配失败 | 稠密距离矩阵超过可用内存 | 包按可用内存50%预算分块写入临时memmap，可通过`BERTOPIC_UMAP_MEMORY_LIMIT`与`BERTOPIC_UMAP_CHUNK_BYTES`调整 |
| 近似分布处理大语料内存过高 | 词元窗口与输出矩阵占用大 | 包按预算切换流式路径，可通过`BERTOPIC_APPROX_MEMORY_LIMIT`与`BERTOPIC_APPROX_CHUNK`调整 |
| 流式路径没有明显更快 | 流式路径主要用于降低内存峰值 | 内存充足时保留内存路径；速度评估需同时比较端到端耗时 |
| 大语料拟合时间主要花在嵌入与UMAP | Rust加速范围只覆盖HDBSCAN核心路径、c-TF-IDF与UMAP余弦距离 | 预先计算嵌入并复用，减少重复拟合；必要时使用GPU嵌入与UMAP加速方案 |
| 自定义`embedding_model`与预计算嵌入重复编码 | 传入了嵌入模型同时又没有正确传入`embeddings` | 传入`embeddings`时设置`embedding_model=None`或不调用嵌入模型 |

## Rust加速路径开关

| 开关 | 默认 | 作用 |
|---|---|---|
| `BERTOPIC_DISABLE_RUST_HDBSCAN=1` | 关闭 | 禁用HDBSCAN树处理与概率的Rust路径，回到上游实现 |
| `BERTOPIC_DISABLE_RUST_UMAP=1` | 关闭 | 禁用UMAP余弦距离的Rust路径，回到上游实现 |
| `BERTOPIC_UMAP_MEMORY_LIMIT` | 可用内存50% | UMAP距离矩阵内存预算，单位字节，最小64MB |
| `BERTOPIC_UMAP_CHUNK_BYTES` | 自动计算 | UMAP分块字节数 |
| `BERTOPIC_PROBABILITY_MEMORY_LIMIT` | 可用内存25% | 概率矩阵内存预算，单位字节，最小64MB |
| `BERTOPIC_PROBABILITY_CHUNK` | `5000` | 概率流式计算每块文档数 |
| `BERTOPIC_APPROX_MEMORY_LIMIT` | 可用内存25% | 近似分布内存预算，单位字节，最小64MB |
| `BERTOPIC_APPROX_CHUNK` | `1000` | 近似分布流式每块文档数 |

开关只用于对照诊断或排障，正常使用保持默认。关闭Rust路径会改变性能表现，不影响公开API。

## 可视化与序列化

| 现象 | 原因 | 处理 |
|---|---|---|
| `visualize_documents`很慢或内存高 | 需要为全部文档计算降维坐标 | 提前计算`reduced_embeddings`并复用，或设置`sample`抽样 |
| `visualize_distribution`结果为空 | 使用了未开启全主题概率的`probabilities_` | 设置`calculate_probabilities=True`，或使用`approximate_distribution`输出 |
| `visualize_document_datamap`不可用 | 缺少`datamap`扩展 | 执行`pip install fast-bertopic[datamap]` |
| `visualize_approximate_distribution`样式丢失 | 缺少`jinja2` | 安装`jinja2`后重试，或直接使用返回的DataFrame |
| 保存的模型在新环境加载失败 | 依赖版本或序列化格式不兼容 | 保存时记录版本；跨环境优先使用`safetensors`或`pytorch`，并保持依赖版本一致 |
| `pickle`加载存在安全风险 | pickle可执行任意反序列化代码 | 只加载可信来源模型，生产环境优先轻量格式 |
| `safetensors`保存后部分子模型丢失 | 轻量格式不保存UMAP与HDBSCAN子模型 | 需要完整子模型时使用`pickle`，或保存配置并在加载环境重建子模型 |

## 在线、动态与分层

| 现象 | 原因 | 处理 |
|---|---|---|
| `partial_fit`后主题列表只包含最近批次 | 在线模式按批次更新`topics_` | 在循环中累计`topics_`，或保存每批主题结果 |
| `partial_fit`与`fit`混用报错或行为异常 | 两种训练模式互斥 | 初始化后选择在线模式或全量模式，不要在同一模型上混用 |
| `topics_over_time`结果过于稀疏 | 唯一时间戳太多 | 设置`nr_bins`分箱，或传入整数时间片 |
| `topics_over_time`日期解析失败 | 字符串日期格式非标准 | 显式传`datetime_format` |
| `hierarchical_topics`绘图过密 | 主题数量多或层级深 | 使用`topics`、`top_n_topics`限制展示，或调整`nr_levels` |
| 模型合并后新增主题没有代表文档 | 合并模型只保留主题表示与嵌入，不复制代表文档 | 需要代表文档时回到原模型按主题编号查找 |

## 推荐诊断顺序

1. 输出`fast_bertopic.__version__`、`fast_bertopic.__file__`与`sys.executable`，确认导入包与版本正确。
2. 检查`embeddings.shape[0] == len(docs)`，检查嵌入无NaN、无全零行。
3. 读取`get_topic_info()`、`len(set(topics))`与离群比例，确认主题粒度与概率口径。
4. 检查可选依赖与扩展安装，确认`plotly`、`sentence-transformers`或`transformers`是否已安装。
5. 检查内存预算与Rust环境变量，确认是否意外启用流式路径或禁用加速。
6. 复现实验时固定UMAP随机种子、样本顺序、嵌入模型版本与依赖版本，再比较结果。
7. 需要数值对照时在相同输入、相同参数下比较上游BERTopic与`fast-bertopic`的主题分配与概率矩阵，不使用不同概率开关做对比。
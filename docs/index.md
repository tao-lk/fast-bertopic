---
hide:
  - navigation
---

# fast-bertopic

<img src="logo.png" width="320" align="right" alt="fast-bertopic logo" />

**fast-bertopic** 是保留 BERTopic 公开 API 与默认行为的 Rust 加速主题建模实现。安装名为 `fast-bertopic`，导入包名为 `fast_bertopic`，与上游 `bertopic` 包隔离。

## 安装

当前 `0.0.4` 版本提供 CPython 3.8 及以上 Windows x64 与 Linux x86_64 稳定 ABI 轮子，轮子标签分别为 `cp38-abi3-win_amd64` 与 `cp38-abi3-manylinux2014_x86_64.manylinux_2_17_x86_64`：

```bash
pip install fast-bertopic==0.0.4
```

Linux 轮子要求 glibc 2.17 及以上，其他平台需要从对应平台构建 Rust 扩展。

## 快速开始

```python
from fast_bertopic import BERTopic

docs = [
    "Rust accelerates topic modeling while preserving API compatibility.",
    "Topic assignments and membership probabilities match BERTopic.",
    "UMAP and HDBSCAN remain interchangeable model backends.",
]

topic_model = BERTopic(embedding_model=None)
topics, probabilities = topic_model.fit_transform(docs)
print(topic_model.get_topic_info())
```

## 加速模块

- HDBSCAN 树处理与全体成员概率
- c-TF-IDF 主题词权重计算
- UMAP 余弦距离矩阵以及超内存分块计算
- 大样本成员概率流式 memmap 路径

核心改写遵循 BERTopic 0.17.4 的公开接口与默认参数。`calculate_probabilities` 默认值与上游一致为 `False`。

## 文档目录

- [The Algorithm](algorithm/algorithm.md)
- [Quick Start](getting_started/quickstart/quickstart.md)
- [API Reference](api/fast_bertopic.md)
- [Changelog](changelog.md)

## 上游项目

本项目基于 [BERTopic](https://github.com/MaartenGr/BERTopic) 0.17.4 实现进行加速改造，保留原项目 MIT 许可与论文引用。
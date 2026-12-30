[![PyPI version](https://img.shields.io/pypi/v/fast-bertopic)](https://pypi.org/project/fast-bertopic/)
[![Python](https://img.shields.io/badge/python-3.8%20%7C%203.14-blue.svg)](https://pypi.org/project/fast-bertopic/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Build](https://img.shields.io/github/actions/workflow/status/tao-lk/fast-bertopic/testing.yml?branch=master)](https://github.com/tao-lk/fast-bertopic/actions)
[![Docs](https://img.shields.io/badge/docs-online-green.svg)](https://tao-lk.github.io/fast-bertopic/)

# fast-bertopic

<img src="images/logo.png" width="320" align="right" alt="fast-bertopic logo" />

**fast-bertopic** 是面向极致运行速度的 BERTopic 兼容主题建模包。项目保留 BERTopic 0.17.4 的公开类、函数、方法签名与默认行为，使用 Rust 重写核心计算路径，并通过本地对照测试验证主题分配、成员概率和主题词权重的数值一致性。

安装名为 `fast-bertopic`，导入包名为 `fast_bertopic`，与上游 `bertopic` 包隔离，避免命名冲突。

## 核心特性

- **Rust 加速**：重写 HDBSCAN 树处理与全体成员概率、c-TF-IDF 以及 UMAP 余弦距离计算。
- **接口兼容**：公开 API 与 BERTopic 保持一致，`calculate_probabilities` 默认值与上游一致为 `False`。
- **数值一致**：核心改写使用本地安装的 BERTopic 和 HDBSCAN 作为外部对照，主题分配差异为 0，概率矩阵误差在浮点容差内。
- **内存保护**：超大规模概率计算自动切换流式 memmap 路径；UMAP 稠密距离矩阵在超出内存上限时支持分块计算并保持逐位一致。
- **模型变体**：支持动态主题、分层主题、多视角主题、监督与半监督主题建模等原版能力。

## 安装

当前 `0.0.4` 版本提供 CPython 3.8 及以上 Windows x64 与 Linux x86_64 稳定 ABI 轮子：

```bash
pip install fast-bertopic==0.0.4
```

安装语义嵌入与可视化扩展：

```bash
pip install "fast-bertopic[embedding,plotting]==0.0.4"
```

Windows 轮子标签为 `cp38-abi3-win_amd64`，Linux 轮子标签为 `cp38-abi3-manylinux2014_x86_64.manylinux_2_17_x86_64`，均使用 Python 3.8 稳定 ABI 构建，可在 CPython 3.8 至 3.14 的对应平台安装使用。Linux 轮子要求 glibc 2.17 及以上。其他平台需要从源码构建 Rust 扩展。

运行时依赖：

- `hdbscan>=0.8.29`
- `umap-learn>=0.5.0`，同时兼容 0.5.x 与 0.6.x 两套内部距离计算接口
- `numpy>=1.20.0`
- `pandas>=1.1.5`
- `scikit-learn>=1.0`
- `tqdm>=4.41.1`

可选扩展：

- `embedding`：`sentence-transformers>=0.4.1`，未安装时默认回退到 `TfidfVectorizer` 与 `TruncatedSVD` 组合
- `plotting`：`plotly>=4.7.0`，可视化功能所需
- `transformers`：`torch>=1.4.0`、`transformers>=3.5.1`，文本生成与零样本分类所需
- `vision`：`Pillow>=9.2.0`、`sentence-transformers>=0.4.1`，图像主题建模所需
- `datamap`：`datamapplot>=0.1`、`matplotlib>=3.8`、`plotly>=4.7.0`
- `fastembed`、`flair`、`gensim`、`spacy`、`use`：对应可选嵌入后端
- `docs`、`test`：文档构建与测试工具

源码开发依赖：

- Python 3.8 及以上
- Rust 工具链与 MSVC 链接器
- 运行时依赖由 `pyproject.toml` 指定

### 随包分发的 agent skill

`fast_bertopic/skills/fast-bertopic/SKILL.md` 随 wheel 分发，`references/` 下四份参考文档一并打包：`api.md`、`submodels.md`、`variants.md` 与 `pitfalls.md`。执行 `import fast_bertopic` 时，包按 `fast_bertopic.__version__` 将 skill 同步至 `~/.agents/skills/fast-bertopic`；目标目录已存在相同版本时不覆盖。

设置环境变量 `FAST_BERTOPIC_NO_SKILL=1` 可关闭自动同步。修改 skill 但未提升包版本时，可显式刷新：

```python
import fast_bertopic
fast_bertopic._skill_install.install(fast_bertopic.__version__, force=True)
```

skill 用于指导编码助手先确认建模任务、默认参数、最小示例与输出口径，再按需查阅API、子模型、主题变体与故障诊断细则。skill 仅使用仓库内相对路径，不改变 `fast_bertopic.__all__` 的公共接口范围。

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

使用预计算嵌入可以在不重复调用嵌入模型的情况下拟合：

```python
from fast_bertopic import BERTopic

topic_model = BERTopic(embedding_model=None)
topics, probabilities = topic_model.fit_transform(docs, embeddings=embeddings)
```

需要输出成员概率时显式开启：

```python
topic_model = BERTopic(calculate_probabilities=True)
topics, probabilities = topic_model.fit_transform(docs, embeddings=embeddings)
```

## 加速范围与边界

| 模块 | 改写内容 | 一致性说明 |
| --- | --- | --- |
| HDBSCAN | 树处理、全体成员概率 | 主题分配与上游一致，概率矩阵误差不超过浮点容差 |
| c-TF-IDF | 稀疏矩阵与主题词权重计算 | 主题词权重与上游一致 |
| UMAP | 余弦距离矩阵计算 | 支持 float32 与 float64 内核，兼容 umap-learn 0.5.x 与 0.6.x；新版 UMAP 返回 float32 距离矩阵时与上游逐位一致，旧版 UMAP 返回 float64 时自动回退上游路径；超内存时支持分块 |
| 概率流式路径 | 大样本 memmap 分块计算 | 不同分块大小结果逐位一致 |

Rust 重写覆盖本地建模核心，不替代嵌入模型推理本身。嵌入计算耗时取决于所选择的嵌入模型与运行设备。

`benchmark` 目录、测试数据和实验脚本保留在本地项目空间，不进入 GitHub 提交列表。

## 文档

完整文档见 [fast-bertopic 文档站点](https://tao-lk.github.io/fast-bertopic/)。

文档覆盖算法说明、子模型配置、模型变体、可视化、序列化与 API 参考。

## 项目信息

- 作者：洛卡
- 仓库：[github.com/tao-lk/fast-bertopic](https://github.com/tao-lk/fast-bertopic)
- 问题反馈：[GitHub Issues](https://github.com/tao-lk/fast-bertopic/issues)
- 首个版本：`0.0.1`
- 版本规则：后续每次发布仅递增 `0.0.1`，例如 `0.0.1`、`0.0.2`、`0.0.3`、`0.0.4`

## 上游致谢

本项目基于 Maarten P. Grootendorst 的 [BERTopic](https://github.com/MaartenGr/BERTopic) 0.17.4 实现进行加速改造，保留上游 MIT 许可与学术引用。

如果使用本项目的主题建模结果，请同时引用原论文：

```bibtex
@article{grootendorst2022bertopic,
  title={BERTopic: Neural topic modeling with a class-based TF-IDF procedure},
  author={Grootendorst, Maarten},
  journal={arXiv preprint arXiv:2203.05794},
  year={2022}
}
```

## 许可

MIT License，详见 [LICENSE](LICENSE)。
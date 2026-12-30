---
hide:
  - navigation
---

# Changelog

## **Version 0.0.4**
*Release date: 30 December, 2026*

第四个公开版本，版本号按 `0.0.1` 步长递增。

### 变更

- UMAP余弦距离补丁同时适配`umap-learn` 0.5.x的`umap.umap_.pairwise_distances`与0.6.x的`umap.distances.numba_aware_pairwise_distances`两种内部入口。
- 在`umap-learn` 0.5.12与0.6.1环境中验证余弦距离矩阵与上游逐位一致，并覆盖float32、float64、非连续输入与分块memmap路径。
- 新增Windows x64与Linux x86_64稳定ABI预编译轮子，Linux轮子标签为`cp38-abi3-manylinux2014_x86_64.manylinux_2_17_x86_64`。

## **Version 0.0.3**
*Release date: 30 December, 2026*

第三个公开版本，版本号按 `0.0.1` 步长递增。

### 变更

- 新增随包分发的agent skill，包含`SKILL.md`与`api.md`、`submodels.md`、`variants.md`、`pitfalls.md`四份参考文档。
- 导入`fast_bertopic`时按包版本将skill同步至`~/.agents/skills/fast-bertopic`，相同版本跳过覆盖，设置`FAST_BERTOPIC_NO_SKILL=1`可关闭同步。
- 轮子继续使用Python 3.8稳定ABI，标签为`cp38-abi3-win_amd64`。

## **Version 0.0.2**
*Release date: 30 December, 2026*

第二个公开版本，版本号按 `0.0.1` 步长递增。

### 变更

- 导入包名由 `bertopic` 改为 `fast_bertopic`，与上游 BERTopic 包隔离，避免命名冲突。
- 公开类、函数、方法和默认行为保持不变。
- 作者名称更新为洛卡。
- 移除基础依赖中的 `llvmlite`，将 `sentence-transformers` 与 `plotly` 移入 `embedding` 与 `plotting` 可选扩展，移除未使用的 `accelerate` 依赖。
- 新增 `transformers` 可选扩展，移除 `flair` 扩展中的冗余间接依赖声明。
- 移除未使用的 PyYAML 导入与废弃的 scikit-learn 1.0 之前兼容分支。
- 轮子继续使用 Python 3.8 稳定 ABI，标签为 `cp38-abi3-win_amd64`。

## **Version 0.0.1**
*Release date: 29 December, 2026*

首个公开版本，项目名称 `fast-bertopic`，版本号从 `0.0.1` 开始。后续版本每次仅递增 `0.0.1`。

### 核心改写

- 使用 Rust 重写 HDBSCAN 树处理与全体成员概率计算。
- 使用 Rust 重写 c-TF-IDF 主题词权重计算。
- 使用 Rust 重写 UMAP 余弦距离矩阵计算，支持 float32 与 float64。
- 增加 UMAP 距离矩阵内存预检查与分块 memmap 路径，超预算时自动切换。
- 保留大样本成员概率的流式 memmap 计算路径。

### 兼容性

- 保留 BERTopic 0.17.4 公开类、函数与方法签名。
- `calculate_probabilities` 默认值与上游一致，为 `False`。
- 以本地安装的 BERTopic 0.17.4 和 HDBSCAN 作为外部对照，主题分配、成员概率与主题词权重在测试样本上通过数值一致性验证。
- 导入包名保持 `bertopic`，安装名称为 `fast-bertopic`。
- Rust 扩展使用 Python 3.8 稳定 ABI 构建，可在 CPython 3.8 至 3.14 的 Windows x64 环境加载。
- 旧版 UMAP 对 float32 输入返回 float64 余弦距离矩阵时，距离计算自动回退上游路径，保持与当前环境上游结果完全一致。

### 发布边界

- 首发版本构建并发布 CPython 3.8 及以上 Windows x64 稳定 ABI 轮子，标签为 `cp38-abi3-win_amd64`。
- 其他操作系统平台尚未提供预编译轮子，需要从对应平台构建 Rust 扩展。
- 本次加速范围为本地建模核心，不包含嵌入模型推理。
- `benchmark` 与 `data` 目录不纳入 GitHub 提交。

### 上游致谢

本项目基于 Maarten P. Grootendorst 的 BERTopic 0.17.4 实现，保留上游 MIT 许可。上游历史版本记录见 [BERTopic releases](https://github.com/MaartenGr/BERTopic/releases)。
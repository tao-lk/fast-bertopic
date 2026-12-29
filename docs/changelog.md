---
hide:
  - navigation
---

# Changelog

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
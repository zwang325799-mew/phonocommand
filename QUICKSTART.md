# PhonoCommand 快速入门

本文档提供了一个关于如何使用 `phonocommand` 库的快速、轻量级的指南。

## 1. 安装

首先，请确保您已经通过 `pip` 安装了 `clap-ipa` `phonocommand` 包。在您的项目根目录下运行：

```bash
pip install -e ./clap-ipa
pip install -e .
```

## 2. 确认安装+基本用法

以下是一些预制的基础案例，详情可以直接进去看

```bash
python examples/basic_usage.py 
python examples/rejection_usage.py
```

## 3. 关键文件

目前其实必要的只有以下文件，其他是试验内容，可以无视

```bash
data/samples
clap-ipa
src
pyproject.toml
```
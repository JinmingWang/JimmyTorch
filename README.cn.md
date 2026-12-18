<h1 align="center">
  <img src="docs/assets/images/jimmytorch-tensor-prism.svg" width="240" alt="JimmyTorch 棱镜标志，代表数据集、模型与实验">
</h1>

<p align="center">
  一个紧凑的 PyTorch 科研框架，把数据集、模型和训练循环连接成可复现、可观察的实验。
</p>

<p align="center">
  <a href="docs/index.html"><img alt="文档" src="https://img.shields.io/badge/docs-HTML-54e0b1?style=flat-square"></a>
  <img alt="Python 3.10+" src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white">
  <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-framework-EE4C2C?style=flat-square&logo=pytorch&logoColor=white">
  <a href="LICENSE"><img alt="Apache-2.0 许可证" src="https://img.shields.io/badge/license-Apache--2.0-f5c76a?style=flat-square"></a>
</p>

<p align="center">
  <a href="README.md">English</a> · <a href="README.cn.md">简体中文</a>
</p>

<p align="center">
  <img src="docs/assets/images/architecture.svg" alt="JimmyTorch 架构：数据集经过模型和训练流程，形成持久化实验记录">
</p>

## 从科研代码到实验依据

JimmyTorch 通过少量明确的接口组织完整科研流程，而不是用庞大的训练平台隐藏研究代码：

| 构建 | 运行 | 观察 |
|---|---|---|
| 字典式数据集接口、可复用模型组件 | 代码化配置、混合精度、评估、调度与检查点 | SQLite 实验记录、实时进度、跨实验对比、图像、笔记与模型结构 |

训练循环不依赖浏览器服务。实验数据首先保存在本地，实时状态则通过异步、尽力而为的方式上报。

## 灵活的实验组合空间

<p align="center">
  <img src="docs/assets/images/experiment-space.svg" alt="JimmyTorch 实验组合空间：每个数据集都可与每个模型组合，每个组合支持多次运行，并可形成多个实验">
</p>

数据集和模型是可以自由复用的维度，而不是固定的一对一关系。每种组合都可以采用不同配置反复运行，并作为可对比的实验结果保留下来。

## Experiment Manager

<p align="center">
  <img src="docs/assets/images/experiment-manager.png" alt="经过脱敏的 JimmyTorch Experiment Manager，展示实时训练状态与多实验对比">
</p>

一个独立服务即可同时查看当前训练和历史实验，包括资源状态、运行时学习率控制、实验树、标量曲线对比、图像、摘要、笔记和模型结构视图。

点击 **Compare models**，可以按模型测量值、自定义指标或数值型超参数绘制散点图，每个点对应一次训练。详见[模型对比指南](docs/experiment-manager.html#comparison)。

## 训练队列

从项目根目录启动 Experiment Manager，打开 **Training Queue → Templates → SampleCNN → Use**，填写新的运行目录名和实验说明，点击 **Add to queue** 即可提交。[自带模板](TrainingTemplates.json)与 [main.train](main.py) 都采用 10 轮训练计划。

- **Add training → Experiment** 用六列分别配置实验、优化器、模型、训练集、验证集和测试集。任务启动后直接调用项目的 `start()`。
- **Templates → New template** 和 **Save as template** 只保存配置。修改或删除模板不会改变已经提交的任务。
- **Add training → train()** 适合需要额外 Python 逻辑的任务。面板会静态扫描项目根目录下全部 `.py` 文件，无需特定文件名前缀。

也可以从 Python 提交。以下代码会依次运行两个独立任务，每个任务使用新的解释器，提交脚本可以立即退出。

```python
from Training import TrainingQueue
from main import train

queue = TrainingQueue()
job = queue.add_experiment(
    "SampleCNN", dir_name="higher_lr", comments="将默认学习率翻倍，比较验证损失。",
    optimizer_cfg={"lr": 2e-5},
)
short = queue.add(train, run_name="short", n_epochs=3, batch_size=32)
print(queue)
```

Experiment 任务用 `dir_name` 指定目录。`queue.add` 按训练函数的参数名传值。要让面板自动发现入口，每个文件在顶层定义一个不带装饰器的同步 `train` 函数，逐一声明可按名称传入的参数。默认值使用字面量或在函数前定义的字面量常量。直接启动训练的代码放在 `if __name__ == "__main__":` 内。其他可导入的函数可用 `queue.register(train)` 注册。项目内嵌 JimmyTorch 时，从 `JimmyTorch.Training` 导入 `TrainingQueue`。

示例 Trainer 默认每个 epoch 验证一次。大数据集只训练一轮时，可在[实验常量](docs/zh/training.html#constants)中设置 `n_epochs=1, eval_unit="step", eval_interval=500`，也可以将这三个参数传给 `main.train`。每完成 500 个训练 batch 就验证一次，最后一步也会验证，恰好到期时只执行一次。

训练成功后，实验会尝试执行前向性能分析。直接运行 `python main.py` 还会用最佳权重单独测试，队列中的示例训练不会读取测试集。

[Python 队列用法](docs/training.html#queue) · [实验配置约定](docs/training.html#experiment-editor) · [图形界面操作](docs/experiment-manager.html#queue)

在 Experiment 的优化器菜单中选择 [MuonAdamW](docs/zh/training.html#muon)，即可让隐藏层矩阵使用 Muon，其余参数使用 AdamW。两者共用面板显示的基础学习率。

## 快速开始

```bash
git clone https://github.com/JinmingWang/JimmyTorch.git
cd JimmyTorch

# 可选面板。首次使用及前端更新后需要构建。
python -m pip install aiohttp
npm --prefix Training/ExperimentManager/frontend ci
npm --prefix Training/ExperimentManager/frontend run build
python -m Training.ExperimentManager

# 在另一个终端运行自带的 MNIST 示例。
python main.py
```

当前仓库直接从源码使用，尚未提供固定版本的依赖清单。请先为当前平台安装 PyTorch，再参考英文的[入门指南](docs/getting-started.html)安装运行时和可选依赖。

## 项目结构

```text
Datasets/                     批处理接口与数据预处理工具
Models/                       模型基类、网络层、损失和注意力模块
Optimizers/                   Muon 与 AdamW 混合优化器
DiffusionModels/              DDPM、DDIM、Score-SDE 与 DPM-Solver++ 过程
Training/TrainingQueue/       训练队列与后台执行
Training/ExperimentManager/   本地记录、实时客户端、服务端与可视化界面
JimmyExperiment.py            组件构建与实验生命周期
JimmyTrainer.py               训练、评估、调度与检查点
SKILL/jimmytorch/              面向 LLM 的项目指南
docs/                          面向开发者的英文文档
```

## 文档

- [架构概览](docs/index.html)
- [入门指南](docs/getting-started.html)
- [数据集开发](docs/datasets.html)
- [模型开发](docs/models.html)
- [训练与评估](docs/training.html)
- [Experiment Manager](docs/experiment-manager.html)
- [专项工具](docs/utilities.html)
- [API 参考](docs/api.html)

## 分布式训练（独立入口）

单进程示例使用 `JimmyTrainer` 和 `JimmyExperiment`。分布式训练使用 `Distributed` 包中的 `DistributedJimmy*` 类，沿用模型的 `trainStep` 和 `backwardOptimize` 接口。

```bash
# 单机四卡：batch_size 表示每张 GPU 的批量大小。
torchrun --standalone --nproc-per-node=4 distributed_main.py

# 两台机器，每台四卡。两台都执行，将 NODE_RANK 分别改为 0 和 1。
# PRIMARY_HOST 是主节点可访问的主机名或 IP。
JIMMY_DASHBOARD_HOST=PRIMARY_HOST torchrun --nnodes=2 --nproc-per-node=4 \
  --node-rank=NODE_RANK --master-addr=PRIMARY_HOST --master-port=29500 \
  --max-restarts=0 distributed_main.py
```

在主节点启动网页服务：`python -m Training.ExperimentManager --host 0.0.0.0 --port 9000`。各节点使用相同代码和逻辑一致的数据；`data_prepare_scope` 可选 `none`（已准备好）、`shared`（全局准备一次）或 `per_node`（每台机器准备一次）。

新模型仍使用 `trainStep(batch)`，其中通过 `self(...)` 前向计算，并且每批调用一次 `self.backwardOptimize(loss)`。可以自定义优化方法，但各 rank 的前向/反向流程必须一致。首版不支持多优化器、梯度累积或弹性恢复。验证、日志和权重保存由全局 rank 0 执行；学习率不会自动缩放，BatchNorm 统计保持每卡独立。检查点只保存模型权重。

Experiment Manager 同时适配旧流程和新流程，按机器显示所有可检测 GPU，包括空闲设备和训练 rank 分配。读数是设备整体使用量；缺失读数显示“—”，过期的节点报告会单独标记。安装 `nvidia-ml-py` 可启用 NVIDIA 监控。详见[分布式训练指南](docs/distributed.html)。

## 项目状态

JimmyTorch 是一个随着实际研究持续演进的个人科研框架。在其他项目中使用时，请结合当前源码和文档进行确认。

项目采用 [Apache License 2.0](LICENSE) 许可证。

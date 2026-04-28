# 基于GCN的社交网络用户行为预测

## 项目简介

本项目实现了一个基于图卷积网络（Graph Convolutional Network, GCN）的社交网络用户行为预测系统。通过构建用户交互图网络，利用图卷积层聚合邻居特征，预测用户下一时刻的点击行为。项目重点验证了不同邻接矩阵归一化方法对消息传递效率和预测准确率的影响。

## 核心功能

### 1. 社交网络数据生成
- 模拟用户特征（年龄、性别、活跃度、偏好等）
- 构建用户社交关系图
- 生成用户点击行为序列
- 支持自定义用户数量、物品数量、图的平均度数等参数

### 2. 多种邻接矩阵归一化方法

本项目实现并对比了以下五种归一化方法：

#### 2.1 对称归一化 (Symmetric Normalization)
**公式：** 
$$\hat{A} = D^{-1/2} A D^{-1/2}$$

其中 $A$ 是邻接矩阵，$D$ 是度矩阵。

**特点：**
- GCN论文中经典的归一化方法
- 对源节点和目标节点的度数都进行归一化
- 适用于无向图，保持对称性
- 消息传递时考虑了邻居节点的重要性

**适用场景：** 社交网络分析、节点分类等无向图任务

#### 2.2 行归一化 (Row Normalization)
**公式：** 
$$\hat{A} = D^{-1} A$$

**特点：**
- 对每一行进行归一化，使每行和为1
- 等价于计算邻居特征的加权平均
- 简单直观，计算效率高

**适用场景：** 需要聚合邻居特征均值的任务

#### 2.3 列归一化 (Column Normalization)
**公式：** 
$$\hat{A} = A D^{-1}$$

**特点：**
- 对每一列进行归一化
- 较少使用，但在某些特定场景下有优势
- 考虑的是每个节点作为邻居的重要性

**适用场景：** 特定的传播模型

#### 2.4 平均聚合 (Mean Aggregation)
**公式：** 
$$\hat{A}_{ij} = \frac{1}{d_i}$$
其中 $d_i$ 是节点 $i$ 的度数

**特点：**
- 简单的平均池化操作
- 每个邻居的权重相等
- 不考虑边的权重

**适用场景：** 基础的消息传递基准

#### 2.5 求和聚合 (Sum Aggregation)
**公式：** 
$$\hat{A} = A$$

**特点：**
- 直接对邻居特征求和
- 不进行任何归一化
- 度数高的节点会有更大的激活值

**适用场景：** 需要保留度数信息的任务

### 3. 图卷积网络模型
- 多层图卷积层
- 支持自定义隐藏层维度
- 集成Dropout正则化
- 消息传递统计分析

### 4. 实验对比框架
- 自动训练和评估多种归一化方法
- 早停机制防止过拟合
- 详细的指标追踪（准确率、F1、精确率、召回率）
- 训练过程可视化
- 消息传递效率分析

## 项目结构

```
427ev05/
├── src/
│   ├── __init__.py
│   ├── models/
│   │   ├── __init__.py
│   │   ├── gcn_layers.py      # 自定义GCN层和归一化方法
│   │   └── gcn_model.py       # GCN模型实现
│   └── utils/
│       ├── __init__.py
│       ├── data_loader.py     # 数据生成和预处理
│       └── trainer.py         # 训练器和对比实验框架
├── main.py                     # 主程序入口
├── requirements.txt            # 依赖包
└── README.md                   # 本说明文档
```

## 安装说明

### 环境要求
- Python 3.7+
- PyTorch 1.10+
- PyTorch Geometric 2.0+

### 安装步骤

1. 克隆或下载项目代码

2. 创建虚拟环境（推荐）
```bash
python -m venv venv
source venv/bin/activate  # Linux/Mac
# 或者
venv\Scripts\activate  # Windows
```

3. 安装PyTorch（根据您的CUDA版本）
```bash
# 对于CUDA 11.3
pip install torch==1.12.0+cu113 --extra-index-url https://download.pytorch.org/whl/cu113

# 对于CPU版本
pip install torch==1.12.0+cpu --extra-index-url https://download.pytorch.org/whl/cpu
```

4. 安装PyTorch Geometric
```bash
# 首先安装依赖
pip install torch-scatter torch-sparse torch-cluster torch-spline-conv -f https://data.pyg.org/whl/torch-1.12.0+cpu.html

# 然后安装PyG
pip install torch-geometric
```

5. 安装其他依赖
```bash
pip install -r requirements.txt
```

## 使用方法

### 基本用法

运行默认配置的对比实验：

```bash
python main.py
```

### 参数说明

可以通过命令行参数自定义实验配置：

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `--num_users` | int | 500 | 社交网络中的用户数量 |
| `--num_items` | int | 100 | 可供点击的物品数量 |
| `--avg_degree` | int | 5 | 社交图的平均度数 |
| `--num_time_steps` | int | 10 | 点击序列的时间步数 |
| `--hidden_dims` | list | [128, 64] | GCN隐藏层维度 |
| `--dropout` | float | 0.5 | Dropout率 |
| `--learning_rate` | float | 0.01 | 学习率 |
| `--weight_decay` | float | 5e-4 | 权重衰减 |
| `--epochs` | int | 100 | 训练轮数 |
| `--normalizations` | list | 全部 | 要对比的归一化方法 |
| `--seed` | int | 42 | 随机种子 |
| `--no_cuda` | bool | False | 禁用CUDA |
| `--output_dir` | str | ./results | 结果输出目录 |
| `--verbose` | bool | True | 打印详细输出 |

### 高级用法示例

1. 只对比特定的归一化方法：
```bash
python main.py --normalizations symmetric row mean
```

2. 使用更大的网络和更多训练轮数：
```bash
python main.py --num_users 1000 --hidden_dims 256 128 64 --epochs 200
```

3. 调整超参数进行调优：
```bash
python main.py --learning_rate 0.001 --dropout 0.6 --weight_decay 1e-4
```

4. 使用CPU进行训练：
```bash
python main.py --no_cuda
```

## 输出说明

程序运行后会在 `output_dir` 目录下生成以下文件：

### 1. 结果摘要文件 (`results_summary_{timestamp}.json`)
包含所有归一化方法的详细训练和测试指标：
- 测试准确率、F1分数、精确率、召回率
- 最佳验证准确率
- 平均每轮训练时间
- 总训练轮数
- 完整的训练历史

### 2. 对比图 (`comparison_{timestamp}.png`)
包含三个子图：
- 各归一化方法的测试准确率对比
- 各归一化方法的测试F1分数对比
- 各归一化方法的训练效率对比（每轮时间）

### 3. 训练曲线图 (`training_curves_{timestamp}.png`)
包含：
- 准确率变化曲线（训练和验证）
- 损失变化曲线（训练和验证）
- F1分数变化曲线（训练和验证）

## 实验设计与分析

### 实验目的
1. 验证不同邻接矩阵归一化方法对GCN预测性能的影响
2. 分析各方法在消息传递过程中的效率差异
3. 提供社交网络用户行为预测的最佳实践建议

### 评估指标
- **准确率 (Accuracy):** 预测正确的样本比例
- **F1分数:** 精确率和召回率的调和平均
- **精确率 (Precision):** 预测为正样本中实际为正样本的比例
- **召回率 (Recall):** 实际为正样本中被正确预测的比例

### 预期结果分析

基于理论分析，预期的性能排序可能为：

1. **对称归一化 (Symmetric):** 通常表现最佳，因为它同时考虑了源节点和目标节点的度数，在无向图上有良好的理论保证

2. **行归一化 (Row):** 性能接近对称归一化，计算更简单

3. **平均聚合 (Mean):** 作为基准方法，性能稳定

4. **列归一化 (Column):** 性能可能因任务而异

5. **求和聚合 (Sum):** 可能因度数差异导致数值不稳定，需要配合BatchNorm使用

## 消息传递效率分析

项目中的 `MessagePassingAnalyzer` 类会追踪以下统计指标：

- **归一化系数统计：** 均值、标准差、最小值、最大值
- **消息统计：** 消息值的均值和标准差
- **图结构统计：** 平均度数、边数、节点数

这些指标有助于理解：
1. 不同归一化方法如何缩放邻居消息
2. 消息传递过程中的数值稳定性
3. 图结构对消息传递的影响

## 扩展功能

### 添加新的归一化方法
在 `src/models/gcn_layers.py` 中的 `NormalizationMethods` 类添加新的静态方法即可。

### 使用真实数据
修改 `src/utils/data_loader.py` 中的 `SocialNetworkDataGenerator` 类，添加从文件加载真实社交网络数据的方法。

### 尝试其他GNN变体
可以在 `src/models/gcn_model.py` 中添加其他图神经网络层，如：
- GAT (Graph Attention Network)
- GraphSAGE
- GIN (Graph Isomorphism Network)

## 常见问题

### Q1: PyTorch Geometric 安装失败怎么办？
A: 请确保您的PyTorch版本与PyTorch Geometric的版本匹配。参考官方安装指南：https://pytorch-geometric.readthedocs.io/en/latest/notes/installation.html

### Q2: 如何使用自己的数据集？
A: 您可以修改 `SocialNetworkDataGenerator` 类，或者创建新的数据加载类。关键是要构建符合 PyTorch Geometric `Data` 对象格式的数据，包含：
- `x`: 节点特征矩阵
- `edge_index`: 边索引
- `edge_attr` (可选): 边属性
- `y`: 标签

### Q3: 训练时间太长怎么办？
A: 可以尝试以下方法：
- 减少 `--num_users` 或 `--num_items`
- 减少 `--epochs` 或启用早停
- 使用GPU加速（确保正确安装了CUDA版本的PyTorch）
- 减少隐藏层维度

### Q4: 不同归一化方法结果差异很大正常吗？
A: 是的，这是正常现象。不同的归一化方法适合不同的任务和数据分布。这正是本项目要验证的核心问题。一般来说：
- 对称归一化在大多数节点分类任务中表现稳定
- 求和聚合在图规模差异大时可能不稳定
- 行归一化是一个简单有效的折中选择

## 参考文献

1. Kipf, T. N., & Welling, M. (2017). Semi-supervised classification with graph convolutional networks. ICLR.

2. Hamilton, W. L., Ying, R., & Leskovec, J. (2017). Inductive representation learning on large graphs. NeurIPS.

3. Veličković, P., Cucurull, G., Casanova, A., Romero, A., Lio, P., & Bengio, Y. (2018). Graph attention networks. ICLR.

4. Xu, K., Hu, W., Leskovec, J., & Jegelka, S. (2019). How powerful are graph neural networks? ICLR.

## 许可证

MIT License

## 联系方式

如有问题或建议，欢迎提出Issue或Pull Request。

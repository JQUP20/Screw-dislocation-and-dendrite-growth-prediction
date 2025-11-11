# 螺位错与枝晶生长预测 | Screw Dislocation and Dendrite Growth Prediction

深度学习模型用于预测合金在不同冷却速率下的螺位错结构和枝晶生长模式。

A deep learning model for predicting screw dislocation structure and dendrite growth patterns in alloys under different cooling rates.

## 项目简介 | Project Overview

本项目使用深度学习技术预测金属合金在凝固过程中的微观结构演化：
- **螺位错结构预测**：预测晶体缺陷的形成和分布
- **枝晶生长模式**：预测枝晶形态和生长速率

This project uses deep learning to predict microstructure evolution during solidification of metal alloys:
- **Screw Dislocation Prediction**: Predict formation and distribution of crystal defects
- **Dendrite Growth Patterns**: Predict dendrite morphology and growth rates

## 输入特征 | Input Features

- 合金成分（各元素含量百分比）| Alloy composition (element percentages)
- 冷却速率 | Cooling rate
- 初始温度 | Initial temperature
- 环境条件 | Environmental conditions
- 其他物理参数 | Other physical parameters

## 输出预测 | Output Predictions

- 螺位错密度和分布 | Screw dislocation density and distribution
- 枝晶臂间距 | Secondary dendrite arm spacing (SDAS)
- 枝晶生长速率 | Dendrite growth velocity
- 微观结构参数 | Microstructure parameters

## 项目结构 | Project Structure

```
Screw-dislocation-and-dendrite-growth-prediction/
├── src/
│   ├── models/          # 模型定义 | Model definitions
│   ├── data/            # 数据处理 | Data processing
│   └── utils/           # 工具函数 | Utility functions
├── data/
│   ├── raw/             # 原始数据 | Raw data
│   └── processed/       # 处理后数据 | Processed data
├── models/
│   └── saved/           # 保存的模型 | Saved models
├── notebooks/           # Jupyter notebooks
├── requirements.txt     # 依赖包 | Dependencies
└── README.md
```

## 安装 | Installation

```bash
# 克隆仓库 | Clone repository
git clone <repository-url>
cd Screw-dislocation-and-dendrite-growth-prediction

# 安装依赖 | Install dependencies
pip install -r requirements.txt
```

## 使用方法 | Usage

### 1. 数据准备 | Data Preparation

```python
from src.data.preprocessor import AlloyDataPreprocessor

# 加载和预处理数据 | Load and preprocess data
preprocessor = AlloyDataPreprocessor()
X_train, y_train = preprocessor.load_data('data/raw/alloy_data.csv')
```

### 2. 模型训练 | Model Training

```python
from src.models.dislocation_model import DislocationDendriteNet
from src.train import train_model

# 创建模型 | Create model
model = DislocationDendriteNet(input_dim=10, hidden_dims=[128, 256, 128])

# 训练模型 | Train model
train_model(model, X_train, y_train, epochs=100)
```

### 3. 预测 | Prediction

```python
from src.predict import predict

# 准备输入数据 | Prepare input data
alloy_composition = [0.3, 0.2, 0.1, ...]  # 合金成分
cooling_rate = 10.0  # 冷却速率 (K/s)

# 进行预测 | Make prediction
predictions = predict(model, alloy_composition, cooling_rate)
print(f"螺位错密度: {predictions['dislocation_density']}")
print(f"枝晶臂间距: {predictions['dendrite_spacing']}")
```

## 模型架构 | Model Architecture

本项目实现了多任务深度神经网络，同时预测螺位错和枝晶生长特性：
- **输入层**：接受合金成分和工艺参数
- **隐藏层**：多层全连接网络，使用批归一化和Dropout
- **输出层**：
  - 螺位错预测分支
  - 枝晶生长预测分支

The project implements a multi-task deep neural network to predict both dislocation and dendrite characteristics:
- **Input Layer**: Accepts alloy composition and process parameters
- **Hidden Layers**: Multiple fully connected layers with batch normalization and dropout
- **Output Layers**:
  - Dislocation prediction branch
  - Dendrite growth prediction branch

## 性能指标 | Performance Metrics

- Mean Absolute Error (MAE)
- Root Mean Square Error (RMSE)
- R² Score

## 贡献 | Contributing

欢迎提交问题和拉取请求！| Issues and pull requests are welcome!

## 许可证 | License

MIT License

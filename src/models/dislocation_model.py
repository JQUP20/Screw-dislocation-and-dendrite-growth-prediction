"""
深度学习模型定义
Deep Learning Model for Screw Dislocation and Dendrite Growth Prediction
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple, Optional


class DislocationDendriteNet(nn.Module):
    """
    多任务神经网络用于预测螺位错和枝晶生长
    Multi-task Neural Network for Dislocation and Dendrite Prediction

    Architecture:
        - Shared feature extraction layers
        - Separate output heads for different predictions
    """

    def __init__(self,
                 input_dim: int,
                 hidden_dims: List[int] = [128, 256, 256, 128],
                 output_dim: int = 4,
                 dropout_rate: float = 0.3,
                 use_batch_norm: bool = True):
        """
        初始化模型

        Args:
            input_dim: 输入特征维度 | Input feature dimension
            hidden_dims: 隐藏层维度列表 | List of hidden layer dimensions
            output_dim: 输出维度 | Output dimension (4: dislocation_density, sdas, growth_velocity, grain_size)
            dropout_rate: Dropout比率 | Dropout rate
            use_batch_norm: 是否使用批归一化 | Whether to use batch normalization
        """
        super(DislocationDendriteNet, self).__init__()

        self.input_dim = input_dim
        self.hidden_dims = hidden_dims
        self.output_dim = output_dim
        self.dropout_rate = dropout_rate
        self.use_batch_norm = use_batch_norm

        # 构建共享特征提取层
        # Build shared feature extraction layers
        layers = []
        prev_dim = input_dim

        for i, hidden_dim in enumerate(hidden_dims):
            # 全连接层 | Fully connected layer
            layers.append(nn.Linear(prev_dim, hidden_dim))

            # 批归一化 | Batch normalization
            if use_batch_norm:
                layers.append(nn.BatchNorm1d(hidden_dim))

            # 激活函数 | Activation function
            layers.append(nn.ReLU())

            # Dropout
            if dropout_rate > 0:
                layers.append(nn.Dropout(dropout_rate))

            prev_dim = hidden_dim

        self.shared_layers = nn.Sequential(*layers)

        # 输出层
        # Output layer
        self.output_layer = nn.Linear(prev_dim, output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播

        Args:
            x: 输入张量 [batch_size, input_dim] | Input tensor

        Returns:
            output: 输出张量 [batch_size, output_dim] | Output tensor
        """
        # 共享特征提取
        features = self.shared_layers(x)

        # 输出
        output = self.output_layer(features)

        return output


class MultiTaskDislocationDendriteNet(nn.Module):
    """
    多任务神经网络，使用分离的输出头
    Multi-task Neural Network with Separate Output Heads

    This version has separate prediction heads for:
        1. Dislocation properties (density)
        2. Dendrite properties (SDAS, growth velocity, grain size)
    """

    def __init__(self,
                 input_dim: int,
                 shared_dims: List[int] = [128, 256, 256],
                 dislocation_dims: List[int] = [128, 64],
                 dendrite_dims: List[int] = [128, 64],
                 dropout_rate: float = 0.3,
                 use_batch_norm: bool = True):
        """
        初始化多任务模型

        Args:
            input_dim: 输入特征维度 | Input feature dimension
            shared_dims: 共享层维度 | Shared layer dimensions
            dislocation_dims: 螺位错分支维度 | Dislocation branch dimensions
            dendrite_dims: 枝晶分支维度 | Dendrite branch dimensions
            dropout_rate: Dropout比率 | Dropout rate
            use_batch_norm: 是否使用批归一化 | Whether to use batch normalization
        """
        super(MultiTaskDislocationDendriteNet, self).__init__()

        # 共享特征提取层
        # Shared feature extraction layers
        shared_layers = []
        prev_dim = input_dim

        for dim in shared_dims:
            shared_layers.append(nn.Linear(prev_dim, dim))
            if use_batch_norm:
                shared_layers.append(nn.BatchNorm1d(dim))
            shared_layers.append(nn.ReLU())
            if dropout_rate > 0:
                shared_layers.append(nn.Dropout(dropout_rate))
            prev_dim = dim

        self.shared_layers = nn.Sequential(*shared_layers)

        # 螺位错预测分支
        # Dislocation prediction branch
        dislocation_layers = []
        prev_dim = shared_dims[-1]

        for dim in dislocation_dims:
            dislocation_layers.append(nn.Linear(prev_dim, dim))
            if use_batch_norm:
                dislocation_layers.append(nn.BatchNorm1d(dim))
            dislocation_layers.append(nn.ReLU())
            if dropout_rate > 0:
                dislocation_layers.append(nn.Dropout(dropout_rate))
            prev_dim = dim

        self.dislocation_layers = nn.Sequential(*dislocation_layers)
        self.dislocation_output = nn.Linear(prev_dim, 1)  # 输出：位错密度

        # 枝晶预测分支
        # Dendrite prediction branch
        dendrite_layers = []
        prev_dim = shared_dims[-1]

        for dim in dendrite_dims:
            dendrite_layers.append(nn.Linear(prev_dim, dim))
            if use_batch_norm:
                dendrite_layers.append(nn.BatchNorm1d(dim))
            dendrite_layers.append(nn.ReLU())
            if dropout_rate > 0:
                dendrite_layers.append(nn.Dropout(dropout_rate))
            prev_dim = dim

        self.dendrite_layers = nn.Sequential(*dendrite_layers)
        self.dendrite_output = nn.Linear(prev_dim, 3)  # 输出：SDAS, 生长速率, 晶粒尺寸

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        前向传播

        Args:
            x: 输入张量 [batch_size, input_dim] | Input tensor

        Returns:
            dislocation_pred: 螺位错预测 [batch_size, 1] | Dislocation predictions
            dendrite_pred: 枝晶预测 [batch_size, 3] | Dendrite predictions
        """
        # 共享特征提取
        shared_features = self.shared_layers(x)

        # 螺位错预测分支
        dislocation_features = self.dislocation_layers(shared_features)
        dislocation_pred = self.dislocation_output(dislocation_features)

        # 枝晶预测分支
        dendrite_features = self.dendrite_layers(shared_features)
        dendrite_pred = self.dendrite_output(dendrite_features)

        return dislocation_pred, dendrite_pred


class ResidualBlock(nn.Module):
    """
    残差块用于深层网络
    Residual Block for Deep Networks
    """

    def __init__(self, dim: int, dropout_rate: float = 0.3):
        super(ResidualBlock, self).__init__()

        self.fc1 = nn.Linear(dim, dim)
        self.bn1 = nn.BatchNorm1d(dim)
        self.fc2 = nn.Linear(dim, dim)
        self.bn2 = nn.BatchNorm1d(dim)
        self.dropout = nn.Dropout(dropout_rate)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x

        out = self.fc1(x)
        out = self.bn1(out)
        out = F.relu(out)
        out = self.dropout(out)

        out = self.fc2(out)
        out = self.bn2(out)

        out += residual
        out = F.relu(out)

        return out


class DeepResidualNet(nn.Module):
    """
    使用残差连接的深度网络
    Deep Network with Residual Connections
    """

    def __init__(self,
                 input_dim: int,
                 hidden_dim: int = 256,
                 num_residual_blocks: int = 4,
                 output_dim: int = 4,
                 dropout_rate: float = 0.3):
        """
        初始化深度残差网络

        Args:
            input_dim: 输入特征维度 | Input feature dimension
            hidden_dim: 隐藏层维度 | Hidden layer dimension
            num_residual_blocks: 残差块数量 | Number of residual blocks
            output_dim: 输出维度 | Output dimension
            dropout_rate: Dropout比率 | Dropout rate
        """
        super(DeepResidualNet, self).__init__()

        # 输入映射层
        self.input_layer = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout_rate)
        )

        # 残差块
        self.residual_blocks = nn.ModuleList([
            ResidualBlock(hidden_dim, dropout_rate)
            for _ in range(num_residual_blocks)
        ])

        # 输出层
        self.output_layer = nn.Linear(hidden_dim, output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播

        Args:
            x: 输入张量 [batch_size, input_dim] | Input tensor

        Returns:
            output: 输出张量 [batch_size, output_dim] | Output tensor
        """
        x = self.input_layer(x)

        for block in self.residual_blocks:
            x = block(x)

        output = self.output_layer(x)

        return output


def count_parameters(model: nn.Module) -> int:
    """
    计算模型参数数量
    Count number of trainable parameters

    Args:
        model: PyTorch模型 | PyTorch model

    Returns:
        参数数量 | Number of parameters
    """
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def get_model(model_type: str = 'standard', **kwargs) -> nn.Module:
    """
    获取指定类型的模型
    Get model of specified type

    Args:
        model_type: 模型类型 ('standard', 'multitask', 'residual') | Model type
        **kwargs: 模型参数 | Model parameters

    Returns:
        model: PyTorch模型 | PyTorch model
    """
    if model_type == 'standard':
        return DislocationDendriteNet(**kwargs)
    elif model_type == 'multitask':
        return MultiTaskDislocationDendriteNet(**kwargs)
    elif model_type == 'residual':
        return DeepResidualNet(**kwargs)
    else:
        raise ValueError(f"Unknown model type: {model_type}")

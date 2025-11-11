"""
预测模块
Prediction Module
"""

import torch
import numpy as np
from typing import Dict, Optional, Tuple
import os

from src.models.dislocation_model import DislocationDendriteNet
from src.data.preprocessor import AlloyDataPreprocessor


class DislocationDendritePredictor:
    """
    螺位错和枝晶生长预测器
    Predictor for Screw Dislocation and Dendrite Growth
    """

    def __init__(self,
                 model_path: str,
                 scaler_dir: str,
                 device: str = 'cpu'):
        """
        初始化预测器

        Args:
            model_path: 模型文件路径 | Path to model file
            scaler_dir: 缩放器目录 | Directory containing scalers
            device: 设备 | Device
        """
        self.device = device

        # 加载预处理器
        self.preprocessor = AlloyDataPreprocessor()
        self.preprocessor.load_scaler(scaler_dir)

        # 加载模型
        checkpoint = torch.load(model_path, map_location=device)

        # 从检查点推断模型参数
        # 这里我们需要知道模型的架构参数
        # 在实际使用中,应该保存这些参数或使用配置文件
        self.model = None  # 需要手动设置或从配置加载

    def set_model(self, model: torch.nn.Module):
        """
        设置模型
        Set the model

        Args:
            model: PyTorch模型 | PyTorch model
        """
        self.model = model.to(self.device)
        self.model.eval()

    def predict_from_features(self,
                            alloy_composition: np.ndarray,
                            cooling_rate: float,
                            initial_temp: float,
                            undercooling: float,
                            pressure: float) -> Dict[str, float]:
        """
        从特征进行预测

        Args:
            alloy_composition: 合金成分数组 | Alloy composition array
            cooling_rate: 冷却速率 (K/s) | Cooling rate
            initial_temp: 初始温度 (K) | Initial temperature
            undercooling: 过冷度 (K) | Undercooling
            pressure: 压力 (MPa) | Pressure

        Returns:
            predictions: 预测结果字典 | Dictionary of predictions
        """
        if self.model is None:
            raise ValueError("Model not set. Call set_model() first.")

        # 构建特征向量
        features = np.concatenate([
            alloy_composition,
            [cooling_rate, initial_temp, undercooling, pressure]
        ])

        # 预处理
        features = features.reshape(1, -1)
        features_scaled, _ = self.preprocessor.transform(features)

        # 预测
        with torch.no_grad():
            features_tensor = torch.FloatTensor(features_scaled).to(self.device)
            predictions_scaled = self.model(features_tensor)
            predictions = self.preprocessor.inverse_transform_targets(
                predictions_scaled.cpu().numpy()
            )

        # 构建结果字典
        target_names = self.preprocessor.target_names
        result = {
            name: float(pred)
            for name, pred in zip(target_names, predictions[0])
        }

        return result

    def predict_batch(self, X: np.ndarray) -> np.ndarray:
        """
        批量预测

        Args:
            X: 特征矩阵 [n_samples, n_features] | Feature matrix

        Returns:
            predictions: 预测结果 [n_samples, n_targets] | Predictions
        """
        if self.model is None:
            raise ValueError("Model not set. Call set_model() first.")

        # 预处理
        X_scaled, _ = self.preprocessor.transform(X)

        # 预测
        with torch.no_grad():
            X_tensor = torch.FloatTensor(X_scaled).to(self.device)
            predictions_scaled = self.model(X_tensor)
            predictions = self.preprocessor.inverse_transform_targets(
                predictions_scaled.cpu().numpy()
            )

        return predictions


def predict(model: torch.nn.Module,
           alloy_composition: list,
           cooling_rate: float,
           initial_temp: float = 1500.0,
           undercooling: float = 100.0,
           pressure: float = 1.0,
           preprocessor: Optional[AlloyDataPreprocessor] = None,
           device: str = 'cpu') -> Dict[str, float]:
    """
    便捷预测函数
    Convenience function for prediction

    Args:
        model: PyTorch模型 | PyTorch model
        alloy_composition: 合金成分列表 | List of alloy composition
        cooling_rate: 冷却速率 (K/s) | Cooling rate
        initial_temp: 初始温度 (K) | Initial temperature
        undercooling: 过冷度 (K) | Undercooling
        pressure: 压力 (MPa) | Pressure
        preprocessor: 预处理器 | Preprocessor
        device: 设备 | Device

    Returns:
        predictions: 预测结果字典 | Dictionary of predictions
    """
    model.eval()
    model = model.to(device)

    # 构建特征向量
    features = np.array(alloy_composition + [cooling_rate, initial_temp, undercooling, pressure])
    features = features.reshape(1, -1)

    # 如果提供了预处理器,进行标准化
    if preprocessor is not None:
        features, _ = preprocessor.transform(features)

    # 预测
    with torch.no_grad():
        features_tensor = torch.FloatTensor(features).to(device)
        predictions = model(features_tensor).cpu().numpy()[0]

    # 如果提供了预处理器,反标准化
    if preprocessor is not None:
        predictions = preprocessor.inverse_transform_targets(predictions.reshape(1, -1))[0]
        target_names = preprocessor.target_names
    else:
        target_names = ['dislocation_density', 'sdas', 'growth_velocity', 'grain_size']

    # 构建结果字典
    result = {
        name: float(pred)
        for name, pred in zip(target_names, predictions)
    }

    return result


def sensitivity_analysis(model: torch.nn.Module,
                        base_features: np.ndarray,
                        feature_index: int,
                        feature_range: Tuple[float, float],
                        n_points: int = 50,
                        preprocessor: Optional[AlloyDataPreprocessor] = None,
                        device: str = 'cpu') -> Tuple[np.ndarray, np.ndarray]:
    """
    敏感性分析
    Sensitivity analysis for a specific feature

    Args:
        model: PyTorch模型 | PyTorch model
        base_features: 基准特征 | Base features
        feature_index: 要分析的特征索引 | Index of feature to analyze
        feature_range: 特征范围 (min, max) | Feature range
        n_points: 采样点数 | Number of sampling points
        preprocessor: 预处理器 | Preprocessor
        device: 设备 | Device

    Returns:
        feature_values: 特征值数组 | Array of feature values
        predictions: 预测结果数组 | Array of predictions
    """
    model.eval()
    model = model.to(device)

    # 创建特征值数组
    feature_values = np.linspace(feature_range[0], feature_range[1], n_points)

    # 复制基准特征
    features_array = np.tile(base_features, (n_points, 1))

    # 修改指定特征
    features_array[:, feature_index] = feature_values

    # 预处理
    if preprocessor is not None:
        features_array, _ = preprocessor.transform(features_array)

    # 预测
    with torch.no_grad():
        features_tensor = torch.FloatTensor(features_array).to(device)
        predictions = model(features_tensor).cpu().numpy()

    # 反标准化
    if preprocessor is not None:
        predictions = preprocessor.inverse_transform_targets(predictions)

    return feature_values, predictions

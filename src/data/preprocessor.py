"""
数据预处理模块
Data Preprocessor Module for Alloy Dislocation and Dendrite Prediction
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.model_selection import train_test_split
from typing import Tuple, Optional, Dict
import pickle
import os


class AlloyDataPreprocessor:
    """
    合金数据预处理器
    Preprocessor for alloy composition and cooling condition data
    """

    def __init__(self, scaler_type: str = 'standard'):
        """
        初始化预处理器

        Args:
            scaler_type: 'standard' for StandardScaler or 'minmax' for MinMaxScaler
        """
        self.scaler_type = scaler_type
        self.feature_scaler = None
        self.target_scaler = None
        self.feature_names = None
        self.target_names = None

        if scaler_type == 'standard':
            self.feature_scaler = StandardScaler()
            self.target_scaler = StandardScaler()
        elif scaler_type == 'minmax':
            self.feature_scaler = MinMaxScaler()
            self.target_scaler = MinMaxScaler()
        else:
            raise ValueError("scaler_type must be 'standard' or 'minmax'")

    def load_data(self,
                  file_path: str,
                  feature_cols: Optional[list] = None,
                  target_cols: Optional[list] = None) -> Tuple[np.ndarray, np.ndarray]:
        """
        加载数据文件
        Load data from CSV or other formats

        Args:
            file_path: 数据文件路径 | Path to data file
            feature_cols: 特征列名列表 | List of feature column names
            target_cols: 目标列名列表 | List of target column names

        Returns:
            X: 特征数组 | Feature array
            y: 目标数组 | Target array
        """
        if file_path.endswith('.csv'):
            data = pd.read_csv(file_path)
        elif file_path.endswith('.xlsx'):
            data = pd.read_excel(file_path)
        else:
            raise ValueError("Unsupported file format. Use CSV or XLSX.")

        # 如果未指定列名，自动分割特征和目标
        # If column names not specified, auto-split features and targets
        if feature_cols is None:
            # 假设前N列是特征，后面的是目标
            # Assume first N columns are features, rest are targets
            feature_cols = data.columns[:-4].tolist()  # 假设最后4列是目标
            target_cols = data.columns[-4:].tolist()

        self.feature_names = feature_cols
        self.target_names = target_cols

        X = data[feature_cols].values
        y = data[target_cols].values

        return X, y

    def create_synthetic_data(self,
                            n_samples: int = 1000,
                            n_elements: int = 5) -> Tuple[np.ndarray, np.ndarray]:
        """
        创建合成数据用于演示和测试
        Create synthetic data for demonstration and testing

        Args:
            n_samples: 样本数量 | Number of samples
            n_elements: 合金元素数量 | Number of alloy elements

        Returns:
            X: 特征数组 | Feature array [n_samples, n_features]
            y: 目标数组 | Target array [n_samples, n_targets]
        """
        np.random.seed(42)

        # 特征：合金成分 + 工艺参数
        # Features: Alloy composition + Process parameters

        # 合金成分 (总和为1) | Alloy composition (sum to 1)
        composition = np.random.dirichlet(np.ones(n_elements), size=n_samples)

        # 冷却速率 (0.1 - 1000 K/s) | Cooling rate
        cooling_rate = np.random.uniform(0.1, 1000, size=(n_samples, 1))

        # 初始温度 (1000 - 2000 K) | Initial temperature
        initial_temp = np.random.uniform(1000, 2000, size=(n_samples, 1))

        # 过冷度 (10 - 200 K) | Undercooling
        undercooling = np.random.uniform(10, 200, size=(n_samples, 1))

        # 压力 (0.1 - 10 MPa) | Pressure
        pressure = np.random.uniform(0.1, 10, size=(n_samples, 1))

        X = np.hstack([composition, cooling_rate, initial_temp, undercooling, pressure])

        # 目标：螺位错和枝晶参数
        # Targets: Dislocation and dendrite parameters

        # 简化的物理模型用于生成合成数据
        # Simplified physical models for synthetic data generation

        # 螺位错密度 (10^10 - 10^14 m^-2) | Screw dislocation density
        # 受冷却速率和成分影响
        base_dislocation = np.log10(cooling_rate.flatten() * 1e10)
        composition_effect = np.sum(composition * np.array([1.2, 0.8, 1.0, 0.9, 1.1]), axis=1)
        dislocation_density = 10 ** (base_dislocation + composition_effect + np.random.normal(0, 0.5, n_samples))

        # 枝晶臂间距 SDAS (1 - 100 μm) | Secondary dendrite arm spacing
        # 与冷却速率负相关
        sdas = 50 * (cooling_rate.flatten() ** -0.33) + np.random.normal(0, 5, n_samples)
        sdas = np.clip(sdas, 1, 100)

        # 枝晶生长速率 (0.001 - 10 mm/s) | Dendrite growth velocity
        growth_velocity = 0.1 * np.sqrt(cooling_rate.flatten() * undercooling.flatten() / initial_temp.flatten())
        growth_velocity += np.random.normal(0, 0.05, n_samples)
        growth_velocity = np.clip(growth_velocity, 0.001, 10)

        # 晶粒尺寸 (10 - 1000 μm) | Grain size
        grain_size = 500 / np.sqrt(cooling_rate.flatten()) + np.random.normal(0, 20, n_samples)
        grain_size = np.clip(grain_size, 10, 1000)

        y = np.column_stack([dislocation_density, sdas, growth_velocity, grain_size])

        # 设置特征和目标名称
        self.feature_names = (
            [f'element_{i+1}' for i in range(n_elements)] +
            ['cooling_rate', 'initial_temp', 'undercooling', 'pressure']
        )
        self.target_names = [
            'dislocation_density',
            'sdas',
            'growth_velocity',
            'grain_size'
        ]

        return X, y

    def fit_transform(self,
                     X: np.ndarray,
                     y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        拟合并转换数据
        Fit scalers and transform data

        Args:
            X: 原始特征数组 | Raw feature array
            y: 原始目标数组 | Raw target array

        Returns:
            X_scaled: 标准化后的特征 | Scaled features
            y_scaled: 标准化后的目标 | Scaled targets
        """
        X_scaled = self.feature_scaler.fit_transform(X)
        y_scaled = self.target_scaler.fit_transform(y)

        return X_scaled, y_scaled

    def transform(self,
                 X: np.ndarray,
                 y: Optional[np.ndarray] = None) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """
        使用已拟合的缩放器转换数据
        Transform data using fitted scalers

        Args:
            X: 原始特征数组 | Raw feature array
            y: 原始目标数组 (可选) | Raw target array (optional)

        Returns:
            X_scaled: 标准化后的特征 | Scaled features
            y_scaled: 标准化后的目标 (如果提供) | Scaled targets (if provided)
        """
        if self.feature_scaler is None:
            raise ValueError("Scaler not fitted. Call fit_transform first.")

        X_scaled = self.feature_scaler.transform(X)
        y_scaled = None

        if y is not None:
            y_scaled = self.target_scaler.transform(y)

        return X_scaled, y_scaled

    def inverse_transform_targets(self, y_scaled: np.ndarray) -> np.ndarray:
        """
        将标准化的目标转换回原始尺度
        Inverse transform targets back to original scale

        Args:
            y_scaled: 标准化的目标 | Scaled targets

        Returns:
            y: 原始尺度的目标 | Targets in original scale
        """
        if self.target_scaler is None:
            raise ValueError("Target scaler not fitted.")

        return self.target_scaler.inverse_transform(y_scaled)

    def split_data(self,
                  X: np.ndarray,
                  y: np.ndarray,
                  test_size: float = 0.2,
                  val_size: float = 0.1,
                  random_state: int = 42) -> Dict[str, np.ndarray]:
        """
        分割数据为训练集、验证集和测试集
        Split data into train, validation, and test sets

        Args:
            X: 特征数组 | Feature array
            y: 目标数组 | Target array
            test_size: 测试集比例 | Test set ratio
            val_size: 验证集比例 | Validation set ratio
            random_state: 随机种子 | Random seed

        Returns:
            data_dict: 包含所有数据集的字典 | Dictionary containing all datasets
        """
        # 首先分离出测试集
        # First split out test set
        X_temp, X_test, y_temp, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state
        )

        # 然后从剩余数据中分离出验证集
        # Then split validation set from remaining data
        val_ratio = val_size / (1 - test_size)
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp, test_size=val_ratio, random_state=random_state
        )

        return {
            'X_train': X_train,
            'y_train': y_train,
            'X_val': X_val,
            'y_val': y_val,
            'X_test': X_test,
            'y_test': y_test
        }

    def save_scaler(self, save_dir: str):
        """
        保存缩放器到文件
        Save scalers to file

        Args:
            save_dir: 保存目录 | Save directory
        """
        os.makedirs(save_dir, exist_ok=True)

        with open(os.path.join(save_dir, 'feature_scaler.pkl'), 'wb') as f:
            pickle.dump(self.feature_scaler, f)

        with open(os.path.join(save_dir, 'target_scaler.pkl'), 'wb') as f:
            pickle.dump(self.target_scaler, f)

        # 保存特征和目标名称
        metadata = {
            'feature_names': self.feature_names,
            'target_names': self.target_names,
            'scaler_type': self.scaler_type
        }
        with open(os.path.join(save_dir, 'metadata.pkl'), 'wb') as f:
            pickle.dump(metadata, f)

    def load_scaler(self, save_dir: str):
        """
        从文件加载缩放器
        Load scalers from file

        Args:
            save_dir: 保存目录 | Save directory
        """
        with open(os.path.join(save_dir, 'feature_scaler.pkl'), 'rb') as f:
            self.feature_scaler = pickle.load(f)

        with open(os.path.join(save_dir, 'target_scaler.pkl'), 'rb') as f:
            self.target_scaler = pickle.load(f)

        # 加载特征和目标名称
        with open(os.path.join(save_dir, 'metadata.pkl'), 'rb') as f:
            metadata = pickle.load(f)
            self.feature_names = metadata['feature_names']
            self.target_names = metadata['target_names']
            self.scaler_type = metadata['scaler_type']

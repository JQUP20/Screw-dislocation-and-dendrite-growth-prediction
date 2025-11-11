"""
模型训练模块
Model Training Module
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
import numpy as np
from typing import Dict, Optional, Tuple, Callable
import os
from tqdm import tqdm
import json


class EarlyStopping:
    """
    早停机制
    Early stopping to prevent overfitting
    """

    def __init__(self, patience: int = 10, min_delta: float = 0, verbose: bool = True):
        """
        Args:
            patience: 容忍多少个epoch没有改善 | Epochs to wait before stopping
            min_delta: 最小改善量 | Minimum change to qualify as improvement
            verbose: 是否打印信息 | Whether to print messages
        """
        self.patience = patience
        self.min_delta = min_delta
        self.verbose = verbose
        self.counter = 0
        self.best_loss = None
        self.early_stop = False

    def __call__(self, val_loss: float) -> bool:
        """
        检查是否应该早停

        Args:
            val_loss: 验证损失 | Validation loss

        Returns:
            是否早停 | Whether to early stop
        """
        if self.best_loss is None:
            self.best_loss = val_loss
        elif val_loss > self.best_loss - self.min_delta:
            self.counter += 1
            if self.verbose:
                print(f'EarlyStopping counter: {self.counter} out of {self.patience}')
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_loss = val_loss
            self.counter = 0

        return self.early_stop


class ModelTrainer:
    """
    模型训练器
    Model Trainer
    """

    def __init__(self,
                 model: nn.Module,
                 device: str = 'cpu',
                 learning_rate: float = 0.001,
                 weight_decay: float = 1e-5):
        """
        初始化训练器

        Args:
            model: PyTorch模型 | PyTorch model
            device: 设备 ('cpu' or 'cuda') | Device
            learning_rate: 学习率 | Learning rate
            weight_decay: 权重衰减 | Weight decay
        """
        self.model = model.to(device)
        self.device = device
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay

        # 优化器
        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay
        )

        # 损失函数
        self.criterion = nn.MSELoss()

        # 训练历史
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'train_metrics': [],
            'val_metrics': []
        }

    def train_epoch(self, train_loader: DataLoader) -> Tuple[float, Dict]:
        """
        训练一个epoch

        Args:
            train_loader: 训练数据加载器 | Training data loader

        Returns:
            avg_loss: 平均损失 | Average loss
            metrics: 评估指标 | Evaluation metrics
        """
        self.model.train()
        total_loss = 0
        all_predictions = []
        all_targets = []

        for batch_X, batch_y in train_loader:
            batch_X = batch_X.to(self.device)
            batch_y = batch_y.to(self.device)

            # 前向传播
            self.optimizer.zero_grad()
            predictions = self.model(batch_X)

            # 计算损失
            loss = self.criterion(predictions, batch_y)

            # 反向传播
            loss.backward()
            self.optimizer.step()

            total_loss += loss.item()

            # 保存预测结果用于计算指标
            all_predictions.append(predictions.detach().cpu().numpy())
            all_targets.append(batch_y.detach().cpu().numpy())

        avg_loss = total_loss / len(train_loader)

        # 计算评估指标
        all_predictions = np.vstack(all_predictions)
        all_targets = np.vstack(all_targets)
        metrics = self.compute_metrics(all_predictions, all_targets)

        return avg_loss, metrics

    def validate(self, val_loader: DataLoader) -> Tuple[float, Dict]:
        """
        验证模型

        Args:
            val_loader: 验证数据加载器 | Validation data loader

        Returns:
            avg_loss: 平均损失 | Average loss
            metrics: 评估指标 | Evaluation metrics
        """
        self.model.eval()
        total_loss = 0
        all_predictions = []
        all_targets = []

        with torch.no_grad():
            for batch_X, batch_y in val_loader:
                batch_X = batch_X.to(self.device)
                batch_y = batch_y.to(self.device)

                # 前向传播
                predictions = self.model(batch_X)

                # 计算损失
                loss = self.criterion(predictions, batch_y)
                total_loss += loss.item()

                # 保存预测结果
                all_predictions.append(predictions.cpu().numpy())
                all_targets.append(batch_y.cpu().numpy())

        avg_loss = total_loss / len(val_loader)

        # 计算评估指标
        all_predictions = np.vstack(all_predictions)
        all_targets = np.vstack(all_targets)
        metrics = self.compute_metrics(all_predictions, all_targets)

        return avg_loss, metrics

    def compute_metrics(self, predictions: np.ndarray, targets: np.ndarray) -> Dict:
        """
        计算评估指标

        Args:
            predictions: 预测值 | Predictions
            targets: 真实值 | Ground truth

        Returns:
            metrics: 评估指标字典 | Dictionary of metrics
        """
        # MAE: Mean Absolute Error
        mae = np.mean(np.abs(predictions - targets), axis=0)

        # RMSE: Root Mean Square Error
        rmse = np.sqrt(np.mean((predictions - targets) ** 2, axis=0))

        # R² Score
        ss_res = np.sum((targets - predictions) ** 2, axis=0)
        ss_tot = np.sum((targets - np.mean(targets, axis=0)) ** 2, axis=0)
        r2 = 1 - (ss_res / (ss_tot + 1e-8))

        # MAPE: Mean Absolute Percentage Error
        mape = np.mean(np.abs((targets - predictions) / (targets + 1e-8)) * 100, axis=0)

        return {
            'mae': mae.tolist(),
            'rmse': rmse.tolist(),
            'r2': r2.tolist(),
            'mape': mape.tolist(),
            'mae_mean': float(np.mean(mae)),
            'rmse_mean': float(np.mean(rmse)),
            'r2_mean': float(np.mean(r2))
        }

    def fit(self,
            train_data: Tuple[np.ndarray, np.ndarray],
            val_data: Optional[Tuple[np.ndarray, np.ndarray]] = None,
            epochs: int = 100,
            batch_size: int = 32,
            early_stopping_patience: int = 15,
            lr_scheduler_patience: int = 7,
            lr_scheduler_factor: float = 0.5,
            verbose: bool = True,
            save_dir: Optional[str] = None) -> Dict:
        """
        训练模型

        Args:
            train_data: 训练数据 (X_train, y_train) | Training data
            val_data: 验证数据 (X_val, y_val) | Validation data
            epochs: 训练轮数 | Number of epochs
            batch_size: 批大小 | Batch size
            early_stopping_patience: 早停耐心值 | Early stopping patience
            lr_scheduler_patience: 学习率调度器耐心值 | LR scheduler patience
            lr_scheduler_factor: 学习率衰减因子 | LR decay factor
            verbose: 是否打印训练信息 | Whether to print training info
            save_dir: 模型保存目录 | Model save directory

        Returns:
            history: 训练历史 | Training history
        """
        X_train, y_train = train_data

        # 创建数据加载器
        train_dataset = TensorDataset(
            torch.FloatTensor(X_train),
            torch.FloatTensor(y_train)
        )
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

        # 验证数据加载器
        val_loader = None
        if val_data is not None:
            X_val, y_val = val_data
            val_dataset = TensorDataset(
                torch.FloatTensor(X_val),
                torch.FloatTensor(y_val)
            )
            val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

        # 学习率调度器
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode='min',
            factor=lr_scheduler_factor,
            patience=lr_scheduler_patience,
            verbose=verbose
        )

        # 早停
        early_stopping = EarlyStopping(patience=early_stopping_patience, verbose=verbose)

        # 训练循环
        best_val_loss = float('inf')

        for epoch in range(epochs):
            # 训练
            train_loss, train_metrics = self.train_epoch(train_loader)
            self.history['train_loss'].append(train_loss)
            self.history['train_metrics'].append(train_metrics)

            # 验证
            if val_loader is not None:
                val_loss, val_metrics = self.validate(val_loader)
                self.history['val_loss'].append(val_loss)
                self.history['val_metrics'].append(val_metrics)

                # 学习率调度
                scheduler.step(val_loss)

                # 早停检查
                if early_stopping(val_loss):
                    if verbose:
                        print(f"\nEarly stopping triggered at epoch {epoch + 1}")
                    break

                # 保存最佳模型
                if val_loss < best_val_loss and save_dir is not None:
                    best_val_loss = val_loss
                    self.save_model(save_dir, 'best_model.pth')

                # 打印信息
                if verbose:
                    print(f"Epoch {epoch + 1}/{epochs}")
                    print(f"  Train Loss: {train_loss:.6f} | Val Loss: {val_loss:.6f}")
                    print(f"  Train R²: {train_metrics['r2_mean']:.4f} | Val R²: {val_metrics['r2_mean']:.4f}")
            else:
                if verbose:
                    print(f"Epoch {epoch + 1}/{epochs}")
                    print(f"  Train Loss: {train_loss:.6f}")
                    print(f"  Train R²: {train_metrics['r2_mean']:.4f}")

        # 保存最终模型
        if save_dir is not None:
            self.save_model(save_dir, 'final_model.pth')
            self.save_history(save_dir)

        return self.history

    def predict(self, X: np.ndarray, batch_size: int = 32) -> np.ndarray:
        """
        预测

        Args:
            X: 输入特征 | Input features
            batch_size: 批大小 | Batch size

        Returns:
            predictions: 预测结果 | Predictions
        """
        self.model.eval()

        dataset = TensorDataset(torch.FloatTensor(X))
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

        predictions = []

        with torch.no_grad():
            for batch in loader:
                batch_X = batch[0].to(self.device)
                pred = self.model(batch_X)
                predictions.append(pred.cpu().numpy())

        return np.vstack(predictions)

    def save_model(self, save_dir: str, filename: str = 'model.pth'):
        """
        保存模型

        Args:
            save_dir: 保存目录 | Save directory
            filename: 文件名 | Filename
        """
        os.makedirs(save_dir, exist_ok=True)
        filepath = os.path.join(save_dir, filename)

        torch.save({
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'history': self.history
        }, filepath)

        if filename == 'best_model.pth':
            print(f"Best model saved to {filepath}")

    def load_model(self, filepath: str):
        """
        加载模型

        Args:
            filepath: 模型文件路径 | Model file path
        """
        checkpoint = torch.load(filepath, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.history = checkpoint.get('history', self.history)

        print(f"Model loaded from {filepath}")

    def save_history(self, save_dir: str):
        """
        保存训练历史

        Args:
            save_dir: 保存目录 | Save directory
        """
        os.makedirs(save_dir, exist_ok=True)
        filepath = os.path.join(save_dir, 'training_history.json')

        with open(filepath, 'w') as f:
            json.dump(self.history, f, indent=2)

        print(f"Training history saved to {filepath}")


def train_model(model: nn.Module,
                X_train: np.ndarray,
                y_train: np.ndarray,
                X_val: Optional[np.ndarray] = None,
                y_val: Optional[np.ndarray] = None,
                epochs: int = 100,
                batch_size: int = 32,
                learning_rate: float = 0.001,
                device: str = 'cpu',
                save_dir: Optional[str] = None) -> ModelTrainer:
    """
    训练模型的便捷函数
    Convenience function to train a model

    Args:
        model: PyTorch模型 | PyTorch model
        X_train: 训练特征 | Training features
        y_train: 训练目标 | Training targets
        X_val: 验证特征 | Validation features
        y_val: 验证目标 | Validation targets
        epochs: 训练轮数 | Number of epochs
        batch_size: 批大小 | Batch size
        learning_rate: 学习率 | Learning rate
        device: 设备 | Device
        save_dir: 保存目录 | Save directory

    Returns:
        trainer: 训练好的训练器 | Trained trainer
    """
    trainer = ModelTrainer(model, device=device, learning_rate=learning_rate)

    val_data = None
    if X_val is not None and y_val is not None:
        val_data = (X_val, y_val)

    trainer.fit(
        train_data=(X_train, y_train),
        val_data=val_data,
        epochs=epochs,
        batch_size=batch_size,
        save_dir=save_dir
    )

    return trainer

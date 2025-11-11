"""
可视化工具
Visualization Utilities
"""

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from typing import Dict, List, Optional, Tuple
import os


# 设置绘图风格
sns.set_style("whitegrid")
plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False


def plot_training_history(history: Dict,
                          save_path: Optional[str] = None,
                          show: bool = True):
    """
    绘制训练历史
    Plot training history

    Args:
        history: 训练历史字典 | Training history dictionary
        save_path: 保存路径 | Save path
        show: 是否显示 | Whether to show
    """
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))

    # 损失曲线
    axes[0].plot(history['train_loss'], label='Train Loss', linewidth=2)
    if 'val_loss' in history and history['val_loss']:
        axes[0].plot(history['val_loss'], label='Val Loss', linewidth=2)
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].set_title('Training and Validation Loss')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # R² 分数曲线
    if 'train_metrics' in history and history['train_metrics']:
        train_r2 = [m['r2_mean'] for m in history['train_metrics']]
        axes[1].plot(train_r2, label='Train R²', linewidth=2)

        if 'val_metrics' in history and history['val_metrics']:
            val_r2 = [m['r2_mean'] for m in history['val_metrics']]
            axes[1].plot(val_r2, label='Val R²', linewidth=2)

        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('R² Score')
        axes[1].set_title('Training and Validation R² Score')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Training history plot saved to {save_path}")

    if show:
        plt.show()
    else:
        plt.close()


def plot_predictions_vs_actual(y_true: np.ndarray,
                               y_pred: np.ndarray,
                               target_names: Optional[List[str]] = None,
                               save_path: Optional[str] = None,
                               show: bool = True):
    """
    绘制预测值与真实值对比图
    Plot predictions vs actual values

    Args:
        y_true: 真实值 | True values
        y_pred: 预测值 | Predicted values
        target_names: 目标变量名称 | Target variable names
        save_path: 保存路径 | Save path
        show: 是否显示 | Whether to show
    """
    n_targets = y_true.shape[1]

    if target_names is None:
        target_names = [f'Target {i+1}' for i in range(n_targets)]

    fig, axes = plt.subplots(1, n_targets, figsize=(5 * n_targets, 5))

    if n_targets == 1:
        axes = [axes]

    for i, ax in enumerate(axes):
        ax.scatter(y_true[:, i], y_pred[:, i], alpha=0.5, s=20)

        # 绘制理想线
        min_val = min(y_true[:, i].min(), y_pred[:, i].min())
        max_val = max(y_true[:, i].max(), y_pred[:, i].max())
        ax.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='Ideal')

        ax.set_xlabel('True Value')
        ax.set_ylabel('Predicted Value')
        ax.set_title(target_names[i])
        ax.legend()
        ax.grid(True, alpha=0.3)

        # 计算R²
        ss_res = np.sum((y_true[:, i] - y_pred[:, i]) ** 2)
        ss_tot = np.sum((y_true[:, i] - np.mean(y_true[:, i])) ** 2)
        r2 = 1 - (ss_res / ss_tot)
        ax.text(0.05, 0.95, f'R² = {r2:.4f}',
               transform=ax.transAxes,
               verticalalignment='top',
               bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Predictions vs actual plot saved to {save_path}")

    if show:
        plt.show()
    else:
        plt.close()


def plot_residuals(y_true: np.ndarray,
                  y_pred: np.ndarray,
                  target_names: Optional[List[str]] = None,
                  save_path: Optional[str] = None,
                  show: bool = True):
    """
    绘制残差图
    Plot residuals

    Args:
        y_true: 真实值 | True values
        y_pred: 预测值 | Predicted values
        target_names: 目标变量名称 | Target variable names
        save_path: 保存路径 | Save path
        show: 是否显示 | Whether to show
    """
    n_targets = y_true.shape[1]

    if target_names is None:
        target_names = [f'Target {i+1}' for i in range(n_targets)]

    residuals = y_true - y_pred

    fig, axes = plt.subplots(2, n_targets, figsize=(5 * n_targets, 10))

    if n_targets == 1:
        axes = axes.reshape(-1, 1)

    for i in range(n_targets):
        # 残差散点图
        axes[0, i].scatter(y_pred[:, i], residuals[:, i], alpha=0.5, s=20)
        axes[0, i].axhline(y=0, color='r', linestyle='--', linewidth=2)
        axes[0, i].set_xlabel('Predicted Value')
        axes[0, i].set_ylabel('Residual')
        axes[0, i].set_title(f'{target_names[i]} - Residual Plot')
        axes[0, i].grid(True, alpha=0.3)

        # 残差分布直方图
        axes[1, i].hist(residuals[:, i], bins=30, edgecolor='black', alpha=0.7)
        axes[1, i].set_xlabel('Residual')
        axes[1, i].set_ylabel('Frequency')
        axes[1, i].set_title(f'{target_names[i]} - Residual Distribution')
        axes[1, i].grid(True, alpha=0.3)

        # 添加统计信息
        mean_res = np.mean(residuals[:, i])
        std_res = np.std(residuals[:, i])
        axes[1, i].axvline(mean_res, color='r', linestyle='--', linewidth=2, label=f'Mean: {mean_res:.4f}')
        axes[1, i].legend()

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Residuals plot saved to {save_path}")

    if show:
        plt.show()
    else:
        plt.close()


def plot_sensitivity_analysis(feature_values: np.ndarray,
                             predictions: np.ndarray,
                             feature_name: str,
                             target_names: Optional[List[str]] = None,
                             save_path: Optional[str] = None,
                             show: bool = True):
    """
    绘制敏感性分析图
    Plot sensitivity analysis

    Args:
        feature_values: 特征值数组 | Feature values
        predictions: 预测结果数组 | Predictions
        feature_name: 特征名称 | Feature name
        target_names: 目标变量名称 | Target variable names
        save_path: 保存路径 | Save path
        show: 是否显示 | Whether to show
    """
    n_targets = predictions.shape[1]

    if target_names is None:
        target_names = [f'Target {i+1}' for i in range(n_targets)]

    fig, axes = plt.subplots(1, n_targets, figsize=(5 * n_targets, 5))

    if n_targets == 1:
        axes = [axes]

    for i, ax in enumerate(axes):
        ax.plot(feature_values, predictions[:, i], linewidth=2)
        ax.set_xlabel(feature_name)
        ax.set_ylabel(target_names[i])
        ax.set_title(f'{target_names[i]} vs {feature_name}')
        ax.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Sensitivity analysis plot saved to {save_path}")

    if show:
        plt.show()
    else:
        plt.close()


def plot_feature_importance(feature_importance: Dict[str, float],
                           save_path: Optional[str] = None,
                           show: bool = True):
    """
    绘制特征重要性图
    Plot feature importance

    Args:
        feature_importance: 特征重要性字典 | Feature importance dictionary
        save_path: 保存路径 | Save path
        show: 是否显示 | Whether to show
    """
    features = list(feature_importance.keys())
    importance = list(feature_importance.values())

    # 排序
    sorted_idx = np.argsort(importance)
    features = [features[i] for i in sorted_idx]
    importance = [importance[i] for i in sorted_idx]

    plt.figure(figsize=(10, max(6, len(features) * 0.3)))
    plt.barh(features, importance)
    plt.xlabel('Importance')
    plt.title('Feature Importance')
    plt.grid(True, alpha=0.3, axis='x')
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Feature importance plot saved to {save_path}")

    if show:
        plt.show()
    else:
        plt.close()


def plot_correlation_matrix(data: np.ndarray,
                           feature_names: List[str],
                           save_path: Optional[str] = None,
                           show: bool = True):
    """
    绘制相关系数矩阵
    Plot correlation matrix

    Args:
        data: 数据矩阵 | Data matrix
        feature_names: 特征名称 | Feature names
        save_path: 保存路径 | Save path
        show: 是否显示 | Whether to show
    """
    corr_matrix = np.corrcoef(data.T)

    plt.figure(figsize=(12, 10))
    sns.heatmap(corr_matrix,
               xticklabels=feature_names,
               yticklabels=feature_names,
               annot=True,
               fmt='.2f',
               cmap='coolwarm',
               center=0,
               vmin=-1,
               vmax=1)
    plt.title('Feature Correlation Matrix')
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Correlation matrix plot saved to {save_path}")

    if show:
        plt.show()
    else:
        plt.close()

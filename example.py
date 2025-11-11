"""
示例脚本：螺位错和枝晶生长预测
Example Script: Screw Dislocation and Dendrite Growth Prediction

这个脚本演示了如何使用深度学习模型预测合金的微观结构
This script demonstrates how to use deep learning models to predict alloy microstructure
"""

import numpy as np
import torch
import os

from src.data.preprocessor import AlloyDataPreprocessor
from src.models.dislocation_model import DislocationDendriteNet, get_model, count_parameters
from src.train import ModelTrainer
from src.predict import predict
from src.utils.visualization import (
    plot_training_history,
    plot_predictions_vs_actual,
    plot_residuals,
    plot_correlation_matrix
)


def main():
    """主函数"""
    print("=" * 80)
    print("螺位错与枝晶生长预测 - 深度学习模型演示")
    print("Screw Dislocation and Dendrite Growth Prediction - Deep Learning Demo")
    print("=" * 80)

    # ========== 1. 数据准备 ==========
    print("\n[步骤 1/6] 数据准备...")
    print("[Step 1/6] Data Preparation...")

    # 创建预处理器
    preprocessor = AlloyDataPreprocessor(scaler_type='standard')

    # 生成合成数据用于演示
    # 实际使用时,应该加载真实的实验数据
    print("  - 生成合成数据 (实际使用时请加载真实数据)")
    print("  - Generating synthetic data (use real data in practice)")
    X, y = preprocessor.create_synthetic_data(n_samples=1000, n_elements=5)

    print(f"  - 数据形状 | Data shape: X={X.shape}, y={y.shape}")
    print(f"  - 特征名称 | Feature names: {preprocessor.feature_names}")
    print(f"  - 目标名称 | Target names: {preprocessor.target_names}")

    # 分割数据
    print("  - 分割数据集...")
    print("  - Splitting dataset...")
    data_dict = preprocessor.split_data(X, y, test_size=0.2, val_size=0.1)

    X_train = data_dict['X_train']
    y_train = data_dict['y_train']
    X_val = data_dict['X_val']
    y_val = data_dict['y_val']
    X_test = data_dict['X_test']
    y_test = data_dict['y_test']

    print(f"  - 训练集 | Train: {X_train.shape[0]} 样本")
    print(f"  - 验证集 | Val:   {X_val.shape[0]} 样本")
    print(f"  - 测试集 | Test:  {X_test.shape[0]} 样本")

    # 标准化数据
    print("  - 标准化数据...")
    print("  - Normalizing data...")
    X_train_scaled, y_train_scaled = preprocessor.fit_transform(X_train, y_train)
    X_val_scaled, y_val_scaled = preprocessor.transform(X_val, y_val)
    X_test_scaled, y_test_scaled = preprocessor.transform(X_test, y_test)

    # ========== 2. 模型创建 ==========
    print("\n[步骤 2/6] 创建模型...")
    print("[Step 2/6] Creating Model...")

    # 设置设备
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"  - 使用设备 | Using device: {device}")

    # 创建模型
    input_dim = X_train.shape[1]
    output_dim = y_train.shape[1]

    model = DislocationDendriteNet(
        input_dim=input_dim,
        hidden_dims=[128, 256, 256, 128],
        output_dim=output_dim,
        dropout_rate=0.3,
        use_batch_norm=True
    )

    n_params = count_parameters(model)
    print(f"  - 模型参数数量 | Model parameters: {n_params:,}")

    # ========== 3. 模型训练 ==========
    print("\n[步骤 3/6] 训练模型...")
    print("[Step 3/6] Training Model...")

    trainer = ModelTrainer(
        model=model,
        device=device,
        learning_rate=0.001,
        weight_decay=1e-5
    )

    # 创建保存目录
    save_dir = 'models/saved'
    os.makedirs(save_dir, exist_ok=True)

    # 训练
    history = trainer.fit(
        train_data=(X_train_scaled, y_train_scaled),
        val_data=(X_val_scaled, y_val_scaled),
        epochs=100,
        batch_size=32,
        early_stopping_patience=15,
        save_dir=save_dir,
        verbose=True
    )

    print(f"\n  - 训练完成 | Training completed")
    print(f"  - 最佳验证损失 | Best val loss: {min(history['val_loss']):.6f}")

    # ========== 4. 模型评估 ==========
    print("\n[步骤 4/6] 评估模型...")
    print("[Step 4/6] Evaluating Model...")

    # 在测试集上预测
    y_pred_scaled = trainer.predict(X_test_scaled)
    y_pred = preprocessor.inverse_transform_targets(y_pred_scaled)

    # 计算评估指标
    metrics = trainer.compute_metrics(y_pred, y_test)

    print("\n  测试集评估指标 | Test Set Metrics:")
    print("  " + "=" * 60)
    for i, target_name in enumerate(preprocessor.target_names):
        print(f"\n  {target_name}:")
        print(f"    MAE:  {metrics['mae'][i]:.4f}")
        print(f"    RMSE: {metrics['rmse'][i]:.4f}")
        print(f"    R²:   {metrics['r2'][i]:.4f}")
        print(f"    MAPE: {metrics['mape'][i]:.2f}%")

    print(f"\n  平均 R² 分数 | Average R² Score: {metrics['r2_mean']:.4f}")

    # ========== 5. 可视化 ==========
    print("\n[步骤 5/6] 生成可视化...")
    print("[Step 5/6] Generating Visualizations...")

    # 创建可视化目录
    vis_dir = 'visualizations'
    os.makedirs(vis_dir, exist_ok=True)

    # 训练历史
    print("  - 绘制训练历史...")
    plot_training_history(
        history,
        save_path=os.path.join(vis_dir, 'training_history.png'),
        show=False
    )

    # 预测 vs 真实
    print("  - 绘制预测值vs真实值...")
    plot_predictions_vs_actual(
        y_test, y_pred,
        target_names=preprocessor.target_names,
        save_path=os.path.join(vis_dir, 'predictions_vs_actual.png'),
        show=False
    )

    # 残差分析
    print("  - 绘制残差分析...")
    plot_residuals(
        y_test, y_pred,
        target_names=preprocessor.target_names,
        save_path=os.path.join(vis_dir, 'residuals.png'),
        show=False
    )

    # 相关性矩阵
    print("  - 绘制相关性矩阵...")
    all_data = np.hstack([X_train, y_train])
    all_names = preprocessor.feature_names + preprocessor.target_names
    plot_correlation_matrix(
        all_data,
        all_names,
        save_path=os.path.join(vis_dir, 'correlation_matrix.png'),
        show=False
    )

    print(f"  - 可视化已保存到 {vis_dir}/ 目录")

    # ========== 6. 单样本预测示例 ==========
    print("\n[步骤 6/6] 单样本预测示例...")
    print("[Step 6/6] Single Sample Prediction Example...")

    # 准备测试样本
    test_composition = [0.3, 0.25, 0.2, 0.15, 0.1]  # 5种元素的成分
    test_cooling_rate = 100.0  # K/s
    test_initial_temp = 1500.0  # K
    test_undercooling = 100.0  # K
    test_pressure = 1.0  # MPa

    print("\n  输入参数 | Input Parameters:")
    print(f"    合金成分 | Alloy composition: {test_composition}")
    print(f"    冷却速率 | Cooling rate: {test_cooling_rate} K/s")
    print(f"    初始温度 | Initial temperature: {test_initial_temp} K")
    print(f"    过冷度   | Undercooling: {test_undercooling} K")
    print(f"    压力     | Pressure: {test_pressure} MPa")

    # 预测
    predictions = predict(
        model=trainer.model,
        alloy_composition=test_composition,
        cooling_rate=test_cooling_rate,
        initial_temp=test_initial_temp,
        undercooling=test_undercooling,
        pressure=test_pressure,
        preprocessor=preprocessor,
        device=device
    )

    print("\n  预测结果 | Predictions:")
    print("  " + "=" * 60)
    for name, value in predictions.items():
        if name == 'dislocation_density':
            print(f"    螺位错密度 | {name}: {value:.2e} m^-2")
        elif name == 'sdas':
            print(f"    枝晶臂间距 | {name}: {value:.2f} μm")
        elif name == 'growth_velocity':
            print(f"    生长速率   | {name}: {value:.4f} mm/s")
        elif name == 'grain_size':
            print(f"    晶粒尺寸   | {name}: {value:.2f} μm")

    # 保存预处理器
    print("\n保存预处理器...")
    print("Saving preprocessor...")
    preprocessor.save_scaler(save_dir)

    print("\n" + "=" * 80)
    print("演示完成！| Demo Completed!")
    print("=" * 80)
    print(f"\n保存的文件 | Saved Files:")
    print(f"  - 模型文件     | Model:        {save_dir}/best_model.pth")
    print(f"  - 训练历史     | History:      {save_dir}/training_history.json")
    print(f"  - 预处理器     | Preprocessor: {save_dir}/")
    print(f"  - 可视化结果   | Plots:        {vis_dir}/")


if __name__ == "__main__":
    # 设置随机种子以确保可重复性
    torch.manual_seed(42)
    np.random.seed(42)

    main()

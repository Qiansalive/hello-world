"""
PoreSpy 特征提取示例应用
展示如何使用提取的特征进行实际分析
"""

import numpy as np
from porespy_feature_extraction import (
    extract_porespy_features,
    save_features_to_file,
    load_features_from_file
)
import os
from sklearn.metrics.pairwise import cosine_similarity


def example_1_single_image():
    """
    示例 1: 提取单个图像的特征
    """
    print("=" * 60)
    print("示例 1: 单图像特征提取")
    print("=" * 60)

    img_path = "fiber_image.jpg"

    if not os.path.exists(img_path):
        print(f"警告: 图像文件 {img_path} 不存在")
        print("请提供一个测试图像")
        return None

    # 提取特征
    features = extract_porespy_features(
        img_path=img_path,
        pseudo_3d_depth=10,
        patch_size=64,
        batch_size=4
    )

    # 保存特征
    save_features_to_file(features, 'single_image_features.npz')

    print("\n特征统计:")
    for key, value in features.items():
        print(f"  {key}: 维度={value.shape}, 均值={np.mean(value):.4f}, 标准差={np.std(value):.4f}")

    return features


def example_2_batch_processing():
    """
    示例 2: 批量处理多个图像
    """
    print("\n" + "=" * 60)
    print("示例 2: 批量图像处理")
    print("=" * 60)

    # 假设有多个图像文件
    image_paths = [
        "sample1.jpg",
        "sample2.jpg",
        "sample3.jpg",
    ]

    all_features = {}

    for img_path in image_paths:
        if not os.path.exists(img_path):
            print(f"跳过不存在的文件: {img_path}")
            continue

        print(f"\n处理: {img_path}")
        try:
            features = extract_porespy_features(
                img_path=img_path,
                pseudo_3d_depth=8,  # 使用较小的深度加快处理
                patch_size=64,
                batch_size=8
            )
            all_features[img_path] = features

        except Exception as e:
            print(f"处理 {img_path} 时出错: {e}")

    if all_features:
        # 保存所有特征
        combined_features = {
            f"{name}_{key}": value
            for name, features in all_features.items()
            for key, value in features.items()
        }
        save_features_to_file(combined_features, 'batch_features.npz')
        print(f"\n成功处理 {len(all_features)} 个图像")
    else:
        print("\n没有成功处理任何图像")

    return all_features


def example_3_feature_comparison():
    """
    示例 3: 特征相似度比较
    """
    print("\n" + "=" * 60)
    print("示例 3: 图像相似度比较")
    print("=" * 60)

    # 假设我们有两个图像
    img1_path = "fiber_image_1.jpg"
    img2_path = "fiber_image_2.jpg"

    # 模拟特征（实际使用中应该是真实提取的特征）
    print("注意: 这是一个演示。实际使用时需要真实的图像文件。")

    # 示例代码（需要真实图像）
    """
    # 提取两个图像的特征
    features1 = extract_porespy_features(img1_path)
    features2 = extract_porespy_features(img2_path)

    # 计算余弦相似度
    similarity = cosine_similarity(
        features1['combined'].reshape(1, -1),
        features2['combined'].reshape(1, -1)
    )[0, 0]

    print(f"\n图像相似度: {similarity:.4f}")
    print(f"(1.0 = 完全相同, 0.0 = 完全不同)")

    # 分层相似度
    for level in ['low_level', 'mid_level', 'high_level']:
        sim = cosine_similarity(
            features1[level].reshape(1, -1),
            features2[level].reshape(1, -1)
        )[0, 0]
        print(f"{level} 相似度: {sim:.4f}")
    """


def example_4_feature_clustering():
    """
    示例 4: 特征聚类分析
    """
    print("\n" + "=" * 60)
    print("示例 4: 特征聚类")
    print("=" * 60)

    print("这个示例展示如何对提取的特征进行聚类分析")

    # 示例代码
    """
    from sklearn.cluster import KMeans
    import matplotlib.pyplot as plt

    # 假设我们有多个图像的特征
    feature_matrix = []
    image_names = []

    for img_path in image_list:
        features = extract_porespy_features(img_path)
        feature_matrix.append(features['combined'])
        image_names.append(img_path)

    feature_matrix = np.array(feature_matrix)

    # K-means 聚类
    n_clusters = 3
    kmeans = KMeans(n_clusters=n_clusters, random_state=42)
    cluster_labels = kmeans.fit_predict(feature_matrix)

    # 打印聚类结果
    for i in range(n_clusters):
        cluster_images = [name for name, label in zip(image_names, cluster_labels) if label == i]
        print(f"\n聚类 {i+1}: {len(cluster_images)} 个图像")
        for img in cluster_images:
            print(f"  - {img}")

    # PCA 降维可视化
    from sklearn.decomposition import PCA

    pca = PCA(n_components=2)
    features_2d = pca.fit_transform(feature_matrix)

    plt.figure(figsize=(10, 8))
    scatter = plt.scatter(features_2d[:, 0], features_2d[:, 1],
                         c=cluster_labels, cmap='viridis', s=100, alpha=0.6)
    plt.colorbar(scatter, label='Cluster')
    plt.xlabel('Principal Component 1')
    plt.ylabel('Principal Component 2')
    plt.title('PoreSpy Feature Clustering')

    # 添加图像名称标注
    for i, name in enumerate(image_names):
        plt.annotate(os.path.basename(name),
                    (features_2d[i, 0], features_2d[i, 1]),
                    fontsize=8, alpha=0.7)

    plt.savefig('clustering_result.png', dpi=300, bbox_inches='tight')
    plt.show()

    print("\n聚类结果已保存到 clustering_result.png")
    """


def example_5_property_prediction():
    """
    示例 5: 使用特征进行属性预测
    """
    print("\n" + "=" * 60)
    print("示例 5: 材料属性预测")
    print("=" * 60)

    print("这个示例展示如何使用提取的特征训练预测模型")

    # 示例代码
    """
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import r2_score, mean_squared_error

    # 假设我们有多个样本的特征和对应的属性值（如孔隙率、渗透率等）
    X = []  # 特征矩阵
    y = []  # 目标属性（例如孔隙率）

    for img_path, porosity in zip(image_list, porosity_values):
        features = extract_porespy_features(img_path)
        X.append(features['combined'])
        y.append(porosity)

    X = np.array(X)
    y = np.array(y)

    # 划分训练集和测试集
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # 训练随机森林模型
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    # 预测
    y_pred = model.predict(X_test)

    # 评估
    r2 = r2_score(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))

    print(f"\n模型性能:")
    print(f"  R² Score: {r2:.4f}")
    print(f"  RMSE: {rmse:.4f}")

    # 特征重要性
    feature_importance = model.feature_importances_
    top_features = np.argsort(feature_importance)[-10:]

    print(f"\n前10个最重要的特征索引:")
    print(top_features)

    # 可视化预测结果
    plt.figure(figsize=(8, 8))
    plt.scatter(y_test, y_pred, alpha=0.6)
    plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()],
             'r--', lw=2, label='Perfect Prediction')
    plt.xlabel('True Porosity')
    plt.ylabel('Predicted Porosity')
    plt.title(f'Property Prediction (R² = {r2:.4f})')
    plt.legend()
    plt.savefig('prediction_result.png', dpi=300, bbox_inches='tight')
    plt.show()
    """


def example_6_feature_analysis():
    """
    示例 6: 特征分析和可解释性
    """
    print("\n" + "=" * 60)
    print("示例 6: 特征分析")
    print("=" * 60)

    print("这个示例展示如何分析和理解提取的特征")

    # 示例代码
    """
    # 提取特征
    features = extract_porespy_features('sample_image.jpg')

    # 1. 特征分布分析
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    for i, (level, ax) in enumerate(zip(['low_level', 'mid_level', 'high_level'], axes)):
        ax.hist(features[level], bins=50, alpha=0.7)
        ax.set_title(f'{level} Feature Distribution')
        ax.set_xlabel('Feature Value')
        ax.set_ylabel('Frequency')
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('feature_distribution.png', dpi=300)

    # 2. 特征相关性分析
    from scipy.stats import pearsonr

    # 如果有多个样本，可以分析特征之间的相关性
    # correlation_matrix = np.corrcoef(feature_matrix.T)

    # 3. 特征稳定性测试
    # 对同一图像多次提取特征，检查一致性
    features_list = []
    for _ in range(5):
        f = extract_porespy_features('sample_image.jpg')
        features_list.append(f['combined'])

    features_array = np.array(features_list)
    feature_std = np.std(features_array, axis=0)

    print(f"\n特征稳定性分析:")
    print(f"  平均标准差: {np.mean(feature_std):.6f}")
    print(f"  最大标准差: {np.max(feature_std):.6f}")
    print(f"  稳定特征数量 (std < 0.01): {np.sum(feature_std < 0.01)}")
    """


def main():
    """
    主函数：运行所有示例
    """
    print("\n" + "=" * 60)
    print("PoreSpy 特征提取 - 应用示例集合")
    print("=" * 60)

    # 示例 1: 单图像特征提取
    try:
        features = example_1_single_image()
    except Exception as e:
        print(f"示例 1 出错: {e}")

    # 示例 2: 批量处理
    # example_2_batch_processing()  # 需要多个图像文件

    # 示例 3-6: 展示代码模板
    example_3_feature_comparison()
    example_4_feature_clustering()
    example_5_property_prediction()
    example_6_feature_analysis()

    print("\n" + "=" * 60)
    print("所有示例代码已展示")
    print("=" * 60)
    print("\n提示:")
    print("1. 示例 3-6 提供了代码模板，需要根据实际数据调整")
    print("2. 确保有足够的训练数据用于机器学习模型")
    print("3. 特征提取是计算密集型任务，建议使用 GPU")
    print("4. 对于大规模数据集，考虑并行处理")


if __name__ == "__main__":
    main()

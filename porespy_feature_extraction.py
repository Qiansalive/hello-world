"""
PoreSpy 深度学习特征提取脚本
使用预训练的 ResNet50 模型从纤维网络图像中提取多尺度特征
"""

import numpy as np
import h5py
import porespy as ps
from tensorflow.keras.models import Model
from tensorflow.keras.preprocessing.image import img_to_array
from skimage import io, transform
from skimage.util import img_as_float
import warnings
warnings.filterwarnings('ignore')


def load_porespy_model(model_weights_path='./sf-model-lib/diffusion/model_weights.h5',
                       training_data_path='./sf-model-lib/diffusion/g_train_original.hdf5'):
    """
    加载预训练的 PoreSpy ResNet50 模型和训练数据统计信息

    Args:
        model_weights_path: 模型权重文件路径
        training_data_path: 训练数据 HDF5 文件路径

    Returns:
        model: 加载权重后的 Keras 模型
        train_stats: 训练数据的统计信息（均值和标准差）
    """
    try:
        # 创建 PoreSpy ResNet50 模型
        print("Creating PoreSpy ResNet50 model...")
        model = ps.networks.create_model(model='resnet50', input_shape=(64, 64, 64, 1))

        # 加载预训练权重
        print(f"Loading model weights from {model_weights_path}...")
        model.load_weights(model_weights_path)

        # 加载训练数据统计信息用于归一化
        train_stats = {'mean': 0.5, 'std': 0.5}  # 默认值
        try:
            with h5py.File(training_data_path, 'r') as f:
                if 'mean' in f.keys() and 'std' in f.keys():
                    train_stats['mean'] = f['mean'][()]
                    train_stats['std'] = f['std'][()]
                else:
                    # 如果文件中有训练数据，计算统计信息
                    if 'data' in f.keys():
                        train_data = f['data'][:]
                        train_stats['mean'] = np.mean(train_data)
                        train_stats['std'] = np.std(train_data)
            print(f"Training data stats - Mean: {train_stats['mean']:.4f}, Std: {train_stats['std']:.4f}")
        except Exception as e:
            print(f"Warning: Could not load training statistics: {e}")
            print("Using default normalization values")

        return model, train_stats

    except Exception as e:
        print(f"Error loading model: {e}")
        raise


def create_pseudo_3d(img_2d, depth=10, method='stack'):
    """
    将 2D 灰度图像转换为伪 3D 体积

    Args:
        img_2d: 2D numpy 数组 (H, W)
        depth: 3D 体积的深度
        method: 'stack' - 重复堆叠, 'gradient' - 添加深度梯度

    Returns:
        img_3d: 3D numpy 数组 (depth, H, W)
    """
    if len(img_2d.shape) > 2:
        # 如果是彩色图像，转为灰度
        img_2d = np.mean(img_2d, axis=-1)

    if method == 'stack':
        # 简单堆叠方法
        img_3d = np.repeat(img_2d[np.newaxis, :, :], depth, axis=0)

    elif method == 'gradient':
        # 添加深度梯度，创建更真实的 3D 效果
        img_3d = np.zeros((depth, img_2d.shape[0], img_2d.shape[1]))
        for i in range(depth):
            # 中心层使用原始图像，边缘层逐渐衰减
            weight = 1.0 - abs(i - depth // 2) / (depth // 2) * 0.3
            img_3d[i] = img_2d * weight

    else:
        raise ValueError(f"Unknown method: {method}")

    return img_3d


def split_image_to_patches(img_3d, patch_size=64, overlap=0.25):
    """
    将 3D 图像分割成小块，使用滑动窗口方法

    Args:
        img_3d: 3D numpy 数组 (D, H, W)
        patch_size: 块的大小（假设立方体）
        overlap: 重叠比例 (0-1)

    Returns:
        patches: list of 3D patches
        positions: list of (z, y, x) positions for each patch
    """
    depth, height, width = img_3d.shape
    stride = int(patch_size * (1 - overlap))

    patches = []
    positions = []

    # 计算需要的 padding
    pad_d = (patch_size - depth % patch_size) % patch_size if depth < patch_size else 0
    pad_h = (patch_size - height % patch_size) % patch_size if height < patch_size else 0
    pad_w = (patch_size - width % patch_size) % patch_size if width < patch_size else 0

    # 对图像进行 padding
    if pad_d > 0 or pad_h > 0 or pad_w > 0:
        img_3d_padded = np.pad(img_3d,
                               ((0, pad_d), (0, pad_h), (0, pad_w)),
                               mode='reflect')
    else:
        img_3d_padded = img_3d

    new_depth, new_height, new_width = img_3d_padded.shape

    # 如果图像小于 patch_size，直接 resize
    if new_depth < patch_size or new_height < patch_size or new_width < patch_size:
        resized = transform.resize(img_3d_padded,
                                   (patch_size, patch_size, patch_size),
                                   preserve_range=True)
        patches.append(resized)
        positions.append((0, 0, 0))
        return patches, positions

    # 滑动窗口提取 patches
    for z in range(0, new_depth - patch_size + 1, stride):
        for y in range(0, new_height - patch_size + 1, stride):
            for x in range(0, new_width - patch_size + 1, stride):
                patch = img_3d_padded[z:z+patch_size,
                                     y:y+patch_size,
                                     x:x+patch_size]
                patches.append(patch)
                positions.append((z, y, x))

    print(f"Image split into {len(patches)} patches of size {patch_size}^3")
    return patches, positions


def normalize_patches(patches, train_stats):
    """
    归一化 patches 以匹配训练数据分布

    Args:
        patches: list of 3D numpy arrays
        train_stats: dict with 'mean' and 'std'

    Returns:
        normalized_patches: numpy array (N, D, H, W, 1)
    """
    normalized = []
    for patch in patches:
        # 标准化
        patch_norm = (patch - train_stats['mean']) / train_stats['std']
        # 添加通道维度
        patch_norm = patch_norm[..., np.newaxis]
        normalized.append(patch_norm)

    return np.array(normalized)


def create_feature_extractor(model, layer_names):
    """
    创建多层特征提取器

    Args:
        model: Keras 模型
        layer_names: list of layer names to extract features from

    Returns:
        feature_extractor: Keras Model that outputs features from multiple layers
    """
    try:
        # 获取指定层的输出
        layer_outputs = []
        for layer_name in layer_names:
            try:
                layer = model.get_layer(layer_name)
                layer_outputs.append(layer.output)
            except:
                print(f"Warning: Layer '{layer_name}' not found in model")

        if not layer_outputs:
            raise ValueError("No valid layers found")

        # 创建特征提取模型
        feature_extractor = Model(inputs=model.input, outputs=layer_outputs)
        return feature_extractor

    except Exception as e:
        print(f"Error creating feature extractor: {e}")
        raise


def extract_features_from_patches(patches, feature_extractor, batch_size=8):
    """
    从所有 patches 提取特征并聚合

    Args:
        patches: numpy array (N, D, H, W, 1)
        feature_extractor: Keras Model
        batch_size: 批处理大小

    Returns:
        features_dict: dict with aggregated features from each layer
    """
    n_patches = len(patches)
    all_features = [[] for _ in range(len(feature_extractor.outputs))]

    # 批处理提取特征
    for i in range(0, n_patches, batch_size):
        batch = patches[i:i+batch_size]
        batch_features = feature_extractor.predict(batch, verbose=0)

        # 如果只有一个输出层，转为列表
        if not isinstance(batch_features, list):
            batch_features = [batch_features]

        # 收集每层的特征
        for j, features in enumerate(batch_features):
            all_features[j].append(features)

    # 聚合所有 patches 的特征
    aggregated_features = {}
    for i, layer_features in enumerate(all_features):
        # 合并所有批次
        layer_features = np.concatenate(layer_features, axis=0)

        # 全局平均池化
        features_mean = np.mean(layer_features, axis=(1, 2, 3))
        # 全局最大池化
        features_max = np.max(layer_features, axis=(1, 2, 3))

        # 对所有 patches 求平均
        aggregated_features[f'layer_{i}_mean'] = np.mean(features_mean, axis=0)
        aggregated_features[f'layer_{i}_max'] = np.mean(features_max, axis=0)

    return aggregated_features


def extract_porespy_features(img_path,
                            model_weights_path='./sf-model-lib/diffusion/model_weights.h5',
                            training_data_path='./sf-model-lib/diffusion/g_train_original.hdf5',
                            pseudo_3d_depth=10,
                            patch_size=64,
                            batch_size=8):
    """
    完整的 PoreSpy 特征提取流程

    Args:
        img_path: 输入图像路径
        model_weights_path: 模型权重路径
        training_data_path: 训练数据路径
        pseudo_3d_depth: 伪 3D 深度
        patch_size: patch 大小
        batch_size: 批处理大小

    Returns:
        features: dict with multi-scale features
    """
    print("=" * 60)
    print("PoreSpy Feature Extraction Pipeline")
    print("=" * 60)

    # 1. 加载模型
    print("\n[Step 1/6] Loading PoreSpy model...")
    model, train_stats = load_porespy_model(model_weights_path, training_data_path)

    # 2. 读取图像
    print(f"\n[Step 2/6] Loading image from {img_path}...")
    try:
        img_2d = io.imread(img_path)
        img_2d = img_as_float(img_2d)
        print(f"Image loaded: shape={img_2d.shape}, dtype={img_2d.dtype}")
    except Exception as e:
        print(f"Error loading image: {e}")
        raise

    # 3. 转换为伪 3D
    print(f"\n[Step 3/6] Converting to pseudo-3D (depth={pseudo_3d_depth})...")
    img_3d = create_pseudo_3d(img_2d, depth=pseudo_3d_depth, method='stack')
    print(f"3D volume created: shape={img_3d.shape}")

    # 4. 分割成 patches
    print(f"\n[Step 4/6] Splitting into patches (size={patch_size})...")
    patches, positions = split_image_to_patches(img_3d, patch_size=patch_size)

    # 5. 归一化
    print("\n[Step 5/6] Normalizing patches...")
    patches_normalized = normalize_patches(patches, train_stats)
    print(f"Normalized patches shape: {patches_normalized.shape}")

    # 6. 提取多尺度特征
    print("\n[Step 6/6] Extracting multi-scale features...")

    # 定义要提取的层（ResNet50 的关键层）
    layer_names = [
        'conv2_block3_out',  # 低级特征：边缘、纹理
        'conv3_block4_out',  # 中级特征：连接、分支
        'conv4_block6_out',  # 高级特征：整体形态
    ]

    # 创建特征提取器
    feature_extractor = create_feature_extractor(model, layer_names)

    # 提取特征
    features_raw = extract_features_from_patches(patches_normalized,
                                                 feature_extractor,
                                                 batch_size=batch_size)

    # 组织特征
    features = {
        'low_level': np.concatenate([features_raw['layer_0_mean'],
                                    features_raw['layer_0_max']]),
        'mid_level': np.concatenate([features_raw['layer_1_mean'],
                                    features_raw['layer_1_max']]),
        'high_level': np.concatenate([features_raw['layer_2_mean'],
                                     features_raw['layer_2_max']]),
    }

    # 组合所有特征
    features['combined'] = np.concatenate([features['low_level'],
                                          features['mid_level'],
                                          features['high_level']])

    # L2 归一化
    for key in features.keys():
        norm = np.linalg.norm(features[key])
        if norm > 0:
            features[key] = features[key] / norm

    print("\n" + "=" * 60)
    print("Feature Extraction Complete!")
    print("=" * 60)

    return features


def save_features_to_file(features, output_path='features.npz'):
    """
    保存特征到文件

    Args:
        features: dict of features
        output_path: 输出文件路径
    """
    np.savez(output_path, **features)
    print(f"\nFeatures saved to {output_path}")


def load_features_from_file(input_path='features.npz'):
    """
    从文件加载特征

    Args:
        input_path: 输入文件路径

    Returns:
        features: dict of features
    """
    data = np.load(input_path)
    features = {key: data[key] for key in data.files}
    print(f"Features loaded from {input_path}")
    return features


# 主函数和测试代码
if __name__ == "__main__":
    import sys

    # 默认测试图像路径
    test_image_path = "fiber_image.jpg"

    # 如果提供了命令行参数，使用它
    if len(sys.argv) > 1:
        test_image_path = sys.argv[1]

    print(f"\nTesting with image: {test_image_path}")
    print("Note: Make sure the model weights and training data are available:")
    print("  - ./sf-model-lib/diffusion/model_weights.h5")
    print("  - ./sf-model-lib/diffusion/g_train_original.hdf5")
    print()

    try:
        # 提取特征
        features = extract_porespy_features(
            img_path=test_image_path,
            pseudo_3d_depth=10,
            patch_size=64,
            batch_size=4
        )

        # 打印特征信息
        print("\n" + "=" * 60)
        print("Feature Summary:")
        print("=" * 60)
        print(f"Low-level features shape:  {features['low_level'].shape}")
        print(f"Mid-level features shape:  {features['mid_level'].shape}")
        print(f"High-level features shape: {features['high_level'].shape}")
        print(f"Combined feature dimension: {features['combined'].shape}")
        print(f"Total feature dimension: {features['combined'].shape[0]}")

        # 保存特征
        save_features_to_file(features, 'porespy_features.npz')

        # 测试加载
        print("\nTesting feature loading...")
        loaded_features = load_features_from_file('porespy_features.npz')
        print("Successfully loaded features!")

        print("\n" + "=" * 60)
        print("All tests passed! ✓")
        print("=" * 60)

    except FileNotFoundError as e:
        print(f"\nError: Required file not found - {e}")
        print("\nTo use this script, you need:")
        print("1. A test image (fiber_image.jpg or specify path as argument)")
        print("2. Model weights at ./sf-model-lib/diffusion/model_weights.h5")
        print("3. Training data at ./sf-model-lib/diffusion/g_train_original.hdf5")
        sys.exit(1)

    except Exception as e:
        print(f"\nError during feature extraction: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

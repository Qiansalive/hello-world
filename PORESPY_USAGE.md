# PoreSpy 特征提取使用指南

## 概述

`porespy_feature_extraction.py` 是一个完整的 Python 脚本，用于从纤维网络图像中提取深度学习特征。它使用预训练的 PoreSpy ResNet50 模型，能够提取多尺度的特征向量。

## 功能特点

### 1. **多尺度特征提取**
- **低级特征** (conv2_block3_out): 边缘、纹理、基本形状
- **中级特征** (conv3_block4_out): 连接模式、分支结构
- **高级特征** (conv4_block6_out): 整体形态、拓扑结构

### 2. **智能图像处理**
- 2D → 伪3D 转换（堆叠方法）
- 自动图像分块（支持任意大小图像）
- 重叠滑窗防止边界效应
- 自动 padding 处理尺寸不匹配

### 3. **特征聚合**
- 全局平均池化 + 全局最大池化
- 多块特征聚合
- L2 归一化

## 环境要求

```bash
pip install porespy tensorflow numpy h5py scikit-image
```

### 依赖版本
- Python >= 3.7
- TensorFlow >= 2.0
- PoreSpy >= 2.0
- NumPy >= 1.19
- scikit-image >= 0.18
- h5py >= 2.10

## 文件结构

```
project/
├── porespy_feature_extraction.py  # 主脚本
├── sf-model-lib/
│   └── diffusion/
│       ├── model_weights.h5       # 预训练模型权重
│       └── g_train_original.hdf5  # 训练数据统计信息
└── fiber_image.jpg                # 测试图像
```

## 使用方法

### 基本用法

```python
from porespy_feature_extraction import extract_porespy_features

# 提取特征
features = extract_porespy_features('your_image.jpg')

# 访问不同层次的特征
low_level = features['low_level']      # 低级特征
mid_level = features['mid_level']      # 中级特征
high_level = features['high_level']    # 高级特征
combined = features['combined']        # 组合特征
```

### 命令行使用

```bash
# 使用默认图像 (fiber_image.jpg)
python porespy_feature_extraction.py

# 指定图像路径
python porespy_feature_extraction.py path/to/your/image.jpg
```

### 高级用法

```python
from porespy_feature_extraction import extract_porespy_features, save_features_to_file

# 自定义参数
features = extract_porespy_features(
    img_path='fiber_image.jpg',
    model_weights_path='./sf-model-lib/diffusion/model_weights.h5',
    training_data_path='./sf-model-lib/diffusion/g_train_original.hdf5',
    pseudo_3d_depth=10,      # 伪3D深度
    patch_size=64,           # 分块大小
    batch_size=8             # 批处理大小
)

# 保存特征
save_features_to_file(features, 'my_features.npz')
```

## 核心函数说明

### 1. `load_porespy_model()`
加载预训练模型和训练数据统计信息。

**返回:**
- `model`: Keras 模型对象
- `train_stats`: 训练数据的均值和标准差

### 2. `create_pseudo_3d(img_2d, depth=10, method='stack')`
将 2D 图像转换为伪 3D 体积。

**参数:**
- `img_2d`: 2D 灰度图像
- `depth`: 3D 体积深度
- `method`: 'stack' (重复堆叠) 或 'gradient' (深度梯度)

**返回:**
- `img_3d`: 3D numpy 数组 (depth, H, W)

### 3. `split_image_to_patches(img_3d, patch_size=64, overlap=0.25)`
将大图像分割成小块。

**参数:**
- `img_3d`: 3D 图像
- `patch_size`: 块大小
- `overlap`: 重叠比例 (0-1)

**返回:**
- `patches`: 图像块列表
- `positions`: 每个块的位置

### 4. `extract_porespy_features(img_path, ...)`
主函数：完整的特征提取流程。

**参数:**
- `img_path`: 输入图像路径
- `model_weights_path`: 模型权重路径
- `training_data_path`: 训练数据路径
- `pseudo_3d_depth`: 伪3D深度 (default: 10)
- `patch_size`: 块大小 (default: 64)
- `batch_size`: 批处理大小 (default: 8)

**返回:**
- `features`: 包含多尺度特征的字典
  - `'low_level'`: 低级特征向量
  - `'mid_level'`: 中级特征向量
  - `'high_level'`: 高级特征向量
  - `'combined'`: 组合特征向量

## 输出特征维度

典型的特征维度（取决于模型架构）：

```python
Low-level features:   256-512 维
Mid-level features:   512-1024 维
High-level features:  1024-2048 维
Combined features:    总维度（所有层的总和）
```

## 工作流程

```
输入 2D 图像
    ↓
转换为伪 3D
    ↓
分割成 64×64×64 块
    ↓
归一化（与训练数据一致）
    ↓
提取多层特征
    ↓
特征聚合（平均池化 + 最大池化）
    ↓
L2 归一化
    ↓
输出特征向量
```

## 错误处理

脚本包含完整的错误处理：

1. **文件不存在**: 清晰的错误消息和所需文件列表
2. **图像格式**: 自动处理彩色/灰度图像
3. **尺寸不匹配**: 自动 padding 和 resize
4. **内存优化**: 批处理避免内存溢出

## 性能优化建议

### 1. **调整批处理大小**
```python
# 高内存机器
features = extract_porespy_features(img_path, batch_size=16)

# 低内存机器
features = extract_porespy_features(img_path, batch_size=2)
```

### 2. **调整块大小**
```python
# 小图像：减少块大小
features = extract_porespy_features(img_path, patch_size=32)

# 大图像：保持默认
features = extract_porespy_features(img_path, patch_size=64)
```

### 3. **调整伪3D深度**
```python
# 快速处理
features = extract_porespy_features(img_path, pseudo_3d_depth=5)

# 更丰富的特征
features = extract_porespy_features(img_path, pseudo_3d_depth=20)
```

## 应用场景

### 1. 纤维网络分析
```python
# 提取纤维图像特征
fiber_features = extract_porespy_features('fiber_sample.jpg')

# 用于分类或回归
from sklearn.ensemble import RandomForestClassifier
classifier = RandomForestClassifier()
classifier.fit(fiber_features['combined'].reshape(1, -1), labels)
```

### 2. 多孔介质表征
```python
# 批量处理多个样本
import glob
all_features = []

for img_path in glob.glob('samples/*.jpg'):
    features = extract_porespy_features(img_path)
    all_features.append(features['combined'])

# 转换为数组用于机器学习
feature_matrix = np.array(all_features)
```

### 3. 特征可视化
```python
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

# PCA 降维
pca = PCA(n_components=2)
features_2d = pca.fit_transform(feature_matrix)

# 可视化
plt.scatter(features_2d[:, 0], features_2d[:, 1])
plt.xlabel('PC1')
plt.ylabel('PC2')
plt.title('PoreSpy Features in 2D')
plt.show()
```

## 故障排除

### 问题 1: 模型权重加载失败
```
Error: Unable to open file (unable to open file: name = './sf-model-lib/diffusion/model_weights.h5')
```
**解决**: 确保模型权重文件存在且路径正确

### 问题 2: 内存不足
```
ResourceExhaustedError: OOM when allocating tensor
```
**解决**: 减少 `batch_size` 或 `patch_size`

### 问题 3: 特征维度不匹配
**解决**: 检查模型架构和层名称是否正确

## 示例输出

```
==============================================================
PoreSpy Feature Extraction Pipeline
==============================================================

[Step 1/6] Loading PoreSpy model...
Creating PoreSpy ResNet50 model...
Loading model weights from ./sf-model-lib/diffusion/model_weights.h5...
Training data stats - Mean: 0.5234, Std: 0.2156

[Step 2/6] Loading image from fiber_image.jpg...
Image loaded: shape=(512, 512), dtype=float64

[Step 3/6] Converting to pseudo-3D (depth=10)...
3D volume created: shape=(10, 512, 512)

[Step 4/6] Splitting into patches (size=64)...
Image split into 64 patches of size 64^3

[Step 5/6] Normalizing patches...
Normalized patches shape: (64, 64, 64, 64, 1)

[Step 6/6] Extracting multi-scale features...

==============================================================
Feature Extraction Complete!
==============================================================

==============================================================
Feature Summary:
==============================================================
Low-level features shape:  (512,)
Mid-level features shape:  (1024,)
High-level features shape: (2048,)
Combined feature dimension: (3584,)
Total feature dimension: 3584

Features saved to porespy_features.npz
```

## 许可证

本脚本使用 PoreSpy 库，遵循 MIT 许可证。

## 参考

- [PoreSpy Documentation](https://porespy.org/)
- [ResNet Paper](https://arxiv.org/abs/1512.03385)
- [Deep Learning for Porous Media](https://doi.org/10.1016/j.advwatres.2020.103701)

# PoreSpy 深度学习特征提取

使用预训练的 ResNet50 模型从纤维网络和多孔介质图像中提取深度学习特征的完整 Python 工具包。

## 📋 项目概述

本项目提供了一个完整的解决方案，用于从 2D 纤维网络图像中提取多尺度深度学习特征。它基于 PoreSpy 库的预训练 ResNet50 模型，能够捕获从低级纹理到高级形态特征的完整信息。

### 主要特性

- **多尺度特征提取**: 提取低级、中级和高级三个层次的特征
- **智能图像处理**: 自动处理 2D→3D 转换、图像分块、padding
- **灵活的配置**: 可调整的块大小、批处理大小、3D 深度
- **批量处理支持**: 高效处理大量图像
- **特征持久化**: 保存和加载特征向量
- **完整示例**: 包含聚类、预测、相似度比较等应用示例

## 🚀 快速开始

### 安装依赖

```bash
pip install -r requirements.txt
```

### 验证安装

```bash
python verify_installation.py
```

### 基本使用

```python
from porespy_feature_extraction import extract_porespy_features

# 提取特征
features = extract_porespy_features('your_image.jpg')

# 访问特征
print(f"低级特征维度: {features['low_level'].shape}")
print(f"中级特征维度: {features['mid_level'].shape}")
print(f"高级特征维度: {features['high_level'].shape}")
print(f"组合特征维度: {features['combined'].shape}")
```

### 命令行使用

```bash
# 使用默认图像
python porespy_feature_extraction.py

# 指定图像路径
python porespy_feature_extraction.py path/to/image.jpg
```

## 📁 项目结构

```
.
├── porespy_feature_extraction.py  # 主要特征提取脚本
├── example_usage.py               # 应用示例集合
├── verify_installation.py         # 环境验证脚本
├── requirements.txt               # 依赖包列表
├── PORESPY_USAGE.md              # 详细使用指南
├── README.md                      # 本文件
└── sf-model-lib/                  # 模型文件目录
    └── diffusion/
        ├── model_weights.h5       # 预训练权重
        └── g_train_original.hdf5  # 训练数据统计
```

## 📚 核心功能

### 1. 特征提取层次

| 层次 | 特征类型 | 应用 |
|------|----------|------|
| **低级** (conv2_block3_out) | 边缘、纹理、基本形状 | 表面粗糙度分析 |
| **中级** (conv3_block4_out) | 连接模式、分支结构 | 网络拓扑分析 |
| **高级** (conv4_block6_out) | 整体形态、全局结构 | 材料分类 |

### 2. 工作流程

```
输入 2D 图像 → 伪 3D 转换 → 分块处理 → 归一化
    → 多层特征提取 → 特征聚合 → L2 归一化 → 输出特征向量
```

### 3. 关键函数

- `extract_porespy_features()` - 主特征提取函数
- `create_pseudo_3d()` - 2D→3D 转换
- `split_image_to_patches()` - 图像分块
- `create_feature_extractor()` - 创建多层特征提取器
- `save_features_to_file()` / `load_features_from_file()` - 特征持久化

## 💡 应用示例

### 示例 1: 图像相似度比较

```python
features1 = extract_porespy_features('image1.jpg')
features2 = extract_porespy_features('image2.jpg')

from sklearn.metrics.pairwise import cosine_similarity
similarity = cosine_similarity(
    features1['combined'].reshape(1, -1),
    features2['combined'].reshape(1, -1)
)[0, 0]

print(f"相似度: {similarity:.4f}")
```

### 示例 2: 批量处理和聚类

```python
from sklearn.cluster import KMeans

# 提取多个图像的特征
features_list = [extract_porespy_features(img) for img in image_paths]
feature_matrix = np.array([f['combined'] for f in features_list])

# 聚类
kmeans = KMeans(n_clusters=3)
labels = kmeans.fit_predict(feature_matrix)
```

### 示例 3: 属性预测

```python
from sklearn.ensemble import RandomForestRegressor

# 训练模型预测材料属性（如孔隙率）
model = RandomForestRegressor()
model.fit(feature_matrix, porosity_values)

# 预测新样本
new_features = extract_porespy_features('new_sample.jpg')
predicted_porosity = model.predict(new_features['combined'].reshape(1, -1))
```

更多示例请查看 `example_usage.py`

## 🔧 高级配置

### 调整处理参数

```python
features = extract_porespy_features(
    img_path='image.jpg',
    pseudo_3d_depth=20,    # 增加深度获得更丰富特征
    patch_size=32,         # 减小块大小处理小图像
    batch_size=16          # 增加批量大小提高速度（需要更多内存）
)
```

### 性能优化建议

- **GPU 加速**: 安装 TensorFlow-GPU 版本
- **批处理大小**: 根据 GPU 内存调整（2-16）
- **块大小**: 大图像使用 64，小图像使用 32
- **并行处理**: 使用 multiprocessing 处理大量图像

## 📖 详细文档

- **[PORESPY_USAGE.md](PORESPY_USAGE.md)** - 完整使用指南和 API 文档
- **[example_usage.py](example_usage.py)** - 6 个实际应用示例

## 🛠️ 依赖项

### 核心依赖
- Python >= 3.7
- TensorFlow >= 2.3
- PoreSpy >= 2.0
- NumPy >= 1.19
- scikit-image >= 0.18
- h5py >= 2.10

### 可选依赖
- scikit-learn >= 0.23 (用于机器学习示例)
- matplotlib >= 3.3 (用于可视化)
- opencv-python >= 4.5 (图像处理增强)

## 📊 输出特征

典型的特征维度：

```
Low-level features:   512 维
Mid-level features:   1024 维
High-level features:  2048 维
Combined features:    3584 维
```

所有特征都经过 L2 归一化处理。

## 🐛 故障排除

### 问题: 模型权重加载失败
```
Error: Unable to open file model_weights.h5
```
**解决**: 确保模型文件在 `./sf-model-lib/diffusion/` 目录下

### 问题: 内存不足
```
ResourceExhaustedError: OOM when allocating tensor
```
**解决**: 减少 `batch_size` 或 `patch_size` 参数

### 问题: TensorFlow 警告信息过多
**解决**: 在脚本开头添加：
```python
import warnings
warnings.filterwarnings('ignore')
```

## 📝 许可证

本项目使用 MIT 许可证。基于 PoreSpy 库开发。

## 🔗 参考资源

- [PoreSpy 官方文档](https://porespy.org/)
- [ResNet 论文](https://arxiv.org/abs/1512.03385)
- [Deep Learning for Porous Media](https://doi.org/10.1016/j.advwatres.2020.103701)

## 👥 贡献

欢迎提交 Issue 和 Pull Request！

## 📧 联系方式

如有问题或建议，请提交 Issue。

---

**注意**: 使用本工具前，请确保已准备好预训练模型权重和训练数据统计文件。
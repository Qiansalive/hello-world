# 纤维网络图像分析 - 电磁屏蔽几何特征提取

完整的 Python 工具，用于分析纤维网络图像并提取与电磁屏蔽性能相关的几何特征。

## 功能特征

本工具可以从纤维网络图像中提取以下 6 个关键几何特征：

1. **area_density** (面密度) - 纤维覆盖率，范围 0-1
2. **mean_fiber_diameter** (平均纤维直径) - 以像素为单位
3. **junction_density** (交叉点密度) - 每1000像素²的交叉点数量
4. **orientation_index** (取向指数) - 0=完全各向同性，1=完全定向
5. **mean_pore_size** (平均孔隙大小) - 以像素为单位
6. **connectivity_index** (连通性指数) - 最大连通分量占比，范围 0-1

## 安装依赖

```bash
pip install numpy scipy scikit-image matplotlib
```

## 使用方法

### 方法 1: Python 脚本

直接运行脚本，它将生成合成测试图像并进行分析：

```bash
python fiber_network_analysis.py
```

使用自己的图像：

```python
from fiber_network_analysis import analyze_fiber_network

# 分析图像
features = analyze_fiber_network('path/to/your/fiber_image.jpg', visualize=True)

# 打印结果
for key, value in features.items():
    print(f"{key}: {value:.4f}")
```

### 方法 2: Jupyter Notebook

```bash
jupyter notebook fiber_network_analysis.ipynb
```

在 notebook 中，您可以：
- 逐步执行每个分析步骤
- 查看详细的可视化结果
- 使用提供的测试图像或上传自己的图像

## 技术细节

### 图像处理流程

1. **预处理**
   - 灰度化转换
   - 自适应直方图均衡化
   - 高斯去噪
   - Otsu 自动阈值二值化
   - 形态学噪点去除

2. **骨架提取**
   - Zhang-Suen 细化算法

3. **特征提取**
   - **纤维直径**: 距离变换法
   - **交叉点检测**: 卷积法识别分叉点
   - **取向分析**: 结构张量特征值分解
   - **孔隙分析**: 区域属性统计
   - **连通性**: 连通分量标记

## 输出示例

```
纤维网络几何特征分析结果
============================================================
area_density             : 0.3245
mean_fiber_diameter      : 8.7231
junction_density         : 2.1547
orientation_index        : 0.4532
mean_pore_size           : 15.3421
connectivity_index       : 0.8934
============================================================
```

## 可视化结果

运行分析后，将生成包含以下内容的可视化图：

1. 原始图像
2. 二值化图像
3. 骨架提取结果
4. 交叉点检测（红色=骨架，绿色=交叉点）
5. 距离变换（纤维直径）
6. 孔隙分析

## 应用场景

- 电磁屏蔽材料设计优化
- 纤维网络结构表征
- 导电纤维垫性能预测
- 材料质量控制
- 科研论文数据分析

## 文件说明

- `fiber_network_analysis.py` - 独立的 Python 脚本
- `fiber_network_analysis.ipynb` - Jupyter Notebook 版本
- `README.md` - 本说明文档

## 许可证

MIT License

## 作者

生成于 2025 年，由 Claude 辅助开发
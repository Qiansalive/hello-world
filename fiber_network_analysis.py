#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
纤维网络图像分析 - 电磁屏蔽几何特征提取

本脚本实现了纤维网络图像的完整分析流程，提取与电磁屏蔽性能相关的几何特征。

特征列表：
- area_density: 面密度（纤维覆盖率）
- mean_fiber_diameter: 平均纤维直径
- junction_density: 交叉点密度
- orientation_index: 取向指数
- mean_pore_size: 平均孔隙大小
- connectivity_index: 连通性指数
"""

import numpy as np
import matplotlib.pyplot as plt
from skimage import io, filters, morphology, measure, exposure
from skimage.color import rgb2gray
from scipy import ndimage
from scipy.ndimage import distance_transform_edt, convolve
import warnings
warnings.filterwarnings('ignore')


def preprocess_image(img_path):
    """
    图像预处理：加载、灰度化、对比度增强、去噪、二值化

    输入:
        img_path: 图像文件路径（str）
    输出:
        binary_img: 二值化图像（numpy array, bool类型）
    """
    # 加载图像
    img = io.imread(img_path)

    # 转换为灰度图
    if len(img.shape) == 3:
        img_gray = rgb2gray(img)
    else:
        img_gray = img.astype(float) / img.max()

    # 对比度增强（自适应直方图均衡化）
    img_enhanced = exposure.equalize_adapthist(img_gray, clip_limit=0.03)

    # 高斯去噪
    img_denoised = filters.gaussian(img_enhanced, sigma=1.0)

    # Otsu 自动阈值二值化
    threshold = filters.threshold_otsu(img_denoised)
    binary_img = img_denoised > threshold

    # 形态学处理：去除小噪点
    binary_img = morphology.remove_small_objects(binary_img, min_size=20)
    binary_img = morphology.remove_small_holes(binary_img, area_threshold=20)

    return binary_img


def extract_skeleton(binary_img):
    """
    骨架提取：将纤维细化为单像素宽度的骨架

    输入:
        binary_img: 二值化图像（numpy array, bool类型）
    输出:
        skeleton: 骨架图像（numpy array, bool类型）
    """
    # 使用 Zhang-Suen 算法进行骨架提取
    skeleton = morphology.skeletonize(binary_img)

    return skeleton


def detect_junctions(skeleton):
    """
    交叉点检测：使用卷积法识别纤维交叉点（分叉点）

    输入:
        skeleton: 骨架图像（numpy array, bool类型）
    输出:
        junction_count: 交叉点数量（int）
        junction_map: 交叉点位置图（numpy array, bool类型）
    """
    # 定义 3x3 卷积核，用于计算每个像素的邻域连接数
    kernel = np.array([[1, 1, 1],
                       [1, 0, 1],
                       [1, 1, 1]], dtype=np.uint8)

    # 卷积计算：统计每个骨架像素周围的骨架像素数量
    neighbor_count = convolve(skeleton.astype(np.uint8), kernel, mode='constant')

    # 交叉点定义：骨架像素且有3个或更多邻居
    junction_map = (skeleton) & (neighbor_count >= 3)
    junction_count = np.sum(junction_map)

    return junction_count, junction_map


def calculate_fiber_diameter(binary_img):
    """
    纤维直径统计：使用距离变换法计算平均纤维直径

    输入:
        binary_img: 二值化图像（numpy array, bool类型）
    输出:
        mean_diameter: 平均纤维直径（float, 像素单位）
    """
    # 距离变换：计算每个前景像素到最近背景像素的距离
    distance = distance_transform_edt(binary_img)

    # 提取骨架
    skeleton = morphology.skeletonize(binary_img)

    # 在骨架位置采样距离值（即纤维半径）
    radii = distance[skeleton]

    # 过滤异常值
    if len(radii) > 0:
        radii = radii[radii > 0]
        mean_diameter = 2.0 * np.mean(radii) if len(radii) > 0 else 0.0
    else:
        mean_diameter = 0.0

    return mean_diameter


def calculate_orientation(skeleton):
    """
    取向分析：使用结构张量法计算纤维取向指数

    输入:
        skeleton: 骨架图像（numpy array, bool类型）
    输出:
        orientation_index: 取向指数（float, 0-1之间）
                          0=完全各向同性，1=完全定向
    """
    # 计算梯度
    gy, gx = np.gradient(skeleton.astype(float))

    # 计算结构张量分量
    gxx = ndimage.gaussian_filter(gx * gx, sigma=3)
    gxy = ndimage.gaussian_filter(gx * gy, sigma=3)
    gyy = ndimage.gaussian_filter(gy * gy, sigma=3)

    # 计算张量的特征值
    # 特征值 = (trace ± sqrt(trace^2 - 4*det)) / 2
    trace = gxx + gyy
    det = gxx * gyy - gxy * gxy

    discriminant = np.maximum(trace * trace - 4 * det, 0)
    lambda1 = (trace + np.sqrt(discriminant)) / 2
    lambda2 = (trace - np.sqrt(discriminant)) / 2

    # 仅在骨架位置计算
    mask = skeleton > 0
    if np.sum(mask) > 0:
        lambda1_vals = lambda1[mask]
        lambda2_vals = lambda2[mask]

        # 计算各向异性指数
        # orientation_index = (lambda1 - lambda2) / (lambda1 + lambda2 + epsilon)
        epsilon = 1e-10
        anisotropy = (lambda1_vals - lambda2_vals) / (lambda1_vals + lambda2_vals + epsilon)
        orientation_index = np.mean(np.abs(anisotropy))
    else:
        orientation_index = 0.0

    # 归一化到 0-1 范围
    orientation_index = np.clip(orientation_index, 0, 1)

    return orientation_index


def calculate_pore_size(binary_img):
    """
    孔隙大小分析：使用距离变换计算平均孔隙尺寸

    输入:
        binary_img: 二值化图像（numpy array, bool类型）
    输出:
        mean_pore_size: 平均孔隙大小（float, 像素单位）
    """
    # 反转图像：孔隙变为前景
    pore_img = ~binary_img

    # 距离变换：计算每个孔隙像素到最近纤维的距离
    distance = distance_transform_edt(pore_img)

    # 标记孔隙区域
    labeled_pores = measure.label(pore_img)
    regions = measure.regionprops(labeled_pores)

    if len(regions) > 0:
        # 计算每个孔隙的等效直径
        pore_sizes = []
        for region in regions:
            # 等效直径 = sqrt(4 * area / pi)
            equiv_diameter = region.equivalent_diameter
            pore_sizes.append(equiv_diameter)

        mean_pore_size = np.mean(pore_sizes)
    else:
        # 如果没有检测到孔隙，使用距离变换的平均值
        pore_pixels = distance[pore_img]
        mean_pore_size = 2.0 * np.mean(pore_pixels) if len(pore_pixels) > 0 else 0.0

    return mean_pore_size


def calculate_connectivity(skeleton):
    """
    连通性分析：计算最大连通分量占总骨架的比例

    输入:
        skeleton: 骨架图像（numpy array, bool类型）
    输出:
        connectivity_index: 连通性指数（float, 0-1之间）
    """
    # 标记连通分量
    labeled_skeleton = measure.label(skeleton, connectivity=2)

    # 计算每个连通分量的大小
    regions = measure.regionprops(labeled_skeleton)

    if len(regions) > 0:
        # 找到最大连通分量
        areas = [region.area for region in regions]
        max_area = max(areas)
        total_area = np.sum(skeleton)

        # 连通性指数 = 最大连通分量面积 / 总骨架面积
        connectivity_index = max_area / total_area if total_area > 0 else 0.0
    else:
        connectivity_index = 0.0

    return connectivity_index


def analyze_fiber_network(img_path, visualize=True):
    """
    主函数：整合所有分析步骤，提取纤维网络几何特征

    输入:
        img_path: 图像文件路径（str）
        visualize: 是否可视化中间结果（bool）
    输出:
        features: 特征字典（dict），包含所有几何特征
    """
    print("开始分析纤维网络...")

    # 1. 图像预处理
    print("[1/8] 图像预处理...")
    binary_img = preprocess_image(img_path)

    # 2. 骨架提取
    print("[2/8] 骨架提取...")
    skeleton = extract_skeleton(binary_img)

    # 3. 计算面密度（纤维覆盖率）
    print("[3/8] 计算面密度...")
    area_density = np.sum(binary_img) / binary_img.size

    # 4. 计算平均纤维直径
    print("[4/8] 计算纤维直径...")
    mean_fiber_diameter = calculate_fiber_diameter(binary_img)

    # 5. 检测交叉点
    print("[5/8] 检测交叉点...")
    junction_count, junction_map = detect_junctions(skeleton)
    # 归一化为每1000像素²的交叉点数
    junction_density = (junction_count / binary_img.size) * 1000

    # 6. 计算取向指数
    print("[6/8] 计算取向指数...")
    orientation_index = calculate_orientation(skeleton)

    # 7. 计算平均孔隙大小
    print("[7/8] 计算孔隙大小...")
    mean_pore_size = calculate_pore_size(binary_img)

    # 8. 计算连通性指数
    print("[8/8] 计算连通性...")
    connectivity_index = calculate_connectivity(skeleton)

    # 组装特征字典
    features = {
        'area_density': float(area_density),
        'mean_fiber_diameter': float(mean_fiber_diameter),
        'junction_density': float(junction_density),
        'orientation_index': float(orientation_index),
        'mean_pore_size': float(mean_pore_size),
        'connectivity_index': float(connectivity_index)
    }

    # 可视化（可选）
    if visualize:
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))

        # 原始图像
        img_original = io.imread(img_path)
        axes[0, 0].imshow(img_original, cmap='gray')
        axes[0, 0].set_title('原始图像')
        axes[0, 0].axis('off')

        # 二值化图像
        axes[0, 1].imshow(binary_img, cmap='gray')
        axes[0, 1].set_title('二值化图像')
        axes[0, 1].axis('off')

        # 骨架
        axes[0, 2].imshow(skeleton, cmap='gray')
        axes[0, 2].set_title('骨架提取')
        axes[0, 2].axis('off')

        # 交叉点
        junction_overlay = np.zeros((*skeleton.shape, 3))
        junction_overlay[..., 0] = skeleton  # 骨架显示为红色
        junction_overlay[..., 1] = junction_map  # 交叉点显示为绿色
        axes[1, 0].imshow(junction_overlay)
        axes[1, 0].set_title(f'交叉点检测 (共{junction_count}个)')
        axes[1, 0].axis('off')

        # 距离变换（纤维直径）
        distance = distance_transform_edt(binary_img)
        axes[1, 1].imshow(distance, cmap='jet')
        axes[1, 1].set_title('距离变换（纤维直径）')
        axes[1, 1].axis('off')

        # 孔隙分析
        pore_distance = distance_transform_edt(~binary_img)
        axes[1, 2].imshow(pore_distance, cmap='viridis')
        axes[1, 2].set_title('孔隙分析')
        axes[1, 2].axis('off')

        plt.tight_layout()
        plt.savefig('fiber_analysis_results.png', dpi=150, bbox_inches='tight')
        print("可视化结果已保存为 'fiber_analysis_results.png'")
        plt.show()

    print("\n分析完成！")
    return features


def generate_synthetic_fiber_image(size=(512, 512), num_fibers=50, fiber_width=3):
    """
    生成合成纤维网络图像用于测试

    输入:
        size: 图像尺寸 (height, width)
        num_fibers: 纤维数量
        fiber_width: 纤维宽度
    输出:
        img: 合成图像（numpy array）
    """
    img = np.zeros(size, dtype=np.uint8)

    for i in range(num_fibers):
        # 随机生成纤维的起点和终点
        x1 = np.random.randint(0, size[1])
        y1 = np.random.randint(0, size[0])
        angle = np.random.uniform(0, 2 * np.pi)
        length = np.random.randint(100, 300)

        x2 = int(x1 + length * np.cos(angle))
        y2 = int(y1 + length * np.sin(angle))

        # 绘制线段（纤维）
        rr, cc = np.linspace(y1, y2, 1000), np.linspace(x1, x2, 1000)
        rr, cc = rr.astype(int), cc.astype(int)

        # 过滤超出边界的点
        valid = (rr >= 0) & (rr < size[0]) & (cc >= 0) & (cc < size[1])
        rr, cc = rr[valid], cc[valid]

        img[rr, cc] = 255

    # 膨胀以增加纤维宽度
    from skimage.morphology import disk, dilation
    img = dilation(img, disk(fiber_width))

    return img


# 测试代码
if __name__ == "__main__":
    print("="*60)
    print("纤维网络图像分析 - 电磁屏蔽几何特征提取")
    print("="*60)
    print()

    # 生成合成测试图像
    print("生成合成纤维网络图像...")
    test_img = generate_synthetic_fiber_image(size=(512, 512), num_fibers=50, fiber_width=3)
    io.imsave('fiber_image.jpg', test_img)
    print("合成图像已保存为 'fiber_image.jpg'\n")

    # 分析纤维网络
    features = analyze_fiber_network('fiber_image.jpg', visualize=True)

    # 打印结果
    print("\n" + "="*60)
    print("纤维网络几何特征分析结果")
    print("="*60)
    for key, value in features.items():
        print(f"{key:25s}: {value:.4f}")
    print("="*60)

    # 特征解释
    print("\n特征解释：")
    print("-"*60)
    print("1. area_density (面密度)")
    print("   - 含义: 纤维在图像中的覆盖率")
    print("   - 范围: 0-1")
    print("   - 电磁屏蔽意义: 更高的面密度通常意味着更好的屏蔽效果\n")

    print("2. mean_fiber_diameter (平均纤维直径)")
    print("   - 含义: 纤维的平均宽度")
    print("   - 单位: 像素")
    print("   - 电磁屏蔽意义: 纤维直径影响表面电流分布和趋肤效应\n")

    print("3. junction_density (交叉点密度)")
    print("   - 含义: 每1000像素²中的纤维交叉点数量")
    print("   - 电磁屏蔽意义: 更多交叉点提供更多电接触点，增强导电网络\n")

    print("4. orientation_index (取向指数)")
    print("   - 含义: 纤维排列的定向程度")
    print("   - 范围: 0-1 (0=各向同性，1=完全定向)")
    print("   - 电磁屏蔽意义: 各向同性网络通常提供更均匀的屏蔽性能\n")

    print("5. mean_pore_size (平均孔隙大小)")
    print("   - 含义: 纤维网络中孔隙的平均尺寸")
    print("   - 单位: 像素")
    print("   - 电磁屏蔽意义: 孔隙大小应小于电磁波波长以实现有效屏蔽\n")

    print("6. connectivity_index (连通性指数)")
    print("   - 含义: 最大连通网络占总纤维的比例")
    print("   - 范围: 0-1")
    print("   - 电磁屏蔽意义: 高连通性确保良好的导电路径和均匀的电流分布")
    print("="*60)

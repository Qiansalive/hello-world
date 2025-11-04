"""
验证 PoreSpy 特征提取环境是否正确安装
"""

import sys


def check_import(module_name, package_name=None):
    """检查模块是否可以导入"""
    if package_name is None:
        package_name = module_name

    try:
        __import__(module_name)
        print(f"✓ {package_name:20s} - 已安装")
        return True
    except ImportError as e:
        print(f"✗ {package_name:20s} - 未安装 ({e})")
        return False


def check_version(module_name, min_version=None):
    """检查模块版本"""
    try:
        module = __import__(module_name)
        version = getattr(module, '__version__', 'unknown')
        version_str = f"(版本: {version})"

        if min_version and version != 'unknown':
            current = tuple(map(int, version.split('.')[:2]))
            minimum = tuple(map(int, min_version.split('.')[:2]))
            if current >= minimum:
                print(f"✓ {module_name:20s} {version_str}")
                return True
            else:
                print(f"⚠ {module_name:20s} {version_str} - 版本过低，建议 >= {min_version}")
                return False
        else:
            print(f"✓ {module_name:20s} {version_str}")
            return True

    except Exception as e:
        print(f"✗ {module_name:20s} - 无法检查版本")
        return False


def main():
    print("=" * 60)
    print("PoreSpy 特征提取环境验证")
    print("=" * 60)

    # 检查 Python 版本
    print(f"\nPython 版本: {sys.version}")
    if sys.version_info < (3, 7):
        print("⚠ 警告: Python 版本过低，建议使用 Python 3.7+")

    print("\n" + "-" * 60)
    print("检查必需的包:")
    print("-" * 60)

    all_ok = True

    # 核心依赖
    required_packages = {
        'numpy': '1.19',
        'scipy': '1.5',
        'h5py': '2.10',
        'skimage': '0.18',
    }

    for module, min_version in required_packages.items():
        if module == 'skimage':
            ok = check_import(module, 'scikit-image')
        else:
            ok = check_import(module)

        if ok:
            check_version(module, min_version)
        else:
            all_ok = False

    # TensorFlow/Keras
    print("\n" + "-" * 60)
    print("检查深度学习框架:")
    print("-" * 60)

    tf_ok = check_import('tensorflow')
    if tf_ok:
        check_version('tensorflow', '2.3')
    else:
        all_ok = False

    # PoreSpy
    print("\n" + "-" * 60)
    print("检查 PoreSpy:")
    print("-" * 60)

    ps_ok = check_import('porespy')
    if ps_ok:
        check_version('porespy', '2.0')

        # 检查 PoreSpy 的关键功能
        try:
            import porespy as ps
            model = ps.networks.create_model(model='resnet50', input_shape=(64, 64, 64, 1))
            print("✓ PoreSpy ResNet50 模型创建成功")
        except Exception as e:
            print(f"✗ PoreSpy 模型创建失败: {e}")
            all_ok = False
    else:
        all_ok = False

    # 可选依赖
    print("\n" + "-" * 60)
    print("检查可选的包 (用于示例和分析):")
    print("-" * 60)

    optional_packages = ['sklearn', 'matplotlib', 'tqdm', 'cv2', 'PIL']
    for module in optional_packages:
        package_name = {
            'sklearn': 'scikit-learn',
            'cv2': 'opencv-python',
            'PIL': 'Pillow'
        }.get(module, module)

        check_import(module, package_name)

    # 检查文件
    print("\n" + "-" * 60)
    print("检查必需的文件:")
    print("-" * 60)

    import os

    required_files = [
        './sf-model-lib/diffusion/model_weights.h5',
        './sf-model-lib/diffusion/g_train_original.hdf5',
    ]

    for file_path in required_files:
        if os.path.exists(file_path):
            size = os.path.getsize(file_path)
            size_mb = size / (1024 * 1024)
            print(f"✓ {file_path:50s} ({size_mb:.2f} MB)")
        else:
            print(f"✗ {file_path:50s} - 文件不存在")
            print(f"  提示: 请确保模型文件已下载到正确位置")

    # 最终结果
    print("\n" + "=" * 60)
    if all_ok:
        print("✓ 所有必需的包已正确安装!")
        print("=" * 60)
        print("\n你可以开始使用 PoreSpy 特征提取了:")
        print("  python porespy_feature_extraction.py your_image.jpg")
        return 0
    else:
        print("✗ 部分包未安装或版本不符合要求")
        print("=" * 60)
        print("\n请运行以下命令安装缺失的包:")
        print("  pip install -r requirements.txt")
        return 1


if __name__ == "__main__":
    sys.exit(main())

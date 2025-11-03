# Welch谱估计算法程序

这是一个基于MATLAB的Welch方法功率谱密度估计程序，用于分析信号的频谱特性。

## 文件说明

1. **welch_spectrum_estimation.m** - 主程序，执行Welch谱估计
2. **generate_experimental_data.m** - 生成示例实验数据
3. **experimental_data.mat** - 实验数据文件（MAT格式）
4. **experimental_data.txt** - 实验数据文件（文本格式）

## 快速开始

### 方法1：使用示例数据

```matlab
% 1. 首先生成示例实验数据
run('generate_experimental_data.m');

% 2. 运行Welch谱估计程序
run('welch_spectrum_estimation.m');
```

### 方法2：使用自己的数据

#### 使用MAT文件
```matlab
% 创建包含signal和fs变量的MAT文件
signal = your_signal_data;  % 信号数据（列向量）
fs = your_sampling_rate;    % 采样率（Hz）
save('experimental_data.mat', 'signal', 'fs');

% 运行谱估计程序
run('welch_spectrum_estimation.m');
```

#### 使用TXT文件
创建文本文件 `experimental_data.txt`，格式如下：
```
采样率(第一行)
信号值1
信号值2
信号值3
...
```

## Welch方法原理

Welch方法是一种改进的周期图法，通过以下步骤降低谱估计的方差：

1. **分段**：将信号分成多个重叠的段
2. **加窗**：对每段应用窗函数（如Hamming窗）
3. **FFT**：对每段进行FFT变换
4. **平均**：对所有段的周期图取平均

### 关键参数

- **窗函数类型**：hamming（默认）, hanning, blackman等
- **窗长度**：影响频率分辨率，越长分辨率越高但方差越大
- **重叠长度**：通常为窗长度的50%，提高估计的平滑度
- **FFT点数**：影响频谱的采样密度

## 输出结果

程序会生成以下输出：

### 1. 控制台输出
- 数据读取信息
- Welch参数设置
- 频谱峰值分析
- 统计信息

### 2. 图形输出

**welch_spectrum_result.png**：
- 子图1：原始信号时域波形
- 子图2：功率谱密度（线性坐标）
- 子图3：功率谱密度（对数/dB坐标）

**welch_spectrum_detailed.png**：
- 子图1：完整时域信号
- 子图2：功率谱密度分布（线性-线性）
- 子图3：功率谱密度分布（对数-对数）
- 子图4：功率谱密度分布（dB）

## 参数调整

可以在 `welch_spectrum_estimation.m` 中调整以下参数：

```matlab
% 窗函数类型
window_type = 'hamming';  % 可选：'hanning', 'blackman', 'rectwin'

% 窗长度（默认为信号长度的1/4）
window_length = min(256, floor(N/4));

% 重叠长度（默认为窗长度的50%）
overlap = floor(window_length/2);

% FFT点数
nfft = max(256, 2^nextpow2(window_length));
```

## 应用场景

- **机械振动分析**：检测旋转机械的基频和谐波
- **声学信号处理**：分析音频的频谱特性
- **生物医学信号**：心电图(ECG)、脑电图(EEG)的频谱分析
- **通信系统**：信号调制分析和干扰检测
- **地震信号**：地震波的频谱特性分析

## 示例数据说明

`generate_experimental_data.m` 生成的示例数据模拟了机械振动信号：

- **基频**：30 Hz（模拟1800 RPM旋转频率）
- **二次谐波**：60 Hz
- **三次谐波**：90 Hz
- **共振频率**：150 Hz（带衰减）
- **高频成分**：380 Hz
- **调制**：2 Hz负载变化调制
- **噪声**：添加白噪声模拟测量误差

## 技术要求

- MATLAB R2016b或更高版本
- Signal Processing Toolbox

## 常见问题

### 1. 频率分辨率不够高？
增加窗长度：`window_length = 512;` 或更大

### 2. 谱估计太粗糙/波动大？
- 增加重叠长度
- 使用更平滑的窗函数（如blackman）
- 增加FFT点数

### 3. 检测不到弱信号？
- 增加信号长度
- 减小噪声
- 使用对数坐标查看

### 4. 如何比较不同窗函数的效果？
修改 `window_type` 参数并重复运行，比较结果

## 参考文献

1. Welch, P. (1967). "The use of fast Fourier transform for the estimation of power spectra: A method based on time averaging over short, modified periodograms". IEEE Transactions on Audio and Electroacoustics.

2. Oppenheim, A. V., & Schafer, R. W. (2009). "Discrete-Time Signal Processing" (3rd ed.). Prentice Hall.

## 作者

MATLAB Signal Processing Implementation

## 许可

MIT License

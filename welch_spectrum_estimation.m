% Welch谱估计算法程序
% 该程序实现了Welch方法进行功率谱密度估计
% 作者: MATLAB Signal Processing
% 日期: 2025-11-03

clear all;
close all;
clc;

%% 1. 读入实验数据
fprintf('=== Welch谱估计程序 ===\n\n');

% 检查是否存在实验数据文件
if exist('experimental_data.mat', 'file')
    % 如果存在实验数据文件，则读取
    fprintf('读取实验数据文件...\n');
    load('experimental_data.mat', 'signal', 'fs');
    fprintf('数据读取成功！\n');
    fprintf('采样率: %d Hz\n', fs);
    fprintf('信号长度: %d 个采样点\n', length(signal));
elseif exist('experimental_data.txt', 'file')
    % 如果存在txt格式的实验数据
    fprintf('读取txt格式实验数据文件...\n');
    data = load('experimental_data.txt');
    signal = data(:, 1);  % 假设第一列是信号数据
    if size(data, 2) > 1
        fs = data(1, 2);  % 假设第二列包含采样率信息
    else
        fs = input('请输入采样频率(Hz): ');
    end
else
    % 如果没有实验数据，生成示例信号
    fprintf('未找到实验数据文件，生成示例信号...\n');
    [signal, fs] = generate_test_signal();
    fprintf('生成的示例信号参数:\n');
    fprintf('- 采样率: %d Hz\n', fs);
    fprintf('- 信号长度: %d 个采样点\n', length(signal));
    fprintf('- 包含频率成分: 50Hz, 120Hz, 300Hz\n');
end

%% 2. Welch谱估计参数设置
fprintf('\n设置Welch谱估计参数...\n');

% 信号长度
N = length(signal);

% 窗函数类型（可选：hamming, hanning, blackman, rectwin等）
window_type = 'hamming';

% 窗长度（通常为信号长度的1/4到1/8）
window_length = min(256, floor(N/4));

% 重叠长度（通常为窗长度的50%）
overlap = floor(window_length/2);

% FFT点数（通常设为窗长度的2倍，以获得更好的频率分辨率）
nfft = max(256, 2^nextpow2(window_length));

fprintf('- 窗函数类型: %s\n', window_type);
fprintf('- 窗长度: %d\n', window_length);
fprintf('- 重叠长度: %d\n', overlap);
fprintf('- FFT点数: %d\n', nfft);

%% 3. 执行Welch谱估计
fprintf('\n执行Welch谱估计...\n');

% 创建窗函数
switch window_type
    case 'hamming'
        window = hamming(window_length);
    case 'hanning'
        window = hanning(window_length);
    case 'blackman'
        window = blackman(window_length);
    case 'rectwin'
        window = rectwin(window_length);
    otherwise
        window = hamming(window_length);
end

% 使用MATLAB内置的pwelch函数进行Welch谱估计
[pxx, f] = pwelch(signal, window, overlap, nfft, fs);

% 转换为dB单位
pxx_db = 10*log10(pxx);

fprintf('谱估计完成！\n');

%% 4. 绘制结果图形
fprintf('\n生成图形...\n');

% 创建图形窗口
figure('Name', 'Welch谱估计结果', 'Position', [100, 100, 1200, 800]);

% 子图1: 原始时域信号
subplot(3, 1, 1);
t = (0:N-1)/fs;  % 时间轴
plot(t, signal, 'b', 'LineWidth', 1);
grid on;
xlabel('时间 (秒)');
ylabel('幅度');
title('原始信号时域波形');
xlim([0, min(t(end), 1)]);  % 只显示前1秒（如果信号够长）

% 子图2: 功率谱密度 (线性坐标)
subplot(3, 1, 2);
plot(f, pxx, 'r', 'LineWidth', 1.5);
grid on;
xlabel('频率 (Hz)');
ylabel('功率谱密度 (W/Hz)');
title('Welch功率谱密度估计 - 线性坐标');
xlim([0, fs/2]);

% 子图3: 功率谱密度 (对数坐标)
subplot(3, 1, 3);
plot(f, pxx_db, 'g', 'LineWidth', 1.5);
grid on;
xlabel('频率 (Hz)');
ylabel('功率谱密度 (dB/Hz)');
title('Welch功率谱密度估计 - 对数坐标');
xlim([0, fs/2]);

% 保存图形
saveas(gcf, 'welch_spectrum_result.png');
fprintf('图形已保存为: welch_spectrum_result.png\n');

%% 5. 详细分析图
figure('Name', '信号谱分布详细分析', 'Position', [150, 150, 1200, 900]);

% 子图1: 时域信号（全部）
subplot(2, 2, 1);
plot(t, signal, 'b', 'LineWidth', 0.5);
grid on;
xlabel('时间 (秒)');
ylabel('幅度');
title('完整时域信号');

% 子图2: 功率谱密度（线性-线性）
subplot(2, 2, 2);
area(f, pxx, 'FaceColor', [0.8 0.8 1], 'EdgeColor', 'b', 'LineWidth', 1.5);
grid on;
xlabel('频率 (Hz)');
ylabel('PSD (W/Hz)');
title('功率谱密度分布 (线性)');
xlim([0, fs/2]);

% 子图3: 功率谱密度（对数-对数）
subplot(2, 2, 3);
loglog(f, pxx, 'r', 'LineWidth', 1.5);
grid on;
xlabel('频率 (Hz)');
ylabel('PSD (W/Hz)');
title('功率谱密度分布 (对数-对数)');
xlim([f(2), fs/2]);  % 避免0频率的对数

% 子图4: 功率谱密度（频率-dB）
subplot(2, 2, 4);
plot(f, pxx_db, 'g', 'LineWidth', 1.5);
grid on;
xlabel('频率 (Hz)');
ylabel('PSD (dB/Hz)');
title('功率谱密度分布 (dB)');
xlim([0, fs/2]);
ylim([min(pxx_db)-10, max(pxx_db)+10]);

% 保存详细分析图
saveas(gcf, 'welch_spectrum_detailed.png');
fprintf('详细分析图已保存为: welch_spectrum_detailed.png\n');

%% 6. 频谱峰值分析
fprintf('\n=== 频谱峰值分析 ===\n');

% 找出主要的频率成分
[peaks, locs] = findpeaks(pxx, 'MinPeakHeight', max(pxx)*0.01, 'SortStr', 'descend');
if length(peaks) > 10
    peaks = peaks(1:10);
    locs = locs(1:10);
end

fprintf('检测到的主要频率成分:\n');
for i = 1:length(peaks)
    fprintf('  频率: %8.2f Hz, 功率: %12.6e W/Hz, %8.2f dB\n', ...
        f(locs(i)), peaks(i), 10*log10(peaks(i)));
end

%% 7. 统计信息
fprintf('\n=== 统计信息 ===\n');
fprintf('总功率: %e W\n', sum(pxx)*(f(2)-f(1)));
fprintf('平均功率: %e W/Hz\n', mean(pxx));
fprintf('最大功率密度: %e W/Hz (%.2f Hz)\n', max(pxx), f(pxx==max(pxx)));
fprintf('频率分辨率: %.4f Hz\n', f(2)-f(1));

fprintf('\n=== Welch谱估计完成 ===\n');

%% 辅助函数：生成测试信号
function [signal, fs] = generate_test_signal()
    % 生成包含多个频率成分和噪声的测试信号

    fs = 1000;           % 采样频率 1000 Hz
    T = 10;              % 信号持续时间 10 秒
    t = 0:1/fs:T-1/fs;   % 时间向量

    % 创建包含多个频率成分的信号
    f1 = 50;   % 50 Hz 正弦波
    f2 = 120;  % 120 Hz 正弦波
    f3 = 300;  % 300 Hz 正弦波

    signal = 2*sin(2*pi*f1*t) + ...      % 50 Hz, 幅度2
             1.5*sin(2*pi*f2*t) + ...    % 120 Hz, 幅度1.5
             1*sin(2*pi*f3*t) + ...      % 300 Hz, 幅度1
             0.5*randn(size(t));         % 添加白噪声

    signal = signal(:);  % 转换为列向量
end

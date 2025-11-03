% 生成示例实验数据
% 该脚本生成用于Welch谱估计的实验数据文件
% 可以根据实际需求修改信号参数

clear all;
close all;
clc;

fprintf('生成示例实验数据...\n');

%% 参数设置
fs = 1000;           % 采样频率 1000 Hz
T = 10;              % 信号持续时间 10 秒
t = 0:1/fs:T-1/fs;   % 时间向量

%% 生成复合信号
% 场景1: 机械振动信号模拟
% 包含基频及其谐波，模拟旋转机械的振动特性

f_base = 30;         % 基频 30 Hz (例如：1800 RPM的旋转频率)
f_harmonic2 = 60;    % 二次谐波
f_harmonic3 = 90;    % 三次谐波
f_resonance = 150;   % 共振频率
f_high = 380;        % 高频成分

% 构建信号
signal = 3.0 * sin(2*pi*f_base*t) + ...           % 基频，幅度3.0
         1.8 * sin(2*pi*f_harmonic2*t + pi/4) + ... % 二次谐波，有相位
         0.9 * sin(2*pi*f_harmonic3*t + pi/3) + ... % 三次谐波
         2.5 * sin(2*pi*f_resonance*t) .* exp(-0.1*t) + ... % 衰减共振
         0.5 * sin(2*pi*f_high*t) + ...            % 高频成分
         0.8 * randn(size(t));                      % 白噪声

% 添加调制效果（模拟负载变化）
modulation_freq = 2;  % 2 Hz 调制
signal = signal .* (1 + 0.2*sin(2*pi*modulation_freq*t));

% 转换为列向量
signal = signal(:);

%% 保存为MAT文件
save('experimental_data.mat', 'signal', 'fs');
fprintf('数据已保存到: experimental_data.mat\n');

%% 保存为TXT文件（备用格式）
fid = fopen('experimental_data.txt', 'w');
fprintf(fid, '%% 实验数据文件\n');
fprintf(fid, '%% 第一行: 采样频率(Hz)\n');
fprintf(fid, '%% 后续行: 信号数据\n');
fprintf(fid, '%.6f\n', fs);
fprintf(fid, '%.6f\n', signal);
fclose(fid);
fprintf('数据已保存到: experimental_data.txt\n');

%% 显示数据信息
fprintf('\n生成的数据信息:\n');
fprintf('  采样频率: %d Hz\n', fs);
fprintf('  信号长度: %d 个采样点\n', length(signal));
fprintf('  持续时间: %.2f 秒\n', T);
fprintf('  主要频率成分:\n');
fprintf('    - 基频: %d Hz\n', f_base);
fprintf('    - 二次谐波: %d Hz\n', f_harmonic2);
fprintf('    - 三次谐波: %d Hz\n', f_harmonic3);
fprintf('    - 共振频率: %d Hz (衰减)\n', f_resonance);
fprintf('    - 高频成分: %d Hz\n', f_high);
fprintf('    - 调制频率: %d Hz\n', modulation_freq);

%% 绘制预览图
figure('Name', '实验数据预览', 'Position', [100, 100, 1200, 600]);

% 时域信号
subplot(2, 1, 1);
plot(t(1:min(1000, length(t))), signal(1:min(1000, length(signal))), 'b', 'LineWidth', 1);
grid on;
xlabel('时间 (秒)');
ylabel('幅度');
title('生成的实验数据 (前1秒)');

% 简单的FFT预览
subplot(2, 1, 2);
N = length(signal);
Y = fft(signal);
P2 = abs(Y/N);
P1 = P2(1:N/2+1);
P1(2:end-1) = 2*P1(2:end-1);
f_fft = fs*(0:(N/2))/N;
plot(f_fft, P1, 'r', 'LineWidth', 1);
grid on;
xlabel('频率 (Hz)');
ylabel('|P1(f)|');
title('简单FFT频谱预览');
xlim([0, 500]);

fprintf('\n数据生成完成！\n');
fprintf('现在可以运行 welch_spectrum_estimation.m 进行谱估计。\n');

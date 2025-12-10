% 构造特征值位于右半平面的矩阵，观察Arnoldi与GMRES（含重启）的收敛性。

rng(0);
n = 80;               % 矩阵规模
k_arnoldi = 40;       % Arnoldi步数
restart = 20;         % GMRES重启频率
lambda = 0.2 + rand(n,1);           % 正实部特征值
[Q,~] = qr(randn(n));
A = Q * diag(lambda) / Q;           % 相似变换确保特征值位置
b = randn(n,1);

% Arnoldi迭代与Ritz值分布
[V,H] = arnoldi_iteration(A,b,k_arnoldi);
ritz = eig(H(1:k_arnoldi,1:k_arnoldi));

figure;
plot(real(lambda), imag(lambda), 'ko', 'DisplayName','A特征值'); hold on;
plot(real(ritz), imag(ritz), 'rx', 'DisplayName','Ritz值');
axis equal; grid on;
xlabel('实部'); ylabel('虚部');
legend;
title('Arnoldi Ritz值逼近');

% 无重启GMRES残差曲线
[~,~,~,~,resvec_full] = gmres(A,b,[],1e-12,k_arnoldi);
it_full = 0:(length(resvec_full)-1);

% 重启GMRES残差曲线
maxit = ceil(k_arnoldi / restart);
[~,~,~,~,resvec_restart] = gmres(A,b,restart,1e-12,maxit);
it_restart = 0:(length(resvec_restart)-1);

figure;
semilogy(it_full, resvec_full / norm(b), 'b-o', 'DisplayName','GMRES'); hold on;
semilogy(it_restart, resvec_restart / norm(b), 'r-s', 'DisplayName',sprintf('GMRES(m=%d)',restart));
xlabel('迭代步'); ylabel('相对残差'); grid on;
legend;
title('GMRES与重启GMRES残差收敛');

function [V,H] = arnoldi_iteration(A,b,m)
    n = length(b);
    V = zeros(n, m+1);
    H = zeros(m+1, m);
    V(:,1) = b / norm(b);
    for j = 1:m
        w = A * V(:,j);
        for i = 1:j
            H(i,j) = V(:,i)' * w;
            w = w - H(i,j) * V(:,i);
        end
        H(j+1,j) = norm(w);
        if H(j+1,j) == 0
            return;
        end
        V(:,j+1) = w / H(j+1,j);
    end
end

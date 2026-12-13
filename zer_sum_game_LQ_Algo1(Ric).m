% Output feedback control partial model free
clc;
A = [ -3.4573, -0.0313,  0.1167,  0.1295;
    0.6203, -1.9884,  1.9267,  0.2827;
    -1.8066,  1.9929, -3.4093, -0.4120;
    -0.3954,  0.3908,  0.4544, -5.1381 ];
n=4;
m1=2;
m2=3;
r=4;
B1 = [ -1.6178, -1.0728,  0.8247,  0.7092;
    -1.0622,  1.0278,  0.6979,  0.6806 ]';

B2 = [  1.6555, -1.4300,  2.8250, -1.9743;
    0.7164,  0.5922,  0.1516,  1.5813;
    -1.5027,  1.4075, -0.4710, -1.1708 ]';

C= [-1.6758, -0.4228, 2.1930, 0.8601;
    0.6654, 0.9273, -2.0392, -1.3478;
    -0.7585, 0.1406, 0.9184, 0.7515;
    0.3357, -0.0278, 0.2078, 0.7607];
R0=C'*C;
eig(R0)
R10=R0; R20=R0;
R1=eye(2);
R2=eye(3);
S1=B1*inv(R1)*B1';
S2=B2*inv(R2)*B2';
D=zeros(r,m1+m2);
x0=[1; 1; 1; 1];

%K10=are(A,S1,R10);
%K20=are(A-S1*K10,S2,R20);

[K10, ~, ~, info1] = icare(A, B1 / chol(R1), R10);
[K20, ~, ~, info2] = icare(A - S1*K10, B2 / chol(R2), R20);

F10=-inv(R1)*B1'*K10;
F20=-inv(R2)*B2'*K20;
eig(A-S1*K10-S2*K20)

mdl = 'zeo_sum_block_diagram';
load_system(mdl);

P0 = zeros(4, 4);
iter = 5;
R1I = inv(R1);
R2I = inv(R2);

sim1 = struct('t', {}, 'x', {}, 'u1', {}, 'u2', {});
J1_hist = zeros(iter, 1);

fprintf('\n=== Algorithm 1 (Riccati Iteration) ===\n');
fprintf('Iter |     J_i = trace(P_i)     |   ||ERR_i||\n');
fprintf('-------------------------------------------------\n');

for i = 1:iter
    A_i = A + S2 * P0;
    Q_i = R0 - P0 * S2 * P0;

    % Pass R1 explicitly as 4th argument so indefinite Q_i works cleanly
    [Pi, ~, ~, ~] = icare(A_i, B1, Q_i, R1);

    F1i = -R1I * B1' * Pi;   % 2x4 (for u1)
    F2i =  R2I * B2' * Pi;   % 3x4 (for u2)

    Ji = trace(Pi);
    J1_hist(i) = Ji;

    ERRi = A' * Pi + Pi * A + R0 - Pi * (S1 - S2) * Pi;
    erri = norm(ERRi, 'fro');

    fprintf(' %2d  |      %14.8f      |   %10.4e\n', i, Ji, erri);

    % Match your Simulink block labels: upper block is F20 (u1), lower is F10 (u2)
    assignin('base', 'F20', F1i);
    assignin('base', 'F10', F2i);
    out = sim(mdl);

    sim1(i).t  = out.t;
    sim1(i).x  = out.x;
    sim1(i).u1 = out.u1;
    sim1(i).u2 = out.u2;

    P0 = Pi;
end

%% Plot 1: State variable furthest from converged trajectory (x_j across i = 1..5)
legs = arrayfun(@(k) sprintf('Iter %d', k), 1:iter, 'UniformOutput', false);

% Interpolate onto common time grid to compare Iter 1 vs Iter 5 cleanly
t_grid = linspace(0, sim1(end).t(end), 500)';
x_first_grid = interp1(sim1(1).t, sim1(1).x, t_grid);
x_last_grid  = interp1(sim1(end).t, sim1(end).x, t_grid);
[~, worst_state] = max(vecnorm(x_first_grid - x_last_grid, 2, 1));

figure(1); clf; hold on; grid on;
for k = 1:iter
    plot(sim1(k).t, sim1(k).x(:, worst_state), 'LineWidth', 1.4);
end
xlabel('Time (s)');
ylabel(sprintf('x_%d(t)', worst_state));
title(sprintf('Algorithm 1: State x_%d(t) Across Iterations', worst_state));
legend(legs, 'Location', 'best');

%% Plot 2: Control input u1(t) across iterations
figure(2); clf;
for ch = 1:2
    subplot(2, 1, ch); hold on; grid on;
    for k = 1:iter
        plot(sim1(k).t, sim1(k).u1(:, ch), 'LineWidth', 1.4);
    end
    ylabel(sprintf('u_{1,%d}(t)', ch));
    if ch == 1
        title('Algorithm 1: Control Input u_1(t) Across Iterations');
        legend(legs, 'Location', 'best');
    else
        xlabel('Time (s)');
    end
end

%% Plot 3: Control input u2(t) across iterations
figure(3); clf;
for ch = 1:3
    subplot(3, 1, ch); hold on; grid on;
    for k = 1:iter
        plot(sim1(k).t, sim1(k).u2(:, ch), 'LineWidth', 1.4);
    end
    ylabel(sprintf('u_{2,%d}(t)', ch));
    if ch == 1
        title('Algorithm 1: Control Input u_2(t) Across Iterations');
        legend(legs, 'Location', 'best');
    elseif ch == 3
        xlabel('Time (s)');
    end
end
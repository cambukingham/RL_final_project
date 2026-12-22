%% Algorithm 6.4: Lyapunov policy iteration, zero-sum LQ game 
clc; clear;

%% System data
A = [-3.4573, -0.0313,  0.1167,  0.1295;
      0.6203, -1.9884,  1.9267,  0.2827;
     -1.8066,  1.9929, -3.4093, -0.4120;
     -0.3954,  0.3908,  0.4544, -5.1381];
n  = 4;
m1 = 2;
m2 = 3;
r  = 4;
B1 = [-1.6178, -1.0728,  0.8247,  0.7092;
      -1.0622,  1.0278,  0.6979,  0.6806]';       % 4x2
B2 = [ 1.6555, -1.4300,  2.8250, -1.9743;
       0.7164,  0.5922,  0.1516,  1.5813;
      -1.5027,  1.4075, -0.4710, -1.1708]';       % 4x3
C  = [-1.6758, -0.4228,  2.1930,  0.8601;
       0.6654,  0.9273, -2.0392, -1.3478;
      -0.7585,  0.1406,  0.9184,  0.7515;
       0.3357, -0.0278,  0.2078,  0.7607];
R0 = C'*C;
R1 = eye(2);   R1I = inv(R1);
R2 = eye(3);   R2I = inv(R2);
S1 = B1*R1I*B1';
S2 = B2*R2I*B2';
S  = S1 - S2;
D  = zeros(r, m1+m2);
x0 = [1; 1; 1; 1];                 % initial condition

%% Settings
mdl                = 'zeo_sum_block_diagram';   % model name, no extension
maxIter            = 20;
tol                = 1e-8;
SIM_UPDATED_POLICY = true;         % true: simulate gains from L_i (as in the Riccati script)
                                   % false: simulate gains from L_{i-1}
load_system(mdl);
blk = [mdl '/State-Space'];
fprintf('State-Space block C parameter was: %s\n', get_param(blk, 'C'));
set_param(blk, 'C', 'eye(4)');     % output = state, so the gains act on x

%% Stabilizing initial policy: L0 = 0 requires A Hurwitz
L = zeros(4);
if any(real(eig(A - S*L)) >= 0)
    error('Initial policy is not stabilizing: A has an eigenvalue with nonnegative real part.');
end

%% Iteration
J      = nan(maxIter,1);
Res    = nan(maxIter,1);
Delta  = nan(maxIter,1);
F1hist = cell(maxIter,1);
F2hist = cell(maxIter,1);
sim1   = struct('t', {}, 'x', {}, 'u1', {}, 'u2', {});

fprintf('\n=== Algorithm 6.4 (Lyapunov Iteration) ===\n');
fprintf('Iter |  J_i = x0''L_i x0  |  ||Residual||  |  Rel. Delta\n');
fprintf('---------------------------------------------------------\n');

for i = 1:maxIter
    % Gains from L_{i-1}
    F1 = -R1I*B1'*L;               % player 1 (minimizer), 2x4
    F2 =  R2I*B2'*L;               % player 2 (maximizer), 3x4

    % Policy evaluation: Acl' Li + Li Acl + R0 + L S L = 0
    Acl = A - S*L;
    Li  = lyap(Acl', R0 + L*S*L);
    Li  = (Li + Li')/2;

    % Metrics
    %J(i)     = x0'*Li*x0;
    J(i)     = trace(Li);
    Res(i)   = norm(A'*Li + Li*A + R0 - Li*S*Li, 'fro');
    Delta(i) = norm(Li - L, 'fro') / norm(Li, 'fro');
    fprintf(' %2d  |   %14.8f   |   %10.4e   |   %10.4e\n', i, J(i), Res(i), Delta(i));

    % Gains to simulate
    if SIM_UPDATED_POLICY
        Fs1 = -R1I*B1'*Li;
        Fs2 =  R2I*B2'*Li;
    else
        Fs1 = F1;
        Fs2 = F2;
    end
    F1hist{i} = Fs1;
    F2hist{i} = Fs2;

    % Upper block is F20 (u1), lower block is F10 (u2)
    assignin('base', 'F20', Fs1);
    assignin('base', 'F10', Fs2);
    out = sim(mdl);

    sim1(i).t  = out.t;
    sim1(i).x  = out.x;
    sim1(i).u1 = out.u1;
    sim1(i).u2 = out.u2;

    % Advance and check convergence
    L = Li;
    if Delta(i) < tol && Res(i) < tol
        fprintf('Converged at iteration %d.\n', i);
        break
    end
end

nIt   = numel(sim1);
J     = J(1:nIt);
Res   = Res(1:nIt);
Delta = Delta(1:nIt);
Iter  = (1:nIt)';

%% Table
T = table(Iter, J, Res, Delta, ...
    'VariableNames', {'Iter','J_i','Riccati_Residual','Rel_Delta'});
disp(T);
writetable(T, 'Lyapunov_convergence_table.csv');

%% Check: Simulink vs exact closed-loop response
fprintf('\nSimulink check (max|x_sim - x_exact| should be small):\n');
for i = 1:nIt
    Acl_i = A + B1*F1hist{i} + B2*F2hist{i};
    t  = sim1(i).t;
    xa = zeros(numel(t), n);
    for k = 1:numel(t)
        xa(k,:) = (expm(Acl_i*t(k))*x0)';
    end
    fprintf('Iter %d: peak|u1| = %s  peak|u2| = %s  max|x_sim - x_exact| = %.2e\n', i, ...
        mat2str(max(abs(sim1(i).u1)),3), mat2str(max(abs(sim1(i).u2)),3), ...
        max(abs(sim1(i).x(:) - xa(:))));
end

%% Iterations to plot
plot_iters = 1:min(5, nIt);
legs = arrayfun(@(k) sprintf('Iter %d', k), plot_iters, 'UniformOutput', false);

%% State with the largest change between first and last iterate
t_grid  = linspace(0, sim1(end).t(end), 500)';
x_first = interp1(sim1(1).t,   sim1(1).x,   t_grid, 'linear', 'extrap');
x_last  = interp1(sim1(end).t, sim1(end).x, t_grid, 'linear', 'extrap');
[~, worst_state] = max(max(abs(x_first - x_last), [], 1));

%% Figure 1: state variable
figure(1); clf; hold on; grid on; box on;
for k = plot_iters
    plot(sim1(k).t, sim1(k).x(:, worst_state), 'LineWidth', 1.6);
end
xlabel('Time (s)');
ylabel(sprintf('x_%d(t)', worst_state));
title(sprintf('Algorithm 6.4: State x_%d(t) Across Iterations', worst_state));
legend(legs, 'Location', 'best');

%% Figure 2: u1
figure(2); clf;
for ch = 1:2
    subplot(2,1,ch); hold on; grid on; box on;
    for k = plot_iters
        plot(sim1(k).t, sim1(k).u1(:, ch), 'LineWidth', 1.6);
    end
    ylabel(sprintf('u_{1,%d}(t)', ch));
    if ch == 1
        title('Algorithm 6.4: Control Input u_1(t) Across Iterations');
        legend(legs, 'Location', 'best');
    else
        xlabel('Time (s)');
    end
end

%% Figure 3: u2
figure(3); clf;
for ch = 1:3
    subplot(3,1,ch); hold on; grid on; box on;
    for k = plot_iters
        plot(sim1(k).t, sim1(k).u2(:, ch), 'LineWidth', 1.6);
    end
    ylabel(sprintf('u_{2,%d}(t)', ch));
    if ch == 1
        title('Algorithm 6.4: Control Input u_2(t) Across Iterations');
        legend(legs, 'Location', 'best');
    elseif ch == 3
        xlabel('Time (s)');
    end
end
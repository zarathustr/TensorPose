function plot_tensor_tt_dpgo_dataset_compare(outputPrefix)
if nargin < 1
    outputPrefix = '../build/tensor_tt_example';
end
summaryFile = [outputPrefix '_summary.csv'];
baselineFile = [outputPrefix '_baseline_trajectory.csv'];
tensorFile = [outputPrefix '_tensor_tt_trajectory.csv'];

S = readtable(summaryFile);
Tb = readtable(baselineFile);
Tt = readtable(tensorFile);

FontSizeAxis = 18;
FontSizeLegend = 18;

figure('Color','w');
subplot(1,3,1);
bar(categorical(S.solver), S.runtime_ms);
ylabel('Runtime (ms)', 'Interpreter','latex', 'FontSize', FontSizeAxis);
set(gca,'FontSize',FontSizeAxis);
grid on;
subplot(1,3,2);
bar(categorical(S.solver), S.objective);
ylabel('Objective', 'Interpreter','latex', 'FontSize', FontSizeAxis);
set(gca,'FontSize',FontSizeAxis);
grid on;
subplot(1,3,3);
bar(categorical(S.solver), [S.mean_step_translation S.mean_step_rotation_deg]);
legend({'Mean step translation','Mean step rotation (deg)'}, 'Interpreter','latex', 'FontSize', FontSizeLegend, 'Location','northoutside');
set(gca,'FontSize',FontSizeAxis);
grid on;

is3D = any(strcmp('t2', Tb.Properties.VariableNames));
figure('Color','w'); hold on; grid on; axis equal;
if is3D
    plot3(Tb.t0, Tb.t1, Tb.t2, '-o', 'LineWidth', 1.5, 'DisplayName', 'DPGO Original');
    plot3(Tt.t0, Tt.t1, Tt.t2, '-s', 'LineWidth', 1.5, 'DisplayName', 'Tensor-TT');
    for i = 1:max(1, floor(height(Tb)/10)):height(Tb)
        text(Tb.t0(i), Tb.t1(i), Tb.t2(i), sprintf('%d', Tb.index(i)), 'Interpreter','latex', 'FontSize', 14);
    end
    xlabel('$x$', 'Interpreter','latex', 'FontSize', FontSizeAxis);
    ylabel('$y$', 'Interpreter','latex', 'FontSize', FontSizeAxis);
    zlabel('$z$', 'Interpreter','latex', 'FontSize', FontSizeAxis);
else
    plot(Tb.t0, Tb.t1, '-o', 'LineWidth', 1.5, 'DisplayName', 'DPGO Original');
    plot(Tt.t0, Tt.t1, '-s', 'LineWidth', 1.5, 'DisplayName', 'Tensor-TT');
    for i = 1:max(1, floor(height(Tb)/10)):height(Tb)
        text(Tb.t0(i), Tb.t1(i), sprintf('%d', Tb.index(i)), 'Interpreter','latex', 'FontSize', 14);
    end
    xlabel('$x$', 'Interpreter','latex', 'FontSize', FontSizeAxis);
    ylabel('$y$', 'Interpreter','latex', 'FontSize', FontSizeAxis);
end
legend('Interpreter','latex', 'FontSize', FontSizeLegend, 'Location','best');
title('Trajectory comparison', 'Interpreter','latex', 'FontSize', FontSizeAxis);
set(gca,'FontSize',FontSizeAxis);
end

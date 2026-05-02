function plot_tensor_tt_colmap_compare(comparison_dir)
% Plot summary statistics and trajectories for COLMAP original vs Tensor-TT.
% Usage:
%   plot_tensor_tt_colmap_compare('/path/to/tensor_tt_compare')

if nargin < 1 || strlength(string(comparison_dir)) == 0
    comparison_dir = fullfile(pwd, 'tensor_tt_compare');
end
comparison_dir = char(comparison_dir);
summary_csv = fullfile(comparison_dir, 'tensor_tt_compare_summary.csv');
if ~isfile(summary_csv)
    error('Summary CSV not found: %s', summary_csv);
end

T = readtable(summary_csv, 'TextType', 'string');
if isempty(T)
    error('Summary CSV is empty: %s', summary_csv);
end

FontSizeAxis = 18;
FontSizeLegend = 18;
LineWidth = 2.0;
MarkerSize = 8;

methods = T.method;
x = 1:height(T);

%% Figure 1: sparse reconstruction statistics
fig1 = figure('Color', 'w');
tl = tiledlayout(2,2, 'Padding', 'compact', 'TileSpacing', 'compact');

nexttile; 
bar(x, T.num_reg_images, 0.6);
set(gca, 'XTick', x, 'XTickLabel', cellstr(methods), 'FontSize', FontSizeAxis);
ylabel('Registered Images', 'Interpreter', 'latex', 'FontSize', FontSizeAxis);
title('Sparse Coverage', 'Interpreter', 'latex', 'FontSize', FontSizeAxis);
grid on; box on;

nexttile;
bar(x, T.num_points3D, 0.6);
set(gca, 'XTick', x, 'XTickLabel', cellstr(methods), 'FontSize', FontSizeAxis);
ylabel('3D Points', 'Interpreter', 'latex', 'FontSize', FontSizeAxis);
title('Sparse Density', 'Interpreter', 'latex', 'FontSize', FontSizeAxis);
grid on; box on;

nexttile;
bar(x, T.mean_reprojection_error, 0.6);
set(gca, 'XTick', x, 'XTickLabel', cellstr(methods), 'FontSize', FontSizeAxis);
ylabel('Mean Reprojection Error (px)', 'Interpreter', 'latex', 'FontSize', FontSizeAxis);
title('Geometric Accuracy', 'Interpreter', 'latex', 'FontSize', FontSizeAxis);
grid on; box on;

nexttile;
bar(x, T.mean_track_length, 0.6);
set(gca, 'XTick', x, 'XTickLabel', cellstr(methods), 'FontSize', FontSizeAxis);
ylabel('Mean Track Length', 'Interpreter', 'latex', 'FontSize', FontSizeAxis);
title('Track Consistency', 'Interpreter', 'latex', 'FontSize', FontSizeAxis);
grid on; box on;

title(tl, 'COLMAP Original vs Tensor-TT Summary', 'Interpreter', 'latex', 'FontSize', FontSizeAxis);
saveas(fig1, fullfile(comparison_dir, 'tensor_tt_compare_summary.png'));

%% Figure 2: runtime statistics
fig2 = figure('Color', 'w');
bars = [T.preprocessing_runtime_sec, T.method_runtime_sec, T.total_runtime_sec];
bar(x, bars, 'grouped');
set(gca, 'XTick', x, 'XTickLabel', cellstr(methods), 'FontSize', FontSizeAxis);
ylabel('Runtime (s)', 'Interpreter', 'latex', 'FontSize', FontSizeAxis);
title('Runtime Comparison', 'Interpreter', 'latex', 'FontSize', FontSizeAxis);
legend({'Shared preprocessing', 'Method-specific', 'Total'}, 'Interpreter', 'latex', 'FontSize', FontSizeLegend, 'Location', 'northwest');
grid on; box on;
saveas(fig2, fullfile(comparison_dir, 'tensor_tt_compare_runtime.png'));

%% Figure 3: 3-D trajectory overlay with annotations
fig3 = figure('Color', 'w'); hold on; grid on; box on; axis equal;
legend_handles = gobjects(height(T),1);
for i = 1:height(T)
    traj_csv = char(T.trajectory_csv_path(i));
    if ~isfile(traj_csv)
        warning('Trajectory CSV not found: %s', traj_csv);
        continue;
    end
    Ti = readtable(traj_csv, 'TextType', 'string');
    if isempty(Ti)
        continue;
    end
    legend_handles(i) = plot3(Ti.cx, Ti.cy, Ti.cz, '-', 'LineWidth', LineWidth);
    scatter3(Ti.cx, Ti.cy, Ti.cz, MarkerSize, 'filled');
    step = max(1, floor(height(Ti) / 10));
    for k = 1:step:height(Ti)
        text(Ti.cx(k), Ti.cy(k), Ti.cz(k), sprintf('%d', Ti.image_id(k)), ...
            'Interpreter', 'latex', 'FontSize', FontSizeAxis);
    end
end
xlabel('$x$', 'Interpreter', 'latex', 'FontSize', FontSizeAxis);
ylabel('$y$', 'Interpreter', 'latex', 'FontSize', FontSizeAxis);
zlabel('$z$', 'Interpreter', 'latex', 'FontSize', FontSizeAxis);
title('Camera Trajectory Overlay', 'Interpreter', 'latex', 'FontSize', FontSizeAxis);
legend(legend_handles, cellstr(methods), 'Interpreter', 'latex', 'FontSize', FontSizeLegend, 'Location', 'best');
view(3);
saveas(fig3, fullfile(comparison_dir, 'tensor_tt_compare_trajectory.png'));

%% Figure 4: runtime-accuracy tradeoff
fig4 = figure('Color', 'w'); hold on; grid on; box on;
scatter(T.total_runtime_sec, T.mean_reprojection_error, 80, 'filled');
for i = 1:height(T)
    text(T.total_runtime_sec(i), T.mean_reprojection_error(i), ['  ' char(methods(i))], ...
        'Interpreter', 'latex', 'FontSize', FontSizeAxis);
end
xlabel('Total Runtime (s)', 'Interpreter', 'latex', 'FontSize', FontSizeAxis);
ylabel('Mean Reprojection Error (px)', 'Interpreter', 'latex', 'FontSize', FontSizeAxis);
title('Runtime-Accuracy Tradeoff', 'Interpreter', 'latex', 'FontSize', FontSizeAxis);
saveas(fig4, fullfile(comparison_dir, 'tensor_tt_compare_tradeoff.png'));

%% Relative gain table
if height(T) >= 2
    base_idx = find(T.tensor_tt_enabled == 0, 1, 'first');
    tt_idx = find(T.tensor_tt_enabled == 1, 1, 'first');
    if ~isempty(base_idx) && ~isempty(tt_idx)
        metric = ["num_reg_images"; "num_points3D"; "num_observations"; ...
                  "mean_track_length"; "mean_reprojection_error"; "total_runtime_sec"];
        base_vals = [T.num_reg_images(base_idx); T.num_points3D(base_idx); T.num_observations(base_idx); ...
                     T.mean_track_length(base_idx); T.mean_reprojection_error(base_idx); T.total_runtime_sec(base_idx)];
        tt_vals = [T.num_reg_images(tt_idx); T.num_points3D(tt_idx); T.num_observations(tt_idx); ...
                   T.mean_track_length(tt_idx); T.mean_reprojection_error(tt_idx); T.total_runtime_sec(tt_idx)];
        rel_gain_percent = 100.0 * (tt_vals - base_vals) ./ max(abs(base_vals), eps);
        S = table(metric, base_vals, tt_vals, rel_gain_percent, ...
            'VariableNames', {'metric', 'original', 'tensor_tt', 'relative_gain_percent'});
        writetable(S, fullfile(comparison_dir, 'tensor_tt_compare_relative_gain.csv'));
    end
end

end

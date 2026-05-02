function compare_vins_tensor_tt_pose_graph(csv_baseline, csv_tensor_tt, gt_csv)
if nargin < 2
    error('Usage: compare_vins_tensor_tt_pose_graph(csv_baseline, csv_tensor_tt, gt_csv_optional)');
end
if nargin < 3
    gt_csv = '';
end

B = readmatrix(csv_baseline);
T = readmatrix(csv_tensor_tt);

figure('Color','w'); hold on; grid on; axis equal;
plot3(B(:,2), B(:,3), B(:,4), 'LineWidth', 2);
plot3(T(:,2), T(:,3), T(:,4), 'LineWidth', 2);
if ~isempty(gt_csv) && isfile(gt_csv)
    G = readmatrix(gt_csv);
    plot3(G(:,2), G(:,3), G(:,4), '--', 'LineWidth', 2);
    legend({'Conventional','Tensor-TT','Ground Truth'}, 'Interpreter','latex','FontSize',18);
else
    legend({'Conventional','Tensor-TT'}, 'Interpreter','latex','FontSize',18);
end
xlabel('$x$ [m]','Interpreter','latex','FontSize',18);
ylabel('$y$ [m]','Interpreter','latex','FontSize',18);
zlabel('$z$ [m]','Interpreter','latex','FontSize',18);
title('VINS-Mono pose graph comparison','Interpreter','latex','FontSize',18);

idx = round(linspace(1, size(T,1), min(20,size(T,1))));
for k = idx
    text(T(k,2), T(k,3), T(k,4), sprintf('%d', k), 'Interpreter','latex','FontSize',12);
end

if ~isempty(gt_csv) && isfile(gt_csv)
    n = min([size(B,1), size(T,1), size(G,1)]);
    eB = sqrt(sum((B(1:n,2:4) - G(1:n,2:4)).^2, 2));
    eT = sqrt(sum((T(1:n,2:4) - G(1:n,2:4)).^2, 2));
    figure('Color','w'); hold on; grid on;
    plot(eB, 'LineWidth', 2);
    plot(eT, 'LineWidth', 2);
    xlabel('Frame Index','Interpreter','latex','FontSize',18);
    ylabel('Position Error [m]','Interpreter','latex','FontSize',18);
    legend({'Conventional','Tensor-TT'}, 'Interpreter','latex','FontSize',18);
    title('Position error along trajectory','Interpreter','latex','FontSize',18);
end
end

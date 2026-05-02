function plot_tensor_tt_dpgo_noise_sweep(csvFile)
if nargin < 1
    csvFile = '../build/tensor_tt_dpgo_noise_sweep.csv';
end

T = readtable(csvFile);
T.scenario = string(T.scenario);
T.solver = string(T.solver);

scenarios = unique(T.scenario, 'stable');
solvers = unique(T.solver, 'stable');
noiseLevels = unique(double(T.noise));
noiseLevels = sort(noiseLevels);
xBase = 1:numel(noiseLevels);

FontSizeAxis = 18;
FontSizeLegend = 18;
BoxLineWidth = 2.0;
boxWidth = 0.18;
LegendLoc = 'northwest';

baseColors = [0.0 0.4470 0.7410; 0.8500 0.3250 0.0980; 0.4940 0.1840 0.5560; 0.4660 0.6740 0.1880];
Snum = numel(solvers);
if Snum == 1
    offsets = 0;
else
    offsets = linspace(-0.28, 0.28, Snum);
end

metrics = { ...
    'mean_rot_err_deg', 'Mean Rotation Error (Unit: $^\circ$)'; ...
    'mean_trans_err',   'Mean Translation Error'; ...
    'runtime_ms',       'Runtime (Unit: ms)'; ...
    'objective',        'Objective Value'};

for sIdx = 1:numel(scenarios)
    Ts = T(T.scenario == scenarios(sIdx), :);
    for mIdx = 1:size(metrics,1)
        metricName = metrics{mIdx,1};
        metricLabel = metrics{mIdx,2};
        figure('Color','w'); hold on; set(gca,'NextPlot','add');
        for i = 1:Snum
            solver = solvers(i);
            Tsi = Ts(Ts.solver == solver, :);
            if isempty(Tsi), continue; end
            color = baseColors(mod(i-1,size(baseColors,1))+1, :);
            noiseHere = unique(double(Tsi.noise));
            noiseHere = sort(noiseHere);
            [tf, idxPos] = ismember(noiseHere, noiseLevels);
            idxPos = idxPos(tf);
            pos = xBase(idxPos) + offsets(i);
            maxCount = 0;
            for k = 1:numel(noiseHere)
                idx = abs(double(Tsi.noise) - noiseHere(k)) < 1e-12;
                vals = Tsi.(metricName)(idx);
                maxCount = max(maxCount, numel(vals));
            end
            Xmat = NaN(maxCount, numel(noiseHere));
            for k = 1:numel(noiseHere)
                idx = abs(double(Tsi.noise) - noiseHere(k)) < 1e-12;
                vals = Tsi.(metricName)(idx);
                if ~isempty(vals)
                    Xmat(1:numel(vals), k) = vals(:);
                end
            end
            h = boxplot(Xmat, 'positions', pos, 'colors', color, ...
                'symbol', '', 'widths', boxWidth, 'plotstyle', 'traditional');
            try, set(h, 'LineWidth', BoxLineWidth); catch, end
            try, set(h(1:2,:), 'LineStyle', '--'); catch, end
            try, set(h(3:4,:), 'LineStyle', '--'); catch, end
        end
        hLeg = gobjects(Snum,1);
        for i = 1:Snum
            color = baseColors(mod(i-1,size(baseColors,1))+1, :);
            hLeg(i) = plot(NaN, NaN, 'Color', color, 'LineWidth', BoxLineWidth);
        end
        xlabel('Noise Levels', 'Interpreter','latex', 'FontSize', FontSizeAxis);
        ylabel(metricLabel, 'Interpreter','latex', 'FontSize', FontSizeAxis);
        title(sprintf('%s', scenarios(sIdx)), 'Interpreter','latex', 'FontSize', FontSizeAxis);
        grid on; grid minor;
        set(gca, 'XTick', xBase, 'XTickLabel', arrayfun(@(x) sprintf('%.4g', x), noiseLevels, 'UniformOutput', false), ...
            'FontSize', FontSizeAxis);
        xlim([0.5, numel(noiseLevels)+0.5]);
        legend(hLeg, cellstr(solvers), 'Interpreter','latex', 'FontSize', FontSizeLegend, 'Location', LegendLoc);
    end

    figure('Color','w'); hold on; grid on; grid minor;
    for i = 1:Snum
        solver = solvers(i);
        Tsi = Ts(Ts.solver == solver, :);
        means = zeros(size(noiseLevels));
        for k = 1:numel(noiseLevels)
            idx = abs(double(Tsi.noise) - noiseLevels(k)) < 1e-12;
            vals = Tsi.mean_rot_err_deg(idx);
            means(k) = mean(vals);
        end
        color = baseColors(mod(i-1,size(baseColors,1))+1, :);
        plot(noiseLevels, means, '-o', 'LineWidth', 2.0, 'Color', color, 'DisplayName', char(solver));
    end
    xlabel('Noise Levels', 'Interpreter','latex', 'FontSize', FontSizeAxis);
    ylabel('Mean Rotation Error (Unit: $^\circ$)', 'Interpreter','latex', 'FontSize', FontSizeAxis);
    title(sprintf('%s mean trend', scenarios(sIdx)), 'Interpreter','latex', 'FontSize', FontSizeAxis);
    legend('Interpreter','latex', 'FontSize', FontSizeLegend, 'Location', LegendLoc);
end
end

function plotmeshrd_sol(operatorName, operatorExperiment, testIds, stage)
%PLOTMESHRD_SOL Draw reaction-diffusion FEM solution and pointwise error slices.
%
%   Same arguments and MAT lookup as plotmeshrd. For every enabled method
%   with a saved final solution, two figures are written per slice:
%   the finite-element solution field u_h and the pointwise error
%   |u_h - u_ref| evaluated against the exact modal (sine-spectral)
%   reference reconstructed on the fly from the stored GRF coefficients.
%
% Usage:
%   plotmeshrd_sol('fno', 'rd_fixed10_b3000_mse', [12 65])
%   plotmeshrd_sol('fno', 'rd_fixed10_b3000_mse', 65, 'fixed_refine_10')
%
% Output (figures/pltfig/reaction_diffusion/sol_err/):
%   reaction_diffusion_<op>_<exp>_t<k>_i<id>_<z0|y05>_<tag>_sol.pdf/.png
%   reaction_diffusion_<op>_<exp>_t<k>_i<id>_<z0|y05>_<tag>_err.pdf/.png

    if nargin < 1 || isempty(operatorName)
        operatorName = 'fno';
    end
    if nargin < 2 || isempty(operatorExperiment)
        operatorExperiment = 'rd_fixed10_b3000_mse';
    end
    if nargin < 3 || isempty(testIds)
        testIds = 65;
    end
    if nargin < 4 || isempty(stage)
        stage = fullfile('base','fixed_refine_10');
    end
    outputExperiment = rd_output_experiment_name(operatorExperiment);

    root = fileparts(fileparts(fileparts(mfilename('fullpath'))));
    femRoot = fullfile(root, 'result', 'fem', 'reaction_diffusion_accu', ...
        operatorName, operatorExperiment);
    if exist(femRoot, 'dir') ~= 7
        error('plotmeshrd_sol:MissingResults', ...
            'FEM result folder not found:\n%s', femRoot);
    end

    [visualizationSamples,filePath] = ...
        rd_load_visualization_stage(femRoot,stage);

    figDir = fullfile(root, 'figures', 'pltfig', ...
        'reaction_diffusion', 'sol_err');
    if exist(figDir, 'dir') ~= 7
        mkdir(figDir);
    end

    sliceSpecs = { ...
        struct('tag', 'z0', 'dim', 3, 'val', 0.0, 'xl', 'x', 'yl', 'y'), ...
        struct('tag', 'y05', 'dim', 2, 'val', 0.5, 'xl', 'x', 'yl', 'z')};

    plotted = false;

    for k = testIds(:).'
        found = false;

        for v = 1:numel(visualizationSamples)
                Gc = visualizationSamples{v};

                if double(Gc.meta.testId(1)) ~= k
                    continue;
                end

                found = true;
                plotted = true;

                datasetIndex = double(Gc.meta.datasetIndex(1));
                refF = plotmeshrd_sol_reference(Gc);
                methods = plotmeshrd_sol_collect(Gc, operatorName, refF);

                if isempty(methods)
                    error('plotmeshrd_sol:NoMethods', ...
                        'No enabled method has saved solution data for test %d.', k);
                end

                referenceSlices = cell(size(sliceSpecs));
                if ~isempty(refF)
                    for s = 1:numel(sliceSpecs)
                        [~,~,referenceSlices{s}] = ...
                            plotmeshrd_sol_slice(refF,sliceSpecs{s});
                    end
                end

                for m = 1:numel(methods)
                    M = methods(m);

                    for s = 1:numel(sliceSpecs)
                        sp = sliceSpecs{s};

                        [g1, g2, uSlice] = plotmeshrd_sol_slice(M.F, sp);
                        base = sprintf( ...
                            'reaction_diffusion_%s_%s_t%03d_i%04d_%s_%s_sol', ...
                            operatorName, ...
                            strrep(outputExperiment, '_mse', ''), ...
                            k, datasetIndex, sp.tag, M.tag);

                        plotmeshrd_sol_panel(figDir, base, g1, g2, uSlice, ...
                            sp.xl, sp.yl);

                        if M.hasErr
                            err = abs(uSlice - referenceSlices{s});
                            baseErr = strrep(base, '_sol', '_err');
                            plotmeshrd_sol_panel(figDir, baseErr, ...
                                g1, g2, err, sp.xl, sp.yl);
                        end
                    end
                end
                fprintf('[plotmeshrd_sol] test %d drawn from %s\n', k, filePath);
        end

        if ~found
            warning('plotmeshrd_sol:MissingSample', ...
                'Test %d not found in any visualization file.', k);
        end
    end

    if ~plotted
        error('plotmeshrd_sol:NothingPlotted', ...
            'No requested test matched the visualization samples.');
    end
end


function refF = plotmeshrd_sol_reference(Gc)
%PLOTMESHRD_SOL_REFERENCE Build the exact modal (sine-spectral) reference
%from the stored GRF coefficients. Falls back to the target-seeded FEM
%solution only when the exact reconstruction is impossible.

    if isfield(Gc, 'input') && isfield(Gc.input, 'grf') && ...
            isfield(Gc.input, 'boundary') && isfield(Gc, 'meta')
        try
            refF = plotmeshrd_sol_exact_reference(Gc);
            return;
        catch
            warning('plotmeshrd_sol:ExactRefFailed', ...
                'Exact modal reference failed; falling back to target-seeded FEM.');
        end
    end
    if isfield(Gc, 'target')
        refF = plotmeshrd_sol_interpolant(Gc.target);
    else
        refF = [];
    end
end


function F = plotmeshrd_sol_exact_reference(Gc)
%PLOTMESHRD_SOL_EXACT_REFERENCE Reconstruct u_ref from the exact modal
%solution of -eps^2 Delta u + u = 0 with the stored GRF boundary data.

    inp = Gc.input;
    Nxy = 256;
    Nz = 161;
    zPower = 2;
    epsilon = double(Gc.meta.epsilon(1));

    gPer = render_grf_on_periodic_grid_2d(Nxy, inp.grf);
    gExt = zeros(Nxy + 1, Nxy + 1);
    gExt(1:Nxy, 1:Nxy) = gPer;
    gExt(Nxy + 1, 1:Nxy) = gPer(1, :);
    gExt(1:Nxy, Nxy + 1) = gPer(:, 1);
    gExt(Nxy + 1, Nxy + 1) = gPer(1, 1);

    x = (0:Nxy)' / Nxy;
    [X, Y] = ndgrid(x, x);
    W = 16 * X .* (1 - X) .* Y .* (1 - Y);
    gBoundary = double(inp.boundary.boundaryMultiplier(1)) * W .* gExt;
    GbcFun = griddedInterpolant({x, x}, gBoundary, 'linear', 'nearest');

    ref = solve_boundary_reference_sine_spectral( ...
        GbcFun, epsilon, Nxy, Nz, zPower);
    F = ref.F;
end


function g = render_grf_on_periodic_grid_2d(N, grf)
%RENDER_GRF_ON_PERIODIC_GRID_2D Same GRF rendering as the FEM reference.

    if N <= 2 * grf.K + 1
        error('Need N > 2*K+1. N=%d, K=%d.', N, grf.K);
    end
    modes = double(grf.modes);
    ip = mod(modes(:, 1), N) + 1;
    jp = mod(modes(:, 2), N) + 1;
    im = mod(-modes(:, 1), N) + 1;
    jm = mod(-modes(:, 2), N) + 1;
    idxPlus = sub2ind([N, N], ip, jp);
    idxMinus = sub2ind([N, N], im, jm);
    fftScale = N^2;
    coeffPlus = 0.5 * fftScale .* double(grf.spectralStd) .* ...
        (double(grf.xiCos) - 1i * double(grf.xiSin));
    Fhat = complex(zeros(N, N));
    Fhat(idxPlus) = coeffPlus;
    Fhat(idxMinus) = conj(coeffPlus);
    g = real(ifft2(Fhat));
end


function ref = solve_boundary_reference_sine_spectral( ...
    GbcFun, epsilon, Nxy, Nz, zPower)
%SOLVE_BOUNDARY_REFERENCE_SINE_SPECTRAL Exact modal reference.

    n = Nxy - 1;
    xInt = (1:n)' / Nxy;
    [X, Y] = ndgrid(xInt, xInt);
    gInterior = GbcFun(X, Y);
    gHat = dst2_type1(gInterior);
    bCoeff = (2 / Nxy)^2 * gHat;
    [m1, m2] = ndgrid(1:n, 1:n);
    mu = sqrt(epsilon^(-2) + pi^2 * (m1.^2 + m2.^2));
    t = linspace(0, 1, Nz)';
    z = t.^zPower;
    xFull = (0:Nxy)' / Nxy;
    uFull = zeros(Nxy + 1, Nxy + 1, Nz);
    for iz = 1:Nz
        zz = z(iz);
        if iz == 1
            uInterior = gInterior;
        elseif iz == Nz
            uInterior = zeros(n, n);
        else
            zFactor = exp(-mu * zz) .* ...
                (1 - exp(-2 * mu * (1 - zz))) ./ ...
                (1 - exp(-2 * mu));
            uInterior = dst2_type1(bCoeff .* zFactor);
        end
        uFull(2:Nxy, 2:Nxy, iz) = uInterior;
    end
    F = griddedInterpolant({xFull, xFull, z}, uFull, 'linear', 'nearest');
    ref = struct('Nxy', Nxy, 'Nz', Nz, 'x', xFull, 'z', z, 'F', F);
end


function Y = dst2_type1(X)
    Y = dst1_along_dimension(X, 1);
    Y = dst1_along_dimension(Y, 2);
end


function Y = dst1_along_dimension(X, dim)
    nd = ndims(X);
    perm = [dim, 1:dim - 1, dim + 1:nd];
    Xp = permute(X, perm);
    sz = size(Xp);
    n = sz(1);
    X2 = reshape(Xp, n, []);
    m = size(X2, 2);
    Z = zeros(2 * (n + 1), m, 'like', X2);
    Z(2:n + 1, :) = X2;
    Z(n + 3:end, :) = -flipud(X2);
    F = fft(Z, [], 1);
    Y2 = -imag(F(2:n + 1, :)) / 2;
    Yp = reshape(Y2, sz);
    Y = ipermute(Yp, perm);
end


function methods = plotmeshrd_sol_collect(Gc, operatorName, refF)
%PLOTMESHRD_SOL_COLLECT Collect enabled methods with a solution interpolant.

    methods = struct('label', {}, 'tag', {}, 'F', {}, 'hasErr', {});

    opLabel = plotmeshrd_sol_label(operatorName);

    fields = { ...
        'fno',             sprintf('%s predicted-score FEM', opLabel), 'op'; ...
        'target',          'Target-score FEM', 'tgt'; ...
        'standard',        'Standard AFEM', 'std'; ...
        'accuracyUniform', 'Accuracy-matched uniform', 'ua'; ...
        'fixedUniform',    'Fixed uniform', 'uf'};

    for i = 1:size(fields, 1)
        mf = fields{i, 1};

        if ~isfield(Gc, mf)
            continue;
        end

        F = plotmeshrd_sol_interpolant(Gc.(mf));
        if isempty(F)
            continue;
        end

        methods(end + 1) = struct( ... %#ok<AGROW>
            'label', fields{i, 2}, ...
            'tag', fields{i, 3}, ...
            'F', F, ...
            'hasErr', ~isempty(refF));
    end
end


function F = plotmeshrd_sol_interpolant(Sf)
%PLOTMESHRD_SOL_INTERPOLANT Build a u(x,y,z) interpolant for one method.
%Adaptive states store P/T/u; uniform states store a structured uGrid.

    if isfield(Sf, 'final') && isfield(Sf.final, 'P') && ...
            isfield(Sf.final, 'u')
        P = double(squeeze(Sf.final.P));
        u = double(Sf.final.u(:));

        if size(P, 1) ~= 3 && size(P, 2) == 3
            P = P.';
        end

        if size(P, 1) ~= 3 || numel(u) ~= size(P, 2)
            F = [];
            return;
        end

        F = scatteredInterpolant( ...
            P(1, :).', P(2, :).', P(3, :).', u, ...
            'linear', 'none');

    elseif isfield(Sf, 'uGrid')
        n = double(Sf.cellsPerDirection(1));
        uGrid = double(Sf.uGrid);

        if numel(uGrid) ~= (n + 1)^3
            F = [];
            return;
        end

        g = linspace(0, 1, n + 1);
        F = griddedInterpolant( ...
            {g, g, g}, reshape(uGrid, n + 1, n + 1, n + 1), ...
            'linear', 'nearest');
    else
        F = [];
    end
end


function [g1, g2, uSlice] = plotmeshrd_sol_slice(F, sp)
%PLOTMESHRD_SOL_SLICE Evaluate u on a regular grid over one slice plane.

    nGrid = 201;
    v1 = linspace(0, 1, nGrid);
    v2 = linspace(0, 1, nGrid);
    [XX, YY] = ndgrid(v1, v2);

    if sp.dim == 3
        uSlice = F(XX, YY, zeros(size(XX)));
    else
        uSlice = F(XX, sp.val * ones(size(XX)), YY);
    end

    uSlice = double(uSlice).';
    g1 = v1;
    g2 = v2;
end


function plotmeshrd_sol_panel(figDir, base, g1, g2, field, xl, yl)
%PLOTMESHRD_SOL_PANEL Draw one slice field and export it.

    fig = figure('Color', 'w', 'Units', 'points', ...
        'Position', [1, 1, 514, 409], 'Visible', 'on');
    ax = axes(fig, 'Position', [0.08, 0.08, 0.80, 0.86]);

    imagesc(ax, g1, g2, field);
    axis(ax, 'xy');
    axis(ax, 'tight');
    box(ax, 'on');
    xlabel(ax, xl);
    ylabel(ax, yl);
    cb = colorbar(ax, 'Position', [0.90, 0.08, 0.03, 0.86]);
    colormap(ax, parula);

    plotmeshrd_sol_export(fig, fullfile(figDir, [base '.pdf']));
end


function plotmeshrd_sol_export(fig, outPdf)
%PLOTMESHRD_SOL_EXPORT Export the 514x409 figure as PDF and PNG.

    set(fig, ...
        'PaperUnits', 'points', ...
        'PaperSize', [514, 409], ...
        'PaperPosition', [0, 0, 514, 409]);

    exportgraphics(fig, outPdf, 'ContentType', 'image', 'Resolution', 150);

    outPng = strrep(outPdf, '.pdf', '.png');
    try
        print(fig, outPng, '-dpng', '-r300');
    catch
        exportgraphics(fig, outPng, 'Resolution', 300);
    end

    close(fig);
end


function label = plotmeshrd_sol_label(operatorName)
%PLOTMESHRD_SOL_LABEL Convert operator identifier to display label.

    switch lower(operatorName)
        case 'fno'
            label = 'FNO';
        case 'cno'
            label = 'CNO';
        case 'deeponet'
            label = 'DeepONet';
        case 'pod_deeponet'
            label = 'POD-DeepONet';
        case 'transolver'
            label = 'Transolver';
        otherwise
            label = upper(operatorName);
    end
end

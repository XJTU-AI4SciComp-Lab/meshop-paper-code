function pltopera_rd3d_nocb(operatorName, operatorExperiment, testIds)
%PLTOPERA_RD3D 3-D colored score surfaces for reaction-diffusion.
%
% Same inputs as pltopera_rd, but renders the z=0 boundary plane and the
% y=0.5 interior cut as two colored 3-D surfaces inside the unit cube,
% using the same parula colormap as the 2-D heatmaps.
%
% Usage:
%   pltopera_rd3d_nocb('fno','rd_fixed10_b3000_mse')
%   pltopera_rd3d_nocb('fno','rd_fixed10_b3000_mse',[12 65])
%
% Output (figures/paper_fig/reaction_diffusion/<op>_<exp>/test<k>_id<id>/):
%   reaction_diffusion_<op>_<exp>_test<k>_id<id>_3d_nocb_target.pdf/.png
%   reaction_diffusion_<op>_<exp>_test<k>_id<id>_3d_nocb_predicted.pdf/.png

    if nargin < 1 || isempty(operatorName)
        operatorName = 'fno';
    end
    if nargin < 2 || isempty(operatorExperiment)
        operatorExperiment = 'rd_fixed10_b3000_mse';
    end
    if nargin < 3 || isempty(testIds)
        testIds = 1;
    end
    outputExperiment = rd_output_experiment_name(operatorExperiment);

    root = fileparts(fileparts(fileparts(mfilename('fullpath'))));
    predictionFile = fullfile(root,'result','operators', ...
        'reaction_diffusion',operatorName,operatorExperiment, ...
        'predictions.mat');
    if exist(predictionFile,'file') ~= 2
        error('pltopera_rd3d:MissingPredictions', ...
            'Predictions file not found:\n%s',predictionFile);
    end

    % This predictions file is MATLAB v5 rather than v7.3, so true indexed
    % disk reads are unavailable. Load only the variables used here and
    % postpone conversion to double until each requested sample is drawn;
    % this avoids two full double-precision copies of the 4-D volumes.
    fileInfo = whos('-file',predictionFile);
    fileVariables = {fileInfo.name};
    requiredVariables = { ...
        'pred_score','target_score_test','query_x','query_y','query_z'};
    missingVariables = setdiff(requiredVariables,fileVariables);
    if ~isempty(missingVariables)
        error('pltopera_rd3d_nocb:MissingFields', ...
            'Missing required variables in predictions.mat: %s', ...
            strjoin(missingVariables,', '));
    end
    optionalVariables = intersect( ...
        {'source_attempt_id_test','original_indices','max_score'}, ...
        fileVariables,'stable');
    S = load(predictionFile,requiredVariables{:},optionalVariables{:});
    if ~isfield(S,'pred_score') || ~isfield(S,'target_score_test')
        error('pltopera_rd3d_nocb:MissingFields', ...
            'predictions.mat must contain pred_score and target_score_test.');
    end
    predSize = size(S.pred_score);
    targetSize = size(S.target_score_test);
    if numel(predSize) ~= 4 || numel(targetSize) ~= 4
        error('pltopera_rd3d_nocb:BadRank', ...
            'Expected 4-D score arrays (nx-by-ny-by-nz-by-nTest).');
    end
    nTest = predSize(4);
    if targetSize(4) ~= nTest || any(targetSize(1:3) ~= predSize(1:3))
        error('pltopera_rd3d_nocb:SizeMismatch', ...
            'pred_score and target_score_test have different sample counts.');
    end

    queryX = double(S.query_x(:));
    queryY = double(S.query_y(:));
    queryZ = double(S.query_z(:));
    [~,iy] = min(abs(queryY - 0.5));
    iz0 = 1;

    if isfield(S,'source_attempt_id_test')
        sampleIds = double(S.source_attempt_id_test(:));
    elseif isfield(S,'original_indices')
        sampleIds = double(S.original_indices(:));
    else
        sampleIds = (1:nTest).';
    end
    if isfield(S,'max_score')
        maxScore = double(S.max_score(1));
    else
        maxScore = max( ...
            double(max(S.target_score_test(:))), ...
            double(max(S.pred_score(:))));
    end

    methodLabel = pltopera_rd3d_label(operatorName);
    problemName = 'reaction_diffusion';

    testIds = double(testIds(:).');
    for k = testIds
        if k < 1 || k ~= round(k) || k > nTest
            error('pltopera_rd3d_nocb:BadTestId', ...
                'Test index %g is out of range [1,%d].',k,nTest);
        end
        sampleId = sampleIds(k);
        figDir = fullfile(root,'figures','paper_fig',problemName, ...
            sprintf('%s_%s',operatorName,outputExperiment), ...
            sprintf('test%03d_id%d',k,sampleId));
        if exist(figDir,'dir') ~= 7, mkdir(figDir); end

        targetVolume = double(S.target_score_test(:,:,:,k));
        predictedVolume = double(S.pred_score(:,:,:,k));

        pltopera_rd3d_one(figDir,problemName,operatorName, ...
            outputExperiment,k,sampleId,methodLabel, ...
            queryX,queryY,queryZ,iy,iz0, ...
            targetVolume,maxScore,'target');
        pltopera_rd3d_one(figDir,problemName,operatorName, ...
            outputExperiment,k,sampleId,methodLabel, ...
            queryX,queryY,queryZ,iy,iz0, ...
            predictedVolume,maxScore,'predicted');
    end
end

function pltopera_rd3d_one(figDir,problemName,operatorName, ...
        operatorExperiment,k,sampleId,methodLabel, ...
        queryX,queryY,queryZ,iy,iz0,vol,maxScore,kind)
    Fz0 = squeeze(vol(:,:,iz0));      % (nx,ny)
    Fy05 = squeeze(vol(:,iy,:));      % (nx,nz)

    fig = figure('Color','w','Units','points', ...
        'Position',[10 10 760 620],'Visible','on');
    ax = axes(fig,'Position',[0.04 0.04 0.86 0.88]);
    hold(ax,'on');

    surf(ax,queryX,queryY,zeros(size(Fz0.')),Fz0.', ...
        'EdgeColor','none','FaceAlpha',0.92);
    surf(ax,queryX, ...
        0.5*ones(numel(queryZ),numel(queryX)), ...
        repmat(queryZ(:),1,numel(queryX)),Fy05.', ...
        'EdgeColor','none','FaceAlpha',0.92);

    pltopera_rd3d_cube(ax);
    view(ax,3);
    axis(ax,'equal');
    axis(ax,'off');
    caxis(ax,[0,maxScore]);

    colormap(ax,parula);
    if isprop(ax,'Toolbar') && ~isempty(ax.Toolbar)
        ax.Toolbar.Visible = 'off';
    end

    outPdf = fullfile(figDir,sprintf( ...
        '%s_%s_%s_test%03d_id%d_3d_nocb_%s.pdf', ...
        problemName,operatorName,operatorExperiment,k,sampleId,kind));
    pltopera_rd3d_export(fig,outPdf);
    outPng = strrep(outPdf,'.pdf','.png');
    try
        print(fig,outPng,'-dpng','-r150');
    catch
        exportgraphics(fig,outPng,'Resolution',150);
    end
    close(fig);
    fprintf('Saved %s\n',outPdf);
end

function pltopera_rd3d_cube(ax)
    v = [0 0 0;1 0 0;1 1 0;0 1 0;0 0 1;1 0 1;1 1 1;0 1 1];
    e = [1 2;2 3;3 4;4 1;5 6;6 7;7 8;8 5;1 5;2 6;3 7;4 8];
    for k = 1:size(e,1)
        line(ax,v(e(k,:),1),v(e(k,:),2),v(e(k,:),3), ...
            'Color',[0.2 0.2 0.2],'LineWidth',0.8);
    end
end

function pltopera_rd3d_export(fig,outPdf)
    set(fig,'PaperUnits','points', ...
        'PaperSize',[760 620], ...
        'PaperPosition',[0 0 760 620]);
    exportgraphics(fig,outPdf,'ContentType','image','Resolution',150);
end

function label = pltopera_rd3d_label(operatorName)
    switch lower(operatorName)
        case 'fno', label = 'FNO';
        case 'cno', label = 'CNO';
        case 'deeponet', label = 'DeepONet';
        case 'pod_deeponet', label = 'POD-DeepONet';
        case 'transolver', label = 'Transolver';
        otherwise, label = upper(operatorName);
    end
end

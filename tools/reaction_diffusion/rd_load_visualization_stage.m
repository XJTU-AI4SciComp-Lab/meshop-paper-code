function [visualizationSamples,visFile] = ...
        rd_load_visualization_stage(femRoot,resultStage)
%RD_LOAD_VISUALIZATION_STAGE Load one explicitly selected RD result once.

if nargin < 2 || isempty(resultStage)
    resultStage = fullfile('base','fixed_refine_10');
end
resultStage = char(string(resultStage));

% Preserve short legacy stage arguments while preferring explicit paths.
hasSeparator = contains(resultStage,'/') || contains(resultStage,'\');
if ~hasSeparator
    if startsWith(resultStage,'corrections_')
        resultStage = fullfile('hybrid',resultStage);
    else
        resultStage = fullfile('base',resultStage);
    end
end

visRoot = fullfile(femRoot,resultStage);
visFiles = dir(fullfile(visRoot,'visualization_data_*.mat'));
if isempty(visFiles)
    error('rd_load_visualization_stage:NoVisualization', ...
        'No visualization_data_*.mat found under:\n%s',visRoot);
end

[~,order] = sort([visFiles.datenum],'descend');
visFiles = visFiles(order);
visFile = fullfile(visFiles(1).folder,visFiles(1).name);

tLoad = tic;
S = load(visFile,'visualizationSamples');
if ~isfield(S,'visualizationSamples')
    error('rd_load_visualization_stage:MissingField', ...
        'visualizationSamples not found in:\n%s',visFile);
end
visualizationSamples = S.visualizationSamples;
fprintf('[RD plot] loaded %s in %.3f s\n',visFile,toc(tLoad));
end

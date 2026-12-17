function outputs = run_reaction_diffusion_accu_fem()
%RUN_REACTION_DIFFUSION_ACCU_FEM Fixed-budget base/hybrid entry point.

cfg = reaction_diffusion_accu_fem_config();
thisDir = fileparts(mfilename('fullpath'));
root = fileparts(fileparts(fileparts(thisDir)));

setupFile = fullfile(root,'setup.m');
if exist(setupFile,'file')==2
    run(setupFile);
else
    addpath(genpath(fullfile(root,'src')));
end
addpath(fullfile(root,'src','fem'));

operatorDir = fullfile(root,'result','operators','reaction_diffusion', ...
    cfg.operatorName,cfg.operatorExperiment);

if isempty(cfg.predictionMat)
    candidates = { ...
        fullfile(operatorDir,'predictions.mat'), ...
        fullfile(operatorDir, ...
            'fno_reactiondiffusion_3d_score_test_predictions.mat')};
    cfg.predictionMat = first_existing_file(candidates);
else
    cfg.predictionMat = absolute_or_root_path(root,cfg.predictionMat);
end

if isempty(cfg.metricsJson)
    cfg.metricsJson = fullfile(operatorDir,'final_metrics.json');
else
    cfg.metricsJson = absolute_or_root_path(root,cfg.metricsJson);
end

if isempty(cfg.datasetMat)
    cfg.datasetMat = fullfile(root,'data','reaction_diffusion_accu', ...
        'reaction_diffusion_accu_fixed10_3100.mat');
else
    cfg.datasetMat = absolute_or_root_path(root,cfg.datasetMat);
end

validateattributes(cfg.fixedAFEMRefineCycles,{'numeric'}, ...
    {'scalar','real','finite','integer','>=',0});
validateattributes(cfg.hybridAFEMCycles,{'numeric'}, ...
    {'scalar','real','finite','integer','>=',0});
validateattributes(cfg.afemMaxCycles,{'numeric'}, ...
    {'scalar','real','finite','integer','>=',0});
if cfg.fixedAFEMRefineCycles > cfg.afemMaxCycles
    error(['fixedAFEMRefineCycles=%d exceeds afemMaxCycles=%d. ', ...
           'Increase afemMaxCycles or reduce the fixed budget.'], ...
        cfg.fixedAFEMRefineCycles,cfg.afemMaxCycles);
end
if ~cfg.runBase && ~cfg.runHybrid
    error('Enable cfg.runBase, cfg.runHybrid, or both.');
end

if isempty(cfg.outputTag)
    tag = sprintf('fixed_refine_%02d',cfg.fixedAFEMRefineCycles);
else
    tag = cfg.outputTag;
end

cfg.projectRoot = root;
cfg.exportedScoreMaxLevel = cfg.maxGeneration;
cfg.operatorMaxLevel = cfg.maxGeneration;
cfg.operatorRefinementMultiplier = cfg.scoreMultiplier;
cfg.operatorMaxRefineCalls = cfg.maxRefineCalls;
cfg.requireExportedThresholdMatch = true;

outputs = struct();

if cfg.runBase
    baseCfg = cfg;
    baseCfg.hybridAFEMCycles = 0;
    baseCfg.outDir = fullfile(root,'result','fem', ...
        'reaction_diffusion_accu',cfg.operatorName, ...
        cfg.operatorExperiment,'base',tag);
    baseCfg.figureDir = fullfile(root,'figures','fem', ...
        'reaction_diffusion_accu',cfg.operatorName, ...
        cfg.operatorExperiment,'base',tag);
    outputs.base = reaction_diffusion_accu_fem_comparison(baseCfg);
end

if cfg.runHybrid
    hybridCfg = cfg;
    hybridTag = sprintf('corrections_%02d_%s', ...
        cfg.hybridAFEMCycles,tag);
    hybridCfg.outDir = fullfile(root,'result','fem', ...
        'reaction_diffusion_accu',cfg.operatorName, ...
        cfg.operatorExperiment,'hybrid',hybridTag);
    hybridCfg.figureDir = fullfile(root,'figures','fem', ...
        'reaction_diffusion_accu',cfg.operatorName, ...
        cfg.operatorExperiment,'hybrid',hybridTag);
    outputs.hybrid = reaction_diffusion_accu_fem_comparison(hybridCfg);
end
end


function pathOut = first_existing_file(candidates)
for k = 1:numel(candidates)
    if exist(candidates{k},'file')==2
        pathOut = candidates{k};
        return;
    end
end
error(['No prediction MAT was found. Tried:\n  %s'], ...
    strjoin(candidates,sprintf('\n  ')));
end


function pathOut = absolute_or_root_path(root,pathIn)
pathIn = char(string(pathIn));
if is_absolute_path(pathIn)
    pathOut = pathIn;
else
    pathOut = fullfile(root,pathIn);
end
end


function tf = is_absolute_path(p)
if ispc
    tf = ~isempty(regexp(p,'^[A-Za-z]:[\\/]|^\\\\','once'));
else
    tf = startsWith(p,'/');
end
end

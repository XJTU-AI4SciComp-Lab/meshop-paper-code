function cfg = reaction_diffusion_accu_fem_config()
%REACTION_DIFFUSION_ACCU_FEM_CONFIG Edit, then run the FEM entry point.

% Trained operator output.
cfg.operatorName = 'fno';
cfg.operatorExperiment = 'rd_fixed10_b3000_mse';
cfg.predictionMat = ''; % empty -> resolved from result/operators/...
cfg.metricsJson = '';   % empty -> resolved beside predictions.mat

% Accuracy data set and test selection.
cfg.datasetMat = '';    % empty -> .../reaction_diffusion_accu_fixed10_3100.mat
cfg.numSamples = 100;
cfg.sampleIds = [];     % empty -> deterministic random subset
cfg.sampleSelectionSeed = 20260725;

% Method switches. The score data represent exactly ten residual-driven
% AFEM refinements; no method stops from an absolute residual tolerance.
cfg.runFNOSeededAFEM = true;
cfg.runTargetSeededAFEM = true;
cfg.runStandardAFEM = true;
cfg.runAccuracyMatchedAFEM = true;
cfg.runFixedRefinementAFEM = true;
cfg.runFixedUniform = true;

% As in Burgers, base performs no post-score correction and hybrid performs
% exactly cfg.hybridAFEMCycles residual-driven AFEM corrections.
cfg.runBase = true;
cfg.runHybrid = false;
cfg.hybridAFEMCycles = 2;

% Standard AFEM rows: a user-selectable fixed refinement count and optional
% accuracy match to the FNO base/hybrid relative-L2 error on the same sample.
% This comparison count is independent of the fixed-10 score-label range.
cfg.fixedAFEMRefineCycles = 10;

% Fixed-size uniform baseline. All test samples use the same grid.
% When fixedUniformCells is empty, the smallest structured grid with
% (n-1)^3 >= fixedUniformTargetDOF is used. 250000 -> n=64 -> 250047 DOF.
cfg.fixedUniformTargetDOF = 300000;%300000;2571353
cfg.fixedUniformCells = [];
cfg.newtonInitializationMode = 'coarse_interpolation'; % zero; initial_condition; coarse_interpolation
% Same PDE, GRF, AFEM and reference settings as the accuracy generator.
cfg.epsilon = 2.0e-2;
cfg.initialCells = 16;
cfg.theta = 0.80;
cfg.maxGeneration = 10;
cfg.generationThreshold = 0.50;
cfg.scoreMultiplier = 1.0;
cfg.afemMaxCycles = 30;
cfg.maxRefineCalls = 30;
cfg.maxFreeDOF = 50000000;
cfg.maxElementsCase = 350000000;

% Optional manual timing override. NaN reads final_metrics.json.
cfg.operatorInferenceTimePerSample = NaN;

% Output and diagnostics.
cfg.outputTag = '';
cfg.makePlots = true;
cfg.figureVisible = 'off';
cfg.figureResolution = 180;
cfg.saveSelectedMeshes = true;
end

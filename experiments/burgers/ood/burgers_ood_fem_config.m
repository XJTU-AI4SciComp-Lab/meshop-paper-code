function cfg = burgers_ood_fem_config()
%BURGERS_OOD_FEM_CONFIG Second-harmonic OOD FEM comparison.
%
% The FEM/Newton solver, AFEM estimator and Fourier reference reconstruct
% the OOD PDE inputs from their exact saved Fourier coefficients.

root = fileparts(fileparts(fileparts(fileparts(mfilename('fullpath')))));

cfg.operatorName = 'fno';%pod_deeponet,deeponet,fno,cno
cfg.operatorExperiment = 'b3000_mse';

% Optional full paths. Leave empty to use canonical project paths.
cfg.predictionMat = fullfile(root,'result','operators','burgers','fno', ...
    'b3000_mse','ood_second_harmonic','predictions.mat');
cfg.datasetMat = fullfile(root,'data','burgers_ood', ...
    'burgers_ood_second_harmonic_100.mat');
cfg.datasetCheckpointSamples = 100;
cfg.newtonInitializationMode = 'coarse_interpolation';

% Read the training-set size from the operator export metadata when empty.
cfg.trainSamples = 3000;
cfg.numSamples = 100;

% Optional test-sample selection. Leave empty to evaluate a deterministic
% random subset of cfg.numSamples tests; set e.g. [1 69] to evaluate only
% those tests. plotSampleIds controls which tests produce mesh/error/score
% figures (empty = first cfg.numPlotSamples successful cases).
cfg.sampleIds = 1:100;
cfg.plotSampleIds = [1 4 69];

% -------------------------------------------------------------------------
% METHOD SWITCHES
cfg.runFNOSeededAFEM = true;
cfg.runTargetSeededAFEM = false;

% Standard AFEM master switch and independent row switches.
cfg.runStandardAFEM = true;
cfg.runTimeMatchedAFEM = false;
cfg.runAccuracyMatchedAFEM = true;
cfg.runFixedRefinementAFEM = true;

cfg.runDOFMatchedUniform = false;
cfg.runFixedUniform = false;
cfg.fixedUniformFreeDOF = 650^2;%650^2;250^2

cfg.operatorInitialGrid = 32;
cfg.afemInitialGrid = 32;
cfg.operatorScoreSafetyBias = 0.0;

% Standard score-to-generation rule g(s)=floor(s+0.5).
cfg.generationThreshold = 0.50;
cfg.scoreMultiplier = 1;
cfg.maxGeneration = ceil(12*cfg.scoreMultiplier);
cfg.maxElementsCase = 3000000;
cfg.maxRefineCalls = 80;

% Exact PDE-input reconstruction.
cfg.useExactFourierInputs = true;
cfg.exactInputAbsTolerance = 5.0e-6;
cfg.exactInputRelTolerance = 5.0e-6;

% Standard AFEM controls.
cfg.fixedAFEMRefineCycles = 12;
cfg.afemMaxCycles = 40;

% runBase performs +0 AFEM; runHybrid performs +hybridAFEMCycles AFEM.
cfg.runBase = true;
cfg.runHybrid = false;
cfg.hybridAFEMCycles = 2;
cfg.outputTag = '';

cfg.numPlotSamples = 3;
cfg.makeMeshPlots = true;
cfg.makeScorePlots = true;
cfg.makePointwisePlots = true;
cfg.makeAFEMConvergencePlots = true;
cfg.saveSampleMeshes = true;
end

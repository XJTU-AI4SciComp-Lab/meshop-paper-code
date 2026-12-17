function generate_data()
%GENERATE_BURGERS_SINE_GRF_CONTINUOUS_SCORE_101X101_12REFINE_5100_SKIPNAN
%
% Generate coordinate-query refinement-score data for the periodic viscous
% Burgers equation
%
%   u_t + u*u_x - nu*u_xx = 0,       (x,t) in (-1,1)x(0,1],
%
% with periodic boundary conditions in x and random initial condition
%
%   u0(x) = -a*sin(pi*(x+b)) + g_64(x),
%
% where
%
%   a ~ U(0.5,1.5),     b ~ U(-0.85,0.85),
%
% and
%
%   g_64(x)
%   = sum_{k=1}^{64} sigma_k
%       [xi_k^c*cos(k*pi*x)+xi_k^s*sin(k*pi*x)],
%
%   sigma_k
%   = sqrt(625)/(((k*pi)^2+25)^(2.5/2)),
%
%   xi_k^c, xi_k^s iid ~ N(0,1).
%
% Thus g_64 is the 64-mode truncation of
%
%   g ~ N(0, 625*(-Delta+25*I)^(-2.5))
%
% on the mean-zero periodic function space.
%
% For every accepted initial condition:
%   1. Start from a 32x32 rectangular space-time mesh.
%   2. Split every rectangle into two triangles.
%   3. Perform 12 SOLVE-ESTIMATE-MARK-periodic-NVB cycles.
%   4. Solve once more on the final adaptive mesh.
%   5. Evaluate the final leaf-generation field on a common 101x101
%      coordinate-query grid:
%
%          target_score(x,t)
%          = min(log2(A0/area(K(x,t))),12).
%
% The 101x101 points are query coordinates, not a finite-element mesh.
% The periodic x-grid includes x=-1 and omits x=1; query_t includes t=0
% and t=1.
%
% The initial condition is stored exactly by its sampled random variables,
% rather than only by values on a spatial grid:
%
%   sine_amplitude : N x 1 double
%   sine_shift     : N x 1 double
%   grf_xi_cos     : 64 x N double
%   grf_xi_sin     : 64 x N double
%   ic_coefficients: 130 x N double, ordered as
%                    [a; b; xi_cos(1:64); xi_sin(1:64)]
%
% The fixed arrays grf_modes and grf_spectral_std are also saved, so every
% sampled initial condition can be reconstructed exactly at arbitrary x.
%
% Main MAT fields:
%   sine_amplitude  : N x 1 double
%   sine_shift      : N x 1 double
%   grf_xi_cos      : 64 x N double
%   grf_xi_sin      : 64 x N double
%   ic_coefficients : 130 x N double
%   grf_modes       : 64 x 1 double
%   grf_spectral_std: 64 x 1 double
%   query_x         : 101 x 1 single
%   query_t         : 101 x 1 single
%   query_points    : 10201 x 2 single, [x,t]
%   target_score    : 101 x 101 x N single, scores 0,...,12
%   solution_query  : 101 x 101 x N single, last finite iterate
%   info, refErrors, cfg, completedSamples
%
% Array convention:
%   target_score(ix,it,sample), with x as the first dimension and time as
%   the second dimension. query_points follows the same MATLAB
%   column-major flattening as target_score(:,:,sample)(:).
%
% Every 50 accepted samples, the last finite FEM iterate is compared with a
% high-resolution Fourier ETDRK4 numerical reference.
%
% Output file:
%   data/burgers/burgers_5100.mat
%
clear; clc; close all;

%% ======================= user parameters ================================
cfg.numSamples       = 5100;
cfg.seed             = 900;

% Continue drawing candidates until 5100 complete finite samples are saved.
% A finite but nonconverged Newton result is accepted. A candidate is
% rejected only when a complete finite target/solution cannot be produced.
cfg.maxAttempts      = 10*cfg.numSamples;
cfg.skipNonfiniteSamples = true;

% PDE/domain: copied from the right one-sample code.
cfg.nu               = 5.0e-3;
cfg.xmin             = -1.0;
cfg.xmax             =  1.0;
cfg.tmin             =  0.0;
cfg.tmax             =  1.0;

% Random shifted sine plus periodic Gaussian random field:
%
%   u0(x) = -a*sin(pi*(x+b)) + g_64(x).
cfg.icType = 'random_shifted_sine_plus_periodic_grf';
cfg.backboneAmplitudeMin = 0.5;
cfg.backboneAmplitudeMax = 1.5;
cfg.backboneShiftMin = -0.85;
cfg.backboneShiftMax =  0.85;
% Compatibility aliases saved in cfg.
cfg.sineAmplitudeRange = [cfg.backboneAmplitudeMin,cfg.backboneAmplitudeMax];
cfg.sineShiftRange = [cfg.backboneShiftMin,cfg.backboneShiftMax];

% Gaussian perturbation:
%
%   g ~ N(0,gamma*(-Delta+shift*I)^(-power)),
%
% truncated to modes k=1,...,64.
cfg.grfModes = 64;
cfg.grfGamma = 625.0;
cfg.grfShift = 25.0;
cfg.grfPower = 2.5;

% Independent, time-independent Gaussian forcing
% f ~ N(0,800*P_64*(-Delta+25I)^(-3)*P_64).
cfg.forcingModes = 64;
cfg.forcingGamma = 800.0;
cfg.forcingShift = 25.0;
cfg.forcingPower = 3.0;

% Used only for diagnostics and optional preview figures. These sampled
% values are not the authoritative representation saved in the dataset.
cfg.NxDiagnostic = 512;

% Initial AFEM mesh and periodic NVB.
cfg.nMacro           = 32;
cfg.refineCycles     = 12;
cfg.theta            = 0.80;
cfg.includeInitialDataTerm = true;
cfg.estimatorVersion = 'residual_jump_plus_initial_data_v1';
cfg.refinementBackend = 'selfcontained_periodic_nvb';
cfg.nvbMaxCompletionSteps = 500;
cfg.periodicCompletionMax = 200;
cfg.minAllowedAngleDeg = 4.0;
cfg.runNVBUnitTest   = true;
cfg.maxElementsCase  = 3000000;

% Uniform coordinate-query grid.
% Because x is periodic, query_x contains 101 distinct periodic points:
% x=-1 is included and x=1 is omitted because they are the same location.
% query_t contains both t=0 and t=1.
cfg.queryNx          = 101;
cfg.queryNt          = 101;
cfg.maxTargetGeneration = 12;
cfg.queryUseConservativeEdgeValue = true;
cfg.queryPerturbationFraction = 1.0e-6;

% Kept for compatibility with a few unused legacy helper functions below.
cfg.maxLabel         = cfg.maxTargetGeneration+1;
cfg.labelGrid        = cfg.nMacro;
cfg.trianglesPerRectangle = 2;

% Damped Newton: copied from the right one-sample code.
cfg.newtonMaxIt      = 40;
cfg.newtonTol        = 1e-6;
cfg.newtonRelTol     = 1e-6;
cfg.newtonLineSearch = true;
cfg.newtonLineSearchMax = 16;
cfg.newtonRegularizationTrials = 5;
cfg.newtonRegularizationBase = 1e-12;
cfg.newtonMaxUpdateFactor = 2.0;
cfg.newtonVerbose    = false;

% Warning thresholds only; no sampled initial condition is rejected.
cfg.maxAbsUWarn          = 20.0;
cfg.maxRelResidualWarn   = 1e-4;
cfg.maxEtaGrowthWarn     = 30.0;

% Periodic Fourier ETDRK4 reference: copied from the right code.
cfg.referenceEvery       = 50;
cfg.NxRefSpectral        = 512;
cfg.NtRefSpectral        = 201;
cfg.refDt                = 2.5e-4;
cfg.dealiasFraction      = 2/3;
cfg.compareGridX         = 401;
cfg.compareGridT         = 241;
cfg.finalLinePoints      = 2001;

% Output. Resolve paths from this file, independent of the current folder.
projectRoot = fileparts(fileparts(fileparts(fileparts(mfilename('fullpath')))));
cfg.outDir = fullfile(projectRoot,'data','burgers');
cfg.outMat = fullfile(cfg.outDir,'burgers_5100.mat');
% Exact cumulative checkpoint sizes requested by the experiment.
cfg.checkpointSamples = [1100,2100,3100,4100,5100];
cfg.resumeFromLatestCheckpoint = true;
cfg.rejectionLogFile = fullfile(cfg.outDir, ...
    'rejected_nan_inf_candidates.mat');
cfg.saveFinalMeshes  = false;
cfg.makePreview      = false;
cfg.previewEvery     = 100;
cfg.figureVisible    = 'off';

% Deterministic sample-level parallelism.  All random coefficients are
% drawn on the client in candidate order; workers never call RAND/RANDN.
cfg.useParallel = true;
cfg.parallelWorkers = 4;
% Keep one in-flight result per worker because each result temporarily owns
% a variable-size final mesh needed by the 50-sample reference audit.
cfg.parallelBatchSize = 4;

% Opt-in CI/developer smoke mode; production defaults above are unchanged.
cfg.smokeTest = strcmp(getenv('NOEM_SMOKE_TEST'),'1');
if cfg.smokeTest
    cfg.numSamples = 2;
    cfg.maxAttempts = 6;
    cfg.nMacro = 4;
    cfg.refineCycles = 2;
    cfg.maxTargetGeneration = cfg.refineCycles;
    cfg.maxLabel = cfg.maxTargetGeneration+1;
    cfg.queryNx = 21;
    cfg.queryNt = 21;
    cfg.parallelWorkers = 2;
    cfg.parallelBatchSize = 2;
    cfg.referenceEvery = 1;
    cfg.NxRefSpectral = 64;
    cfg.NtRefSpectral = 41;
    cfg.compareGridX = 81;
    cfg.compareGridT = 41;
    cfg.finalLinePoints = 201;
    cfg.checkpointSamples = 2;
    cfg.resumeFromLatestCheckpoint = false;
    cfg.outDir = fullfile(projectRoot,'data','burgers','smoke');
    cfg.outMat = fullfile(cfg.outDir,'burgers_2.mat');
    cfg.rejectionLogFile = fullfile( ...
        cfg.outDir,'rejected_nan_inf_candidates.mat');
end
if strcmp(getenv('NOEM_FORCE_SERIAL'),'1')
    cfg.useParallel = false;
    if cfg.smokeTest
        cfg.outDir = fullfile(projectRoot,'data','burgers','smoke_serial');
        cfg.outMat = fullfile(cfg.outDir,'burgers_2.mat');
        cfg.rejectionLogFile = fullfile( ...
            cfg.outDir,'rejected_nan_inf_candidates.mat');
    end
end

if cfg.queryNx<2 || cfg.queryNt<2
    error('cfg.queryNx and cfg.queryNt must both be at least 2.');
end
if cfg.maxTargetGeneration<0 || ...
        abs(cfg.maxTargetGeneration-round(cfg.maxTargetGeneration))>0
    error('cfg.maxTargetGeneration must be a nonnegative integer.');
end
if mod(cfg.NxRefSpectral,2)~=0
    error('cfg.NxRefSpectral must be even.');
end
if ~exist(cfg.outDir,'dir')
    mkdir(cfg.outDir);
end

if cfg.runNVBUnitTest
    run_nvb_self_test(cfg);
end

rng(cfg.seed);

fprintf('============================================================\n');
fprintf('Generate Burgers continuous refinement-score data\n');
fprintf('============================================================\n');
fprintf('numSamples      = %d fixed sample slots\n',cfg.numSamples);
fprintf('nu              = %.8e\n',cfg.nu);
fprintf('IC              = -a*sin(pi*(x+b)) + g_64(x)\n');
fprintf('a range         = [%.3f, %.3f]\n',cfg.sineAmplitudeRange);
fprintf('b range         = [%.3f, %.3f]\n',cfg.sineShiftRange);
fprintf('GRF modes       = 1,...,%d\n',cfg.grfModes);
fprintf('GRF covariance  = %.0f*(-Delta + %.8f I)^(-%d)\n', ...
    cfg.grfGamma,cfg.grfShift,cfg.grfPower);
fprintf('domain          = [%.1f, %.1f] x [%.1f, %.1f]\n', ...
    cfg.xmin,cfg.xmax,cfg.tmin,cfg.tmax);
fprintf('initial mesh    = %d x %d rectangles, triangles=%d\n', ...
    cfg.nMacro,cfg.nMacro,2*cfg.nMacro^2);
fprintf('query grid      = %d x %d uniform coordinates\n', ...
    cfg.queryNx,cfg.queryNt);
fprintf('target score    = log2(A0/A_K), clipped to 0,...,%d\n', ...
    cfg.maxTargetGeneration);
fprintf('refineCycles    = %d, theta=%.3f, backend=%s\n', ...
    cfg.refineCycles,cfg.theta,cfg.refinementBackend);
fprintf('Newton          = maxIt %d, tol %.1e, relTol %.1e, LS %d\n', ...
    cfg.newtonMaxIt,cfg.newtonTol,cfg.newtonRelTol, ...
    cfg.newtonLineSearchMax);
fprintf('Fourier ref     = Nx %d, Nt %d, dt %.3e\n', ...
    cfg.NxRefSpectral,cfg.NtRefSpectral,cfg.refDt);
fprintf('referenceEvery  = %d saved samples\n',cfg.referenceEvery);
fprintf('outMat          = %s\n',cfg.outMat);
fprintf('checkpoints     = %s\n',mat2str(cfg.checkpointSamples));
fprintf(['failure policy = finite Newton nonconvergence is kept; ', ...
         'NaN/Inf candidates are logged and resampled\n']);
fprintf('============================================================\n\n');

%% ======================= preallocate outputs ============================
N = cfg.numSamples;

% Fixed GRF data shared by all samples.
grf_modes = (1:cfg.grfModes).';
grf_spectral_std = sqrt(cfg.grfGamma) ./ ...
    (((pi*grf_modes).^2 + cfg.grfShift).^(cfg.grfPower/2));
forcing_modes = (1:cfg.forcingModes).';
forcing_spectral_std = sqrt(cfg.forcingGamma) ./ ...
    (((pi*forcing_modes).^2 + cfg.forcingShift).^(cfg.forcingPower/2));

% Exact random variables defining every accepted initial condition.
% Candidates containing NaN/Inf are not placed into these arrays.
sine_amplitude = zeros(N,1);
sine_shift = zeros(N,1);
grf_xi_cos = zeros(cfg.grfModes,N);
grf_xi_sin = zeros(cfg.grfModes,N);
ic_coefficients = zeros(2+2*cfg.grfModes,N);
forcing_xi_cos = zeros(cfg.forcingModes,N);
forcing_xi_sin = zeros(cfg.forcingModes,N);
forcing_input = zeros(cfg.queryNx,N,'single');
source_attempt_id = zeros(N,1,'uint32');

% A temporary grid used only for diagnostics/preview.
xDiagnostic = cfg.xmin + ...
    (0:cfg.NxDiagnostic-1).'*(cfg.xmax-cfg.xmin)/cfg.NxDiagnostic;

query_x = single(cfg.xmin + ...
    (0:cfg.queryNx-1).'*(cfg.xmax-cfg.xmin)/cfg.queryNx);
query_t = single(linspace(cfg.tmin,cfg.tmax,cfg.queryNt).');
[queryXGrid,queryTGrid] = ndgrid(double(query_x),double(query_t));
query_points = single([queryXGrid(:),queryTGrid(:)]);
query_grid_shape = int32([cfg.queryNx,cfg.queryNt]); %#ok<NASGU>

% Every sample occupies one fixed slot.  target_score is always filled,
% even if a numerical stage fails.  In that case it represents the last
% valid mesh reached by that sample and info.targetComplete records whether
% all seven requested refinement cycles were completed.
target_score = nan(cfg.queryNx,cfg.queryNt,N,'single');

% Compact representation of the last finite Newton iterate on the same
% fixed query grid.  This preserves nonconverged final iterates without
% storing thousands of variable-size meshes by default.
solution_query = nan(cfg.queryNx,cfg.queryNt,N,'single');

if cfg.saveFinalMeshes
    final_nodes = cell(N,1);
    final_elems = cell(N,1);
    final_u = cell(N,1);
else
    final_nodes = [];
    final_elems = [];
    final_u = [];
end

nSolverStages = cfg.refineCycles+1; % seven cycle solves plus final solve
infoTemplate = struct( ...
    'sample',0, ...
    'sourceAttemptId',0, ...
    'saved',false, ...
    'success',false, ...
    'targetComplete',false, ...
    'completedRefineCycles',0, ...
    'allNewtonConverged',false, ...
    'finalSolveAttempted',false, ...
    'finalSolveConverged',false, ...
    'hasFiniteSolution',false, ...
    'hasFiniteTarget',false, ...
    'fallbackTargetUsed',false, ...
    'fatalFailure',false, ...
    'failureStage','', ...
    'stageAttempted',false(nSolverStages,1), ...
    'stageConverged',false(nSolverStages,1), ...
    'stageTermination',{repmat({''},nSolverStages,1)}, ...
    'newtonIters',nan(nSolverStages,1), ...
    'newtonResiduals',nan(nSolverStages,1), ...
    'newtonTargets',nan(nSolverStages,1), ...
    'relResiduals',nan(nSolverStages,1), ...
    'etaTotals',nan(cfg.refineCycles,1), ...
    'etaResidualJumpTotals',nan(cfg.refineCycles,1), ...
    'etaInitialDataTotals',nan(cfg.refineCycles,1), ...
    'etaGrowth',nan(cfg.refineCycles,1), ...
    'markedCounts',zeros(cfg.refineCycles,1), ...
    'addedElems',zeros(cfg.refineCycles,1), ...
    'periodicAddedElems',zeros(cfg.refineCycles,1), ...
    'completionParents',zeros(cfg.refineCycles,1), ...
    'minAnglesDeg',nan(cfg.refineCycles,1), ...
    'p05AnglesDeg',nan(cfg.refineCycles,1), ...
    'numNodes',0, ...
    'numElems',0, ...
    'reducedDofs',0, ...
    'freeDofs',0, ...
    'rawMaxGeneration',NaN, ...
    'numElementsGenerationAboveMaxTarget',0, ...
    'uMax',NaN, ...
    'uL2',NaN, ...
    'periodicMismatch',NaN, ...
    'targetScoreCounts',zeros(1,cfg.maxTargetGeneration+1), ...
    'targetScoreMin',NaN, ...
    'targetScoreMax',NaN, ...
    'timeSec',NaN, ...
    'message','');
info = repmat(infoTemplate,N,1);

refErrors = repmat(struct( ...
    'sample',0, ...
    'allNewtonConverged',false, ...
    'targetComplete',false, ...
    'spaceTimeL2Abs',NaN,'spaceTimeL2Rel',NaN, ...
    'nodalLinf',NaN,'nodalRMS',NaN, ...
    'finalTimeL2Abs',NaN,'finalTimeL2Rel',NaN, ...
    'referenceTimeSec',NaN,'message',''), ...
    ceil(N/max(cfg.referenceEvery,1)),1);
refCounter = 0;


% Rejected candidate log.  A rejected attempt does not occupy a dataset
% sample slot.  Its random variables and exact failure location are kept.
rejectedTemplate = struct( ...
    'attempt',0, ...
    'candidateSlot',0, ...
    'stage','', ...
    'reason','', ...
    'sineAmplitude',NaN, ...
    'sineShift',NaN, ...
    'xiCos',[], ...
    'xiSin',[], ...
    'forcingXiCos',[], ...
    'forcingXiSin',[], ...
    'elapsedSec',NaN);
rejectedSamples = repmat(rejectedTemplate,0,1);
attemptCount = 0;

%% ======================= optional checkpoint resume =====================
acceptedCount = 0;
if cfg.resumeFromLatestCheckpoint
    latestCheckpoint = find_latest_checkpoint_file(cfg);
    if ~isempty(latestCheckpoint)
        fprintf('Resuming from checkpoint:\n  %s\n',latestCheckpoint);
        C = load(latestCheckpoint, ...
            'sine_amplitude','sine_shift','grf_xi_cos','grf_xi_sin', ...
            'forcing_xi_cos','forcing_xi_sin','forcing_input', ...
            'ic_coefficients','source_attempt_id', ...
            'target_score','solution_query', ...
            'final_nodes','final_elems','final_u', ...
            'info','refErrors','completedSamples','rngState', ...
            'attemptCount','rejectedSamples','cfg');

        assert_burgers_checkpoint_compatible(cfg,C.cfg);

        ns = double(C.completedSamples);
        if ns<0 || ns>N
            error('Checkpoint completedSamples=%d is incompatible with N=%d.', ...
                ns,N);
        end

        sine_amplitude(1:ns) = C.sine_amplitude(:);
        sine_shift(1:ns) = C.sine_shift(:);
        grf_xi_cos(:,1:ns) = C.grf_xi_cos;
        grf_xi_sin(:,1:ns) = C.grf_xi_sin;
        forcing_xi_cos(:,1:ns) = C.forcing_xi_cos;
        forcing_xi_sin(:,1:ns) = C.forcing_xi_sin;
        forcing_input(:,1:ns) = C.forcing_input;
        ic_coefficients(:,1:ns) = C.ic_coefficients;
        if isfield(C,'source_attempt_id')
            source_attempt_id(1:ns) = C.source_attempt_id(:);
        else
            source_attempt_id(1:ns) = uint32(1:ns);
        end
        target_score(:,:,1:ns) = C.target_score;
        solution_query(:,:,1:ns) = C.solution_query;
        info(1:ns) = C.info;

        if cfg.saveFinalMeshes && isfield(C,'final_nodes')
            final_nodes(1:ns) = C.final_nodes;
            final_elems(1:ns) = C.final_elems;
            final_u(1:ns) = C.final_u;
        end

        if isfield(C,'refErrors')
            refCounter = numel(C.refErrors);
            if refCounter>0
                refErrors(1:refCounter) = C.refErrors;
            end
        end

        if isfield(C,'rejectedSamples')
            rejectedSamples = C.rejectedSamples;
        end
        if isfield(C,'attemptCount')
            attemptCount = double(C.attemptCount);
        else
            attemptCount = ns + numel(rejectedSamples);
        end

        if isfield(C,'rngState')
            rng(C.rngState);
        else
            warning(['Checkpoint has no rngState. Future random samples ', ...
                     'will not reproduce the uninterrupted sequence exactly.']);
        end

        acceptedCount = ns;
        fprintf(['Checkpoint contains %d accepted samples, %d rejected ', ...
                 'attempts, and %d total attempts.\n\n'], ...
            acceptedCount,numel(rejectedSamples),attemptCount);
    end
end

%% ======================= main generation loop ===========================
totalTimer = tic;
acceptedAtRunStart = acceptedCount;

if cfg.useParallel && acceptedCount < N
    if ~license('test','Distrib_Computing_Toolbox')
        error(['cfg.useParallel=true but Parallel Computing Toolbox is ', ...
            'not available. Set cfg.useParallel=false for serial generation.']);
    end
    pool = gcp('nocreate');
    if ~isempty(pool) && ~isa(pool,'parallel.ThreadPool')
        delete(pool);
        pool = [];
    end
    if isempty(pool)
        pool = parpool('Threads',cfg.parallelWorkers);
    end
    staticBurgers = struct( ...
        'cfg',cfg, ...
        'grfModes',grf_modes, ...
        'grfSpectralStd',grf_spectral_std, ...
        'forcingModes',forcing_modes, ...
        'forcingSpectralStd',forcing_spectral_std, ...
        'queryPoints',double(query_points), ...
        'queryNx',cfg.queryNx, ...
        'queryNt',cfg.queryNt, ...
        'infoTemplate',infoTemplate);
    staticBurgersConst = parallel.pool.Constant(staticBurgers);

    while acceptedCount < N && attemptCount < cfg.maxAttempts
        checkpointCounts = sort(unique(double(cfg.checkpointSamples(:))));
        nextCheckpoint = checkpointCounts(checkpointCounts>acceptedCount);
        if isempty(nextCheckpoint)
            toCheckpoint = N-acceptedCount;
        else
            toCheckpoint = nextCheckpoint(1)-acceptedCount;
        end
        nCandidate = floor(min([cfg.parallelBatchSize,toCheckpoint, ...
            N-acceptedCount,cfg.maxAttempts-attemptCount]));
        if nCandidate<1
            break;
        end

        candidateIC = cell(nCandidate,1);
        candidateAttemptIds = attemptCount+(1:nCandidate);
        for j = 1:nCandidate
            [~,candidateIC{j}] = sample_initial_condition( ...
                cfg,grf_modes,grf_spectral_std, ...
                forcing_modes,forcing_spectral_std);
        end

        results = cell(nCandidate,1);
        parfor j = 1:nCandidate
            Slocal = staticBurgersConst.Value;
            results{j} = generate_one_burgers_candidate_parallel( ...
                candidateIC{j},Slocal);
        end
        attemptCount = attemptCount+nCandidate;

        for j = 1:nCandidate
            result = results{j};
            attemptId = candidateAttemptIds(j);
            candidateSlot = acceptedCount+1;
            icSample = candidateIC{j};
            if ~result.success
                rec = rejectedTemplate;
                rec.attempt = attemptId;
                rec.candidateSlot = candidateSlot;
                rec.stage = result.stage;
                rec.reason = result.message;
                rec.sineAmplitude = icSample.sineAmplitude;
                rec.sineShift = icSample.sineShift;
                rec.xiCos = icSample.xiCos;
                rec.xiSin = icSample.xiSin;
                rec.forcingXiCos = icSample.forcingXiCos;
                rec.forcingXiSin = icSample.forcingXiSin;
                rec.elapsedSec = result.elapsedSec;
                rejectedSamples(end+1,1) = rec; %#ok<AGROW>
                fprintf(2,'REJECT attempt %d for slot %d at %s: %s\n', ...
                    attemptId,candidateSlot,result.stage,result.message);
                continue;
            end

            acceptedCount = acceptedCount+1;
            sampleId = acceptedCount;
            sine_amplitude(sampleId) = icSample.sineAmplitude;
            sine_shift(sampleId) = icSample.sineShift;
            grf_xi_cos(:,sampleId) = icSample.xiCos;
            grf_xi_sin(:,sampleId) = icSample.xiSin;
            forcing_xi_cos(:,sampleId) = icSample.forcingXiCos;
            forcing_xi_sin(:,sampleId) = icSample.forcingXiSin;
            forcing_input(:,sampleId) = single(result.ffun(double(query_x)));
            ic_coefficients(:,sampleId) = [icSample.sineAmplitude; ...
                icSample.sineShift;icSample.xiCos(:);icSample.xiSin(:)];
            source_attempt_id(sampleId) = uint32(attemptId);
            target_score(:,:,sampleId) = single(result.scoreGrid);
            solution_query(:,:,sampleId) = single(result.solutionGrid);
            info(sampleId) = result.info;
            info(sampleId).sample = sampleId;
            info(sampleId).sourceAttemptId = attemptId;

            if cfg.saveFinalMeshes
                final_nodes{sampleId} = single(result.node);
                final_elems{sampleId} = uint32(result.elem);
                final_u{sampleId} = single(result.uFinal);
            end

            if cfg.referenceEvery>0 && mod(sampleId,cfg.referenceEvery)==0
                refCounter = refCounter+1;
                tref = tic;
                refErrors(refCounter).sample = sampleId;
                refErrors(refCounter).allNewtonConverged = ...
                    result.info.allNewtonConverged;
                refErrors(refCounter).targetComplete = true;
                try
                    ref = solve_burgers_fourier_reference( ...
                        result.u0fun,result.ffun,cfg);
                    err = compute_fem_vs_reference_error( ...
                        result.node,result.elem,result.uFinal,ref,cfg);
                    refErrors(refCounter).spaceTimeL2Abs = err.spaceTimeL2Abs;
                    refErrors(refCounter).spaceTimeL2Rel = err.spaceTimeL2Rel;
                    refErrors(refCounter).nodalLinf = err.nodalLinf;
                    refErrors(refCounter).nodalRMS = err.nodalRMS;
                    refErrors(refCounter).finalTimeL2Abs = err.finalTimeL2Abs;
                    refErrors(refCounter).finalTimeL2Rel = err.finalTimeL2Rel;
                    refErrors(refCounter).message = 'ok';
                catch MEref
                    refErrors(refCounter).message = MEref.message;
                    warning('NOEM:ReferenceAuditFailed', ...
                        'Reference check failed for sample %d: %s', ...
                        sampleId,MEref.message);
                end
                refErrors(refCounter).referenceTimeSec = toc(tref);
            end

            fprintf(['accepted %4d/%d | attempt=%d | converged=%d | ', ...
                'nodes=%d | elems=%d | score=[%.0f,%.0f] | %.2fs\n'], ...
                sampleId,N,attemptId,result.info.allNewtonConverged, ...
                size(result.node,1),size(result.elem,1), ...
                min(result.scoreGrid(:)),max(result.scoreGrid(:)), ...
                result.elapsedSec);
        end

        rngState = rng; %#ok<NASGU>
        if any(acceptedCount==cfg.checkpointSamples)
            checkpointFile = checkpoint_file_for_count(cfg,acceptedCount);
            save_continuous_dataset( ...
                checkpointFile,sine_amplitude,sine_shift, ...
                grf_xi_cos,grf_xi_sin,ic_coefficients,source_attempt_id, ...
                grf_modes,grf_spectral_std,forcing_xi_cos,forcing_xi_sin, ...
                forcing_modes,forcing_spectral_std,forcing_input, ...
                query_x,query_t,query_points, ...
                target_score,solution_query,final_nodes,final_elems,final_u, ...
                info,refErrors,refCounter,rejectedSamples,attemptCount, ...
                cfg,acceptedCount,rngState);
        end
    end
    clear staticBurgersConst;
end

while ~cfg.useParallel && acceptedCount < N && attemptCount < cfg.maxAttempts
    attemptCount = attemptCount+1;
    candidateSlot = acceptedCount+1;
    candidateTimer = tic;

    fprintf(['\n================ Candidate attempt %d; ', ...
             'accepted %d / %d ================\n'], ...
        attemptCount,acceptedCount,N);

    % Draw one candidate.  Its random variables are committed to the data
    % arrays only after every required stored output is finite.
    [u0fun,icSample,ffun] = sample_initial_condition( ...
        cfg,grf_modes,grf_spectral_std,forcing_modes,forcing_spectral_std);

    currentStage = 'initial_condition';
    try
        u0Diagnostic = u0fun(xDiagnostic);
        require_finite_array(u0Diagnostic,'initial condition diagnostic');

        backboneDiagnostic = -icSample.sineAmplitude * ...
            sin(pi*(xDiagnostic+icSample.sineShift));
        grfDiagnostic = u0Diagnostic-backboneDiagnostic;
        require_finite_array(grfDiagnostic,'GRF diagnostic');

        fprintf(['  IC: backbone a=%.6f, shift b=%.6f, ', ...
                 'RMS(GRF)=%.3e, max|u0|=%.3e\n'], ...
            icSample.sineAmplitude,icSample.sineShift, ...
            sqrt(mean(grfDiagnostic.^2)),max(abs(u0Diagnostic)));

        node = [];
        elem = [];
        A0 = NaN;
        u_guess = [];
        uLast = [];
        completedRefineCycles = 0;

        stageAttempted = false(nSolverStages,1);
        stageConverged = false(nSolverStages,1);
        stageTermination = repmat({''},nSolverStages,1);
        newtonIters = nan(nSolverStages,1);
        newtonResiduals = nan(nSolverStages,1);
        newtonTargets = nan(nSolverStages,1);
        relResiduals = nan(nSolverStages,1);

        etaTotals = nan(cfg.refineCycles,1);
        etaResidualJumpTotals = nan(cfg.refineCycles,1);
        etaInitialDataTotals = nan(cfg.refineCycles,1);
        etaGrowth = nan(cfg.refineCycles,1);
        markedCounts = zeros(cfg.refineCycles,1);
        addedElems = zeros(cfg.refineCycles,1);
        periodicAddedElems = zeros(cfg.refineCycles,1);
        completionParents = zeros(cfg.refineCycles,1);
        minAnglesDeg = nan(cfg.refineCycles,1);
        p05AnglesDeg = nan(cfg.refineCycles,1);
        etaPrev = NaN;

        %% Initial mesh.
        currentStage = 'initial_mesh';
        [node,elem,A0] = make_uniform_spacetime_mesh(cfg.nMacro,cfg);
        check_mesh_valid(node,elem,'initial mesh');
        require_finite_scalar(A0,'initial triangle area A0');
        elem = nvb_label_initial_mesh(node,elem);
        assert_periodic_boundary_match(node,elem,cfg,'initial mesh');
        Q0 = mesh_angle_quality(node,elem);
        enforce_mesh_quality(Q0,cfg,'initial mesh');

        u_guess = u0fun(node(:,1));
        check_vector_valid(u_guess,size(node,1), ...
            'initial space-time Newton guess');
        uLast = u_guess;

        %% Seven AFEM cycles. Finite nonconverged Newton iterates are kept.
        for r = 1:cfg.refineCycles
            currentStage = sprintf('cycle_%d_newton',r);
            fprintf('  cycle %d/%d before solve: nodes=%d, elems=%d\n', ...
                r,cfg.refineCycles,size(node,1),size(elem,1));

            stageAttempted(r) = true;
            [u,ninfo] = solve_burgers_newton_st_periodic( ...
                node,elem,u0fun,ffun,cfg,u_guess);
            check_vector_valid(u,size(node,1),'Newton final iterate');
            require_finite_scalar(ninfo.finalResidual, ...
                sprintf('cycle %d Newton residual',r));
            require_finite_scalar(ninfo.targetResidual, ...
                sprintf('cycle %d Newton target',r));
            uLast = u;

            stageConverged(r) = logical(ninfo.converged);
            stageTermination{r} = ninfo.termination;
            newtonIters(r) = ninfo.iter;
            newtonResiduals(r) = ninfo.finalResidual;
            newtonTargets(r) = ninfo.targetResidual;

            if ~ninfo.converged
                warning(['Candidate attempt %d cycle %d Newton did not ', ...
                         'meet its target. The finite final iterate is ', ...
                         'retained. Residual %.3e, target %.3e.'], ...
                    attemptCount,r,ninfo.finalResidual,ninfo.targetResidual);
            end

            currentStage = sprintf('cycle_%d_estimator',r);
            [eta2,etaParts] = residual_indicator_burgers_st_periodic( ...
                node,elem,u,u0fun,ffun,cfg);
            require_finite_array(eta2, ...
                sprintf('cycle %d residual indicator',r));
            eta2(eta2<0) = 0;
            etaNow = sqrt(sum(eta2));
            require_finite_scalar(etaNow, ...
                sprintf('cycle %d total estimator',r));

            diagNow = compute_solution_diagnostics_periodic( ...
                node,elem,u,u0fun,ffun,cfg,ninfo.finalResidual,eta2);
            require_finite_scalar(diagNow.relResidual, ...
                sprintf('cycle %d relative residual',r));
            relResiduals(r) = diagNow.relResidual;
            marked = dorfler_marking(eta2,cfg.theta);

            if isnan(etaPrev) || etaPrev<=0
                etaRatio = NaN;
                etaRatioStr = '---';
            else
                etaRatio = etaNow/etaPrev;
                require_finite_scalar(etaRatio, ...
                    sprintf('cycle %d estimator growth',r));
                etaRatioStr = sprintf('%.3f',etaRatio);
            end

            fprintf(['    converged=%d, termination=%s, NewtonIt=%d, ', ...
                     'NewtonRes=%.3e, target=%.3e, RelRes=%.3e, ', ...
                     'Eta=%.3e, EtaGrowth=%s, marked=%d/%d\n'], ...
                ninfo.converged,ninfo.termination,ninfo.iter, ...
                ninfo.finalResidual,ninfo.targetResidual, ...
                diagNow.relResidual,etaNow,etaRatioStr, ...
                nnz(marked),size(elem,1));

            print_warning_if_needed( ...
                diagNow,ninfo,etaRatio,cfg,sprintf('cycle %d',r));

            oldNode = node;
            oldElem = elem;
            oldU = u;
            oldElems = size(oldElem,1);
            markedElem = find(marked);

            currentStage = sprintf('cycle_%d_refinement',r);
            [nodeNew,elemNew,refStats] = ...
                nvb_refine_conforming_periodic( ...
                    oldNode,oldElem,markedElem,cfg);

            check_mesh_valid(nodeNew,elemNew, ...
                sprintf('periodic NVB mesh cycle %d',r));
            assert_periodic_boundary_match(nodeNew,elemNew,cfg, ...
                sprintf('periodic NVB mesh cycle %d',r));

            Qnew = mesh_angle_quality(nodeNew,elemNew);
            enforce_mesh_quality(Qnew,cfg,sprintf('NVB cycle %d',r));

            if size(elemNew,1)>cfg.maxElementsCase
                error('Element count %d exceeds cfg.maxElementsCase=%d.', ...
                    size(elemNew,1),cfg.maxElementsCase);
            end

            uNewGuess = interpolate_to_new_nodes( ...
                oldNode,oldElem,oldU,nodeNew);
            check_vector_valid(uNewGuess,size(nodeNew,1), ...
                'interpolated Newton guess');

            completionNow = max(0, ...
                refStats.localStats.totalBisectedParents- ...
                numel(markedElem));

            etaTotals(r) = etaNow;
            etaResidualJumpTotals(r) = sqrt(sum(etaParts.residualJump));
            etaInitialDataTotals(r) = sqrt(sum(etaParts.initialData));
            etaGrowth(r) = etaRatio;
            markedCounts(r) = nnz(marked);
            addedElems(r) = size(elemNew,1)-oldElems;
            periodicAddedElems(r) = refStats.periodicAddedElems;
            completionParents(r) = completionNow;
            minAnglesDeg(r) = Qnew.minAngleDeg;
            p05AnglesDeg(r) = Qnew.p05AngleDeg;

            node = nodeNew;
            elem = elemNew;
            u_guess = uNewGuess;
            uLast = uNewGuess;
            completedRefineCycles = r;
            etaPrev = etaNow;

            fprintf(['    NVB: newElems=%d, added=%d, periodicAdded=%d, ', ...
                     'localCompletion=%d, minAngle=%.3f deg\n'], ...
                size(elem,1),addedElems(r),periodicAddedElems(r), ...
                completionParents(r),minAnglesDeg(r));
        end

        %% Final solve.
        finalStage = nSolverStages;
        currentStage = 'final_newton';
        fprintf('  final solve: nodes=%d, elems=%d\n', ...
            size(node,1),size(elem,1));

        stageAttempted(finalStage) = true;
        [uFinal,ninfoFinal] = solve_burgers_newton_st_periodic( ...
            node,elem,u0fun,ffun,cfg,u_guess);
        check_vector_valid(uFinal,size(node,1),'final Newton iterate');
        require_finite_scalar(ninfoFinal.finalResidual, ...
            'final Newton residual');
        require_finite_scalar(ninfoFinal.targetResidual, ...
            'final Newton target');
        uLast = uFinal;

        stageConverged(finalStage) = logical(ninfoFinal.converged);
        stageTermination{finalStage} = ninfoFinal.termination;
        newtonIters(finalStage) = ninfoFinal.iter;
        newtonResiduals(finalStage) = ninfoFinal.finalResidual;
        newtonTargets(finalStage) = ninfoFinal.targetResidual;

        if ~ninfoFinal.converged
            warning(['Candidate attempt %d final Newton solve did not ', ...
                     'meet its target. The finite final iterate is saved. ', ...
                     'Residual %.3e, target %.3e.'], ...
                attemptCount,ninfoFinal.finalResidual, ...
                ninfoFinal.targetResidual);
        end

        currentStage = 'final_estimator';
        eta2Final = residual_indicator_burgers_st_periodic( ...
            node,elem,uFinal,u0fun,ffun,cfg);
        require_finite_array(eta2Final,'final residual indicator');
        eta2Final(eta2Final<0) = 0;

        finalDiag = compute_solution_diagnostics_periodic( ...
            node,elem,uFinal,u0fun,ffun,cfg, ...
            ninfoFinal.finalResidual,eta2Final);
        require_finite_scalar(finalDiag.relResidual, ...
            'final relative residual');
        relResiduals(finalStage) = finalDiag.relResidual;
        print_warning_if_needed( ...
            finalDiag,ninfoFinal,NaN,cfg,'final solve');

        %% Generate complete finite target and fixed-grid final iterate.
        currentStage = 'target_sampling';
        elemGenerationRaw = element_generation_from_area_local( ...
            node,elem,A0);
        require_finite_array(elemGenerationRaw,'element generations');

        scoreGrid = sample_leaf_generation_on_query_grid( ...
            node,elem,A0,double(query_points),cfg);
        require_finite_array(scoreGrid,'target score');
        if ~isequal(size(scoreGrid),[cfg.queryNx,cfg.queryNt])
            error('Target score has size %s, expected %dx%d.', ...
                mat2str(size(scoreGrid)),cfg.queryNx,cfg.queryNt);
        end
        if any(scoreGrid(:)<0) || ...
                any(scoreGrid(:)>cfg.maxTargetGeneration)
            error('Target score lies outside 0,...,%d.', ...
                cfg.maxTargetGeneration);
        end

        currentStage = 'solution_query';
        uQuery = eval_p1_at_points( ...
            node,elem,uLast,double(query_points));
        require_finite_array(uQuery,'fixed-grid final iterate');
        if numel(uQuery)~=cfg.queryNx*cfg.queryNt
            error('Fixed-grid final iterate has incorrect size.');
        end
        solutionGrid = reshape(uQuery,[cfg.queryNx,cfg.queryNt]);

        currentStage = 'final_diagnostics';
        dofs = periodic_dof_counts(node,cfg);
        scoreCounts = histcounts(double(scoreGrid(:)), ...
            -0.5:1:(cfg.maxTargetGeneration+0.5));
        targetComplete = completedRefineCycles==cfg.refineCycles;
        if ~targetComplete
            error('Only %d/%d refinement cycles completed.', ...
                completedRefineCycles,cfg.refineCycles);
        end

        allStagesAttempted = all(stageAttempted);
        allNewtonConverged = allStagesAttempted && all(stageConverged);
        message = 'ok';
        if ~allNewtonConverged
            message = 'finite nonconverged Newton iterate retained';
        end

        %% Candidate accepted: now and only now occupy the next sample slot.
        acceptedCount = acceptedCount+1;
        sampleId = acceptedCount;

        sine_amplitude(sampleId) = icSample.sineAmplitude;
        sine_shift(sampleId) = icSample.sineShift;
        grf_xi_cos(:,sampleId) = icSample.xiCos;
        grf_xi_sin(:,sampleId) = icSample.xiSin;
        forcing_xi_cos(:,sampleId) = icSample.forcingXiCos;
        forcing_xi_sin(:,sampleId) = icSample.forcingXiSin;
        forcing_input(:,sampleId) = single(ffun(double(query_x)));
        ic_coefficients(:,sampleId) = [ ...
            icSample.sineAmplitude; ...
            icSample.sineShift; ...
            icSample.xiCos(:); ...
            icSample.xiSin(:)];
        source_attempt_id(sampleId) = uint32(attemptCount);
        target_score(:,:,sampleId) = single(scoreGrid);
        solution_query(:,:,sampleId) = single(solutionGrid);

        if cfg.saveFinalMeshes
            final_nodes{sampleId} = single(node);
            final_elems{sampleId} = uint32(elem);
            final_u{sampleId} = single(uLast);
        end

        info(sampleId).sample = sampleId;
        info(sampleId).saved = true;
        info(sampleId).success = true;
        info(sampleId).targetComplete = true;
        info(sampleId).completedRefineCycles = completedRefineCycles;
        info(sampleId).allNewtonConverged = allNewtonConverged;
        info(sampleId).finalSolveAttempted = stageAttempted(end);
        info(sampleId).finalSolveConverged = stageConverged(end);
        info(sampleId).hasFiniteSolution = true;
        info(sampleId).hasFiniteTarget = true;
        info(sampleId).fallbackTargetUsed = false;
        info(sampleId).fatalFailure = false;
        info(sampleId).failureStage = '';
        info(sampleId).stageAttempted = stageAttempted;
        info(sampleId).stageConverged = stageConverged;
        info(sampleId).stageTermination = stageTermination;
        info(sampleId).newtonIters = newtonIters;
        info(sampleId).newtonResiduals = newtonResiduals;
        info(sampleId).newtonTargets = newtonTargets;
        info(sampleId).relResiduals = relResiduals;
        info(sampleId).etaTotals = etaTotals;
        info(sampleId).etaResidualJumpTotals = etaResidualJumpTotals;
        info(sampleId).etaInitialDataTotals = etaInitialDataTotals;
        info(sampleId).etaGrowth = etaGrowth;
        info(sampleId).markedCounts = markedCounts;
        info(sampleId).addedElems = addedElems;
        info(sampleId).periodicAddedElems = periodicAddedElems;
        info(sampleId).completionParents = completionParents;
        info(sampleId).minAnglesDeg = minAnglesDeg;
        info(sampleId).p05AnglesDeg = p05AnglesDeg;
        info(sampleId).numNodes = size(node,1);
        info(sampleId).numElems = size(elem,1);
        info(sampleId).reducedDofs = dofs.reducedDofs;
        info(sampleId).freeDofs = dofs.freeDofs;
        info(sampleId).rawMaxGeneration = max(elemGenerationRaw);
        info(sampleId).numElementsGenerationAboveMaxTarget = ...
            nnz(elemGenerationRaw>cfg.maxTargetGeneration);
        info(sampleId).uMax = finalDiag.uMax;
        info(sampleId).uL2 = finalDiag.uL2;
        info(sampleId).periodicMismatch = finalDiag.periodicMismatch;
        info(sampleId).targetScoreCounts = scoreCounts;
        info(sampleId).targetScoreMin = min(scoreGrid(:));
        info(sampleId).targetScoreMax = max(scoreGrid(:));
        info(sampleId).timeSec = toc(candidateTimer);
        info(sampleId).message = message;

        fprintf(['  ACCEPTED sample %d/%d from attempt %d: ', ...
                 'allNewtonConverged=%d, finalConverged=%d, ', ...
                 'nodes=%d, elems=%d, scoreRange=[%.0f,%.0f], ', ...
                 'time=%.2fs\n'], ...
            sampleId,N,attemptCount,allNewtonConverged, ...
            stageConverged(end),size(node,1),size(elem,1), ...
            min(scoreGrid(:)),max(scoreGrid(:)), ...
            info(sampleId).timeSec);

    catch ME
        if ~cfg.skipNonfiniteSamples || ...
                ~strcmp(ME.identifier,'NOEM:NonfiniteCandidate')
            rethrow(ME);
        end
        % Do not let the rejected candidate occupy candidateSlot.  Record
        % its attempt number, random variables, stage and exact reason.
        rec = rejectedTemplate;
        rec.attempt = attemptCount;
        rec.candidateSlot = candidateSlot;
        rec.stage = currentStage;
        rec.reason = ME.message;
        rec.sineAmplitude = icSample.sineAmplitude;
        rec.sineShift = icSample.sineShift;
        rec.xiCos = icSample.xiCos;
        rec.xiSin = icSample.xiSin;
        rec.forcingXiCos = icSample.forcingXiCos;
        rec.forcingXiSin = icSample.forcingXiSin;
        rec.elapsedSec = toc(candidateTimer);
        rejectedSamples(end+1,1) = rec; %#ok<AGROW>

        fprintf(2,['  SKIPPED candidate attempt %d for dataset slot %d ', ...
                   'at %s: %s\n'], ...
            attemptCount,candidateSlot,currentStage,ME.message);

        rngState = rng; %#ok<NASGU>
        save_rejection_log(cfg.rejectionLogFile,rejectedSamples, ...
            attemptCount,acceptedCount,cfg,rngState);
        continue;
    end

    %% Reference diagnostics never determine acceptance.
    if cfg.referenceEvery>0 && mod(acceptedCount,cfg.referenceEvery)==0
        refCounter = refCounter+1;
        fprintf('\n  >>> Fourier reference check for accepted sample %d ...\n', ...
            acceptedCount);
        tref = tic;
        refErrors(refCounter).sample = acceptedCount;
        refErrors(refCounter).allNewtonConverged = ...
            info(acceptedCount).allNewtonConverged;
        refErrors(refCounter).targetComplete = true;
        try
            ref = solve_burgers_fourier_reference(u0fun,ffun,cfg);
            err = compute_fem_vs_reference_error( ...
                node,elem,uLast,ref,cfg);
            refErrors(refCounter).spaceTimeL2Abs = err.spaceTimeL2Abs;
            refErrors(refCounter).spaceTimeL2Rel = err.spaceTimeL2Rel;
            refErrors(refCounter).nodalLinf = err.nodalLinf;
            refErrors(refCounter).nodalRMS = err.nodalRMS;
            refErrors(refCounter).finalTimeL2Abs = err.finalTimeL2Abs;
            refErrors(refCounter).finalTimeL2Rel = err.finalTimeL2Rel;
            refErrors(refCounter).message = 'ok';
            fprintf(['  >>> ref error: ST rel L2=%.3e, ', ...
                     'final-time rel L2=%.3e, nodal Linf=%.3e\n\n'], ...
                err.spaceTimeL2Rel,err.finalTimeL2Rel,err.nodalLinf);
        catch MEref
            refErrors(refCounter).message = MEref.message;
            warning('Reference check failed for sample %d: %s', ...
                acceptedCount,MEref.message);
        end
        refErrors(refCounter).referenceTimeSec = toc(tref);
    end

    if cfg.makePreview && mod(acceptedCount,cfg.previewEvery)==0
        save_preview_figure(node,elem,uLast,scoreGrid, ...
            query_x,query_t,xDiagnostic,u0Diagnostic,acceptedCount,cfg);
    end

    %% Exact cumulative checkpoints count accepted samples, not attempts.
    if any(acceptedCount==cfg.checkpointSamples)
        checkpointFile = checkpoint_file_for_count(cfg,acceptedCount);
        rngState = rng; %#ok<NASGU>
        fprintf(['\nSaving cumulative checkpoint with %d accepted ', ...
                 'samples to:\n  %s\n'],acceptedCount,checkpointFile);

        save_continuous_dataset( ...
            checkpointFile, ...
            sine_amplitude,sine_shift,grf_xi_cos,grf_xi_sin, ...
            ic_coefficients,source_attempt_id, ...
            grf_modes,grf_spectral_std,forcing_xi_cos,forcing_xi_sin, ...
            forcing_modes,forcing_spectral_std,forcing_input, ...
            query_x,query_t,query_points,target_score,solution_query, ...
            final_nodes,final_elems,final_u, ...
            info,refErrors,refCounter,rejectedSamples,attemptCount, ...
            cfg,acceptedCount,rngState);
    end

    elapsed = toc(totalTimer);
    acceptedThisRun = acceptedCount-acceptedAtRunStart;
    fprintf(['Elapsed this run %.2f s, average %.2f s/accepted sample, ', ...
             'rejected=%d, next checkpoint at %s\n'], ...
        elapsed,elapsed/max(acceptedThisRun,1), ...
        numel(rejectedSamples), ...
        next_checkpoint_string(cfg,acceptedCount));
end

if acceptedCount < N
    error(['Generation stopped after %d attempts with only %d/%d accepted ', ...
           'finite samples. Increase cfg.maxAttempts after inspecting %s.'], ...
        attemptCount,acceptedCount,N,cfg.rejectionLogFile);
end

%% ======================= final save =====================================
rngState = rng; %#ok<NASGU>
finalFile = checkpoint_file_for_count(cfg,N);
if exist(finalFile,'file')~=2
    fprintf('\nSaving final dataset to %s\n',finalFile);
    save_continuous_dataset( ...
        finalFile, ...
        sine_amplitude,sine_shift,grf_xi_cos,grf_xi_sin, ...
        ic_coefficients,source_attempt_id, ...
        grf_modes,grf_spectral_std,forcing_xi_cos,forcing_xi_sin, ...
        forcing_modes,forcing_spectral_std,forcing_input, ...
        query_x,query_t,query_points,target_score,solution_query, ...
        final_nodes,final_elems,final_u, ...
        info,refErrors,refCounter,rejectedSamples,attemptCount, ...
        cfg,N,rngState);
end

save_rejection_log(cfg.rejectionLogFile,rejectedSamples, ...
    attemptCount,acceptedCount,cfg,rngState);

fprintf(['\nDone. Accepted %d complete finite samples after %d attempts; ', ...
         'rejected candidates=%d.\n'], ...
    acceptedCount,attemptCount,numel(rejectedSamples));
fprintf(['Finite nonconverged Newton iterates were retained. ', ...
         'Candidates with NaN/Inf or incomplete outputs were logged and ', ...
         'resampled.\n']);
end


function result = generate_one_burgers_candidate_parallel(icSample,S)
% One complete sample-local AFEM trajectory.  No RNG or file I/O occurs.
cfg = S.cfg;
timer = tic;
currentStage = 'initial_condition';
result = struct('success',false,'stage',currentStage,'message','', ...
    'elapsedSec',NaN,'scoreGrid',[],'solutionGrid',[], ...
    'node',[],'elem',[],'uFinal',[],'u0fun',[],'ffun',[], ...
    'info',S.infoTemplate);

try
    modes = S.grfModes(:);
    sigma = S.grfSpectralStd(:);
    xiCos = icSample.xiCos(:);
    xiSin = icSample.xiSin(:);
    a = icSample.sineAmplitude;
    b = icSample.sineShift;
    u0fun = @(x) -a*sin(pi*(x+b)) + ...
        cos(pi*x(:)*modes.')*(sigma.*xiCos) + ...
        sin(pi*x(:)*modes.')*(sigma.*xiSin);
    forcingModes = S.forcingModes(:);
    forcingSigma = S.forcingSpectralStd(:);
    forcingXiCos = icSample.forcingXiCos(:);
    forcingXiSin = icSample.forcingXiSin(:);
    ffun = @(x) reshape( ...
        cos(pi*x(:)*forcingModes.')*(forcingSigma.*forcingXiCos) + ...
        sin(pi*x(:)*forcingModes.')*(forcingSigma.*forcingXiSin),size(x));
    require_finite_array(u0fun(linspace(cfg.xmin,cfg.xmax,257).'), ...
        'initial condition');

    currentStage = 'initial_mesh';
    [node,elem,A0] = make_uniform_spacetime_mesh(cfg.nMacro,cfg);
    check_mesh_valid(node,elem,'initial mesh');
    elem = nvb_label_initial_mesh(node,elem);
    assert_periodic_boundary_match(node,elem,cfg,'initial mesh');
    uGuess = u0fun(node(:,1));

    nStages = cfg.refineCycles+1;
    stageAttempted = false(nStages,1);
    stageConverged = false(nStages,1);
    stageTermination = repmat({''},nStages,1);
    newtonIters = nan(nStages,1);
    newtonResiduals = nan(nStages,1);
    newtonTargets = nan(nStages,1);
    relResiduals = nan(nStages,1);
    etaTotals = nan(cfg.refineCycles,1);
    etaResidualJumpTotals = nan(cfg.refineCycles,1);
    etaInitialDataTotals = nan(cfg.refineCycles,1);
    etaGrowth = nan(cfg.refineCycles,1);
    markedCounts = zeros(cfg.refineCycles,1);
    addedElems = zeros(cfg.refineCycles,1);
    periodicAddedElems = zeros(cfg.refineCycles,1);
    completionParents = zeros(cfg.refineCycles,1);
    minAnglesDeg = nan(cfg.refineCycles,1);
    p05AnglesDeg = nan(cfg.refineCycles,1);
    etaPrev = NaN;

    for r = 1:cfg.refineCycles
        currentStage = sprintf('cycle_%d_newton',r);
        stageAttempted(r) = true;
        [u,ninfo] = solve_burgers_newton_st_periodic( ...
            node,elem,u0fun,ffun,cfg,uGuess);
        check_vector_valid(u,size(node,1),'Newton final iterate');
        require_finite_scalar(ninfo.finalResidual,'Newton residual');
        stageConverged(r) = logical(ninfo.converged);
        stageTermination{r} = ninfo.termination;
        newtonIters(r) = ninfo.iter;
        newtonResiduals(r) = ninfo.finalResidual;
        newtonTargets(r) = ninfo.targetResidual;

        currentStage = sprintf('cycle_%d_estimator',r);
        [eta2,etaParts] = residual_indicator_burgers_st_periodic( ...
            node,elem,u,u0fun,ffun,cfg);
        require_finite_array(eta2,'residual indicator');
        etaNow = sqrt(sum(eta2));
        diagNow = compute_solution_diagnostics_periodic( ...
            node,elem,u,u0fun,ffun,cfg,ninfo.finalResidual,eta2);
        relResiduals(r) = diagNow.relResidual;
        marked = dorfler_marking(eta2,cfg.theta);

        oldNode = node;
        oldElem = elem;
        oldU = u;
        currentStage = sprintf('cycle_%d_refinement',r);
        [node,elem,refStats] = nvb_refine_conforming_periodic( ...
            oldNode,oldElem,find(marked),cfg);
        check_mesh_valid(node,elem,'periodic NVB mesh');
        assert_periodic_boundary_match(node,elem,cfg,'periodic NVB mesh');
        quality = mesh_angle_quality(node,elem);
        enforce_mesh_quality(quality,cfg,'periodic NVB mesh');
        if size(elem,1)>cfg.maxElementsCase
            error('Element count exceeds cfg.maxElementsCase.');
        end
        uGuess = interpolate_to_new_nodes(oldNode,oldElem,oldU,node);
        require_finite_array(uGuess,'prolongated Newton guess');

        etaTotals(r) = etaNow;
        etaResidualJumpTotals(r) = sqrt(sum(etaParts.residualJump));
        etaInitialDataTotals(r) = sqrt(sum(etaParts.initialData));
        if r>1 && etaPrev>0
            etaGrowth(r) = etaNow/etaPrev;
        end
        etaPrev = etaNow;
        markedCounts(r) = nnz(marked);
        addedElems(r) = size(elem,1)-size(oldElem,1);
        periodicAddedElems(r) = refStats.periodicAddedElems;
        completionParents(r) = max(0, ...
            refStats.localStats.totalBisectedParents-nnz(marked));
        minAnglesDeg(r) = quality.minAngleDeg;
        p05AnglesDeg(r) = quality.p05AngleDeg;
    end

    finalStage = nStages;
    currentStage = 'final_newton';
    stageAttempted(finalStage) = true;
    [uFinal,ninfoFinal] = solve_burgers_newton_st_periodic( ...
        node,elem,u0fun,ffun,cfg,uGuess);
    check_vector_valid(uFinal,size(node,1),'final Newton iterate');
    require_finite_scalar(ninfoFinal.finalResidual,'final Newton residual');
    stageConverged(finalStage) = logical(ninfoFinal.converged);
    stageTermination{finalStage} = ninfoFinal.termination;
    newtonIters(finalStage) = ninfoFinal.iter;
    newtonResiduals(finalStage) = ninfoFinal.finalResidual;
    newtonTargets(finalStage) = ninfoFinal.targetResidual;
    eta2Final = residual_indicator_burgers_st_periodic( ...
        node,elem,uFinal,u0fun,ffun,cfg);
    finalDiag = compute_solution_diagnostics_periodic( ...
        node,elem,uFinal,u0fun,ffun,cfg,ninfoFinal.finalResidual,eta2Final);
    relResiduals(finalStage) = finalDiag.relResidual;

    currentStage = 'target_sampling';
    rawGeneration = element_generation_from_area_local(node,elem,A0);
    scoreGrid = sample_leaf_generation_on_query_grid( ...
        node,elem,A0,S.queryPoints,cfg);
    require_finite_array(scoreGrid,'target score');
    uQuery = eval_p1_at_points(node,elem,uFinal,S.queryPoints);
    require_finite_array(uQuery,'fixed-grid final iterate');
    solutionGrid = reshape(uQuery,[S.queryNx,S.queryNt]);
    dofs = periodic_dof_counts(node,cfg);

    sampleInfo = S.infoTemplate;
    sampleInfo.saved = true;
    sampleInfo.success = true;
    sampleInfo.targetComplete = true;
    sampleInfo.completedRefineCycles = cfg.refineCycles;
    sampleInfo.allNewtonConverged = all(stageConverged);
    sampleInfo.finalSolveAttempted = true;
    sampleInfo.finalSolveConverged = stageConverged(end);
    sampleInfo.hasFiniteSolution = true;
    sampleInfo.hasFiniteTarget = true;
    sampleInfo.stageAttempted = stageAttempted;
    sampleInfo.stageConverged = stageConverged;
    sampleInfo.stageTermination = stageTermination;
    sampleInfo.newtonIters = newtonIters;
    sampleInfo.newtonResiduals = newtonResiduals;
    sampleInfo.newtonTargets = newtonTargets;
    sampleInfo.relResiduals = relResiduals;
    sampleInfo.etaTotals = etaTotals;
    sampleInfo.etaResidualJumpTotals = etaResidualJumpTotals;
    sampleInfo.etaInitialDataTotals = etaInitialDataTotals;
    sampleInfo.etaGrowth = etaGrowth;
    sampleInfo.markedCounts = markedCounts;
    sampleInfo.addedElems = addedElems;
    sampleInfo.periodicAddedElems = periodicAddedElems;
    sampleInfo.completionParents = completionParents;
    sampleInfo.minAnglesDeg = minAnglesDeg;
    sampleInfo.p05AnglesDeg = p05AnglesDeg;
    sampleInfo.numNodes = size(node,1);
    sampleInfo.numElems = size(elem,1);
    sampleInfo.reducedDofs = dofs.reducedDofs;
    sampleInfo.freeDofs = dofs.freeDofs;
    sampleInfo.rawMaxGeneration = max(rawGeneration);
    sampleInfo.numElementsGenerationAboveMaxTarget = ...
        nnz(rawGeneration>cfg.maxTargetGeneration);
    sampleInfo.uMax = max(abs(uFinal));
    sampleInfo.uL2 = finalDiag.uL2;
    sampleInfo.periodicMismatch = finalDiag.periodicMismatch;
    sampleInfo.targetScoreCounts = histcounts(double(scoreGrid(:)), ...
        -0.5:1:(cfg.maxTargetGeneration+0.5));
    sampleInfo.targetScoreMin = min(scoreGrid(:));
    sampleInfo.targetScoreMax = max(scoreGrid(:));
    sampleInfo.message = 'ok';
    if ~sampleInfo.allNewtonConverged
        sampleInfo.message = 'finite nonconverged Newton iterate retained';
    end
    sampleInfo.timeSec = toc(timer);

    result.success = true;
    result.stage = 'done';
    result.message = sampleInfo.message;
    result.elapsedSec = sampleInfo.timeSec;
    result.scoreGrid = scoreGrid;
    result.solutionGrid = solutionGrid;
    result.node = node;
    result.elem = elem;
    result.uFinal = uFinal;
    result.u0fun = u0fun;
    result.ffun = ffun;
    result.info = sampleInfo;
catch ME
    if ~cfg.skipNonfiniteSamples || ...
            ~strcmp(ME.identifier,'NOEM:NonfiniteCandidate')
        rethrow(ME);
    end
    result.success = false;
    result.stage = currentStage;
    result.message = ME.message;
    result.elapsedSec = toc(timer);
end
end


function require_finite_array(A,name)
%REQUIRE_FINITE_ARRAY Reject a candidate when a required array has NaN/Inf.
    if isempty(A) || any(~isfinite(double(A(:))))
        error('NOEM:NonfiniteCandidate','%s contains NaN or Inf.',name);
    end
end


function require_finite_scalar(value,name)
%REQUIRE_FINITE_SCALAR Reject a candidate when a required scalar is NaN/Inf.
    if ~isscalar(value) || ~isfinite(double(value))
        error('NOEM:NonfiniteCandidate','%s is NaN or Inf.',name);
    end
end


function save_rejection_log(fileName,rejectedSamples, ...
        attemptCount,acceptedCount,cfg,rngState)
%SAVE_REJECTION_LOG Persist rejected attempt IDs and random coefficients.
    fileName = char(fileName);
    outFolder = fileparts(fileName);
    if ~isempty(outFolder) && ~exist(outFolder,'dir')
        mkdir(outFolder);
    end

    rejectedAttemptIds = zeros(numel(rejectedSamples),1,'uint32'); %#ok<NASGU>
    rejectedCandidateSlots = zeros(numel(rejectedSamples),1,'uint32'); %#ok<NASGU>
    rejectedStages = cell(numel(rejectedSamples),1); %#ok<NASGU>
    rejectedReasons = cell(numel(rejectedSamples),1); %#ok<NASGU>
    if ~isempty(rejectedSamples)
        rejectedAttemptIds = uint32([rejectedSamples.attempt].');
        rejectedCandidateSlots = uint32([rejectedSamples.candidateSlot].');
        rejectedStages = {rejectedSamples.stage}.';
        rejectedReasons = {rejectedSamples.reason}.';
    end
    save(fileName,'rejectedSamples','rejectedAttemptIds', ...
        'rejectedCandidateSlots','rejectedStages','rejectedReasons', ...
        'attemptCount','acceptedCount','cfg','rngState','-v7.3');
end


%% ========================================================================
%                           Checkpoint utilities
% ========================================================================

function fileName = checkpoint_file_for_count(cfg,nSamples)
    fileName = fullfile(cfg.outDir,sprintf( ...
        'burgers_%d.mat', ...
        nSamples));
end


function assert_burgers_checkpoint_compatible(cfg,oldCfg)
    fields = {'nu','nMacro','refineCycles','theta', ...
        'includeInitialDataTerm','estimatorVersion', ...
        'grfModes','grfGamma','grfShift','grfPower', ...
        'forcingModes','forcingGamma','forcingShift','forcingPower', ...
        'queryNx','queryNt','maxTargetGeneration', ...
        'queryUseConservativeEdgeValue'};
    for k = 1:numel(fields)
        f = fields{k};
        if ~isfield(oldCfg,f) || ~isequaln(cfg.(f),oldCfg.(f))
            error('Checkpoint is incompatible with cfg.%s.',f);
        end
    end
end


function fileName = find_latest_checkpoint_file(cfg)
    fileName = '';
    counts = sort(unique(double(cfg.checkpointSamples(:))));
    for k = numel(counts):-1:1
        candidate = checkpoint_file_for_count(cfg,counts(k));
        if exist(candidate,'file')==2
            fileName = candidate;
            return;
        end
    end
end


function text = next_checkpoint_string(cfg,currentSample)
    counts = sort(unique(double(cfg.checkpointSamples(:))));
    next = counts(counts>currentSample);
    if isempty(next)
        text = 'none';
    else
        text = sprintf('%d',next(1));
    end
end


function stage = infer_failure_stage( ...
        completedRefineCycles,stageAttempted,cfg)
    if completedRefineCycles<cfg.refineCycles
        stage = sprintf('AFEM cycle %d',completedRefineCycles+1);
    elseif ~stageAttempted(end)
        stage = 'final solve';
    else
        stage = 'postprocessing';
    end
end


%% ========================================================================
%                         Periodic NVB startup test
% ========================================================================
function run_nvb_self_test(cfg)
    testCfg = cfg;
    testCfg.nvbMaxCompletionSteps = max(cfg.nvbMaxCompletionSteps,50);
    testCfg.periodicCompletionMax = max(cfg.periodicCompletionMax,50);

    [node,elem,A0] = make_uniform_spacetime_mesh(4,testCfg);
    elem = nvb_label_initial_mesh(node,elem);
    assert_periodic_boundary_match(node,elem,testCfg,'initial self-test mesh');

    markedSets = { ...
        [5;6;17], ...
        [2;9;15;24], ...
        [1;3;7;11;19]};

    for k = 1:numel(markedSets)
        mk = markedSets{k};
        mk = mk(mk<=size(elem,1));
        [node,elem] = nvb_refine_conforming_periodic( ...
            node,elem,mk,testCfg);
        check_mesh_valid(node,elem,sprintf('periodic NVB self-test %d',k));
        assert_periodic_boundary_match( ...
            node,elem,testCfg,sprintf('periodic NVB self-test %d',k));
        element_generation_from_area_local(node,elem,A0);
        Q = mesh_angle_quality(node,elem);
        enforce_mesh_quality(Q,testCfg, ...
            sprintf('periodic NVB self-test %d',k));
        assert_no_hanging_nodes_small(node,elem,1e-11);
    end

    fprintf(['Periodic NVB startup self-test passed: nodes=%d, ', ...
             'elems=%d, minAngle=%.3f deg\n'], ...
        size(node,1),size(elem,1),Q.minAngleDeg);
end

function [u0fun,icSample,ffun] = sample_initial_condition( ...
        cfg,grf_modes,grf_spectral_std,forcing_modes,forcing_spectral_std)
%SAMPLE_INITIAL_CONDITION
% Draw and return the exact random variables defining
%
%   u0(x) = -a*sin(pi*(x+b))
%           + sum_k sigma_k[xi_k^c cos(k*pi*x)+xi_k^s sin(k*pi*x)].

    a = cfg.backboneAmplitudeMin + ...
        (cfg.backboneAmplitudeMax-cfg.backboneAmplitudeMin)*rand();
    b = cfg.backboneShiftMin + ...
        (cfg.backboneShiftMax-cfg.backboneShiftMin)*rand();

    xiCos = randn(cfg.grfModes,1);
    xiSin = randn(cfg.grfModes,1);
    forcingXiCos = randn(cfg.forcingModes,1);
    forcingXiSin = randn(cfg.forcingModes,1);

    icSample.sineAmplitude = a;
    icSample.sineShift = b;
    icSample.xiCos = xiCos;
    icSample.xiSin = xiSin;
    icSample.forcingXiCos = forcingXiCos;
    icSample.forcingXiSin = forcingXiSin;

    u0fun = @(x) evaluate_initial_condition_from_random_variables( ...
        x,a,b,xiCos,xiSin,grf_modes,grf_spectral_std);
    ffun = @(x) evaluate_periodic_grf( ...
        x,forcingXiCos,forcingXiSin,forcing_modes,forcing_spectral_std);
end

function value = evaluate_periodic_grf(x,xiCos,xiSin,modes,spectralStd)
    originalSize=size(x); x=double(x(:)); k=double(modes(:));
    value=cos(pi*x*k.')*(spectralStd(:).*xiCos(:)) + ...
        sin(pi*x*k.')*(spectralStd(:).*xiSin(:));
    value=reshape(value,originalSize);
end


function u = evaluate_initial_condition_from_random_variables( ...
        x,a,b,xiCos,xiSin,grf_modes,grf_spectral_std)
%EVALUATE_INITIAL_CONDITION_FROM_RANDOM_VARIABLES
% Reconstruct the same initial condition exactly at arbitrary x.

    originalSize = size(x);
    x = double(x(:));
    k = double(grf_modes(:));

    g = cos(x*(pi*k.'))*(grf_spectral_std(:).*xiCos(:)) + ...
        sin(x*(pi*k.'))*(grf_spectral_std(:).*xiSin(:));

    u = -a*sin(pi*(x+b)) + g;
    u = reshape(u,originalSize);
end


function print_warning_if_needed(diagNow,ninfo,etaGrowth,cfg,tag)
%PRINT_WARNING_IF_NEEDED
% Match the one-sample code: diagnostics produce warnings only.
% Actual NaN/Inf, mesh, or Newton failures are still caught elsewhere.

    if nargin<5
        tag='sample';
    end

    if ninfo.finalResidual > cfg.maxRelResidualWarn
        warning('%s: Newton residual is relatively large: %.3e.', ...
            tag,ninfo.finalResidual);
    end

    if diagNow.relResidual > cfg.maxRelResidualWarn
        warning('%s: relative residual is relatively large: %.3e.', ...
            tag,diagNow.relResidual);
    end

    if diagNow.uMax > cfg.maxAbsUWarn
        warning('%s: max|u| is large: %.3e.',tag,diagNow.uMax);
    end

    if isfinite(etaGrowth) && etaGrowth > cfg.maxEtaGrowthWarn
        warning('%s: estimator grew by a factor %.3e.',tag,etaGrowth);
    end
end


function ref = solve_burgers_fourier_reference(u0fun,ffun,cfg)
% Fourier pseudo-spectral discretization in x and ETDRK4 in time.
% The nonlinear derivative is evaluated in conservative form
%       -0.5 * d_x(u^2),
% with a two-thirds de-aliasing filter.

    N = cfg.NxRefSpectral;
    if mod(N,2) ~= 0
        error('cfg.NxRefSpectral must be even.');
    end

    Lx = cfg.xmax-cfg.xmin;
    x = cfg.xmin + Lx*(0:N-1)'/N;
    u0 = u0fun(x);
    forcingHat = fft(ffun(x));

    modes = [0:N/2, -N/2+1:-1].';
    kLap = (2*pi/Lx)*modes;
    kDer = kLap;
    kDer(N/2+1) = 0;  % derivative of the Nyquist mode is set to zero

    cutoff = floor(cfg.dealiasFraction*(N/2));
    dealiasMask = abs(modes) <= cutoff;

    Lop = -cfg.nu*(kLap.^2);
    dt = cfg.refDt;
    totalStepsReal = (cfg.tmax-cfg.tmin)/dt;
    totalSteps = round(totalStepsReal);
    if abs(totalSteps-totalStepsReal) > 1e-10
        error('cfg.refDt must divide the total time interval exactly.');
    end

    nSaveIntervals = cfg.NtRefSpectral-1;
    saveEveryReal = totalSteps/nSaveIntervals;
    saveEvery = round(saveEveryReal);
    if abs(saveEvery-saveEveryReal) > 1e-10
        error(['The ETDRK4 step count must be divisible by ', ...
               'cfg.NtRefSpectral-1. Change cfg.refDt or NtRefSpectral.']);
    end

    E = exp(dt*Lop);
    E2 = exp(dt*Lop/2);

    % Complex-contour coefficients for ETDRK4.
    M = 32;
    r = exp(1i*pi*((1:M)-0.5)/M);
    LR = dt*Lop(:,ones(M,1)) + r(ones(N,1),:);
    Q  = dt*real(mean((exp(LR/2)-1)./LR,2));
    f1 = dt*real(mean((-4-LR+exp(LR).*(4-3*LR+LR.^2))./LR.^3,2));
    f2 = dt*real(mean((2+LR+exp(LR).*(-2+LR))./LR.^3,2));
    f3 = dt*real(mean((-4-3*LR-LR.^2+exp(LR).*(4-LR))./LR.^3,2));

    v = fft(u0);
    U = zeros(cfg.NtRefSpectral, N+1);
    tSave = linspace(cfg.tmin,cfg.tmax,cfg.NtRefSpectral).';
    U(1,:) = [u0(:).', u0(1)];
    saveId = 2;

    for step = 1:totalSteps
        Nv = burgers_fourier_nonlinear(v, kDer, dealiasMask)+forcingHat;
        a = E2.*v + Q.*Nv;
        Na = burgers_fourier_nonlinear(a, kDer, dealiasMask)+forcingHat;
        b = E2.*v + Q.*Na;
        Nb = burgers_fourier_nonlinear(b, kDer, dealiasMask)+forcingHat;
        c = E2.*a + Q.*(2*Nb-Nv);
        Nc = burgers_fourier_nonlinear(c, kDer, dealiasMask)+forcingHat;
        v = E.*v + f1.*Nv + 2*f2.*(Na+Nb) + f3.*Nc;

        % Remove only roundoff-level imaginary drift in the physical field.
        if mod(step,saveEvery) == 0
            uNow = real(ifft(v));
            U(saveId,:) = [uNow(:).', uNow(1)];
            saveId = saveId+1;
        end
    end

    if saveId ~= cfg.NtRefSpectral+1
        error('Internal spectral snapshot count mismatch.');
    end

    ref.x = [x; cfg.xmax];
    ref.t = tSave;
    ref.U = U;
    ref.N = N;
    ref.dt = dt;
    ref.method = 'Periodic Fourier pseudo-spectral ETDRK4 with 2/3 dealiasing';
    ref.note = 'High-resolution numerical reference, not a closed-form exact solution';
end


function Nv = burgers_fourier_nonlinear(v, kDer, dealiasMask)
    u = real(ifft(v));
    Nv = -0.5i*kDer.*fft(u.^2);
    Nv(~dealiasMask) = 0;
end

%% ========================================================================
%                              Mesh creation
% ========================================================================


function [node, elem, A0] = make_uniform_spacetime_mesh(n, cfg)
    xg = linspace(cfg.xmin, cfg.xmax, n+1);
    tg = linspace(cfg.tmin, cfg.tmax, n+1);
    [XX, TT] = meshgrid(xg, tg);
    node = [XX(:), TT(:)];

    id = @(i,j) j*(n+1)+i+1;
    elem = zeros(2*n*n,3);
    cnt = 0;
    for j = 0:n-1
        for i = 0:n-1
            n00 = id(i,  j);
            n10 = id(i+1,j);
            n01 = id(i,  j+1);
            n11 = id(i+1,j+1);
            cnt = cnt+1; elem(cnt,:) = [n00,n10,n11];
            cnt = cnt+1; elem(cnt,:) = [n00,n11,n01];
        end
    end
    A0 = ((cfg.xmax-cfg.xmin)/n)*((cfg.tmax-cfg.tmin)/n)/2;
end

%% ========================================================================
%                    Periodic algebraic identification
% ========================================================================


function map = build_periodic_reduction(node, cfg)
% Build P such that u_full = P*u_reduced.  Right-boundary nodes are mapped
% to the matching left-boundary nodes at the same time coordinate.

    N = size(node,1);
    tol = periodic_tolerance(cfg);
    x = node(:,1);
    t = node(:,2);

    left = find(abs(x-cfg.xmin) < tol);
    right = find(abs(x-cfg.xmax) < tol);
    [tLeft, orderLeft] = sort(t(left));
    [tRight, orderRight] = sort(t(right));
    left = left(orderLeft);
    right = right(orderRight);

    if numel(left) ~= numel(right) || ...
            max(abs(tLeft-tRight)) > 20*tol
        error(['Periodic boundary node sets do not match. ', ...
               'Run periodic NVB completion before solving.']);
    end

    master = (1:N).';
    master(right) = left;
    [~,~,rid] = unique(master);
    nReduced = max(rid);
    P = sparse((1:N).',rid,1,N,nReduced);
    representative = accumarray(rid,(1:N).',[],@min);

    initFull = find(abs(t-cfg.tmin) < tol);
    fixedReduced = unique(rid(initFull));
    allReduced = (1:nReduced).';
    freeReduced = setdiff(allReduced,fixedReduced);

    map.P = P;
    map.rid = rid;
    map.representative = representative;
    map.nReduced = nReduced;
    map.fixedReduced = fixedReduced;
    map.freeReduced = freeReduced;
    map.leftNodes = left;
    map.rightNodes = right;
end


function counts = periodic_dof_counts(node, cfg)
    map = build_periodic_reduction(node,cfg);
    counts.totalNodes = size(node,1);
    counts.reducedDofs = map.nReduced;
    counts.fixedDofs = numel(map.fixedReduced);
    counts.freeDofs = numel(map.freeReduced);
end


function tol = periodic_tolerance(cfg)
    tol = 1e-10*max([1,abs(cfg.xmin),abs(cfg.xmax), ...
        abs(cfg.tmin),abs(cfg.tmax)]);
end

%% ========================================================================
%               Periodic nonlinear space-time FEM solver
% ========================================================================


function [uFull,ninfo] = solve_burgers_newton_st_periodic( ...
        node,elem,u0fun,ffun,cfg,u_init)
%SOLVE_BURGERS_NEWTON_ST_PERIODIC
% Damped Newton solve with periodic identification.
%
% Unlike the original generator, this routine never rejects a sample merely
% because Newton reaches its iteration limit or the line search stalls.
% It returns the last finite accepted iterate with ninfo.converged=false.
% Truly nonfinite assembly failures still propagate to the outer sample
% handler, which saves the latest earlier valid state.

    map = build_periodic_reduction(node,cfg);
    P = map.P;
    rep = map.representative;
    free = map.freeReduced;
    fixed = map.fixedReduced;

    N = size(node,1);
    x = node(:,1);
    t = node(:,2);
    tol = periodic_tolerance(cfg);

    gFull = zeros(N,1);
    initMask = abs(t-cfg.tmin)<tol;
    gFull(initMask) = u0fun(x(initMask));

    gRed = zeros(map.nReduced,1);
    gRed(fixed) = gFull(rep(fixed));

    if nargin<5 || isempty(u_init) || numel(u_init)~=N || ...
            any(~isfinite(u_init(:)))
        initialFull = u0fun(x);
    else
        initialFull = double(u_init(:));
    end

    uRed = initialFull(rep);
    uRed(fixed) = gRed(fixed);
    uFull = P*uRed;

    [Rfull,Jfull] = assemble_burgers_res_jac( ...
        node,elem,uFull,ffun,cfg.nu);
    Rred = P.'*Rfull;
    Jred = P.'*Jfull*P;

    initialResidual = norm(Rred(free))/sqrt(max(numel(free),1));
    target = max(cfg.newtonTol, ...
        cfg.newtonRelTol*initialResidual);

    ninfo.initialResidual = initialResidual;
    ninfo.targetResidual = target;
    ninfo.acceptedSteps = zeros(0,1);
    ninfo.regularization = zeros(0,1);
    ninfo.residualHistory = zeros(0,1);
    ninfo.converged = false;
    ninfo.stalled = false;
    ninfo.iter = 0;
    ninfo.finalResidual = initialResidual;
    ninfo.termination = 'not_started';

    if isempty(free)
        ninfo.converged = true;
        ninfo.termination = 'no_free_dofs';
        ninfo.finalResidual = 0;
        uFull = P*uRed;
        return;
    end

    for it = 1:cfg.newtonMaxIt
        residualVector = Rred(free);
        resNorm = norm(residualVector)/sqrt(max(numel(free),1));
        ninfo.residualHistory(end+1,1) = resNorm; %#ok<AGROW>

        if cfg.newtonVerbose
            fprintf('      Newton %02d residual %.3e\n',it-1,resNorm);
        end

        if ~isfinite(resNorm)
            ninfo.iter = it-1;
            ninfo.finalResidual = resNorm;
            ninfo.termination = 'nonfinite_residual';
            uFull = P*uRed;
            return;
        end

        if resNorm<=target
            ninfo.iter = it-1;
            ninfo.finalResidual = resNorm;
            ninfo.converged = true;
            ninfo.termination = 'converged';
            uFull = P*uRed;
            return;
        end

        A = Jred(free,free);
        rhs = -residualVector;
        accepted = false;
        baseNorm = norm(residualVector);

        % The best trial is retained only if it is finite and improves the
        % residual.  Since every accepted step is residual-decreasing, the
        % current iterate is already the best accepted iterate so far.
        bestNorm = baseNorm;
        bestRed = uRed;
        bestStep = 0;
        bestMu = NaN;

        matrixScale = max(1,norm(A,1));
        baseMu = max(cfg.newtonRegularizationBase*matrixScale, ...
            eps(matrixScale));

        for regTry = 0:cfg.newtonRegularizationTrials
            if regTry==0
                mu = 0;
            else
                mu = baseMu*10^(regTry-1);
            end

            Atry = A;
            if mu>0
                Atry = Atry+mu*speye(size(Atry));
            end

            try
                duFree = Atry\rhs;
            catch
                continue;
            end
            if any(~isfinite(duFree))
                continue;
            end

            maxAllowed = cfg.newtonMaxUpdateFactor* ...
                max(1,max(abs(uRed(free))));
            duInf = norm(duFree,inf);
            if duInf>maxAllowed
                duFree = duFree*(maxAllowed/duInf);
            end

            if cfg.newtonLineSearch
                maxLS = cfg.newtonLineSearchMax;
            else
                maxLS = 0;
            end

            for ls = 0:maxLS
                step = 2^(-ls);
                trialRed = uRed;
                trialRed(free) = uRed(free)+step*duFree;
                trialRed(fixed) = gRed(fixed);
                trialFull = P*trialRed;

                try
                    RtrialFull = assemble_burgers_res_only( ...
                        node,elem,trialFull,ffun,cfg.nu);
                    RtrialRed = P.'*RtrialFull;
                    trialNorm = norm(RtrialRed(free));
                catch
                    trialNorm = Inf;
                end

                if isfinite(trialNorm) && trialNorm<bestNorm
                    bestNorm = trialNorm;
                    bestRed = trialRed;
                    bestStep = step;
                    bestMu = mu;
                end

                if isfinite(trialNorm) && ...
                        trialNorm<=(1-1e-4*step)*baseNorm
                    uRed = trialRed;
                    Rred = RtrialRed;
                    accepted = true;
                    ninfo.acceptedSteps(end+1,1) = step; %#ok<AGROW>
                    ninfo.regularization(end+1,1) = mu; %#ok<AGROW>
                    break;
                end
            end

            if accepted
                break;
            end
        end

        if ~accepted && bestNorm<baseNorm*(1-1e-12)
            uRed = bestRed;
            uFull = P*uRed;
            Rfull = assemble_burgers_res_only( ...
                node,elem,uFull,ffun,cfg.nu);
            Rred = P.'*Rfull;
            accepted = true;
            ninfo.acceptedSteps(end+1,1) = bestStep; %#ok<AGROW>
            ninfo.regularization(end+1,1) = bestMu; %#ok<AGROW>
        end

        if ~accepted
            % Keep and return the current finite iterate instead of throwing
            % an error that would delete/replace the sampled initial data.
            ninfo.iter = it-1;
            ninfo.finalResidual = resNorm;
            ninfo.stalled = true;
            ninfo.termination = 'line_search_stalled';
            uFull = P*uRed;
            return;
        end

        uFull = P*uRed;
        [Rfull,Jfull] = assemble_burgers_res_jac( ...
            node,elem,uFull,ffun,cfg.nu);
        Rred = P.'*Rfull;
        Jred = P.'*Jfull*P;
    end

    finalResidual = norm(Rred(free))/sqrt(max(numel(free),1));
    ninfo.iter = cfg.newtonMaxIt;
    ninfo.finalResidual = finalResidual;
    ninfo.converged = isfinite(finalResidual) && ...
        finalResidual<=target;

    if ninfo.converged
        ninfo.termination = 'converged_at_iteration_limit';
    else
        ninfo.termination = 'maximum_iterations';
    end
    uFull = P*uRed;
end


function [R,J] = assemble_burgers_res_jac(node,elem,u,ffun,nu)
% Vectorized P1 space-time residual and Jacobian assembly.

    N = size(node,1);
    NT = size(elem,1);

    p1 = node(elem(:,1),:);
    p2 = node(elem(:,2),:);
    p3 = node(elem(:,3),:);
    detJ = (p2(:,1)-p1(:,1)).*(p3(:,2)-p1(:,2)) - ...
           (p3(:,1)-p1(:,1)).*(p2(:,2)-p1(:,2));
    area = 0.5*abs(detJ);

    valid = area>1e-15;
    if ~all(valid)
        elem = elem(valid,:);
        p1 = p1(valid,:); p2 = p2(valid,:); p3 = p3(valid,:);
        detJ = detJ(valid); area = area(valid);
        NT = size(elem,1);
    end

    dphidx = zeros(NT,3);
    dphidt = zeros(NT,3);
    dphidx(:,1) = (p2(:,2)-p3(:,2))./detJ;
    dphidx(:,2) = (p3(:,2)-p1(:,2))./detJ;
    dphidx(:,3) = (p1(:,2)-p2(:,2))./detJ;
    dphidt(:,1) = (p3(:,1)-p2(:,1))./detJ;
    dphidt(:,2) = (p1(:,1)-p3(:,1))./detJ;
    dphidt(:,3) = (p2(:,1)-p1(:,1))./detJ;

    Ue = u(elem);
    ux = sum(Ue.*dphidx,2);
    ut = sum(Ue.*dphidt,2);

    [lambda,w] = tri_quad_3();
    Uq = Ue*lambda.';
    Re = zeros(NT,3);
    Je = zeros(NT,9);

    for q = 1:3
        phi = lambda(q,:);
        uq = Uq(:,q);
        xq = phi(1)*p1(:,1)+phi(2)*p2(:,1)+phi(3)*p3(:,1);
        strong = ut+uq.*ux-ffun(xq);
        weight = area*w(q);

        for aa = 1:3
            Re(:,aa) = Re(:,aa)+weight.*( ...
                strong*phi(aa)+nu*ux.*dphidx(:,aa));
            for bb = 1:3
                col = (aa-1)*3+bb;
                dstrong = dphidt(:,bb)+phi(bb)*ux+uq.*dphidx(:,bb);
                Je(:,col) = Je(:,col)+weight.*( ...
                    dstrong*phi(aa)+nu*dphidx(:,bb).*dphidx(:,aa));
            end
        end
    end

    R = accumarray(elem(:),Re(:),[N,1],@sum,0);
    I = zeros(NT,9);
    JJ = zeros(NT,9);
    col = 0;
    for aa = 1:3
        for bb = 1:3
            col = col+1;
            I(:,col) = elem(:,aa);
            JJ(:,col) = elem(:,bb);
        end
    end
    J = sparse(I(:),JJ(:),Je(:),N,N);
end


function R = assemble_burgers_res_only(node,elem,u,ffun,nu)
    N = size(node,1);
    p1 = node(elem(:,1),:);
    p2 = node(elem(:,2),:);
    p3 = node(elem(:,3),:);
    detJ = (p2(:,1)-p1(:,1)).*(p3(:,2)-p1(:,2)) - ...
           (p3(:,1)-p1(:,1)).*(p2(:,2)-p1(:,2));
    area = 0.5*abs(detJ);

    valid = area>1e-15;
    if ~all(valid)
        elem = elem(valid,:);
        p1 = p1(valid,:); p2 = p2(valid,:); p3 = p3(valid,:);
        detJ = detJ(valid); area = area(valid);
    end
    NT = size(elem,1);

    dphidx = zeros(NT,3);
    dphidt = zeros(NT,3);
    dphidx(:,1) = (p2(:,2)-p3(:,2))./detJ;
    dphidx(:,2) = (p3(:,2)-p1(:,2))./detJ;
    dphidx(:,3) = (p1(:,2)-p2(:,2))./detJ;
    dphidt(:,1) = (p3(:,1)-p2(:,1))./detJ;
    dphidt(:,2) = (p1(:,1)-p3(:,1))./detJ;
    dphidt(:,3) = (p2(:,1)-p1(:,1))./detJ;

    Ue = u(elem);
    ux = sum(Ue.*dphidx,2);
    ut = sum(Ue.*dphidt,2);
    [lambda,w] = tri_quad_3();
    Uq = Ue*lambda.';
    Re = zeros(NT,3);

    for q = 1:3
        phi = lambda(q,:);
        uq = Uq(:,q);
        xq = phi(1)*p1(:,1)+phi(2)*p2(:,1)+phi(3)*p3(:,1);
        strong = ut+uq.*ux-ffun(xq);
        weight = area*w(q);
        for aa = 1:3
            Re(:,aa) = Re(:,aa)+weight.*( ...
                strong*phi(aa)+nu*ux.*dphidx(:,aa));
        end
    end
    R = accumarray(elem(:),Re(:),[N,1],@sum,0);
end

%% ========================================================================
%                    Residual indicator and marking
% ========================================================================


function [eta2,parts] = residual_indicator_burgers_st_periodic( ...
    node,elem,u,u0fun,ffun,cfg)
%RESIDUAL_INDICATOR_BURGERS_ST_PERIODIC
% Vectorized space-time residual indicator including interior diffusion-flux
% jumps and the periodic x-seam jump.

    NT = size(elem,1);

    p1 = node(elem(:,1),:);
    p2 = node(elem(:,2),:);
    p3 = node(elem(:,3),:);

    detJ = (p2(:,1)-p1(:,1)).*(p3(:,2)-p1(:,2)) - ...
           (p3(:,1)-p1(:,1)).*(p2(:,2)-p1(:,2));
    area = 0.5*abs(detJ);

    if any(area<=1e-15)
        error('Residual estimator encountered degenerate triangles.');
    end

    dphidx = zeros(NT,3);
    dphidt = zeros(NT,3);

    dphidx(:,1) = (p2(:,2)-p3(:,2))./detJ;
    dphidx(:,2) = (p3(:,2)-p1(:,2))./detJ;
    dphidx(:,3) = (p1(:,2)-p2(:,2))./detJ;

    dphidt(:,1) = (p3(:,1)-p2(:,1))./detJ;
    dphidt(:,2) = (p1(:,1)-p3(:,1))./detJ;
    dphidt(:,3) = (p2(:,1)-p1(:,1))./detJ;

    Ue = u(elem);
    uxElem = sum(Ue.*dphidx,2);
    utElem = sum(Ue.*dphidt,2);

    [lambda,w] = tri_quad_3();
    Uq = Ue*lambda.';
    residualQ = zeros(NT,size(lambda,1));
    for q=1:size(lambda,1)
        xq=lambda(q,1)*p1(:,1)+lambda(q,2)*p2(:,1)+lambda(q,3)*p3(:,1);
        residualQ(:,q)=utElem+Uq(:,q).*uxElem-ffun(xq);
    end

    l12 = sqrt(sum((p1-p2).^2,2));
    l23 = sqrt(sum((p2-p3).^2,2));
    l31 = sqrt(sum((p3-p1).^2,2));
    hK = max([l12,l23,l31],[],2);

    volume = area.*sum(residualQ.^2.*w.',2);
    eta2 = hK.^2.*volume;

    % Interior edge jumps.
    allEdges = [elem(:,[1,2]);elem(:,[2,3]);elem(:,[3,1])];
    owners = [(1:NT)';(1:NT)';(1:NT)'];
    sortedEdges = sort(allEdges,2);

    [uniqueEdges,~,ic] = unique(sortedEdges,'rows');
    multiplicity = accumarray(ic,1);
    ownerMin = accumarray(ic,owners,[],@min);
    ownerMax = accumarray(ic,owners,[],@max);

    interior = multiplicity==2;
    if any(interior)
        edgeNodes = uniqueEdges(interior,:);
        K1 = ownerMin(interior);
        K2 = ownerMax(interior);

        edgeVec = node(edgeNodes(:,2),:) - node(edgeNodes(:,1),:);
        hE = sqrt(sum(edgeVec.^2,2));
        normalX = edgeVec(:,2)./max(hE,realmin);

        jump = cfg.nu*(uxElem(K1)-uxElem(K2)).*normalX;
        contribution = 0.5*hE.^2.*jump.^2;

        eta2 = eta2 + accumarray( ...
            [K1;K2],[contribution;contribution],[NT,1],@sum,0);
    end

    % Periodic seam jump.
    [~,leftOwner,leftKey] = periodic_side_edges( ...
        node,elem,cfg,'left');
    [~,rightOwner,rightKey] = periodic_side_edges( ...
        node,elem,cfg,'right');

    if size(leftKey,1)~=size(rightKey,1) || ...
            (~isempty(leftKey) && ...
             any(abs(leftKey(:)-rightKey(:))> ...
                 50*periodic_tolerance(cfg)))
        error('Periodic boundary edge partitions do not match in estimator.');
    end

    if ~isempty(leftOwner)
        hE = leftKey(:,2)-leftKey(:,1);
        jump = cfg.nu*(uxElem(leftOwner)-uxElem(rightOwner));
        contribution = 0.5*hE.^2.*jump.^2;

        eta2 = eta2 + accumarray( ...
            [leftOwner;rightOwner], ...
            [contribution;contribution],[NT,1],@sum,0);
    end

    if any(~isfinite(eta2))
        error('NOEM:NonfiniteCandidate', ...
            'Burgers residual/jump indicator contains NaN or Inf.');
    end
    eta2(eta2<0) = 0;

    parts = struct();
    parts.residualJump = eta2;
    parts.initialData = zeros(NT,1);

    % Initial-data trace error on t=0: ||u0-I_h u0||_{L2(E)}^2.
    allInitialEdges = [ ...
        elem(:,[1,2]); elem(:,[2,3]); elem(:,[3,1])];
    allInitialOwners = repmat((1:NT)',3,1);
    tolInitial = 50*periodic_tolerance(cfg);
    onInitial = ...
        abs(node(allInitialEdges(:,1),2)-cfg.tmin)<tolInitial & ...
        abs(node(allInitialEdges(:,2),2)-cfg.tmin)<tolInitial;
    initialEdges = allInitialEdges(onInitial,:);
    initialOwners = allInitialOwners(onInitial);

    if ~isempty(initialEdges)
        x1 = node(initialEdges(:,1),1);
        x2 = node(initialEdges(:,2),1);
        hE = abs(x2-x1);
        gaussXi = [-sqrt(3/5),0,sqrt(3/5)];
        gaussW = [5/9,8/9,5/9];
        u1 = u0fun(x1);
        u2 = u0fun(x2);
        edgeContribution = zeros(size(initialOwners));
        for qInitial = 1:3
            lambdaInitial = 0.5*(gaussXi(qInitial)+1);
            xq = (1-lambdaInitial).*x1 + lambdaInitial.*x2;
            interpolationError = u0fun(xq) - ...
                ((1-lambdaInitial).*u1 + lambdaInitial.*u2);
            edgeContribution = edgeContribution + ...
                0.5*hE*gaussW(qInitial).*interpolationError.^2;
        end
        if any(~isfinite(edgeContribution))
            error('NOEM:NonfiniteCandidate', ...
                'Burgers initial-data indicator contains NaN or Inf.');
        end
        parts.initialData = accumarray( ...
            initialOwners,edgeContribution,[NT,1],@sum,0);
        eta2 = eta2 + parts.initialData;
    end
end



function marked = dorfler_marking(eta2,theta)
    if any(~isfinite(eta2))
        error('NOEM:NonfiniteCandidate', ...
            'Dorfler input indicator contains NaN or Inf.');
    end
    total = sum(eta2);
    marked = false(size(eta2));
    if total <= 0 || ~isfinite(total)
        [~,id] = max(eta2);
        marked(id) = true;
        return;
    end
    [vals,ids] = sort(eta2,'descend');
    m = find(cumsum(vals)>=theta*total,1,'first');
    marked(ids(1:m)) = true;
end

%% ========================================================================
%          Self-contained conforming NVB with periodic completion
% ========================================================================


function elem = nvb_label_initial_mesh(node,elem)
% Store a positive triangle as [z0,z1,z2], where [z1,z2] is its initial
% longest reference edge.

    elem = double(elem);
    for K = 1:size(elem,1)
        v = elem(K,:);
        p = node(v,:);
        if det([p(2,:)-p(1,:);p(3,:)-p(1,:)]) < 0
            v = v([1,3,2]);
            p = node(v,:);
        end
        l23 = sum((p(2,:)-p(3,:)).^2);
        l31 = sum((p(3,:)-p(1,:)).^2);
        l12 = sum((p(1,:)-p(2,:)).^2);
        [~,id] = max([l23,l31,l12]);
        if id == 1
            elem(K,:) = [v(1),v(2),v(3)];
        elseif id == 2
            elem(K,:) = [v(2),v(3),v(1)];
        else
            elem(K,:) = [v(3),v(1),v(2)];
        end
    end
end


function [node,elem,stats] = nvb_refine_conforming_periodic( ...
        node,elem,markedElem,cfg)
    oldElems = size(elem,1);
    [node,elem,localStats] = nvb_refine_conforming_local( ...
        node,elem,markedElem,cfg);
    afterLocal = size(elem,1);

    [node,elem,periodicStats] = enforce_periodic_boundary_partition( ...
        node,elem,cfg);

    stats.localAddedElems = afterLocal-oldElems;
    stats.periodicAddedElems = size(elem,1)-afterLocal;
    stats.totalAddedElems = size(elem,1)-oldElems;
    stats.localStats = localStats;
    stats.periodicStats = periodicStats;
end


function [node,elem,stats] = nvb_refine_conforming_local( ...
        node,elem,markedElem,cfg)
    markedElem = unique(round(markedElem(:)));
    markedElem = markedElem(markedElem>=1 & markedElem<=size(elem,1));
    if isempty(markedElem)
        stats.totalBisectedParents = 0;
        stats.completionSubsteps = 0;
        stats.createdNodes = 0;
        return;
    end
    requestedEdges = unique(sort(elem(markedElem,[2,3]),2),'rows');
    [node,elem,stats] = nvb_refine_conforming_edges_local( ...
        node,elem,requestedEdges,cfg);
end


function [node,elem,stats] = nvb_refine_conforming_edges_local( ...
        node,elem,pending,cfg)
% Refine explicitly requested full edges.  Completion first inserts each
% incident triangle's reference edge until every requested edge can be split.

    pending = unique(sort(round(pending),2),'rows');
    stats.totalBisectedParents = 0;
    stats.completionSubsteps = 0;
    stats.createdNodes = 0;
    if isempty(pending)
        return;
    end

    midpointEdges = zeros(0,2);
    midpointIds = zeros(0,1);
    substep = 0;

    while ~isempty(pending)
        substep = substep+1;
        if substep > cfg.nvbMaxCompletionSteps
            error('NVB completion exceeded %d substeps.', ...
                cfg.nvbMaxCompletionSteps);
        end

        changed = true;
        while changed
            NT = size(elem,1);
            e12 = sort(elem(:,[1,2]),2);
            e23 = sort(elem(:,[2,3]),2);
            e31 = sort(elem(:,[3,1]),2);
            allEdges = [e12;e23;e31];
            owner = [(1:NT)';(1:NT)';(1:NT)'];
            hit = ismember(allEdges,pending,'rows');
            incident = unique(owner(hit));
            if isempty(incident)
                changed = false;
                break;
            end
            requiredRef = unique(e23(incident,:),'rows');
            newPending = unique([pending;requiredRef],'rows');
            changed = size(newPending,1)>size(pending,1);
            pending = newPending;
        end

        refEdges = sort(elem(:,[2,3]),2);
        splitMask = ismember(refEdges,pending,'rows');
        splitIds = find(splitMask);
        if isempty(splitIds)
            error('NVB completion stalled with pending edges.');
        end

        splitEdges = unique(refEdges(splitIds,:),'rows');
        [known,locKnown] = ismember(splitEdges,midpointEdges,'rows');
        splitMidIds = zeros(size(splitEdges,1),1);
        if any(known)
            splitMidIds(known) = midpointIds(locKnown(known));
        end

        newMask = ~known;
        if any(newMask)
            newEdges = splitEdges(newMask,:);
            newPts = 0.5*(node(newEdges(:,1),:)+node(newEdges(:,2),:));
            firstId = size(node,1)+1;
            newIds = (firstId:firstId+size(newPts,1)-1).';
            node = [node;newPts]; %#ok<AGROW>
            midpointEdges = [midpointEdges;newEdges]; %#ok<AGROW>
            midpointIds = [midpointIds;newIds]; %#ok<AGROW>
            splitMidIds(newMask) = newIds;
            stats.createdNodes = stats.createdNodes+size(newPts,1);
        end

        [tf,loc] = ismember(refEdges(splitIds,:),splitEdges,'rows');
        if ~all(tf)
            error('Internal NVB midpoint lookup failed.');
        end
        mids = splitMidIds(loc);

        unsplitIds = find(~splitMask);
        newElem = zeros(numel(unsplitIds)+2*numel(splitIds),3);
        ptr = 0;
        if ~isempty(unsplitIds)
            nr = numel(unsplitIds);
            newElem(1:nr,:) = elem(unsplitIds,:);
            ptr = nr;
        end

        z0 = elem(splitIds,1);
        z1 = elem(splitIds,2);
        z2 = elem(splitIds,3);
        child1 = [mids,z0,z1];
        child2 = [mids,z2,z0];
        nr = numel(splitIds);
        newElem(ptr+(1:nr),:) = child1;
        newElem(ptr+nr+(1:nr),:) = child2;
        elem = newElem;

        stats.totalBisectedParents = ...
            stats.totalBisectedParents+numel(splitIds);
        stats.completionSubsteps = substep;

        currentEdges = unique(sort([elem(:,[1,2]); ...
            elem(:,[2,3]);elem(:,[3,1])],2),'rows');
        pending = intersect(pending,currentEdges,'rows','stable');
    end

    check_mesh_valid(node,elem,'conforming NVB mesh');
end


function [node,elem,stats] = enforce_periodic_boundary_partition( ...
        node,elem,cfg)
% Synchronize the dyadic partitions of the left and right boundaries.
% If a time coordinate exists on only one side, the containing edge on the
% opposite side is explicitly requested for NVB bisection.

    stats.iterations = 0;
    stats.requestedBoundaryEdges = 0;
    for it = 1:cfg.periodicCompletionMax
        stats.iterations = it;
        [leftT,rightT] = periodic_boundary_time_sets(node,cfg);
        tol = periodic_tolerance(cfg);
        if numel(leftT)==numel(rightT) && ...
                max(abs(leftT-rightT)) <= 20*tol
            return;
        end

        missingLeft = setdiff_tol(rightT,leftT,20*tol);
        missingRight = setdiff_tol(leftT,rightT,20*tol);
        requested = zeros(0,2);

        for q = 1:numel(missingLeft)
            edge = find_boundary_edge_to_create_time( ...
                node,elem,cfg,'left',missingLeft(q));
            requested = [requested;edge]; %#ok<AGROW>
        end
        for q = 1:numel(missingRight)
            edge = find_boundary_edge_to_create_time( ...
                node,elem,cfg,'right',missingRight(q));
            requested = [requested;edge]; %#ok<AGROW>
        end

        requested = unique(sort(requested,2),'rows');
        if isempty(requested)
            error('Periodic boundary completion stalled.');
        end
        stats.requestedBoundaryEdges = ...
            stats.requestedBoundaryEdges+size(requested,1);
        [node,elem] = nvb_refine_conforming_edges_local( ...
            node,elem,requested,cfg);
    end
    error('Periodic boundary completion exceeded %d iterations.', ...
        cfg.periodicCompletionMax);
end


function values = setdiff_tol(a,b,tol)
    values = zeros(0,1);
    for i = 1:numel(a)
        if isempty(b) || min(abs(b-a(i))) > tol
            values(end+1,1) = a(i); %#ok<AGROW>
        end
    end
end


function edge = find_boundary_edge_to_create_time( ...
        node,elem,cfg,side,targetT)
    [edges,~,keys] = periodic_side_edges(node,elem,cfg,side);
    tol = 50*periodic_tolerance(cfg);
    edge = zeros(0,2);

    % First prefer an edge whose midpoint is exactly the missing dyadic node.
    mid = 0.5*(keys(:,1)+keys(:,2));
    candidates = find(abs(mid-targetT)<=tol);
    if ~isempty(candidates)
        edge = edges(candidates(1),:);
        return;
    end

    % If the opposite side is more than one generation finer, split the
    % containing coarse edge first; the next completion iteration handles
    % the deeper midpoint.
    candidates = find(targetT>keys(:,1)+tol & targetT<keys(:,2)-tol);
    if ~isempty(candidates)
        [~,loc] = max(keys(candidates,2)-keys(candidates,1));
        edge = edges(candidates(loc),:);
        return;
    end

    error('Cannot locate a %s boundary edge containing t=%.16g.', ...
        side,targetT);
end


function [edges,owner,key] = periodic_side_edges(node,elem,cfg,side)
    tol = periodic_tolerance(cfg);
    if strcmpi(side,'left')
        xSide = cfg.xmin;
    elseif strcmpi(side,'right')
        xSide = cfg.xmax;
    else
        error('side must be left or right.');
    end

    NT = size(elem,1);
    allEdges = [elem(:,[1,2]);elem(:,[2,3]);elem(:,[3,1])];
    allOwner = [(1:NT)';(1:NT)';(1:NT)'];
    sortedEdges = sort(allEdges,2);
    [uniqueEdges,~,ic] = unique(sortedEdges,'rows');
    multiplicity = accumarray(ic,1);
    firstOwner = accumarray(ic,allOwner,[],@min);

    boundary = multiplicity==1;
    uniqueEdges = uniqueEdges(boundary,:);
    firstOwner = firstOwner(boundary);
    isSide = abs(node(uniqueEdges(:,1),1)-xSide)<tol & ...
             abs(node(uniqueEdges(:,2),1)-xSide)<tol;
    edges = uniqueEdges(isSide,:);
    owner = firstOwner(isSide);
    t1 = node(edges(:,1),2);
    t2 = node(edges(:,2),2);
    key = [min(t1,t2),max(t1,t2)];
    [key,order] = sortrows(key,[1,2]);
    edges = edges(order,:);
    owner = owner(order);
end


function [leftT,rightT] = periodic_boundary_time_sets(node,cfg)
    tol = periodic_tolerance(cfg);
    leftT = sort(node(abs(node(:,1)-cfg.xmin)<tol,2));
    rightT = sort(node(abs(node(:,1)-cfg.xmax)<tol,2));
end


function assert_periodic_boundary_match(node,elem,cfg,tag)
    [leftT,rightT] = periodic_boundary_time_sets(node,cfg);
    tol = periodic_tolerance(cfg);
    if numel(leftT) ~= numel(rightT) || ...
            max(abs(leftT-rightT)) > 20*tol
        error('%s has unmatched periodic boundary nodes.',tag);
    end

    [~,~,leftKey] = periodic_side_edges(node,elem,cfg,'left');
    [~,~,rightKey] = periodic_side_edges(node,elem,cfg,'right');
    if size(leftKey,1) ~= size(rightKey,1) || ...
            any(abs(leftKey(:)-rightKey(:))>50*tol)
        error('%s has unmatched periodic boundary edges.',tag);
    end
end

%% ========================================================================
%                      Diagnostics and mesh checks
% ========================================================================


function diagNow = compute_solution_diagnostics_periodic( ...
        node,elem,u,u0fun,ffun,cfg,newtonResidual,eta2)
    map = build_periodic_reduction(node,cfg);
    if nargin < 7 || isempty(newtonResidual)
        Rfull = assemble_burgers_res_only(node,elem,u,ffun,cfg.nu);
        Rred = map.P.'*Rfull;
        newtonResidual = norm(Rred(map.freeReduced))/ ...
            sqrt(max(numel(map.freeReduced),1));
    end
    uRed = u(map.representative);
    uRms = norm(uRed(map.freeReduced))/ ...
        sqrt(max(numel(map.freeReduced),1));

    if nargin < 8 || isempty(eta2)
        eta2 = residual_indicator_burgers_st_periodic( ...
            node,elem,u,u0fun,ffun,cfg);
    end
    if any(~isfinite(eta2))
        error('NOEM:NonfiniteCandidate', ...
            'Burgers diagnostic indicator contains NaN or Inf.');
    end
    eta2(eta2<0) = 0;

    t = node(:,2);
    x = node(:,1);
    tol = periodic_tolerance(cfg);
    init = abs(t-cfg.tmin)<tol;

    diagNow.newtonResidual = newtonResidual;
    diagNow.relativeResidual = newtonResidual/(uRms+1e-14);
    diagNow.relResidual = diagNow.relativeResidual;
    diagNow.etaTotal = sqrt(sum(eta2));
    diagNow.uMax = max(abs(u));
    diagNow.uL2 = spacetime_l2_norm_fast(node,elem,u);
    diagNow.periodicMismatch = max(abs( ...
        u(map.leftNodes)-u(map.rightNodes)));
    diagNow.initialMismatch = max(abs(u(init)-u0fun(x(init))));
end


function nrm = spacetime_l2_norm_fast(node,elem,u)
    p1 = node(elem(:,1),:);
    p2 = node(elem(:,2),:);
    p3 = node(elem(:,3),:);
    area = 0.5*abs((p2(:,1)-p1(:,1)).*(p3(:,2)-p1(:,2))- ...
                   (p2(:,2)-p1(:,2)).*(p3(:,1)-p1(:,1)));
    u1 = u(elem(:,1)); u2 = u(elem(:,2)); u3 = u(elem(:,3));
    local = area/6.*(u1.^2+u2.^2+u3.^2+u1.*u2+u2.*u3+u3.*u1);
    nrm = sqrt(max(sum(local),0));
end


function Q = mesh_angle_quality(node,elem)
    p1 = node(elem(:,1),:);
    p2 = node(elem(:,2),:);
    p3 = node(elem(:,3),:);
    aa = sqrt(sum((p2-p3).^2,2));
    bb = sqrt(sum((p1-p3).^2,2));
    cc = sqrt(sum((p1-p2).^2,2));
    cosA = min(max((bb.^2+cc.^2-aa.^2)./(2*bb.*cc),-1),1);
    cosB = min(max((aa.^2+cc.^2-bb.^2)./(2*aa.*cc),-1),1);
    cosC = min(max((aa.^2+bb.^2-cc.^2)./(2*aa.*bb),-1),1);
    angles = [acosd(cosA),acosd(cosB),acosd(cosC)];
    triMin = min(angles,[],2);
    triMin = triMin(isfinite(triMin));
    Q.minAngleDeg = min(triMin);
    Q.p05AngleDeg = simple_percentile_local(triMin,5);
end


function q = simple_percentile_local(x,p)
    x = sort(x(:));
    if isempty(x)
        q = NaN;
        return;
    end
    pos = 1+(numel(x)-1)*p/100;
    lo = floor(pos); hi = ceil(pos);
    if lo == hi
        q = x(lo);
    else
        q = x(lo)+(pos-lo)*(x(hi)-x(lo));
    end
end


function enforce_mesh_quality(Q,cfg,tag)
    if ~isfinite(Q.minAngleDeg) || Q.minAngleDeg<cfg.minAllowedAngleDeg
        error('%s has invalid/small minimum angle %.6f deg.', ...
            tag,Q.minAngleDeg);
    end
end


function check_mesh_valid(node,elem,tag)
    if nargin<3, tag='mesh'; end
    if isempty(node) || isempty(elem)
        error('%s is empty.',tag);
    end
    if size(node,2)~=2 || size(elem,2)~=3
        error('%s has incorrect array dimensions.',tag);
    end
    if any(~isfinite(node(:))) || any(~isfinite(elem(:)))
        error('%s contains NaN or Inf.',tag);
    end
    elem = round(elem);
    if any(elem(:)<1) || any(elem(:)>size(node,1))
        error('%s has invalid node indices.',tag);
    end
    p1 = node(elem(:,1),:);
    p2 = node(elem(:,2),:);
    p3 = node(elem(:,3),:);
    area = 0.5*abs((p2(:,1)-p1(:,1)).*(p3(:,2)-p1(:,2))- ...
                   (p2(:,2)-p1(:,2)).*(p3(:,1)-p1(:,1)));
    if any(area<=1e-14)
        error('%s contains degenerate triangles.',tag);
    end
end


function check_vector_valid(u,n,tag)
    if numel(u)~=n
        error('%s is invalid.',tag);
    end
    if any(~isfinite(u(:)))
        error('NOEM:NonfiniteCandidate','%s contains NaN or Inf.',tag);
    end
end

%% ========================================================================
%                    Geometry and interpolation
% ========================================================================


function [area,dphidx,dphidt] = tri_geom_xt(xe,te)
    areaSigned = 0.5*det([xe(2)-xe(1),te(2)-te(1); ...
                          xe(3)-xe(1),te(3)-te(1)]);
    area = abs(areaSigned);
    if area<=1e-15
        dphidx = zeros(3,1);
        dphidt = zeros(3,1);
        return;
    end
    dphidx = [te(2)-te(3);te(3)-te(1);te(1)-te(2)]/(2*areaSigned);
    dphidt = [xe(3)-xe(2);xe(1)-xe(3);xe(2)-xe(1)]/(2*areaSigned);
end


function area = triangle_area(x,t)
    area = 0.5*abs(det([x(2)-x(1),t(2)-t(1); ...
                        x(3)-x(1),t(3)-t(1)]));
end


function h = max_triangle_edge(node,vid)
    h = max([norm(node(vid(1),:)-node(vid(2),:)), ...
             norm(node(vid(2),:)-node(vid(3),:)), ...
             norm(node(vid(3),:)-node(vid(1),:))]);
end


function [lambda,w] = tri_quad_3()
    lambda = [1/6,1/6,2/3;1/6,2/3,1/6;2/3,1/6,1/6];
    w = [1/3;1/3;1/3];
end


function uNew = interpolate_to_new_nodes(oldNode,oldElem,oldU,newNode)
    try
        TR = triangulation(oldElem,oldNode);
        ti = pointLocation(TR,newNode);
        uNew = zeros(size(newNode,1),1);
        inside = ~isnan(ti);
        if any(inside)
            bc = cartesianToBarycentric(TR,ti(inside),newNode(inside,:));
            tri = oldElem(ti(inside),:);
            uNew(inside) = sum(bc.*oldU(tri),2);
        end
        if any(~inside)
            F = scatteredInterpolant(oldNode(:,1),oldNode(:,2), ...
                oldU,'linear','nearest');
            uNew(~inside) = F(newNode(~inside,1),newNode(~inside,2));
        end
    catch
        F = scatteredInterpolant(oldNode(:,1),oldNode(:,2), ...
            oldU,'linear','nearest');
        uNew = F(newNode(:,1),newNode(:,2));
    end
end


function vals = eval_p1_at_points(node,elem,u,pts)
    vals = NaN(size(pts,1),1);
    try
        TR = triangulation(elem,node);
        ti = pointLocation(TR,pts);
        inside = ~isnan(ti);
        if any(inside)
            bc = cartesianToBarycentric(TR,ti(inside),pts(inside,:));
            tri = elem(ti(inside),:);
            vals(inside) = sum(bc.*u(tri),2);
        end
        if any(~inside)
            F = scatteredInterpolant(node(:,1),node(:,2),u(:), ...
                'linear','nearest');
            vals(~inside) = F(pts(~inside,1),pts(~inside,2));
        end
    catch
        F = scatteredInterpolant(node(:,1),node(:,2),u(:), ...
            'linear','nearest');
        vals = F(pts(:,1),pts(:,2));
    end
end

%% ========================================================================
%                         Reference errors
% ========================================================================


function err = compute_fem_vs_reference_error(node,elem,u,ref,cfg)
    Fref = make_ref_interpolant(ref);
    [lambda,w] = tri_quad_3();
    e2 = 0;
    r2 = 0;

    for K = 1:size(elem,1)
        vid = elem(K,:);
        xe = node(vid,1);
        te = node(vid,2);
        ue = u(vid);
        area = triangle_area(xe,te);
        for q = 1:numel(w)
            phi = lambda(q,:).';
            xq = phi.'*xe;
            tq = phi.'*te;
            uhq = phi.'*ue;
            urq = Fref(tq,xq);
            e2 = e2+area*w(q)*(uhq-urq)^2;
            r2 = r2+area*w(q)*urq^2;
        end
    end

    uRefNode = Fref(node(:,2),node(:,1));
    nodalError = u(:)-uRefNode(:);

    xLine = linspace(cfg.xmin,cfg.xmax,cfg.finalLinePoints).';
    tLine = (cfg.tmax-1e-12)*ones(size(xLine));
    uFemLine = eval_p1_at_points(node,elem,u,[xLine,tLine]);
    uRefLine = Fref(tLine,xLine);
    eFinal2 = trapz(xLine,(uFemLine-uRefLine).^2);
    rFinal2 = trapz(xLine,uRefLine.^2);

    err.spaceTimeL2Abs = sqrt(max(e2,0));
    err.spaceTimeL2Rel = sqrt(max(e2,0)/max(r2,1e-30));
    err.finalTimeL2Abs = sqrt(max(eFinal2,0));
    err.finalTimeL2Rel = sqrt(max(eFinal2,0)/max(rFinal2,1e-30));
    err.nodalLinf = max(abs(nodalError));
    err.nodalRMS = sqrt(mean(nodalError.^2));
    err.finalLineX = xLine;
    err.finalLineFem = uFemLine;
    err.finalLineRef = uRefLine;
end


function Fref = make_ref_interpolant(ref)
    try
        Fref = griddedInterpolant({ref.t(:),ref.x(:)},ref.U, ...
            'spline','nearest');
    catch
        Fref = griddedInterpolant({ref.t(:),ref.x(:)},ref.U, ...
            'linear','nearest');
    end
end

%% ========================================================================
%                       Uniform-DOF matching
% ========================================================================


function assert_no_hanging_nodes_small(node,elem,tol)
%ASSERT_NO_HANGING_NODES_SMALL
% Expensive O(N_edges*N_nodes) diagnostic used only on the tiny startup
% mesh. A conforming triangulation cannot contain another mesh node strictly
% inside one of its current edges.

    allEdges=sort([ ...
        elem(:,[1,2]);elem(:,[2,3]);elem(:,[3,1])],2);
    [edges,~,ic]=unique(allEdges,'rows');
    multiplicity=accumarray(ic,1);

    if any(multiplicity>2)
        error('NVB self-test found a non-manifold edge.');
    end

    for e=1:size(edges,1)
        ia=edges(e,1);
        ib=edges(e,2);
        a=node(ia,:);
        b=node(ib,:);
        v=b-a;
        vv=sum(v.^2);
        if vv<=0
            error('NVB self-test found a zero-length edge.');
        end

        rel=node-a;
        alpha=(rel*v.')/vv;
        crossAbs=abs(v(1)*rel(:,2)-v(2)*rel(:,1));
        scale=max(1,sqrt(vv));

        interior=alpha>tol & alpha<1-tol & ...
                 crossAbs<tol*scale;
        interior([ia,ib])=false;

        if any(interior)
            ids=find(interior,1,'first');
            error(['NVB self-test found hanging node %d inside edge ', ...
                   '(%d,%d).'],ids,ia,ib);
        end
    end
end

%% ========================================================================
%                       Initial condition distribution
% ========================================================================


function generation = element_generation_from_area_local(node,elem,A0)
%ELEMENT_GENERATION_FROM_AREA_LOCAL
% Every NVB bisection halves the parent area.

    p1=node(elem(:,1),:);
    p2=node(elem(:,2),:);
    p3=node(elem(:,3),:);
    area=0.5*abs( ...
        (p2(:,1)-p1(:,1)).*(p3(:,2)-p1(:,2)) - ...
        (p2(:,2)-p1(:,2)).*(p3(:,1)-p1(:,1)));

    ratio=A0./max(area,realmin);
    generation=max(0,round(log2(ratio)));

    reconstruction=A0./(2.^generation);
    relativeMismatch=abs(area-reconstruction)./max(area,realmin);
    if max(relativeMismatch)>1e-8
        error(['Element areas are inconsistent with binary NVB ', ...
               'generations; maximum relative mismatch %.3e.'], ...
            max(relativeMismatch));
    end
end


function labelsTri = build_triangular_label_map_from_mesh( ...
        node,elem,A0,nMacro,maxLabel,cfg)
%BUILD_TRIANGULAR_LABEL_MAP_FROM_MESH
% Exact label construction used by the first AFEM label figure.
%
% For each final element K:
%   generation(K)=round(log2(A0/area(K))).
%
% Each original macro triangle receives the maximum generation among all
% final descendants assigned by centroid.  The class is generation+1,
% clipped to maxLabel.
%
% Output layout:
%   labelsTri(i,j,1): [n00,n10,n11], local tau <= local xi
%   labelsTri(i,j,2): [n00,n11,n01], local tau >  local xi

    p1 = node(elem(:,1),:);
    p2 = node(elem(:,2),:);
    p3 = node(elem(:,3),:);

    area = 0.5*abs( ...
        (p2(:,1)-p1(:,1)).*(p3(:,2)-p1(:,2)) - ...
        (p2(:,2)-p1(:,2)).*(p3(:,1)-p1(:,1)));

    generation = max(0,round(log2(A0./max(area,realmin))));
    centers = (p1+p2+p3)/3;

    dx = (cfg.xmax-cfg.xmin)/nMacro;
    dt = (cfg.tmax-cfg.tmin)/nMacro;

    ii = floor((centers(:,1)-cfg.xmin)/dx)+1;
    jj = floor((centers(:,2)-cfg.tmin)/dt)+1;
    ii = min(max(ii,1),nMacro);
    jj = min(max(jj,1),nMacro);

    xLeft = cfg.xmin+(ii-1)*dx;
    tBottom = cfg.tmin+(jj-1)*dt;
    xi = (centers(:,1)-xLeft)/dx;
    tau = (centers(:,2)-tBottom)/dt;

    triId = ones(size(ii));
    triId(tau>xi) = 2;

    linearId = sub2ind([nMacro,nMacro,2],ii,jj,triId);
    maxGeneration = accumarray( ...
        linearId,generation,[2*nMacro*nMacro,1],@max,0);

    labelsTri = reshape( ...
        min(maxGeneration+1,maxLabel), ...
        [nMacro,nMacro,2]);
    labelsTri = uint8(labelsTri);
end


function faceLabels = triangle_label_array_to_element_order(L)
% Convert L(i,j,k) to the element ordering used by
% make_uniform_spacetime_mesh.

    n=size(L,1);
    faceLabels=zeros(2*n*n,1);
    row=0;

    for j=1:n
        for i=1:n
            row=row+1;
            faceLabels(row)=double(L(i,j,1));
            row=row+1;
            faceLabels(row)=double(L(i,j,2));
        end
    end
end

%% ========================================================================
%                           Geometry utilities
% ========================================================================


function check_label_valid(L, cfg)
    if any(~isfinite(double(L(:))))
        error('Label map contains NaN or Inf.');
    end
    if any(L(:) < 1) || any(L(:) > cfg.maxLabel)
        error('Label map contains values outside 1..%d.', cfg.maxLabel);
    end
    expected=[cfg.labelGrid,cfg.labelGrid,cfg.trianglesPerRectangle];
    if ~isequal(size(L),expected)
        error('Label array size is wrong. Expected %dx%dx%d, got %s.', ...
            expected(1),expected(2),expected(3),mat2str(size(L)));
    end
end


function save_continuous_dataset( ...
        fileName, ...
        sine_amplitude,sine_shift,grf_xi_cos,grf_xi_sin, ...
        ic_coefficients,source_attempt_id, ...
        grf_modes,grf_spectral_std,forcing_xi_cos,forcing_xi_sin, ...
        forcing_modes,forcing_spectral_std,forcing_input, ...
        query_x,query_t,query_points,target_score,solution_query, ...
        final_nodes,final_elems,final_u, ...
        info,refErrors,refCounter,rejectedSamples,attemptCount, ...
        cfg,completedSamples,rngState)
%SAVE_CONTINUOUS_DATASET Save accepted complete finite samples only.
%
% Finite but nonconverged Newton iterates are retained. Candidates for
% which a required target, solution, estimator or mesh quantity becomes
% NaN/Inf are excluded from the accepted arrays and recorded in
% rejectedSamples with their original attempt IDs and random coefficients.

    fileName = char(fileName);
    ns = double(completedSamples);
    if ns<1
        warning('No accepted samples to save yet.');
        return;
    end

    sine_amplitude = sine_amplitude(1:ns);
    sine_shift = sine_shift(1:ns);
    grf_xi_cos = grf_xi_cos(:,1:ns);
    grf_xi_sin = grf_xi_sin(:,1:ns);
    forcing_xi_cos = forcing_xi_cos(:,1:ns);
    forcing_xi_sin = forcing_xi_sin(:,1:ns);
    forcing_input = forcing_input(:,1:ns);
    ic_coefficients = ic_coefficients(:,1:ns);
    source_attempt_id = source_attempt_id(1:ns);
    target_score = target_score(:,:,1:ns);
    solution_query = solution_query(:,:,1:ns);
    info = info(1:ns);

    % The accepted arrays must never contain NaN/Inf.
    require_finite_array(sine_amplitude,'saved sine amplitudes');
    require_finite_array(sine_shift,'saved sine shifts');
    require_finite_array(grf_xi_cos,'saved GRF cosine coefficients');
    require_finite_array(grf_xi_sin,'saved GRF sine coefficients');
    require_finite_array(forcing_xi_cos,'saved forcing cosine coefficients');
    require_finite_array(forcing_xi_sin,'saved forcing sine coefficients');
    require_finite_array(forcing_input,'saved forcing values');
    require_finite_array(ic_coefficients,'saved initial-condition coefficients');
    require_finite_array(target_score,'saved target scores');
    require_finite_array(solution_query,'saved solution queries');

    query_grid_shape = int32([cfg.queryNx,cfg.queryNt]); %#ok<NASGU>
    score_definition = sprintf( ...
    ['target_score=min(log2(A0/leaf_area),%d) ', ...
     'after %d completed AFEM refinements'], ...
    cfg.maxTargetGeneration,cfg.refineCycles);
    target_score_range = single([0,cfg.maxTargetGeneration]); %#ok<NASGU>
    coordinate_order = [ ...
        'target_score(ix,it,sample), solution_query(ix,it,sample); ', ...
        'query_points=[x,t]']; %#ok<NASGU>
    ic_coefficient_order = ...
        '[backbone_amplitude;backbone_shift;xi_cos(1:64);xi_sin(1:64)]'; %#ok<NASGU>
    initial_condition_definition = [ ...
        'u0(x)=-a*sin(pi*(x+b))+sum_k sigma_k*', ...
        '(xi_cos(k)*cos(k*pi*x)+xi_sin(k)*sin(k*pi*x)), ', ...
        'a~U(0.5,1.5), b~U(-0.85,0.85)']; %#ok<NASGU>
    grf_covariance_definition = sprintf( ...
        ['gamma*(-Delta+shift*I)^(-power), mean-zero periodic ', ...
         'space; gamma=%.19g, shift=%.19g, power=%.19g, modes=1:%d'], ...
        cfg.grfGamma,cfg.grfShift,cfg.grfPower,cfg.grfModes); %#ok<NASGU>
    forcing_covariance_definition = sprintf( ...
        ['800*P_%d*(-Delta+25I)^(-3)*P_%d; ', ...
         'real sine/cosine modes 1:%d'], ...
        cfg.forcingModes,cfg.forcingModes,cfg.forcingModes); %#ok<NASGU>
        acceptance_policy = sprintf([ ...
            'Finite Newton nonconvergence is accepted and the final finite ', ...
            'iterate is stored. A candidate with NaN/Inf or without a complete ', ...
            '%d-refinement finite target/solution is logged and resampled.'], ...
            cfg.refineCycles);

    if refCounter>0
        refErrors = refErrors(1:refCounter);
    else
        refErrors = refErrors([]);
    end

    outFolder = fileparts(fileName);
    if ~isempty(outFolder) && ~exist(outFolder,'dir')
        mkdir(outFolder);
    end

    completedSamples = ns; %#ok<NASGU>
    acceptedSamples = ns; %#ok<NASGU>
    rejectedCount = numel(rejectedSamples); %#ok<NASGU>
    all_newton_converged_mask = logical([info.allNewtonConverged]).'; %#ok<NASGU>
    final_solve_converged_mask = logical([info.finalSolveConverged]).'; %#ok<NASGU>
    nonconverged_accepted_sample_ids = ...
        find(~all_newton_converged_mask); %#ok<NASGU>

    rejectedAttemptIds = zeros(rejectedCount,1,'uint32'); %#ok<NASGU>
    rejectedCandidateSlots = zeros(rejectedCount,1,'uint32'); %#ok<NASGU>
    rejectedStages = cell(rejectedCount,1); %#ok<NASGU>
    rejectedReasons = cell(rejectedCount,1); %#ok<NASGU>
    if rejectedCount>0
        rejectedAttemptIds = uint32([rejectedSamples.attempt].');
        rejectedCandidateSlots = uint32([rejectedSamples.candidateSlot].');
        rejectedStages = {rejectedSamples.stage}.';
        rejectedReasons = {rejectedSamples.reason}.';
    end

    if isfield(cfg,'saveFinalMeshes') && cfg.saveFinalMeshes
        final_nodes = final_nodes(1:ns); %#ok<NASGU>
        final_elems = final_elems(1:ns); %#ok<NASGU>
        final_u = final_u(1:ns); %#ok<NASGU>

        save(fileName, ...
            'sine_amplitude','sine_shift', ...
            'grf_xi_cos','grf_xi_sin','ic_coefficients', ...
            'source_attempt_id','grf_modes','grf_spectral_std', ...
            'forcing_xi_cos','forcing_xi_sin','forcing_modes', ...
            'forcing_spectral_std','forcing_input', ...
            'initial_condition_definition','ic_coefficient_order', ...
            'grf_covariance_definition','forcing_covariance_definition','acceptance_policy', ...
            'all_newton_converged_mask','final_solve_converged_mask', ...
            'nonconverged_accepted_sample_ids', ...
            'rejectedSamples','rejectedAttemptIds', ...
            'rejectedCandidateSlots','rejectedStages','rejectedReasons', ...
            'rejectedCount','attemptCount','acceptedSamples', ...
            'query_x','query_t','query_points','query_grid_shape', ...
            'target_score','solution_query', ...
            'target_score_range','score_definition','coordinate_order', ...
            'final_nodes','final_elems','final_u', ...
            'info','refErrors','cfg','completedSamples','rngState','-v7.3');
    else
        save(fileName, ...
            'sine_amplitude','sine_shift', ...
            'grf_xi_cos','grf_xi_sin','ic_coefficients', ...
            'source_attempt_id','grf_modes','grf_spectral_std', ...
            'forcing_xi_cos','forcing_xi_sin','forcing_modes', ...
            'forcing_spectral_std','forcing_input', ...
            'initial_condition_definition','ic_coefficient_order', ...
            'grf_covariance_definition','forcing_covariance_definition','acceptance_policy', ...
            'all_newton_converged_mask','final_solve_converged_mask', ...
            'nonconverged_accepted_sample_ids', ...
            'rejectedSamples','rejectedAttemptIds', ...
            'rejectedCandidateSlots','rejectedStages','rejectedReasons', ...
            'rejectedCount','attemptCount','acceptedSamples', ...
            'query_x','query_t','query_points','query_grid_shape', ...
            'target_score','solution_query', ...
            'target_score_range','score_definition','coordinate_order', ...
            'info','refErrors','cfg','completedSamples','rngState','-v7.3');
    end
end


function scoreGrid = sample_leaf_generation_on_query_grid( ...
        node,elem,A0,queryPoints,cfg)
%SAMPLE_LEAF_GENERATION_ON_QUERY_GRID
% Evaluate the final AFEM leaf-generation field at fixed query coordinates.
%
% For points exactly on a leaf edge, the owning triangle is not unique.
% When cfg.queryUseConservativeEdgeValue is true, evaluate tiny perturbations
% in +/-x and +/-t and retain the maximum adjacent generation.  This avoids
% assigning an artificially coarse target at coarse/fine interfaces.

    generation = element_generation_from_area_local(node,elem,A0);
    generation = min(generation,cfg.maxTargetGeneration);

    TR = triangulation(elem,node);
    nQ = size(queryPoints,1);
    score = -inf(nQ,1);

    dxQuery = (cfg.xmax-cfg.xmin)/cfg.queryNx;
    dtQuery = (cfg.tmax-cfg.tmin)/max(cfg.queryNt-1,1);
    epsX = max(100*eps(max(1,max(abs([cfg.xmin,cfg.xmax])))), ...
        cfg.queryPerturbationFraction*dxQuery);
    epsT = max(100*eps(max(1,max(abs([cfg.tmin,cfg.tmax])))), ...
        cfg.queryPerturbationFraction*dtQuery);

    if cfg.queryUseConservativeEdgeValue
        offsets = [ ...
             0,     0; ...
             epsX,  0; ...
            -epsX,  0; ...
             0,     epsT; ...
             0,    -epsT];
    else
        offsets = [0,0];
    end

    for k=1:size(offsets,1)
        pts = queryPoints + offsets(k,:);

        % Periodic wrapping in x.
        Lx = cfg.xmax-cfg.xmin;
        pts(:,1) = cfg.xmin + mod(pts(:,1)-cfg.xmin,Lx);

        % Keep the query a tiny distance inside the time slab.
        tinyT = max(100*eps(max(1,max(abs([cfg.tmin,cfg.tmax])))), ...
            1e-12*(cfg.tmax-cfg.tmin));
        pts(:,2) = min(max(pts(:,2),cfg.tmin+tinyT), ...
            cfg.tmax-tinyT);

        triId = pointLocation(TR,pts);
        good = ~isnan(triId);
        if any(good)
            score(good) = max(score(good),generation(triId(good)));
        end
    end

    if any(~isfinite(score))
        bad = find(~isfinite(score));
        error(['Could not locate %d/%d query points in the final mesh. ' ...
               'First failed query is [%.16g, %.16g].'], ...
            numel(bad),nQ,queryPoints(bad(1),1),queryPoints(bad(1),2));
    end

    score = min(max(score,0),cfg.maxTargetGeneration);
    scoreGrid = reshape(score,[cfg.queryNx,cfg.queryNt]);
end


function save_preview_figure( ...
        node,elem,u,scoreGrid,query_x,query_t, ...
        x_input,u0vec,s,cfg)

    fig = figure('Color','w','Visible',cfg.figureVisible, ...
        'Position',[100,100,1500,430]);

    subplot(1,3,1);
    plot(x_input,u0vec,'LineWidth',1.5);
    grid on;
    box on;
    xlabel('x');
    ylabel('u_0(x)');
    title(sprintf('Sample %d initial condition',s));

    subplot(1,3,2);
    if size(elem,1)>180000
        stride = ceil(size(elem,1)/180000);
        elemPlot = elem(1:stride:end,:);
    else
        elemPlot = elem;
    end
    triplot(elemPlot,node(:,1),node(:,2),'k-');
    axis equal tight;
    box on;
    xlabel('x');
    ylabel('t');
    title(sprintf('Final NVB mesh, nodes=%d, elems=%d', ...
        size(node,1),size(elem,1)));

    subplot(1,3,3);
    imagesc(double(query_x),double(query_t),double(scoreGrid.'));
    axis xy;
    axis tight;
    box on;
    xlabel('x');
    ylabel('t');
    caxis([-0.5,cfg.maxTargetGeneration+0.5]);
    cb = colorbar;
    cb.Ticks = 0:cfg.maxTargetGeneration;
    cb.Label.String = 'target score';
    title(sprintf('%dx%d coordinate-query target', ...
        cfg.queryNx,cfg.queryNt));

    colormap(parula);
    outPng = fullfile(cfg.outDir, ...
        sprintf('preview_sample_%04d.png',s));
    try
        exportgraphics(fig,outPng,'Resolution',180);
    catch
        saveas(fig,outPng);
    end
    close(fig);
end

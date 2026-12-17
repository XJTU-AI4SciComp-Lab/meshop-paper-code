function outputExperiment = rd_output_experiment_name(inputExperiment)
%RD_OUTPUT_EXPERIMENT_NAME Keep legacy RD figure names for the new inputs.
%
% The fixed-budget retraining results are read from rd_fixed10_*, while the
% paper and existing figure references retain the earlier rd_accu_* stem.

inputExperiment = char(string(inputExperiment));
inputPrefix = 'rd_fixed10_';
if startsWith(inputExperiment,inputPrefix)
    outputExperiment = ['rd_accu_' inputExperiment(numel(inputPrefix)+1:end)];
else
    outputExperiment = inputExperiment;
end
end

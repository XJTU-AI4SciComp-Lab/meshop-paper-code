# Result files

Only the principal 3000-sample FNO prediction exports are tracked. This keeps
the repository sufficient for the downstream FEM stage without publishing all
training runs or large checkpoint files.

## Included operator results

| Problem | Experiment | Training objective / labels |
| --- | --- | --- |
| Burgers | `b3000_mse` | grid-point MSE |
| CD disk | `cd_b3000_area_weighted_mse` | physical polar-cell-area-weighted MSE |
| Reaction--diffusion | `rd_fixed10_b3000_mse` | fixed-10-refinement scores, grid-point MSE |

The corresponding files are under
`result/operators/<problem>/fno/<experiment>/`. All three runs use seed 42.
`predictions.mat` contains the 100 held-out score predictions consumed by the
MATLAB FEM stage. JSON/CSV metadata, training histories, and deterministic
split indices are included when available.

Model checkpoints (`*.pt`, `*.pth`, `*.ckpt`) are deliberately excluded. They
are pickle-based binary artifacts, are not needed by the FEM stage, and can be
regenerated from the published configurations.

## Not included

- FEM comparison outputs under `result/fem/`;
- FNO results trained with 1000 or 2000 samples;
- CNO, DeepONet, DeepONet-multi, and POD-DeepONet outputs;
- checkpoints, temporary files, logs, and figures;
- data sets, which are distributed through the latest GitHub Release.

The strict whitelist in the repository `.gitignore` enforces this policy.

## FEM reproduction

The default FEM configurations already select the public CD and RD exports.
Run the corresponding MATLAB entry point after downloading the data:

```matlab
run_burgers_fem
run_cd_disk_fem
run_reaction_diffusion_accu_fem
```

FEM outputs and generated figures remain local and are ignored by Git.

# Baseline data

The precomputed direct-solution datasets are not stored in Git. Download the
```text
baseline/neural_operator_solution/data/burgers/burgers_spectral_3100.h5
baseline/neural_operator_solution/data/cd_disk/cd_disk_spectral_3100.h5
baseline/neural_operator_solution/data/reaction_diffusion/reaction_diffusion_exact_3100.h5
```

Each file contains 3000 training samples followed by 100 held-out test
samples. Burgers uses source samples 1--3000 and 5001--5100; CD-disk and
reaction-diffusion use source samples 1--3100.

The reference-data generation programs are not included in this baseline.

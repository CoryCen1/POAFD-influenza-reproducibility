# Follow-up forecasting experiments

This directory contains the implementations for pooled-seasonal refits, annual-dominant atom refits, search-dictionary sensitivity, and fixed-checkpoint attribution and group replacement.

Install the dependencies in the repository's requirements file with a compatible Python 3.12 environment. Use a matching CUDA build of PyTorch 2.7.1 for the GPU fitting commands. The verification command computes scores on CPU.

Supply `POAFD-China-S6-data-v2.zip` through the archive option. This data package contains the pinned China inputs and the S6 forecasts, diagnostics and reference tables. The root `SHA256_manifest.json` covers every member except itself. The runner verifies that manifest and uses the implementation in this checkout. Keep the ZIP and generated outputs outside the repository.

    python -B second_round_experiments/run_experiments.py verify --archive ../study-data/POAFD-China-S6-data-v2.zip

This command recomputes the four experiments' scores and 468 paired intervals from the supplied predictions or diagnostics. It also checks the dictionary setting selections and four representative attribution trace records. Use the separate `attribution` mode to run inference from the saved weights and reconstruct the diagnostics. The data package is opened read-only.

## Optional regeneration

Each mode uses the same local archive. The three search-dictionary commands share one output directory and run in the order shown. Choose another output location for each other experiment.

    python -B second_round_experiments/run_experiments.py seasonal --archive ../study-data/POAFD-China-S6-data-v2.zip --out ../seasonal_refit
    python -B second_round_experiments/run_experiments.py annual --archive ../study-data/POAFD-China-S6-data-v2.zip --out ../annual_refit --workers 4
    python -B second_round_experiments/run_experiments.py grid-features --archive ../study-data/POAFD-China-S6-data-v2.zip --out ../grid_refit --workers 4
    python -B second_round_experiments/run_experiments.py grid-fit --archive ../study-data/POAFD-China-S6-data-v2.zip --out ../grid_refit
    python -B second_round_experiments/run_experiments.py grid-score --archive ../study-data/POAFD-China-S6-data-v2.zip --out ../grid_refit
    python -B second_round_experiments/run_experiments.py attribution --archive ../study-data/POAFD-China-S6-data-v2.zip --out ../attribution_rerun --workers 4

Seasonal and annual fitting use CUDA by default and accept a CPU device option. The search-dictionary fit uses CUDA. Attribution uses the supplied frozen checkpoints on CPU. Hardware and software differences can affect numerical values in new fits.

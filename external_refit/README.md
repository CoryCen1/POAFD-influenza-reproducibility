# Mexico and Canada external refit

The external evaluation fits models separately to influenza test-positivity series from Mexico and Canada. The code uses the recorded target-year splits, 52 preceding retained observations per input, and training-only input scaling where applicable. The held-out periods are Mexico 2019 and Canada 2025. The scorer matches all 52 targets within each country and scores the original, unclipped predictions in percentage points.

## Verify and reproduce the stored comparisons

Run the commands from the repository root with Python 3.12. Install the scoring dependencies.

```sh
python -m pip install numpy==2.3.5 pandas==2.3.0
```

Extract `POAFD-Mexico-Canada-data-v2.zip` into a new working directory outside the repository. The commands execute the verification and scoring code from this checkout.

```sh
python -B -m zipfile -e ../study-data/POAFD-Mexico-Canada-data-v2.zip ../poafd-external
python -B external_refit/code/verify_predictions.py --root ../poafd-external --predictions-only
python -B external_refit/code/score_refit.py --root ../poafd-external --archived-summary ../poafd-external/data/archived_summary.csv
```

The verifier checks all 2,600 learned predictions against the frozen target panel. The scorer regenerates 14 metric rows, 72 paired moving-block intervals and 208 deterministic predictions in the workspace `results/` directory. With `--archived-summary`, it also regenerates the descriptive archived-versus-refit comparison.

The minimum for prediction-only verification and scoring is the following file set. The data package preserves the relative paths.

- `data/inputs.csv`
- `data/input_audit.json`
- `results/core_predictions.csv`
- `results/other_predictions.csv`

For the historical comparison, also supply `data/archived_summary.csv`. To check the saved training records, omit `--predictions-only` from the verifier command. That check uses `results/core_config.json`, `results/other_run_metadata.json` and 20 core checkpoints with their fit records and loss logs under `results/core_runs/`. The verifier checks checkpoint presence and the corresponding logs. Scoring uses the stored predictions. The package also preserves the POAFD windows and training scalers for inspecting the frozen model inputs.

## Prepare inputs and train again

A full refit uses the versions in `external_refit/requirements.txt`. The recorded core training used PyTorch 2.7.1 with CUDA 12.8. Install the corresponding PyTorch build for your platform. The other learned baselines can run on CPU. Fresh fits can vary numerically with hardware and software.

Copy the package's `data/` directory into a new workspace named `poafd-external-new`. Use that copy for training so the stored prediction files remain available for exact scoring.

```sh
python -B external_refit/code/rerun_core.py --inputs ../poafd-external-new/data/inputs.csv --results ../poafd-external-new/results --device cuda
python -B external_refit/code/train_other_baselines.py --input ../poafd-external-new/data/inputs.csv --output ../poafd-external-new/results/other_predictions.csv --metadata ../poafd-external-new/results/other_run_metadata.json --device cpu --threads 4
python -B external_refit/code/verify_predictions.py --root ../poafd-external-new
python -B external_refit/code/score_refit.py --root ../poafd-external-new --archived-summary ../poafd-external-new/data/archived_summary.csv
```

The public files contain the training and scoring implementations and their reference definitions. Keep the authorized archives, extracts, model weights and generated files in the private working directory.

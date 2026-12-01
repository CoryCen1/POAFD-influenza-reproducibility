# Figure, attribution and reference reproduction entry points

Prepare the workspace as described in the repository README. The commands below are run from the workspace root, and resolve their input paths from the script location. The figure and attribution outputs are written under `review_code/outputs/` in that workspace.

Use Python 3.12 and install the packages in `requirements.txt`. The scientific environment used for verification had PyTorch 2.7.1; the supplied IG entry uses CPU and does not require CUDA. The original training source is AST-loaded without executing its top-level directory creation or training entry point.

```
python review_code/verify_assets.py
python review_code/run_figures.py
python review_code/run_rebuild_figure2.py
python review_code/run_figure1.py --external-countries Mexico Canada
python review_code/run_integrated_gradients.py --smoke
python review_code/run_integrated_gradients.py
python review_code/run_historical_umap.py
```

`run_figures.py` redraws Figure 1, Figure 2 and the 2025 matched prediction curves. The Figure 1 workflow schematic also runs directly from the source checkout. `run_rebuild_figure2.py` independently regenerates all 208 Figure 2 component rows from the 2024 northern raw values with the archived POAFD, Haar wavelet-packet, EMD and VMD implementations. It reads `review_code/assets/historical_rawdata.xlsx` and checks the regenerated rows against `review_code/assets/Figure_2_components.csv` before plotting. The scripts it imports are under `review_code/legacy/decomposition/`. This command requires `vmdpy==0.2`. `run_figure2.py` redraws the stored component CSV. The decomposition illustrations use a full year, and the corrected 90-fit forecasting comparison uses past-only windows. The forecast curves show the individual runs selected on validation data for northern and southern China, with seeds 2028 and 2027, respectively.

`run_integrated_gradients.py` reads the ten 2025 IF+Energy checkpoints, their fold-specific training scalers and the corrected CNIC series from the prepared workspace. By default it runs all 30 combinations of six retrospective origins and five seeds, recomputes features from each past-only window, checks every output against the stored test forecast, and reproduces signed lag/channel contributions. The zero tensor is the training-channel-mean reference. Integration starts with 128 trapezoidal steps and increases only when needed to satisfy the recorded completeness tolerance. `--smoke` checks one northern rising case. The companion study inputs supply the reference contributions, and the source distribution includes their hashes.

`run_historical_umap.py` is the archived activity-coloured UMAP plotting implementation with local paths removed. It uses 730 **original-snapshot northern** raw windows and corresponding N35 descriptor windows. The original snapshot contains the three subsequently corrected northern values; the historical embedding is therefore not a visualization of the corrected-input forecasting experiment. The NPZ file contains all explicit representation inputs, origins and next-week labels; labels colour the retrospective visualization and are not fed to forecasting models. Standardization is fitted to all illustrated windows for this visualization only. UMAP settings are 30 neighbours, minimum distance 0.30, Euclidean distance and random state 42. Coordinates may vary with dependency versions. The supplied raw values and descriptor arrays, not a claim of identical raster bytes, define reproducibility.

## Original-snapshot sensitivity reconstruction

`assets/historical_rawdata.xlsx` is the original input snapshot and `assets/corrected_rawdata.xlsx` is the primary corrected version. The three northern ILI% differences are listed in Additional file 1. The separate `python reproduction/run_china_snapshot.py` entry refits the original-snapshot sensitivity. It verifies the workbook checksum, uses the exact archived feature values, fits all scalers on the corresponding training windows, and retains the corrected target-year protocol and five seeds for each configuration. It writes to `reproduction/china_snapshot_90fits/`. This training command has the same CUDA dependency as the primary refit.

## Input identities

The companion study inputs retain their source terms. See [DATA.md](../DATA.md) for source details and the exact archive identities. The `asset_manifest.json` file records the SHA-256 checks for inputs, model weights and executable source files. Generated outputs are excluded so that rerunning scripts does not invalidate the input manifest.

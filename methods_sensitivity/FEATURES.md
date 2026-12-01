# POAFD feature sensitivity, fixed 52-week histories

The two one-factor comparisons each have three settings. They share K=35 / upper cutoff=4, so there are five distinct feature configurations. The lower cutoff remains 0.8 cycles/year in every case.

| Configuration | Component cap | Upper seasonal cutoff (cycles/year) |
|---|---:|---:|
| K25_f4 | 25 | 4 |
| K35_f4 | 35 | 4 |
| K45_f4 | 45 | 4 |
| K35_f3 | 35 | 3 |
| K35_f5 | 35 | 5 |

Each dataset-version/configuration directory is ready for use once its bundle_report.json records status verified. Each contains 1,460 float64 arrays in the original order IF trend/seasonal/high frequency, then energy trend/seasonal/high frequency. The model's cache key is the region and forecast-origin index on the sorted workbook. The 52 observations end at that origin; the target is the following observation. Origin indices run from 51 through 780 inclusive.

The builder reads the archived original algorithm's mathematical functions and does not import its training entry point. It reuses the fixed kernel dictionary and the applicable prefix of a greedy fit capped at 45 atoms. It independently runs the original function at each cap and cutoff for selected histories. It checks the resulting K35/f4 features against the corresponding archived features at every origin and stages byte-equal copies of those reference features. Both input workbooks are checked against their expected SHA256 values. Identical histories across the original and corrected workbooks share the same computation.

Every bundle records input SHA256, feature parameters and the SHA256 of its manifest. The manifest pairs each array with its filename, SHA256, region and origin. The analytic arrays are unscaled. Fit any channel means and variances only on the training windows within the experiment's region and target-year fold.

Run the builder with Python 3.12 and the versions in requirements.txt. It uses only CPU workers, constrains numerical libraries to one thread per worker and does not train any models.

## Portable feature generation

Prepare the workspace as described in the repository README, then change to the workspace root. The archived POAFD implementation and both input workbooks are staged there. Each is checked against its exact SHA-256 before use.

    python -m pip install -r methods_sensitivity/requirements.txt
    python methods_sensitivity/build_feature_cache.py --source review_code/runtime/code/original/Compare_rolling_IF_energy_TrainValCheck.py --corrected-workbook review_code/assets/corrected_rawdata.xlsx --snapshot-workbook review_code/assets/historical_rawdata.xlsx --output-dir generated_feature_cache --no-archived-reference --workers 6

Add --pilot to verify the optimized computation on 35 selected windows across all five settings without writing feature arrays. Omit --pilot to regenerate both versions at every forecast origin. The full run requires unused output bundle directories.

The optional comparison with pre-existing N35/f4 cache files requires those original directories. To request it, replace --no-archived-reference with --reference-corrected PATH and/or --reference-snapshot PATH. For each supplied archive the program validates every N35/f4 array and copies it byte for byte to the reference bundle. Without those directories it independently computes its N35/f4 reference arrays and runs the same direct source checks. The report distinguishes the two verification modes. No pre-existing feature arrays are required to run the portable recipe.

# Data sources and access

The source checkout contains code, reference checksums and a synthetic test. Exact study reproduction uses the corresponding frozen data package. Readers may contact [Kerui Cen](mailto:corycen1@outlook.com) to request the frozen materials for the workflow they want to verify. The table below lists the available packages. Keep data packages and analysis workspaces outside the checkout.

## Frozen data packages

| Package | Included inputs and records |
| --- | --- |
| `POAFD-China-main-data-v2.zip` | All 1,625 files pinned by `DATA_SHA256.json`. Includes the original and corrected workbooks, fold records, feature caches, complete weekly learned and baseline predictions, historical references and figure source files. Scoring uses `results/china_learning_predictions.csv`, `results/china_snapshot_learning_predictions.csv`, `results/china_naive_predictions.csv` and related reference tables. UMAP uses `review_code/assets/historical_embedding_inputs.npz`. Re-running integrated gradients uses the ten 2025 IF+Energy checkpoints under `review_code/assets/weights/`, their training-only scalers, the corrected workbook and stored reference forecasts. |
| `POAFD-China-S6-data-v2.zip` | Contains its own copy of the pinned common data, so the main package is optional for S6. Includes the seasonal and annual paired predictions, search-grid predictions and selection records, attribution diagnostics and four trace records under `second_round_experiments/`. A root manifest identifies the exact inputs. Statistical verification uses those predictions and diagnostics. The separate attribution mode reads the corrected snapshot, frozen features, scalers and the same ten checkpoints. [S6 commands](second_round_experiments/README.md) |
| `POAFD-Mexico-Canada-data-v2.zip` | Includes the frozen input panel and audit record, complete `core_predictions.csv` and `other_predictions.csv`, and the historical summary. Also includes twenty core checkpoints, frozen POAFD windows, training scalers, per-run fit records and loss logs. Prediction-only verification and scoring can use just the input panel, audit and two prediction CSVs. [External commands and file list](external_refit/README.md) |

## Upstream sources and versions

**China.** The regional influenza-like illness percentages come from the Chinese National Influenza Center weekly reports. Both snapshots span 2011-W01 through 2025-W52, with 782 observations per region. The package retains `review_code/assets/historical_rawdata.xlsx` (original) and `review_code/assets/corrected_rawdata.xlsx` (correction revision `cnic_corrections_r1_20261028`). The only value changes are the three northern weeks listed below. A complete extraction history is unavailable for the original workbook. [CNIC weekly reports](https://ivdc.chinacdc.cn/cnic/en/Surveillance/WeeklyReport/)

| Corrected week | Bulletin date and source |
| --- | --- |
| 2020-W04 | [9 February 2020](https://ivdc.chinacdc.cn/cnic/zyzx/lgzb/202002/t20200209_212401.htm) |
| 2020-W05 | [9 February 2020](https://ivdc.chinacdc.cn/cnic/zyzx/lgzb/202002/t20200209_212403.htm) |
| 2021-W01 | [15 January 2021](https://ivdc.chinacdc.cn/cnic/zyzx/lgzb/202101/t20210115_223765.htm) |

**Mexico and Canada.** The source is WHO FluNet laboratory surveillance. Positivity is `INF_ALL` (influenza-positive specimens) divided by `SPEC_PROCESSED_NB` (processed specimens). `ISO2` identifies the country and `ISO_WEEKSTARTDATE` identifies the observation date. The frozen study panel uses `ORIGIN_SOURCE=NOTDEFINED` for Mexico and uses `NOTDEFINED` through 2019-12-23 and `NONSENTINEL` from 2019-12-30 for Canada. Rows with a missing numerator or denominator, or a nonpositive denominator, are excluded. The ordered retained observations preserve calendar gaps without interpolation. Each forecast uses the preceding 52 retained observations. The held-out panels cover weeks 1–52 of Mexico 2019 and Canada 2025. The upstream snapshot used to derive the panel has SHA-256 `5e9138dfde9238beaa1b059e2add1f001543f6e4de55314b608816a56283f291`. Its original download timestamp was not recorded. The derived input version is identified by the separate SHA-256 in `data/input_audit.json`. [WHO FluNet data and dictionary](https://www.who.int/tools/flunet) · [WHO dataset terms](https://www.who.int/about/policies/publishing/data-policy/terms-and-conditions)

Live upstream data may differ from the frozen analysis inputs. The commands in this repository use the supplied frozen files and their checksums for exact comparisons.

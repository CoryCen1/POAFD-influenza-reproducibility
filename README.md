# POAFD influenza surveillance forecasting

Research code for *Interpretable multiscale forecasting of influenza surveillance indicators using POAFD for health information systems and decision support*. The workflows cover the two Chinese input snapshots, forecast comparisons and paired intervals, figures and attribution, supplementary ablations and search-grid sensitivity, and the matched Mexico and Canada test-positivity refits.

## What you can reproduce

| Files you have | What runs |
| --- | --- |
| This source checkout | A synthetic end-to-end software check and Figure 1, the workflow schematic. Both run on CPU without study inputs. |
| China main data package | Rescore the stored weekly forecasts and paired intervals, check both China snapshots and the historical analyses, reproduce data figures and the historical UMAP, and run integrated gradients with the saved checkpoints. |
| China S6 data package | Recompute the S6 tables and paired intervals from stored predictions and diagnostics. The package also supports rerunning fixed-checkpoint attribution and regenerating the ablation or grid fits. |
| Mexico and Canada data package | Verify the aligned weekly predictions, rescore the external comparison, reproduce the paired intervals and check the archived comparison. |

The three data packages are separate from this checkout. Each can be used on its own with the source code and its documented command. See [file inventories, source versions and access status](DATA.md).

## Environment and standalone check

Use Python 3.12. The pinned versions in `requirements.txt` match the verification environment. Use a CPU build of PyTorch 2.7.1 for scoring and the standalone check. The training commands use the corresponding CUDA build. CPU verification can run with either build. [PyTorch installation selector](https://pytorch.org/get-started/locally/)

```sh
python -m venv .venv
```

Activate `.venv` with `source .venv/bin/activate` on macOS or Linux, or `.\.venv\Scripts\Activate.ps1` in PowerShell. Then run the following from the checkout root.

```sh
python -m pip install -r requirements.txt
python -B reproduce.py smoke
python -B review_code/run_figure1.py
```

The check verifies the source manifest, computes POAFD features, fits input scaling on the synthetic training windows, reconstructs synthetic predictions from the CPU model and checks RMSE and MAE. Figure 1 is written to `review_code/outputs/` as a PDF and PNG. Data-dependent figures use the separately supplied inputs.

## Reproduce the primary and historical analyses

Place `POAFD-China-main-data-v2.zip` outside the checkout. The example uses a sibling directory named `study-data` and a new workspace. The `prepare` command verifies all 1,625 frozen files in `DATA_SHA256.json` for every task, including `scores` alone. It copies the executable code from this checkout.

```sh
python -B reproduce.py prepare --data-archive ../study-data/POAFD-China-main-data-v2.zip --workspace ../poafd-work
python -B reproduce.py run --workspace ../poafd-work --task all-cpu
```

| Task | Reproduces |
| --- | --- |
| `scores` | Primary Chinese test tables and paired intervals, original-snapshot and historical results, the original 52-week parameter sweep, and the historical external rescoring. |
| `figures` | Workflow, decomposition and forecast figures from their aligned inputs. |
| `attribution` | The 30 illustrated Chinese case-and-seed combinations from frozen checkpoints and training scalers. |
| `embedding` | The historical northern UMAP from the stored inputs. |
| `feature-pilot` | Direct checks of freshly rebuilt features for 35 windows across five settings. |
| `features` | Full feature generation for both input snapshots at the five settings. |

`all-cpu` runs the first four tasks. Scoring reads the stored weekly forecasts. Attribution runs inference and integrated gradients from the saved weights and training scalers. Generated files stay in the prepared workspace. The optional training commands fit fresh models and write a separate set of results.

## Reproduce the supplementary and external analyses

- [Supplement S6 workflows](second_round_experiments/README.md) use `POAFD-China-S6-data-v2.zip`. The verification command recomputes the tables and 468 intervals from stored predictions and diagnostics. The attribution mode runs inference with the archived model weights.
- [Mexico and Canada workflows](external_refit/README.md) use `POAFD-Mexico-Canada-data-v2.zip`. See its file list for scoring and for checking the saved training records.

The primary results use the corrected Chinese input snapshot. Original-input sensitivity is evaluated under the same time split. The paired resampling uses shared target weeks and 4-, 8- and 13-week non-circular blocks. The supplementary fixed-model input replacement and fresh representation ablations address different questions.

## Optional full Chinese refits

With NumPy and PyTorch versions matched, run these tasks in a separately prepared workspace. The refits need the matching GPU build of PyTorch.

```sh
python -B reproduce.py run --workspace ../poafd-work --task refit-corrected
python -B reproduce.py run --workspace ../poafd-work --task refit-original
python -B reproduce.py run --workspace ../poafd-work --task features
python -B reproduce.py run --workspace ../poafd-work --task refit-sweep
```

The two reference tasks fit learned configurations using five seeds, three test-year folds per region and a shared chronological protocol. Verified identical southern histories allow reuse across the snapshots. Full training can differ across hardware and software environments. The archived forecasts are the reference for the numerical checks. See the [feature guide](methods_sensitivity/FEATURES.md) and [figure and attribution guide](review_code/README.md).

## License

The source code is distributed under the [MIT License](LICENSE). The upstream surveillance data and separately supplied frozen study materials follow their own access and reuse conditions. See [Data sources and access](DATA.md).

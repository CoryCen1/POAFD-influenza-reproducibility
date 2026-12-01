"""Fit and score the corrected-China annual-dominant atom sensitivity."""

import argparse
from io import BytesIO
import json
from pathlib import Path
import sys
import time
from zipfile import ZipFile

import numpy as np
import pandas as pd
import torch

from build_annual_features import HERE, UNTOUCHED
from original_runtime import SOURCE, load_original
from paper_protocol import paper_train_once
from train_seasonal_ablation import (
    BASELINES, FIT_COLUMNS, PACKAGE, REGIONS, REPRODUCTION, SEEDS, YEARS,
    atomic_write, check_fold_predictions, checksum, load_inputs, split_origins, standardize, write_csv, write_json,
)
from score_seasonal_ablation import BLOCK_LENGTHS, DRAWS, STATS_SEED


MODEL = "No-annual-atoms"
TOTAL_FITS = len(REGIONS) * len(YEARS) * len(SEEDS)


def score(rows, archive, out):
    sys.path.insert(0, str(PACKAGE / "code"))
    from score_china import arrays, mae, rmse

    assert len(rows) == 3 * 2 * 3 * 5 * 52
    assert not rows.duplicated(["test_year", "region", "algorithm", "seed", "week"]).any()
    selections = {}
    n = 52
    for block in BLOCK_LENGTHS:
        rng = np.random.default_rng(STATS_SEED + block)
        starts = rng.integers(0, n - block + 1, size=(DRAWS, (n + block - 1) // block))
        selections[block] = (starts[..., None] + np.arange(block)).reshape(DRAWS, -1)[:, :n]

    summaries = []
    metrics = []
    intervals = []
    for (year, region), cell in rows.groupby(["test_year", "region"], sort=False):
        keys = {"snapshot": "corrected", "test_year": year, "region": region}
        values, forecasts = arrays(cell)
        assert set(forecasts) == {"IF+Energy", MODEL, "Energy-only"}
        errors = {name: values[:, None] - preds for name, preds in forecasts.items()}
        for name, error in errors.items():
            assert error.shape == (52, 5)
            assert list(sorted(cell.loc[cell["algorithm"].eq(name), "seed"].unique())) == list(SEEDS)
            rmse_seed = np.sqrt((error ** 2).mean(axis=0))
            mae_seed = abs(error).mean(axis=0)
            for seed, a, b in zip(SEEDS, rmse_seed, mae_seed):
                metrics.append({**keys, "algorithm": name, "seed": seed, "n_weeks": n, "rmse_pp": a, "mae_pp": b})
            summaries.append({**keys, "algorithm": name, "n_seeds": 5, "n_weeks": n,
                              "rmse_mean_pp": rmse_seed.mean(), "rmse_population_sd_pp": rmse_seed.std(ddof=0),
                              "mae_mean_pp": mae_seed.mean(), "mae_population_sd_pp": mae_seed.std(ddof=0)})
        for a, b in [("IF+Energy", MODEL), (MODEL, "Energy-only"), ("IF+Energy", "Energy-only")]:
            for metric, func in [("rmse_pp", rmse), ("mae_pp", mae)]:
                point = func(errors[a]) - func(errors[b])
                for block, selected in selections.items():
                    low, high = np.quantile(func(errors[a][selected]) - func(errors[b][selected]), [0.025, 0.975])
                    intervals.append({**keys, "model": a, "comparator": b, "metric": metric,
                                      "n_weeks": n, "block_weeks": block, "draws": DRAWS,
                                      "diff_model_minus_comparator": point, "lower_95": low, "upper_95": high})

    intervals = pd.DataFrame(intervals)
    keys = ["test_year", "region", "metric", "block_weeks"]
    reference = pd.read_csv(BytesIO(archive.read("results/china_paired_block_intervals.csv")))
    reference = reference.query("comparator == 'Energy-only'").set_index(keys).sort_index()
    check = intervals.query("model == 'IF+Energy' and comparator == 'Energy-only'").set_index(keys).sort_index()
    assert check.index.equals(reference.index)
    np.testing.assert_allclose(
        check[["diff_model_minus_comparator", "lower_95", "upper_95"]],
        reference[["diff_if_energy_minus_ref", "lower_95", "upper_95"]],
        atol=1e-12, rtol=0,
    )
    assert len(summaries) == 18 and len(metrics) == 90 and len(intervals) == 108
    write_csv(out / "metrics_summary.csv", pd.DataFrame(summaries))
    write_csv(out / "metrics_by_seed.csv", pd.DataFrame(metrics))
    write_csv(out / "paired_intervals.csv", intervals)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    start = time.monotonic()
    rule_path = args.out / "annual_rule_frozen.json"
    rule = json.loads(rule_path.read_text(encoding="utf-8"))
    assert rule["source_sha256"] == checksum(SOURCE.read_bytes())
    assert rule["builder_sha256"] == checksum((HERE / "build_annual_features.py").read_bytes())
    assert rule["archive_sha256"] == checksum(args.archive.read_bytes())
    verification = json.loads((args.out / "feature_verification.json").read_text(encoding="utf-8"))
    features_path = args.out / "corrected_annual_omitted_features.npz"
    assert verification["feature_sha256"] == checksum(features_path.read_bytes())
    with np.load(features_path, allow_pickle=False) as features:
        ablated = {"ILI% N": features["north"], "ILI% S": features["south"]}

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    original = load_original(args.device)
    fit_once = paper_train_once(original)
    manifest = json.loads((PACKAGE / "DATA_SHA256.json").read_text(encoding="utf-8"))
    with ZipFile(args.archive) as archive:
        frames, frozen_predictions, frozen_features, _ = load_inputs(archive, manifest)
    frame = frames["corrected"]
    frozen = frozen_predictions["corrected"].query("split == 'test'").copy()
    config = {
        "freeze_sha256": checksum(rule_path.read_bytes()),
        "ablated_features_sha256": verification["feature_sha256"],
        "source_sha256": {p.name: checksum(p.read_bytes()) for p in [Path(__file__), SOURCE, REPRODUCTION / "code" / "retrained" / "paper_protocol.py"]},
        "data_snapshot": "corrected",
        "architecture": "Canonical TransformerIF6, retaining all six inputs",
        "seasonal_change": "Exclude annual-dominant atoms from seasonal IF and energy pooling before scaling",
        "mask_during_training": [],
        "normalization": "Fold-specific population moments over retained training windows",
        "checkpoint_rule": "Lowest validation delta MSE per seed",
        "settings": {"components_max": original.POAFD_N_RAW, "seasonal_cutoff_cycles_per_year": original.FREQ_SUBANNUAL_MAX,
                     "epochs_max": original.EPOCHS, "batch_size": original.BATCH_SIZE, "learning_rate": original.LR,
                     "patience": original.EARLY_STOP_PATIENCE},
        "seeds": list(SEEDS),
        "test_years": list(YEARS),
        "regions": list(REGIONS),
        "unique_fits": TOTAL_FITS,
        "device": args.device,
        "gpu": torch.cuda.get_device_name(0) if args.device == "cuda" else None,
        "torch": torch.__version__,
        "numpy": np.__version__,
    }
    config_path = args.out / "training_config.json"
    if config_path.exists():
        if json.loads(config_path.read_text(encoding="utf-8")) != config:
            raise RuntimeError("Existing annual ablation outputs use a different configuration")
    else:
        write_json(config_path, config)
    runs = args.out / "runs"
    runs.mkdir(exist_ok=True)

    predictions = []
    scalers = []

    def progress(status, **extra):
        message = {"status": status, "fits_complete": len(predictions), "fits_total": TOTAL_FITS, "seconds": round(time.monotonic() - start, 2), **extra}
        write_json(args.out / "training_progress.json", message)
        with (args.out / "training_events.jsonl").open("a", encoding="utf-8") as log:
            log.write(json.dumps(message) + "\n")
        print(json.dumps(message), flush=True)

    for year in YEARS:
        original.TEST_YEAR = year
        train, validation, test = split_origins(frame, year)
        for region in REGIONS:
            features = ablated[region]
            full = frozen_features["corrected", region]
            assert np.array_equal(features[:, :, UNTOUCHED], full[:, :, UNTOUCHED])
            cache, mean, scale = standardize(features, train)
            _, original_mean, original_scale = standardize(full, train)
            np.testing.assert_array_equal(np.array(mean)[UNTOUCHED], np.array(original_mean)[UNTOUCHED])
            np.testing.assert_array_equal(np.array(scale)[UNTOUCHED], np.array(original_scale)[UNTOUCHED])
            scalers.append({"region": region, "test_year": year, "mean": mean, "scale": scale, "train_n": len(train),
                            "train_origins": train.tolist(), "validation_origins": validation.tolist(), "test_origins": test.tolist()})
            write_json(args.out / "scalers_and_splits.json", scalers)
            reference = frozen.loc[frozen["test_year"].eq(year) & frozen["region"].eq(region)]
            assert len(reference) == len(BASELINES) * len(SEEDS) * len(test)
            for (model, seed), baseline in reference.groupby(["algorithm", "seed"]):
                assert model in BASELINES and seed in SEEDS
                check_fold_predictions(baseline, frame, region, test)
            for seed in SEEDS:
                run_id = f"{year}_{region[-1]}_{seed}"
                path = runs / f"{run_id}_predictions.csv"
                if path.exists():
                    output = pd.read_csv(path, float_precision="round_trip")
                else:
                    original.seed_everything(seed)
                    fitted, train_loss, val_loss, stopped, got_train, got_validation = fit_once(frame, region, int(validation[-1] + 1), cache, [])
                    assert np.array_equal(got_train, train) and np.array_equal(got_validation, validation), run_id
                    assert np.isfinite(train_loss).all() and np.isfinite(val_loss).all(), run_id
                    _, _, _, _, _, _, actual, forecast = original.evaluate_on_origins(fitted, frame[region].to_numpy(float), region, test, cache, [])
                    output = frame.iloc[test + 1][["year", "week"]].assign(snapshot="corrected", test_year=year, region=region, algorithm=MODEL, seed=seed, split="test", origin_idx=test, target_idx=test + 1, y_true=actual, y_pred=forecast, fit_source="new_annual_ablation")
                    output = output[FIT_COLUMNS]
                    best = int(np.argmin(val_loss)) + 1
                    info = {"region": region, "test_year": year, "seed": seed, "best_epoch": best, "stopped_epoch": stopped, "min_validation_delta_mse": val_loss[best - 1]}
                    write_json(runs / f"{run_id}.json", info)
                    write_csv(runs / f"{run_id}_loss.csv", pd.DataFrame({"epoch": np.arange(1, len(train_loss) + 1), "train_delta_mse": train_loss, "validation_delta_mse": val_loss}))
                    state = {name: tensor.detach().cpu() for name, tensor in fitted.state_dict().items()}
                    atomic_write(runs / f"{run_id}.pt", lambda temp: torch.save({"state_dict": state, **info}, temp))
                    write_csv(path, output)
                check_fold_predictions(output, frame, region, test)
                assert output["algorithm"].eq(MODEL).all() and output["seed"].eq(seed).all()
                predictions.append(output)
                progress("fit_complete", run_id=run_id)

    new = pd.concat(predictions, ignore_index=True)
    both = pd.concat([new, frozen], ignore_index=True)
    assert len(new) == 1560
    write_csv(args.out / "ablation_predictions.csv", new)
    write_csv(args.out / "paired_input_predictions.csv", both)
    progress("fits_complete", new_predictions=len(new))
    with ZipFile(args.archive) as archive:
        score(both, archive, args.out)
    progress("complete", new_predictions=len(new), paired_intervals=108, prior_interval_checks=36)


if __name__ == "__main__":
    main()

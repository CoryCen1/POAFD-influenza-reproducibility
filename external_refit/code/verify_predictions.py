"""Check every reported fit against the frozen test panel and available fit metadata."""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import fmean

COUNTRIES = {"Mexico", "Canada"}
CORE = {"IF+Energy", "Transformer"}
OTHER = {"XGBoost", "LSTM", "PatchTST"}
SEEDS = set(range(2026, 2031))


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def key(row):
    return (row["country"], int(row["year"]), int(row["week"]), row["week_start"])


def verify_panel(path, models, observations):
    rows = read(path)
    covered = defaultdict(set)
    predictions = defaultdict(list)
    for row in rows:
        country, year, week, date = key(row)
        model, seed = row["model"], int(row["seed"])
        assert country in COUNTRIES and model in models and seed in SEEDS
        run = (country, model, seed)
        target = (country, year, week, date)
        assert target in observations and target not in covered[run]
        observed, predicted = map(float, (row["y_true"], row["y_pred"]))
        assert math.isclose(observed, observations[target], rel_tol=0.0, abs_tol=1e-14)
        assert math.isfinite(predicted)
        covered[run].add(target)
        predictions[run].append((observed, predicted))
    expected = {(country, model, seed) for country in COUNTRIES for model in models for seed in SEEDS}
    assert set(covered) == expected, (path, set(covered) ^ expected)
    assert all(len(targets) == 52 for targets in covered.values()), path

    metrics = []
    for (country, model, seed), series in sorted(predictions.items()):
        errors = [100 * (predicted - observed) for observed, predicted in series]
        y_mean = fmean(observed for observed, _ in series)
        total_ss = sum((observed - y_mean) ** 2 for observed, _ in series)
        residual_ss = sum((predicted - observed) ** 2 for observed, predicted in series)
        metrics.append({
            "country": country,
            "model": model,
            "seed": seed,
            "rmse_pp": math.sqrt(fmean(error * error for error in errors)),
            "mae_pp": fmean(abs(error) for error in errors),
            "r2": 1 - residual_ss / total_ss,
        })
    return metrics, rows


def verify_core_metadata(results):
    for country in COUNTRIES:
        directory = results / "core_runs" / country
        for model in CORE:
            stem = "if_energy" if model == "IF+Energy" else "transformer"
            for seed in SEEDS:
                base = f"{stem}_{seed}"
                log = read(directory / f"{base}_loss.csv")
                info = json.loads((directory / f"{base}.json").read_text(encoding="utf-8"))
                epoch = min(log, key=lambda row: float(row["validation_delta_mse"]))
                assert int(epoch["epoch"]) == info["best_epoch"], info
                assert (directory / f"{base}.pt").stat().st_size > 0
                assert len(log) <= 120


def verify_other_metadata(results, input_hash):
    info = json.loads((results / "other_run_metadata.json").read_text(encoding="utf-8"))
    assert info["input_sha256"] == input_hash
    assert info["prediction_sha256"] == hashlib.sha256((results / "other_predictions.csv").read_bytes()).hexdigest()
    runs = {(row["country"], row["model"], row["seed"]) for row in info["runs"]}
    assert len(info["runs"]) == 30
    assert runs == {(country, model, seed) for country in COUNTRIES for model in OTHER for seed in SEEDS}
    for row in info["runs"]:
        assert 0 < row["selected_iteration"] <= row["iterations_executed"]
        assert math.isfinite(row["validation_rmse_fraction"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="Private refit directory containing data/ and results/")
    parser.add_argument(
        "--predictions-only",
        action="store_true",
        help="Verify test targets and predictions for an extract without checkpoints or training logs",
    )
    args = parser.parse_args()
    dataset = args.root / "data" / "inputs.csv"
    audit = json.loads(dataset.with_name("input_audit.json").read_text(encoding="utf-8"))
    snapshot_hash = hashlib.sha256(dataset.read_bytes()).hexdigest()
    assert audit["frozen_csv_sha256"] == snapshot_hash
    results = args.root / "results"
    panel = [row for row in read(dataset) if row["split"] == "test"]
    table = {key(row): float(row["value_fraction"]) for row in panel}
    assert len(table) == len(panel) == 104
    assert Counter(row["country"] for row in panel) == Counter({"Mexico": 52, "Canada": 52})
    core_metrics, core_rows = verify_panel(results / "core_predictions.csv", CORE, table)
    other_metrics, other_rows = verify_panel(results / "other_predictions.csv", OTHER, table)
    if not args.predictions_only:
        verify_core_metadata(results)
        verify_other_metadata(results, snapshot_hash)
        core_config = json.loads((results / "core_config.json").read_text(encoding="utf-8"))
        assert core_config["input_sha256"] == snapshot_hash
    all_metrics = core_metrics + other_metrics
    outcome = {
        "frozen_inputs_sha256": snapshot_hash,
        "fit_metadata_checked": not args.predictions_only,
        "learned_models": sorted(CORE | OTHER),
        "test_targets_by_country": dict(Counter(row["country"] for row in panel)),
        "learned_fit_count": len(all_metrics),
        "learned_prediction_rows": len(core_rows) + len(other_rows),
        "prediction_range_fraction": [
            min(float(row["y_pred"]) for row in core_rows + other_rows),
            max(float(row["y_pred"]) for row in core_rows + other_rows),
        ],
        "per_seed_metrics_checked": all_metrics,
    }
    assert outcome["learned_fit_count"] == 50 and outcome["learned_prediction_rows"] == 2600
    (results / "fit_verification.json").write_text(json.dumps(outcome, indent=2) + "\n", encoding="utf-8")
    print({key: value for key, value in outcome.items() if key != "per_seed_metrics_checked"})


if __name__ == "__main__":
    main()

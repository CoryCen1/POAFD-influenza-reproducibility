"""Score the frozen Mexico and Canada holdouts without fitting any models.

Run from the refit directory with ``python code/score_refit.py``. To compare
with the historical rescoring, add ``--archived-summary data/archived_summary.csv``.
Error metrics are in percentage points. The moving-block intervals resample
common test weeks and retain every seed within each sampled week.
"""

import argparse
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZipFile

import numpy as np
import pandas as pd


TEST_YEARS = {"Mexico": 2019, "Canada": 2025}
TEST_WEEKS = tuple(range(1, 53))
LEARNED_MODELS = ("IF+Energy", "Transformer", "XGBoost", "LSTM", "PatchTST")
SEEDS = tuple(range(2026, 2031))
REFERENCE_LAGS = {"Persistence": 1, "Seasonal lag 52": 52}
REFERENCE_SEED = -1
BLOCK_LENGTHS = (4, 8, 13)
BLOCK_DRAWS = 12_000
BLOCK_BASE_SEED = 20261125
WEEK_KEY = ["country", "year", "week", "week_start"]
PREDICTION_COLUMNS = [*WEEK_KEY, "model", "seed", "y_true", "y_pred"]
METRIC_FIELDS = ("rmse_pp", "mae_pp", "r2")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def normalize(frame, integer_columns, numeric_columns, source):
    """Normalize CSV types before comparing dates, keys, and observations."""
    frame = frame.copy()
    frame["week_start"] = pd.to_datetime(frame["week_start"], format="%Y-%m-%d")
    require(frame["week_start"].notna().all(), f"{source}: missing week_start")
    for column in (*integer_columns, *numeric_columns):
        values = pd.to_numeric(frame[column])
        require(np.isfinite(values).all(), f"{source}: {column} must contain finite values")
        if column in integer_columns:
            require((values % 1 == 0).all(), f"{source}: {column} must be integer-valued")
            values = values.astype("int64")
        frame[column] = values
    return frame


def load_inputs(data_path):
    columns = [*WEEK_KEY, "index_in_country", "value_fraction", "split"]
    source = pd.read_csv(data_path, usecols=columns, float_precision="round_trip")
    source = normalize(source, ("year", "week", "index_in_country"), ("value_fraction",), data_path)
    require(set(source["country"]) == TEST_YEARS.keys(), f"{data_path}: unexpected countries")
    require(source["value_fraction"].between(0, 1).all(), f"{data_path}: positivity must be a fraction")
    require(not source.duplicated(["country", "year", "week"]).any(), f"{data_path}: duplicate source week")
    source = source.sort_values(["country", "index_in_country"])
    targets = {}
    references = []
    for country, test_year in TEST_YEARS.items():
        history = source.loc[source["country"].eq(country)]
        source_indices = history["index_in_country"].to_numpy()
        dates = history["week_start"].to_numpy()
        require(np.all(np.diff(source_indices) == 1), f"{country}: source indices must be consecutive")
        require(np.all(np.diff(dates) > np.timedelta64(0, "D")), f"{country}: source dates must increase")
        is_test = history["split"].eq("test")
        test = history.loc[is_test, [*WEEK_KEY, "value_fraction"]].rename(columns={"value_fraction": "y_true"})
        expected_weeks = [(test_year, week) for week in TEST_WEEKS]
        require(list(zip(test["year"], test["week"])) == expected_weeks, f"{country}: unexpected source test weeks")
        require(
            np.all(np.diff(test["week_start"].to_numpy()) == np.timedelta64(7, "D")),
            f"{country}: test targets must be one week apart",
        )
        targets[country] = test
        for model, lag in REFERENCE_LAGS.items():
            prediction = history["value_fraction"].shift(lag).loc[is_test].to_numpy()
            require(np.isfinite(prediction).all(), f"{country}: missing history for {model}")
            references.append(test.assign(model=model, seed=REFERENCE_SEED, y_pred=prediction))
    return targets, pd.concat(references, ignore_index=True)[PREDICTION_COLUMNS]


def load_learned_predictions(paths, targets):
    predictions = pd.concat(
        [pd.read_csv(path, usecols=PREDICTION_COLUMNS, float_precision="round_trip") for path in paths],
        ignore_index=True,
    )
    predictions = normalize(predictions, ("year", "week", "seed"), ("y_true", "y_pred"), "Prediction CSVs")
    require(not predictions.duplicated([*WEEK_KEY, "model", "seed"]).any(), "Duplicate prediction keys")
    groups = predictions.groupby(["country", "model", "seed"], dropna=False)
    expected_groups = {
        (country, model, seed) for country in TEST_YEARS for model in LEARNED_MODELS for seed in SEEDS
    }
    actual_groups = set(groups.indices)
    require(
        actual_groups == expected_groups,
        f"Prediction groups do not match. Missing: {expected_groups - actual_groups}. "
        f"Unexpected: {actual_groups - expected_groups}.",
    )
    for (country, model, seed), group in groups:
        target = targets[country]
        label = f"{country} / {model} / seed {seed}"
        scored = group.sort_values("week_start")
        require(
            scored[WEEK_KEY].reset_index(drop=True).equals(target[WEEK_KEY].reset_index(drop=True)),
            f"{label}: prediction dates or target keys do not match the source test weeks",
        )
        require(
            np.allclose(scored["y_true"], target["y_true"], rtol=0, atol=1e-10),
            f"{label}: prediction truth values differ from source fractions",
        )
    return predictions


def score_per_run(errors_pp, tss_pp):
    squared = errors_pp**2
    return {
        "rmse_pp": np.sqrt(squared.mean(axis=0)),
        "mae_pp": np.abs(errors_pp).mean(axis=0),
        "r2": 1.0 - squared.sum(axis=0) / tss_pp,
    }


def resampled_scores(errors_pp, indices):
    """Return one mean across seeds per block resampling draw and metric."""
    return {
        "rmse_pp": np.sqrt((errors_pp**2)[indices].mean(axis=1)).mean(axis=1),
        "mae_pp": np.abs(errors_pp)[indices].mean(axis=1).mean(axis=1),
    }


def moving_block_indices(n_weeks, length):
    rng = np.random.default_rng(BLOCK_BASE_SEED + length)
    n_blocks = (n_weeks + length - 1) // length
    starts = rng.integers(0, n_weeks - length + 1, size=(BLOCK_DRAWS, n_blocks))
    stacks = starts[..., None] + np.arange(length)
    return stacks.reshape(BLOCK_DRAWS, -1)[:, :n_weeks]


def score_predictions(targets, predictions):
    metrics = []
    intervals = []
    models = (*LEARNED_MODELS, *REFERENCE_LAGS)
    for country, test_year in TEST_YEARS.items():
        target = targets[country]
        y_true = target["y_true"].to_numpy()
        n_weeks = len(y_true)
        errors = {}
        means = {}
        tss_pp = np.sum(((y_true - y_true.mean()) * 100) ** 2)
        require(tss_pp > 0, f"{country}: R² is undefined for constant observations")
        country_predictions = predictions.loc[predictions["country"].eq(country)]
        for model in models:
            forecasts = country_predictions.loc[country_predictions["model"].eq(model)]
            matrix = forecasts.pivot(index="week_start", columns="seed", values="y_pred")
            errors[model] = (matrix.loc[target["week_start"]].to_numpy() - y_true[:, None]) * 100
            scores = score_per_run(errors[model], tss_pp)
            means[model] = {name: values.mean() for name, values in scores.items()}
            row = dict(country=country, test_year=test_year, model=model, n_runs=matrix.shape[1], n_weeks=n_weeks)
            for name, values in scores.items():
                row[f"{name}_mean"] = means[model][name]
                row[f"{name}_sd_ddof0"] = values.std(ddof=0)
            metrics.append(row)

        for length in BLOCK_LENGTHS:
            indices = moving_block_indices(n_weeks, length)
            proposed = resampled_scores(errors["IF+Energy"], indices)
            for comparator in models[1:]:
                comparison = resampled_scores(errors[comparator], indices)
                for metric, scores in proposed.items():
                    lower, upper = np.quantile(scores - comparison[metric], [0.025, 0.975])
                    intervals.append(dict(
                        country=country, test_year=test_year, comparator=comparator, metric=metric,
                        n_weeks=n_weeks, block_weeks=length, draws=BLOCK_DRAWS,
                        diff_if_energy_minus_ref=means["IF+Energy"][metric] - means[comparator][metric],
                        lower_95=lower, upper_95=upper,
                    ))
    return pd.DataFrame(metrics), pd.DataFrame(intervals)


def compare_archive(metrics, source):
    if source.suffix.lower() == ".zip":
        with ZipFile(source) as archive, archive.open("external/external_summary.csv") as csv_file:
            archived = pd.read_csv(csv_file)
    else:
        archived = pd.read_csv(source)
    columns = {
        "RMSE_percentage_points_mean": "rmse_pp_archived",
        "MAE_percentage_points_mean": "mae_pp_archived",
        "R2_mean": "r2_archived",
        "evidence": "archive_evidence",
    }
    keys = ["country", "test_year", "model"]
    old_models = {
        "POAFD_ENERGY_IF": "IF+Energy",
        "persistence": "Persistence",
        "seasonal_lag52_retained_rows": "Seasonal lag 52",
    }
    archived["model"] = archived["model"].replace(old_models)
    archived = archived[[*keys, *columns]].rename(columns=columns)
    paired = metrics[[*keys, *(f"{m}_mean" for m in METRIC_FIELDS)]].merge(
        archived, on=keys, how="left", validate="one_to_one",
    )
    require(paired[list(columns.values())].notna().all().all(), "Missing archived method means or evidence")
    for metric in METRIC_FIELDS:
        paired = paired.rename(columns={f"{metric}_mean": f"{metric}_refit"})
        paired[f"{metric}_refit_minus_archived"] = paired[f"{metric}_refit"] - paired[f"{metric}_archived"]
    return paired


def save_csv(frame, destination):
    temp_path = None
    try:
        with NamedTemporaryFile(dir=destination.parent, suffix=".tmp", delete=False) as handle:
            temp_path = Path(handle.name)
        frame.to_csv(temp_path, index=False, date_format="%Y-%m-%d", lineterminator="\n")
        temp_path.replace(destination)
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="Private refit directory containing data/ and results/")
    parser.add_argument("--archived-summary", type=Path, help="Archived external_summary.csv or prior reviewer ZIP")
    args = parser.parse_args()
    results = args.root / "results"
    targets, references = load_inputs(args.root / "data" / "inputs.csv")
    learned = load_learned_predictions(
        [results / "core_predictions.csv", results / "other_predictions.csv"], targets,
    )
    metrics, intervals = score_predictions(targets, pd.concat([learned, references], ignore_index=True))
    tables = {"metrics.csv": metrics, "paired_intervals.csv": intervals, "deterministic_predictions.csv": references}
    if args.archived_summary is not None:
        tables["archived_vs_refit.csv"] = compare_archive(metrics, args.archived_summary)
    for name, frame in tables.items():
        save_csv(frame, results / name)
        print(f"{len(frame):>4} rows  {results / name}")


if __name__ == "__main__":
    main()

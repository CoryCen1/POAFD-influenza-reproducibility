"""Replay the fixed-reference snapshot comparisons and historical error diagnostics."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from score_china import arrays, mae, rmse


ROOT = Path(__file__).resolve().parents[1]
SCORE_KEY = ["test_year", "region", "algorithm", "split"]
FORECAST_KEY = SCORE_KEY + ["year", "week", "origin_idx", "target_idx", "seed"]
CI_KEY = ["test_year", "region", "comparator", "metric", "block_weeks", "n_weeks", "draws"]
CI_COLUMNS = ["diff_if_energy_minus_ref", "lower_95", "upper_95"]
METRICS = {"rmse_pp": rmse, "mae_pp": mae}


def verify_snapshot_keys(corrected, original):
    """Check matching target weeks and identical southern forecasts."""
    fields = FORECAST_KEY + ["y_true", "y_pred"]
    joined = corrected[fields].merge(
        original[fields], on=FORECAST_KEY, suffixes=("_corrected", "_snapshot"),
        how="outer", validate="one_to_one", indicator=True,
    )
    assert (joined["_merge"] == "both").all(), "The snapshots have different forecast keys"
    np.testing.assert_array_equal(joined["y_true_corrected"], joined["y_true_snapshot"])
    south = joined.loc[joined["region"] == "ILI% S"]
    np.testing.assert_array_equal(south["y_pred_corrected"], south["y_pred_snapshot"])
    return len(south)


def summarize_runs(forecasts):
    """Compute separate means and population SDs over the five fitted seeds."""
    summaries = {}
    for (test_year, region, split), rows in forecasts.groupby(["test_year", "region", "split"]):
        actual, curves = arrays(rows)
        for algorithm, predicted in curves.items():
            assert predicted.shape == (52, 5), (test_year, region, algorithm, split)
            mse = np.square(actual[:, None] - predicted).mean(axis=0)
            values = {
                "rmse": np.sqrt(mse),
                "mae": np.abs(actual[:, None] - predicted).mean(axis=0),
                "r2": 1 - mse / np.var(actual),
                "pearson_r": [np.corrcoef(actual, curve)[0, 1] for curve in predicted.T],
            }
            key = (test_year, region, algorithm, split)
            summaries[key] = {f"{metric}_{field}": stat(sample)
                              for metric, sample in values.items()
                              for field, stat in (("mean", np.mean), ("std", np.std))}
    return summaries


def verify_snapshot_summary(corrected, original, reference):
    expected = reference.set_index(SCORE_KEY, verify_integrity=True)
    versions = {name: summarize_runs(rows) for name, rows in
                (("corrected", corrected), ("snapshot", original))}
    for name, summary in versions.items():
        assert set(summary) == set(expected.index)
        assert (expected[f"n_seeds_{name}"] == 5).all()
        for key, computed in summary.items():
            row = expected.loc[key]
            np.testing.assert_allclose(
                list(computed.values()), [row[f"{metric}_{name}"] for metric in computed],
                atol=1e-12, rtol=0, err_msg=f"{name} {key}",
            )
    for key, row in expected.iterrows():
        corrected_scores, snapshot_scores = (versions[name][key] for name in ("corrected", "snapshot"))
        for metric in ("rmse", "mae", "r2", "pearson_r"):
            field = f"{metric}_mean"
            np.testing.assert_allclose(
                corrected_scores[field] - snapshot_scores[field],
                row[f"{metric}_change_corrected_minus_snapshot"], atol=1e-12, rtol=0,
            )
    return len(expected)


def test_errors(learned, naive):
    forecasts = pd.concat([learned.query("split == 'test'"), naive], ignore_index=True)
    result = {}
    for key, rows in forecasts.groupby(["test_year", "region"]):
        actual, curves = arrays(rows)
        result[key] = {name: actual[:, None] - predicted for name, predicted in curves.items()}
    return result


def replay_intervals(errors, template):
    """Use the same paired moving blocks and deterministic seed as score_china.py."""
    scores = []
    block_draws = {}
    for row in template.itertuples(index=False):
        length, n, draws = row.block_weeks, row.n_weeks, row.draws
        draw_key = (length, n, draws)
        if draw_key not in block_draws:
            rng = np.random.default_rng(20261125 + length)
            starts = rng.integers(0, n - length + 1, size=(draws, (n + length - 1) // length))
            block_draws[draw_key] = (starts[..., None] + np.arange(length)).reshape(draws, -1)[:, :n]
        indices = block_draws[draw_key]
        fold = errors[row.test_year, row.region]
        proposed, baseline = fold["IF+Energy"], fold[row.comparator]
        measure = METRICS[row.metric]
        draws_diff = measure(proposed[indices]) - measure(baseline[indices])
        center = measure(proposed) - measure(baseline)
        lower, upper = np.quantile(draws_diff, (0.025, 0.975))
        scores.append((center, lower, upper))
    return template[CI_KEY].assign(**dict(zip(CI_COLUMNS, np.asarray(scores).T)))


def influential_weeks(actual, proposed, baseline):
    high = np.argsort(-actual, kind="stable")[:13]
    gain = (baseline ** 2).mean(axis=1) - (proposed ** 2).mean(axis=1)
    top = np.argsort(-gain, kind="stable")[:3]
    return high, gain, top


def rmse_difference_excluding(proposed, baseline, excluded):
    keep = np.ones(len(proposed), dtype=bool)
    keep[excluded] = False
    return rmse(proposed[keep]) - rmse(baseline[keep])


def compare_table(records, reference, keys):
    actual = pd.DataFrame(records).set_index(keys, verify_integrity=True).sort_index()
    expected = reference.set_index(keys, verify_integrity=True).sort_index()
    pd.testing.assert_frame_equal(
        actual[expected.columns], expected, check_dtype=False, atol=1e-12, rtol=0,
    )
    return len(expected)


def verify_legacy_diagnostics(forecasts, reference):
    """Repeat the historical 13 highest-ILI and top-three gain exclusions."""
    scores = []
    assert set(forecasts["year"]) == {2025}
    for region, rows in forecasts.groupby("region"):
        aligned = rows.assign(run=rows["run"].fillna(0).astype(int))
        observed = aligned.groupby("week")["observed_ili_pct"]
        assert len(observed) == 52 and (observed.nunique() == 1).all()
        actual = observed.first().to_numpy()
        curves = {name: q.pivot(index="week", columns="run", values="predicted_ili_pct").to_numpy()
                  for name, q in aligned.groupby("model")}
        assert all(np.isfinite(curve).all() and curve.shape[0] == 52 for curve in curves.values())
        weeks = observed.first().index.to_numpy()
        proposed = actual[:, None] - curves.pop("POAFD-Transformer")
        for name, predicted in curves.items():
            baseline = actual[:, None] - predicted
            high, gain, top = influential_weeks(actual, proposed, baseline)
            scores.append({
                "region": region, "reference": name, "n_weeks": len(actual),
                "strict_win_fraction": (np.abs(proposed) < np.abs(baseline)).mean(),
                "mse_gain_sum": gain.sum(),
                "mse_gain_top_ili_quartile_sum": gain[high].sum(),
                "mse_gain_top_three_contributors_sum": gain[top].sum(),
                "top_three_contributor_weeks": " ".join(map(str, weeks[top])),
                "delta_rmse_excluding_top_ili_quartile_pp":
                    rmse_difference_excluding(proposed, baseline, high),
                "delta_rmse_excluding_top_three_contributors_pp":
                    rmse_difference_excluding(proposed, baseline, top),
            })
    return compare_table(scores, reference, ["region", "reference"])


def verify_revised_diagnostics(corrected, naive, results):
    """Reconstruct the corrected high-activity and peak summaries from held-out rows."""
    forecast = pd.concat([corrected.query("split == 'test'"), naive], ignore_index=True)
    high_activity, peaks = [], []
    for (year, region), rows in forecast.groupby(["test_year", "region"]):
        actual, curves = arrays(rows)
        weeks = np.sort(rows["week"].unique())
        observed_peak = int(np.argmax(actual))
        proposed = actual[:, None] - curves["IF+Energy"]
        for name, predicted in curves.items():
            seeds = sorted(rows.loc[rows["algorithm"] == name, "seed"].unique())
            for col, seed in enumerate(seeds):
                peak = int(np.argmax(predicted[:, col]))
                peaks.append({
                    "test_year": year, "region": region, "algorithm": name, "seed": seed,
                    "observed_peak_week": weeks[observed_peak], "observed_peak_ili_pct": actual[observed_peak],
                    "predicted_peak_week": weeks[peak], "peak_timing_error_weeks": weeks[peak] - weeks[observed_peak],
                    "predicted_at_observed_peak": predicted[observed_peak, col],
                    "bias_at_observed_peak_pp": predicted[observed_peak, col] - actual[observed_peak],
                })
            if name == "IF+Energy":
                continue
            baseline = actual[:, None] - predicted
            high, gain, top = influential_weeks(actual, proposed, baseline)
            high_activity.append({
                "test_year": year, "region": region, "comparator": name,
                "n_weeks": len(actual), "n_high_activity": len(high),
                "high_activity_weeks": ",".join(map(str, sorted(weeks[high]))),
                "strict_win_fraction": (np.abs(proposed) < np.abs(baseline)).mean(),
                "sum_squared_error_gain": gain.sum(), "gain_in_high_activity_weeks": gain[high].sum(),
                "largest_three_gain_weeks": ",".join(map(str, weeks[top])),
                "delta_rmse_excluding_high_activity": rmse_difference_excluding(proposed, baseline, high),
                "delta_rmse_excluding_largest_three_gains": rmse_difference_excluding(proposed, baseline, top),
            })
    peak_keys = ["test_year", "region", "algorithm"]
    peak_table = pd.DataFrame(peaks)
    peak_summary = peak_table.groupby(peak_keys).agg(
        observed_peak_week=("observed_peak_week", "first"),
        peak_timing_error_mean=("peak_timing_error_weeks", "mean"),
        bias_at_observed_peak_mean_pp=("bias_at_observed_peak_pp", "mean"),
    ).reset_index()
    n_high = compare_table(high_activity, pd.read_csv(results / "china_high_activity_diagnostics.csv"),
                           ["test_year", "region", "comparator"])
    n_peak = compare_table(peaks, pd.read_csv(results / "china_peak_diagnostics_by_run.csv"), peak_keys + ["seed"])
    n_groups = compare_table(peak_summary, pd.read_csv(results / "china_peak_diagnostics_summary.csv"), peak_keys)
    return n_high, n_peak, n_groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=ROOT,
                        help="Repository with the validated research payload overlaid")
    parser.add_argument("--output", type=Path,
                        help="Optional new CSV for reconstructed original-snapshot intervals")
    args = parser.parse_args()
    results = args.data_root / "results"
    corrected = pd.read_csv(results / "china_learning_predictions.csv")
    original = pd.read_csv(results / "china_snapshot_learning_predictions.csv")
    naive = pd.read_csv(results / "china_naive_predictions.csv")
    south_rows = verify_snapshot_keys(corrected, original)
    summary_count = verify_snapshot_summary(
        corrected, original, pd.read_csv(results / "china_all_years_input_sensitivity.csv"),
    )
    template = pd.read_csv(results / "china_paired_block_intervals.csv")
    corrected_intervals = replay_intervals(test_errors(corrected, naive), template)
    np.testing.assert_allclose(corrected_intervals[CI_COLUMNS], template[CI_COLUMNS], atol=1e-12, rtol=0)
    original_intervals = replay_intervals(test_errors(original, naive), template)
    south = template["region"] == "ILI% S"
    np.testing.assert_array_equal(original_intervals.loc[south, CI_COLUMNS],
                                  corrected_intervals.loc[south, CI_COLUMNS])
    legacy = args.data_root / "legacy_audit"
    legacy_rows = verify_legacy_diagnostics(
        pd.read_csv(legacy / "submitted_2025_weekly_predictions.csv"),
        pd.read_csv(legacy / "submitted_2025_error_diagnostics.csv"),
    )
    n_high, n_peak, n_groups = verify_revised_diagnostics(corrected, naive, results)
    print(f"Verified {summary_count} skill summaries per snapshot and {south_rows} identical southern prediction records.")
    print(f"Replayed {len(template)} corrected and {len(original_intervals)} original-snapshot paired intervals.")
    print(f"Verified {legacy_rows} historical 2025 diagnostics including ARIMA and LSTM.")
    print(f"Verified {n_high} corrected high-activity results, {n_peak} peak runs and {n_groups} peak summaries.")
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8", newline="") as stream:
            original_intervals.to_csv(stream, index=False)


if __name__ == "__main__":
    main()

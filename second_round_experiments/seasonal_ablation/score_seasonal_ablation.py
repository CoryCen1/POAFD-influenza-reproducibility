"""Score fixed China seasonality ablations with the manuscript's paired resampling."""

import argparse
from io import BytesIO
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
import pandas as pd

from train_seasonal_ablation import ABLATION, PACKAGE, SEEDS, write_csv


CONTRASTS = (("IF+Energy", ABLATION), (ABLATION, "Energy-only"), ("IF+Energy", "Energy-only"))
BLOCK_LENGTHS = (4, 8, 13)
DRAWS = 12000
STATS_SEED = 20261125


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    sys.path.insert(0, str(PACKAGE / "code"))
    from score_china import arrays, mae, rmse

    rows = pd.read_csv(args.out / "paired_input_predictions.csv", float_precision="round_trip")
    assert len(rows) == 3 * 2 * 3 * 2 * 5 * 52
    identifiers = ["snapshot", "test_year", "region", "algorithm", "week", "seed"]
    assert not rows.duplicated(identifiers).any() and rows["split"].eq("test").all()
    nz = rows.query("algorithm == @ABLATION")
    reused = nz.loc[nz["fit_source"].eq("reused_identical_corrected_south")]
    original_south = nz.query("snapshot == 'original' and region == 'ILI% S'")
    assert reused.equals(original_south) and len(reused) == 3 * 5 * 52
    pd.testing.assert_frame_equal(
        original_south.drop(columns=["snapshot", "fit_source"]).reset_index(drop=True),
        nz.query("snapshot == 'corrected' and region == 'ILI% S'").drop(columns=["snapshot", "fit_source"]).reset_index(drop=True),
        check_exact=True,
    )

    draws_by_length = {}
    n_weeks = 52
    for block in BLOCK_LENGTHS:
        rng = np.random.default_rng(STATS_SEED + block)
        starts = rng.integers(0, n_weeks - block + 1, size=(DRAWS, (n_weeks + block - 1) // block))
        draws_by_length[block] = (starts[..., None] + np.arange(block)).reshape(DRAWS, -1)[:, :n_weeks]

    metrics = []
    summaries = []
    comparisons = []
    for (snapshot, year, region), cell in rows.groupby(["snapshot", "test_year", "region"], sort=False):
        keys = {"snapshot": snapshot, "test_year": year, "region": region}
        actual, forecasts = arrays(cell)
        assert set(forecasts) == {"IF+Energy", ABLATION, "Energy-only"}
        errors = {model: actual[:, None] - prediction for model, prediction in forecasts.items()}
        for model, error in errors.items():
            assert error.shape == (n_weeks, len(SEEDS))
            assert list(sorted(cell.loc[cell["algorithm"].eq(model), "seed"].unique())) == list(SEEDS)
            rmse_by_seed = np.sqrt((error ** 2).mean(axis=0))
            mae_by_seed = abs(error).mean(axis=0)
            for seed, a, b in zip(SEEDS, rmse_by_seed, mae_by_seed):
                metrics.append({**keys, "algorithm": model, "seed": seed, "n_weeks": n_weeks, "rmse_pp": a, "mae_pp": b})
            summaries.append({
                **keys, "algorithm": model, "n_seeds": len(SEEDS), "n_weeks": n_weeks,
                "rmse_mean_pp": rmse_by_seed.mean(), "rmse_population_sd_pp": rmse_by_seed.std(ddof=0),
                "mae_mean_pp": mae_by_seed.mean(), "mae_population_sd_pp": mae_by_seed.std(ddof=0),
            })
        for a, b in CONTRASTS:
            for metric, stat in [("rmse_pp", rmse), ("mae_pp", mae)]:
                point = stat(errors[a]) - stat(errors[b])
                for block, indices in draws_by_length.items():
                    sampled = stat(errors[a][indices]) - stat(errors[b][indices])
                    low, high = np.quantile(sampled, [0.025, 0.975])
                    comparisons.append({
                        **keys, "model": a, "comparator": b, "metric": metric, "n_weeks": n_weeks,
                        "block_weeks": block, "draws": DRAWS, "diff_model_minus_comparator": point,
                        "lower_95": low, "upper_95": high,
                    })

    paired = pd.DataFrame(comparisons)
    with ZipFile(args.archive) as archive:
        frozen = pd.read_csv(BytesIO(archive.read("results/china_paired_block_intervals.csv")))
    expected = frozen.query("comparator == 'Energy-only'").set_index(["test_year", "region", "metric", "block_weeks"]).sort_index()
    reproduced = paired.query("snapshot == 'corrected' and model == 'IF+Energy' and comparator == 'Energy-only'").set_index(expected.index.names).sort_index()
    assert expected.index.equals(reproduced.index)
    np.testing.assert_allclose(
        expected[["diff_if_energy_minus_ref", "lower_95", "upper_95"]],
        reproduced[["diff_model_minus_comparator", "lower_95", "upper_95"]],
        atol=1e-12, rtol=0,
    )
    assert len(metrics) == 180 and len(summaries) == 36 and len(paired) == 216
    write_csv(args.out / "metrics_by_seed.csv", pd.DataFrame(metrics))
    write_csv(args.out / "metrics_summary.csv", pd.DataFrame(summaries))
    write_csv(args.out / "paired_intervals.csv", paired)
    print(f"Verified {len(rows)} predictions, {len(metrics)} per-seed metric rows, {len(paired)} paired intervals and {len(expected)} original interval checks.")


if __name__ == "__main__":
    main()

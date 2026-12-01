"""Stress-test two POAFD dictionary settings on the frozen corrected China folds."""

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
import hashlib
import importlib.util
from io import BytesIO
import json
import os
from pathlib import Path
import sys
from zipfile import ZipFile

for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
CANDIDATES = {"reference": (0.85, 0.05), "radius_090": (0.90, 0.05), "spacing_010": (0.85, 0.10)}
REGIONS = {"N": "ILI% N", "S": "ILI% S"}
FOLDS = (2023, 2024, 2025)
SEEDS = tuple(range(2026, 2031))
CORRECTED = "reproduction/data/corrections/rawdata_official_3_corrections_v1_20261028.xlsx"
BUILDER = "methods_sensitivity/build_feature_cache.py"
TRAIN = "reproduction/run_china.py"
RUNTIME = "reproduction/code/retrained/original_runtime.py"
PROTOCOL = "reproduction/code/retrained/paper_protocol.py"
SOURCE = "reproduction/code/original/Compare_rolling_IF_energy_TrainValCheck.py"
PREDICTIONS = "results/china_learning_predictions.csv"
ENGINE = None
DICTIONARIES = {}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def materialize(archive, cache):
    paths = (CORRECTED, BUILDER, TRAIN, RUNTIME, PROTOCOL, SOURCE)
    with ZipFile(archive) as zipped:
        for name in paths:
            dest = cache / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            raw = zipped.read(name) if name == CORRECTED else (REPO / name).read_bytes()
            if dest.exists():
                if dest.read_bytes() != raw:
                    raise ValueError(f"Source conflict: {dest}")
            else:
                dest.write_bytes(raw)


def initialize(cache):
    global ENGINE
    ENGINE = load_module("feature_engine", cache / BUILDER)
    ENGINE.init(source=cache / SOURCE)
    ENGINE.CONFIGS = {"K35_f4": (35, 4.0)}


def update_dictionary(name):
    radius, spacing = CANDIDATES[name]
    env = ENGINE.ENV
    env["POAFD_R"], env["POAFD_DIST"] = radius, spacing
    if name not in DICTIONARIES:
        points = env["Unit_Disk"](spacing, radius)
        exponent = np.exp(ENGINE.T * 1j)
        atoms = np.stack([env["e_a"](point, exponent) for point in points])
        kernels = np.stack([
            atom / np.sqrt(np.real(env["intg"](atom, atom, W=ENGINE.W)) + 1e-12)
            for atom in atoms
        ])
        DICTIONARIES[name] = (kernels, np.conj(kernels))
    ENGINE.BASE, ENGINE.CONJ_BASE = DICTIONARIES[name]
    return len(ENGINE.BASE)


def featurize(job):
    name, region, values = job
    n_dictionary = update_dictionary(name)
    arrays = []
    for row, window in enumerate(np.lib.stride_tricks.sliding_window_view(values[:-1], 52)):
        feature = ENGINE.features(window)["K35_f4"]
        ENGINE.check_array(feature)
        if row in {0, 421, 626, 678, 729}:
            expected = ENGINE.direct(window, 35, 4.0)
            np.testing.assert_allclose(feature, expected, atol=1e-9, rtol=1e-9)
        arrays.append(feature)
    return name, region, np.stack(arrays), n_dictionary


def data_frame(cache):
    import pandas as pd
    body = pd.read_excel(cache / CORRECTED).sort_values(["year", "week"]).reset_index(drop=True)
    assert len(body) == 782 and body[["year", "week"]].duplicated().sum() == 0
    return body


def build_features(cache, output, workers):
    body = data_frame(cache)
    tasks = [
        (name, label, body[region].to_numpy(float))
        for name in CANDIDATES if name != "reference"
        for label, region in REGIONS.items()
    ]
    with ProcessPoolExecutor(max_workers=workers, initializer=initialize, initargs=(cache,)) as pool:
        for name, label, array, n_dictionary in pool.map(featurize, tasks):
            assert array.shape == (730, 52, 6)
            np.save(output / f"{name}_{label}.npy", array, allow_pickle=False)
            print(f"Verified features: {name} {label}, dictionary size {n_dictionary}", flush=True)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def fit(cache, output):
    import pandas as pd
    import torch
    sys.path.insert(0, str(cache / "reproduction/code/retrained"))
    from original_runtime import load_original
    from paper_protocol import paper_train_once

    assert torch.cuda.is_available()
    original = load_original("cuda")
    train_once = paper_train_once(original)
    body = data_frame(cache)
    run_dir = output / "fit_rows"
    run_dir.mkdir(exist_ok=True)
    scalers = []
    for name in CANDIDATES:
        if name == "reference":
            continue
        for label, region in REGIONS.items():
            windows = np.load(output / f"{name}_{label}.npy", allow_pickle=False)
            values = body[region].to_numpy(float)
            for test_year in FOLDS:
                original.TEST_YEAR = test_year
                train = [i - 1 for i in body.index[(body.year < test_year - 1) & (body.index >= 52)]]
                val = [i - 1 for i in body.index[body.year.eq(test_year - 1)]]
                test = [i - 1 for i in body.index[body.year.eq(test_year)]]
                assert len(val) == len(test) == 52 and train[-1] < val[0] < test[0]
                fit_windows = windows[np.asarray(train) - 51].reshape(-1, 6)
                mean, scale = fit_windows.mean(axis=0), fit_windows.std(axis=0)
                scale = np.where(scale < 1e-12, 1.0, scale)
                standardized = (windows - mean) / scale
                scalers.append({"candidate": name, "region": region, "test_year": test_year,
                                "train_origin_min": train[0], "train_origin_max": train[-1],
                                "mean": mean.tolist(), "scale": scale.tolist()})

                class FixedCache:
                    def get(self, region_name, origin):
                        assert region_name == region
                        return standardized[origin - 51]

                input_cache = FixedCache()
                for seed in SEEDS:
                    stem = f"{name}_{label}_{test_year}_{seed}"
                    path = run_dir / (stem + ".csv")
                    if path.exists():
                        continue
                    original.seed_everything(seed)
                    model, loss, val_loss, stopped, found_train, found_val = train_once(
                        body, region, val[-1] + 1, input_cache, []
                    )
                    assert found_train == train and found_val == val
                    assert np.isfinite(loss).all() and np.isfinite(val_loss).all()
                    records = []
                    for split, origins in (("validation", val), ("test", test)):
                        *_, actual, pred = original.evaluate_on_origins(model, values, region, origins, input_cache, [])
                        assert np.array_equal(body.iloc[np.asarray(origins) + 1][region].to_numpy(), actual)
                        for origin, y, estimate in zip(origins, actual, pred):
                            row = body.iloc[origin + 1]
                            records.append(dict(candidate=name, test_year=test_year, region=region, seed=seed,
                                                split=split, year=int(row.year), week=int(row.week), y_true=y, y_pred=estimate))
                    pd.DataFrame(records).to_csv(path.with_suffix(".tmp"), index=False)
                    path.with_suffix(".tmp").replace(path)
                    write_json(run_dir / (stem + ".json"), {
                        "best_epoch": int(np.argmin(val_loss)) + 1,
                        "stopped_epoch": int(stopped), "validation_delta_mse": list(val_loss),
                    })
                    print(f"Fit complete: {stem}", flush=True)
    assert len(list(run_dir.glob("*.csv"))) == 60
    write_json(output / "scalers.json", scalers)
    write_json(output / "fit_protocol.json", {
        "configs": CANDIDATES, "seeds": SEEDS, "folds": FOLDS, "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__, "input_sha256": sha(cache / CORRECTED), "source_sha256": sha(cache / SOURCE),
        "script_sha256": sha(Path(__file__)),
        "selection": "lowest mean validation RMSE independent per region/target-year, ties favor registered order",
    })


def block_indices(length):
    random = np.random.default_rng(20261125 + length)
    starts = random.integers(0, 52 - length + 1, size=(12000, int(np.ceil(52 / length))))
    return (starts[..., None] + np.arange(length)).reshape(12000, -1)[:, :52]


def run_metrics(errors):
    return float(np.sqrt(np.mean(errors ** 2, axis=1)).mean()), float(np.abs(errors).mean(axis=1).mean())


def score(archive, output):
    import pandas as pd
    with ZipFile(archive) as zipped:
        baseline = pd.read_csv(BytesIO(zipped.read(PREDICTIONS)))
    baseline = baseline.loc[baseline.algorithm.eq("IF+Energy")].assign(candidate="reference")
    candidates = pd.concat([pd.read_csv(path) for path in sorted((output / "fit_rows").glob("*.csv"))])
    all_rows = pd.concat([baseline[candidates.columns], candidates], ignore_index=True)
    all_rows.to_csv(output / "predictions.csv", index=False)
    metric_rows, selected_rows, interval_rows = [], [], []
    for (region, year), part in all_rows.groupby(["region", "test_year"]):
        measured, errors = {}, {}
        for (name, split), panel in part.groupby(["candidate", "split"]):
            panel = panel.sort_values(["seed", "year", "week"])
            assert panel.groupby("seed").size().to_dict() == dict.fromkeys(SEEDS, 52)
            assert not panel.duplicated(["seed", "year", "week"]).any()
            truth = panel.y_true.to_numpy().reshape(5, 52)
            ref = part.loc[part.candidate.eq("reference") & part.split.eq(split)].sort_values(["seed", "year", "week"])
            assert np.array_equal(ref[["year", "week", "seed"]].to_numpy(), panel[["year", "week", "seed"]].to_numpy())
            np.testing.assert_allclose(truth.ravel(), ref.y_true, rtol=0, atol=1e-12)
            err = panel.y_pred.to_numpy().reshape(5, 52) - truth
            rmse, mae = run_metrics(err)
            measured[(name, split)] = (rmse, mae)
            errors[(name, split)] = err
            metric_rows.append(dict(region=region, test_year=year, candidate=name, split=split, rmse_pp=rmse, mae_pp=mae))
        min_validation = min(measured[(name, "validation")][0] for name in CANDIDATES)
        selected = next(name for name in CANDIDATES if measured[(name, "validation")][0] <= min_validation + 1e-12)
        rmse, mae = measured[(selected, "test")]
        anchor_rmse, anchor_mae = measured[("reference", "test")]
        selected_rows.append(dict(region=region, test_year=year, selected=selected, validation_rmse=measured[(selected, "validation")][0],
                                  test_rmse=rmse, test_mae=mae, difference_rmse=rmse-anchor_rmse, difference_mae=mae-anchor_mae))
        reference = errors[("reference", "test")]
        for name in (*[name for name in CANDIDATES if name != "reference"], "validation_selected"):
            actual = selected if name == "validation_selected" else name
            error = errors[(actual, "test")]
            effect = np.subtract(run_metrics(error), run_metrics(reference))
            for length in (4, 8, 13):
                idx = block_indices(length)
                a, b = error[:, idx], reference[:, idx]
                for j, (metric, blocks) in enumerate((
                    ("rmse_pp", np.sqrt((a ** 2).mean(2)).mean(0) - np.sqrt((b ** 2).mean(2)).mean(0)),
                    ("mae_pp", np.abs(a).mean((0, 2)) - np.abs(b).mean((0, 2))),
                )):
                    lo, hi = np.percentile(blocks, [2.5, 97.5])
                    interval_rows.append(dict(region=region, test_year=year, comparison=name, metric=metric,
                                              block_weeks=length, estimate=effect[j], lower_95=lo, upper_95=hi))
    assert len(metric_rows) == 36 and len(selected_rows) == 6 and len(interval_rows) == 108
    for name, rows in (("metrics.csv", metric_rows), ("selected.csv", selected_rows), ("paired_intervals.csv", interval_rows)):
        with (output / name).open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
    print("Completed 36 metric rows, six validation selections and 108 paired intervals.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("features", "fit", "score"))
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    work = args.output / "_source"
    materialize(args.archive, work)
    if args.phase == "features":
        build_features(work, args.output, args.workers)
    elif args.phase == "fit":
        fit(work, args.output)
    elif args.phase == "score":
        score(args.archive, args.output)


if __name__ == "__main__":
    main()

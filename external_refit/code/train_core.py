"""Refit the POAFD and matched raw Transformer on frozen Mexico/Canada inputs."""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits


REPRODUCTION = Path(__file__).resolve().parent / "reference"
FOLDS = {"Mexico": (2019, 720), "Canada": (2025, 970)}
SEEDS = range(2026, 2031)
MODELS = {"IF+Energy": "if_energy", "Transformer": "transformer"}
WINDOW = 52
PREDICTION_COLUMNS = ["country", "model", "seed", "year", "week", "week_start", "y_true", "y_pred"]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def atomic_write(path, callback):
    temp = path.with_suffix(path.suffix + ".tmp")
    callback(temp)
    temp.replace(path)


def write_json(path, value):
    atomic_write(path, lambda temp: temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8"))


def write_csv(path, frame):
    atomic_write(path, lambda temp: frame.to_csv(temp, index=False, float_format="%.17g"))


def read_fold(data, country, test_year, n_train):
    fold = data.loc[data["country"].eq(country)].reset_index(drop=True)
    assert np.array_equal(fold["index_in_country"], np.arange(len(fold))), country
    assert fold["week_start"].is_monotonic_increasing and fold["week_start"].is_unique, country
    assert not fold[["year", "week"]].duplicated().any(), country
    assert fold["value_fraction"].between(0, 1).all(), country
    assert fold["year"].max() == test_year, country

    targets = np.arange(WINDOW, len(fold))
    years = fold.loc[targets, "year"].to_numpy()
    train = targets[years < test_year - 1]
    validation = targets[years == test_year - 1]
    test = targets[years == test_year]
    assert (len(train), len(validation), len(test)) == (n_train, 52, 52), country
    assert fold.loc[: WINDOW - 1, "split"].eq("warmup").all(), country
    for name, members in [("train", train), ("validation", validation), ("test", test)]:
        assert fold.loc[members, "split"].eq(name).all(), (country, name)
    assert train[-1] < validation[0] < test[0], country
    return fold, train - 1, validation - 1, test - 1


class ArrayCache:
    def __init__(self, arrays):
        self.arrays = arrays

    def get(self, country, origin):
        return self.arrays[origin - WINDOW + 1]


def standardize(arrays, train_origins):
    train_windows = arrays[train_origins - WINDOW + 1]
    rows = train_windows.reshape(-1, train_windows.shape[-1])
    mean = rows.mean(axis=0)
    scale = rows.std(axis=0)
    scale[scale < 1e-12] = 1.0
    return ArrayCache((arrays - mean) / scale), {"mean": mean.tolist(), "scale": scale.tolist()}


def extract_features(path, raw_windows, original, country, progress):
    if path.exists():
        computed = np.load(path, allow_pickle=False)
        assert computed.shape == (len(raw_windows), WINDOW, 6) and np.isfinite(computed).all()
        return computed

    computed = []
    with threadpool_limits(limits=1, user_api="blas"):
        for i, window in enumerate(raw_windows, start=1):
            feature = original.compute_if6_full(window)
            assert feature.shape == (WINDOW, 6) and np.isfinite(feature).all(), (country, i)
            computed.append(feature)
            if i % 100 == 0 or i == len(raw_windows):
                progress("features", country=country, features_completed=i, features_total=len(raw_windows))
    computed = np.stack(computed)
    atomic_write(path, lambda temp: save_array(temp, computed))
    return computed


def save_array(path, array):
    with path.open("wb") as handle:
        np.save(handle, array, allow_pickle=False)


def verify_predictions(predictions, country, model, seed, expected):
    assert list(predictions.columns) == PREDICTION_COLUMNS, (country, model, seed)
    assert predictions["country"].eq(country).all() and predictions["model"].eq(model).all(), (country, model)
    assert predictions["seed"].eq(seed).all(), (country, model, seed)
    assert predictions[["year", "week", "week_start"]].equals(expected[["year", "week", "week_start"]]), (country, model, seed)
    assert np.array_equal(predictions["y_true"], expected["value_fraction"]), (country, model, seed)
    assert np.isfinite(predictions["y_pred"]).all(), (country, model, seed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True, help="Private frozen inputs.csv")
    parser.add_argument("--results", type=Path, required=True, help="Private directory for fit outputs")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()

    started = time.monotonic()
    data = pd.read_csv(args.inputs, float_precision="round_trip")
    assert set(data["country"]) == set(FOLDS)
    folds = {country: read_fold(data, country, *definition) for country, definition in FOLDS.items()}
    sys.path.insert(0, str(REPRODUCTION / "code" / "retrained"))
    from original_runtime import SOURCE, load_original
    from paper_protocol import paper_train_once
    sys.path.insert(0, str(REPRODUCTION))
    from run_china import RawTransformer

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested and is unavailable")
    original = load_original(args.device)
    train_once = paper_train_once(original)
    if_model = original.TransformerIF6
    assert (original.SEQ_LEN, original.POAFD_N_RAW, original.FREQ_SUBANNUAL_MAX) == (WINDOW, 35, 4.0)
    args.results.mkdir(parents=True, exist_ok=True)
    per_run = args.results / "core_runs"
    per_run.mkdir(exist_ok=True)

    config_path = args.results / "core_config.json"
    config = {
        "input_sha256": digest(args.inputs),
        "source_sha256": {p.name: digest(p) for p in [Path(__file__), SOURCE, REPRODUCTION / "run_china.py", REPRODUCTION / "code" / "retrained" / "original_runtime.py", REPRODUCTION / "code" / "retrained" / "paper_protocol.py"]},
        "outputs": "Per-seed one-step forecasts in original positivity fractions, without clipping",
        "device": args.device,
        "gpu": torch.cuda.get_device_name(0) if args.device == "cuda" else None,
        "torch": torch.__version__,
        "numpy": np.__version__,
        "folds": {country: {"test_year": year, "validation_year": year - 1, "training": n_train, "validation": 52, "test": 52} for country, (year, n_train) in FOLDS.items()},
        "history": "52 retained observations, past-only at each origin; no interpolated weeks",
        "scaling": "Per-country training-window moments (ddof=0); overlap counts once per occurrence",
        "architecture": "Two Transformer encoder blocks, width 64, four heads, FFN 128, dropout 0.1",
        "models": list(MODELS),
        "seeds": list(SEEDS),
        "poafd_components_max": original.POAFD_N_RAW,
        "seasonal_cutoff_cycles_per_year": original.FREQ_SUBANNUAL_MAX,
        "prediction_target": "Next observation minus most recent observation",
        "epochs_max": original.EPOCHS,
        "batch_size": original.BATCH_SIZE,
        "learning_rate": original.LR,
        "gradient_clip": original.CLIP_GRAD_NORM,
        "patience": original.EARLY_STOP_PATIENCE,
        "optimizer": "Adam; cosine schedule with minimum learning rate 1e-6",
        "checkpoint_rule": "Minimum validation delta MSE per seed; retain all seeds",
    }
    if config_path.exists():
        if json.loads(config_path.read_text(encoding="utf-8")) != config:
            raise RuntimeError("Existing core outputs use a different input, code, or environment")
    else:
        write_json(config_path, config)

    completed = []
    expected_runs = len(FOLDS) * len(MODELS) * len(SEEDS)

    def progress(status, **details):
        info = {"status": status, "fits_completed": len(completed), "fits_total": expected_runs, "elapsed_seconds": round(time.monotonic() - started, 2), **details}
        write_json(args.results / "core_progress.json", info)
        print(json.dumps(info), flush=True)

    for country, (fold, train, validation, test) in folds.items():
        country_dir = per_run / country
        country_dir.mkdir(exist_ok=True)
        expected = fold.iloc[test + 1].reset_index(drop=True)
        raw = fold["value_fraction"].to_numpy()
        raw_windows = np.lib.stride_tricks.sliding_window_view(raw[:-1], WINDOW)
        original.TEST_YEAR = FOLDS[country][0]
        assert len(raw_windows) == len(train) + len(validation) + len(test)
        features = extract_features(country_dir / "poafd_windows.npy", raw_windows, original, country, progress)
        poafd_cache, poafd_scaler = standardize(features, train)
        raw_cache, raw_scaler = standardize(raw_windows[:, :, None], train)
        write_json(country_dir / "scalers.json", {"first_training_origin": int(train[0]), "last_training_origin": int(train[-1]), "training_windows": len(train), "IF+Energy": poafd_scaler, "Transformer": raw_scaler})

        for model, cache, architecture in [("IF+Energy", poafd_cache, if_model), ("Transformer", raw_cache, RawTransformer)]:
            original.TransformerIF6 = architecture
            for seed in SEEDS:
                run_id = f"{MODELS[model]}_{seed}"
                predictions_path = country_dir / f"{run_id}_predictions.csv"
                if predictions_path.exists():
                    predictions = pd.read_csv(predictions_path, float_precision="round_trip")
                else:
                    progress("training", country=country, model=model, seed=seed)
                    began = time.monotonic()
                    original.seed_everything(seed)
                    fitted, training_loss, validation_loss, stopped, found_train, found_validation = train_once(fold, "value_fraction", int(validation[-1] + 1), cache, [])
                    assert np.array_equal(found_train, train) and np.array_equal(found_validation, validation), (country, model, seed)
                    assert np.isfinite(training_loss).all() and np.isfinite(validation_loss).all(), (country, model, seed)
                    _, _, _, _, _, _, y_true, y_pred = original.evaluate_on_origins(fitted, raw, "value_fraction", test, cache, [])
                    predictions = expected[["year", "week", "week_start"]].assign(country=country, model=model, seed=seed, y_true=y_true, y_pred=y_pred)[PREDICTION_COLUMNS]
                    best_epoch = int(np.argmin(validation_loss)) + 1
                    info = {"country": country, "model": model, "seed": seed, "best_epoch": best_epoch, "stopped_epoch": stopped, "best_validation_delta_mse": validation_loss[best_epoch - 1], "seconds": round(time.monotonic() - began, 3)}
                    write_json(country_dir / f"{run_id}.json", info)
                    write_csv(country_dir / f"{run_id}_loss.csv", pd.DataFrame({"epoch": np.arange(1, len(training_loss) + 1), "train_delta_mse": training_loss, "validation_delta_mse": validation_loss}))
                    state = {key: value.detach().cpu() for key, value in fitted.state_dict().items()}
                    atomic_write(country_dir / f"{run_id}.pt", lambda temp: torch.save({"state_dict": state, **info}, temp))
                    verify_predictions(predictions, country, model, seed, expected)
                    write_csv(predictions_path, predictions)

                verify_predictions(predictions, country, model, seed, expected)
                completed.append(predictions)
                write_csv(args.results / "core_predictions.csv", pd.concat(completed, ignore_index=True))
                progress("fit_complete", country=country, model=model, seed=seed)

    assert len(completed) == expected_runs
    progress("complete", prediction_rows=sum(len(frame) for frame in completed))


if __name__ == "__main__":
    main()

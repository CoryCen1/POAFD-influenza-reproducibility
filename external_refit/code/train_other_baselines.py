"""Refit XGBoost, LSTM and PatchTST on the fixed external forecasting folds."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
from time import monotonic

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from xgboost import XGBRegressor, __version__ as xgboost_version


WINDOW = 52
SPLITS = ("train", "validation", "test")
FOLDS = {"Mexico": (2019, 720), "Canada": (2025, 970)}
MODELS = ("XGBoost", "LSTM", "PatchTST")
SEEDS = (2026, 2027, 2028, 2029, 2030)
PATIENCE = 15
EPOCHS = 120
BATCH_SIZE = 64
LEARNING_RATE = 1e-3
MIN_LEARNING_RATE = 1e-6
GRADIENT_CLIP = 1.0
XGB_CONFIG = {
    "n_estimators": 800,
    "max_depth": 4,
    "learning_rate": 0.05,
    "subsample": 0.9,
    "colsample_bytree": 0.9,
    "reg_lambda": 1.0,
    "objective": "reg:squarederror",
    "tree_method": "hist",
    "eval_metric": "rmse",
    "early_stopping_rounds": PATIENCE,
}


@dataclass(frozen=True)
class CountryFold:
    features: np.ndarray
    deltas: np.ndarray
    indices: dict[str, np.ndarray]
    targets: pd.DataFrame
    last_values: np.ndarray
    mean: float
    std: float


def read_folds(path: Path) -> dict[str, CountryFold]:
    data = pd.read_csv(path)
    if set(data["country"]) != set(FOLDS):
        raise ValueError(f"Unexpected countries: {data['country'].unique()}")

    folds = {}
    for country, (test_year, n_train) in FOLDS.items():
        rows = data.loc[data["country"] == country].sort_values("index_in_country")
        rows = rows.reset_index(drop=True)
        dates = pd.to_datetime(rows["week_start"], format="%Y-%m-%d")
        expected_splits = ["warmup"] * WINDOW + ["train"] * n_train
        expected_splits += ["validation"] * 52 + ["test"] * 52
        if rows["split"].tolist() != expected_splits:
            raise ValueError(f"Unexpected split counts or ordering for {country}")
        if (not dates.is_monotonic_increasing or dates.duplicated().any()
                or rows.duplicated(["year", "week"]).any()
                or not rows["index_in_country"].diff().iloc[1:].eq(1).all()):
            raise ValueError(f"Unexpected observation ordering for {country}")

        for split, year in (("validation", test_year - 1), ("test", test_year)):
            selected = rows.loc[rows["split"] == split]
            if not selected["year"].eq(year).all() or selected["week"].tolist() != list(range(1, 53)):
                raise ValueError(f"Unexpected {split} target weeks for {country}")
        if not rows.loc[rows["split"] == "train", "year"].lt(test_year - 1).all():
            raise ValueError(f"Unexpected training target year for {country}")

        values = rows["value_fraction"].to_numpy(dtype=np.float64)
        if not np.isfinite(values).all() or not ((values >= 0) & (values <= 1)).all():
            raise ValueError(f"Input observations must be fractions for {country}")
        # Row i represents the first target after window i. The historical input is always past-only.
        histories = np.lib.stride_tricks.sliding_window_view(values, WINDOW)[:-1]
        training_predictors = histories[:n_train]
        mean = float(training_predictors.mean())
        std = float(training_predictors.std(ddof=0))
        if std <= 0.0:
            raise ValueError(f"Training observations have no variation for {country}")

        last_values = histories[:, -1]
        targets = rows.iloc[WINDOW:].reset_index(drop=True)
        folds[country] = CountryFold(
            features=histories,
            deltas=values[WINDOW:] - last_values,
            indices={split: np.flatnonzero(targets["split"].eq(split)) for split in SPLITS},
            targets=targets,
            last_values=last_values,
            mean=mean,
            std=std,
        )
    return folds


class LSTMRegressor(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.lstm = nn.LSTM(input_size=1, hidden_size=64, num_layers=1, batch_first=True)
        self.head = nn.Linear(64, 1)

    def forward(self, histories: torch.Tensor) -> torch.Tensor:
        _, (state, _) = self.lstm(histories)
        return self.head(state[-1])


class PatchTSTSmall(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.patch_length = 13
        self.stride = 13
        n_patches = 1 + (WINDOW - self.patch_length) // self.stride
        self.patch_proj = nn.Linear(self.patch_length, 64)
        self.position = nn.Parameter(torch.randn(1, n_patches, 64))
        layer = nn.TransformerEncoderLayer(
            d_model=64, nhead=4, dim_feedforward=128, dropout=0.1, batch_first=True
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=2)
        self.head = nn.Linear(64 * n_patches, 1)

    def forward(self, histories: torch.Tensor) -> torch.Tensor:
        patches = histories.squeeze(-1).unfold(1, self.patch_length, self.stride)
        encoded = self.encoder(self.patch_proj(patches) + self.position)
        return self.head(encoded.flatten(1))


def train_xgboost(fold: CountryFold, seed: int, threads: int) -> tuple[np.ndarray, dict]:
    tr, val, test = (fold.indices[split] for split in SPLITS)
    model = XGBRegressor(random_state=seed, n_jobs=threads, device="cpu", **XGB_CONFIG)
    model.fit(
        fold.features[tr], fold.deltas[tr],
        eval_set=[(fold.features[val], fold.deltas[val])], verbose=False,
    )
    best_round = int(model.best_iteration) + 1
    predictions = model.predict(fold.features[test], iteration_range=(0, best_round))
    return predictions, {
        "selected_iteration": best_round,
        "iterations_executed": len(model.evals_result()["validation_0"]["rmse"]),
        "validation_rmse_fraction": float(model.best_score),
    }


def train_neural(
    fold: CountryFold, model_name: str, seed: int, device: torch.device
) -> tuple[np.ndarray, dict]:
    torch.manual_seed(seed)
    tr, val, test = (fold.indices[split] for split in SPLITS)
    features = torch.as_tensor((fold.features - fold.mean) / fold.std, dtype=torch.float32).unsqueeze(-1)
    deltas = torch.as_tensor(fold.deltas / fold.std, dtype=torch.float32).unsqueeze(-1)
    loader = DataLoader(
        TensorDataset(features[tr], deltas[tr]), batch_size=BATCH_SIZE, shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    valid_features, valid_deltas = features[val].to(device), deltas[val].to(device)
    model = {"LSTM": LSTMRegressor, "PatchTST": PatchTSTSmall}[model_name]().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=EPOCHS, eta_min=MIN_LEARNING_RATE
    )
    criterion = nn.MSELoss()
    best_loss = float("inf")
    best_epoch = 0
    best_state = None

    for epoch in range(1, EPOCHS + 1):
        model.train()
        for batch_features, batch_deltas in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(batch_features.to(device)), batch_deltas.to(device))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), GRADIENT_CLIP)
            optimizer.step()
        scheduler.step()
        model.eval()
        with torch.no_grad():
            loss = criterion(model(valid_features), valid_deltas).item()
        if loss < best_loss:
            best_epoch = epoch
            best_loss = loss
            best_state = {
                name: weights.detach().cpu().clone() for name, weights in model.state_dict().items()
            }
        if epoch - best_epoch >= PATIENCE:
            break

    if best_state is None:
        raise RuntimeError(f"No finite validation losses for {model_name}, seed {seed}")
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        predictions = model(features[test].to(device)).cpu().numpy().reshape(-1).astype(float) * fold.std
    return predictions, {
        "selected_iteration": best_epoch,
        "iterations_executed": epoch,
        "validation_rmse_fraction": float(np.sqrt(best_loss) * fold.std),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Private frozen inputs.csv")
    parser.add_argument("--output", type=Path, required=True, help="Private CSV path for predictions")
    parser.add_argument("--metadata", type=Path, required=True, help="Private JSON path for fit metadata")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    if args.device == "cuda":
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    folds = read_folds(args.input)
    run_metadata = []
    all_predictions = []

    for model_name in MODELS:
        for country, fold in folds.items():
            test = fold.indices["test"]
            for seed in SEEDS:
                start = monotonic()
                if model_name == "XGBoost":
                    delta, selection = train_xgboost(fold, seed, args.threads)
                else:
                    delta, selection = train_neural(fold, model_name, seed, device)
                y_pred = fold.last_values[test] + delta
                if y_pred.shape != (52,) or not np.isfinite(y_pred).all():
                    raise RuntimeError(f"Invalid predictions for {country}, {model_name}, seed {seed}")
                rows = fold.targets.iloc[test][["country", "year", "week", "week_start", "value_fraction"]]
                rows = rows.rename(columns={"value_fraction": "y_true"}).copy()
                rows["model"] = model_name
                rows["seed"] = seed
                rows["y_pred"] = y_pred
                all_predictions.append(rows)
                elapsed = round(monotonic() - start, 3)
                run_metadata.append({"country": country, "model": model_name, "seed": seed,
                                     **selection, "elapsed_seconds": elapsed})
                print(f"{country} {model_name} seed={seed} best={selection['selected_iteration']} "
                      f"completed in {elapsed:.2f}s", flush=True)

    columns = ["country", "model", "seed", "year", "week", "week_start", "y_true", "y_pred"]
    predictions = pd.concat(all_predictions, ignore_index=True)[columns]
    predictions = predictions.sort_values(["country", "model", "seed", "year", "week"])
    if len(predictions) != len(FOLDS) * len(MODELS) * len(SEEDS) * 52:
        raise RuntimeError("Incomplete prediction panel")

    metadata = {
        "input": "data/inputs.csv",
        "input_sha256": sha256(args.input.read_bytes()).hexdigest(),
        "script_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
        "software": {"python": platform.python_version(), "numpy": np.__version__,
                     "pandas": pd.__version__, "torch": torch.__version__, "xgboost": xgboost_version},
        "devices": {"neural": args.device, "xgboost": "cpu"},
        "threads": args.threads,
        "seeds": list(SEEDS),
        "protocol": {
            "lookback_retained_observations": WINDOW,
            "window_contents": "52 retained observations strictly preceding each target. Historical calendar gaps are retained.",
            "target_folds": "Fixed split column by target year, the same weeks for every model and seed.",
            "target": "Next retained observation minus the last available observation.",
            "scaling": "LSTM and PatchTST use one population mean and SD per country from the flattened training predictor windows. Predictor levels use mean and SD; increments are divided by the same SD. XGBoost uses raw fraction inputs and increments. No validation or test values enter scaler fitting.",
            "prediction": "Undo neural delta scaling and add each method's predicted increment to the last available observation. Retain fractions without clipping.",
            "xgboost": XGB_CONFIG,
            "neural_training": {"maximum_epochs": EPOCHS, "batch_size": BATCH_SIZE,
                                "optimizer": "Adam", "learning_rate": LEARNING_RATE,
                                "cosine_final_learning_rate": MIN_LEARNING_RATE,
                                "gradient_norm_clip": GRADIENT_CLIP, "validation_patience": PATIENCE,
                                "validation_selection": "Minimum validation MSE with no test-based selection."},
            "lstm": {"layers": 1, "hidden_size": 64},
            "patchtst_small": {"layers": 2, "width": 64, "heads": 4, "ffn_width": 128,
                               "dropout": 0.1, "patch_length": 13, "patch_stride": 13},
        },
        "countries": {country: {"counts": {key: len(ids) for key, ids in fold.indices.items()},
                                 "scaling_mean": fold.mean, "scaling_std_ddof0": fold.std}
                      for country, fold in folds.items()},
        "runs": run_metadata,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.metadata.parent.mkdir(parents=True, exist_ok=True)
    output_stage = args.output.with_suffix(args.output.suffix + ".tmp")
    metadata_stage = args.metadata.with_suffix(args.metadata.suffix + ".tmp")
    predictions.to_csv(output_stage, index=False)
    metadata["prediction_sha256"] = sha256(output_stage.read_bytes()).hexdigest()
    metadata_stage.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    output_stage.replace(args.output)
    metadata_stage.replace(args.metadata)
    print(f"Wrote {len(predictions)} predictions to {args.output}", flush=True)


if __name__ == "__main__":
    main()

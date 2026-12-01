"""Refit China POAFD with both seasonality-group channels suppressed."""

import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path
import sys
import time
from zipfile import ZipFile

import numpy as np
import pandas as pd
import torch


HERE = Path(__file__).resolve().parent
PACKAGE = HERE.parents[1]
REPRODUCTION = PACKAGE / "reproduction"
CACHE_ROOT = "reproduction/data/model_features/"
SNAPSHOTS = {
    "corrected": {
        "input": "reproduction/data/corrections/rawdata_official_3_corrections_v1_20261028.xlsx",
        "baseline": "results/china_learning_predictions.csv",
    },
    "original": {
        "input": "review_code/assets/historical_rawdata.xlsx",
        "baseline": "results/china_snapshot_learning_predictions.csv",
    },
}
REGIONS = ("ILI% N", "ILI% S")
YEARS = (2023, 2024, 2025)
SEEDS = range(2026, 2031)
WINDOW = 52
MASK = [1, 4]
ABLATION = "No-seasonal"
BASELINES = ("IF+Energy", "Energy-only")
FIT_COLUMNS = ["snapshot", "test_year", "region", "algorithm", "seed", "split", "origin_idx", "target_idx", "year", "week", "y_true", "y_pred", "fit_source"]
N_FITS = (len(SNAPSHOTS) * len(REGIONS) - 1) * len(YEARS) * len(SEEDS)


def checksum(content):
    return hashlib.sha256(content).hexdigest()


def atomic_write(path, write):
    temp = path.with_suffix(path.suffix + ".tmp")
    write(temp)
    temp.replace(path)


def write_json(path, value):
    atomic_write(path, lambda temp: temp.write_text(json.dumps(value, allow_nan=False, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"))


def write_csv(path, frame):
    atomic_write(path, lambda temp: frame.to_csv(temp, index=False, encoding="utf-8-sig", float_format="%.17g"))


class ReadOnlyCache:
    def __init__(self, features):
        self.features = features

    def get(self, region, origin):
        return self.features[origin - WINDOW + 1]


def read_baselines(member, snapshot):
    rows = pd.read_csv(BytesIO(member), float_precision="round_trip")
    rows = rows.loc[rows["algorithm"].isin(BASELINES)].copy()
    rows["snapshot"] = snapshot
    rows["fit_source"] = "verified_frozen_primary"
    return rows[FIT_COLUMNS]


def load_inputs(archive, manifest):
    check_rows = {}

    def verified(member):
        payload = archive.read(member)
        observed = checksum(payload)
        if observed != manifest[member]:
            raise RuntimeError(f"Frozen-member checksum mismatch: {member}")
        check_rows[member] = observed
        return payload

    frames = {}
    baselines = {}
    arrays = {}
    for version, members in SNAPSHOTS.items():
        frame = pd.read_excel(BytesIO(verified(members["input"]))).sort_values(["year", "week"]).reset_index(drop=True)
        assert len(frame) == 782 and not frame[["year", "week"]].duplicated().any()
        assert np.isfinite(frame[list(REGIONS)].to_numpy()).all()
        frames[version] = frame
        baselines[version] = read_baselines(verified(members["baseline"]), version)

    assert frames["corrected"][["year", "week", "ILI% S"]].equals(frames["original"][["year", "week", "ILI% S"]])
    mask = frames["corrected"]["ILI% N"].ne(frames["original"]["ILI% N"])
    assert mask.sum() == 3
    affected = set()
    for target in np.flatnonzero(mask):
        affected.update(range(target, target + WINDOW))
    overrides = {member for member in archive.namelist() if member.startswith(f"{CACHE_ROOT}snapshot_N35_overrides/")}
    assert overrides == {f"{CACHE_ROOT}snapshot_N35_overrides/ILIpct_N_{origin}_seqlen52.npy" for origin in affected}

    for region in REGIONS:
        corrected = []
        original = []
        region_key = region.replace("% ", "pct_")
        for origin in range(WINDOW - 1, len(frames["corrected"]) - 1):
            name = f"{region_key}_{origin}_seqlen52.npy"
            payload = verified(f"{CACHE_ROOT}cache_cnicR1_N35/{name}")
            value = np.load(BytesIO(payload), allow_pickle=False)
            override = f"{CACHE_ROOT}snapshot_N35_overrides/{name}"
            archived_value = np.load(BytesIO(verified(override)), allow_pickle=False) if override in overrides else value
            corrected.append(value)
            original.append(archived_value)
        for version, values in [("corrected", corrected), ("original", original)]:
            features = np.stack(values)
            assert features.shape == (730, WINDOW, 6) and np.isfinite(features).all()
            arrays[version, region] = features

    pd.testing.assert_frame_equal(
        baselines["corrected"].query("region == 'ILI% S'").drop(columns="snapshot").reset_index(drop=True),
        baselines["original"].query("region == 'ILI% S'").drop(columns="snapshot").reset_index(drop=True),
        check_exact=True,
    )
    assert np.array_equal(arrays["corrected", "ILI% S"], arrays["original", "ILI% S"])
    return frames, baselines, arrays, check_rows


def split_origins(frame, year):
    years = frame["year"].to_numpy()
    train = np.flatnonzero((years < year - 1) & (np.arange(len(frame)) >= WINDOW)) - 1
    validation = np.flatnonzero(years == year - 1) - 1
    test = np.flatnonzero(years == year) - 1
    assert train[-1] < validation[0] < test[0] and len(validation) == len(test) == 52
    return train, validation, test


def standardize(features, train):
    train_windows = features[train - WINDOW + 1].reshape(-1, features.shape[-1])
    mean = train_windows.mean(axis=0)
    scale = train_windows.std(axis=0)
    scale[scale < 1e-12] = 1.0
    return ReadOnlyCache((features - mean) / scale), mean.tolist(), scale.tolist()


def check_fold_predictions(rows, frame, region, origins):
    targets = frame.iloc[origins + 1].reset_index(drop=True)
    assert len(rows) == len(targets) and not rows[["year", "week"]].duplicated().any()
    assert np.array_equal(rows["origin_idx"], origins) and np.array_equal(rows["target_idx"], origins + 1)
    pd.testing.assert_frame_equal(rows[["year", "week"]].reset_index(drop=True), targets[["year", "week"]], check_exact=True)
    assert np.array_equal(rows["y_true"], targets[region]) and np.isfinite(rows["y_pred"]).all()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    runs_dir = args.out / "runs"
    runs_dir.mkdir(exist_ok=True)
    started = time.monotonic()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")

    sys.path.insert(0, str(REPRODUCTION / "code" / "retrained"))
    from original_runtime import SOURCE, load_original
    from paper_protocol import paper_train_once

    original = load_original(args.device)
    fit_once = paper_train_once(original)
    assert (original.SEQ_LEN, original.POAFD_N_RAW, original.FREQ_SUBANNUAL_MAX) == (WINDOW, 35, 4.0)
    assert {tuple(group["zero_chs"]) for group in original.GROUPS} >= {(), (0, 1, 2)}
    verification = json.loads((PACKAGE / "DATA_SHA256.json").read_text(encoding="utf-8"))
    with ZipFile(args.archive) as archive:
        frames, baselines, arrays, checked = load_inputs(archive, verification)

    config = {
        "archive_name": args.archive.name,
        "archive_sha256": checksum(args.archive.read_bytes()),
        "frozen_members_verified": len(checked),
        "source_sha256": {p.name: checksum(p.read_bytes()) for p in [Path(__file__), SOURCE, REPRODUCTION / "code" / "retrained" / "original_runtime.py", REPRODUCTION / "code" / "retrained" / "paper_protocol.py"]},
        "pinned_archived_comparators": {version: {"member": paths["baseline"], "sha256": checked[paths["baseline"]]} for version, paths in SNAPSHOTS.items()},
        "canonical_architecture": "TransformerIF6, six input channels throughout",
        "canonical_baseline_masks": {"IF+Energy": [], "Energy-only": [0, 1, 2]},
        "seasonal_channels_zeroed_after_scaling": MASK,
        "channel_order": ["trend_IF", "seasonal_IF", "high_IF", "trend_energy", "seasonal_energy", "high_energy"],
        "scope": "Seasonal group ablation, not annual-only ablation",
        "feature_settings": {"input_weeks": WINDOW, "components_max": 35, "seasonal_cutoff_cycles_per_year": 4.0},
        "normalization": "Fit six z-score transforms on each fold's training-window entries only; mask after scaling",
        "split": "target year before test year minus one for training, equal to test year minus one for validation",
        "epochs_max": original.EPOCHS,
        "patience": original.EARLY_STOP_PATIENCE,
        "batch_size": original.BATCH_SIZE,
        "learning_rate": original.LR,
        "optimizer": "Adam with cosine scheduling and minimum learning rate 1e-6",
        "target": "Next observation minus last input; add predicted change back for level forecast",
        "checkpoint_selection": "Minimum validation delta MSE separately per seed",
        "seeds": list(SEEDS),
        "regions": list(REGIONS),
        "test_years": list(YEARS),
        "unique_ablated_fits": N_FITS,
        "identical_southern_fits_reused": len(YEARS) * len(SEEDS),
        "device": args.device,
        "gpu": torch.cuda.get_device_name(0) if args.device == "cuda" else None,
        "torch": torch.__version__,
        "numpy": np.__version__,
    }
    config_path = args.out / "config.json"
    if config_path.exists():
        if json.loads(config_path.read_text(encoding="utf-8")) != config:
            raise RuntimeError("Existing ablation outputs use different inputs, code, or environment")
    else:
        write_json(config_path, config)
    write_json(args.out / "frozen_members.json", checked)

    predictions = {}
    scalers = []
    real_fits = 0

    def progress(status, **details):
        event = {"status": status, "unique_fits_complete": real_fits, "unique_fits_total": N_FITS, "elapsed_seconds": round(time.monotonic() - started, 2), **details}
        write_json(args.out / "progress.json", event)
        with (args.out / "events.jsonl").open("a", encoding="utf-8") as log:
            log.write(json.dumps(event) + "\n")
        print(json.dumps(event), flush=True)

    progress("verified")
    for snapshot, frame in frames.items():
        for year in YEARS:
            original.TEST_YEAR = year
            train, validation, test = split_origins(frame, year)
            for region in REGIONS:
                ablated = []
                features = arrays[snapshot, region]
                cache, mean, scale = standardize(features, train)
                scalers.append({"snapshot": snapshot, "test_year": year, "region": region, "mean": mean, "scale": scale, "n_windows": len(train), "train_first_target_idx": int(train[0] + 1), "train_last_target_idx": int(train[-1] + 1), "validation_first_target_idx": int(validation[0] + 1), "validation_last_target_idx": int(validation[-1] + 1), "test_first_target_idx": int(test[0] + 1), "test_last_target_idx": int(test[-1] + 1)})
                write_json(args.out / "scalers_and_splits.json", scalers)
                frozen = baselines[snapshot].loc[baselines[snapshot]["test_year"].eq(year) & baselines[snapshot]["region"].eq(region) & baselines[snapshot]["split"].eq("test")].copy()
                assert len(frozen) == len(BASELINES) * len(SEEDS) * len(test)
                for (algorithm, seed), match in frozen.groupby(["algorithm", "seed"]):
                    assert algorithm in BASELINES and seed in SEEDS
                    check_fold_predictions(match, frame, region, test)
                key = (snapshot, year, region)
                if snapshot == "original" and region == "ILI% S":
                    rows = predictions["corrected", year, region].copy()
                    rows["snapshot"] = "original"
                    rows["fit_source"] = "reused_identical_corrected_south"
                    for _, match in rows.groupby("seed"):
                        check_fold_predictions(match, frame, region, test)
                    predictions[key] = rows
                else:
                    for seed in SEEDS:
                        run_id = f"{snapshot}_{year}_{region[-1]}_{seed}"
                        path = runs_dir / f"{run_id}_predictions.csv"
                        if path.exists():
                            rows = pd.read_csv(path, float_precision="round_trip")
                        else:
                            original.seed_everything(seed)
                            model, train_loss, val_loss, stopped, got_train, got_validation = fit_once(frame, region, int(validation[-1] + 1), cache, MASK)
                            assert np.array_equal(got_train, train) and np.array_equal(got_validation, validation), run_id
                            assert np.isfinite(train_loss).all() and np.isfinite(val_loss).all(), run_id
                            _, _, _, _, _, _, actual, forecast = original.evaluate_on_origins(model, frame[region].to_numpy(float), region, test, cache, MASK)
                            rows = frame.iloc[test + 1][["year", "week"]].assign(snapshot=snapshot, test_year=year, region=region, algorithm=ABLATION, seed=seed, split="test", origin_idx=test, target_idx=test + 1, y_true=actual, y_pred=forecast, fit_source="new_ablation")
                            rows = rows[FIT_COLUMNS]
                            best = int(np.argmin(val_loss)) + 1
                            info = {"mask": MASK, "seed": seed, "best_epoch": best, "stopped_epoch": stopped, "min_validation_delta_mse": val_loss[best - 1]}
                            write_json(runs_dir / f"{run_id}.json", info)
                            write_csv(runs_dir / f"{run_id}_loss.csv", pd.DataFrame({"epoch": np.arange(1, len(train_loss) + 1), "train_delta_mse": train_loss, "validation_delta_mse": val_loss}))
                            state = {name: tensor.detach().cpu() for name, tensor in model.state_dict().items()}
                            atomic_write(runs_dir / f"{run_id}.pt", lambda temp: torch.save({"state_dict": state, **info}, temp))
                            write_csv(path, rows)

                        check_fold_predictions(rows, frame, region, test)
                        assert rows["snapshot"].eq(snapshot).all() and rows["algorithm"].eq(ABLATION).all() and rows["seed"].eq(seed).all()
                        ablated.append(rows)
                        real_fits += 1
                        progress("fit_complete", run_id=run_id)
                    predictions[key] = pd.concat(ablated, ignore_index=True)

    assert real_fits == N_FITS
    new_rows = pd.concat(predictions.values(), ignore_index=True)
    assert len(new_rows) == len(SNAPSHOTS) * len(YEARS) * len(REGIONS) * len(SEEDS) * 52
    frozen = pd.concat(baselines.values(), ignore_index=True).query("split == 'test'")
    write_csv(args.out / "ablation_predictions.csv", new_rows)
    write_csv(args.out / "paired_input_predictions.csv", pd.concat([new_rows, frozen], ignore_index=True))
    progress("complete", ablation_prediction_rows=len(new_rows), frozen_comparator_prediction_rows=len(frozen))


if __name__ == "__main__":
    main()

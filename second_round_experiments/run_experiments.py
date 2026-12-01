"""Verify or regenerate the follow-up experiments with an authorized local archive."""

import argparse
from hashlib import sha256
import importlib.util
from io import BytesIO
import json
from pathlib import Path, PurePosixPath
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile


HERE = Path(__file__).resolve().parent
REPO = HERE.parent
DATA_PREFIX = "second_round_experiments/"
ARCHIVE_MANIFEST = "SHA256_manifest.json"


def verify_archive(archive):
    files = archive.namelist()
    manifest = json.loads(archive.read(ARCHIVE_MANIFEST))
    if len(set(files)) != len(files) or set(files) != set(manifest) | {ARCHIVE_MANIFEST}:
        raise ValueError("Archive has duplicate, missing or unlisted members")
    pinned = json.loads((REPO / "DATA_SHA256.json").read_text(encoding="utf-8"))
    for name, expected in pinned.items():
        if manifest.get(name) != expected:
            raise ValueError(f"Archive lacks the pinned study asset or checksum: {name}")
    for name, expected in manifest.items():
        relative = PurePosixPath(name)
        if relative.is_absolute() or ".." in relative.parts or "\\" in name or ":" in name:
            raise ValueError(f"Invalid archive member path: {name}")
        if sha256(archive.read(name)).hexdigest() != expected:
            raise ValueError(f"Archive member checksum mismatch: {name}")
    return manifest


def command(script, args):
    subprocess.run([sys.executable, "-B", str(script), *map(str, args)], check=True)


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def data_csv(archive, name):
    import pandas as pd

    return pd.read_csv(BytesIO(archive.read(DATA_PREFIX + name)), float_precision="round_trip")


def compare_table(expected, observed):
    import pandas as pd

    if isinstance(observed, Path):
        observed = pd.read_csv(observed, float_precision="round_trip")
    pd.testing.assert_frame_equal(expected, observed, check_exact=False, atol=1e-12, rtol=0)
    return len(expected)


def verify_tables(archive, archive_path, manifest, temp):
    import numpy as np
    import pandas as pd

    seasonal = "seasonal_ablation"
    annual = "annual_ablation"
    grid = "grid_sensitivity"
    trace = "attribution_trace"
    paired_input = "paired_input_predictions.csv"
    interval_name = "paired_intervals.csv"
    metric_names = ("metrics_by_seed.csv", "metrics_summary.csv", interval_name)
    sys.path.insert(0, str(HERE / seasonal))
    sys.path.insert(0, str(HERE / annual))
    counts = {}

    seasonal_out = temp / seasonal
    seasonal_out.mkdir()
    (seasonal_out / paired_input).write_bytes(archive.read(f"{DATA_PREFIX}{seasonal}/{paired_input}"))
    command(HERE / seasonal / "score_seasonal_ablation.py", ["--archive", archive_path, "--out", seasonal_out])
    for name in metric_names:
        counts[f"{seasonal}/{name}"] = compare_table(data_csv(archive, f"{seasonal}/{name}"), seasonal_out / name)

    annual_out = temp / annual
    annual_out.mkdir()
    annual_module = load_module("annual_experiment_scores", HERE / annual / "train_annual_ablation.py")
    annual_module.score(data_csv(archive, f"{annual}/{paired_input}"), archive, annual_out)
    for name in metric_names:
        counts[f"{annual}/{name}"] = compare_table(data_csv(archive, f"{annual}/{name}"), annual_out / name)

    for folder, model in [(seasonal, "No-seasonal"), (annual, "No-annual-atoms")]:
        paired = data_csv(archive, f"{folder}/{paired_input}")
        predicted = paired.loc[paired["algorithm"].eq(model)].reset_index(drop=True)
        name = f"{folder}/ablation_predictions.csv"
        counts[name] = compare_table(data_csv(archive, name), predicted)

    grid_out = temp / grid
    (grid_out / "fit_rows").mkdir(parents=True)
    grid_predictions = data_csv(archive, f"{grid}/results/predictions.csv")
    candidates = grid_predictions.loc[~grid_predictions["candidate"].eq("reference")]
    candidates.to_csv(grid_out / "fit_rows" / "candidates.csv", index=False, float_format="%.17g")
    command(HERE / grid / "run_grid_probe.py", ["score", "--archive", archive_path, "--output", grid_out])
    for name in ("metrics.csv", "selected.csv", interval_name):
        counts[f"{grid}/results/{name}"] = compare_table(data_csv(archive, f"{grid}/results/{name}"), grid_out / name)
    keys = ["candidate", "split", "test_year", "region", "seed", "year", "week"]
    observed = pd.read_csv(grid_out / "predictions.csv", float_precision="round_trip")
    counts[f"{grid}/results/predictions.csv"] = compare_table(
        grid_predictions.sort_values(keys).reset_index(drop=True),
        observed.sort_values(keys).reset_index(drop=True),
    )

    attribution = load_module("attribution_experiment_scores", HERE / trace / "run_attribution_trace.py")
    diagnostics = data_csv(archive, f"{trace}/forecast_diagnostics.csv")
    assert len(diagnostics) == 1560 and not diagnostics.duplicated(["region", "target_idx", "seed", "group"]).any()
    counts[f"{trace}/forecast_diagnostics.csv"] = len(diagnostics)
    for name, table in (
        (interval_name, attribution.interval_table(diagnostics)),
        ("ig_occlusion_agreement.csv", attribution.association_table(diagnostics)),
        ("trace_case_forecasts.csv", diagnostics.loc[diagnostics["representative"]].reset_index(drop=True)),
    ):
        counts[f"{trace}/{name}"] = compare_table(data_csv(archive, f"{trace}/{name}"), table)

    info = json.loads(archive.read(f"{DATA_PREFIX}{trace}/verification.json"))
    cases = data_csv(archive, f"{trace}/trace_cases.csv")
    windows = data_csv(archive, f"{trace}/trace_window_features.csv")
    atoms = data_csv(archive, f"{trace}/trace_components.csv")
    assert len(cases) == info["representative_cases"] == 4 and len(windows) == 4 * 52
    assert len(atoms) >= len(cases)
    assert float(diagnostics["saved_forecast_residual_pp"].abs().max()) <= attribution.MAX_PREDICTION_ERROR
    assert float(diagnostics["ig_completeness_residual_pp"].abs().max()) <= attribution.MAX_IG_RESIDUAL
    np.testing.assert_allclose(cases["max_feature_residual"].max(), info["max_trace_feature_residual"], rtol=0, atol=1e-12)
    counts[f"{trace}/trace_cases.csv"] = len(cases)
    counts[f"{trace}/trace_window_features.csv"] = len(windows)
    counts[f"{trace}/trace_components.csv"] = len(atoms)
    known = set(manifest.values())
    assert len(info["checkpoint_sha256"]) == 10 and set(info["checkpoint_sha256"].values()) <= known
    assert info["corrected_input_sha256"] in known

    intervals = sum(n for name, n in counts.items() if name.endswith(interval_name))
    assert intervals == 468
    print(json.dumps({"paired_intervals_verified": intervals, "table_rows_verified": counts}, indent=2))


def regenerate(mode, archive, out, workers, device):
    if mode.startswith("grid-"):
        command(HERE / "grid_sensitivity" / "run_grid_probe.py",
                [mode.removeprefix("grid-"), "--archive", archive, "--output", out, "--workers", workers])
    elif mode == "attribution":
        command(HERE / "attribution_trace" / "run_attribution_trace.py",
                ["--archive", archive, "--output", out, "--threads", workers])
    elif mode == "seasonal":
        folder = HERE / "seasonal_ablation"
        args = ["--archive", archive, "--out", out]
        command(folder / "train_seasonal_ablation.py", [*args, "--device", device])
        command(folder / "score_seasonal_ablation.py", args)
    else:
        folder = HERE / "annual_ablation"
        args = ["--archive", archive, "--out", out]
        command(folder / "build_annual_features.py", [*args, "--workers", workers])
        command(folder / "train_annual_ablation.py", [*args, "--device", device])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("verify", "seasonal", "annual", "attribution", "grid-features", "grid-fit", "grid-score"))
    parser.add_argument("--archive", type=Path, required=True, help="Path to an authorized local study data ZIP")
    parser.add_argument("--out", type=Path, help="Output folder for regeneration, outside the checkout")
    parser.add_argument("--workers", type=int, choices=range(1, 6), default=4)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda", help="Device for seasonal and annual model fitting")
    args = parser.parse_args()
    archive_path = args.archive.resolve(strict=True)
    if args.mode != "verify" and args.out is None:
        parser.error("--out is required when regenerating experiments")

    with ZipFile(archive_path) as archive:
        manifest = verify_archive(archive)
        if args.mode == "verify":
            with TemporaryDirectory(prefix="poafd_experiment_check_") as workspace:
                verify_tables(archive, archive_path, manifest, Path(workspace))

    if args.mode != "verify":
        out = args.out.resolve()
        if out.is_relative_to(REPO):
            parser.error("Choose a regeneration output folder outside the checkout")
        regenerate(args.mode, archive_path, out, args.workers, args.device)


if __name__ == "__main__":
    main()

"""Remove annual-dominant atoms only from the canonical seasonal pooling."""

import argparse
import ast
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
from threadpoolctl import threadpool_limits


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "seasonal_ablation"))
from train_seasonal_ablation import (
    PACKAGE, REGIONS, REPRODUCTION, WINDOW,
    atomic_write, checksum, load_inputs, write_json,
)
sys.path.insert(0, str(REPRODUCTION / "code" / "retrained"))
from original_runtime import SOURCE, load_original


ANNUAL_CUTOFF = (0.8, 1.5)
SEASONAL = [1, 4]
UNTOUCHED = [0, 2, 3, 5]
CHECK_ORIGINS = [51, 472, 473, 522, 573, 677, 729, 780]


def annual_omission(original):
    """Preserve original decomposition and high-frequency membership."""
    source = Path(original.__file__)
    tree = ast.parse(source.read_text(encoding="utf-8-sig"))
    fn = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "compute_if6_full")
    pattern = ast.dump(ast.parse("wS, eS = agg(idx_S)").body[0], include_attributes=False)
    matches = [node for node in ast.walk(fn) if ast.dump(node, include_attributes=False) == pattern]
    if len(matches) != 1:
        raise RuntimeError("Canonical seasonal pooling expression changed")
    matches[0].value.args[0].id = "idx_SA"
    fn.name = "compute_without_annual"
    compiled = ast.fix_missing_locations(ast.Module(body=[fn], type_ignores=[]))
    exec(compile(compiled, str(source) + "::annual_pooling", "exec"), original.__dict__)
    return original.compute_without_annual


def checked_original():
    original = load_original("cpu")
    assert (
        original.SEQ_LEN, original.POAFD_N_RAW, original.FREQ_SUBANNUAL_MAX,
        original.FREQ_TREND_MAX, original.FREQ_ANNUAL_MAX,
    ) == (WINDOW, 35, 4.0, *ANNUAL_CUTOFF)
    return original


def make_chunk(region, start, windows):
    transform = annual_omission(checked_original())
    with threadpool_limits(limits=1, user_api="blas"):
        features = np.stack([transform(window) for window in windows])
    return region, start, features


def write_archive(path, arrays):
    with path.open("wb") as handle:
        np.savez(handle, north=arrays["ILI% N"], south=arrays["ILI% S"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=5, choices=range(1, 6))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    freeze_path = args.out / "annual_rule_frozen.json"
    rule = {
        "source_sha256": checksum(SOURCE.read_bytes()),
        "builder_sha256": checksum(Path(__file__).read_bytes()),
        "archive_sha256": checksum(args.archive.read_bytes()),
        "scope": "Corrected China snapshot only, annual-dominant POAFD atoms removed from seasonal pooling",
        "annual_dominant_frequency_cycles_per_year": list(ANNUAL_CUTOFF),
        "dominant_frequency": "Largest positive-frequency FFT amplitude of the real part of the atom component",
        "first_atom": "Canonical first atom remains forced into trend",
        "seasonal_aggregate_change": "Use agg(idx_SA) only, retaining the original idx_S in high-band membership calculation",
        "seasonal_channels_changed_before_training_normalization": SEASONAL,
        "unchanged_channels_verified_and_taken_from_frozen_cache": UNTOUCHED,
        "shared_nonseasonal_tolerance": {"rtol": 1e-9, "atol": 1e-9},
        "full_cache_sample_origins_per_region": CHECK_ORIGINS,
        "fit_rule": "Use the same architecture, validation checkpoint selection, five seeds and three chronological folds as primary fixed 35/4",
    }
    if freeze_path.exists():
        prior = json.loads(freeze_path.read_text(encoding="utf-8"))
        if {key: prior[key] for key in rule} != rule:
            raise RuntimeError("Attempt to use an altered rule or inputs in this result directory")
    else:
        write_json(freeze_path, {**rule, "frozen_at_utc": datetime.now(timezone.utc).isoformat()})

    manifest = json.loads((PACKAGE / "DATA_SHA256.json").read_text(encoding="utf-8"))
    with ZipFile(args.archive) as archive:
        frames, _, frozen, _ = load_inputs(archive, manifest)
    frame = frames["corrected"]
    raw_windows = {region: np.lib.stride_tricks.sliding_window_view(frame[region].to_numpy()[:-1], WINDOW) for region in REGIONS}
    original = checked_original()
    reference_checks = []
    with threadpool_limits(limits=1, user_api="blas"):
        for region, windows in raw_windows.items():
            for origin in CHECK_ORIGINS:
                index = origin - WINDOW + 1
                observed = original.compute_if6_full(windows[index])
                expected = frozen["corrected", region][index]
                np.testing.assert_allclose(observed, expected, rtol=1e-9, atol=1e-9)
                reference_checks.append({"region": region, "origin_idx": origin, "max_abs_difference": float(np.abs(observed - expected).max())})

    built = {region: np.empty_like(frozen["corrected", region]) for region in REGIONS}
    chunk_size = 80
    work = [(region, start, windows[start : start + chunk_size]) for region, windows in raw_windows.items() for start in range(0, len(windows), chunk_size)]
    completed = 0
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(make_chunk, region, start, windows) for region, start, windows in work]
        for future in as_completed(futures):
            region, start, arrays = future.result()
            built[region][start : start + len(arrays)] = arrays
            completed += len(arrays)
            status = {"status": "building", "windows_completed": completed, "windows_total": sum(map(len, raw_windows.values()))}
            write_json(args.out / "feature_progress.json", status)
            print(json.dumps(status), flush=True)

    checks = []
    for region, observed in built.items():
        expected = frozen["corrected", region]
        assert np.isfinite(observed).all()
        np.testing.assert_allclose(observed[:, :, UNTOUCHED], expected[:, :, UNTOUCHED], rtol=1e-9, atol=1e-9)
        max_abs = float(np.abs(observed[:, :, UNTOUCHED] - expected[:, :, UNTOUCHED]).max())
        changed = np.any(np.abs(observed[:, :, SEASONAL] - expected[:, :, SEASONAL]) > 1e-10, axis=(1, 2))
        assert np.any(changed)
        observed[:, :, UNTOUCHED] = expected[:, :, UNTOUCHED]
        assert np.array_equal(observed[:, :, UNTOUCHED], expected[:, :, UNTOUCHED])
        checks.append({"region": region, "untouched_windows_verified": len(observed), "untouched_channels_max_abs_before_using_exact_frozen": max_abs, "windows_with_seasonal_change_above_1e-10": int(changed.sum())})

    path = args.out / "corrected_annual_omitted_features.npz"
    atomic_write(path, lambda temp: write_archive(temp, built))
    write_json(args.out / "feature_verification.json", {"feature_sha256": checksum(path.read_bytes()), "fully_regenerated_canonical_cache_samples": reference_checks, "all_window_nonseasonal_checks": checks})
    write_json(args.out / "feature_progress.json", {"status": "complete", "windows_completed": completed})


if __name__ == "__main__":
    main()

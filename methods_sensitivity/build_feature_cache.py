"""Build audited fixed-window POAFD sensitivity caches without training.

The existing forecasting source is read as Python AST. Its POAFD definitions
provide the mathematical authority and a direct reference runner. The bulk
builder reuses the fixed dictionary and the prefix of one K=45 greedy run.
"""

from __future__ import annotations

import argparse
import ast
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import time

for setting in ("MKL_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[setting] = "1"

import numpy as np
from scipy import fft
from openpyxl import load_workbook


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "generated_feature_cache"
SOURCE = ROOT / "review_code/runtime/code/original/Compare_rolling_IF_energy_TrainValCheck.py"
ASSETS = ROOT / "review_code/assets"
WORKBOOKS = {"corrected": ASSETS / "corrected_rawdata.xlsx", "snapshot": ASSETS / "historical_rawdata.xlsx"}
REFERENCES = {}
INPUT_SHA = {
    "corrected": "d64d0708272806673823eff109b4c729616d737ec86e59a8cce8ba857224bb26",
    "snapshot": "70e90790b7d03d3baa2a29447b1e95e01af6db2e7f0e011b73e586ef9eaaf95e",
}
SOURCE_SHA = "7c88d649e238f189a463aea75983adde2ea820969dfea68b2a5e29f95eb014b7"
CONFIGS = {"K35_f4": (35, 4.0), "K25_f4": (25, 4.0), "K45_f4": (45, 4.0), "K35_f3": (35, 3.0), "K35_f5": (35, 5.0)}
CHANNELS = ("IF_T", "IF_S", "IF_H", "Energy_T", "Energy_S", "Energy_H")
REGIONS = {"N": "ILI% N", "S": "ILI% S"}
TOL = 1e-9
FOLD_ORIGINS = tuple(range(51, 781))
ENV = None
T = None
W = None
BASE = None
CONJ_BASE = None


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def feature_name(region, origin):
    return f"ILIpct_{region}_{origin}_seqlen52.npy"


def load_workbooks():
    by_version = {}
    for version, path in WORKBOOKS.items():
        if sha(path) != INPUT_SHA[version]:
            raise ValueError(f"Unexpected source workbook: {path}")
        workbook = load_workbook(path, read_only=True, data_only=True)
        header, *body = list(workbook.active.values)
        workbook.close()
        rows = sorted((dict(zip(header, row)) for row in body), key=lambda row: (row["year"], row["week"]))
        assert len(rows) == len({(row["year"], row["week"]) for row in rows}) == 782
        by_version[version] = {
            key: np.asarray([row[header] for row in rows], dtype=np.float64)
            for key, header in REGIONS.items()
        }
        assert all(np.isfinite(arr).all() for arr in by_version[version].values())
    assert np.array_equal(by_version["corrected"]["S"], by_version["snapshot"]["S"])
    return by_version


def init(source=None, output=None, references=None):
    """Parse only vetted mathematical definitions, not the original script entry point."""
    global ENV, T, W, BASE, CONJ_BASE, SOURCE, OUT, REFERENCES
    # Windows process workers start a fresh interpreter and need explicit CLI paths.
    if source is not None:
        SOURCE = source
    if output is not None:
        OUT = output
    if references is not None:
        REFERENCES = references
    if sha(SOURCE) != SOURCE_SHA:
        raise ValueError(f"Unexpected original forecasting source: {SOURCE}")
    functions = {"moving_avg", "get_dom_freq", "inst_freq_from_complex", "weight", "intg", "e_a", "Unit_Disk", "POAFD", "compute_if6_full"}
    names = {"SEQ_LEN", "POAFD_N_RAW", "POAFD_TOL", "POAFD_DIST", "POAFD_R", "FREQ_TREND_MAX", "FREQ_ANNUAL_MAX", "FREQ_SUBANNUAL_MAX", "FS", "AMP_EPS", "IF_CLIP_ABS_MAX", "IF_SMOOTH_WIN"}
    parsed = ast.parse(SOURCE.read_text(encoding="utf-8-sig"))
    code = []
    for statement in parsed.body:
        if isinstance(statement, ast.FunctionDef) and statement.name in functions:
            code.append(statement)
        elif isinstance(statement, ast.Assign) and any(isinstance(t, ast.Name) and t.id in names for t in statement.targets):
            code.append(statement)
    ENV = {"np": np, "fft": fft}
    exec(compile(ast.Module(body=code, type_ignores=[]), str(SOURCE), "exec"), ENV)
    assert set(ENV) >= functions | names
    assert (ENV["SEQ_LEN"], ENV["FS"], ENV["POAFD_N_RAW"], ENV["FREQ_SUBANNUAL_MAX"]) == (52, 52, 35, 4.0)
    T = np.linspace(0, 2 * np.pi, 52, endpoint=False)
    W = ENV["weight"](len(T), 6)
    C = ENV["Unit_Disk"](ENV["POAFD_DIST"], ENV["POAFD_R"])
    BASE = np.zeros((len(C), len(T)), dtype=complex)
    exp_t = np.exp(T * 1j)
    for i, candidate in enumerate(C):
        atom = ENV["e_a"](candidate, exp_t)
        BASE[i] = atom / np.sqrt(np.real(ENV["intg"](atom, atom, W=W)) + 1e-12)
    CONJ_BASE = np.conj(BASE)


def direct(window, max_atoms, upper):
    """Call the original pipeline exactly, overriding only the two audited factors."""
    try:
        ENV["POAFD_N_RAW"], ENV["FREQ_SUBANNUAL_MAX"] = max_atoms, upper
        return ENV["compute_if6_full"](window)
    finally:
        ENV["POAFD_N_RAW"], ENV["FREQ_SUBANNUAL_MAX"] = 35, 4.0


def greedy_components(window):
    """Same arithmetic and selection order as the source, saving repeated terms."""
    n = 45
    slope = (window[-1] - window[0]) / (len(window) - 1)
    f = window - (slope * np.arange(len(window)) + window[0])
    wf = f * W
    intg = ENV["intg"]
    norm_sq = np.real(intg(f, f, W=W))
    coef = np.zeros(n, dtype=complex)
    atoms = np.zeros((n, len(f)), dtype=complex)
    approx = np.zeros_like(f, dtype=complex)
    scores = np.dot(CONJ_BASE, wf)
    selected = np.argmax(np.abs(scores))
    coef[0], atoms[0] = scores[selected], BASE[selected]
    approx += coef[0] * atoms[0]
    squared_projection = np.zeros(len(BASE))
    span_projection = np.zeros_like(BASE)
    error = 10.0
    count = 1
    while error >= ENV["POAFD_TOL"] and count < n:
        previous = atoms[count - 1]
        proj = np.dot(BASE, np.conj(previous) * W)
        squared_projection += np.abs(proj) ** 2
        span_projection += proj[:, None] * previous
        available = squared_projection < 0.99999999
        denom = np.full_like(squared_projection, np.inf)
        denom[available] = np.sqrt(1 - squared_projection[available])
        trial = (BASE - span_projection) / denom[:, None]
        scores = np.dot(np.conj(trial), wf)
        selected = np.argmax(np.abs(scores))
        if np.abs(scores[selected]) < 1e-10:
            break
        coef[count], atoms[count] = scores[selected], trial[selected]
        approx += coef[count] * atoms[count]
        error = np.abs(intg(approx - f, approx - f, W=W)) / (norm_sq + 1e-12)
        count += 1
    return [coef[i] * atoms[i] for i in range(count)]


def features(window):
    components = greedy_components(window)
    dom = [abs(ENV["get_dom_freq"](np.real(c), fs=52)) for c in components]
    energy = [np.abs(c) ** 2 for c in components]
    instant = [ENV["inst_freq_from_complex"](c, T) for c in components]
    output = {}
    for label, (max_atoms, upper) in CONFIGS.items():
        count = min(len(components), max_atoms)
        trend = [0] + [i for i in range(1, count) if dom[i] < 0.8]
        annual = [i for i in range(1, count) if 0.8 <= dom[i] <= 1.5]
        subannual = [i for i in range(1, count) if 1.5 < dom[i] <= upper]
        seasonal = annual + subannual
        high = sorted(set(range(count)) - set(trend) - set(seasonal))
        ifs, energies = [], []
        for group in (trend, seasonal, high):
            num, den = np.zeros(52), np.zeros(52)
            for i in group:
                num += energy[i] * instant[i]
                den += energy[i]
            ifs.append(num / (den + 1e-12))
            energies.append(den)
        output[label] = np.nan_to_num(np.column_stack(ifs + energies), nan=0, posinf=0, neginf=0)
    return output


def check_array(a):
    if a.shape != (52, 6) or a.dtype != np.dtype("float64") or not np.isfinite(a).all() or not np.any(a):
        raise ValueError("Invalid feature array")


def compute_job(job):
    region, origin, versions, window, check_all = job
    fname = feature_name(region, origin)
    arrays = features(window)
    direct_max = None
    if check_all:
        direct_max = 0.0
        for label, cfg in CONFIGS.items():
            reference = direct(window, *cfg)
            delta = float(np.max(np.abs(arrays[label] - reference)))
            if not np.allclose(arrays[label], reference, atol=TOL, rtol=TOL):
                raise ValueError(f"Direct verification failed: {fname}, {versions}, {label}, {delta}")
            direct_max = max(direct_max, delta)
    archived_delta = None
    n_archive = 0
    for version in versions:
        if version not in REFERENCES:
            continue
        ref_path = REFERENCES[version] / fname
        ref = np.load(ref_path, allow_pickle=False)
        check_array(ref)
        delta = float(np.max(np.abs(arrays["K35_f4"] - ref)))
        if not np.allclose(arrays["K35_f4"], ref, atol=TOL, rtol=TOL):
            original_delta = float(np.max(np.abs(direct(window, 35, 4.0) - ref)))
            raise ValueError(f"Archived reference mismatch: {fname}, {version}: prefix={delta}, direct={original_delta}")
        archived_delta = max(archived_delta or 0.0, delta)
        n_archive += 1
    for version in versions:
        for label, value in arrays.items():
            check_array(value)
            target = OUT / version / label / fname
            if label == "K35_f4" and version in REFERENCES:
                shutil.copyfile(REFERENCES[version] / fname, target)
            else:
                np.save(target, value, allow_pickle=False)
    return dict(region=region, origin=origin, versions=list(versions), archived_abs_max=archived_delta,
                direct_abs_max=direct_max, archived_windows_checked=n_archive)


def file_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def jobs(by_version):
    select = {51, 100, 206, 472, 473, 519, 521, 522, 571, 573, 624, 677, 729, 780}
    result = []
    for region in REGIONS:
        for origin in FOLD_ORIGINS:
            old, new = [by_version[v][region][origin - 51:origin + 1] for v in ("snapshot", "corrected")]
            equal = np.array_equal(old, new)
            if equal:
                result.append((region, origin, ("corrected", "snapshot"), new, origin in select))
            else:
                result.append((region, origin, ("corrected",), new, origin in select))
                result.append((region, origin, ("snapshot",), old, origin in select))
    return result


def manifest(version, label):
    directory = OUT / version / label
    path = directory / "manifest.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("name", "sha256", "region", "origin"))
        for region in REGIONS:
            for origin in FOLD_ORIGINS:
                name = feature_name(region, origin)
                feature = directory / name
                check_array(np.load(feature, allow_pickle=False))
                writer.writerow((name, sha(feature), REGIONS[region], origin))
    k, upper = CONFIGS[label]
    file_json(directory / "bundle_report.json", {
        "status": "verified", "dataset_revision": version, "workbook_sha256": INPUT_SHA[version],
        "source_sha256": SOURCE_SHA, "feature_config": label, "Kmax": k, "upper_cutoff": upper,
        "lower_cutoff": 0.8, "window_weeks": 52, "shape": [52, 6], "dtype": "float64",
        "channels": CHANNELS, "origins": [51, 780], "arrays": 1460,
        "manifest_sha256": sha(path),
        "reference_arrays_byte_equal": label == "K35_f4" and version in REFERENCES,
    })


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--pilot", action="store_true", help="Check direct agreement without writing feature arrays.")
    parser.add_argument("--source", type=Path, default=SOURCE, help="The pinned original POAFD Python file.")
    parser.add_argument("--corrected-workbook", type=Path, default=WORKBOOKS["corrected"])
    parser.add_argument("--snapshot-workbook", type=Path, default=WORKBOOKS["snapshot"])
    parser.add_argument("--output-dir", type=Path, default=OUT, help="Output root with unused bundle directories.")
    parser.add_argument("--reference-corrected", type=Path, help="Optional archived corrected N35 cache directory.")
    parser.add_argument("--reference-snapshot", type=Path, help="Optional archived historical N35 cache directory.")
    parser.add_argument("--no-archived-reference", action="store_true",
                        help="Regenerate and verify directly from pinned source without old cache assets.")
    args = parser.parse_args()
    if not 1 <= args.workers <= 12:
        raise ValueError("Worker count must be between 1 and 12.")
    explicit_reference = {k: p.resolve() for k, p in (
        ("corrected", args.reference_corrected), ("snapshot", args.reference_snapshot),
    ) if p is not None}
    if args.no_archived_reference and explicit_reference:
        parser.error("Specify either --no-archived-reference or archived reference directories.")
    refs = explicit_reference
    if any(not p.is_dir() for p in refs.values()):
        parser.error("Archived reference directory unavailable. Supply it or use --no-archived-reference.")
    WORKBOOKS.update(corrected=args.corrected_workbook.resolve(), snapshot=args.snapshot_workbook.resolve())
    records = jobs(load_workbooks())
    samples = [job for job in records if job[-1]]
    init(args.source.resolve(), args.output_dir.resolve(), refs)
    start = time.monotonic()
    max_direct = 0.0
    archive_differences = []
    for region, origin, versions, window, _ in samples:
        arrays = features(window)
        for label, cfg in CONFIGS.items():
            ref = direct(window, *cfg)
            delta = float(np.max(np.abs(arrays[label] - ref)))
            max_direct = max(max_direct, delta)
            if not np.allclose(arrays[label], ref, atol=TOL, rtol=TOL):
                raise ValueError(f"Pilot direct mismatch: {region} {origin} {versions} {label}: {delta}")
        for version in versions:
            if version not in REFERENCES:
                continue
            old = np.load(REFERENCES[version] / feature_name(region, origin), allow_pickle=False)
            diff = float(np.max(np.abs(arrays["K35_f4"] - old)))
            archive_differences.append(diff)
            if not np.allclose(arrays["K35_f4"], old, atol=TOL, rtol=TOL):
                raise ValueError(f"Pilot archive mismatch: {region} {origin} {version}: {diff}")
    max_archive = max(archive_differences, default=None)
    print(f"Pilot passed {len(samples)} distinct windows x {len(CONFIGS)} settings; direct={max_direct}; archive={max_archive}; seconds={time.monotonic()-start:.2f}", flush=True)
    if args.pilot:
        return
    for version in WORKBOOKS:
        for label in CONFIGS:
            (OUT / version / label).mkdir(parents=True, exist_ok=False)
    all_checks = []
    with ProcessPoolExecutor(max_workers=args.workers, initializer=init, initargs=(SOURCE, OUT, REFERENCES)) as pool:
        for result in pool.map(compute_job, records, chunksize=3):
            all_checks.append(result)
            if len(all_checks) % 100 == 0:
                print(f"{len(all_checks)}/{len(records)} windows verified at {time.monotonic()-start:.1f} s", flush=True)
    assert len(all_checks) == len(records)
    assert sum(len(row["versions"]) for row in all_checks) == 2920
    with (OUT / "verification.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(all_checks[0]))
        writer.writeheader()
        writer.writerows(all_checks)
    for version in WORKBOOKS:
        for label in CONFIGS:
            manifest(version, label)
    file_json(OUT / "feature_report.json", {
        "status": "verified", "elapsed_seconds": time.monotonic()-start,
        "workbook_sha256": INPUT_SHA, "original_source_sha256": SOURCE_SHA,
        "numpy": np.__version__, "verified_reference_windows": sum(row["archived_windows_checked"] for row in all_checks),
        "unique_decomposed_windows": len(records), "independent_direct_windows": len(samples),
        "max_abs_archived": max((row["archived_abs_max"] for row in all_checks if row["archived_abs_max"] is not None), default=None),
        "max_abs_direct": max(row["direct_abs_max"] for row in all_checks if row["direct_abs_max"] is not None),
        "configurations": CONFIGS, "workers": args.workers, "channel_order": CHANNELS,
        "verification_sha256": sha(OUT / "verification.csv")
    })
    print(f"All bundles verified in {time.monotonic()-start:.1f} s", flush=True)


if __name__ == "__main__":
    main()

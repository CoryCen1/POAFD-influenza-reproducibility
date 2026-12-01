"""Diagnose the existing 2025 China IF+Energy models with matched weeks."""

from __future__ import annotations

import argparse
from hashlib import file_digest, sha256
import importlib.util
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits
import torch


WINDOW = 52
TEST_YEAR = 2025
REGIONS = ('ILI% N', 'ILI% S')
SEEDS = range(2026, 2031)
GROUP_CHANNELS = {'trend': (0, 3), 'seasonal_subannual': (1, 4), 'high_frequency': (2, 5)}
CHANNELS = [
    'IF_trend', 'IF_seasonal_subannual', 'IF_high_frequency',
    'energy_trend', 'energy_seasonal_subannual', 'energy_high_frequency',
]
ASSETS = 'review_code/assets/'
CACHE = 'reproduction/data/model_features/cache_cnicR1_N35/'
MAX_PREDICTION_ERROR = 3e-5
MAX_IG_RESIDUAL = 0.003
BLOCK_LENGTHS = (4, 8, 13)
BOOTSTRAP_DRAWS = 12_000
RNG_SEED = 20261130


def load_runtime():
    local = Path(__file__).resolve().parents[2]
    runtime = local / 'review_code/runtime/code/retrained/original_runtime.py'
    spec = importlib.util.spec_from_file_location('poafd_runtime', runtime)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.load_original('cpu')


def region_data(archive, regions, predictions, scalers, region):
    selected = predictions.query('test_year == @TEST_YEAR and region == @region and split == "test" and algorithm == "IF+Energy"')
    columns = ['origin_idx', 'target_idx', 'year', 'week', 'y_true']
    targets = selected[columns].drop_duplicates().sort_values('target_idx').reset_index(drop=True)
    if len(targets) != WINDOW or targets['week'].tolist() != list(range(1, WINDOW + 1)):
        raise ValueError(f'Unexpected {region} target weeks')
    origins = targets['origin_idx'].to_numpy()
    if not np.array_equal(origins + 1, targets['target_idx']):
        raise ValueError(f'Non-consecutive origin and target for {region}')
    y = regions[region].to_numpy(dtype=float)
    np.testing.assert_array_equal(y[origins + 1], targets['y_true'].to_numpy(dtype=float))

    sc = next(s for s in scalers if s['region'] == region and s['test_year'] == TEST_YEAR)
    features = []
    for origin in origins:
        member = f'{CACHE}ILIpct_{region[-1]}_{origin}_seqlen52.npy'
        features.append(np.load(BytesIO(archive.read(member)), allow_pickle=False))
    raw_features = np.stack(features)
    mean = np.asarray(sc['poafd_mean'], dtype=float).reshape(-1)
    scale = np.asarray(sc['poafd_scale'], dtype=float).reshape(-1)
    if raw_features.shape != (WINDOW, WINDOW, len(CHANNELS)) or np.any(scale <= 0):
        raise ValueError(f'Unexpected feature shape or scaler for {region}')
    standardized = torch.tensor((raw_features - mean) / scale, dtype=torch.float32)

    # Index t denotes the mean of the four absolute increments ending at origin t.
    variation = np.full(len(y), np.nan)
    variation[4:] = np.lib.stride_tricks.sliding_window_view(np.abs(np.diff(y)), 4).mean(axis=1)
    threshold = float(np.median(variation[sc['fit_origins']]))
    states = np.where(variation[origins] <= threshold, 'stable', 'volatile')
    if not np.isfinite(threshold) or not np.isfinite(variation[origins]).all():
        raise ValueError(f'Missing recent volatility for {region}')
    representative = [int(np.flatnonzero(states == state)[0])
                      for state in ('stable', 'volatile') if np.any(states == state)]
    return y, targets, selected, sc, raw_features, standardized, variation, threshold, states, representative


def integrated_gradients(model, x, input_delta, reference_delta):
    for steps in (128, 256, 512, 1024):
        grid = torch.linspace(0.0, 1.0, steps + 1)
        path = (x.unsqueeze(0) * grid[:, None, None]).requires_grad_(True)
        gradients = torch.autograd.grad(model(path).sum(), path)[0]
        ig = x * ((gradients[:-1] + gradients[1:]) / 2).mean(0)
        residual = float(input_delta - reference_delta - ig.sum().item())
        if abs(residual) <= MAX_IG_RESIDUAL:
            break
    if not torch.isfinite(ig).all() or abs(residual) > MAX_IG_RESIDUAL:
        raise RuntimeError(f'Integrated gradients did not converge, residual={residual:.8g}')
    return ig.detach().numpy(), residual, steps


def infer_seed(model, x):
    n_weeks = x.shape[0]
    perturbations = x.repeat(len(GROUP_CHANNELS), 1, 1)
    for i, channels in enumerate(GROUP_CHANNELS.values()):
        perturbations[i * n_weeks:(i + 1) * n_weeks, :, list(channels)] = 0
    with torch.no_grad():
        full = model(x).reshape(-1).numpy().astype(float)
        reference = float(model(torch.zeros_like(x[:1])).item())
        masked = model(perturbations).reshape(len(GROUP_CHANNELS), n_weeks).numpy().astype(float)
    return full, reference, masked


def key_for_target(region, target, dates):
    origin_row = dates.iloc[int(target.origin_idx)]
    return dict(region=region[-1], origin_idx=int(target.origin_idx),
                origin_year=int(origin_row.year), origin_week=int(origin_row.week),
                target_idx=int(target.target_idx), target_year=int(target.year),
                target_week=int(target.week))


def seed_diagnostics(archive, original, data, raw, region, seed, digest):
    y, targets, selected, scaler, _, x, variation, threshold, states, representative = data
    checkpoint_member = f'{ASSETS}weights/2025_ILIpct_{region[-1]}_IF_Energy_seed{seed}.pt'
    checkpoint_bytes = archive.read(checkpoint_member)
    checkpoint = torch.load(BytesIO(checkpoint_bytes), map_location='cpu', weights_only=True)
    if checkpoint['data_sha256'] != digest or checkpoint['train_origins'] != scaler['fit_origins']:
        raise ValueError(f'Scaler or data do not match {checkpoint_member}')
    model = original.TransformerIF6()
    model.load_state_dict(checkpoint['state_dict'])
    model.eval().requires_grad_(False)
    full, reference, masked = infer_seed(model, x)
    stored = selected[selected.seed == seed].sort_values('target_idx')
    target_indices = targets['target_idx'].to_numpy()
    np.testing.assert_array_equal(stored['target_idx'].to_numpy(), target_indices)
    last = y[target_indices - 1]
    baseline_level = last + full
    reproduction = baseline_level - stored['y_pred'].to_numpy(dtype=float)
    if np.max(np.abs(reproduction)) > MAX_PREDICTION_ERROR:
        raise ValueError(f'Reproduced forecasts do not match {checkpoint_member}')

    rows = []
    for i, target in enumerate(targets.itertuples(index=False)):
        ig, residual, steps = integrated_gradients(model, x[i], full[i], reference)
        key = key_for_target(region, target, raw)
        for k, (group, channels) in enumerate(GROUP_CHANNELS.items()):
            signed_group = ig[:, channels]
            masked_level = last[i] + masked[k, i]
            rows.append({**key, 'seed': seed, 'group': group, 'state': states[i],
                         'representative': i in representative,
                         'origin_volatility_pp': variation[target.origin_idx], 'training_median_pp': threshold,
                         'last_observed_pp': last[i], 'target_observed_pp': target.y_true,
                         'reference_delta_pp': reference, 'baseline_delta_pp': full[i],
                         'baseline_forecast_pp': baseline_level[i], 'baseline_signed_error_pp': baseline_level[i] - target.y_true,
                         'masked_delta_pp': masked[k, i], 'masked_forecast_pp': masked_level,
                         'masked_signed_error_pp': masked_level - target.y_true,
                         'full_minus_masked_pp': full[i] - masked[k, i],
                         'group_ig_signed_pp': signed_group.sum(dtype=float),
                         'group_ig_abs_mass_pp': np.abs(signed_group).sum(dtype=float),
                         'ig_completeness_residual_pp': residual, 'integration_steps': steps,
                         'saved_forecast_residual_pp': reproduction[i]})
    print(f'{region} seed {seed}: {len(targets)} targets verified and attributed', flush=True)
    return rows, sha256(checkpoint_bytes).hexdigest()


def describe_case_components(original, history):
    angular_grid = np.linspace(0, 2 * np.pi, WINDOW, endpoint=False)
    slope = (history[-1] - history[0]) / (WINDOW - 1)
    line = slope * np.arange(WINDOW) + history[0]
    detrended = history - line
    fitted, relative_residual, poles, n_atoms, coefficients, atoms = original.POAFD(
        detrended, original.POAFD_N_RAW, angular_grid, original.POAFD_TOL,
        original.POAFD_DIST, original.POAFD_R,
    )
    components = coefficients[:n_atoms, None] * atoms[:n_atoms]
    frequencies = [abs(original.get_dom_freq(component.real, fs=original.FS)) for component in components]
    groups = []
    for i, frequency in enumerate(frequencies):
        if i == 0 or frequency < original.FREQ_TREND_MAX:
            groups.append('trend')
        elif frequency <= original.FREQ_SUBANNUAL_MAX:
            groups.append('seasonal_subannual')
        else:
            groups.append('high_frequency')
    energy = np.abs(components) ** 2
    frequency_tracks = np.stack([original.inst_freq_from_complex(c, angular_grid) for c in components])
    features = np.zeros((WINDOW, len(CHANNELS)), dtype=float)
    for group, (freq_index, energy_index) in GROUP_CHANNELS.items():
        mask = np.asarray(groups) == group
        total = energy[mask].sum(axis=0)
        features[:, energy_index] = total
        features[:, freq_index] = (energy[mask] * frequency_tracks[mask]).sum(axis=0) / (total + 1e-12)
    return dict(angular_grid=angular_grid, line=line, detrended=detrended, fitted=fitted,
                relative_residual=float(relative_residual), poles=poles[:n_atoms], coefficients=coefficients[:n_atoms],
                atoms=components, dominant=frequencies, group=groups, energy=energy,
                frequency_tracks=frequency_tracks, features=features)


def trace_cases(original, data, raw, region):
    y, targets, _, _, cached, standardized, variation, threshold, states, representative = data
    cases, window_rows, components = [], [], []
    for i in representative:
        target = targets.iloc[i]
        origin = int(target.origin_idx)
        indices = np.arange(origin - WINDOW + 1, origin + 1)
        history = y[indices]
        comp = describe_case_components(original, history)
        np.testing.assert_allclose(comp['features'], cached[i], rtol=0, atol=1e-8)
        signed = key_for_target(region, target, raw)
        cases.append({**signed, 'state': states[i], 'training_median_pp': threshold,
                      'origin_volatility_pp': variation[origin], 'last_observed_pp': y[origin],
                      'next_observed_pp': target.y_true, 'retained_atoms': len(comp['atoms']),
                      'weighted_residual_energy_ratio': comp['relative_residual'],
                      'max_feature_residual': np.max(np.abs(comp['features'] - cached[i]))})
        for j, sample_idx in enumerate(indices):
            point = raw.iloc[sample_idx]
            window_rows.append({**signed, 'state': states[i], 'sample_idx': int(sample_idx),
                                'sample_year': int(point.year), 'sample_week': int(point.week),
                                'lag_weeks': WINDOW - 1 - j, 'angular_grid_rad': comp['angular_grid'][j],
                                'raw_ili_pp': history[j], 'endpoint_line_pp': comp['line'][j],
                                'detrended_ili_pp': comp['detrended'][j], 'retained_sum_real': comp['fitted'][j].real,
                                'retained_sum_imaginary': comp['fitted'][j].imag,
                                'detrended_minus_retained_real': comp['detrended'][j] - comp['fitted'][j].real,
                                **{ch: cached[i, j, k] for k, ch in enumerate(CHANNELS)},
                                **{f'z_{ch}': float(standardized[i, j, k]) for k, ch in enumerate(CHANNELS)}})
        for k, component in enumerate(comp['atoms']):
            for j in range(WINDOW):
                components.append({**signed, 'state': states[i], 'component_number': k + 1,
                                   'group': comp['group'][k], 'dominant_cycles_per_year': comp['dominant'][k],
                                   'lag_weeks': WINDOW - 1 - j, 'pole_real': comp['poles'][k].real,
                                   'pole_imaginary': comp['poles'][k].imag, 'coefficient_real': comp['coefficients'][k].real,
                                   'coefficient_imaginary': comp['coefficients'][k].imag,
                                   'component_real': component[j].real, 'component_imaginary': component[j].imag,
                                   'component_energy': comp['energy'][k, j],
                                   'component_IF_cycles_per_year': comp['frequency_tracks'][k, j]})
    return cases, window_rows, components


def resample_indices(block):
    rng = np.random.default_rng(RNG_SEED + block)
    n_blocks = int(np.ceil(WINDOW / block))
    starts = rng.integers(0, WINDOW - block + 1, size=(BOOTSTRAP_DRAWS, n_blocks))
    return (starts[..., None] + np.arange(block)).reshape(BOOTSTRAP_DRAWS, -1)[:, :WINDOW]


def interval_table(diagnostics):
    intervals = []
    samples = {block: resample_indices(block) for block in BLOCK_LENGTHS}
    for (region, group), frame in diagnostics.groupby(['region', 'group'], sort=False):
        by_seed = frame.sort_values(['seed', 'target_idx'])
        full = by_seed['baseline_signed_error_pp'].to_numpy().reshape(len(SEEDS), WINDOW)
        masked = by_seed['masked_signed_error_pp'].to_numpy().reshape(len(SEEDS), WINDOW)
        for metric in ('RMSE', 'MAE'):
            errors = np.stack((full, masked))
            if metric == 'RMSE':
                error_transform, aggregate = np.square, np.sqrt
            else:
                error_transform, aggregate = np.abs, lambda m: m
            errors = error_transform(errors)
            unmasked_mean, masked_mean = aggregate(errors.mean(axis=2)).mean(axis=1)
            for block, resampling in samples.items():
                boot_means = aggregate(errors[:, :, resampling].mean(axis=3)).mean(axis=1)
                lower, upper = np.quantile(boot_means[1] - boot_means[0], [0.025, 0.975])
                intervals.append(dict(region=region, group=group, metric=metric, block_weeks=block,
                                      n_weeks=WINDOW, n_seeds=len(SEEDS), bootstrap_draws=BOOTSTRAP_DRAWS,
                                      unmasked_pp=unmasked_mean, masked_pp=masked_mean,
                                      masked_minus_unmasked_pp=masked_mean - unmasked_mean,
                                      lower_95_pp=lower, upper_95_pp=upper))
    return pd.DataFrame(intervals)


def association_table(diagnostics):
    columns = ['full_minus_masked_pp', 'group_ig_signed_pp']
    weekly = diagnostics.groupby(['region', 'group', 'target_idx'], sort=False)[columns].mean().reset_index()
    rows = []
    for (region, group), group_rows in weekly.groupby(['region', 'group'], sort=False):
        occlusion = group_rows[columns[0]].to_numpy()
        ig = group_rows[columns[1]].to_numpy()
        rows.append(dict(region=region, group=group, n_weeks=len(group_rows),
                         mean_signed_full_minus_masked_pp=occlusion.mean(),
                         median_abs_full_minus_masked_pp=np.median(np.abs(occlusion)),
                         mean_signed_ig_pp=ig.mean(), median_abs_signed_ig_pp=np.median(np.abs(ig)),
                         directional_agreement=np.mean(np.sign(occlusion) == np.sign(ig)),
                         spearman_r=float(spearmanr(occlusion, ig).statistic)))
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.backends.mha.set_fastpath_enabled(False)

    all_rows, case_rows, window_rows, atom_rows = [], [], [], []
    checkpoints = {}
    with ZipFile(args.archive) as archive:
        original = load_runtime()
        raw_bytes = archive.read(ASSETS + 'corrected_rawdata.xlsx')
        digest = sha256(raw_bytes).hexdigest()
        raw = pd.read_excel(BytesIO(raw_bytes)).sort_values(['year', 'week']).reset_index(drop=True)
        predictions = pd.read_csv(BytesIO(archive.read(ASSETS + 'primary_predictions.csv')))
        scalers = json.loads(archive.read(ASSETS + 'scalers.json'))
        for region in REGIONS:
            data = region_data(archive, raw, predictions, scalers, region)
            with threadpool_limits(limits=1, user_api='blas'):
                cases, window, atoms = trace_cases(original, data, raw, region)
            case_rows.extend(cases)
            window_rows.extend(window)
            atom_rows.extend(atoms)
            for seed in SEEDS:
                rows, checkpoint_digest = seed_diagnostics(archive, original, data, raw, region, seed, digest)
                all_rows.extend(rows)
                checkpoints[f'{region[-1]}_{seed}'] = checkpoint_digest

    diagnostics = pd.DataFrame(all_rows)
    unique_keys = ['region', 'target_idx', 'seed', 'group']
    expected_rows = len(REGIONS) * WINDOW * len(SEEDS) * len(GROUP_CHANNELS)
    if len(diagnostics) != expected_rows or diagnostics.duplicated(unique_keys).any():
        raise ValueError('Attribution table has missing or duplicated observations')
    if set(pd.DataFrame(case_rows)['region']) != {region[-1] for region in REGIONS}:
        raise ValueError('Missing representative region')

    args.output.mkdir(parents=True, exist_ok=True)
    diagnostics.to_csv(args.output / 'forecast_diagnostics.csv', index=False)
    interval_table(diagnostics).to_csv(args.output / 'paired_intervals.csv', index=False)
    association_table(diagnostics).to_csv(args.output / 'ig_occlusion_agreement.csv', index=False)
    pd.DataFrame(case_rows).to_csv(args.output / 'trace_cases.csv', index=False)
    pd.DataFrame(window_rows).to_csv(args.output / 'trace_window_features.csv', index=False)
    pd.DataFrame(atom_rows).to_csv(args.output / 'trace_components.csv', index=False)
    diagnostics[diagnostics['representative']].to_csv(args.output / 'trace_case_forecasts.csv', index=False)

    with args.archive.open('rb') as stream:
        archive_digest = file_digest(stream, 'sha256').hexdigest()
    unique_ig = diagnostics.drop_duplicates(['region', 'target_idx', 'seed'])
    metadata = dict(archive=args.archive.name, archive_sha256=archive_digest, corrected_input_sha256=digest,
                    seeds=list(SEEDS), torch_version=torch.__version__, device='cpu', threads=args.threads,
                    regions=list(REGIONS), windows_per_region=WINDOW, checkpoint_sha256=checkpoints,
                    max_saved_forecast_residual_pp=float(diagnostics['saved_forecast_residual_pp'].abs().max()),
                    max_ig_completeness_residual_pp=float(diagnostics['ig_completeness_residual_pp'].abs().max()),
                    ig_steps_counts={int(k): int(v) for k, v in unique_ig['integration_steps'].value_counts().items()},
                    max_trace_feature_residual=float(pd.DataFrame(case_rows)['max_feature_residual'].max()),
                    bootstrap_seed_base=RNG_SEED, bootstrap_draws=BOOTSTRAP_DRAWS,
                    variants_rows=len(diagnostics), representative_cases=len(case_rows))
    (args.output / 'verification.json').write_text(json.dumps(metadata, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(metadata), flush=True)


if __name__ == '__main__':
    main()

"""Exercise POAFD features, CPU inference and error metrics on synthetic values."""

from pathlib import Path
from runpy import run_path
import sys

import numpy as np
import torch
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'reproduction/code/retrained'))

from original_runtime import load_original


def main():
    torch.set_num_threads(1)
    torch.manual_seed(2026)
    original = load_original('cpu')
    weeks = np.arange(58)
    signal = 3 + 0.01 * weeks + np.sin(2 * np.pi * weeks / 52)
    signal += 0.2 * np.cos(2 * np.pi * weeks / 7)
    windows = np.lib.stride_tricks.sliding_window_view(signal[:-1], 52)
    with threadpool_limits(limits=1):
        features = np.stack([original.compute_if6_full(window) for window in windows])
    if features.shape != (6, 52, 6) or not np.isfinite(features).all():
        raise ValueError('Expected six finite 52-week, six-channel input arrays.')

    fit_values = features[:4].reshape(-1, 6)
    mean = fit_values.mean(axis=0)
    std = fit_values.std(axis=0)
    scaled = (features[4:] - mean) / np.where(std < 1e-12, 1, std)
    model = original.TransformerIF6().eval()
    with torch.inference_mode():
        increments = model(torch.as_tensor(scaled, dtype=torch.float32)).numpy().ravel()
    reconstructed = windows[4:, -1] + increments
    errors = (reconstructed - signal[-2:])[:, None]
    score = run_path(str(ROOT / 'code/score_china.py'))
    observed = (score['rmse'](errors), score['mae'](errors))
    np.testing.assert_allclose(observed, (np.sqrt(np.mean(errors**2)), np.mean(np.abs(errors))))
    if not np.isfinite(observed).all():
        raise ValueError('Expected finite synthetic metrics.')
    print('Synthetic check passed: POAFD, training-window scaling, CPU inference, forecasts and metrics.')


if __name__ == '__main__':
    main()

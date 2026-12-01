"""Verify China test metrics and paired block intervals starting from saved forecasts."""

from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'results'


def arrays(rows):
    series = rows.groupby('week')['y_true']
    assert (series.nunique() == 1).all() and len(series) == 52
    actual = series.first().to_numpy()
    curves = {name: q.pivot(index='week', columns='seed', values='y_pred').to_numpy()
              for name,q in rows.groupby('algorithm')}
    return actual, curves


def rmse(e):
    return np.sqrt((e**2).mean(axis=-2)).mean(axis=-1)


def mae(e):
    return abs(e).mean(axis=(-2,-1))


def verify_legacy_sensitivity():
    base = ROOT/'legacy_audit'
    runs = pd.read_csv(base/'legacy_52_week_poafd_sensitivity_by_seed.csv')
    table = pd.read_csv(base/'legacy_52_week_poafd_sensitivity_summary.csv')
    keys = ['region','factor','setting','L','lower_threshold','upper_threshold','Kmax']
    groups = runs.groupby(keys)
    assert len(groups) == len(table) == 12
    for record in table.to_dict('records'):
        row = groups.get_group(tuple(record[key] for key in keys))
        assert sorted(row.seed) == list(range(2026,2031))
        for metric in ('RMSE','MAE','R2','Pearson_r'):
            np.testing.assert_allclose(
                [row[metric].mean(), row[metric].std(ddof=0)],
                [record[f'{metric}_mean'], record[f'{metric}_std']], atol=1e-12, rtol=0)
    print('Verified 12 archived 52-week sensitivity summaries from 60 runs.')


def main():
    learned = pd.read_csv(RESULTS/'china_learning_predictions.csv').query("split == 'test'")
    naive = pd.read_csv(RESULTS/'china_naive_predictions.csv')
    forecast = pd.concat([learned, naive], ignore_index=True)
    metrics = pd.read_csv(RESULTS/'china_test_metrics_summary.csv')
    intervals = pd.read_csv(RESULTS/'china_paired_block_intervals.csv')
    comparisons = {}
    for (year, region), rows in forecast.groupby(['test_year','region']):
        y, predictions = arrays(rows)
        errors = {name:y[:,None]-p for name,p in predictions.items()}
        for name, e in errors.items():
            record = metrics[(metrics.test_year==year)&(metrics.region==region)&(metrics.algorithm==name)].iloc[0]
            mse = (e**2).mean(axis=0)
            corrs = [np.corrcoef(y, p)[0,1] for p in predictions[name].T]
            for key, values in (('rmse',np.sqrt(mse)),('mae',abs(e).mean(axis=0)),
                                ('r2',1-mse/np.var(y)),('pearson_r',np.array(corrs))):
                expected = [record[key+'_mean'],record[key+'_std']]
                if np.isnan(expected[1]):
                    assert len(values)==1
                    expected[1] = 0
                np.testing.assert_allclose([values.mean(),values.std(ddof=0)],expected,atol=1e-12,rtol=0)
        comparisons[year,region] = errors
    for record in intervals.itertuples(index=False):
        stat = {'rmse_pp': rmse,'mae_pp':mae}[record.metric]
        e = comparisons[record.test_year,record.region]
        l, n, draws = record.block_weeks, record.n_weeks, record.draws
        rng = np.random.default_rng(20261125+l)
        starts = rng.integers(0,n-l+1,size=(draws,(n+l-1)//l))
        indices = (starts[...,None]+np.arange(l)).reshape(draws,-1)[:,:n]
        delta = stat(e['IF+Energy'][indices])-stat(e[record.comparator][indices])
        center = stat(e['IF+Energy'])-stat(e[record.comparator])
        lo,hi = np.quantile(delta,[.025,.975])
        np.testing.assert_allclose([center,lo,hi],[record.diff_if_energy_minus_ref,record.lower_95,record.upper_95],atol=1e-12,rtol=0)
    print(f'Verified {len(metrics)} China test summaries and {len(intervals)} paired intervals.')
    verify_legacy_sensitivity()


if __name__ == '__main__':
    main()

"""Check the archived Mexico and Canada forecasts on common held-out rows."""
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
DATA = ROOT/'WHO_Mexico_Canada'


def main():
    predictions = pd.read_csv(DATA/'matched_weekly_predictions.csv')
    inputs = pd.read_csv(DATA/'actual_retained_inputs.csv')
    reference = pd.read_csv(ROOT/'external_summary.csv')
    assert set(predictions.country) == set(inputs.country) == set(reference.country) == {'Canada','Mexico'}
    assert not predictions.duplicated(['country','model','run','year','week']).any()
    targets = inputs.query("designated_target_split == 'test'")
    assert len(targets) == 104
    targets = targets.set_index(['country','source_year','source_week']).sort_index()
    rows = []
    for (country, model, run), group in predictions.groupby(['country','model','run']):
        group = group.set_index(['year','week']).sort_index()
        expected = targets.loc[country]
        assert len(group) == 52 and group.index.equals(expected.index)
        y = group.true_percentage_points.to_numpy()
        p = group.pred_percentage_points.to_numpy()
        np.testing.assert_allclose(y, expected.value_percentage_points, rtol=0, atol=1e-10)
        mse = np.mean((p-y)**2)
        rows.append(dict(country=country, model=model, run=run, n=len(y),
                         RMSE_percentage_points=np.sqrt(mse), MAE_percentage_points=np.mean(np.abs(p-y)),
                         R2=1-mse/np.var(y), Pearson_r=np.corrcoef(y,p)[0,1]))

    groups = pd.DataFrame(rows).groupby(['country','model'])
    assert len(groups) == len(reference) == 16
    for record in reference.to_dict('records'):
        runs = groups.get_group((record['country'],record['model']))
        assert len(runs) == record['n_runs']
        for metric in ('RMSE_percentage_points','MAE_percentage_points','R2','Pearson_r'):
            np.testing.assert_allclose([runs[metric].mean(),runs[metric].std(ddof=0)],
                                       [record[metric+'_mean'],record[metric+'_sd_ddof0']], rtol=0, atol=1e-10)
    print('Verified all archived Canada and Mexico summaries on 52 matched targets per country.')
    print(groups[['RMSE_percentage_points','MAE_percentage_points','R2']].mean().round(4).to_string())


if __name__ == '__main__':
    main()

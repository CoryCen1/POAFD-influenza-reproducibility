"""Paper-aligned split and channel scaling; original POAFD/network unchanged.

The original train_once control flow is retained with two guarded AST edits:
the training target must end before 2024, and validation targets start in 2024.
Only raw feature windows with training targets are used to fit channel moments.
"""
import ast
import hashlib
from pathlib import Path

import numpy as np

TRAIN_ORIGINS=list(range(51,677))
VALIDATION_ORIGINS=list(range(677,729))
TEST_ORIGINS=list(range(729,781))

def paper_train_once(original):
    source=Path(original.__file__)
    tree=ast.parse(source.read_text(encoding='utf-8-sig'))
    function=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='train_once')
    replacements={
        'min(val_start_idx, max_label_idx)':'min(val_start_idx - 1, max_label_idx)',
        'i >= val_start_idx':'i >= val_start_idx - 1',
    }
    for old,new in replacements.items():
        pattern=ast.dump(ast.parse(old,mode='eval').body,include_attributes=False)
        matched=[]
        class Replace(ast.NodeTransformer):
            def visit(self,node):
                if ast.dump(node,include_attributes=False)==pattern:
                    matched.append(node)
                    return ast.copy_location(ast.parse(new,mode='eval').body,node)
                return super().visit(node)
        function=Replace().visit(function)
        if len(matched)!=1:raise RuntimeError('Original split expression changed: '+old)
    function.name='paper_train_once'
    module=ast.fix_missing_locations(ast.Module(body=[function],type_ignores=[]))
    exec(compile(module,str(source)+'::paper_split', 'exec'),original.__dict__)
    return original.paper_train_once

def fit_channel_scaler(cache,region):
    windows=np.stack([cache.get(region,o) for o in TRAIN_ORIGINS])
    assert windows.shape==(626,52,6)
    rows=windows.reshape(-1,6)
    mean=rows.mean(axis=0,dtype=np.float64)
    raw_std=rows.std(axis=0,ddof=0,dtype=np.float64)
    # Constant/nearly-constant channels are centered and divided by one.
    scale=np.where(raw_std<1e-12,1.0,raw_std)
    return dict(kind='train_channel_zscore',mean=mean.tolist(),scale=scale.tolist(),
                raw_std=raw_std.tolist(),ddof=0,scale_floor=1e-12,
                zero_variance_policy='scale=1 when std<1e-12',fit_windows=626,
                fit_observations_per_channel=626*52,fit_origin_min=51,fit_origin_max=676,
                fit_target_year_max=2023,fit_origins_sha256=hashlib.sha256(','.join(map(str,TRAIN_ORIGINS)).encode()).hexdigest(),
                transform_order='zscore all six channels, then zero ablated channels',
                window_weighting='each occurrence in each overlapping training window counts once')

class ScaledCache:
    def __init__(self,cache,scalers):
        self.mem={}
        for (region,origin),array in cache.mem.items():
            scaler=scalers[region]
            self.mem[(region,origin)]=(array-np.asarray(scaler['mean']))/np.asarray(scaler['scale'])
    def get(self,region,origin):return self.mem[(region,int(origin))]
    def put(self,*args):raise RuntimeError('Frozen scaled cache cannot generate replacement features')


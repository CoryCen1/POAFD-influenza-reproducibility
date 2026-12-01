"""Verify portable review inputs, checkpoint hashes and sampled historical descriptor calculations."""
from pathlib import Path
import hashlib,json,sys
import numpy as np,pandas as pd
HERE=Path(__file__).resolve().parent
manifest=json.loads((HERE/'asset_manifest.json').read_text(encoding='utf-8'))
for name,expected in manifest['files'].items():
 p=HERE/name;assert p.exists(),name
 assert hashlib.sha256(p.read_bytes()).hexdigest()==expected,name
assert not any('US1997' in name or 'INTERNAL_US' in name for name in manifest['files'])
sys.path.insert(0,str(HERE/'runtime/code/retrained'));from original_runtime import load_original
original=load_original('cpu');hist=pd.read_excel(HERE/'assets/historical_rawdata.xlsx').sort_values(['year','week']).reset_index(drop=True)
cached=np.load(HERE/'assets/historical_embedding_inputs.npz',allow_pickle=False)
assert cached['raw'].shape==(730,52) and cached['poafd'].shape==(730,312)
checks=[]
for origin in [51,472,677]:
 i=int(np.flatnonzero(cached['origins']==origin)[0]);window=hist['ILI% N'].to_numpy(float)[origin-51:origin+1]
 assert np.array_equal(window,cached['raw'][i])
 fresh=original.compute_if6_full(window).reshape(-1);delta=float(np.max(np.abs(fresh-cached['poafd'][i])))
 assert np.allclose(fresh,cached['poafd'][i],atol=1e-9,rtol=1e-9);checks.append(dict(origin=origin,max_descriptor_difference=delta))
print(json.dumps(dict(status='PASS',input_files=len(manifest['files']),historical_descriptor_sample_checks=checks)))

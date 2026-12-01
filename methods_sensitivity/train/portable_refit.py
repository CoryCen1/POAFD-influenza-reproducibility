"""Optional reviewer refit wrapper; scoring the supplied predictions needs no GPU.

Requires run_candidates.py beside this file, the prior ZIP's reproduction/
directory, and verified candidate feature bundles from the new generator.
This wrapper bypasses author-workspace reference reuse/preflight checkpoints.
"""
from pathlib import Path
import argparse,hashlib,json,sys

def main():
 ap=argparse.ArgumentParser(description=__doc__)
 ap.add_argument('--package-root',type=Path,required=True,help='Extracted prior attachment reproduction/ directory')
 ap.add_argument('--features',type=Path,required=True,help='Root containing corrected/CONFIG and snapshot/CONFIG bundles')
 ap.add_argument('--output',type=Path,required=True,help='New output root, outside the input package')
 ap.add_argument('--configs',nargs='+',choices=['K25_f4','K45_f4','K35_f3','K35_f5'],required=True)
 ap.add_argument('--versions',nargs='+',choices=['corrected','snapshot'],default=['corrected'])
 ap.add_argument('--snapshot-input',type=Path,help='Unmodified archived historical_rawdata.xlsx for original-input sensitivity')
 ap.add_argument('--validate-only',action='store_true',help='Validate relocated source, input checksums and feature sentinels without fitting')
 args=ap.parse_args();package=args.package_root.resolve();features=args.features.resolve();output=args.output.resolve()
 corrected=package/'data/corrections/rawdata_official_3_corrections_v1_20261028.xlsx'
 for p in [package/'code/retrained/original_runtime.py',package/'code/retrained/paper_protocol.py',corrected]:
  if not p.is_file():ap.error('Missing required package file: '+str(p))
 if 'snapshot' in args.versions and (args.snapshot_input is None or not args.snapshot_input.is_file()):ap.error('--snapshot-input is required for the snapshot version')
 sourcepath=Path(__file__).with_name('run_candidates.py');source=sourcepath.read_text(encoding='utf-8')
 versions=['corrected']+(['snapshot'] if 'snapshot' in args.versions else [])
 options={'package_root':package,'output':output,'features':features,'data':{'corrected':corrected,'snapshot':args.snapshot_input.resolve() if args.snapshot_input else corrected}}
 changes={
  'HERE=Path(__file__).resolve().parent':'HERE=REFIT_OPTIONS["output"]',
  'WORK=HERE.parents[1]':'WORK=REFIT_OPTIONS["package_root"].parent',
  "PKG=WORK/'reproduction'":'PKG=REFIT_OPTIONS["package_root"]',
  "FEATURES=HERE.parent/'features'":'FEATURES=REFIT_OPTIONS["features"]',
  "DATA={'corrected':PKG/'data/corrections/rawdata_official_3_corrections_v1_20261028.xlsx','snapshot':WORK/'review_code/assets/historical_rawdata.xlsx'}":'DATA=REFIT_OPTIONS["data"]',
  "staged_runner_sha256=sha(STAGE/'data/china_corrected_multiyear_runner.py')":'staged_runner_sha256=None',
 }
 for old,new in changes.items():
  if source.count(old)!=1:raise RuntimeError('Guarded wrapper substitution no longer matches: '+old)
  source=source.replace(old,new)
 namespace={'__name__':'candidate_refit_core','__file__':str(sourcepath),'REFIT_OPTIONS':options}
 exec(compile(source,str(sourcepath)+'::portable_paths','exec'),namespace)
 torch=namespace['torch'];pd=namespace['pd'];np=namespace['np']
 if not args.validate_only and not torch.cuda.is_available():ap.error('This unchanged training protocol requires CUDA; use supplied predictions for CPU-only scoring')
 selected={c:namespace['CONFIGS'][c] for c in args.configs};namespace['CONFIGS']=selected
 dfs={}
 for version in versions:
  path=options['data'][version]
  if namespace['sha'](path)!=namespace['EXPECTED'][version]:ap.error('Input checksum differs from the archived '+version+' workbook: '+str(path))
  df=pd.read_excel(path).sort_values(['year','week']).reset_index(drop=True)
  assert len(df)==782 and np.isfinite(df[['ILI% N','ILI% S']].to_numpy(float)).all();dfs[version]=df
 for version in versions:
  for config in selected:
   if not namespace['ready'](version,config):ap.error('Missing verified feature bundle '+str(features/version/config))
 output.mkdir(parents=True,exist_ok=True)
 namespace['write_json'](output/'portable_refit_invocation.json',dict(package_root=str(package),features=str(features),versions=versions,configs=list(selected),source_sha256=namespace['sha'](sourcepath),wrapper_sha256=namespace['sha'](__file__),reference_preflight='Not invoked: author reference checkpoints are not required for a reviewer refit',unchanged_training='run_bundle numeric training/scaler/seed code reused verbatim; only IO paths substituted'))
 if args.validate_only:
  print('PASS: relocated input/source/cache paths validated without new fitting');return
 for version in versions:
  for config in selected:namespace['run_bundle'](version,config,dfs)
 print('Completed selected reviewer refits:',output)

if __name__=='__main__':main()

"""Prepare a verified local workspace and run the POAFD paper workflows."""

import argparse
from hashlib import sha256
import json
from pathlib import Path, PurePosixPath
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile


REPO = Path(__file__).resolve().parent
DATA_MANIFEST = 'DATA_SHA256.json'
SOURCE_MANIFEST = 'SOURCE_SHA256.json'
WORKSPACE_RECORD = '.poafd-reproduction.json'

SCORES = (
    ('code/score_china.py',),
    ('code/verify_snapshot_and_legacy.py',),
    ('methods_sensitivity/analysis/evaluate_sweep.py', '.'),
    ('external/recompute_external_metrics.py',),
)
FIGURES = (
    ('review_code/verify_assets.py',),
    ('review_code/run_figures.py',),
    ('review_code/run_rebuild_figure2.py',),
)
ATTRIBUTION = (('review_code/run_integrated_gradients.py',),)
EMBEDDING = (('review_code/run_historical_umap.py',),)
FEATURES = (
    'methods_sensitivity/build_feature_cache.py',
    '--source', 'review_code/runtime/code/original/Compare_rolling_IF_energy_TrainValCheck.py',
    '--corrected-workbook', 'review_code/assets/corrected_rawdata.xlsx',
    '--snapshot-workbook', 'review_code/assets/historical_rawdata.xlsx',
    '--output-dir', 'generated_feature_cache', '--no-archived-reference',
)
TASKS = {
    'scores': SCORES,
    'figures': FIGURES,
    'attribution': ATTRIBUTION,
    'embedding': EMBEDDING,
    'all-cpu': SCORES + FIGURES + ATTRIBUTION + EMBEDDING,
    'feature-pilot': (FEATURES + ('--pilot',),),
    'features': (FEATURES,),
    'refit-corrected': (('reproduction/run_china.py',),),
    'refit-original': (('reproduction/run_china_snapshot.py',),),
    'refit-sweep': (
        ('methods_sensitivity/train/portable_refit.py',
         '--package-root', 'reproduction', '--features', 'generated_feature_cache',
         '--output', 'reviewer_runs', '--configs', 'K25_f4', 'K45_f4', 'K35_f3', 'K35_f5',
         '--versions', 'corrected', 'snapshot',
         '--snapshot-input', 'review_code/assets/historical_rawdata.xlsx'),
    ),
}


def digest(contents):
    return sha256(contents).hexdigest()


def manifest(name):
    return json.loads((REPO / name).read_text(encoding='utf-8'))


def materialize(root, expected, read):
    for name, expected_hash in expected.items():
        relative = PurePosixPath(name)
        path = root / name
        if relative.is_absolute() or '..' in relative.parts or not path.resolve().is_relative_to(root):
            raise ValueError(f'Invalid asset path: {name}')
        raw = read(name)
        if digest(raw) != expected_hash:
            raise ValueError(f'SHA-256 mismatch: {name}')
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)


def prepare(data_archive, workspace):
    if workspace.is_relative_to(REPO) or data_archive.is_relative_to(REPO):
        raise ValueError('Keep study inputs and prepared workspaces outside the source repository.')
    if workspace.exists() or workspace.is_symlink():
        raise ValueError(f'Choose a new workspace path: {workspace}')
    sources = manifest(SOURCE_MANIFEST)
    data = manifest(DATA_MANIFEST)
    if set(sources) & set(data):
        raise ValueError('The code manifest and data manifest overlap.')

    workspace.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(data_archive) as archive, TemporaryDirectory(
        prefix='.poafd-prepare-', dir=workspace.parent
    ) as temporary:
        names = archive.namelist()
        if len(names) != len(set(names)):
            raise ValueError('The data archive contains duplicate file names.')
        missing = sorted(set(data) - set(names))
        if missing:
            raise ValueError(f'The data archive is missing {len(missing)} files. First missing: {missing[0]}')
        stage = (Path(temporary) / 'study').resolve()
        stage.mkdir()
        materialize(stage, sources, lambda name: (REPO / name).read_bytes())
        materialize(stage, data, archive.read)
        record = {
            'sources': digest((REPO / SOURCE_MANIFEST).read_bytes()),
            'study_data': digest((REPO / DATA_MANIFEST).read_bytes()),
            'source_files': len(sources),
            'data_files': len(data),
        }
        for filename in (SOURCE_MANIFEST, DATA_MANIFEST):
            (stage / filename).write_bytes((REPO / filename).read_bytes())
        (stage / WORKSPACE_RECORD).write_text(json.dumps(record, indent=2) + '\n', encoding='utf-8')
        if workspace.exists() or workspace.is_symlink():
            raise ValueError(f'The target appeared while preparing: {workspace}')
        stage.rename(workspace)
    print(f'Prepared {workspace} with {len(data)} verified data assets and {len(sources)} verified source files.')


def run(workspace, task, workers):
    record = json.loads((workspace / WORKSPACE_RECORD).read_text(encoding='utf-8'))
    if (record['sources'] != digest((REPO / SOURCE_MANIFEST).read_bytes())
            or record['study_data'] != digest((REPO / DATA_MANIFEST).read_bytes())):
        raise ValueError('This workspace was prepared with different manifests. Prepare a new workspace for this release.')
    for name, expected_hash in manifest(SOURCE_MANIFEST).items():
        if digest((workspace / name).read_bytes()) != expected_hash:
            raise ValueError(f'Workspace source SHA-256 mismatch: {name}')
    for command in TASKS[task]:
        extra = ('--workers', str(workers)) if command[0] == FEATURES[0] else ()
        print(f'Running {command[0]}', flush=True)
        subprocess.run([sys.executable, '-B', *command, *extra], cwd=workspace, check=True)


def smoke():
    for name, expected_hash in manifest(SOURCE_MANIFEST).items():
        if digest((REPO / name).read_bytes()) != expected_hash:
            raise ValueError(f'Source SHA-256 mismatch: {name}')
    subprocess.run([sys.executable, '-B', 'tools/smoke_test.py'], cwd=REPO, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    setup = commands.add_parser('prepare', help='Verify and assemble code and study inputs in a new workspace.')
    setup.add_argument('--data-archive', type=Path, required=True)
    setup.add_argument('--workspace', type=Path, required=True)
    invoke = commands.add_parser('run', help='Run a workflow in a prepared workspace.')
    invoke.add_argument('--workspace', type=Path, required=True)
    invoke.add_argument('--task', choices=tuple(TASKS), default='all-cpu')
    invoke.add_argument('--workers', type=int, default=4, help='Number of CPU workers for feature generation.')
    commands.add_parser('smoke', help='Run an offline synthetic-data check without study data.')
    args = parser.parse_args()
    try:
        if args.command == 'prepare':
            prepare(args.data_archive.resolve(), args.workspace.resolve())
        elif args.command == 'smoke':
            smoke()
        else:
            if args.workers < 1:
                parser.error('--workers must be positive.')
            run(args.workspace.resolve(), args.task, args.workers)
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as error:
        parser.exit(1, f'{error}\n')


if __name__ == '__main__':
    main()

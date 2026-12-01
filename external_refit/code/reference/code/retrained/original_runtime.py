"""Load original definitions without running its path setup or main program."""
from pathlib import Path
import ast
import types

PACKAGE = Path(__file__).resolve().parents[2]
SOURCE = PACKAGE / 'code/original/Compare_rolling_IF_energy_TrainValCheck.py'
CONSTANTS = {
    'SEQ_LEN','EPOCHS','LR','BATCH_SIZE','N_RUNS','TEST_YEAR',
    'CLIP_GRAD_NORM','EARLY_STOP_PATIENCE','VAL_YEARS_BEFORE_TEST','GROUPS',
    'POAFD_N_RAW','POAFD_TOL','POAFD_DIST','POAFD_R','FREQ_TREND_MAX',
    'FREQ_ANNUAL_MAX','FREQ_SUBANNUAL_MAX','FS','AMP_EPS',
    'IF_CLIP_ABS_MAX','IF_SMOOTH_WIN',
}

def load_original(device='cpu'):
    tree = ast.parse(SOURCE.read_text(encoding='utf-8-sig'),filename=str(SOURCE))
    selected=[]
    for node in tree.body:
        if isinstance(node,(ast.Import,ast.ImportFrom,ast.FunctionDef,ast.ClassDef)):
            selected.append(node)
        elif isinstance(node,ast.Assign):
            names={t.id for t in node.targets if isinstance(t,ast.Name)}
            if names and names<=CONSTANTS:
                selected.append(node)
    module=types.ModuleType('poafd_original_runtime')
    module.__file__=str(SOURCE)
    filtered=ast.Module(body=selected,type_ignores=[])
    ast.fix_missing_locations(filtered)
    exec(compile(filtered,str(SOURCE),'exec'),module.__dict__)
    module.DEVICE=module.torch.device(device)
    # Original tqdm only formats progress; epoch arrays are retained verbatim.
    module.tqdm=lambda iterable,**kwargs:iterable
    return module

"""Check the repository's trusted Python notebook cells without a Jupyter server."""
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
NAMES = ['run_spike','current_manuscript',*(f'figure{i}' for i in range(1,7)),'supplementary_figures']


def run(name):
    if name not in NAMES:
        raise ValueError(name)
    path = ROOT/'notebooks'/(name+'.ipynb')
    namespace = {'__name__':'__main__'}
    for i, cell in enumerate(json.loads(path.read_text())['cells']):
        if cell['cell_type'] == 'code':
            code = compile(''.join(cell['source']), f'{path.name} cell {i}', 'exec')
            exec(code, namespace)
    print('Passed', name, flush=True)


if __name__ == '__main__':
    os.chdir(ROOT)
    if len(sys.argv)>1:
        run(sys.argv[1])
    else:
        for item in NAMES:
            subprocess.run([sys.executable, __file__, item], cwd=ROOT, check=True)

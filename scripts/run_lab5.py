"""Execute lab 5 and retain completed cell outputs, including on failure."""
import os
from pathlib import Path
import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[name] = '1'
path = ROOT / 'lab5/Lab5_Danilov_Pivovarov.ipynb'
notebook = nbformat.read(path, as_version=4)

def progress(cell, cell_index, **kwargs):
    nbformat.write(notebook, path)
    if cell.cell_type == 'code':
        print(f'Executed cell {cell_index}: {cell.source.splitlines()[0]}', flush=True)

client = NotebookClient(notebook, timeout=7200, kernel_name='python3',
                        resources={'metadata': {'path': str(ROOT / 'lab5')}},
                        on_cell_executed=progress)
try:
    client.execute()
finally:
    nbformat.write(notebook, path)

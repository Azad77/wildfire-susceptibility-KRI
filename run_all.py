"""
Run all notebooks (01-12) in order and save their outputs in place.

    conda activate krg-wildfire
    cd D:\\Undergraduate_Research_2026-2027\\Wildfire_Susceptibility_KRI
    python run_all.py            # all notebooks
    python run_all.py 8 10       # only notebooks 08 to 10

Each notebook can also be opened and run cell by cell in Jupyter Lab.
"""
import sys
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient

here = Path(__file__).resolve().parent
first, last = (int(sys.argv[1]), int(sys.argv[2])) if len(sys.argv) == 3 else (1, 12)
for nb_path in sorted(here.glob("[0-9][0-9]_*.ipynb")):
    k = int(nb_path.name[:2])
    if not first <= k <= last:
        continue
    t = time.time()
    print(f"running {nb_path.name} ...", flush=True)
    nb = nbformat.read(nb_path, as_version=4)
    NotebookClient(nb, timeout=7200, kernel_name="python3", resources={"metadata": {"path": str(here)}}).execute()
    nbformat.write(nb, nb_path)
    print(f"   done in {(time.time() - t) / 60:.1f} min", flush=True)
print("all notebooks finished")

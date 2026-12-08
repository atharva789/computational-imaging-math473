"""Execute a notebook headlessly (optional) and save every PNG it displays.

Usage: python tools/export_notebook_figures.py NOTEBOOK OUTDIR [--execute] [--names a,b,c]
"""
import argparse, base64, pathlib, nbformat
from nbconvert.preprocessors import ExecutePreprocessor

ap = argparse.ArgumentParser()
ap.add_argument("notebook"); ap.add_argument("outdir")
ap.add_argument("--execute", action="store_true")
ap.add_argument("--names", default="")
ap.add_argument("--timeout", type=int, default=3600)
a = ap.parse_args()
nbp = pathlib.Path(a.notebook); out = pathlib.Path(a.outdir); out.mkdir(parents=True, exist_ok=True)
nb = nbformat.read(nbp, as_version=4)
if a.execute:
    ExecutePreprocessor(timeout=a.timeout, kernel_name="python3").preprocess(nb, {"metadata": {"path": str(nbp.parent)}})
    nbformat.write(nb, nbp)
names = [n for n in a.names.split(",") if n]
k = 0
for ci, cell in enumerate(nb.cells):
    for o in cell.get("outputs", []):
        png = o.get("data", {}).get("image/png")
        if png:
            name = names[k] if k < len(names) else f"cell{ci:02d}_{k:02d}"
            (out / f"{name}.png").write_bytes(base64.b64decode(png)); k += 1
print(f"saved {k} figures to {out}")

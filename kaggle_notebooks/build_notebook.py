"""Make a self-contained Kaggle notebook (script) from a job in this folder: the pipeline source files the job needs
are copied INTO the notebook (CODE = {...}), so code lives in Kaggle's Code section and datasets hold only data.
usage: python kaggle_notebooks/build_notebook.py <job.py> <out_dir> <kaggle id> "<title>" <dataset> [...] --code a.py b.py
"""
import sys, json
from pathlib import Path
H = Path(__file__).resolve().parent.parent
a = sys.argv[1:]; i = a.index("--code"); job, out, kid, title, ds, code = a[0], Path(a[1]), a[2], a[3], a[4:i], a[i + 1:]
src = Path(job).read_text()
if code == ["ALL"]:                                   # every pipeline file: top-level .py + configs
    code = sorted(p.name for p in H.glob("*.py") if p.name not in {"tn_mps.py", "bakeoff_views.py", "shots_histdiff.py"}) + sorted(f"configs/{p.name}" for p in (H / "configs").glob("*.json"))
files = {n: (H / n).read_text() for n in code}
assert "CODE = {}" in src, "job must define CODE = {}"
out.mkdir(parents=True, exist_ok=True); name = Path(job).name
(out / name).write_text(src.replace("CODE = {}", "CODE = " + repr(files), 1))
json.dump({"id": kid, "title": title, "code_file": name, "language": "python", "kernel_type": "script", "is_private": "true",
           "enable_gpu": "true", "enable_tpu": "false", "enable_internet": "true", "dataset_sources": ds,
           "competition_sources": [], "kernel_sources": [], "model_sources": []}, open(out / "kernel-metadata.json", "w"), indent=1)
print("wrote", out / name, "with", list(files), f"{len(src) // 1024} KB job")

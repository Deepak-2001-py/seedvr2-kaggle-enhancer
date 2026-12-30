"""Builds the self-contained Kaggle notebook from src/kaggle_enhancer.py. Run after every change.

python build_notebook.py          short test only
python build_notebook.py --full   test, then the full videos
python build_notebook.py --direct no test, full videos, only those smaller than the target size

Both also build seedvr2_quality_check.ipynb, which compares models and precisions on a few frames.
"""
import sys
from pathlib import Path
import nbformat as nbf

ROOT = Path(__file__).parent
OUT = ROOT / "seedvr2_kaggle_enhancer.ipynb"
DIRECT = "--direct" in sys.argv
FULL = DIRECT or "--full" in sys.argv

nb = nbf.v4.new_notebook(metadata={
    "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
    "language_info": {"name": "python"},
    "kaggle": {"accelerator": "nvidiaTeslaT4", "isGpuEnabled": True, "isInternetEnabled": True,
               "language": "python", "sourceType": "notebook", "dataSources": []}})
md = lambda text: nb.cells.append(nbf.v4.new_markdown_cell(text.strip()))
code = lambda text: nb.cells.append(nbf.v4.new_code_cell(text.strip()))

md("""
# SeedVR2 7B video enhancer on Kaggle T4 x2

Enhances every MP4 in one shared Google Drive folder. Run it with **Save Version > Save & Run All**, with the accelerator on **GPU T4 x2** and internet on.

- Each GPU runs its own copy of the model on different segments. Their VRAM is not combined.
- A short test runs on every video first. With `RUN_FULL = False` it stops there.
- To resume, attach this notebook's own latest output as an input and save a new version. The checkpoints are reused too.
- Originals are only read.
""")
code(f"""
DRIVE_FOLDER_ID = "10CXF-GFV16_7zDQ9CigC4_qDdYWGlFUG"  # "vinit videos"
RUN_FULL = {FULL}
SKIP_TEST = {DIRECT}            # go straight to the full videos
UPSCALE_ONLY = {DIRECT}         # leave out videos that already have the target size
TARGET_SHORT_SIDE = 1080
SKIP_LARGER = True             # leave out videos that are already 1080p or more
SESSION_HOURS = 11.0           # stops cleanly before Kaggle's 12 h limit
MAX_GPU_HOURS_PER_VIDEO = 24   # longer estimates are listed, not started
""")
nb.cells.append(nbf.v4.new_code_cell("%%writefile /kaggle/working/kaggle_enhancer.py\n"
                                     + (ROOT / "src/kaggle_enhancer.py").read_text().rstrip()))
code("""
import sys
sys.path.insert(0, "/kaggle/working")
import kaggle_enhancer as enhancer

summary = enhancer.main(enhancer.Settings(
    drive_folder_id=DRIVE_FOLDER_ID, run_full=RUN_FULL, skip_test=SKIP_TEST, upscale_only=UPSCALE_ONLY, target_short_side=TARGET_SHORT_SIDE, skip_larger=SKIP_LARGER,
    session_hours=SESSION_HOURS, max_gpu_hours_per_video=MAX_GPU_HOURS_PER_VIDEO))
""")
code("""
import json
from pathlib import Path
from IPython.display import Image, display
print(json.dumps(summary, indent=2))
for png in sorted(Path("/kaggle/working/enhanced/tests").glob("*.png")):
    print(png.name, "- original | enhanced")
    display(Image(filename=str(png), width=1000))
errors = Path("/kaggle/working/logs/errors.jsonl")
if errors.exists():
    print(errors.read_text()[-6000:])
""")
code("""
import matplotlib.pyplot as plt, pandas as pd
log = Path("/kaggle/working/logs/gpu_monitor.csv")
if log.exists():
    data = pd.read_csv(log)
    fig, axes = plt.subplots(2, 1, figsize=(10, 5), sharex=True)
    for gpu, rows in data.groupby("gpu"):
        axes[0].plot(rows.seconds / 60, rows.vram_used_gb, label=f"GPU {gpu}")
        axes[1].plot(rows.seconds / 60, rows.gpu_util, label=f"GPU {gpu}")
    axes[0].set(ylabel="VRAM used (GB)"); axes[1].set(ylabel="GPU load (%)", xlabel="minutes")
    axes[0].legend(); plt.show()
""")
for i, cell in enumerate(nb.cells):
    cell["id"] = f"cell-{i}"
nbf.validate(nb)
nbf.write(nb, OUT)
print("Wrote", OUT.name, "| RUN_FULL =", FULL)


# ---------------------------------------------------------------- model and precision comparison
CHECK = ROOT / "seedvr2_quality_check.ipynb"
qc = nbf.v4.new_notebook(metadata=nb.metadata)
add = lambda text: qc.cells.append(nbf.v4.new_code_cell(text.strip()))
qc.cells.append(nbf.v4.new_markdown_cell("""# SeedVR2 7B quality check on Kaggle T4 x2

Runs the same few frames through several models and precisions and shows them side by side. Use **GPU T4 x2** with internet on."""))
for name in ("kaggle_enhancer", "quality_check"):
    add(f"%%writefile /kaggle/working/{name}.py\n" + (ROOT / f"src/{name}.py").read_text())
add("""
import sys
sys.path.insert(0, "/kaggle/working")
import kaggle_enhancer as enhancer, quality_check
report = quality_check.main(enhancer.Settings(drive_folder_id="10CXF-GFV16_7zDQ9CigC4_qDdYWGlFUG"), video="VID-20261219-WA0001.mp4")
""")
add("""
import pandas as pd
from pathlib import Path
from IPython.display import Image, display
display(pd.DataFrame(report["trials"]).drop(columns=["model", "alone"], errors="ignore"))
if Path("/kaggle/working/quality/sheet.png").exists():
    display(Image(filename="/kaggle/working/quality/sheet.png"))
""")
for i, cell in enumerate(qc.cells):
    cell["id"] = f"check-{i}"
nbf.validate(qc)
nbf.write(qc, CHECK)
print("Wrote", CHECK.name)

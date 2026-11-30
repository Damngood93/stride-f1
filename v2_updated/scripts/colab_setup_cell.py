# ===== CELL 1 — run once on a fresh Colab runtime (GPU not needed) =====
import subprocess, sys
subprocess.run([sys.executable,"-m","pip","install","-q","lightgbm","scikit-learn","pyarrow","scipy","matplotlib"],check=False)
import sympy, sympy.logic.boolalg   # torch/sympy import fix
from google.colab import drive; drive.mount('/content/drive')
import glob, shutil, os
NEED=["stride_features_v3_pathB.parquet","main_df_b4.parquet","m12v3_pathB_v2.pt","stage3_results.json","stage4_results.json"]
for f in NEED:
    hits=glob.glob(f"/content/drive/**/{f}",recursive=True)
    if hits:
        shutil.copy(hits[0],f"/content/{f}"); print("copied",f,"<-",hits[0])
    else: print("NOT FOUND in Drive:",f)
os.makedirs("/content/figs",exist_ok=True)
assert os.path.exists("/content/stride_features_v3_pathB.parquet"),"upload the Path B parquet to Drive (or files.upload()) first"
# Then upload stride_stage11_final.py and run:  !python stride_stage11_final.py   (QUICK=1 for a 5-minute smoke test)

# ===== KAGGLE: paste this whole file into ONE notebook cell and run it =====
# Before running: Notebook settings -> Accelerator: GPU T4 x2 (or P100); Internet: off is fine.
# Add a dataset (Add Input -> Upload) containing exactly these 3 files:  stride_features_v3_pathB.parquet , m12v3_pathB_v2.pt , stride_tcn_ablation.py
import glob,os,subprocess,sys
def find(n):
    h=glob.glob(f"/kaggle/input/**/{n}",recursive=True); assert h,f"{n} not found under /kaggle/input - add the dataset"; return h[0]
os.environ["PQ"]=find("stride_features_v3_pathB.parquet"); os.environ["CKPT"]=find("m12v3_pathB_v2.pt"); os.environ["OUT"]="/kaggle/working"
os.environ["EPOCHS"]="60"; os.environ["SEEDS"]="3"          # full run; set QUICK=1 for a 2-minute smoke test
print(os.environ["PQ"]); print(os.environ["CKPT"])
subprocess.run([sys.executable,find("stride_tcn_ablation.py")],check=True)
print("\nDone. Download /kaggle/working/tcn_ablation_results.json from the Output tab and send me the printed lines.")

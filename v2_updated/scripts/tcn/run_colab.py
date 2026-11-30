# ===== COLAB: paste this whole file into ONE cell and run it =====
# Before running: Runtime -> Change runtime type -> T4 GPU.
# Easiest: put the 3 files in a Drive folder My Drive/stride_tcn/ :  stride_features_v3_pathB.parquet , m12v3_pathB_v2.pt , stride_tcn_ablation.py
# (Or skip Drive: click the folder icon on the left, drag the 3 files into /content, and set D="/content" below.)
import os,subprocess,sys
D="/content/drive/MyDrive/stride_tcn"
if D.startswith("/content/drive"):
    from google.colab import drive; drive.mount("/content/drive")
for n in ("stride_features_v3_pathB.parquet","m12v3_pathB_v2.pt","stride_tcn_ablation.py"): assert os.path.exists(f"{D}/{n}"),f"missing {D}/{n}"
os.environ["PQ"]=f"{D}/stride_features_v3_pathB.parquet"; os.environ["CKPT"]=f"{D}/m12v3_pathB_v2.pt"; os.environ["OUT"]=D
os.environ["EPOCHS"]="60"; os.environ["SEEDS"]="3"          # full run; add os.environ["QUICK"]="1" for a 2-minute smoke test
subprocess.run([sys.executable,f"{D}/stride_tcn_ablation.py"],check=True)
print("\nDone. Results saved to",D+"/tcn_ablation_results.json - send me the printed lines.")

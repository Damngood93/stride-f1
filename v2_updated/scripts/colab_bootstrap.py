# ===== STRIDE — ONE CELL FOR A FRESH COLAB / DRIVE NOTEBOOK (CPU runtime is enough, no GPU) =====
# Put in Drive (any folder, any depth):  stride_features_v3_pathB.parquet  and the stride_*.py scripts you want to run.  Then run this cell once.
# It: installs packages, mounts Drive, finds the parquet and the scripts, copies them to /content, checks the parquet has every column the scripts need,
# and defines run("script_name") which runs a script, shows its output, and ALSO saves the output to Drive (MyDrive/STRIDE_out/) so it survives a disconnect.
import subprocess, sys, os, glob, shutil, time
subprocess.run([sys.executable,"-m","pip","install","-q","lightgbm","scikit-learn","pyarrow","scipy","matplotlib"],check=False)
try:
    import sympy, sympy.logic.boolalg
except Exception: pass
from google.colab import drive; drive.mount('/content/drive')
OUTD="/content/drive/MyDrive/STRIDE_out"; os.makedirs(OUTD,exist_ok=True); os.makedirs("/content/figs",exist_ok=True)
def find(name):
    hits=sorted(glob.glob(f"/content/drive/**/{name}",recursive=True),key=os.path.getmtime,reverse=True)   # newest copy wins
    return hits[0] if hits else None
# 1) data
PQN="stride_features_v3_pathB.parquet"
if not os.path.exists("/content/"+PQN):
    h=find(PQN)
    if h: shutil.copy(h,"/content/"+PQN); print("copied parquet <-",h)
    else:
        from google.colab import files; print("parquet not found in Drive: upload it now"); files.upload()
assert os.path.exists("/content/"+PQN),"parquet missing"
# 2) scripts (always refresh from Drive so you never run a stale copy)
for s in sorted({os.path.basename(p) for p in glob.glob("/content/drive/**/stride_*.py",recursive=True)}):
    h=find(s); shutil.copy(h,"/content/"+s)
print("scripts available:",sorted(os.path.basename(p) for p in glob.glob("/content/stride_*.py")))
# 3) column check for the scripts that need them
import pyarrow.parquet as pq
have=set(pq.ParquetFile("/content/"+PQN).schema.names)
NEED={"loss/traffic/exit scripts":['Year','RoundNumber','Driver','Team','LapNumber','Stint','TyreLife','Compound','LapTime','DeltaToRep','Position','Time','is_sc','is_vsc','is_yellow','is_red']}
for k,v in NEED.items():
    miss=[c for c in v if c not in have]; print(f"columns for {k}:","OK" if not miss else f"MISSING {miss}")
# 4) runner
def run(name,env=None):
    name=name if name.endswith(".py") else name+".py"; assert os.path.exists("/content/"+name),f"{name} not in /content (put it in Drive and rerun the cell)"
    e=dict(os.environ); e.update(env or {}); t0=time.time(); out=[]
    p=subprocess.Popen([sys.executable,"/content/"+name],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,env=e,cwd="/content")
    for line in p.stdout: print(line,end=""); out.append(line)
    p.wait(); txt="".join(out); dst=f"{OUTD}/{name[:-3]}_{time.strftime('%Y%m%d_%H%M%S')}.txt"; open(dst,"w").write(txt)
    print(f"\n[exit {p.returncode} in {time.time()-t0:.0f}s] output saved to Drive: {dst}")
# Usage (one per cell):   run("stride_exit_counterfactual")   run("stride_story_figures")   run("stride_sensor_requirements")   run("stride_openf1_test")
# Quick smoke test of any script:  run("stride_story_figures", {"QUICK":"1"})
# The paste-back text is everything after '=== PASTE_BACK' in the printed output (also in the saved .txt in Drive).

# Writes freeze_manifest.json: SHA-256 of every script and data file used for the reported results + library versions + the protocol rules.
# Put the manifest (or just its top-level hash) in the anonymous repo and cite it in the paper's reproducibility statement. CPU, seconds.
import os, glob, json, hashlib, sys, platform, datetime
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()
files=sorted(set(glob.glob('/content/stride_*.py')+glob.glob('/content/colab_setup_cell.py')+glob.glob('/content/*.parquet')+glob.glob('/content/*.pt')+glob.glob('/content/*_results.json')))
man={'created_utc':datetime.datetime.utcnow().isoformat()+'Z','python':sys.version,'platform':platform.platform(),'files':{os.path.basename(p):sha(p) for p in files}}
for m in ('numpy','pandas','lightgbm','sklearn','scipy','torch'):
    try: man[m]=__import__(m).__version__
    except Exception: pass
man['protocol']={'train_years':'2019-2022 (S1) / 2019-2023 (S2)','test_years':'2023-2026 (S1) / 2024-2026 (S2)','threshold_tuning':'stop threshold tau tuned out-of-fold on TRAINING years only (race-grouped 4-fold); never tuned on test','cis':'race-cluster bootstrap (1,500 resamples)',
 'pace_loss':'excess pace excludes out-lap, in-lap and non-green laps','pre_specified_model':'physics window (22 channels x 40 laps) + stint-relative features + laps remaining','variants':'12 variants reported in full (not only the best)',
 'honesty_note':'test-year results were inspected during development, so this is a frozen-protocol statement, not a pre-registration; a true pre-registration would be evaluating this frozen model on 2027 races'}
man['top_level_sha256']=hashlib.sha256(json.dumps(man['files'],sort_keys=True).encode()).hexdigest()
json.dump(man,open('/content/freeze_manifest.json','w'),indent=1); print(json.dumps({k:v for k,v in man.items() if k!='files'},indent=1)); print(len(man['files']),'files hashed ->',man['top_level_sha256'])

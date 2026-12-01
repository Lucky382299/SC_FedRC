"""Fault-localization F1 of the Hampel filter (FedAvg + Hampel comparator) on the internal test set of the main experiment.
The Hampel filter replaces readings it judges outlying, so its flags are the replaced readings. The test windows and
injected faults are rebuilt exactly as in scfedrc_np.py (same seeds), and the stored MAE values are checked first.
Usage: python code/hampel_localization.py --eicu <eicu-folder> --seeds 10 --out results"""
import argparse, json, os, sys
import numpy as np
from sklearn.metrics import f1_score, precision_score, recall_score
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import scfedrc_np as S

ap = argparse.ArgumentParser()
ap.add_argument("--eicu", required=True); ap.add_argument("--seeds", type=int, default=10); ap.add_argument("--out", default="results")
a = ap.parse_args()
args = argparse.Namespace(clients=5, deg_factor=4.0)
ew = S.make_windows(S.load_eicu(a.eicu))
stored = {}
for l in open(os.path.join(a.out, "runs.jsonl")):
    r = json.loads(l)
    if r["exp"] == "main" and r["method"] == "FedAvg+StatClean" and r["eval"] == "internal":
        stored[r["seed"]] = r
res = []
for seed in range(a.seeds):
    _, _, test, _, _, _ = S.prepare(ew, None, seed, 0.10, 2, args)
    Xh = S.hampel(test["Xf"], test["Of"]); flag = Xh != test["Xf"]
    A = test["A"]; Am = A & (np.abs(test["Xf"] - test["X"]) > S.MATERIAL)
    mae_raw = float(np.abs(test["Xf"][A] - test["X"][A]).mean()); mae_after = float(np.abs(Xh[A] - test["X"][A]).mean())
    assert abs(mae_raw - stored[seed]["mae_faulty_raw"]) < 1e-6 and abs(mae_after - stored[seed]["mae_faulty_after"]) < 1e-6, seed
    res.append(dict(seed=seed, fault_loc_f1=f1_score(Am.ravel(), flag.ravel(), zero_division=0),
                    fault_loc_precision=precision_score(Am.ravel(), flag.ravel(), zero_division=0),
                    fault_loc_recall=recall_score(Am.ravel(), flag.ravel(), zero_division=0),
                    flag_rate_clean=float(flag[(test["Of"] > 0) & ~A].mean())))   # same definition as mechanism_analysis.py
    print(res[-1])
json.dump(res, open(os.path.join(a.out, "hampel_localization.json"), "w"), indent=1)
f = np.array([r["fault_loc_f1"] for r in res]); print(f"Hampel localization F1 = {f.mean():.3f} +/- {f.std(ddof=1):.3f}")

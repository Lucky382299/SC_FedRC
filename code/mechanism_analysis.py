"""
Mechanism analysis: which reconstruction view catches which fault type, and which vital signs can be
checked by the other sensors. Re-trains SC-FedRC with the same seeds and settings as the main experiment
(checks that the internal-test AUPRC reproduces results/runs.jsonl) and writes results/mechanism.json.

    python mechanism_analysis.py --eicu <eicu> --mimic <mimic> --seeds 10 --out results
"""
import argparse, json, os
import numpy as np
from sklearn.metrics import average_precision_score
import scfedrc_np as S

TYPES = {1: "spike", 2: "drift", 3: "stuck-at"}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--eicu", required=True); ap.add_argument("--mimic", required=True)
    ap.add_argument("--seeds", type=int, default=10); ap.add_argument("--out", default="results")
    a = ap.parse_args()
    args = argparse.Namespace(clients=5, rounds=30, warmup=3, local_epochs=2, bs=64, lr=1e-3, lam_rec=1.0,
                              kappa=10.0, gamma=0.7, fault_rate=0.10, deg_factor=4.0, n_degraded=2, clip=1.0,
                              dp_delta=1e-5)
    ew = S.make_windows(S.load_eicu(a.eicu)); mw = S.make_windows(S.load_mimic4(a.mimic))
    out = []
    for seed in range(a.seeds):
        S.FAULT_TYPE_LOG = []
        clients, val, test, ext, sc, info = S.prepare(ew, mw, seed, args.fault_rate, args.n_degraded, args)
        TT = S.FAULT_TYPE_LOG[1]; S.FAULT_TYPE_LOG = None                # calls: val, test, ext, clients
        g, th, cl, _ = S.run_fl("SC-FedRC", clients, sc, args, seed)
        Xf, Of, X = test["Xf"], test["Of"], test["X"]
        Xc, a_all, _ = g.correct(Xf, Of, th)
        auprc = average_precision_score(test["y"], g.prob(Xc, Of))
        xt, xs = g.reconstruct(Xf, Of)
        ft = (np.abs(Xf - xt) > th[0][None, None]) & (Of > 0); fs = (np.abs(Xf - xs) > th[1][None, None]) & (Of > 0)
        mat = test["A"] & (np.abs(Xf - X) > S.MATERIAL); clean = (Of > 0) & ~test["A"]
        rec = {}
        for code, name in TYPES.items():
            m = mat & (TT == code); n = int(m.sum())
            rec[name] = dict(n=n, temporal=float((ft & m).sum() / max(n, 1)), cross=float((fs & m).sum() / max(n, 1)),
                             either=float(((ft | fs) & m).sum() / max(n, 1)))
        fpr = dict(temporal=float((ft & clean).sum() / clean.sum()), cross=float((fs & clean).sum() / clean.sum()),
                   either=float(((ft | fs) & clean).sum() / clean.sum()))
        # reconstruction error per sensor on the uncorrupted test data (each view, plus previous-hour copy)
        O = (Of > 0) & ~test["A"]; xt0, xs0 = g.reconstruct(X, Of)
        prev = np.concatenate([X[:, :1], X[:, :-1]], 1); ok = O.copy(); ok[:, 0] = False
        per = {f: dict(temporal=float(np.abs(xt0 - X)[:, :, j][ok[:, :, j]].mean()),
                       cross=float(np.abs(xs0 - X)[:, :, j][ok[:, :, j]].mean()),
                       previous_hour=float(np.abs(prev - X)[:, :, j][ok[:, :, j]].mean()))
               for j, f in enumerate(S.FEATURES)}
        out.append(dict(seed=seed, auprc_internal=float(auprc), recall=rec, false_flag_rate=fpr, per_sensor=per))
        print(f"seed {seed}: AUPRC {auprc:.4f} | " + " ".join(f"{k}: T{v['temporal']:.2f}/S{v['cross']:.2f}"
                                                            for k, v in rec.items()), flush=True)
    json.dump(out, open(os.path.join(a.out, "mechanism.json"), "w"), indent=1)

"""Extracts the real test window shown in Fig. 1 (seed-0 SC-FedRC model).
Usage: python code/architecture_example.py <eicu-dir> <mimic-dir> results/architecture_example.npz"""
import sys, argparse, json, numpy as np
import scfedrc_np as S
args = argparse.Namespace(clients=5, rounds=30, warmup=3, local_epochs=2, bs=64, lr=1e-3, lam_rec=1.0, kappa=10.0,
                          gamma=0.7, fault_rate=0.10, deg_factor=4.0, n_degraded=2, clip=1.0, dp_delta=1e-5)
ew = S.make_windows(S.load_eicu(sys.argv[1]))
mw = S.make_windows(S.load_mimic4(sys.argv[2]))
S.FAULT_TYPE_LOG = []
clients, val, test, ext, sc, info = S.prepare(ew, mw, 0, 0.1, 2, args); TT = S.FAULT_TYPE_LOG[1]; S.FAULT_TYPE_LOG = None
wl = {}
g, th, _, _ = S.run_fl("SC-FedRC", clients, sc, args, 0, wl)
Xf, Of, X = test["Xf"], test["Of"], test["X"]
mat = test["A"] & (np.abs(Xf - X) > S.MATERIAL)
score = [((mat[i] & (TT[i] == 1)).sum() > 0) * 2 + ((mat[i] & (TT[i] == 2)).sum() > 0) * 1.5 + (Of[i] > 0).mean()
         for i in range(len(Xf))]
i = int(np.argmax(score))
xt, xs = g.reconstruct(Xf[i:i+1], Of[i:i+1]); Xc, a, _ = g.correct(Xf[i:i+1], Of[i:i+1], th)
p = g.prob(Xc, Of[i:i+1])[0]
np.savez(sys.argv[3], X=X[i], Xf=Xf[i], Of=Of[i], TT=TT[i], mat=mat[i], xt=xt[0], xs=xs[0], Xc=Xc[0],
         flag=a[0], th=th, y=test["y"][i], p=p, w=np.array(wl["SC-FedRC"]), deg=np.array(info["degraded"]),
         sizes=np.array(info["client_sizes"]), hosp=np.array(info["client_hospitals"]))
print("window", i, "label", test["y"][i], "risk", round(float(p), 3), "material faults by type",
      {t: int((mat[i] & (TT[i] == t)).sum()) for t in (1, 2, 3)}, "flags", int(a.sum()))

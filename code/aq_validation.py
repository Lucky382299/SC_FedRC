"""
Real-fault validation of SC-FedRC on UCI Air Quality (protocol: code/AQ_PROTOCOL.md, fixed before running).

    python aq_validation.py --csv AirQualityUCI.csv --seeds 10 --out results_aq

Writes results_aq/aq_runs.jsonl and results_aq/aq_info.json.
"""
import argparse, copy, json, math, os, time
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, precision_score, recall_score
from scfedrc_np import MLP, Adam

INPUTS = ["PT08.S1(CO)", "PT08.S2(NMHC)", "PT08.S3(NOx)", "PT08.S4(NO2)", "PT08.S5(O3)", "T", "RH", "AH"]
PAIRS = {"PT08.S1(CO)": "CO(GT)", "PT08.S3(NOx)": "NOx(GT)", "PT08.S4(NO2)": "NO2(GT)"}
LAB = [INPUTS.index(s) for s in PAIRS]
D, W, C = len(INPUTS), 12, 6                      # sensors, window length, scored (centre) position
CAL_DAYS, K, Z = 30, 4, 3.0


# ============================================================================ data and real-fault labels
def load(csv):
    d = pd.read_csv(csv).dropna(axis=1, how="all").dropna(how="all")
    d["ts"] = pd.to_datetime(d["Date"] + " " + d["Time"], format="%m/%d/%Y %H:%M:%S")
    d = d.set_index("ts").sort_index()
    d = d[[c for c in d.columns if c not in ("Date", "Time")]].astype(float).replace(-200, np.nan)
    return d.reindex(pd.date_range(d.index.min(), d.index.max(), freq="h"))


def calib_design(df, s):
    x = df[s].values; env = df[["T", "RH", "AH"]].values
    return np.column_stack([x, x ** 2 / 1e3, env])


def real_fault_labels(df, cal):
    """Per hour and labelled sensor: 1 = reading inconsistent with the reference analyzer (robust z > 3), 0 = consistent,
    NaN = no reference or sensor value. Calibration (ridge) fitted on the first 30 days only."""
    lab = pd.DataFrame(np.nan, index=df.index, columns=list(PAIRS)); models = {}; resid_scale = {}
    for s, r in PAIRS.items():
        Xc, yc = calib_design(df[cal], s), df.loc[cal, r].values
        ok = np.isfinite(Xc).all(1) & np.isfinite(yc)
        m = Ridge(alpha=1.0).fit(Xc[ok], yc[ok]); res = yc[ok] - m.predict(Xc[ok])
        sc = 1.4826 * np.median(np.abs(res - np.median(res)))
        Xa, ya = calib_design(df, s), df[r].values; okA = np.isfinite(Xa).all(1) & np.isfinite(ya)
        z = np.full(len(df), np.nan); z[okA] = np.abs(ya[okA] - m.predict(Xa[okA])) / sc
        lab[s] = np.where(np.isfinite(z), (z > Z).astype(float), np.nan)
        models[s] = m; resid_scale[s] = sc
    return lab, models, resid_scale


# ============================================================================ two-view reconstruction
PAT = ((np.arange(W)[:, None] + np.arange(D)[None, :]) % 2 == 0)


class Recon:
    def __init__(self, rng, hid=128):
        self.R = MLP([3 * W * D, hid, W * D], rng)

    @staticmethod
    def interp(X, O):
        Xv = X * O; num = np.zeros_like(X); den = np.zeros_like(X)
        num[:, 1:] += Xv[:, :-1]; den[:, 1:] += O[:, :-1]; num[:, :-1] += Xv[:, 1:]; den[:, :-1] += O[:, 1:]
        wm = Xv.sum(1, keepdims=True) / np.maximum(O.sum(1, keepdims=True), 1)
        wm = np.where(O.sum(1, keepdims=True) > 0, wm, 0.5)
        return np.where(den > 0, num / np.maximum(den, 1), np.broadcast_to(wm, X.shape)).astype(np.float32)

    def fwd(self, X, O):
        inp = np.concatenate([(X * O).reshape(len(X), -1), O.reshape(len(X), -1), self.interp(X, O).reshape(len(X), -1)], 1)
        delta, acts = self.R.forward(inp)
        return self.interp(X, O) + delta.reshape(X.shape), acts

    def views(self, X, O, temporal_only=False):
        xt = np.zeros_like(X)
        for p in (PAT, ~PAT):
            xh, _ = self.fwd(X, O * (~p)); xt = np.where(p[None], xh, xt)
        if temporal_only:
            return xt, None
        xs = np.zeros_like(X)
        for j in range(D):
            m = np.ones(D, np.float32); m[j] = 0
            xh, _ = self.fwd(X, O * m[None, None, :]); xs[:, :, j] = xh[:, :, j]
        return xt, xs

    def vec(self):
        return self.R.vec()

    def set_vec(self, v):
        self.R.set_vec(v)


def train_local(model, X, O, epochs, bs, lr, rng, temporal_only):
    opt = Adam(model.R.p, lr)
    for _ in range(epochs):
        perm = rng.permutation(len(X))
        for i in range(0, len(X), bs):
            b = perm[i:i + bs]; nb = len(b)
            kind = rng.integers(0, 2 if temporal_only else 3, nb)
            col = np.zeros((nb, 1, D), bool); col[np.arange(nb), 0, rng.integers(0, D, nb)] = True
            M = np.where((kind == 0)[:, None, None], PAT[None], np.where((kind == 1)[:, None, None], ~PAT[None],
                         np.broadcast_to(col, (nb, W, D)))) & (O[b] > 0)
            xh, acts = model.fwd(X[b], O[b] * (~M))
            g = (2 * (xh - X[b]) * M / max(1, M.sum())).reshape(nb, -1).astype(np.float32)
            opt.step(model.R.p, model.R.backward(acts, g))


def thresholds(model, X, O, temporal_only, q=0.975):
    xt, xs = model.views(X, O, temporal_only); th = np.full((2, D), 1e3, np.float32)
    for v, xh in enumerate((xt, xs)):
        if xh is None:
            continue
        r = np.abs(X - xh)[:, C, :]; o = O[:, C, :] > 0
        for j in range(D):
            if o[:, j].sum() > 20:
                th[v, j] = np.quantile(r[:, j][o[:, j]], q)
    return th


def score(model, X, O, th, temporal_only):
    """Score of the centre reading of each window: max residual / threshold over the views (>1 = flagged)."""
    xt, xs = model.views(X, O, temporal_only)
    s = np.abs(X - xt)[:, C, :] / th[0]
    if xs is not None:
        s = np.maximum(s, np.abs(X - xs)[:, C, :] / th[1])
    rep = xt[:, C, :] if xs is None else np.where(np.abs(X - xt)[:, C, :] / th[0] >= np.abs(X - xs)[:, C, :] / th[1],
                                                  xt[:, C, :], xs[:, C, :])
    return s, rep


def run_sc(cl, args, seed, temporal_only=False, consensus=True, rca=True, central=False):
    rng = np.random.default_rng(seed); g = Recon(np.random.default_rng(seed))
    if central:
        X = np.concatenate([c["Xtr"] for c in cl]); O = np.concatenate([c["Otr"] for c in cl])
        train_local(g, X, O, args.rounds * args.local_epochs, args.bs, args.lr, rng, temporal_only)
        th = thresholds(g, np.concatenate([c["Xv"] for c in cl]), np.concatenate([c["Ov"] for c in cl]), temporal_only)
        return g, [th] * len(cl), None
    n = np.array([len(c["Xtr"]) for c in cl], float); om = n / n.sum(); wl = []
    for rnd in range(args.rounds):
        if rnd >= args.warmup:
            ths = [thresholds(g, c["Xv"], c["Ov"], temporal_only) for c in cl]; th = np.median(np.stack(ths), 0)
            conf = np.ones(len(cl))
            for k, c in enumerate(cl):
                s, _ = score(g, c["Xtr"], c["Otr"], th if consensus else ths[k], temporal_only)
                o = c["Otr"][:, C, :] > 0; phi = ((s > 1) & o).sum() / max(1, o.sum())
                conf[k] = math.exp(-args.kappa * max(0.0, phi - 0.05))
            if rca:
                tgt = n * conf / (n * conf).sum(); om = (1 - args.gamma) * om + args.gamma * tgt; om /= om.sum()
        wl.append(om.tolist()); gv = g.vec(); ups = []
        for k, c in enumerate(cl):
            m = copy.deepcopy(g)
            train_local(m, c["Xtr"], c["Otr"], args.local_epochs, args.bs, args.lr,
                        np.random.default_rng(seed * 7919 + rnd * 31 + k), temporal_only)
            ups.append(m.vec() - gv)
        g.set_vec(gv + sum(w * u for w, u in zip(om, ups)))
    ths = [thresholds(g, c["Xv"], c["Ov"], temporal_only) for c in cl]
    return g, (ths if not consensus else [np.median(np.stack(ths), 0)] * len(cl)), wl


# ============================================================================ simple detectors
def hampel_score(X, O):
    med = np.median(X, 1); mad = 1.4826 * np.median(np.abs(X - med[:, None, :]), 1) + 1e-3
    return np.abs(X[:, C, :] - med) / mad / 3.0, med          # >1 = flagged (3 scaled MADs)


def hc_score(X):
    pred = X[:, C - 1, :] + 0.5 * (X[:, C - 1, :] - X[:, C - 2, :])
    return np.abs(X[:, C, :] - pred) / (np.abs(X[:, C, :]) + 0.05)


def persistence_score(X):
    return np.abs(X[:, C, :] - X[:, C - 1, :])


# ============================================================================ evaluation
def detect_metrics(score_eval, flags_eval, lab_eval):
    s = score_eval[:, LAB].ravel(); y = lab_eval.ravel(); ok = np.isfinite(y) & np.isfinite(s)
    s, y = s[ok], y[ok].astype(int); f = flags_eval[:, LAB].ravel()[ok]
    out = dict(auroc=roc_auc_score(y, s), auprc=average_precision_score(y, s), f1=f1_score(y, f, zero_division=0),
               precision=precision_score(y, f, zero_division=0), recall=recall_score(y, f, zero_division=0),
               prevalence=float(y.mean()), n_labelled=int(len(y)))
    for j, sname in zip(LAB, PAIRS):
        yj = lab_eval[:, LAB.index(j)]; okj = np.isfinite(yj)
        if okj.sum() > 50 and 0 < yj[okj].mean() < 1:
            out["auroc_" + sname.split(".")[1][:2]] = roc_auc_score(yj[okj].astype(int), score_eval[:, j][okj])
    return out


def calib_mae(raw_df_eval, sensor_vals_eval, models):
    """MAE of the calibrated estimate vs. the reference, using given (possibly corrected) sensor values."""
    maes = []
    for j, (s, r) in zip(LAB, PAIRS.items()):
        tmp = raw_df_eval.copy(); tmp[s] = sensor_vals_eval[:, LAB.index(j)]
        Xa = calib_design(tmp, s); y = tmp[r].values; ok = np.isfinite(Xa).all(1) & np.isfinite(y)
        maes.append(np.mean(np.abs(y[ok] - models[s].predict(Xa[ok]))) / np.nanstd(raw_df_eval[r].values))
    return float(np.mean(maes))          # mean over CO, NOx, NO2 of MAE / std(reference)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True); ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--rounds", type=int, default=30); ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--local_epochs", type=int, default=2); ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--kappa", type=float, default=10.0)
    ap.add_argument("--gamma", type=float, default=0.7); ap.add_argument("--out", default="results_aq")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); t0 = time.time()

    df = load(a.csv); start = df.index.min()
    cal = df.index < start + pd.Timedelta(days=CAL_DAYS)
    lab, models, rscale = real_fault_labels(df, cal)
    V = df[INPUTS].values.astype(np.float32); Ob = np.isfinite(V).astype(np.float32)
    lo = np.nanpercentile(V[cal], 1, 0); hi = np.nanpercentile(V[cal], 99, 0); med = np.nanmedian(V[cal], 0)
    Vs = ((np.where(np.isfinite(V), V, med) - lo) / (hi - lo + 1e-6)).astype(np.float32)
    Vs = pd.DataFrame(Vs).ffill().values.astype(np.float32)          # carry last value through gaps (mask = 0)
    post = np.where(~cal)[0]; blocks = np.array_split(post, K)

    def windows(idx):              # windows whose centre hour is in idx and that lie inside idx's block
        cs = [i for i in idx if i - C >= idx[0] and i - C + W <= idx[-1] + 1]
        X = np.stack([Vs[i - C:i - C + W] for i in cs]); O = np.stack([Ob[i - C:i - C + W] for i in cs])
        return np.array(cs), X, O

    cl, ev = [], []
    for b in blocks:
        cut = int(0.7 * len(b)); tr, te = b[:cut], b[cut:]
        ci, X, O = windows(tr); nv = int(0.1 * len(X))
        cl.append(dict(Xtr=X[:-nv], Otr=O[:-nv], Xv=X[-nv:], Ov=O[-nv:]))
        ei, Xe, Oe = windows(te); ev.append(dict(idx=ei, X=Xe, O=Oe))
    E_idx = np.concatenate([e["idx"] for e in ev]); E_lab = lab.values[E_idx]
    E_raw = df.iloc[E_idx]; E_sensor_raw = df[list(PAIRS)].values[E_idx]
    info = dict(hours=int(len(df)), cal_hours=int(cal.sum()), client_train_windows=[int(len(c["Xtr"])) for c in cl],
                eval_windows=int(len(E_idx)), labelled_eval=int(np.isfinite(E_lab).sum()),
                fault_prevalence_eval=float(np.nanmean(E_lab)),
                fault_prevalence_by_block=[float(np.nanmean(lab.values[b])) for b in blocks],
                block_ranges=[[str(df.index[b[0]].date()), str(df.index[b[-1]].date())] for b in blocks],
                calib_resid_scale=rscale)
    json.dump(info, open(os.path.join(a.out, "aq_info.json"), "w"), indent=1)
    print(json.dumps(info, indent=1), flush=True)

    raw_mae = calib_mae(E_raw, E_sensor_raw, models)
    recs = []
    # deterministic baselines (computed once, recorded for every seed for paired tests)
    Ee = [(e["X"], e["O"]) for e in ev]
    hs = np.concatenate([hampel_score(X, O)[0] for X, O in Ee]); hmed = np.concatenate([hampel_score(X, O)[1] for X, O in Ee])
    hc_tr = np.concatenate([hc_score(c["Xtr"]) for c in cl]); pe_tr = np.concatenate([persistence_score(c["Xtr"]) for c in cl])
    hcs = np.concatenate([hc_score(X) for X, _ in Ee]) / np.quantile(hc_tr, 0.975, 0)
    pes = np.concatenate([persistence_score(X) for X, _ in Ee]) / np.quantile(pe_tr, 0.975, 0)
    # Hampel correction utility: replace flagged centre readings with the window median (back to raw units)
    hflag = hs > 1; hc_vals = E_sensor_raw.copy()
    for jj, j in enumerate(LAB):
        rawj = hmed[:, j] * (hi[j] - lo[j]) + lo[j]; hc_vals[:, jj] = np.where(hflag[:, j], rawj, hc_vals[:, jj])
    ham_mae = calib_mae(E_raw, hc_vals, models)
    det = {"Hampel filter": (hs, hs > 1, ham_mae), "HC-FL counterpart deviation": (hcs, hcs > 1, None),
           "Persistence": (pes, pes > 1, None)}
    variants = {"SC-FedRC": {}, "SC-FedRC temporal view only": dict(temporal_only=True),
                "SC-FedRC local thresholds": dict(consensus=False), "Centralized two-view": dict(central=True)}
    for seed in range(a.seeds):
        for name, (s, f, mae) in det.items():
            recs.append(dict(seed=seed, method=name, mae_calibrated=mae, mae_calibrated_raw=raw_mae,
                             **detect_metrics(s, f, E_lab)))
        for name, kw in variants.items():
            t1 = time.time(); g, ths, wl = run_sc(cl, a, seed, **kw)
            to = kw.get("temporal_only", False)
            S, R = [], []
            for k, e in enumerate(ev):
                s, rep = score(g, e["X"], e["O"], ths[k], to); S.append(s); R.append(rep)
            S, R = np.concatenate(S), np.concatenate(R); F = S > 1
            corr = E_sensor_raw.copy()
            for jj, j in enumerate(LAB):
                rawj = R[:, j] * (hi[j] - lo[j]) + lo[j]; corr[:, jj] = np.where(F[:, j], rawj, corr[:, jj])
            r = dict(seed=seed, method=name, mae_calibrated=calib_mae(E_raw, corr, models), mae_calibrated_raw=raw_mae,
                     flag_rate=float(F[:, LAB].mean()), weights=wl, train_seconds=time.time() - t1,
                     **detect_metrics(S, F, E_lab))
            recs.append(r)
            print(f"seed {seed} {name:28s} AUROC={r['auroc']:.3f} AUPRC={r['auprc']:.3f} F1={r['f1']:.3f} "
                  f"MAEcal {raw_mae:.3f}->{r['mae_calibrated']:.3f} ({time.time() - t1:.0f}s)", flush=True)
        with open(os.path.join(a.out, "aq_runs.jsonl"), "a") as fh:
            for r in recs:
                fh.write(json.dumps(r, default=float) + "\n")
        recs = []
    print(f"done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()

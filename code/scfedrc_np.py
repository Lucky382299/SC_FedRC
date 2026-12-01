"""
SC-FedRC (numpy implementation, CPU only, no deep-learning framework needed).

Primary data : eICU Collaborative Research Database Demo v2.0.1 (multi-hospital; hospitals -> federated clients)
External test: MIMIC-IV Clinical Database Demo v2.2 (different health system, never used for training)
Both demos are released under the Open Database License (ODbL) on PhysioNet.

    python scfedrc_np.py --eicu <eicu-demo-dir> --mimic <mimic-iv-demo-dir> --exp all --seeds 10 --out results

Writes results/runs.jsonl, results/weights_*.json, results/cost.json and results/data_info.json, which
code/make_paper_assets.py turns into every table, figure and results sentence of the manuscript.
"""
import argparse, copy, json, math, os, platform, time
import numpy as np
import pandas as pd
from sklearn.metrics import (roc_auc_score, average_precision_score, f1_score, precision_score,
                             recall_score, accuracy_score)

FEATURES = ["HR", "SBP", "DBP", "MAP", "RR", "SpO2", "Temp"]
D = len(FEATURES)
PLAUSIBLE = {"HR": (20, 250), "SBP": (40, 260), "DBP": (15, 180), "MAP": (25, 200),
             "RR": (3, 60), "SpO2": (50, 100), "Temp": (30, 43)}
# NEWS2 single-parameter "red" (score 3) bands, Royal College of Physicians 2017. DBP and MAP are inputs only.
RED = {"HR": (40, 131), "SBP": (90, 220), "RR": (8, 25), "SpO2": (91, None), "Temp": (35.0, None)}
#   abnormal if value <= low  or  value >= high   (None = no bound on that side)
LABEL_FEATS = [FEATURES.index(f) for f in RED]
W_HIST, H_HOR, STRIDE, MAX_H = 12, 6, 6, 72
MATERIAL = 0.10     # a corrupted reading counts as a material fault if its error exceeds 10% of the sensor range


# ============================================================================ data loading
def _first_adult_stays_eicu(d):
    p = pd.read_csv(os.path.join(d, "patient.csv.gz"))
    p["age_n"] = pd.to_numeric(p["age"].astype(str).str.replace(">", "", regex=False).str.strip(), errors="coerce")
    # first ICU stay of each patient, then exclusions (adult, >= 24 h)
    p = p.sort_values(["uniquepid", "patienthealthsystemstayid", "unitvisitnumber"]).groupby("uniquepid").head(1)
    p = p[(p.age_n >= 18) & (p.unitdischargeoffset >= 24 * 60)]
    return p[["patientunitstayid", "uniquepid", "hospitalid"]]


def load_eicu(d):
    pts = _first_adult_stays_eicu(d); keep = set(pts.patientunitstayid)
    vp = pd.read_csv(os.path.join(d, "vitalPeriodic.csv.gz"),
                     usecols=["patientunitstayid", "observationoffset", "temperature", "sao2", "heartrate",
                              "respiration", "systemicsystolic", "systemicdiastolic", "systemicmean"])
    va = pd.read_csv(os.path.join(d, "vitalAperiodic.csv.gz"),
                     usecols=["patientunitstayid", "observationoffset", "noninvasivesystolic",
                              "noninvasivediastolic", "noninvasivemean"])
    vp = vp[vp.patientunitstayid.isin(keep)]; va = va[va.patientunitstayid.isin(keep)]
    for v in (vp, va):
        v["hour"] = (v.observationoffset // 60).astype(int)
    vp = vp[(vp.hour >= 0) & (vp.hour < MAX_H)]; va = va[(va.hour >= 0) & (va.hour < MAX_H)]
    m1 = vp.drop(columns="observationoffset").groupby(["patientunitstayid", "hour"]).median(numeric_only=True)
    m2 = va.drop(columns="observationoffset").groupby(["patientunitstayid", "hour"]).median(numeric_only=True)
    m = m1.join(m2, how="outer")
    out = pd.DataFrame(index=m.index)
    out["HR"] = m["heartrate"]; out["RR"] = m["respiration"]; out["SpO2"] = m["sao2"]; out["Temp"] = m["temperature"]
    out["SBP"] = m["systemicsystolic"].fillna(m["noninvasivesystolic"])      # arterial line, else cuff
    out["DBP"] = m["systemicdiastolic"].fillna(m["noninvasivediastolic"])
    out["MAP"] = m["systemicmean"].fillna(m["noninvasivemean"])
    meta = pts.set_index("patientunitstayid")
    return _to_array(out, meta["uniquepid"].to_dict(), meta["hospitalid"].to_dict(), "eICU demo")


MIMIC_ITEMS = {"HR": [220045], "SBP": [220050, 220179], "DBP": [220051, 220180], "MAP": [220052, 220181, 225312],
               "RR": [220210, 224690], "SpO2": [220277], "TempC": [223762], "TempF": [223761]}


def load_mimic4(d):
    icu = pd.read_csv(os.path.join(d, "icu", "icustays.csv")
                      if os.path.exists(os.path.join(d, "icu", "icustays.csv")) else os.path.join(d, "icu", "icustays.csv.gz"))
    icu["intime"] = pd.to_datetime(icu["intime"])
    icu = icu.sort_values("intime").groupby("subject_id").head(1)
    pf = os.path.join(d, "hosp", "patients.csv")
    if os.path.exists(pf) or os.path.exists(pf + ".gz"):
        pat = pd.read_csv(pf if os.path.exists(pf) else pf + ".gz", usecols=["subject_id", "anchor_age"])
        icu = icu[icu.subject_id.isin(pat.loc[pat.anchor_age >= 18, "subject_id"])]
    icu = icu[icu.los >= 1.0]
    f = os.path.join(d, "icu", "chartevents.csv")
    ch = pd.read_csv(f if os.path.exists(f) else f + ".gz", usecols=["stay_id", "itemid", "charttime", "valuenum"])
    it = {i: k for k, ids in MIMIC_ITEMS.items() for i in ids}
    ch = ch[ch.itemid.isin(it) & ch.stay_id.isin(icu.stay_id)].dropna(subset=["valuenum"]).copy()
    ch["feat"] = ch.itemid.map(it)
    tf = ch.feat == "TempF"; ch.loc[tf, "valuenum"] = (ch.loc[tf, "valuenum"] - 32) * 5 / 9
    ch.loc[ch.feat.isin(["TempF", "TempC"]), "feat"] = "Temp"
    ch = ch.merge(icu[["stay_id", "intime"]], on="stay_id")
    ch["hour"] = ((pd.to_datetime(ch.charttime) - ch.intime).dt.total_seconds() // 3600).astype(int)
    ch = ch[(ch.hour >= 0) & (ch.hour < MAX_H)]
    # prefer arterial over cuff when both exist in an hour: take first listed item id per feature
    pri = {i: r for k, ids in MIMIC_ITEMS.items() for r, i in enumerate(ids)}
    ch["pri"] = ch.itemid.map(pri)
    ch = ch[ch.pri == ch.groupby(["stay_id", "hour", "feat"]).pri.transform("min")]
    out = ch.groupby(["stay_id", "hour", "feat"]).valuenum.median().unstack("feat")
    meta = icu.set_index("stay_id")
    return _to_array(out, meta["subject_id"].to_dict(), {s: "MIMIC" for s in meta.index}, "MIMIC-IV demo")


def _to_array(df, pid, hosp, name):
    for f, (lo, hi) in PLAUSIBLE.items():
        if f in df:
            df.loc[~df[f].between(lo, hi), f] = np.nan
    stays = sorted(df.index.get_level_values(0).unique())
    pos = {s: k for k, s in enumerate(stays)}
    arr = np.full((len(stays), MAX_H, D), np.nan, np.float32)
    idx = df.index.to_frame(index=False)
    k = idx.iloc[:, 0].map(pos).values; h = idx.iloc[:, 1].values.astype(int)
    for j, f in enumerate(FEATURES):
        if f in df:
            arr[k, h, j] = df[f].values
    return dict(name=name, arr=arr, stays=np.array(stays), pid=np.array([pid[s] for s in stays]),
                hosp=np.array([hosp[s] for s in stays]))


def abnormal(raw):
    """raw: [..., D] with NaN -> boolean abnormal per element (NEWS2 red bands, label features only)."""
    out = np.zeros(raw.shape, bool)
    for f, (lo, hi) in RED.items():
        j = FEATURES.index(f); v = raw[..., j]
        a = np.zeros(v.shape, bool)
        if lo is not None:
            a |= np.nan_to_num(v, nan=1e9) <= lo
        if hi is not None:
            a |= np.nan_to_num(v, nan=-1e9) >= hi
        out[..., j] = a
    return out


def make_windows(ds):
    arr = ds["arr"]; X, O, y, pid, hosp = [], [], [], [], []
    for k in range(arr.shape[0]):
        raw = arr[k]; obs = ~np.isnan(raw); abn = abnormal(raw)
        ff = pd.DataFrame(raw).ffill().values
        for s in range(0, MAX_H - W_HIST - H_HOR + 1, STRIDE):
            past, fut = slice(s, s + W_HIST), slice(s + W_HIST, s + W_HIST + H_HOR)
            core = obs[past][:, [0, 1, 4, 5]]                          # HR, SBP, RR, SpO2
            if core.mean() < 0.5 or obs[fut][:, LABEL_FEATS].sum() < 3:
                continue
            if abn[s + W_HIST - 2:s + W_HIST].any():                   # already abnormal: not an onset window
                continue
            X.append(ff[past]); O.append(obs[past]); y.append(int(abn[fut].any()))
            pid.append(ds["pid"][k]); hosp.append(ds["hosp"][k])
    return dict(X=np.array(X, np.float32), O=np.array(O, np.float32), y=np.array(y), pid=np.array(pid),
                hosp=np.array(hosp))


class Scaler:
    def fit(self, X, O):
        self.lo = np.zeros(D); self.hi = np.ones(D); self.med = np.zeros(D)
        for j in range(D):
            v = X[:, :, j][O[:, :, j] > 0]
            self.lo[j], self.hi[j], self.med[j] = np.percentile(v, 1), np.percentile(v, 99), np.median(v)
        return self

    def __call__(self, X):
        X = np.where(np.isnan(X), self.med, X)
        return ((X - self.lo) / (self.hi - self.lo + 1e-6)).astype(np.float32)

    def bound(self, j, v):
        return (v - self.lo[j]) / (self.hi[j] - self.lo[j] + 1e-6)


# ============================================================================ faults
FAULT_TYPE_LOG = None   # set to a list to record, per call, an int8 array of fault types (1 spike, 2 drift, 3 stuck)


def inject_faults(X, O, rate, rng):
    """Spike / drift / stuck-at / dropout events; rate = expected share of (window, sensor) series hit."""
    Xf, Of = X.copy(), O.copy(); A = np.zeros(X.shape, bool); N, W, d = X.shape
    TT = np.zeros(X.shape, np.int8)
    n_ev = rng.binomial(N * d, rate) if rate > 0 else 0
    kinds = rng.choice(["spike", "drift", "stuck", "dropout"], n_ev)
    for n, j, t in zip(rng.integers(0, N, n_ev), rng.integers(0, d, n_ev), kinds):
        L = int(rng.integers(2, W // 2 + 1)); s = int(rng.integers(0, W - L + 1)); e = s + L
        if t == "spike":
            k = int(rng.integers(s, e)); Xf[n, k, j] += rng.choice([-1, 1]) * rng.uniform(0.4, 0.8); A[n, k, j] = True
            TT[n, k, j] = 1
        elif t == "drift":
            Xf[n, s:e, j] += np.linspace(0, rng.choice([-1, 1]) * rng.uniform(0.15, 0.35), L); A[n, s + 1:e, j] = True
            TT[n, s + 1:e, j] = 2
        elif t == "stuck":
            Xf[n, s:e, j] = Xf[n, s, j]; A[n, s + 1:e, j] = np.abs(X[n, s + 1:e, j] - X[n, s, j]) > 1e-3
            TT[n, s + 1:e, j] = 3
        else:
            Of[n, s:e, j] = 0; Xf[n, s:e, j] = Xf[n, max(s - 1, 0), j]
    A &= Of > 0
    if FAULT_TYPE_LOG is not None:
        FAULT_TYPE_LOG.append(np.where(A, TT, 0).astype(np.int8))
    return Xf.astype(np.float32), Of.astype(np.float32), A


# ============================================================================ baselines' cleaning
def hampel(X, O):
    med = np.median(X, axis=1, keepdims=True)
    mad = 1.4826 * np.median(np.abs(X - med), axis=1, keepdims=True) + 1e-3
    return np.where(np.abs(X - med) > 3 * mad, np.broadcast_to(med, X.shape), X).astype(np.float32)


def hc_counterpart(X, O, nu=0.5, kappa=5.0):
    """Holographic-counterpart baseline: each reading is blended with a linear trend prediction, weighted by their agreement."""
    Hh = X.copy(); C = np.ones(X.shape, np.float32)
    for t in range(2, X.shape[1]):
        pred = Hh[:, t - 1] + nu * (Hh[:, t - 1] - Hh[:, t - 2])
        c = np.exp(-kappa * np.abs(X[:, t] - pred) / (np.abs(X[:, t]) + 0.05))
        Hh[:, t] = np.where(O[:, t] > 0, c * X[:, t] + (1 - c) * pred, pred); C[:, t] = c
    return Hh.astype(np.float32), float(C[:, 2:].mean())


# ============================================================================ numpy MLP with Adam
class MLP:
    def __init__(self, sizes, rng):
        self.p = []
        for a, b in zip(sizes[:-1], sizes[1:]):
            self.p += [rng.normal(0, math.sqrt(2.0 / a), (a, b)).astype(np.float32), np.zeros(b, np.float32)]

    def forward(self, x):
        acts = [x]; h = x
        for i in range(0, len(self.p), 2):
            h = h @ self.p[i] + self.p[i + 1]
            if i < len(self.p) - 2:
                h = np.maximum(h, 0)
            acts.append(h)
        return h, acts

    def backward(self, acts, g):
        grads = [None] * len(self.p)
        for i in range(len(self.p) - 2, -1, -2):
            grads[i] = acts[i // 2].T @ g; grads[i + 1] = g.sum(0)
            if i > 0:
                g = (g @ self.p[i].T) * (acts[i // 2] > 0)
        return grads

    def vec(self):
        return np.concatenate([q.ravel() for q in self.p])

    def set_vec(self, v):
        i = 0
        for q in self.p:
            n = q.size; q[...] = v[i:i + n].reshape(q.shape); i += n


class Adam:
    def __init__(self, params, lr):
        self.lr, self.m, self.v, self.t = lr, [np.zeros_like(p) for p in params], [np.zeros_like(p) for p in params], 0

    def step(self, params, grads):
        self.t += 1
        for p, g, m, v in zip(params, grads, self.m, self.v):
            m *= 0.9; m += 0.1 * g; v *= 0.999; v += 0.001 * g * g
            p -= self.lr * (m / (1 - 0.9 ** self.t)) / (np.sqrt(v / (1 - 0.999 ** self.t)) + 1e-8)


class SCModel:
    """Reconstruction network R (masked window -> all values) and prediction network P (window + rule features)."""
    def __init__(self, scaler, rng, hid_r=128, hid_p=(64, 32)):
        self.sc = scaler; n = W_HIST * D
        self.R = MLP([3 * n, hid_r, n], rng)
        self.P = MLP([2 * n + 2 * len(RED) + D, hid_p[0], hid_p[1], 1], rng)
        lo = []; hi = []
        for f, (a, b) in RED.items():
            j = FEATURES.index(f)
            lo.append(scaler.bound(j, a) if a is not None else -9.0); hi.append(scaler.bound(j, b) if b is not None else 9.0)
        self.lo, self.hi = np.array(lo, np.float32), np.array(hi, np.float32)

    # -- features
    def rule_feats(self, X):
        last = X[:, -1, LABEL_FEATS]
        return np.concatenate([last - self.lo, self.hi - last, X[:, -1, :] - X[:, -4, :]], 1).astype(np.float32)

    def p_input(self, X, O):
        """Values (forward-filled or corrected), the original measurement mask, and NEWS2 rule features."""
        return np.concatenate([X.reshape(len(X), -1), O.reshape(len(X), -1), self.rule_feats(X)], 1)

    @staticmethod
    def interp(X, O):
        """Anchor estimate for every element: mean of the visible same-sensor neighbours at t-1 and t+1,
        else the visible mean of that sensor in the window, else 0.5."""
        Xv = X * O
        num = np.zeros_like(X); den = np.zeros_like(X)
        num[:, 1:] += Xv[:, :-1]; den[:, 1:] += O[:, :-1]
        num[:, :-1] += Xv[:, 1:]; den[:, :-1] += O[:, 1:]
        wmean = Xv.sum(1, keepdims=True) / np.maximum(O.sum(1, keepdims=True), 1)
        wmean = np.where(O.sum(1, keepdims=True) > 0, wmean, 0.5)
        return np.where(den > 0, num / np.maximum(den, 1), np.broadcast_to(wmean, X.shape)).astype(np.float32)

    def r_input(self, X, O):
        return np.concatenate([(X * O).reshape(len(X), -1), O.reshape(len(X), -1),
                               self.interp(X, O).reshape(len(X), -1)], 1)

    def r_forward(self, X, O):
        """Reconstruction = interpolation anchor + learned correction."""
        delta, acts = self.R.forward(self.r_input(X, O))
        return self.interp(X, O) + delta.reshape(X.shape), acts

    # -- inference
    PAT = ((np.arange(W_HIST)[:, None] + np.arange(D)[None, :]) % 2 == 0)

    def reconstruct(self, X, O):
        """Two consistency views of every observed element:
        temporal view (checkerboard: element hidden, its neighbouring hours visible) and
        cross-sensor view (the element's whole sensor hidden for the window, rebuilt from the other sensors)."""
        xt = np.zeros_like(X)
        for p in (self.PAT, ~self.PAT):
            xh, _ = self.r_forward(X, O * (~p)); xt = np.where(p[None], xh, xt)
        xs = np.zeros_like(X)
        for j in range(D):
            m = np.ones(D, np.float32); m[j] = 0
            xh, _ = self.r_forward(X, O * m[None, None, :]); xs[:, :, j] = xh[:, :, j]
        return xt, xs

    def correct(self, X, O, theta):
        """theta: (2, D) thresholds for the temporal and cross-sensor residuals."""
        xt, xs = self.reconstruct(X, O)
        rt, rs = np.abs(X - xt), np.abs(X - xs)
        ft = (rt > theta[0][None, None, :]) & (O > 0); fs = (rs > theta[1][None, None, :]) & (O > 0)
        a = ft | fs
        rep = np.where(ft, xt, xs)                          # spike-like -> temporal estimate, else cross-sensor
        fill = np.where(O == 0, xt, X)
        return np.where(a, rep, fill).astype(np.float32), a, np.maximum(rt / theta[0], rs / theta[1])

    def prob(self, X, O):
        z, _ = self.P.forward(self.p_input(X, O)); return 1 / (1 + np.exp(-z[:, 0]))

    def vec(self):
        return np.concatenate([self.R.vec(), self.P.vec()])

    def set_vec(self, v):
        n = self.R.vec().size; self.R.set_vec(v[:n]); self.P.set_vec(v[n:])


# ============================================================================ federated methods
METHODS = {
    #  name                                 clean   rec   loop   rca    cons   prox
    "FedAvg":                             ("none", False, False, False, False, 0.0),
    "FedProx":                            ("none", False, False, False, False, 0.01),
    "FedAvg+StatClean":                   ("hampel", False, False, False, False, 0.0),
    "HC-FL":                              ("hc", False, False, True, False, 0.0),
    "SC-FedRC":                           ("none", True, True, True, True, 0.0),
    "SC-FedRC w/o closed loop":           ("none", True, False, True, True, 0.0),
    "SC-FedRC w/o RC-aggregation":        ("none", True, True, False, True, 0.0),
    "SC-FedRC w/ local thresholds":       ("none", True, True, True, False, 0.0),
}


def quantile_theta(model, X, O, q=0.975):
    xt, xs = model.reconstruct(X, O); out = np.full((2, D), 1e3, np.float32)
    for v, xh in enumerate((xt, xs)):
        r = np.abs(X - xh)
        for j in range(D):
            if (O[:, :, j] > 0).sum() > 20:
                out[v, j] = np.quantile(r[:, :, j][O[:, :, j] > 0], q)
    return out


def local_train(model, Xc, Oc, Xraw, Oraw, y, args, rng, use_rec, prox_vec, mu, pos_w):
    optR, optP = Adam(model.R.p, args.lr), Adam(model.P.p, args.lr)
    n = len(y)
    for _ in range(args.local_epochs):
        perm = rng.permutation(n)
        for i in range(0, n, args.bs):
            b = perm[i:i + args.bs]
            # prediction network on (corrected) data
            z, acts = model.P.forward(model.p_input(Xc[b], Oc[b])); p = 1 / (1 + np.exp(-z[:, 0]))
            w = np.where(y[b] == 1, pos_w, 1.0)
            g = (w * (p - y[b]))[:, None] / len(b)
            gP = model.P.backward(acts, g.astype(np.float32))
            if mu > 0:
                nr = model.R.vec().size; off = nr
                for k, q in enumerate(model.P.p):
                    gP[k] = gP[k] + mu * (q - prox_vec[off:off + q.size].reshape(q.shape)); off += q.size
            optP.step(model.P.p, gP)
            if use_rec:   # masked reconstruction on the raw observed data
                nb = len(b); kind = rng.integers(0, 3, nb)          # 0,1: checkerboard patterns; 2: one whole sensor
                col = np.zeros((nb, 1, D), bool); col[np.arange(nb), 0, rng.integers(0, D, nb)] = True
                M = np.where((kind == 0)[:, None, None], SCModel.PAT[None],
                             np.where((kind == 1)[:, None, None], ~SCModel.PAT[None],
                                      np.broadcast_to(col, (nb, W_HIST, D)))) & (Oraw[b] > 0)
                xh, acts = model.r_forward(Xraw[b], Oraw[b] * (~M))
                diff = (xh - Xraw[b]) * M
                g = (2 * diff / max(1, M.sum())).reshape(len(b), -1).astype(np.float32) * args.lam_rec
                gR = model.R.backward(acts, g)
                if mu > 0:
                    off = 0
                    for k, q in enumerate(model.R.p):
                        gR[k] = gR[k] + mu * (q - prox_vec[off:off + q.size].reshape(q.shape)); off += q.size
                optR.step(model.R.p, gR)


def run_fl(name, clients, scaler, args, seed, wlog=None, dp_eps=None):
    clean, use_rec, loop, rca, cons, mu = METHODS[name]
    rng = np.random.default_rng(1000 + seed)
    g = SCModel(scaler, np.random.default_rng(seed)); K = len(clients)
    data = []
    for c in clients:
        X, O = c["Xf"], c["Of"]
        conf = 1.0
        if clean == "hampel":
            X = hampel(X, O)
        elif clean == "hc":
            X, conf = hc_counterpart(X, O)
        idx = rng.permutation(len(X)); nv = max(20, int(0.1 * len(X)))
        data.append(dict(X=X, O=O, y=c["y"], lv=idx[:nv], tr=idx[nv:], hc=conf))
    n = np.array([len(c["tr"]) for c in data], float); omega = n / n.sum()
    ally = np.concatenate([c["y"] for c in clients]); pos_w = (1 - ally.mean()) / max(ally.mean(), 1e-3)
    theta = None; wl = []; cum_eps = 0.0
    for rnd in range(args.rounds):
        active = use_rec and rnd >= args.warmup
        th_loc = [quantile_theta(g, c["X"][c["lv"]], c["O"][c["lv"]]) for c in data] if active else None
        if active:
            theta = np.median(np.stack(th_loc), 0)
        conf = np.ones(K); corr = []
        for k, c in enumerate(data):
            Xt, Ot = c["X"][c["tr"]], c["O"][c["tr"]]
            if active:
                th = theta if cons else th_loc[k]
                Xc, a, _ = g.correct(Xt, Ot, th)
                phi = a.sum() / max(1, Ot.sum()); conf[k] = math.exp(-args.kappa * max(0.0, phi - 0.05))
                corr.append((Xc, Ot) if loop else (Xt, Ot))
            else:
                corr.append((Xt, Ot))
        if clean == "hc":
            conf = np.array([c["hc"] for c in data])
        if rca:
            tgt = n * conf / (n * conf).sum(); omega = (1 - args.gamma) * omega + args.gamma * tgt; omega /= omega.sum()
        else:
            omega = n / n.sum()
        wl.append(omega.tolist())
        gv = g.vec(); ups = []
        for k, c in enumerate(data):
            m = copy.deepcopy(g)
            Xc, Oc = corr[k]
            local_train(m, Xc, Oc, c["X"][c["tr"]], c["O"][c["tr"]], c["y"][c["tr"]], args,
                        np.random.default_rng(seed * 997 + rnd * 31 + k), use_rec, gv, mu, pos_w)
            u = m.vec() - gv
            if dp_eps:
                u = u / max(1.0, np.linalg.norm(u) / args.clip)
                u = u + rng.normal(0, args.clip * math.sqrt(2 * math.log(1.25 / args.dp_delta)) / dp_eps, u.shape)
            ups.append(u)
        if dp_eps:
            cum_eps += dp_eps
        g.set_vec(gv + sum(w * u for w, u in zip(omega, ups)))
    if wlog is not None:
        wlog[name] = wl
    if use_rec and theta is None:
        theta = quantile_theta(g, np.concatenate([c["X"][c["lv"]] for c in data]),
                               np.concatenate([c["O"][c["lv"]] for c in data]))
    if use_rec and not cons:
        theta = np.median(np.stack([quantile_theta(g, c["X"][c["lv"]], c["O"][c["lv"]]) for c in data]), 0)
    return g, (theta if use_rec else None), clean, cum_eps


def apply_method(g, theta, clean, X, O):
    """Inputs the trained method actually sees at test time; returns (X', O', flag-mask or None)."""
    if clean == "hampel":
        return hampel(X, O), O, None
    if clean == "hc":
        return hc_counterpart(X, O)[0], O, None
    if theta is not None:
        Xc, a, _ = g.correct(X, O, theta); return Xc, O, a
    return X, O, None


def metrics(y, p, thr):
    yh = (p >= thr).astype(int)
    return dict(auroc=roc_auc_score(y, p), auprc=average_precision_score(y, p), f1=f1_score(y, yh, zero_division=0),
                precision=precision_score(y, yh, zero_division=0), recall=recall_score(y, yh, zero_division=0),
                accuracy=accuracy_score(y, yh), threshold=float(thr))


def best_thr(y, p):
    ts = np.unique(np.quantile(p, np.linspace(0.02, 0.98, 97)))
    return ts[np.argmax([f1_score(y, p >= t, zero_division=0) for t in ts])]


def rule_score(model, X):
    f = model.rule_feats(X)[:, :2 * len(RED)]
    return np.max(-f, axis=1)                    # > 0 when the last value is past a NEWS2 red bound


def evaluate(g, theta, clean, val, test, ext):
    out = {}
    for tag, ds in (("internal", test), ("external", ext)):
        if ds is None:
            continue
        Xv, Ov, _ = apply_method(g, theta, clean, val["Xf"], val["Of"])
        thr = best_thr(val["y"], g.prob(Xv, Ov))
        t0 = time.perf_counter()
        Xt, Ot, a = apply_method(g, theta, clean, ds["Xf"], ds["Of"])
        p = g.prob(Xt, Ot); dt = time.perf_counter() - t0
        r = metrics(ds["y"], p, thr); r["infer_ms_per_window_batched"] = 1000 * dt / len(p)
        A = ds["A"]
        Am = A & (np.abs(ds["Xf"] - ds["X"]) > MATERIAL)       # material faults: error > 10% of the sensor range
        if a is not None and A.any():
            r["fault_loc_f1"] = f1_score(Am.ravel(), a.ravel(), zero_division=0)
            r["fault_loc_precision"] = precision_score(Am.ravel(), a.ravel(), zero_division=0)
            r["fault_loc_recall"] = recall_score(Am.ravel(), a.ravel(), zero_division=0)
            r["fault_loc_f1_all"] = f1_score(A.ravel(), a.ravel(), zero_division=0)
            r["material_share"] = float(Am.sum() / max(1, A.sum()))
        if A.any():
            r["mae_faulty_raw"] = float(np.abs(ds["Xf"][A] - ds["X"][A]).mean())
            r["mae_faulty_after"] = float(np.abs(Xt[A] - ds["X"][A]).mean())
        if theta is not None:      # the clinical rule applied to SC-FedRC-cleaned data
            sv = rule_score(g, apply_method(g, theta, clean, val["Xf"], val["Of"])[0])
            r["rule_on_cleaned"] = metrics(ds["y"], rule_score(g, Xt), best_thr(val["y"], sv))
        out[tag] = r
    return out


# ============================================================================ experiment setup
def prepare(eicu_w, mimic_w, seed, fault_rate, n_deg, args):
    rng = np.random.default_rng(seed)
    pids = rng.permutation(np.unique(eicu_w["pid"])); n = len(pids)
    tr, va = set(pids[:int(0.7 * n)]), set(pids[int(0.7 * n):int(0.8 * n)])
    m_tr = np.isin(eicu_w["pid"], list(tr)); m_va = np.isin(eicu_w["pid"], list(va)); m_te = ~(m_tr | m_va)
    sc = Scaler().fit(eicu_w["X"][m_tr], eicu_w["O"][m_tr])

    def part(w, mask, rate):
        X = sc(w["X"][mask]); O = w["O"][mask]; Xf, Of, A = inject_faults(X, O, rate, rng)
        return dict(X=X, Xf=Xf, Of=Of, A=A, y=w["y"][mask])
    val, test = part(eicu_w, m_va, fault_rate), part(eicu_w, m_te, fault_rate)
    ext = part(mimic_w, np.ones(len(mimic_w["y"]), bool), fault_rate) if mimic_w is not None else None
    # hospital-preserving clients: whole hospitals assigned to the currently smallest client
    hos = eicu_w["hosp"][m_tr]; hs = rng.permutation(np.unique(hos)); load = np.zeros(args.clients); owner = {}
    for h in hs:
        k = int(np.argmin(load)); owner[h] = k; load[k] += (hos == h).sum()
    cl = np.array([owner[h] for h in hos]); deg = set(rng.permutation(args.clients)[:n_deg].tolist())
    Xtr, Otr, ytr = sc(eicu_w["X"][m_tr]), eicu_w["O"][m_tr], eicu_w["y"][m_tr]
    clients = []
    for k in range(args.clients):
        i = cl == k; rate = min(0.9, fault_rate * (args.deg_factor if k in deg else 1.0))
        Xf, Of, _ = inject_faults(Xtr[i], Otr[i], rate, rng)
        clients.append(dict(Xf=Xf, Of=Of, y=ytr[i], hospitals=int(len(np.unique(hos[i])))))
    info = dict(n_windows=int(len(eicu_w["y"])), pos_rate=float(eicu_w["y"].mean()), n_train=int(m_tr.sum()),
                n_val=int(m_va.sum()), n_test=int(m_te.sum()), degraded=sorted(deg),
                client_sizes=[int(len(c["y"])) for c in clients],
                client_hospitals=[c["hospitals"] for c in clients],
                client_pos_rate=[float(c["y"].mean()) for c in clients],
                ext_windows=int(len(mimic_w["y"])) if mimic_w is not None else 0,
                ext_pos_rate=float(mimic_w["y"].mean()) if mimic_w is not None else float("nan"))
    return clients, val, test, ext, sc, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eicu", required=True); ap.add_argument("--mimic", default=None)
    ap.add_argument("--exp", default="all", choices=["main", "fault_sweep", "degraded_sweep", "dp_sweep", "all"])
    ap.add_argument("--seeds", type=int, default=10); ap.add_argument("--clients", type=int, default=5)
    ap.add_argument("--rounds", type=int, default=30); ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--local_epochs", type=int, default=2); ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--lam_rec", type=float, default=1.0)
    ap.add_argument("--kappa", type=float, default=10.0); ap.add_argument("--gamma", type=float, default=0.7)
    ap.add_argument("--fault_rate", type=float, default=0.10); ap.add_argument("--deg_factor", type=float, default=4.0)
    ap.add_argument("--n_degraded", type=int, default=2); ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--dp_delta", type=float, default=1e-5); ap.add_argument("--out", default="results")
    args = ap.parse_args(); os.makedirs(args.out, exist_ok=True)

    t0 = time.time()
    ew = make_windows(load_eicu(args.eicu)); mw = make_windows(load_mimic4(args.mimic)) if args.mimic else None
    json.dump(dict(eicu_windows=int(len(ew["y"])), eicu_pos=float(ew["y"].mean()),
                   eicu_patients=int(len(np.unique(ew["pid"]))), eicu_hospitals=int(len(np.unique(ew["hosp"]))),
                   mimic_windows=int(len(mw["y"])) if mw else 0, mimic_pos=float(mw["y"].mean()) if mw else None,
                   mimic_patients=int(len(np.unique(mw["pid"]))) if mw else 0,
                   coverage_eicu={f: float(ew["O"][:, :, j].mean()) for j, f in enumerate(FEATURES)},
                   coverage_mimic={f: float(mw["O"][:, :, j].mean()) for j, f in enumerate(FEATURES)} if mw else None),
              open(os.path.join(args.out, "data_info.json"), "w"), indent=1)
    print(f"data ready in {time.time() - t0:.0f}s: eICU {len(ew['y'])} windows, MIMIC {len(mw['y']) if mw else 0}", flush=True)

    settings = []
    if args.exp in ("main", "all"):
        settings.append(("main", args.fault_rate, args.n_degraded, None))
    if args.exp in ("fault_sweep", "all"):
        settings += [("fault_sweep", r, args.n_degraded, None) for r in (0.0, 0.05, 0.10, 0.20)]
    if args.exp in ("degraded_sweep", "all"):
        settings += [("degraded_sweep", args.fault_rate, k, None) for k in (0, 1, 2, 3)]
    if args.exp in ("dp_sweep", "all"):
        settings += [("dp_sweep", args.fault_rate, args.n_degraded, e) for e in (8.0, 4.0, 2.0, 1.0)]
    runs = os.path.join(args.out, "runs.jsonl")
    for exp, rate, nd, eps in settings:
        methods = list(METHODS) if exp == "main" else (["FedAvg", "SC-FedRC"] if exp == "dp_sweep"
                                                         else ["FedAvg", "HC-FL", "SC-FedRC"])
        for seed in range(args.seeds):
            clients, val, test, ext, sc, info = prepare(ew, mw, seed, rate, nd, args)
            base = dict(exp=exp, fault_rate=rate, n_degraded=nd, dp_eps=eps, seed=seed, data="eicu_demo", **info)
            recs = []; wlog = {}
            probe = SCModel(sc, np.random.default_rng(0))
            for tag, ds in (("internal", test), ("external", ext)):
                if ds is None:
                    continue
                r = metrics(ds["y"], rule_score(probe, ds["Xf"]), best_thr(val["y"], rule_score(probe, val["Xf"])))
                recs.append(dict(base, method="Rule (early-warning)", eval=tag, **r))
            for m in methods:
                t1 = time.time()
                g, th, cl, ce = run_fl(m, clients, sc, args, seed, wlog, dp_eps=eps)
                res = evaluate(g, th, cl, val, test, ext)
                for tag, r in res.items():
                    roc = r.pop("rule_on_cleaned", None)
                    recs.append(dict(base, method=m, eval=tag, cum_eps=ce, train_seconds=time.time() - t1,
                                     params=int(g.vec().size), **r))
                    if roc is not None and m == "SC-FedRC":
                        recs.append(dict(base, method="Rule on SC-FedRC-cleaned data", eval=tag, **roc))
                print(f"[{exp} r={rate} d={nd} e={eps} s={seed}] {m:30s} AUPRC int={res['internal']['auprc']:.3f}"
                      + (f" ext={res['external']['auprc']:.3f}" if 'external' in res else "")
                      + f" ({time.time() - t1:.0f}s)", flush=True)
                if exp == "main" and m == "SC-FedRC" and seed == 0:
                    cost_benchmark(g, th, test, args.out)
            with open(runs, "a") as f:
                for r in recs:
                    f.write(json.dumps(r, default=float) + "\n")
            json.dump(dict(degraded=info["degraded"], weights=wlog),
                      open(os.path.join(args.out, f"weights_{exp}_r{rate}_d{nd}_e{eps}_s{seed}.json"), "w"))
    print(f"done in {(time.time() - t0) / 60:.1f} min")


def cost_benchmark(g, theta, test, out, reps=500):
    """Single-window (batch size 1) latency of correction + prediction on this machine's CPU."""
    x, o = test["Xf"][:1], test["Of"][:1]
    for _ in range(20):
        g.prob(g.correct(x, o, theta)[0], o)
    t0 = time.perf_counter()
    for _ in range(reps):
        g.prob(g.correct(x, o, theta)[0], o)
    lat = 1000 * (time.perf_counter() - t0) / reps
    cpu = "unknown"
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip(); break
    except OSError:
        pass
    json.dump(dict(latency_ms=lat, params_rec=int(g.R.vec().size), params_pred=int(g.P.vec().size),
                   bytes_fp32=int(4 * g.vec().size), cpu=cpu, numpy=np.__version__, python=platform.python_version(),
                   reps=reps), open(os.path.join(out, "cost.json"), "w"), indent=1)


if __name__ == "__main__":
    main()

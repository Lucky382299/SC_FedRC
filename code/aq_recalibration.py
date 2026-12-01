"""
Reference-anchored recalibration on UCI Air Quality (protocol: code/AQ_PROTOCOL.md, Addendum A).

    python aq_recalibration.py --csv AirQualityUCI.csv --out results_aq

Writes results_aq/recal.json (per method, L and draw) and results_aq/drift_timeline.json.
"""
import argparse, json, os
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge, LinearRegression
from aq_validation import load, real_fault_labels, calib_design, PAIRS, CAL_DAYS, K

LS = [24, 48, 96, 168]


def rel_mae(df_e, preds):
    out = []
    for s, r in PAIRS.items():
        y = df_e[r].values; p = preds[s]; ok = np.isfinite(y) & np.isfinite(p)
        out.append(np.mean(np.abs(y[ok] - p[ok])) / np.nanstd(y))
    return float(np.mean(out)), [float(v) for v in out]


def predict(model, df_e, s):
    Xa = calib_design(df_e, s); p = np.full(len(df_e), np.nan); ok = np.isfinite(Xa).all(1)
    p[ok] = model.predict(Xa[ok]); return p


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--csv", required=True); ap.add_argument("--draws", type=int, default=10)
    ap.add_argument("--out", default="results_aq"); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    df = load(a.csv); start = df.index.min(); cal = df.index < start + pd.Timedelta(days=CAL_DAYS)
    lab, static, _ = real_fault_labels(df, cal)
    post = np.where(~cal)[0]; blocks = np.array_split(post, K); rows = []
    for b in blocks:
        cut = int(0.7 * len(b)); tr, te = b[:cut], b[cut:]
        df_e, df_t = df.iloc[te], df.iloc[tr]
        stat_pred = {s: predict(static[s], df_e, s) for s in PAIRS}
        base = rel_mae(df_e, stat_pred)
        orc = {}
        for s, r in PAIRS.items():
            Xt, yt = calib_design(df_t, s), df_t[r].values; ok = np.isfinite(Xt).all(1) & np.isfinite(yt)
            orc[s] = predict(Ridge(alpha=1.0).fit(Xt[ok], yt[ok]), df_e, s)
        oracle = rel_mae(df_e, orc)
        last30 = tr[-30 * 24:]
        for L in LS:
            rng = np.random.default_rng(L)
            for draw in range(a.draws):
                st = int(rng.integers(0, len(last30) - L)); win = df.iloc[last30[st:st + L]]
                full, anch = {}, {}
                for s, r in PAIRS.items():
                    Xw, yw = calib_design(win, s), win[r].values; ok = np.isfinite(Xw).all(1) & np.isfinite(yw)
                    if ok.sum() < 8:
                        full[s] = stat_pred[s]; anch[s] = stat_pred[s]; continue
                    full[s] = predict(Ridge(alpha=1.0).fit(Xw[ok], yw[ok]), df_e, s)
                    sp = static[s].predict(Xw[ok])
                    lr = LinearRegression().fit(sp[:, None], yw[ok])
                    anch[s] = np.where(np.isfinite(stat_pred[s]), lr.predict(np.nan_to_num(stat_pred[s])[:, None]), np.nan)
                for name, pr in (("Full refit", full), ("Anchored correction", anch)):
                    m, per = rel_mae(df_e, pr)
                    rows.append(dict(block=int(len(rows) and 0), method=name, L=L, draw=draw, rel_mae=m, per=per))
                rows[-1]["block_start"] = str(df.index[b[0]].date()); rows[-2]["block_start"] = rows[-1]["block_start"]
        rows.append(dict(method="Static", L=0, draw=0, rel_mae=base[0], per=base[1], block_start=str(df.index[b[0]].date())))
        rows.append(dict(method="Oracle", L=0, draw=0, rel_mae=oracle[0], per=oracle[1], block_start=str(df.index[b[0]].date())))
        print(f"block {df.index[b[0]].date()}: static {base[0]:.3f}  oracle {oracle[0]:.3f}", flush=True)
    for r in rows:
        r.pop("block", None)
    json.dump(rows, open(os.path.join(a.out, "recal.json"), "w"), indent=1)
    # descriptive timeline (monthly)
    tl = []
    for mth, g in df.groupby(df.index.to_period("M")):
        p = {s: predict(static[s], g, s) for s in PAIRS}
        L = lab.loc[g.index].values
        tl.append(dict(month=str(mth), prevalence=float(np.nanmean(L)) if np.isfinite(L).any() else None,
                       rel_mae_static=rel_mae(g, p)[0] if g[list(PAIRS.values())].notna().any().all() else None,
                       calibration=bool(cal[df.index.get_indexer(g.index)].all())))
    json.dump(tl, open(os.path.join(a.out, "drift_timeline.json"), "w"), indent=1)
    d = pd.DataFrame(rows)
    print(d.groupby(["method", "L"]).rel_mae.agg(["mean", "std", "count"]).round(3))

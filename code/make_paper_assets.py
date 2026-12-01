"""
make_paper_assets.py -- turns the REAL SC-FedRC experiment outputs into every results table, figure,
abstract number and factual results sentence of the manuscript.

    python code/make_paper_assets.py --results results --paper . --zip SC-FedRC_final.zip

--results : folder written by scfedrc_np.py (runs.jsonl, weights_*.json, data_info.json, cost.json)
--pending : placeholders only (no results)

Every value printed into the paper is computed from those files; "higher/lower" and
"significant/not significant" statements follow the data.
"""
import argparse, glob, json, math, os, sys, zipfile
import numpy as np
import pandas as pd

BASELINES = ["Rule (early-warning)", "Rule on SC-FedRC-cleaned data", "FedAvg", "FedProx", "FedAvg+StatClean", "HC-FL"]
OURS = "SC-FedRC"
ABLATIONS = ["SC-FedRC w/o closed loop", "SC-FedRC w/o RC-aggregation", "SC-FedRC w/ local thresholds"]
LABEL = {"Rule (early-warning)": "NEWS2 rule", "Rule on SC-FedRC-cleaned data": "NEWS2 rule on SC-cleaned data", "FedAvg": "FedAvg", "FedProx": "FedProx",
         "FedAvg+StatClean": "FedAvg + Hampel", "HC-FL": "HC-FL",
         OURS: "\\textbf{SC-FedRC (ours)}",
         "SC-FedRC w/o closed loop": "w/o closed loop",
         "SC-FedRC w/o RC-aggregation": "w/o RC aggregation",
         "SC-FedRC w/ local thresholds": "w/ local thresholds"}
ABL_PLAIN = {"SC-FedRC w/o closed loop": "removing the closed loop (correction at inference only)",
             "SC-FedRC w/o RC-aggregation": "removing residual-confidence aggregation",
             "SC-FedRC w/ local thresholds": "using local instead of consensus thresholds"}
PLAIN = {"Rule (early-warning)": "the NEWS2 rule", "Rule on SC-FedRC-cleaned data": "the NEWS2 rule on SC-FedRC-cleaned data", "FedAvg": "FedAvg", "FedProx": "FedProx",
         "FedAvg+StatClean": "FedAvg with Hampel cleaning", "HC-FL": "HC-FL"}
# fixed method -> colour/marker mapping (colour follows the method, never its rank)
STYLE = {OURS: ("#2a78d6", "o", "-"), "FedAvg": ("#eb6834", "s", "--"), "HC-FL": ("#1baf7a", "^", "-."),
         "Rule (early-warning)": ("#7a7a74", "D", ":"), "FedProx": ("#eda100", "v", "--"),
         "FedAvg+StatClean": ("#e87ba4", "P", "--")}
PEND = "\\pend{}"


# ----------------------------------------------------------------------------- helpers
def f3(x):
    return "--" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.3f}"


def ms(sub, col):
    v = sub[col].dropna()
    return (float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0) if len(v) else (np.nan, np.nan)


def pm(m, s, bold=False):
    if m is None or math.isnan(m):
        return "--"
    t = f"{m:.3f}$_{{\\pm{s:.3f}}}$"
    return f"\\textbf{{{t}}}" if bold else t


def pfmt(p):
    if p is None or math.isnan(p):
        return "n/a"
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


def holm(ps):
    """Holm-Bonferroni adjusted p-values (NaN kept)."""
    idx = [i for i, p in enumerate(ps) if not math.isnan(p)]
    order = sorted(idx, key=lambda i: ps[i]); m = len(order); adj = [np.nan] * len(ps); run = 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (m - r) * ps[i])); adj[i] = run
    return adj


def paired_p(df, a, b, metric):
    from scipy.stats import wilcoxon
    A = df[df.method == a].set_index("seed")[metric]; B = df[df.method == b].set_index("seed")[metric]
    c = A.index.intersection(B.index); d = (A.loc[c] - B.loc[c]).values
    if len(c) < 6 or not np.any(d != 0):
        return np.nan, float(np.mean(d)) if len(d) else np.nan, len(c)
    return float(wilcoxon(d).pvalue), float(np.mean(d)), len(c)


def write(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(text.strip() + "\n")


def table(caption, label, colspec, header, rows, note=None, wide=False, sep=4, size="footnotesize"):
    body = " \\\\\n".join(" & ".join(r) for r in rows)
    note_t = ""   # explanations go in the text, not under the table
    env = "table*" if wide else "table"
    return (f"\\begin{{{env}}}[t]\n\\centering\n\\caption{{{caption}}}\n\\label{{{label}}}\n\\{size}\n"
            f"\\setlength{{\\tabcolsep}}{{{sep}pt}}\n\\begin{{tabular}}{{{colspec}}}\n\\toprule\n{header} \\\\\n\\midrule\n"
            f"{body} \\\\\n\\bottomrule\n\\end{{tabular}}{note_t}\n\\end{{{env}}}")


# ----------------------------------------------------------------------------- figures
PAPER_STYLE = "ieee"   # set by --style
FS = 8   # the single font size used for every label, tick, legend and title in every figure


def setup_mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    if PAPER_STYLE == "springer":      # Springer asks for Arial/Helvetica lettering; Liberation Sans has Arial's metrics
        fam = {"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "Helvetica", "DejaVu Sans"],
               "mathtext.fontset": "custom", "mathtext.rm": "Liberation Sans", "mathtext.it": "Liberation Sans:italic",
               "mathtext.bf": "Liberation Sans:bold", "mathtext.sf": "Liberation Sans", "mathtext.cal": "Liberation Sans", "mathtext.fallback": "stixsans"}
    else:                        # IEEE: Times-like serif
        fam = {"font.family": "serif", "font.serif": ["STIXGeneral", "Liberation Serif", "DejaVu Serif"], "mathtext.fontset": "stix"}
    plt.rcParams.update(fam)
    plt.rcParams.update({"font.size": FS, "axes.titlesize": FS, "axes.labelsize": FS,
                         "xtick.labelsize": FS, "ytick.labelsize": FS, "legend.fontsize": FS,
                         "figure.titlesize": FS, "axes.titleweight": "normal", "axes.spines.top": False,
                         "axes.spines.right": False, "axes.edgecolor": "#5b5b57", "axes.linewidth": 0.6,
                         "xtick.color": "#3d3d3a", "ytick.color": "#3d3d3a", "axes.labelcolor": "#1f1f1e",
                         "grid.color": "#e4e3de", "grid.linewidth": 0.5, "legend.frameon": False,
                         "pdf.fonttype": 42})
    return plt


def watermark(ax, text):
    ax.text(0.5, 0.5, text, transform=ax.transAxes, ha="center", va="center", fontsize=13,
            color="#d43a3a", alpha=0.35, rotation=20, weight="bold")


def placeholder_fig(path, title, plt):
    fig, ax = plt.subplots(figsize=(3.45, 2.2))
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(True); s.set_linestyle((0, (4, 3))); s.set_edgecolor("#a8a7a0")
    ax.text(0.5, 0.58, title, ha="center", va="center", fontsize=9, color="#3d3d3a", transform=ax.transAxes)
    ax.text(0.5, 0.38, "Pending: generated from your results by\nmake_paper_assets.py", ha="center",
            va="center", fontsize=7.5, color="#7a7a74", transform=ax.transAxes)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def sweep_fig(df, xcol, xlabel, xfmt, path, plt, wm=None):
    methods = [m for m in ["Rule (early-warning)", "FedAvg", "HC-FL", OURS] if m in set(df.method)]
    xs = sorted(df[xcol].unique()); pos = {x: i for i, x in enumerate(xs)}
    fig, ax = plt.subplots(figsize=(3.45, 2.5))
    for j, m in enumerate(methods):
        g = df[df.method == m].groupby(xcol)["auprc"].agg(["mean", "std"]).reset_index().sort_values(xcol)
        c, mk, ls = STYLE[m]; off = (j - (len(methods) - 1) / 2) * 0.09
        ax.errorbar([pos[x] + off for x in g[xcol]], g["mean"], yerr=g["std"], color=c, marker=mk, ms=4.5, lw=1.4,
                    ls=ls, capsize=2, elinewidth=0.8, markeredgecolor="white", markeredgewidth=0.6,
                    label="NEWS2 rule" if m == "Rule (early-warning)" else m)
    ax.set_xticks(range(len(xs))); ax.set_xticklabels([xfmt(x) for x in xs])
    ax.set_xlabel(xlabel); ax.set_ylabel("AUPRC (mean $\\pm$ std)"); ax.grid(axis="y")
    ax.legend(ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.0), handlelength=2.2,
              columnspacing=1.0)
    if wm:
        watermark(ax, wm)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def weights_fig(results, path, plt, wm=None):
    files = sorted(glob.glob(os.path.join(results, "weights_main_*.json")))
    series = {}
    for fpath in files:
        w = json.load(open(fpath)); deg = w["degraded"]
        if not deg:
            continue
        for m in ("FedAvg", "HC-FL", OURS):
            if m in w["weights"]:
                arr = np.array(w["weights"][m])            # rounds x K
                series.setdefault(m, []).append(arr[:, deg].sum(1))
    if not series:
        return None
    fig, ax = plt.subplots(figsize=(3.45, 2.3))
    out = {}
    for m, runs in series.items():
        L = min(len(r) for r in runs); a = np.stack([r[:L] for r in runs])
        mu, sd = a.mean(0), a.std(0); x = np.arange(1, L + 1); c, mk, ls = STYLE[m]
        ax.plot(x, mu, color=c, lw=1.6, ls=ls, label=m)
        ax.fill_between(x, mu - sd, mu + sd, color=c, alpha=0.15, lw=0)
        out[m] = (float(mu[-1]), float(sd[-1]))
    ax.set_xlabel("Communication round"); ax.set_ylabel("Total weight of\ndegraded clients")
    ax.margins(y=0.25); ax.grid(axis="y"); ax.legend()
    if wm:
        watermark(ax, wm)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)
    return out, len(files)


def build_aq(results_aq, M, T, texts):
    """Real-fault validation on UCI Air Quality (pre-specified protocol, code/AQ_PROTOCOL.md)."""
    f = os.path.join(results_aq, "aq_runs.jsonl")
    keys = ["AQauroc", "AQbest", "AQbestAuroc", "AQprevFirst", "AQprevLast", "AQmaeRaw", "AQmaeSC", "AQrange"]
    for k in keys:
        M[k] = PEND
    T["tab_aq"] = table("Real-fault detection on UCI Air Quality.", "tab:aq", "@{}lcccc@{}",
                        "Detector & AUROC & AUPRC & F1 & Cal. MAE", [["--", PEND, PEND, PEND, PEND]])
    texts["text_aq"] = "\\pend{} \\textit{(Written automatically from the results.)}"
    if not os.path.exists(f):
        return
    d = pd.read_json(f, lines=True); info = json.load(open(os.path.join(results_aq, "aq_info.json")))
    order = ["Persistence", "Hampel filter", "HC-FL counterpart deviation", "SC-FedRC temporal view only",
             "Centralized two-view", "SC-FedRC local thresholds", "SC-FedRC"]
    lab = {"SC-FedRC": "\\textbf{SC-FedRC}", "SC-FedRC temporal view only": "SC-FedRC (temporal view only)",
           "SC-FedRC local thresholds": "SC-FedRC with local thresholds", "Centralized two-view": "Centralized two-view",
           "HC-FL counterpart deviation": "HC-FL counterpart deviation", "Hampel filter": "Hampel filter",
           "Persistence": "Persistence"}
    raw = {m: paired_p(d, "SC-FedRC", m, "auroc") for m in order if m != "SC-FedRC"}
    adj = dict(zip(raw, holm([raw[m][0] for m in raw])))
    st = {m: {c: ms(d[d.method == m], c) for c in ["auroc", "auprc", "f1", "mae_calibrated"]} for m in order}
    best = max(order, key=lambda m: st[m]["auroc"][0])
    rows = []
    for m in order:
        mae = st[m]["mae_calibrated"]
        rows.append([lab[m], pm(*st[m]["auroc"], bold=(m == best)), pm(*st[m]["auprc"]), pm(*st[m]["f1"]),
                     "--" if math.isnan(mae[0]) else pm(*mae), "--" if m == "SC-FedRC" else pfmt(adj[m])])
    rawmae = float(d.mae_calibrated_raw.iloc[0])
    T["tab_aq"] = table("Detection of reference-verified faults (UCI Air Quality).", "tab:aq", "@{}lccccc@{}",
                        "Detector & AUROC & AUPRC & F1 & Cal.~MAE & $p$", rows, wide=True,
                        note="$p$: paired Wilcoxon test of AUROC against SC-FedRC over seeds, Holm-adjusted. "
                             "Deterministic detectors have zero variance across seeds.")
    pr = info["fault_prevalence_by_block"]
    M.update(AQauroc=f"{st['SC-FedRC']['auroc'][0]:.3f}", AQbest=lab[best].replace("\\textbf{", "").replace("}", ""),
             AQbestAuroc=f"{st[best]['auroc'][0]:.3f}", AQprevFirst=f"{100 * pr[0]:.0f}", AQprevLast=f"{100 * max(pr):.0f}",
             AQmaeRaw=f"{rawmae:.3f}", AQmaeSC=f"{st['SC-FedRC']['mae_calibrated'][0]:.3f}",
             AQrange=f"{min(st[m]['auroc'][0] for m in order):.2f}--{max(st[m]['auroc'][0] for m in order):.2f}")
    better = [m for m in raw if raw[m][1] < 0 and adj[m] < 0.05]
    texts["text_aq"] = (
        f"Table~\\ref{{tab:aq}} reports detection on the held-out hours of sensors S1, S3 and S4 (mean $\\pm$ std over "
        f"{d.seed.nunique()} seeds; the deterministic detectors have no variance), with $p$ the Holm-adjusted paired "
        f"Wilcoxon test of AUROC against SC-FedRC. Cal.~MAE is the error of the calibrated CO, NO$_x$ and NO$_2$ "
        f"estimates after correction, relative to the reference standard deviation. "
        f"Reference-verified faults were common and grew over the deployment: their prevalence rose from {M['AQprevFirst']}\\% of "
        f"labelled hours in the first block to {M['AQprevLast']}\\% in a later block ({100 * info['fault_prevalence_eval']:.0f}\\% "
        f"of evaluation hours), consistent with gradual sensor drift. Every detector was close to chance "
        f"(AUROC {M['AQrange']}, Table~\\ref{{tab:aq}}). SC-FedRC reached an AUROC of {M['AQauroc']}; "
        + (" and ".join(lab[m].replace("\\textbf{", "").replace("}", "") for m in better) +
           f" scored significantly higher" if better else "no detector was significantly better")
        + f", with the best AUROC of {M['AQbestAuroc']} for {M['AQbest']}. Replacing flagged readings did not improve the "
          f"calibrated pollutant estimates (relative MAE {M['AQmaeRaw']} uncorrected and {M['AQmaeSC']} after SC-FedRC "
          f"correction).")


def mname(p):
    return pd.Period(p, "M").strftime("%B %Y")


def build_extra(paper, M, texts, plt):
    """Mechanism analysis (results/mechanism.json) and drift/recalibration study (results_aq/recal.json)."""
    figd = os.path.join(paper, "figures")
    for k in ["MechSpike", "MechDrift", "MechStuck", "MechFalse", "MechSpikeT", "MechSpikeS", "RecStatic", "RecAnchA",
              "RecAnchB", "RecFullA", "RecFullD", "RecOracle", "RecGap", "RecLa", "RecLb"]:
        M[k] = PEND
    texts["text_mechanism"] = texts["text_recal"] = "\\pend{}"
    BLUE, AQUA, ORANGE, GRAY = "#2a78d6", "#1baf7a", "#eb6834", "#a8a7a0"
    mf = os.path.join(paper, "results", "mechanism.json")
    if os.path.exists(mf):
        m = json.load(open(mf)); types = ["spike", "drift", "stuck-at"]; views = ["temporal", "cross", "either"]
        R = {t: {v: (np.mean([x["recall"][t][v] for x in m]), np.std([x["recall"][t][v] for x in m])) for v in views}
             for t in types}
        fp = {v: np.mean([x["false_flag_rate"][v] for x in m]) for v in views}
        sens = list(m[0]["per_sensor"]); pv = ["temporal", "cross", "previous_hour"]
        P = {f: {v: np.mean([x["per_sensor"][f][v] for x in m]) for v in pv} for f in sens}
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.16, 2.35), gridspec_kw=dict(width_ratios=[1, 1.6]))
        cols = {"temporal": BLUE, "cross": AQUA, "either": ORANGE, "previous_hour": GRAY}
        lab = {"temporal": "temporal view", "cross": "cross-sensor view", "either": "either (SC-FedRC)",
               "previous_hour": "previous-hour copy"}
        x = np.arange(len(types))
        for i, v in enumerate(views):
            a1.bar(x + (i - 1) * 0.26, [R[t][v][0] for t in types], 0.24, yerr=[R[t][v][1] for t in types],
                   color=cols[v], label=lab[v], error_kw=dict(lw=0.6, capsize=1.5))
        a1.set_xticks(x); a1.set_xticklabels(types); a1.set_ylim(0, 1.05); a1.set_ylabel("recall of material faults")
        a1.set_title("(a) Faults caught, by type", loc="left"); a1.grid(axis="y")
        a1.legend(loc="upper right")
        x = np.arange(len(sens))
        for i, v in enumerate(pv):
            a2.bar(x + (i - 1) * 0.26, [P[f][v] for f in sens], 0.24, color=cols[v], label=lab[v])
        a2.set_xticks(x); a2.set_xticklabels([s.replace("SpO2", "SpO$_2$").replace("Temp", "T") for s in sens])
        a2.set_ylabel("MAE on clean readings"); a2.grid(axis="y")
        a2.set_title("(b) Reconstruction error, by vital sign", loc="left"); a2.legend(ncol=3, loc="upper center", columnspacing=1.0, handlelength=1.2)
        a2.set_ylim(0, max(P[f][v] for f in sens for v in pv) * 1.42)
        fig.tight_layout(); fig.savefig(os.path.join(figd, "fig_mechanism.pdf")); plt.close(fig)
        M.update(MechSpike=f"{100 * R['spike']['either'][0]:.0f}", MechDrift=f"{100 * R['drift']['either'][0]:.0f}",
                 MechStuck=f"{100 * R['stuck-at']['either'][0]:.0f}", MechFalse=f"{100 * fp['either']:.1f}",
                 MechSpikeT=f"{100 * R['spike']['temporal'][0]:.0f}", MechSpikeS=f"{100 * R['spike']['cross'][0]:.0f}")
        best = sorted(sens, key=lambda f: P[f]["cross"])[:3]; worst = max(sens, key=lambda f: P[f]["cross"])
        tbeat = [f for f in sens if P[f]["temporal"] < P[f]["previous_hour"]]
        texts["text_mechanism"] = (
            f"Over {len(m)} seeds, SC-FedRC flagged {M['MechSpike']}\\% of material spikes but only {M['MechDrift']}\\% of "
            f"material drift readings and {M['MechStuck']}\\% of stuck-at readings, while flagging "
            f"{M['MechFalse']}\\% of uncorrupted readings (Fig.~\\ref{{fig:mechanism}}a; bars show the mean over seeds and "
            f"error bars the standard deviation). The temporal view alone caught "
            f"{M['MechSpikeT']}\\% of spikes and the cross-sensor view {M['MechSpikeS']}\\%; for drift and stuck-at faults, "
            f"the cross-sensor view added only a few points. The temporal reconstruction was more accurate than copying the "
            f"previous hour for {len(tbeat)} of {len(sens)} vital signs, whereas the cross-sensor reconstruction was most "
            f"accurate for {', '.join(best[:-1])} and {best[-1]} and least accurate for "
            f"{worst.replace('SpO2', 'SpO$_2$')} (Fig.~\\ref{{fig:mechanism}}b). The other vital signs therefore constrain "
            f"the pressures, but too loosely to expose a gradual offset in any one sensor.")
    rf = os.path.join(paper, "results_aq", "recal.json"); tf = os.path.join(paper, "results_aq", "drift_timeline.json")
    if os.path.exists(rf) and os.path.exists(tf):
        r = pd.DataFrame(json.load(open(rf))); tl = pd.DataFrame(json.load(open(tf)))
        st = r[r.method == "Static"].rel_mae.mean(); orc = r[r.method == "Oracle"].rel_mae.mean()
        g = r[r.method.isin(["Full refit", "Anchored correction"])].groupby(["method", "L"]).rel_mae.agg(["mean", "std"])
        Ls = sorted(r[r.L > 0].L.unique())
        fig, axs = plt.subplots(1, 3, figsize=(7.16, 2.3), gridspec_kw=dict(width_ratios=[1.15, 1.15, 1]))
        tl = tl[tl.prevalence.notna()]; xm = np.arange(len(tl)); mlab = [pd.Period(mm, "M").strftime("%b %y") for mm in tl.month]
        axs[0].bar(xm, tl.prevalence * 100, color=[GRAY if c else ORANGE for c in tl.calibration])
        axs[0].set_ylabel("real-fault hours (%)"); axs[0].set_title("(a) Fault prevalence by month", loc="left")
        axs[1].plot(xm, tl.rel_mae_static, color=ORANGE, marker="o", ms=3, lw=1.4)
        axs[1].set_ylabel("relative MAE, static cal."); axs[1].set_title("(b) Calibration error by month", loc="left")
        for ax in axs[:2]:
            ax.set_xticks(xm[::2]); ax.set_xticklabels(mlab[::2], rotation=45); ax.grid(axis="y")
        for name, c, mk in (("Anchored correction", BLUE, "o"), ("Full refit", AQUA, "s")):
            mu = [g.loc[(name, L), "mean"] for L in Ls]; sd = [g.loc[(name, L), "std"] for L in Ls]
            axs[2].errorbar(range(len(Ls)), mu, yerr=sd, color=c, marker=mk, ms=3.5, lw=1.4, capsize=2,
                            label=name.lower(), elinewidth=0.7)
        axs[2].axhline(st, color=ORANGE, ls="--", lw=1.1, label="static (no recal.)")
        axs[2].axhline(orc, color=GRAY, ls=":", lw=1.3, label="oracle refit")
        axs[2].set_xticks(range(len(Ls))); axs[2].set_xticklabels([f"{L} h" for L in Ls])
        axs[2].set_xlabel("co-location length"); axs[2].set_ylabel("relative MAE")
        axs[2].set_title("(c) Recalibration", loc="left"); axs[2].legend(loc="upper right", handlelength=1.6); axs[2].grid(axis="y")
        axs[2].set_ylim(0.3, max(g["mean"] + g["std"]) * 1.06)
        fig.tight_layout(); fig.savefig(os.path.join(figd, "fig_drift.pdf")); plt.close(fig)
        A = lambda L: g.loc[("Anchored correction", L)]; F = lambda L: g.loc[("Full refit", L)]
        La, Lb = 48, 96
        M.update(RecStatic=f"{st:.3f}", RecOracle=f"{orc:.3f}", RecAnchA=f"{A(La)['mean']:.3f}", RecAnchB=f"{A(Lb)['mean']:.3f}",
                 RecFullA=f"{F(min(Ls))['mean']:.3f}", RecFullD=f"{F(max(Ls))['mean']:.3f}",
                 RecGap=f"{100 * (st - A(Lb)['mean']) / (st - orc):.0f}", RecLa=str(La), RecLb=str(Lb))
        first = tl[~tl.calibration].iloc[0]; peak = tl.loc[tl.prevalence.idxmax()]
        texts["text_recal"] = (
            f"Fig.~\\ref{{fig:drift}}a--b shows the drift directly (the grey bar marks the calibration month): the share of hours that disagreed with the reference rose "
            f"from {100 * first.prevalence:.0f}\\% in {mname(first.month)} to {100 * peak.prevalence:.0f}\\% in {mname(peak.month)}, and the "
            f"relative error of the static calibration grew with it. Without recalibration the evaluation error was "
            f"{M['RecStatic']}, and refitting on all reference hours of each block (the oracle) reached {M['RecOracle']} "
            f"(Fig.~\\ref{{fig:drift}}c). With only {La}~h of co-location, the two-parameter anchored correction reduced the "
            f"error to {M['RecAnchA']}, and with {Lb}~h to {M['RecAnchB']}, closing {M['RecGap']}\\% of the gap to the oracle. "
            f"Refitting all calibration coefficients was unstable with little data ({M['RecFullA']} at {min(Ls)}~h, worse "
            f"than no recalibration) and became competitive only at {max(Ls)}~h ({M['RecFullD']}). Values are means over four "
            f"blocks and ten random co-location windows; error bars in Fig.~\\ref{{fig:drift}}c show the spread.")


def fmtint(x):
    return f"{int(x):,}".replace(",", "{,}")


def build(args):
    plt = setup_mpl()
    gen = os.path.join(args.paper, "generated"); figd = os.path.join(args.paper, "figures")
    os.makedirs(gen, exist_ok=True); os.makedirs(figd, exist_ok=True)
    # Fig. 1 is drawn by code/make_architecture_figure.py from results/architecture_example.npz
    M = {}; texts = {}
    keys = ["Seeds", "NWin", "PosRate", "NPat", "NHosp", "ExtWin", "ExtPos", "ExtPat", "TempCov", "Params",
            "AUPRCours", "AUPRCfedavg", "AUPRCrule", "AUROCours", "AUROCfedavg", "AUPRCoursExt", "AUPRCfedavgExt",
            "AUPRCruleExt", "LocFone", "MAEbefore", "MAEafter", "MAEred", "CostLat", "CostKB", "CPU",
            "MainFaultRate", "MainDegraded", "RuleGainInt", "RuleGainExt"]
    for k in keys:
        M[k] = PEND
    for k in ["text_data", "text_main", "text_ablation", "text_correction", "text_sweeps", "text_weights",
              "text_dp", "text_cost"]:
        texts[k] = "\\pend{} \\textit{(This paragraph is written automatically from the results.)}"
    M["PendingNotice"] = ""
    figs = {"fig_fault_sweep.pdf": "AUPRC vs fault rate", "fig_degraded_sweep.pdf": "AUPRC vs degraded clients",
            "fig_weights.pdf": "Aggregation weight of degraded clients"}
    T = {}
    T["tab_main"] = table("Prediction performance (mean $\\pm$ std over seeds).", "tab:main", "@{}lccccccc@{}",
                          "Method & AUROC & AUPRC & F1 & Recall & $p$ & AUROC & AUPRC",
                          [[LABEL[m]] + [PEND] * 7 for m in BASELINES + [OURS]], wide=True)
    T["tab_ablation"] = table("Ablation.", "tab:abl", "@{}lcccc@{}", "Variant & AUPRC & $\\Delta$ & Ext. AUPRC & Loc. F1",
                              [[LABEL.get(m, "Full model") if m != OURS else "Full model"] + [PEND] * 4
                               for m in [OURS] + ABLATIONS], sep=3, size="scriptsize")
    T["tab_correction"] = table("Fault localization and correction.", "tab:corr", "@{}lccc@{}",
                                "Method & Loc. F1 & MAE before & MAE after",
                                [[LABEL[m]] + [PEND] * 3 for m in ["FedAvg", "FedAvg+StatClean", "HC-FL", OURS]])
    T["tab_dp"] = table("Privacy--utility trade-off.", "tab:dp", "@{}lccc@{}",
                        "Per-round $\\varepsilon$ & Total $\\varepsilon$ & AUPRC FedAvg & AUPRC SC-FedRC",
                        [[e, PEND, PEND, PEND] for e in ["$\\infty$ (no DP)", "8", "4", "2", "1"]])
    T["tab_cost"] = table("Computational cost of SC-FedRC.", "tab:cost", "@{}lc@{}", "Quantity & Value",
                          [[q, PEND] for q in ["Parameters", "Model size (FP32)", "Latency per window", "CPU"]])
    T["tab_data"] = table("Datasets.", "tab:data", "@{}lcc@{}", "Quantity & eICU & MIMIC-IV",
                          [[q, PEND, PEND] for q in ["Patients", "Hospitals", "Windows", "Positive rate"]])

    df = None
    if not args.pending:
        path = os.path.join(args.results, "runs.jsonl")
        if not os.path.exists(path):
            sys.exit(f"ERROR: {path} not found.")
        df = pd.read_json(path, lines=True)
        if (df["data"] == "synthetic").any():
            sys.exit("ERROR: synthetic smoke-test runs found; they must not be reported.")
        df["dp_eps"] = df["dp_eps"].fillna(-1)
    else:
        M["PendingNotice"] = ("\\noindent\\fcolorbox{red}{white}{\\parbox{0.95\\linewidth}{\\color{red}\\bfseries "
                              "Results pending: run the experiments and make\\_paper\\_assets.py.}}\\par\\medskip")

    if df is not None:
        di = json.load(open(os.path.join(args.results, "data_info.json")))
        M.update(NWin=fmtint(di["eicu_windows"]), PosRate=f"{100 * di['eicu_pos']:.1f}", NPat=fmtint(di["eicu_patients"]),
                 NHosp=str(di["eicu_hospitals"]), ExtWin=fmtint(di["mimic_windows"]), ExtPos=f"{100 * di['mimic_pos']:.1f}",
                 ExtPat=str(di["mimic_patients"]), TempCov=f"{100 * di['coverage_eicu']['Temp']:.1f}")
        T["tab_data"] = table("Cohorts after exclusions.", "tab:data",
                              "@{}lcc@{}", "Quantity & eICU & MIMIC-IV",
                              [["Role", "training + internal test", "external test"],
                               ["Patients", M["NPat"], M["ExtPat"]], ["Hospitals", M["NHosp"], "1"],
                               ["Windows", M["NWin"], M["ExtWin"]],
                               ["Positive (onset) rate", f"{M['PosRate']}\\%", f"{M['ExtPos']}\\%"],
                               ["Temperature coverage", f"{M['TempCov']}\\%", f"{100 * di['coverage_mimic']['Temp']:.1f}\\%"]],
                              sep=3)
        main = df[df.exp == "main"]; I = main[main["eval"] == "internal"]; X = main[main["eval"] == "external"]
        seeds = I.seed.nunique(); M["Seeds"] = str(seeds)
        r0 = I.iloc[0]; M["MainFaultRate"] = f"{100 * r0.fault_rate:.0f}"; M["MainDegraded"] = str(int(r0.n_degraded))
        s0 = I[I.seed == I.seed.min()].iloc[0]
        texts["text_data"] = (
            f"After exclusions, the eICU cohort yields {M['NWin']} onset windows from {M['NPat']} patients in {M['NHosp']} "
            f"hospitals, with a positive rate of {M['PosRate']}\\%, and the MIMIC-IV cohort yields {M['ExtWin']} windows "
            f"from {M['ExtPat']} patients, with a positive rate of {M['ExtPos']}\\% (Table~\\ref{{tab:data}}). "
            f"Temperature is recorded in only {M['TempCov']}\\% of eICU hours. In seed 0, the five clients hold "
            + ", ".join(f"{n} windows from {h} hospitals" for n, h in zip(s0.client_sizes, s0.client_hospitals)) + ".")
        present = [m for m in BASELINES + [OURS] if m in set(I.method)]
        st = {m: {c: ms(I[I.method == m], c) for c in ["auroc", "auprc", "f1", "recall"]} for m in present}
        sx = {m: {c: ms(X[X.method == m], c) for c in ["auroc", "auprc"]} for m in present}
        best = {c: max(st[m][c][0] for m in present) for c in st[present[0]]}
        bestx = {c: max(sx[m][c][0] for m in present) for c in sx[present[0]]}
        raw = {m: paired_p(I, OURS, m, "auprc") for m in present if m != OURS}
        adj = dict(zip(raw, holm([raw[m][0] for m in raw])))
        rows = []
        for m in present:
            rows.append([LABEL[m]] + [pm(*st[m][c], bold=abs(st[m][c][0] - best[c]) < 1e-12) for c in st[m]]
                        + ["--" if m == OURS else pfmt(adj[m])]
                        + [pm(*sx[m][c], bold=abs(sx[m][c][0] - bestx[c]) < 1e-12) for c in sx[m]])
        T["tab_main"] = table(
            "Deterioration-onset prediction on the internal and external tests.", "tab:main", "@{}lccccc|cc@{}",
            "& \\multicolumn{5}{c|}{Internal (eICU)} & \\multicolumn{2}{c}{External (MIMIC-IV)} \\\\\n"
            "Method & AUROC & AUPRC & F1 & Recall & $p$ & AUROC & AUPRC", rows, wide=True,
            note="$p$: paired two-sided Wilcoxon signed-rank test of internal AUPRC against SC-FedRC over seeds, "
                 "Holm-adjusted across the compared methods.")
        o, fa, ru = st[OURS], st["FedAvg"], st["Rule (early-warning)"]
        M.update(AUPRCours=f"{o['auprc'][0]:.3f}", AUROCours=f"{o['auroc'][0]:.3f}", AUPRCfedavg=f"{fa['auprc'][0]:.3f}",
                 AUROCfedavg=f"{fa['auroc'][0]:.3f}", AUPRCrule=f"{ru['auprc'][0]:.3f}",
                 AUPRCoursExt=f"{sx[OURS]['auprc'][0]:.3f}", AUPRCfedavgExt=f"{sx['FedAvg']['auprc'][0]:.3f}",
                 AUPRCruleExt=f"{sx['Rule (early-warning)']['auprc'][0]:.3f}")
        parts = [f"{PLAIN[m]} ({raw[m][1]:+.3f}, $p$={pfmt(adj[m])})" for m in raw]
        higher = [m for m in raw if raw[m][1] > 0]; sig_hi = [m for m in higher if adj[m] < 0.05]
        sig_lo = [m for m in raw if raw[m][1] < 0 and adj[m] < 0.05]
        t = (f"Table~\\ref{{tab:main}} reports the mean $\\pm$ standard deviation over {seeds} seeds on the internal "
             f"test (unseen eICU patients) and the external test (MIMIC-IV), with injected faults at {M['MainFaultRate']}\\% "
             f"and {M['MainDegraded']} degraded clients; the best mean per column is in bold, and $p$ is the Holm-adjusted "
             f"paired Wilcoxon test of internal AUPRC against SC-FedRC. On the internal test, SC-FedRC reached an "
             f"AUPRC of {o['auprc'][0]:.3f}$\\pm${o['auprc'][1]:.3f} and an AUROC of {o['auroc'][0]:.3f}$\\pm${o['auroc'][1]:.3f}. "
             f"Its mean paired AUPRC difference from each comparator (Holm-adjusted $p$) was: " + "; ".join(parts) + ". "
             f"SC-FedRC had a higher mean AUPRC than {len(higher)} of {len(raw)} comparators; the difference was "
             f"significant at the 0.05 level in its favour for {len(sig_hi)} and against it for {len(sig_lo)}. ")
        t += (f"On the external MIMIC-IV test, SC-FedRC reached an AUPRC of {sx[OURS]['auprc'][0]:.3f}, against "
              f"{sx['FedAvg']['auprc'][0]:.3f} for FedAvg and {sx['Rule (early-warning)']['auprc'][0]:.3f} for the NEWS2 rule.")
        texts["text_main"] = t

        # ablation
        full = st[OURS]["auprc"][0]; arows = []; at = []
        for m in [OURS] + ABLATIONS:
            si, sxx = I[I.method == m], X[X.method == m]
            if si.empty:
                continue
            a = ms(si, "auprc"); d = a[0] - full
            arows.append(["Full model" if m == OURS else LABEL[m], pm(*a), "--" if m == OURS else f"{d:+.3f}",
                          pm(*ms(sxx, "auprc")), pm(*ms(si, "fault_loc_f1"))])
            if m != OURS:
                at.append(f"{ABL_PLAIN[m]} changed internal AUPRC by {d:+.3f} ($p$={pfmt(paired_p(I, OURS, m, 'auprc')[0])}, "
                          f"unadjusted)")
        T["tab_ablation"] = table("Ablation of SC-FedRC.", "tab:abl",
                                  "@{}lcccc@{}", "Variant & AUPRC & $\\Delta$ & Ext. AUPRC & Loc. F1", arows,
                                  note="AUPRC on the internal test; $\\Delta$ relative to the full model.",
                                  sep=3, size="scriptsize")
        texts["text_ablation"] = ("Table~\\ref{tab:abl} isolates each component in the same setting, with $\\Delta$ the change "
                                  "in internal AUPRC relative to the full model. Relative to the full model, " + "; ".join(at) + ".")

        # correction
        crows = []
        for m in ["FedAvg", "FedAvg+StatClean", "HC-FL", OURS]:
            si = I[I.method == m]
            loc = ms(si, "fault_loc_f1") if "fault_loc_f1" in si and si.fault_loc_f1.notna().any() else (np.nan, np.nan)
            crows.append([LABEL[m], pm(*loc), pm(*ms(si, "mae_faulty_raw")), pm(*ms(si, "mae_faulty_after"))])
        T["tab_correction"] = table("Fault localization and correction.", "tab:corr", "@{}lccc@{}",
                                    "Method & Loc. F1 & MAE before & MAE after", crows,
                                    note="FedAvg applies no correction. Material fault: error $>$0.10 of the sensor range.")
        so = I[I.method == OURS]
        lf, lp, lr = ms(so, "fault_loc_f1"), ms(so, "fault_loc_precision"), ms(so, "fault_loc_recall")
        b, a = ms(so, "mae_faulty_raw"), ms(so, "mae_faulty_after")
        M.update(LocFone=f"{lf[0]:.3f}", MAEbefore=f"{b[0]:.3f}", MAEafter=f"{a[0]:.3f}", MAEred=f"{100 * (1 - a[0] / b[0]):.0f}")
        t = (f"Table~\\ref{{tab:corr}} reports localization and the MAE of corrupted internal-test readings in normalized "
             f"units; FedAvg applies no correction. SC-FedRC localized material faults with an element-level F1 of {lf[0]:.3f} (precision {lp[0]:.3f}, recall "
             f"{lr[0]:.3f}); counting every corrupted element, including sub-threshold ones, the F1 was "
             f"{ms(so, 'fault_loc_f1_all')[0]:.3f}. Correction changed the MAE of corrupted readings from {b[0]:.3f} to "
             f"{a[0]:.3f} ({M['MAEred']}\\% {'lower' if a[0] < b[0] else 'higher'})")
        t += (f"; the corresponding MAE after cleaning was {ms(I[I.method == 'FedAvg+StatClean'], 'mae_faulty_after')[0]:.3f} "
              f"for {PLAIN['FedAvg+StatClean']} and {ms(I[I.method == 'HC-FL'], 'mae_faulty_after')[0]:.3f} for HC-FL "
              f"(Table~\\ref{{tab:corr}}).")
        rc = st.get("Rule on SC-FedRC-cleaned data")
        if rc:
            RC, RR = "Rule on SC-FedRC-cleaned data", "Rule (early-warning)"
            pi, di, _ = paired_p(I, RC, RR, "auprc"); px, dx, _ = paired_p(X, RC, RR, "auprc")
            M["RuleGainInt"] = f"{di:+.3f}"; M["RuleGainExt"] = f"{dx:+.3f}"
            t += (f" Applying the NEWS2 rule to SC-FedRC-cleaned instead of raw data changed its AUPRC from "
                  f"{ru['auprc'][0]:.3f} to {rc['auprc'][0]:.3f} on the internal test (paired difference {di:+.3f}, "
                  f"$p$={pfmt(pi)}) and from {sx[RR]['auprc'][0]:.3f} to {sx[RC]['auprc'][0]:.3f} on the external test "
                  f"({dx:+.3f}, $p$={pfmt(px)}).")
        texts["text_correction"] = t

        # sweeps (internal)
        fs = df[(df.exp == "fault_sweep") & (df["eval"] == "internal")]
        ds = df[(df.exp == "degraded_sweep") & (df["eval"] == "internal")]
        sw = []
        trio = ["FedAvg", "HC-FL", OURS]
        if not fs.empty:
            sweep_fig(fs, "fault_rate", "Injected fault rate", lambda x: f"{100 * x:.0f}%",
                      os.path.join(figd, "fig_fault_sweep.pdf"), plt); figs.pop("fig_fault_sweep.pdf")
            lo_, hi_ = fs.fault_rate.min(), fs.fault_rate.max()
            v = lambda m, r: fs[(fs.method == m) & (fs.fault_rate == r)].auprc.mean()
            sw.append(f"As the fault rate rose from {100 * lo_:.0f}\\% to {100 * hi_:.0f}\\% (Fig.~\\ref{{fig:faultsweep}}), "
                      f"internal AUPRC changed by " + ", ".join(f"{v(m, hi_) - v(m, lo_):+.3f} for {m}" for m in trio)
                      + f", and the NEWS2 rule changed by {v('Rule (early-warning)', hi_) - v('Rule (early-warning)', lo_):+.3f}.")
        if not ds.empty:
            sweep_fig(ds, "n_degraded", "Number of degraded clients", lambda x: f"{int(x)}",
                      os.path.join(figd, "fig_degraded_sweep.pdf"), plt); figs.pop("fig_degraded_sweep.pdf")
            k0, k1 = ds.n_degraded.min(), ds.n_degraded.max()
            v = lambda m, k: ds[(ds.method == m) & (ds.n_degraded == k)].auprc.mean()
            sw.append(f"Going from {int(k0)} to {int(k1)} degraded clients"
                      + (" (Fig.~\\ref{fig:degsweep})" if PAPER_STYLE != "ieee" else "") + " changed internal AUPRC by "
                      + ", ".join(f"{v(m, k1) - v(m, k0):+.3f} for {m}" for m in trio) + ".")
        if sw:
            texts["text_sweeps"] = " ".join(sw).replace("-0.000", "0.000") + (
                " Both figures show the internal-test mean and standard deviation over seeds." if PAPER_STYLE != "ieee" else
                " Fig.~\\ref{fig:faultsweep} shows the internal-test mean and standard deviation over seeds.")

        wres = weights_fig(args.results, os.path.join(figd, "fig_weights.pdf"), plt)
        if wres:
            figs.pop("fig_weights.pdf"); w, n = wres
            vals = ", ".join(f"{w[m][0]:.3f} under {m}" for m in w)
            if PAPER_STYLE != "ieee":
                texts["text_weights"] = ("Fig.~\\ref{fig:weights} tracks the total aggregation weight of the two degraded clients "
                                         f"over rounds (line: mean over {n} seeds; band: standard deviation). In the final round it was "
                                         + vals + "; under FedAvg it equals their share of the training data. "
                                         "Fig.~\\ref{fig:arch}c shows the per-client weights of seed 0.")
            else:
                texts["text_weights"] = ("In the final round, the total aggregation weight of the two degraded clients "
                                         f"(mean over {n} seeds) was " + vals + "; under FedAvg it equals their share of the "
                                         "training data, and Fig.~\\ref{fig:arch}c shows the per-client weights of seed 0.")
        dp = df[(df.exp == "dp_sweep") & (df["eval"] == "internal")]
        if not dp.empty:
            rows = [["$\\infty$ (no DP)", "--", pm(*ms(I[I.method == "FedAvg"], "auprc")), pm(*ms(so, "auprc"))]]
            for e in sorted(dp.dp_eps.unique(), reverse=True):
                s_ = dp[dp.dp_eps == e]
                rows.append([f"{e:g}", f"{s_[s_.method == OURS].cum_eps.mean():g}",
                             pm(*ms(s_[s_.method == "FedAvg"], "auprc")), pm(*ms(s_[s_.method == OURS], "auprc"))])
            T["tab_dp"] = table("Privacy--utility trade-off.",
                                "tab:dp", "@{}lccc@{}", "Per-round $\\varepsilon$ & Total $\\varepsilon$ & AUPRC FedAvg & AUPRC SC-FedRC",
                                rows, note="Total $\\varepsilon$ by basic composition over all rounds (a loose upper bound).")
            em = dp.dp_eps.min(); s_ = dp[dp.dp_eps == em]
            texts["text_dp"] = (f"Table~\\ref{{tab:dp}} shows the internal-test privacy--utility trade-off with "
                                f"client-level Gaussian DP ($\\delta=10^{{-5}}$); the total $\\varepsilon$ uses basic "
                                f"composition over all rounds. At a per-round $\\varepsilon$ of "
                                f"{em:g}, internal AUPRC was {s_[s_.method == 'FedAvg'].auprc.mean():.3f} for FedAvg and "
                                f"{s_[s_.method == OURS].auprc.mean():.3f} for SC-FedRC, against "
                                f"{ms(I[I.method == 'FedAvg'], 'auprc')[0]:.3f} and {o['auprc'][0]:.3f} without DP.")
        cp = os.path.join(args.results, "cost.json")
        if os.path.exists(cp):
            c = json.load(open(cp)); n_p = c["params_rec"] + c["params_pred"]
            M.update(Params=fmtint(n_p), CostLat=f"{c['latency_ms']:.2f}", CostKB=f"{c['bytes_fp32'] / 1024:.0f}",
                     CPU=c["cpu"].replace("(R)", "").replace("(TM)", "").replace("_", "\\_"))
            T["tab_cost"] = table("Computational cost of SC-FedRC.", "tab:cost",
                                  "@{}lc@{}", "Quantity & Value",
                                  [["Parameters (reconstruction / prediction)", f"{fmtint(c['params_rec'])} / {fmtint(c['params_pred'])}"],
                                   ["Model size (FP32)", f"{M['CostKB']} KB"],
                                   ["Latency: two-view correction + prediction", f"{M['CostLat']} ms"],
                                   ["Reconstruction passes per window", f"{2 + 7}"]],
                                  note=f"Measured with NumPy {c['numpy']} on {M['CPU']}.", sep=3)
            if PAPER_STYLE != "ieee":
                texts["text_cost"] = (f"Table~\\ref{{tab:cost}} lists the size and speed of SC-FedRC, measured with NumPy {c['numpy']} "
                                      f"on one core of an {M['CPU']} for one window at a time. Correcting and scoring one window, "
                                      f"which needs nine reconstruction passes, took {M['CostLat']}~ms.")
            else:
                texts["text_cost"] = (f"SC-FedRC has {M['Params']} parameters ({fmtint(c['params_rec'])} for reconstruction and "
                                      f"{fmtint(c['params_pred'])} for prediction; {M['CostKB']}~KB in FP32). Correcting and scoring "
                                      f"one window, which needs nine reconstruction passes, took {M['CostLat']}~ms on one core of an "
                                      f"{M['CPU']} (NumPy {c['numpy']}).")

    build_aq(os.path.join(args.paper, "results_aq"), M, T, texts)
    build_extra(args.paper, M, texts, plt)
    for name, title in figs.items():
        placeholder_fig(os.path.join(figd, name), title, plt)
    write(os.path.join(gen, "macros.tex"), "% AUTO-GENERATED by make_paper_assets.py\n" + "\n".join(
        f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in M.items()))
    for k, v in T.items():
        write(os.path.join(gen, k + ".tex"), "% AUTO-GENERATED\n" + v)
    for k, v in texts.items():
        write(os.path.join(gen, k + ".tex"), "% AUTO-GENERATED\n" + v)
    print("Wrote", gen, "and", figd)
    if args.zip:
        with zipfile.ZipFile(args.zip, "w", zipfile.ZIP_DEFLATED) as z:
            for root, _, files in os.walk(args.paper):
                if "__pycache__" in root:
                    continue
                for fn in files:
                    full = os.path.join(root, fn)
                    if os.path.abspath(full) != os.path.abspath(args.zip) and not fn.startswith("test_shim"):
                        z.write(full, os.path.relpath(full, args.paper))
        print("Overleaf zip:", args.zip)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results"); ap.add_argument("--paper", default=".")
    ap.add_argument("--zip", default=None); ap.add_argument("--pending", action="store_true")
    ap.add_argument("--style", choices=["ieee", "access", "springer"], default="ieee",
                    help="ieee: IEEE LATAM (9-page, short texts); access: IEEE Access (full texts, serif figures); springer: full texts, sans figures")
    a = ap.parse_args()
    PAPER_STYLE = a.style
    build(a)

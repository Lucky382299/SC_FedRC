"""Additional figures for the manuscript, all drawn from real data or stored results:
  fig_fault_types.pdf   the four fault types of the generator applied to one real internal-test window (eICU)
  fig_clients.pdf       composition of the five hospital-based clients (seed 0 of the main experiment)
  fig_seed_auprc.pdf    per-seed internal and external AUPRC of every method (main experiment)
  fig_dp.pdf            privacy-utility curve under client-level differential privacy
and extra_figures.json with the numbers quoted in the text.
Usage: python code/extra_figures.py --eicu <eicu-folder> --results results --out figures"""
import argparse, json, os, sys
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import scfedrc_np as S
import make_paper_assets as A

ap = argparse.ArgumentParser()
ap.add_argument("--eicu", required=True); ap.add_argument("--results", default="results"); ap.add_argument("--out", default="figures")
a = ap.parse_args()
plt = A.setup_mpl()
BLUE, ORANGE, GREEN, GRAY, DARK = "#2a78d6", "#eb6834", "#1baf7a", "#9a998f", "#3d3d3a"
os.makedirs(a.out, exist_ok=True)
stats = {}
runs = pd.DataFrame([json.loads(l) for l in open(os.path.join(a.results, "runs.jsonl"))])

# ------------------------------------------------------------------ 1. fault types on a real window
ew = S.make_windows(S.load_eicu(a.eicu))
_, _, test, _, sc, _ = S.prepare(ew, None, 0, 0.10, 2, argparse.Namespace(clients=5, deg_factor=4.0))
X = test["X"]
j = 0                                                    # heart rate
full = np.where((test["Of"][:, :, j] > 0).all(1) & (test["A"][:, :, j] == False).all(1))[0]
var = X[full, :, j].std(1); n = int(full[np.argsort(np.abs(var - np.median(var)))[0]])   # a typical, fully observed window
x = X[n, :, j].astype(float); W = len(x); t = np.arange(W) - (W - 1)
to_bpm = lambda v: v * (sc.hi[j] - sc.lo[j]) + sc.lo[j]
faults = {}
xs = x.copy(); xs[6] += 0.6; faults["Spike"] = (xs, [6], None)
xd = x.copy(); xd[4:] += np.linspace(0, 0.25, W - 4); faults["Drift"] = (xd, list(range(5, W)), None)
xk = x.copy(); xk[5:] = xk[5]; faults["Stuck-at"] = (xk, list(range(6, W)), None)
xo = x.copy(); xo[5:10] = xo[4]; faults["Dropout"] = (xo, [], list(range(5, 10)))
fig, axs = plt.subplots(1, 4, figsize=(7.16, 1.75), sharey=True)
for ax, (name, (xf, bad, miss)) in zip(axs, faults.items()):
    ax.plot(t, to_bpm(x), color=GRAY, lw=1.3, label="true reading")
    ax.plot(t, to_bpm(xf), color=ORANGE, lw=1.2, ls="--", label="recorded reading")
    if bad:
        ax.scatter(t[bad], to_bpm(xf[bad]), s=10, color=ORANGE, zorder=3, label="corrupted (in mask $\\mathbf{A}$)")
    if miss:
        ax.axvspan(t[miss[0]] - 0.5, t[miss[-1]] + 0.5, color="#e6e6e3", lw=0, label="missing ($\\mathbf{O}=0$)")
    ax.set_title(name); ax.set_xlabel("hour"); ax.grid(axis="y")
axs[0].set_ylabel("heart rate (min$^{-1}$)")
h, l = [], []
for ax in axs:
    for hh, ll in zip(*ax.get_legend_handles_labels()):
        if ll not in l:
            h.append(hh); l.append(ll)
fig.legend(h, l, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.07))
fig.tight_layout(rect=(0, 0, 1, 0.9)); fig.savefig(os.path.join(a.out, "fig_fault_types.pdf"), bbox_inches="tight"); plt.close(fig)

# ------------------------------------------------------------------ 2. client composition (seed 0)
r0 = runs[(runs.exp == "main") & (runs.seed == 0)].iloc[0]
deg = set(r0.degraded); k = np.arange(1, 6); cols = [ORANGE if i in deg else BLUE for i in range(5)]
sizes, hosp, pos = np.array(r0.client_sizes), np.array(r0.client_hospitals), 100 * np.array(r0.client_pos_rate)
fig, axs = plt.subplots(1, 3, figsize=(7.16, 1.6))
for ax, v, lab, fmt in zip(axs, (sizes, hosp, pos), ("training windows", "hospitals", "onset rate (%)"), ("{:.0f}", "{:.0f}", "{:.1f}")):
    b = ax.bar(k, v, color=cols, width=0.62)
    for bb, vv in zip(b, v):
        ax.text(bb.get_x() + bb.get_width() / 2, vv, fmt.format(vv), ha="center", va="bottom")
    ax.set_xticks(k); ax.set_xticklabels([f"$C_{i}$" for i in k]); ax.set_ylabel(lab); ax.set_ylim(0, max(v) * 1.2)
from matplotlib.patches import Patch
fig.legend(handles=[Patch(color=BLUE, label="normal client"), Patch(color=ORANGE, label="degraded client ($\\rho=4$)")],
           loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.08))
fig.tight_layout(rect=(0, 0, 1, 0.9)); fig.savefig(os.path.join(a.out, "fig_clients.pdf"), bbox_inches="tight"); plt.close(fig)
stats["clients"] = dict(sizes=sizes.tolist(), hospitals=hosp.tolist(), pos_rate=pos.round(1).tolist(), degraded=sorted(int(i) + 1 for i in deg))

# ------------------------------------------------------------------ 3. per-seed AUPRC
main = runs[runs.exp == "main"]
methods = [("Rule (early-warning)", "NEWS2 rule"), ("Rule on SC-FedRC-cleaned data", "NEWS2 rule, cleaned"), ("FedAvg", "FedAvg"),
           ("FedProx", "FedProx"), ("FedAvg+StatClean", "FedAvg + Hampel"), ("HC-FL", "HC-FL"), ("SC-FedRC", "SC-FedRC")]
fig, axs = plt.subplots(1, 2, figsize=(7.16, 2.4), sharey=False)
rng = np.random.default_rng(0)
stats["seed_auprc"] = {}
for ax, ev, ttl in zip(axs, ("internal", "external"), ("Internal test (eICU)", "External test (MIMIC-IV)")):
    for i, (m, lab) in enumerate(methods):
        v = main[(main.method == m) & (main["eval"] == ev)].sort_values("seed").auprc.values
        c = BLUE if m == "SC-FedRC" else (GREEN if m.startswith("Rule on") else (GRAY if m.startswith("Rule") else ORANGE))
        ax.scatter(i + rng.uniform(-0.15, 0.15, len(v)), v, s=9, color=c, alpha=0.75, lw=0)
        ax.plot([i - 0.28, i + 0.28], [v.mean()] * 2, color=DARK, lw=1.2)
        stats["seed_auprc"].setdefault(ev, {})[m] = dict(mean=float(v.mean()), min=float(v.min()), max=float(v.max()))
    ax.set_xticks(range(len(methods))); ax.set_xticklabels([l for _, l in methods], rotation=35, ha="right"); ax.set_title(ttl)
    ax.set_ylabel("AUPRC"); ax.grid(axis="y")
fig.tight_layout(); fig.savefig(os.path.join(a.out, "fig_seed_auprc.pdf"), bbox_inches="tight"); plt.close(fig)
wins = {ev: int(sum(main[(main.method == "SC-FedRC") & (main["eval"] == ev)].sort_values("seed").auprc.values >
                    main[(main.method == "FedAvg") & (main["eval"] == ev)].sort_values("seed").auprc.values)) for ev in ("internal", "external")}
rule_wins = int(sum(main[(main.method == "Rule on SC-FedRC-cleaned data") & (main["eval"] == "internal")].sort_values("seed").auprc.values >
                    main[(main.method == "Rule (early-warning)") & (main["eval"] == "internal")].sort_values("seed").auprc.values))
stats["seed_wins"] = dict(scfedrc_over_fedavg=wins, cleaned_rule_over_rule_internal=rule_wins, n_seeds=int(main.seed.nunique()))

# ------------------------------------------------------------------ 4. privacy-utility curve
dp = runs[(runs.exp == "dp_sweep") & (runs["eval"] == "internal")]
fig, ax = plt.subplots(figsize=(3.5, 2.4))
eps = sorted(dp.dp_eps.dropna().unique())
stats["dp"] = {}
for m, c, mk, lab in (("FedAvg", ORANGE, "s", "FedAvg"), ("SC-FedRC", BLUE, "o", "SC-FedRC")):
    mu = [dp[(dp.method == m) & (dp.dp_eps == e)].auprc.mean() for e in eps]
    sd = [dp[(dp.method == m) & (dp.dp_eps == e)].auprc.std(ddof=1) for e in eps]
    nodp = main[(main.method == m) & (main["eval"] == "internal")].auprc
    ax.errorbar(eps, mu, yerr=sd, color=c, marker=mk, ms=3.5, lw=1.3, capsize=2, label=f"{lab}, DP")
    ax.axhline(nodp.mean(), color=c, ls=":", lw=1.1, label=f"{lab}, no DP")
    stats["dp"][m] = dict(zip([str(e) for e in eps], [float(v) for v in mu]), nodp=float(nodp.mean()))
rule = main[(main.method == "Rule (early-warning)") & (main["eval"] == "internal")].auprc.mean()
ax.axhline(rule, color=GRAY, ls="--", lw=1.1, label="NEWS2 rule")
ax.set_xscale("log", base=2); ax.set_xticks(eps); ax.set_xticklabels([f"{e:g}" for e in eps])
ax.set_xlabel("per-round privacy budget $\\varepsilon$"); ax.set_ylabel("internal AUPRC"); ax.grid(axis="y")
ax.set_ylim(0.26, 0.47); ax.legend(loc="center", ncol=2, bbox_to_anchor=(0.5, 0.5))
fig.tight_layout(); fig.savefig(os.path.join(a.out, "fig_dp.pdf"), bbox_inches="tight"); plt.close(fig)
stats["dp"]["rule"] = float(rule)
json.dump(stats, open(os.path.join(a.results, "extra_figures.json"), "w"), indent=1)
print(json.dumps(stats, indent=1))

# Pre-specified protocol: real-fault validation on UCI Air Quality

Written on 2026-11-14, before any Air Quality model was trained or evaluated. Results are reported whatever their direction.

## Question
Do SC-FedRC's reconstruction residuals locate readings of low-cost sensors that are *really* wrong, as judged by a co-located certified reference analyzer, with no injected faults?

## Data
UCI Air Quality: 9,357 hourly records (10 Mar 2004 to 4 Apr 2005) from one multisensor device at road level in an Italian city. Missing values coded -200 are treated as missing.

- **Model inputs (d = 8):** metal-oxide sensors PT08.S1 (CO), PT08.S2 (NMHC), PT08.S3 (NOx), PT08.S4 (NO2), PT08.S5 (O3), plus T, RH and AH.
- **References, used only for labels:** CO(GT) for S1, NOx(GT) for S3, NO2(GT) for S4.
- **Excluded:** S2 pairs with C6H6(GT), but C6H6(GT) is almost a deterministic function of S2 in this dataset, so it is not an independent reference. NMHC(GT) is 90% missing. S5 has no reference. These sensors remain inputs only.

## Real-fault label (per hour, per labelled sensor)
1. **Calibration period:** the first 30 days (10 Mar to 9 Apr 2004).
2. For each labelled sensor j, fit a ridge regression on the calibration period: reference ~ s_j + s_j² + T + RH + AH.
3. Compute the residual of every later hour with both values present. Its robust z-score is |residual| / (1.4826 × MAD of the calibration residuals).
4. **Real fault:** z > 3. The sensor's reading is then inconsistent with the true concentration beyond normal calibration error, due to drift, a spike or cross-sensitivity.
5. Hours without a reference value are unlabelled and excluded from detection metrics.

## Federated setup
Clients are the 4 consecutive deployment blocks after the calibration period (about 3 months each). Each block stands for a site with different seasonal conditions. This is a stated emulation, since the data come from one device.

- **Training:** the first 70% of hours in each block.
- **Evaluation:** the last 30% of each block. This holds out time, not just random hours.
- **Windows:** 12 h, stride 1. Inputs are scaled with 1st–99th percentiles from the calibration period. No predictor head (no clinical label).

## Detectors compared (all unsupervised; no labels used in training)
- **SC-FedRC:** federated two-view reconstruction, consensus thresholds, residual-confidence aggregation; 30 rounds.
- **SC-FedRC, temporal view only** (ablation).
- **SC-FedRC, local thresholds** (ablation).
- **Centralized two-view reconstruction:** the same network on pooled data, as an upper reference.
- **Hampel filter:** 12-hour window, 3 scaled MADs.
- **HC-FL counterpart deviation** (as in the clinical experiments).
- **Persistence:** |x_t − x_{t−1}|.

## Metrics (evaluation hours, labelled sensors S1, S3, S4)
- **Threshold-free (primary):** AUROC and AUPRC of each detector's score against the real-fault label.
- **At the detector's own threshold:** F1, precision and recall.
- **Correction utility:** replace flagged readings with the reconstruction, re-apply the calibration model, and report the MAE against the reference before and after, for SC-FedRC and Hampel.
- **Statistics:** 10 seeds (network initialisation and batch order); mean ± std; paired Wilcoxon tests of SC-FedRC against each comparator on AUROC.

## Fixed settings (taken from the clinical experiments, not tuned here)
Hidden layer 128, learning rate 1e-3, batch 64, 2 local epochs, 30 rounds, warm-up 3, threshold quantiles 97.5%, κ = 10, γ = 0.7.

---

# Addendum A: reference-anchored recalibration

Written on 2026-11-15, after the detection results above were known and before any recalibration was computed. This analysis is motivated by those results and is reported as such.

## Question
If reconstruction cannot detect drift, how much short co-location with a reference instrument restores calibrated accuracy?

## Design
The blocks, evaluation hours, labelled sensors (S1 → CO, S3 → NOx, S4 → NO2) and calibration design (sensor, sensor², T, RH, AH) are the same as above. For each block, a co-location window of L consecutive hours with reference values is drawn at random from the last 30 days of the block's training segment (10 draws per L = the replicates). L ∈ {24, 48, 96, 168} h.

| Method | What is fitted |
|---|---|
| **Static** | Calibration from the first 30 days only (no recalibration) |
| **Full refit** | Ridge (α = 1) on the 5 calibration features, fitted on the L co-location hours |
| **Anchored correction** | Linear map y ≈ a + b · static_prediction, fitted on the L hours (2 parameters) |
| **Oracle** | Ridge refit on all reference hours of the block's training segment (upper reference) |

## Metric
Relative MAE (MAE divided by the standard deviation of the reference over all evaluation hours), averaged over CO, NOx and NO2, on each block's evaluation hours. The same metric as in the detection study. Report mean ± std over the 10 draws, per L.

## Descriptive drift timeline
Monthly real-fault prevalence and monthly relative MAE of the static calibration, over the whole deployment.

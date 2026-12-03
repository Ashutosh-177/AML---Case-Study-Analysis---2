# Predictive Maintenance & Anomaly Diagnosis on Turbofan IoT Telemetry

<p class="sub"><b>Ashutosh Kumar Singh (92301733016)</b> · Advance Machine Learning · Case Study Analysis 2<br>NASA C-MAPSS FD001 (100 run-to-failure training engines, 100 truncated test engines, HPC degradation; FD003 used for fault-mode clustering) · code: <code>predictive_maintenance.ipynb</code> (runs end-to-end in ≈36 min on CPU) · all numbers below are produced by that notebook (<code>results/metrics.json</code>).</p>

## 1. Executive summary

- **Accuracy.** The best model, a GRU on 30-cycle sensor windows, reaches **RMSE 13.6 ± 3.8 cycles** in leakage-free rolling-origin CV and **14.8** on the official test set. On the asymmetric NASA score, which punishes late predictions, LightGBM is the safest model on the test set (**353** vs 405 for the GRU). Training the LSTM with a 3× penalty on late errors cut its score by 15 % (507 → 432) at no cost in RMSE.
- **Early warning.** Every one of the 25 test engines that are truly within 30 cycles of failure is put on a P1/P2 work order, with zero unsafe RUL estimates. An autoencoder trained only on healthy data (no failure labels) raises alarms a median **34 cycles** before failure, earlier than the supervised detectors (27–29 cycles).
- **Root cause.** Integrated Gradients attributes critical alerts mainly to **Ps30 (HPC static pressure), corrected fan speed NRf, and the LPC/HPC temperatures**. In 40 of 43 work orders the model points to the **HPC / core**, which matches the documented fault mode of FD001.
- **Robustness.** Forward-filling lost packets keeps the error growth below 2.5 cycles even at 50 % packet loss; mean imputation nearly doubles the error. Training with injected noise cuts the RMSE increase at σ = 1 sensor-std from +4.9 to +1.9 cycles.

## 2. Pipeline and rolling-window strategy (Part A)

**Telemetry hygiene.** Ten channels are removed because they are constant or quantised to ≤ 2 values (T2, P2, P15, epr, farB, Nf_dmd, PCNfR_dmd) or carry no RUL information (|r| < 0.02: the three operating settings, since FD001 has a single operating condition). A relative-std rule was deliberately rejected: it would also drop Nf, NRf and T24, which vary by < 0.1 % but correlate with RUL at |r| ≈ 0.62–0.68. This leaves **14 sensors**. The RUL target is piece-wise linear, capped at 125 cycles, because early-life wear is not observable in the sensors.

**Causal features.** All features use only past cycles of the same engine:
- *Tabular models (RF, LightGBM):* raw value, trailing mean and std over 5/10/20 cycles, EWMA (span 10), and the rolling OLS slope over 10/20 cycles, giving 141 features. Rolling statistics also act as the noise filter.
- *Sequence models and autoencoder:* z-scored 30 × 14 windows, one ending at every cycle (left-padded at the start of life).

Because every feature is causal, a prediction at cycle *t* on a full trajectory is identical to one on a trajectory truncated at *t*. This lets validation engines be scored at random cut points, just as the test set is cut.

**Leakage-free validation.** Engines are ordered by unit id, used as a proxy for their order of entry into service. An expanding-window, **engine-grouped rolling-origin CV** trains on engines 1…*n* and validates on the next 15 unseen engines (4 folds, origins at 40/55/70/85). Each validation engine is scored at every cycle and at 5 random truncation points. Scalers and early-stopping sets come only from the training block; early stopping uses the most recent 15 % of training engines and never sees the validation fold.

<img src="figures/04_rolling_origin_folds.png" style="width:78%">

**Why it matters.** Running LightGBM under shuffled row-level 5-fold CV gives a cross-validated RMSE of **8.1**, against **15.7** under rolling-origin CV. The leaky protocol is about 2× too optimistic (PHM score 1.2 vs 4.6 per prediction) because neighbouring cycles of the same engine land on both sides of the split.

**Operational metrics.** We report RMSE together with the asymmetric PHM08 score, where *d* = predicted − true: *s* = e^(−d/13) − 1 if *d* < 0 (early) and e^(d/10) − 1 if *d* ≥ 0 (late). A 20-cycle late prediction costs 6.4, while a 20-cycle early one costs 3.7.

## 3. Model comparison (Part B)

| Model | CV RMSE (trunc.) | CV score / pred. | Test RMSE | Test score | Late share (test) |
|---|---|---|---|---|---|
| Random Forest (141 rolling feats) | 15.7 ± 5.9 | 5.2 | 16.1 | 398 | 57 % |
| LightGBM (141 rolling feats) | 15.6 ± 5.1 | 4.6 | 15.3 | **353** | 55 % |
| LSTM + additive attention | 16.4 ± 6.1 | 10.7 | 15.6 | 507 | 52 % |
| **GRU** (2 × 64) | **13.6 ± 3.8** | **4.2** | **14.8** | 405 | 64 % |
| TCN (causal, dilations 1-2-4-8) | 15.9 ± 3.9 | 5.8 | 16.6 | 496 | 55 % |
| LSTM-Attn, asymmetric loss (late × 3) | – | – | 15.7 | 432 | 46 % |

<p class="cap">Test set = last observed cycle of each of the 100 test engines vs the uncapped true RUL (the stricter convention; capped-truth RMSE is about 1.2 lower).</p>

- **The GRU wins on RMSE and the most stable CV**, but it predicts late more often (64 %). That is why LightGBM, with an almost equal RMSE, scores best on the asymmetric metric. Choosing a model by RMSE alone would pick a less safe model.
- **The asymmetric loss shifts the error distribution toward early predictions** (late share 52 % → 46 %) and lowers the score by 15 % without hurting RMSE. This is the cheapest available lever for fewer surprise failures.
- Fold 2 (engines 56–70) is the hardest fold for every model and explains most of the CV spread.

**Supervised vs unsupervised early warning** (binary label *RUL ≤ 30*, all 13 096 test cycles, alarm = 3 consecutive alerting cycles):

| Detector | ROC-AUC | Precision | Recall | False alarms on healthy cycles | Engines warned | Median lead |
|---|---|---|---|---|---|---|
| LightGBM classifier (supervised) | 0.997 | 0.86 | 0.77 | 0.0 % | 20/25 | 27 cycles |
| LSTM RUL ≤ 30 (supervised) | 0.996 | 0.78 | 0.83 | 0.0 % | 22/25 | 29 cycles |
| Autoencoder, healthy-only (unsupervised) | 0.984 | 0.54 | 0.79 | 0.0 % | 21/25 | **34 cycles** |
| Isolation Forest (unsupervised) | 0.973 | 0.50 | 0.26 | 1.1 % | 11/25 | 19 cycles |

The autoencoder never sees a failure label, yet it gives the longest warning lead. Its cost is precision: it flags deviation from healthy, not the 30-cycle horizon. The supervised models are the right trigger for work orders; the autoencoder is a useful label-free early-warning channel.

## 4. Latent-space diagnostics and fault-mode discovery (Part B)

<img src="figures/08_latent_space.png">

The UMAP and t-SNE maps of the 128-d LSTM latent space (left and centre) show **degradation as an ordered trajectory, not as separate clusters**. Healthy windows form a large manifold, and degraded windows leave it along a single arm ending in the critical states (k-NN health-stage accuracy in 2-D: 0.72, against a 0.60 majority baseline; silhouette ≈ 0, as expected for a continuum). The autoencoder bottleneck (right) is less ordered (0.62), because it was trained only on healthy data. Individual engines still drift from the healthy core to its edge.

<img src="figures/09_fault_mode_clusters.png">

**Distinct failure modes do form distinct clusters.** On FD003 (two undocumented fault modes), clustering each engine's end-of-life autoencoder embedding gives two well-separated groups (silhouette **0.63**, against 0.43 for the single-mode FD001 control; 44/56 engines). The signatures can be read physically:
- **Cluster 1** shows P30, phi, W31 and W32 *falling*, the same signature as FD001, so it is **HPC degradation**.
- **Cluster 0** shows fan speeds, epr, P30 and phi all *rising*, consistent with **fan degradation**.

k = 3 scores slightly higher (0.66), so the two-mode split is supported by the signatures rather than by silhouette alone. This gives multi-class fault-mode labels without any supervision.

## 5. Sensor-corruption stress test (Part B)

<img src="figures/10_stress_test.png">

Corruption is injected into the raw test telemetry, so the whole pipeline is exercised; each point is the mean of 3 seeds.
- **Gaussian noise.** LightGBM is the most fragile model at moderate noise (+17 % RMSE at σ = 0.25 vs +3 % for the GRU). At σ = 1 sensor-std, the GRU degrades most (+61 %), then LightGBM (+49 %) and the plain LSTM (+32 %). The **noise-augmented LSTM degrades most gracefully (+12 %)**, at a clean-data cost of 0.7 cycles.
- **Packet loss.** With causal forward-fill, every model stays within +2.5 cycles even at 50 % loss. Naive mean imputation pushes the GRU to 28.6 (+93 %). The imputation strategy matters more than the model.
- **Dead sensor.** No single stuck channel costs more than 2.8 cycles: the sensor suite is redundant. The LSTM depends most on NRf, Nc and T24; LightGBM depends most on T50 and NRc.

## 6. Interpretation, root cause and trajectory (Part C)

**Integrated Gradients** (64 steps) is computed on the LSTM-Attn model. Its baseline is a *healthy reference window* (the mean of all training windows with RUL > 125, predicted RUL 117), so each attribution reads as "cycles of RUL this sensor removed relative to a healthy engine". The completeness check holds: the attributions add up to the predicted drop with a median error of 0.004 cycles.

<img src="figures/11_attribution.png">

Across the 25 critical alerts, **Ps30 (19 %), NRf (15 %) and T24 (15 %)** drive the alerts, followed by bleed enthalpy, core speed Nc and T50. TreeSHAP on LightGBM agrees only moderately (Spearman ρ = 0.39) and puts more weight on T50 and BPR. The two models use correlated sensors interchangeably, which is why the playbook aggregates sensors into engine modules. The **attention weights** show that for critical engines the LSTM looks back to the *oldest* cycles of its window, which is the reference against which drift is measured; for healthy engines attention is almost uniform.

<img src="figures/12_engine_trajectory.png" style="width:88%">

**Test engine 49** (303 observed cycles, failure at cycle 324):
- The prediction tracks the healthy plateau and leaves it when degradation starts. **Early degradation is detected at cycle 210 (true RUL 114)**, when the prediction stays below 100 for 5 cycles. That is 85 cycles of lead time to plan the visit.
- The maintenance alert (prediction ≤ 30) fires at **cycle 295, with a true RUL of 29**. The autoencoder confirms the anomaly at cycle 299.
- The final prediction is 14.6 cycles against a true 21: early, and therefore safe.
- The IG stack (bottom panel) shows Ps30, NRf and T24 building up from about cycle 250, which identifies the HPC as the module to inspect.

## 7. Maintenance playbook for operations management

**How a work order is generated.** Conservative RUL = predicted RUL − **25 cycles**. This safety margin is the 90th percentile of late error in cross-validation for engines near end of life. The IG sensor shares are then summed per engine module, and the module with the largest share is the one to inspect.

| Priority (conservative RUL) | Action | Engines |
|---|---|---|
| **P1** ≤ 10 cycles | Ground at next stop. Inspect the top module before the next dispatch. | 28 |
| **P2** 11–30 cycles | Schedule inspection within 10 cycles. Pre-position parts and crew. | 7 |
| **P3** 31–60 cycles | Watch-list. Double the sampling rate of the top sensors and pre-order parts. | 8 |

| Dominant sensor pattern | Module | Field action |
|---|---|---|
| Ps30 ↑, T24/T30 ↑, Nc/NRc ↑, P30 ↓, W31/W32 ↓ | **HPC / core** (40 of 43 orders) | Borescope the HPC stages for blade-tip erosion, fouling and seal wear; compressor wash; check the VSV schedule and bleed valves. |
| NRf/Nf ↑, BPR ↑ dominant | Fan (2) | Inspect fan blades for FOD, erosion and imbalance; verify the fan-speed pick-ups. |
| T24 dominant | LPC (1) | Borescope the LPC/booster; check T24 calibration. |
| T50 ↑, W32 ↓ | LPT | Trend the EGT margin; borescope the LPT; verify the T50 harness. |

**Outcome on the 100 test engines.**
- All 25 engines that really fail within 30 cycles are on P1/P2, and no engine fails before its conservative RUL.
- The price is 7 early P1/P2 inspections of engines with more than 45 cycles left. This trade-off follows the cost asymmetry: an unplanned failure is far more expensive than an early borescope.

**Recommendations.**
1. Deploy the GRU or LightGBM for RUL and the healthy-only autoencoder as an independent early-warning channel.
2. Train with the asymmetric loss and noise augmentation.
3. Forward-fill lost packets at the edge gateway; never fill them with fleet means.
4. Review the 25-cycle margin quarterly as more run-to-failure data arrives.
5. For fleets with several fault modes (FD003-like), use the cluster signature to choose between HPC and fan inspection kits before the engine reaches the hangar.

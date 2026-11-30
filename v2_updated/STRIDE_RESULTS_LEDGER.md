# STRIDE F1 — Results ledger (running, verified numbers only)
Updated: Sun 29 Nov 2026. SSAC 2027 paper 302 (Other Sports). Deadline: 1 Dec 2026 11:59 PM EST (= 2 Dec ~10:29 AM IST).
Anonymous repo only in the paper: https://anonymous.4open.science/r/stride-f1-A6C2/

## 0. Rules for the paper
- Never quote the superseded numbers (old abstract / "For Veda" doc): 1,967 stints, AUC 0.839, 93.7/85.5/77.8% warning, 15-lap lead, 3.84 s/lap, +7.7–11.5 s, 36/36 +0.117, 81-race +0.120, LCO 0.8879 over 15 constructors, -0.047 ODE claim.
- Simulation = labelled what-if. Real-data results only as evidence. No synthetic data presented as F1 findings.
- Pace-loss excess excludes out-lap, in-lap and non-green laps (these carried 25–28 s spikes and had inflated earlier exposure/strategy numbers).

## 1. Model / label audit (real data)
- Label cliff_label = TyreLife >= p85[compound]-5 is a deterministic function of tyre age: TyreLife/p85 alone AUROC 0.9986.
- Flat-window GBM 0.9785 > TCN (seed-mean 0.935 [0.921,0.950]; LSTM 0.943; single checkpoint 0.9462). Window >= 20 laps needed.
- Physics vs raw: leave-year-out 8/8 years +0.037 [0.025,0.047]; prospective 29/34 races +0.028 [0.014,0.044].
- B4 (will_cliff_in_5, 2019–23): leave-constructor-out 0.861±0.030 (min 0.801, 12 constructors); leave-race-out pooled 0.66–0.68, per race ~0.70; leave-year-out 0.644 [0.625,0.661]; 2023 temporal 0.630 pooled / 0.672 per race; random-row 0.918 (leaky; do not headline).
- Calibration ECE 0.088 -> 0.041 (later half of holdout races).
- Pace-loss target (observable): onset-lap AUROC physics + trend features 0.696 (+0.053 [0.016,0.089]) at >=0.75 s; 0.685 (+0.054 [0.007,0.099]) at >=1.0 s.
- Reactive gap 25 -> 19 laps is a 2018–2022 observation only; no year trend after 2022 (Spearman +0.016, p=0.58).

## 2. Exposure (cleaned; Stage 11 Block D, 1,064 stints with a cliff)
- Mean time lost between cliff onset and team stop: 17.4 s per cliff stint (median 12.8 s; 24.6% of cliff stints > 22 s; mean 11.8 laps after onset).
- By year (mean s): 2019 17.7, 2020 16.3, 2021 17.9, 2022 14.3, 2023 15.9, 2024 17.2, 2025 21.9, 2026 17.6.
- Cliff in 20.1% of stints (1,065 of 5,311).

## 3. Strategy value (decision-focused model; train 2019–22 -> test 2023–26; race-cluster CIs)
Stage 11 Block F (3 seeds, S1 train<=2022 / S2 train<=2023), gain s/stint:
- PIT18: S1 baseline +0.39, physics +0.47; S2 baseline +0.56, physics +0.63.
- PIT22: S1 baseline +0.21, physics +0.18; S2 baseline +0.28, physics +0.24.
- Physics positive in all test years at both pit costs (single seed per-year); baseline negative in 2026 in most.
Stage 12 (oracle + variants, test 2023–26, 1,528 stints with decision laps >= 41):
- Oracle (exact severity, hindsight): +1.49 s/stint at 18 s [0.95,2.18]; +1.09 s at 22 s [0.66,1.65]; any early stop pays in only 11.7% / 8.9% of stints; oracle on stints with a cliff onset +5.9 s / +4.4 s.
- 12 model/policy variants: +0.28 to +0.51 s (PIT18), +0.06 to +0.26 s (PIT22). Best: physics+trends first-crossing +0.51 [0.14,1.00] (34% of oracle); PIT22 ensemble +0.23 [0.04,0.47] (21%). No variant clearly beats Stage 11. Report the pre-specified physics window, not the best of 12.
- Headline framing: captures about a third of an achievable benefit that is itself small (1–1.5 s/stint), because mean exposure (17 s) < pit loss (18–22 s).

## 4. Simulation what-if (stride_sim_breakeven.py; LABEL AS SIMULATION)
Expected gain s/stint, recall 100%, no false alarms:
- PIT18 delay 0: exact severity +1.00 | sigma0.5 +0.84 | follow every alert -0.12
- PIT18 delay +3: +0.63 | +0.53 | -0.60
- PIT22 delay 0: +0.76 | +0.59 | -0.93 ; delay +3: +0.49 | +0.38 | -1.24
- Message: value is in predicting severity, not detecting the cliff. Advance warning adds nothing under the model assumption (tyre fine before cliff; every early stop is an extra stop).

## 5. Team regret (stride_team_regret.py; local run, rerun on Colab for final)
- Hindsight regret s/stint at PIT18, 2023–26: Kick Sauber 4.3 [1.5,8.0], Haas 3.6 [1.9,5.7], Williams 1.8, Racing Bulls 1.7, Alpine 1.6, Ferrari 1.2, Red Bull 0.9, AlphaTauri 0.8, McLaren 0.8, Alfa Romeo 0.8, Aston Martin 0.5, Mercedes 0.35 [0.08,0.68].
- Persistence 2023–24 vs 2025–26: Spearman +0.77 (p=0.021, 9 teams) at 18 s; +0.80 (p=0.014) at 22 s. Team identity explains ~3.6% of stint variance (chance ~0.9%).
- Field-wide ~25–34 s of hindsight regret per race (~2.5–3.4 s per team-race). Confounded with car tyre wear; upper bound (fresh tyre assumed at baseline pace). Seconds -> places NOT computed (gap data unreliable).
- Different definition of cliff exposure persistence (overlooked-factors script): Spearman +0.65, p=0.07 -> say "tends to persist".

## 6. Overlooked-factor tests (stride_overlooked_factors.py)
- Safety car / VSC: only 8.8% of cliff stops under caution; cheap-stop hindsight value ~0.02 s/stint. NULL.
- Warm-up loss (stride_warmup_vs_cliff.py): none (first push laps faster than laps 4–8, -0.64 s); no persistent team effect. NULL (not worth reporting beyond a sentence).
- Compound: hard stints 25.4% cliff rate, 4.9 s exposure vs soft 12.8%, 1.9 s; mostly stint length (hard 29.8 laps vs soft 22.0). Within a stint-length bin differences are small.
- Exposure vs stint length: <=20 laps ~1.2 s (cliff ~10–15%); 21–28 ~1.5–3.2 s; 29–36 ~3.8–5.0 s; 37+ ~8–10 s (cliff 32–37%). Convex.
- Exposure vs race length Spearman +0.33 (p<0.001); vs mean stint length +0.23 (p=0.005); vs track/air temperature ~0.
- Circuit effects NOT testable (no circuit names; circuit_abrasiveness has only 4 values).


## 6b. Places conversion (stride_places_conversion.py; local run; UPPER BOUND)
- Hindsight regret per driver-race (decision laps >= 41), 2023–26 classified finishers (1,226 driver-races): 2.0 s (PIT18), 1.5 s (PIT22).
- If a car alone recovered all its regret: +0.18 places per driver-race [0.10,0.28] at PIT18 (8.2% of finishes gain >=1 place); +0.13 [0.07,0.21] at PIT22 (6.0%). Top-10 finishers: +0.09 [0.04,0.14] / +0.06 [0.03,0.09].
- Realistic (about one third of oracle recoverable): ~0.06 places per driver-race, ~0.12 per team-race at PIT18.
- Gap to car ahead (P2–P10, 2023–26): median 5.8 s, q25 2.0 s, q75 13.7 s.
- Message: even the hindsight upper bound changes only ~8% of finishing positions; honest framing = small per race, large only when summed or for specific teams (hindsight places per team-race: Kick Sauber 0.89, Alpine 0.55, Audi 0.55, Haas 0.51, Racing Bulls 0.46 ... Mercedes 0.06 at PIT18).

## 6c. Alert precision (stride_alert_precision.py) — FULL COLAB RUN DONE (2026-11-29). 1,528 test stints, tau tuned out-of-fold on training years.
- PIT18 baseline: tau +6, 91 alerts (6.0%), hit rate 58% [43,72], good calls +19.2 s, bad calls -10.8 s, net per alert +6.69 s [+0.73,+12.09], median +4.4, 5th-pct -16.8, worst -18.0, gain/stint +0.40.
- PIT18 physics+trends: tau 0, 104 alerts (6.8%), hit rate 56% [43,68], good +19.2, bad -8.9, net per alert +6.73 s [+1.52,+12.01], median +3.5, worst -18.0, gain/stint +0.46.
- PIT22 baseline: 61 alerts (4.0%), hit 54% [38,71], net per alert +5.99 s [-0.69,+12.35] (CI includes 0). PIT22 physics+trends: 59 alerts (3.9%), hit 56% [38,71], net +6.75 s [+0.92,+12.76].
- Caveat: ~60-100 alerts, wide hit-rate CIs. Worst alert = full pit loss (stop gained nothing).
## 6d. Telemetry test — RUN, BUT INVALID. Coverage 52.9% of laps, 15 channels; 'rows with telemetry features on test decision rows: 0.0%' (features present in training, empty in 2023-26 test). Reported dR2 (-0.115 [-0.169,-0.073] A; -0.030 [-0.049,-0.011] B) is a train/test missingness artifact. Cause confirmed: telemetry file and f1_cache.zip hold car_data only for 2018-2022 (96 files; none for 2023-26 in zip or Drive cache folders) -> test years have no telemetry; route closed. DO NOT CITE. At most: 'telemetry not evaluated on the test years'.
## 6e. stride_freeze_manifest.py — hashes of code/data + protocol statement (frozen-protocol, NOT a pre-registration: test-year results were inspected during development).

## 6f. Overlooked factors (stride_overlooked_factors.py; full run)
- 5,311 stints, 1,065 with cliff (20.1%). Safety car/VSC: 8.8% of cliff stops under caution (n=94), exposure 18.8 s vs 17.2 s green. Cheap-stop value missed: 0.02 s/stint [0.01,0.04] (positive in 1.4% of cliff stints) -> negligible; SC is NOT a missed opportunity.
- Compound: HARD cliff rate 25.4% / exposure 4.85 s; MEDIUM 17.0% / 2.61 s; SOFT 12.8% / 1.92 s. Mostly stint length: <=20 laps HARD 1.3 s vs MEDIUM 1.1 s; 37+ laps HARD 10.1 s vs MEDIUM 8.1 s. Write 'largely explained by stint length'.
- Conditions (149 races): exposure vs track temp rho -0.03 (p=0.73), air temp -0.01 (p=0.92), mean stint length +0.23 (p=0.005), race length +0.33 (p<0.001). Team ranking hot vs cool Spearman +0.62, p=0.077, n=9 -> directionally consistent, NOT significant (script text 'stable' is overstated).

## 6g. Value of information (stride_voi_sensor_requirements.py; FULL RUN, block V) — supersedes the QUICK numbers
- Oracle: +1.491 s/stint (PIT18), +1.091 (PIT22), 1,528 stints.
- Ladder (R2 / gain@18 / % oracle / gain@22): L0 age+laps-remaining 0.216 / 0.00 / 0% / 0.00 (AUC S>pit 0.83); L1 +pace history 0.416 / +0.40 [0.06,0.85] / 27% / +0.24 [-0.02,0.58]; L2 +physics window 0.410 / +0.52 [0.12,1.01] / 35% / +0.22 [-0.03,0.56]; L3 +raw trends 0.406 / +0.46 [0.12,0.92] / 31% / +0.26 [0.03,0.59].
- PRE-SPECIFIED model (manifest) = L2 physics window + stint-relative + laps remaining -> HEADLINE +0.52 [0.12,1.01] @18 s, +0.22 [-0.03,0.56] @22 s. Replace the earlier +0.51 (Stage 12 variant D 'physics+trends') in the abstract.
- Physics does NOT improve severity R2 (L2 0.410 vs L1 0.416); physics>raw claim applies to cliff classification only.
- Real models capture 31-35% at R2 ~0.41, vs ~66% for the synthetic predictor at equal R2 -> synthetic curve is an optimistic bound; RMSE 7.1 s overall but 12.0 s on rows with S>=8 s.
- Error persistence (lag-1 residual autocorrelation within stint) 0.95-0.98.
- Synthetic requirement (idealised errors, SIMULATION label): capture 50% needs R2 0.31 [0.24,0.38] @18 s (0.30 @22); 70% needs 0.47; 90% needs 0.73-0.74.
- Sensor channels (tyre temp, pressure, wear estimate, brake temp) are hypotheses, not evidence.

## 6h. Team regret (stride_team_regret.py; FULL RUN)
- PIT18 hindsight regret s/stint: Sauber 4.33 [1.52,8.00], Haas 3.58, Williams 1.83, Racing Bulls 1.66, Alpine 1.59, Ferrari 1.15, Red Bull 0.91, AlphaTauri 0.79, McLaren 0.77, Alfa Romeo 0.77, Aston Martin 0.49, Mercedes 0.35.
- Persistence 2023-24 vs 2025-26: Spearman +0.77 (n=9, p=0.021) @18 s; +0.80 (p=0.014) @22 s. Team eta^2 0.036 vs permutation baseline ~0.009 (small but above chance).
- Field-wide regret per race 33.5 s (PIT18) / 24.5 s (PIT22) over 22 stints. Confounded (car tyre-hunger, traffic, forced stops): describe as persistent gap vs hindsight, not 'bad strategy'.
- INVALID part: adjacent-gap quantiles all 0.0 (zero-filled gap column) -> '100% of pairs crossed' lines DO NOT CITE (the valid gap analysis is in 6b).

## 6i. Augmentation test — DONE. Paired augmented-minus-control: PIT18 A -0.018 [-0.134,+0.096], B -0.020 [-0.185,+0.149], D -0.020 [-0.152,+0.118]; PIT22 A -0.003, B +0.060 [-0.040,+0.168], D -0.014. All CIs include 0 -> null (robustness sentence only).

## 6j. Frozen manifest — DONE. 13 files, top-level sha256 3e7c5946caad7051ac04c441f508d1e4b180d04f847f80c6c271809f83f3a332. Frozen-protocol statement; test years inspected during development (not a pre-registration).

## 6k. DO NOT CITE (Kaggle/lab notebooks and older claims)
M9-M13/PINN AUCs (0.98-0.9996, label reconstruction or silent-skip physics), realism run 0.839 (+ hard-coded 0.823/0.839 ablation), circuit LOO/continual/compound-selector (no results), circuit-severity (KeyError), Monaco/Singapore notebook text, 0.8879/15 constructors, 36/36, 81-race +0.120, -0.047 ODE, 12-lap 96.2% lead, 3.84 s/lap, +7.7-11.5 s, break-even formula claims.
Parquet physics-energy column check (stride_features_v3_pathB.parquet) still PENDING: do not describe severity/corner-energy features as used until confirmed.

## 6l. PER-RACE MEASURED PIT LOSS (stride_pitloss_perrace.py; FULL RUN 2026-11-29) — CHANGES THE HEADLINE
- Pit loss estimated from data: 3,095 green-flag stops in 147 races (in-lap+out-lap minus 2x median of 3 laps before/after, 8-40 s kept). Global median 22.6 s; per-race (shrunk) 10th/50th/90th pct 20.8 / 22.5 / 25.4 s; min 18.6, max 31.3. By year: 2019 22.96, 2020 23.4, 2021 22.81, 2022 23.25, 2023 22.53, 2024 23.14, 2025 22.43, 2026 22.23.
- => the old 18 s case is BELOW the minimum measured race (18.6 s): it is an optimistic sensitivity bound, NOT the realistic case. 22 s is close to the realistic case.
- Per-race measured pit loss, test 2023-26, 1,528 stints: ORACLE +1.02 s/stint [0.59,1.59]. A baseline +0.20 [-0.11,+0.59] (19% of oracle, 85 alerts, hit 53%, net/alert +3.58 s). B PRE-SPECIFIED physics window +0.18 [-0.05,+0.50] (18%, 66 alerts = 4.3%, hit 53%, net/alert +4.24 s; per-year 2023 +0.08, 2024 +0.22, 2025 +0.45, 2026 -0.07). D physics+trends +0.08 [-0.01,+0.23] (10 alerts, tau unstable).
- Fixed 18 s (re-run, matches earlier): oracle +1.49; A +0.40 [0.06,0.85]; B +0.52 [0.12,1.01] (35%, 151 alerts, hit 55%, net/alert +5.30); D +0.46 [0.12,0.92]. Fixed 22 s: oracle +1.09; A +0.24 [-0.02,0.58]; B +0.22 [-0.03,0.56]; D +0.26 [0.03,0.59].
- HONEST HEADLINE RULE: lead with the measured per-race result (+0.18 s/stint, CI includes 0) and the oracle (+1.02 s). Report +0.52 @18 s only as a sensitivity bound for short-pit-lane/cheap stops, flagged as below every measured race. Do not call the gain statistically significant under measured pit loss.
- Consistent story: exposure mean 17.4 s < measured pit loss ~22.5 s, so reactive stops are mostly right; hindsight opportunity is small (+1.0 s/stint) and the model recovers under a fifth of it.

## 7. Pending Colab runs (all received except parquet column check; section kept for history)
- stride_augment_test.py (training-only augmentation; paired comparison with race-cluster CIs) — running.
- stride_voi_sensor_requirements.py (value of information: R^2 needed to capture 50/70/90% of the oracle; local QUICK: 50% needs R^2 ~0.33, 70% ~0.47, 90% ~0.75; real models R^2 0.17–0.38; synthetic curve is an optimistic upper bound — real models capture less at equal R^2).
- stride_team_regret.py full rerun (final numbers, 22 s table).

## 8. Scripts (all in scripts/)
stride_stage11_final.py (D exposure, G case-study figure, F robustness), stride_stage12_ceiling.py (oracle + variants), stride_sim_breakeven.py, stride_augment_test.py, stride_voi_sensor_requirements.py, stride_team_regret.py, stride_warmup_vs_cliff.py, stride_overlooked_factors.py, colab_setup_cell.py. Figures: Figure6_CaseStudy_PaceLoss.png (alert on SAR panel missing; score saturated -> plot rank percentile), FigureSim1–3, FigureVOI1–2.

## 9. Narrative candidates (honest)
1. Teams are mostly rational: exposure < pit loss; reactive gap is usually the right call; early stops pay in ~12% of stints.
2. Bottleneck is severity prediction, not detection; value-of-information requirement for sensors.
3. Benchmark audit: label is a function of tyre age; flat GBM beats TCN; use observable pace-loss target.
4. Metric: share of oracle gain, race-cluster CIs.
5. Physics = stability across seasons, not accuracy.
6. Persistent team regret; convex exposure in stint length.

## 10. Still to do
Rewrite abstract/title/contributions/limitations; Fig 1 -> Fig 1b, Fig 4 -> Figure4_Physics_vs_Raw, Fig 5 recall-vs-false-alarm, Fig 6 case study (fix alert/score), Fig 8; claims-to-evidence table; not re-verified: Brier, 181 ms latency, 72,193 params, CV 0.9559±0.0138, hyperparameter grid, Table 3 (M9–M13).

## 6m. EXTRAS run (stride_extras.py, Colab, test 2023-26) — VERIFIED
- Replacement-tyre correction (fresh-tyre wear curves, train<=2022; mean charge ~5.5 s/alert; bound, clipped-excess curves may overcharge):
  measured pit loss: policy +0.194 [-0.13,+0.61] -> -0.151 [-0.47,+0.14]; oracle +1.023 -> +0.488 [0.24,0.82]; hit 46% -> 33%; 95 alerts (6.2%), tau -4.
  fixed 22 s: policy +0.220 -> -0.015 [-0.19,+0.18]; oracle +1.091 -> +0.506; hit 55% -> 42%; 60 alerts.
  => no demonstrated decision gain once new-tyre wear is charged.
- Severity (S, n=17802): L0 R2 .216 MAE 5.05 rho .525 tailMAE 9.8 | L1 R2 .416 MAE 4.19 rho .689 tail 7.6 | L2 R2 .410 MAE 4.16 [3.52,4.91] rho .690 tail 8.3 calib slope 1.15 | C1 field R2 .397 (no gain -> KEEP baseline) | C3 Tweedie R2 .367 MAE 3.98 rho .720 tail 9.6.
  Physics window adds nothing over pace history (L1 vs L2). Top-decile underprediction: pred 17.3 vs obs 20.1.
- Pit-loss terciles (measured): short 18.6-21.7 s policy +0.31 [-0.61,1.54] oracle 1.33; mid +0.27 [-0.04,0.59]; long 22.8-28.4 s +0.01 [-0.16,0.27], alerts 1.9%. (fixed-22 tercile table degenerate: ignore)
- Lead time: EXPLORATORY ONLY (defined via realized team stop, not usable causally). >10 laps +12.2 s hit 70% (n61); 6-10 laps -8.5 hit 7%; <=5 laps -17.0 hit 0%.
- Pit loss table re-confirmed: 3095 stops, 147 races, median 22.6 s.

## 6n. FIELD FEATURES (stride_field_features.py, 7 variants, pre-declared protocol) — VERIFIED, NEGATIVE
- Validation 2021-23 (pooled): C0 R2 .349, gain@18 -0.12 [-0.41,.14], gain@22 -0.03. C1 +field dR2 -0.027 [-0.046,-0.003]; C2 -0.086; C3 Tweedie -0.060; C4 small+field -0.002 [-0.064,.042]; C5 -0.059; C6 blend -0.009.
- SELECTED C4; passes rule: FALSE. Confirmatory train<=2023 -> test 2024-26: C0 R2 .391 gain@18 +0.80 [.31,1.41] gain@22 +0.37 [.07,.77]; C4 R2 .421 dR2 +0.030 [-0.033,.080], paired gain@18 -0.21 [-.53,.10], @22 -0.21 [-.48,.00]. VERDICT: KEEP C0; C4 exploratory only (do not cite its R2 as a result).
- Continuity train<=2022 -> 2023-26: C0 R2 .410 gain@18 +0.52 [.12,1.01]; @22 +0.22 [-.03,.56]; C1 R2 .397, no gain.
- Fixed pit loss, NO replacement-tyre correction. C0 gain is NEGATIVE in 2021-23 validation folds, positive only in later windows -> gain not stable across years. Disclose: 7 field variants attempted.

## 6o. SENSITIVITY + CAUSAL RULE (stride_sens.py, tau tuned on CORRECTED training value) — VERIFIED
- NOTE: the earlier -0.15 [-0.47,+0.14] (6m) came from tuning tau on UNCORRECTED train gain, then charging wear at test (objective mismatch). Superseded as the corrected-policy headline.
- Corrected-objective tuning: tau=6, only 4 alerts (measured) / 5 (fixed 22) in 1528 test stints (0.3%); policy +0.034 [0.00,+0.11] (x1 clipped), +0.048 (x0.5), +0.043 (x1 unclipped), +0.055 (x0.25); hit 75-80%; mean gain per alert +12.9 s (measured) / +11.3 s (22 s). Train gain at selection only +0.007. Interval lower bound 0 is a bootstrap artefact (many resamples contain no alert): NOT evidence of significance.
- Corrected oracle by correction strength (measured): x0 +1.023; x0.25 +0.849; x0.5 +0.705; x0.75 +0.584; x1 clipped +0.488 [0.24,0.81]; x1 unclipped +0.639. (fixed 22: +1.091, +0.905, +0.745, +0.610, +0.506, +0.674)
- Uncorrected tuning (x0): tau -4, 95 alerts, +0.194 [-0.13,+0.61] (measured); tau -2, 60 alerts, +0.220 [-0.03,+0.56] (22 s).
- Causal laps-remaining rule: with corrected selection m=0 chosen (rule never helps; paired 0). With uncorrected selection m=25: paired +0.006 [-0.12,+0.11] (measured), -0.037 [-0.17,+0.08] (22 s); 2023 +0.086 [0,0.20], 2024-26 -0.033 [-0.21,+0.11]. => NO support for a laps-remaining rule.
- Corrected lead-time bins: n=1, 3-4 alerts only -> uninformative. The earlier +12 s / 70% lead asymmetry is NOT supported after correction; do not cite as a finding.
- Offline-benchmark caveats to disclose: pit loss from test-race stops, actual next-stint compound, actual stint end.

## 6p. STORY FIGURES RUN (stride_story_figures.py) — VERIFIED
- LABEL AUDIT (computed from the parquet): closed-form rule (TyreLife >= p85[compound]-5) reproduces cliff_label with accuracy 1.0000 on ALL rows; AUROC of TyreLife/p85 = 0.9991 (test 2023-26); GBM on age+compound AUROC = 1.0000. => label is a deterministic function of age+compound. (Supersedes earlier 0.9986.)
- VALUE OF FORECAST ACCURACY: synthetic forecasts with iid noise at controlled R2 (optimistic) capture of uncorrected oracle: R2 .1 6% | .2 42% | .3 57% | .4 69% | .5 77% | .6 85% | .7 89% | .8 92% | .9 96% | 1.0 100%; corrected: 6/44/60/70/76/81/85/88/89/94%. REAL models at the same R2 capture far less: L0 (R2 .216) -4% / -21%; L1 (R2 .416) 20% / 4.5% (corrected tau 14, 2 alerts); L2 (R2 .410) 19% / 6.9% (corrected tau 6, 4 alerts). => R2 on remaining loss is a poor currency; real errors are persistent within a stint (not iid) and concentrated in the tail.
- CORRECTED-OBJECTIVE POLICY CASE STUDIES: all 4 alerts are in ONE race (2025 round 8), all at lap 41; gains corrected: HUL -16.3 s (stop 3 laps later), OCO +54.3 s, STR +6.2 s, TSU +7.3 s; pred S 29-34 s; 3 of 4 equal the corrected oracle (alert at the earliest decision row). => the +0.034 s/stint corrected gain is ONE EVENT, not independent evidence; likely pace management / traffic in that race rather than tyre wear (NOT verified). Race-cluster CIs are uninformative here. Do NOT present as a positive decision result.

## 6q. OTHER LOSSES: pit-stop execution (stride_other_losses.py, full run) — NULL for team effect
- 3,095 stops; 2023-26: 1,538 green-flag stops. Excess vs race median: SD 2.83 s; >2 s 15.3%, >3 s 10.2%, >5 s 5.7%. Mean positive excess 1.09 s/stop [0.95,1.25]; time lost to stops slower than race median 1.63 s per driver-race [1.38,1.89] (median 0.31, n=1023).
- CAUTION: positive-part tax is mechanical for any dispersion (0.4*SD ~ 1.1 s/stop); lap-time-derived loss includes traffic/measurement noise; NOT recoverable time and NOT comparable like-for-like with tyre regret (1.5 s/driver-race hindsight upper bound).
- Team means (s vs race median): Ferrari -0.08 [-0.35,+0.23], Mercedes +0.02, Racing Bulls +0.08, Red Bull +0.32, McLaren +0.44, Aston Martin +0.60 [0.14,1.17], Alpine +0.69, Williams +0.82, Haas +0.84, RB +0.97, AlphaTauri +0.98, Kick Sauber +0.99, Alfa Romeo +1.27 [0.64,2.00]. Persistence 2023-24 vs 2025-26 Spearman 0.00 (p=1.0, 9 teams). Team eta2 1.7% (chance mean 0.8%, 95th pct 1.5%). Stable by year (>3 s: 8.0-11.6%).
- => No team-specific, recoverable pit-execution effect shown. Added to paper as one paragraph in 5.4.

## 6r. LOSS SCREEN (stride_loss_screen.py v2; gap rebuilt from lap-end Time, 94% of laps) — size yes, team no
- v1 run was invalid (gap_to_leader_s empty -> 0% coverage, all zeros). Do not cite.
- Following penalty vs >=3 s: <0.5 s +0.462 [0.388,0.526]; 0.5-1 +0.317 [0.270,0.365]; 1-2 +0.147 [0.106,0.182]; 2-3 +0.053 [0.008,0.083].
- Per car-race 2023-26: mean 5.38 s [4.96,5.76], median 5.00, n=1300, 22.3% laps within 1 s. Criterion (a) PASS; (b) persistence rho +0.23 p=0.546 FAIL; (c) eta2 2.7% vs perm p95 1.8% nominal pass but team = car pace confound. => "large, non-team-specific loss"; NOT a team-decision finding.
- Teams: Red Bull 4.29 ... Kick Sauber 6.40.
- S2 pit-exit: 2,245 stops; 23.2% rejoin within 1 s [20.2,26.8]; loss 0.49 s/stop [0.43,0.55] -> (a) FAIL (lower bound <0.5); persistence rho -0.52 p=0.15; eta2 0.8% < p95 1.0%. Null. Not charged to policy (staying out can be equally congested).
- Added to paper as one paragraph in 5.4.

## 6s. TRAFFIC CONTAMINATION of S (stride_traffic_contamination.py) — NULL vs pre-declared bar
- Penalties (train<=2022): <0.5 s +0.493, 0.5-1 +0.372, 1-2 +0.170, 2-3 +0.043. 37,019 decision rows (lap>=41), 17,813 test (2023-26).
- Traffic share of S: 10.6% [8.8,12.5] (mean S 7.9 s, traffic 0.84 s); by S: <10 s 17.6%, 10-30 s 7.8%, >=30 s 6.6%. Bar (>=20%, CI lower >10%) NOT met.
- Forecast R2 (simplified LGBM, NOT comparable to frozen 0.41): S A 0.169 -> B 0.170 dR2 +0.002 [-0.014,+0.016]; S_tyre -0.002 [-0.020,+0.017]. Traffic term itself 0.31 vs -0.01 (expected: persistence).
- => tyre-attributed severity is not mainly traffic. One robustness sentence added to paper 5.4.

## 6t. RESULTS ADDED 2026-11-30 (all real data, all VERIFIED; Colab reproduced exit/openf1/story/sensor; others run in workspace on Path B parquet)
- ABSTRACT REPLICATION (stride_abstract_replication.py; onset = 2 consecutive green laps >1.5% over stint baseline [median green laps 3-7]): 908 stints with onset of 8,128; median reactive gap 5 laps (by year 2019 6, 2020 2, 2021 9, 2022 4, 2023 4, 2024 6, 2025 6, 2026 7). Team resources top3 median 4 (n=222) vs bottom3 6 (n=347), MWU p=0.0005; team-season medians (n=48) p=0.013 -> abstract's p=0.835 NOT reproduced. Onset-within-3-laps AUROC (LightGBM, train<=2022): pace only 0.788/0.742/0.826/0.793 (2023-26); +TyreLife 0.782/0.727/0.820/0.805. Positive rate 2.6%. Caveat: features are lap-time ratios to the same baseline that defines onset.
- EXIT COUNTERFACTUAL (1,148 stops, 63 races): hindsight gain per stop x0 0.43 [0.38,0.48], x1 0.92 [0.83,1.03], x2 1.48 [1.30,1.70]; H2 D=+0.02 [-0.02,+0.06]; team persistence Spearman -0.50 p=0.17 (9 teams).
- OPENF1 TELEMETRY (69 sessions, train 2023-24 10,161 rows -> test 2025-26 7,443 rows, 28 races): A 0.400; B +tele 0.391 (dR2 -0.009 [-0.119,+0.035]); C shuffled 0.398; T tele only 0.174.
- GAIN TEST (block F; S1 train<=2022, S2 train<=2023; 3 seeds): PIT18 +0.38..+0.63 s/stint (seed-0 CIs above 0, e.g. [+0.09,+0.89], [+0.05,+1.02]); PIT22 baseline +0.21 [-0.01,+0.55] / +0.30 [-0.15,+0.71]; physics +0.08 / +0.05 (CIs include 0). Per-year sign varies (2024 +0.92, 2026 -0.06 at 18 s). Before wear charge.
- CONFORMAL ALERTS (stride_conformal_alerts.py): LB coverage on target (0.89 vs 0.90 etc.) but ZERO alerts in all settings (PIT 22.6/18, alpha .2/.1/.05, both protocols).
- ENERGY CLIPPING (47 races 2025-26; 27 of 46 sessions matched; 6 circuits both years): flat share 0.138->0.328 (+0.190 [0.087,0.323]); losing-speed share 0.064->0.129 (+0.065 [0.026,0.098]); mean acc 3.43->2.79 (-0.645 [-1.125,-0.222]); E2 dR2 2026 +0.0135 [0.0074,0.0299], 2025 +0.0184 -> contaminates_2026 False. Yas Marina 2026 (session 11436) has no data yet.
- PHYSICS EXTRAPOLATION (stride_physics_extrapolation.py; 2 variants: LightGBM, ridge): standard split +0.036 [-0.029,+0.107] / +0.071 [-0.003,+0.141]; train mid-temp (28.7-45.7 C) -> hot/cold: -0.348 [-0.551,-0.198] / -0.495 [-0.835,-0.322].
- OLD METHOD TERMS (stride_old_methods.py; baseline R2 0.175 simplified): monotonic -0.013 [-0.046,+0.024]; compound GP prior +0.001 [-0.003,+0.005]; MC-dropout MLP -0.028 [-0.081,+0.066], 80% interval coverage 0.14.
- Paper (STRIDE_SSAC2027_paper302_v2.docx, 13 pages) contains all of the above (Section 4.3, 5.2, Table 0, Table 5, abstract rewritten).

## 6u. ADDED 2026-11-30 (evening) — VERIFIED, all real data
- POOLED GAIN TEST (stride_gain_pooled.py; per-stint gain averaged over 3 seeds, race-cluster bootstrap; BEFORE wear charge; tau tuned out-of-fold on training years):
  S1 train<=2022 test 2023-26 (1,528 stints, 68 races): PIT18 baseline +0.380 [+0.031,+0.837]; PIT18 physics +0.468 [+0.128,+0.926]; PIT22 baseline +0.209 [+0.016,+0.475]; PIT22 physics +0.082 [+0.009,+0.207].
  S2 train<=2023 test 2024-26 (1,027 stints, 46 races): PIT18 baseline +0.552 [+0.076,+1.091]; PIT18 physics +0.627 [+0.151,+1.264]; PIT22 baseline +0.302 [-0.079,+0.750]; PIT22 physics +0.053 [-0.034,+0.184].
  With the replacement-tyre wear charge the corrected gain is about +0.03 s/stint (indistinguishable from 0). Per-year sign varies (2024 +0.92, 2026 -0.06 at 18 s). Wording: real but small and conditional on a cheap stop.
- LEAD TIME OF THE ONSET WARNING (stride_leadtime.py; onset = 2 laps >1.5% over baseline; LightGBM trained <=2021, threshold set on 2022 to flag 3% of decision rows, frozen): test 2023-26: 2,689 stints, 447 with onset; reactive gap median 6 laps; flagged 159 (35.6%); median lead 11 laps before the stop; >=5 laps 91.8%, >=8 laps 71.1% of flagged; >=3 laps 100% BY CONSTRUCTION (decision rows end at onset; do not report); flagged among 2,242 stints without onset 13.5%. Warning in laps, not time saved.
- ENERGY CLIPPING, ALL CIRCUITS (stride_energy_allcircuits.py; 46 sessions, 20 circuits in both years; laps within 7% of session median, out-laps removed; Monaco=Monte Carlo): fa_flat 0.135->0.275 (+0.139 [0.095,0.193], 19 of 20 circuits up); fa_neg 0.055->0.119 (+0.063 [0.042,0.084], 17 of 20); fa_acc 3.409->2.983 (-0.427 [-0.691,-0.177], 16 of 20). Supersedes the 6-circuit E1 (0.138->0.328). The earlier 27-of-46 matching limit came from Path B covering only 17 (2025) and 9 (2026) races, not a matching bug. E2 contamination check (27 sessions) unchanged: 2026 dR2 +0.0135, 2025 +0.0184, contaminates_2026 False.
- Odd OpenF1 session: 2026 session_key 11731 'Kuala Lumpur' (2026-10-04) looks mislabelled; not used (not in both years). 2026 Yas Marina (11436) has no data yet.
- Paper: STRIDE_SSAC2027_paper302_v2.docx, 13 pages; abstract rewritten (opens on the reactive gap + STRIDE acronym); Table 0 (abstract claims vs status), Table 5 (everything tried).

## 6v. Leakage ablation (stride_ablate_priorlaps.py; GBM, 20-lap race-continuous windows, 22 features, train<=2022, test 2023-26)
- tyre_set_prior_laps: values 0-3, mean 0.66, corr with TyreLife 0.047 (not an age proxy).
- All 22 features AUROC 0.9836 (2023 .9855, 2024 .9835, 2025 .9812, 2026 .9837); WITHOUT tyre_set_prior_laps 0.9800 (.9813/.9830/.9750/.9805); full-window rows only (no padded history) 0.9745 (n=51,158).
- Interpretation: no single leaky input and no padding dependence; score still high because the 20-lap history lets a model infer tyre age and the label is a threshold on age. GBM, not the TCN; TCN 0.9462 single checkpoint not re-run.

## 6w. Headline claims chosen for the abstract (Nov 30)
- R2 0.42 vs 0.22 (tyre age); onset warning median 11 laps before the stop vs reactive gap 6; pre-declared stop rule +0.38 to +0.63 s/stint at 18 s (pooled intervals above 0). Methods "Evaluation design" paragraph: forward time split, leave-constructor-out AUROC 0.861 +/- 0.030 (12 constructors), leakage checks (3.3), reproducible scripts. At the 22.6 s pit loss the policy gain is NOT shown (+0.03 s after wear charge, small).

## 6x. Leakage ablation with race-cluster bootstrap (stride_ablate_ci.py, 69 test races, 1,000 resamples)
- All 22 features 0.9836 [0.9791, 0.9872]; without tyre_set_prior_laps 0.9800 [0.9751, 0.9843]; difference +0.0036 [+0.0019, +0.0056] (small but excludes zero); full-window rows only 0.9745 [0.9673, 0.9808].

## 6y. Figure 3 regenerated (Nov 30): TAU=6 forced in stride_story_figures.py (ONLY=CS TAU=6); reproduces the 4 alerts exactly: OCO +54.3, TSU +7.3, STR +6.2, HUL -16.3 (all 2025 R8, lap 41). The earlier figure used tau=10 (3 alerts, OCO +52.1) and disagreed with Section 6 / Table 4.

## 6z. TCN leakage ablation (Kaggle GPU run of stride_tcn_ablation.py; 3 seeds, train<=2022 / test 2023-26, n=24,163 sequences; race-grouped 15% val for early stopping)
- Checkpoint m12v3_pathB_v2.pt on this pipeline: holdout AUROC 0.9462 (reproduced exactly).
- All 22: seeds 0.9401/0.9382/0.9610 (mean 0.9464), 3-seed ensemble 0.9598 [0.9457,0.9732]. Without tyre_set_prior_laps: seeds 0.9334/0.9404/0.9543 (mean 0.9427), ensemble 0.9531 [0.9377,0.9676]. Difference +0.0067 [+0.0019,+0.0121].
- Note: this retrain's seed mean (0.946) is above the 0.935 [0.921,0.950] quoted in the label audit (different training recipe: race-grouped validation split); report both and do not mix them.

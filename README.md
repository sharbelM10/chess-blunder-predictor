# ♟️ Chess Blunder Predictor & ELO Scout

An end-to-end, explainable Machine Learning application that predicts **human blunder risk strictly before a move is played** and estimates **player ELO strength** across Lichess and Chess.com — powered by LightGBM, SHAP, Stockfish 19, and Streamlit.

Add screenshots after pushing to GitHub (recommended: 2 clean captures in assets/) -->

![Single Game Analysis](assets/single_game_analysis.png)
![Player Scouting Report](assets/player_scouting.png)
-->

---

## Key Capabilities

1. **Pre-Move Blunder Risk Prediction (Single-Game Mode)**
   * Estimates the probability of a human blunder ($\ge 20\%$ Win% drop) on every competitive position ($\ge 20\%$ Win% before moving) **using strictly pre-move information** — zero lookahead or target leakage.
   * Categorizes risk into four calibrated tiers: 🟢 Low (`0–10%`), 🟡 Elevated (`10–25%`), 🟠 High (`25–40%`), and 🔴 Critical (`40%+`).
   * Explains *why* any position is dangerous via local **SHAP TreeExplainer** attributions (time pressure, tactical tension, hanging pieces, evaluation volatility, rating gap).
2. **Guess the ELO (Game-Level Rating Estimation)**
   * Predicts White, Black, and Game-Average ratings from a single game with **zero rating inputs**, using 123 gameplay, opening-book, positional, and clock-discipline features.
   * Displays per-side and game-average SHAP feature contributions alongside official Lichess game accuracy and ECO opening book depth.
3. **Multi-Game Player Scouting (3, 5, or 10 Recent Games)**
   * Fetches recent games directly from **Lichess** or **Chess.com**, runs local **Stockfish 19** evaluation on unanalyzed games (with real-time progress tracking), and applies a **Two-Stage Ridge Calibration Layer** (`ScaleInv-5`) to undo single-game regression-to-the-mean bias at rating extremes.
   * Produces a chronological rating-trend chart and a multi-game averaged **SHAP Strengths & Weaknesses** scouting report.
4. **Cross-Platform Support**
   * Works seamlessly with Lichess game URLs/usernames, Chess.com usernames, and pasted PGNs, including empirical **Lichess ↔ Chess.com** rating scale conversion.

---

## System Architecture

The application keeps a lean **two-model core** plus a transparent 6-parameter linear calibration layer for multi-game scouting:

```text
PGN / Lichess API / Chess.com API
        │
        ▼
[ Stockfish 19 Engine ]  (skipped automatically when PGN already contains [%eval])
        │
        ├─────────────────────────────────────────────┐
        ▼                                             ▼
[ Move-Level Feature Pipeline ]              [ Game-Level Feature Pipeline ]
  (24 strict pre-move features)                (123 ELO-blind features + ECO book)
        │                                             │
        ▼                                             ▼
[ Model 1: LightGBM Classifier ]             [ Model 2: LightGBM Huber Regressor ]
  Pre-Move Blunder Risk + Local SHAP           Single-Game ELO (v3, 2D-Balanced) + SHAP
                                                      │
                                                      ▼  (Player Scouting: 3 / 5 / 10 games)
                                             [ ScaleInv-5 Ridge Calibrator ]
                                               De-shrinks rating extremes (R² = 0.845)
```

---

## Model 1: Pre-Move Blunder Risk Predictor

* **Problem Framing:** Binary classification predicting whether the player to move will lose $\ge 20\%$ Win Probability (derived from Stockfish centipawn evaluation via Lichess's logistic win-probability curve). Trained on **4,000 games (213,333 competitive moves, 6.53% base blunder rate)** and evaluated on **1,000 strictly unseen test games (54,516 moves, 6.67% base rate)**. Positions where the player already has $<20\%$ Win% before moving are excluded to avoid trivial garbage-time labels.
* **Leakage Prevention & Feature Selection:** All 24 features are computed strictly from the board state and clock *before* the move is played (`fen_before`, `clock_before_sec`, `opponent_clock_sec`, `eval_momentum_2`, `eval_volatility_4`, `eval_material_gap`, legal captures, hanging/attacked pieces, recent blunder history). Redundant/noisy features (`base_time_sec`, `increment_sec`, `is_check`, `pinned_pieces`) were pruned during ablation, and train/test splits are strictly grouped by `game_id` (`GroupKFold`).
* **Calibration & Cross-Platform Mapping:** Raw LightGBM probabilities achieved **Train OOF ECE = `0.00071`** and **Test ECE = `0.00103`**, requiring no post-hoc Platt/Isotonic distortion. Because the classifier uses player ratings trained on Lichess, Chess.com ratings are converted to the equivalent Lichess scale prior to inference.

| Metric (1,000 Unseen Test Games · 54,516 Moves) | Dummy Baseline | **LightGBM Blunder v1** | Improvement |
| :--- | :---: | :---: | :---: |
| **ROC-AUC** | 0.500 | **0.833** | +0.333 |
| **PR-AUC (Average Precision)** | 0.067 | **0.270** | **4.04× base rate** |
| **Log Loss** | 0.245 | **0.195** | -20.4% |
| **Brier Score** | 0.0622 | **0.0545** | **+12.4% Brier Skill** |
| **Calibration Error (10-bin ECE)** | 0.0014 | **0.0010** | Well-calibrated raw |

---

## Model 2: ELO Estimation & Multi-Game Scouting — Engineering Journey

Building an ELO predictor that generalizes accurately from 500-rated beginners to 2300+ masters across two different platforms surfaced three classic real-world ML failure modes. Below is how each was diagnosed and solved empirically.

### 1. Feature Engineering (123 ELO-Blind Features)
No rating metadata is ever fed to the ELO model. Each game yields two symmetric rows (White and Black) combining player features (`p_*`), opponent-mirrored features (`o_*`), and shared game context (`g_*`):
* **Accuracy & Error Profile:** Official Lichess game accuracy (**50% volatility-weighted + 50% harmonic mean**), capped ACPL (`|eval| < 500`), unfiltered all-moves ACPL, Win% loss percentiles (`p75`, `p90`, `max`), top-engine proxy rates, and blunder/mistake/inaccuracy rates.
* **Opening Book & Phase Splits:** Exact opening depth matched against the **~3,800-line Lichess ECO opening book**, who left book first, castling timing, minor piece development by move 10, early queen moves, and phase-specific Win% loss (opening, middlegame, structural endgame with $\le 6$ minor/major pieces).
* **Tactical & Positional Markers:** Engine-verified missed free captures (mutual blindness), leaving pieces hanging, missed forced mates (1–3), punishing opponent blunders, center control, active piece mobility, doubled/isolated pawns, rooks on open files, castled king pawn shield, and playing on in hopelessly lost positions (`lost_pos_rate`).
* **Clock Discipline:** Normalized think times relative to base clock (`opening`, `middlegame`, `mid_to_open_think_ratio`), fast-move and deep-think rates, time-trouble rate, and correlation between think time and positional complexity.

### 2. Fixing "Garbage-Time" Accuracy Inflation (`v2 → v3`)
Using a naive arithmetic mean of per-move accuracy inflated weak players' scores (e.g., showing `81.1%` accuracy for a ~480-rated player who kept playing 20 quiet moves after hanging a queen) because flat, already-lost positions incur ~0% additional Win% loss.
* **Fix:** Implemented Lichess's official volatility-weighted + harmonic game accuracy alongside `lost_pos_rate` and stratified `<1200` into `<950` and `950–1199` buckets across **26,500 stratified games (53,000 rows)**.
* **Impact:** Low-ELO game accuracy dropped to realistic levels (`81.1% → 59.3%` on ~480-rated Chess.com games), and `<1200` MAE dropped sharply (`271.7 → 249.5` in 1D-balanced v3).

### 3. Diagnosing & Neutralizing Time-Control Shortcut Learning (2D Reweighting)
SHAP inspection on Chess.com players exposed severe **shortcut learning**: raw `g_base_time_sec` was the #3 feature by gain (`6.64%`), awarding **+144 Lichess ELO** to fast-clock beginners and penalizing `10m` Rapid players by **-110 Lichess ELO**.
* **Root Cause:** Lichess's analyzed game archive has massive lobby-level ELO skew across time controls:

| Time-Control Pool | Training Rows | Raw Mean ELO (Lichess Skew) | 2D-Weighted Mean ELO |
| :--- | :---: | :---: | :---: |
| **Bullet (`<3m`)** | 11,166 | 1512.7 | **1640.4** |
| **Fast Blitz (`3m`)** | 15,096 | 1800.6 | **1650.5** |
| **Slow Blitz (`5m`)** | 11,002 | 1333.7 | **1622.6** |
| **Rapid (`10m+`)** | 15,736 | 1451.0 | **1623.5** |

* **Ablation (Drop vs. Reweight):** Completely dropping `g_base_time_sec` and `g_increment_sec` hurt 5-fold CV by **+11.1 MAE** (`248.8 → 259.9`) and introduced `-64.4` OOF bias on Bullet games because fast time controls legitimately produce higher ACPL at the same skill level.
* **Fix:** Applied **2D Balanced Sample Weights (`6 ELO buckets × 4 Time-Control pools`)** so $P(\text{ELO} \mid \text{TC})$ is uniform across all time controls while retaining valid `TC × ACPL` interactions. `g_base_time_sec` gain dropped by more than half (`6.64% → 2.87%`), and Huber Loss ($\alpha=200$) outperformed L2 and linear baselines:

| Single-Game Model (5-Fold Group CV / Locked Test = 1,000 Unseen Games) | MAE | RMSE | MedAE | $R^2$ | Within ±200 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Dummy Baseline — Median ELO (CV) | 431.4 | 506.8 | 413.0 | -0.003 | 23.5% |
| Ridge Regression — 115 features (CV) | 287.8 | 357.6 | 251.1 | +0.501 | 40.8% |
| **LightGBM Huber v3 (2D-Balanced, 123 feats) — CV OOF (53K rows)** | **248.5** | **310.9** | **211.4** | **+0.623** | **47.6%** |
| **LightGBM Huber v3 — Locked Test (Player-Level)** | **246.3** | **313.7** | **201.8** | **+0.454** | **49.5%** |
| **LightGBM Huber v3 — Locked Test (Game Average)** | **237.0** | **301.9** | **195.1** | **+0.478** | **51.6%** |

### 4. Breaking the Single-Game Shrinkage Ceiling: Two-Stage `ScaleInv-5` Ridge Calibration
Even after averaging 5–10 games, single-game ELO models exhibit systematic **regression-to-the-mean (attenuation bias)** at rating extremes: because a single game has high variance $\text{Var}(\varepsilon)$, any optimal single-game predictor shrinks predictions toward the training mean ($\mu \approx 1631$) by a factor $k < 1$. Averaging $N$ predictions reduces variance, **but preserves the exact same shrinkage bias $k$** (`+299` bias on `<950`, `-289` bias on `2100+`).

To fix this cleanly without adding a heavy third tree model, we collected **900 strictly unseen players** (4,500 games from Lichess `2024-05`, 150 per ELO bucket, zero overlap with `v3` training/test) and benchmarked multi-game meta-models in 5-fold Stratified CV:

| Multi-Game Scouting Model (900 Unseen Players, 5-Fold OOF) | 5g MAE | 5g MedAE | 5g $R^2$ | 5g ±200 | 3g-Transfer $R^2$ | Complexity |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| Baseline — Uncalibrated `v3` (50/50 Mean + Median) | 211.3 | 197.2 | +0.762 | 50.7% | +0.731 | Heuristic |
| Pure Player LightGBM (101 aggregated gameplay features) | 198.1 | 161.9 | +0.762 | 59.1% | — | Heavy GBDT |
| Hybrid Stacking LightGBM (110 gameplay + `v3` features) | 160.7 | 133.9 | +0.845 | 68.7% | — | Heavy GBDT |
| **ScaleInv-5 Ridge Calibrator (Deployed)** | **161.6** | **137.5** | **+0.845** | **65.7%** | **+0.797** | **6 linear params** |

**Occam's Razor Insight:** Over 85% of the 110-feature LightGBM stacker's gain came from `v3`'s own prediction distribution. A transparent **5-feature scale-invariant Ridge Regression** (`v3_gavg_mean`, `v3_gavg_median`, `v3_side_mean`, `v3_side_median`, `v3_gavg_std`, $\alpha = 1.51$) matched the 110-feature tree model (`R² = 0.845`), transfers seamlessly across 3, 5, and 10 games (avoiding sample-size-dependent `min`/`max` features), and mathematically recovers the inverse shrinkage factor (total slope $= 1.45$, anchored at fixed point $\approx 1631$ Lichess ELO):

```text
ELO_cal = -733.55 + 1.0390·gavg_mean + 0.2040·gavg_median + 0.4630·side_mean - 0.2562·side_median - 0.0295·gavg_std
```

#### Bucket-by-Bucket Impact (900 Unseen Players, 5 Games Each)

| Actual ELO Bucket | $N$ | Baseline MAE / Bias | **ScaleInv-5 Ridge MAE / Bias** | **Ridge Within ±200** |
| :--- | :---: | :---: | :---: | :---: |
| **`<950`** | 150 | 299.0 / +299.0 | **146.3 / +78.0** | **70.7%** |
| **`950–1199`** | 150 | 243.2 / +237.6 | **182.8 / +102.4** | **60.0%** |
| **`1200–1499`** | 150 | 157.0 / +128.2 | **158.7 / +61.6** | **67.3%** |
| **`1500–1799`** | 150 | 118.3 / -26.1 | **152.6 / -38.9** | **63.3%** |
| **`1800–2099`** | 150 | 160.2 / -146.9 | **157.3 / -85.1** | **68.7%** |
| **`2100+`** | 150 | 290.2 / -289.0 | **171.7 / -118.8** | **64.0%** |

---

## Project Structure

```text
├── app.py                         # Streamlit interactive web application
├── src/
│   ├── features.py                # Move-level pre-move feature engineering (Blunder model)
│   ├── train.py                   # Blunder classifier training & evaluation
│   ├── predict.py                 # PGN parsing, move-level inference, SHAP, platform ELO mapping
│   ├── elo_features.py            # 123 game-level ELO-blind features & ECO opening book loader
│   ├── build_elo_dataset.py       # Stratified zst streaming pipeline from Lichess monthly archives
│   ├── train_elo.py               # 2D-balanced LightGBM Huber training & locked-test evaluation
│   ├── train_player_calibrator.py # ScaleInv-5 Ridge multi-game calibration layer training
│   ├── elo_predict.py             # Game-level & multi-game player ELO inference + SHAP drivers
│   ├── engine.py                  # Local Stockfish UCI integration with progress callbacks
│   └── sources.py                 # Lichess & Chess.com public API clients
├── models/
│   ├── lgbm_elo_v3.joblib         # Trained 2D-balanced LightGBM ELO regressor (123 features)
│   ├── elo_metadata_v3.json       # Feature schema, CV/test metrics, gain breakdown
│   ├── player_calibrator_v3.json  # ScaleInv-5 Ridge linear calibration weights
│   └── ...                        # Blunder LightGBM model & metadata
├── data/
│   └── eco_openings.json          # Cached Lichess ECO opening lines (~3,800 lines)
├── engines/                       # Place local Stockfish binary here (gitignored)
└── requirements.txt
```

---

## Quickstart

### 1. Clone & Install Dependencies
```bash
git clone https://github.com/sharbelM10/chess-blunder-predictor
cd chess-blunder-predictor
python -m venv .venv

# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Optional: Add Stockfish for Unanalyzed Games
Pre-analyzed Lichess games run instantly without an engine. To analyze arbitrary Chess.com games or unanalyzed PGNs, download [Stockfish](https://stockfishchess.org/download/) and place the executable inside the `engines/` folder (auto-detected by `src/engine.py`).

### 3. Launch the Web App
```bash
streamlit run app.py
```

### 4. Reproducing the Training Pipeline (Optional)
```bash
# Build 26,500-game stratified ELO dataset from Lichess monthly archives
python src/build_elo_dataset.py

# Train 2D-balanced LightGBM Huber ELO model
python src/train_elo.py

# Fit ScaleInv-5 Ridge multi-game calibrator
python src/train_player_calibrator.py
```

---

## Future Work

* **Multi-PV Position Sharpness ("Only-Move" Rate):** Lichess PGN archives only expose 1-PV evaluations. Computing the gap between the top engine move and the second-best move (`eval_1 - eval_2`) would directly measure tactical difficulty — distinguishing a forced recapture from finding a subtle only-move.
* **Single-Game Uncertainty Intervals:** Training complementary LightGBM quantile regressors (`objective="quantile"`, $\tau \in \{0.25, 0.75\}$) to display calibrated confidence intervals alongside single-game point estimates.
* **Sequence / Policy Modeling:** Combining tabular SHAP interpretability with move-sequence neural embeddings (e.g., Maia-style human move-matching scores) to capture awkward, non-blunder inaccuracies that 1-PV centipawn loss misses.
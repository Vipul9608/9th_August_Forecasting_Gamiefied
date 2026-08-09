# Signal Hunt — Gamified Forecasting Dashboard

An interactive Streamlit dashboard over `simulated_financial_forecasting_data.csv`.

## Run it

```bash
pip install -r requirements.txt
streamlit run app.py
```

Then upload the CSV in the sidebar, or place a file named
`simulated_financial_forecasting_data.csv` next to `app.py` and it will load automatically.

## The five tabs

| Tab | What it does |
|---|---|
| 📊 Overview | Metric cards, correlation heatmap, distribution explorer (histogram + marginal box), scatter matrix coloured by target quartile |
| 🕵️ Signal Hunt | Game 1 — rate how predictive you think each feature is, then see guesses vs reality in a grouped bar chart. Scored, tiered, with a personal best |
| 🎯 Predict | Six sliders, a `sales` on/off toggle, a Predict button, gauge indicator, and a prediction interval that widens honestly when `sales` is removed |
| 🥊 Beat the Model | Game 2 — guess a hidden test row's target and beat the model's error. Streaks, scoreboard, cumulative-error race chart |
| 🔬 Model Lab | Pick any model and any feature subset. Metrics shown as deltas vs a mean-prediction baseline, plus predicted-vs-actual, residuals, importances, and a session leaderboard |

## Why the app is built this way

Verified against the data:

- `sales` correlates with `target_sales` at **r = 0.985**; the fit is roughly
  `target_sales ≈ 0.596 × sales`, giving **R² = 0.970 from that column alone**.
- The five macro indicators carry **no signal** — residual regression adjusted
  R² = **−0.001**, F-test p = **0.55**, **0 of 5** significant at p < 0.05.
- A macro-only model scores **R² = −0.006** against a mean-baseline of −0.001.

So the dashboard makes that discovery the game rather than hiding it behind a
"97% accurate" badge. Measured behaviour of the `sales` toggle:

| Feature set | Best test R² | Prediction interval width |
|---|---|---|
| All six features | 0.974 | 8.8% of target range |
| Macro only (5 features) | −0.006 | 54% of target range |

There is no time column, so nothing here is a genuine forecast — it is a
cross-sectional regression. Real forecasting would need a time index, entity
identifiers, and true leading indicators lagged to what was knowable at
prediction time.

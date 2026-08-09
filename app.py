"""
Signal Hunt — an interactive, gamified dashboard over simulated_financial_forecasting_data.csv

Design note
-----------
This dataset contains one feature (`sales`) that is essentially a rescaling of the
target (r = 0.985, target ~= 0.596 * sales, R2 = 0.970 from that column alone) and
five macroeconomic features that carry no measurable signal (residual regression
adjusted R2 = -0.001, F-test p = 0.55, 0/5 features significant).

The app is therefore built to make that discovery the point of the experience rather
than to hide it behind an impressive-looking accuracy badge.

Run with:  streamlit run app.py
"""

import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# --------------------------------------------------------------------------------------
# Constants & page config
# --------------------------------------------------------------------------------------

SEED = 42
np.random.seed(SEED)

TARGET = "target_sales"
LEAKY = "sales"
MACRO = [
    "market_indicator_1",
    "market_indicator_2",
    "gdp_growth",
    "unemployment_rate",
    "inflation_rate",
]
ALL_FEATURES = [LEAKY] + MACRO
DEFAULT_PATH = "simulated_financial_forecasting_data.csv"

# One palette used across every chart in the app.
PALETTE = {
    "primary": "#2E86AB",
    "accent": "#F6511D",
    "good": "#1B998B",
    "warn": "#FFB400",
    "muted": "#8D99AE",
    "dark": "#1D3557",
}
SEQ = [PALETTE["primary"], PALETTE["accent"], PALETTE["good"], PALETTE["warn"], PALETTE["dark"]]

# Streamlit renamed `use_container_width` to `width="stretch"` (the old kwarg is
# deprecated and slated for removal). Detect the installed version once and use
# whichever keyword this install accepts, so the app runs clean on old and new alike.
_ST_VER = tuple(int(p) for p in st.__version__.split(".")[:2])
WIDE = {"width": "stretch"} if _ST_VER >= (1, 49) else {"use_container_width": True}

st.set_page_config(
    page_title="Signal Hunt — Forecasting Dashboard",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded",
)


# --------------------------------------------------------------------------------------
# Session state — guarded initialisation so Streamlit reruns never wipe scores
# --------------------------------------------------------------------------------------

def init_state():
    defaults = {
        "hunt_played": False,        # has the Signal Hunt been submitted at least once
        "hunt_best": None,           # best (lowest) total error achieved
        "hunt_last": None,           # dict holding the most recent round's detail
        "btm_rounds": [],            # list of dicts, one per Beat the Model round
        "btm_current": None,         # the row currently in play
        "btm_streak": 0,             # current consecutive player wins
        "btm_best_streak": 0,
        "lab_leaderboard": [],       # list of dicts: subset tried + resulting R2
        "predict_result": None,      # last prediction payload
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


init_state()


# --------------------------------------------------------------------------------------
# Data loading
# --------------------------------------------------------------------------------------

@st.cache_data(show_spinner=False)
def load_data(file_bytes=None):
    """Load from an uploaded buffer if given, else from the local default path."""
    if file_bytes is not None:
        return pd.read_csv(file_bytes)
    return pd.read_csv(DEFAULT_PATH)


@st.cache_data(show_spinner=False)
def split_data(df: pd.DataFrame):
    """One canonical 80/20 split reused everywhere, so every tab talks about the same rows."""
    train_idx, test_idx = train_test_split(df.index, test_size=0.20, random_state=SEED)
    return list(train_idx), list(test_idx)


@st.cache_resource(show_spinner=False)
def train_model(model_name: str, feature_key: str, _df: pd.DataFrame):
    """
    Train one model on one feature subset and return it with its test metrics.

    `feature_key` is a comma-joined string rather than a list because cache_resource
    needs hashable arguments. `_df` is underscore-prefixed so Streamlit skips hashing
    the whole frame on every call.
    """
    features = feature_key.split(",")
    train_idx, test_idx = split_data(_df)

    X_tr, y_tr = _df.loc[train_idx, features], _df.loc[train_idx, TARGET]
    X_te, y_te = _df.loc[test_idx, features], _df.loc[test_idx, TARGET]

    builders = {
        "Linear Regression": lambda: Pipeline(
            [("scale", StandardScaler()), ("model", LinearRegression())]
        ),
        "Ridge": lambda: Pipeline(
            [("scale", StandardScaler()), ("model", Ridge(alpha=1.0))]
        ),
        "Random Forest": lambda: RandomForestRegressor(
            n_estimators=200, random_state=SEED, n_jobs=-1
        ),
        "Gradient Boosting": lambda: GradientBoostingRegressor(
            n_estimators=200, random_state=SEED
        ),
    }

    model = builders[model_name]()
    model.fit(X_tr, y_tr)
    pred = model.predict(X_te)

    metrics = {
        # np.sqrt rather than squared=False, which is removed in recent scikit-learn.
        "rmse": float(np.sqrt(mean_squared_error(y_te, pred))),
        "mae": float(mean_absolute_error(y_te, pred)),
        "r2": float(r2_score(y_te, pred)),
        "resid_std": float(np.std(y_te - pred)),
        "features": features,
    }
    return model, metrics


@st.cache_data(show_spinner=False)
def baseline_metrics(_df: pd.DataFrame):
    """Predict the training mean for every test row. The bar every model must clear."""
    train_idx, test_idx = split_data(_df)
    y_tr, y_te = _df.loc[train_idx, TARGET], _df.loc[test_idx, TARGET]
    pred = np.full(len(y_te), y_tr.mean())
    return {
        "rmse": float(np.sqrt(mean_squared_error(y_te, pred))),
        "mae": float(mean_absolute_error(y_te, pred)),
        "r2": float(r2_score(y_te, pred)),
        "mean": float(y_tr.mean()),
    }


# --------------------------------------------------------------------------------------
# Sidebar — data source, player stats, honesty disclosure
# --------------------------------------------------------------------------------------

st.sidebar.title("🎯 Signal Hunt")
st.sidebar.caption("A dashboard that lets you find out what this data actually contains.")

uploaded = st.sidebar.file_uploader("Upload the CSV", type=["csv"])

try:
    df = load_data(uploaded)
except FileNotFoundError:
    st.error(
        f"No data loaded. Upload a CSV in the sidebar, or place **{DEFAULT_PATH}** "
        "in the same folder as `app.py` and reload."
    )
    st.stop()
except Exception as exc:
    st.error(f"Could not read that file: {exc}")
    st.stop()

# Validate the schema before anything downstream assumes it.
missing = [c for c in ALL_FEATURES + [TARGET] if c not in df.columns]
if missing:
    st.error(f"The file is missing expected column(s): {', '.join(missing)}")
    st.stop()

train_idx, test_idx = split_data(df)
base = baseline_metrics(df)

st.sidebar.divider()
st.sidebar.subheader("Your stats")

col_a, col_b = st.sidebar.columns(2)
col_a.metric("Hunt best", f"{st.session_state.hunt_best:.0f}" if st.session_state.hunt_best is not None else "—")
col_b.metric("Best streak", st.session_state.btm_best_streak)

rounds = st.session_state.btm_rounds
wins = sum(1 for r in rounds if r["player_win"])
col_c, col_d = st.sidebar.columns(2)
col_c.metric("Rounds played", len(rounds))
col_d.metric("Rounds won", wins)

st.sidebar.divider()
with st.sidebar.expander("ℹ️ About this data — read this"):
    st.markdown(
        """
**This is simulated data, and it does not support a real forecast.**

- `target_sales` is essentially a **rescaling of `sales`** — the fitted relationship
  is roughly `target_sales ≈ 0.596 × sales`, and that one column alone explains
  **97%** of the target. That is arithmetic, not economics.
- The five macro indicators are **noise**. Regressing the leftover variation on all
  five gives an adjusted R² of **−0.001** with an F-test p-value of **0.55**, and
  **none** of the five reaches significance.
- There is **no time column**, so nothing here is a forecast. It is a cross-sectional
  regression: predicting one column from others in the same row.

**Real forecasting would need:** a time index (to have a future to predict into, and
to allow honest chronological backtesting), entity identifiers such as region, store
or product line, and genuine leading indicators — price, promotions, marketing spend,
inventory — lagged to what was actually knowable at prediction time.
"""
    )

st.sidebar.divider()
if st.sidebar.button("🔄 Reset all progress", **WIDE):
    for key in ["hunt_played", "hunt_best", "hunt_last", "btm_rounds",
                "btm_current", "btm_streak", "btm_best_streak",
                "lab_leaderboard", "predict_result"]:
        del st.session_state[key]
    init_state()
    st.rerun()


# --------------------------------------------------------------------------------------
# Header
# --------------------------------------------------------------------------------------

st.title("🎯 Signal Hunt")
st.markdown(
    "**Six features. One of them is the target wearing a disguise. Five are noise.** "
    "Play through the tabs and prove it to yourself."
)

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    ["📊 Overview", "🕵️ Signal Hunt", "🎯 Predict", "🥊 Beat the Model", "🔬 Model Lab"]
)


# ======================================================================================
# TAB 1 — OVERVIEW
# ======================================================================================

with tab1:
    st.subheader("What's in the file")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Rows", f"{len(df):,}")
    m2.metric("Features", len(ALL_FEATURES))
    m3.metric("Target mean", f"{df[TARGET].mean():,.1f}")
    m4.metric("Target std dev", f"{df[TARGET].std():,.1f}")

    st.divider()

    left, right = st.columns([1, 1])

    with left:
        st.markdown("#### Correlation heatmap")
        corr = df.corr()
        fig = px.imshow(
            corr,
            text_auto=".2f",
            color_continuous_scale="RdBu_r",
            zmin=-1,
            zmax=1,
            aspect="auto",
        )
        fig.update_layout(height=480, margin=dict(l=10, r=10, t=30, b=10))
        st.plotly_chart(fig, **WIDE)

        tc = corr[TARGET].drop(TARGET)
        strongest = tc.abs().idxmax()
        n_weak = int((tc.abs() < 0.05).sum())
        st.caption(
            f"Read the **{TARGET}** row. One feature — `{strongest}` — sits at "
            f"r = {tc[strongest]:.3f}. The other {n_weak} all fall below |r| = 0.05, which is "
            "the range you would expect from columns generated independently of the target. "
            "The signal is not distributed across these features; it is concentrated in one, "
            "and that one is a rescaling of the target itself."
        )

    with right:
        st.markdown("#### Distribution explorer")
        col_choice = st.selectbox("Pick a column", list(df.columns), index=len(df.columns) - 1)
        fig = px.histogram(
            df,
            x=col_choice,
            marginal="box",
            nbins=45,
            color_discrete_sequence=[PALETTE["primary"]],
        )
        fig.update_layout(height=430, margin=dict(l=10, r=10, t=30, b=10), bargap=0.02)
        st.plotly_chart(fig, **WIDE)

        d = df[col_choice].describe()
        st.caption(
            f"mean {d['mean']:,.2f} · std {d['std']:,.2f} · "
            f"min {d['min']:,.2f} · max {d['max']:,.2f}"
        )

    st.divider()
    st.markdown("#### Scatter matrix, coloured by target quartile")
    st.caption(
        "If a feature predicts the target, its quartile colours will separate along that "
        "feature's axis. Watch how only one column shows any separation at all."
    )

    plot_df = df.copy()
    plot_df["Target quartile"] = pd.qcut(
        plot_df[TARGET], 4, labels=["Q1 (low)", "Q2", "Q3", "Q4 (high)"]
    )
    fig = px.scatter_matrix(
        plot_df,
        dimensions=ALL_FEATURES,
        color="Target quartile",
        color_discrete_sequence=SEQ,
        opacity=0.5,
    )
    fig.update_traces(diagonal_visible=False, marker=dict(size=3))
    fig.update_layout(height=760, margin=dict(l=10, r=10, t=30, b=10))
    st.plotly_chart(fig, **WIDE)


# ======================================================================================
# TAB 2 — SIGNAL HUNT
# ======================================================================================

with tab2:
    st.subheader("🕵️ Signal Hunt")
    st.markdown(
        "Before you look at any correlation: **how strongly do you think each feature "
        "predicts `target_sales`?** Score each from 0 (pure noise) to 100 (perfect predictor). "
        "Commit to your guesses, then see the truth."
    )

    with st.form("signal_hunt_form"):
        guess_cols = st.columns(3)
        guesses = {}
        for i, feature in enumerate(ALL_FEATURES):
            with guess_cols[i % 3]:
                guesses[feature] = st.slider(feature, 0, 100, 50, key=f"guess_{feature}")
        submitted = st.form_submit_button("🔍 Reveal the truth", type="primary", **WIDE)

    if submitted:
        # True "predictiveness" is |r| rescaled to the same 0-100 scale as the guesses.
        truth = {f: abs(df[f].corr(df[TARGET])) * 100 for f in ALL_FEATURES}
        errors = {f: abs(guesses[f] - truth[f]) for f in ALL_FEATURES}
        total_error = sum(errors.values())

        st.session_state.hunt_played = True
        st.session_state.hunt_last = {
            "guesses": guesses, "truth": truth, "errors": errors, "total": total_error
        }
        if st.session_state.hunt_best is None or total_error < st.session_state.hunt_best:
            st.session_state.hunt_best = total_error

    if st.session_state.hunt_played and st.session_state.hunt_last:
        res = st.session_state.hunt_last
        total_error = res["total"]

        st.divider()

        # Tiering: maximum possible error across six features on a 0-100 scale is 600.
        if total_error < 60:
            tier, emoji, colour = "Quant", "🏆", PALETTE["good"]
        elif total_error < 140:
            tier, emoji, colour = "Signal Sniper", "🎯", PALETTE["primary"]
        elif total_error < 240:
            tier, emoji, colour = "Getting Warm", "🌡️", PALETTE["warn"]
        else:
            tier, emoji, colour = "Noise Blind", "🙈", PALETTE["accent"]

        s1, s2, s3 = st.columns(3)
        s1.metric("Total error", f"{total_error:.0f}", help="Sum of absolute gaps. Lower is better.")
        s2.metric("Your rank", f"{emoji} {tier}")
        s3.metric("Personal best", f"{st.session_state.hunt_best:.0f}")

        # Accuracy as a completion bar: 0 error = full bar.
        accuracy = max(0.0, 1 - total_error / 600)
        st.progress(accuracy, text=f"Calibration score: {accuracy:.0%}")

        if tier == "Quant":
            st.balloons()

        chart_df = pd.DataFrame(
            {
                "feature": ALL_FEATURES * 2,
                "value": [res["guesses"][f] for f in ALL_FEATURES]
                + [res["truth"][f] for f in ALL_FEATURES],
                "series": ["Your guess"] * 6 + ["Reality (|r| × 100)"] * 6,
            }
        )
        fig = px.bar(
            chart_df,
            x="feature",
            y="value",
            color="series",
            barmode="group",
            color_discrete_sequence=[PALETTE["muted"], PALETTE["accent"]],
        )
        fig.update_layout(
            height=440,
            yaxis_title="Predictive strength (0–100)",
            xaxis_title="",
            margin=dict(l=10, r=10, t=30, b=10),
            legend=dict(orientation="h", y=1.12, x=0),
        )
        st.plotly_chart(fig, **WIDE)

        st.error(
            "**The blunt version.** Five of these six features are statistically "
            "indistinguishable from random noise — regress the target's leftover variation "
            "on all five and you get an adjusted R² of −0.001 with an F-test p-value of 0.55. "
            "Not one of them reaches significance. The sixth, `sales`, is not a predictor in "
            "any meaningful sense either: it is the target itself, rescaled by roughly 0.596. "
            "A model built on this data is not forecasting anything. It is dividing by 1.68."
        )

        with st.expander("See the exact numbers"):
            detail = pd.DataFrame(
                {
                    "feature": ALL_FEATURES,
                    "your guess": [res["guesses"][f] for f in ALL_FEATURES],
                    "reality": [round(res["truth"][f], 2) for f in ALL_FEATURES],
                    "your error": [round(res["errors"][f], 2) for f in ALL_FEATURES],
                    "signed r": [round(df[f].corr(df[TARGET]), 4) for f in ALL_FEATURES],
                }
            ).sort_values("reality", ascending=False)
            st.dataframe(detail, **WIDE, hide_index=True)


# ======================================================================================
# TAB 3 — PREDICT
# ======================================================================================

with tab3:
    st.subheader("🎯 Make a prediction")

    include_sales = st.toggle("Include `sales` as a feature", value=True)
    st.caption(
        "Leave this **on** and the model will look almost perfect — because `sales` is a "
        "rescaled copy of the target. Switch it **off** and the model has only the five "
        "macro indicators to work with. That is the honest test."
    )

    active_features = ALL_FEATURES if include_sales else MACRO
    model_name = st.selectbox(
        "Model", ["Ridge", "Linear Regression", "Random Forest", "Gradient Boosting"]
    )
    model, metrics = train_model(model_name, ",".join(active_features), df)

    st.divider()
    left, right = st.columns([1, 1])

    with left:
        st.markdown("#### Set the inputs")
        inputs = {}
        for feature in active_features:
            lo, hi = float(df[feature].min()), float(df[feature].max())
            med = float(df[feature].median())
            inputs[feature] = st.slider(
                feature, lo, hi, med, step=(hi - lo) / 200, key=f"pred_{feature}"
            )

        if not include_sales:
            st.info(
                "👆 Try it: drag all five of these sliders from one extreme to the other, "
                "hit Predict each time, and watch how little the number moves."
            )

        predict_clicked = st.button("🎯 Predict", type="primary", **WIDE)

    if predict_clicked:
        with st.spinner("Running the model..."):
            X_new = pd.DataFrame([inputs])[active_features]
            point = float(model.predict(X_new)[0])
            # A 95%-style interval from the spread of test-set residuals.
            margin = 1.96 * metrics["resid_std"]
            st.session_state.predict_result = {
                "point": point,
                "low": point - margin,
                "high": point + margin,
                "margin": margin,
                "include_sales": include_sales,
                "model_name": model_name,
                "r2": metrics["r2"],
            }

    with right:
        result = st.session_state.predict_result
        if result is None:
            st.markdown("#### Result")
            st.info("Set your inputs and press **Predict**.")
        else:
            st.markdown("#### Result")
            t_min, t_max = float(df[TARGET].min()), float(df[TARGET].max())
            t_mean = float(df[TARGET].mean())

            fig = go.Figure(
                go.Indicator(
                    mode="gauge+number+delta",
                    value=result["point"],
                    delta={"reference": t_mean, "valueformat": ",.0f"},
                    number={"valueformat": ",.0f"},
                    title={"text": f"Predicted {TARGET}<br><span style='font-size:0.8em'>vs dataset mean</span>"},
                    gauge={
                        "axis": {"range": [t_min, t_max]},
                        "bar": {"color": PALETTE["primary"]},
                        "steps": [
                            {"range": [t_min, t_mean], "color": "#EAF2F8"},
                            {"range": [t_mean, t_max], "color": "#D4E6F1"},
                        ],
                        "threshold": {
                            "line": {"color": PALETTE["accent"], "width": 3},
                            "value": t_mean,
                        },
                    },
                )
            )
            fig.update_layout(height=340, margin=dict(l=20, r=20, t=70, b=10))
            st.plotly_chart(fig, **WIDE)

            st.metric(
                "Point prediction",
                f"{result['point']:,.1f}",
                help="The model's single best guess.",
            )

            # The interval width is the honest signal here, so show it as a share of range.
            target_range = t_max - t_min
            width_share = (2 * result["margin"]) / target_range

            st.markdown(
                f"**95% prediction interval:** {result['low']:,.1f} → {result['high']:,.1f}  \n"
                f"That band spans **{width_share:.0%}** of the target's full observed range."
            )

            if result["include_sales"]:
                st.success(
                    f"With `sales` included, the interval is tight — but read the Signal Hunt "
                    f"tab before treating that as skill. The R² of {result['r2']:.3f} comes from "
                    "one column that restates the target."
                )
            else:
                st.warning(
                    f"**With `sales` removed, this model is effectively returning the training "
                    f"mean.** Its test R² is {result['r2']:.3f} — at or below what you get by "
                    "ignoring every feature and guessing the average every time. The interval "
                    f"has widened to {width_share:.0%} of the target's range because the five "
                    "macro indicators tell the model nothing about which value to expect."
                )


# ======================================================================================
# TAB 4 — BEAT THE MODEL
# ======================================================================================

with tab4:
    st.subheader("🥊 Beat the Model")
    st.markdown(
        "A real row from the held-out test set. You see the features; the true "
        "`target_sales` is hidden. Beat the model's error and take the round."
    )

    btm_model, btm_metrics = train_model("Ridge", ",".join(ALL_FEATURES), df)

    c1, c2 = st.columns([1, 1])
    if c1.button("🎲 New round", **WIDE):
        pick = int(np.random.choice(test_idx))
        st.session_state.btm_current = pick
        st.rerun()
    if c2.button("♻️ Reset scoreboard", **WIDE):
        st.session_state.btm_rounds = []
        st.session_state.btm_streak = 0
        st.session_state.btm_best_streak = 0
        st.session_state.btm_current = None
        st.rerun()

    # Deal an opening hand automatically so the tab is never empty.
    if st.session_state.btm_current is None:
        st.session_state.btm_current = int(np.random.choice(test_idx))

    row_idx = st.session_state.btm_current
    row = df.loc[row_idx]

    st.divider()
    st.markdown("#### This row's features")
    feat_cols = st.columns(6)
    for col, feature in zip(feat_cols, ALL_FEATURES):
        col.metric(feature.replace("_", " "), f"{row[feature]:,.2f}")

    with st.form(f"btm_form_{row_idx}"):
        guess = st.number_input(
            f"Your guess for {TARGET}",
            min_value=0.0,
            max_value=float(df[TARGET].max() * 1.5),
            value=float(df[TARGET].mean()),
            step=10.0,
        )
        go_btn = st.form_submit_button("⚔️ Lock it in", type="primary", **WIDE)

    if go_btn:
        truth = float(row[TARGET])
        model_pred = float(btm_model.predict(pd.DataFrame([row[ALL_FEATURES]]))[0])
        player_err = abs(guess - truth)
        model_err = abs(model_pred - truth)
        player_win = player_err < model_err

        st.session_state.btm_rounds.append(
            {
                "round": len(st.session_state.btm_rounds) + 1,
                "truth": truth,
                "player": guess,
                "model": model_pred,
                "player_err": player_err,
                "model_err": model_err,
                "player_win": player_win,
            }
        )

        if player_win:
            st.session_state.btm_streak += 1
            st.session_state.btm_best_streak = max(
                st.session_state.btm_best_streak, st.session_state.btm_streak
            )
            st.toast(f"You win the round — off by {player_err:,.0f}", icon="🎉")
        else:
            st.session_state.btm_streak = 0
            st.toast(f"Model takes it — off by {model_err:,.0f}", icon="🤖")

        r1, r2, r3 = st.columns(3)
        r1.metric("True value", f"{truth:,.1f}")
        r2.metric("Your guess", f"{guess:,.1f}", delta=f"{guess - truth:,.1f}")
        r3.metric("Model", f"{model_pred:,.1f}", delta=f"{model_pred - truth:,.1f}")

        if player_win:
            st.success(f"**You win.** Your error {player_err:,.1f} vs model {model_err:,.1f}.")
        else:
            st.info(f"**Model wins.** Its error {model_err:,.1f} vs yours {player_err:,.1f}.")

        streak = st.session_state.btm_streak
        if streak >= 5:
            st.markdown(f"### 🔥🔥🔥 {streak} in a row — you are dismantling it")
        elif streak == 4:
            st.markdown(f"### 🔥🔥 {streak} straight wins")
        elif streak == 3:
            st.markdown("### 🔥 Three in a row!")
            st.balloons()
        elif streak == 2:
            st.markdown("### ⚡ Two straight")

        with st.expander("💡 How to actually beat it"):
            st.markdown(
                "The model is essentially computing `0.596 × sales`. Do that arithmetic "
                "in your head and you will match it closely — the residual noise is the only "
                "thing separating you. The five macro values on screen are decoration; "
                "using them will make your guess worse, not better."
            )

    rounds = st.session_state.btm_rounds
    if rounds:
        st.divider()
        st.markdown("#### Scoreboard")

        rdf = pd.DataFrame(rounds)
        player_wins = int(rdf.player_win.sum())
        model_wins = len(rdf) - player_wins

        s1, s2, s3, s4, s5 = st.columns(5)
        s1.metric("Rounds", len(rdf))
        s2.metric("You", player_wins)
        s3.metric("Model", model_wins)
        s4.metric("Your MAE", f"{rdf.player_err.mean():,.1f}")
        s5.metric("Model MAE", f"{rdf.model_err.mean():,.1f}")

        rdf["Your cumulative error"] = rdf.player_err.cumsum()
        rdf["Model cumulative error"] = rdf.model_err.cumsum()
        long = rdf.melt(
            id_vars="round",
            value_vars=["Your cumulative error", "Model cumulative error"],
            var_name="who",
            value_name="cumulative_error",
        )
        fig = px.line(
            long,
            x="round",
            y="cumulative_error",
            color="who",
            markers=True,
            color_discrete_sequence=[PALETTE["accent"], PALETTE["primary"]],
        )
        fig.update_layout(
            height=380,
            xaxis_title="Round",
            yaxis_title="Cumulative absolute error",
            margin=dict(l=10, r=10, t=30, b=10),
            legend=dict(orientation="h", y=1.12, x=0),
        )
        st.plotly_chart(fig, **WIDE)
        st.caption("Lower line is winning. The gap is the model's total advantage so far.")

        with st.expander("Round-by-round history"):
            show = rdf[["round", "truth", "player", "model", "player_err", "model_err", "player_win"]]
            st.dataframe(show.round(2), **WIDE, hide_index=True)


# ======================================================================================
# TAB 5 — MODEL LAB
# ======================================================================================

with tab5:
    st.subheader("🔬 Model Lab")
    st.markdown(
        "Build any model on any subset of features. Every metric is shown as a delta "
        "against the mean-prediction baseline, so a model that has learned nothing "
        "reads as red rather than merely unremarkable."
    )

    c1, c2 = st.columns([1, 2])
    with c1:
        lab_model_name = st.radio(
            "Model",
            ["Linear Regression", "Ridge", "Random Forest", "Gradient Boosting"],
        )
    with c2:
        chosen = st.multiselect(
            "Features to include",
            ALL_FEATURES,
            default=ALL_FEATURES,
            help="Try the five macro features on their own and watch what happens.",
        )

    if not chosen:
        st.warning("Select at least one feature to train a model.")
        st.stop()

    lab_model, lab_metrics = train_model(lab_model_name, ",".join(chosen), df)

    # Record this experiment on the leaderboard, avoiding duplicate entries.
    entry_key = f"{lab_model_name}|{','.join(sorted(chosen))}"
    existing = {e["key"] for e in st.session_state.lab_leaderboard}
    if entry_key not in existing:
        st.session_state.lab_leaderboard.append(
            {
                "key": entry_key,
                "Model": lab_model_name,
                "Features": ", ".join(chosen),
                "n_features": len(chosen),
                "has_sales": LEAKY in chosen,
                "R2": round(lab_metrics["r2"], 4),
                "RMSE": round(lab_metrics["rmse"], 2),
            }
        )

    st.divider()

    m1, m2, m3 = st.columns(3)
    # For error metrics, lower is better, so inverse_delta colours improvements green.
    m1.metric(
        "RMSE",
        f"{lab_metrics['rmse']:,.1f}",
        delta=f"{lab_metrics['rmse'] - base['rmse']:,.1f} vs baseline",
        delta_color="inverse",
    )
    m2.metric(
        "MAE",
        f"{lab_metrics['mae']:,.1f}",
        delta=f"{lab_metrics['mae'] - base['mae']:,.1f} vs baseline",
        delta_color="inverse",
    )
    m3.metric(
        "R²",
        f"{lab_metrics['r2']:.4f}",
        delta=f"{lab_metrics['r2'] - base['r2']:.4f} vs baseline",
    )

    if lab_metrics["r2"] <= 0.01:
        st.error(
            "**This model has learned nothing.** Its R² is at or below the baseline that "
            "ignores every feature and predicts the training mean for every row. The features "
            "you selected contain no usable information about the target."
        )
    elif LEAKY in chosen:
        st.warning(
            f"**R² of {lab_metrics['r2']:.3f} — but `sales` is in this subset.** That column is "
            "a rescaling of the target, so this score measures a variable against a copy of "
            "itself. Remove `sales` and re-run to see what the remaining features are worth."
        )

    st.divider()
    left, right = st.columns(2)

    X_te = df.loc[test_idx, chosen]
    y_te = df.loc[test_idx, TARGET]
    pred = lab_model.predict(X_te)

    with left:
        st.markdown("#### Predicted vs actual")
        fig = px.scatter(
            x=y_te, y=pred, opacity=0.55,
            labels={"x": "Actual", "y": "Predicted"},
            color_discrete_sequence=[PALETTE["primary"]],
        )
        lo = float(min(y_te.min(), pred.min()))
        hi = float(max(y_te.max(), pred.max()))
        fig.add_trace(
            go.Scatter(
                x=[lo, hi], y=[lo, hi], mode="lines", name="Perfect prediction",
                line=dict(color=PALETTE["accent"], dash="dash"),
            )
        )
        fig.update_layout(height=400, margin=dict(l=10, r=10, t=30, b=10),
                          legend=dict(orientation="h", y=1.12, x=0))
        st.plotly_chart(fig, **WIDE)
        st.caption(
            "Points on the dashed line are accurate. A flat horizontal smear means the model "
            "is emitting nearly the same number regardless of the truth — the visual signature "
            "of predicting the mean."
        )

    with right:
        st.markdown("#### Residuals")
        fig = px.scatter(
            x=pred, y=y_te - pred, opacity=0.55,
            labels={"x": "Predicted", "y": "Residual"},
            color_discrete_sequence=[PALETTE["warn"]],
        )
        fig.add_hline(y=0, line_dash="dash", line_color=PALETTE["accent"])
        fig.update_layout(height=400, margin=dict(l=10, r=10, t=30, b=10))
        st.plotly_chart(fig, **WIDE)
        st.caption("Residuals should scatter randomly around zero with no visible structure.")

    st.divider()
    st.markdown("#### What the model is leaning on")

    if lab_model_name in ("Random Forest", "Gradient Boosting"):
        importances = lab_model.feature_importances_
        label = "Feature importance"
    else:
        # Pipeline -> named step; coefficients are on the standardised scale.
        importances = lab_model.named_steps["model"].coef_
        label = "Standardised coefficient"

    imp_df = pd.DataFrame({"feature": chosen, "value": importances})
    imp_df["abs"] = imp_df.value.abs()
    imp_df = imp_df.sort_values("abs")

    fig = px.bar(
        imp_df, x="value", y="feature", orientation="h",
        color_discrete_sequence=[PALETTE["dark"]],
    )
    fig.update_layout(
        height=340, xaxis_title=label, yaxis_title="",
        margin=dict(l=10, r=10, t=30, b=10),
    )
    st.plotly_chart(fig, **WIDE)

    st.divider()
    st.markdown("#### 🏆 Your experiment leaderboard")
    st.caption(
        "Every feature subset you have tried this session, ranked by R². "
        "Look at what separates the top of this table from the bottom."
    )

    lb = pd.DataFrame(st.session_state.lab_leaderboard)
    if not lb.empty:
        lb = lb.sort_values("R2", ascending=False).reset_index(drop=True)
        lb.insert(0, "#", lb.index + 1)
        display = lb[["#", "Model", "Features", "R2", "RMSE", "has_sales"]].rename(
            columns={"has_sales": "includes sales"}
        )
        st.dataframe(display, **WIDE, hide_index=True)

        # Once the user has tried subsets on both sides of the sales divide, name the pattern.
        with_sales = lb[lb.has_sales]
        without_sales = lb[~lb.has_sales]
        if len(with_sales) and len(without_sales):
            st.info(
                f"**The pattern in your own results:** every subset containing `sales` scores "
                f"around R² {with_sales.R2.max():.3f}. Every subset without it tops out at "
                f"R² {without_sales.R2.max():.3f} — no better than guessing the mean. "
                "One column is carrying the entire dashboard."
            )

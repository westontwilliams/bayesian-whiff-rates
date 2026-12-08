
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from scipy.stats import beta
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent / "data"

st.set_page_config(
    page_title="Bayesian Pitch Evaluator",
    page_icon="⚾",
    layout="wide"
)


@st.cache_data
def load_data():
    priors = pd.read_csv(
        DATA_DIR / "pitch_type_priors.csv"
    )

    estimates = pd.read_csv(
        DATA_DIR / "bayesian_estimates_2024.csv"
    )

    return priors, estimates


priors, estimates = load_data()

st.title("Bayesian Pitch Performance Evaluator")

st.markdown(
    """
    Estimate underlying pitcher whiff rates using
    empirical Bayes, accounting for sample size
    and uncertainty.
    """
)

st.caption(
    "Population priors: 2023 MLB Statcast | "
    "Individual estimates: 2024 MLB Statcast"
)


def display_posterior(a, b, w, n, league_rate):

    post_a = a + w
    post_b = b + n - w

    posterior = beta(post_a, post_b)

    observed = w / n
    estimated = posterior.mean()

    lower, upper = posterior.interval(0.95)

    prob_above = posterior.sf(league_rate)

    prior_weight = (a + b) / (a + b + n)

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Observed Whiff Rate",
        f"{observed:.2%}"
    )

    c2.metric(
        "Estimated Whiff Rate",
        f"{estimated:.2%}",
        f"{(estimated-observed)*100:+.2f} pp",
        delta_color="off"
    )

    c3.metric(
        "95% Credible Interval",
        f"{lower:.1%} – {upper:.1%}"
    )

    c4.metric(
        "Probability Above League Average",
        f"{prob_above:.1%}"
    )

    x = np.linspace(0.001, 0.999, 1500)

    fig, ax = plt.subplots(figsize=(10, 4))

    ax.plot(
        x, beta.pdf(x, a, b),
        linestyle="--",
        color="gray",
        label="Population Prior"
    )

    ax.plot(
        x, posterior.pdf(x),
        color="royalblue",
        linewidth=2,
        label="Posterior"
    )

    mask = (x >= lower) & (x <= upper)

    ax.fill_between(
        x[mask],
        posterior.pdf(x[mask]),
        alpha=0.2,
        color="royalblue",
        label="95% Credible Interval"
    )

    ax.axvline(
        observed,
        color="orange",
        linestyle=":",
        label="Observed Rate"
    )

    ax.axvline(
        estimated,
        color="royalblue",
        linestyle=":",
        label="Posterior Mean"
    )

    ax.axvline(
        league_rate,
        color="green",
        linestyle="--",
        label="2023 League Average"
    )

    ax.set_xlabel("Underlying Whiff Probability")
    ax.set_ylabel("Probability Density")
    ax.set_xlim(0, 1)
    ax.legend()
    fig.tight_layout()

    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Contribution of Prior Information")

    st.progress(float(prior_weight))

    st.write(
        f"Population prior weight: {prior_weight:.1%} | "
        f"Observed data weight: {1-prior_weight:.1%}"
    )

    st.caption(
        f"Prior: Beta({a:.2f}, {b:.2f}) | "
        f"Posterior: Beta({post_a:.2f}, {post_b:.2f})"
    )

    st.write(
        f"Based on {n:,} swings and {w:,} whiffs, "
        f"the estimated underlying whiff rate is "
        f"{estimated:.1%}, with a 95% credible "
        f"interval of {lower:.1%} to {upper:.1%}."
    )


tab1, tab2, tab3, tab4 = st.tabs([
    "Pitcher Explorer",
    "Custom Estimator",
    "Pitch Rankings",
    "Model Evaluation"
])


# ----------------------------------
# TAB 1: PITCHER EXPLORER
# ----------------------------------

with tab1:

    pitcher_options = (
        estimates[["pitcher", "pitcher_name"]]
        .drop_duplicates("pitcher")
        .sort_values("pitcher_name")
    )

    pitcher_labels = dict(zip(
        pitcher_options["pitcher"],
        pitcher_options["pitcher_name"]
    ))

    selected_pitcher = st.selectbox(
        "Select a pitcher",
        pitcher_options["pitcher"].tolist(),
        format_func=lambda p: pitcher_labels[p]
    )

    pitcher_data = estimates[
        estimates["pitcher"] == selected_pitcher
    ]

    selected_pitch = st.selectbox(
        "Select a pitch type",
        sorted(pitcher_data["pitch_name"].unique())
    )

    row = pitcher_data[
        pitcher_data["pitch_name"] == selected_pitch
    ].iloc[0]

    st.write(
        f"**{int(row['n_swings']):,} swings | "
        f"{int(row['n_whiffs']):,} whiffs**"
    )

    display_posterior(
        row["alpha"],
        row["beta"],
        int(row["n_whiffs"]),
        int(row["n_swings"]),
        row["league_rate"]
    )


# ----------------------------------
# TAB 2: CUSTOM ESTIMATOR
# ----------------------------------

with tab2:

    st.subheader("Estimate a Custom Whiff Rate")

    pitch = st.selectbox(
        "Pitch type",
        sorted(priors["pitch_name"].unique()),
        key="custom_pitch"
    )

    prior = priors[
        priors["pitch_name"] == pitch
    ].iloc[0]

    n = st.number_input(
        "Number of swings",
        min_value=1,
        max_value=10000,
        value=20,
        step=1
    )

    w = st.number_input(
        "Number of whiffs",
        min_value=0,
        max_value=int(n),
        value=min(12, int(n)),
        step=1
    )

    display_posterior(
        prior["alpha"],
        prior["beta"],
        int(w),
        int(n),
        prior["league_rate"]
    )


# ----------------------------------
# TAB 3: PITCH RANKINGS
# ----------------------------------

with tab3:

    pitch = st.selectbox(
        "Pitch type",
        sorted(priors["pitch_name"].unique()),
        key="ranking_pitch"
    )

    min_swings = st.slider(
        "Minimum number of swings",
        min_value=1,
        max_value=300,
        value=25
    )

    ranking = estimates[
        (estimates["pitch_name"] == pitch)
        & (estimates["n_swings"] >= min_swings)
    ].copy()

    ranking["Observed Rank"] = ranking[
        "whiff_rate"
    ].rank(ascending=False, method="min")

    ranking["Bayesian Rank"] = ranking[
        "posterior_mean"
    ].rank(ascending=False, method="min")

    ranking = ranking.sort_values(
        "posterior_mean",
        ascending=False
    )

    display = ranking[[
        "pitcher_name",
        "n_swings",
        "n_whiffs",
        "whiff_rate",
        "posterior_mean",
        "lower_95",
        "upper_95",
        "prob_above_average",
        "Observed Rank",
        "Bayesian Rank"
    ]].copy()

    percentage_columns = [
        "whiff_rate",
        "posterior_mean",
        "lower_95",
        "upper_95",
        "prob_above_average"
    ]

    for col in percentage_columns:
        display[col] *= 100

    display = display.rename(columns={
        "pitcher_name": "Pitcher",
        "n_swings": "Swings",
        "n_whiffs": "Whiffs",
        "whiff_rate": "Observed Rate (%)",
        "posterior_mean": "Estimated Rate (%)",
        "lower_95": "Lower 95% (%)",
        "upper_95": "Upper 95% (%)",
        "prob_above_average": "P(Above Average) (%)"
    })

    st.dataframe(
        display.round(2),
        hide_index=True,
        use_container_width=True
    )

    st.download_button(
        "Download Rankings",
        display.to_csv(index=False),
        file_name="bayesian_pitch_rankings.csv",
        mime="text/csv"
    )


# ----------------------------------
# TAB 4: MODEL EVALUATION
# ----------------------------------

with tab4:

    st.subheader("Held-Out Predictive Performance")

    st.write(
        "Models were trained using 2023 and 2024 "
        "data and evaluated on 2025 outcomes."
    )

    results = pd.read_csv(
        DATA_DIR / "overall_evaluation.csv"
    )

    st.dataframe(
        results.round(5),
        hide_index=True,
        use_container_width=True
    )

    figures = [
        "heldout_mae_by_sample_size.png",
        "simulation_rmse.png",
        "simulation_coverage.png",
        "bootstrap_improvement.png"
    ]

    for filename in figures:
        path = DATA_DIR / filename

        if path.exists():
            st.image(str(path))


st.divider()

with st.expander("Model Assumptions and Limitations"):

    st.markdown(
        """
        - Swings are modeled as conditionally
          independent Bernoulli observations.
        - Underlying whiff probabilities are assumed
          to remain constant within the modeled period.
        - Pitch location, opponent quality, count,
          and pitch characteristics are not included.
        - Empirical Bayes treats estimated population
          hyperparameters as fixed.
        - Held-out evaluation only includes
          pitcher-pitch combinations appearing in
          both 2024 and 2025.
        - Whiff rate measures one aspect of pitch
          effectiveness, not overall pitch quality.
        - The tool supports, rather than replaces,
          professional baseball judgment.
        """
    )

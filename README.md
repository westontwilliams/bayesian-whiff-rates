# Bayesian Pitch Performance Evaluator

## Overview

This project uses empirical Bayes to estimate underlying pitcher whiff rates from MLB Statcast data. The goal is to account for the uncertainty associated with small sample sizes and provide more reliable estimates of pitch effectiveness than observed whiff rates alone.

## Methodology

I developed a Beta-Binomial model with separate prior distributions for nine common pitch types. Prior parameters were estimated through maximum marginal likelihood using 2023 Statcast data, and individual posterior distributions were calculated using 2024 observations. Predictive performance was evaluated on held-out 2025 data and through simulation.

## Results

Compared to observed whiff rates, the empirical Bayes model achieved:

- 19.84% reduction in overall MAE.
- 22.55% reduction in overall RMSE.
- 40.11% reduction in MAE for pitcher-pitch combinations with 1–10 swings.
- A Brier score improvement of 0.003602, with a 95% bootstrap confidence interval of [0.002837, 0.004556].

Both Bayesian models outperformed the non-Bayesian baselines, although empirical Bayes and fixed-strength Bayesian estimation performed similarly.

## Running the Application

Clone the repository and navigate to the project directory. Create a virtual environment and install the dependencies:

```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Launch the application:

```
streamlit run app.py
```

The application includes a pitcher explorer, custom whiff rate estimator, pitch rankings, and model evaluation results. Processed data is included in the repository, so downloading the original Statcast data is not necessary to run the application.

## Data Source

MLB Statcast data from the 2023–2025 regular seasons, collected using pybaseball.

## Author

Weston Williams — ECE 6714: Probabilistic Machine Learning, University of Virginia
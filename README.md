# MMG Market Intelligence

Independent research and backtesting workspace for digit-based synthetic-index tick data.
This project is **research-only**: it does not log in to MMG, place trades, activate bots, or handle account credentials.

## Current MVP
- Import timestamped tick data from CSV.
- Derive the last two-decimal digit from prices.
- Inspect digit frequencies, even/odd balance, runs, serial dependence and transitions.
- Compare observed frequencies with a uniform-digit baseline.
- Run chronological walk-forward tests for simple digit contracts.
- Record predictions and later score them against observed outcomes.

## Important data convention
The CSV needs at least:
- `timestamp`: ISO-8601 timestamp (timezone recommended)
- `symbol`: index name
- `price`: quoted price as a decimal number

The last digit is derived from the price rounded to two decimal places:
`price_to_digit` uses explicit decimal ROUND_HALF_UP rounding to two decimal places. If the platform supplies `last_digit`, the importer uses that field instead.

Check this against the platform's exact displayed-price rounding rule before trusting any analysis. If the platform provides an explicit `last_digit` field, include it; the importer will prefer it.

## Run locally
Python 3.10+ recommended.

```bash
python -m venv .venv
source .venv/bin/activate       # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Open the local URL shown by Streamlit. Use **Load sample data** to explore the dashboard, or upload a CSV.

## CSV example
```csv
timestamp,symbol,price
2026-12-01T10:00:00Z,Volatility 10,1234.56
2026-12-01T10:00:01Z,Volatility 10,1234.58
```

## Research safeguards
- A 90% hit rate on a one-digit Differ contract is the uniform-digit baseline, not proof of an edge.
- Backtests must be chronological. Do not shuffle tick sequences.
- A model must be evaluated on unseen future data.
- Report sample size, confidence intervals, payout, expected value and drawdown, not hit rate alone.
- Multiple strategy searches inflate false discoveries. Treat exploratory results as hypotheses.
- A statistically unusual digit distribution does not by itself imply that the next digit is predictable.
- No live prediction should be labelled profitable until it survives independent out-of-sample validation.

## Project structure
- `app.py`: Streamlit dashboard.
- `mmg/analysis.py`: digit statistics, transition analysis, confidence intervals and chronological walk-forward benchmarks.
- `mmg/data.py`: CSV validation, timestamp handling and digit derivation.
- `tests/`: basic unit tests.

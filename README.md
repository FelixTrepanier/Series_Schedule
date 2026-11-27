# Series Schedule Comparison

This small project was inspired by FiveThirtyEight's May 19th, 2023 [The Riddler Express question](https://fivethirtyeight.com/features/how-much-money-can-you-pull-out-of-a-hat/). The question posed is whether the home and away schedule of a best-of-7 series influences the outcome of the series given the win probability at a neutral site and the "home advantage" (inspired by the NBA's change from a 2-3-2 series format to a 2-2-1-1-1 format).

To answer this question, `SeriesSimulator` simulates the outcome of a series (or multiple series) given a home-away schedule, the neutral-site win probability, and the home advantage, and also provides an exact dynamic-programming calculation via `exact_win_probability()`.

## Installation

```bash
pip install -e .
```

For notebook plotting or running tests:

```bash
pip install -e ".[notebook,dev]"
```

## Usage

```python
from series_schedule import SeriesSimulator

sim = SeriesSimulator(
    schedule=["H", "H", "A", "A", "H", "A", "H"],
    neutral_site_prob=0.5,
    home_advantage=0.1,
    seed=42,
)

# Exact theoretical probability that Team 1 wins the series
print(f"Exact win prob: {sim.exact_win_probability():.4f}")

# Monte Carlo simulation
results = sim.sim_multiple_series(10_000)
print(f"Simulated win prob: {results['team_1_series_win'].mean():.4f}")
```

See [main.ipynb](main.ipynb) for schedule comparisons (2-2-1-1-1, 2-3-2, 3-3-1, 1-3-3) and visualizations.

## Running Tests

```bash
pytest
# or without pytest:
python3 -m unittest discover -s tests
```

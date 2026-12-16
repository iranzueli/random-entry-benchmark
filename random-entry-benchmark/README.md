# Random-entry benchmark

Does a trading rule have an edge, or did the market simply drift in its direction?

In a rising market, random long entries also make money. A backtest that is
profitable therefore proves little on its own. This tool asks a stricter
question: **do the rule's entries beat random entries that use the same exits,
the same direction, the same period and about the same number of trades?**

## Method

1. Run the strategy and count its trades (*n*).
2. Simulate 1,000 random strategies over the same period. Each one walks
   through the bars and, when flat, enters with probability *q*. *q* is
   calibrated so that random strategies average about *n* trades.
3. Every trade, strategy or random, goes through the **same simulation code**:
   entry at the next open, stop and target fixed at entry as multiples of ATR,
   exit after a maximum number of bars, one position at a time, same costs.
   The only thing that differs is *when* the trade enters.
4. The strategy passes if its **mean R per trade beats the 95th percentile**
   of the random distribution. Mean R is used because it does not depend on the
   number of trades, which varies slightly between random runs. Total R, win
   rate, profit factor and drawdown are reported too.

Results are measured in **R**, the profit of a trade divided by its initial
risk (the distance to the stop), so they compare across instruments and price
levels.

### Simulation conventions

- A signal on bar *i* is known at its close; the trade enters at the open of
  bar *i + 1*.
- If the open gaps beyond the stop or the target, the trade exits at the open.
- If a bar touches both the stop and the target, the stop is assumed to come
  first. Daily bars do not show the path inside the bar, so the worst case is
  taken.
- `max_bars` counts the entry bar.
- A new signal is accepted from the bar on which the previous trade exits.

## Quick start

```bash
pip install -r requirements.txt

# Any OHLC CSV (date, open, high, low, close), or a MetaTrader 5 export,
# resampled here from 1-minute bars to daily bars
python -m random_entry_benchmark --csv data/XAUUSD_M1.csv --timeframe D1 \
    --strategy rsi2_pullback --stop-atr 2 --target-atr 3 --max-bars 10 \
    --cost 0.3 --plot rsi2_vs_random.png

# Run the tests
pytest
```

Data is not included. A MetaTrader 5 export (Symbols → Bars → Export) works
as is: the tool reads its tab-separated `<DATE> <TIME> <OPEN> ...` layout.

The output shows each metric for the strategy, the median and the 95th
percentile of the random strategies, the share of random strategies the
strategy beats, and the verdict.

## Example: a profitable rule that does not pass

The RSI(2) pullback rule on daily gold, April 2020 to December 2026, with a
round-trip cost of 0.30 USD:

```
metric            strategy  random p50  random p95  beats %
trades                  44      44.000      53.000   43.600
total_r             12.078       7.955      16.691   78.500
mean_r               0.274       0.177       0.365   78.100
win_rate             0.682       0.552       0.660   96.900
profit_factor        2.219       1.559       2.521   88.400
max_drawdown_r       5.029       3.998       7.470   73.300

Verdict: NOT PASSED
```

![Distribution of mean R for 1,000 random strategies](docs/rsi2_vs_random.png)

The rule makes money (profit factor 2.2), but so does the median random
strategy with the same exits (1.56), because gold rose over the period. The
rule beats 78 % of random entries on mean R: better than average, but not
clearly better than luck.

## Checking the test itself

A test of luck has to be wrong about 5 % of the time, not more and not less.
On 300 synthetic price series (half flat, half rising), 200 random entries
were benchmarked as if they were a strategy: 13 of 300 passed (4.3 %), and
their percentiles were spread evenly from 0 to 100. In the rising series,
137 of 150 random "strategies" were profitable, which is why beating zero is
not enough.

## Testing your own rule

Write a function that takes the OHLC DataFrame and returns a boolean Series
(`True` on the bars where your rule signals), add it to `STRATEGIES` in
`random_entry_benchmark/strategies.py`, and run it with `--strategy`.

From Python:

```python
from random_entry_benchmark.backtest import Bars, ExitRules
from random_entry_benchmark.benchmark import run_benchmark
from random_entry_benchmark.data import load_csv
from random_entry_benchmark.indicators import atr

df = load_csv("data/XAUUSD_M1.csv", timeframe="D1")
rules = ExitRules(stop_atr=2, target_atr=3, max_bars=10)
bars = Bars.from_frame(df, atr(df, rules.atr_period))
signals = (df["close"] > df["close"].rolling(200).mean()).to_numpy().nonzero()[0]

result = run_benchmark(bars, signals, direction=1, rules=rules,
                       first_bar=200, last_bar=len(df) - 2, cost=0.3)
print(result.strategy, result.p95("mean_r"), result.passed)
```

## What this test does not do

- **It does not correct for how many rules you tried.** If you test 100 rules,
  about 5 will pass by chance. The number of trials still has to be declared
  and accounted for (see the references).
- **It is not a full validation.** A rule that beats random entries still needs
  out-of-sample data, cost stress, parameter stability and other markets.
- **Bar data, simple costs.** The path inside a bar is unknown, so when a bar
  touches both stop and target the stop is taken. Costs are a fixed amount per
  trade.
- The example strategies come from public trading literature. They are there to
  show how the tool works, not as recommendations.

## References

- D. H. Bailey and M. López de Prado, "The Deflated Sharpe Ratio: Correcting
  for Selection Bias, Backtest Overfitting and Non-Normality", 2014.
- H. White, "A Reality Check for Data Snooping", *Econometrica*, 2000.
- R. D. Arnott, C. R. Harvey and H. Markowitz, "A Backtesting Protocol in the
  Era of Machine Learning", *Journal of Financial Data Science*, 2019.

## Project layout

```
random_entry_benchmark/
    backtest.py     trade simulation shared by strategy and random entries
    benchmark.py    random strategies, calibration and comparison
    metrics.py      summary statistics in R
    indicators.py   SMA, RSI, ATR (Wilder)
    strategies.py   example entry rules
    data.py         CSV / MetaTrader 5 loading and resampling
    cli.py          command line
    plot.py         histogram of the random distribution
tests/              unit tests (pytest)
```

## How this was built

The method, the simulation conventions and the pass rule are my own
specification. The code was written with AI coding agents and validated with
the unit tests and the calibration check described above.

## License

MIT. Market data is not included; it is downloaded by each user under the
data provider's terms.

# Phase 3 Market Data and Strategy Validation (2026-12-24 UTC)

This artifact records read-only validation of the existing CoinGecko
request path and backtest/out-of-sample report. It is not a claim of live
profitability, and it did not change the paper or exchange accounts.

## Method and assumptions

- Provider: CoinGecko `/api/v3/coins/{coin_id}/market_chart` with
  `vs_currency=usd&days=30`; requests use a 10-second timeout, one
  attempt per request, no cache and no automatic retry.
- Captured live response windows: 721 hourly bars from approximately
  `2026-11-24T04:00:00+00:00` through `2026-12-24T03:27:xx+00:00`.
- Symbols: `BTC`, `ETH`, `SOL` using the repository's existing
  `load_historical_bars()` parser (strict timestamp alignment and
  validation).
- Starting profile: balance `1000.0`, risk `2.0%`, stop loss `2.0%`,
  take profit `4.0%`.
- Costs: fee rate `0.0004`, slippage rate `0.0005` per fill side via
  `TradingCostModel(fee_rate=0.0004, slippage_rate=0.0005)`.
- Out-of-sample split: 240 development bars, 180 validation bars,
  180 test bars, and 24 embargo bars between adjacent periods. The split
  is anchored to the latest bar, leaving 73 leading bars unused; the two
  embargo spans total 48 bars. Each period is an independent backtest
  starting from the same profile balance, not one continuous equity
  curve.
- No parameter optimization or selection was performed. The policy was
  evaluated as configured; these test-period figures would not be
  genuinely out-of-sample if used to choose parameters.

## Reproducible command

Run from the repository root. The 60-second spacing avoids public
CoinGecko bursts; this repository intentionally does not retry HTTP 429
automatically. If a request returns `HistoricalDataRateLimitError`, wait
before running it again.

```bash
PYTHONDONTWRITEBYTECODE=1 python3 - <<'PY'
import time

from backtest.costs import TradingCostModel
from backtest.out_of_sample import (
    ChronologicalSplitConfig,
    run_out_of_sample_validation,
)
from backtest.runner import BacktestRunConfig, run_backtest
from backtest.service import load_historical_bars
from risk.risk_profile import RiskProfile

costs = TradingCostModel(fee_rate=0.0004, slippage_rate=0.0005)
profile = RiskProfile(
    balance=1000.0,
    risk_percent=2.0,
    stop_loss_percent=2.0,
    take_profit_percent=4.0,
)
split = ChronologicalSplitConfig(
    development_bars=240,
    validation_bars=180,
    test_bars=180,
    embargo_bars=24,
)

for index, symbol in enumerate(("BTC", "ETH", "SOL")):
    if index:
        time.sleep(60)
    data = load_historical_bars(symbol)
    config = BacktestRunConfig(symbol, profile, costs)
    full = run_backtest(data.bars, config)
    oos = run_out_of_sample_validation(data.bars, config, split)

    print(symbol, data.metadata.bar_count,
          data.metadata.first_timestamp.isoformat(),
          data.metadata.last_timestamp.isoformat())
    r = full.report
    print("full", r.total_trades, full.completed_trades, r.open_trades,
          r.wins, r.losses, r.win_rate, r.gross_pnl, r.net_pnl,
          r.total_costs, r.profit_factor, r.ending_equity,
          r.max_drawdown)
    print("unused", oos.unused_leading_bars, "embargo",
          oos.embargo_bar_count)
    for period in oos.periods:
        r = period.report
        print(period.role.value, period.boundary.bar_count,
              period.condition.value, period.return_percent,
              period.directional_efficiency, r.total_trades,
              period.completed_trades, r.open_trades, r.wins, r.losses,
              r.win_rate, r.gross_pnl, r.net_pnl, r.total_costs,
              r.profit_factor, r.ending_equity, r.max_drawdown)
PY
```

## Captured full-period backtests

Values are rounded from the captured output. `Completed` excludes open
trades; `Open` shows trades still open at the end of the supplied bars.
`Return` in the period tables is the market window's close-to-close
return and efficiency is its directional-efficiency classification, not
strategy return.

| Symbol | Bars | Trades | Completed | Open | Wins/Losses | Win rate | Gross PnL | Costs | Net PnL | Profit factor | Ending equity | Max drawdown |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BTC | 721 | 32 | 31 | 1 | 16/15 | 51.6129% | 188.8657 | 55.6803 | 133.1854 | 1.7264 | 1133.1854 | 84.3253 |
| ETH | 721 | 34 | 34 | 0 | 12/22 | 35.2941% | 81.8168 | 60.9981 | 20.8187 | 1.2406 | 1020.8187 | 90.7587 |
| SOL | 721 | 34 | 33 | 1 | 15/18 | 45.4545% | 195.7893 | 59.0887 | 136.7006 | 1.6126 | 1136.7006 | 87.0641 |

## Captured out-of-sample period results

All three periods for every symbol classified as `sideways`. Development
covered `2026-11-27T05:00:00+00:00` to `2026-12-07T04:00:00+00:00`
(240 bars); validation covered `2026-12-08T05:00:00+00:00` to
`2026-12-15T16:00:00+00:00` (180 bars); test covered
`2026-12-16T17:00:00+00:00` to the latest captured bar (180 bars).

| Symbol | Period | Market return | Efficiency | Trades | Completed | Open | W/L | Win rate | Net PnL | Costs | Profit factor | Ending equity | Max drawdown |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BTC | development | -23.1211% | 0.1659 | 11 | 10 | 1 | 3/7 | 30.00% | 2.0898 | 17.9100 | 1.2000 | 1002.0898 | 65.3820 |
| BTC | validation | -4.7913% | 0.0549 | 5 | 5 | 0 | 4/1 | 80.00% | 76.5857 | 8.9339 | 5.2760 | 1076.5857 | 21.8181 |
| BTC | test | 9.8747% | 0.1082 | 5 | 4 | 1 | 1/3 | 25.00% | -7.2001 | 7.2000 | 1.0000 | 992.7999 | 23.5820 |
| ETH | development | -15.1771% | 0.1081 | 12 | 11 | 1 | 4/7 | 36.3636% | 20.3385 | 19.6560 | 1.3333 | 1020.3385 | 65.3808 |
| ETH | validation | -4.2086% | 0.0490 | 5 | 5 | 0 | 3/2 | 60.00% | 34.5987 | 8.9332 | 3.1769 | 1034.5987 | 21.7789 |
| ETH | test | 16.6710% | 0.1512 | 6 | 6 | 0 | 1/5 | 16.6667% | -50.7290 | 10.7280 | 0.5000 | 949.2710 | 67.1855 |
| SOL | development | -15.5143% | 0.1006 | 13 | 12 | 1 | 6/6 | 50.00% | 118.5109 | 21.4381 | 2.3989 | 1118.5109 | 65.4061 |
| SOL | validation | -7.2667% | 0.0864 | 4 | 3 | 1 | 2/1 | 66.6667% | 76.1785 | 5.3266 | N/A | 1076.1785 | 0.2063 |
| SOL | test | 9.7468% | 0.0885 | 5 | 4 | 1 | 2/2 | 50.00% | 14.6363 | 7.1443 | 2.0874 | 1014.6363 | 21.8115 |

## Interpretation and limitations

- These are short 30-day hourly samples with very few completed trades
  per out-of-sample period (3-11); the results are not evidence of a
  robust or live-profitable edge. BTC and ETH test periods are negative
  after costs despite positive full-sample ending equity.
- Open trades are excluded from realized PnL metrics, and period results
  are independent, as reported by the out-of-sample module.
- A real request burst did return HTTP 429 for ETH during an earlier
  script run (`HistoricalDataRateLimitError`). The script above avoids
  bursts by spacing requests; no code-level retry or data-cache fallback
  is used.
- Failure modes are covered by `tests/test_analyzer.py` and
  `tests/test_market_history.py`: a rate-limited current quote returns
  no price without retry, a rate-limited analysis returns `WAIT` with
  confidence `0` without retry, and historical responses are not cached
  between calls.

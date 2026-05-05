"""
backtest/backtester.py — Walk-forward backtesting engine.

Rebalances the portfolio on a configurable frequency (daily / weekly / monthly).
Avoids look-ahead bias by only using data available at each rebalance date.
"""

import logging
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)


class WalkForwardBacktester:
    """
    Backtests a hedge fund strategy over historical data.

    Steps per rebalance date:
      1. Build context window from available price history
      2. Run Chronos-2 predictions
      3. Aggregate sentiment signals (if enabled)
      4. Generate TradeSignals via SignalGenerator
      5. Execute via Portfolio
      6. Log equity curve
    """

    def __init__(self, cfg, data: Dict[str, pd.DataFrame], model, signal_gen, portfolio):
        self.cfg        = cfg
        self.data       = data           # {ticker: DataFrame}
        self.model      = model          # ChronosFineTuner
        self.sig_gen    = signal_gen     # SignalGenerator
        self.portfolio  = portfolio      # Portfolio
        self.equity_curve: List[Dict]  = []
        self.rebal_freq = cfg.portfolio.rebalance_freq

    def run(
        self,
        start_date: str,
        end_date:   str,
        sentiment_scores: Optional[Dict[str, float]] = None,
    ) -> pd.DataFrame:
        """
        Runs full backtest. Returns equity curve as DataFrame.

        sentiment_scores: {ticker: score} — static or periodically updated externally.
        """
        rebal_dates = self._rebalance_dates(start_date, end_date)
        sentiment   = sentiment_scores or {}
        seq_len     = self.cfg.data.sequence_length
        horizon     = self.cfg.data.prediction_horizon

        log.info(f"Backtesting {start_date} → {end_date} | {len(rebal_dates)} rebalance dates")

        for date in rebal_dates:
            # ── Gather available data up to (not including) this date ──────────
            forecasts:     Dict[str, Dict] = {}
            current_prices: Dict[str, float] = {}

            for ticker, df in self.data.items():
                hist = df[df.index < date]
                if len(hist) < seq_len + horizon:
                    continue

                price_series = hist["Close"].values.astype(float)
                context = np.diff(np.log(price_series[-seq_len:] + 1e-9))

                import torch
                ctx_tensor = torch.tensor(context, dtype=torch.float32)
                try:
                    preds = self.model.predict(ctx_tensor, horizon=horizon)
                    forecasts[ticker] = preds
                except Exception as e:
                    log.debug(f"Predict error {ticker}: {e}")
                    continue

                current_prices[ticker] = float(price_series[-1])

            if not forecasts:
                continue

            # ── Generate signals ───────────────────────────────────────────────
            signals = self.sig_gen.generate(forecasts, sentiment, current_prices)

            # ── Execute ────────────────────────────────────────────────────────
            self.portfolio.execute(signals, current_prices, str(date.date()))

            # ── Log equity curve ───────────────────────────────────────────────
            self.equity_curve.append({
                "date"       : date,
                "equity"     : self.portfolio.equity,
                "cash"       : self.portfolio.cash,
                "n_positions": len(self.portfolio.positions),
            })

        equity_df = pd.DataFrame(self.equity_curve).set_index("date")
        self._print_stats(equity_df)
        return equity_df

    def _rebalance_dates(self, start: str, end: str) -> pd.DatetimeIndex:
        freq_map = {
            "daily"  : "B",    # business days
            "weekly" : "W-FRI",
            "monthly": "BMS",
        }
        freq = freq_map.get(self.rebal_freq, "W-FRI")
        return pd.date_range(start=start, end=end, freq=freq)

    def _print_stats(self, equity: pd.DataFrame):
        if equity.empty:
            return
        initial = self.cfg.portfolio.initial_capital
        final   = equity["equity"].iloc[-1]
        total_r = (final / initial - 1) * 100

        returns = equity["equity"].pct_change().dropna()
        sharpe  = (returns.mean() / (returns.std() + 1e-9)) * np.sqrt(252)

        rolling_max = equity["equity"].cummax()
        drawdown    = (equity["equity"] - rolling_max) / rolling_max
        max_dd      = drawdown.min() * 100

        log.info("─" * 50)
        log.info(f"  Total Return : {total_r:+.2f}%")
        log.info(f"  Sharpe Ratio : {sharpe:.3f}")
        log.info(f"  Max Drawdown : {max_dd:.2f}%")
        log.info(f"  Final Equity : ${final:,.2f}")
        log.info("─" * 50)

    def equity_curve_df(self) -> pd.DataFrame:
        return pd.DataFrame(self.equity_curve).set_index("date")

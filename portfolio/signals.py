"""
portfolio/signals.py — Fuses model forecasts + sentiment into ranked trade signals.

Signal Score = w_model * model_score + w_sentiment * sentiment_score

Position sizing uses a Kelly-inspired fractional method capped by config limits.
"""

import logging
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)


# ─── Signal Types ─────────────────────────────────────────────────────────────

@dataclass
class TradeSignal:
    ticker: str
    sector: str
    action: str                     # BUY | SELL | HOLD
    model_score: float              # predicted return (median)
    sentiment_score: float          # aggregated social score [-1, 1]
    composite_score: float          # final fused score
    confidence_interval: tuple      # (q10, q90) predicted return
    position_size_pct: float        # recommended allocation %
    stop_loss_price: Optional[float] = None
    take_profit_price: Optional[float] = None
    notes: str = ""

    def __repr__(self):
        return (
            f"<{self.action} {self.ticker} | score={self.composite_score:+.3f} "
            f"| size={self.position_size_pct:.1%}>"
        )


# ─── Signal Generator ─────────────────────────────────────────────────────────

class SignalGenerator:
    """
    Converts raw model predictions + sentiment into ranked TradeSignals.
    """

    def __init__(self, cfg, universe: Dict[str, List[str]]):
        self.cfg = cfg.portfolio
        self.sentiment_weight = cfg.portfolio.sentiment_weight
        self.model_weight     = 1.0 - self.sentiment_weight
        self.ticker_to_sector = {
            t: sector
            for sector, tickers in universe.items()
            for t in tickers
        }

    def generate(
        self,
        forecasts: Dict[str, Dict],          # {ticker: {median, q10, q90}}
        sentiment: Dict[str, float],         # {ticker: score ∈ [-1, 1]}
        current_prices: Dict[str, float],    # {ticker: last_close}
    ) -> List[TradeSignal]:
        """
        Returns a list of TradeSignals sorted by composite_score descending.
        """
        signals = []

        # Normalise model scores to [-1, 1] range via cross-sectional z-score
        medians = {t: v["median"].mean() for t, v in forecasts.items() if "median" in v}
        if not medians:
            return []

        vals   = np.array(list(medians.values()))
        mu, sd = vals.mean(), vals.std() + 1e-9
        norm_model = {t: float(np.clip((v - mu) / sd, -3, 3) / 3)
                      for t, v in medians.items()}

        for ticker, model_raw in norm_model.items():
            sent_score = sentiment.get(ticker, 0.0)
            composite  = (self.model_weight * model_raw +
                          self.sentiment_weight * sent_score)

            action = self._classify(composite)
            price  = current_prices.get(ticker)
            size   = self._position_size(composite, action)

            sl = price * (1 - self.cfg.stop_loss_pct)   if price and action == "BUY"  else None
            tp = price * (1 + self.cfg.take_profit_pct) if price and action == "BUY"  else None

            fcast = forecasts[ticker]
            signals.append(TradeSignal(
                ticker=ticker,
                sector=self.ticker_to_sector.get(ticker, "unknown"),
                action=action,
                model_score=model_raw,
                sentiment_score=sent_score,
                composite_score=composite,
                confidence_interval=(
                    float(fcast.get("q10", np.array([0])).mean()),
                    float(fcast.get("q90", np.array([0])).mean()),
                ),
                position_size_pct=size,
                stop_loss_price=sl,
                take_profit_price=tp,
                notes=self._build_notes(ticker, model_raw, sent_score, composite),
            ))

        signals.sort(key=lambda s: s.composite_score, reverse=True)
        return signals

    def _classify(self, score: float) -> str:
        if score >= self.cfg.buy_quantile  - 0.5:   # mapped: buy_quantile 0.65 → threshold ≈ +0.15
            return "BUY"
        if score <= self.cfg.sell_quantile - 0.5:   # → threshold ≈ -0.15
            return "SELL"
        return "HOLD"

    def _position_size(self, score: float, action: str) -> float:
        if action == "HOLD":
            return 0.0
        base = self.cfg.position_size_pct
        # Scale size with conviction (|score| ∈ [0,1])
        scaled = base * min(abs(score) * 2, 1.5)
        return round(min(scaled, base * 2), 4)

    def _build_notes(self, ticker, model_score, sent_score, composite) -> str:
        parts = []
        if model_score > 0.3:
            parts.append("strong model upside")
        if sent_score > 0.5:
            parts.append("positive social signal")
        if sent_score < -0.5:
            parts.append("negative social signal")
        if not parts:
            parts.append("mixed signals")
        return f"{ticker}: " + ", ".join(parts) + f" (composite={composite:+.3f})"


# ─── Portfolio State ──────────────────────────────────────────────────────────

class Portfolio:
    """
    Simple paper-trading portfolio tracker.
    Executes signals, tracks positions, calculates P&L.
    """

    def __init__(self, cfg):
        self.cfg     = cfg.portfolio
        self.cash    = cfg.portfolio.initial_capital
        self.equity  = cfg.portfolio.initial_capital
        self.positions: Dict[str, Dict] = {}     # ticker → {shares, entry_price, sector}
        self.history: List[Dict] = []

    def execute(self, signals: List[TradeSignal], prices: Dict[str, float], date: str):
        """Process a list of signals given current prices."""
        sector_weights = self._sector_weights(prices)

        for sig in signals:
            price = prices.get(sig.ticker)
            if price is None:
                continue

            if sig.action == "BUY" and sig.ticker not in self.positions:
                if len(self.positions) >= self.cfg.max_positions:
                    continue
                if sector_weights.get(sig.sector, 0) + sig.position_size_pct > self.cfg.sector_max_weight:
                    log.debug(f"Sector cap hit for {sig.sector}, skip {sig.ticker}")
                    continue

                alloc  = self.equity * sig.position_size_pct
                shares = alloc / price
                cost   = shares * price

                if cost > self.cash:
                    continue

                self.cash -= cost
                self.positions[sig.ticker] = {
                    "shares"     : shares,
                    "entry_price": price,
                    "sector"     : sig.sector,
                    "stop_loss"  : sig.stop_loss_price,
                    "take_profit": sig.take_profit_price,
                    "entry_date" : date,
                }
                self._log("BUY", sig.ticker, shares, price, date)

            elif sig.action == "SELL" and sig.ticker in self.positions:
                self._close_position(sig.ticker, price, date, reason="signal")

        # Check stop-loss / take-profit
        self._check_exits(prices, date)
        self._update_equity(prices)

    def _close_position(self, ticker: str, price: float, date: str, reason: str = ""):
        pos    = self.positions.pop(ticker)
        pnl    = (price - pos["entry_price"]) * pos["shares"]
        pnl_pct = (price / pos["entry_price"] - 1) * 100
        self.cash += price * pos["shares"]
        self._log("SELL", ticker, pos["shares"], price, date,
                  extra=f"PnL={pnl:+.2f} ({pnl_pct:+.1f}%) [{reason}]")

    def _check_exits(self, prices: Dict[str, float], date: str):
        for ticker in list(self.positions):
            price = prices.get(ticker)
            if price is None:
                continue
            pos = self.positions[ticker]
            if pos["stop_loss"]   and price <= pos["stop_loss"]:
                self._close_position(ticker, price, date, reason="stop_loss")
            elif pos["take_profit"] and price >= pos["take_profit"]:
                self._close_position(ticker, price, date, reason="take_profit")

    def _update_equity(self, prices: Dict[str, float]):
        pos_value = sum(
            pos["shares"] * prices.get(t, pos["entry_price"])
            for t, pos in self.positions.items()
        )
        self.equity = self.cash + pos_value

    def _sector_weights(self, prices: Dict[str, float]) -> Dict[str, float]:
        from collections import defaultdict
        sector_val = defaultdict(float)
        for t, pos in self.positions.items():
            v = pos["shares"] * prices.get(t, pos["entry_price"])
            sector_val[pos["sector"]] += v
        total = max(self.equity, 1e-9)
        return {s: v / total for s, v in sector_val.items()}

    def _log(self, action, ticker, shares, price, date, extra=""):
        entry = dict(date=date, action=action, ticker=ticker,
                     shares=round(shares, 4), price=round(price, 4),
                     equity=round(self.equity, 2), cash=round(self.cash, 2))
        self.history.append(entry)
        log.info(f"[{date}] {action} {ticker} {shares:.2f}@{price:.2f} {extra}")

    def summary(self) -> pd.DataFrame:
        return pd.DataFrame(self.history)

    def performance(self, initial_capital: float) -> Dict[str, float]:
        total_ret = (self.equity / initial_capital - 1) * 100
        hist = pd.DataFrame(self.history)
        if hist.empty:
            return {"total_return_pct": total_ret}
        sells = hist[hist["action"] == "SELL"].copy()
        return {
            "total_return_pct" : round(total_ret, 2),
            "num_trades"       : len(sells),
            "current_equity"   : round(self.equity, 2),
            "cash"             : round(self.cash, 2),
            "open_positions"   : len(self.positions),
        }

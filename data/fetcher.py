"""
data/fetcher.py — Downloads OHLCV + computes technical features.
"""

import logging
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import yfinance as yf

log = logging.getLogger(__name__)


# ─── Technical Indicators ─────────────────────────────────────────────────────

def add_technical_features(df: pd.DataFrame) -> pd.DataFrame:
    """Adds a rich set of technical indicators used as covariates for Chronos."""
    close = df["Close"]
    high  = df["High"]
    low   = df["Low"]
    vol   = df["Volume"]

    # ── Trend ──────────────────────────────────────────────────────────────────
    for w in [5, 10, 20, 50, 200]:
        df[f"sma_{w}"]  = close.rolling(w).mean()
        df[f"ema_{w}"]  = close.ewm(span=w, adjust=False).mean()

    df["sma_cross_20_50"] = (df["sma_20"] > df["sma_50"]).astype(float)

    # ── Momentum ───────────────────────────────────────────────────────────────
    for w in [5, 10, 20]:
        df[f"roc_{w}"]  = close.pct_change(w)            # Rate of Change
        df[f"mom_{w}"]  = close - close.shift(w)          # Momentum

    # RSI
    delta  = close.diff()
    gain   = delta.clip(lower=0).rolling(14).mean()
    loss   = (-delta.clip(upper=0)).rolling(14).mean()
    rs     = gain / (loss + 1e-9)
    df["rsi_14"] = 100 - (100 / (1 + rs))

    # Stochastic
    low_14  = low.rolling(14).min()
    high_14 = high.rolling(14).max()
    df["stoch_k"] = 100 * (close - low_14) / (high_14 - low_14 + 1e-9)
    df["stoch_d"] = df["stoch_k"].rolling(3).mean()

    # MACD
    ema12  = close.ewm(span=12, adjust=False).mean()
    ema26  = close.ewm(span=26, adjust=False).mean()
    df["macd"]        = ema12 - ema26
    df["macd_signal"] = df["macd"].ewm(span=9, adjust=False).mean()
    df["macd_hist"]   = df["macd"] - df["macd_signal"]

    # ── Volatility ─────────────────────────────────────────────────────────────
    df["atr_14"] = _atr(high, low, close, 14)
    for w in [5, 10, 20]:
        df[f"vol_std_{w}"] = close.pct_change().rolling(w).std()

    # Bollinger Bands
    bb_mid = close.rolling(20).mean()
    bb_std = close.rolling(20).std()
    df["bb_upper"] = bb_mid + 2 * bb_std
    df["bb_lower"] = bb_mid - 2 * bb_std
    df["bb_pct"]   = (close - df["bb_lower"]) / (df["bb_upper"] - df["bb_lower"] + 1e-9)
    df["bb_width"] = (df["bb_upper"] - df["bb_lower"]) / (bb_mid + 1e-9)

    # ── Volume ─────────────────────────────────────────────────────────────────
    df["vol_sma_20"]  = vol.rolling(20).mean()
    df["vol_ratio"]   = vol / (df["vol_sma_20"] + 1e-9)
    df["obv"]         = (np.sign(close.diff()) * vol).cumsum()
    df["vwap_approx"] = (close * vol).rolling(20).sum() / (vol.rolling(20).sum() + 1e-9)

    # ── Returns ────────────────────────────────────────────────────────────────
    for w in [1, 2, 3, 5, 10]:
        df[f"ret_{w}d"] = close.pct_change(w)

    # ── Target ─────────────────────────────────────────────────────────────────
    # Predict 5-day forward return (configurable via DataConfig.prediction_horizon)
    df["target_5d_ret"]  = close.pct_change(5).shift(-5)
    df["target_5d_up"]   = (df["target_5d_ret"] > 0).astype(float)

    return df


def _atr(high: pd.Series, low: pd.Series, close: pd.Series, n: int) -> pd.Series:
    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low  - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(n).mean()


# ─── Fetcher ──────────────────────────────────────────────────────────────────

class DataFetcher:
    def __init__(self, cfg):
        self.cfg = cfg
        self.cache_dir = Path("cache/price_data")
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def fetch(
        self,
        tickers: List[str],
        start: Optional[str] = None,
        end: Optional[str] = None,
        use_cache: bool = True,
    ) -> Dict[str, pd.DataFrame]:
        """
        Returns {ticker: DataFrame} with OHLCV + technical features.
        """
        start = start or self.cfg.data.start_date
        end   = end   or self.cfg.data.end_date

        results: Dict[str, pd.DataFrame] = {}
        failed = []

        for ticker in tickers:
            cache_path = self.cache_dir / f"{ticker}_{start}_{end}.parquet"

            if use_cache and cache_path.exists():
                df = pd.read_parquet(cache_path)
                log.debug(f"[cache] {ticker}")
            else:
                try:
                    raw = yf.download(
                        ticker,
                        start=start,
                        end=end,
                        interval=self.cfg.data.interval,
                        auto_adjust=True,
                        progress=False,
                    )
                    if raw.empty:
                        log.warning(f"No data for {ticker}")
                        failed.append(ticker)
                        continue

                    # Flatten MultiIndex if present
                    if isinstance(raw.columns, pd.MultiIndex):
                        raw.columns = raw.columns.get_level_values(0)

                    df = add_technical_features(raw.copy())
                    df.dropna(inplace=True)
                    df.to_parquet(cache_path)
                    log.info(f"[fetch] {ticker}: {len(df)} rows")
                except Exception as e:
                    log.error(f"Error fetching {ticker}: {e}")
                    failed.append(ticker)
                    continue

            results[ticker] = df

        if failed:
            log.warning(f"Failed tickers: {failed}")

        return results

    def fetch_universe(self, universe: Dict[str, List[str]], **kw) -> Dict[str, pd.DataFrame]:
        all_tickers = [t for tickers in universe.values() for t in tickers]
        return self.fetch(all_tickers, **kw)

    @staticmethod
    def normalize(df: pd.DataFrame, feature_cols: List[str]) -> pd.DataFrame:
        """Z-score normalization per feature (fit on train, apply to test)."""
        from sklearn.preprocessing import StandardScaler
        scaler = StandardScaler()
        df[feature_cols] = scaler.fit_transform(df[feature_cols].astype(float))
        return df, scaler

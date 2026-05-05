"""
main.py — HedgeFund Orchestrator

Modes:
  python main.py --mode train       # Fine-tune Chronos-2 on your universe
  python main.py --mode backtest    # Walk-forward backtest on historical data
  python main.py --mode live        # Live signal generation (paper trading)
  python main.py --mode sentiment   # Run LLM sentiment extraction and print signals
"""

import argparse
import logging
import os
import sys
from pathlib import Path

import torch
import numpy as np
import pandas as pd

from config import CFG, UNIVERSE, ALL_TICKERS
from data.fetcher import DataFetcher
from models.chronos_finetuner import ChronosFineTuner
from portfolio.signals import SignalGenerator, Portfolio
from backtest.backtester import WalkForwardBacktester
from social.sentiment import LLMExtractor, MockTwitterSource, SentimentAggregator

logging.basicConfig(
    level=getattr(logging, CFG.log_level),
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger("main")

# Reproducibility
torch.manual_seed(CFG.seed)
np.random.seed(CFG.seed)


# ─── Helpers ──────────────────────────────────────────────────────────────────

def load_data(use_cache: bool = True) -> dict:
    log.info(f"Fetching {len(ALL_TICKERS)} tickers …")
    fetcher = DataFetcher(CFG)
    return fetcher.fetch(ALL_TICKERS, use_cache=use_cache)


def build_model() -> ChronosFineTuner:
    return ChronosFineTuner(CFG)


def build_signal_stack(model, data):
    sig_gen   = SignalGenerator(CFG, UNIVERSE)
    portfolio = Portfolio(CFG)
    backtester = WalkForwardBacktester(CFG, data, model, sig_gen, portfolio)
    return sig_gen, portfolio, backtester


# ─── Modes ────────────────────────────────────────────────────────────────────

def mode_train():
    log.info("=== MODE: TRAIN ===")
    data  = load_data()
    model = build_model()
    model.setup(train_data=data)
    model.train()
    log.info(f"Fine-tuned model saved to {CFG.chronos.save_dir}")


def mode_backtest():
    log.info("=== MODE: BACKTEST ===")
    data  = load_data()
    model = build_model()

    ckpt = Path(CFG.chronos.save_dir) / "best"
    if ckpt.exists():
        log.info("Loading fine-tuned checkpoint …")
        model.load_finetuned()
    else:
        log.warning("No fine-tuned checkpoint found — using zero-shot Chronos-2.")
        model._load_model()

    sig_gen, portfolio, backtester = build_signal_stack(model, data)

    # Optional: grab latest sentiment
    sentiment = {}
    if os.environ.get(CFG.sentiment.anthropic_api_key_env):
        try:
            sentiment = _run_sentiment()
            log.info(f"Loaded sentiment for {len(sentiment)} tickers")
        except Exception as e:
            log.warning(f"Sentiment unavailable: {e}")

    equity = backtester.run(
        start_date="2023-01-01",
        end_date="2025-12-31",
        sentiment_scores=sentiment,
    )

    out = Path("results")
    out.mkdir(exist_ok=True)
    equity.to_csv(out / "equity_curve.csv")
    log.info("Equity curve saved to results/equity_curve.csv")

    perf = portfolio.performance(CFG.portfolio.initial_capital)
    log.info(f"Performance: {perf}")


def mode_live():
    """Generate today's signals — for paper or live trading."""
    log.info("=== MODE: LIVE SIGNALS ===")
    data  = load_data()
    model = build_model()

    ckpt = Path(CFG.chronos.save_dir) / "best"
    if ckpt.exists():
        model.load_finetuned()
    else:
        model._load_model()

    sig_gen = SignalGenerator(CFG, UNIVERSE)
    sentiment = _run_sentiment() if os.environ.get(CFG.sentiment.anthropic_api_key_env) else {}

    forecasts      = {}
    current_prices = {}
    seq_len = CFG.data.sequence_length
    horizon = CFG.data.prediction_horizon

    for ticker, df in data.items():
        prices = df["Close"].values.astype(float)
        if len(prices) < seq_len + 1:
            continue
        context = torch.tensor(
            np.diff(np.log(prices[-seq_len:] + 1e-9)), dtype=torch.float32
        )
        try:
            forecasts[ticker]      = model.predict(context, horizon=horizon)
            current_prices[ticker] = float(prices[-1])
        except Exception as e:
            log.debug(f"{ticker}: {e}")

    signals = sig_gen.generate(forecasts, sentiment, current_prices)

    print("\n" + "="*60)
    print("  TODAY'S TRADE SIGNALS")
    print("="*60)
    for sig in signals[:15]:   # top 15
        icon = "🟢" if sig.action == "BUY" else ("🔴" if sig.action == "SELL" else "⚪")
        print(
            f"  {icon} {sig.action:4s}  {sig.ticker:6s}  "
            f"score={sig.composite_score:+.3f}  "
            f"size={sig.position_size_pct:.1%}  "
            f"[{sig.sector}]"
        )
    print("="*60 + "\n")


def mode_sentiment():
    log.info("=== MODE: SENTIMENT ===")
    scores = _run_sentiment(verbose=True)
    print("\nAggregated Sentiment Scores:")
    for ticker, score in sorted(scores.items(), key=lambda x: -x[1]):
        bar = "█" * int(abs(score) * 10)
        sign = "+" if score >= 0 else ""
        print(f"  {ticker:6s}  {sign}{score:.3f}  {bar}")


def _run_sentiment(verbose: bool = False) -> dict:
    source    = MockTwitterSource()   # ← replace with real Twitter/X client
    extractor = LLMExtractor(CFG)
    posts     = source.get_posts()
    signals   = extractor.batch_extract(posts)

    if verbose:
        for s in signals:
            print(f"  @{s.source_account:20s}  {s.signal:7s}  {s.ticker:6s}  "
                  f"conf={s.confidence:.2f}  — {s.reasoning}")

    return SentimentAggregator.aggregate(signals)


# ─── Entry Point ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="FutureTech Hedge Fund")
    parser.add_argument(
        "--mode",
        choices=["train", "backtest", "live", "sentiment"],
        default="live",
        help="Which mode to run",
    )
    parser.add_argument("--no-cache", action="store_true", help="Bypass data cache")
    args = parser.parse_args()

    dispatch = {
        "train"    : mode_train,
        "backtest" : mode_backtest,
        "live"     : mode_live,
        "sentiment": mode_sentiment,
    }
    dispatch[args.mode]()

"""
social/sentiment.py — Extracts buy/sell signals from social media posts via Claude.

Flow:
  raw post text  →  Claude LLM  →  {ticker, signal, confidence, reasoning}

To plug in real Twitter/X data, implement a DataSource that yields Post objects.
The LLMExtractor works on any list of Post objects regardless of source.
"""

import json
import logging
import os
from dataclasses import dataclass
from typing import List, Optional

import anthropic

log = logging.getLogger(__name__)


# ─── Data Structures ──────────────────────────────────────────────────────────

@dataclass
class Post:
    account: str
    text: str
    timestamp: str          # ISO 8601
    url: Optional[str] = None
    likes: int = 0
    reposts: int = 0


@dataclass
class StockSignal:
    ticker: str             # e.g. "NVDA"
    signal: str             # "BUY" | "SELL" | "NEUTRAL" | "UNKNOWN"
    confidence: float       # 0.0 – 1.0
    reasoning: str
    source_account: str
    timestamp: str
    raw_text: str

    @property
    def numeric(self) -> float:
        """Returns +1 (buy), -1 (sell), 0 (neutral/unknown)."""
        return {"BUY": 1.0, "SELL": -1.0, "NEUTRAL": 0.0, "UNKNOWN": 0.0}.get(
            self.signal, 0.0
        ) * self.confidence


# ─── LLM Extractor ────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """
You are a financial signal extractor.

Given a social media post, identify every stock mentioned and whether the post implies a BUY, SELL, or NEUTRAL signal for each.
Respond ONLY with a valid JSON array. Each element must be:
{
  "ticker": "UPPERCASE ticker symbol or null if no specific stock mentioned",
  "signal": "BUY" | "SELL" | "NEUTRAL" | "UNKNOWN",
  "confidence": float between 0.0 and 1.0,
  "reasoning": "one sentence explaining why"
}

Rules:
- Only include entries where a specific publicly traded ticker can be inferred.
- If the post mentions a company by name, resolve it to a ticker (e.g. "Nvidia" → "NVDA").
- If no stock can be identified, return an empty array [].
- Never include any text outside the JSON array.
""".strip()


class LLMExtractor:
    """
    Uses Claude to extract structured buy/sell signals from raw post text.
    Works with any posts — Twitter/X, Reddit, Telegram, newsletters, etc.
    """

    def __init__(self, cfg):
        api_key = os.environ.get(cfg.sentiment.anthropic_api_key_env)
        if not api_key:
            raise EnvironmentError(
                f"Set {cfg.sentiment.anthropic_api_key_env} in your environment."
            )
        self.client = anthropic.Anthropic(api_key=api_key)
        self.model  = cfg.sentiment.llm_model

    def extract(self, post: Post) -> List[StockSignal]:
        """Extract all stock signals from a single post."""
        try:
            response = self.client.messages.create(
                model=self.model,
                max_tokens=512,
                system=SYSTEM_PROMPT,
                messages=[{"role": "user", "content": post.text}],
            )
            raw = response.content[0].text.strip()

            # Strip markdown fences if model added them
            if raw.startswith("```"):
                raw = raw.split("```")[1]
                if raw.startswith("json"):
                    raw = raw[4:]

            parsed = json.loads(raw)
            signals = []

            for item in parsed:
                ticker = item.get("ticker")
                if not ticker:
                    continue
                signals.append(StockSignal(
                    ticker=ticker.upper(),
                    signal=item.get("signal", "UNKNOWN"),
                    confidence=float(item.get("confidence", 0.5)),
                    reasoning=item.get("reasoning", ""),
                    source_account=post.account,
                    timestamp=post.timestamp,
                    raw_text=post.text,
                ))

            log.debug(f"[{post.account}] Extracted {len(signals)} signal(s)")
            return signals

        except (json.JSONDecodeError, KeyError, IndexError) as e:
            log.warning(f"Parse error on post from @{post.account}: {e}")
            return []
        except Exception as e:
            log.error(f"LLM call failed: {e}")
            return []

    def batch_extract(self, posts: List[Post]) -> List[StockSignal]:
        """Extract signals from a list of posts."""
        all_signals = []
        for post in posts:
            all_signals.extend(self.extract(post))
        return all_signals


# ─── Aggregator ───────────────────────────────────────────────────────────────

class SentimentAggregator:
    """
    Aggregates raw StockSignals into a per-ticker sentiment score [-1, +1].
    Weights signals by account influence (engagement) if available.
    """

    @staticmethod
    def aggregate(signals: List[StockSignal]) -> dict:
        """
        Returns {ticker: weighted_score} where score ∈ [-1, +1].
        """
        from collections import defaultdict
        scores = defaultdict(list)
        for s in signals:
            scores[s.ticker].append(s.numeric)

        return {
            ticker: float(sum(vals) / len(vals))
            for ticker, vals in scores.items()
            if vals
        }


# ─── Mock Data Source (replace with real scraper) ─────────────────────────────

class MockTwitterSource:
    """
    Placeholder — swap for a real Twitter/X API client.
    Returns synthetic posts for testing the pipeline end-to-end.
    """

    SAMPLE_POSTS = [
        Post(
            account="cathiewood",
            text="NVDA is the backbone of the AI revolution. "
                 "We're adding to our position. This is a multi-decade opportunity.",
            timestamp="2026-01-10T09:30:00Z",
        ),
        Post(
            account="chamath",
            text="Honestly I think $IONQ is way ahead of everyone in quantum. "
                 "Long and strong.",
            timestamp="2026-01-10T10:00:00Z",
        ),
        Post(
            account="jimcramer",
            text="Sell Rivian now. The EV hype is over. "
                 "Rotate into Nvidia and AMD instead.",
            timestamp="2026-01-10T11:00:00Z",
        ),
        Post(
            account="sama",
            text="CRSP gene editing results are extraordinary. "
                 "This is the future of medicine.",
            timestamp="2026-01-10T12:00:00Z",
        ),
        Post(
            account="elonmusk",
            text="Rocket Lab ($RKLB) is doing incredible work.",
            timestamp="2026-01-10T14:00:00Z",
        ),
    ]

    def get_posts(self) -> List[Post]:
        return self.SAMPLE_POSTS

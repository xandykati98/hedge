"""
HedgeFund Config — Future Tech Universe
Add/remove stocks per sector freely.
"""

from dataclasses import dataclass, field
from typing import Dict, List

# ─── Stock Universe ────────────────────────────────────────────────────────────
UNIVERSE: Dict[str, List[str]] = {
    "semiconductors": [
        "NVDA", "AMD", "INTC", "ASML", "TSM",
        "QCOM", "AVGO", "MRVL", "AMAT", "LRCX",
    ],
    "artificial_intelligence": [
        "MSFT", "GOOGL", "META", "PLTR", "AI",
        "SOUN", "BBAI", "GFAI",
    ],
    "optical_conductors": [
        "IIVI", "LITE", "FNSR", "NPTN",  # photonics / optical networking
        "VIAV", "COHR",
    ],
    "bioengineering": [
        "CRSP", "EDIT", "NTLA", "BEAM",  # CRISPR / gene editing
        "ILMN", "PACB",                  # genomic sequencing
        "MRNA", "BNTX",                  # mRNA platforms
    ],
    "space_tech": [
        "RKLB", "ASTR", "ASTS", "LUNR",
        "BA", "LMT", "RTX",
    ],
    "quantum_computing": [
        "IBM", "IONQ", "RGTI", "QUBT",
    ],
    "energy_tech": [
        "ENPH", "SEDG", "PLUG", "BE",
        "FCEL", "BLDP",
    ],
}

# Flat list for easy iteration
ALL_TICKERS: List[str] = [t for tickers in UNIVERSE.values() for t in tickers]


# ─── Data Settings ─────────────────────────────────────────────────────────────
@dataclass
class DataConfig:
    start_date: str = "2018-01-01"
    end_date: str = "2026-01-01"     # set None for today
    interval: str = "1d"             # 1d | 1h | 15m
    sequence_length: int = 64        # context window fed to Chronos
    prediction_horizon: int = 5      # days ahead to forecast
    val_split: float = 0.15
    test_split: float = 0.10


# ─── Chronos-2 Fine-Tuning Settings ───────────────────────────────────────────
@dataclass
class ChronosConfig:
    model_id: str = "amazon/chronos-t5-large"   # base model to fine-tune
    # Available sizes: tiny(9M) | mini(20M) | small(46M) | base(200M) | large(710M)
    device: str = "cuda"             # cuda | cpu | mps (Apple Silicon)
    precision: str = "bf16"          # bf16 | fp16 | fp32

    # LoRA hyper-params
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_target_modules: List[str] = field(
        default_factory=lambda: ["q", "v", "k", "o", "wi_0", "wi_1", "wo"]
    )

    # Training
    epochs: int = 10
    batch_size: int = 32
    learning_rate: float = 1e-4
    warmup_steps: int = 100
    weight_decay: float = 0.01
    gradient_clip: float = 1.0
    log_every_n_epochs: int = 10
    save_dir: str = "checkpoints/chronos_finetuned"

    # Covariate features sent alongside price
    use_covariates: bool = True


# ─── Signal / Portfolio Settings ──────────────────────────────────────────────
@dataclass
class PortfolioConfig:
    initial_capital: float = 1_000_000.0
    max_positions: int = 20
    position_size_pct: float = 0.05        # 5% per position
    stop_loss_pct: float = 0.07            # -7%
    take_profit_pct: float = 0.20          # +20%
    rebalance_freq: str = "weekly"         # daily | weekly | monthly
    sector_max_weight: float = 0.30        # no sector > 30%

    # Signal thresholds
    buy_quantile: float = 0.65            # predicted return in top 65th pct
    sell_quantile: float = 0.35           # predicted return in bottom 35th pct
    sentiment_weight: float = 0.20        # how much social signals influence score


# ─── Social / Sentiment Settings ──────────────────────────────────────────────
@dataclass
class SentimentConfig:
    # Claude model used for signal extraction from posts
    llm_model: str = "claude-opus-4-5"
    anthropic_api_key_env: str = "ANTHROPIC_API_KEY"

    # Twitter/X accounts to monitor (add your own)
    monitored_accounts: List[str] = field(default_factory=lambda: [
        "elonmusk", "cathiewood", "chamath", "sama",
        "GerberKawasaki", "StockMoe", "jimcramer",
    ])
    max_posts_per_account: int = 50
    lookback_days: int = 3


# ─── Master Config ─────────────────────────────────────────────────────────────
@dataclass
class HedgeFundConfig:
    data: DataConfig = field(default_factory=DataConfig)
    chronos: ChronosConfig = field(default_factory=ChronosConfig)
    portfolio: PortfolioConfig = field(default_factory=PortfolioConfig)
    sentiment: SentimentConfig = field(default_factory=SentimentConfig)
    log_level: str = "INFO"
    seed: int = 42


CFG = HedgeFundConfig()

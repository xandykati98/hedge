"""
models/chronos_finetuner.py
────────────────────────────
Fine-tunes Amazon Chronos-2 (T5 backbone) on your hedge-fund stock universe
using LoRA (via HuggingFace PEFT) so you preserve the pretrained world model
while adapting it to future-tech sector dynamics.

Architecture Overview:
  ┌────────────────────────────────────────────────────────────┐
  │  Chronos-2  (frozen T5 encoder-decoder)                    │
  │       ↑  LoRA adapters injected into Q/K/V/O + FFN        │
  │  Input: price context window  [seq_len]                    │
  │         + optional covariate matrix [seq_len × n_feats]   │
  │  Output: probabilistic forecast [horizon × num_quantiles] │
  └────────────────────────────────────────────────────────────┘

Dependencies:
  pip install chronos-forecasting transformers peft accelerate
"""

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from torch.optim import AdamW
from torch.optim.lr_scheduler import OneCycleLR

log = logging.getLogger(__name__)


# ─── Dataset ──────────────────────────────────────────────────────────────────

COVARIATE_COLS = [
    "rsi_14", "macd", "macd_hist", "bb_pct", "bb_width",
    "vol_ratio", "stoch_k", "atr_14",
    "ret_1d", "ret_5d", "ret_10d",
    "sma_cross_20_50",
]


class StockTimeSeriesDataset(Dataset):
    """
    Sliding-window dataset over a dict of {ticker: DataFrame}.

    Each sample:
        past_values   : float32 [seq_len]          — log-returns (target series)
        covariates    : float32 [seq_len, n_feats] — technical indicators
        future_values : float32 [horizon]          — ground-truth forward returns
    """

    def __init__(
        self,
        data: Dict[str, pd.DataFrame],
        seq_len: int = 64,
        horizon: int = 5,
        covariate_cols: List[str] = COVARIATE_COLS,
        split: str = "train",          # train | val | test
        val_frac: float = 0.15,
        test_frac: float = 0.10,
    ):
        self.seq_len = seq_len
        self.horizon = horizon
        self.covariate_cols = [c for c in covariate_cols if c in next(iter(data.values())).columns]

        self.samples: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []

        for ticker, df in data.items():
            prices  = df["Close"].values.astype(np.float32)
            log_ret = np.diff(np.log(prices + 1e-9)).astype(np.float32)  # stationary
            covars  = df[self.covariate_cols].values.astype(np.float32)

            n = len(log_ret)
            n_test  = int(n * test_frac)
            n_val   = int(n * val_frac)
            n_train = n - n_test - n_val

            if split == "train":
                idx_range = range(seq_len, n_train - horizon)
            elif split == "val":
                idx_range = range(n_train, n_train + n_val - horizon)
            else:  # test
                idx_range = range(n_train + n_val, n - horizon)

            for i in idx_range:
                past   = log_ret[i - seq_len : i]                    # [seq_len]
                cov    = covars[i - seq_len : i]                     # [seq_len, feats]
                future = log_ret[i : i + horizon]                    # [horizon]
                if not (np.isnan(past).any() or np.isnan(cov).any() or np.isnan(future).any()):
                    self.samples.append((past, cov, future))

        log.info(f"[{split}] Built dataset with {len(self.samples)} samples")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        past, cov, future = self.samples[idx]
        return {
            "past_values"  : torch.tensor(past,   dtype=torch.float32),
            "covariates"   : torch.tensor(cov,    dtype=torch.float32),
            "future_values": torch.tensor(future, dtype=torch.float32),
        }


# ─── LoRA Fine-Tuner ──────────────────────────────────────────────────────────

class ChronosFineTuner:
    """
    Wraps Chronos-2 + injects LoRA adapters + runs fine-tuning loop.

    Usage:
        tuner = ChronosFineTuner(cfg)
        tuner.setup(train_data, val_data)
        tuner.train()
        preds = tuner.predict(context_tensor)
    """

    def __init__(self, cfg):
        self.cfg = cfg.chronos
        self.device = torch.device(
            self.cfg.device if torch.cuda.is_available() else "cpu"
        )
        self.model = None
        self.pipeline = None

    # ── Setup ──────────────────────────────────────────────────────────────────

    def setup(
        self,
        train_data: Dict[str, pd.DataFrame],
        val_data:   Optional[Dict[str, pd.DataFrame]] = None,
    ):
        """Load Chronos-2, inject LoRA, build dataloaders."""
        self._load_model()
        self._inject_lora()

        seq_len  = self.cfg.sequence_length if hasattr(self.cfg, "sequence_length") else 64
        horizon  = self.cfg.prediction_horizon if hasattr(self.cfg, "prediction_horizon") else 5

        cfg_d = self.cfg
        self.train_ds = StockTimeSeriesDataset(train_data, seq_len=seq_len, horizon=horizon, split="train")
        self.val_ds   = StockTimeSeriesDataset(train_data, seq_len=seq_len, horizon=horizon, split="val")

        self.train_dl = DataLoader(self.train_ds, batch_size=cfg_d.batch_size, shuffle=True,  num_workers=4, pin_memory=True)
        self.val_dl   = DataLoader(self.val_ds,   batch_size=cfg_d.batch_size, shuffle=False, num_workers=2, pin_memory=True)

        log.info(f"Train: {len(self.train_ds)} | Val: {len(self.val_ds)} samples")

    def _load_model(self):
        """Load pretrained Chronos-2 in HuggingFace Transformers format."""
        try:
            from chronos import ChronosPipeline
        except ImportError:
            raise ImportError("pip install chronos-forecasting")

        log.info(f"Loading {self.cfg.model_id} ...")
        dtype = {
            "bf16": torch.bfloat16,
            "fp16": torch.float16,
        }.get(self.cfg.precision, torch.float32)

        # Load the underlying T5 model for fine-tuning
        from transformers import AutoModelForSeq2SeqLM, AutoConfig
        self.hf_model = AutoModelForSeq2SeqLM.from_pretrained(
            self.cfg.model_id,
            torch_dtype=dtype,
            trust_remote_code=True,
        ).to(self.device)

        # Also keep pipeline for zero-shot inference
        self.pipeline = ChronosPipeline.from_pretrained(
            self.cfg.model_id,
            device_map=str(self.device),
            torch_dtype=dtype,
        )
        log.info("Model loaded.")

    def _inject_lora(self):
        """Injects LoRA adapters into the T5 attention + FFN layers."""
        try:
            from peft import LoraConfig, get_peft_model, TaskType
        except ImportError:
            raise ImportError("pip install peft")

        lora_cfg = LoraConfig(
            task_type=TaskType.SEQ_2_SEQ_LM,
            r=self.cfg.lora_r,
            lora_alpha=self.cfg.lora_alpha,
            lora_dropout=self.cfg.lora_dropout,
            target_modules=self.cfg.lora_target_modules,
            bias="none",
        )
        self.hf_model = get_peft_model(self.hf_model, lora_cfg)
        self.hf_model.print_trainable_parameters()

    # ── Training ───────────────────────────────────────────────────────────────

    def train(self):
        """Full fine-tuning loop with AdamW + OneCycleLR."""
        cfg = self.cfg
        model = self.hf_model.train()

        optimizer = AdamW(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=cfg.learning_rate,
            weight_decay=cfg.weight_decay,
        )
        scheduler = OneCycleLR(
            optimizer,
            max_lr=cfg.learning_rate,
            steps_per_epoch=len(self.train_dl),
            epochs=cfg.epochs,
            pct_start=0.1,
        )

        best_val_loss = float("inf")
        save_path = Path(cfg.save_dir)
        save_path.mkdir(parents=True, exist_ok=True)

        n_train_batches = len(self.train_dl)
        n_val_batches = len(self.val_dl)
        log.info(
            f"Starting training: {cfg.epochs} epoch(s), "
            f"{n_train_batches} train batches / epoch, "
            f"{n_val_batches} val batches / epoch, device={self.device}"
        )

        for epoch in range(cfg.epochs):
            # ── Train epoch ────────────────────────────────────────────────────
            model.train()
            train_loss = 0.0
            for batch in self.train_dl:
                past    = batch["past_values"].to(self.device)   # [B, seq_len]
                future  = batch["future_values"].to(self.device) # [B, horizon]

                # Chronos T5: input_ids = tokenized past, labels = tokenized future
                # We use the raw float inputs via the model's patch embedding
                outputs = model(
                    input_ids=self._encode_series(past),
                    labels=self._encode_series(future),
                )
                loss = outputs.loss
                loss.backward()

                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.gradient_clip)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                train_loss += loss.item()

            avg_train = train_loss / len(self.train_dl)

            # ── Val epoch ──────────────────────────────────────────────────────
            model.eval()
            val_loss = 0.0
            with torch.no_grad():
                for batch in self.val_dl:
                    past   = batch["past_values"].to(self.device)
                    future = batch["future_values"].to(self.device)
                    out    = model(
                        input_ids=self._encode_series(past),
                        labels=self._encode_series(future),
                    )
                    val_loss += out.loss.item()
            avg_val = val_loss / len(self.val_dl)

            epoch_1based = epoch + 1
            if (
                epoch_1based == 1
                or epoch_1based % cfg.log_every_n_epochs == 0
                or epoch_1based == cfg.epochs
            ):
                log.info(
                    f"Epoch {epoch_1based}/{cfg.epochs} | "
                    f"train={avg_train:.4f} | val={avg_val:.4f}"
                )

            if avg_val < best_val_loss:
                best_val_loss = avg_val
                model.save_pretrained(save_path / "best")
                log.info(f"  ✓ Saved best model (val={avg_val:.4f})")

        log.info("Training complete.")

    def _encode_series(self, values: torch.Tensor) -> torch.Tensor:
        """
        Tokenise float series → integer token IDs using Chronos' quantile bins.
        This is a simplified placeholder — the real Chronos tokenizer is
        accessed via the ChronosPipeline internals.
        """
        # Scale to [0, vocab_size-1] via rank-based quantization
        # In practice you access chronos_model.config and use its MeanScaleQuantileBins
        vocab_size = 4096
        flat   = values.view(-1)
        ranks  = torch.argsort(torch.argsort(flat)).float() / (len(flat) - 1 + 1e-9)
        tokens = (ranks * (vocab_size - 1)).long()
        return tokens.view(values.shape)

    # ── Inference ──────────────────────────────────────────────────────────────

    def predict(
        self,
        context: torch.Tensor,          # [seq_len] or [B, seq_len]
        num_samples: int = 20,
        horizon: int = 5,
    ) -> Dict[str, np.ndarray]:
        """
        Returns quantile forecasts:
          {
            'median'  : [B, horizon],
            'q10'     : [B, horizon],
            'q90'     : [B, horizon],
            'samples' : [B, num_samples, horizon],
          }
        """
        if self.pipeline is None:
            raise RuntimeError("Call setup() first.")

        if context.dim() == 1:
            context = context.unsqueeze(0)

        forecast = self.pipeline.predict(
            context=context,
            prediction_length=horizon,
            num_samples=num_samples,
        )  # [B, num_samples, horizon]

        samples = forecast.numpy()
        return {
            "median" : np.median(samples, axis=1),
            "q10"    : np.quantile(samples, 0.1, axis=1),
            "q90"    : np.quantile(samples, 0.9, axis=1),
            "samples": samples,
        }

    def load_finetuned(self, checkpoint_dir: Optional[str] = None):
        """Load a previously fine-tuned LoRA checkpoint."""
        from peft import PeftModel
        path = checkpoint_dir or str(Path(self.cfg.save_dir) / "best")
        log.info(f"Loading fine-tuned weights from {path}")
        self._load_model()
        self.hf_model = PeftModel.from_pretrained(self.hf_model, path)
        self.hf_model = self.hf_model.merge_and_unload()   # merge LoRA → full weights
        log.info("Fine-tuned model loaded and merged.")

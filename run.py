"""
MLOps Batch Job — rolling-mean signal pipeline.

Usage:
    python run.py --input data.csv --config config.yaml \
                  --output metrics.json --log-file run.log
"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="MLOps rolling-mean signal pipeline")
    parser.add_argument("--input",    required=True, help="Path to input CSV file")
    parser.add_argument("--config",   required=True, help="Path to YAML config file")
    parser.add_argument("--output",   required=True, help="Path to output metrics JSON")
    parser.add_argument("--log-file", required=True, dest="log_file",
                        help="Path to log file")
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------

def setup_logging(log_file: str) -> logging.Logger:
    logger = logging.getLogger("mlops_pipeline")
    logger.setLevel(logging.DEBUG)

    fmt = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S"
    )

    # File handler — always DEBUG
    fh = logging.FileHandler(log_file, mode="w")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    # Console handler — INFO and above
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO)
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    return logger


# ---------------------------------------------------------------------------
# Config loading & validation
# ---------------------------------------------------------------------------

REQUIRED_CONFIG_KEYS = {"seed", "window", "version"}


def load_config(config_path: str, logger: logging.Logger) -> dict:
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with path.open() as f:
        cfg = yaml.safe_load(f)

    if not isinstance(cfg, dict):
        raise ValueError("Config file is empty or not a valid YAML mapping.")

    missing = REQUIRED_CONFIG_KEYS - cfg.keys()
    if missing:
        raise ValueError(f"Config missing required keys: {missing}")

    # Type / range checks
    if not isinstance(cfg["seed"], int):
        raise ValueError(f"'seed' must be an integer, got: {type(cfg['seed'])}")
    if not isinstance(cfg["window"], int) or cfg["window"] < 1:
        raise ValueError(f"'window' must be a positive integer, got: {cfg['window']}")
    if not isinstance(cfg["version"], str) or not cfg["version"].strip():
        raise ValueError("'version' must be a non-empty string.")

    logger.info(
        "Config loaded — seed=%s  window=%s  version=%s",
        cfg["seed"], cfg["window"], cfg["version"]
    )
    return cfg


# ---------------------------------------------------------------------------
# Dataset loading & validation
# ---------------------------------------------------------------------------

def load_dataset(input_path: str, logger: logging.Logger) -> pd.DataFrame:
    path = Path(input_path)
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    try:
        df = pd.read_csv(path)
    except Exception as exc:
        raise ValueError(f"Failed to parse CSV: {exc}") from exc

    if df.empty:
        raise ValueError("Input CSV is empty.")

    if "close" not in df.columns:
        raise ValueError(
            f"Required column 'close' not found. Columns present: {list(df.columns)}"
        )

    if not pd.api.types.is_numeric_dtype(df["close"]):
        raise ValueError("Column 'close' must contain numeric values.")

    null_count = df["close"].isna().sum()
    if null_count > 0:
        logger.warning("'close' column has %d NaN value(s) — they will be excluded.", null_count)

    logger.info("Dataset loaded — %d rows, %d columns", len(df), len(df.columns))
    logger.debug("Columns: %s", list(df.columns))
    return df


# ---------------------------------------------------------------------------
# Processing
# ---------------------------------------------------------------------------

def compute_rolling_mean(series: pd.Series, window: int, logger: logging.Logger) -> pd.Series:
    """
    Compute rolling mean with min_periods=window so the first (window-1) rows
    produce NaN.  Those rows are excluded from signal computation.
    """
    rolling_mean = series.rolling(window=window, min_periods=window).mean()
    valid = rolling_mean.notna().sum()
    logger.info(
        "Rolling mean computed — window=%d, valid rows=%d, NaN rows=%d",
        window, valid, len(series) - valid
    )
    return rolling_mean


def compute_signal(close: pd.Series, rolling_mean: pd.Series,
                   logger: logging.Logger) -> pd.Series:
    """
    signal = 1 where close > rolling_mean, else 0.
    Rows where rolling_mean is NaN are excluded (signal = NaN, then dropped).
    """
    mask = rolling_mean.notna()
    signal = pd.Series(np.nan, index=close.index)
    signal[mask] = (close[mask] > rolling_mean[mask]).astype(int)
    valid_signals = signal.dropna()
    rate = valid_signals.mean()
    logger.info(
        "Signal generated — valid rows=%d, signal_rate=%.6f", len(valid_signals), rate
    )
    logger.debug(
        "Signal distribution — 1s=%d, 0s=%d",
        int(valid_signals.sum()), int((valid_signals == 0).sum())
    )
    return signal


# ---------------------------------------------------------------------------
# Metrics I/O
# ---------------------------------------------------------------------------

def write_metrics(output_path: str, payload: dict, logger: logging.Logger) -> None:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        json.dump(payload, f, indent=2)
    logger.info("Metrics written to %s", output_path)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    args = parse_args()
    logger = setup_logging(args.log_file)

    start_ts = time.time()
    logger.info("=" * 60)
    logger.info("Job started")
    logger.info("Input:   %s", args.input)
    logger.info("Config:  %s", args.config)
    logger.info("Output:  %s", args.output)
    logger.info("Log:     %s", args.log_file)
    logger.info("=" * 60)

    version = "unknown"  # fallback for error payload

    try:
        # 1) Config
        cfg = load_config(args.config, logger)
        version = cfg["version"]
        seed: int = cfg["seed"]
        window: int = cfg["window"]

        # 2) Seed
        np.random.seed(seed)
        logger.debug("NumPy random seed set to %d", seed)

        # 3) Dataset
        df = load_dataset(args.input, logger)

        # 4) Rolling mean
        logger.info("Computing rolling mean (window=%d)…", window)
        df["rolling_mean"] = compute_rolling_mean(df["close"], window, logger)

        # 5) Signal
        logger.info("Generating binary signal…")
        df["signal"] = compute_signal(df["close"], df["rolling_mean"], logger)

        # 6) Metrics
        valid_signals = df["signal"].dropna()
        rows_processed = len(valid_signals)
        signal_rate = round(float(valid_signals.mean()), 4)
        latency_ms = int((time.time() - start_ts) * 1000)

        metrics = {
            "version": version,
            "rows_processed": rows_processed,
            "metric": "signal_rate",
            "value": signal_rate,
            "latency_ms": latency_ms,
            "seed": seed,
            "status": "success",
        }

        write_metrics(args.output, metrics, logger)

        logger.info("-" * 60)
        logger.info("METRICS SUMMARY")
        for k, v in metrics.items():
            logger.info("  %-20s %s", k, v)
        logger.info("-" * 60)
        logger.info("Job completed successfully — latency=%d ms", latency_ms)

        # Print final metrics JSON to stdout (required by Docker spec)
        print(json.dumps(metrics, indent=2))
        sys.exit(0)

    except Exception as exc:  # pylint: disable=broad-except
        latency_ms = int((time.time() - start_ts) * 1000)
        logger.error("Job failed: %s", exc, exc_info=True)

        error_payload = {
            "version": version,
            "status": "error",
            "error_message": str(exc),
        }

        try:
            write_metrics(args.output, error_payload, logger)
        except Exception as write_exc:  # pylint: disable=broad-except
            logger.error("Could not write error metrics: %s", write_exc)

        print(json.dumps(error_payload, indent=2), file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()

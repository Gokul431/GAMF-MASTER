"""Structured logging utilities for GAMF phase scripts and notebooks."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

from gamf.config import LOGS_DIR


def get_logger(name: str, log_file: str = "gamf_pipeline.log", level: int = logging.INFO) -> logging.Logger:
    """Return a configured logger writing to both stdout and logs/<log_file>."""
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(name)
    logger.setLevel(level)

    if not logger.handlers:
        fmt = logging.Formatter(
            fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        stream_handler = logging.StreamHandler(sys.stdout)
        stream_handler.setFormatter(fmt)
        logger.addHandler(stream_handler)

        file_path = Path(LOGS_DIR) / log_file
        file_handler = logging.FileHandler(file_path, encoding="utf-8")
        file_handler.setFormatter(fmt)
        logger.addHandler(file_handler)

    logger.propagate = False
    return logger


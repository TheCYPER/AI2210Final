"""Logging setup shared by every module."""

import logging
from pathlib import Path


def setup_logger(
    name: str = "main",
    log_file: str = "outputs/logs/main.log",
    level: str = "INFO",
) -> logging.Logger:
    """Configure the root logger once so all modules share its handlers."""
    root = logging.getLogger()
    if root.handlers:
        return logging.getLogger(name)

    root.setLevel(getattr(logging, level))
    formatter = logging.Formatter(
        "%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    console = logging.StreamHandler()
    console.setFormatter(formatter)
    root.addHandler(console)

    log_path = Path(log_file)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    file_handler = logging.FileHandler(log_path)
    file_handler.setFormatter(formatter)
    root.addHandler(file_handler)

    return logging.getLogger(name)

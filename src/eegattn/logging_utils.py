"""Write messages to the screen and to a log file."""
import logging
from pathlib import Path


def get_logger(name, log_dir="results/logs"):
    logger = logging.getLogger(name)
    if logger.handlers:            # already set up: avoid duplicate lines
        return logger
    logger.setLevel(logging.INFO)
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    for handler in (logging.StreamHandler(), logging.FileHandler(Path(log_dir) / f"{name}.log")):
        handler.setFormatter(fmt)
        logger.addHandler(handler)
    return logger

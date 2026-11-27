"""Configuration from environment variables and CLI defaults."""
import os
from pathlib import Path


def defaults():
    """Return default input, output and logging level from environment."""
    return (Path(os.getenv('DATA_PATH', 'data/input/images')),
            Path(os.getenv('OUTPUT_DIR', 'data/output')),
            os.getenv('LOG_LEVEL', 'INFO'))

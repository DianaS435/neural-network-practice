"""Shared logging configuration."""
import logging


def configure(level):
    """Configure console logging at the requested level."""
    logging.basicConfig(level=level.upper(),
                        format='%(levelname)s %(threadName)s: %(message)s')

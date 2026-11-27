"""Recursive scanning and numeric conversion."""
import csv
from pathlib import Path

import numpy as np
from PIL import Image

IMAGE_EXTENSIONS = {'.png', '.jpg', '.jpeg', '.bmp'}


def scan(path, extensions):
    """Yield matching paths recursively from path, ignoring case."""
    root = Path(path)
    if not root.is_dir():
        raise ValueError(f'Not a directory: {root}')
    allowed = {'.' + ext.lower().lstrip('.') for ext in extensions}
    for item in sorted(root.rglob('*')):
        if item.is_file() and item.suffix.lower() in allowed:
            yield item


def read_array(path, size):
    """Read an image as RGB or numeric CSV with a header; return float array."""
    if path.suffix.lower() in IMAGE_EXTENSIONS:
        with Image.open(path) as image:
            return np.asarray(image.convert('RGB').resize((size, size)),
                              dtype=np.float32) / 255.0
    if path.suffix.lower() == '.csv':
        with path.open(encoding='utf-8-sig', newline='') as source:
            rows = csv.reader(source)
            header = next(rows, [])
            values = np.asarray(list(rows), dtype=np.float32)
        if (values.ndim != 2 or not values.size
                or len(header) != values.shape[1]
                or not np.isfinite(values).all()):
            raise ValueError(f'Invalid numeric CSV: {path}')
        return values
    raise ValueError(f'Unsupported extension: {path.suffix}')


def combine(arrays, csv_mode=False):
    """Stack images or concatenate CSV rows and min-max scale columns."""
    if not arrays:
        raise ValueError('No matching files')
    if csv_mode:
        values = np.concatenate(arrays, axis=0)
        minimum = values.min(axis=0)
        span = values.max(axis=0) - minimum
        return (values - minimum) / np.where(span == 0, 1, span)
    return np.stack(arrays)

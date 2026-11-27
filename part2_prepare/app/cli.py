"""Command line entry point for data preparation and diagnostics."""
import argparse
import importlib.metadata
import logging
from pathlib import Path
import platform
import shutil
import subprocess
import time

import numpy as np

from .config import defaults
from .logging_config import configure
from .scanner import IMAGE_EXTENSIONS, combine, read_array, scan


def prepare(args):
    """Convert matching files using parsed args and save a NumPy array."""
    started = time.perf_counter()
    paths = list(scan(args.path, args.ext))
    types = {path.suffix.lower() for path in paths}
    if '.csv' in types and len(types) > 1:
        raise ValueError('Run separate commands for CSV and images')
    if types - IMAGE_EXTENSIONS - {'.csv'}:
        raise ValueError('Unsupported extension')
    values = combine([read_array(path, args.size) for path in paths],
                     csv_mode=types == {'.csv'})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.output, values, allow_pickle=False)
    print(f'Files: {len(paths)}; shape: {values.shape}; dtype: {values.dtype}')
    print(f'Range: {values.min():.4f} .. {values.max():.4f}')
    print(f'Time: {time.perf_counter() - started:.4f} s')
    print(f'Output: {args.output}')


def doctor():
    """Print environment diagnostics and check NVIDIA GPU via subprocess."""
    print('Python:', platform.python_version())
    print('Working directory:', Path.cwd())
    for package in ('numpy', 'Pillow', 'tensorflow', 'torch'):
        try:
            print(package + ':', importlib.metadata.version(package))
        except importlib.metadata.PackageNotFoundError:
            print(package + ': not installed (TF/torch optional)')
    print('Free disk bytes:', shutil.disk_usage(Path.cwd()).free)
    try:
        result = subprocess.run(['nvidia-smi', '--query-gpu=name,driver_version',
                                 '--format=csv,noheader'], capture_output=True,
                                text=True, timeout=10, check=True)
        print('NVIDIA GPU:', result.stdout.strip())
        print('CUDA runtime not verified; NVIDIA driver detected')
    except (OSError, subprocess.SubprocessError) as error:
        print('CUDA/GPU not confirmed:', error)


def main():
    """Parse CLI arguments, execute command and return exit code."""
    path, output, level = defaults()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--log-level', default=level)
    commands = parser.add_subparsers(dest='command', required=True)
    prep = commands.add_parser('prepare')
    prep.add_argument('--path', type=Path, default=path)
    prep.add_argument('--ext', nargs='+', default=['png', 'jpg'])
    prep.add_argument('--output', type=Path, default=output / 'prepared.npy')
    prep.add_argument('--size', type=int, default=64)
    commands.add_parser('doctor')
    args = parser.parse_args()
    try:
        configure(args.log_level)
        if args.command == 'prepare':
            if args.size <= 0 or args.output.suffix != '.npy':
                raise ValueError('Positive size and .npy output required')
            prepare(args)
        else:
            doctor()
        return 0
    except (OSError, ValueError, RuntimeError) as error:
        logging.error('%s', error)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())

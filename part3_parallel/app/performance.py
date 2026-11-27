"""Benchmark sequential and parallel augmentation."""
import argparse
import json
import logging
from pathlib import Path
import time

import numpy as np

from part2_prepare.app.config import defaults
from part2_prepare.app.logging_config import configure
from part2_prepare.app.scanner import IMAGE_EXTENSIONS
from .producer_consumer import parallel, sequential


def main():
    """Parse benchmark options, run both modes, save data and JSON report."""
    path, output, level = defaults()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--path', type=Path, default=path)
    parser.add_argument('--ext', nargs='+', default=['png', 'jpg'])
    parser.add_argument('--output-dir', type=Path, default=output)
    parser.add_argument('--readers', type=int, default=3)
    parser.add_argument('--processes', type=int, default=2)
    parser.add_argument('--size', type=int, default=64)
    parser.add_argument('--log-level', default=level)
    args = parser.parse_args()
    try:
        configure(args.log_level)
        if min(args.readers, args.processes, args.size) < 1:
            raise ValueError('Worker counts and size must be positive')
        if {'.' + ext.lower().lstrip('.') for ext in args.ext} - IMAGE_EXTENSIONS:
            raise ValueError('Images only')
        start = time.perf_counter()
        first = sequential(args.path, args.ext, args.size)
        sequential_time = time.perf_counter() - start
        start = time.perf_counter()
        second = parallel(args.path, args.ext, args.size, args.readers,
                          args.processes)
        parallel_time = time.perf_counter() - start
        same = bool(np.array_equal(first, second))
        if not same:
            raise ValueError('Sequential and parallel output differ')
        report = {'files': len(second) // 4, 'augmented_shape': list(second.shape),
                  'readers': args.readers, 'processes': args.processes,
                  'sequential_seconds': sequential_time,
                  'parallel_seconds': parallel_time,
                  'speedup': sequential_time / parallel_time,
                  'identical_results': same}
        args.output_dir.mkdir(parents=True, exist_ok=True)
        np.save(args.output_dir / 'augmented.npy', second, allow_pickle=False)
        report_path = args.output_dir / 'performance_report.json'
        report_path.write_text(json.dumps(report, indent=2), encoding='utf-8')
        print(json.dumps(report, indent=2))
        print('Saved:', report_path)
        return 0
    except (OSError, ValueError, RuntimeError) as error:
        logging.error('%s', error)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())

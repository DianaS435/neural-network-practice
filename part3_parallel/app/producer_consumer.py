"""Bounded threaded reading and process-pool augmentation."""
import logging
import multiprocessing as mp
from queue import Queue
import threading

import numpy as np

from part2_prepare.app.scanner import read_array, scan
from .augment import augment


def sequential(path, extensions, size):
    """Read and augment matching images sequentially; return stacked array."""
    results = [augment((index, read_array(file, size)))[1]
               for index, file in enumerate(scan(path, extensions))]
    if not results:
        raise ValueError('No images')
    return np.concatenate(results)


def parallel(path, extensions, size, readers, processes):
    """Run producer, reader threads and process pool; return ordered array."""
    paths = Queue(maxsize=readers * 2)
    arrays = Queue(maxsize=readers * 2)
    errors = Queue()
    lock = threading.Lock()
    count = 0
    results = {}
    pending = []

    def producer():
        try:
            for index, file in enumerate(scan(path, extensions)):
                paths.put((index, file))
        except (OSError, ValueError) as error:
            errors.put(error)
        finally:
            for _ in range(readers):
                paths.put(None)
            logging.info('Producer finished scanning')

    def consumer():
        nonlocal count
        while True:
            item = paths.get()
            if item is None:
                arrays.put(None)
                return
            index, file = item
            try:
                arrays.put((index, read_array(file, size)))
                with lock:
                    count += 1
                    logging.info('Read %s (total %d)', file.name, count)
            except (OSError, ValueError) as error:
                errors.put(error)

    def collect(result):
        index, images = result
        results[index] = images

    with mp.get_context('spawn').Pool(processes) as pool:
        workers = [threading.Thread(target=consumer, name=f'Reader-{i + 1}')
                   for i in range(readers)]
        source = threading.Thread(target=producer, name='Producer')
        for worker in workers:
            worker.start()
        source.start()
        finished = 0
        while finished < readers:
            task = arrays.get()
            if task is None:
                finished += 1
            else:
                pending.append(pool.apply_async(augment, (task,),
                                                callback=collect))
        source.join()
        for worker in workers:
            worker.join()
        pool.close()
        pool.join()
        for job in pending:
            job.get()
    if not errors.empty():
        raise errors.get()
    if not results:
        raise ValueError('No images')
    logging.info('All threads and processes joined; files=%d', count)
    return np.concatenate([results[index] for index in sorted(results)])

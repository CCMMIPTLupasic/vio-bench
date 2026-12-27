"""Bounded offline lookahead for independent Lucas–Kanade measurements."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from itertools import islice


@contextmanager
def ordered_observer(factory, starts, workers, chunk=6):
    """Compute tracks in parallel, consuming them strictly in input order.

    Each block owns its three-frame anchor cache. Only observations (never
    pose or scale updates) are evaluated out of order. Limit in-flight work
    to two blocks per worker and propagate a measurement error on consumption.
    """
    if workers < 1 or chunk < 1:
        raise ValueError("Positive worker and chunk counts required")
    if workers == 1:
        yield factory()
        return
    starts = iter(starts)

    def evaluate(indices):
        observe = factory()
        return [(k, observe(k)) for k in indices]

    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending, ready = deque(), deque()

        def submit():
            group = tuple(islice(starts, chunk))
            if group:
                pending.append(pool.submit(evaluate, group))

        def get(k):
            if not ready:
                if not pending:
                    raise ValueError("Unexpected packet after end of sequence")
                ready.extend(pending.popleft().result())
                submit()
            idx, rows = ready.popleft()
            if idx != k:
                raise ValueError("Inconsistent packet order")
            return rows

        for _ in range(2*workers):
            submit()
        try:
            yield get
        finally:
            for future in pending:
                future.cancel()

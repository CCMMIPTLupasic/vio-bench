"""Generate the concurrent version of the verified RGB-D input validator."""
from hashlib import sha256
from pathlib import Path
import ast


DIGEST = '6ad0064d9776fbb60415a7dd21e8c4b420cb5ba0813298609711edf21f3db9d1'


def parallel_source(path, workers):
    """Only independent image/metric depth checks move to worker threads."""
    if not isinstance(workers, int) or workers < 1:
        raise ValueError('Expected a positive worker count')
    raw = Path(path).read_bytes()
    if sha256(raw).hexdigest() != DIGEST:
        raise ValueError('Unsupported RGB-D input provider')
    src = raw.decode()
    if workers == 1:
        return src
    start = src.index('        for timestamp, image in rows:', src.index('    def validate_all('))
    body = src.index('            decoded =', start)
    end = src.index('            count += n > 0', body)
    after = src.index('        if not pixels:', end)
    # The conversion, checksum checks and native failure paths are preserved.
    # Reduce only integers and offsets in the original row order. No image or
    # depth array escapes a worker, even while the next block is being read.
    result = src[:start]+'''        from concurrent.futures import ThreadPoolExecutor

        def check(row):
            timestamp, image = row
'''+src[body:end]+'''            return timestamp, n

        with ThreadPoolExecutor(max_workers='''+str(workers)+''') as pool:
            checked = pool.map(check, rows)
            for timestamp, n in checked:
'''+''.join('    '+line for line in src[end:after].splitlines(True))+src[after:]
    ast.parse(result)
    return result

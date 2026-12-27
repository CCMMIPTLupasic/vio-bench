from pathlib import Path
import ast
import zipfile

import numpy as np
import pytest

from .parallel_validation import parallel_source


def test_parallel_checks_preserve_counts_and_propagate_input_errors(tmp_path):
    with zipfile.ZipFile(Path(__file__).with_name('reference-runtime-20261211.zip')) as z:
        path = Path(z.extract('runtime/rgbd_inputs.py', tmp_path))
    def validator(n):
        tree = ast.parse(parallel_source(path, n))
        method, = (f for f in ast.walk(tree) if isinstance(f, ast.FunctionDef)
                   and f.name == 'validate_all')
        scope = {'np': np, 'cv2': Cv, 'within': lambda root, name: name}
        exec(compile(ast.Module(body=[method], type_ignores=[]), str(path), 'exec'), scope)
        return scope['validate_all']

    class Cv:
        IMREAD_UNCHANGED = 0

        @staticmethod
        def imread(name, flag):
            if name == 'bad':
                return None
            return np.zeros((2, 4), dtype=np.uint8)

    class Sequence:
        shape = (2, 4)
        root = tmp_path
        rows = [(i, f'{i}.png') for i in range(13)]
        frames = {i: {'path': 'depth' if i else None, 'depth_timestamp_ns': 2*i} for i in range(13)}
        identity = {}
        manifest = {}

        def load(self, t, image):
            if image == 'corrupt':
                raise ValueError('depth hash')
            return None, np.full(self.shape, t > 8)

    one, four = validator(1), validator(4)
    seq = Sequence()
    assert one(seq) == four(seq)
    assert four(seq)['valid_prior_pixels'] == 32
    for run in (one, four):
        with pytest.raises(ValueError, match='depth hash'):
            run(seq, [(0, 'corrupt')])
        with pytest.raises(ValueError, match='Image format'):
            run(seq, [(0, 'bad')])
        with pytest.raises(ValueError, match='no usable'):
            run(seq, seq.rows[:4])
    with pytest.raises(ValueError):
        validator(0)

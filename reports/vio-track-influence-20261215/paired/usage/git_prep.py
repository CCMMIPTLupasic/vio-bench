from pathlib import Path
src=Path(__file__).parent.resolve()
dest=src.parents[3]/'vio-track-influence/tools/track_influence'
p=dest/'usage_hooks.py'
assert not p.exists()
s=(src/'hook.py').read_text()
s=s.replace('"""Experimental hooks for actual TWIG Balanced. One estimator per process."""','''"""Ablation hooks for the 13 December Balanced GPU overlay.

Install immediately before run_online.main(), in an isolated worker with
the lab sparse_frontend module. No change to standard TWIG unless installed.
See USAGE.md for assumptions and the artifacts for the exact runner.
"""''')
s=s.replace('            if mode == "pooled":','            if mode == "pooled" and model.kk.numel():')
s=s.replace('                    key = (','''                    if model.jj[idx].max() >= 100000 or model.o.valid_revision_count[idx].max() >= 100:
                        raise ValueError("Shuffle grouping exceeds experiment key limits")
                    key = (''')
s=s.replace('            plain = rows(*a, **kw)\n            model.o = saved\n            model.data_version = -1','''            try:
                plain = rows(*a, **kw)
            finally:
                model.o = saved
                model.data_version = -1''')
p.write_text(s)
s=(src/'stabilized.py').read_text()
functions=s[s.index('def refine('):s.index('def local(')] + s[s.index('def combine('):s.index('def streams(')]
(dst:=dest/'conditional.py').write_text('''"""Fixed-rotation experiments for frozen inputs and two-stream diagnostics."""

import numpy as np
from scipy.spatial.transform import Rotation

from .core import project_jacobian


'''+functions.replace('    points = X @','''    """Optimize translation at the supplied rotation, C above pixel floor."""
    points = X @''').replace('    np.testing.assert_array_equal(base[:, 0], other[:, 0])','''    if (base.shape != other.shape or base.ndim != 2 or base.shape[1] != 8
        or not np.array_equal(base[:, 0], other[:, 0]) or len(base)<2
        or not np.isfinite(base).all() or not np.isfinite(other).all()
        or not np.all(np.diff(base[:,0])>0)):
        raise ValueError("Synchronized finite TUM poses required")
''').replace('assert np.min(n) > 1e-10','if np.min(n)<=1e-10:raise ValueError("Undefined step direction")'))
t=(src/'test_model.py').read_text()
t=t[:t.index('    g = {')]+'''    from .usage_hooks import install
'''+t[t.index('    model = Model()'):]
t=t.replace('g["install"](mode)','install(mode)').replace('configured(bundle, mode, monkeypatch)','configured(mode, monkeypatch)').replace('configured("u2" if mode.endswith("fresh") else "u1", mode, monkeypatch)','configured(mode, monkeypatch)').replace('the exact hooks in both uploaded GPU bundles','the isolated usage hooks').replace('test_uploaded_hook','test_usage_hook').replace('import torch','torch=pytest.importorskip("torch")')
(dest/'test_usage_hooks.py').write_text(t)
t=(src/'test_more.py').read_text()
t=t[t.index('def test_conditional_translation'):t.index('    np.testing.assert_allclose(\n        splice') if '    np.testing.assert_allclose(\n        splice' in t else t.index('    np.testing.assert_allclose(splice')]
(dest/'test_conditional.py').write_text('''import numpy as np
from scipy.spatial.transform import Rotation

from .conditional import combine,refine
from .core import project_jacobian

'''+t)

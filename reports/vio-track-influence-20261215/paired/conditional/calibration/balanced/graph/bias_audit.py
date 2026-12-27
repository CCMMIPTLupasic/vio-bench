"""Cross-check the small bias normal equations without BLAS matrix products."""

import csv, inspect, textwrap, warnings
import numpy as np
from tools.native_joint.motion_bias import fit_bias
from score import routes, root

src = textwrap.dedent(inspect.getsource(fit_bias))
src = (
    src.replace("X@z", "np.einsum('ij,j->i',X,z)")
    .replace("X.T @ (w[:, None]*X)", "np.einsum('ni,n,nj->ij',X,w,X)")
    .replace("X.T @ (w*yi)", "np.einsum('ni,n,n->i',X,w,yi)")
)
ns = {"np": np}
exec(src, ns)
rows = []
for n in routes:
    with np.load(root / "records" / (n + ".npz")) as z:
        for mode in ("main", "wide"):
            pairs = z[mode + "_pairs"]
            edges = z[mode + "_edges"]
            for _, end in edges[24::10]:
                if end < 10:
                    continue
                args = pairs[:end, 0], pairs[:end, 1:]
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    ref = fit_bias(*args)
                with np.errstate(all="raise"):
                    value = ns["fit_bias"](*args)
                assert np.isfinite(ref).all() and np.isfinite(value).all()
                np.testing.assert_allclose(value, ref, rtol=0.0, atol=1.0e-10)
                rows.append([n, mode, end, len(caught), np.max(abs(ref - value))])
print(len(rows), "updates. Max absolute difference", max(row[-1] for row in rows))

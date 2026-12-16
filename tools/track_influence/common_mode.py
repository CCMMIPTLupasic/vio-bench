"""Experimental, two-dimensional common-mode term for signed image residuals."""

import numpy as np


def solve_shared(normals, rhs, rho):
    """Apply inverse of (1-rho) I + rho N N^T to each column of rhs.

    The rows of N are unit normals to epipolar lines. A shared 2D pixel
    error projects differently onto each line. Work is linear in rows
    for a fixed number of right hand sides, using a 2 by 2 solve.
    """
    normals = np.asarray(normals, dtype=float)
    rhs = np.asarray(rhs, dtype=float)
    if (
        normals.ndim != 2
        or normals.shape[1] != 2
        or rhs.ndim != 2
        or len(normals) != len(rhs)
    ):
        raise ValueError("Expected N x 2 normals and N x K right hand sides")
    if not 0 <= rho < 1:
        raise ValueError("Expected 0 <= rho < 1")
    if not (np.isfinite(normals).all() and np.isfinite(rhs).all()):
        raise ValueError("Nonfinite inputs")
    d = 1.0 - rho
    system = d * np.eye(2) + rho * np.einsum("ni,nj->ij", normals, normals)
    projected = np.einsum("ni,nk->ik", normals, rhs)
    common = np.linalg.solve(system, rho * projected)
    return (rhs - np.einsum("ni,ik->nk", normals, common)) / d


def rotate_pair(
    steps, observed, direction, *, fraction=1.0, min_distance=0.1, max_degrees=10.0
):
    """Resolve axis sign against a visual baseline, rotate new increments once.

    All three inputs use the same Cartesian coordinate frame. The visual
    baseline may span more measurements than the two new increments.
    """
    from scipy.spatial.transform import Rotation

    steps, observed, direction = (
        np.asarray(x, dtype=float) for x in (steps, observed, direction)
    )
    if steps.shape != (2, 3) or observed.shape != (3,) or direction.shape != (3,):
        raise ValueError("Expected two increments and two 3D vectors")
    if not 0 <= fraction <= 1 or not 0 < max_degrees <= 90 or not min_distance > 0:
        raise ValueError("Invalid direction gate")
    if not all(np.isfinite(x).all() for x in (steps, observed, direction)):
        raise ValueError("Expected finite coordinates")
    length = np.linalg.norm(observed)
    scale = np.linalg.norm(direction)
    if length < min_distance or not scale:
        return steps.copy(), False
    a = observed / length
    b = direction / scale
    if a @ b < 0:
        b = -b
    cross = np.cross(a, b)
    size = np.linalg.norm(cross)
    angle = np.arctan2(size, a @ b)
    if angle > np.radians(max_degrees):
        return steps.copy(), False
    if size < 1.0e-12:
        return steps.copy(), True
    return Rotation.from_rotvec(cross * (fraction * angle / size)).apply(steps), True

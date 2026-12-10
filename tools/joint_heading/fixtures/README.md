`m3ed-w201-convergence.npz`: 24 raw tracks selected for temporal coverage from
the previously saved M3ED CPU-study window201;287 observations,12 camera frames.
Only the camera-window gyro span is retained. No GT or evaluation rotations.
Original input hashes and nominal-confidence provenance remain in metadata.

This is a numerical visual-solver regression, not an accuracy benchmark. The
example up vector is not a validated gravity calibration. Raw tracker confidence
was not saved in that old study, so the test explicitly uses nominal covariance.
With SciPy's loose LSMR defaults the80-evaluation budget is exhausted; tighter
bounded inner solves converge on the same factors. Do not select points by APE.

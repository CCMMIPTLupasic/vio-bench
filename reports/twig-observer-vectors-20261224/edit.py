from pathlib import Path
def edit(file,*args):
 p=Path(file+'.py')
 s=p.read_text()
 for old,new in args:
    assert s.count(old)==1,(file,old,s.count(old))
    s=s.replace(old,new)
 p.write_text(s)
edit('observer_motion',
('Pose directions are held fixed in this auxiliary term.', 'The auxiliary term holds the orientation of the camera fixed.'),
('''        if self.targets.shape[1] == 1:''','''        if self.targets.shape[1] == 1:'''),
('''        precision = self.inv_sd**2''','''        weight = self._weights(residual)
        return float(weight.sum() * (deriv @ deriv)), float(weight @ (residual @ deriv))

    def linearize_steps(self, delta, jac):
        """IRLS information and gradient w.r.t. gain and step corrections."""
        if self.targets.shape[1] == 1:
            length = np.linalg.norm(delta)
            jac = (delta[None,:] @ jac) / max(1.e-10, length)
            residual = length - self.targets
        else:
            residual = delta - self.targets
        weight = self._weights(residual)
        return weight.sum() * (jac.T @ jac), weight @ (residual @ jac)

    def _weights(self, residual):
        precision = self.inv_sd**2'''),
('''        weight = (mass / mass.sum()) * precision / scale
        return float(weight.sum() * (deriv @ deriv)), float(weight @ (residual @ deriv))''','''        return (mass / mass.sum()) * precision / scale'''))
edit('joint_packet',
('def _vision(packet, rows, K, T, gain):','def _vision(packet, rows, K, T, gain, basis=None):'),
('''    return r, J, A, np.minimum(i, j)''','''    edge = np.minimum(i, j)
    if basis is not None:
        # A forward observation sees p_i - p_j, i.e. minus the body step.
        diff = ((i-j)[:, None] * rho)[:, :, None] * (D @ basis[edge])
        A = np.concatenate((A[:, :, None], diff), axis=2)
    return r, J, A, edge'''),
('''*, normal_out=None, motion=None):''','''*, normal_out=None, motion=None, basis=None):'''),
('''    """Robust linearized MAP in [dtheta1, dtheta2, residual body bias, dgain]."""
    r, J, A, edge = _vision(packet, rows, K, T, gain)
    n = len(rows)
    H = np.zeros((n, 2, 10))''','''    """Robust MAP over rotations, bias, gain and optional step corrections."""
    r, J, A, edge = _vision(packet, rows, K, T, gain, basis)
    n = len(rows)
    dim = 10 if basis is None else 10 + basis.shape[2]
    H = np.zeros((n, 2, dim))'''),
('    H[:, :, 9] = A','    H[:, :, 9:] = A[:, :, None] if basis is None else A'),
('''    h = H.reshape(-1, 10)
    x = np.zeros(10)''','''        if basis is not None:
            local = np.einsum("nji,njk->nik", cam, basis)
            jac = np.concatenate((step[:, :, None], local), axis=2)
    if basis is not None:
        # The metric standard deviation is already included in the basis.
        expanded = np.eye(dim)
        expanded[:10, :10] = prior
        prior = expanded
        rhs = np.pad(rhs, (0, dim-10))
    h = H.reshape(-1, dim)
    x = np.zeros(dim)'''),
('''                if factor is not None:
                    info, grad = factor.linearize(step[i], lever[i], gain+x[9])
                    normal[9, 9] += info
                    b[9] += info*x[9] - grad''','''                if factor is None:
                    continue
                if basis is None:
                    info, grad = factor.linearize(step[i], lever[i], gain+x[9])
                    normal[9, 9] += info
                    b[9] += info*x[9] - grad
                else:
                    delta = gain*step[i] + lever[i] + jac[i] @ x[9:]
                    info, grad = factor.linearize_steps(delta, jac[i])
                    normal[9:, 9:] += info
                    b[9:] += info @ x[9:] - grad'''),
('        normal_out[:] = normal','''        if basis is not None:
            from .step_vectors import marginal_information
            normal = marginal_information(normal)
        normal_out[:] = normal'''),
('first, *, keep_covariance=False):','''first, *, keep_covariance=False, step_mode=None):
        if step_mode not in (None, "split", "vector"):
            raise ValueError("Expected split or vector step model")
        self.step_mode = step_mode'''),
('''        x = np.zeros(10)
        if rows is not None''','''        x = np.zeros(10)
        correction = None
        if rows is not None'''),
('''                dx = _solve(packet''','''                if self.step_mode:
                    from .step_vectors import basis
                    extra["basis"] = basis(np.diff(packet[:, 1:4], axis=0), gain, self.step_mode)
                dx = _solve(packet'''),
('''                    x = dx
                    gain += x[9]''','''                    x = dx[:10]
                    gain += x[9]
                    if len(dx) > 10:
                        correction = extra["basis"] @ dx[10:]'''),
('''        step = Rotation.from_rotvec(.5*(d[:-1]+d[1:])).apply(step)*gain''','''        if correction is not None:
            # Apply the same causal scale drift correction to both components.
            step += correction / (median + x[9] if noise.anchor_distance else gain)
        step = Rotation.from_rotvec(.5*(d[:-1]+d[1:])).apply(step)*gain'''))
edit('streaming',('    scale_continuity: bool = False','    scale_continuity: bool = False\n    observer_steps: Optional[str] = None'),
('        self.scale_continuity = tuning.scale_continuity','        self.scale_continuity = tuning.scale_continuity\n        self.observer_steps = tuning.observer_steps'),
('keep_covariance=self.window is not None)','keep_covariance=self.window is not None, step_mode=self.observer_steps)'))
edit('run_online',('    parser.add_argument("--observer-motion",','''    parser.add_argument("--observer-steps", choices=("split", "vector"),
                        help="Allow separate length or 3D corrections in balanced-observer")
    parser.add_argument("--observer-motion",'''),
('    if a.observer_motion:\n        if a.profile', '''    if a.observer_steps:
        if a.profile != "balanced-observer" or a.disparity_bias:
            parser.error("--observer-steps requires balanced-observer without --disparity-bias")
    if a.observer_motion:
        if a.profile'''),
('    if a.observer_motion:\n        options', '''    if a.observer_steps:
        options["stream_tuning"]["observer_steps"] = a.observer_steps
    if a.observer_motion:
        options'''))

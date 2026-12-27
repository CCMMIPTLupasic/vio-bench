from setup_exp import *
from difflib import unified_diff
name='tools/native_joint/velocity_window.py'
original=(e.src/name).read_text()
src=original.replace('    H[:4, :4] += np.linalg.inv(_prior(covariance, gain))\n    return _Node(t, q, gyro, velocity, force_mean, H)', '''    W = np.linalg.inv(_prior(covariance, gain))
    H[:4, :4] += W
    node = _Node(t, q, gyro, velocity, force_mean, H)
    node.scale_column = W[:, 3]
    return node''')
src=src.replace('def _solve(nodes, pairs):','def _solve(nodes, pairs, bias=0.):').replace('    U = U.reshape(7*n, 10)','''    if bias:
        # Shift the length component of the joint rotation/length prior.
        U[:, :4, 9] += bias * np.stack([u.scale_column for u in nodes])
    U = U.reshape(7*n, 10)''')
src=src.replace('def __init__(self, stamps, force, *, observer=False):','''def __init__(self, stamps, force, *, observer=False, scale_consensus=False):
        self.consensus = _Consensus() if scale_consensus else None''').replace('            self.nodes.clear()', '''            if self.consensus is not None:
                self.consensus = _Consensus()
            self.nodes.clear()''').replace('        return _solve(self.nodes, self.pairs)','''        if self.consensus is not None:
            return _solve(self.nodes, self.pairs, self.consensus.update(self.nodes))
        return _solve(self.nodes, self.pairs)''')
src+='''
 
class _Consensus:
    """Causal scale estimate from velocity changes in two nested intervals."""

    def __init__(self):
        self.recent = deque()
        self.info = self.rhs = 0.

    @staticmethod
    def _measure(nodes):
        if len(nodes) < 5:
            return 0., 0.
        t = np.array([u.time for u in nodes])
        t -= t.mean()
        w = t*t
        w -= w.mean()
        w -= t * (np.dot(t, w) / np.dot(t, t))
        w /= .5 * np.sum(np.abs(w))
        v = np.einsum("i,ij->j", w, np.array([u.velocity for u in nodes]))
        f = np.einsum("i,ij->j", w, np.array([u.force_mean for u in nodes]))
        m = .5 * (v + f)
        energy = m @ m
        shift = ((f-v) @ m) / max(energy, 1.e-12)
        cross = f-v-shift*m
        noise = .06**2
        weight = energy / (noise + cross@cross) * energy / (energy + noise)
        return shift, weight

    def update(self, nodes):
        t = nodes[-1].time
        if not self.recent or t-self.recent[-1].time >= 1. or self.recent[-1].time < nodes[0].time:
            self.info = self.rhs = 0.
            self.recent.clear()
            self.recent.extend(list(nodes)[:-1])
        dt = t-self.recent[-1].time
        self.recent.append(nodes[-1])
        while t-self.recent[0].time > 6.:
            self.recent.popleft()
        if t-self.recent[0].time >= .8*6. and len(self.recent) >= 5:
            u, a = self._measure([n for n in self.recent if t-n.time <= 3.])
            v, b = self._measure(self.recent)
            shift = .5*(u+v)
            weight = 2*a*b / (a+b+1.e-12)
            weight /= 1. + ((u-v)/.10)**2
            weight /= 1. + (shift/.20)**2
            decay = np.exp(-dt/45.*min(1., weight/10.))
            self.info = decay*self.info + weight*dt/3.
            self.rhs = decay*self.rhs + shift*weight*dt/3.
        return self.rhs / (.05**-2 + self.info)
'''.replace('\n \n','\n\n')
compile(src,name,'exec')
(out/'scale-consensus.patch').write_text(''.join(unified_diff(original.splitlines(True),src.splitlines(True),'a/'+name,'b/'+name)))
def validate_patch(n):
    import types
    module=types.ModuleType('tools.native_joint.velocity_exp')
    module.__package__='tools.native_joint'
    sys.modules[module.__name__]=module
    exec(src,module.__dict__)
    a=load(n);rows=[]
    for enabled in (False,True):
        def factory(*args,**kwargs):return module.VelocityWindow(*args,scale_consensus=enabled,**kwargs)
        with patch.object(vw,'VelocityWindow',factory):
            p,_=replay(a,None)
        target=np.load(out/(n+'-agree.npz'))['p'] if enabled else a['live']
        pos,angle=e.validate(p,target)
        rows.append(dict(route=n,enabled=int(enabled),max_position=pos,max_angle=angle))
        print(n,enabled,pos,angle,flush=True)
    return rows
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=3) as pool:save(out/'patch_check.csv',sum(pool.map(validate_patch,e.routes),[]))

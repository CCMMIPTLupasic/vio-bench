from deliver import snap,old,out,shutil,difflib
target=out/'adaptive'
def swap(s,old,new):
    assert s.count(old)==1,old
    return s.replace(old,new)
def build():
    if not (target/'tools').exists():shutil.copytree(snap/'tools',target/'tools',ignore=shutil.ignore_patterns('__pycache__'))
    rel=__import__('pathlib').Path('tools/native_joint')
    patch=''
    def write(name,s):
        nonlocal patch
        orig=snap/rel/name
        text=orig.read_text() if orig.exists() else ''
        compile(s,name,'exec')
        (target/rel/name).write_text(s)
        patch+=''.join(difflib.unified_diff(text.splitlines(True),s.splitlines(True),fromfile='a/'+str(rel/name) if orig.exists() else '/dev/null',tofile='b/'+str(rel/name)))
    st=(old/rel/'streaming.py').read_text().replace('enable_stereo_scale(self, fb, applied_offset)','enable_metric_guard(self, fb, *, threshold=.005)').replace('from .stereo_scale import StereoScale','from .adaptive import MotionGate').replace('self.stereo_scale = StereoScale(fb, applied_offset)','self.stereo_scale = MotionGate(fb)\n        self.window.enable_acceleration_gate(threshold)')
    assert st.count('enable_metric_guard')==1
    write('streaming.py',st)
    w=(old/rel/'velocity_window.py').read_text()
    w=swap(w,'    scale_rhs: np.ndarray','    scale_rhs: np.ndarray\n    stereo: tuple')
    w=swap(w,'scale_mean=0.):','scale_mean=(0., 0.)):')
    w=swap(w,'precision[:, 3] * scale_mean)','precision[:, 3], scale_mean)')
    w=swap(w,'def _solve(nodes, pairs):','def _solve(nodes, pairs, bias=0., threshold=.005):')
    w=swap(w,'    U[:, :4, 9] += np.stack([node.scale_rhs for node in nodes])','''    if any(n.stereo[0] or n.stereo[1] for n in nodes):
        from .adaptive import permitted
        U[:, :4, 9] += np.stack([node.scale_rhs * permitted(*node.stereo, bias, threshold)
                                 for node in nodes])''')
    w=swap(w,'        self.scale_mean = 0.', '''        self.scale_mean = (0., 0.)
        self.scale_motion = None
        self.scale_threshold = .005''')
    w=swap(w,'    def _anchor(self, row):','''    def enable_acceleration_gate(self, threshold):
        from .inertial import _Consensus
        if not np.isfinite(threshold) or threshold <= 0.:
            raise ValueError("Expected positive motion gate threshold")
        self.scale_motion = _Consensus()
        self.scale_threshold = threshold

    def _anchor(self, row):''')
    w=swap(w,'            self.nodes.clear()', '''            if self.scale_motion is not None:
                self.enable_acceleration_gate(self.scale_threshold)
            self.nodes.clear()''')
    w=swap(w,'        return _solve(self.nodes, self.pairs)','''        if self.scale_motion is not None:
            bias = self.scale_motion.update(self.nodes)
            return _solve(self.nodes, self.pairs, bias, self.scale_threshold)
        return _solve(self.nodes, self.pairs)''')
    write('velocity_window.py',w)
    for name in ('stereo_observer.py','consensus.py','stereo_runtime.py','adaptive.py','inertial.py'):
        s=(out/name).read_text().replace('from stereo_observer import','from .stereo_observer import')
        if name=='stereo_runtime.py':
            s=swap(s,'else 0.\n','else (0., 0.)\n')
        write(name,s)
    (out/'twig-adaptive.patch').write_text(patch)
if __name__=='__main__':build()

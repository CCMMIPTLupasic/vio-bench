"""One independent patch against the current checkout. No prerequisite patches."""
from turn_patch import *
import workspace_patch as project
candidate=out/'candidate'
def build_candidate():
    shutil.copytree(demo,candidate,dirs_exist_ok=True,ignore=shutil.ignore_patterns('__pycache__'))
    path=candidate/rel
    def load(name):return (path/name).read_text()
    def write(name,s):
        compile(s,name,'exec')
        (path/name).write_text(s)
    s=load('stereo_fit.py')
    s=swap(s,'flow=0.6, niter=6):','flow=0.6, niter=6, rotation=False):')
    s=swap(s,'    return np.array(\n        [p[-1]', '    estimate = np.array(\n        [p[-1]')
    s+='    return (estimate, p[3:6] / f.mean()) if rotation else estimate\n'
    write('stereo_fit.py',s)
    s=load('metric_stereo.py')
    s=swap(s,'        self.prev = -np.inf','''        self.prev = -np.inf
        self.turns = None''')
    s=swap(s,'        if len(clock) != 3','''        if self.turns is not None:
            self.turns.clear()
            self.turns.extend([None, None])
        if len(clock) != 3''')
    s=swap(s,'            for direction, (a, b, rel)', '''            rotations = []
            for direction, (a, b, rel)''')
    s=swap(s,'''                    val = fit(v[:, 2:4], v[:, 4:6], v[:, 6] * self.fb, K, rel, parallax=minimum)
                    if val is not None:
                        est[j, 2 * i + direction] = val''','''                    recover = self.turns is not None and j == 0
                    val = fit(v[:, 2:4], v[:, 4:6], v[:, 6] * self.fb, K, rel,
                              parallax=minimum, rotation=recover)
                    if val is not None:
                        if recover:
                            val, delta = val
                            q = Rotation.from_rotvec(delta) * Rotation.from_matrix(rel)
                            rotations.append(q.inv() if direction == 0 else q)
                        est[j, 2 * i + direction] = val
            if len(rotations) == 2:
                # Both observations now represent the same body increment.
                first, second = rotations
                midpoint = first * Rotation.from_rotvec(
                    0.5 * (first.inv() * second).as_rotvec())
                camera = Rotation.from_matrix(T[:3, :3])
                self.turns[i] = camera * midpoint * camera.inv()''')
    write('metric_stereo.py',s)
    s=load('turn_blend.py').replace('TurnBlend','TurnConsensus').replace('Experimental, bounded reuse of graph yaw increments','Consensus of graph and KLT yaw increments')
    s=swap(s,'        self.pending = deque()','''        self.pending = deque()
        self.turns = deque()''')
    s=swap(s,'            t0, p0, last, prior, covered = self.previous','''            klt = self.turns.popleft() if self.turns else None
            t0, p0, last, prior, covered = self.previous''')
    s=swap(s,'''                error = last * prior.inv() * ref * r.inv()''','''                change = 0.0
                if klt is not None:
                    graph_error = last * prior.inv() * ref * r.inv()
                    klt_error = last * klt * r.inv()
                    graph_yaw = graph_error.as_rotvec() @ up
                    klt_yaw = klt_error.as_rotvec() @ up
                    if graph_yaw * klt_yaw > 0.0:
                        change = np.sign(klt_yaw) * min(abs(graph_yaw), abs(klt_yaw))''')
    s=swap(s,'(error.as_rotvec() @ up) / dt','change / dt')
    write('turn_consensus.py',s)
    # Assemble the final patch only from the files listed below. No separate
    # turn_blend module is included in this version.
    s=load('streaming.py').replace('turn_blend','turn_consensus').replace('TurnBlend','TurnConsensus')
    s=swap(s,'        self.turn_consensus = TurnConsensus()', '''        if self.stereo_guard is None:
            raise RuntimeError("Enable stereo guard before turn consensus")
        self.turn_consensus = TurnConsensus()
        self.stereo_guard.turns = self.turn_consensus.turns''')
    s=swap(s,'        guard = StereoGuard(fb,', '''        if self.turn_consensus is not None:
            raise RuntimeError("Cannot replace the stereo guard during turn consensus")
        guard = StereoGuard(fb,''')
    write('streaming.py',s)
    s=load('run_online.py').replace('turn_blend','turn_consensus').replace('--turn-blend','--turn-consensus').replace('if a.turn_consensus and a.profile != "balanced-observer":','if a.turn_consensus and not a.stereo_guard:').replace('--turn-consensus requires --profile balanced-observer','--turn-consensus requires --stereo-guard').replace('Experimental reuse of graph yaw for balanced-observer','Experimental KLT and graph yaw check for --stereo-guard')
    write('run_online.py',s)
    s=load('online_runtime.py').replace('turn_blend','turn_consensus')
    s=swap(s,'''        if turn_consensus and not (stream_tuning or {}).get("tilt_observer"):
            raise ValueError("Turn blending requires the Observer window")''','''        if turn_consensus and not stereo_guard:
            raise ValueError("Turn consensus requires stereo guard")
        self.turn_consensus = turn_consensus''')
    s=swap(s,'''        if turn_consensus:
            cpu.stream.enable_turn_consensus()
            self.parameters["turn_consensus"] = True
''','')
    s=swap(s,'                guard = stream.stereo_guard','''                if self.turn_consensus:
                    stream.enable_turn_consensus()
                    self.parameters["turn_consensus"] = True
                guard = stream.stereo_guard''')
    write('online_runtime.py',s)
    s=load('metric_stereo.py')
    s=swap(s,'def supported(guarded, relaxed, bias, threshold):','''def supported(guarded, relaxed, bias, threshold, require_motion=False):
    if require_motion:
        if not np.isfinite(bias) or relaxed * bias <= 0.0:
            return 0.0
        return relaxed * bias**4 / (bias**4 + threshold**4)''')
    write('metric_stereo.py',s)
    s=load('velocity_window.py')
    s=swap(s,'        self.scale_motion = None','        self.scale_motion = None\n        self.require_motion = False')
    s=swap(s,'            means = [supported(*n.stereo, bias, self.scale_threshold) for n in self.nodes]','''            means = [supported(*n.stereo, bias, self.scale_threshold, self.require_motion)
                     for n in self.nodes]''')
    write('velocity_window.py',s)
    s=load('streaming.py')
    s=swap(s,'band=.30, threshold=.005):','band=.30, threshold=.005,\n                            require_motion=False):')
    s=swap(s,'        self.window.enable_acceleration_gate(threshold)','''        self.window.enable_acceleration_gate(threshold)
        self.window.require_motion = bool(require_motion)''')
    write('streaming.py',s)
    s=load('run_online.py')
    s=swap(s,'    parser.add_argument("--turn-consensus",','''    parser.add_argument("--require-motion", action="store_true",
                        help="Require agreement with inertial scale evidence for --stereo-guard")
    parser.add_argument("--turn-consensus",''')
    s=swap(s,'    if a.turn_consensus and not a.stereo_guard:', '''    if a.require_motion and not a.stereo_guard:
        parser.error("--require-motion requires --stereo-guard")
    if a.turn_consensus and not a.stereo_guard:''')
    s=swap(s,'    if a.turn_consensus:', '''    if a.require_motion:
        options["require_motion"] = True
    if a.turn_consensus:''')
    write('run_online.py',s)
    s=load('online_runtime.py')
    s=swap(s,'stereo_guard=False, turn_consensus=False):','''stereo_guard=False,
                 turn_consensus=False, require_motion=False):
        if require_motion and not stereo_guard:
            raise ValueError("Motion confirmation requires stereo guard")
        self.require_motion = require_motion''')
    s=swap(s,'                stream.enable_stereo_guard(self.stereo.fb)','''                stream.enable_stereo_guard(self.stereo.fb, require_motion=self.require_motion)
                if self.require_motion:
                    self.parameters["require_motion"] = True''')
    write('online_runtime.py',s)
    patch=''
    names=('stereo_fit.py','motion_scale.py','metric_stereo.py','turn_consensus.py','streaming.py','velocity_window.py','online_runtime.py','run_online.py')
    for name in names:
        orig=project.checkout/rel/name
        text=orig.read_text() if orig.exists() else ''
        patch+=''.join(difflib.unified_diff(text.splitlines(True),load(name).splitlines(True),
                 fromfile='a/'+str(rel/name) if orig.exists() else '/dev/null',tofile='b/'+str(rel/name)))
    file=out/'TWIG-candidate.patch';file.write_text(patch)
    subprocess.run(['git','apply','--check',str(file)],cwd=project.checkout,check=True)
    with tempfile.TemporaryDirectory() as tmp:
        dst=Path(tmp);(dst/rel).mkdir(parents=True)
        for f in (project.checkout/rel).glob('*.py'):
            shutil.copyfile(f,dst/rel/f.name)
        subprocess.run(['git','init','-q'],cwd=dst,check=True)
        subprocess.run(['git','apply',str(file)],cwd=dst,check=True)
        for f in (dst/rel).glob('*.py'):
            assert f.read_bytes()==(path/f.name).read_bytes()
    print('Standalone candidate patch verified')
if __name__=='__main__':build_candidate()

"""Standalone follow-up patch. Apply only after TWIG-checkout.patch."""
from release import *
import subprocess, tempfile
base=out/'checkout'
demo=out/'turn_checkout'
rel=Path('tools/native_joint')
def build_turn():
    shutil.copytree(base,demo,dirs_exist_ok=True,ignore=shutil.ignore_patterns('__pycache__'))
    patch=''
    def write(name,s):
        nonlocal patch
        orig=base/rel/name
        text=orig.read_text() if orig.exists() else ''
        compile(s,name,'exec')
        (demo/rel/name).write_text(s)
        patch+=''.join(difflib.unified_diff(text.splitlines(True),s.splitlines(True),
                 fromfile='a/'+str(rel/name) if orig.exists() else '/dev/null',tofile='b/'+str(rel/name)))
    st=(base/rel/'streaming.py').read_text()
    st=swap(st,'        self.stereo_guard = None','''        self.stereo_guard = None
        self.turn_blend = None

    def enable_turn_blend(self):
        """Enable only on a fresh Observer stream."""
        from .turn_blend import TurnBlend
        if self.joint is not None or self.window is None or self.closed:
            raise RuntimeError("Enable before the first frame with the velocity window active")
        self.turn_blend = TurnBlend()''')
    st=swap(st,'        return self.window.advance(post,','''        if self.turn_blend is not None:
            post = self.turn_blend.advance(post, valid, self.window.impulse)
        return self.window.advance(post,''')
    st=swap(st,'        self.queue.append((pose, gyro.as_quat(), covered))','''        if self.turn_blend is not None:
            self.turn_blend.push(native)
        self.queue.append((pose, gyro.as_quat(), covered))''')
    write('streaming.py',st)
    cli=(base/rel/'run_online.py').read_text()
    cli=swap(cli,'    parser.add_argument("--stereo-guard",','''    parser.add_argument("--turn-blend", action="store_true",
                        help="Experimental reuse of graph yaw for balanced-observer")
    parser.add_argument("--stereo-guard",''')
    cli=swap(cli,'    if a.stereo_guard and','''    if a.turn_blend and a.profile != "balanced-observer":
        parser.error("--turn-blend requires --profile balanced-observer")
    if a.stereo_guard and''')
    cli=swap(cli,'    if a.stereo_guard:','''    if a.turn_blend:
        options["turn_blend"] = True
    if a.stereo_guard:''')
    write('run_online.py',cli)
    rt=(base/rel/'online_runtime.py').read_text()
    rt=swap(rt,'stream_tuning=None, stereo_guard=False):','''stream_tuning=None, stereo_guard=False, turn_blend=False):
        if turn_blend and not (stream_tuning or {}).get("tilt_observer"):
            raise ValueError("Turn blending requires the Observer window")''')
    rt=swap(rt,'        self.callback = LiveCallback(cpu,','''        if turn_blend:
            cpu.stream.enable_turn_blend()
            self.parameters["turn_blend"] = True
        self.callback = LiveCallback(cpu,''')
    write('online_runtime.py',rt)
    write('turn_blend.py',(out/'addon/turn_blend.py').read_text())
    path=out/'TWIG-turn.patch';path.write_text(patch)
    with tempfile.TemporaryDirectory() as tmp:
        dst=Path(tmp);shutil.copytree(base/'tools',dst/'tools')
        subprocess.run(['git','init','-q'],cwd=dst,check=True)
        for args in (['--check'],[]):
            subprocess.run(['git','apply',*args,str(path)],cwd=dst,check=True)
        for f in (demo/rel).glob('*.py'):
            assert (dst/rel/f.name).read_bytes()==f.read_bytes()
    print('Turn patch verified against the patched checkout')
if __name__=='__main__':build_turn()

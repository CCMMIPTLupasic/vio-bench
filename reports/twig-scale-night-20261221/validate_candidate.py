"""Reproduce the two turn channels on the patched checkout. No GPU dependencies."""
from pathlib import Path
import sys,inspect,io,contextlib,unittest,subprocess
from unittest.mock import patch
from types import SimpleNamespace
candidate_root=Path(__file__).resolve().parent
sys.path.insert(0,str(candidate_root/'candidate'))
import tools.native_joint
from inputs import *
from tools.native_joint import streaming,run_online
from tools.native_joint.turn_consensus import TurnConsensus
from tools.native_joint.gyro_tilt import GyroTilt
from tools.native_joint.velocity_window import VelocityWindow
from tools.native_joint.metric_stereo import StereoGuard
from experiment_offset import save,independent
assert str(candidate_root/'candidate') in streaming.__file__
exec(inspect.getsource(e.stream).replace('*,flush=False','*,evidence=None,flush=False'),vars(e))

def builder(n,strict=False):
    def create(*args,**kw):
        s=streaming.PoseStream(*args,**kw)
        s.enable_stereo_guard(cams[n][0],require_motion=strict)
        s.enable_turn_consensus()
        return s
    return create
class Test(unittest.TestCase):
    def test_cli(self):
        fake=SimpleNamespace(get_device_properties=lambda i:SimpleNamespace(total_memory=8*2**30),set_per_process_memory_fraction=lambda *args,**kw:None)
        args=['run_online','--entry','entry.py','--gyro-config','release.py','--measurement-config','release.py','--out','unused-not-created','--profile','balanced-observer']
        for bad in (['--require-motion'],['--turn-consensus'],['--stereo-guard','--turn-consensus']):
            with patch.object(sys,'argv',args+bad+['--']),contextlib.redirect_stderr(io.StringIO()),self.assertRaises(SystemExit) as ex:run_online.main()
            self.assertEqual(ex.exception.code,2)
        for turn,guard in [(False,False),(False,True),(True,True)]:
            flags=(['--turn-consensus','--require-motion'] if turn else [])+(['--stereo-guard','--right','data'] if guard else [])
            with patch.dict(sys.modules,{'torch':SimpleNamespace(cuda=fake)}),patch.object(sys,'argv',args+flags+['--']),patch.object(run_online,'run') as entry:
                run_online.main()
                self.assertEqual(entry.call_args.args[2].get('stereo_guard',False),guard)
                self.assertEqual(entry.call_args.args[2].get('turn_consensus',False),turn)
                self.assertEqual(entry.call_args.args[2].get('require_motion',False),turn)
    def test_gap(self):
        st=StereoGuard(63.)
        b=TurnConsensus()
        st.turns=b.turns
        b.turns.extend([Rotation.identity()]*2)
        self.assertEqual(st.update(None,[0.,.1,.2],None,None,None,None),(0.,0.))
        self.assertEqual(list(b.turns),[None,None])
    def test_sign(self):
        for graph,tracks in [(.001,.002),(.001,-.002),(-.001,-.002),(-.001,0.)]:
            b=TurnConsensus()
            for i in range(50):
                def z(angle):return Rotation.from_rotvec([0.,0.,angle])
                x=np.r_[i*.1,i*.5,0.,0.,z(.04*i).as_quat()]
                y=np.r_[x[:4],z(.04*i*(1.+graph)).as_quat()]
                b.push(y)
                if i:b.turns.append(z(.04*(1.+tracks)))
                p=b.advance(x,True,np.array([0.,0.,1.]))
            self.assertFalse(b.turns or b.pending)
            if graph*tracks<=0:self.assertLess(abs(b.angle),1.e-10)
            else:self.assertGreater(np.sign(graph)*b.angle,.0001)
    def test_prefix(self):
        a=e.read('m3ed')
        def prefix(k,crop):
            end=np.searchsorted(a['stamps'],a['native'][k-1,0],side='right') if crop else None
            s=builder('m3ed')(a['T'],a['K'],a['stamps'][:end],a['rates'][:end],a['acc'][:end],tuning=streaming.StreamTuning(**e.lock['parameters']['stream_tuning']))
            s.course._observe=lambda native,image:None  # Prefix ends before the first bias update.
            y=[]
            for i in range(k):
                y.extend(s.push(a['native'][i],a['projected'][i],None,lambda:a['obs'][i-2].astype(float)))
            if k%2==0:y.extend(s.flush())
            self.assertFalse(s.turn_consensus.pending)
            return np.array(y)
        y=prefix(53,False)
        for k in (3,17,51):e.validate(prefix(k,True),y[:k])
        self.assertEqual(len(prefix(10,True)),10)
    def test_registration(self):
        import types
        dummy=types.ModuleType('tools.native_joint.online_tracker');dummy.install=None
        with patch.dict(sys.modules,{dummy.__name__:dummy}):
            from tools.native_joint.online_runtime import Session
        with self.assertRaises(ValueError):Session(None,None,None,None,iterations=1,turn_consensus=True)
        a=e.read('m3ed')
        s=streaming.PoseStream(a['T'],a['K'],a['stamps'],a['rates'],a['acc'],tuning=streaming.StreamTuning(**e.lock['parameters']['stream_tuning']))
        with self.assertRaises(RuntimeError):s.enable_turn_consensus()
        session=Session.__new__(Session);session.parameters={};session.require_motion=True;session.stereo_guard=session.turn_consensus=True
        session.right='test';session.callback=SimpleNamespace(consumer=SimpleNamespace(stream=s))
        with patch.object(stereo_input,'StereoReader',return_value=SimpleNamespace(fb=63.)):
            session.set_source(None)
        self.assertTrue(session.parameters['turn_consensus'])
        self.assertTrue(s.window.require_motion)
        self.assertIs(s.stereo_guard.turns,s.turn_consensus.turns)

def run(n,strict=False):
    a=load(n);ref=np.load('paths/'+n+'-release-extended20.npz')['p']
    if n in e.routes[:4]:
        with patch.object(e,'PoseStream',builder(n,strict)):p=e.stream(e.read(n),'B0')[0]
    else:
        w=VelocityWindow(a['stamps'],a['acc'],observer=True)
        w.enable_acceleration_gate(.005)
        w.require_motion=strict
        turn=TurnConsensus();tilt=GyroTilt(speed_mps=3.)
        guard=StereoGuard(cams[n][0]);guard.turns=turn.turns
        D,obs=read(n)
        rows=[]
        for i,(before,raw,g) in enumerate(zip(a['pre'],a['native'],a['gyro'])):
            turn.push(raw)
            j=(i-1)//2
            if i%2==1:
                clock=D['t'][i-1:i+2]
                w.stereo_cue=guard.update(obs[j],clock,D['stamps'],D['rates'],D['T'],D['K'])
            v=tilt.advance(before,g[:4],bool(g[4]),w.impulse)
            u=turn.advance(v,bool(g[4]),w.impulse)
            C=a['cov'][j] if i else None
            if C is not None and np.isnan(C).all():C=None
            rows.extend(w.advance(u,g[:4],bool(g[4]),a['log'][j,1] if i else 1.,C))
        p=e.publish(a,np.array(rows))
    target=('gated_turn/'+n+'-4.npz') if strict else ('klt_turn/'+n+'-consensus.npz')
    err,angle=e.validate(p,np.load(target)['p'])
    metrics=e.score(a,p);cnt,v=independent(a,p)
    assert metrics['paired']==cnt and abs(v-metrics['ape'])<1.e-8
    base=e.score(a,a['live'])['ape'];guard=e.score(a,ref)['ape']
    print(n,'APE',round(v,5),'check',err,angle,flush=True)
    return dict(route=n,observer=base,guard=guard,turn=v,change_pct=100*(v/guard-1),pairs=cnt,maxpos=err,maxrot=angle)
if __name__=='__main__':
    unittest.main(argv=[sys.argv[0]],exit=False,verbosity=2).result.wasSuccessful() or sys.exit(1)
    if '--unit' not in sys.argv:
        for strict in (True,False):
            save('candidate-strict.csv' if strict else 'candidate.csv',[run(n,strict) for n in sys.argv[1:] or cams])

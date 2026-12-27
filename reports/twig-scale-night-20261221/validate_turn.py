"""Integration test for the optional, separate heading patch on all 12 recordings."""
from pathlib import Path
import sys, inspect, csv, io, contextlib, unittest
from unittest.mock import patch
from types import SimpleNamespace
turn_root=Path(__file__).resolve().parent
sys.path.insert(0,str(turn_root/'turn_checkout'))
import tools.native_joint
from inputs import *
from tools.native_joint import streaming,run_online
from tools.native_joint.turn_blend import TurnBlend
from tools.native_joint.gyro_tilt import GyroTilt
from tools.native_joint.velocity_window import VelocityWindow
from experiment_offset import save,independent
assert str(turn_root/'turn_checkout') in streaming.__file__
exec(inspect.getsource(e.stream).replace('*,flush=False','*,evidence=None,flush=False'),vars(e))

class TestTurn(unittest.TestCase):
    def test_orders(self):
        b=TurnBlend();x=np.r_[0.,0,0,0,0,0,0,1.]
        up=np.array([0.,0,1])
        with self.assertRaises(ValueError):b.advance(x,True,up)
        b.push(x)
        np.testing.assert_array_equal(b.advance(x,True,up),x)
        with self.assertRaises(ValueError):
            b.push(x);b.advance(x,True,up)
    def test_common_frame(self):
        t=np.arange(0.,6.,.12);axes=Rotation.from_rotvec([.2,-.33,1.3])
        up=np.array([0.,0.,1.])
        for gain in (0.,.004,-.004,1.):
            b=TurnBlend()
            for u in t:
                z=Rotation.from_rotvec(up*.4*u)
                x=np.r_[u,5.*u,0.,0.,z.as_quat()]
                y=np.r_[x[:4],(axes*Rotation.from_rotvec(up*.4*u*(1+gain))).as_quat()]
                b.push(y);out=b.advance(x,True,up)
                if gain==0.:np.testing.assert_allclose(x,out,rtol=0.,atol=1.e-10)
            if gain==1.:self.assertLess(abs(b.angle),.0001)
            if 0.<abs(gain)<.01:self.assertGreater(b.angle*np.sign(gain),.001)
            phi=b.angle
            for dt in (2.,2.12):
                x[0]=y[0]=t[-1]+dt
                b.push(y);b.advance(x,False,up)
                self.assertEqual(phi,b.angle)
    def test_cli(self):
        fake=SimpleNamespace(get_device_properties=lambda i:SimpleNamespace(total_memory=8*2**30),set_per_process_memory_fraction=lambda *args,**kw:None)
        args=['run_online','--entry','entry.py','--gyro-config','release.py','--measurement-config','release.py','--out','unused-not-created']
        with patch.object(sys,'argv',args+['--turn-blend','--']),contextlib.redirect_stderr(io.StringIO()),self.assertRaises(SystemExit) as ex:run_online.main()
        self.assertEqual(ex.exception.code,2)
        for turn,guard in [(False,False),(True,False),(False,True),(True,True)]:
            flags=(['--turn-blend'] if turn else [])+(['--stereo-guard','--right','data'] if guard else [])
            with patch.dict(sys.modules,{'torch':SimpleNamespace(cuda=fake)}),patch.object(sys,'argv',args+['--profile','balanced-observer']+flags+['--']),patch.object(run_online,'run') as entry:
                run_online.main()
                self.assertEqual(entry.call_args.args[2].get('stereo_guard',False),guard)
                self.assertEqual(entry.call_args.args[2].get('turn_blend',False),turn)
    def test_flush(self):
        a=e.read('m3ed')
        s=streaming.PoseStream(a['T'],a['K'],a['stamps'],a['rates'],a['acc'],tuning=streaming.StreamTuning(**e.lock['parameters']['stream_tuning']))
        s.enable_turn_blend()
        for i in range(4):s.push(a['native'][i],a['projected'][i],None,lambda:a['obs'][i-2].astype(float))
        self.assertEqual(len(s.turn_blend.pending),1)
        self.assertEqual(len(s.flush()),1)
        self.assertEqual(len(s.turn_blend.pending),0)
        with self.assertRaises(RuntimeError):s.enable_turn_blend()

def run(n):
    a=load(n);ctrl=a['live'];obs=None
    if n in cams:
        data=np.load('paths/'+n+'-release-extended20.npz');ctrl=data['p'];obs=data['targets']
    mode='local' if n in e.routes[:6] else 'window'
    if mode=='local':
        def create(*args,**kw):
            s=streaming.PoseStream(*args,**kw)
            s.enable_turn_blend()
            if n in cams:s.enable_stereo_guard(cams[n][0])
            return s
        with patch.object(e,'PoseStream',create):p=e.stream(e.read(n),'B0')[0]
    else:
        w=VelocityWindow(a['stamps'],a['acc'],observer=True)
        if obs is not None:w.enable_acceleration_gate(.005)
        turn=TurnBlend();tilt=GyroTilt(speed_mps=3.)
        rows=[]
        for i,(before,raw,g) in enumerate(zip(a['pre'],a['native'],a['gyro'])):
            turn.push(raw)
            v=tilt.advance(before,g[:4],bool(g[4]),w.impulse)
            u=turn.advance(v,bool(g[4]),w.impulse)
            j=(i-1)//2
            C=a['cov'][j] if i else None
            if C is not None and np.isnan(C).all():C=None
            if obs is not None and i:w.stereo_cue=obs[j]
            rows.extend(w.advance(u,g[:4],bool(g[4]),a['log'][j,1] if i else 1.,C))
        p=e.publish(a,np.array(rows))
    err,angle=e.validate(p,np.load('blend_safe/'+n+'-both.npz')['p'])
    metrics=e.score(a,p);cnt,v=independent(a,p)
    assert metrics['paired']==cnt and abs(v-metrics['ape'])<1.e-8
    base=e.score(a,a['live'])['ape'];guard=e.score(a,ctrl)['ape']
    print(n,mode,'APE',round(v,5),'check',err,angle,flush=True)
    return dict(route=n,mode=mode,observer=base,guard=guard,turn=v,change_pct=100*(v/guard-1),pairs=cnt,maxpos=err,maxrot=angle)
if __name__=='__main__':
    unittest.main(argv=[sys.argv[0]],exit=False,verbosity=2).result.wasSuccessful() or sys.exit(1)
    if '--unit' not in sys.argv:save('turn-checkout.csv',list(map(run,e.routes)))

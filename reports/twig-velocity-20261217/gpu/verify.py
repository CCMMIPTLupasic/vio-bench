"""Audit saved streams and regenerate the figures without access to the lab."""
from pathlib import Path
import os,subprocess,sys,hashlib,csv,zipfile
import numpy as np
# Always verify the local copy of the archived evidence.
os.environ.pop('DAY',None)
from gpu.audit_gpu import execute,compare
from tools.native_joint.run_online import stream_tuning
from tools.native_joint.streaming import StreamTuning
root=Path(__file__).parent.resolve()
gpu=root/'gpu'
env=dict(os.environ,PYTHONPATH=str(root),OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='1')
def invoke(*args):subprocess.run([sys.executable,*args],cwd=root,env=env,check=True)
def read(source):
    with open(source) as f:return list(csv.DictReader(f))
def audit():
    for line in (root/'MANIFEST.sha256').read_text().splitlines():
        digest,name=line.split('  ',1)
        assert hashlib.sha256((root/name).read_bytes()).hexdigest()==digest,name
    for p in ['balanced-turn-check','balanced-velocity','balanced-observer','balanced-continuity']:
        StreamTuning(**stream_tuning(p))
    import tempfile
    with tempfile.TemporaryDirectory() as work:
        execute(gpu/'runs.zip',root/'records',work)
        execute(gpu/'continuity-results.zip',root/'records',work,'link-')
        compare(gpu/'runs.zip',gpu/'continuity-results.zip')
        for file in ('gpu.csv','latency.csv','link-gpu.csv'):
            a,b=read(gpu/file),read(Path(work)/file)
            assert len(a)==len(b)
            for x,y in zip(a,b):
                for key in x:
                    if x[key]!=y[key]:
                        np.testing.assert_allclose(float(x[key]),float(y[key]),rtol=1.e-7,atol=1.e-7)
    assert len(read(gpu/'observer-pairs.csv'))==7680
    assert len(read(gpu/'observer-start-pairs.csv'))==1504
    for p,size in [('link-pairs',1920),('coherent-events',3456*6),('shift-events',576*4),('linkwhole-events',1152*2)]:
        assert len(read(gpu/(p+'.csv')))==size,p
    from gpu.summarize import run
    with tempfile.TemporaryDirectory() as work:
        run(Path(work))
        for name in ['summary.csv','GPU-all.csv','horizons.csv']:
            a,b=read(root/name),read(Path(work)/name)
            assert len(a)==len(b)
            for x,y in zip(a,b):
                for key in x:
                    if x[key]!=y[key]:np.testing.assert_allclose(float(x[key]),float(y[key]),rtol=1.e-7,atol=1.e-7)
    print('GPU re-evaluation OK')
if __name__=='__main__':
    audit()
    if '--pdf' in sys.argv:invoke('note.py','--final')
    if '--tests' in sys.argv:invoke('-m','pytest','-q','tools/native_joint/test_velocity_window.py','tools/native_joint/test_observer_profile.py')

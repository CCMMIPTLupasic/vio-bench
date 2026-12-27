"""Installable profile vs frozen offline calculation on matched timestamps."""
from pathlib import Path
import numpy as np
from tools.native_joint.streaming import PoseStream,StreamTuning
from tools.native_joint.run_online import stream_tuning
from common import *
from run_stream import replay
from score import load as raw
import sys,cv2,io,zipfile
def extra(z,n):
    base=('capture' if n in ('grass1','grass2','rough') else 'extra')+'/'+n+'/'
    with np.load(io.BytesIO(z.read(base+n+'-singleobserver-capture/window-input.npz'))) as f:a=dict(f)
    with np.load(io.BytesIO(z.read(base+n+'.npz'))) as f:a.update(gt=f['gt'],lever=f['lever'])
    return a
def drive(a,profile):
    ctx=PoseStream(a['T'],a['K'],a['stamps'],np.zeros_like(a['acc']),a['acc'],tuning=StreamTuning(**stream_tuning(profile)))
    from tools.native_joint.velocity_window import ScaleEvidence
    rows=[]
    for i,(p,g) in enumerate(zip(a['pre'],a['gyro'])):
        ev=None;gain=1.;C=None
        if i and i%2==0:
            j=i//2-1;gain=a['log'][j,1];C=a['cov'][j]
            if not np.isfinite(C).all():C=None
            L=np.linalg.norm(a['native'][i,1:4]-a['native'][i-2,1:4])
            if ctx.scale_continuity:ev=ScaleEvidence.measure(gain,L,np.linalg.norm(p[1:4]-a['pre'][i-2,1:4]),C)
        post=ctx.gyro_tilt.advance(p,g[:4],g[4]>0,ctx.window.impulse)
        rows.extend(ctx.window.advance(post,g[:4],g[4]>0,gain,C,evidence=ev))
    y=np.array(rows)
    return publish(a,y),y
def test(dest):
    cv2.setNumThreads(1)
    z=zipfile.ZipFile(dest/'captured.zip')
    refs=read(dest/'linktest.csv')
    rows=[]
    for n in routes+['grass1','grass2','rough','sand','ponds','city']:
        for v in (['main','wide'] if n in routes else ['main']):
            a=raw(n,v) if n in routes else extra(z,n)
            for profile,key,w in [('balanced-observer','original','0.0'),('balanced-continuity','cross','0.015')]:
                ref=next(r for r in refs if (r['ds'],r['variant'],r['model'],r['weight'],r['parent'])==(n,v,key,w,'middle-mild'))
                p,y=(replay(a,profile)[:2] if n in routes else drive(a,profile))
                r,_=score(n,a,p,y)
                delta=max(abs(float(ref[f])-r[f]) for f in r)
                rows.append(dict(ds=n,variant=v,profile=profile,max_diff=delta,**r))
                print(n,v,key,round(float(r['ape']),6),float(delta),flush=True)
                write(dest/'link-verified.csv',rows)
                assert delta<1.e-6
if __name__=='__main__':test(Path(__file__).parent.resolve())

from baseline import *
from tools.native_joint.anchor_stream import Anchor
from types import SimpleNamespace
from hook import configure
def verify(n):
    a=data(n);z=np.load(n+'.npz');raw=z['raw']
    tilt= TiltStream(a['stamps'],a['acc'],speed_mps=3.)
    anchor=Anchor()
    configure(SimpleNamespace(anchor=anchor,stream=SimpleNamespace(tilt=tilt)),io.StringIO())
    rows=[];k=0
    for t,target in zip(a['at'],a['head']):
        while k<len(raw) and raw[k,0]<=t:
            updated=tilt.advance(raw[k])
            if not k%2:anchor.update(a['native'][k],updated)
            k+=1
        rows.append(anchor.apply(target[None])[0])
    rows=np.array(rows)
    expected=np.load(n+'-sim.npz')['candidate']
    np.testing.assert_allclose(rows[:,:4],expected[:,:4],rtol=0.,atol=1.e-6)
    print(n,metric(a,rows),flush=True)
if __name__=='__main__':
    for n in DS:verify(n)

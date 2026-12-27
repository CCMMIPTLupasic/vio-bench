"""Reproduce the candidate from stored SIFT matches via the streaming API and rerun TWIG."""
from engine import *
from stream import Heading
from native.gravity_window import ForceIntegral
def one(n):
    w=Replay(n)
    matches=np.load('pairs/'+n+'.npz')['matches']
    s=Heading(w.K,w.T);F=ForceIntegral(w.ref['stamps'],w.ref['acc'])
    out=[]
    for j,row in enumerate(w.b):
        m=None
        if j%8==0:m=matches[(matches[:,0]==j//8-1)&(matches[:,1]==j//8),2:]
        F.advance(row[0],R.from_quat(row[4:]))
        out.append(s.advance(row,w.ref['pre'][j,1:4],w.raw[j-1] if j else None,F.impulse,F.second,m))
    w.evaluate('base');w.evaluate('filtered',np.array(out))
    expected={int(r['seed']):float(r['ape'])for r in read('locked.csv')if r['route']==n and r['model']=='filtered'and float(r['start'])==0}
    assert len(expected)==8
    for v in w.results:
        if v['model']=='filtered':
            np.testing.assert_allclose(v['ape'],expected[v['seed']],rtol=0.,atol=1.e-6)
    return w.results
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=3)as pool:save('reproduced.csv',sum(pool.map(one,ALL),[]))

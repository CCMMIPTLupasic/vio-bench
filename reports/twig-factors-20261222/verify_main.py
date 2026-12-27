"""Recompute the original-start main estimator from the frozen graph at seed 421."""
from contextlib import redirect_stdout
import io
from bench import *
from kstate import infer

def compare(n,table,rows):
    ref={r['model']:r for r in read(table+'.csv')if r['route']==n and r['seed']=='421' and float(r.get('origin',0.))==0.}
    assert set(ref)=={r['model']for r in rows}
    for r in rows:
        other=ref[r['model']]
        assert r['paired']==int(other['paired'])and r['poses']==int(other['poses'])
        np.testing.assert_allclose(r['ape'],float(other['ape']),atol=1.e-6,rtol=0.)
    return len(ref)
def test(n):
    w=Replay(n,[421]);axis=axes(w.ref,w.b)['comp']
    with redirect_stdout(io.StringIO()):
        w.evaluate('base')
        for tag,spec in CORE.items():solve(w,tag,spec,axis)
        total=compare(n,'first',w.results)
        w.results=w.results[:1]
        z=dict(np.load('angular/'+n+'-main.npz'))
        np.testing.assert_allclose(z['pose'],w.b)
        for tag in ('white','bias','drift','memory','diagonal','unguarded'):
            out=infer(z,tag if tag not in ('diagonal','unguarded')else 'memory',guard=tag!='unguarded',independent=tag=='diagonal')
            w.evaluate(tag,rotate(w.b,chain(z['u']*out[:,:1])))
        total+=compare(n,'temporal_ape',w.results)
    print(n,total,'main rows validated',flush=True)
if __name__=='__main__':
    for n in ALL:test(n)

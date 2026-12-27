from summary import *
from trajectory import poses
from state import read_obs
from center import offsets
from prior import value
import info_model,colored,visual_turn,center_turn
from robust_turn import RobustTurn
from concurrent.futures import ProcessPoolExecutor
def check(n):
    o=read_obs(n)
    for m in [info_model,colored]:
        for tag in m.MODES:
            a=m.solve(o,tag)
            assert np.isfinite(a).all()
            assert np.min(a[:,3:5] if m is info_model else a[:,4:])>=-1.e-12
            for cut in (101,len(o['dt'])//2):
                b=m.solve({key:v[:cut] for key,v in o.items()},tag)
                np.testing.assert_array_equal(a[:cut],b)
    q={key:v.copy() for key,v in o.items()}
    q['omega'][:]=.23;q['graph'][:]=.005
    b=info_model.solve(q,'schur')
    np.testing.assert_allclose(b[:,1],0.,atol=1.e-10)
    q['omega'][::4]=-.23;q['graph']=.001+.003*q['omega']
    a=info_model.solve(q,'schur')
    assert a[-1,4]>0
    np.testing.assert_allclose(a[:,1],.003*a[:,4]/(a[:,4]+1/.005**2),rtol=0.,atol=1.e-12)
    a=offsets(n,o)['online']
    q={key:v.copy() for key,v in o.items()};q['klt'][201:]+=.03
    np.testing.assert_allclose(a[:202],offsets(n,q)['online'][:202],atol=1.e-12)
    z=np.zeros_like(a);inc=np.load('result/'+n+'-angles.npz')['base']
    ref=dict(np.load('inputs/'+n+'-ref.npz'))
    orig=poses(ref,inc,RobustTurn(rate_correction=value()))[1]
    for policy in [center_turn.CenteredTurn(z,rate_correction=value()),visual_turn.VisualTurn(z,'geometry',rate_correction=value())]:
        np.testing.assert_allclose(poses(ref,inc,policy)[1],orig,rtol=0.,atol=1.e-12)
    print(n,'passed',flush=True)
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=2) as pool:list(pool.map(check,ROUTES))

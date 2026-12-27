from primary import startup
from variance_model import *
from kstate import infer
import io
from contextlib import redirect_stdout
def process(n,j):
    file=Path('temporal_starts')/f'{n}-{j}.csv'
    if file.exists():return read(file)
    w=startup(n,j,[421])
    b=w.b;axis=axes(w.ref,b)['comp'][:-1]
    U=R.from_quat(b[:,4:]);g=R.from_rotvec(np.nan_to_num(w.raw))
    y=angle(U[:-1]*g*U[1:].inv(),axis)
    dt=np.diff(b[:,0]);turn=dot(np.nan_to_num(w.raw),U[:-1].inv().apply(axis))
    d=np.rad2deg(y+gain()*turn)/dt
    z=dict(dt=dt,rate=np.rad2deg(turn)/dt,u=axis,d=d,valid=np.isfinite(w.raw).all(1)&np.isfinite(d))
    with redirect_stdout(io.StringIO()):
        w.evaluate('original')
        for tag in ('white','bias','memory'):
            est=infer(z,tag)
            path=rotate(b,chain(axis*est[:,:1]))
            w.evaluate(tag,path)
    for r in w.results:r.update(origin=j/32,pct=100*(r['ape']/w.results[0]['ape']-1))
    if j==0:
        ref={r['model']:float(r['ape'])for r in read('temporal_ape.csv')if r['route']==n and r['seed']=='421'}
        for r in w.results[1:]:np.testing.assert_allclose(r['ape'],ref[r['model']],atol=1.e-6)
    save(file,w.results);print(n,j,np.round([r['pct']for r in w.results],3),flush=True);return w.results
if __name__=='__main__':
    Path('temporal_starts').mkdir(exist_ok=True)
    save('temporal_starts.csv',sum([process(n,j)for j in range(25)for n in ALL],[]))

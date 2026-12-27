from gravity import *
from restart import stereo
def reset(n,f):
    w=Replay(n,[421]);j=int((len(w.t)-1)*f);k=j*2
    ix=w.a['at'].searchsorted(w.t[j])
    for key in ('native','poses','gyro'):w.a[key]=w.a[key][k:]
    for key in ('log','cov'):w.a[key]=w.a[key][j:]
    for key in ('at','head'):w.a[key]=w.a[key][ix:]
    for key in ('pre','native','gyro'):w.ref[key]=w.ref[key][k:]
    w.ref['live']=w.ref['live'][ix:]
    w.t=w.t[j:];w.groups=w.groups[j:];w.raw=w.raw[k:]
    fit=dict(np.load(OLD/f'fits/{n}-fit.npz'))
    w.a['s']=stereo(w.t[1:],{l:x[j:]for l,x in fit.items()})
    w.w={421:get_weights(w.t,np.load(OLD/f'features/{n}.npz')['z'][j:])}
    w.expected={421:next((float(r['ape'])for r in read(OLD/'additional.csv')if r['route']==n and r['model']=='continuous' and float(r['start'])==f and r['seed']=='421'),np.nan)}
    w.b=poses(w.ref,np.load(OLD/f'result/{n}-angles.npz')['base'][k:],RobustTurn(rate_correction=gain()))[0]
    return w,k

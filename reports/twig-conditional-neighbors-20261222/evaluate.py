from validate_ct import *
from features import features
from neighbors import multiplier
from rig import motion_bias as mb,streaming as rs
from unittest.mock import patch
import json
def factors(n,m):
    if m in ('base','newhistory'):return None
    if m in ('median','solver','newlocal'):m='four'
    if '-' in m:
        from infer import predict_packet
        return predict_packet(n,m)
    if m in ('center','coverage','neighbors'):
        z=np.load('measurements/'+n+'-'+m+'.npz')
        return dict(zip(z['keys'],np.split(1.-z['p'].astype(float),z['cuts'][1:-1])))
    data=features(n)
    idx={'reuse':0,'pair':1,'four':2,'agree':3,'fb':5}[m]
    return {k:multiplier(z[:,idx].astype(float))for k,z in data.items()}

def klt(n,m):
    a=np.load('inputs/'+n+'-klt.npz')
    o=np.load('inputs/'+n+'-obs.npz')
    blocks=np.split(o['rows'].astype(float),o['cut'][:-1])
    corr=a['corr']
    def measure(i,j,K,g,v):
        assert j==i+2 and not np.isinf(corr[i]).any()
        return corr[i].copy()if np.isfinite(corr[i]).all()else None
    tuning=rs.StreamTuning(**json.load(open('tuning.json')))
    stream=rs.PoseStream(o['T'],o['K'],a['st'],a['w'],a['acc'],tuning=tuning)
    f=factors(n,m);out=[];init=a['init']
    with patch.object(mb,'image_correction',measure):
        for i,z in enumerate(init):
            if f is not None and i>=2 and i%2==0:stream.joint.neighbor_weight=f.get(i-2)
            out.extend(stream.push(z,z,i,lambda:blocks[(i-2)//2]))
    y=np.array(out)
    if m=='base':np.testing.assert_allclose(y,a['base'],atol=1.e-6,rtol=0.)
    ref=dict(gt=a['gt'],live=init,lever=np.zeros(3))
    r=score(ref,y);c,v=independent(ref,y)
    assert c==r['paired']and abs(v-r['ape'])<1.e-6
    save(f'ct/{n}-klt-{m}',[dict(route=n,model=m,config='klt',**r)])
    np.savez_compressed(f'ct/{n}-klt-{m}',path=y)
    print(n,'klt',m,v,flush=True)
def task(item):
    n,m,c=item
    if c=='klt':return klt(n,m)
    a=load(n);a['factors']=factors(n,m)
    evaluate(n,a,m,'twig')
if __name__=='__main__':
    items=[(n,m,c)for m in ('base','four','pair','agree','reuse','fb') for c in ('twig','klt')
           for n in (routes if c=='twig' else ('m3ed','ponds','sand')) if n in ('m3ed','ponds','sand') or m in ('base','reuse')]
    with ProcessPoolExecutor(3) as pool:list(pool.map(task,items))

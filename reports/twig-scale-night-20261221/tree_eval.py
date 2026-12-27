"""Recompute the KLT part of the stored Tree Tunnel graph and projections."""
from feature import *
from tools.native_joint import metric_stereo as ms
from contextlib import ExitStack
from experiment_offset import independent
from geometry import estimate
def quartic(guarded,relaxed,bias,threshold):
    if relaxed*bias<=0.:return 0.
    return relaxed*(bias**4/(bias**4+threshold**4))
def read_tree():
    n='m3ed';D,obs=setup(n);a=e.read(n)
    assert np.allclose(D['t'],a['head'][:,0],rtol=0.,atol=1.e-7)
    aux=dict(np.load(Path('frames')/n/'imu.npz'))
    for k in ('K','T','stamps','rates','acc'):
        b=aux[k];r=a[k]
        if len(r)!=len(b):
            start=a['stamps'].searchsorted(aux['stamps'][0]-1.e-7)
            r=r[start:start+len(b)]
        np.testing.assert_allclose(r,b,atol=1.e-7,rtol=0.)
    path=dst/'m3ed-data.npz'
    if not path.exists():
        frame=entry(D,n)
        values=revised(D,n,obs);check=[]
        for i in range(len(obs)):
            v=[frame(k+2*i)['base'] for k in range(3)]
            check.append(np.vstack([packet_scale.track_rows(v[j][0],v[k][0],v[j][1],v[j][2],j,k) for j,k in ((0,1),(1,0),(1,2),(2,1))]))
        values['recalc']=check
        data={}
        for key,x in values.items():
            data[key]=np.vstack(x).astype(np.float32)
            data[key+'_ends']=np.cumsum(list(map(len,x)))
        np.savez_compressed(path,**data)
    data=np.load(path)
    return D,dict(initial=obs,**{k:np.split(data[k].astype(float),data[k+'_ends'][:-1]) for k in ('recalc',*modes)})
def test():
    n='m3ed';D,values=read_tree()
    rows=[]
    d=np.array([len(x)-len(y) for x,y in zip(values['recalc'],values['initial'])])
    print('tracks compared',np.percentile(d,[0,50,100]),int((d!=0).sum()),len(d),flush=True)
    for k,obs in values.items():
        def create(*args,**kw):
            s=streaming.PoseStream(*args,**kw)
            s.enable_stereo_guard(D['fb'],limit=.20)
            return s
        for tag in ('base','guard','motion4'):
            a=e.read(n);a['obs']={2*i:v for i,v in enumerate(obs)}
            with ExitStack() as stack:
                if tag!='base':stack.enter_context(patch.object(e,'PoseStream',create))
                if tag=='motion4':stack.enter_context(patch.object(ms,'supported',quartic))
                p=e.stream(a,'B0')[0]
            r=e.score(a,p);num,val=independent(a,p)
            assert num==r['paired'] and abs(r['ape']-val)<1.e-8
            if k=='initial':
                q={'base':a['live'],'guard':np.load('paths/m3ed-extended20.npz')['p'],'motion4':np.load('paths/m3ed-smooth-motion4.npz')['p']}[tag]
                e.validate(p,q)
            np.savez_compressed(dst/f'tree-{k}-{tag}.npz',p=p)
            rows.append(dict(kind=k,method=tag,**r))
        print(k,[round(float(r['ape']),5) for r in rows[-3:]],flush=True)
    save('tree-control.csv',rows)
if __name__=='__main__':
    until=time.time()+5400
    while not Path('frames/m3ed/metadata.json').exists() and time.time()<until:time.sleep(20)
    if not Path('frames/m3ed/metadata.json').exists():raise RuntimeError('missing tree frames')
    test()
